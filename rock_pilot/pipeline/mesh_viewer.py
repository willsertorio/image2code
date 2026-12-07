#!/usr/bin/env python3
"""Build a self-contained Three.js HTML viewer for a textured 3D rock mesh."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


GLB_MAGIC = b"glTF"
CHUNK_TYPE_JSON = 0x4E4F534A
CHUNK_TYPE_BIN = 0x004E4942


def fmt_size(n_bytes: int) -> str:
    if n_bytes >= 1024 * 1024:
        return f"{n_bytes / (1024 * 1024):.2f} MB ({n_bytes:,} B)"
    return f"{n_bytes / 1024:.1f} KB ({n_bytes:,} B)"


def parse_glb(data: bytes) -> tuple[dict[str, Any], bytes]:
    """Parse a glTF 2.0 binary (.glb) buffer into (json_dict, bin_bytes)."""
    if len(data) < 12:
        raise ValueError(f"GLB too short ({len(data)} bytes)")

    magic, version, total_len = struct.unpack_from("<4sII", data, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"Invalid GLB magic: {magic!r}")
    if version != 2:
        raise ValueError(f"Unsupported glTF version: {version}")
    if total_len > len(data):
        raise ValueError(f"GLB truncated: header length {total_len} > file size {len(data)}")

    offset = 12
    json_chunk: bytes | None = None
    bin_chunk = b""

    while offset + 8 <= total_len:
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if offset + chunk_len > total_len:
            raise ValueError(f"GLB chunk extends past file end at offset {offset}")
        chunk_data = data[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == CHUNK_TYPE_JSON:
            json_chunk = chunk_data
        elif chunk_type == CHUNK_TYPE_BIN:
            bin_chunk = chunk_data

    if json_chunk is None:
        raise ValueError("GLB is missing required JSON chunk")

    gltf = json.loads(json_chunk.decode("utf-8").rstrip("\x00 "))
    return gltf, bin_chunk


def pack_glb(gltf: dict[str, Any], bin_chunk: bytes) -> bytes:
    """Serialize (json_dict, bin_bytes) into a 4-byte-aligned glTF 2.0 GLB."""
    json_bytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    if json_pad:
        json_bytes += b" " * json_pad

    bin_pad = (-len(bin_chunk)) % 4
    if bin_pad:
        bin_chunk = bin_chunk + (b"\x00" * bin_pad)

    total_len = 12 + 8 + len(json_bytes) + (8 + len(bin_chunk) if bin_chunk else 0)
    out = bytearray()
    out.extend(struct.pack("<4sII", GLB_MAGIC, 2, total_len))
    out.extend(struct.pack("<II", len(json_bytes), CHUNK_TYPE_JSON))
    out.extend(json_bytes)
    if bin_chunk:
        out.extend(struct.pack("<II", len(bin_chunk), CHUNK_TYPE_BIN))
        out.extend(bin_chunk)
    return bytes(out)


def node_local_matrix(node: dict[str, Any]) -> np.ndarray:
    """Compute a glTF node's 4x4 local transform matrix."""
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape((4, 4)).T

    t = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    q = np.asarray(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
    s = np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)

    qn = float(np.linalg.norm(q))
    if qn > 0.0:
        q = q / qn
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    rot = np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), 0.0],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), 0.0],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    mat = rot.copy()
    mat[:3, 0] *= s[0]
    mat[:3, 1] *= s[1]
    mat[:3, 2] *= s[2]
    mat[:3, 3] = t
    return mat


def read_position_accessor(gltf: dict[str, Any], bin_chunk: bytes, acc_idx: int) -> np.ndarray:
    """Read a VEC3 float32 POSITION accessor into an (N, 3) float32 numpy array."""
    acc = gltf["accessors"][acc_idx]
    if acc.get("componentType") != 5126 or acc.get("type") != "VEC3":
        raise ValueError(
            f"Unsupported POSITION accessor format: componentType={acc.get('componentType')}, "
            f"type={acc.get('type')}"
        )
    count = int(acc["count"])
    if count == 0:
        return np.zeros((0, 3), dtype=np.float32)

    bv = gltf["bufferViews"][int(acc["bufferView"])]
    base_offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 12))

    if stride == 12:
        return np.frombuffer(bin_chunk, dtype="<f4", count=count * 3, offset=base_offset).reshape(
            (count, 3)
        )

    span = (count - 1) * stride + 12
    raw = np.frombuffer(bin_chunk, dtype=np.uint8, count=span, offset=base_offset)
    strided = np.lib.stride_tricks.as_strided(raw, shape=(count, 12), strides=(stride, 1))
    return np.ascontiguousarray(strided).view("<f4").reshape((count, 3))


def inspect_mesh_bounds(gltf: dict[str, Any], bin_chunk: bytes) -> dict[str, Any]:
    """Compute world-space bounding box and triangle/vertex counts for the GLB scene."""
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    accessors = gltf.get("accessors", [])

    mesh_instances: list[tuple[int, np.ndarray]] = []

    def visit_node(node_idx: int, parent_mat: np.ndarray) -> None:
        node = nodes[node_idx]
        world_mat = parent_mat @ node_local_matrix(node)
        if "mesh" in node:
            mesh_instances.append((int(node["mesh"]), world_mat))
        for child_idx in node.get("children", []):
            visit_node(int(child_idx), world_mat)

    scenes = gltf.get("scenes", [])
    if scenes:
        scene_idx = int(gltf.get("scene", 0))
        root_nodes = scenes[scene_idx].get("nodes", [])
        for r_idx in root_nodes:
            visit_node(int(r_idx), np.eye(4, dtype=np.float64))
    elif nodes:
        child_set = {int(c) for n in nodes for c in n.get("children", [])}
        for i in range(len(nodes)):
            if i not in child_set:
                visit_node(i, np.eye(4, dtype=np.float64))
    else:
        for i in range(len(meshes)):
            mesh_instances.append((i, np.eye(4, dtype=np.float64)))

    if not mesh_instances:
        raise ValueError("GLB contains no mesh instances")

    pos_cache: dict[int, np.ndarray] = {}
    min_xyz = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    max_xyz = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    total_verts = 0
    total_tris = 0

    for mesh_idx, world_mat in mesh_instances:
        mesh = meshes[mesh_idx]
        rot_scale = world_mat[:3, :3].T
        trans = world_mat[:3, 3]
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos_acc = int(attrs["POSITION"])
            if pos_acc not in pos_cache:
                pos_cache[pos_acc] = read_position_accessor(gltf, bin_chunk, pos_acc)
            verts = pos_cache[pos_acc]
            if len(verts) == 0:
                continue

            total_verts += int(len(verts))
            mode = int(prim.get("mode", 4))
            if mode == 4:
                if "indices" in prim:
                    idx_count = int(accessors[int(prim["indices"])]["count"])
                    total_tris += idx_count // 3
                else:
                    total_tris += len(verts) // 3

            world_verts = verts.astype(np.float64) @ rot_scale + trans
            min_xyz = np.minimum(min_xyz, world_verts.min(axis=0))
            max_xyz = np.maximum(max_xyz, world_verts.max(axis=0))

    if not np.all(np.isfinite(min_xyz)):
        raise ValueError("Could not determine mesh bounding box from POSITION accessors")

    extents = max_xyz - min_xyz
    return {
        "min": min_xyz.tolist(),
        "max": max_xyz.tolist(),
        "extents": extents.tolist(),
        "vertices": total_verts,
        "triangles": total_tris,
    }


def classify_glb_images(gltf: dict[str, Any]) -> dict[int, str]:
    """Classify each glTF image index as baseColor, normal, or metallicRoughness."""
    textures = gltf.get("textures", [])
    materials = gltf.get("materials", [])
    images = gltf.get("images", [])

    roles_by_image: dict[int, set[str]] = {}

    def mark(tex_info: Any, role: str) -> None:
        if not isinstance(tex_info, dict) or "index" not in tex_info:
            return
        tex_idx = int(tex_info["index"])
        if not (0 <= tex_idx < len(textures)):
            return
        tex = textures[tex_idx]
        src = tex.get("source")
        if src is None:
            for ext in tex.get("extensions", {}).values():
                if isinstance(ext, dict) and "source" in ext:
                    src = ext["source"]
                    break
        if src is not None:
            roles_by_image.setdefault(int(src), set()).add(role)

    for mat in materials:
        pbr = mat.get("pbrMetallicRoughness", {})
        mark(pbr.get("baseColorTexture"), "baseColor")
        mark(pbr.get("metallicRoughnessTexture"), "metallicRoughness")
        mark(mat.get("normalTexture"), "normal")
        mark(mat.get("occlusionTexture"), "metallicRoughness")
        mark(mat.get("emissiveTexture"), "baseColor")

    result: dict[int, str] = {}
    for img_idx, img in enumerate(images):
        roles = roles_by_image.get(img_idx, set())
        if "normal" in roles:
            result[img_idx] = "normal"
        elif "baseColor" in roles:
            result[img_idx] = "baseColor"
        elif "metallicRoughness" in roles:
            result[img_idx] = "metallicRoughness"
        else:
            name = str(img.get("name", "")).lower()
            if "norm" in name or "nrm" in name:
                result[img_idx] = "normal"
            elif "rough" in name or "metal" in name or "orm" in name or "arm" in name:
                result[img_idx] = "metallicRoughness"
            else:
                result[img_idx] = "baseColor"
    return result


def reencode_glb_textures(raw_glb: bytes) -> tuple[bytes, dict[str, Any]]:
    """Parse GLB, inspect mesh bounds, re-encode embedded textures to JPEG, and repack GLB."""
    gltf, bin_chunk = parse_glb(raw_glb)
    bounds = inspect_mesh_bounds(gltf, bin_chunk)

    images = gltf.get("images", [])
    buffer_views = gltf.setdefault("bufferViews", [])
    buffers = gltf.get("buffers", [])
    if not buffers:
        raise ValueError("GLB has no buffers")

    for bv_idx, bv in enumerate(buffer_views):
        if int(bv.get("buffer", 0)) != 0:
            raise ValueError(f"bufferView {bv_idx} references external buffer {bv.get('buffer')}")

    # Track bufferViews used by accessors so we never overwrite geometry data
    accessor_bvs: set[int] = set()
    for acc in gltf.get("accessors", []):
        if "bufferView" in acc:
            accessor_bvs.add(int(acc["bufferView"]))
        sparse = acc.get("sparse")
        if isinstance(sparse, dict):
            if "indices" in sparse and "bufferView" in sparse["indices"]:
                accessor_bvs.add(int(sparse["indices"]["bufferView"]))
            if "values" in sparse and "bufferView" in sparse["values"]:
                accessor_bvs.add(int(sparse["values"]["bufferView"]))

    role_map = classify_glb_images(gltf)
    role_specs: dict[str, tuple[int, int, int | None]] = {
        "baseColor": (2048, 88, None),
        "normal": (2048, 92, 0),
        "metallicRoughness": (1024, 85, 0),
    }

    replaced_bvs: dict[int, bytes] = {}
    print(f"Re-encoding {len(images)} embedded GLB texture(s):")

    for img_idx, img in enumerate(images):
        role = role_map.get(img_idx, "baseColor")
        max_size, quality, subsampling = role_specs[role]

        if "bufferView" in img:
            bv_idx = int(img["bufferView"])
            bv = buffer_views[bv_idx]
            bv_off = int(bv.get("byteOffset", 0))
            bv_len = int(bv["byteLength"])
            orig_bytes = bin_chunk[bv_off : bv_off + bv_len]
        elif "uri" in img and str(img["uri"]).startswith("data:"):
            uri = str(img["uri"])
            _, b64_part = uri.split(",", 1)
            orig_bytes = base64.b64decode(b64_part)
            bv_idx = -1
        else:
            raise ValueError(f"Image {img_idx} has neither embedded bufferView nor data URI")

        with Image.open(io.BytesIO(orig_bytes)) as im:
            orig_w, orig_h = im.size
            rgb = im.convert("RGB")
            longest = max(orig_w, orig_h)
            if longest > max_size:
                scale = max_size / float(longest)
                new_size = (
                    max(1, int(round(orig_w * scale))),
                    max(1, int(round(orig_h * scale))),
                )
                rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
            new_w, new_h = rgb.size
            buf = io.BytesIO()
            save_kwargs: dict[str, Any] = {
                "format": "JPEG",
                "quality": quality,
                "optimize": True,
            }
            if subsampling is not None:
                save_kwargs["subsampling"] = subsampling
            rgb.save(buf, **save_kwargs)
            new_bytes = buf.getvalue()

        print(
            f"  image[{img_idx}] ({role}): {orig_w}x{orig_h} -> {new_w}x{new_h}, "
            f"JPEG q={quality}: {fmt_size(len(orig_bytes))} -> {fmt_size(len(new_bytes))}"
        )

        img["mimeType"] = "image/jpeg"
        img.pop("uri", None)

        if bv_idx >= 0 and bv_idx not in accessor_bvs and bv_idx not in replaced_bvs:
            replaced_bvs[bv_idx] = new_bytes
        else:
            new_bv_idx = len(buffer_views)
            buffer_views.append({"buffer": 0, "byteOffset": 0, "byteLength": len(new_bytes)})
            img["bufferView"] = new_bv_idx
            replaced_bvs[new_bv_idx] = new_bytes

    new_bin = bytearray()
    for bv_idx, bv in enumerate(buffer_views):
        pad = (-len(new_bin)) % 4
        if pad:
            new_bin.extend(b"\x00" * pad)
        new_offset = len(new_bin)

        if bv_idx in replaced_bvs:
            chunk = replaced_bvs[bv_idx]
            bv["byteOffset"] = new_offset
            bv["byteLength"] = len(chunk)
            bv.pop("byteStride", None)
        else:
            old_offset = int(bv.get("byteOffset", 0))
            old_len = int(bv["byteLength"])
            chunk = bin_chunk[old_offset : old_offset + old_len]
            bv["byteOffset"] = new_offset

        new_bin.extend(chunk)

    tail_pad = (-len(new_bin)) % 4
    if tail_pad:
        new_bin.extend(b"\x00" * tail_pad)

    buffers[0]["byteLength"] = len(new_bin)
    buffers[0].pop("uri", None)

    packed = pack_glb(gltf, bytes(new_bin))
    return packed, bounds


def build_compare_photo(
    photo_img: Image.Image, target_width: int = 960, quality: int = 85
) -> tuple[bytes, int, int, float]:
    """Encode reference photo as JPEG (at most 960 wide) and return (bytes, orig_w, orig_h, aspect)."""
    rgb_img = photo_img.convert("RGB")
    orig_w, orig_h = rgb_img.size
    aspect = float(orig_w) / float(max(orig_h, 1))
    if orig_w > target_width:
        new_h = max(1, int(round(orig_h * (target_width / float(orig_w)))))
        rgb_img = rgb_img.resize((target_width, new_h), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    rgb_img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue(), orig_w, orig_h, aspect


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Rock Mesh Viewer</title>
<style>
  html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: #20242c;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  canvas {
    display: block;
    width: 100%;
    height: 100%;
  }
  #compare-overlay {
    position: fixed;
    top: 0;
    left: 50%;
    transform: translateX(-50%);
    height: 100%;
    width: auto;
    opacity: 0.5;
    pointer-events: none;
    z-index: 5;
    display: none;
  }
  #ui {
    position: fixed;
    top: 12px;
    left: 12px;
    z-index: 10;
    background: rgba(20, 22, 26, 0.72);
    color: #f0f2f5;
    padding: 8px 10px;
    border-radius: 6px;
    font-size: 12px;
    line-height: 1.4;
    backdrop-filter: blur(4px);
    -webkit-backdrop-filter: blur(4px);
    user-select: none;
  }
  #ui .row {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    align-items: center;
  }
  #ui .row + .row {
    margin-top: 6px;
  }
  #ui button {
    appearance: none;
    border: 1px solid rgba(255, 255, 255, 0.22);
    background: rgba(255, 255, 255, 0.1);
    color: #f4f6f8;
    padding: 4px 8px;
    border-radius: 4px;
    font: inherit;
    cursor: pointer;
  }
  #ui button:hover {
    background: rgba(255, 255, 255, 0.22);
  }
  #ui button.active {
    background: rgba(255, 226, 192, 0.28);
    border-color: rgba(255, 226, 192, 0.65);
  }
  #ui label {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    margin-left: 4px;
    cursor: pointer;
  }
  #stats {
    color: rgba(240, 242, 245, 0.8);
    font-variant-numeric: tabular-nums;
    font-size: 11px;
  }
</style>
<script type="importmap">
{
  "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
  }
}
</script>
</head>
<body>
<img id="compare-overlay" alt="Reference photograph">
<div id="ui">
  <div class="row">
    <button id="btn-photo" type="button" class="active">Photo</button>
    <button id="btn-far" type="button">Far</button>
    <button id="btn-drone" type="button">Drone</button>
    <button id="btn-standing" type="button">Standing</button>
    <button id="btn-top" type="button">Top</button>
    <label><input id="chk-clay" type="checkbox">Clay</label>
    <label id="lbl-compare" style="display:none"><input id="chk-compare" type="checkbox">Compare</label>
  </div>
  <div class="row">
    <span id="stats">Loading...</span>
  </div>
</div>

<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const CONFIG = __CONFIG_JSON__;
const GLB_B64 = "__GLB_B64__";
const ASSETS_B64 = "__ASSETS_B64__";
const PHOTO_B64 = "__PHOTO_B64__";

const SCENE = CONFIG.scene;
const widthM = Number(CONFIG.width_m);
const frontDeg = Number(CONFIG.front_deg);
const waterZ = 0.0;
const DEG = Math.PI / 180.0;

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(
  Number(SCENE.vfov_deg),
  window.innerWidth / window.innerHeight,
  0.1,
  6000
);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.minDistance = 1.5;
controls.maxDistance = Math.max(3.0 * widthM, 400.0);
controls.maxPolarAngle = Math.PI * 0.495;

const viewerState = {
  scene,
  camera,
  renderer,
  controls,
  ready: false
};
window.__viewer = viewerState;

// Low warm sun: elevation 9 deg, from the left-front of the Photo view
// (azimuth 55 deg left of the viewing direction, behind the camera on +Z side)
const sunElev = 9.0 * DEG;
const sunLeftFromBehind = 55.0 * DEG;
const sunDir = new THREE.Vector3(
  -Math.sin(sunLeftFromBehind) * Math.cos(sunElev),
  Math.sin(sunElev),
  Math.cos(sunLeftFromBehind) * Math.cos(sunElev)
).normalize();

const uTime = { value: 0.0 };

const seaUniforms = {
  uTime,
  uUp: { value: new THREE.Vector3(0, 1, 0) },
  uRight: { value: new THREE.Vector3(1, 0, 0) },
  uFwd: { value: new THREE.Vector3(0, 0, -1) },
  uSunDir: { value: sunDir.clone() },
  uSeaD: { value: waterZ }
};

// Lights
const sunLight = new THREE.DirectionalLight('#FFD2AC', 3.4);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(4096, 4096);
sunLight.shadow.bias = -0.0003;
sunLight.shadow.normalBias = Math.max(0.02, widthM * 0.0006);
sunLight.shadow.radius = 2.5;
scene.add(sunLight);
scene.add(sunLight.target);

const hemiLight = new THREE.HemisphereLight('#C2BCC6', '#8C7868', 1.25);
scene.add(hemiLight);

const LH_NOISE = /* glsl */ `
float lhHash(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float lhNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(lhHash(i), lhHash(i + vec2(1.0, 0.0)), u.x),
    mix(lhHash(i + vec2(0.0, 1.0)), lhHash(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

vec3 lhToLinear(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}

vec3 lhToSrgb(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}
`;

const LH_SKY = /* glsl */ `
uniform vec3 uSunDir;

vec3 lhSky(vec3 d) {
  float el = degrees(asin(clamp(d.y, 0.0, 1.0)));
  vec3 zenith = vec3(158.0, 154.0, 166.0) / 255.0;
  if (el >= 45.0) return zenith;

  float az = atan(d.x, -d.z);
  float sunAz = atan(uSunDir.x, -uSunDir.z);
  float w = pow(0.5 + 0.5 * cos(az - sunAz), 3.0);

  vec3 w0 = vec3(245.0, 200.0, 134.0) / 255.0;
  vec3 w1 = vec3(243.0, 205.0, 146.0) / 255.0;
  vec3 w2 = vec3(237.0, 207.0, 166.0) / 255.0;
  vec3 w3 = vec3(222.0, 202.0, 175.0) / 255.0;
  vec3 w4 = vec3(208.0, 197.0, 187.0) / 255.0;
  vec3 w5 = vec3(201.0, 193.0, 191.0) / 255.0;
  vec3 w6 = vec3(169.0, 163.0, 171.0) / 255.0;

  vec3 d0 = vec3(160.0, 114.0, 130.0) / 255.0;
  vec3 d1 = vec3(163.0, 118.0, 133.0) / 255.0;
  vec3 d2 = vec3(159.0, 123.0, 124.0) / 255.0;
  vec3 d3 = vec3(135.0, 128.0, 146.0) / 255.0;
  vec3 d4 = vec3(128.0, 126.0, 158.0) / 255.0;
  vec3 d5 = vec3(138.0, 136.0, 161.0) / 255.0;
  vec3 d6 = vec3(150.0, 147.0, 164.0) / 255.0;

  vec3 wc;
  vec3 dc;
  if (el < 2.0) {
    float t = el / 2.0;
    wc = mix(w0, w1, t);
    dc = mix(d0, d1, t);
  } else if (el < 5.0) {
    float t = (el - 2.0) / 3.0;
    wc = mix(w1, w2, t);
    dc = mix(d1, d2, t);
  } else if (el < 9.0) {
    float t = (el - 5.0) / 4.0;
    wc = mix(w2, w3, t);
    dc = mix(d2, d3, t);
  } else if (el < 14.0) {
    float t = (el - 9.0) / 5.0;
    wc = mix(w3, w4, t);
    dc = mix(d3, d4, t);
  } else if (el < 21.0) {
    float t = (el - 14.0) / 7.0;
    wc = mix(w4, w5, t);
    dc = mix(d4, d5, t);
  } else if (el < 32.0) {
    float t = (el - 21.0) / 11.0;
    wc = mix(w5, w6, t);
    dc = mix(d5, d6, t);
  } else {
    float t = (el - 32.0) / 13.0;
    wc = mix(w6, zenith, t);
    dc = mix(d6, zenith, t);
  }

  return mix(dc, wc, w);
}
`;

const LH_WAVES = /* glsl */ `
vec2 lhWv(vec2 q, float ang, float L, float s, float ph, float fp) {
  float k = 6.2832 / L;
  float w = sqrt(9.81 * k);
  vec2 dr = vec2(cos(ang), sin(ang));
  float grp = 0.55 + 0.90 * smoothstep(0.25, 0.80, lhNoise(vec2(q.x / (0.55 * L), q.y / (2.2 * L)) + ph * 7.0));
  float warp = 3.2 * lhNoise(vec2(q.x / (0.65 * L), q.y / (2.5 * L)) + ph * 3.0 + 11.0);
  return dr * s * grp * cos(k * dot(dr, q) - w * uTime + ph + warp) * (1.0 - smoothstep(0.08, 0.24, fp / L));
}

vec2 lhWaveSlope(vec2 q, float fp, float dist, float sinElev) {
  float a0 = atan(-0.50, -0.85);
  float swellGraze = smoothstep(0.008, 0.065, sinElev);
  float medFade = (1.0 - smoothstep(160.0, 340.0, dist)) * smoothstep(0.02, 0.12, sinElev);
  float smallFade = (1.0 - smoothstep(70.0, 250.0, dist)) * smoothstep(0.03, 0.18, sinElev);

  vec2 swell = lhWv(q, a0 - 0.48, 38.0, 0.032, 0.0, fp)
             + lhWv(q, a0 + 0.38, 26.0, 0.036, 1.7, fp);
  vec2 med = lhWv(q, a0 - 0.75, 17.0, 0.048, 3.9, fp);
  vec2 small = lhWv(q, a0 + 0.20, 11.0, 0.066, 5.2, fp)
             + lhWv(q, a0 - 0.32,  7.0, 0.064, 2.4, fp)
             + lhWv(q, a0 + 0.55,  4.4, 0.058, 0.8, fp)
             + lhWv(q, a0 - 0.14,  2.7, 0.052, 4.6, fp)
             + lhWv(q, a0 + 0.42,  1.6, 0.046, 1.3, fp)
             + lhWv(q, a0 - 0.62,  0.95, 0.038, 3.1, fp)
             + lhWv(q, a0 + 0.12,  0.55, 0.030, 5.7, fp);

  return swell * swellGraze + med * medFade + small * smallFade;
}

float lhWvH(vec2 q, float ang, float L, float s, float ph) {
  float k = 6.2832 / L;
  float w = sqrt(9.81 * k);
  vec2 dr = vec2(cos(ang), sin(ang));
  return (s / k) * sin(k * dot(dr, q) - w * uTime + ph);
}

float lhWaveHeight(vec2 q) {
  float a0 = atan(-0.50, -0.85);
  return lhWvH(q, a0 - 0.48, 38.0, 0.032, 0.0)
       + lhWvH(q, a0 + 0.38, 26.0, 0.036, 1.7)
       + lhWvH(q, a0 - 0.75, 17.0, 0.048, 3.9)
       + lhWvH(q, a0 + 0.20, 11.0, 0.066, 5.2);
}
`;

const LH_SEA = /* glsl */ `
uniform float uTime;
uniform vec3 uUp;
uniform vec3 uRight;
uniform vec3 uFwd;
uniform float uSeaD;
${LH_WAVES}

float lhNoiseAz(float az, float k, float off, float y) {
  float a = lhNoise(vec2(az * k + off, y));
  float az2 = az - sign(az) * 6.2831853;
  float b = lhNoise(vec2(az2 * k + off, y));
  return mix(a, b, 0.5 * smoothstep(2.2, 3.14159, abs(az)));
}

vec3 lhSeaWaves(vec3 ro, vec3 dIn) {
  float e = min(dot(dIn, uUp), -0.0015);
  vec3 d = normalize(dIn + uUp * (e - dot(dIn, uUp)));
  float h = max(dot(ro, uUp) - uSeaD, 0.5);
  float dist = h / (-e);
  vec3 p = ro + d * dist;
  vec2 q = vec2(dot(p, uRight), dot(p, uFwd));
  float fp = dist * 0.00055 / (-e);

  vec2 sl = lhWaveSlope(q, fp, dist, -e);
  vec3 n = normalize(uUp - uRight * sl.x - uFwd * sl.y);
  float cn = max(dot(n, -d), 0.0);
  float fr = (0.03 + 0.97 * pow(1.0 - min(cn + 0.05, 1.0), 5.0)) * 0.70;
  vec3 r = reflect(d, n);
  if (dot(r, uUp) < 0.02) r = normalize(r + uUp * (0.02 - dot(r, uUp)));
  vec3 refl = lhToLinear(mix(lhSky(normalize(r + uUp * 0.06)), vec3(0.60, 0.60, 0.68), 0.10));

  vec2 sunH = normalize(vec2(dot(uSunDir, uRight), dot(uSunDir, uFwd)));
  float face = -dot(sl, sunH);
  float tilt = -(sl.x * dot(d, uRight) + sl.y * dot(d, uFwd));
  float sw = mix(0.22, 0.10, smoothstep(0.25, 0.80, -e));
  float shade = smoothstep(-sw, sw, 0.6 * face + 0.8 * tilt);
  vec3 body = lhToLinear(mix(vec3(0.075, 0.090, 0.115), vec3(0.200, 0.225, 0.255), shade));

  vec3 col = mix(body, refl, fr);

  col *= 0.94 + 0.12 * lhNoise(q / 45.0 + uTime * 0.010);
  col *= mix(vec3(0.50, 0.58, 0.74), vec3(1.0), smoothstep(60.0, 320.0, dist));

  float rs = max(dot(r, uSunDir), 0.0);
  col += lhToLinear(vec3(1.0, 0.86, 0.70)) * (0.14 * pow(rs, 24.0) + 0.90 * pow(rs, 260.0));

  return lhToSrgb(col);
}

vec2 lhGw(vec2 lhQ, float lhAng, float lhL, float lhA, float lhPh, float lhFp) {
  float lhK = 6.2832 / lhL;
  float lhW = sqrt(9.81 * lhK);
  vec2 lhDr = vec2(cos(lhAng), sin(lhAng));
  float lhGrp = 1.8 * smoothstep(0.30, 0.80, lhNoise(vec2(lhQ.x / (0.45 * lhL), lhQ.y / (2.6 * lhL)) + lhPh * 7.0));
  float lhWarp = 4.0 * lhNoise(vec2(lhQ.x / (0.6 * lhL), lhQ.y / (3.0 * lhL)) + lhPh * 3.0 + 11.0);
  return lhDr * lhK * lhA * lhGrp * cos(lhK * dot(lhDr, lhQ) - lhW * uTime + lhPh + lhWarp) * (1.0 - smoothstep(0.08, 0.24, lhFp / lhL));
}

vec3 lhSeaOpen(vec3 ro, vec3 dIn) {
  float e = min(dot(dIn, uUp), -0.0015);
  vec3 d = normalize(dIn + uUp * (e - dot(dIn, uUp)));
  float h = max(dot(ro, uUp) - uSeaD, 0.5);
  float dist = h / (-e);
  vec3 p = ro + d * dist;
  vec2 q = vec2(dot(p, uRight), dot(p, uFwd));
  float fp = dist * 0.00055 / (-e);

  float lhA0 = atan(-0.50, -0.85);
  float lhMedFade = 1.0 - smoothstep(220.0, 380.0, dist);
  vec2 lhSl =
      lhGw(q, lhA0 - 0.55, 40.0, 0.22, 0.0, fp)
    + lhGw(q, lhA0 + 0.42, 27.0, 0.15, 1.7, fp)
    + lhGw(q, lhA0 - 0.25, 17.0, 0.10, 3.9, fp) * lhMedFade;
  lhSl *= exp(-dist / 1200.0) * smoothstep(0.010, 0.075, -e);

  vec3 lhN = normalize(uUp - uRight * lhSl.x - uFwd * lhSl.y);
  float lhTilt = -(lhSl.x * dot(d, uRight) + lhSl.y * dot(d, uFwd));
  float lhCn = max(dot(lhN, -d), 0.0);
  float lhF = (0.02 + 0.98 * pow(1.0 - min(lhCn + 0.10, 1.0), 5.0)) * 0.45;
  vec3 lhR = reflect(d, lhN);
  if (dot(lhR, uUp) < 0.02) {
    lhR = normalize(lhR + uUp * (0.02 - dot(lhR, uUp)));
  }
  vec3 lhRefl = lhToLinear(mix(lhSky(normalize(lhR + uUp * 0.20)), vec3(0.62, 0.60, 0.70), 0.45));
  vec3 lhBody = lhToLinear(mix(vec3(0.125, 0.110, 0.120), vec3(0.250, 0.238, 0.265), smoothstep(-0.08, 0.10, lhTilt)));
  vec3 lhCol = mix(lhBody, lhRefl, lhF);
  float lhPatch = 0.62 + 0.50 * lhNoise(vec2(q.x / 48.0, q.y / 300.0) + uTime * 0.010) + 0.26 * lhNoise(vec2(q.x / 17.0, q.y / 105.0) + 31.0 - uTime * 0.016);
  lhCol *= mix(1.0, lhPatch, 1.0 - smoothstep(600.0, 1400.0, dist));
  float lhAzs = atan(dot(d, uRight), dot(d, uFwd));
  float lhLd = log(max(dist, 1.0));
  float lhRow = lhLd * 19.0 + 3.0 * lhNoiseAz(lhAzs, 9.0, 5.0, lhLd * 2.0);
  float lhD1 = lhNoiseAz(lhAzs, 48.0, uTime * 0.15, lhRow);
  float lhD2 = lhNoiseAz(lhAzs, 105.0, -uTime * 0.22 + 13.0, lhRow * 1.9 + 7.0);
  float lhGust = smoothstep(0.30, 0.70, lhNoiseAz(lhAzs, 7.0, 2.0, lhLd * 3.0 + uTime * 0.004));
  float lhDv = smoothstep(0.015, 0.045, -e) * (1.0 - smoothstep(900.0, 2200.0, dist));
  float lhDash = (0.6 * smoothstep(0.58, 0.78, lhD1) + 0.4 * smoothstep(0.60, 0.80, lhD2) * smoothstep(0.025, 0.055, -e)) * (0.35 + 0.65 * lhGust) * lhDv;
  float lhTrough = (1.0 - smoothstep(0.22, 0.42, lhD1)) * (0.35 + 0.65 * lhGust) * lhDv;
  lhCol = mix(lhCol, lhRefl, 0.24 * lhDash);
  lhCol *= 1.0 - 0.18 * lhTrough;
  float lhRs = max(dot(lhR, uSunDir), 0.0);
  lhCol += lhToLinear(vec3(1.0, 0.86, 0.70)) * (0.14 * pow(lhRs, 24.0) + 0.45 * pow(lhRs, 200.0));
  vec3 lhDh = d - uUp * dot(d, uUp);
  vec3 lhHDir = dot(lhDh, lhDh) > 1e-8 ? normalize(lhDh) : uFwd;
  lhCol = mix(lhCol, lhToLinear(lhSky(normalize(lhHDir + uUp * 0.004))), 0.35 * exp(e / 0.003));
  return lhToSrgb(lhCol);
}

vec3 lhSea(vec3 ro, vec3 dIn) {
  float lhE = min(dot(dIn, uUp), -0.0015);
  float lhDist = max(dot(ro, uUp) - uSeaD, 0.5) / (-lhE);
  float lhFar = smoothstep(250.0, 700.0, lhDist);
  if (lhFar <= 0.001) return lhSeaWaves(ro, dIn);
  if (lhFar >= 0.999) return lhSeaOpen(ro, dIn);
  return mix(lhSeaWaves(ro, dIn), lhSeaOpen(ro, dIn), lhFar);
}

vec4 lhMist(vec3 lhRo, vec3 lhD) {
  float lhHc = max(dot(lhRo, uUp) - uSeaD, 0.5);
  float lhDy = dot(lhD, uUp);
  float lhT;
  float lhTau;
  if (lhDy < 0.0) {
    lhT = lhHc / max(-lhDy, 0.0015);
    lhTau = 0.0050 * (1.0 - exp(-lhHc / 3.0)) / max(-lhDy, 0.0015) * smoothstep(300.0, 1500.0, lhT);
  } else {
    lhT = 30000.0;
    lhTau = 0.0050 * (1.0 - exp(-lhHc / 3.0)) / 0.0015 * exp(-lhDy / 0.006);
  }
  float lhAz = atan(dot(lhD, uRight), dot(lhD, uFwd));
  lhTau *= 0.65 + 0.7 * lhNoiseAz(lhAz, 9.0, uTime * 0.012, log(lhT) * 1.5 + uTime * 0.004);
  float lhAmt = 1.0 - exp(-lhTau);
  vec3 lhDh = lhD - uUp * lhDy;
  vec3 lhHDir = dot(lhDh, lhDh) > 1e-8 ? normalize(lhDh) : uFwd;
  vec3 lhCol = mix(lhSky(normalize(lhHDir + uUp * 0.012)), vec3(0.70, 0.66, 0.67), 0.12 + 0.18 * clamp(-lhDy / 0.02, 0.0, 1.0));
  return vec4(lhCol, lhAmt);
}
`;

// Background sky + far sea dome
const bgMaterial = new THREE.ShaderMaterial({
  uniforms: seaUniforms,
  side: THREE.BackSide,
  depthTest: false,
  depthWrite: false,
  toneMapped: false,
  vertexShader: /* glsl */ `
    varying vec3 vDir;
    void main() {
      vDir = position;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    varying vec3 vDir;
    ${LH_NOISE}
    ${LH_SKY}
    ${LH_SEA}
    void main() {
      vec3 d = normalize(vDir);
      vec3 col;
      if (d.y >= 0.0) {
        col = lhSky(d);
      } else {
        float t = (cameraPosition.y - uSeaD) / max(-d.y, 1e-5);
        if (t * length(d.xz) < 2500.0) {
          col = vec3(0.12);
        } else {
          col = lhSea(cameraPosition, d);
        }
      }
      vec4 m = lhMist(cameraPosition, d);
      col = mix(col, m.rgb, m.a);
      col += (lhHash(gl_FragCoord.xy) - 0.5) / 255.0;
      gl_FragColor = vec4(col, 1.0);
    }
  `
});

const bgMesh = new THREE.Mesh(new THREE.SphereGeometry(5000, 48, 24), bgMaterial);
bgMesh.renderOrder = -10;
bgMesh.frustumCulled = false;
bgMesh.position.copy(camera.position);
scene.add(bgMesh);

// PMREM environment rendered once from the same sky dome (linear output for IBL)
{
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  const envMat = new THREE.ShaderMaterial({
    uniforms: seaUniforms,
    side: THREE.BackSide,
    depthWrite: false,
    toneMapped: false,
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        vDir = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec3 vDir;
      ${LH_NOISE}
      ${LH_SKY}
      ${LH_SEA}
      void main() {
        vec3 d = normalize(vDir);
        vec3 envRo = vec3(0.0, uSeaD + 12.0, 0.0);
        vec3 col = (d.y >= 0.0) ? lhSky(d) : lhSea(envRo, d);
        vec4 m = lhMist(envRo, d);
        col = mix(col, m.rgb, m.a);
        gl_FragColor = vec4(lhToLinear(col), 1.0);
      }
    `
  });
  const envSphere = new THREE.Mesh(new THREE.SphereGeometry(50, 32, 16), envMat);
  envScene.add(envSphere);
  const envRT = pmrem.fromScene(envScene, 0.04);
  scene.environment = envRT.texture;
  envSphere.geometry.dispose();
  envMat.dispose();
  pmrem.dispose();
}

// Sea disc following the camera in x and z
const seaGeo = new THREE.CircleGeometry(3000, 64);
seaGeo.rotateX(-Math.PI / 2);

const seaMaterial = new THREE.ShaderMaterial({
  uniforms: seaUniforms,
  toneMapped: false,
  vertexShader: /* glsl */ `
    varying vec3 vRay;
    void main() {
      vec4 wp = modelMatrix * vec4(position, 1.0);
      vRay = wp.xyz - cameraPosition;
      gl_Position = projectionMatrix * viewMatrix * wp;
    }
  `,
  fragmentShader: /* glsl */ `
    varying vec3 vRay;
    ${LH_NOISE}
    ${LH_SKY}
    ${LH_SEA}
    void main() {
      vec3 d = normalize(vRay);
      vec3 col = lhSea(cameraPosition, d);
      vec4 m = lhMist(cameraPosition, d);
      col = mix(col, m.rgb, m.a);
      col += (lhHash(gl_FragCoord.xy) - 0.5) / 255.0;
      gl_FragColor = vec4(col, 1.0);
    }
  `
});

const seaMesh = new THREE.Mesh(seaGeo, seaMaterial);
seaMesh.castShadow = false;
seaMesh.receiveShadow = false;
seaMesh.frustumCulled = false;
seaMesh.position.set(camera.position.x, waterZ, camera.position.z);
scene.add(seaMesh);

function decodeBase64ToArrayBuffer(b64) {
  const bin = atob(b64);
  const len = bin.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return bytes.buffer;
}

function configureRockMaterial(origMat, maxAniso) {
  const mat = origMat && origMat.isMeshStandardMaterial
    ? origMat.clone()
    : new THREE.MeshStandardMaterial({ color: 0x8a7d72 });

  if (mat.map) mat.map.anisotropy = maxAniso;
  if (mat.normalMap) {
    mat.normalMap.anisotropy = maxAniso;
    mat.normalScale.set(1.2, 1.2);
  }
  if (mat.roughnessMap) mat.roughnessMap.anisotropy = maxAniso;

  mat.roughness = Math.max(mat.roughness || 1.0, 0.75);
  mat.metalness = 0.0;
  mat.metalnessMap = null;
  mat.envMapIntensity = 0.6;

  mat.customProgramCacheKey = () => 'mesh-rock-v1';
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uWaterZ = { value: waterZ };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        varying vec3 vRockWorldPos;`
      )
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
        vRockWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uWaterZ;
        varying vec3 vRockWorldPos;`
      )
      .replace(
        '#include <map_fragment>',
        `#include <map_fragment>
        diffuseColor.rgb *= 1.25;
        float rockWet = 1.0 - smoothstep(uWaterZ, uWaterZ + 0.4, vRockWorldPos.y);
        diffuseColor.rgb *= mix(1.0, 0.58, rockWet);`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        roughnessFactor = max(roughnessFactor, 0.75);
        roughnessFactor = mix(roughnessFactor, 0.35, rockWet);`
      );
  };
  mat.needsUpdate = true;

  const clayMat = new THREE.MeshStandardMaterial({
    color: 0xb2b6bc,
    roughness: 0.88,
    metalness: 0.0,
    envMapIntensity: 0.6,
    normalMap: mat.normalMap || null,
    normalScale: new THREE.Vector2(1.2, 1.2)
  });

  return { rockMat: mat, clayMat };
}

function fitShadowCameraToBox(light, box, direction) {
  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  box.getCenter(center);
  box.getSize(size);
  const radius = size.length() * 0.5;

  light.position.copy(center).addScaledVector(direction, Math.max(radius * 2.5, widthM * 1.5));
  light.target.position.copy(center);
  light.updateMatrixWorld(true);
  light.target.updateMatrixWorld(true);

  const shadowCam = light.shadow.camera;
  shadowCam.position.copy(light.position);
  shadowCam.lookAt(center);
  shadowCam.updateMatrixWorld(true);
  const invLightMat = shadowCam.matrixWorldInverse;

  const corners = [
    new THREE.Vector3(box.min.x, box.min.y, box.min.z),
    new THREE.Vector3(box.min.x, box.min.y, box.max.z),
    new THREE.Vector3(box.min.x, box.max.y, box.min.z),
    new THREE.Vector3(box.min.x, box.max.y, box.max.z),
    new THREE.Vector3(box.max.x, box.min.y, box.min.z),
    new THREE.Vector3(box.max.x, box.min.y, box.max.z),
    new THREE.Vector3(box.max.x, box.max.y, box.min.z),
    new THREE.Vector3(box.max.x, box.max.y, box.max.z)
  ];

  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (const c of corners) {
    c.applyMatrix4(invLightMat);
    if (c.x < minX) minX = c.x;
    if (c.x > maxX) maxX = c.x;
    if (c.y < minY) minY = c.y;
    if (c.y > maxY) maxY = c.y;
    if (c.z < minZ) minZ = c.z;
    if (c.z > maxZ) maxZ = c.z;
  }

  const padXY = Math.max((maxX - minX) * 0.06, 0.5);
  const padZ = Math.max((maxZ - minZ) * 0.15, 2.0);
  shadowCam.left = minX - padXY;
  shadowCam.right = maxX + padXY;
  shadowCam.bottom = minY - padXY;
  shadowCam.top = maxY + padXY;
  shadowCam.near = Math.max(0.5, -maxZ - padZ);
  shadowCam.far = Math.max(shadowCam.near + 5.0, -minZ + padZ);
  shadowCam.updateProjectionMatrix();
}

const raycaster = new THREE.Raycaster();
const downDir = new THREE.Vector3(0, -1, 0);

function raycastSurfaceY(meshes, x, z, startY = 200.0) {
  raycaster.set(new THREE.Vector3(x, startY, z), downDir);
  const hits = raycaster.intersectObjects(meshes, false);
  if (hits.length > 0) {
    return hits[0].point.y;
  }
  return null;
}

function findLighthouseSpotOnRock(meshes, box) {
  // Fast exact vertical-ray heightfield over a 1 m grid across the mesh,
  // then refine and verify the peak and 4 m edge clearance with THREE.Raycaster.
  const minX = box.min.x;
  const maxX = box.max.x;
  const minZ = box.min.z;
  const maxZ = box.max.z;
  const wX = maxX - minX;
  const dZ = maxZ - minZ;
  const centerX = 0.5 * (minX + maxX);
  const centerZ = 0.5 * (minZ + maxZ);
  const startY = box.max.y + 50.0;

  const step = Math.max(0.5, Math.min(1.0, Math.min(wX, dZ) / 70.0));
  const nx = Math.max(4, Math.floor(wX / step) + 1);
  const nz = Math.max(4, Math.floor(dZ / step) + 1);
  const gridY = new Float32Array(nx * nz);
  gridY.fill(-1e9);

  const vA = new THREE.Vector3();
  const vB = new THREE.Vector3();
  const vC = new THREE.Vector3();

  for (const mesh of meshes) {
    const geom = mesh.geometry;
    const pos = geom.attributes.position;
    if (!pos) continue;
    const idx = geom.index;
    const triCount = idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
    const mw = mesh.matrixWorld;

    for (let t = 0; t < triCount; t++) {
      const i0 = idx ? idx.getX(t * 3) : t * 3;
      const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;

      vA.fromBufferAttribute(pos, i0).applyMatrix4(mw);
      vB.fromBufferAttribute(pos, i1).applyMatrix4(mw);
      vC.fromBufferAttribute(pos, i2).applyMatrix4(mw);

      const tMinX = Math.min(vA.x, vB.x, vC.x);
      const tMaxX = Math.max(vA.x, vB.x, vC.x);
      const tMinZ = Math.min(vA.z, vB.z, vC.z);
      const tMaxZ = Math.max(vA.z, vB.z, vC.z);

      const ix0 = Math.max(0, Math.ceil((tMinX - minX) / step));
      const ix1 = Math.min(nx - 1, Math.floor((tMaxX - minX) / step));
      if (ix0 > ix1) continue;
      const iz0 = Math.max(0, Math.ceil((tMinZ - minZ) / step));
      const iz1 = Math.min(nz - 1, Math.floor((tMaxZ - minZ) / step));
      if (iz0 > iz1) continue;

      const denom = (vB.z - vC.z) * (vA.x - vC.x) + (vC.x - vB.x) * (vA.z - vC.z);
      if (Math.abs(denom) < 1e-10) continue;
      const invDenom = 1.0 / denom;

      for (let iz = iz0; iz <= iz1; iz++) {
        const pz = minZ + iz * step;
        const rowOff = iz * nx;
        for (let ix = ix0; ix <= ix1; ix++) {
          const px = minX + ix * step;
          const w0 = ((vB.z - vC.z) * (px - vC.x) + (vC.x - vB.x) * (pz - vC.z)) * invDenom;
          if (w0 < -1e-5) continue;
          const w1 = ((vC.z - vA.z) * (px - vC.x) + (vA.x - vC.x) * (pz - vC.z)) * invDenom;
          if (w1 < -1e-5) continue;
          const w2 = 1.0 - w0 - w1;
          if (w2 < -1e-5) continue;

          const y = w0 * vA.y + w1 * vB.y + w2 * vC.y;
          const cell = rowOff + ix;
          if (y > gridY[cell]) {
            gridY[cell] = y;
          }
        }
      }
    }
  }

  const edgeClearM = 4.0;
  const edgeCells = Math.ceil(edgeClearM / step);
  const edgeR2 = edgeClearM * edgeClearM;
  const minRightX = centerX + 0.10 * wX;

  function hasClearance(ix, iz, minYThresh) {
    if (ix < edgeCells || ix >= nx - edgeCells || iz < edgeCells || iz >= nz - edgeCells) {
      return false;
    }
    for (let dz = -edgeCells; dz <= edgeCells; dz++) {
      const zOff = (iz + dz) * nx;
      const dzM = dz * step;
      for (let dx = -edgeCells; dx <= edgeCells; dx++) {
        const dxM = dx * step;
        if (dxM * dxM + dzM * dzM > edgeR2) continue;
        if (gridY[zOff + ix + dx] <= minYThresh) {
          return false;
        }
      }
    }
    return true;
  }

  let best = null;
  // Pass 1: back-right quarter, >= 4 m from above-water rock edge
  // Pass 2: back-right quarter, >= 4 m from mesh edge (any height)
  // Pass 3: back-right quarter, any point on mesh
  // Pass 4: anywhere on rock above water
  for (let pass = 0; pass < 4 && best === null; pass++) {
    for (let iz = 0; iz < nz; iz++) {
      const pz = minZ + iz * step;
      if (pass < 3 && pz >= centerZ) continue;
      for (let ix = 0; ix < nx; ix++) {
        const px = minX + ix * step;
        if (pass < 3 && px <= minRightX) continue;
        const y = gridY[iz * nx + ix];
        if (y <= -1e8) continue;
        if (pass === 0 && (y <= waterZ || !hasClearance(ix, iz, waterZ))) continue;
        if (pass === 1 && !hasClearance(ix, iz, -1e8)) continue;
        if (best === null || y > best.y) {
          best = { x: px, y, z: pz };
        }
      }
    }
  }

  if (best === null) {
    best = { x: centerX + 0.15 * wX, y: Math.max(box.max.y * 0.5, waterZ + 1.0), z: centerZ - 0.15 * dZ };
  }

  // Refine around the grid peak with THREE.Raycaster and verify 4 m mesh edge clearance
  let refined = null;
  const fineStep = 0.5;
  for (let dz = -1; dz <= 1; dz++) {
    for (let dx = -1; dx <= 1; dx++) {
      const tx = best.x + dx * fineStep;
      const tz = best.z + dz * fineStep;
      if (tx <= minRightX || tz >= centerZ) continue;
      const hitY = raycastSurfaceY(meshes, tx, tz, startY);
      if (hitY === null) continue;
      if (refined === null || hitY > refined.y) {
        refined = { x: tx, y: hitY, z: tz };
      }
    }
  }

  if (refined === null) {
    const directY = raycastSurfaceY(meshes, best.x, best.z, startY);
    refined = { x: best.x, y: directY !== null ? directY : best.y, z: best.z };
  }

  return refined;
}

function findNodeByPattern(root, regex) {
  if (regex.test(root.name || '')) return root;
  for (const child of root.children) {
    const found = findNodeByPattern(child, regex);
    if (found) return found;
  }
  return null;
}

function collectSnapNodes(root, outList) {
  for (const child of root.children) {
    const name = (child.name || '').toLowerCase();
    if (name.includes('lighthouse')) {
      continue;
    }
    if (name.includes('person') || name.includes('handrail')) {
      outList.push(child);
      continue;
    }
    collectSnapNodes(child, outList);
  }
}

const statsEl = document.getElementById('stats');
const btnPhoto = document.getElementById('btn-photo');
const btnFar = document.getElementById('btn-far');
const btnDrone = document.getElementById('btn-drone');
const btnStanding = document.getElementById('btn-standing');
const btnTop = document.getElementById('btn-top');
const chkClay = document.getElementById('chk-clay');
const lblCompare = document.getElementById('lbl-compare');
const chkCompare = document.getElementById('chk-compare');
const compareOverlay = document.getElementById('compare-overlay');
const presetButtons = [btnPhoto, btnFar, btnDrone, btnStanding, btnTop];

let activeView = 'photo';

function updateCompareOverlayLayout() {
  if (!PHOTO_B64 || !compareOverlay) return;
  const aspect = Number(CONFIG.photo_aspect) > 0
    ? Number(CONFIG.photo_aspect)
    : (compareOverlay.naturalWidth > 0 && compareOverlay.naturalHeight > 0
        ? compareOverlay.naturalWidth / compareOverlay.naturalHeight
        : 1.5);
  compareOverlay.style.height = window.innerHeight + 'px';
  compareOverlay.style.width = (window.innerHeight * aspect) + 'px';
}

function setCompareVisible(visible) {
  if (!PHOTO_B64) return;
  chkCompare.checked = visible;
  compareOverlay.style.display = visible ? 'block' : 'none';
  if (visible) {
    updateCompareOverlayLayout();
  }
}

function setActiveButton(activeBtn) {
  for (const b of presetButtons) {
    b.classList.toggle('active', b === activeBtn);
  }
}

function setCameraProjection(fovDeg) {
  camera.fov = fovDeg;
  camera.near = 0.1;
  camera.far = Math.max(6000, widthM * 40);
  camera.updateProjectionMatrix();
}

function updateMaxPolarAngle() {
  const minCamY = waterZ + 0.14;
  const dist = Math.max(camera.position.distanceTo(controls.target), 0.1);
  const cosLimit = THREE.MathUtils.clamp((minCamY - controls.target.y) / dist, -0.96, 0.96);
  controls.maxPolarAngle = Math.min(Math.PI * 0.75, Math.acos(cosLimit));
}

function syncControlsAfterPreset() {
  updateMaxPolarAngle();
  const prevDamping = controls.enableDamping;
  controls.enableDamping = false;
  controls.update();
  controls.enableDamping = prevDamping;
  bgMesh.position.copy(camera.position);
  seaMesh.position.set(camera.position.x, waterZ, camera.position.z);
}

let modelLoaded = false;
let triangleCount = 0;
let rockCenter = new THREE.Vector3(0, 1.0, 0);
let rockBox = new THREE.Box3();
let rockMeshes = [];
const rockMaterialPairs = [];
const assetMaterialPairs = [];
const lhSinkDepth = 0.4;
let lhSurfaceY = 2.0;
let lhWorldAnchor = new THREE.Vector3(0, 2.0, 0);
let lhWorldBaseY = 1.6;
let lhWorldTopY = 17.8;

function applyPhotoView() {
  activeView = 'photo';
  setActiveButton(btnPhoto);

  const vfovDeg = Number(SCENE.vfov_deg);
  const vfovRad = vfovDeg * DEG;
  const tanHalfV = Math.tan(0.5 * vfovRad);

  const photoW = Number(CONFIG.photo_w);
  const photoH = Number(CONFIG.photo_h);
  const photoAspect = Number(CONFIG.photo_aspect);

  const basePx = SCENE.anchor.base_px;
  const topPx = SCENE.anchor.top_px;
  const anchorHeightM = Number(SCENE.anchor.height_m);
  const camY = Number(SCENE.camera_height_above_sea_m);

  // Normalized camera-space ray slopes for the lighthouse base and top in the photo
  const sBase = (1.0 - 2.0 * (Number(basePx[1]) / photoH)) * tanHalfV;
  const sTop = (1.0 - 2.0 * (Number(topPx[1]) / photoH)) * tanHalfV;
  const sX = (2.0 * (Number(basePx[0]) / photoW) - 1.0) * photoAspect * tanHalfV;

  const thetaBase = Math.atan(sBase);
  const thetaTop = Math.atan(sTop);
  const deltaTheta = Math.max(Math.abs(thetaTop - thetaBase), 1e-4);
  const T = Math.tan(deltaTheta);

  // Solve horizontal distance D along +Z so lighthouse's angular height matches the photo
  const lyBase = lhSurfaceY;
  const a = lyBase - camY;
  const b = lyBase + anchorHeightM - camY;
  const disc = Math.max(anchorHeightM * anchorHeightM - 4.0 * T * T * a * b, 0.0);
  const distZ = (anchorHeightM + Math.sqrt(disc)) / (2.0 * T);

  // Pitch so the lighthouse base sits at anchor.base_px[1]
  const alphaBase = Math.atan2(a, distZ);
  const pitch = alphaBase - thetaBase;

  // Depth along camera forward axis to the lighthouse base
  const zCamBase = a * Math.sin(pitch) + distZ * Math.cos(pitch);

  // Sideways shift so the lighthouse sits at anchor.base_px[0]
  const camX = lhWorldAnchor.x - sX * zCamBase;
  const camZ = lhWorldAnchor.z + distZ;

  const optDir = new THREE.Vector3(
    0.0,
    Math.sin(pitch),
    -Math.cos(pitch)
  ).normalize();

  const targetDist = Math.max(zCamBase, 10.0);
  if (controls.maxDistance < targetDist * 2.0) {
    controls.maxDistance = targetDist * 2.0;
  }

  setCameraProjection(vfovDeg);
  camera.position.set(camX, camY, camZ);
  controls.target.copy(camera.position).addScaledVector(optDir, targetDist);
  syncControlsAfterPreset();
}

function applyFarView() {
  activeView = 'far';
  setCompareVisible(false);
  setActiveButton(btnFar);
  setCameraProjection(40);
  const target = lhWorldAnchor;
  const dist = 1.0 * widthM;
  const elev = 20.0 * DEG;
  const horiz = dist * Math.cos(elev);
  const vert = dist * Math.sin(elev);
  controls.target.copy(target);
  camera.position.set(
    target.x - horiz * Math.SQRT1_2,
    target.y + vert,
    target.z + horiz * Math.SQRT1_2
  );
  syncControlsAfterPreset();
}

function applyDroneView() {
  activeView = 'drone';
  setCompareVisible(false);
  setActiveButton(btnDrone);
  setCameraProjection(40);
  const target = lhWorldAnchor;
  const dist = 0.6 * widthM;
  const elev = 42.0 * DEG;
  const horiz = dist * Math.cos(elev);
  const vert = dist * Math.sin(elev);
  controls.target.copy(target);
  camera.position.set(
    target.x - horiz * 0.62,
    target.y + vert,
    target.z + horiz * 0.78
  );
  syncControlsAfterPreset();
}

function applyStandingView() {
  activeView = 'standing';
  setCompareVisible(false);
  setActiveButton(btnStanding);
  setCameraProjection(40);

  const swX = -Math.SQRT1_2;
  const swZ = Math.SQRT1_2;
  const startY = rockBox.max.y + 50.0;

  let standX = lhWorldAnchor.x + swX * 12.0;
  let standZ = lhWorldAnchor.z + swZ * 12.0;
  let hitY = null;
  let fallbackHit = null;

  for (let d = 12.0; d >= 2.0; d -= 2.0) {
    const tx = lhWorldAnchor.x + swX * d;
    const tz = lhWorldAnchor.z + swZ * d;
    const y = raycastSurfaceY(rockMeshes, tx, tz, startY);
    if (y !== null) {
      if (fallbackHit === null) {
        fallbackHit = { x: tx, z: tz, y };
      }
      if (y >= waterZ) {
        standX = tx;
        standZ = tz;
        hitY = y;
        break;
      }
    }
  }

  if (hitY === null) {
    if (fallbackHit !== null) {
      standX = fallbackHit.x;
      standZ = fallbackHit.z;
      hitY = Math.max(fallbackHit.y, waterZ);
    } else {
      standX = lhWorldAnchor.x + swX * 4.0;
      standZ = lhWorldAnchor.z + swZ * 4.0;
      hitY = Math.max(lhSurfaceY, waterZ);
    }
  }

  camera.position.set(standX, hitY + 1.7, standZ);
  controls.target.set(lhWorldAnchor.x, lhWorldBaseY + 2.0, lhWorldAnchor.z);
  syncControlsAfterPreset();
}

function applyTopView() {
  activeView = 'top';
  setCompareVisible(false);
  setActiveButton(btnTop);
  setCameraProjection(40);
  controls.target.copy(lhWorldAnchor);
  camera.position.set(
    lhWorldAnchor.x,
    lhWorldAnchor.y + 1.55 * widthM,
    lhWorldAnchor.z + 0.008 * widthM
  );
  syncControlsAfterPreset();
}

btnPhoto.addEventListener('click', applyPhotoView);
btnFar.addEventListener('click', applyFarView);
btnDrone.addEventListener('click', applyDroneView);
btnStanding.addEventListener('click', applyStandingView);
btnTop.addEventListener('click', applyTopView);

chkClay.addEventListener('change', () => {
  const useClay = chkClay.checked;
  for (const pair of rockMaterialPairs) {
    pair.mesh.material = useClay ? pair.clayMat : pair.rockMat;
  }
  for (const pair of assetMaterialPairs) {
    pair.mesh.material = useClay ? pair.clayMat : pair.origMat;
  }
});

if (PHOTO_B64) {
  lblCompare.style.display = 'inline-flex';
  compareOverlay.onload = updateCompareOverlayLayout;
  compareOverlay.src = 'data:image/jpeg;base64,' + PHOTO_B64;
  chkCompare.addEventListener('change', () => {
    if (chkCompare.checked) {
      if (activeView !== 'photo') {
        applyPhotoView();
      }
      setCompareVisible(true);
    } else {
      setCompareVisible(false);
    }
  });
}

async function init() {
  const maxAniso = renderer.capabilities.getMaxAnisotropy();
  const glbBuffer = decodeBase64ToArrayBuffer(GLB_B64);
  const loader = new GLTFLoader();

  const gltf = await new Promise((resolve, reject) => {
    loader.parse(glbBuffer, '', resolve, reject);
  });

  const rockRoot = gltf.scene;
  const rockGroup = new THREE.Group();
  rockGroup.name = 'RockGroup';
  rockGroup.add(rockRoot);

  // Rotate about Y first if --front-deg is set
  rockRoot.rotation.y = frontDeg * DEG;
  rockGroup.updateMatrixWorld(true);

  // Uniform scale so horizontal width seen from the front (+X/-X) equals widthM
  const rawBox = new THREE.Box3().setFromObject(rockGroup);
  const rawWidth = rawBox.max.x - rawBox.min.x;
  const scaleFactor = widthM / Math.max(rawWidth, 1e-6);
  rockGroup.scale.setScalar(scaleFactor);
  rockGroup.updateMatrixWorld(true);

  // Translate so lowest point sits at y = -3, centred in x (and z), front edge toward +z
  const scaledBox = new THREE.Box3().setFromObject(rockGroup);
  rockGroup.position.set(
    -0.5 * (scaledBox.min.x + scaledBox.max.x),
    -3.0 - scaledBox.min.y,
    -0.5 * (scaledBox.min.z + scaledBox.max.z)
  );
  rockGroup.updateMatrixWorld(true);

  const processedMaterials = new Map();
  triangleCount = 0;

  rockRoot.traverse((obj) => {
    if (!obj.isMesh) return;
    rockMeshes.push(obj);

    const geom = obj.geometry;
    triangleCount += geom.index
      ? Math.round(geom.index.count / 3)
      : Math.round(geom.attributes.position.count / 3);

    const origMat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
    let mats = processedMaterials.get(origMat);
    if (!mats) {
      mats = configureRockMaterial(origMat, maxAniso);
      processedMaterials.set(origMat, mats);
    }

    obj.material = mats.rockMat;
    obj.castShadow = true;
    obj.receiveShadow = true;
    rockMaterialPairs.push({ mesh: obj, rockMat: mats.rockMat, clayMat: mats.clayMat });
  });

  scene.add(rockGroup);
  rockGroup.updateMatrixWorld(true);

  rockBox.setFromObject(rockGroup);
  const centerXZ = new THREE.Vector3();
  rockBox.getCenter(centerXZ);
  const visibleMinY = Math.max(rockBox.min.y, waterZ);
  const targetY = visibleMinY + Math.max(rockBox.max.y - visibleMinY, 0.3) / 3.0;
  rockCenter.set(centerXZ.x, targetY, centerXZ.z);

  // Find lighthouse spot in back-right quarter (>= 4 m from mesh edge)
  const lhSpot = findLighthouseSpotOnRock(rockMeshes, rockBox);
  lhSurfaceY = lhSpot.y;
  lhWorldAnchor.set(lhSpot.x, lhSurfaceY, lhSpot.z);
  lhWorldBaseY = lhSurfaceY - lhSinkDepth;
  lhWorldTopY = lhWorldBaseY + Number(SCENE.anchor.height_m || 16.2);

  const shadowBox = rockBox.clone();
  const assetClayMat = new THREE.MeshStandardMaterial({
    color: 0xb2b6bc,
    roughness: 0.88,
    metalness: 0.0
  });

  if (ASSETS_B64) {
    const assetsBuffer = decodeBase64ToArrayBuffer(ASSETS_B64);
    const assetsGltf = await new Promise((resolve, reject) => {
      loader.parse(assetsBuffer, '', resolve, reject);
    });

    const assetsRoot = assetsGltf.scene;
    assetsRoot.updateMatrixWorld(true);

    let lhBaseCenterX = -0.7;
    let lhBaseCenterZ = 3.0;
    let lhLocalBaseY = 10.2;
    const lhNode = findNodeByPattern(assetsRoot, /lighthouse/i);
    if (lhNode) {
      const lhLocalBox = new THREE.Box3().setFromObject(lhNode);
      if (!lhLocalBox.isEmpty()) {
        lhBaseCenterX = 0.5 * (lhLocalBox.min.x + lhLocalBox.max.x);
        lhBaseCenterZ = 0.5 * (lhLocalBox.min.z + lhLocalBox.max.z);
        lhLocalBaseY = lhLocalBox.min.y;
      }
    }

    assetsRoot.position.set(
      lhSpot.x - lhBaseCenterX,
      (lhSurfaceY - lhSinkDepth) - lhLocalBaseY,
      lhSpot.z - lhBaseCenterZ
    );
    assetsRoot.updateMatrixWorld(true);

    const snapStartY = rockBox.max.y + 50.0;
    const snapNodes = [];
    collectSnapNodes(assetsRoot, snapNodes);
    for (const node of snapNodes) {
      node.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(node);
      if (box.isEmpty()) continue;
      const cx = 0.5 * (box.min.x + box.max.x);
      const cz = 0.5 * (box.min.z + box.max.z);
      const hitY = raycastSurfaceY(rockMeshes, cx, cz, snapStartY);
      if (hitY !== null) {
        const deltaY = (hitY - 0.03) - box.min.y;
        const worldPos = new THREE.Vector3();
        node.getWorldPosition(worldPos);
        worldPos.y += deltaY;
        if (node.parent) {
          node.parent.worldToLocal(worldPos);
        }
        node.position.copy(worldPos);
        node.updateMatrixWorld(true);
      }
    }

    assetsRoot.traverse((obj) => {
      if (!obj.isMesh) return;
      const geom = obj.geometry;
      triangleCount += geom.index
        ? Math.round(geom.index.count / 3)
        : Math.round(geom.attributes.position.count / 3);

      obj.castShadow = true;
      obj.receiveShadow = true;

      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const m of mats) {
        if (m && m.map) m.map.anisotropy = maxAniso;
      }
      assetMaterialPairs.push({
        mesh: obj,
        origMat: obj.material,
        clayMat: assetClayMat
      });
    });

    scene.add(assetsRoot);
    assetsRoot.updateMatrixWorld(true);

    let lhBaseRadius = 2.4;
    if (lhNode) {
      const lhWorldBox = new THREE.Box3().setFromObject(lhNode);
      if (!lhWorldBox.isEmpty()) {
        lhWorldAnchor.set(
          0.5 * (lhWorldBox.min.x + lhWorldBox.max.x),
          lhWorldBox.min.y,
          0.5 * (lhWorldBox.min.z + lhWorldBox.max.z)
        );
        lhWorldBaseY = lhWorldBox.min.y;
        lhWorldTopY = lhWorldBox.max.y;

        const vTmp = new THREE.Vector3();
        let maxR2 = 0.0;
        lhNode.traverse((obj) => {
          if (!obj.isMesh || !obj.geometry || !obj.geometry.attributes.position) return;
          const pos = obj.geometry.attributes.position;
          for (let i = 0; i < pos.count; i++) {
            vTmp.fromBufferAttribute(pos, i).applyMatrix4(obj.matrixWorld);
            if (vTmp.y <= lhWorldBaseY + 1.5) {
              const dx = vTmp.x - lhWorldAnchor.x;
              const dz = vTmp.z - lhWorldAnchor.z;
              const r2 = dx * dx + dz * dz;
              if (r2 > maxR2) maxR2 = r2;
            }
          }
        });
        if (maxR2 > 0.04) {
          lhBaseRadius = Math.sqrt(maxR2);
        } else {
          const sx = lhWorldBox.max.x - lhWorldBox.min.x;
          const sz = lhWorldBox.max.z - lhWorldBox.min.z;
          lhBaseRadius = 0.5 * Math.max(sx, sz);
        }
      }
    }

    const plinthHeight = 0.6;
    const plinthRadius = lhBaseRadius + 0.35;
    const plinthGeo = new THREE.CylinderGeometry(plinthRadius, plinthRadius, plinthHeight, 32);
    const plinthMat = new THREE.MeshStandardMaterial({
      color: 0x3a3c40,
      roughness: 0.92,
      metalness: 0.0
    });
    const plinthMesh = new THREE.Mesh(plinthGeo, plinthMat);
    plinthMesh.name = 'LighthousePlinth';
    plinthMesh.position.set(
      lhWorldAnchor.x,
      lhWorldBaseY - 0.15,
      lhWorldAnchor.z
    );
    plinthMesh.castShadow = true;
    plinthMesh.receiveShadow = true;
    scene.add(plinthMesh);
    plinthMesh.updateMatrixWorld(true);

    triangleCount += plinthGeo.index
      ? Math.round(plinthGeo.index.count / 3)
      : Math.round(plinthGeo.attributes.position.count / 3);
    assetMaterialPairs.push({
      mesh: plinthMesh,
      origMat: plinthMat,
      clayMat: assetClayMat
    });

    const assetsBox = new THREE.Box3().setFromObject(assetsRoot);
    if (!assetsBox.isEmpty()) {
      shadowBox.union(assetsBox);
    }
    shadowBox.union(new THREE.Box3().setFromObject(plinthMesh));
  }

  viewerState.lhSpot = { x: lhWorldAnchor.x, y: lhSurfaceY, z: lhWorldAnchor.z };

  fitShadowCameraToBox(sunLight, shadowBox, sunDir);
  applyPhotoView();

  modelLoaded = true;
  statsEl.textContent = triangleCount.toLocaleString() + ' tris · -- fps';
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  updateCompareOverlayLayout();
});

let frameCount = 0;
let fpsLastTime = performance.now();
let currentFps = 0;

function animate(now) {
  requestAnimationFrame(animate);

  uTime.value = now * 0.001;

  updateMaxPolarAngle();
  controls.update();

  const minCamY = waterZ + 0.14;
  if (camera.position.y < minCamY) {
    camera.position.y = minCamY;
    camera.lookAt(controls.target);
  }

  bgMesh.position.copy(camera.position);
  seaMesh.position.set(camera.position.x, waterZ, camera.position.z);

  renderer.render(scene, camera);

  if (modelLoaded && !viewerState.ready) {
    viewerState.ready = true;
  }

  frameCount++;
  const elapsed = now - fpsLastTime;
  if (elapsed >= 500) {
    currentFps = Math.round((frameCount * 1000) / elapsed);
    frameCount = 0;
    fpsLastTime = now;
    if (modelLoaded) {
      statsEl.textContent = triangleCount.toLocaleString() + ' tris · ' + currentFps + ' fps';
    }
  }
}

init().catch((err) => {
  console.error(err);
  statsEl.textContent = 'Error: ' + (err && err.message ? err.message : String(err));
});

requestAnimationFrame(animate);
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a self-contained Three.js HTML viewer for a textured 3D rock mesh."
    )
    parser.add_argument("--work", required=True, help="Work folder containing model.glb, photo.png, scene.json.")
    parser.add_argument(
        "--width-m",
        type=float,
        default=80.0,
        help="Target horizontal width of the rock seen from the front in metres (default: 80).",
    )
    parser.add_argument(
        "--front-deg",
        type=float,
        default=0.0,
        help="Optional Y-axis rotation in degrees applied before scaling/placement (default: 0).",
    )
    parser.add_argument(
        "--assets",
        default=None,
        help="Optional path to assets .glb (default: <work>/assets.glb if it exists).",
    )
    args = parser.parse_args()

    work = Path(args.work)
    if not work.is_dir():
        raise FileNotFoundError(f"Work folder not found: {work}")

    model_path = work / "model.glb"
    scene_path = work / "scene.json"
    photo_path = work / "photo.png"

    for name, path in (("model.glb", model_path), ("scene.json", scene_path), ("photo.png", photo_path)):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required input ({name}): {path}")

    if args.assets is not None:
        assets_path: Path | None = Path(args.assets)
        if not assets_path.is_file():
            raise FileNotFoundError(f"Assets file not found: {assets_path}")
    else:
        default_assets = work / "assets.glb"
        assets_path = default_assets if default_assets.is_file() else None

    scene_cfg = json.loads(scene_path.read_text(encoding="utf-8"))
    for key in ("vfov_deg", "anchor", "camera_height_above_sea_m"):
        if key not in scene_cfg:
            raise KeyError(f"scene.json is missing required key: {key}")
    anchor = scene_cfg["anchor"]
    for key in ("base_px", "top_px", "height_m"):
        if key not in anchor:
            raise KeyError(f"scene.json anchor is missing required key: {key}")

    print(f"Loading and shrinking {model_path}...")
    raw_glb = model_path.read_bytes()
    shrunk_glb, bounds = reencode_glb_textures(raw_glb)

    bmin = bounds["min"]
    bmax = bounds["max"]
    bext = bounds["extents"]
    print(f"GLB size: {fmt_size(len(raw_glb))} -> {fmt_size(len(shrunk_glb))}")
    print(
        f"Mesh geometry: {bounds['vertices']:,} vertices, {bounds['triangles']:,} triangles"
    )
    print("Mesh bounding box (model space):")
    print(f"  min     = ({bmin[0]:.4f}, {bmin[1]:.4f}, {bmin[2]:.4f})")
    print(f"  max     = ({bmax[0]:.4f}, {bmax[1]:.4f}, {bmax[2]:.4f})")
    print(f"  extents = ({bext[0]:.4f}, {bext[1]:.4f}, {bext[2]:.4f})  [X=width, Y=height, Z=depth]")
    print("  up axis = +Y (glTF standard Y-up)")

    print(f"Encoding compare photo JPEG (max 960 wide) from {photo_path}...")
    with Image.open(photo_path) as photo_img:
        photo_bytes, photo_w, photo_h, photo_aspect = build_compare_photo(
            photo_img, target_width=960, quality=85
        )
    print(
        f"Photo: {photo_w}x{photo_h} (aspect={photo_aspect:.4f}), "
        f"vfov={float(scene_cfg['vfov_deg']):.2f} deg, "
        f"cam_h={float(scene_cfg['camera_height_above_sea_m']):.2f} m, "
        f"anchor base_px={anchor['base_px']}, top_px={anchor['top_px']}, height_m={float(anchor['height_m']):.2f}"
    )
    print(f"Placement options: width_m={args.width_m:.2f} m, front_deg={args.front_deg:.2f} deg")

    assets_bytes = b""
    if assets_path is not None:
        print(f"Embedding assets GLB from {assets_path}...")
        assets_bytes = assets_path.read_bytes()
    else:
        print("No assets.glb found; viewer will display rock only")

    config_payload = {
        "width_m": float(args.width_m),
        "front_deg": float(args.front_deg),
        "photo_w": int(photo_w),
        "photo_h": int(photo_h),
        "photo_aspect": float(photo_aspect),
        "scene": {
            "vfov_deg": float(scene_cfg["vfov_deg"]),
            "camera_height_above_sea_m": float(scene_cfg["camera_height_above_sea_m"]),
            "anchor": {
                "base_px": [float(anchor["base_px"][0]), float(anchor["base_px"][1])],
                "top_px": [float(anchor["top_px"][0]), float(anchor["top_px"][1])],
                "height_m": float(anchor["height_m"]),
            },
        },
    }

    glb_b64 = base64.b64encode(shrunk_glb).decode("ascii")
    assets_b64 = base64.b64encode(assets_bytes).decode("ascii") if assets_bytes else ""
    photo_b64 = base64.b64encode(photo_bytes).decode("ascii")

    html = (
        HTML_TEMPLATE
        .replace("__CONFIG_JSON__", json.dumps(config_payload))
        .replace("__GLB_B64__", glb_b64)
        .replace("__ASSETS_B64__", assets_b64)
        .replace("__PHOTO_B64__", photo_b64)
    )

    out_path = work / "viewer.html"
    html_bytes = html.encode("utf-8")
    out_path.write_bytes(html_bytes)

    print("Embedded part sizes:")
    print(f"  model.glb    : raw {fmt_size(len(shrunk_glb))} | base64 {fmt_size(len(glb_b64))}")
    if assets_bytes:
        print(f"  assets.glb   : raw {fmt_size(len(assets_bytes))} | base64 {fmt_size(len(assets_b64))}")
    print(f"  photo.jpg    : raw {fmt_size(len(photo_bytes))} | base64 {fmt_size(len(photo_b64))}")
    print(f"Wrote {out_path}: {fmt_size(len(html_bytes))}")


if __name__ == "__main__":
    main()
