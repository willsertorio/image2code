#!/usr/bin/env python3
"""Build a self-contained Three.js HTML viewer for single or multi-piece textured 3D rock meshes."""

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


def read_index_accessor(gltf: dict[str, Any], bin_chunk: bytes, acc_idx: int) -> np.ndarray:
    """Read a scalar index accessor into a 1D int32 numpy array."""
    acc = gltf["accessors"][acc_idx]
    comp_type = int(acc.get("componentType", 0))
    dtype_map = {5121: ("<u1", 1), 5123: ("<u2", 2), 5125: ("<u4", 4)}
    if comp_type not in dtype_map or acc.get("type") != "SCALAR":
        raise ValueError(
            f"Unsupported index accessor format: componentType={comp_type}, type={acc.get('type')}"
        )
    dtype_str, elem_size = dtype_map[comp_type]
    count = int(acc["count"])
    if count == 0:
        return np.zeros((0,), dtype=np.int32)

    bv = gltf["bufferViews"][int(acc["bufferView"])]
    base_offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", elem_size))
    if stride == elem_size:
        return np.frombuffer(bin_chunk, dtype=dtype_str, count=count, offset=base_offset).astype(
            np.int32, copy=False
        )

    span = (count - 1) * stride + elem_size
    raw = np.frombuffer(bin_chunk, dtype=np.uint8, count=span, offset=base_offset)
    strided = np.lib.stride_tricks.as_strided(raw, shape=(count, elem_size), strides=(stride, 1))
    return np.ascontiguousarray(strided).view(dtype_str).reshape((count,)).astype(np.int32)


def extract_glb_geometry(
    gltf: dict[str, Any], bin_chunk: bytes, name_filter: str | None = None
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract world-transformed vertices (N, 3) float64, triangle indices (M, 3) int32, and bounds."""
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])

    mesh_instances: list[tuple[int, np.ndarray]] = []

    def visit_node(node_idx: int, parent_mat: np.ndarray, matched: bool) -> None:
        node = nodes[node_idx]
        world_mat = parent_mat @ node_local_matrix(node)
        node_name = str(node.get("name", "")).lower()
        now_matched = matched or (name_filter is None) or (name_filter.lower() in node_name)
        if "mesh" in node and now_matched:
            mesh_instances.append((int(node["mesh"]), world_mat))
        for child_idx in node.get("children", []):
            visit_node(int(child_idx), world_mat, now_matched)

    scenes = gltf.get("scenes", [])
    if scenes:
        scene_idx = int(gltf.get("scene", 0))
        root_nodes = scenes[scene_idx].get("nodes", [])
        for r_idx in root_nodes:
            visit_node(int(r_idx), np.eye(4, dtype=np.float64), name_filter is None)
    elif nodes:
        child_set = {int(c) for n in nodes for c in n.get("children", [])}
        for i in range(len(nodes)):
            if i not in child_set:
                visit_node(i, np.eye(4, dtype=np.float64), name_filter is None)
    elif name_filter is None:
        for i in range(len(meshes)):
            mesh_instances.append((i, np.eye(4, dtype=np.float64)))

    if not mesh_instances:
        raise ValueError(
            f"GLB contains no matching mesh instances (filter={name_filter!r})"
        )

    pos_cache: dict[int, np.ndarray] = {}
    idx_cache: dict[int, np.ndarray] = {}
    vert_parts: list[np.ndarray] = []
    tri_parts: list[np.ndarray] = []
    vert_offset = 0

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

            world_verts = verts.astype(np.float64) @ rot_scale + trans
            vert_parts.append(world_verts)

            mode = int(prim.get("mode", 4))
            if mode == 4:
                if "indices" in prim:
                    idx_acc = int(prim["indices"])
                    if idx_acc not in idx_cache:
                        idx_cache[idx_acc] = read_index_accessor(gltf, bin_chunk, idx_acc)
                    raw_idx = idx_cache[idx_acc]
                    n_tris = len(raw_idx) // 3
                    if n_tris > 0:
                        tri_parts.append(raw_idx[: n_tris * 3].reshape((n_tris, 3)) + vert_offset)
                else:
                    n_tris = len(verts) // 3
                    if n_tris > 0:
                        tri_parts.append(
                            np.arange(n_tris * 3, dtype=np.int32).reshape((n_tris, 3)) + vert_offset
                        )

            vert_offset += len(verts)

    if not vert_parts:
        raise ValueError("Could not extract vertex positions from GLB")

    all_verts = np.concatenate(vert_parts, axis=0)
    all_tris = np.concatenate(tri_parts, axis=0) if tri_parts else np.zeros((0, 3), dtype=np.int32)
    min_xyz = all_verts.min(axis=0)
    max_xyz = all_verts.max(axis=0)
    extents = max_xyz - min_xyz
    bounds = {
        "min": min_xyz.tolist(),
        "max": max_xyz.tolist(),
        "extents": extents.tolist(),
        "vertices": int(len(all_verts)),
        "triangles": int(len(all_tris)),
    }
    return all_verts, all_tris, bounds


def rotate_verts_y(verts: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Rotate (N, 3) vertices around the +Y axis by yaw_deg (matching Three.js rotation.y)."""
    if abs(yaw_deg) < 1e-12:
        return verts
    rad = math.radians(yaw_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    out = np.empty_like(verts)
    out[:, 0] = verts[:, 0] * c + verts[:, 2] * s
    out[:, 1] = verts[:, 1]
    out[:, 2] = -verts[:, 0] * s + verts[:, 2] * c
    return out


def raycast_triangles(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    verts: np.ndarray,
    tris: np.ndarray,
    front_only: bool = True,
) -> float | None:
    """Vectorized Moller-Trumbore ray-triangle intersection returning closest positive t or None."""
    if len(tris) == 0:
        return None
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    pvec = np.cross(ray_dir[None, :], e2)
    det = np.einsum("ij,ij->i", e1, pvec)
    if front_only:
        mask = det > 1e-9
    else:
        mask = np.abs(det) > 1e-9
    if not np.any(mask):
        return None

    inv_det = 1.0 / det[mask]
    tvec = ray_origin[None, :] - v0[mask]
    u = np.einsum("ij,ij->i", tvec, pvec[mask]) * inv_det
    u_ok = (u >= -1e-6) & (u <= 1.0 + 1e-6)
    if not np.any(u_ok):
        return None

    e1_m = e1[mask][u_ok]
    e2_m = e2[mask][u_ok]
    tvec_m = tvec[u_ok]
    inv_det_m = inv_det[u_ok]
    u_m = u[u_ok]

    qvec = np.cross(tvec_m, e1_m)
    v = np.einsum("j,ij->i", ray_dir, qvec) * inv_det_m
    v_ok = (v >= -1e-6) & (u_m + v <= 1.0 + 1e-6)
    if not np.any(v_ok):
        return None

    t = np.einsum("ij,ij->i", e2_m[v_ok], qvec[v_ok]) * inv_det_m[v_ok]
    pos_t = t[t > 1e-4]
    if len(pos_t) == 0:
        return None
    return float(pos_t.min())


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
            elif (
                "rough" in name
                or "metal" in name
                or "orm" in name
                or "arm" in name
                or "ao" in name
                or "occ" in name
            ):
                result[img_idx] = "metallicRoughness"
            else:
                result[img_idx] = "baseColor"
    return result


def reencode_glb_textures(
    raw_glb: bytes, label: str = ""
) -> tuple[bytes, np.ndarray, np.ndarray, dict[str, Any]]:
    """Parse GLB, extract geometry, re-encode embedded textures to JPEG, and repack GLB."""
    gltf, bin_chunk = parse_glb(raw_glb)
    verts, tris, bounds = extract_glb_geometry(gltf, bin_chunk)

    images = gltf.get("images", [])
    buffer_views = gltf.setdefault("bufferViews", [])
    buffers = gltf.get("buffers", [])
    if not buffers:
        raise ValueError("GLB has no buffers")

    for bv_idx, bv in enumerate(buffer_views):
        if int(bv.get("buffer", 0)) != 0:
            raise ValueError(f"bufferView {bv_idx} references external buffer {bv.get('buffer')}")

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
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}Re-encoding {len(images)} embedded GLB texture(s):")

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
            f"  {prefix}image[{img_idx}] ({role}): {orig_w}x{orig_h} -> {new_w}x{new_h}, "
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
    return packed, verts, tris, bounds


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


def camera_basis(pitch_up_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (right, up, forward) unit basis vectors for the photographer's camera."""
    pitch = math.radians(pitch_up_deg)
    cp = math.cos(pitch)
    sp = math.sin(pitch)
    right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    up = np.array([0.0, cp, sp], dtype=np.float64)
    fwd = np.array([0.0, sp, -cp], dtype=np.float64)
    return right, up, fwd


def project_world_to_pixel(
    point: np.ndarray,
    cam_pos: np.ndarray,
    pitch_up_deg: float,
    vfov_deg: float,
    photo_w: int,
    photo_h: int,
) -> tuple[float, float, float]:
    """Project a 3D world point to photo pixel coordinates (px, py, depth_along_axis)."""
    right, up, fwd = camera_basis(pitch_up_deg)
    tan_half_v = math.tan(0.5 * math.radians(vfov_deg))
    aspect = float(photo_w) / float(max(photo_h, 1))
    tan_half_h = aspect * tan_half_v

    rel = point - cam_pos
    x_cam = float(np.dot(rel, right))
    y_cam = float(np.dot(rel, up))
    depth = float(np.dot(rel, fwd))
    if depth <= 1e-6:
        return (float("nan"), float("nan"), depth)
    ndc_x = x_cam / (depth * tan_half_h)
    ndc_y = y_cam / (depth * tan_half_v)
    px = (ndc_x + 1.0) * 0.5 * photo_w
    py = (1.0 - ndc_y) * 0.5 * photo_h
    return (px, py, depth)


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
const PIECE_FILES_B64 = __PIECE_FILES_B64_JSON__;
const GLB_B64 = "__GLB_B64__";
const ASSETS_B64 = "__ASSETS_B64__";
const PHOTO_B64 = "__PHOTO_B64__";

const SCENE = CONFIG.scene;
const MULTI_PIECE = Boolean(CONFIG.multi_piece);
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
controls.maxDistance = Math.max(3.0 * widthM, 600.0);
controls.maxPolarAngle = Math.PI - 0.02;

const viewerState = {
  scene,
  camera,
  renderer,
  controls,
  ready: false,
  pieces: []
};
window.__viewer = viewerState;

// Low warm sun: elevation 9 deg, azimuth 55 deg left of viewing direction and behind camera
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
sunLight.shadow.normalBias = Math.max(0.02, widthM * 0.0005);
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

  // Warm horizon in the viewing direction (-Z -> az = 0)
  float az = atan(d.x, -d.z);
  float warmAz = 0.0;
  float w = pow(0.5 + 0.5 * cos(az - warmAz), 3.0);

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

  const baseRough = (typeof mat.roughness === 'number' && !Number.isNaN(mat.roughness))
    ? mat.roughness
    : 1.0;
  mat.roughness = Math.max(baseRough, 0.8);
  mat.metalness = 0.0;
  mat.metalnessMap = null;
  mat.envMapIntensity = 0.6;

  mat.customProgramCacheKey = () => 'mesh-rock-v2';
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
        roughnessFactor = max(roughnessFactor, 0.8);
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
  const span = Math.max(size.x, size.z, widthM);

  light.shadow.normalBias = Math.max(0.02, span * 0.00045);
  light.position.copy(center).addScaledVector(direction, Math.max(radius * 2.5, span * 1.5));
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

function photoCameraBasis() {
  const pitchRad = Number(SCENE.pitch_up_deg || 0.0) * DEG;
  const cp = Math.cos(pitchRad);
  const sp = Math.sin(pitchRad);
  const camY = Number(SCENE.camera_height_above_sea_m);
  const tanHalfV = Math.tan(0.5 * Number(SCENE.vfov_deg) * DEG);
  const tanHalfH = Number(CONFIG.photo_aspect) * tanHalfV;
  return {
    camPos: new THREE.Vector3(0, camY, 0),
    right: new THREE.Vector3(1, 0, 0),
    up: new THREE.Vector3(0, cp, sp),
    fwd: new THREE.Vector3(0, sp, -cp),
    pitchRad,
    tanHalfV,
    tanHalfH
  };
}

function photoRayAtFraction(u, v) {
  const b = photoCameraBasis();
  const ndcX = 2.0 * u - 1.0;
  const ndcY = 1.0 - 2.0 * v;
  const dirPerDepth = new THREE.Vector3()
    .addScaledVector(b.right, ndcX * b.tanHalfH)
    .addScaledVector(b.up, ndcY * b.tanHalfV)
    .add(b.fwd);
  return {
    origin: b.camPos,
    dirPerDepth,
    dir: dirPerDepth.clone().normalize()
  };
}

function projectWorldToPhotoPixel(worldPt) {
  const b = photoCameraBasis();
  const rel = worldPt.clone().sub(b.camPos);
  const xCam = rel.dot(b.right);
  const yCam = rel.dot(b.up);
  const depth = rel.dot(b.fwd);
  if (depth <= 1e-6) {
    return { x: NaN, y: NaN, depth };
  }
  const ndcX = xCam / (depth * b.tanHalfH);
  const ndcY = yCam / (depth * b.tanHalfV);
  return {
    x: (ndcX + 1.0) * 0.5 * Number(CONFIG.photo_w),
    y: (1.0 - ndcY) * 0.5 * Number(CONFIG.photo_h),
    depth
  };
}

function findLighthouseSpotSingleModel(meshes, box) {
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
let sceneSpan = widthM;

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
  camera.far = Math.max(6000, sceneSpan * 40);
  camera.updateProjectionMatrix();
}

function getMinCameraY() {
  return Math.min(waterZ + 0.14, Number(SCENE.camera_height_above_sea_m));
}

function updateMaxPolarAngle() {
  const minCamY = getMinCameraY();
  const dist = Math.max(camera.position.distanceTo(controls.target), 0.1);
  const curCos = THREE.MathUtils.clamp((camera.position.y - controls.target.y) / dist, -0.999, 0.999);
  const curPhi = Math.acos(curCos);
  const limCos = THREE.MathUtils.clamp((minCamY - controls.target.y) / dist, -0.999, 0.999);
  const limPhi = Math.acos(limCos);
  controls.maxPolarAngle = Math.min(Math.PI - 0.02, Math.max(limPhi, curPhi));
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
const lhSinkDepth = 0.3;
let lhSurfaceY = 2.0;
let lhWorldAnchor = new THREE.Vector3(0, 2.0, -50.0);
let lhWorldBaseY = 1.7;
let lhWorldTopY = 17.9;
let photoCameraOrigin = new THREE.Vector3(0, Number(SCENE.camera_height_above_sea_m), 0);

function applyPhotoView() {
  activeView = 'photo';
  setActiveButton(btnPhoto);

  const vfovDeg = Number(SCENE.vfov_deg);
  if (MULTI_PIECE) {
    const camY = Number(SCENE.camera_height_above_sea_m);
    const pitchRad = Number(SCENE.pitch_up_deg || 0.0) * DEG;
    const optDir = new THREE.Vector3(0.0, Math.sin(pitchRad), -Math.cos(pitchRad)).normalize();

    setCameraProjection(vfovDeg);
    camera.position.set(0.0, camY, 0.0);
    camera.rotation.set(pitchRad, 0.0, 0.0, 'XYZ');
    controls.target.copy(camera.position).addScaledVector(optDir, 60.0);
    photoCameraOrigin.copy(camera.position);
    syncControlsAfterPreset();
    return;
  }

  // Fallback single-model.glb Photo view
  const vfovRad = vfovDeg * DEG;
  const tanHalfV = Math.tan(0.5 * vfovRad);

  const photoW = Number(CONFIG.photo_w);
  const photoH = Number(CONFIG.photo_h);
  const photoAspect = Number(CONFIG.photo_aspect);

  const basePx = SCENE.anchor.base_px;
  const topPx = SCENE.anchor.top_px;
  const anchorHeightM = Number(SCENE.anchor.height_m);
  const camY = Number(SCENE.camera_height_above_sea_m);

  const sBase = (1.0 - 2.0 * (Number(basePx[1]) / photoH)) * tanHalfV;
  const sTop = (1.0 - 2.0 * (Number(topPx[1]) / photoH)) * tanHalfV;
  const sX = (2.0 * (Number(basePx[0]) / photoW) - 1.0) * photoAspect * tanHalfV;

  const thetaBase = Math.atan(sBase);
  const thetaTop = Math.atan(sTop);
  const deltaTheta = Math.max(Math.abs(thetaTop - thetaBase), 1e-4);
  const T = Math.tan(deltaTheta);

  const lyBase = lhSurfaceY;
  const a = lyBase - camY;
  const b = lyBase + anchorHeightM - camY;
  const disc = Math.max(anchorHeightM * anchorHeightM - 4.0 * T * T * a * b, 0.0);
  const distZ = (anchorHeightM + Math.sqrt(disc)) / (2.0 * T);

  const alphaBase = Math.atan2(a, distZ);
  const pitch = alphaBase - thetaBase;
  const zCamBase = a * Math.sin(pitch) + distZ * Math.cos(pitch);

  const camX = lhWorldAnchor.x - sX * zCamBase;
  const camZ = lhWorldAnchor.z + distZ;

  const optDir = new THREE.Vector3(0.0, Math.sin(pitch), -Math.cos(pitch)).normalize();

  setCameraProjection(vfovDeg);
  camera.position.set(camX, camY, camZ);
  camera.rotation.set(pitch, 0.0, 0.0, 'XYZ');
  controls.target.copy(camera.position).addScaledVector(optDir, 60.0);
  photoCameraOrigin.copy(camera.position);
  syncControlsAfterPreset();
}

function applyFarView() {
  activeView = 'far';
  setCompareVisible(false);
  setActiveButton(btnFar);
  setCameraProjection(40);
  const target = lhWorldAnchor;
  const dist = 140.0;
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
  const dist = 80.0;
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

  let dirX = photoCameraOrigin.x - lhWorldAnchor.x;
  let dirZ = photoCameraOrigin.z - lhWorldAnchor.z;
  const horizLen = Math.hypot(dirX, dirZ);
  if (horizLen > 1e-4) {
    dirX /= horizLen;
    dirZ /= horizLen;
  } else {
    dirX = 0.0;
    dirZ = 1.0;
  }

  const startY = rockBox.max.y + 50.0;
  const candidateDistances = [12.0, 11.0, 13.0, 10.0, 14.0, 9.0, 15.0, 8.0, 16.0, 7.0, 6.0, 5.0, 4.0, 3.0];

  let standX = lhWorldAnchor.x + dirX * 12.0;
  let standZ = lhWorldAnchor.z + dirZ * 12.0;
  let hitY = null;
  let fallbackHit = null;

  for (const d of candidateDistances) {
    const tx = lhWorldAnchor.x + dirX * d;
    const tz = lhWorldAnchor.z + dirZ * d;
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
      standX = lhWorldAnchor.x + dirX * 4.0;
      standZ = lhWorldAnchor.z + dirZ * 4.0;
      hitY = Math.max(lhSurfaceY, waterZ);
    }
  }

  camera.position.set(standX, hitY + 1.7, standZ);
  controls.target.set(lhWorldAnchor.x, lhWorldBaseY + 2.5, lhWorldAnchor.z);
  syncControlsAfterPreset();
}

function applyTopView() {
  activeView = 'top';
  setCompareVisible(false);
  setActiveButton(btnTop);
  setCameraProjection(40);
  const topTarget = MULTI_PIECE ? rockCenter : lhWorldAnchor;
  const topHeight = Math.max(150.0, 1.55 * sceneSpan);
  controls.target.copy(topTarget);
  camera.position.set(
    topTarget.x,
    topTarget.y + topHeight,
    topTarget.z + 0.008 * topHeight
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

function registerRockMeshes(root, pieceName, maxAniso) {
  const processedMaterials = new Map();
  root.traverse((obj) => {
    if (!obj.isMesh) return;
    obj.userData.pieceName = pieceName;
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
}

async function init() {
  const maxAniso = renderer.capabilities.getMaxAnisotropy();
  const loader = new GLTFLoader();
  triangleCount = 0;

  const assemblyGroup = new THREE.Group();
  assemblyGroup.name = 'RockAssembly';
  scene.add(assemblyGroup);

  if (MULTI_PIECE) {
    const camBasis = photoCameraBasis();

    for (const pCfg of SCENE.pieces) {
      const b64 = PIECE_FILES_B64[pCfg.file];
      if (!b64) {
        throw new Error('Missing embedded GLB data for piece file: ' + pCfg.file);
      }
      const glbBuffer = decodeBase64ToArrayBuffer(b64);
      const gltf = await new Promise((resolve, reject) => {
        loader.parse(glbBuffer, '', resolve, reject);
      });

      const pieceRoot = gltf.scene;
      const pieceGroup = new THREE.Group();
      pieceGroup.name = 'Piece_' + pCfg.name;
      pieceGroup.add(pieceRoot);

      const yawDeg = Number(pCfg.yaw_deg || 0.0);
      pieceRoot.rotation.y = yawDeg * DEG;
      pieceGroup.updateMatrixWorld(true);

      const rawBox = new THREE.Box3().setFromObject(pieceGroup);
      const rawWidth = rawBox.max.x - rawBox.min.x;
      const [x0, y0, x1, y1] = pCfg.box_px.map(Number);
      const distM = Number(pCfg.distance_m);

      const targetWidthM = (x1 - x0) * 2.0 * distM * camBasis.tanHalfH;
      const scaleFactor = targetWidthM / Math.max(rawWidth, 1e-6);
      pieceGroup.scale.setScalar(scaleFactor);
      pieceGroup.updateMatrixWorld(true);

      const scaledBox = new THREE.Box3().setFromObject(pieceGroup);
      const uc = 0.5 * (x0 + x1);
      const rayTop = photoRayAtFraction(uc, y0);
      const topFrontPt = camBasis.camPos.clone().addScaledVector(rayTop.dirPerDepth, distM);

      const cxScaled = 0.5 * (scaledBox.min.x + scaledBox.max.x);
      let posX = topFrontPt.x - cxScaled;
      let posY = topFrontPt.y - scaledBox.max.y;
      let posZ = topFrontPt.z - scaledBox.max.z;

      let baseY = posY + scaledBox.min.y;
      let loweredBy = 0.0;
      if (baseY > -0.5) {
        loweredBy = baseY - (-0.5);
        posY -= loweredBy;
        baseY = -0.5;
        console.log(
          `[piece ${pCfg.name}] base floated above y=-0.5; lowered by ${loweredBy.toFixed(2)} m to y=-0.50 m`
        );
      }

      pieceGroup.position.set(posX, posY, posZ);
      pieceGroup.updateMatrixWorld(true);

      registerRockMeshes(pieceRoot, pCfg.name, maxAniso);
      assemblyGroup.add(pieceGroup);

      const finalBox = new THREE.Box3().setFromObject(pieceGroup);
      const finalSize = new THREE.Vector3();
      finalBox.getSize(finalSize);
      viewerState.pieces.push({
        name: pCfg.name,
        file: pCfg.file,
        scale: scaleFactor,
        position: [posX, posY, posZ],
        size: [finalSize.x, finalSize.y, finalSize.z],
        loweredBy
      });
    }
  } else {
    const glbBuffer = decodeBase64ToArrayBuffer(GLB_B64);
    const gltf = await new Promise((resolve, reject) => {
      loader.parse(glbBuffer, '', resolve, reject);
    });

    const rockRoot = gltf.scene;
    const rockGroup = new THREE.Group();
    rockGroup.name = 'RockGroup';
    rockGroup.add(rockRoot);

    rockRoot.rotation.y = frontDeg * DEG;
    rockGroup.updateMatrixWorld(true);

    const rawBox = new THREE.Box3().setFromObject(rockGroup);
    const rawWidth = rawBox.max.x - rawBox.min.x;
    const scaleFactor = widthM / Math.max(rawWidth, 1e-6);
    rockGroup.scale.setScalar(scaleFactor);
    rockGroup.updateMatrixWorld(true);

    const scaledBox = new THREE.Box3().setFromObject(rockGroup);
    rockGroup.position.set(
      -0.5 * (scaledBox.min.x + scaledBox.max.x),
      -3.0 - scaledBox.min.y,
      -0.5 * (scaledBox.min.z + scaledBox.max.z)
    );
    rockGroup.updateMatrixWorld(true);

    registerRockMeshes(rockRoot, 'rock', maxAniso);
    assemblyGroup.add(rockGroup);
  }

  assemblyGroup.updateMatrixWorld(true);
  rockBox.setFromObject(assemblyGroup);
  const boxSize = new THREE.Vector3();
  const centerXZ = new THREE.Vector3();
  rockBox.getSize(boxSize);
  rockBox.getCenter(centerXZ);
  sceneSpan = Math.max(boxSize.x, boxSize.z, widthM);
  controls.maxDistance = Math.max(600.0, sceneSpan * 4.0);

  const visibleMinY = Math.max(rockBox.min.y, waterZ);
  const targetY = visibleMinY + Math.max(rockBox.max.y - visibleMinY, 0.3) / 3.0;
  rockCenter.set(centerXZ.x, targetY, centerXZ.z);

  // Locate lighthouse anchor on the rock
  let lhSpot = null;
  let lhHitPiece = null;
  if (MULTI_PIECE) {
    const basePx = SCENE.anchor.base_px;
    const uBase = Number(basePx[0]) / Number(CONFIG.photo_w);
    const vBase = Number(basePx[1]) / Number(CONFIG.photo_h);
    const anchorRay = photoRayAtFraction(uBase, vBase);
    raycaster.set(anchorRay.origin, anchorRay.dir);
    const hits = raycaster.intersectObjects(rockMeshes, false);

    let chosenHit = null;
    for (const h of hits) {
      if (String(h.object.userData.pieceName || '').toLowerCase() === 'dome') {
        chosenHit = h;
        break;
      }
    }
    if (!chosenHit && hits.length > 0) {
      chosenHit = hits[0];
    }

    if (chosenHit) {
      lhSpot = { x: chosenHit.point.x, y: chosenHit.point.y, z: chosenHit.point.z };
      lhHitPiece = chosenHit.object.userData.pieceName || 'unknown';
    } else {
      const domeCfg = SCENE.pieces.find((p) => String(p.name || '').toLowerCase() === 'dome');
      const fallbackDist = domeCfg ? Number(domeCfg.distance_m) : Number(SCENE.pieces[0].distance_m);
      const fallbackPt = anchorRay.origin.clone().addScaledVector(anchorRay.dirPerDepth, fallbackDist);
      lhSpot = { x: fallbackPt.x, y: fallbackPt.y, z: fallbackPt.z };
      lhHitPiece = 'fallback-ray';
      console.warn('Anchor ray missed all pieces; falling back to ray at distance ' + fallbackDist + ' m');
    }
  } else {
    lhSpot = findLighthouseSpotSingleModel(rockMeshes, rockBox);
    lhHitPiece = 'rock';
  }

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

    let lhBaseRadius = 1.8;
    let plinthCenterX = lhWorldAnchor.x;
    let plinthCenterZ = lhWorldAnchor.z;
    if (lhNode) {
      const lhWorldBox = new THREE.Box3().setFromObject(lhNode);
      if (!lhWorldBox.isEmpty()) {
        lhWorldAnchor.set(
          0.5 * (lhWorldBox.min.x + lhWorldBox.max.x),
          lhSurfaceY,
          0.5 * (lhWorldBox.min.z + lhWorldBox.max.z)
        );
        lhWorldBaseY = lhWorldBox.min.y;
        lhWorldTopY = lhWorldBox.max.y;

        const vTmp = new THREE.Vector3();
        let bMinX = Infinity, bMaxX = -Infinity;
        let bMinZ = Infinity, bMaxZ = -Infinity;
        let foundBase = false;
        for (const band of [0.6, 1.5]) {
          lhNode.traverse((obj) => {
            if (!obj.isMesh || !obj.geometry || !obj.geometry.attributes.position) return;
            const pos = obj.geometry.attributes.position;
            for (let i = 0; i < pos.count; i++) {
              vTmp.fromBufferAttribute(pos, i).applyMatrix4(obj.matrixWorld);
              if (vTmp.y <= lhWorldBaseY + band) {
                foundBase = true;
                if (vTmp.x < bMinX) bMinX = vTmp.x;
                if (vTmp.x > bMaxX) bMaxX = vTmp.x;
                if (vTmp.z < bMinZ) bMinZ = vTmp.z;
                if (vTmp.z > bMaxZ) bMaxZ = vTmp.z;
              }
            }
          });
          if (foundBase) break;
        }
        if (foundBase) {
          const spanX = bMaxX - bMinX;
          const spanZ = bMaxZ - bMinZ;
          lhBaseRadius = 0.25 * (spanX + spanZ);
          plinthCenterX = 0.5 * (bMinX + bMaxX);
          plinthCenterZ = 0.5 * (bMinZ + bMaxZ);
        } else {
          const sx = lhWorldBox.max.x - lhWorldBox.min.x;
          const sz = lhWorldBox.max.z - lhWorldBox.min.z;
          lhBaseRadius = 0.25 * (sx + sz);
        }
      }
    }

    const plinthHeight = 0.5;
    const plinthRadius = lhBaseRadius * 1.15;
    const plinthGeo = new THREE.CylinderGeometry(plinthRadius, plinthRadius, plinthHeight, 32);
    const plinthMat = new THREE.MeshStandardMaterial({
      color: 0x3a3c40,
      roughness: 0.92,
      metalness: 0.0
    });
    const plinthMesh = new THREE.Mesh(plinthGeo, plinthMat);
    plinthMesh.name = 'LighthousePlinth';
    plinthMesh.position.set(
      plinthCenterX,
      lhWorldBaseY - 0.10,
      plinthCenterZ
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

  viewerState.lhSpot = {
    x: lhWorldAnchor.x,
    y: lhSurfaceY,
    z: lhWorldAnchor.z,
    piece: lhHitPiece
  };

  if (MULTI_PIECE) {
    const topWorld = new THREE.Vector3(lhWorldAnchor.x, lhWorldTopY, lhWorldAnchor.z);
    const predTop = projectWorldToPhotoPixel(topWorld);
    viewerState.lighthouseCheck = {
      hitPiece: lhHitPiece,
      baseWorld: [lhSpot.x, lhSpot.y, lhSpot.z],
      topY: lhWorldTopY,
      predictedTopPx: [predTop.x, predTop.y],
      targetTopPx: SCENE.anchor.top_px
    };
    console.log(
      `Lighthouse hit '${lhHitPiece}' at (${lhSpot.x.toFixed(2)}, ${lhSpot.y.toFixed(2)}, ${lhSpot.z.toFixed(2)}); ` +
      `predicted top_px=(${predTop.x.toFixed(1)}, ${predTop.y.toFixed(1)}) vs anchor.top_px=(${SCENE.anchor.top_px[0]}, ${SCENE.anchor.top_px[1]})`
    );
  }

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

  if (modelLoaded) {
    updateMaxPolarAngle();
    controls.update();

    const minCamY = getMinCameraY();
    if (camera.position.y < minCamY) {
      camera.position.y = minCamY;
      camera.lookAt(controls.target);
    }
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
        description="Build a self-contained Three.js HTML viewer for single or multi-piece textured 3D rock meshes."
    )
    parser.add_argument(
        "--work",
        required=True,
        help="Work folder containing scene.json, photo.png, and piece GLBs (or model.glb).",
    )
    parser.add_argument(
        "--width-m",
        type=float,
        default=80.0,
        help="Fallback single-model horizontal width in metres when scene.json has no pieces (default: 80).",
    )
    parser.add_argument(
        "--front-deg",
        type=float,
        default=0.0,
        help="Fallback single-model Y-axis rotation in degrees when scene.json has no pieces (default: 0).",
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

    scene_path = work / "scene.json"
    photo_path = work / "photo.png"
    for name, path in (("scene.json", scene_path), ("photo.png", photo_path)):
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

    vfov_deg = float(scene_cfg["vfov_deg"])
    cam_y = float(scene_cfg["camera_height_above_sea_m"])
    pitch_up_deg = float(scene_cfg.get("pitch_up_deg", 0.0))

    print(f"Encoding compare photo JPEG (max 960 wide) from {photo_path}...")
    with Image.open(photo_path) as photo_img:
        photo_bytes, photo_w, photo_h, photo_aspect = build_compare_photo(
            photo_img, target_width=960, quality=85
        )
    print(
        f"Photo: {photo_w}x{photo_h} (aspect={photo_aspect:.4f}), "
        f"vfov={vfov_deg:.2f} deg, pitch_up={pitch_up_deg:.2f} deg, cam_h={cam_y:.2f} m, "
        f"anchor base_px={anchor['base_px']}, top_px={anchor['top_px']}, height_m={float(anchor['height_m']):.2f}"
    )

    assets_bytes = b""
    lh_asset_height_m: float | None = None
    if assets_path is not None:
        print(f"Embedding assets GLB from {assets_path}...")
        assets_bytes = assets_path.read_bytes()
        try:
            a_gltf, a_bin = parse_glb(assets_bytes)
            _, _, lh_bounds = extract_glb_geometry(a_gltf, a_bin, name_filter="lighthouse")
            lh_asset_height_m = float(lh_bounds["extents"][1])
            print(f"Lighthouse asset height from {assets_path.name}: {lh_asset_height_m:.2f} m")
        except Exception as exc:
            print(f"Note: could not measure lighthouse node height in {assets_path.name}: {exc}")
    else:
        print("No assets.glb found; viewer will display rock only")

    raw_pieces = scene_cfg.get("pieces")
    multi_piece = isinstance(raw_pieces, list) and len(raw_pieces) > 0

    piece_files_b64: dict[str, str] = {}
    piece_files_raw_len: dict[str, int] = {}
    glb_b64 = ""
    shrunk_single_len = 0
    normalized_pieces: list[dict[str, Any]] = []

    if multi_piece:
        print(f"Multi-piece mode: assembling {len(raw_pieces)} rock piece(s)")
        right_vec, up_vec, fwd_vec = camera_basis(pitch_up_deg)
        cam_pos = np.array([0.0, cam_y, 0.0], dtype=np.float64)
        tan_half_v = math.tan(0.5 * math.radians(vfov_deg))
        tan_half_h = photo_aspect * tan_half_v

        file_cache: dict[str, tuple[bytes, np.ndarray, np.ndarray, dict[str, Any]]] = {}
        placed_meshes: list[tuple[str, np.ndarray, np.ndarray]] = []
        total_verts = 0
        total_tris = 0

        for idx, piece in enumerate(raw_pieces):
            for req in ("name", "file", "box_px", "distance_m"):
                if req not in piece:
                    raise KeyError(f"pieces[{idx}] is missing required key: {req}")
            name = str(piece["name"])
            file_rel = str(piece["file"])
            box_px = [float(v) for v in piece["box_px"]]
            if len(box_px) != 4:
                raise ValueError(f"pieces[{idx}] ({name}) box_px must have 4 values, got {len(box_px)}")
            x0, y0, x1, y1 = box_px
            dist_m = float(piece["distance_m"])
            yaw_deg = float(piece.get("yaw_deg", 0.0))

            piece_path = work / file_rel
            if not piece_path.is_file():
                raise FileNotFoundError(f"Missing piece GLB for '{name}': {piece_path}")

            if file_rel not in file_cache:
                raw_bytes = piece_path.read_bytes()
                shrunk_bytes, p_verts, p_tris, p_bounds = reencode_glb_textures(
                    raw_bytes, label=name
                )
                print(
                    f"  [{name}] GLB {file_rel}: {fmt_size(len(raw_bytes))} -> {fmt_size(len(shrunk_bytes))} "
                    f"({p_bounds['vertices']:,} verts, {p_bounds['triangles']:,} tris)"
                )
                file_cache[file_rel] = (shrunk_bytes, p_verts, p_tris, p_bounds)
                piece_files_b64[file_rel] = base64.b64encode(shrunk_bytes).decode("ascii")
                piece_files_raw_len[file_rel] = len(shrunk_bytes)

            _, base_verts, p_tris, p_bounds = file_cache[file_rel]
            total_verts += p_bounds["vertices"]
            total_tris += p_bounds["triangles"]

            rot_verts = rotate_verts_y(base_verts, yaw_deg)
            r_min = rot_verts.min(axis=0)
            r_max = rot_verts.max(axis=0)
            raw_width = float(r_max[0] - r_min[0])
            target_width_m = (x1 - x0) * 2.0 * dist_m * tan_half_h
            scale = target_width_m / max(raw_width, 1e-6)

            uc = 0.5 * (x0 + x1)
            ndc_xc = 2.0 * uc - 1.0
            ndc_y0 = 1.0 - 2.0 * y0
            dir_per_depth = right_vec * (ndc_xc * tan_half_h) + up_vec * (ndc_y0 * tan_half_v) + fwd_vec
            top_front_pt = cam_pos + dist_m * dir_per_depth

            cx_scaled = scale * 0.5 * float(r_min[0] + r_max[0])
            pos_x = float(top_front_pt[0]) - cx_scaled
            pos_y = float(top_front_pt[1]) - scale * float(r_max[1])
            pos_z = float(top_front_pt[2]) - scale * float(r_max[2])

            base_y = pos_y + scale * float(r_min[1])
            if base_y > -0.5:
                drop = base_y - (-0.5)
                pos_y -= drop
                new_top_y = pos_y + scale * float(r_max[1])
                print(
                    f"  NOTE [{name}]: base would float at y={base_y:.2f} m (> -0.5 m); "
                    f"lowered by {drop:.2f} m so base sits at y=-0.50 m (top now at y={new_top_y:.2f} m)"
                )

            world_verts = rot_verts * scale + np.array([pos_x, pos_y, pos_z], dtype=np.float64)
            w_min = world_verts.min(axis=0)
            w_max = world_verts.max(axis=0)
            w_size = w_max - w_min
            placed_meshes.append((name, world_verts, p_tris))

            print(
                f"  Piece '{name}' ({file_rel}, yaw={yaw_deg:.1f} deg, dist={dist_m:.2f} m): "
                f"scale={scale:.4f}, pos=({pos_x:.2f}, {pos_y:.2f}, {pos_z:.2f}) m, "
                f"size=({w_size[0]:.2f} x {w_size[1]:.2f} x {w_size[2]:.2f}) m, "
                f"y=[{w_min[1]:.2f}, {w_max[1]:.2f}] m, z=[{w_min[2]:.2f}, {w_max[2]:.2f}] m"
            )

            normalized_pieces.append(
                {
                    "name": name,
                    "file": file_rel,
                    "box_px": box_px,
                    "distance_m": dist_m,
                    "yaw_deg": yaw_deg,
                }
            )

        print(f"Total assembled rock geometry: {total_verts:,} vertices, {total_tris:,} triangles")

        # Raycast anchor.base_px against placed pieces (preferring "dome") and check lighthouse top pixel
        u_base = float(anchor["base_px"][0]) / float(photo_w)
        v_base = float(anchor["base_px"][1]) / float(photo_h)
        ndc_xb = 2.0 * u_base - 1.0
        ndc_yb = 1.0 - 2.0 * v_base
        ray_dir_unnorm = right_vec * (ndc_xb * tan_half_h) + up_vec * (ndc_yb * tan_half_v) + fwd_vec
        ray_dir = ray_dir_unnorm / float(np.linalg.norm(ray_dir_unnorm))

        dome_hit: tuple[float, str, np.ndarray] | None = None
        any_hit: tuple[float, str, np.ndarray] | None = None
        for p_name, p_verts, p_tris in placed_meshes:
            t_hit = raycast_triangles(cam_pos, ray_dir, p_verts, p_tris, front_only=True)
            if t_hit is None:
                t_hit = raycast_triangles(cam_pos, ray_dir, p_verts, p_tris, front_only=False)
            if t_hit is None:
                continue
            pt = cam_pos + ray_dir * t_hit
            if p_name.lower() == "dome":
                if dome_hit is None or t_hit < dome_hit[0]:
                    dome_hit = (t_hit, p_name, pt)
            if any_hit is None or t_hit < any_hit[0]:
                any_hit = (t_hit, p_name, pt)

        chosen = dome_hit if dome_hit is not None else any_hit
        lh_height_m = lh_asset_height_m if lh_asset_height_m is not None else float(anchor["height_m"])
        if chosen is not None:
            hit_dist, hit_name, hit_pt = chosen
            lh_top_pt = np.array([hit_pt[0], hit_pt[1] - 0.3 + lh_height_m, hit_pt[2]], dtype=np.float64)
            pred_bx, pred_by, _ = project_world_to_pixel(
                hit_pt, cam_pos, pitch_up_deg, vfov_deg, photo_w, photo_h
            )
            pred_tx, pred_ty, _ = project_world_to_pixel(
                lh_top_pt, cam_pos, pitch_up_deg, vfov_deg, photo_w, photo_h
            )
            target_tx = float(anchor["top_px"][0])
            target_ty = float(anchor["top_px"][1])
            print(
                f"Lighthouse anchor ray hit '{hit_name}' at ({hit_pt[0]:.2f}, {hit_pt[1]:.2f}, {hit_pt[2]:.2f}) m "
                f"(ray dist={hit_dist:.2f} m, base_px check=({pred_bx:.1f}, {pred_by:.1f}))"
            )
            print(
                f"Lighthouse scale check (height={lh_height_m:.2f} m, sink=0.30 m, top y={lh_top_pt[1]:.2f} m): "
                f"predicted top_px=({pred_tx:.1f}, {pred_ty:.1f}) vs anchor.top_px=({target_tx:.1f}, {target_ty:.1f}) "
                f"[delta=({pred_tx - target_tx:+.1f}, {pred_ty - target_ty:+.1f}) px]"
            )
        else:
            print("WARNING: Lighthouse anchor ray did not intersect any placed piece!")
    else:
        model_path = work / "model.glb"
        if not model_path.is_file():
            raise FileNotFoundError(
                f"scene.json has no 'pieces' and fallback model.glb not found: {model_path}"
            )
        print(f"Single-model fallback mode: loading and shrinking {model_path}...")
        raw_glb = model_path.read_bytes()
        shrunk_glb, _, _, bounds = reencode_glb_textures(raw_glb)
        shrunk_single_len = len(shrunk_glb)
        glb_b64 = base64.b64encode(shrunk_glb).decode("ascii")

        bmin = bounds["min"]
        bmax = bounds["max"]
        bext = bounds["extents"]
        print(f"GLB size: {fmt_size(len(raw_glb))} -> {fmt_size(len(shrunk_glb))}")
        print(f"Mesh geometry: {bounds['vertices']:,} vertices, {bounds['triangles']:,} triangles")
        print("Mesh bounding box (model space):")
        print(f"  min     = ({bmin[0]:.4f}, {bmin[1]:.4f}, {bmin[2]:.4f})")
        print(f"  max     = ({bmax[0]:.4f}, {bmax[1]:.4f}, {bmax[2]:.4f})")
        print(f"  extents = ({bext[0]:.4f}, {bext[1]:.4f}, {bext[2]:.4f})  [X=width, Y=height, Z=depth]")
        print(f"Placement options: width_m={args.width_m:.2f} m, front_deg={args.front_deg:.2f} deg")

    config_payload = {
        "multi_piece": multi_piece,
        "width_m": float(args.width_m),
        "front_deg": float(args.front_deg),
        "photo_w": int(photo_w),
        "photo_h": int(photo_h),
        "photo_aspect": float(photo_aspect),
        "scene": {
            "vfov_deg": vfov_deg,
            "pitch_up_deg": pitch_up_deg,
            "camera_height_above_sea_m": cam_y,
            "anchor": {
                "base_px": [float(anchor["base_px"][0]), float(anchor["base_px"][1])],
                "top_px": [float(anchor["top_px"][0]), float(anchor["top_px"][1])],
                "height_m": float(anchor["height_m"]),
            },
            "pieces": normalized_pieces,
        },
    }

    assets_b64 = base64.b64encode(assets_bytes).decode("ascii") if assets_bytes else ""
    photo_b64 = base64.b64encode(photo_bytes).decode("ascii")

    html = (
        HTML_TEMPLATE
        .replace("__CONFIG_JSON__", json.dumps(config_payload))
        .replace("__PIECE_FILES_B64_JSON__", json.dumps(piece_files_b64))
        .replace("__GLB_B64__", glb_b64)
        .replace("__ASSETS_B64__", assets_b64)
        .replace("__PHOTO_B64__", photo_b64)
    )

    out_path = work / "viewer.html"
    html_bytes = html.encode("utf-8")
    out_path.write_bytes(html_bytes)

    print("Embedded part sizes:")
    if multi_piece:
        for file_rel, b64_str in piece_files_b64.items():
            print(
                f"  piece {file_rel:16s}: raw {fmt_size(piece_files_raw_len[file_rel])} | "
                f"base64 {fmt_size(len(b64_str))}"
            )
    else:
        print(f"  model.glb    : raw {fmt_size(shrunk_single_len)} | base64 {fmt_size(len(glb_b64))}")
    if assets_bytes:
        print(f"  assets.glb   : raw {fmt_size(len(assets_bytes))} | base64 {fmt_size(len(assets_b64))}")
    print(f"  photo.jpg    : raw {fmt_size(len(photo_bytes))} | base64 {fmt_size(len(photo_b64))}")
    print(f"Wrote {out_path}: {fmt_size(len(html_bytes))}")


if __name__ == "__main__":
    main()
