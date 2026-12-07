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


def raycast_surface_y_numpy(
    verts: np.ndarray, tris: np.ndarray, px: float, pz: float
) -> float | None:
    """Cast a vertical ray downward at (px, pz) against (verts, tris) and return highest hit Y."""
    if len(tris) == 0:
        return None
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]

    min_x = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
    max_x = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
    min_z = np.minimum(np.minimum(v0[:, 2], v1[:, 2]), v2[:, 2])
    max_z = np.maximum(np.maximum(v0[:, 2], v1[:, 2]), v2[:, 2])

    cand = (min_x <= px) & (px <= max_x) & (min_z <= pz) & (pz <= max_z)
    if not np.any(cand):
        return None

    a = v0[cand]
    b = v1[cand]
    c = v2[cand]

    denom = (b[:, 2] - c[:, 2]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 2] - c[:, 2])
    valid = np.abs(denom) > 1e-12
    if not np.any(valid):
        return None

    a = a[valid]
    b = b[valid]
    c = c[valid]
    inv_d = 1.0 / denom[valid]

    w0 = ((b[:, 2] - c[:, 2]) * (px - c[:, 0]) + (c[:, 0] - b[:, 0]) * (pz - c[:, 2])) * inv_d
    w1 = ((c[:, 2] - a[:, 2]) * (px - c[:, 0]) + (a[:, 0] - c[:, 0]) * (pz - c[:, 2])) * inv_d
    w2 = 1.0 - w0 - w1

    inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
    if not np.any(inside):
        return None

    ys = w0[inside] * a[inside, 1] + w1[inside] * b[inside, 1] + w2[inside] * c[inside, 1]
    return float(ys.max())


def classify_glb_images(gltf: dict[str, Any]) -> tuple[dict[int, str], set[int]]:
    """Classify each glTF image index as baseColor, normal, or metallicRoughness, and return active set."""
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

    active_images = set(roles_by_image.keys())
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
            result[img_idx] = "dropped"
    return result, active_images


def make_tiny_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (1, 1), (128, 128, 128)).save(buf, format="JPEG", quality=50)
    return buf.getvalue()


def reencode_glb_textures(
    raw_glb: bytes, label: str = ""
) -> tuple[bytes, np.ndarray, np.ndarray, dict[str, Any], list[float] | None]:
    """Parse GLB, drop occlusion/emissive maps, re-encode textures to JPEG, and return avg baseColor."""
    gltf, bin_chunk = parse_glb(raw_glb)
    verts, tris, bounds = extract_glb_geometry(gltf, bin_chunk)

    dropped_maps = 0
    for mat in gltf.get("materials", []):
        if "occlusionTexture" in mat:
            mat.pop("occlusionTexture", None)
            dropped_maps += 1
        if "emissiveTexture" in mat:
            mat.pop("emissiveTexture", None)
            dropped_maps += 1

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

    role_map, active_images = classify_glb_images(gltf)
    role_specs: dict[str, tuple[int, int, int | None]] = {
        "baseColor": (2048, 82, None),
        "normal": (2048, 82, 0),
        "metallicRoughness": (1024, 80, 0),
    }

    replaced_bvs: dict[int, bytes] = {}
    base_color_means: list[np.ndarray] = []
    tiny_jpg = make_tiny_jpeg()
    prefix = f"[{label}] " if label else ""
    print(
        f"{prefix}Re-encoding {len(images)} embedded GLB texture(s)"
        f"{f' (dropped {dropped_maps} occlusion/emissive ref(s))' if dropped_maps else ''}:"
    )

    for img_idx, img in enumerate(images):
        role = role_map.get(img_idx, "dropped")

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

        if img_idx not in active_images or role == "dropped":
            new_bytes = tiny_jpg
            print(
                f"  {prefix}image[{img_idx}] (dropped): {fmt_size(len(orig_bytes))} -> {fmt_size(len(new_bytes))}"
            )
        else:
            max_size, quality, subsampling = role_specs[role]
            with Image.open(io.BytesIO(orig_bytes)) as im:
                orig_w, orig_h = im.size
                rgb = im.convert("RGB")
                if role == "baseColor":
                    small = rgb.resize((64, 64), Image.Resampling.BILINEAR)
                    arr = np.asarray(small, dtype=np.float64) / 255.0
                    base_color_means.append(arr.reshape(-1, 3).mean(axis=0))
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

    avg_rgb = (
        np.mean(base_color_means, axis=0).tolist()
        if base_color_means
        else None
    )
    packed = pack_glb(gltf, bytes(new_bin))
    return packed, verts, tris, bounds, avg_rgb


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


def project_verts_pixel_box(
    verts: np.ndarray,
    cam_pos: np.ndarray,
    pitch_up_deg: float,
    vfov_deg: float,
    photo_w: int,
    photo_h: int,
) -> tuple[float, float, float, float]:
    """Project an (N, 3) vertex array to its bounding pixel box [x0, y0, x1, y1]."""
    right, up, fwd = camera_basis(pitch_up_deg)
    tan_half_v = math.tan(0.5 * math.radians(vfov_deg))
    aspect = float(photo_w) / float(max(photo_h, 1))
    tan_half_h = aspect * tan_half_v

    rel = verts - cam_pos[None, :]
    x_cam = rel @ right
    y_cam = rel @ up
    depth = rel @ fwd
    valid = depth > 0.1
    if not np.any(valid):
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    ndc_x = x_cam[valid] / (depth[valid] * tan_half_h)
    ndc_y = y_cam[valid] / (depth[valid] * tan_half_v)
    px = (ndc_x + 1.0) * 0.5 * photo_w
    py = (1.0 - ndc_y) * 0.5 * photo_h
    return (float(px.min()), float(py.min()), float(px.max()), float(py.max()))


def resolve_piece_path(work: Path, file_rel: str) -> tuple[Path, str]:
    """Prefer <stem>_d<suffix> if it exists beside <file_rel>."""
    orig = work / file_rel
    decimated = orig.with_name(f"{orig.stem}_d{orig.suffix}")
    if decimated.is_file():
        return decimated, str(decimated.relative_to(work)).replace("\\", "/")
    if orig.is_file():
        return orig, file_rel
    raise FileNotFoundError(f"Missing piece GLB: {orig} (also checked {decimated})")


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

// Low warm sun: elevation 12 deg, azimuth 55 deg left of viewing direction and behind camera
const sunElev = 12.0 * DEG;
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

// Lights: stronger sun (+30%) and lower hemisphere fill (-30%) for crisp rock relief
const sunLight = new THREE.DirectionalLight('#FFD2AC', 5.5);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(4096, 4096);
sunLight.shadow.bias = -0.0003;
sunLight.shadow.normalBias = Math.max(0.02, widthM * 0.0005);
sunLight.shadow.radius = 2.5;
scene.add(sunLight);
scene.add(sunLight.target);

const hemiLight = new THREE.HemisphereLight('#C2BCC6', '#8C7868', 0.8);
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
  mat.flatShading = false;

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
    flatShading: false,
    normalMap: mat.normalMap || null,
    normalScale: new THREE.Vector2(1.2, 1.2)
  });

  return { rockMat: mat, clayMat };
}

function hash2D(ix, iz) {
  const n = Math.sin(ix * 127.1 + iz * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

function valueNoise2D(x, z) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3.0 - 2.0 * fx);
  const uz = fz * fz * (3.0 - 2.0 * fz);
  const a = hash2D(ix, iz);
  const b = hash2D(ix + 1, iz);
  const c = hash2D(ix, iz + 1);
  const d = hash2D(ix + 1, iz + 1);
  return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uz;
}

function ridgedNoise2D(x, z) {
  return 1.0 - Math.abs(2.0 * valueNoise2D(x, z) - 1.0);
}

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0.0, Math.min(1.0, (x - edge0) / (edge1 - edge0)));
  return t * t * (3.0 - 2.0 * t);
}

function createGraniteBumpTexture() {
  const size = 256;
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const v = y / size;
      const n1 = valueNoise2D(u * 12.0, v * 12.0);
      const n2 = valueNoise2D(u * 28.0 + 17.3, v * 28.0 + 9.1);
      const n3 = valueNoise2D(u * 64.0 + 41.7, v * 64.0 + 23.4);
      const val = Math.max(0, Math.min(255, Math.round((0.55 * n1 + 0.30 * n2 + 0.15 * n3) * 255)));
      const idx = (y * size + x) * 4;
      data[idx] = val;
      data[idx + 1] = val;
      data[idx + 2] = val;
      data[idx + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.needsUpdate = true;
  return tex;
}

function buildGroundMesh(pieceFootprints, camY, maxAniso) {
  const margin = 15.0;
  let minX = 0.0, maxX = 0.0, minZ = 0.0, maxZ = 0.0;
  for (const fp of pieceFootprints) {
    minX = Math.min(minX, fp.minX);
    maxX = Math.max(maxX, fp.maxX);
    minZ = Math.min(minZ, fp.minZ);
    maxZ = Math.max(maxZ, fp.maxZ);
  }
  minX = Math.floor(minX - margin);
  maxX = Math.ceil(maxX + margin);
  minZ = Math.floor(minZ - margin);
  maxZ = Math.ceil(maxZ + margin);

  const spanX = Math.max(10, maxX - minX);
  const spanZ = Math.max(10, maxZ - minZ);
  const segX = Math.min(360, Math.max(40, Math.round(spanX * 1.5)));
  const segZ = Math.min(360, Math.max(40, Math.round(spanZ * 1.5)));

  const geo = new THREE.PlaneGeometry(spanX, spanZ, segX, segZ);
  geo.rotateX(-Math.PI / 2);

  const cxGrid = 0.5 * (minX + maxX);
  const czGrid = 0.5 * (minZ + maxZ);
  const camGroundY = camY - 1.7;

  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const wx = pos.getX(i) + cxGrid;
    const wz = pos.getZ(i) + czGrid;

    let minPieceDist = Infinity;
    let idwSum = 0.0;
    let idwWeight = 0.0;
    let insideBlend = 0.0;
    let insideHeightSum = 0.0;

    for (const fp of pieceFootprints) {
      const dx = (wx - fp.cx) / Math.max(fp.rx, 1.0);
      const dz = (wz - fp.cz) / Math.max(fp.rz, 1.0);
      const ellipR = Math.hypot(dx, dz);
      const approxDist = Math.max(0.0, (ellipR - 1.0) * Math.min(fp.rx, fp.rz));
      if (approxDist < minPieceDist) minPieceDist = approxDist;

      const targetH = fp.minY + 0.5;
      if (ellipR < 1.15) {
        const wIn = 1.0 - smoothstep(0.80, 1.15, ellipR);
        insideHeightSum += targetH * wIn;
        insideBlend += wIn;
      }
      const w = 1.0 / (approxDist * approxDist + 9.0);
      idwSum += targetH * w;
      idwWeight += w;
    }

    // Camera region: under and behind camera
    const camDx = wx;
    const camDz = wz >= 0.0 ? Math.max(0.0, wz - 4.0) : wz;
    const camDist = Math.hypot(camDx, camDz);
    const minDist = Math.min(minPieceDist, camDist);
    const wCam = 1.0 / (camDist * camDist + 12.0);
    idwSum += camGroundY * wCam;
    idwWeight += wCam;

    let h = idwWeight > 0.0 ? idwSum / idwWeight : camGroundY;
    if (insideBlend > 0.0) {
      const hIn = insideHeightSum / insideBlend;
      const tIn = Math.min(1.0, insideBlend);
      h = h * (1.0 - tIn) + hIn * tIn;
    }

    // Ridged rock relief: 1.2 m at 6 m wavelength + 0.3 m at 1.5 m wavelength
    const r6 = (ridgedNoise2D(wx / 6.0 + 3.1, wz / 6.0 + 7.4) - 0.5) * 1.2;
    const r15 = (ridgedNoise2D(wx / 1.5 + 19.7, wz / 1.5 + 11.2) - 0.5) * 0.3;
    const noiseMask = (1.0 - Math.min(1.0, insideBlend) * 0.75) * smoothstep(1.5, 5.0, camDist);
    h += (r6 + r15) * noiseMask;

    // Slope into the sea within 12 m beyond the pieces
    const seaFade = smoothstep(4.0, 12.0, minDist);
    h = h * (1.0 - seaFade) + (-2.0) * seaFade;

    pos.setXYZ(i, wx, h, wz);
  }
  geo.computeVertexNormals();

  const uv = geo.attributes.uv;
  for (let i = 0; i < pos.count; i++) {
    uv.setXY(i, pos.getX(i) * 0.12, pos.getZ(i) * 0.12);
  }

  const bumpTex = createGraniteBumpTexture();
  bumpTex.anisotropy = maxAniso;

  const rgb = Array.isArray(CONFIG.ground_color_rgb) && CONFIG.ground_color_rgb.length === 3
    ? CONFIG.ground_color_rgb
    : [0.32, 0.30, 0.28];
  const groundColor = new THREE.Color(rgb[0], rgb[1], rgb[2]);

  const groundMat = new THREE.MeshStandardMaterial({
    color: groundColor,
    roughness: 0.9,
    metalness: 0.0,
    envMapIntensity: 0.55,
    flatShading: false,
    bumpMap: bumpTex,
    bumpScale: 0.35
  });

  groundMat.customProgramCacheKey = () => 'mesh-ground-v1';
  groundMat.onBeforeCompile = (shader) => {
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
        float rockWet = 1.0 - smoothstep(uWaterZ, uWaterZ + 0.4, vRockWorldPos.y);
        diffuseColor.rgb *= mix(1.0, 0.58, rockWet);`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        roughnessFactor = mix(roughnessFactor, 0.35, rockWet);`
      );
  };
  groundMat.needsUpdate = true;

  const clayMat = new THREE.MeshStandardMaterial({
    color: 0xa6aab0,
    roughness: 0.9,
    metalness: 0.0,
    envMapIntensity: 0.55,
    flatShading: false,
    bumpMap: bumpTex,
    bumpScale: 0.35
  });

  const groundMesh = new THREE.Mesh(geo, groundMat);
  groundMesh.name = 'GeneratedGround';
  groundMesh.userData.pieceName = 'ground';
  groundMesh.castShadow = true;
  groundMesh.receiveShadow = true;
  return { groundMesh, groundMat, clayMat };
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

function raycastSurfaceY(meshes, x, z, startY = 500.0) {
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

function findLighthouseSpotOnDome(domeMeshes, domeBox) {
  const basePx = SCENE.anchor.base_px;
  const uBase = Number(basePx[0]) / Number(CONFIG.photo_w);
  const vBase = Number(basePx[1]) / Number(CONFIG.photo_h);
  const anchorRay = photoRayAtFraction(uBase, vBase);
  const camBasis = photoCameraBasis();

  const domeCenter = new THREE.Vector3();
  const domeSize = new THREE.Vector3();
  domeBox.getCenter(domeCenter);
  domeBox.getSize(domeSize);

  const domeDist = domeCenter.clone().sub(camBasis.camPos).dot(camBasis.fwd);
  const colPt = anchorRay.origin.clone().addScaledVector(anchorRay.dirPerDepth, domeDist);

  const halfSize = 0.5 * Math.max(domeSize.x, domeSize.z);
  const nearRadius = 0.35 * halfSize;
  const nearRadiusSq = nearRadius * nearRadius;

  let bestNear = null;
  let bestAny = null;

  for (let x = domeBox.min.x; x <= domeBox.max.x + 1e-4; x += 1.0) {
    for (let z = domeBox.min.z; z <= domeBox.max.z + 1e-4; z += 1.0) {
      const y = raycastSurfaceY(domeMeshes, x, z, 500.0);
      if (y === null) continue;
      if (bestAny === null || y > bestAny.y) {
        bestAny = { x, y, z };
      }
      const dx = x - colPt.x;
      const dz = z - colPt.z;
      if (dx * dx + dz * dz <= nearRadiusSq) {
        if (bestNear === null || y > bestNear.y) {
          bestNear = { x, y, z };
        }
      }
    }
  }

  if (bestNear !== null) {
    return { spot: bestNear, method: 'dome-grid-near-column' };
  }
  if (bestAny !== null) {
    return { spot: bestAny, method: 'dome-grid-highest' };
  }
  return {
    spot: { x: domeCenter.x, y: domeBox.max.y, z: domeCenter.z },
    method: 'dome-box-fallback'
  };
}

function findLighthouseSpotOnLandmass(landmassMeshes, landmassBox) {
  const basePx = SCENE.anchor.base_px;
  const uBase = Number(basePx[0]) / Number(CONFIG.photo_w);
  const vBase = Number(basePx[1]) / Number(CONFIG.photo_h);
  const anchorRay = photoRayAtFraction(uBase, vBase);

  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  landmassBox.getCenter(center);
  landmassBox.getSize(size);

  const bandHalfX = 0.20 * size.x;
  const step = Math.max(1.0, Math.max(size.x, size.z) / 80.0);
  const dirZ = Math.abs(anchorRay.dir.z) > 1e-6 ? anchorRay.dir.z : -1.0;

  let bestNear = null;
  let bestAny = null;

  for (let z = landmassBox.min.z; z <= landmassBox.max.z + 1e-4; z += step) {
    const tRay = (z - anchorRay.origin.z) / dirZ;
    const xRay = anchorRay.origin.x + tRay * anchorRay.dir.x;
    const inFarHalf = z <= center.z;

    for (let x = landmassBox.min.x; x <= landmassBox.max.x + 1e-4; x += step) {
      const inBand = inFarHalf && Math.abs(x - xRay) <= bandHalfX;
      if (!inBand && bestNear !== null) continue;
      const y = raycastSurfaceY(landmassMeshes, x, z, 500.0);
      if (y === null) continue;
      if (bestAny === null || y > bestAny.y) {
        bestAny = { x, y, z };
      }
      if (inBand) {
        if (bestNear === null || y > bestNear.y) {
          bestNear = { x, y, z };
        }
      }
    }
  }

  if (bestNear !== null) {
    return { spot: bestNear, method: 'landmass-far-half-column' };
  }
  if (bestAny !== null) {
    return { spot: bestAny, method: 'landmass-highest-fallback' };
  }
  return {
    spot: { x: center.x, y: landmassBox.max.y, z: center.z },
    method: 'landmass-box-fallback'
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
      const hitY = raycastSurfaceY(meshes, tx, tz, 500.0);
      if (hitY === null) continue;
      if (refined === null || hitY > refined.y) {
        refined = { x: tx, y: hitY, z: tz };
      }
    }
  }

  if (refined === null) {
    const directY = raycastSurfaceY(meshes, best.x, best.z, 500.0);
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

function setCameraProjection(fovDeg, nearPlane = 0.1) {
  camera.fov = fovDeg;
  camera.near = nearPlane;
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
let surfaceMeshes = [];
const rockMaterialPairs = [];
const assetMaterialPairs = [];
const lhSinkDepth = 0.3;
let lhSurfaceY = 2.0;
let lhWorldAnchor = new THREE.Vector3(0, 2.0, -50.0);
let lhWorldBaseY = 1.7;
let lhWorldTopY = 17.9;
let photoCamY = Number(SCENE.camera_height_above_sea_m);
let photoCameraOrigin = new THREE.Vector3(0, photoCamY, 0);

function maxPieceRadiusFrom(target) {
  if (rockBox.isEmpty()) return Math.max(widthM * 0.5, 30.0);
  const corners = [
    new THREE.Vector3(rockBox.min.x, rockBox.min.y, rockBox.min.z),
    new THREE.Vector3(rockBox.min.x, rockBox.min.y, rockBox.max.z),
    new THREE.Vector3(rockBox.min.x, rockBox.max.y, rockBox.min.z),
    new THREE.Vector3(rockBox.min.x, rockBox.max.y, rockBox.max.z),
    new THREE.Vector3(rockBox.max.x, rockBox.min.y, rockBox.min.z),
    new THREE.Vector3(rockBox.max.x, rockBox.min.y, rockBox.max.z),
    new THREE.Vector3(rockBox.max.x, rockBox.max.y, rockBox.min.z),
    new THREE.Vector3(rockBox.max.x, rockBox.max.y, rockBox.max.z)
  ];
  let maxR = 20.0;
  for (const c of corners) {
    const d = c.distanceTo(target);
    if (d > maxR) maxR = d;
  }
  return maxR;
}

function applyPhotoView() {
  activeView = 'photo';
  setActiveButton(btnPhoto);

  const vfovDeg = Number(SCENE.vfov_deg);
  if (MULTI_PIECE) {
    const camY = photoCamY;
    const pitchRad = Number(SCENE.pitch_up_deg || 0.0) * DEG;
    const optDir = new THREE.Vector3(0.0, Math.sin(pitchRad), -Math.cos(pitchRad)).normalize();

    setCameraProjection(vfovDeg, 0.1);
    camera.position.set(0.0, camY, 0.0);
    camera.rotation.set(pitchRad, 0.0, 0.0, 'XYZ');
    controls.target.copy(camera.position).addScaledVector(optDir, 60.0);
    photoCameraOrigin.copy(camera.position);
    syncControlsAfterPreset();
    return;
  }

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

  setCameraProjection(vfovDeg, 0.1);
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
  setCameraProjection(40, 0.2);
  const target = lhWorldAnchor;
  const maxR = maxPieceRadiusFrom(target);
  const dist = Math.max(140.0, maxR * 2.2);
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
  setCameraProjection(40, 0.2);
  const target = lhWorldAnchor;
  const maxR = maxPieceRadiusFrom(target);
  const dist = Math.max(85.0, maxR * 1.65);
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
  setCameraProjection(40, 0.2);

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

  const standX = lhWorldAnchor.x + dirX * 14.0;
  const standZ = lhWorldAnchor.z + dirZ * 14.0;
  const hitY = raycastSurfaceY(surfaceMeshes, standX, standZ, 500.0);
  const groundY = hitY !== null ? hitY : Math.max(lhSurfaceY, waterZ);
  const lhMidY = 0.5 * (lhWorldBaseY + lhWorldTopY);

  camera.position.set(standX, groundY + 1.7, standZ);
  controls.target.set(lhWorldAnchor.x, lhMidY, lhWorldAnchor.z);
  syncControlsAfterPreset();
}

function applyTopView() {
  activeView = 'top';
  setCompareVisible(false);
  setActiveButton(btnTop);
  setCameraProjection(40, 0.2);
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
    surfaceMeshes.push(obj);

    const geom = obj.geometry;
    if (geom && !geom.attributes.normal) {
      geom.computeVertexNormals();
    }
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

  const pieceFootprints = [];
  let domeBox = null;
  let landmassName = null;
  let landmassBox = null;
  let hasWholeLandmass = false;
  let groundMeshRef = null;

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

      // Apply yaw BEFORE measuring width, depth and height
      const yawDeg = Number(pCfg.yaw_deg || 0.0);
      pieceRoot.rotation.y = yawDeg * DEG;
      pieceGroup.updateMatrixWorld(true);

      const rawBox = new THREE.Box3().setFromObject(pieceGroup);
      const rawWidth = rawBox.max.x - rawBox.min.x;
      const rawHeight = rawBox.max.y - rawBox.min.y;

      let scaleX, scaleY, posX, posY, posZ;
      const isWholeLandmass = pCfg.width_m !== undefined && pCfg.width_m !== null;

      if (isWholeLandmass) {
        hasWholeLandmass = true;
        scaleX = Number(pCfg.width_m) / Math.max(rawWidth, 1e-6);
        const heightScale = (pCfg.height_scale !== undefined && pCfg.height_scale !== null)
          ? Number(pCfg.height_scale)
          : 1.0;
        scaleY = scaleX * heightScale;
        pieceGroup.scale.set(scaleX, scaleY, scaleX);
        pieceGroup.updateMatrixWorld(true);

        const scaledBox = new THREE.Box3().setFromObject(pieceGroup);
        const centerX = (pCfg.center_x_m !== undefined && pCfg.center_x_m !== null)
          ? Number(pCfg.center_x_m)
          : 0.0;
        const frontDist = (pCfg.front_distance_m !== undefined && pCfg.front_distance_m !== null)
          ? Number(pCfg.front_distance_m)
          : 10.0;

        posX = centerX - 0.5 * (scaledBox.min.x + scaledBox.max.x);
        posZ = -frontDist - scaledBox.max.z;
        if (pCfg.top_y_m !== undefined && pCfg.top_y_m !== null) {
          posY = Number(pCfg.top_y_m) - scaledBox.max.y;
        } else {
          posY = -1.0 - scaledBox.min.y;
        }
      } else {
        const [x0, y0, x1, y1] = pCfg.box_px.map(Number);
        const distM = Number(pCfg.distance_m);

        const targetWidthM = (x1 - x0) * 2.0 * distM * camBasis.tanHalfH;
        const targetHeightM = (y1 - y0) * 2.0 * distM * camBasis.tanHalfV;
        scaleX = targetWidthM / Math.max(rawWidth, 1e-6);

        const scaledHeightM = scaleX * rawHeight;
        let extraScaleY = 1.0;
        if (Math.abs(scaledHeightM - targetHeightM) / Math.max(targetHeightM, 1e-6) > 0.15) {
          extraScaleY = THREE.MathUtils.clamp(targetHeightM / Math.max(scaledHeightM, 1e-6), 0.7, 1.6);
        }
        scaleY = scaleX * extraScaleY;

        pieceGroup.scale.set(scaleX, scaleY, scaleX);
        pieceGroup.updateMatrixWorld(true);

        const scaledBox = new THREE.Box3().setFromObject(pieceGroup);
        const uc = 0.5 * (x0 + x1);
        const vc = 0.5 * (y0 + y1);
        const rayCenter = photoRayAtFraction(uc, vc);
        const centerPt = camBasis.camPos.clone().addScaledVector(rayCenter.dirPerDepth, distM);

        const cxScaled = 0.5 * (scaledBox.min.x + scaledBox.max.x);
        const cyScaled = 0.5 * (scaledBox.min.y + scaledBox.max.y);
        const czScaled = 0.5 * (scaledBox.min.z + scaledBox.max.z);

        posX = centerPt.x - cxScaled;
        posY = centerPt.y - cyScaled;
        posZ = centerPt.z - czScaled;
      }

      pieceGroup.position.set(posX, posY, posZ);
      pieceGroup.updateMatrixWorld(true);

      registerRockMeshes(pieceRoot, pCfg.name, maxAniso);
      assemblyGroup.add(pieceGroup);

      const finalBox = new THREE.Box3().setFromObject(pieceGroup);
      const finalSize = new THREE.Vector3();
      finalBox.getSize(finalSize);
      const finalCenter = new THREE.Vector3();
      finalBox.getCenter(finalCenter);

      pieceFootprints.push({
        name: pCfg.name,
        minX: finalBox.min.x,
        maxX: finalBox.max.x,
        minY: finalBox.min.y,
        maxY: finalBox.max.y,
        minZ: finalBox.min.z,
        maxZ: finalBox.max.z,
        cx: finalCenter.x,
        cz: finalCenter.z,
        rx: 0.5 * finalSize.x,
        rz: 0.5 * finalSize.z
      });

      if (String(pCfg.name || '').toLowerCase() === 'dome') {
        domeBox = finalBox.clone();
      }
      if (isWholeLandmass && landmassName === null) {
        landmassName = pCfg.name;
        landmassBox = finalBox.clone();
      }

      viewerState.pieces.push({
        name: pCfg.name,
        file: pCfg.file,
        scale: [scaleX, scaleY, scaleX],
        position: [posX, posY, posZ],
        size: [finalSize.x, finalSize.y, finalSize.z]
      });
    }

    // Build procedural rock ground under and between pieces unless a whole-landmass piece is present
    if (!hasWholeLandmass) {
      const { groundMesh, groundMat, clayMat } = buildGroundMesh(
        pieceFootprints,
        Number(SCENE.camera_height_above_sea_m),
        maxAniso
      );
      scene.add(groundMesh);
      groundMesh.updateMatrixWorld(true);
      groundMeshRef = groundMesh;
      surfaceMeshes.push(groundMesh);
      rockMaterialPairs.push({ mesh: groundMesh, rockMat: groundMat, clayMat });
      const gGeom = groundMesh.geometry;
      triangleCount += gGeom.index
        ? Math.round(gGeom.index.count / 3)
        : Math.round(gGeom.attributes.position.count / 3);
    }

    // Check if Photo camera would be inside or under the rock
    const surfUnderCam = raycastSurfaceY(rockMeshes, 0.0, 0.0, 500.0);
    if (surfUnderCam !== null && surfUnderCam > photoCamY - 1.2) {
      const raisedY = surfUnderCam + 1.6;
      console.log(
        `Photo camera raised from y=${photoCamY.toFixed(2)} m to y=${raisedY.toFixed(2)} m ` +
        `(rock surface under camera at y=${surfUnderCam.toFixed(2)} m)`
      );
      photoCamY = raisedY;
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

  // Locate lighthouse anchor
  let lhSpot = null;
  let lhHitPiece = null;
  if (MULTI_PIECE) {
    const domeMeshes = rockMeshes.filter(
      (m) => String(m.userData.pieceName || '').toLowerCase() === 'dome'
    );
    if (domeMeshes.length > 0 && domeBox) {
      const found = findLighthouseSpotOnDome(domeMeshes, domeBox);
      lhSpot = found.spot;
      lhHitPiece = found.method;
    } else if (landmassName !== null && landmassBox) {
      const lmMeshes = rockMeshes.filter((m) => m.userData.pieceName === landmassName);
      const found = findLighthouseSpotOnLandmass(lmMeshes, landmassBox);
      lhSpot = found.spot;
      lhHitPiece = found.method;
    } else {
      lhSpot = { x: rockCenter.x, y: rockBox.max.y, z: rockCenter.z };
      lhHitPiece = 'no-dome-fallback';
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
  if (groundMeshRef) {
    shadowBox.union(new THREE.Box3().setFromObject(groundMeshRef));
  }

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

    const snapNodes = [];
    collectSnapNodes(assetsRoot, snapNodes);
    for (const node of snapNodes) {
      node.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(node);
      if (box.isEmpty()) continue;
      const cx = 0.5 * (box.min.x + box.max.x);
      const cz = 0.5 * (box.min.z + box.max.z);
      const hitY = raycastSurfaceY(surfaceMeshes, cx, cz, 500.0);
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
    const baseWorld = new THREE.Vector3(lhWorldAnchor.x, lhSurfaceY, lhWorldAnchor.z);
    const topWorld = new THREE.Vector3(lhWorldAnchor.x, lhWorldTopY, lhWorldAnchor.z);
    const predBase = projectWorldToPhotoPixel(baseWorld);
    const predTop = projectWorldToPhotoPixel(topWorld);
    viewerState.lighthouseCheck = {
      hitPiece: lhHitPiece,
      baseWorld: [lhSpot.x, lhSpot.y, lhSpot.z],
      topY: lhWorldTopY,
      predictedBasePx: [predBase.x, predBase.y],
      predictedTopPx: [predTop.x, predTop.y],
      targetBasePx: SCENE.anchor.base_px,
      targetTopPx: SCENE.anchor.top_px
    };
    console.log(
      `Lighthouse placed via '${lhHitPiece}' at (${lhSpot.x.toFixed(2)}, ${lhSpot.y.toFixed(2)}, ${lhSpot.z.toFixed(2)}); ` +
      `base_px=(${predBase.x.toFixed(1)}, ${predBase.y.toFixed(1)}) vs (${SCENE.anchor.base_px[0]}, ${SCENE.anchor.base_px[1]}), ` +
      `top_px=(${predTop.x.toFixed(1)}, ${predTop.y.toFixed(1)}) vs (${SCENE.anchor.top_px[0]}, ${SCENE.anchor.top_px[1]})`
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
    if assets_path is not None:
        print(f"Embedding assets GLB from {assets_path}...")
        assets_bytes = assets_path.read_bytes()
        try:
            a_gltf, a_bin = parse_glb(assets_bytes)
            _, _, lh_bounds = extract_glb_geometry(a_gltf, a_bin, name_filter="lighthouse")
            print(f"Lighthouse asset height from {assets_path.name}: {float(lh_bounds['extents'][1]):.2f} m")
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
    ground_color_rgb: list[float] = [0.32, 0.30, 0.28]

    if multi_piece:
        print(f"Multi-piece mode: assembling {len(raw_pieces)} rock piece(s)")
        right_vec, up_vec, fwd_vec = camera_basis(pitch_up_deg)
        cam_pos = np.array([0.0, cam_y, 0.0], dtype=np.float64)
        tan_half_v = math.tan(0.5 * math.radians(vfov_deg))
        tan_half_h = photo_aspect * tan_half_v

        file_cache: dict[str, tuple[bytes, np.ndarray, np.ndarray, dict[str, Any], list[float] | None]] = {}
        piece_avg_colors: list[list[float]] = []
        total_verts = 0
        total_tris = 0

        for idx, piece in enumerate(raw_pieces):
            for req in ("name", "file"):
                if req not in piece:
                    raise KeyError(f"pieces[{idx}] is missing required key: {req}")
            name = str(piece["name"])
            orig_file_rel = str(piece["file"])
            yaw_deg = float(piece.get("yaw_deg", 0.0))
            is_whole_landmass = piece.get("width_m") is not None

            piece_path, chosen_rel = resolve_piece_path(work, orig_file_rel)
            if chosen_rel != orig_file_rel:
                print(f"  [{name}] Using decimated mesh {chosen_rel} instead of {orig_file_rel}")

            if chosen_rel not in file_cache:
                raw_bytes = piece_path.read_bytes()
                shrunk_bytes, p_verts, p_tris, p_bounds, avg_rgb = reencode_glb_textures(
                    raw_bytes, label=name
                )
                print(
                    f"  [{name}] GLB {chosen_rel}: {fmt_size(len(raw_bytes))} -> {fmt_size(len(shrunk_bytes))} "
                    f"({p_bounds['vertices']:,} verts, {p_bounds['triangles']:,} tris)"
                )
                file_cache[chosen_rel] = (shrunk_bytes, p_verts, p_tris, p_bounds, avg_rgb)
                piece_files_b64[chosen_rel] = base64.b64encode(shrunk_bytes).decode("ascii")
                piece_files_raw_len[chosen_rel] = len(shrunk_bytes)
                if avg_rgb is not None:
                    piece_avg_colors.append(avg_rgb)

            _, base_verts, base_tris, p_bounds, _ = file_cache[chosen_rel]
            total_verts += p_bounds["vertices"]
            total_tris += p_bounds["triangles"]

            # Apply yaw BEFORE measuring width, depth and height
            rot_verts = rotate_verts_y(base_verts, yaw_deg)
            r_min = rot_verts.min(axis=0)
            r_max = rot_verts.max(axis=0)
            raw_width = float(r_max[0] - r_min[0])
            raw_height = float(r_max[1] - r_min[1])

            if is_whole_landmass:
                piece_width_m = float(piece["width_m"])
                height_scale = float(piece.get("height_scale", 1.0))
                center_x_m = float(piece.get("center_x_m", 0.0))
                front_distance_m = float(piece.get("front_distance_m", 10.0))
                top_y_m = float(piece["top_y_m"]) if piece.get("top_y_m") is not None else None

                scale_x = piece_width_m / max(raw_width, 1e-6)
                scale_y = scale_x * height_scale

                pos_x = center_x_m - scale_x * 0.5 * float(r_min[0] + r_max[0])
                pos_z = -front_distance_m - scale_x * float(r_max[2])
                if top_y_m is not None:
                    pos_y = top_y_m - scale_y * float(r_max[1])
                else:
                    pos_y = -1.0 - scale_y * float(r_min[1])

                world_verts = np.empty_like(rot_verts)
                world_verts[:, 0] = rot_verts[:, 0] * scale_x + pos_x
                world_verts[:, 1] = rot_verts[:, 1] * scale_y + pos_y
                world_verts[:, 2] = rot_verts[:, 2] * scale_x + pos_z

                w_min = world_verts.min(axis=0)
                w_max = world_verts.max(axis=0)
                w_size = w_max - w_min

                surf_under_cam = raycast_surface_y_numpy(world_verts, base_tris, 0.0, 0.0)
                top_idx = int(np.argmax(world_verts[:, 1]))
                top_pt = world_verts[top_idx : top_idx + 1]
                top_px = project_verts_pixel_box(
                    top_pt, cam_pos, pitch_up_deg, vfov_deg, photo_w, photo_h
                )

                surf_str = f"{surf_under_cam:.2f} m" if surf_under_cam is not None else "none"
                print(
                    f"  Piece '{name}' [whole-landmass] ({chosen_rel}, yaw={yaw_deg:.1f} deg): "
                    f"scale=({scale_x:.4f}, {scale_y:.4f}, {scale_x:.4f}), "
                    f"pos=({pos_x:.2f}, {pos_y:.2f}, {pos_z:.2f}) m, "
                    f"size=({w_size[0]:.2f} x {w_size[1]:.2f} x {w_size[2]:.2f}) m, "
                    f"y=[{w_min[1]:.2f}, {w_max[1]:.2f}] m, z=[{w_min[2]:.2f}, {w_max[2]:.2f}] m"
                )
                print(
                    f"    surface under camera (0, 0): {surf_str}; "
                    f"highest point ({top_pt[0, 0]:.2f}, {top_pt[0, 1]:.2f}, {top_pt[0, 2]:.2f}) m "
                    f"-> pixel=({top_px[0]:.1f}, {top_px[1]:.1f})"
                )

                entry: dict[str, Any] = {
                    "name": name,
                    "file": chosen_rel,
                    "yaw_deg": yaw_deg,
                    "width_m": piece_width_m,
                    "height_scale": height_scale,
                    "center_x_m": center_x_m,
                    "front_distance_m": front_distance_m,
                }
                if top_y_m is not None:
                    entry["top_y_m"] = top_y_m
                normalized_pieces.append(entry)
            else:
                for req in ("box_px", "distance_m"):
                    if req not in piece:
                        raise KeyError(f"pieces[{idx}] is missing required key: {req}")
                box_px = [float(v) for v in piece["box_px"]]
                if len(box_px) != 4:
                    raise ValueError(
                        f"pieces[{idx}] ({name}) box_px must have 4 values, got {len(box_px)}"
                    )
                x0, y0, x1, y1 = box_px
                dist_m = float(piece["distance_m"])

                target_width_m = (x1 - x0) * 2.0 * dist_m * tan_half_h
                target_height_m = (y1 - y0) * 2.0 * dist_m * tan_half_v
                scale_x = target_width_m / max(raw_width, 1e-6)
                scaled_height_m = scale_x * raw_height

                extra_scale_y = 1.0
                if abs(scaled_height_m - target_height_m) / max(target_height_m, 1e-6) > 0.15:
                    extra_scale_y = max(0.7, min(1.6, target_height_m / max(scaled_height_m, 1e-6)))
                scale_y = scale_x * extra_scale_y

                uc = 0.5 * (x0 + x1)
                vc = 0.5 * (y0 + y1)
                ndc_xc = 2.0 * uc - 1.0
                ndc_yc = 1.0 - 2.0 * vc
                dir_per_depth = (
                    right_vec * (ndc_xc * tan_half_h)
                    + up_vec * (ndc_yc * tan_half_v)
                    + fwd_vec
                )
                center_pt = cam_pos + dist_m * dir_per_depth

                cx_scaled = scale_x * 0.5 * float(r_min[0] + r_max[0])
                cy_scaled = scale_y * 0.5 * float(r_min[1] + r_max[1])
                cz_scaled = scale_x * 0.5 * float(r_min[2] + r_max[2])

                pos_x = float(center_pt[0]) - cx_scaled
                pos_y = float(center_pt[1]) - cy_scaled
                pos_z = float(center_pt[2]) - cz_scaled

                world_verts = np.empty_like(rot_verts)
                world_verts[:, 0] = rot_verts[:, 0] * scale_x + pos_x
                world_verts[:, 1] = rot_verts[:, 1] * scale_y + pos_y
                world_verts[:, 2] = rot_verts[:, 2] * scale_x + pos_z

                w_min = world_verts.min(axis=0)
                w_max = world_verts.max(axis=0)
                w_size = w_max - w_min

                pred_box = project_verts_pixel_box(
                    world_verts, cam_pos, pitch_up_deg, vfov_deg, photo_w, photo_h
                )
                want_box = (x0 * photo_w, y0 * photo_h, x1 * photo_w, y1 * photo_h)

                print(
                    f"  Piece '{name}' ({chosen_rel}, yaw={yaw_deg:.1f} deg, dist={dist_m:.2f} m): "
                    f"scale=({scale_x:.4f}, {scale_y:.4f}, {scale_x:.4f}) [extra_y={extra_scale_y:.3f}], "
                    f"pos=({pos_x:.2f}, {pos_y:.2f}, {pos_z:.2f}) m, "
                    f"size=({w_size[0]:.2f} x {w_size[1]:.2f} x {w_size[2]:.2f}) m, "
                    f"y=[{w_min[1]:.2f}, {w_max[1]:.2f}] m"
                )
                print(
                    f"    pixel box: predicted=[{pred_box[0]:.1f}, {pred_box[1]:.1f}, {pred_box[2]:.1f}, {pred_box[3]:.1f}] "
                    f"vs wanted=[{want_box[0]:.1f}, {want_box[1]:.1f}, {want_box[2]:.1f}, {want_box[3]:.1f}]"
                )

                normalized_pieces.append(
                    {
                        "name": name,
                        "file": chosen_rel,
                        "box_px": box_px,
                        "distance_m": dist_m,
                        "yaw_deg": yaw_deg,
                    }
                )

        if piece_avg_colors:
            mean_rgb = np.mean(piece_avg_colors, axis=0) * 0.65
            ground_color_rgb = [float(max(0.0, min(1.0, c))) for c in mean_rgb]
        print(
            f"Ground material base RGB (piece avg -35%): "
            f"({ground_color_rgb[0]:.3f}, {ground_color_rgb[1]:.3f}, {ground_color_rgb[2]:.3f})"
        )
        print(f"Total assembled rock geometry: {total_verts:,} vertices, {total_tris:,} triangles")
    else:
        model_path = work / "model.glb"
        if not model_path.is_file():
            raise FileNotFoundError(
                f"scene.json has no 'pieces' and fallback model.glb not found: {model_path}"
            )
        print(f"Single-model fallback mode: loading and shrinking {model_path}...")
        raw_glb = model_path.read_bytes()
        shrunk_glb, _, _, bounds, _ = reencode_glb_textures(raw_glb)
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
        "ground_color_rgb": ground_color_rgb,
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
