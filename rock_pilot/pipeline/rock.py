import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.geometry import tessellate_polygon


def parse_args() -> argparse.Namespace:
    argv = sys.argv[1:]
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    parser = argparse.ArgumentParser(
        description="Build rock mesh in Blender, render check views, and export GLB."
    )
    parser.add_argument("--work", required=True, help="Work directory path.")
    parser.add_argument(
        "--grid",
        type=int,
        default=1536,
        help="Vertices per side of the height grid for the render mesh.",
    )
    parser.add_argument(
        "--detail-m",
        type=float,
        default=2.0,
        help="World-space size in metres covered by one repeat of detail.png.",
    )
    parser.add_argument(
        "--samples", type=int, default=48, help="Cycles render samples."
    )
    parser.add_argument(
        "--clay",
        action="store_true",
        help="Also render every view with matte grey (#9A9A9A) override.",
    )
    parser.add_argument(
        "--export-tris",
        type=int,
        default=300000,
        help="Target triangle count for decimated GLB export.",
    )
    return parser.parse_args(argv)


def _ensure_node_tree(id_block):
    if bpy.app.version < (5, 0, 0):
        id_block.use_nodes = True
    return id_block.node_tree


def _set_clamp_result(node, value: bool) -> None:
    if hasattr(node, "clamp_result"):
        node.clamp_result = value


def _resample_axis0(arr: np.ndarray, dst_n: int) -> np.ndarray:
    src_n = arr.shape[0]
    if src_n == dst_n:
        return arr.astype(np.float32, copy=True)

    if dst_n < src_n:
        if src_n % dst_n == 0:
            factor = src_n // dst_n
            new_shape = (dst_n, factor) + arr.shape[1:]
            return arr.reshape(new_shape).mean(axis=1, dtype=np.float64).astype(np.float32)

        # Exact continuous area average via linear interpolation of cumulative sum.
        prefix = np.zeros((src_n + 1,) + arr.shape[1:], dtype=np.float64)
        np.cumsum(arr, axis=0, dtype=np.float64, out=prefix[1:])

        edges = np.linspace(0.0, float(src_n), dst_n + 1, dtype=np.float64)
        idx0 = np.floor(edges).astype(np.int64)
        idx1 = np.minimum(idx0 + 1, src_n)
        frac = (edges - idx0).reshape((-1,) + (1,) * (arr.ndim - 1))
        vals = prefix[idx0] * (1.0 - frac) + prefix[idx1] * frac
        scale = float(src_n) / float(dst_n)
        return ((vals[1:] - vals[:-1]) / scale).astype(np.float32)

    # Upsampling via linear interpolation between pixel centers.
    coords = np.linspace(0.0, float(src_n - 1), dst_n, dtype=np.float64)
    idx0 = np.floor(coords).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, src_n - 1)
    frac = (coords - idx0).reshape((-1,) + (1,) * (arr.ndim - 1))
    return (arr[idx0] * (1.0 - frac) + arr[idx1] * frac).astype(np.float32)


def resample_2d(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    tmp = _resample_axis0(arr, target_h)
    tmp = np.swapaxes(tmp, 0, 1)
    tmp = _resample_axis0(tmp, target_w)
    return np.swapaxes(tmp, 0, 1)


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def load_mask_topdown(mask_path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(mask_path), check_existing=False)
    try:
        w, h = img.size[0], img.size[1]
        if w <= 0 or h <= 0:
            raise RuntimeError(f"Invalid mask image dimensions: {w}x{h}")
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        # Blender image pixels are bottom-to-top; flip so row 0 = top (+Y).
        mask_2d = buf.reshape((h, w, 4))[::-1, :, 0].copy()
    finally:
        bpy.data.images.remove(img)
    return mask_2d


def get_socket(sockets, name: str, sock_type: str | None = None):
    for s in sockets:
        if s.name == name and (sock_type is None or s.type == sock_type):
            return s
    raise KeyError(f"Socket '{name}' (type={sock_type}) not found.")


def _remove_pinch_vertices(quad_keep: np.ndarray) -> np.ndarray:
    qk = quad_keep.copy()
    for _ in range(64):
        a = qk[:-1, :-1]
        b = qk[:-1, 1:]
        c = qk[1:, :-1]
        d = qk[1:, 1:]
        pinch1 = a & d & (~b) & (~c)
        pinch2 = b & c & (~a) & (~d)
        if not (np.any(pinch1) or np.any(pinch2)):
            break
        qk[:-1, 1:] |= pinch1
        qk[:-1, :-1] |= pinch2
    return qk


def _signed_area_2d(xs: np.ndarray, ys: np.ndarray) -> float:
    return 0.5 * float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))


def build_rock_mesh(
    height_g: np.ndarray, mask_g: np.ndarray, size_m: float, skirt_z: float = -3.0
) -> tuple[bpy.types.Object, dict]:
    grid = height_g.shape[0]
    inside = mask_g >= 0.5

    # Count inside corners per quad; keep if >= 3 corners inside.
    inside_i = inside.astype(np.uint8)
    corner_count = (
        inside_i[:-1, :-1]
        + inside_i[:-1, 1:]
        + inside_i[1:, :-1]
        + inside_i[1:, 1:]
    )
    quad_keep = corner_count >= 3
    if not np.any(quad_keep):
        raise RuntimeError("Mask produced zero rock quads.")

    quad_keep = _remove_pinch_vertices(quad_keep)

    # Grid coordinates: row 0 = +Y (top of image), col 0 = -X (left of image).
    xs = np.linspace(-0.5 * size_m, 0.5 * size_m, grid, dtype=np.float32)
    ys = np.linspace(0.5 * size_m, -0.5 * size_m, grid, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    zz = height_g.astype(np.float32, copy=True)
    zz[~inside] = 0.0

    # Mark vertices referenced by kept quads and compact their indices.
    used = np.zeros((grid, grid), dtype=bool)
    used[:-1, :-1] |= quad_keep
    used[:-1, 1:] |= quad_keep
    used[1:, :-1] |= quad_keep
    used[1:, 1:] |= quad_keep

    v_idx_grid = np.full((grid, grid), -1, dtype=np.int32)
    n_top_verts = int(np.count_nonzero(used))
    v_idx_grid[used] = np.arange(n_top_verts, dtype=np.int32)

    top_verts = np.column_stack((xx[used], yy[used], zz[used])).astype(np.float32)

    # Build top quads in CCW winding (normal +Z): (bottom-left, bottom-right, top-right, top-left).
    qr, qc = np.nonzero(quad_keep)
    v_bl = v_idx_grid[qr + 1, qc]
    v_br = v_idx_grid[qr + 1, qc + 1]
    v_tr = v_idx_grid[qr, qc + 1]
    v_tl = v_idx_grid[qr, qc]
    top_quads = np.column_stack((v_bl, v_br, v_tr, v_tl)).astype(np.int32)

    # Extract directed boundary edges (u -> v) in CCW order of the top surface.
    gm1 = grid - 1
    south_b = np.zeros((gm1, gm1), dtype=bool)
    south_b[-1, :] = quad_keep[-1, :]
    south_b[:-1, :] = quad_keep[:-1, :] & (~quad_keep[1:, :])

    east_b = np.zeros((gm1, gm1), dtype=bool)
    east_b[:, -1] = quad_keep[:, -1]
    east_b[:, :-1] = quad_keep[:, :-1] & (~quad_keep[:, 1:])

    north_b = np.zeros((gm1, gm1), dtype=bool)
    north_b[0, :] = quad_keep[0, :]
    north_b[1:, :] = quad_keep[1:, :] & (~quad_keep[:-1, :])

    west_b = np.zeros((gm1, gm1), dtype=bool)
    west_b[:, 0] = quad_keep[:, 0]
    west_b[:, 1:] = quad_keep[:, 1:] & (~quad_keep[:, :-1])

    u_parts = []
    v_parts = []

    sr, sc = np.nonzero(south_b)
    if sr.size:
        u_parts.append(v_idx_grid[sr + 1, sc])
        v_parts.append(v_idx_grid[sr + 1, sc + 1])

    er, ec = np.nonzero(east_b)
    if er.size:
        u_parts.append(v_idx_grid[er + 1, ec + 1])
        v_parts.append(v_idx_grid[er, ec + 1])

    nr, nc = np.nonzero(north_b)
    if nr.size:
        u_parts.append(v_idx_grid[nr, nc + 1])
        v_parts.append(v_idx_grid[nr, nc])

    wr, wc = np.nonzero(west_b)
    if wr.size:
        u_parts.append(v_idx_grid[wr, wc])
        v_parts.append(v_idx_grid[wr + 1, wc])

    u_all = np.concatenate(u_parts)
    v_all = np.concatenate(v_parts)

    nxt = dict(zip(u_all.tolist(), v_all.tolist()))
    if len(nxt) != len(u_all):
        raise RuntimeError(
            f"Non-manifold boundary detected: {len(u_all)} edges, {len(nxt)} unique starts."
        )

    # Trace closed boundary loops.
    visited = set()
    loops: list[list[int]] = []
    for start in u_all.tolist():
        if start in visited:
            continue
        loop = []
        cur = start
        while cur not in visited:
            visited.add(cur)
            loop.append(cur)
            cur = nxt[cur]
        if cur != start:
            raise RuntimeError("Open boundary chain encountered while closing mesh.")
        loops.append(loop)

    # Create bottom vertices (extruded straight down to z = skirt_z) and skirt quads.
    bot_verts_list = []
    top_to_bot: dict[int, int] = {}
    skirt_quads_list = []
    next_vid = n_top_verts

    for loop in loops:
        for u in loop:
            top_to_bot[u] = next_vid
            bot_verts_list.append((top_verts[u, 0], top_verts[u, 1], skirt_z))
            next_vid += 1

    for loop in loops:
        n_l = len(loop)
        for i in range(n_l):
            u = loop[i]
            v = loop[(i + 1) % n_l]
            ub = top_to_bot[u]
            vb = top_to_bot[v]
            # Opposite to top edge u -> v, facing outward.
            skirt_quads_list.append((v, u, ub, vb))

    bot_verts = np.asarray(bot_verts_list, dtype=np.float32)
    all_verts = np.vstack((top_verts, bot_verts))
    skirt_quads = np.asarray(skirt_quads_list, dtype=np.int32)

    # Close the bottom at z = skirt_z.
    loop_areas = []
    for loop in loops:
        l_arr = np.asarray(loop, dtype=np.int32)
        loop_areas.append(_signed_area_2d(top_verts[l_arr, 0], top_verts[l_arr, 1]))
    has_holes = any(a < 0.0 for a in loop_areas)

    bot_loop_verts_parts = []
    bot_poly_sizes_list = []

    if not has_holes:
        # One flat n-gon per outer loop (reversed for -Z outward normal).
        for loop in loops:
            bot_loop = [top_to_bot[u] for u in reversed(loop)]
            bot_loop_verts_parts.append(np.asarray(bot_loop, dtype=np.int32))
            bot_poly_sizes_list.append(len(bot_loop))
    else:
        # Triangulate arbitrary outer + hole loops in 2D via Blender's scanfill.
        polylines = []
        flat_bot_ids = []
        for loop in loops:
            poly = []
            for u in loop:
                b_id = top_to_bot[u]
                flat_bot_ids.append(b_id)
                poly.append(Vector((float(all_verts[b_id, 0]), float(all_verts[b_id, 1]))))
            polylines.append(poly)

        tris = tessellate_polygon(polylines)
        tri_verts = []
        for i0, i1, i2 in tris:
            b0, b1, b2 = flat_bot_ids[i0], flat_bot_ids[i1], flat_bot_ids[i2]
            x0, y0 = float(all_verts[b0, 0]), float(all_verts[b0, 1])
            x1, y1 = float(all_verts[b1, 0]), float(all_verts[b1, 1])
            x2, y2 = float(all_verts[b2, 0]), float(all_verts[b2, 1])
            area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            if area2 > 0.0:
                tri_verts.extend((b0, b2, b1))
            else:
                tri_verts.extend((b0, b1, b2))
        bot_loop_verts_parts.append(np.asarray(tri_verts, dtype=np.int32))
        bot_poly_sizes_list.extend([3] * len(tris))

    bot_loop_verts = np.concatenate(bot_loop_verts_parts).astype(np.int32)
    bot_poly_sizes = np.asarray(bot_poly_sizes_list, dtype=np.int32)

    all_loop_verts = np.concatenate(
        (top_quads.ravel(), skirt_quads.ravel(), bot_loop_verts)
    ).astype(np.int32)
    n_quads_total = len(top_quads) + len(skirt_quads)
    loop_totals = np.concatenate(
        (np.full(n_quads_total, 4, dtype=np.int32), bot_poly_sizes)
    )
    loop_starts = np.empty_like(loop_totals)
    loop_starts[0] = 0
    if len(loop_totals) > 1:
        np.cumsum(loop_totals[:-1], out=loop_starts[1:])

    mesh = bpy.data.meshes.new("RockMesh")
    mesh.vertices.add(len(all_verts))
    mesh.vertices.foreach_set("co", all_verts.ravel())
    mesh.loops.add(len(all_loop_verts))
    mesh.loops.foreach_set("vertex_index", all_loop_verts)
    mesh.polygons.add(len(loop_totals))
    mesh.polygons.foreach_set("loop_start", loop_starts)
    mesh.polygons.foreach_set("loop_total", loop_totals)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(loop_totals), dtype=bool))
    mesh.update(calc_edges=True)

    # Recalculate normals outward and count non-manifold edges through bmesh.
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    non_manifold_edges = sum(1 for e in bm.edges if not e.is_manifold)
    bm.to_mesh(mesh)
    bm.free()

    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
    mesh.update()

    # Planar UV map from above: u = (x + size/2)/size, v = (y + size/2)/size.
    n_v = len(mesh.vertices)
    v_co = np.empty(n_v * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", v_co)
    v_co = v_co.reshape((n_v, 3))
    vert_uv = np.empty((n_v, 2), dtype=np.float32)
    vert_uv[:, 0] = (v_co[:, 0] + 0.5 * size_m) / size_m
    vert_uv[:, 1] = (v_co[:, 1] + 0.5 * size_m) / size_m

    n_l = len(mesh.loops)
    l_vi = np.empty(n_l, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", l_vi)
    loop_uvs = vert_uv[l_vi].ravel()

    uv_layer = mesh.uv_layers.new(name="UVMap")
    if hasattr(uv_layer, "uv"):
        uv_layer.uv.foreach_set("vector", loop_uvs)
    else:
        uv_layer.data.foreach_set("uv", loop_uvs)

    mesh.calc_loop_triangles()
    n_tris = len(mesh.loop_triangles)

    bbox_min = v_co.min(axis=0)
    bbox_max = v_co.max(axis=0)

    # Outcrop stats from the actual above-plane rock surface.
    rock_x = xx[inside]
    rock_y = yy[inside]
    rock_z = height_g[inside]
    rock_stats = {
        "n_verts": n_v,
        "n_tris": n_tris,
        "non_manifold_edges": non_manifold_edges,
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
        "outcrop_xmin": float(rock_x.min()),
        "outcrop_xmax": float(rock_x.max()),
        "outcrop_ymin": float(rock_y.min()),
        "outcrop_ymax": float(rock_y.max()),
        "outcrop_zmin": float(max(0.0, float(rock_z.min()))),
        "outcrop_zmax": float(rock_z.max()),
        "xs": xs,
        "ys": ys,
        "inside": inside,
    }

    rock_obj = bpy.data.objects.new("Rock", mesh)
    bpy.context.scene.collection.objects.link(rock_obj)
    return rock_obj, rock_stats


def _load_detail_image(detail_path: Path) -> tuple[bpy.types.Image, np.ndarray, np.ndarray]:
    detail_img = bpy.data.images.load(str(detail_path), check_existing=False)
    detail_img.colorspace_settings.name = "sRGB"
    w, h = detail_img.size[0], detail_img.size[1]
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Invalid detail image dimensions: {w}x{h}")
    buf = np.empty(w * h * 4, dtype=np.float32)
    detail_img.pixels.foreach_get(buf)
    rgb_srgb = buf.reshape((h, w, 4))[:, :, :3]
    mean_srgb = rgb_srgb.mean(axis=(0, 1), dtype=np.float64)
    mean_lin = srgb_to_linear(rgb_srgb).mean(axis=(0, 1), dtype=np.float64)
    detail_img.pack()
    return detail_img, mean_srgb, mean_lin


def _add_triplanar_detail_sample(
    nodes,
    links,
    sep_pos,
    tri_side_fac_out,
    tri_top_fac_out,
    detail_img: bpy.types.Image,
    scale_m: float,
    rot_deg: float,
    x_base: float,
    y_base: float,
):
    inv_scale = 1.0 / float(scale_m)
    rot_rad = math.radians(rot_deg)

    def _plane_tex(in_x, in_y, dy: float):
        comb = nodes.new("ShaderNodeCombineXYZ")
        comb.location = (x_base, y_base + dy)
        links.new(in_x, comb.inputs["X"])
        links.new(in_y, comb.inputs["Y"])

        mapping = nodes.new("ShaderNodeMapping")
        mapping.vector_type = "POINT"
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, rot_rad)
        mapping.inputs["Scale"].default_value = (inv_scale, inv_scale, 1.0)
        mapping.location = (x_base + 180, y_base + dy)
        links.new(comb.outputs["Vector"], mapping.inputs["Vector"])

        tex = nodes.new("ShaderNodeTexImage")
        tex.image = detail_img
        tex.extension = "MIRROR"
        tex.location = (x_base + 380, y_base + dy)
        links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        return tex.outputs["Color"]

    col_xy = _plane_tex(sep_pos.outputs["X"], sep_pos.outputs["Y"], 260)
    col_xz = _plane_tex(sep_pos.outputs["X"], sep_pos.outputs["Z"], 0)
    col_yz = _plane_tex(sep_pos.outputs["Y"], sep_pos.outputs["Z"], -260)

    mix_side = nodes.new("ShaderNodeMix")
    mix_side.data_type = "RGBA"
    mix_side.blend_type = "MIX"
    mix_side.location = (x_base + 660, y_base - 80)
    links.new(tri_side_fac_out, mix_side.inputs[0])
    links.new(col_xz, get_socket(mix_side.inputs, "A", "RGBA"))
    links.new(col_yz, get_socket(mix_side.inputs, "B", "RGBA"))

    mix_all = nodes.new("ShaderNodeMix")
    mix_all.data_type = "RGBA"
    mix_all.blend_type = "MIX"
    mix_all.location = (x_base + 840, y_base + 40)
    links.new(tri_top_fac_out, mix_all.inputs[0])
    links.new(
        get_socket(mix_side.outputs, "Result", "RGBA"),
        get_socket(mix_all.inputs, "A", "RGBA"),
    )
    links.new(col_xy, get_socket(mix_all.inputs, "B", "RGBA"))
    return get_socket(mix_all.outputs, "Result", "RGBA")


def build_rock_material(
    albedo_path: Path,
    joints_path: Path,
    size_m: float,
    detail_path: Path | None = None,
    detail_m: float = 2.0,
) -> tuple[bpy.types.Material, bpy.types.Image, bpy.types.Image]:
    albedo_img = bpy.data.images.load(str(albedo_path), check_existing=False)
    albedo_img.colorspace_settings.name = "sRGB"

    joints_img = bpy.data.images.load(str(joints_path), check_existing=False)
    joints_img.colorspace_settings.name = "Non-Color"

    albedo_img.pack()
    joints_img.pack()

    detail_img = None
    detail_mean_lin = None
    if detail_path is not None and detail_path.is_file():
        detail_img, mean_srgb, detail_mean_lin = _load_detail_image(detail_path)
        print(
            f"Detail image mean colour: sRGB=({mean_srgb[0]:.4f}, {mean_srgb[1]:.4f}, {mean_srgb[2]:.4f}), "
            f"linear=({detail_mean_lin[0]:.4f}, {detail_mean_lin[1]:.4f}, {detail_mean_lin[2]:.4f})",
            flush=True,
        )

    mat = bpy.data.materials.new(name="Rock")
    nt = _ensure_node_tree(mat)
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out_node = nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (1300, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (980, 0)
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Metallic"].default_value = 0.0
    links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    # UV input for top projection and joints.
    uv_node = nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = "UVMap"
    uv_node.location = (-1600, 520)

    tex_top = nodes.new("ShaderNodeTexImage")
    tex_top.image = albedo_img
    tex_top.extension = "REPEAT"
    tex_top.location = (-1100, 520)
    links.new(uv_node.outputs["UV"], tex_top.inputs["Vector"])

    # World-space geometry for projections, steepness, and skirt detection.
    geom = nodes.new("ShaderNodeNewGeometry")
    geom.location = (-1800, -100)

    sep_nrm = nodes.new("ShaderNodeSeparateXYZ")
    sep_nrm.location = (-1400, -240)
    links.new(geom.outputs["Normal"], sep_nrm.inputs["Vector"])

    # Blend top vs side by normal.z: full side below 0.45, full top above 0.75.
    top_weight = nodes.new("ShaderNodeMapRange")
    top_weight.clamp = True
    top_weight.interpolation_type = "SMOOTHSTEP"
    top_weight.inputs["From Min"].default_value = 0.45
    top_weight.inputs["From Max"].default_value = 0.75
    top_weight.inputs["To Min"].default_value = 0.0
    top_weight.inputs["To Max"].default_value = 1.0
    top_weight.location = (-400, 320)
    links.new(sep_nrm.outputs["Z"], top_weight.inputs["Value"])

    # Joints texture (darkening + roughness variation).
    tex_joints = nodes.new("ShaderNodeTexImage")
    tex_joints.image = joints_img
    tex_joints.extension = "CLIP"
    tex_joints.location = (-600, 820)
    links.new(uv_node.outputs["UV"], tex_joints.inputs["Vector"])

    j_scale = nodes.new("ShaderNodeMath")
    j_scale.operation = "MULTIPLY"
    j_scale.inputs[1].default_value = 0.45
    j_scale.location = (-260, 820)
    links.new(tex_joints.outputs["Color"], j_scale.inputs[0])

    j_inv = nodes.new("ShaderNodeMath")
    j_inv.operation = "SUBTRACT"
    j_inv.inputs[0].default_value = 1.0
    j_inv.location = (-60, 820)
    links.new(j_scale.outputs["Value"], j_inv.inputs[1])

    # Roughness variation: joints 0.95, block tops 0.80.
    rough_map = nodes.new("ShaderNodeMapRange")
    rough_map.clamp = True
    rough_map.interpolation_type = "LINEAR"
    rough_map.inputs["From Min"].default_value = 0.0
    rough_map.inputs["From Max"].default_value = 1.0
    rough_map.inputs["To Min"].default_value = 0.80
    rough_map.inputs["To Max"].default_value = 0.95
    rough_map.location = (560, 620)
    links.new(tex_joints.outputs["Color"], rough_map.inputs["Value"])
    links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    if detail_img is not None and detail_mean_lin is not None:
        # World-space triplanar weights: |N|^4 normalized.
        abs_n = nodes.new("ShaderNodeVectorMath")
        abs_n.operation = "ABSOLUTE"
        abs_n.location = (-1600, -480)
        links.new(geom.outputs["Normal"], abs_n.inputs[0])

        n2 = nodes.new("ShaderNodeVectorMath")
        n2.operation = "MULTIPLY"
        n2.location = (-1420, -480)
        links.new(abs_n.outputs["Vector"], n2.inputs[0])
        links.new(abs_n.outputs["Vector"], n2.inputs[1])

        n4 = nodes.new("ShaderNodeVectorMath")
        n4.operation = "MULTIPLY"
        n4.location = (-1240, -480)
        links.new(n2.outputs["Vector"], n4.inputs[0])
        links.new(n2.outputs["Vector"], n4.inputs[1])

        sep_n4 = nodes.new("ShaderNodeSeparateXYZ")
        sep_n4.location = (-1060, -480)
        links.new(n4.outputs["Vector"], sep_n4.inputs["Vector"])

        w_xy = nodes.new("ShaderNodeMath")
        w_xy.operation = "ADD"
        w_xy.location = (-880, -440)
        links.new(sep_n4.outputs["X"], w_xy.inputs[0])
        links.new(sep_n4.outputs["Y"], w_xy.inputs[1])

        w_xy_eps = nodes.new("ShaderNodeMath")
        w_xy_eps.operation = "ADD"
        w_xy_eps.inputs[1].default_value = 1e-6
        w_xy_eps.location = (-700, -440)
        links.new(w_xy.outputs["Value"], w_xy_eps.inputs[0])

        tri_side_fac = nodes.new("ShaderNodeMath")
        tri_side_fac.operation = "DIVIDE"
        tri_side_fac.location = (-520, -440)
        links.new(sep_n4.outputs["X"], tri_side_fac.inputs[0])
        links.new(w_xy_eps.outputs["Value"], tri_side_fac.inputs[1])

        w_all = nodes.new("ShaderNodeMath")
        w_all.operation = "ADD"
        w_all.location = (-700, -600)
        links.new(w_xy_eps.outputs["Value"], w_all.inputs[0])
        links.new(sep_n4.outputs["Z"], w_all.inputs[1])

        tri_top_fac = nodes.new("ShaderNodeMath")
        tri_top_fac.operation = "DIVIDE"
        tri_top_fac.location = (-520, -600)
        links.new(sep_n4.outputs["Z"], tri_top_fac.inputs[0])
        links.new(w_all.outputs["Value"], tri_top_fac.inputs[1])

        sep_pos = nodes.new("ShaderNodeSeparateXYZ")
        sep_pos.location = (-1600, -820)
        links.new(geom.outputs["Position"], sep_pos.inputs["Vector"])

        # Copy 1: detail_m per repeat, 0 deg; Copy 2: 3.7 * detail_m, rotated 37 deg.
        detail_fine = _add_triplanar_detail_sample(
            nodes,
            links,
            sep_pos,
            tri_side_fac.outputs["Value"],
            tri_top_fac.outputs["Value"],
            detail_img,
            scale_m=detail_m,
            rot_deg=0.0,
            x_base=-1380,
            y_base=-960,
        )
        detail_coarse = _add_triplanar_detail_sample(
            nodes,
            links,
            sep_pos,
            tri_side_fac.outputs["Value"],
            tri_top_fac.outputs["Value"],
            detail_img,
            scale_m=3.7 * detail_m,
            rot_deg=37.0,
            x_base=-1380,
            y_base=-1800,
        )

        # Low-frequency noise to break up repetition between the two scales.
        mix_noise = nodes.new("ShaderNodeTexNoise")
        mix_noise.inputs["Scale"].default_value = 1.0 / (4.5 * float(detail_m))
        mix_noise.inputs["Detail"].default_value = 2.0
        mix_noise.inputs["Roughness"].default_value = 0.5
        mix_noise.location = (-720, -1380)
        links.new(geom.outputs["Position"], mix_noise.inputs["Vector"])

        noise_fac = nodes.new("ShaderNodeMapRange")
        noise_fac.clamp = True
        noise_fac.interpolation_type = "SMOOTHSTEP"
        noise_fac.inputs["From Min"].default_value = 0.30
        noise_fac.inputs["From Max"].default_value = 0.70
        noise_fac.inputs["To Min"].default_value = 0.0
        noise_fac.inputs["To Max"].default_value = 1.0
        noise_fac.location = (-520, -1380)
        links.new(mix_noise.outputs["Fac"], noise_fac.inputs["Value"])

        detail_mix = nodes.new("ShaderNodeMix")
        detail_mix.data_type = "RGBA"
        detail_mix.blend_type = "MIX"
        detail_mix.location = (-300, -1100)
        links.new(noise_fac.outputs["Result"], detail_mix.inputs[0])
        links.new(detail_fine, get_socket(detail_mix.inputs, "A", "RGBA"))
        links.new(detail_coarse, get_socket(detail_mix.inputs, "B", "RGBA"))
        detail_col_out = get_socket(detail_mix.outputs, "Result", "RGBA")

        # Detail colour divided by its linear mean colour (unclamped highlights up to 3.0).
        inv_mean = (
            1.0 / max(float(detail_mean_lin[0]), 1e-4),
            1.0 / max(float(detail_mean_lin[1]), 1e-4),
            1.0 / max(float(detail_mean_lin[2]), 1e-4),
        )
        ratio_mul = nodes.new("ShaderNodeVectorMath")
        ratio_mul.operation = "MULTIPLY"
        ratio_mul.inputs[1].default_value = inv_mean
        ratio_mul.location = (-100, -1040)
        links.new(detail_col_out, ratio_mul.inputs[0])

        ratio_lo = nodes.new("ShaderNodeVectorMath")
        ratio_lo.operation = "MAXIMUM"
        ratio_lo.inputs[1].default_value = (0.0, 0.0, 0.0)
        ratio_lo.location = (80, -1040)
        links.new(ratio_mul.outputs["Vector"], ratio_lo.inputs[0])

        ratio_hi = nodes.new("ShaderNodeVectorMath")
        ratio_hi.operation = "MINIMUM"
        ratio_hi.inputs[1].default_value = (3.0, 3.0, 3.0)
        ratio_hi.location = (250, -1040)
        links.new(ratio_lo.outputs["Vector"], ratio_hi.inputs[0])

        # Distance-dependent detail contrast: 1.0 within 25 m, fading to 0.35 beyond 80 m.
        cam_data = nodes.new("ShaderNodeCameraData")
        cam_data.location = (-440, -160)

        dist_t = nodes.new("ShaderNodeMapRange")
        dist_t.clamp = True
        dist_t.interpolation_type = "SMOOTHSTEP"
        dist_t.inputs["From Min"].default_value = 25.0
        dist_t.inputs["From Max"].default_value = 80.0
        dist_t.inputs["To Min"].default_value = 0.0
        dist_t.inputs["To Max"].default_value = 1.0
        dist_t.location = (-240, -160)
        links.new(cam_data.outputs["View Distance"], dist_t.inputs["Value"])

        dist_drop = nodes.new("ShaderNodeMath")
        dist_drop.operation = "MULTIPLY"
        dist_drop.inputs[1].default_value = 0.65
        dist_drop.location = (-60, -160)
        links.new(dist_t.outputs["Result"], dist_drop.inputs[0])

        detail_strength = nodes.new("ShaderNodeMath")
        detail_strength.operation = "SUBTRACT"
        detail_strength.inputs[0].default_value = 1.0
        detail_strength.location = (110, -160)
        links.new(dist_drop.outputs["Value"], detail_strength.inputs[1])

        top_ratio = nodes.new("ShaderNodeMix")
        top_ratio.data_type = "RGBA"
        top_ratio.blend_type = "MIX"
        _set_clamp_result(top_ratio, False)
        get_socket(top_ratio.inputs, "A", "RGBA").default_value = (1.0, 1.0, 1.0, 1.0)
        top_ratio.location = (280, 120)
        links.new(detail_strength.outputs["Value"], top_ratio.inputs[0])
        links.new(
            ratio_hi.outputs["Vector"], get_socket(top_ratio.inputs, "B", "RGBA")
        )

        # Top surface: plan-view colour * faded detail ratio, clamped.
        top_col = nodes.new("ShaderNodeMix")
        top_col.data_type = "RGBA"
        top_col.blend_type = "MULTIPLY"
        _set_clamp_result(top_col, True)
        top_col.inputs[0].default_value = 1.0
        top_col.location = (460, 320)
        links.new(tex_top.outputs["Color"], get_socket(top_col.inputs, "A", "RGBA"))
        links.new(
            get_socket(top_ratio.outputs, "Result", "RGBA"),
            get_socket(top_col.inputs, "B", "RGBA"),
        )

        # Steep side faces: triplanar detail as main colour, tinted to plan-view colour at (x, y).
        side_col = nodes.new("ShaderNodeMix")
        side_col.data_type = "RGBA"
        side_col.blend_type = "MULTIPLY"
        _set_clamp_result(side_col, True)
        side_col.inputs[0].default_value = 1.0
        side_col.location = (460, -40)
        links.new(tex_top.outputs["Color"], get_socket(side_col.inputs, "A", "RGBA"))
        links.new(
            ratio_hi.outputs["Vector"], get_socket(side_col.inputs, "B", "RGBA")
        )

        side_color_out = get_socket(side_col.outputs, "Result", "RGBA")
        top_color_out = get_socket(top_col.outputs, "Result", "RGBA")

        # Relief: plan-view bump (attenuated on steep walls) followed by detail bump (0.6, 0.02 m).
        rgb2bw_plan = nodes.new("ShaderNodeRGBToBW")
        rgb2bw_plan.location = (180, -360)
        links.new(tex_top.outputs["Color"], rgb2bw_plan.inputs["Color"])

        plan_bump_str = nodes.new("ShaderNodeMath")
        plan_bump_str.operation = "MULTIPLY"
        plan_bump_str.inputs[1].default_value = 0.25
        plan_bump_str.location = (180, -220)
        links.new(top_weight.outputs["Result"], plan_bump_str.inputs[0])

        bump_plan = nodes.new("ShaderNodeBump")
        bump_plan.location = (400, -340)
        bump_plan.inputs["Distance"].default_value = 0.03
        links.new(plan_bump_str.outputs["Value"], bump_plan.inputs["Strength"])
        links.new(rgb2bw_plan.outputs["Val"], bump_plan.inputs["Height"])

        rgb2bw_detail = nodes.new("ShaderNodeRGBToBW")
        rgb2bw_detail.location = (400, -560)
        links.new(detail_col_out, rgb2bw_detail.inputs["Color"])

        bump_detail = nodes.new("ShaderNodeBump")
        bump_detail.location = (660, -420)
        bump_detail.inputs["Strength"].default_value = 0.6
        bump_detail.inputs["Distance"].default_value = 0.02
        links.new(rgb2bw_detail.outputs["Val"], bump_detail.inputs["Height"])
        links.new(bump_plan.outputs["Normal"], bump_detail.inputs["Normal"])
        links.new(bump_detail.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        # Original fallback when detail.png is absent.
        pos_scale = nodes.new("ShaderNodeVectorMath")
        pos_scale.operation = "SCALE"
        pos_scale.inputs["Scale"].default_value = 1.0 / float(size_m)
        pos_scale.location = (-1200, 50)
        links.new(geom.outputs["Position"], pos_scale.inputs[0])

        sep_pos_scaled = nodes.new("ShaderNodeSeparateXYZ")
        sep_pos_scaled.location = (-1000, 50)
        links.new(pos_scale.outputs["Vector"], sep_pos_scaled.inputs["Vector"])

        add_x = nodes.new("ShaderNodeMath")
        add_x.operation = "ADD"
        add_x.inputs[1].default_value = 0.5
        add_x.location = (-820, 120)
        links.new(sep_pos_scaled.outputs["X"], add_x.inputs[0])

        add_y = nodes.new("ShaderNodeMath")
        add_y.operation = "ADD"
        add_y.inputs[1].default_value = 0.5
        add_y.location = (-820, -20)
        links.new(sep_pos_scaled.outputs["Y"], add_y.inputs[0])

        comb_xz = nodes.new("ShaderNodeCombineXYZ")
        comb_xz.location = (-640, 120)
        links.new(add_x.outputs["Value"], comb_xz.inputs["X"])
        links.new(sep_pos_scaled.outputs["Z"], comb_xz.inputs["Y"])

        comb_yz = nodes.new("ShaderNodeCombineXYZ")
        comb_yz.location = (-640, -60)
        links.new(add_y.outputs["Value"], comb_yz.inputs["X"])
        links.new(sep_pos_scaled.outputs["Z"], comb_yz.inputs["Y"])

        tex_xz = nodes.new("ShaderNodeTexImage")
        tex_xz.image = albedo_img
        tex_xz.extension = "REPEAT"
        tex_xz.location = (-440, 150)
        links.new(comb_xz.outputs["Vector"], tex_xz.inputs["Vector"])

        tex_yz = nodes.new("ShaderNodeTexImage")
        tex_yz.image = albedo_img
        tex_yz.extension = "REPEAT"
        tex_yz.location = (-440, -120)
        links.new(comb_yz.outputs["Vector"], tex_yz.inputs["Vector"])

        nx2 = nodes.new("ShaderNodeMath")
        nx2.operation = "MULTIPLY"
        nx2.location = (-800, -260)
        links.new(sep_nrm.outputs["X"], nx2.inputs[0])
        links.new(sep_nrm.outputs["X"], nx2.inputs[1])

        ny2 = nodes.new("ShaderNodeMath")
        ny2.operation = "MULTIPLY"
        ny2.location = (-800, -400)
        links.new(sep_nrm.outputs["Y"], ny2.inputs[0])
        links.new(sep_nrm.outputs["Y"], ny2.inputs[1])

        sum_xy = nodes.new("ShaderNodeMath")
        sum_xy.operation = "ADD"
        sum_xy.location = (-620, -340)
        links.new(nx2.outputs["Value"], sum_xy.inputs[0])
        links.new(ny2.outputs["Value"], sum_xy.inputs[1])

        sum_xy_eps = nodes.new("ShaderNodeMath")
        sum_xy_eps.operation = "ADD"
        sum_xy_eps.inputs[1].default_value = 1e-6
        sum_xy_eps.location = (-460, -340)
        links.new(sum_xy.outputs["Value"], sum_xy_eps.inputs[0])

        side_fac = nodes.new("ShaderNodeMath")
        side_fac.operation = "DIVIDE"
        side_fac.location = (-300, -300)
        links.new(nx2.outputs["Value"], side_fac.inputs[0])
        links.new(sum_xy_eps.outputs["Value"], side_fac.inputs[1])

        mix_side = nodes.new("ShaderNodeMix")
        mix_side.data_type = "RGBA"
        mix_side.blend_type = "MIX"
        mix_side.location = (-120, 40)
        links.new(side_fac.outputs["Value"], mix_side.inputs[0])
        links.new(tex_xz.outputs["Color"], get_socket(mix_side.inputs, "A", "RGBA"))
        links.new(tex_yz.outputs["Color"], get_socket(mix_side.inputs, "B", "RGBA"))

        side_color_out = get_socket(mix_side.outputs, "Result", "RGBA")
        top_color_out = tex_top.outputs["Color"]

    mix_top_side = nodes.new("ShaderNodeMix")
    mix_top_side.data_type = "RGBA"
    mix_top_side.blend_type = "MIX"
    mix_top_side.location = (640, 260)
    links.new(top_weight.outputs["Result"], mix_top_side.inputs[0])
    links.new(side_color_out, get_socket(mix_top_side.inputs, "A", "RGBA"))
    links.new(top_color_out, get_socket(mix_top_side.inputs, "B", "RGBA"))

    if detail_img is None:
        rgb2bw = nodes.new("ShaderNodeRGBToBW")
        rgb2bw.location = (440, -240)
        links.new(
            get_socket(mix_top_side.outputs, "Result", "RGBA"),
            rgb2bw.inputs["Color"],
        )
        bump = nodes.new("ShaderNodeBump")
        bump.location = (660, -240)
        bump.inputs["Strength"].default_value = 0.25
        bump.inputs["Distance"].default_value = 0.03
        links.new(rgb2bw.outputs["Val"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Joints darkening: colour * (1 - 0.45 * joints).
    mul_joints = nodes.new("ShaderNodeMix")
    mul_joints.data_type = "RGBA"
    mul_joints.blend_type = "MULTIPLY"
    _set_clamp_result(mul_joints, True)
    mul_joints.inputs[0].default_value = 1.0
    mul_joints.location = (760, 380)
    links.new(
        get_socket(mix_top_side.outputs, "Result", "RGBA"),
        get_socket(mul_joints.inputs, "A", "RGBA"),
    )
    links.new(j_inv.outputs["Value"], get_socket(mul_joints.inputs, "B", "RGBA"))

    # Skirt below z = 0: side colour darkened by 40% (* 0.6).
    skirt_dark = nodes.new("ShaderNodeMix")
    skirt_dark.data_type = "RGBA"
    skirt_dark.blend_type = "MULTIPLY"
    skirt_dark.inputs[0].default_value = 1.0
    get_socket(skirt_dark.inputs, "B", "RGBA").default_value = (0.6, 0.6, 0.6, 1.0)
    skirt_dark.location = (640, -40)
    links.new(side_color_out, get_socket(skirt_dark.inputs, "A", "RGBA"))

    sep_pos_world = nodes.new("ShaderNodeSeparateXYZ")
    sep_pos_world.location = (-1000, -540)
    links.new(geom.outputs["Position"], sep_pos_world.inputs["Vector"])

    is_skirt = nodes.new("ShaderNodeMapRange")
    is_skirt.clamp = True
    is_skirt.interpolation_type = "LINEAR"
    is_skirt.inputs["From Min"].default_value = -0.02
    is_skirt.inputs["From Max"].default_value = 0.0
    is_skirt.inputs["To Min"].default_value = 1.0
    is_skirt.inputs["To Max"].default_value = 0.0
    is_skirt.location = (420, -680)
    links.new(sep_pos_world.outputs["Z"], is_skirt.inputs["Value"])

    mix_final = nodes.new("ShaderNodeMix")
    mix_final.data_type = "RGBA"
    mix_final.blend_type = "MIX"
    mix_final.location = (840, 180)
    links.new(is_skirt.outputs["Result"], mix_final.inputs[0])
    links.new(
        get_socket(mul_joints.outputs, "Result", "RGBA"),
        get_socket(mix_final.inputs, "A", "RGBA"),
    )
    links.new(
        get_socket(skirt_dark.outputs, "Result", "RGBA"),
        get_socket(mix_final.inputs, "B", "RGBA"),
    )
    links.new(
        get_socket(mix_final.outputs, "Result", "RGBA"),
        bsdf.inputs["Base Color"],
    )

    return mat, albedo_img, joints_img


def build_world_and_lights(scene: bpy.types.Scene) -> Vector:
    # Sun at elevation 14 deg, azimuth from camera's left (west-southwest, 20 deg south of west).
    sun_el_rad = math.radians(14.0)
    sun_rot_rad = math.radians(70.0)  # Blender sky: 0 = South (-Y), 90 = West (-X)
    sun_dir = Vector(
        (
            -math.sin(sun_rot_rad) * math.cos(sun_el_rad),
            -math.cos(sun_rot_rad) * math.cos(sun_el_rad),
            math.sin(sun_el_rad),
        )
    ).normalized()

    # Color management: AgX preferred, fallback to Filmic.
    vm = scene.view_settings
    vt_items = [item.identifier for item in vm.bl_rna.properties["view_transform"].enum_items]
    if "AgX" in vt_items:
        vm.view_transform = "AgX"
    elif "Filmic" in vt_items:
        vm.view_transform = "Filmic"
    vm.exposure = 0.0

    # World: Nishita/Sky texture if available, else vertical evening gradient.
    world = bpy.data.worlds.new("EveningWorld")
    scene.world = world
    nt = _ensure_node_tree(world)
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    w_out = nodes.new("ShaderNodeOutputWorld")
    w_out.location = (500, 0)
    bg = nodes.new("ShaderNodeBackground")
    bg.location = (250, 0)
    links.new(bg.outputs["Background"], w_out.inputs["Surface"])

    used_sky = False
    try:
        sky = nodes.new("ShaderNodeTexSky")
        sky.location = (-100, 0)
        sky_types = [
            item.identifier for item in sky.bl_rna.properties["sky_type"].enum_items
        ]
        if "NISHITA" in sky_types:
            sky.sky_type = "NISHITA"
        elif "MULTIPLE_SCATTERING" in sky_types:
            sky.sky_type = "MULTIPLE_SCATTERING"
        elif "PREETHAM" in sky_types:
            sky.sky_type = "PREETHAM"
        if hasattr(sky, "sun_disc"):
            sky.sun_disc = False
        if hasattr(sky, "sun_elevation"):
            sky.sun_elevation = sun_el_rad
        if hasattr(sky, "sun_rotation"):
            sky.sun_rotation = sun_rot_rad
        if hasattr(sky, "air_density"):
            sky.air_density = 1.2
        if hasattr(sky, "dust_density"):
            sky.dust_density = 1.4
        if hasattr(sky, "ozone_density"):
            sky.ozone_density = 1.5
        links.new(sky.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.22
        used_sky = True
    except Exception:
        used_sky = False

    if not used_sky:
        tc = nodes.new("ShaderNodeTexCoord")
        tc.location = (-600, 0)
        sep = nodes.new("ShaderNodeSeparateXYZ")
        sep.location = (-400, 0)
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.location = (-150, 0)
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (0.55, 0.42, 0.32, 1.0)
        ramp.color_ramp.elements[1].position = 0.45
        ramp.color_ramp.elements[1].color = (0.14, 0.20, 0.36, 1.0)
        links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        links.new(sep.outputs["Z"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.8

    # Single evening sun light: warm but not orange.
    sun_data = bpy.data.lights.new(name="EveningSun", type="SUN")
    sun_data.energy = 4.8
    sun_data.color = (1.0, 0.90, 0.78)
    sun_data.angle = math.radians(0.8)
    sun_obj = bpy.data.objects.new(name="EveningSun", object_data=sun_data)
    sun_obj.location = (0.0, 0.0, 20.0)
    sun_obj.rotation_euler = (-sun_dir).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(sun_obj)

    return sun_dir


def build_water_plane(scene: bpy.types.Scene) -> bpy.types.Object:
    half = 2000.0
    z = -0.05
    verts = [
        (-half, -half, z),
        (half, -half, z),
        (half, half, z),
        (-half, half, z),
    ]
    mesh = bpy.data.meshes.new("WaterMesh")
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh.update()

    water_mat = bpy.data.materials.new(name="Water")
    nt = _ensure_node_tree(water_mat)
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.015, 0.028, 0.042, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.15
        bsdf.inputs["Metallic"].default_value = 0.0
        if "IOR" in bsdf.inputs:
            bsdf.inputs["IOR"].default_value = 1.333
    mesh.materials.append(water_mat)

    water_obj = bpy.data.objects.new("WaterPlane", mesh)
    scene.collection.objects.link(water_obj)
    return water_obj


def _aim_camera(cam_obj: bpy.types.Object, pos: Vector, target: Vector) -> None:
    cam_obj.location = pos
    direction = target - pos
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _create_camera(
    scene: bpy.types.Scene, name: str, cam_type: str = "PERSP"
) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new(name=name)
    cam_data.type = cam_type
    cam_data.sensor_width = 36.0
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_start = 0.1
    cam_data.clip_end = 10000.0
    cam_obj = bpy.data.objects.new(name=name, object_data=cam_data)
    scene.collection.objects.link(cam_obj)
    return cam_obj


def _sample_grid_bilinear(
    arr: np.ndarray, x: float, y: float, size_m: float
) -> float:
    grid = arr.shape[0]
    u = (x + 0.5 * size_m) / size_m * (grid - 1)
    v = (0.5 * size_m - y) / size_m * (grid - 1)
    u = float(np.clip(u, 0.0, grid - 1.0))
    v = float(np.clip(v, 0.0, grid - 1.0))
    c0 = int(math.floor(u))
    r0 = int(math.floor(v))
    c1 = min(c0 + 1, grid - 1)
    r1 = min(r0 + 1, grid - 1)
    fu = u - c0
    fv = v - r0
    return float(
        (1.0 - fv) * ((1.0 - fu) * arr[r0, c0] + fu * arr[r0, c1])
        + fv * ((1.0 - fu) * arr[r1, c0] + fu * arr[r1, c1])
    )


def _raycast_rock_dist(
    rock_obj: bpy.types.Object, origin: Vector, direction: Vector
) -> float:
    hit, loc, _nrm, _idx = rock_obj.ray_cast(origin, direction.normalized())
    if not hit:
        return float("inf")
    return float((loc - origin).length)


def _rock_surface_z(
    rock_obj: bpy.types.Object,
    height_g: np.ndarray,
    x: float,
    y: float,
    z_max: float,
    size_m: float,
) -> float:
    hit, loc, _nrm, _idx = rock_obj.ray_cast(
        Vector((x, y, z_max + 5.0)), Vector((0.0, 0.0, -1.0))
    )
    if hit:
        return float(loc.z)
    return _sample_grid_bilinear(height_g, x, y, size_m)


def _find_close_camera_pose(
    rock_obj: bpy.types.Object,
    rock_stats: dict,
    height_g: np.ndarray,
    size_m: float,
) -> tuple[Vector, Vector]:
    cx = 0.5 * (rock_stats["outcrop_xmin"] + rock_stats["outcrop_xmax"])
    cy = 0.5 * (rock_stats["outcrop_ymin"] + rock_stats["outcrop_ymax"])
    z_max = rock_stats["outcrop_zmax"]
    inside_f = rock_stats["inside"].astype(np.float32)

    # Anchor point: 30% of the way from centre to southern edge.
    anchor_x = cx
    anchor_y = cy + 0.30 * (rock_stats["outcrop_ymin"] - cy)

    # Candidate standing positions radiating outward from anchor.
    cand_xy: list[tuple[float, float, float]] = [(anchor_x, anchor_y, 0.0)]
    for frac in (0.04, 0.08, 0.13, 0.19, 0.26, 0.34):
        rad = frac * size_m
        for k in range(16):
            ang = 2.0 * math.pi * k / 16.0
            px = anchor_x + rad * math.cos(ang)
            py = anchor_y + rad * math.sin(ang)
            if abs(px) <= 0.48 * size_m and abs(py) <= 0.48 * size_m:
                cand_xy.append((px, py, rad))

    # Candidate horizontal yaw offsets from due north-west (135 deg from +X).
    base_az = math.radians(135.0)
    yaw_offsets_deg = [
        0, 10, -10, 20, -20, 30, -30, 45, -45, 60, -60, 75, -75,
        90, -90, 120, -120, 150, -150, 180,
    ]
    probe_dists = np.linspace(3.0, 0.35 * size_m, 12)
    min_clearance = 3.0

    best_strict = None
    best_fallback = None

    for px, py, move_dist in cand_xy:
        if _sample_grid_bilinear(inside_f, px, py, size_m) < 0.9:
            continue
        pz = _rock_surface_z(rock_obj, height_g, px, py, z_max, size_m)
        if pz < 0.05:
            continue
        eye = Vector((px, py, pz + 1.7))

        for yaw_deg in yaw_offsets_deg:
            az = base_az + math.radians(yaw_deg)
            view_dir = Vector((math.cos(az), math.sin(az), 0.0)).normalized()
            axis_dist = _raycast_rock_dist(rock_obj, eye, view_dir)
            if axis_dist < min_clearance:
                continue

            # Check a small cone around the axis so no pillow protrudes right into the lens.
            cone_dists = [axis_dist]
            for d_yaw_deg, d_pitch_deg in (
                (-15.0, 0.0),
                (15.0, 0.0),
                (0.0, -10.0),
                (-12.0, -10.0),
                (12.0, -10.0),
            ):
                ry = az + math.radians(d_yaw_deg)
                rp = math.radians(d_pitch_deg)
                ray_d = Vector(
                    (
                        math.cos(ry) * math.cos(rp),
                        math.sin(ry) * math.cos(rp),
                        math.sin(rp),
                    )
                )
                cone_dists.append(_raycast_rock_dist(rock_obj, eye, ray_d))
            cone_min = min(cone_dists)

            # Fraction of probe distances ahead that lie over the rock surface.
            in_count = 0
            for d in probe_dists:
                qx = px + float(d) * view_dir.x
                qy = py + float(d) * view_dir.y
                if abs(qx) <= 0.49 * size_m and abs(qy) <= 0.49 * size_m:
                    if _sample_grid_bilinear(inside_f, qx, qy, size_m) >= 0.5:
                        in_count += 1
            rock_ahead_frac = in_count / float(len(probe_dists))

            cost = (move_dist / max(size_m, 1e-3)) + (abs(yaw_deg) / 120.0)
            if cone_min >= 2.2 and rock_ahead_frac >= 0.35:
                if best_strict is None or cost < best_strict[0]:
                    best_strict = (cost, eye, view_dir)
                if move_dist == 0.0 and yaw_deg == 0:
                    return eye, view_dir
            else:
                fb_cost = (
                    cost
                    - 0.5 * rock_ahead_frac
                    + max(0.0, 2.2 - cone_min)
                )
                if best_fallback is None or fb_cost < best_fallback[0]:
                    best_fallback = (fb_cost, eye, view_dir)

        if best_strict is not None and move_dist > 0.08 * size_m:
            break

    if best_strict is not None:
        return best_strict[1], best_strict[2]
    if best_fallback is not None:
        return best_fallback[1], best_fallback[2]

    # Guaranteed fallback from highest rock point looking horizontally NW.
    inside = rock_stats["inside"]
    xs = rock_stats["xs"]
    ys = rock_stats["ys"]
    masked_z = np.where(inside, height_g, -1e9)
    r_max, c_max = np.unravel_index(int(np.argmax(masked_z)), masked_z.shape)
    eye = Vector((float(xs[c_max]), float(ys[r_max]), float(height_g[r_max, c_max]) + 1.7))
    view_dir = Vector((math.cos(base_az), math.sin(base_az), 0.0)).normalized()
    return eye, view_dir


def build_cameras(
    scene: bpy.types.Scene,
    rock_obj: bpy.types.Object,
    rock_stats: dict,
    height_g: np.ndarray,
    size_m: float,
) -> dict[str, bpy.types.Object]:
    cx = 0.5 * (rock_stats["outcrop_xmin"] + rock_stats["outcrop_xmax"])
    cy = 0.5 * (rock_stats["outcrop_ymin"] + rock_stats["outcrop_ymax"])
    outcrop_w = max(1.0, rock_stats["outcrop_xmax"] - rock_stats["outcrop_xmin"])
    outcrop_d = max(1.0, rock_stats["outcrop_ymax"] - rock_stats["outcrop_ymin"])
    z_max = rock_stats["outcrop_zmax"]
    target_z = z_max / 3.0
    target_center = Vector((cx, cy, target_z))

    corners_xy = [
        Vector((rock_stats["outcrop_xmin"] - cx, rock_stats["outcrop_ymin"] - cy)),
        Vector((rock_stats["outcrop_xmax"] - cx, rock_stats["outcrop_ymin"] - cy)),
        Vector((rock_stats["outcrop_xmax"] - cx, rock_stats["outcrop_ymax"] - cy)),
        Vector((rock_stats["outcrop_xmin"] - cx, rock_stats["outcrop_ymax"] - cy)),
    ]

    dist = 0.95 * size_m
    eye_z = 4.0

    # 1. low: from south (-Y), eye 4 m, distance 0.95 * size_m, fills ~80% of frame width.
    cam_low = _create_camera(scene, "low", "PERSP")
    pos_low = Vector((cx, cy - dist, eye_z))
    _aim_camera(cam_low, pos_low, target_center)
    d_low = (pos_low - target_center).length
    focal_low = float(np.clip(0.80 * 36.0 * d_low / outcrop_w, 18.0, 120.0))
    cam_low.data.lens = focal_low

    # 2. side: same height and distance, rotated 110 degrees around vertical axis.
    cam_side = _create_camera(scene, "side", "PERSP")
    angle_rad = math.radians(-110.0)
    dx_side = dist * math.sin(angle_rad)
    dy_side = -dist * math.cos(angle_rad)
    pos_side = Vector((cx + dx_side, cy + dy_side, eye_z))
    _aim_camera(cam_side, pos_side, target_center)
    view_xy = Vector((target_center.x - pos_side.x, target_center.y - pos_side.y)).normalized()
    perp_xy = Vector((-view_xy.y, view_xy.x))
    projs = [c.dot(perp_xy) for c in corners_xy]
    side_span = max(1.0, max(projs) - min(projs))
    d_side = (pos_side - target_center).length
    focal_side = float(np.clip(0.80 * 36.0 * d_side / side_span, 18.0, 120.0))
    cam_side.data.lens = focal_side

    # 3. close: standing on rock (eye 1.7 m), ~30% from centre to southern edge,
    # looking horizontally north-west with >= 3 m ray-cast clearance, 35 mm lens.
    bpy.context.view_layer.update()
    cam_close = _create_camera(scene, "close", "PERSP")
    cam_close.data.lens = 35.0
    close_eye, close_dir = _find_close_camera_pose(
        rock_obj, rock_stats, height_g, size_m
    )
    _aim_camera(cam_close, close_eye, close_eye + close_dir * 10.0)

    # 4. oblique: drone view from 35 deg elevation at 0.7 * size_m from centre, from south-east.
    cam_oblique = _create_camera(scene, "oblique", "PERSP")
    d_oblique = 0.7 * size_m
    el_oblique = math.radians(35.0)
    horiz_oblique = d_oblique * math.cos(el_oblique)
    vert_oblique = d_oblique * math.sin(el_oblique)
    se_xy = math.sqrt(0.5)
    pos_oblique = Vector(
        (
            cx + horiz_oblique * se_xy,
            cy - horiz_oblique * se_xy,
            target_z + vert_oblique,
        )
    )
    _aim_camera(cam_oblique, pos_oblique, target_center)
    ob_view_xy = Vector(
        (target_center.x - pos_oblique.x, target_center.y - pos_oblique.y)
    ).normalized()
    ob_perp_xy = Vector((-ob_view_xy.y, ob_view_xy.x))
    ob_projs = [c.dot(ob_perp_xy) for c in corners_xy]
    ob_span = max(1.0, max(ob_projs) - min(ob_projs))
    focal_oblique = float(np.clip(0.80 * 36.0 * d_oblique / ob_span, 18.0, 120.0))
    cam_oblique.data.lens = focal_oblique

    # 5. top: straight down, orthographic, whole outcrop.
    cam_top = _create_camera(scene, "top", "ORTHO")
    cam_top.location = Vector((cx, cy, z_max + max(20.0, size_m)))
    cam_top.rotation_euler = (0.0, 0.0, 0.0)
    aspect = 1280.0 / 720.0
    cam_top.data.ortho_scale = max(outcrop_w, outcrop_d * aspect) * 1.12

    cameras = {
        "low": cam_low,
        "side": cam_side,
        "close": cam_close,
        "oblique": cam_oblique,
        "top": cam_top,
    }

    # Print camera position and nearest hit distance along each camera's view axis.
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for name in ("low", "side", "close", "oblique", "top"):
        cam_obj = cameras[name]
        cam_pos = cam_obj.matrix_world.translation.copy()
        cam_axis = (
            cam_obj.matrix_world.to_quaternion() @ Vector((0.0, 0.0, -1.0))
        ).normalized()
        hit, hit_loc, _hit_nrm, _hit_idx, hit_obj, _hit_mat = scene.ray_cast(
            depsgraph, cam_pos, cam_axis
        )
        if hit:
            hit_dist = (hit_loc - cam_pos).length
            hit_str = f"{hit_dist:.2f} m ({hit_obj.name})"
        else:
            hit_str = "inf (no hit)"
        print(
            f"View '{name}': camera_pos=({cam_pos.x:.2f}, {cam_pos.y:.2f}, {cam_pos.z:.2f}) m, "
            f"nearest_hit={hit_str}",
            flush=True,
        )

    return cameras


def render_views(
    scene: bpy.types.Scene,
    cameras: dict[str, bpy.types.Object],
    renders_dir: Path,
    samples: int,
    render_clay: bool,
) -> None:
    renders_dir.mkdir(parents=True, exist_ok=True)

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    if hasattr(scene.cycles, "denoiser"):
        denoiser_items = [
            item.identifier
            for item in scene.cycles.bl_rna.properties["denoiser"].enum_items
        ]
        if "OPENIMAGEDENOISE" in denoiser_items:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 92

    view_order = ["low", "side", "close", "oblique", "top"]
    for name in view_order:
        scene.camera = cameras[name]
        out_path = renders_dir / f"{name}.jpg"
        scene.render.filepath = str(out_path)
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        dt = time.perf_counter() - t0
        print(f"Rendered {name}.jpg in {dt:.2f} s", flush=True)

    if render_clay:
        clay_mat = bpy.data.materials.new(name="ClayOverride")
        nt = _ensure_node_tree(clay_mat)
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf is not None:
            # #9A9A9A sRGB -> linear
            lin_grey = float(srgb_to_linear(np.array(154.0 / 255.0)))
            bsdf.inputs["Base Color"].default_value = (lin_grey, lin_grey, lin_grey, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.85
            bsdf.inputs["Metallic"].default_value = 0.0

        scene.view_layers[0].material_override = clay_mat
        try:
            for name in view_order:
                scene.camera = cameras[name]
                out_path = renders_dir / f"{name}_clay.jpg"
                scene.render.filepath = str(out_path)
                t0 = time.perf_counter()
                bpy.ops.render.render(write_still=True)
                dt = time.perf_counter() - t0
                print(f"Rendered {name}_clay.jpg in {dt:.2f} s", flush=True)
        finally:
            scene.view_layers[0].material_override = None
            bpy.data.materials.remove(clay_mat)


def export_glb(
    scene: bpy.types.Scene,
    rock_obj: bpy.types.Object,
    work_dir: Path,
    albedo_img: bpy.types.Image,
    joints_img: bpy.types.Image,
    export_tris: int,
) -> None:
    # Bake albedo * (1 - 0.45 * joints) into one JPEG via numpy and bpy.data.images.
    aw, ah = albedo_img.size[0], albedo_img.size[1]
    a_buf = np.empty(aw * ah * 4, dtype=np.float32)
    albedo_img.pixels.foreach_get(a_buf)
    a_rgba = a_buf.reshape((ah, aw, 4))

    jw, jh = joints_img.size[0], joints_img.size[1]
    j_buf = np.empty(jw * jh * 4, dtype=np.float32)
    joints_img.pixels.foreach_get(j_buf)
    j_val = j_buf.reshape((jh, jw, 4))[:, :, 0]
    if jh != ah or jw != aw:
        j_val = resample_2d(j_val, ah, aw)
    j_val = np.clip(j_val, 0.0, 1.0)

    a_lin = srgb_to_linear(a_rgba[:, :, :3])
    baked_lin = a_lin * (1.0 - 0.45 * j_val[:, :, None])
    baked_srgb = linear_to_srgb(baked_lin)
    baked_rgba = np.ones((ah, aw, 4), dtype=np.float32)
    baked_rgba[:, :, :3] = baked_srgb

    baked_path = work_dir / "_export_albedo_baked.jpg"
    baked_img = bpy.data.images.new(
        name="RockExportAlbedo", width=aw, height=ah, alpha=False
    )
    baked_img.colorspace_settings.name = "sRGB"
    baked_img.pixels.foreach_set(baked_rgba.ravel())
    baked_img.filepath_raw = str(baked_path)
    baked_img.file_format = "JPEG"
    baked_img.save()

    # Decimated copy of the island.
    export_mesh = rock_obj.data.copy()
    export_obj = bpy.data.objects.new("RockExport", export_mesh)
    scene.collection.objects.link(export_obj)

    export_mesh.calc_loop_triangles()
    cur_tris = len(export_mesh.loop_triangles)
    if cur_tris > export_tris and export_tris > 0:
        mod = export_obj.modifiers.new(name="Decimate", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(1e-4, float(export_tris) / float(cur_tris))
        mod.use_collapse_triangulate = True

        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = export_obj.evaluated_get(depsgraph)
        decimated_mesh = bpy.data.meshes.new_from_object(
            eval_obj, preserve_all_data_layers=True, depsgraph=depsgraph
        )
        export_obj.modifiers.remove(mod)
        old_mesh = export_obj.data
        export_obj.data = decimated_mesh
        bpy.data.meshes.remove(old_mesh)

    export_obj.data.calc_loop_triangles()
    final_tris = len(export_obj.data.loop_triangles)
    print(f"Decimated export mesh: {final_tris} triangles", flush=True)

    # Simple Principled material with baked JPEG base colour.
    export_mat = bpy.data.materials.new(name="RockExportMat")
    nt = _ensure_node_tree(export_mat)
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out_node = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Metallic"].default_value = 0.0

    uv_node = nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = "UVMap"

    tex_node = nodes.new("ShaderNodeTexImage")
    tex_node.image = baked_img
    tex_node.extension = "REPEAT"

    links.new(uv_node.outputs["UV"], tex_node.inputs["Vector"])
    links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    export_obj.data.materials.clear()
    export_obj.data.materials.append(export_mat)

    # Select only export_obj so no camera, lights, or water plane are exported.
    for obj in scene.objects:
        obj.select_set(False)
    export_obj.select_set(True)
    bpy.context.view_layer.objects.active = export_obj

    glb_path = work_dir / "rock.glb"
    export_kwargs = {
        "filepath": str(glb_path),
        "export_format": "GLB",
        "use_selection": True,
        "export_yup": True,
        "export_cameras": False,
        "export_lights": False,
        "export_texcoords": True,
        "export_normals": True,
        "export_materials": "EXPORT",
    }
    op_props = bpy.ops.export_scene.gltf.get_rna_type().properties
    if "export_image_format" in op_props:
        export_kwargs["export_image_format"] = "AUTO"
    if "export_jpeg_quality" in op_props:
        export_kwargs["export_jpeg_quality"] = 90
    elif "export_image_quality" in op_props:
        export_kwargs["export_image_quality"] = 90

    try:
        bpy.ops.export_scene.gltf(**export_kwargs)
    finally:
        if baked_path.exists():
            baked_path.unlink()

    if not glb_path.exists():
        raise RuntimeError(f"GLB export failed: {glb_path} was not created.")
    glb_bytes = glb_path.stat().st_size
    print(
        f"Exported {glb_path.name}: {glb_bytes} bytes ({glb_bytes / (1024 * 1024):.2f} MB)",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    work_dir = Path(args.work).resolve()
    if not work_dir.is_dir():
        raise FileNotFoundError(f"Work directory does not exist: {work_dir}")

    height_path = work_dir / "height.npy"
    mask_path = work_dir / "mask.png"
    albedo_path = work_dir / "albedo.png"
    joints_path = work_dir / "joints.png"
    meta_path = work_dir / "meta.json"
    detail_path = work_dir / "detail.png"
    for p in (height_path, mask_path, albedo_path, joints_path, meta_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required input file: {p}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    size_m = float(meta["size_m"])
    res = int(meta["res"])
    grid = int(args.grid)
    if grid < 4:
        raise ValueError(f"--grid must be >= 4, got {grid}")
    if args.detail_m <= 0.0:
        raise ValueError(f"--detail-m must be > 0, got {args.detail_m}")

    print(
        f"Building rock from {work_dir} (size_m={size_m:.2f}, res={res}, grid={grid})",
        flush=True,
    )

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    height_raw = np.load(height_path).astype(np.float32)
    if height_raw.ndim != 2:
        raise ValueError(f"Expected 2D height.npy, got shape {height_raw.shape}")
    mask_raw = load_mask_topdown(mask_path)

    height_g = resample_2d(height_raw, grid, grid)
    mask_g = resample_2d(mask_raw, grid, grid)

    t0 = time.perf_counter()
    rock_obj, rock_stats = build_rock_mesh(height_g, mask_g, size_m)
    dt_mesh = time.perf_counter() - t0
    bmin = rock_stats["bbox_min"]
    bmax = rock_stats["bbox_max"]
    n_non_manifold = rock_stats["non_manifold_edges"]
    is_manifold = n_non_manifold == 0
    print(
        f"Mesh built in {dt_mesh:.2f} s: {rock_stats['n_verts']} vertices, "
        f"{rock_stats['n_tris']} triangles",
        flush=True,
    )
    print(
        f"Bounding box: min=({bmin[0]:.3f}, {bmin[1]:.3f}, {bmin[2]:.3f}) m, "
        f"max=({bmax[0]:.3f}, {bmax[1]:.3f}, {bmax[2]:.3f}) m",
        flush=True,
    )
    print(
        f"Manifold: {is_manifold} (non-manifold edges: {n_non_manifold})",
        flush=True,
    )

    rock_mat, albedo_img, joints_img = build_rock_material(
        albedo_path,
        joints_path,
        size_m,
        detail_path=detail_path if detail_path.is_file() else None,
        detail_m=float(args.detail_m),
    )
    rock_obj.data.materials.append(rock_mat)

    build_world_and_lights(scene)
    build_water_plane(scene)
    cameras = build_cameras(scene, rock_obj, rock_stats, height_g, size_m)

    renders_dir = work_dir / "renders"
    render_views(scene, cameras, renders_dir, args.samples, args.clay)

    scene.camera = cameras["low"]
    blend_path = work_dir / "rock.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"Saved {blend_path.name}", flush=True)

    export_glb(scene, rock_obj, work_dir, albedo_img, joints_img, args.export_tris)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
