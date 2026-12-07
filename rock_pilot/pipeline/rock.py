import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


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
        default=2048,
        help="Vertices per side of the height grid for the render mesh.",
    )
    parser.add_argument(
        "--detail-m",
        type=float,
        default=1.5,
        help="World-space size in metres covered by one repeat of the fine detail layer.",
    )
    parser.add_argument(
        "--samples", type=int, default=48, help="Cycles render samples."
    )
    parser.add_argument(
        "--clay",
        action="store_true",
        help="Also render every view with matte mid-grey (0.5) override.",
    )
    parser.add_argument(
        "--no-renders",
        action="store_true",
        help="Build mesh and material, save rock.blend and export rock.glb, but skip all renders and view-finding ray casts.",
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


def _interp_axis0_linear(arr: np.ndarray, dst_n: int) -> np.ndarray:
    src_n = arr.shape[0]
    if src_n == dst_n:
        return arr.astype(np.float32, copy=False)
    coords = np.linspace(0.0, float(src_n - 1), dst_n, dtype=np.float64)
    idx0 = np.floor(coords).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, src_n - 1)
    frac = (coords - idx0).reshape((-1,) + (1,) * (arr.ndim - 1))
    return (arr[idx0] * (1.0 - frac) + arr[idx1] * frac).astype(np.float32)


def resample_2d_bilinear(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    if arr.shape[0] == target_h and arr.shape[1] == target_w:
        return arr.astype(np.float32, copy=True)
    tmp = _interp_axis0_linear(arr.astype(np.float32, copy=False), target_h)
    tmp = np.swapaxes(tmp, 0, 1)
    tmp = _interp_axis0_linear(tmp, target_w)
    return np.swapaxes(tmp, 0, 1).copy()


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def get_socket(sockets, name: str, sock_type: str | None = None):
    for s in sockets:
        if s.name == name and (sock_type is None or s.type == sock_type):
            return s
    raise KeyError(f"Socket '{name}' (type={sock_type}) not found.")


def build_rock_mesh(
    height_g: np.ndarray, size_m: float, water_z: float = 0.0, deep_cutoff: float = -1.4
) -> tuple[bpy.types.Object, dict]:
    grid = height_g.shape[0]
    zz = height_g.astype(np.float32, copy=False)

    # Full grid; delete only faces whose four corners are all at or below deep_cutoff (-1.4 m).
    all_deep = (
        (zz[:-1, :-1] <= deep_cutoff)
        & (zz[:-1, 1:] <= deep_cutoff)
        & (zz[1:, :-1] <= deep_cutoff)
        & (zz[1:, 1:] <= deep_cutoff)
    )
    quad_keep = ~all_deep
    if not np.any(quad_keep):
        raise RuntimeError(
            f"All heightfield quads were at or below {deep_cutoff:.2f} m."
        )

    # Grid coordinates: row 0 = +Y (top of image), col 0 = -X (left of image).
    xs = np.linspace(-0.5 * size_m, 0.5 * size_m, grid, dtype=np.float32)
    ys = np.linspace(0.5 * size_m, -0.5 * size_m, grid, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)

    # Mark vertices referenced by kept quads and compact their indices.
    used = np.zeros((grid, grid), dtype=bool)
    used[:-1, :-1] |= quad_keep
    used[:-1, 1:] |= quad_keep
    used[1:, :-1] |= quad_keep
    used[1:, 1:] |= quad_keep

    v_idx_grid = np.full((grid, grid), -1, dtype=np.int32)
    n_verts = int(np.count_nonzero(used))
    v_idx_grid[used] = np.arange(n_verts, dtype=np.int32)

    verts = np.column_stack((xx[used], yy[used], zz[used])).astype(np.float32)

    # Build quads in CCW winding (normal +Z): (bottom-left, bottom-right, top-right, top-left).
    qr, qc = np.nonzero(quad_keep)
    v_bl = v_idx_grid[qr + 1, qc]
    v_br = v_idx_grid[qr + 1, qc + 1]
    v_tr = v_idx_grid[qr, qc + 1]
    v_tl = v_idx_grid[qr, qc]
    quads = np.column_stack((v_bl, v_br, v_tr, v_tl)).astype(np.int32)

    n_quads = len(quads)
    loop_verts = quads.ravel()
    loop_totals = np.full(n_quads, 4, dtype=np.int32)
    loop_starts = np.arange(0, n_quads * 4, 4, dtype=np.int32)

    mesh = bpy.data.meshes.new("RockMesh")
    mesh.vertices.add(n_verts)
    mesh.vertices.foreach_set("co", verts.ravel())
    mesh.loops.add(len(loop_verts))
    mesh.loops.foreach_set("vertex_index", loop_verts)
    mesh.polygons.add(n_quads)
    mesh.polygons.foreach_set("loop_start", loop_starts)
    mesh.polygons.foreach_set("loop_total", loop_totals)
    mesh.polygons.foreach_set("use_smooth", np.ones(n_quads, dtype=bool))
    mesh.update(calc_edges=True)

    # Planar UV map from above: u = (x + size/2)/size, v = (y + size/2)/size.
    vert_uv = np.empty((n_verts, 2), dtype=np.float32)
    vert_uv[:, 0] = (verts[:, 0] + 0.5 * size_m) / size_m
    vert_uv[:, 1] = (verts[:, 1] + 0.5 * size_m) / size_m
    loop_uvs = vert_uv[loop_verts].ravel()

    uv_layer = mesh.uv_layers.new(name="UVMap")
    if hasattr(uv_layer, "uv"):
        uv_layer.uv.foreach_set("vector", loop_uvs)
    else:
        uv_layer.data.foreach_set("uv", loop_uvs)

    n_tris = n_quads * 2
    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)

    # Outcrop stats from the above-water rock surface.
    above_water = zz > water_z
    if not np.any(above_water):
        above_water = zz > float(np.percentile(zz, 75))
    rock_x = xx[above_water]
    rock_y = yy[above_water]
    rock_z = zz[above_water]
    rock_stats = {
        "n_verts": n_verts,
        "n_tris": n_tris,
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
        "outcrop_xmin": float(rock_x.min()),
        "outcrop_xmax": float(rock_x.max()),
        "outcrop_ymin": float(rock_y.min()),
        "outcrop_ymax": float(rock_y.max()),
        "outcrop_zmin": float(rock_z.min()),
        "outcrop_zmax": float(rock_z.max()),
        "xs": xs,
        "ys": ys,
        "above_water": above_water,
        "water_z": water_z,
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
    detail_m: float = 1.5,
    water_z: float = 0.0,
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
    out_node.location = (1500, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (1180, 0)
    bsdf.inputs["Roughness"].default_value = 0.82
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

    # World-space geometry for projections, steepness, micro-noise, and wet band.
    geom = nodes.new("ShaderNodeNewGeometry")
    geom.location = (-1800, -100)

    sep_nrm = nodes.new("ShaderNodeSeparateXYZ")
    sep_nrm.location = (-1400, -240)
    links.new(geom.outputs["Normal"], sep_nrm.inputs["Vector"])

    sep_pos = nodes.new("ShaderNodeSeparateXYZ")
    sep_pos.location = (-1600, -820)
    links.new(geom.outputs["Position"], sep_pos.inputs["Vector"])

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

    # Joints texture darkening: 1 - 0.45 * joints.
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

    # Camera distance for distance-dependent detail and micro-normal fade.
    cam_data = nodes.new("ShaderNodeCameraData")
    cam_data.location = (-440, -160)

    # Plan-view bump (attenuated on steep walls).
    rgb2bw_plan = nodes.new("ShaderNodeRGBToBW")
    rgb2bw_plan.location = (100, -360)
    links.new(tex_top.outputs["Color"], rgb2bw_plan.inputs["Color"])

    plan_bump_str = nodes.new("ShaderNodeMath")
    plan_bump_str.operation = "MULTIPLY"
    plan_bump_str.inputs[1].default_value = 0.25
    plan_bump_str.location = (100, -220)
    links.new(top_weight.outputs["Result"], plan_bump_str.inputs[0])

    bump_plan = nodes.new("ShaderNodeBump")
    bump_plan.location = (300, -340)
    bump_plan.inputs["Distance"].default_value = 0.03
    links.new(plan_bump_str.outputs["Value"], bump_plan.inputs["Strength"])
    links.new(rgb2bw_plan.outputs["Val"], bump_plan.inputs["Height"])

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

        # Fine copy at detail_m (default 1.5 m), coarse copy at 4 * detail_m (6.0 m) rotated 37 deg.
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
            scale_m=4.0 * detail_m,
            rot_deg=37.0,
            x_base=-1380,
            y_base=-1800,
        )

        # Mix 60/40 everywhere (60% fine, 40% coarse) so both scales are always present.
        detail_mix = nodes.new("ShaderNodeMix")
        detail_mix.data_type = "RGBA"
        detail_mix.blend_type = "MIX"
        detail_mix.inputs[0].default_value = 0.40
        detail_mix.location = (-300, -1100)
        links.new(detail_fine, get_socket(detail_mix.inputs, "A", "RGBA"))
        links.new(detail_coarse, get_socket(detail_mix.inputs, "B", "RGBA"))
        detail_col_out = get_socket(detail_mix.outputs, "Result", "RGBA")

        # Detail ratio in linear colour: detail / mean_lin.
        inv_mean = (
            1.0 / max(float(detail_mean_lin[0]), 1e-4),
            1.0 / max(float(detail_mean_lin[1]), 1e-4),
            1.0 / max(float(detail_mean_lin[2]), 1e-4),
        )
        ratio_mul = nodes.new("ShaderNodeVectorMath")
        ratio_mul.operation = "MULTIPLY"
        ratio_mul.inputs[1].default_value = inv_mean
        ratio_mul.location = (-120, -1040)
        links.new(detail_col_out, ratio_mul.inputs[0])

        # Raise contrast: ratio = 1 + 2.2 * (ratio - 1) = 2.2 * ratio - 1.2, clamped to 0.35..1.7.
        ratio_scale = nodes.new("ShaderNodeVectorMath")
        ratio_scale.operation = "SCALE"
        ratio_scale.inputs["Scale"].default_value = 2.2
        ratio_scale.location = (40, -1040)
        links.new(ratio_mul.outputs["Vector"], ratio_scale.inputs[0])

        ratio_shift = nodes.new("ShaderNodeVectorMath")
        ratio_shift.operation = "ADD"
        ratio_shift.inputs[1].default_value = (-1.2, -1.2, -1.2)
        ratio_shift.location = (200, -1040)
        links.new(ratio_scale.outputs["Vector"], ratio_shift.inputs[0])

        ratio_lo = nodes.new("ShaderNodeVectorMath")
        ratio_lo.operation = "MAXIMUM"
        ratio_lo.inputs[1].default_value = (0.35, 0.35, 0.35)
        ratio_lo.location = (360, -1040)
        links.new(ratio_shift.outputs["Vector"], ratio_lo.inputs[0])

        ratio_clamped = nodes.new("ShaderNodeVectorMath")
        ratio_clamped.operation = "MINIMUM"
        ratio_clamped.inputs[1].default_value = (1.7, 1.7, 1.7)
        ratio_clamped.location = (520, -1040)
        links.new(ratio_lo.outputs["Vector"], ratio_clamped.inputs[0])

        # Darken plan-view colour slightly (* 0.88) so highlights have headroom.
        plan_dark = nodes.new("ShaderNodeVectorMath")
        plan_dark.operation = "SCALE"
        plan_dark.inputs["Scale"].default_value = 0.88
        plan_dark.location = (80, 460)
        links.new(tex_top.outputs["Color"], plan_dark.inputs[0])

        # Distance-dependent detail contrast for far views: 1.0 within 25 m, fading to 0.35 beyond 80 m.
        dist_t = nodes.new("ShaderNodeMapRange")
        dist_t.clamp = True
        dist_t.interpolation_type = "SMOOTHSTEP"
        dist_t.inputs["From Min"].default_value = 25.0
        dist_t.inputs["From Max"].default_value = 80.0
        dist_t.inputs["To Min"].default_value = 1.0
        dist_t.inputs["To Max"].default_value = 0.35
        dist_t.location = (-160, -160)
        links.new(cam_data.outputs["View Distance"], dist_t.inputs["Value"])

        top_ratio = nodes.new("ShaderNodeMix")
        top_ratio.data_type = "VECTOR"
        top_ratio.blend_type = "MIX"
        _set_clamp_result(top_ratio, False)
        get_socket(top_ratio.inputs, "A", "VECTOR").default_value = (1.0, 1.0, 1.0)
        top_ratio.location = (180, 120)
        links.new(dist_t.outputs["Result"], top_ratio.inputs[0])
        links.new(
            ratio_clamped.outputs["Vector"],
            get_socket(top_ratio.inputs, "B", "VECTOR"),
        )

        # Multiply plan_dark * ratio without clamping at 1.0 (clamp at 0.0..4.0).
        top_prod = nodes.new("ShaderNodeVectorMath")
        top_prod.operation = "MULTIPLY"
        top_prod.location = (380, 320)
        links.new(plan_dark.outputs["Vector"], top_prod.inputs[0])
        links.new(
            get_socket(top_ratio.outputs, "Result", "VECTOR"), top_prod.inputs[1]
        )

        top_hi = nodes.new("ShaderNodeVectorMath")
        top_hi.operation = "MINIMUM"
        top_hi.inputs[1].default_value = (4.0, 4.0, 4.0)
        top_hi.location = (520, 320)
        links.new(top_prod.outputs["Vector"], top_hi.inputs[0])

        side_prod = nodes.new("ShaderNodeVectorMath")
        side_prod.operation = "MULTIPLY"
        side_prod.location = (380, -40)
        links.new(plan_dark.outputs["Vector"], side_prod.inputs[0])
        links.new(ratio_clamped.outputs["Vector"], side_prod.inputs[1])

        side_hi = nodes.new("ShaderNodeVectorMath")
        side_hi.operation = "MINIMUM"
        side_hi.inputs[1].default_value = (4.0, 4.0, 4.0)
        side_hi.location = (520, -40)
        links.new(side_prod.outputs["Vector"], side_hi.inputs[0])

        top_color_out = top_hi.outputs["Vector"]
        side_color_out = side_hi.outputs["Vector"]

        # Roughness: 0.82 +/- 0.1 driven by detail luminance.
        rgb2bw_ratio = nodes.new("ShaderNodeRGBToBW")
        rgb2bw_ratio.location = (520, 660)
        links.new(ratio_clamped.outputs["Vector"], rgb2bw_ratio.inputs["Color"])

        dry_rough_node = nodes.new("ShaderNodeMapRange")
        dry_rough_node.clamp = True
        dry_rough_node.interpolation_type = "LINEAR"
        dry_rough_node.inputs["From Min"].default_value = 0.50
        dry_rough_node.inputs["From Max"].default_value = 1.50
        dry_rough_node.inputs["To Min"].default_value = 0.92
        dry_rough_node.inputs["To Max"].default_value = 0.72
        dry_rough_node.location = (700, 660)
        links.new(rgb2bw_ratio.outputs["Val"], dry_rough_node.inputs["Value"])
        dry_rough_out = dry_rough_node.outputs["Result"]

        # Chained detail bumps after plan-view bump: coarse (1.0, 0.035 m) then fine (1.0, 0.012 m).
        rgb2bw_coarse = nodes.new("ShaderNodeRGBToBW")
        rgb2bw_coarse.location = (320, -540)
        links.new(detail_coarse, rgb2bw_coarse.inputs["Color"])

        bump_coarse = nodes.new("ShaderNodeBump")
        bump_coarse.location = (520, -420)
        bump_coarse.inputs["Strength"].default_value = 1.0
        bump_coarse.inputs["Distance"].default_value = 0.035
        links.new(rgb2bw_coarse.outputs["Val"], bump_coarse.inputs["Height"])
        links.new(bump_plan.outputs["Normal"], bump_coarse.inputs["Normal"])

        rgb2bw_fine = nodes.new("ShaderNodeRGBToBW")
        rgb2bw_fine.location = (520, -640)
        links.new(detail_fine, rgb2bw_fine.inputs["Color"])

        bump_fine = nodes.new("ShaderNodeBump")
        bump_fine.location = (720, -460)
        bump_fine.inputs["Strength"].default_value = 1.0
        bump_fine.inputs["Distance"].default_value = 0.012
        links.new(rgb2bw_fine.outputs["Val"], bump_fine.inputs["Height"])
        links.new(bump_coarse.outputs["Normal"], bump_fine.inputs["Normal"])
        pre_micro_normal = bump_fine.outputs["Normal"]
    else:
        # Fallback when detail.png is absent.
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

        rough_map = nodes.new("ShaderNodeMapRange")
        rough_map.clamp = True
        rough_map.interpolation_type = "LINEAR"
        rough_map.inputs["From Min"].default_value = 0.0
        rough_map.inputs["From Max"].default_value = 1.0
        rough_map.inputs["To Min"].default_value = 0.80
        rough_map.inputs["To Max"].default_value = 0.95
        rough_map.location = (700, 660)
        links.new(tex_joints.outputs["Color"], rough_map.inputs["Value"])
        dry_rough_out = rough_map.outputs["Result"]
        pre_micro_normal = bump_plan.outputs["Normal"]

    # Procedural micro-normal for the nearest metres: Noise scale 180/m, detail 6,
    # bump distance 0.003 m, strength 0.5 faded out beyond 12 m of camera distance.
    micro_noise = nodes.new("ShaderNodeTexNoise")
    micro_noise.inputs["Scale"].default_value = 180.0
    micro_noise.inputs["Detail"].default_value = 6.0
    micro_noise.inputs["Roughness"].default_value = 0.6
    micro_noise.location = (680, -760)
    links.new(geom.outputs["Position"], micro_noise.inputs["Vector"])

    micro_fade = nodes.new("ShaderNodeMapRange")
    micro_fade.clamp = True
    micro_fade.interpolation_type = "SMOOTHSTEP"
    micro_fade.inputs["From Min"].default_value = 4.0
    micro_fade.inputs["From Max"].default_value = 12.0
    micro_fade.inputs["To Min"].default_value = 0.5
    micro_fade.inputs["To Max"].default_value = 0.0
    micro_fade.location = (680, -960)
    links.new(cam_data.outputs["View Distance"], micro_fade.inputs["Value"])

    bump_micro = nodes.new("ShaderNodeBump")
    bump_micro.location = (940, -500)
    bump_micro.inputs["Distance"].default_value = 0.003
    links.new(micro_fade.outputs["Result"], bump_micro.inputs["Strength"])
    links.new(micro_noise.outputs["Fac"], bump_micro.inputs["Height"])
    links.new(pre_micro_normal, bump_micro.inputs["Normal"])
    links.new(bump_micro.outputs["Normal"], bsdf.inputs["Normal"])

    # Blend top and side colours without clamping headroom.
    mix_top_side = nodes.new("ShaderNodeMix")
    mix_top_side.data_type = "VECTOR"
    mix_top_side.blend_type = "MIX"
    _set_clamp_result(mix_top_side, False)
    mix_top_side.location = (680, 220)
    links.new(top_weight.outputs["Result"], mix_top_side.inputs[0])
    links.new(side_color_out, get_socket(mix_top_side.inputs, "A", "VECTOR"))
    links.new(top_color_out, get_socket(mix_top_side.inputs, "B", "VECTOR"))

    # Joints darkening: colour * (1 - 0.45 * joints), preserving >1.0 highlights.
    mul_joints = nodes.new("ShaderNodeVectorMath")
    mul_joints.operation = "SCALE"
    mul_joints.location = (840, 260)
    links.new(
        get_socket(mix_top_side.outputs, "Result", "VECTOR"), mul_joints.inputs[0]
    )
    links.new(j_inv.outputs["Value"], mul_joints.inputs["Scale"])

    # Wet band below water_z + 0.35 m: darken base colour smoothly down to 0.55 at water_z
    # and lower roughness to 0.35.
    wet_fac = nodes.new("ShaderNodeMapRange")
    wet_fac.clamp = True
    wet_fac.interpolation_type = "SMOOTHSTEP"
    wet_fac.inputs["From Min"].default_value = float(water_z)
    wet_fac.inputs["From Max"].default_value = float(water_z) + 0.35
    wet_fac.inputs["To Min"].default_value = 1.0
    wet_fac.inputs["To Max"].default_value = 0.0
    wet_fac.location = (680, 420)
    links.new(sep_pos.outputs["Z"], wet_fac.inputs["Value"])

    wet_col_scale = nodes.new("ShaderNodeMapRange")
    wet_col_scale.clamp = True
    wet_col_scale.interpolation_type = "SMOOTHSTEP"
    wet_col_scale.inputs["From Min"].default_value = float(water_z)
    wet_col_scale.inputs["From Max"].default_value = float(water_z) + 0.35
    wet_col_scale.inputs["To Min"].default_value = 0.55
    wet_col_scale.inputs["To Max"].default_value = 1.0
    wet_col_scale.location = (840, 440)
    links.new(sep_pos.outputs["Z"], wet_col_scale.inputs["Value"])

    col_wet = nodes.new("ShaderNodeVectorMath")
    col_wet.operation = "SCALE"
    col_wet.location = (1000, 240)
    links.new(mul_joints.outputs["Vector"], col_wet.inputs[0])
    links.new(wet_col_scale.outputs["Result"], col_wet.inputs["Scale"])
    links.new(col_wet.outputs["Vector"], bsdf.inputs["Base Color"])

    rough_wet = nodes.new("ShaderNodeMix")
    rough_wet.data_type = "FLOAT"
    rough_wet.blend_type = "MIX"
    get_socket(rough_wet.inputs, "B", "VALUE").default_value = 0.35
    rough_wet.location = (940, 560)
    links.new(wet_fac.outputs["Result"], rough_wet.inputs[0])
    links.new(dry_rough_out, get_socket(rough_wet.inputs, "A", "VALUE"))
    links.new(
        get_socket(rough_wet.outputs, "Result", "VALUE"), bsdf.inputs["Roughness"]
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
    vt_items = [
        item.identifier for item in vm.bl_rna.properties["view_transform"].enum_items
    ]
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


def build_water_plane(scene: bpy.types.Scene, water_z: float = 0.0) -> bpy.types.Object:
    half = 2000.0
    z = float(water_z)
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
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out_node = nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (600, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (280, 0)
    bsdf.inputs["Base Color"].default_value = (0.012, 0.035, 0.045, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.06
    bsdf.inputs["Metallic"].default_value = 0.0
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = 1.33
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.0
    elif "Transmission" in bsdf.inputs:
        bsdf.inputs["Transmission"].default_value = 0.0
    links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    # Two sea bump layers: ~6 m swell and ~0.8 m chop, bump distance 0.08 m.
    geom = nodes.new("ShaderNodeNewGeometry")
    geom.location = (-860, -120)

    swell_map = nodes.new("ShaderNodeMapping")
    swell_map.vector_type = "POINT"
    swell_map.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(25.0))
    swell_map.inputs["Scale"].default_value = (1.0 / 6.0, 1.0 / 12.0, 1.0 / 6.0)
    swell_map.location = (-640, 40)
    links.new(geom.outputs["Position"], swell_map.inputs["Vector"])

    noise_swell = nodes.new("ShaderNodeTexNoise")
    noise_swell.inputs["Scale"].default_value = 1.0
    noise_swell.inputs["Detail"].default_value = 3.0
    noise_swell.inputs["Roughness"].default_value = 0.45
    noise_swell.location = (-400, 60)
    links.new(swell_map.outputs["Vector"], noise_swell.inputs["Vector"])

    noise_chop = nodes.new("ShaderNodeTexNoise")
    noise_chop.inputs["Scale"].default_value = 1.0 / 0.8
    noise_chop.inputs["Detail"].default_value = 5.0
    noise_chop.inputs["Roughness"].default_value = 0.55
    noise_chop.location = (-400, -200)
    links.new(geom.outputs["Position"], noise_chop.inputs["Vector"])

    mix_waves = nodes.new("ShaderNodeMix")
    mix_waves.data_type = "FLOAT"
    mix_waves.blend_type = "MIX"
    mix_waves.inputs[0].default_value = 0.35
    mix_waves.location = (-160, -80)
    links.new(noise_swell.outputs["Fac"], get_socket(mix_waves.inputs, "A", "VALUE"))
    links.new(noise_chop.outputs["Fac"], get_socket(mix_waves.inputs, "B", "VALUE"))

    bump = nodes.new("ShaderNodeBump")
    bump.location = (40, -120)
    bump.inputs["Strength"].default_value = 0.45
    bump.inputs["Distance"].default_value = 0.08
    links.new(
        get_socket(mix_waves.outputs, "Result", "VALUE"), bump.inputs["Height"]
    )
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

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


def _dir_from_az_pitch(az_rad: float, pitch_deg: float) -> Vector:
    pitch_rad = math.radians(pitch_deg)
    cp = math.cos(pitch_rad)
    return Vector(
        (math.cos(az_rad) * cp, math.sin(az_rad) * cp, math.sin(pitch_rad))
    ).normalized()


def _evaluate_camera_view(
    rock_obj: bpy.types.Object,
    eye: Vector,
    forward: Vector,
    lens_mm: float,
    water_z: float,
    grid_n: int = 9,
    aspect: float = 1280.0 / 720.0,
    sensor_width: float = 36.0,
) -> tuple[float, int, int, float, float]:
    fwd = forward.normalized()
    world_up = Vector((0.0, 0.0, 1.0))
    right = fwd.cross(world_up)
    if right.length < 1e-6:
        right = Vector((1.0, 0.0, 0.0))
    else:
        right.normalize()
    up = right.cross(fwd).normalized()

    sensor_height = sensor_width / aspect
    tan_hx = (0.5 * sensor_width) / float(lens_mm)
    tan_hy = (0.5 * sensor_height) / float(lens_mm)

    coords = np.linspace(-1.0 + 1.0 / grid_n, 1.0 - 1.0 / grid_n, grid_n)
    center_idx = grid_n // 2
    hit_count = 0
    center_dist = float("inf")
    min_hit_dist = float("inf")

    for j, v in enumerate(coords):
        for i, u in enumerate(coords):
            ray_dir = (
                fwd + (float(u) * tan_hx) * right + (float(v) * tan_hy) * up
            ).normalized()
            if eye.z > water_z and ray_dir.z < -1e-6:
                t_water = (water_z - eye.z) / ray_dir.z
            else:
                t_water = float("inf")

            hit, loc, _nrm, _idx = rock_obj.ray_cast(eye, ray_dir)
            d = float((loc - eye).length) if hit else float("inf")
            if hit and d < min_hit_dist:
                min_hit_dist = d
            if hit and d < t_water and loc.z > water_z - 1e-4:
                hit_count += 1
            if i == center_idx and j == center_idx:
                center_dist = d

    total_rays = grid_n * grid_n
    return hit_count / float(total_rays), hit_count, total_rays, center_dist, min_hit_dist


def _find_close_camera_pose(
    rock_obj: bpy.types.Object,
    rock_stats: dict,
    height_g: np.ndarray,
    size_m: float,
) -> tuple[Vector, Vector, float, int, int]:
    cx = 0.5 * (rock_stats["outcrop_xmin"] + rock_stats["outcrop_xmax"])
    cy = 0.5 * (rock_stats["outcrop_ymin"] + rock_stats["outcrop_ymax"])
    outcrop_w = max(1.0, rock_stats["outcrop_xmax"] - rock_stats["outcrop_xmin"])
    z_max = rock_stats["outcrop_zmax"]
    water_z = rock_stats["water_z"]
    xs = rock_stats["xs"]
    ys = rock_stats["ys"]
    above_water = rock_stats["above_water"]

    # Highest point of the rock.
    masked_z = np.where(above_water, height_g, -1e9)
    r_hi, c_hi = np.unravel_index(int(np.argmax(masked_z)), masked_z.shape)
    hi_x, hi_y = float(xs[c_hi]), float(ys[r_hi])

    # Southern and northern shores near the central meridian.
    xx, yy = np.meshgrid(xs, ys)
    strip = above_water & (np.abs(xx - cx) <= 0.15 * outcrop_w)
    if np.any(strip):
        south_y = float(yy[strip].min())
        north_y = float(yy[strip].max())
    else:
        south_y = rock_stats["outcrop_ymin"]
        north_y = rock_stats["outcrop_ymax"]

    # Primary standpoint: 35% of the way from centre to southern shore.
    sx = cx
    sy = cy + 0.35 * (south_y - cy)
    sz = _rock_surface_z(rock_obj, height_g, sx, sy, z_max, size_m)
    if sz <= water_z + 0.05:
        for frac in np.linspace(0.30, 0.0, 7):
            cand_y = cy + float(frac) * (south_y - cy)
            cand_z = _rock_surface_z(rock_obj, height_g, sx, cand_y, z_max, size_m)
            if cand_z > water_z + 0.05:
                sy, sz = cand_y, cand_z
                break

    def _primary_az_for(px: float, py: float) -> float:
        if math.hypot(hi_x - px, hi_y - py) >= 15.0:
            return math.atan2(hi_y - py, hi_x - px)
        far_ny = cy + 0.85 * (north_y - cy)
        return math.atan2(far_ny - py, cx - px)

    pitch_deg = -12.0
    lens_mm = 28.0
    compass_rad = [math.radians(a) for a in (0, 45, 90, 135, 180, 225, 270, 315)]

    eye0 = Vector((sx, sy, sz + 1.65))
    fwd0 = _dir_from_az_pitch(_primary_az_for(sx, sy), pitch_deg)
    share0, cnt0, tot0, cdist0, _min0 = _evaluate_camera_view(
        rock_obj, eye0, fwd0, lens_mm, water_z
    )
    if share0 >= 0.55 and cdist0 >= 2.5:
        return eye0, fwd0, share0, cnt0, tot0

    best_pass = None
    best_any = (share0 - (0.3 if cdist0 < 2.5 else 0.0), eye0, fwd0, share0, cnt0, tot0)

    # Try the eight compass directions from the primary standpoint.
    for az in compass_rad:
        fwd = _dir_from_az_pitch(az, pitch_deg)
        share, cnt, tot, cdist, mind = _evaluate_camera_view(
            rock_obj, eye0, fwd, lens_mm, water_z
        )
        score = share + 0.02 * min(mind, 3.0)
        if share >= 0.55 and cdist >= 2.5:
            if best_pass is None or score > best_pass[0]:
                best_pass = (score, eye0, fwd, share, cnt, tot)
        fb_score = share - (0.3 if cdist < 2.5 else 0.0)
        if fb_score > best_any[0]:
            best_any = (fb_score, eye0, fwd, share, cnt, tot)

    if best_pass is not None:
        return best_pass[1], best_pass[2], best_pass[3], best_pass[4], best_pass[5]

    # Try other seeded standpoints across dry rock.
    dry_pts = np.argwhere(height_g > water_z + 0.25)
    if dry_pts.size == 0:
        dry_pts = np.argwhere(above_water)
    rng = np.random.default_rng(1337)
    n_trials = min(48, len(dry_pts))
    chosen = rng.choice(len(dry_pts), size=n_trials, replace=False)

    for idx in chosen:
        r, c = int(dry_pts[idx, 0]), int(dry_pts[idx, 1])
        px, py = float(xs[c]), float(ys[r])
        pz = _rock_surface_z(rock_obj, height_g, px, py, z_max, size_m)
        if pz <= water_z + 0.05:
            continue
        eye = Vector((px, py, pz + 1.65))
        cand_azs = [_primary_az_for(px, py)] + compass_rad
        for az in cand_azs:
            fwd = _dir_from_az_pitch(az, pitch_deg)
            share, cnt, tot, cdist, mind = _evaluate_camera_view(
                rock_obj, eye, fwd, lens_mm, water_z
            )
            score = share + 0.02 * min(mind, 3.0)
            if share >= 0.55 and cdist >= 2.5:
                if best_pass is None or score > best_pass[0]:
                    best_pass = (score, eye, fwd, share, cnt, tot)
            fb_score = share - (0.3 if cdist < 2.5 else 0.0)
            if fb_score > best_any[0]:
                best_any = (fb_score, eye, fwd, share, cnt, tot)

    chosen_res = best_pass if best_pass is not None else best_any
    return chosen_res[1], chosen_res[2], chosen_res[3], chosen_res[4], chosen_res[5]


def _sliding_min_2d(arr: np.ndarray, rad: int) -> np.ndarray:
    h, w = arr.shape
    tmp = arr.copy()
    for d in range(1, rad + 1):
        tmp[d:, :] = np.minimum(tmp[d:, :], arr[:-d, :])
        tmp[:-d, :] = np.minimum(tmp[:-d, :], arr[d:, :])
    out = tmp.copy()
    for d in range(1, rad + 1):
        out[:, d:] = np.minimum(out[:, d:], tmp[:, :-d])
        out[:, :-d] = np.minimum(out[:, :-d], tmp[:, d:])
    return out


def _find_ground_camera_pose(
    rock_obj: bpy.types.Object,
    rock_stats: dict,
    height_g: np.ndarray,
    size_m: float,
) -> tuple[Vector, Vector, float, int, int]:
    z_max = rock_stats["outcrop_zmax"]
    water_z = rock_stats["water_z"]
    xs = rock_stats["xs"]
    ys = rock_stats["ys"]
    above_water = rock_stats["above_water"]

    # Downsample to ~0.4 m per pixel to locate the greatest local height difference within 4 m.
    ds = max(64, min(320, int(round(size_m / 0.4))))
    ds_h = resample_2d_bilinear(height_g, ds, ds)
    ds_xs = np.linspace(-0.5 * size_m, 0.5 * size_m, ds, dtype=np.float32)
    ds_ys = np.linspace(0.5 * size_m, -0.5 * size_m, ds, dtype=np.float32)
    ds_dx = size_m / float(ds - 1)
    rad = max(1, int(round(4.0 / ds_dx)))

    dry = ds_h > (water_z + 0.10)
    if not np.any(dry):
        dry = ds_h > water_z
    h_for_min = np.where(dry, ds_h, 1e9).astype(np.float32)
    local_min = _sliding_min_2d(h_for_min, rad)
    drop = np.where(dry & (local_min < 1e8), ds_h - local_min, -1.0)

    # Extract up to 30 spatially separated peaks of height difference within 4 m.
    flat_order = np.argsort(drop.ravel())[::-1]
    min_sep_px = max(2, int(round(5.0 / ds_dx)))
    features: list[tuple[float, float, float]] = []
    taken_rc: list[tuple[int, int]] = []
    for flat_idx in flat_order:
        r = int(flat_idx // ds)
        c = int(flat_idx % ds)
        val = float(drop[r, c])
        if val <= 0.0:
            break
        if any(
            (r - tr) * (r - tr) + (c - tc) * (c - tc) < min_sep_px * min_sep_px
            for tr, tc in taken_rc
        ):
            continue
        taken_rc.append((r, c))
        features.append((val, float(ds_xs[c]), float(ds_ys[r])))
        if len(features) >= 30:
            break

    lens_mm = 35.0
    pitch_deg = -5.0
    stand_dist = 4.0
    half_bound = 0.48 * size_m
    best_any = None

    for _diff_val, fx, fy in features:
        ring_cands = []
        for k in range(16):
            ang = 2.0 * math.pi * k / 16.0
            px = fx + stand_dist * math.cos(ang)
            py = fy + stand_dist * math.sin(ang)
            if abs(px) > half_bound or abs(py) > half_bound:
                continue
            pz = _rock_surface_z(rock_obj, height_g, px, py, z_max, size_m)
            if pz <= water_z + 0.05:
                continue
            ring_cands.append((pz, px, py))

        # Prefer standing on the lower side looking across at the boulder/riser.
        ring_cands.sort(key=lambda t: t[0])
        best_for_feature = None
        for pz, px, py in ring_cands:
            eye = Vector((px, py, pz + 0.5))
            az = math.atan2(fy - py, fx - px)
            fwd = _dir_from_az_pitch(az, pitch_deg)
            share, cnt, tot, cdist, mind = _evaluate_camera_view(
                rock_obj, eye, fwd, lens_mm, water_z
            )
            if share >= 0.55 and cdist >= 2.5 and mind >= 0.4:
                score = share + 0.03 * min(mind, 2.0)
                if best_for_feature is None or score > best_for_feature[0]:
                    best_for_feature = (score, eye, fwd, share, cnt, tot)
            fb_score = share - (0.3 if cdist < 2.5 else 0.0) - (0.2 if mind < 0.4 else 0.0)
            if best_any is None or fb_score > best_any[0]:
                best_any = (fb_score, eye, fwd, share, cnt, tot)

        if best_for_feature is not None:
            return (
                best_for_feature[1],
                best_for_feature[2],
                best_for_feature[3],
                best_for_feature[4],
                best_for_feature[5],
            )

    # Fallback: seeded standpoints across dry rock looking along the rock.
    dry_pts = np.argwhere(height_g > water_z + 0.20)
    if dry_pts.size == 0:
        dry_pts = np.argwhere(above_water)
    rng = np.random.default_rng(2025)
    n_trials = min(40, len(dry_pts))
    chosen = rng.choice(len(dry_pts), size=n_trials, replace=False)
    compass_rad = [math.radians(a) for a in (0, 45, 90, 135, 180, 225, 270, 315)]
    best_pass = None

    for idx in chosen:
        r, c = int(dry_pts[idx, 0]), int(dry_pts[idx, 1])
        px, py = float(xs[c]), float(ys[r])
        pz = _rock_surface_z(rock_obj, height_g, px, py, z_max, size_m)
        if pz <= water_z + 0.05:
            continue
        eye = Vector((px, py, pz + 0.5))
        for az in compass_rad:
            fwd = _dir_from_az_pitch(az, pitch_deg)
            share, cnt, tot, cdist, mind = _evaluate_camera_view(
                rock_obj, eye, fwd, lens_mm, water_z
            )
            if share >= 0.55 and cdist >= 2.5 and mind >= 0.4:
                score = share + 0.03 * min(mind, 2.0)
                if best_pass is None or score > best_pass[0]:
                    best_pass = (score, eye, fwd, share, cnt, tot)
            fb_score = share - (0.3 if cdist < 2.5 else 0.0)
            if best_any is None or fb_score > best_any[0]:
                best_any = (fb_score, eye, fwd, share, cnt, tot)

    chosen_res = best_pass if best_pass is not None else best_any
    return chosen_res[1], chosen_res[2], chosen_res[3], chosen_res[4], chosen_res[5]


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
    view_xy = Vector(
        (target_center.x - pos_side.x, target_center.y - pos_side.y)
    ).normalized()
    perp_xy = Vector((-view_xy.y, view_xy.x))
    projs = [c.dot(perp_xy) for c in corners_xy]
    side_span = max(1.0, max(projs) - min(projs))
    d_side = (pos_side - target_center).length
    focal_side = float(np.clip(0.80 * 36.0 * d_side / side_span, 18.0, 120.0))
    cam_side.data.lens = focal_side

    # 3. close: standing on rock (eye 1.65 m), ~35% from centre to southern shore,
    # pitched down 12 deg, 28 mm lens, >= 55% rock hit share and >= 2.5 m central clearance.
    bpy.context.view_layer.update()
    cam_close = _create_camera(scene, "close", "PERSP")
    cam_close.data.lens = 28.0
    close_eye, close_dir, close_share, close_cnt, close_tot = _find_close_camera_pose(
        rock_obj, rock_stats, height_g, size_m
    )
    _aim_camera(cam_close, close_eye, close_eye + close_dir * 10.0)
    print(
        f"View 'close' grid hit share: {close_share * 100.0:.1f}% ({close_cnt}/{close_tot} rays)",
        flush=True,
    )

    # 4. ground: eye 0.5 m above surface 4 m away from greatest height-difference riser/boulder,
    # pitched down 5 deg, 35 mm lens, >= 55% rock hit share.
    cam_ground = _create_camera(scene, "ground", "PERSP")
    cam_ground.data.lens = 35.0
    (
        ground_eye,
        ground_dir,
        ground_share,
        ground_cnt,
        ground_tot,
    ) = _find_ground_camera_pose(rock_obj, rock_stats, height_g, size_m)
    _aim_camera(cam_ground, ground_eye, ground_eye + ground_dir * 10.0)
    print(
        f"View 'ground' grid hit share: {ground_share * 100.0:.1f}% ({ground_cnt}/{ground_tot} rays)",
        flush=True,
    )

    # 5. oblique: drone view from 35 deg elevation at 0.7 * size_m from centre, from south-east.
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

    # 6. top: straight down, orthographic, whole outcrop.
    cam_top = _create_camera(scene, "top", "ORTHO")
    cam_top.location = Vector((cx, cy, z_max + max(20.0, size_m)))
    cam_top.rotation_euler = (0.0, 0.0, 0.0)
    aspect = 1280.0 / 720.0
    cam_top.data.ortho_scale = max(outcrop_w, outcrop_d * aspect) * 1.12

    cameras = {
        "low": cam_low,
        "side": cam_side,
        "close": cam_close,
        "ground": cam_ground,
        "oblique": cam_oblique,
        "top": cam_top,
    }

    # Print camera position and nearest hit distance along each camera's view axis.
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for name in ("low", "side", "close", "ground", "oblique", "top"):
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

    view_order = ["low", "side", "close", "ground", "oblique", "top"]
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
            bsdf.inputs["Base Color"].default_value = (0.5, 0.5, 0.5, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.95
            bsdf.inputs["Metallic"].default_value = 0.0
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.1
            elif "Specular" in bsdf.inputs:
                bsdf.inputs["Specular"].default_value = 0.1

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
    export_albedo_path: Path | None = None,
) -> None:
    # Bake albedo * (1 - 0.45 * joints) into one JPEG via numpy and bpy.data.images.
    if export_albedo_path is not None:
        src_albedo_img = bpy.data.images.load(
            str(export_albedo_path), check_existing=False
        )
        src_albedo_img.colorspace_settings.name = "sRGB"
        print(f"Baking export albedo from {export_albedo_path.name}", flush=True)
    else:
        src_albedo_img = albedo_img

    aw, ah = src_albedo_img.size[0], src_albedo_img.size[1]
    if aw <= 0 or ah <= 0:
        raise RuntimeError(f"Invalid export albedo image dimensions: {aw}x{ah}")
    a_buf = np.empty(aw * ah * 4, dtype=np.float32)
    src_albedo_img.pixels.foreach_get(a_buf)
    a_rgba = a_buf.reshape((ah, aw, 4))

    jw, jh = joints_img.size[0], joints_img.size[1]
    j_buf = np.empty(jw * jh * 4, dtype=np.float32)
    joints_img.pixels.foreach_get(j_buf)
    j_val = j_buf.reshape((jh, jw, 4))[:, :, 0]
    if jh != ah or jw != aw:
        j_val = resample_2d_bilinear(j_val, ah, aw)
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

    cur_tris = len(export_mesh.polygons) * 2
    if cur_tris > export_tris and export_tris > 0:
        mod = export_obj.modifiers.new(name="Decimate", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(1e-4, float(export_tris) / float(cur_tris))
        mod.use_collapse_triangulate = True

        bpy.context.view_layer.update()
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
    albedo_path = work_dir / "albedo.png"
    joints_path = work_dir / "joints.png"
    meta_path = work_dir / "meta.json"
    detail_path = work_dir / "detail.png"
    for p in (height_path, albedo_path, joints_path, meta_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required input file: {p}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    mode = str(meta.get("mode", ""))
    size_m = float(meta["size_m"])
    water_z = float(meta.get("water_z", 0.0))
    grid = int(args.grid)
    if grid < 4:
        raise ValueError(f"--grid must be >= 4, got {grid}")
    if args.detail_m <= 0.0:
        raise ValueError(f"--detail-m must be > 0, got {args.detail_m}")

    height_raw = np.load(height_path).astype(np.float32)
    if height_raw.ndim != 2:
        raise ValueError(f"Expected 2D height.npy, got shape {height_raw.shape}")
    res = int(meta.get("res", height_raw.shape[0]))

    print(
        f"Building rock from {work_dir} (mode={mode or 'default'}, size_m={size_m:.2f}, "
        f"res={res}, grid={grid}, water_z={water_z:.2f})",
        flush=True,
    )

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    height_g = resample_2d_bilinear(height_raw, grid, grid)

    t0 = time.perf_counter()
    rock_obj, rock_stats = build_rock_mesh(
        height_g, size_m, water_z=water_z, deep_cutoff=-1.4
    )
    dt_mesh = time.perf_counter() - t0
    bmin = rock_stats["bbox_min"]
    bmax = rock_stats["bbox_max"]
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

    rock_mat, albedo_img, joints_img = build_rock_material(
        albedo_path,
        joints_path,
        size_m,
        detail_path=detail_path if detail_path.is_file() else None,
        detail_m=float(args.detail_m),
        water_z=water_z,
    )
    rock_obj.data.materials.append(rock_mat)

    build_world_and_lights(scene)
    build_water_plane(scene, water_z=water_z)

    if args.no_renders:
        print("Skipping view-finding and Cycles renders (--no-renders).", flush=True)
    else:
        cameras = build_cameras(scene, rock_obj, rock_stats, height_g, size_m)
        renders_dir = work_dir / "renders"
        render_views(scene, cameras, renders_dir, args.samples, args.clay)
        scene.camera = cameras["low"]

    blend_path = work_dir / "rock.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"Saved {blend_path.name}", flush=True)

    export_albedo_path: Path | None = None
    if mode == "photo":
        graded_path = work_dir / "albedo_graded.png"
        if graded_path.is_file():
            export_albedo_path = graded_path

    export_glb(
        scene,
        rock_obj,
        work_dir,
        albedo_img,
        joints_img,
        args.export_tris,
        export_albedo_path=export_albedo_path,
    )
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
