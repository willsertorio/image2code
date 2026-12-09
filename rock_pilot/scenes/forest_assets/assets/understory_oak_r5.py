import argparse
import math
import os
import random
import sys

import bpy
import bmesh
from mathutils import Vector
import numpy as np
from PIL import Image


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = argv[1:]
    parser = argparse.ArgumentParser(description="Build understory_oak GLB asset.")
    parser.add_argument("--tex", required=True, help="Texture folder path")
    parser.add_argument("--out", required=True, help="Output GLB file path")
    return parser.parse_args(argv)


def prepare_foliage_rgba(src_path, dst_path):
    """Convert white-background foliage sheet to clean RGBA PNG with dilated edge RGB."""
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"Missing foliage texture: {src_path}")

    img = Image.open(src_path).convert("RGBA")
    arr = np.array(img, dtype=np.float32)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = max_c - min_c
    dist_white = np.sqrt((255.0 - r) ** 2 + (255.0 - g) ** 2 + (255.0 - b) ** 2)

    # Background is near-white and low saturation
    is_bg = (min_c > 220.0) & (sat < 28.0) | (dist_white < 38.0)
    alpha = np.where(is_bg, 0.0, 255.0)

    # Remove semi-white fringe pixels
    fringe = (~is_bg) & (min_c > 175.0) & (sat < 45.0)
    alpha[fringe] = 0.0

    rgb = arr[:, :, :3].copy()

    # Pull saturation down slightly on the bottom-right two autumn tiles (y >= H/2, x >= W/2)
    h, w, _ = rgb.shape
    aut_slice = rgb[h // 2 :, w // 2 :, :]
    lum = (
        0.299 * aut_slice[:, :, 0]
        + 0.587 * aut_slice[:, :, 1]
        + 0.114 * aut_slice[:, :, 2]
    )
    desat_factor = 0.25
    aut_slice[:, :, 0] = aut_slice[:, :, 0] * (1.0 - desat_factor) + lum * desat_factor
    aut_slice[:, :, 1] = aut_slice[:, :, 1] * (1.0 - desat_factor) + lum * desat_factor
    aut_slice[:, :, 2] = aut_slice[:, :, 2] * (1.0 - desat_factor) + lum * desat_factor
    rgb[h // 2 :, w // 2 :, :] = aut_slice

    # Dilate opaque RGB outward into transparent pixels to avoid white mipmap fringe
    mask = alpha > 128.0
    for _ in range(6):
        if np.all(mask):
            break
        acc = np.zeros_like(rgb)
        cnt = np.zeros(mask.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            shifted_mask = np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
            shifted_rgb = np.roll(np.roll(rgb, dy, axis=0), dx, axis=1)
            if dy == 1:
                shifted_mask[0, :] = False
            elif dy == -1:
                shifted_mask[-1, :] = False
            if dx == 1:
                shifted_mask[:, 0] = False
            elif dx == -1:
                shifted_mask[:, -1] = False
            acc += shifted_rgb * shifted_mask[:, :, None]
            cnt += shifted_mask.astype(np.float32)

        fill = (~mask) & (cnt > 0.0)
        if not np.any(fill):
            break
        rgb[fill] = acc[fill] / cnt[fill, None]
        mask[fill] = True

    out = np.zeros_like(arr, dtype=np.uint8)
    out[:, :, :3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    out[:, :, 3] = np.clip(alpha, 0.0, 255.0).astype(np.uint8)

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    Image.fromarray(out, mode="RGBA").save(dst_path, "PNG")
    return dst_path


def create_materials(bark_path, foliage_rgba_path):
    if not os.path.isfile(bark_path):
        raise FileNotFoundError(f"Missing bark texture: {bark_path}")

    # Wood material
    mat_wood = bpy.data.materials.new(name="wood")
    mat_wood.use_nodes = True
    nt_w = mat_wood.node_tree
    nt_w.nodes.clear()

    out_w = nt_w.nodes.new("ShaderNodeOutputMaterial")
    bsdf_w = nt_w.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_w.inputs["Roughness"].default_value = 0.9
    if "Specular IOR Level" in bsdf_w.inputs:
        bsdf_w.inputs["Specular IOR Level"].default_value = 0.25

    tex_w = nt_w.nodes.new("ShaderNodeTexImage")
    img_w = bpy.data.images.load(bark_path, check_existing=True)
    tex_w.image = img_w

    nt_w.links.new(tex_w.outputs["Color"], bsdf_w.inputs["Base Color"])
    nt_w.links.new(bsdf_w.outputs["BSDF"], out_w.inputs["Surface"])

    # Foliage material (texture multiplied by vertex color for top/underside/crevice shading)
    mat_fol = bpy.data.materials.new(name="foliage")
    mat_fol.use_nodes = True
    mat_fol.use_backface_culling = False
    if hasattr(mat_fol, "blend_method"):
        mat_fol.blend_method = "CLIP"
    if hasattr(mat_fol, "alpha_threshold"):
        mat_fol.alpha_threshold = 0.5

    nt_f = mat_fol.node_tree
    nt_f.nodes.clear()

    out_f = nt_f.nodes.new("ShaderNodeOutputMaterial")
    bsdf_f = nt_f.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_f.inputs["Roughness"].default_value = 0.8
    if "Specular IOR Level" in bsdf_f.inputs:
        bsdf_f.inputs["Specular IOR Level"].default_value = 0.2

    tex_f = nt_f.nodes.new("ShaderNodeTexImage")
    img_f = bpy.data.images.load(foliage_rgba_path, check_existing=True)
    tex_f.image = img_f

    vcol = nt_f.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "Col"

    mix_col = nt_f.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.blend_type = "MULTIPLY"
    mix_col.inputs["Factor"].default_value = 1.0

    # Clip alpha via Greater Than 0.5 so glTF exports alphaMode MASK reliably
    alpha_clip = nt_f.nodes.new("ShaderNodeMath")
    alpha_clip.operation = "GREATER_THAN"
    alpha_clip.inputs[1].default_value = 0.5

    nt_f.links.new(tex_f.outputs["Color"], mix_col.inputs[6])
    nt_f.links.new(vcol.outputs["Color"], mix_col.inputs[7])
    nt_f.links.new(mix_col.outputs[2], bsdf_f.inputs["Base Color"])
    nt_f.links.new(tex_f.outputs["Alpha"], alpha_clip.inputs[0])
    nt_f.links.new(alpha_clip.outputs["Value"], bsdf_f.inputs["Alpha"])
    nt_f.links.new(bsdf_f.outputs["BSDF"], out_f.inputs["Surface"])

    return mat_wood, mat_fol


def add_tapered_tube(bm, uv_layer, color_layer, points, radii, sides=7, mat_idx=0, v_scale=1.0, cap_tip=False):
    """Build a tapered, smooth-shaded tube along a 3D polyline with cylindrical UVs."""
    if len(points) < 2:
        return

    rings = []
    cum_len = 0.0
    prev_n = None
    white = (1.0, 1.0, 1.0, 1.0)

    for i, pt in enumerate(points):
        if i == 0:
            tangent = (points[1] - points[0]).normalized()
        elif i == len(points) - 1:
            tangent = (points[-1] - points[-2]).normalized()
            cum_len += (points[i] - points[i - 1]).length
        else:
            tangent = (points[i + 1] - points[i - 1]).normalized()
            cum_len += (points[i] - points[i - 1]).length

        if tangent.length < 1e-6:
            tangent = Vector((0.0, 0.0, 1.0))

        if prev_n is None:
            ref = Vector((1.0, 0.0, 0.0)) if abs(tangent.x) < 0.85 else Vector((0.0, 1.0, 0.0))
            normal = tangent.cross(ref).normalized()
        else:
            normal = prev_n - tangent * prev_n.dot(tangent)
            if normal.length < 1e-6:
                ref = Vector((1.0, 0.0, 0.0)) if abs(tangent.x) < 0.85 else Vector((0.0, 1.0, 0.0))
                normal = tangent.cross(ref).normalized()
            else:
                normal.normalize()

        binormal = tangent.cross(normal).normalized()
        prev_n = normal

        r = radii[i]
        ring = []
        for s in range(sides):
            ang = (2.0 * math.pi * s) / sides
            offset = (normal * math.cos(ang) + binormal * math.sin(ang)) * r
            v = bm.verts.new(pt + offset)
            ring.append(v)
        rings.append((ring, cum_len))

    for i in range(len(rings) - 1):
        r0, v0 = rings[i]
        r1, v1 = rings[i + 1]
        for s in range(sides):
            sn = (s + 1) % sides
            try:
                f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            except ValueError:
                continue
            f.material_index = mat_idx
            f.smooth = True
            u0 = s / sides
            u1 = (s + 1) / sides
            uvs = (
                (u0, v0 * v_scale),
                (u1, v0 * v_scale),
                (u1, v1 * v_scale),
                (u0, v1 * v_scale),
            )
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv
                loop[color_layer] = white

    if cap_tip and len(rings) >= 1:
        top_ring, v_top = rings[-1]
        tip_v = bm.verts.new(points[-1])
        for s in range(sides):
            sn = (s + 1) % sides
            try:
                f = bm.faces.new((top_ring[s], top_ring[sn], tip_v))
            except ValueError:
                continue
            f.material_index = mat_idx
            f.smooth = True
            u0 = s / sides
            u1 = (s + 1) / sides
            for loop, uv in zip(
                f.loops,
                ((u0, v_top * v_scale), (u1, v_top * v_scale), (0.5 * (u0 + u1), v_top * v_scale + 0.05)),
            ):
                loop[uv_layer].uv = uv
                loop[color_layer] = white


def add_foliage_card(bm, uv_layer, color_layer, center, normal, roll_rad, width, height, uv_rect, vcol, mat_idx=1):
    """Add a single double-sided quad foliage card with explicit roll in [-pi, pi]."""
    n = normal.normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(n.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    base_right = ref.cross(n).normalized()
    base_up = n.cross(base_right).normalized()

    cr = math.cos(roll_rad)
    sr = math.sin(roll_rad)
    right = base_right * cr + base_up * sr
    up = -base_right * sr + base_up * cr

    hw = 0.5 * width
    hh = 0.5 * height
    v0 = bm.verts.new(center - right * hw - up * hh)
    v1 = bm.verts.new(center + right * hw - up * hh)
    v2 = bm.verts.new(center + right * hw + up * hh)
    v3 = bm.verts.new(center - right * hw + up * hh)

    try:
        f = bm.faces.new((v0, v1, v2, v3))
    except ValueError:
        return
    f.material_index = mat_idx
    f.smooth = False

    u0, v0_uv, u1, v1_uv = uv_rect
    uvs = ((u0, v0_uv), (u1, v0_uv), (u1, v1_uv), (u0, v1_uv))
    for loop, uv in zip(f.loops, uvs):
        loop[uv_layer].uv = uv
        loop[color_layer] = vcol


def sample_curve(p0, p1, p2, steps):
    pts = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        p = (mt * mt) * p0 + (2.0 * mt * t) * p1 + (t * t) * p2
        pts.append(p)
    return pts


def tilt_normal_away(base_n, min_deg, max_deg, rng):
    """Tilt unit normal away from base_n by [min_deg, max_deg] in a random tangent direction."""
    n = base_n.normalized()
    ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.85 else Vector((0.0, 1.0, 0.0))
    t1 = n.cross(ref).normalized()
    t2 = n.cross(t1).normalized()
    ang = rng.uniform(0.0, 2.0 * math.pi)
    tilt = math.radians(rng.uniform(min_deg, max_deg))
    out = n * math.cos(tilt) + (t1 * math.cos(ang) + t2 * math.sin(ang)) * math.sin(tilt)
    return out.normalized()


def balance_footprint(lobes, crown_center_xy, max_ratio_diff=0.07):
    """Ensure the top-view X and Y extents of the crown differ by no more than max_ratio_diff."""
    min_x = min(c.x - rx for (c, rx, ry, rz, _) in lobes)
    max_x = max(c.x + rx for (c, rx, ry, rz, _) in lobes)
    min_y = min(c.y - ry for (c, rx, ry, rz, _) in lobes)
    max_y = max(c.y + ry for (c, rx, ry, rz, _) in lobes)

    ext_x = max_x - min_x
    ext_y = max_y - min_y
    if max(ext_x, ext_y) < 1e-4:
        return lobes

    if abs(ext_x - ext_y) / max(ext_x, ext_y) <= max_ratio_diff:
        return lobes

    target = 0.5 * (ext_x + ext_y)
    sx = target / ext_x
    sy = target / ext_y

    balanced = []
    for (c, rx, ry, rz, tag) in lobes:
        dx = (c.x - crown_center_xy.x) * sx
        dy = (c.y - crown_center_xy.y) * sy
        nc = Vector((crown_center_xy.x + dx, crown_center_xy.y + dy, c.z))
        balanced.append((nc, rx * (0.5 + 0.5 * sx), ry * (0.5 + 0.5 * sy), rz, tag))
    return balanced


def build_variant(name, seed, mat_wood, mat_fol, autumn=False, fixed_lean_deg=None):
    rng = random.Random(seed)

    # UV sub-rectangles for the 2x4 foliage sheet (v=1 is top row, v=0 is bottom row)
    pad = 0.014
    # Round rosette sprigs (4 tiles) for outer shell to avoid streaky/curly fringe strokes
    green_rosette_rects = [
        (0.50 + pad, 0.50 + pad, 0.75 - pad, 1.00 - pad),
        (0.75 + pad, 0.50 + pad, 1.00 - pad, 1.00 - pad),
        (0.00 + pad, 0.00 + pad, 0.25 - pad, 0.50 - pad),
        (0.25 + pad, 0.00 + pad, 0.50 - pad, 0.50 - pad),
    ]
    green_all_rects = green_rosette_rects + [
        (0.00 + pad, 0.50 + pad, 0.25 - pad, 1.00 - pad),
        (0.25 + pad, 0.50 + pad, 0.50 - pad, 1.00 - pad),
    ]
    autumn_rects = [
        (0.50 + pad, 0.00 + pad, 0.75 - pad, 0.50 - pad),
        (0.75 + pad, 0.00 + pad, 1.00 - pad, 0.50 - pad),
    ]

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    color_layer = bm.loops.layers.color.new("Col")

    # Tree overall dimensions (~9.0 m tall, crown width ~7.8-8.4 m, fork at 2.05-2.45 m)
    target_h = rng.uniform(8.8, 9.15)
    trunk_r_base = rng.uniform(0.172, 0.182)  # ~0.35 m diameter
    trunk_r_fork = trunk_r_base * rng.uniform(0.76, 0.82)
    fork_h = rng.uniform(2.05, 2.45)

    # Trunk lean from the base: 10 deg on variant 0, 6.5-14.5 deg on the others
    if fixed_lean_deg is not None:
        lean_deg = fixed_lean_deg
        lean_az = math.radians(38.0)
    else:
        lean_deg = rng.uniform(6.5, 14.5)
        lean_az = rng.uniform(0.0, 2.0 * math.pi)
    lean_ang = math.radians(lean_deg)
    lean_dir = Vector((math.cos(lean_az), math.sin(lean_az), 0.0))

    p_base = Vector((0.0, 0.0, 0.0))
    p_fork = lean_dir * (fork_h * math.tan(lean_ang)) + Vector((0.0, 0.0, fork_h))
    p_mid = (p_base + p_fork) * 0.5 + lean_dir * 0.03

    trunk_pts = sample_curve(p_base, p_mid, p_fork, 6)
    trunk_rads = []
    for i in range(len(trunk_pts)):
        t = i / (len(trunk_pts) - 1)
        flare = 1.24 if i == 0 else (1.06 if i == 1 else 1.0)
        r = (trunk_r_base * (1.0 - t) + trunk_r_fork * t) * flare
        trunk_rads.append(r)

    add_tapered_tube(bm, uv_layer, color_layer, trunk_pts, trunk_rads, sides=8, mat_idx=0, v_scale=0.65)

    # Offset crown centre 0.65-0.95 m in the lean direction
    crown_shift = rng.uniform(0.65, 0.95)
    crown_center_xy = lean_dir * crown_shift

    # Fit mass centres to a flattened ellipsoid (~8 m wide, ~5.5 m deep, centred at z ~5.65 m)
    # Ellipsoid semi-axes for lobe centres: R_xy = 2.65 m, R_z = 2.15 m
    ell_cz = 5.65
    base_az = rng.uniform(0.0, 2.0 * math.pi)
    lobes = []

    # 1) 4 protruding side cauliflower lobes at the widest waist (z = 5.1-5.6 m),
    #    pushed outward 0.6-0.8 m with 0.4-0.6 m dips between them
    n_side_bumps = 4
    for si in range(n_side_bumps):
        az = base_az + (2.0 * math.pi * si) / n_side_bumps + rng.uniform(-0.16, 0.16)
        rad_xy = 2.15 + rng.uniform(0.60, 0.80)  # 2.75-2.95 m -> outer edge ~3.9-4.1 m
        cz = rng.uniform(5.05, 5.55)
        cx = crown_center_xy.x + math.cos(az) * rad_xy
        cy = crown_center_xy.y + math.sin(az) * rad_xy
        rx = rng.uniform(1.00, 1.20)  # 2.0-2.4 m diameter
        ry = rx * rng.uniform(0.92, 1.08)
        rz = rng.uniform(0.92, 1.10)
        lobes.append((Vector((cx, cy, cz)), rx, ry, rz, "side_bump"))

    # 2) 4 diagonal mid-waist filler lobes tucked 0.5-0.75 m inward between the side bumps
    #    so the top view is a soft circle/polygon (no square corners, no deep notches)
    for di in range(4):
        az = base_az + (2.0 * math.pi * di) / 4.0 + math.pi / 4.0 + rng.uniform(-0.12, 0.12)
        rad_xy = rng.uniform(2.05, 2.35)
        cz = rng.uniform(5.20, 5.75)
        cx = crown_center_xy.x + math.cos(az) * rad_xy
        cy = crown_center_xy.y + math.sin(az) * rad_xy
        rx = rng.uniform(0.95, 1.12)
        ry = rx * rng.uniform(0.92, 1.08)
        rz = rng.uniform(0.92, 1.08)
        lobes.append((Vector((cx, cy, cz)), rx, ry, rz, "mid_fill"))

    # 3) 4 rounded upper-shoulder lobes pulled inward 0.8-1.0 m and down 0.4-0.6 m from a box corner
    #    giving each top shoulder a smooth 1.5-2 m radius curve
    for ui in range(4):
        az = base_az + (2.0 * math.pi * ui) / 4.0 + math.pi / 4.0 + rng.uniform(-0.15, 0.15)
        rad_xy = rng.uniform(1.35, 1.70)  # well inside the 2.85 m waist -> curved shoulder
        cz = rng.uniform(6.65, 7.10)
        cx = crown_center_xy.x + math.cos(az) * rad_xy
        cy = crown_center_xy.y + math.sin(az) * rad_xy
        rx = rng.uniform(0.98, 1.15)
        ry = rx * rng.uniform(0.92, 1.08)
        rz = rng.uniform(0.88, 1.05)
        lobes.append((Vector((cx, cy, cz)), rx, ry, rz, "upper_shoulder"))

    # 4) 3-4 upper cauliflower crown bumps pushed upward/outward 0.6-0.8 m on the top outline
    n_top_bumps = 4
    top_z_base = target_h - 1.18
    for ti in range(n_top_bumps):
        az = base_az + (2.0 * math.pi * ti) / n_top_bumps + rng.uniform(-0.22, 0.22)
        rad_xy = rng.uniform(0.65, 1.25)
        cz = top_z_base - rng.uniform(0.05, 0.48)
        cx = crown_center_xy.x + math.cos(az) * rad_xy
        cy = crown_center_xy.y + math.sin(az) * rad_xy
        rx = rng.uniform(0.95, 1.18)
        ry = rx * rng.uniform(0.92, 1.08)
        rz = rng.uniform(0.88, 1.06)
        lobes.append((Vector((cx, cy, cz)), rx, ry, rz, "top_bump"))

    # 5) 1 central interior core lobe so there are no hollow gaps from above
    lobes.append((Vector((crown_center_xy.x, crown_center_xy.y, ell_cz)), 1.45, 1.45, 1.25, "core"))

    # 6) 4 lower tapering lobes around 360 deg tapering smoothly inward toward the base (3.0-3.5 m)
    n_droop = 4
    for li in range(n_droop):
        az = base_az + (2.0 * math.pi * li) / n_droop + math.pi / 4.0 + rng.uniform(-0.16, 0.16)
        dr_xy = rng.uniform(0.90, 1.08)
        dr_z = rng.uniform(0.80, 0.95)
        lower_edge_z = rng.uniform(3.05, 3.45)
        droop_z = lower_edge_z + dr_z
        droop_rad_xy = rng.uniform(1.85, 2.20)  # narrower than waist -> smooth taper at base
        droop_c = Vector((
            crown_center_xy.x + math.cos(az) * droop_rad_xy,
            crown_center_xy.y + math.sin(az) * droop_rad_xy,
            droop_z,
        ))
        lobes.append((droop_c, dr_xy, dr_xy * rng.uniform(0.92, 1.08), dr_z, "droop"))

    lobes = balance_footprint(lobes, crown_center_xy, max_ratio_diff=0.07)

    # Build 3 main limbs + secondary branches + visible branches into lower lobes
    n_limbs = 3
    for li in range(n_limbs):
        az = base_az + (2.0 * math.pi * li) / n_limbs + rng.uniform(-0.20, 0.20)
        horiz = Vector((math.cos(az), math.sin(az), 0.0))

        # Main limb rises 46-54 deg into the upper-outer dome
        limb_len = rng.uniform(3.3, 3.75)
        elev = math.radians(rng.uniform(46.0, 54.0))
        p0 = p_fork - Vector((0.0, 0.0, 0.08))
        p2 = p0 + horiz * (limb_len * math.cos(elev)) + Vector((0.0, 0.0, limb_len * math.sin(elev)))
        p1 = (p0 + p2) * 0.5 + Vector((0.0, 0.0, rng.uniform(0.28, 0.45)))

        limb_pts = sample_curve(p0, p1, p2, 5)
        r0 = trunk_r_fork * rng.uniform(0.60, 0.70)
        r1 = max(0.045, r0 * 0.42)
        limb_rads = [r0 * (1.0 - i / 5.0) + r1 * (i / 5.0) for i in range(6)]
        add_tapered_tube(bm, uv_layer, color_layer, limb_pts, limb_rads, sides=7, mat_idx=0, v_scale=0.7, cap_tip=True)

        # Secondary branch reaching laterally into the mid-waist/upper crown
        s1_p0 = limb_pts[2]
        s1_az = az + rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 0.90)
        s1_h = Vector((math.cos(s1_az), math.sin(s1_az), 0.0))
        s1_len = rng.uniform(1.3, 1.65)
        s1_elev = math.radians(rng.uniform(30.0, 46.0))
        s1_p2 = s1_p0 + s1_h * (s1_len * math.cos(s1_elev)) + Vector((0.0, 0.0, s1_len * math.sin(s1_elev)))
        s1_p1 = (s1_p0 + s1_p2) * 0.5 + Vector((0.0, 0.0, 0.22))
        s1_pts = sample_curve(s1_p0, s1_p1, s1_p2, 4)
        s1_r0 = limb_rads[2] * 0.68
        s1_rads = [s1_r0 * (1.0 - i / 4.0) + max(0.025, s1_r0 * 0.35) * (i / 4.0) for i in range(5)]
        add_tapered_tube(bm, uv_layer, color_layer, s1_pts, s1_rads, sides=6, mat_idx=0, v_scale=0.8, cap_tip=True)

        # Lower branch running directly into a drooping lobe centre
        target_droop_c = lobes[-n_droop + li][0]
        d_p0 = limb_pts[1].lerp(limb_pts[2], 0.5)
        d_p2 = target_droop_c
        d_p1 = (d_p0 + d_p2) * 0.5 + Vector((0.0, 0.0, rng.uniform(0.22, 0.40)))
        d_pts = sample_curve(d_p0, d_p1, d_p2, 4)
        d_r0 = max(0.055, limb_rads[1] * 0.72)
        d_r1 = 0.042
        d_rads = [d_r0 * (1.0 - i / 4.0) + d_r1 * (i / 4.0) for i in range(5)]
        add_tapered_tube(bm, uv_layer, color_layer, d_pts, d_rads, sides=6, mat_idx=0, v_scale=0.8, cap_tip=True)

    # Populate foliage cards across all lobes (~3,350-3,550 cards -> total < 8k tris)
    total_cards_target = 3150
    lobe_weights = [rx * ry * rz for (_, rx, ry, rz, _) in lobes]
    weight_sum = sum(lobe_weights)

    z_min_crown = 3.0
    z_max_crown = target_h
    view_dirs = (
        Vector((1.0, 0.0, 0.0)),
        Vector((0.0, 1.0, 0.0)),
        Vector((-1.0, 0.0, 0.0)),
        Vector((0.0, -1.0, 0.0)),
    )
    sin_25 = math.sin(math.radians(25.0))

    for li_idx, ((center, rx, ry, rz, tag), w) in enumerate(zip(lobes, lobe_weights)):
        n_cards = max(80, int(total_cards_target * (w / weight_sum)))
        for ci in range(n_cards):
            # 72% outer 0.6 m shell, 12% edge-gap fillers, 16% interior depth
            if ci < int(n_cards * 0.72):
                role = "outer"
                rad_s = rng.uniform(0.76, 1.01)
            elif ci < int(n_cards * 0.84):
                role = "filler"
                rad_s = rng.uniform(0.84, 1.03)
            else:
                role = "inner"
                rad_s = rng.uniform(0.20, 0.72)

            # Uniform random direction on unit sphere
            u = rng.uniform(-1.0, 1.0)
            theta = rng.uniform(0.0, 2.0 * math.pi)
            s_xy = math.sqrt(max(0.0, 1.0 - u * u))
            dir_v = Vector((s_xy * math.cos(theta), s_xy * math.sin(theta), u))

            # Subtle organic lumpiness
            lump = 1.0 + 0.06 * math.sin(3.0 * theta + 2.0 * u)
            pos = center + Vector(
                (dir_v.x * rx * rad_s * lump, dir_v.y * ry * rad_s * lump, dir_v.z * rz * rad_s * lump)
            )

            # Ellipsoid surface normal
            surf_n = Vector((dir_v.x / rx, dir_v.y / ry, dir_v.z / rz))
            if surf_n.length < 1e-5:
                surf_n = Vector((0.0, 0.0, 1.0))
            else:
                surf_n.normalize()

            # Crevice shading: darken cards in the dips between lobes toward #1a2e22
            crevice = 0.0
            for oi, (oc, orx, ory, orz, _) in enumerate(lobes):
                if oi == li_idx:
                    continue
                dv = pos - oc
                ell_d2 = (dv.x / orx) ** 2 + (dv.y / ory) ** 2 + (dv.z / orz) ** 2
                if ell_d2 < 1.45:
                    crevice = max(crevice, 1.0 - ell_d2 / 1.45)

            # Vertex color shading: lit lobe tops (#4a6650), dark crevices & undersides (#1a2e22)
            h_t = max(0.0, min(1.0, (pos.z - z_min_crown) / (z_max_crown - z_min_crown)))
            up_t = max(0.0, min(1.0, 0.5 * (surf_n.z + 1.0)))
            light_t = 0.42 * h_t + 0.58 * up_t
            if tag in ("top_bump", "side_bump") and surf_n.z > 0.25:
                light_t = min(1.0, light_t + 0.12)
            if role == "inner":
                light_t *= 0.36
            light_t *= (1.0 - 0.78 * crevice)

            if autumn:
                # Muted autumn: lit tops max at ~#b0a548, interior ~#8a8a3a, crevices ~#6e6e2e
                cr = 0.46 + 0.42 * light_t
                cg = 0.46 + 0.38 * light_t
                cb = 0.30 + 0.24 * light_t
            else:
                # Green: base #2e4a36, lit tops #4a6650, crevices/interior #1a2e22
                cr = 0.36 + 0.84 * light_t
                cg = 0.44 + 0.74 * light_t
                cb = 0.34 + 0.52 * light_t

            vcol = (cr, cg, cb, 1.0)

            if role == "inner":
                card_n = tilt_normal_away(surf_n, 25.0, 75.0, rng)
                size = rng.uniform(0.42, 0.52)
                roll_rad = rng.uniform(-math.pi, math.pi)
                aspect = rng.uniform(0.94, 1.06)
                uv_rect = rng.choice(autumn_rects) if autumn else rng.choice(green_all_rects)
                add_foliage_card(
                    bm, uv_layer, color_layer, pos, card_n, roll_rad, size * aspect, size, uv_rect, vcol, mat_idx=1
                )
                continue

            # Outer / filler cards: check if card would be seen at a grazing angle (< 25 deg) on the silhouette rim
            card_n = tilt_normal_away(surf_n, 25.0, 40.0, rng)
            grazing = False
            for vd in view_dirs:
                if abs(surf_n.dot(vd)) < 0.35 and abs(card_n.dot(vd)) < sin_25:
                    grazing = True
                    break

            if grazing and rng.random() < 0.35:
                # Replace grazing outer card with 2 compact 0.35-0.45 m cards tilted 25-40 deg outward
                for _ in range(2):
                    rep_n = tilt_normal_away(surf_n, 25.0, 40.0, rng)
                    # Bias slightly toward horizontal/upward so it presents face rather than edge
                    rep_n = (rep_n + Vector((0.0, 0.0, 0.22))).normalized()
                    rep_pos = pos + Vector((rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), rng.uniform(-0.06, 0.06)))
                    rep_size = rng.uniform(0.35, 0.45)
                    rep_roll = rng.uniform(-math.pi, math.pi)
                    rep_aspect = rng.uniform(0.95, 1.05)
                    uv_rect = rng.choice(autumn_rects) if autumn else rng.choice(green_rosette_rects)
                    add_foliage_card(
                        bm, uv_layer, color_layer, rep_pos, rep_n, rep_roll,
                        rep_size * rep_aspect, rep_size, uv_rect, vcol, mat_idx=1
                    )
            else:
                size = rng.uniform(0.35, 0.45)
                roll_rad = rng.uniform(-math.pi, math.pi)
                aspect = rng.uniform(0.95, 1.05)
                uv_rect = rng.choice(autumn_rects) if autumn else rng.choice(green_rosette_rects)
                add_foliage_card(
                    bm, uv_layer, color_layer, pos, card_n, roll_rad, size * aspect, size, uv_rect, vcol, mat_idx=1
                )

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    mesh.materials.append(mat_wood)
    mesh.materials.append(mat_fol)

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    # Measure height, crown width, and triangle count
    xs = [v.co.x for v in mesh.vertices]
    ys = [v.co.y for v in mesh.vertices]
    zs = [v.co.z for v in mesh.vertices]
    height = max(zs) - min(zs)
    width = max(max(xs) - min(xs), max(ys) - min(ys))
    tris = sum(len(p.vertices) - 2 for p in mesh.polygons)

    print(f"{name}: height={height:.2f}m, crown_width={width:.2f}m, triangles={tris}")
    return obj


def main():
    args = parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)

    bark_path = os.path.join(args.tex, "understory_oak_bark.png")
    foliage_src = os.path.join(args.tex, "understory_oak_foliage.png")
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    foliage_rgba = os.path.join(out_dir, "understory_oak_foliage_rgba.png")

    prepare_foliage_rgba(foliage_src, foliage_rgba)
    mat_wood, mat_fol = create_materials(bark_path, foliage_rgba)

    build_variant("understory_oak_0", seed=1041, mat_wood=mat_wood, mat_fol=mat_fol, autumn=False, fixed_lean_deg=10.0)
    build_variant("understory_oak_1", seed=2087, mat_wood=mat_wood, mat_fol=mat_fol, autumn=False)
    build_variant("understory_oak_2", seed=3123, mat_wood=mat_wood, mat_fol=mat_fol, autumn=True)

    bpy.ops.file.pack_all()
    bpy.ops.export_scene.gltf(
        filepath=args.out,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
    )


if __name__ == "__main__":
    main()
