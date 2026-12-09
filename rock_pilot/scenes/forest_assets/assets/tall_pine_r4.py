import argparse
import math
import os
import random
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Vector
from PIL import Image


# Sub-rectangles (u0, v0, u1, v1) in Blender UV space (v=0 bottom, v=1 top)
# matching the 7 pine sprigs in tall_pine_foliage.png
SPRIG_UVS = [
    (0.015, 0.045, 0.245, 0.955),  # 0: tall vertical sprig (spire / long sprays)
    (0.255, 0.545, 0.475, 0.945),  # 1: col2 top fan
    (0.265, 0.055, 0.475, 0.535),  # 2: col2 bottom fan
    (0.490, 0.535, 0.705, 0.955),  # 3: col3 top 3-branch
    (0.500, 0.055, 0.725, 0.515),  # 4: col3 bottom 3-branch
    (0.710, 0.550, 0.985, 0.935),  # 5: col4 top bushy fan
    (0.740, 0.055, 0.975, 0.455),  # 6: col4 bottom bushy 5-branch
]

CLUMP_SPRIGS = [1, 2, 3, 4, 5, 6]


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    parser = argparse.ArgumentParser(description="Generate tall_pine GLB asset.")
    parser.add_argument("--tex", required=True, help="Texture folder path")
    parser.add_argument("--out", required=True, help="Output GLB file path")
    return parser.parse_args(argv)


def prepare_bark_texture(src_path, dst_path):
    """Desaturate bark texture by ~40% and shift away from orange-red."""
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"Bark texture not found: {src_path}")

    img = Image.open(src_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0

    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    desat = luma[:, :, None] * 0.42 + arr * 0.58

    desat[:, :, 0] *= 0.88
    desat[:, :, 1] *= 0.92
    desat[:, :, 2] *= 0.96

    out_u8 = np.clip(desat * 255.0 + 0.5, 0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    Image.fromarray(out_u8, mode="RGB").save(dst_path)
    return dst_path


def prepare_foliage_rgba(src_path, dst_path):
    """Convert white-background foliage PNG to clean RGBA with crisp cutout and no fringe."""
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"Foliage texture not found: {src_path}")

    img = Image.open(src_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0

    min_c = arr.min(axis=2)
    max_c = arr.max(axis=2)
    brightness = arr.mean(axis=2)
    sat = max_c - min_c

    # Strict white/near-white background removal so no rectangular card fill ever shows
    is_bg = (min_c > 0.72) | ((brightness > 0.78) & (sat < 0.14))
    fg_mask = ~is_bg

    # Target deep pine colour (#24402f) for fringe darkening and background bleed
    foliage_col = np.array([36.0 / 255.0, 64.0 / 255.0, 47.0 / 255.0], dtype=np.float32)

    rgb = arr.copy()

    if np.any(fg_mask):
        fg = rgb[fg_mask]
        # Reduce cyan/blue cast while keeping a subtle bluish conifer hue
        r = fg[:, 0] * 0.86
        g = fg[:, 1] * 0.86
        b = fg[:, 2] * 0.72
        shifted = np.stack([r, g, b], axis=1)
        rgb[fg_mask] = shifted * 0.80 + foliage_col * 0.20

    # Darken bright near-white fringe pixels on foreground edges
    fringe = fg_mask & (min_c > 0.45)
    if np.any(fringe):
        t = np.clip((min_c[fringe] - 0.45) / (0.72 - 0.45), 0.0, 1.0)[:, None]
        rgb[fringe] = rgb[fringe] * (1.0 - 0.90 * t) + foliage_col * (0.90 * t)

    # Set background RGB to foliage colour so mipmaps/filtering never bleed white
    rgb[is_bg] = foliage_col

    alpha = np.where(fg_mask, 1.0, 0.0).astype(np.float32)
    rgba = np.dstack([rgb, alpha])
    rgba_u8 = np.clip(rgba * 255.0 + 0.5, 0, 255).astype(np.uint8)

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    Image.fromarray(rgba_u8, mode="RGBA").save(dst_path)
    return dst_path


def create_materials(bark_path, foliage_rgba_path):
    if not os.path.isfile(bark_path):
        raise FileNotFoundError(f"Bark texture not found: {bark_path}")

    # Wood material: bark texture multiplied by vertex colour
    wood_mat = bpy.data.materials.new(name="wood")
    wood_mat.use_nodes = True
    nt = wood_mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.9

    tex_bark = nt.nodes.new("ShaderNodeTexImage")
    tex_bark.image = bpy.data.images.load(bark_path)

    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "Col"

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0

    nt.links.new(tex_bark.outputs["Color"], mix.inputs["A"])
    nt.links.new(vcol.outputs["Color"], mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    # Foliage material: RGBA texture multiplied by vertex colour, alpha clip at 0.45
    foliage_mat = bpy.data.materials.new(name="foliage")
    foliage_mat.use_nodes = True
    fnt = foliage_mat.node_tree
    fnt.nodes.clear()

    f_out = fnt.nodes.new("ShaderNodeOutputMaterial")
    f_bsdf = fnt.nodes.new("ShaderNodeBsdfPrincipled")
    f_bsdf.inputs["Roughness"].default_value = 0.8

    tex_fol = fnt.nodes.new("ShaderNodeTexImage")
    tex_fol.image = bpy.data.images.load(foliage_rgba_path)

    f_vcol = fnt.nodes.new("ShaderNodeVertexColor")
    f_vcol.layer_name = "Col"

    f_mix = fnt.nodes.new("ShaderNodeMix")
    f_mix.data_type = "RGBA"
    f_mix.blend_type = "MULTIPLY"
    f_mix.inputs["Factor"].default_value = 1.0

    fnt.links.new(tex_fol.outputs["Color"], f_mix.inputs["A"])
    fnt.links.new(f_vcol.outputs["Color"], f_mix.inputs["B"])
    fnt.links.new(f_mix.outputs["Result"], f_bsdf.inputs["Base Color"])
    fnt.links.new(tex_fol.outputs["Alpha"], f_bsdf.inputs["Alpha"])
    fnt.links.new(f_bsdf.outputs["BSDF"], f_out.inputs["Surface"])

    if hasattr(foliage_mat, "blend_method"):
        foliage_mat.blend_method = "CLIP"
    if hasattr(foliage_mat, "alpha_threshold"):
        foliage_mat.alpha_threshold = 0.45
    if hasattr(foliage_mat, "surface_render_method"):
        foliage_mat.surface_render_method = "DITHERED"
    foliage_mat.use_backface_culling = False

    return wood_mat, foliage_mat


def hex_to_rgba(hex_str):
    h = hex_str.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0, 1.0)


def lerp_rgba(c0, c1, t):
    t = max(0.0, min(1.0, t))
    return (
        c0[0] + (c1[0] - c0[0]) * t,
        c0[1] + (c1[1] - c0[1]) * t,
        c0[2] + (c1[2] - c0[2]) * t,
        1.0,
    )


def add_tube(bm, uv_layer, col_layer, points, radii, sides=8, mat_idx=0, v_scale=1.0,
             cap_tip=True, ring_colors=None):
    """Build a tapered smooth-shaded tube along a 3D polyline with UVs and vertex colors."""
    rings = []
    n_pts = len(points)
    v_coord = 0.0
    v_coords = [0.0]

    for i in range(1, n_pts):
        v_coord += (points[i] - points[i - 1]).length * v_scale
        v_coords.append(v_coord)

    if ring_colors is None:
        ring_colors = [(1.0, 1.0, 1.0, 1.0)] * n_pts

    prev_up = Vector((1.0, 0.0, 0.0))

    for i in range(n_pts):
        p = points[i]
        r = radii[i]
        if i == 0:
            tangent = (points[1] - points[0]).normalized()
        elif i == n_pts - 1:
            tangent = (points[-1] - points[-2]).normalized()
        else:
            tangent = (points[i + 1] - points[i - 1]).normalized()

        if tangent.length < 1e-6:
            tangent = Vector((0.0, 0.0, 1.0))

        side = tangent.cross(prev_up)
        if side.length < 1e-5:
            alt = Vector((0.0, 1.0, 0.0)) if abs(tangent.x) > 0.9 else Vector((1.0, 0.0, 0.0))
            side = tangent.cross(alt)
        side.normalize()
        up = side.cross(tangent).normalized()
        prev_up = up

        ring = []
        for s in range(sides):
            ang = 2.0 * math.pi * s / sides
            offset = (math.cos(ang) * side + math.sin(ang) * up) * r
            ring.append(bm.verts.new(p + offset))
        rings.append(ring)

    for i in range(n_pts - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        v0 = v_coords[i]
        v1 = v_coords[i + 1]
        c0 = ring_colors[i]
        c1 = ring_colors[i + 1]
        for s in range(sides):
            s_next = (s + 1) % sides
            u0 = s / sides
            u1 = (s + 1) / sides
            try:
                f = bm.faces.new((r0[s], r0[s_next], r1[s_next], r1[s]))
            except ValueError:
                continue
            f.material_index = mat_idx
            f.smooth = True
            loops = f.loops
            loops[0][uv_layer].uv = (u0, v0)
            loops[1][uv_layer].uv = (u1, v0)
            loops[2][uv_layer].uv = (u1, v1)
            loops[3][uv_layer].uv = (u0, v1)
            loops[0][col_layer] = c0
            loops[1][col_layer] = c0
            loops[2][col_layer] = c1
            loops[3][col_layer] = c1

    if cap_tip and len(rings[-1]) >= 3:
        tip_v = bm.verts.new(points[-1])
        r_last = rings[-1]
        v_end = v_coords[-1]
        c_end = ring_colors[-1]
        for s in range(sides):
            s_next = (s + 1) % sides
            try:
                f = bm.faces.new((r_last[s], r_last[s_next], tip_v))
            except ValueError:
                continue
            f.material_index = mat_idx
            f.smooth = True
            f.loops[0][uv_layer].uv = (s / sides, v_end)
            f.loops[1][uv_layer].uv = ((s + 1) / sides, v_end)
            f.loops[2][uv_layer].uv = (0.5, v_end + 0.05)
            f.loops[0][col_layer] = c_end
            f.loops[1][col_layer] = c_end
            f.loops[2][col_layer] = c_end


def add_bent_card(bm, uv_layer, col_layer, center, direction, up_hint, width, length, bend,
                  uv_rect, card_color=(1.0, 1.0, 1.0, 1.0), mat_idx=1, anchor_base=False):
    """Add a 2-quad V-folded foliage card (4 tris) mapped to a single sprig."""
    fwd = direction.normalized()
    right = fwd.cross(up_hint)
    if right.length < 1e-5:
        alt = Vector((0.0, 1.0, 0.0)) if abs(fwd.x) > 0.9 else Vector((1.0, 0.0, 0.0))
        right = fwd.cross(alt)
    right.normalize()
    up = right.cross(fwd).normalized()

    hw = width * 0.5
    u0, v0, u1, v1 = uv_rect
    um = 0.5 * (u0 + u1)

    origin = center if anchor_base else (center - fwd * (length * 0.38))

    p_bl = origin - right * hw + up * (bend * 0.35)
    p_bc = origin
    p_br = origin + right * hw + up * (bend * 0.35)

    p_tl = origin + fwd * length - right * hw + up * bend
    p_tc = origin + fwd * length + up * (bend * 0.25)
    p_tr = origin + fwd * length + right * hw + up * bend

    v_bl = bm.verts.new(p_bl)
    v_bc = bm.verts.new(p_bc)
    v_br = bm.verts.new(p_br)
    v_tl = bm.verts.new(p_tl)
    v_tc = bm.verts.new(p_tc)
    v_tr = bm.verts.new(p_tr)

    quads = [
        ((v_bl, v_bc, v_tc, v_tl), ((u0, v0), (um, v0), (um, v1), (u0, v1))),
        ((v_bc, v_br, v_tr, v_tc), ((um, v0), (u1, v0), (u1, v1), (um, v1))),
    ]
    for verts, uvs in quads:
        try:
            f = bm.faces.new(verts)
        except ValueError:
            continue
        f.material_index = mat_idx
        f.smooth = False
        for loop, uv in zip(f.loops, uvs):
            loop[uv_layer].uv = uv
            loop[col_layer] = card_color


def add_foliage_clump(bm, uv_layer, col_layer, center, branch_dir, clump_size, rng,
                      trunk_dist_frac=1.0, is_spire=False, is_pendant=False):
    """Build a 0.9-1.5 m volumetric clump from 3-4 intersecting cards.

    Re-rolls card orientations that would be within 15 deg of edge-on to any
    cardinal camera axis (X, Y, Z). Main card tilted 20-40 deg toward the sky.
    """
    b_dir = branch_dir.normalized()
    base_yaw = math.atan2(b_dir.y, b_dir.x) + rng.uniform(-0.3, 0.3)

    # Vertex colour multipliers over the #24402f pine texture
    col_interior = (0.55, 0.62, 0.56, 1.0)  # deepens toward #15291f
    col_base = (0.90, 0.96, 0.90, 1.0)      # reads ~#24402f
    col_lit_top = (1.28, 1.35, 1.20, 1.0)   # reads ~#3a5a45

    ao_t = max(0.0, min(1.0, trunk_dist_frac))
    clump_base_col = lerp_rgba(col_interior, col_base, ao_t)

    n_cards = 3 if is_spire else rng.randint(3, 4)
    min_dot = math.sin(math.radians(16.0))  # > 15 deg from edge-on

    for i in range(n_cards):
        card_dir = Vector((1.0, 0.0, 0.4)).normalized()
        up_hint = Vector((0.0, 0.0, 1.0))

        for _attempt in range(10):
            yaw = base_yaw + i * (math.pi / n_cards) + rng.uniform(-0.28, 0.28)
            if is_pendant:
                pitch = -math.radians(rng.uniform(22.0, 38.0))
            elif is_spire:
                pitch = math.radians(rng.uniform(24.0, 42.0))
            else:
                # Main card (i==0) tilted 20-40 deg toward the sky
                pitch = math.radians(rng.uniform(20.0, 40.0) if i == 0 else rng.uniform(18.0, 42.0))

            cand_dir = Vector((
                math.cos(yaw) * math.cos(pitch),
                math.sin(yaw) * math.cos(pitch),
                math.sin(pitch),
            )).normalized()

            roll = rng.uniform(-0.42, 0.42)
            cand_up = Vector((math.sin(roll) * 0.45, math.cos(roll) * 0.45, 1.0)).normalized()

            right = cand_dir.cross(cand_up)
            if right.length < 1e-5:
                continue
            normal = right.normalized().cross(cand_dir).normalized()

            # Ensure card is not within 15 deg of edge-on to X, Y, or Z camera axes
            if abs(normal.z) >= min_dot and (abs(normal.x) >= min_dot or abs(normal.y) >= min_dot):
                card_dir = cand_dir
                up_hint = cand_up
                break

        if is_pendant:
            sprig_idx = 0 if i == 0 else rng.choice(CLUMP_SPRIGS)
            card_col = lerp_rgba(col_interior, clump_base_col, rng.uniform(0.50, 0.90))
        elif is_spire:
            sprig_idx = 0 if rng.random() < 0.4 else rng.choice(CLUMP_SPRIGS)
            card_col = lerp_rgba(clump_base_col, col_lit_top, rng.uniform(0.35, 0.85))
        else:
            sprig_idx = rng.choice(CLUMP_SPRIGS)
            lit_mix = rng.uniform(0.35, 0.85) * ao_t if i == 0 else rng.uniform(0.05, 0.45) * ao_t
            card_col = lerp_rgba(clump_base_col, col_lit_top, lit_mix)

        if sprig_idx == 0:
            card_len = clump_size * rng.uniform(0.95, 1.20)
            card_w = card_len * rng.uniform(0.46, 0.58)
        else:
            card_len = clump_size * rng.uniform(0.90, 1.15)
            card_w = card_len * rng.uniform(0.88, 1.12)

        jitter = Vector((
            rng.uniform(-0.16, 0.16) * clump_size,
            rng.uniform(-0.16, 0.16) * clump_size,
            rng.uniform(-0.10, 0.14) * clump_size,
        ))
        bend = card_w * rng.uniform(0.10, 0.18)

        add_bent_card(
            bm, uv_layer, col_layer, center + jitter, card_dir, up_hint,
            card_w, card_len, bend, SPRIG_UVS[sprig_idx],
            card_color=card_col, mat_idx=1, anchor_base=is_pendant
        )


def build_tall_pine(name, seed, wood_mat, foliage_mat, height_scale=1.0):
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    col_layer = bm.loops.layers.color.new("Col")

    # Vertex-colour tints applied over the desaturated bark texture
    col_lower_base = hex_to_rgba("#9a8270")   # yields ~#4a3a30 with desaturated bark
    col_lower_plate = hex_to_rgba("#e09e70")  # patchy #6b4a36 warm plates in bottom 6-8 m
    col_upper_wood = hex_to_rgba("#6c645c")   # darker, greyer #3a332c for upper trunk & branches
    col_dead_stub = hex_to_rgba("#e0d6ca")    # lighter grey-brown #5a524a so stubs read clearly

    height = 35.0 * height_scale
    base_radius = rng.uniform(0.38, 0.45) * height_scale
    tip_radius = rng.uniform(0.04, 0.05) * height_scale

    # 1. Build trunk polyline (straight with subtle organic sway near top)
    n_trunk_segs = 32
    trunk_pts = []
    trunk_radii = []
    trunk_colors = []
    sway_dir = Vector((rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), 0.0)).normalized()
    sway_amp = rng.uniform(0.16, 0.32) * height_scale
    plate_height = rng.uniform(6.2, 7.8) * height_scale

    for i in range(n_trunk_segs + 1):
        t = i / n_trunk_segs
        z = t * height
        sway = math.sin(t * math.pi * 1.35) * (t ** 1.6) * sway_amp
        jitter_x = rng.uniform(-0.02, 0.02) * t * height_scale
        jitter_y = rng.uniform(-0.02, 0.02) * t * height_scale
        pt = Vector((sway_dir.x * sway + jitter_x, sway_dir.y * sway + jitter_y, z))
        trunk_pts.append(pt)

        flare = 1.26 if i == 0 else (1.08 if i == 1 else 1.0)
        r = (base_radius * ((1.0 - t) ** 0.85) + tip_radius * t) * flare
        trunk_radii.append(r)

        if z < plate_height:
            plate_mix = rng.choice([0.10, 0.35, 0.85, 1.0]) * (1.0 - 0.35 * (z / plate_height))
            trunk_colors.append(lerp_rgba(col_lower_base, col_lower_plate, plate_mix))
        else:
            blend = min(1.0, (z - plate_height) / (3.0 * height_scale))
            trunk_colors.append(lerp_rgba(col_lower_base, col_upper_wood, blend))

    add_tube(
        bm, uv_layer, col_layer, trunk_pts, trunk_radii,
        sides=8, mat_idx=0, v_scale=0.35, cap_tip=True, ring_colors=trunk_colors
    )

    def sample_trunk(z_val):
        t = max(0.0, min(1.0, z_val / height))
        idx_f = t * n_trunk_segs
        idx = min(int(idx_f), n_trunk_segs - 1)
        frac = idx_f - idx
        p = trunk_pts[idx].lerp(trunk_pts[idx + 1], frac)
        r = trunk_radii[idx] * (1.0 - frac) + trunk_radii[idx + 1] * frac
        return p, r

    # 2. Dead stubs on the bare lower trunk: 4-6 clearly visible stubs extending
    #    0.7-1.0 m BEYOND the trunk surface, 8-10 cm thick, #5a524a, angled down 10-20 deg.
    crown_start_frac = rng.uniform(0.50, 0.53)
    crown_start_z = height * crown_start_frac
    n_stubs = rng.randint(4, 6)
    stub_min_z = 4.2 * height_scale
    stub_max_z = crown_start_z - 1.2 * height_scale
    stub_span = max(1.0, stub_max_z - stub_min_z)

    base_stub_az = rng.uniform(0.0, 2.0 * math.pi)
    for s in range(n_stubs):
        base_frac = (s + rng.uniform(0.15, 0.85)) / n_stubs
        z_stub = stub_min_z + base_frac * stub_span
        p_center, r_tr = sample_trunk(z_stub)
        # Spread azimuths around all sides so stubs are visible from every view
        az = base_stub_az + s * (2.0 * math.pi / n_stubs) + rng.uniform(-0.45, 0.45)
        horiz = Vector((math.cos(az), math.sin(az), 0.0))
        p0 = p_center + horiz * (r_tr * 0.72)

        stub_len = rng.uniform(0.75, 1.05) * height_scale
        pitch = -math.radians(rng.uniform(10.0, 20.0))
        d = Vector((math.cos(az) * math.cos(pitch), math.sin(az) * math.cos(pitch), math.sin(pitch)))

        p1 = p0 + d * (stub_len * 0.50) + Vector((0, 0, rng.uniform(-0.04, 0.03)))
        p2 = p0 + d * stub_len + Vector((rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.02)))
        r0 = rng.uniform(0.045, 0.055) * height_scale  # 9-11 cm diameter at trunk
        add_tube(
            bm, uv_layer, col_layer, [p0, p1, p2], [r0, r0 * 0.72, r0 * 0.42],
            sides=6, mat_idx=0, v_scale=0.8, ring_colors=[col_dead_stub] * 3
        )

        if rng.random() < 0.55:
            fork_az = az + rng.choice([-1, 1]) * rng.uniform(0.45, 0.90)
            fd = Vector((math.cos(fork_az), math.sin(fork_az), rng.uniform(-0.30, -0.05))).normalized()
            fp = p1 + fd * (stub_len * rng.uniform(0.35, 0.55))
            add_tube(
                bm, uv_layer, col_layer, [p1, fp], [r0 * 0.55, r0 * 0.25],
                sides=5, mat_idx=0, v_scale=0.8, ring_colors=[col_dead_stub] * 2
            )

    # 3. Live crown branches in loose whorls every 0.8-1.3 m
    z_curr = crown_start_z
    spire_start_z = height - 3.0 * height_scale
    whorl_zs = []
    while z_curr < height - 0.40 * height_scale:
        whorl_zs.append(z_curr)
        is_sp = z_curr >= spire_start_z
        step = rng.uniform(0.80, 1.30) * height_scale if not is_sp else rng.uniform(0.50, 0.75) * height_scale
        z_curr += step

    # Choose 2 middle/upper whorls to host a protruding "poker" branch
    mid_whorl_indices = [
        idx for idx, zw in enumerate(whorl_zs)
        if idx >= 4 and zw < spire_start_z - 1.5 * height_scale
    ]
    n_pokers = min(len(mid_whorl_indices), 2)
    poker_whorls = set(rng.sample(mid_whorl_indices, n_pokers)) if n_pokers > 0 else set()

    for whorl_idx, z_w in enumerate(whorl_zs):
        crown_t = (z_w - crown_start_z) / max(1e-4, (height - crown_start_z))
        is_spire = z_w >= spire_start_z
        is_lowest = (whorl_idx == 0)
        is_widest_band = (whorl_idx in (1, 2, 3))

        # Drop ~18% of non-essential whorls for ~30% see-through gaps
        if not is_lowest and not is_widest_band and not is_spire and whorl_idx not in poker_whorls:
            if rng.random() < 0.18:
                continue

        if is_spire:
            n_branches = rng.randint(2, 3)
        elif is_widest_band:
            n_branches = rng.randint(3, 4)
        else:
            n_branches = rng.randint(3, 4)

        azimuths = []
        for _ in range(n_branches):
            for _attempt in range(12):
                cand = rng.uniform(0.0, 2.0 * math.pi)
                if all(abs((cand - a + math.pi) % (2.0 * math.pi) - math.pi) > 0.80 for a in azimuths):
                    azimuths.append(cand)
                    break
            else:
                azimuths.append(rng.uniform(0.0, 2.0 * math.pi))

        poker_branch_idx = rng.randrange(n_branches) if whorl_idx in poker_whorls else -1

        for b, az in enumerate(azimuths):
            z_b = z_w + rng.uniform(-0.22, 0.22) * height_scale
            p0, r_tr = sample_trunk(z_b)

            len_var = rng.uniform(0.75, 1.25)
            is_poker = (b == poker_branch_idx)

            if is_lowest:
                # Bottom whorl shortened to 3.5-4.0 m and drooping -25 to -35 deg
                max_len = rng.uniform(3.4, 3.9) * height_scale * (0.90 + 0.10 * len_var)
                pitch_deg = rng.uniform(-34.0, -25.0)
                tip_curl_deg = rng.uniform(2.0, 6.0)
            elif is_widest_band:
                # Next 2-3 whorls (~1/3 up crown): widest at 4.0-4.4 m (~8.5-9.0 m total width)
                max_len = rng.uniform(3.8, 4.3) * height_scale * (0.88 + 0.12 * len_var)
                pitch_deg = rng.uniform(-16.0, -6.0)
                tip_curl_deg = rng.uniform(8.0, 14.0)
            elif not is_spire:
                # Smooth conical taper toward the 1 m spire
                taper_t = (crown_t - 0.28) / max(0.01, (0.86 - 0.28))
                taper_t = max(0.0, min(1.0, taper_t))
                base_env = 3.6 * (1.0 - 0.72 * (taper_t ** 0.88))
                max_len = base_env * height_scale * len_var
                if crown_t < 0.64:
                    pitch_deg = rng.uniform(-8.0, 4.0)
                    tip_curl_deg = rng.uniform(10.0, 16.0)
                else:
                    pitch_deg = rng.uniform(26.0, 42.0)
                    tip_curl_deg = rng.uniform(6.0, 12.0)
            else:
                # Top 3 m spire: ~1 m wide asymmetric spire
                sp_t = (z_w - spire_start_z) / max(0.1, (height - spire_start_z))
                max_len = rng.uniform(0.35, 0.72) * height_scale * (1.0 - 0.65 * sp_t) * len_var
                pitch_deg = rng.uniform(35.0, 52.0)
                tip_curl_deg = rng.uniform(4.0, 8.0)

            if is_poker:
                max_len += rng.uniform(0.6, 1.0) * height_scale

            pitch = math.radians(pitch_deg)
            curl_rad = math.radians(tip_curl_deg)
            horiz = Vector((math.cos(az), math.sin(az), 0.0))

            n_bsegs = 5 if not is_spire else 2
            b_pts = []
            b_rads = []
            if is_spire:
                r_b0 = min(r_tr * 0.38, rng.uniform(0.018, 0.028) * height_scale)
                r_tip = rng.uniform(0.008, 0.010) * height_scale
            else:
                # Taper branch wood from 10-12 cm diameter (0.05-0.06 m rad) to 2 cm (0.01 m rad)
                r_b0 = min(r_tr * 0.42, rng.uniform(0.050, 0.060) * height_scale)
                r_tip = 0.010 * height_scale

            curr_p = p0.copy()
            b_pts.append(curr_p)
            b_rads.append(r_b0)
            seg_len = max_len / n_bsegs

            for k in range(1, n_bsegs + 1):
                kt = k / n_bsegs
                seg_pitch = pitch + curl_rad * (kt ** 1.4)
                seg_dir = (horiz * math.cos(seg_pitch) + Vector((0.0, 0.0, math.sin(seg_pitch)))).normalized()
                lat = Vector((-horiz.y, horiz.x, 0.0)) * (rng.uniform(-0.05, 0.05) * seg_len)
                curr_p = curr_p + seg_dir * seg_len + lat
                b_pts.append(curr_p)
                b_rads.append(r_b0 * ((1.0 - kt) ** 1.1) + r_tip * kt)

            add_tube(
                bm, uv_layer, col_layer, b_pts, b_rads,
                sides=6, mat_idx=0, v_scale=0.6, ring_colors=[col_upper_wood] * len(b_pts)
            )

            def sample_branch(bt):
                sf = max(0.0, min(1.0, bt)) * n_bsegs
                si = min(int(sf), n_bsegs - 1)
                frac = sf - si
                pt = b_pts[si].lerp(b_pts[si + 1], frac)
                rd = b_rads[si] * (1.0 - frac) + b_rads[si + 1] * frac
                dr = (b_pts[si + 1] - b_pts[si]).normalized()
                return pt, rd, dr

            # Tip foliage clump on primary branch (0.9-1.5 m)
            tip_dir = (b_pts[-1] - b_pts[-2]).normalized()
            tip_clump_size = (rng.uniform(0.65, 0.95) if is_spire else rng.uniform(1.10, 1.50)) * height_scale
            add_foliage_clump(
                bm, uv_layer, col_layer, b_pts[-1], tip_dir,
                tip_clump_size, rng, trunk_dist_frac=1.0, is_spire=is_spire,
                is_pendant=is_lowest
            )

            # 1-2 inner clumps along outer 60% of branches (1-2 on every branch > 2.5 m)
            if not is_spire and max_len > 1.2 * height_scale:
                n_inner = 2 if max_len > 2.5 * height_scale else 1
                for ic in range(n_inner):
                    bt = rng.uniform(0.42, 0.62) if ic == 0 else rng.uniform(0.68, 0.86)
                    ip, _, idir = sample_branch(bt)
                    inner_size = rng.uniform(0.95, 1.35) * height_scale
                    add_foliage_clump(
                        bm, uv_layer, col_layer, ip, idir,
                        inner_size, rng, trunk_dist_frac=bt * 0.80, is_spire=False
                    )

            # Secondary sub-branches along outer 60% of primary branch
            if not is_spire and max_len > 1.1 * height_scale:
                n_subs = rng.randint(2, 3) if max_len > 2.2 * height_scale else 2
                for sb in range(n_subs):
                    attach_t = rng.uniform(0.40, 0.80)
                    sp0, sr0, _ = sample_branch(attach_t)

                    side_sign = 1.0 if (sb % 2 == 0) else -1.0
                    sub_az = az + side_sign * rng.uniform(0.45, 0.95)
                    sub_pitch = pitch + (rng.uniform(-0.14, 0.06) if is_lowest else rng.uniform(-0.06, 0.22))
                    sub_dir = Vector((
                        math.cos(sub_az) * math.cos(sub_pitch),
                        math.sin(sub_az) * math.cos(sub_pitch),
                        math.sin(sub_pitch),
                    )).normalized()
                    sub_len = max_len * rng.uniform(0.26, 0.42)
                    sp1 = sp0 + sub_dir * (sub_len * 0.55)
                    z_lift = -sub_len * 0.08 if is_lowest else sub_len * 0.14
                    sp2 = sp0 + sub_dir * sub_len + Vector((0.0, 0.0, z_lift))

                    add_tube(
                        bm, uv_layer, col_layer, [sp0, sp1, sp2],
                        [sr0 * 0.68, sr0 * 0.40, max(0.008 * height_scale, sr0 * 0.18)],
                        sides=5, mat_idx=0, v_scale=0.8, ring_colors=[col_upper_wood] * 3
                    )
                    sub_clump_size = rng.uniform(0.95, 1.40) * height_scale
                    add_foliage_clump(
                        bm, uv_layer, col_layer, sp2, (sp2 - sp1).normalized(),
                        sub_clump_size, rng, trunk_dist_frac=min(1.0, attach_t + 0.25),
                        is_spire=False, is_pendant=is_lowest
                    )

    # 4. Spire leader tip clump at the very top
    top_pt = trunk_pts[-1]
    add_foliage_clump(
        bm, uv_layer, col_layer, top_pt - Vector((0.0, 0.0, 0.28 * height_scale)),
        Vector((0.0, 0.0, 1.0)), 0.80 * height_scale, rng, trunk_dist_frac=1.0, is_spire=True
    )

    # Convert bmesh to Blender mesh object
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    mesh.materials.append(wood_mat)
    mesh.materials.append(foliage_mat)

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)

    xs = [v.co.x for v in mesh.vertices]
    ys = [v.co.y for v in mesh.vertices]
    zs = [v.co.z for v in mesh.vertices]
    actual_h = max(zs) - min(zs)
    crown_w = max(max(xs) - min(xs), max(ys) - min(ys))
    tri_count = sum(max(0, len(p.vertices) - 2) for p in mesh.polygons)

    return obj, actual_h, crown_w, tri_count


def main():
    args = parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)

    bark_src = os.path.join(args.tex, "tall_pine_bark.png")
    foliage_src = os.path.join(args.tex, "tall_pine_foliage.png")
    out_dir = os.path.dirname(os.path.abspath(args.out))
    bark_adj_path = os.path.join(out_dir, "tall_pine_bark_adj.png")
    foliage_rgba_path = os.path.join(out_dir, "tall_pine_foliage_rgba.png")

    prepare_bark_texture(bark_src, bark_adj_path)
    prepare_foliage_rgba(foliage_src, foliage_rgba_path)
    wood_mat, foliage_mat = create_materials(bark_adj_path, foliage_rgba_path)

    # 3 variants: ~35 m, ~31 m (-11%), ~39 m (+11%) within 28-42 m brief
    variants = [
        ("tall_pine_0", 1001, 1.00),
        ("tall_pine_1", 2029, 0.89),
        ("tall_pine_2", 3047, 1.11),
    ]

    for name, seed, scale in variants:
        obj, h, cw, tris = build_tall_pine(name, seed, wood_mat, foliage_mat, height_scale=scale)
        print(f"{name}: height={h:.2f}m, crown_width={cw:.2f}m, triangles={tris}")

    os.makedirs(out_dir, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=args.out,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
    )


if __name__ == "__main__":
    main()
