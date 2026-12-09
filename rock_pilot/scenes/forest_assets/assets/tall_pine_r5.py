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
    (0.015, 0.045, 0.245, 0.955),  # 0: tall vertical sprig (pendant / spire)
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
    """Convert white-background foliage PNG to clean RGBA and return (dst_path, img_aspect)."""
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"Foliage texture not found: {src_path}")

    img = Image.open(src_path).convert("RGB")
    img_w, img_h = img.size
    img_aspect = float(img_w) / max(1.0, float(img_h))
    arr = np.asarray(img, dtype=np.float32) / 255.0

    min_c = arr.min(axis=2)
    max_c = arr.max(axis=2)
    brightness = arr.mean(axis=2)
    sat = max_c - min_c

    is_bg = (min_c > 0.72) | ((brightness > 0.78) & (sat < 0.14))
    fg_mask = ~is_bg

    # Target deep pine colour (#24402f) for fringe darkening and background bleed
    foliage_col = np.array([36.0 / 255.0, 64.0 / 255.0, 47.0 / 255.0], dtype=np.float32)

    rgb = arr.copy()
    if np.any(fg_mask):
        fg = rgb[fg_mask]
        r = fg[:, 0] * 0.86
        g = fg[:, 1] * 0.86
        b = fg[:, 2] * 0.74
        shifted = np.stack([r, g, b], axis=1)
        rgb[fg_mask] = shifted * 0.80 + foliage_col * 0.20

    fringe = fg_mask & (min_c > 0.45)
    if np.any(fringe):
        t = np.clip((min_c[fringe] - 0.45) / (0.72 - 0.45), 0.0, 1.0)[:, None]
        rgb[fringe] = rgb[fringe] * (1.0 - 0.90 * t) + foliage_col * (0.90 * t)

    rgb[is_bg] = foliage_col

    alpha = np.where(fg_mask, 1.0, 0.0).astype(np.float32)
    rgba = np.dstack([rgb, alpha])
    rgba_u8 = np.clip(rgba * 255.0 + 0.5, 0, 255).astype(np.uint8)

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    Image.fromarray(rgba_u8, mode="RGBA").save(dst_path)
    return dst_path, img_aspect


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

    origin = center if anchor_base else (center - fwd * (length * 0.42))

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
                      img_aspect, trunk_dist_frac=1.0, is_spire=False, is_pendant=False):
    """Build a volumetric clump from 3-4 cards crossed at 50-70 deg yaw, roll +/-30 deg.

    Matches card width/length to the sprig's true pixel aspect ratio so needles never
    stretch, and re-rolls any card within 20 deg of edge-on to X, Y, or Z views.
    """
    b_dir = branch_dir.normalized()
    base_yaw = math.atan2(b_dir.y, b_dir.x) + rng.uniform(-0.35, 0.35)

    col_interior = (0.55, 0.62, 0.56, 1.0)  # deepens toward #15291f
    col_base = (0.90, 0.96, 0.90, 1.0)      # reads ~#24402f
    col_lit_top = (1.28, 1.35, 1.20, 1.0)   # reads ~#3a5a45

    ao_t = max(0.0, min(1.0, trunk_dist_frac))
    clump_base_col = lerp_rgba(col_interior, col_base, ao_t)

    n_cards = 3 if (is_spire or is_pendant) else rng.randint(3, 4)
    min_dot = math.sin(math.radians(20.5))  # > 20 deg from edge-on

    yaw_step = math.radians(rng.uniform(52.0, 68.0))  # 50-70 deg crossed yaw

    for i in range(n_cards):
        card_dir = Vector((0.6, 0.6, 0.53)).normalized()
        up_hint = Vector((0.0, 0.0, 1.0))

        for attempt in range(18):
            yaw = base_yaw + i * yaw_step + rng.uniform(-0.22, 0.22) + (attempt * 0.41 if attempt > 0 else 0.0)
            if is_pendant:
                # Near-vertical hanging spray: 60-80 deg from horizontal
                pitch = -math.radians(rng.uniform(60.0, 78.0))
            elif is_spire:
                pitch = math.radians(rng.uniform(25.0, 48.0))
            else:
                pitch = math.radians(rng.uniform(22.0, 48.0))

            cand_dir = Vector((
                math.cos(yaw) * math.cos(pitch),
                math.sin(yaw) * math.cos(pitch),
                math.sin(pitch),
            )).normalized()

            # Vary roll by +/-30 deg around the card forward axis
            base_up = Vector((0.0, 0.0, 1.0))
            right0 = cand_dir.cross(base_up)
            if right0.length < 1e-5:
                right0 = cand_dir.cross(Vector((1.0, 0.0, 0.0)))
            right0.normalize()
            up0 = right0.cross(cand_dir).normalized()

            roll = math.radians(rng.uniform(-30.0, 30.0))
            cand_up = (up0 * math.cos(roll) + right0 * math.sin(roll)).normalized()

            right = cand_dir.cross(cand_up).normalized()
            normal = right.cross(cand_dir).normalized()

            if is_pendant:
                # Near-vertical cards: must not be edge-on to the 4 side views (±X, ±Y)
                ok = abs(normal.x) >= min_dot and abs(normal.y) >= min_dot
            else:
                # Reject within 20 deg of edge-on to all 4 side views AND top view
                ok = abs(normal.x) >= min_dot and abs(normal.y) >= min_dot and abs(normal.z) >= min_dot

            if ok:
                card_dir = cand_dir
                up_hint = cand_up
                break

        if is_pendant:
            sprig_idx = 0 if i == 0 else rng.choice(CLUMP_SPRIGS)
            card_col = lerp_rgba(col_interior, clump_base_col, rng.uniform(0.55, 0.92))
        elif is_spire:
            sprig_idx = rng.choice(CLUMP_SPRIGS)
            card_col = lerp_rgba(clump_base_col, col_lit_top, rng.uniform(0.40, 0.85))
        else:
            sprig_idx = rng.choice(CLUMP_SPRIGS)
            lit_mix = rng.uniform(0.35, 0.85) * ao_t if i == 0 else rng.uniform(0.05, 0.45) * ao_t
            card_col = lerp_rgba(clump_base_col, col_lit_top, lit_mix)

        u0, v0, u1, v1 = SPRIG_UVS[sprig_idx]
        sprig_aspect = ((u1 - u0) * img_aspect) / max(1e-4, (v1 - v0))

        card_len = clump_size * rng.uniform(0.92, 1.10)
        card_w = card_len * sprig_aspect

        jitter = Vector((
            rng.uniform(-0.14, 0.14) * clump_size,
            rng.uniform(-0.14, 0.14) * clump_size,
            rng.uniform(-0.10, 0.14) * clump_size,
        ))
        bend = card_w * rng.uniform(0.08, 0.14)

        add_bent_card(
            bm, uv_layer, col_layer, center + jitter, card_dir, up_hint,
            card_w, card_len, bend, SPRIG_UVS[sprig_idx],
            card_color=card_col, mat_idx=1, anchor_base=is_pendant
        )


def build_tall_pine(name, seed, wood_mat, foliage_mat, img_aspect, height_scale=1.0):
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    col_layer = bm.loops.layers.color.new("Col")

    # Vertex-colour tints applied over the desaturated bark texture
    col_lower_base = hex_to_rgba("#9a8270")   # yields ~#4a3a30 with desaturated bark
    col_lower_plate = hex_to_rgba("#e09e70")  # patchy #6b4a36 warm plates in bottom 6-8 m
    col_upper_wood = hex_to_rgba("#6c645c")   # darker, greyer #3a332c for upper trunk & branches
    col_dead_stub = hex_to_rgba("#e2d8cc")    # lighter grey-brown #5a524a so stubs read clearly

    height = 35.0 * height_scale
    base_radius = rng.uniform(0.38, 0.45) * height_scale
    tip_radius = rng.uniform(0.035, 0.045) * height_scale

    # 1. Build trunk polyline (straight with subtle organic sway near top)
    n_trunk_segs = 32
    trunk_pts = []
    trunk_radii = []
    trunk_colors = []
    sway_dir = Vector((rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), 0.0)).normalized()
    sway_amp = rng.uniform(0.16, 0.30) * height_scale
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

    # 2. Dead stubs: 5 stubs, 0.8-1.0 m long beyond trunk surface, 8-10 cm thick tapering
    #    to 2 cm, #5a524a, angled down 10-20 deg, with a 0.3 m forked twig on 2 of them.
    crown_start_frac = rng.uniform(0.49, 0.52)
    crown_start_z = height * crown_start_frac
    n_stubs = 5
    stub_min_z = 5.0 * height_scale
    stub_max_z = crown_start_z - 0.9 * height_scale
    stub_span = max(1.0, stub_max_z - stub_min_z)

    fork_indices = set(rng.sample(range(n_stubs), 2))
    base_stub_az = rng.uniform(0.0, 2.0 * math.pi)
    for s in range(n_stubs):
        base_frac = (s + rng.uniform(0.10, 0.88)) / n_stubs
        z_stub = stub_min_z + base_frac * stub_span
        p_center, r_tr = sample_trunk(z_stub)
        az = base_stub_az + s * (2.0 * math.pi / n_stubs) + rng.uniform(-0.40, 0.40)
        horiz = Vector((math.cos(az), math.sin(az), 0.0))
        # Start just inside trunk surface, extend 0.8-1.0 m BEYOND trunk surface
        p_in = p_center + horiz * (r_tr * 0.65)
        p_surf = p_center + horiz * r_tr

        stub_len = rng.uniform(0.80, 1.00) * height_scale
        pitch = -math.radians(rng.uniform(10.0, 20.0))
        d = Vector((math.cos(az) * math.cos(pitch), math.sin(az) * math.cos(pitch), math.sin(pitch)))

        p1 = p_surf + d * (stub_len * 0.50) + Vector((0, 0, rng.uniform(-0.03, 0.02)))
        p2 = p_surf + d * stub_len + Vector((rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), rng.uniform(-0.04, 0.02)))
        r0 = rng.uniform(0.042, 0.052) * height_scale  # 8.4-10.4 cm diameter at base
        r_tip = 0.010 * height_scale                   # 2 cm diameter at tip
        add_tube(
            bm, uv_layer, col_layer, [p_in, p_surf, p1, p2],
            [r0 * 1.05, r0, r0 * 0.62, r_tip],
            sides=6, mat_idx=0, v_scale=0.8, ring_colors=[col_dead_stub] * 4
        )

        if s in fork_indices:
            fork_az = az + rng.choice([-1, 1]) * rng.uniform(0.50, 0.85)
            fd = Vector((math.cos(fork_az), math.sin(fork_az), rng.uniform(-0.30, -0.08))).normalized()
            fp = p1 + fd * (0.30 * height_scale)
            add_tube(
                bm, uv_layer, col_layer, [p1, fp], [r0 * 0.48, 0.008 * height_scale],
                sides=5, mat_idx=0, v_scale=0.8, ring_colors=[col_dead_stub] * 2
            )

    # 3. Live crown branches with vertical pad overlap (0.65-0.95 m whorl spacing)
    #    and 4-6 deliberate 1.2-1.8 m gaps for ~30% see-through raggedness.
    spire_start_z = height - 3.0 * height_scale
    leader_base_z = height - rng.uniform(1.2, 1.7) * height_scale

    whorl_zs = []
    z_curr = crown_start_z
    # Pick 4-6 heights where we insert a deliberate 1.2-1.8 m vertical gap
    n_gaps = rng.randint(4, 6)
    gap_zs = sorted(rng.uniform(crown_start_z + 2.2 * height_scale, spire_start_z - 0.8 * height_scale) for _ in range(n_gaps))
    gap_idx = 0

    while z_curr < leader_base_z:
        whorl_zs.append(z_curr)
        if gap_idx < len(gap_zs) and z_curr >= gap_zs[gap_idx]:
            step = rng.uniform(1.25, 1.75) * height_scale
            gap_idx += 1
        elif z_curr >= spire_start_z:
            step = rng.uniform(0.50, 0.72) * height_scale
        else:
            step = rng.uniform(0.68, 0.96) * height_scale
        z_curr += step

    # Choose 2 middle/upper whorls to host a protruding "poker" branch
    mid_whorl_indices = [
        idx for idx, zw in enumerate(whorl_zs)
        if idx >= 4 and zw < spire_start_z - 1.2 * height_scale
    ]
    n_pokers = min(len(mid_whorl_indices), 2)
    poker_whorls = set(rng.sample(mid_whorl_indices, n_pokers)) if n_pokers > 0 else set()

    spire_side_az = rng.uniform(0.0, 2.0 * math.pi)

    for whorl_idx, z_w in enumerate(whorl_zs):
        crown_t = (z_w - crown_start_z) / max(1e-4, (height - crown_start_z))
        is_spire = z_w >= spire_start_z
        is_bottom_droop = (whorl_idx < 3)  # bottom 3 live whorls droop strongly

        if is_spire:
            n_branches = rng.randint(1, 2)
        elif is_bottom_droop:
            n_branches = rng.randint(3, 4)
        else:
            # 1.5x fuller middle/upper whorls
            n_branches = rng.randint(4, 5)

        azimuths = []
        for _ in range(n_branches):
            for _attempt in range(12):
                if is_spire:
                    cand = spire_side_az + rng.uniform(-1.1, 1.1)
                else:
                    cand = rng.uniform(0.0, 2.0 * math.pi)
                if all(abs((cand - a + math.pi) % (2.0 * math.pi) - math.pi) > 0.70 for a in azimuths):
                    azimuths.append(cand)
                    break
            else:
                azimuths.append(rng.uniform(0.0, 2.0 * math.pi))

        poker_branch_idx = rng.randrange(n_branches) if whorl_idx in poker_whorls else -1

        for b, az in enumerate(azimuths):
            z_b = z_w + rng.uniform(-0.18, 0.18) * height_scale
            p0, r_tr = sample_trunk(z_b)

            len_var = rng.uniform(0.80, 1.18)
            is_poker = (b == poker_branch_idx)

            # Target max crown width ~8.9 m (radius ~4.45 m including foliage -> branch reach ~3.3-3.6 m)
            # Widest at ~1/3 up the crown (crown_t ~ 0.25-0.35), linear taper to top
            if is_bottom_droop:
                # Bottom 3 live whorls: pitch -25 to -35 deg, tips fall a further 0.5-1.0 m
                max_len = rng.uniform(3.2, 3.7) * height_scale * (0.90 + 0.10 * len_var)
                pitch_deg = rng.uniform(-34.0, -25.0)
                tip_drop = rng.uniform(0.50, 0.95) * height_scale
                tip_curl_deg = 0.0
            elif not is_spire:
                # Linear taper from widest (~3.45 m reach at crown_t=0.30) to spire (~0.45 m at crown_t=0.86)
                taper_t = max(0.0, min(1.0, (crown_t - 0.26) / max(0.01, (0.86 - 0.26))))
                base_env = 3.45 * (1.0 - 0.84 * taper_t)
                max_len = base_env * height_scale * len_var
                tip_drop = 0.0
                if crown_t < 0.62:
                    pitch_deg = rng.uniform(-8.0, 4.0)
                    tip_curl_deg = rng.uniform(8.0, 14.0)
                else:
                    pitch_deg = rng.uniform(26.0, 42.0)
                    tip_curl_deg = rng.uniform(5.0, 10.0)
            else:
                # Top 3 m spire: <= 1.0-1.2 m total width
                max_len = rng.uniform(0.22, 0.44) * height_scale
                pitch_deg = rng.uniform(34.0, 50.0)
                tip_drop = 0.0
                tip_curl_deg = rng.uniform(4.0, 8.0)

            if is_poker:
                max_len += rng.uniform(0.45, 0.75) * height_scale

            pitch = math.radians(pitch_deg)
            curl_rad = math.radians(tip_curl_deg)
            horiz = Vector((math.cos(az), math.sin(az), 0.0))

            n_bsegs = 5 if not is_spire else 2
            b_pts = []
            b_rads = []
            if is_spire:
                r_b0 = min(r_tr * 0.36, rng.uniform(0.015, 0.024) * height_scale)
                r_tip = 0.008 * height_scale
            else:
                r_b0 = min(r_tr * 0.42, rng.uniform(0.048, 0.058) * height_scale)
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
                drop_step = Vector((0.0, 0.0, -tip_drop * ((kt ** 2) - ((k - 1) / n_bsegs) ** 2)))
                curr_p = curr_p + seg_dir * seg_len + lat + drop_step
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

            # Tip foliage clump on primary branch (1.0-1.5 m in main crown, 0.4-0.6 m in spire)
            tip_dir = (b_pts[-1] - b_pts[-2]).normalized()
            tip_clump_size = (rng.uniform(0.42, 0.60) if is_spire else rng.uniform(1.10, 1.48)) * height_scale
            add_foliage_clump(
                bm, uv_layer, col_layer, b_pts[-1], tip_dir,
                tip_clump_size, rng, img_aspect, trunk_dist_frac=1.0,
                is_spire=is_spire, is_pendant=is_bottom_droop
            )

            # Inner clumps along primary branch (more on middle/upper for 1.5x density)
            if not is_spire and max_len > 0.9 * height_scale:
                n_inner = 3 if max_len > 2.2 * height_scale else 2
                for ic in range(n_inner):
                    bt = (0.34 + 0.56 * (ic / max(1, n_inner - 1))) + rng.uniform(-0.05, 0.05)
                    bt = max(0.28, min(0.90, bt))
                    ip, _, idir = sample_branch(bt)
                    inner_size = rng.uniform(1.00, 1.42) * height_scale
                    add_foliage_clump(
                        bm, uv_layer, col_layer, ip, idir,
                        inner_size, rng, img_aspect, trunk_dist_frac=bt * 0.85,
                        is_spire=False, is_pendant=is_bottom_droop
                    )

            # Hang additional pendant sprays 0.5-0.9 m below bottom 3 drooping whorls
            if is_bottom_droop:
                for pt_frac in (0.55, 0.82):
                    pp, _, pdir = sample_branch(pt_frac)
                    hang_pos = pp - Vector((0.0, 0.0, rng.uniform(0.25, 0.55) * height_scale))
                    add_foliage_clump(
                        bm, uv_layer, col_layer, hang_pos, pdir,
                        rng.uniform(0.95, 1.30) * height_scale, rng, img_aspect,
                        trunk_dist_frac=pt_frac, is_spire=False, is_pendant=True
                    )

            # Secondary sub-branches along outer 60% of primary branch
            if not is_spire and max_len > 1.0 * height_scale:
                n_subs = rng.randint(2, 3) if max_len > 2.0 * height_scale else 2
                for sb in range(n_subs):
                    attach_t = rng.uniform(0.38, 0.80)
                    sp0, sr0, _ = sample_branch(attach_t)

                    side_sign = 1.0 if (sb % 2 == 0) else -1.0
                    sub_az = az + side_sign * rng.uniform(0.45, 0.90)
                    sub_pitch = pitch + (rng.uniform(-0.18, 0.02) if is_bottom_droop else rng.uniform(-0.05, 0.22))
                    sub_dir = Vector((
                        math.cos(sub_az) * math.cos(sub_pitch),
                        math.sin(sub_az) * math.cos(sub_pitch),
                        math.sin(sub_pitch),
                    )).normalized()
                    sub_len = max_len * rng.uniform(0.24, 0.38)
                    sp1 = sp0 + sub_dir * (sub_len * 0.55)
                    z_lift = -sub_len * 0.18 if is_bottom_droop else sub_len * 0.14
                    sp2 = sp0 + sub_dir * sub_len + Vector((0.0, 0.0, z_lift))

                    add_tube(
                        bm, uv_layer, col_layer, [sp0, sp1, sp2],
                        [sr0 * 0.68, sr0 * 0.40, max(0.008 * height_scale, sr0 * 0.18)],
                        sides=5, mat_idx=0, v_scale=0.8, ring_colors=[col_upper_wood] * 3
                    )
                    sub_clump_size = rng.uniform(1.00, 1.42) * height_scale
                    add_foliage_clump(
                        bm, uv_layer, col_layer, sp2, (sp2 - sp1).normalized(),
                        sub_clump_size, rng, img_aspect, trunk_dist_frac=min(1.0, attach_t + 0.25),
                        is_spire=False, is_pendant=is_bottom_droop
                    )

    # 4. Asymmetric spire top: thin leader sticks up 1-1.5 m above last regular whorl,
    #    with 2-3 small clumps (0.4-0.6 m) offset to one side, total width <= 1.0-1.2 m.
    n_spire_clumps = rng.randint(2, 3)
    for sc in range(n_spire_clumps):
        z_sc = leader_base_z + rng.uniform(0.10, 0.85) * (height - leader_base_z)
        p_sc, _ = sample_trunk(z_sc)
        off_az = spire_side_az + rng.uniform(-0.75, 0.75)
        off_dist = rng.uniform(0.12, 0.26) * height_scale
        clump_pos = p_sc + Vector((math.cos(off_az) * off_dist, math.sin(off_az) * off_dist, 0.0))
        add_foliage_clump(
            bm, uv_layer, col_layer, clump_pos,
            Vector((math.cos(off_az) * 0.4, math.sin(off_az) * 0.4, 0.9)).normalized(),
            rng.uniform(0.42, 0.58) * height_scale, rng, img_aspect,
            trunk_dist_frac=1.0, is_spire=True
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
    foliage_rgba_path, img_aspect = prepare_foliage_rgba(foliage_src, foliage_rgba_path)
    wood_mat, foliage_mat = create_materials(bark_adj_path, foliage_rgba_path)

    # 3 variants: ~35 m, ~31 m (-11%), ~39 m (+11%) within 28-42 m brief
    variants = [
        ("tall_pine_0", 1001, 1.00),
        ("tall_pine_1", 2029, 0.89),
        ("tall_pine_2", 3047, 1.11),
    ]

    for name, seed, scale in variants:
        obj, h, cw, tris = build_tall_pine(
            name, seed, wood_mat, foliage_mat, img_aspect, height_scale=scale
        )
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
