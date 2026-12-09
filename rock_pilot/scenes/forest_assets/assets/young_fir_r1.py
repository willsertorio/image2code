import bpy
import bmesh
import argparse
import math
import os
import random
import sys
from mathutils import Matrix, Vector
import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description="Build young_fir GLB asset with 3 variants.")
    parser.add_argument("--tex", required=True, help="Folder containing young_fir_foliage.png and young_fir_bark.png")
    parser.add_argument("--out", required=True, help="Output GLB file path")
    # Handle Blender's own args if invoked via blender --background --python script.py -- ...
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    return parser.parse_args(argv)


def prepare_foliage_rgba(src_path, dst_path):
    """Convert white-background foliage PNG to clean RGBA PNG and detect sprig UV boxes."""
    img = Image.open(src_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape

    # Identify background: pure/near white
    min_c = arr.min(axis=2)
    mean_c = arr.mean(axis=2)
    is_fg = (min_c < 222.0) & (mean_c < 232.0)

    # Clean white fringe on foreground edge pixels
    # Find foreground pixels adjacent to background (1-pixel and 2-pixel border)
    pad = np.pad(is_fg, 1, mode="constant", constant_values=False)
    eroded1 = (
        pad[0:h, 1:w + 1] & pad[2:h + 2, 1:w + 1] &
        pad[1:h + 1, 0:w] & pad[1:h + 1, 2:w + 2]
    )
    edge1 = is_fg & (~eroded1)

    # Target dark fir foliage colour (#1f3a2c)
    fg_dark = np.array([31.0, 58.0, 44.0], dtype=np.float32)

    out_rgb = arr.copy()
    # Darken bright fringe pixels on the boundary toward the foliage colour
    bright_edge = edge1 & (mean_c > 110.0)
    if np.any(bright_edge):
        blend = np.clip((mean_c[bright_edge] - 110.0) / 120.0, 0.0, 1.0)[:, None]
        out_rgb[bright_edge] = out_rgb[bright_edge] * (1.0 - 0.75 * blend) + fg_dark * (0.75 * blend)

    # Fill transparent background RGB with dark foliage colour so mipmaps never bleed white
    out_rgb[~is_fg] = fg_dark

    alpha = np.where(is_fg, 255, 0).astype(np.uint8)
    rgba = np.dstack([np.clip(out_rgb, 0, 255).astype(np.uint8), alpha])

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(dst_path)

    # Detect sprig bounding boxes from foreground mask (downsampled for speed)
    sprigs = detect_sprig_uvs(is_fg)
    return sprigs


def detect_sprig_uvs(mask):
    """Find connected components in the foreground mask and return UV rectangles (u0, v0, u1, v1)."""
    h, w = mask.shape
    step = max(1, min(h, w) // 256)
    small = mask[::step, ::step]
    sh, sw = small.shape

    visited = np.zeros_like(small, dtype=bool)
    boxes = []

    for y in range(sh):
        for x in range(sw):
            if small[y, x] and not visited[y, x]:
                stack = [(y, x)]
                visited[y, x] = True
                min_y = max_y = y
                min_x = max_x = x
                count = 0
                while stack:
                    cy, cx = stack.pop()
                    count += 1
                    if cy < min_y:
                        min_y = cy
                    if cy > max_y:
                        max_y = cy
                    if cx < min_x:
                        min_x = cx
                    if cx > max_x:
                        max_x = cx
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < sh and 0 <= nx < sw and small[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            stack.append((ny, nx))
                if count >= 25:
                    # Convert to Blender UV (v=0 at bottom, v=1 at top) with small margin
                    u0 = max(0.0, (min_x * step - 4) / w)
                    u1 = min(1.0, ((max_x + 1) * step + 4) / w)
                    v0 = max(0.0, 1.0 - ((max_y + 1) * step + 4) / h)
                    v1 = min(1.0, 1.0 - (min_y * step - 4) / h)
                    area = (u1 - u0) * (v1 - v0)
                    aspect = (u1 - u0) * w / max(1.0, (v1 - v0) * h)
                    boxes.append({"uv": (u0, v0, u1, v1), "area": area, "aspect": aspect})

    boxes.sort(key=lambda b: b["area"], reverse=True)

    # Classify into large fans, medium fans, and single shoots
    large_fans = [b for b in boxes if b["area"] >= 0.12]
    med_fans = [b for b in boxes if 0.04 <= b["area"] < 0.12]
    shoots = [b for b in boxes if b["area"] < 0.04]

    # Fallbacks in case of unexpected image layout
    if not large_fans:
        large_fans = [
            {"uv": (0.02, 0.23, 0.45, 0.92), "area": 0.29, "aspect": 1.15},
            {"uv": (0.55, 0.23, 0.97, 0.96), "area": 0.30, "aspect": 1.08},
        ]
    if not med_fans:
        med_fans = [{"uv": (0.38, 0.03, 0.63, 0.53), "area": 0.12, "aspect": 0.95}]
    if not shoots:
        shoots = [
            {"uv": (0.46, 0.65, 0.55, 0.92), "area": 0.024, "aspect": 0.45},
            {"uv": (0.05, 0.05, 0.15, 0.36), "area": 0.031, "aspect": 0.45},
            {"uv": (0.85, 0.05, 0.95, 0.36), "area": 0.031, "aspect": 0.45},
        ]

    return {"large": large_fans, "medium": med_fans, "shoot": shoots}


def create_materials(bark_path, foliage_rgba_path):
    # Wood material
    mat_wood = bpy.data.materials.new(name="wood")
    mat_wood.use_nodes = True
    nt_w = mat_wood.node_tree
    nt_w.nodes.clear()

    out_w = nt_w.nodes.new("ShaderNodeOutputMaterial")
    bsdf_w = nt_w.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_w.inputs["Roughness"].default_value = 0.9

    tex_w = nt_w.nodes.new("ShaderNodeTexImage")
    img_w = bpy.data.images.load(bark_path)
    tex_w.image = img_w

    nt_w.links.new(tex_w.outputs["Color"], bsdf_w.inputs["Base Color"])
    nt_w.links.new(bsdf_w.outputs["BSDF"], out_w.inputs["Surface"])

    # Foliage material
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

    tex_f = nt_f.nodes.new("ShaderNodeTexImage")
    img_f = bpy.data.images.load(foliage_rgba_path)
    tex_f.image = img_f

    nt_f.links.new(tex_f.outputs["Color"], bsdf_f.inputs["Base Color"])
    nt_f.links.new(tex_f.outputs["Alpha"], bsdf_f.inputs["Alpha"])
    nt_f.links.new(bsdf_f.outputs["BSDF"], out_f.inputs["Surface"])

    return mat_wood, mat_fol


def add_tapered_tube(bm, uv_layer, points, radii, sides=6, mat_index=0, uv_v_scale=1.0):
    """Add a tapered, smooth-shaded tube along 3D points with UVs."""
    rings = []
    n_pts = len(points)
    v_accum = 0.0
    v_coords = [0.0]

    for i in range(1, n_pts):
        v_accum += (points[i] - points[i - 1]).length * uv_v_scale
        v_coords.append(v_accum)

    prev_right = None
    for i, (pt, rad) in enumerate(zip(points, radii)):
        if i == 0:
            tangent = (points[1] - points[0]).normalized()
        elif i == n_pts - 1:
            tangent = (points[-1] - points[-2]).normalized()
        else:
            tangent = (points[i + 1] - points[i - 1]).normalized()

        if tangent.length < 1e-6:
            tangent = Vector((0.0, 0.0, 1.0))

        if prev_right is None:
            ref = Vector((1.0, 0.0, 0.0)) if abs(tangent.x) < 0.85 else Vector((0.0, 1.0, 0.0))
            right = tangent.cross(ref).normalized()
        else:
            right = (prev_right - tangent * prev_right.dot(tangent))
            if right.length < 1e-6:
                ref = Vector((1.0, 0.0, 0.0)) if abs(tangent.x) < 0.85 else Vector((0.0, 1.0, 0.0))
                right = tangent.cross(ref).normalized()
            else:
                right.normalize()
        prev_right = right
        up = tangent.cross(right).normalized()

        ring = []
        for s in range(sides):
            ang = 2.0 * math.pi * s / sides
            offset = (right * math.cos(ang) + up * math.sin(ang)) * rad
            ring.append(bm.verts.new(pt + offset))
        rings.append(ring)

    for i in range(n_pts - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        v0 = v_coords[i]
        v1 = v_coords[i + 1]
        for s in range(sides):
            s_next = (s + 1) % sides
            u0 = s / sides
            u1 = (s + 1) / sides
            try:
                f = bm.faces.new((r0[s], r0[s_next], r1[s_next], r1[s]))
                f.material_index = mat_index
                f.smooth = True
                loops = f.loops
                loops[0][uv_layer].uv = (u0, v0)
                loops[1][uv_layer].uv = (u1, v0)
                loops[2][uv_layer].uv = (u1, v1)
                loops[3][uv_layer].uv = (u0, v1)
            except ValueError:
                pass


def add_foliage_card(bm, uv_layer, base_pos, forward, up_hint, width, length, uv_rect,
                     roll=0.0, pitch=0.0, flip_u=False, mat_index=1):
    """Add a single flat foliage quad rooted at base_pos, extending along forward."""
    fwd = forward.normalized()
    right = fwd.cross(up_hint)
    if right.length < 1e-5:
        alt = Vector((1.0, 0.0, 0.0)) if abs(fwd.x) < 0.85 else Vector((0.0, 1.0, 0.0))
        right = fwd.cross(alt)
    right.normalize()
    up = right.cross(fwd).normalized()

    # Apply pitch around right axis
    if abs(pitch) > 1e-5:
        rot_p = Matrix.Rotation(pitch, 3, right)
        fwd = rot_p @ fwd
        up = rot_p @ up

    # Apply roll around forward axis
    if abs(roll) > 1e-5:
        rot_r = Matrix.Rotation(roll, 3, fwd)
        right = rot_r @ right
        up = rot_r @ up

    hw = width * 0.5
    p0 = base_pos - right * hw
    p1 = base_pos + right * hw
    p2 = base_pos + right * hw + fwd * length
    p3 = base_pos - right * hw + fwd * length

    v0 = bm.verts.new(p0)
    v1 = bm.verts.new(p1)
    v2 = bm.verts.new(p2)
    v3 = bm.verts.new(p3)

    f = bm.faces.new((v0, v1, v2, v3))
    f.material_index = mat_index
    f.smooth = False

    u0, uv_v0, u1, uv_v1 = uv_rect
    if flip_u:
        u0, u1 = u1, u0

    f.loops[0][uv_layer].uv = (u0, uv_v0)
    f.loops[1][uv_layer].uv = (u1, uv_v0)
    f.loops[2][uv_layer].uv = (u1, uv_v1)
    f.loops[3][uv_layer].uv = (u0, uv_v1)


def crown_radius_profile(z_frac, max_radius):
    """Conical fir profile: widest near bottom, tapering steadily to sharp leader."""
    if z_frac < 0.0:
        return 0.0
    if z_frac > 0.94:
        return max_radius * 0.04 * max(0.0, (1.0 - z_frac) / 0.06)
    # Slight flare at bottom (z_frac ~ 0.08-0.18), then steady conical taper
    if z_frac < 0.10:
        t = z_frac / 0.10
        return max_radius * (0.82 + 0.18 * math.sin(t * math.pi * 0.5))
    t = (z_frac - 0.10) / 0.84
    return max_radius * ((1.0 - t) ** 1.08)


def build_young_fir(name, seed, height, width_ratio, lopsidedness, sprigs, mat_wood, mat_fol):
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    max_radius = height * width_ratio * 0.5
    base_radius = height * rng.uniform(0.011, 0.013)  # ~0.30-0.36m diameter at 14m

    # 1. Trunk (8-sided tapered tube, 12 segments)
    trunk_segs = 12
    trunk_pts = []
    trunk_rads = []
    lean_x = rng.uniform(-0.12, 0.12) * (1.0 + lopsidedness)
    lean_y = rng.uniform(-0.12, 0.12) * (1.0 + lopsidedness)
    for i in range(trunk_segs + 1):
        t = i / trunk_segs
        z = t * height
        sway = math.sin(t * math.pi) * 0.06
        x = lean_x * t + sway * math.cos(seed)
        y = lean_y * t + sway * math.sin(seed)
        trunk_pts.append(Vector((x, y, z)))
        rad = base_radius * ((1.0 - t) ** 1.15) + 0.012
        trunk_rads.append(rad)

    add_tapered_tube(bm, uv_layer, trunk_pts, trunk_rads, sides=8, mat_index=0, uv_v_scale=0.6)

    def trunk_center_at(z):
        t = max(0.0, min(1.0, z / height))
        idx_f = t * trunk_segs
        idx0 = min(trunk_segs - 1, int(idx_f))
        frac = idx_f - idx0
        return trunk_pts[idx0].lerp(trunk_pts[idx0 + 1], frac)

    # 2. Branch whorls from z ~ 0.45 m up to height - 0.85 m
    leader_len = rng.uniform(0.65, 0.90)
    z_start = rng.uniform(0.40, 0.60)
    z_end = height - leader_len

    # Whorl spacing 0.45 - 0.58 m
    z_levels = []
    z_cur = z_start
    while z_cur <= z_end:
        z_levels.append(z_cur)
        z_cur += rng.uniform(0.46, 0.58)

    large_sprigs = sprigs["large"]
    med_sprigs = sprigs["medium"]
    shoot_sprigs = sprigs["shoot"]

    # Slight directional bias for lopsidedness
    lopsided_ang = rng.uniform(0.0, 2.0 * math.pi)
    base_az = rng.uniform(0.0, 2.0 * math.pi)

    for w_idx, z in enumerate(z_levels):
        z_frac = z / height
        target_r = crown_radius_profile(z_frac, max_radius)
        if target_r < 0.14:
            continue

        # 5-6 branches per whorl (4 near very top)
        if z_frac > 0.82:
            n_branches = 4
        elif z_frac > 0.65:
            n_branches = 5
        else:
            n_branches = rng.choice([5, 6])

        # Golden-angle-like rotation between whorls so branches interleave
        whorl_az = base_az + w_idx * 2.39996 + rng.uniform(-0.18, 0.18)

        for b_idx in range(n_branches):
            az = whorl_az + (2.0 * math.pi * b_idx / n_branches) + rng.uniform(-0.22, 0.22)
            # Lopsided length modulation
            lop_factor = 1.0 + lopsidedness * 0.22 * math.cos(az - lopsided_ang)
            b_len = target_r * rng.uniform(0.86, 1.12) * lop_factor
            b_len = max(0.18, b_len)

            # Branch vertical angle:
            # Top (>0.72): +25 to +35 deg upward
            # Middle (0.30..0.72): roughly horizontal (-5 to +12 deg) with upturned tips
            # Bottom (<=0.30): drooping -15 to -25 deg with tips sweeping back up
            if z_frac > 0.72:
                t_top = (z_frac - 0.72) / 0.28
                base_pitch = math.radians(15.0 + 18.0 * t_top + rng.uniform(-4.0, 4.0))
                tip_lift = math.radians(10.0)
            elif z_frac > 0.30:
                t_mid = (z_frac - 0.30) / 0.42
                base_pitch = math.radians(-12.0 + 24.0 * t_mid + rng.uniform(-4.0, 4.0))
                tip_lift = math.radians(14.0)
            else:
                t_bot = z_frac / 0.30
                base_pitch = math.radians(-22.0 + 10.0 * t_bot + rng.uniform(-4.0, 3.0))
                tip_lift = math.radians(18.0)

            horiz_dir = Vector((math.cos(az), math.sin(az), 0.0))
            b_origin = trunk_center_at(z + rng.uniform(-0.06, 0.06))

            # Build 2-segment curved primary branch (3 points) for lower/mid, 1-segment for tiny top
            b_rad0 = max(0.010, min(0.045, b_len * 0.018))
            if b_len > 0.65:
                dir1 = (horiz_dir * math.cos(base_pitch) + Vector((0.0, 0.0, math.sin(base_pitch)))).normalized()
                p1 = b_origin + dir1 * (b_len * 0.55)
                pitch2 = base_pitch + tip_lift
                dir2 = (horiz_dir * math.cos(pitch2) + Vector((0.0, 0.0, math.sin(pitch2)))).normalized()
                p2 = p1 + dir2 * (b_len * 0.45)
                b_pts = [b_origin, p1, p2]
                b_rads = [b_rad0, b_rad0 * 0.55, 0.006]
            else:
                dir1 = (horiz_dir * math.cos(base_pitch) + Vector((0.0, 0.0, math.sin(base_pitch)))).normalized()
                p2 = b_origin + dir1 * b_len
                b_pts = [b_origin, p2]
                b_rads = [b_rad0, 0.005]

            add_tapered_tube(bm, uv_layer, b_pts, b_rads, sides=6, mat_index=0, uv_v_scale=1.2)

            # Helper to sample position and tangent along branch
            def branch_sample(u):
                if len(b_pts) == 3:
                    if u < 0.55:
                        lu = u / 0.55
                        pos = b_pts[0].lerp(b_pts[1], lu)
                        tang = (b_pts[1] - b_pts[0]).normalized()
                    else:
                        lu = (u - 0.55) / 0.45
                        pos = b_pts[1].lerp(b_pts[2], lu)
                        tang = (b_pts[2] - b_pts[1]).normalized()
                else:
                    pos = b_pts[0].lerp(b_pts[1], u)
                    tang = (b_pts[1] - b_pts[0]).normalized()
                return pos, tang

            # Populate foliage cards along the branch
            # Dense layered shelves + angled 3D volume cards
            n_pairs = max(2, int(b_len * 3.6))
            for k in range(n_pairs):
                u = 0.14 + 0.80 * (k / max(1, n_pairs - 1))
                pos, tang = branch_sample(u)
                side_vec = tang.cross(Vector((0.0, 0.0, 1.0)))
                if side_vec.length < 1e-5:
                    side_vec = Vector((1.0, 0.0, 0.0))
                else:
                    side_vec.normalize()

                # Scale cards larger near inner/mid branch, smaller near outer tip
                size_taper = 1.0 - 0.38 * u
                base_card_len = max(0.38, min(1.05, b_len * 0.36 * size_taper + 0.24))

                # Left and right lateral fan cards forming layered tiered shelves
                for side_sign in (-1.0, 1.0):
                    sprig = rng.choice(large_sprigs if u < 0.72 else med_sprigs)
                    c_len = base_card_len * rng.uniform(0.85, 1.15)
                    c_wid = c_len * sprig["aspect"] * rng.uniform(0.92, 1.08)
                    # Angle outward from branch by 32-55 degrees
                    splay = side_sign * math.radians(rng.uniform(32.0, 56.0))
                    c_fwd = (tang * math.cos(splay) + side_vec * math.sin(splay)).normalized()
                    # Slight upward/downward pitch and varied roll for 3D fullness
                    c_pitch = math.radians(rng.uniform(-14.0, 18.0))
                    c_roll = side_sign * math.radians(rng.uniform(12.0, 38.0))
                    add_foliage_card(
                        bm, uv_layer,
                        pos + side_vec * (side_sign * 0.03),
                        c_fwd, Vector((0.0, 0.0, 1.0)),
                        c_wid, c_len, sprig["uv"],
                        roll=c_roll, pitch=c_pitch,
                        flip_u=(side_sign < 0), mat_index=1
                    )

                # Add an upper/angled crest card on every other step for vertical thickness
                if k % 2 == 0:
                    sprig = rng.choice(med_sprigs if u > 0.5 else large_sprigs)
                    c_len = base_card_len * rng.uniform(0.75, 1.0)
                    c_wid = c_len * sprig["aspect"] * 0.95
                    c_pitch = math.radians(rng.uniform(14.0, 34.0))
                    c_roll = math.radians(rng.uniform(-30.0, 30.0))
                    add_foliage_card(
                        bm, uv_layer,
                        pos + Vector((0.0, 0.0, 0.02)),
                        tang, Vector((0.0, 0.0, 1.0)),
                        c_wid, c_len, sprig["uv"],
                        roll=c_roll, pitch=c_pitch,
                        flip_u=(rng.random() < 0.5), mat_index=1
                    )

            # Tip shoot card extending the branch tip cleanly
            tip_pos, tip_tang = branch_sample(0.96)
            tip_sprig = rng.choice(med_sprigs if b_len > 0.8 else shoot_sprigs)
            tip_len = max(0.32, min(0.72, b_len * 0.28 + 0.18))
            tip_wid = tip_len * tip_sprig["aspect"]
            add_foliage_card(
                bm, uv_layer,
                tip_pos - tip_tang * 0.05,
                tip_tang, Vector((0.0, 0.0, 1.0)),
                tip_wid, tip_len, tip_sprig["uv"],
                roll=math.radians(rng.uniform(-20.0, 20.0)),
                pitch=math.radians(rng.uniform(6.0, 18.0)),
                flip_u=(rng.random() < 0.5), mat_index=1
            )

    # 3. Sharp single leader at the top (0.65 - 0.90 m tall) with dense needle shoots around it
    leader_base_z = height - leader_len
    n_leader_cards = 14
    for i in range(n_leader_cards):
        t = i / max(1, n_leader_cards - 1)
        lz = leader_base_z + t * (leader_len * 0.88)
        laz = i * 2.39996 + rng.uniform(-0.2, 0.2)
        l_dir = Vector((math.cos(laz) * 0.30, math.sin(laz) * 0.30, 0.95)).normalized()
        sprig = rng.choice(shoot_sprigs)
        c_len = (0.42 - 0.20 * t) * rng.uniform(0.9, 1.1)
        c_wid = c_len * max(0.38, sprig["aspect"])
        add_foliage_card(
            bm, uv_layer,
            trunk_center_at(lz),
            l_dir, Vector((math.cos(laz), math.sin(laz), 0.0)),
            c_wid, c_len, sprig["uv"],
            roll=math.radians(rng.uniform(-25.0, 25.0)),
            pitch=0.0,
            flip_u=(rng.random() < 0.5), mat_index=1
        )

    # Very top vertical tip crossed shoots
    top_pt = trunk_center_at(height - 0.18)
    for k in range(2):
        sprig = rng.choice(shoot_sprigs)
        ang = k * math.pi * 0.5 + rng.uniform(-0.2, 0.2)
        add_foliage_card(
            bm, uv_layer,
            top_pt,
            Vector((0.0, 0.0, 1.0)),
            Vector((math.cos(ang), math.sin(ang), 0.0)),
            0.14, 0.24, sprig["uv"],
            roll=0.0, pitch=0.0,
            flip_u=(k == 1), mat_index=1
        )

    # Build mesh and object
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    mesh.materials.append(mat_wood)
    mesh.materials.append(mat_fol)
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = (0.0, 0.0, 0.0)

    # Compute stats
    verts_co = [v.co for v in mesh.vertices]
    min_z = min(v.z for v in verts_co)
    max_z = max(v.z for v in verts_co)
    min_x = min(v.x for v in verts_co)
    max_x = max(v.x for v in verts_co)
    min_y = min(v.y for v in verts_co)
    max_y = max(v.y for v in verts_co)
    actual_h = max_z - min_z
    crown_w = max(max_x - min_x, max_y - min_y)

    # Triangle count
    tri_count = sum(len(p.vertices) - 2 for p in mesh.polygons)
    print(f"{name}: height={actual_h:.2f}m, crown_width={crown_w:.2f}m, tris={tri_count}")
    return obj


def main():
    args = parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)

    foliage_src = os.path.join(args.tex, "young_fir_foliage.png")
    bark_src = os.path.join(args.tex, "young_fir_bark.png")
    if not os.path.isfile(foliage_src):
        raise FileNotFoundError(f"Missing foliage texture: {foliage_src}")
    if not os.path.isfile(bark_src):
        raise FileNotFoundError(f"Missing bark texture: {bark_src}")

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    foliage_rgba_path = os.path.join(out_dir, "young_fir_foliage_rgba.png")

    sprigs = prepare_foliage_rgba(foliage_src, foliage_rgba_path)
    mat_wood, mat_fol = create_materials(bark_src, foliage_rgba_path)

    # 3 variants: standard 14m, taller & narrower (0.32 width ratio), and slightly shorter/wider organic
    variants = [
        ("young_fir_0", 101, 14.0, 0.42, 0.08),
        ("young_fir_1", 202, 16.0, 0.32, 0.06),
        ("young_fir_2", 303, 12.6, 0.44, 0.16),
    ]

    for name, seed, height, width_ratio, lopsidedness in variants:
        build_young_fir(name, seed, height, width_ratio, lopsidedness, sprigs, mat_wood, mat_fol)

    # Pack images so they are embedded cleanly in the GLB
    bpy.ops.file.pack_all()

    bpy.ops.export_scene.gltf(
        filepath=args.out,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
    )


if __name__ == "__main__":
    main()
