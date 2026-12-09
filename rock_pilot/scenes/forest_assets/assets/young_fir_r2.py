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
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    return parser.parse_args(argv)


def prepare_foliage_rgba(src_path, dst_path):
    """Convert white-background foliage PNG to clean, colour-corrected RGBA PNG and detect sprig UV boxes."""
    img = Image.open(src_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape

    # Identify foreground (non-white)
    min_c = arr.min(axis=2)
    mean_c = arr.mean(axis=2)
    is_fg = (min_c < 220.0) & (mean_c < 230.0)

    # Remove tiny isolated 1-2px specks using a 3x3 neighbor count
    pad = np.pad(is_fg.astype(np.uint8), 1, mode="constant", constant_values=0)
    nbrs = (
        pad[0:h, 0:w] + pad[0:h, 1:w + 1] + pad[0:h, 2:w + 2] +
        pad[1:h + 1, 0:w] + pad[1:h + 1, 2:w + 2] +
        pad[2:h + 2, 0:w] + pad[2:h + 2, 1:w + 1] + pad[2:h + 2, 2:w + 2]
    )
    is_fg = is_fg & (nbrs >= 2)

    # Find 1-pixel and 2-pixel boundary of foreground to clean white fringe
    pad_fg = np.pad(is_fg, 1, mode="constant", constant_values=False)
    eroded1 = (
        pad_fg[0:h, 1:w + 1] & pad_fg[2:h + 2, 1:w + 1] &
        pad_fg[1:h + 1, 0:w] & pad_fg[1:h + 1, 2:w + 2]
    )
    edge1 = is_fg & (~eroded1)

    # Colour correction: shift from cyan-teal toward dark fir green-blue
    # Brief targets: base #1f3a2c (31,58,44), outer tips #2f4f3d (47,79,61), interior #12241b (18,36,27)
    out_rgb = arr.copy()
    if np.any(is_fg):
        fg_px = out_rgb[is_fg]
        # Reduce blue channel saturation (~18% less blue) and darken overall to match #1f3a2c - #2f4f3d
        r = fg_px[:, 0]
        g = fg_px[:, 1]
        b = fg_px[:, 2]

        # Desaturate blue toward green/luma and pull overall value into dark fir range
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        # Pull blue down by 20% relative to green, keep slight cool fir cast
        b_adj = b * 0.78 + lum * 0.04
        r_adj = r * 0.76
        g_adj = g * 0.82

        # Blend 35% toward target fir palette based on luminance so tips cap near #2f4f3d
        t_lum = np.clip((lum - 25.0) / 140.0, 0.0, 1.0)
        target_r = 18.0 + (47.0 - 18.0) * t_lum
        target_g = 36.0 + (79.0 - 36.0) * t_lum
        target_b = 27.0 + (61.0 - 27.0) * t_lum

        mix = 0.50
        new_r = r_adj * (1.0 - mix) + target_r * mix
        new_g = g_adj * (1.0 - mix) + target_g * mix
        new_b = b_adj * (1.0 - mix) + target_b * mix

        # Clamp highlights so nothing reads lighter than ~#2f4f3d (47, 79, 61)
        new_r = np.clip(new_r, 8.0, 52.0)
        new_g = np.clip(new_g, 16.0, 82.0)
        new_b = np.clip(new_b, 12.0, 64.0)

        out_rgb[is_fg] = np.stack([new_r, new_g, new_b], axis=1)

    # Darken any bright fringe pixels on the boundary
    fg_dark = np.array([26.0, 50.0, 38.0], dtype=np.float32)
    bright_edge = edge1 & (mean_c > 105.0)
    if np.any(bright_edge):
        out_rgb[bright_edge] = out_rgb[bright_edge] * 0.35 + fg_dark * 0.65

    # Fill transparent background RGB with dark foliage colour so mipmaps never bleed white
    out_rgb[~is_fg] = fg_dark

    alpha = np.where(is_fg, 255, 0).astype(np.uint8)
    rgba = np.dstack([np.clip(out_rgb, 0, 255).astype(np.uint8), alpha])

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(dst_path)

    sprigs = detect_sprig_uvs(is_fg)
    return sprigs


def detect_sprig_uvs(mask):
    """Find connected components in the foreground mask and return tight UV rectangles (u0, v0, u1, v1)."""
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
                if count >= 30:
                    # Tight UV box (no extra margin that could catch neighbor needles)
                    u0 = max(0.0, (min_x * step) / w)
                    u1 = min(1.0, ((max_x + 1) * step) / w)
                    v0 = max(0.0, 1.0 - ((max_y + 1) * step) / h)
                    v1 = min(1.0, 1.0 - (min_y * step) / h)
                    area = (u1 - u0) * (v1 - v0)
                    aspect = (u1 - u0) * w / max(1.0, (v1 - v0) * h)
                    boxes.append({"uv": (u0, v0, u1, v1), "area": area, "aspect": aspect})

    boxes.sort(key=lambda b: b["area"], reverse=True)

    large_fans = [b for b in boxes if b["area"] >= 0.12]
    med_fans = [b for b in boxes if 0.04 <= b["area"] < 0.12]
    shoots = [b for b in boxes if b["area"] < 0.04]

    if not large_fans:
        large_fans = [
            {"uv": (0.03, 0.24, 0.44, 0.91), "area": 0.27, "aspect": 1.12},
            {"uv": (0.56, 0.24, 0.96, 0.94), "area": 0.28, "aspect": 1.05},
        ]
    if not med_fans:
        med_fans = [{"uv": (0.39, 0.04, 0.62, 0.52), "area": 0.11, "aspect": 0.92}]
    if not shoots:
        shoots = [
            {"uv": (0.47, 0.66, 0.55, 0.91), "area": 0.020, "aspect": 0.45},
            {"uv": (0.06, 0.06, 0.15, 0.35), "area": 0.026, "aspect": 0.45},
            {"uv": (0.85, 0.06, 0.94, 0.35), "area": 0.026, "aspect": 0.45},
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
    tex_w.image = bpy.data.images.load(bark_path)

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
    tex_f.image = bpy.data.images.load(foliage_rgba_path)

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
            right = prev_right - tangent * prev_right.dot(tangent)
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
                     roll=0.0, pitch=0.0, flip_u=False, mat_index=1, min_z_clamp=0.03):
    """Add a single flat foliage quad rooted at base_pos, extending along forward."""
    fwd = forward.normalized()
    right = fwd.cross(up_hint)
    if right.length < 1e-5:
        alt = Vector((1.0, 0.0, 0.0)) if abs(fwd.x) < 0.85 else Vector((0.0, 1.0, 0.0))
        right = fwd.cross(alt)
    right.normalize()
    up = right.cross(fwd).normalized()

    if abs(pitch) > 1e-5:
        rot_p = Matrix.Rotation(pitch, 3, right)
        fwd = rot_p @ fwd
        up = rot_p @ up

    if abs(roll) > 1e-5:
        rot_r = Matrix.Rotation(roll, 3, fwd)
        right = rot_r @ right
        up = rot_r @ up

    hw = width * 0.5
    pts = [
        base_pos - right * hw,
        base_pos + right * hw,
        base_pos + right * hw + fwd * length,
        base_pos - right * hw + fwd * length,
    ]
    # Keep foliage from plunging below ground
    if min_z_clamp is not None:
        lowest = min(p.z for p in pts)
        if lowest < min_z_clamp:
            lift = min_z_clamp - lowest
            pts = [Vector((p.x, p.y, p.z + lift)) for p in pts]

    verts = [bm.verts.new(p) for p in pts]
    f = bm.faces.new(verts)
    f.material_index = mat_index
    f.smooth = False

    u0, uv_v0, u1, uv_v1 = uv_rect
    if flip_u:
        u0, u1 = u1, u0

    f.loops[0][uv_layer].uv = (u0, uv_v0)
    f.loops[1][uv_layer].uv = (u1, uv_v0)
    f.loops[2][uv_layer].uv = (u1, uv_v1)
    f.loops[3][uv_layer].uv = (u0, uv_v1)


def cone_envelope_radius(z, height, max_radius, leader_len):
    """Steady conical envelope from ground to leader base, with no bottom bulge."""
    z_top = height - leader_len
    if z >= z_top:
        return 0.0
    if z <= 0.0:
        return max_radius
    # Smooth linear-to-slightly-concave cone from max_radius at z=0 to 0.30m at leader base
    t = z / z_top
    r_tip = 0.28
    return r_tip + (max_radius - r_tip) * ((1.0 - t) ** 1.05)


def build_young_fir(name, seed, height, width_ratio, lopsidedness, sprigs, mat_wood, mat_fol):
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Target outer envelope radius so final crown width matches height * width_ratio
    max_radius = height * width_ratio * 0.5
    base_radius = height * rng.uniform(0.011, 0.013)  # ~0.31-0.36 m diameter at 14 m
    leader_len = rng.uniform(0.65, 0.85)

    # 1. Trunk (6-sided tapered tube, 10 segments, stopping slightly below top so leader foliage caps it)
    trunk_segs = 10
    trunk_pts = []
    trunk_rads = []
    lean_x = rng.uniform(-0.08, 0.08) * (1.0 + lopsidedness)
    lean_y = rng.uniform(-0.08, 0.08) * (1.0 + lopsidedness)
    trunk_top_z = height - 0.12
    for i in range(trunk_segs + 1):
        t = i / trunk_segs
        z = t * trunk_top_z
        sway = math.sin(t * math.pi) * 0.04
        x = lean_x * t + sway * math.cos(seed)
        y = lean_y * t + sway * math.sin(seed)
        trunk_pts.append(Vector((x, y, z)))
        rad = base_radius * ((1.0 - t) ** 1.2) + 0.008
        trunk_rads.append(rad)

    add_tapered_tube(bm, uv_layer, trunk_pts, trunk_rads, sides=6, mat_index=0, uv_v_scale=0.6)

    def trunk_center_at(z):
        t = max(0.0, min(1.0, z / trunk_top_z))
        idx_f = t * trunk_segs
        idx0 = min(trunk_segs - 1, int(idx_f))
        frac = idx_f - idx0
        return trunk_pts[idx0].lerp(trunk_pts[idx0 + 1], frac)

    # 2. Branch whorls from z ~ 0.65 m up to height - leader_len
    # Upper 3 m: tighter spacing (0.38-0.42 m) so whorls overlap with no bare trunk showing
    z_start = rng.uniform(0.60, 0.78)
    z_leader_base = height - leader_len
    z_upper_start = z_leader_base - 3.2

    z_levels = []
    z_cur = z_start
    while z_cur <= z_leader_base + 0.05:
        z_levels.append(min(z_cur, z_leader_base))
        if z_cur >= z_leader_base:
            break
        if z_cur >= z_upper_start:
            z_cur += rng.uniform(0.36, 0.41)
        else:
            z_cur += rng.uniform(0.46, 0.56)

    large_sprigs = sprigs["large"]
    med_sprigs = sprigs["medium"]
    shoot_sprigs = sprigs["shoot"]

    lopsided_ang = rng.uniform(0.0, 2.0 * math.pi)
    base_az = rng.uniform(0.0, 2.0 * math.pi)

    for w_idx, z in enumerate(z_levels):
        z_frac = z / height
        dist_from_leader = max(0.0, z_leader_base - z)
        env_r = cone_envelope_radius(z, height, max_radius, leader_len)

        # In upper 3 m, ensure smooth growth from 0.30 m at leader base to ~1.2 m at 3 m down
        if dist_from_leader < 3.0:
            upper_r = 0.30 + (min(1.25, env_r) - 0.30) * (dist_from_leader / 3.0)
            target_r = max(env_r, upper_r)
        else:
            target_r = env_r

        # 5-7 branches per whorl (5 in upper crown, 5-7 in mid/lower for scalloped shelf lobes)
        if dist_from_leader < 2.2:
            n_branches = 5
        elif z_frac > 0.55:
            n_branches = rng.choice([5, 6])
        else:
            n_branches = rng.choice([6, 7])

        whorl_az = base_az + w_idx * 2.39996 + rng.uniform(-0.15, 0.15)

        for b_idx in range(n_branches):
            az = whorl_az + (2.0 * math.pi * b_idx / n_branches) + rng.uniform(-0.14, 0.14)
            lop_factor = 1.0 + lopsidedness * 0.14 * math.cos(az - lopsided_ang)

            # Account for tip card reach so outer foliage stays within cone envelope (no oversize bulge)
            tip_card_len = max(0.26, min(0.55, target_r * 0.24 + 0.16))
            raw_reach = target_r * rng.uniform(0.92, 1.04) * lop_factor
            b_len = max(0.22, raw_reach - tip_card_len * 0.65)

            # Branch vertical angle:
            # Upper 3 m: ~30 deg upward
            # Middle: horizontal with upturned tips
            # Lower: drooping -18 to -22 deg with upturned tips
            if dist_from_leader < 3.2:
                t_up = 1.0 - (dist_from_leader / 3.2)
                base_pitch = math.radians(16.0 + 16.0 * t_up + rng.uniform(-3.0, 3.0))
                tip_lift = math.radians(8.0)
            elif z_frac > 0.30:
                t_mid = (z_frac - 0.30) / max(0.01, (z_upper_start / height) - 0.30)
                base_pitch = math.radians(-14.0 + 28.0 * t_mid + rng.uniform(-3.0, 3.0))
                tip_lift = math.radians(15.0)
            else:
                t_bot = z_frac / 0.30
                base_pitch = math.radians(-21.0 + 7.0 * t_bot + rng.uniform(-2.5, 2.5))
                tip_lift = math.radians(18.0)

            horiz_dir = Vector((math.cos(az), math.sin(az), 0.0))
            b_origin = trunk_center_at(z + rng.uniform(-0.04, 0.04))

            b_rad0 = max(0.008, min(0.036, b_len * 0.016))
            if b_len > 0.85:
                dir1 = (horiz_dir * math.cos(base_pitch) + Vector((0.0, 0.0, math.sin(base_pitch)))).normalized()
                p1 = b_origin + dir1 * (b_len * 0.56)
                p1.z = max(0.18, p1.z)
                pitch2 = base_pitch + tip_lift
                dir2 = (horiz_dir * math.cos(pitch2) + Vector((0.0, 0.0, math.sin(pitch2)))).normalized()
                p2 = p1 + dir2 * (b_len * 0.44)
                p2.z = max(0.16, p2.z)
                b_pts = [b_origin, p1, p2]
                b_rads = [b_rad0, b_rad0 * 0.52, 0.005]
            else:
                dir1 = (horiz_dir * math.cos(base_pitch) + Vector((0.0, 0.0, math.sin(base_pitch)))).normalized()
                p2 = b_origin + dir1 * b_len
                p2.z = max(0.16, p2.z)
                b_pts = [b_origin, p2]
                b_rads = [b_rad0, 0.004]

            add_tapered_tube(bm, uv_layer, b_pts, b_rads, sides=6, mat_index=0, uv_v_scale=1.2)

            def branch_sample(u):
                if len(b_pts) == 3:
                    if u < 0.56:
                        lu = u / 0.56
                        pos = b_pts[0].lerp(b_pts[1], lu)
                        tang = (b_pts[1] - b_pts[0]).normalized()
                    else:
                        lu = (u - 0.56) / 0.44
                        pos = b_pts[1].lerp(b_pts[2], lu)
                        tang = (b_pts[2] - b_pts[1]).normalized()
                else:
                    pos = b_pts[0].lerp(b_pts[1], u)
                    tang = (b_pts[1] - b_pts[0]).normalized()
                return pos, tang

            # Populate foliage cards anchored directly on the branch axis (offset <= 0.03 m)
            # Keep roll within +/-28 deg so normals stay within ~45 deg of +Z (no edge-on slivers)
            if b_len < 0.55:
                n_steps = 2
            else:
                n_steps = max(2, min(6, int(b_len * 2.4)))

            for k in range(n_steps):
                u = 0.16 + 0.74 * (k / max(1, n_steps - 1)) if n_steps > 1 else 0.5
                pos, tang = branch_sample(u)
                side_vec = tang.cross(Vector((0.0, 0.0, 1.0)))
                if side_vec.length < 1e-5:
                    side_vec = Vector((1.0, 0.0, 0.0))
                else:
                    side_vec.normalize()

                size_taper = 1.0 - 0.35 * u
                base_card_len = max(0.30, min(0.82, b_len * 0.34 * size_taper + 0.22))

                # Left and right lateral shelf cards forming dense tiered lobes
                for side_sign in (-1.0, 1.0):
                    sprig = rng.choice(large_sprigs if (u < 0.65 and b_len > 0.6) else med_sprigs)
                    c_len = base_card_len * rng.uniform(0.88, 1.12)
                    c_wid = c_len * sprig["aspect"] * rng.uniform(0.92, 1.06)
                    splay = side_sign * math.radians(rng.uniform(28.0, 48.0))
                    c_fwd = (tang * math.cos(splay) + side_vec * math.sin(splay)).normalized()
                    c_pitch = math.radians(rng.uniform(-10.0, 16.0))
                    c_roll = side_sign * math.radians(rng.uniform(8.0, 26.0))
                    add_foliage_card(
                        bm, uv_layer,
                        pos + side_vec * (side_sign * 0.02),
                        c_fwd, Vector((0.0, 0.0, 1.0)),
                        c_wid, c_len, sprig["uv"],
                        roll=c_roll, pitch=c_pitch,
                        flip_u=(side_sign < 0), mat_index=1
                    )

                # Inner/mid crest card for vertical thickness and zero trunk visibility
                if k % 2 == 0:
                    sprig = rng.choice(med_sprigs)
                    c_len = base_card_len * rng.uniform(0.75, 0.95)
                    c_wid = c_len * sprig["aspect"] * 0.95
                    c_pitch = math.radians(rng.uniform(12.0, 26.0))
                    c_roll = math.radians(rng.uniform(-20.0, 20.0))
                    add_foliage_card(
                        bm, uv_layer,
                        pos + Vector((0.0, 0.0, 0.02)),
                        tang, Vector((0.0, 0.0, 1.0)),
                        c_wid, c_len, sprig["uv"],
                        roll=c_roll, pitch=c_pitch,
                        flip_u=(rng.random() < 0.5), mat_index=1
                    )

            # Tip lobe card extending ~0.25-0.30 m past branch tip for gently scalloped outer edge
            tip_pos, tip_tang = branch_sample(0.95)
            tip_sprig = rng.choice(med_sprigs if b_len > 0.55 else shoot_sprigs)
            tip_wid = tip_card_len * tip_sprig["aspect"]
            add_foliage_card(
                bm, uv_layer,
                tip_pos - tip_tang * 0.04,
                tip_tang, Vector((0.0, 0.0, 1.0)),
                tip_wid, tip_card_len, tip_sprig["uv"],
                roll=math.radians(rng.uniform(-16.0, 16.0)),
                pitch=math.radians(rng.uniform(6.0, 16.0)),
                flip_u=(rng.random() < 0.5), mat_index=1
            )

    # 3. Single dense foliage-covered leader shoot (0.65-0.85 m long, no bare stem visible)
    n_leader_cards = 18
    for i in range(n_leader_cards):
        t = i / max(1, n_leader_cards - 1)
        lz = z_leader_base - 0.10 + t * (leader_len * 0.92)
        laz = i * 2.39996 + rng.uniform(-0.15, 0.15)
        # Angle upward closely around the leader stem
        splay_r = 0.32 * (1.0 - 0.65 * t)
        l_dir = Vector((math.cos(laz) * splay_r, math.sin(laz) * splay_r, 1.0)).normalized()
        sprig = rng.choice(shoot_sprigs)
        c_len = (0.44 - 0.22 * t) * rng.uniform(0.92, 1.08)
        c_wid = c_len * max(0.42, sprig["aspect"])
        add_foliage_card(
            bm, uv_layer,
            trunk_center_at(lz),
            l_dir, Vector((math.cos(laz), math.sin(laz), 0.0)),
            c_wid, c_len, sprig["uv"],
            roll=math.radians(rng.uniform(-18.0, 18.0)),
            pitch=0.0,
            flip_u=(rng.random() < 0.5), mat_index=1
        )

    # Top crossed tip shoots reaching exactly to target height
    top_len = 0.26
    top_pt = trunk_center_at(height - top_len)
    for k in range(3):
        sprig = rng.choice(shoot_sprigs)
        ang = k * (math.pi / 3.0) + rng.uniform(-0.1, 0.1)
        add_foliage_card(
            bm, uv_layer,
            top_pt,
            Vector((0.0, 0.0, 1.0)),
            Vector((math.cos(ang), math.sin(ang), 0.0)),
            0.13, top_len, sprig["uv"],
            roll=0.0, pitch=0.0,
            flip_u=(k % 2 == 1), mat_index=1
        )

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    mesh.materials.append(mat_wood)
    mesh.materials.append(mat_fol)
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = (0.0, 0.0, 0.0)

    verts_co = [v.co for v in mesh.vertices]
    min_z = min(v.z for v in verts_co)
    max_z = max(v.z for v in verts_co)
    min_x = min(v.x for v in verts_co)
    max_x = max(v.x for v in verts_co)
    min_y = min(v.y for v in verts_co)
    max_y = max(v.y for v in verts_co)
    actual_h = max_z - min_z
    crown_w = max(max_x - min_x, max_y - min_y)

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

    # 3 variants matching director proportions:
    # v0: 14.0 m, ratio ~0.41 (width ~5.8 m)
    # v1: 16.0 m, ratio ~0.32 (width ~5.1 m)
    # v2: 12.8 m, ratio <=0.44 (width ~5.4 m)
    variants = [
        ("young_fir_0", 101, 14.0, 0.41, 0.06),
        ("young_fir_1", 202, 16.0, 0.32, 0.05),
        ("young_fir_2", 303, 12.8, 0.42, 0.12),
    ]

    for name, seed, height, width_ratio, lopsidedness in variants:
        build_young_fir(name, seed, height, width_ratio, lopsidedness, sprigs, mat_wood, mat_fol)

    bpy.ops.file.pack_all()

    bpy.ops.export_scene.gltf(
        filepath=args.out,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
    )


if __name__ == "__main__":
    main()
