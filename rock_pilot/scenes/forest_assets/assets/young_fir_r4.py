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
    is_fg = (min_c < 208.0) & (mean_c < 218.0)

    # Remove isolated 1-3px specks using a 3x3 neighbor count (three passes)
    for _ in range(3):
        pad = np.pad(is_fg.astype(np.uint8), 1, mode="constant", constant_values=0)
        nbrs = (
            pad[0:h, 0:w] + pad[0:h, 1:w + 1] + pad[0:h, 2:w + 2] +
            pad[1:h + 1, 0:w] + pad[1:h + 1, 2:w + 2] +
            pad[2:h + 2, 0:w] + pad[2:h + 2, 1:w + 1] + pad[2:h + 2, 2:w + 2]
        )
        is_fg = is_fg & (nbrs >= 3)

    # Find 1-pixel boundary of foreground to clean white fringe
    pad_fg = np.pad(is_fg, 1, mode="constant", constant_values=False)
    eroded1 = (
        pad_fg[0:h, 1:w + 1] & pad_fg[2:h + 2, 1:w + 1] &
        pad_fg[1:h + 1, 0:w] & pad_fg[1:h + 1, 2:w + 2]
    )
    edge1 = is_fg & (~eroded1)

    # Colour correction: dark fir green with base #1f3a2c (31,58,44) and lit tips #2f4f3d (47,79,61)
    # Slightly lifted in texture so vertex-colour shading hits exact target values in side and top views
    out_rgb = arr.copy()
    if np.any(is_fg):
        fg_px = out_rgb[is_fg]
        r = fg_px[:, 0]
        g = fg_px[:, 1]
        b = fg_px[:, 2]

        lum = 0.299 * r + 0.587 * g + 0.114 * b
        t_lum = np.clip((lum - 18.0) / 130.0, 0.0, 1.0)

        # Target palette: shadow (22,42,32), mid #234232 (35,66,50), lit tip #325441 (50,84,65)
        target_r = 22.0 + (50.0 - 22.0) * t_lum
        target_g = 42.0 + (84.0 - 42.0) * t_lum
        target_b = 32.0 + (65.0 - 32.0) * t_lum

        r_adj = r * 0.76
        g_adj = g * 0.82
        b_adj = b * 0.66

        mix = 0.70
        new_r = r_adj * (1.0 - mix) + target_r * mix
        new_g = g_adj * (1.0 - mix) + target_g * mix
        new_b = b_adj * (1.0 - mix) + target_b * mix

        new_r = np.clip(new_r, 16.0, 52.0)
        new_g = np.clip(new_g, 30.0, 86.0)
        new_b = np.clip(new_b, 22.0, 67.0)

        out_rgb[is_fg] = np.stack([new_r, new_g, new_b], axis=1)

    # Darken any bright fringe pixels on the boundary
    fg_dark = np.array([26.0, 48.0, 36.0], dtype=np.float32)
    bright_edge = edge1 & (mean_c > 90.0)
    if np.any(bright_edge):
        out_rgb[bright_edge] = out_rgb[bright_edge] * 0.22 + fg_dark * 0.78

    # Fill transparent background RGB with dark foliage colour so mipmaps never bleed white
    out_rgb[~is_fg] = fg_dark

    alpha = np.where(is_fg, 255, 0).astype(np.uint8)
    rgba = np.dstack([np.clip(out_rgb, 0, 255).astype(np.uint8), alpha])

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(dst_path)

    sprigs = detect_sprig_uvs(is_fg)
    return sprigs


def detect_sprig_uvs(mask):
    """Find the 6 main connected sprig components and return tight UV rectangles (u0, v0, u1, v1)."""
    h, w = mask.shape
    step = max(1, min(h, w) // 320)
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
                if count >= 40:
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
    shoots = [b for b in boxes if 0.01 <= b["area"] < 0.04]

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

    # Foliage material: RGBA alpha clip, double-sided, low specular (0.2), roughness 0.8, vertex color tint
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
    if "Subsurface Weight" in bsdf_f.inputs:
        bsdf_f.inputs["Subsurface Weight"].default_value = 0.0
    if "Transmission Weight" in bsdf_f.inputs:
        bsdf_f.inputs["Transmission Weight"].default_value = 0.0

    tex_f = nt_f.nodes.new("ShaderNodeTexImage")
    tex_f.image = bpy.data.images.load(foliage_rgba_path)

    vcol = nt_f.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "Col"

    mix_mul = nt_f.nodes.new("ShaderNodeMix")
    mix_mul.data_type = "RGBA"
    mix_mul.blend_type = "MULTIPLY"
    mix_mul.inputs["Factor"].default_value = 1.0

    nt_f.links.new(tex_f.outputs["Color"], mix_mul.inputs["A"])
    nt_f.links.new(vcol.outputs["Color"], mix_mul.inputs["B"])
    nt_f.links.new(mix_mul.outputs["Result"], bsdf_f.inputs["Base Color"])
    nt_f.links.new(tex_f.outputs["Alpha"], bsdf_f.inputs["Alpha"])
    nt_f.links.new(bsdf_f.outputs["BSDF"], out_f.inputs["Surface"])

    return mat_wood, mat_fol


def add_tapered_tube(bm, uv_layer, col_layer, points, radii, sides=6, mat_index=0, uv_v_scale=1.0):
    """Add a tapered, smooth-shaded tube along 3D points with UVs and white vertex color."""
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

    white = (1.0, 1.0, 1.0, 1.0)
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
                for lp in loops:
                    lp[col_layer] = white
            except ValueError:
                pass


def add_foliage_card(bm, uv_layer, col_layer, base_pos, forward, up_hint, width, length, uv_rect,
                     roll=0.0, pitch=0.0, flip_u=False, mat_index=1, min_z_clamp=0.04,
                     vcol=(1.0, 1.0, 1.0, 1.0), cone_env_fn=None, enforce_normal=True):
    """Add a single flat foliage quad rooted at base_pos, strictly enforcing aspect, normal, and cone envelope."""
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

    if min_z_clamp is not None:
        lowest = min(p.z for p in pts)
        if lowest < min_z_clamp:
            lift = min_z_clamp - lowest
            pts = [Vector((p.x, p.y, p.z + lift)) for p in pts]

    # Enforce normal clamp: within 60 deg of up or outward horizontal, never within 25 deg of horizontal tangent
    if enforce_normal:
        center = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25
        out_h = Vector((center.x, center.y, 0.0))
        if out_h.length > 1e-4:
            out_h.normalize()
            tan_h = Vector((-out_h.y, out_h.x, 0.0))
            n = up.normalized()
            dot_up = abs(n.z)
            dot_out = abs(n.dot(out_h))
            dot_tan = abs(n.dot(tan_h))
            if dot_tan > math.cos(math.radians(25.0)):
                return False
            if dot_up < 0.5 and dot_out < 0.5:
                return False

    # Reject any card protruding more than 0.30 m outside the cone envelope (never distort vertices)
    if cone_env_fn is not None:
        for p in pts:
            max_r = cone_env_fn(p.z) + 0.25
            if math.hypot(p.x, p.y) > max_r:
                return False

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
    for lp in f.loops:
        lp[col_layer] = vcol
    return True


def straight_cone_radius(z, height, max_radius):
    """Straight-sided cone profile scaled to max_radius at the base."""
    z_frac = max(0.0, min(1.0, z / max(0.01, height)))
    return max(0.18, max_radius * (1.0 - z_frac * 0.94))


def vary_vcol(base_rgba, rng, spread=0.05):
    """Apply +/-5% per-card value variation."""
    f = rng.uniform(1.0 - spread, 1.0 + spread)
    return (
        min(1.0, base_rgba[0] * f),
        min(1.0, base_rgba[1] * f),
        min(1.0, base_rgba[2] * f),
        1.0,
    )


def build_young_fir(name, seed, height, max_radius, branch_cap, lopsidedness, sprigs, mat_wood, mat_fol):
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    col_layer = bm.loops.layers.color.new("Col")

    base_radius = height * rng.uniform(0.010, 0.012)
    leader_len = rng.uniform(0.60, 0.78)

    # 1. Trunk (6-sided tapered tube, 10 segments, stopping slightly below top)
    trunk_segs = 10
    trunk_pts = []
    trunk_rads = []
    lean_x = rng.uniform(-0.05, 0.05) * (1.0 + lopsidedness)
    lean_y = rng.uniform(-0.05, 0.05) * (1.0 + lopsidedness)
    trunk_top_z = height - 0.15
    for i in range(trunk_segs + 1):
        t = i / trunk_segs
        z = t * trunk_top_z
        sway = math.sin(t * math.pi) * 0.025
        x = lean_x * t + sway * math.cos(seed)
        y = lean_y * t + sway * math.sin(seed)
        trunk_pts.append(Vector((x, y, z)))
        rad = base_radius * ((1.0 - t) ** 1.25) + 0.008
        trunk_rads.append(rad)

    add_tapered_tube(bm, uv_layer, col_layer, trunk_pts, trunk_rads, sides=6, mat_index=0, uv_v_scale=0.6)

    def trunk_center_at(z):
        t = max(0.0, min(1.0, z / trunk_top_z))
        idx_f = t * trunk_segs
        idx0 = min(trunk_segs - 1, int(idx_f))
        frac = idx_f - idx0
        return trunk_pts[idx0].lerp(trunk_pts[idx0 + 1], frac)

    def cone_env_fn(z):
        return straight_cone_radius(z, height, max_radius)

    # Vertex colour palettes:
    # - upper shelf surfaces: lit tips ~#2f4f3d
    # - lower/outer side cards: base ~#1f3a2c
    # - interior/trunk fill: ~#12241b
    vcol_upper = (0.94, 0.96, 0.94, 1.0)
    vcol_outer = (0.86, 0.89, 0.87, 1.0)
    vcol_interior = (0.50, 0.54, 0.52, 1.0)

    # 2. Branch whorls from z ~ 0.50 m up to height - leader_len
    z_start = rng.uniform(0.48, 0.60)
    z_leader_base = height - leader_len

    z_levels = []
    z_cur = z_start
    while z_cur <= z_leader_base + 0.02:
        z_levels.append(min(z_cur, z_leader_base))
        if z_cur >= z_leader_base:
            break
        if z_leader_base - z_cur < 3.0:
            z_cur += rng.uniform(0.38, 0.44)
        else:
            z_cur += rng.uniform(0.46, 0.54)

    large_sprigs = sprigs["large"]
    med_sprigs = sprigs["medium"]
    shoot_sprigs = sprigs["shoot"]

    lopsided_ang = rng.uniform(0.0, 2.0 * math.pi)
    base_az = rng.uniform(0.0, 2.0 * math.pi)

    for w_idx, z in enumerate(z_levels):
        z_frac = z / height
        dist_below_tip = max(0.0, height - z)
        target_r = straight_cone_radius(z, height, max_radius)

        if dist_below_tip < 2.2:
            n_branches = 5
        elif z_frac > 0.55:
            n_branches = rng.choice([5, 6])
        else:
            n_branches = rng.choice([6, 7])

        whorl_az = base_az + w_idx * 2.39996 + rng.uniform(-0.10, 0.10)

        # Inter-whorl trunk-hiding collar cards (upper & middle crown) so no trunk shows between whorls
        if w_idx < len(z_levels) - 1:
            z_mid_whorl = 0.5 * (z + z_levels[w_idx + 1])
            n_collar = 5 if z_frac > 0.35 else 4
            for c_idx in range(n_collar):
                caz = whorl_az + (2.0 * math.pi * (c_idx + 0.5) / n_collar) + rng.uniform(-0.15, 0.15)
                c_dir = Vector((math.cos(caz), math.sin(caz), 0.0))
                c_base = trunk_center_at(z_mid_whorl + rng.uniform(-0.05, 0.05)) + c_dir * 0.06
                sprig = rng.choice(med_sprigs if z_frac > 0.65 else large_sprigs)
                c_len = max(0.40, min(0.65, target_r * 0.48))
                c_wid = c_len * sprig["aspect"] * rng.uniform(0.94, 1.06)
                add_foliage_card(
                    bm, uv_layer, col_layer,
                    c_base, c_dir, Vector((0.0, 0.0, 1.0)),
                    c_wid, c_len, sprig["uv"],
                    roll=math.radians(rng.uniform(-12.0, 12.0)),
                    pitch=math.radians(rng.uniform(14.0, 26.0)),
                    flip_u=(c_idx % 2 == 0), mat_index=1,
                    vcol=vary_vcol(vcol_interior, rng),
                    cone_env_fn=cone_env_fn
                )

        for b_idx in range(n_branches):
            az = whorl_az + (2.0 * math.pi * b_idx / n_branches) + rng.uniform(-0.10, 0.10)
            lop_factor = 1.0 + lopsidedness * 0.08 * math.cos(az - lopsided_ang)

            # Cap branch length so crown width matches target
            b_len = min(branch_cap, max(0.28, (target_r - 0.12) * rng.uniform(0.94, 1.02) * lop_factor))

            # Branch vertical angles
            if dist_below_tip < 3.2:
                t_up = 1.0 - (dist_below_tip / 3.2)
                base_pitch = math.radians(16.0 + 16.0 * t_up + rng.uniform(-2.0, 2.0))
                tip_lift = math.radians(8.0)
            elif z_frac > 0.30:
                t_mid = (z_frac - 0.30) / max(0.01, (1.0 - 3.2 / height) - 0.30)
                base_pitch = math.radians(-14.0 + 28.0 * t_mid + rng.uniform(-2.0, 2.0))
                tip_lift = math.radians(14.0)
            else:
                t_bot = z_frac / 0.30
                base_pitch = math.radians(-20.0 + 6.0 * t_bot + rng.uniform(-2.0, 2.0))
                tip_lift = math.radians(16.0)

            horiz_dir = Vector((math.cos(az), math.sin(az), 0.0))
            b_origin = trunk_center_at(z + rng.uniform(-0.03, 0.03))

            dir1 = (horiz_dir * math.cos(base_pitch) + Vector((0.0, 0.0, math.sin(base_pitch)))).normalized()
            p1 = b_origin + dir1 * (b_len * 0.55)
            p1.z = max(0.18, p1.z)
            pitch2 = base_pitch + tip_lift
            dir2 = (horiz_dir * math.cos(pitch2) + Vector((0.0, 0.0, math.sin(pitch2)))).normalized()
            p2 = p1 + dir2 * (b_len * 0.45)
            p2.z = max(0.18, p2.z)

            def branch_sample(u):
                if u < 0.55:
                    lu = u / 0.55
                    pos = b_origin.lerp(p1, lu)
                    tang = (p1 - b_origin).normalized()
                else:
                    lu = (u - 0.55) / 0.45
                    pos = p1.lerp(p2, lu)
                    tang = (p2 - p1).normalized()
                return pos, tang

            # Wood tube ends well inside the foliage (at 70% of b_len)
            wood_end_u = 0.70
            wood_mid, _ = branch_sample(wood_end_u * 0.55)
            wood_tip, _ = branch_sample(wood_end_u)
            b_rad0 = max(0.008, min(0.030, b_len * 0.014))
            if b_len > 0.95:
                add_tapered_tube(
                    bm, uv_layer, col_layer,
                    [b_origin, wood_mid, wood_tip],
                    [b_rad0, b_rad0 * 0.5, 0.004],
                    sides=6, mat_index=0, uv_v_scale=1.2
                )
            else:
                add_tapered_tube(
                    bm, uv_layer, col_layer,
                    [b_origin, wood_tip],
                    [b_rad0, 0.004],
                    sides=6, mat_index=0, uv_v_scale=1.2
                )

            # 2 stacked card layers per branch (~0.17 m apart vertically) so each shelf is ~0.35-0.45 m thick
            d_start = min(0.18, b_len * 0.22)
            d_end = max(d_start + 0.05, b_len - 0.16)
            n_steps = max(2, int(round((d_end - d_start) / 0.34)) + 1)

            for layer_idx, dz_layer in enumerate((-0.085, 0.085)):
                is_upper = (layer_idx == 1)
                for k in range(n_steps):
                    d_cur = d_start + (d_end - d_start) * (k / max(1, n_steps - 1))
                    if is_upper and n_steps > 2:
                        d_cur = min(d_end, d_cur + 0.08)
                    u = min(0.95, d_cur / max(0.05, b_len))
                    pos, tang = branch_sample(u)
                    side_vec = tang.cross(Vector((0.0, 0.0, 1.0)))
                    if side_vec.length < 1e-5:
                        side_vec = Vector((1.0, 0.0, 0.0))
                    else:
                        side_vec.normalize()

                    # Card size strictly in 0.40 - 0.70 m range, aspect within 1.1x of sprig
                    size_taper = 1.0 - 0.28 * u
                    c_len = max(0.40, min(0.70, (0.44 + 0.12 * b_len) * size_taper * rng.uniform(0.93, 1.07)))
                    sprig = rng.choice(large_sprigs if u < 0.65 else med_sprigs)
                    c_wid = c_len * sprig["aspect"] * rng.uniform(0.93, 1.07)

                    side_sign = -1.0 if ((k + layer_idx) % 2 == 0) else 1.0
                    splay = side_sign * math.radians(rng.uniform(16.0, 30.0))
                    c_fwd = (tang * math.cos(splay) + side_vec * math.sin(splay)).normalized()

                    # Tilt outer 30% upward by 10-15 deg; keep pitch non-zero so cards are never edge-on
                    outer_lift = math.radians(rng.uniform(10.0, 15.0)) if u > 0.70 else 0.0
                    if is_upper:
                        c_pitch = math.radians(rng.uniform(10.0, 22.0)) + outer_lift
                        base_vc = vcol_interior if u < 0.30 else vcol_upper
                    else:
                        c_pitch = math.radians(rng.uniform(-16.0, -6.0)) + outer_lift
                        base_vc = vcol_interior if u < 0.35 else vcol_outer

                    c_roll = side_sign * math.radians(rng.uniform(5.0, 16.0))
                    # Stay within 0.15 m of branch axis
                    card_base = pos + Vector((0.0, 0.0, dz_layer)) + side_vec * (side_sign * 0.03)
                    add_foliage_card(
                        bm, uv_layer, col_layer,
                        card_base, c_fwd, Vector((0.0, 0.0, 1.0)),
                        c_wid, c_len, sprig["uv"],
                        roll=c_roll, pitch=c_pitch,
                        flip_u=(side_sign < 0), mat_index=1,
                        vcol=vary_vcol(base_vc, rng),
                        cone_env_fn=cone_env_fn
                    )

            # Soft outer shelf lobe tip card (angled upward 12-18 deg)
            tip_pos, tip_tang = branch_sample(0.86)
            tip_sprig = rng.choice(med_sprigs)
            tip_len = max(0.40, min(0.56, b_len * 0.18 + 0.24))
            tip_wid = tip_len * tip_sprig["aspect"] * rng.uniform(0.95, 1.05)
            add_foliage_card(
                bm, uv_layer, col_layer,
                tip_pos, tip_tang, Vector((0.0, 0.0, 1.0)),
                tip_wid, tip_len, tip_sprig["uv"],
                roll=math.radians(rng.uniform(-10.0, 10.0)),
                pitch=math.radians(rng.uniform(12.0, 18.0)),
                flip_u=(rng.random() < 0.5), mat_index=1,
                vcol=vary_vcol(vcol_upper, rng),
                cone_env_fn=cone_env_fn
            )

    # 3. Single dense foliage-covered leader shoot (0.60-0.78 m tall)
    n_leader_cards = 14
    for i in range(n_leader_cards):
        t = i / max(1, n_leader_cards - 1)
        lz = z_leader_base - 0.10 + t * (leader_len * 0.88)
        laz = i * 2.39996 + rng.uniform(-0.15, 0.15)
        splay_r = 0.32 * (1.0 - 0.65 * t)
        l_dir = Vector((math.cos(laz) * splay_r, math.sin(laz) * splay_r, 1.0)).normalized()
        sprig = rng.choice(shoot_sprigs)
        c_len = (0.42 - 0.16 * t) * rng.uniform(0.94, 1.06)
        c_wid = c_len * sprig["aspect"] * rng.uniform(0.94, 1.06)
        add_foliage_card(
            bm, uv_layer, col_layer,
            trunk_center_at(lz),
            l_dir, Vector((math.cos(laz), math.sin(laz), 0.0)),
            c_wid, c_len, sprig["uv"],
            roll=math.radians(rng.uniform(-12.0, 12.0)),
            pitch=0.0,
            flip_u=(rng.random() < 0.5), mat_index=1,
            vcol=vary_vcol(vcol_upper, rng),
            enforce_normal=False
        )

    # Top crossed tip shoots reaching target height
    top_len = 0.26
    top_pt = trunk_center_at(height - top_len)
    for k in range(3):
        sprig = rng.choice(shoot_sprigs)
        ang = k * (math.pi / 3.0) + rng.uniform(-0.1, 0.1)
        c_wid = top_len * sprig["aspect"]
        add_foliage_card(
            bm, uv_layer, col_layer,
            top_pt,
            Vector((0.0, 0.0, 1.0)),
            Vector((math.cos(ang), math.sin(ang), 0.0)),
            c_wid, top_len, sprig["uv"],
            roll=0.0, pitch=0.0,
            flip_u=(k % 2 == 1), mat_index=1,
            vcol=vary_vcol(vcol_upper, rng),
            enforce_normal=False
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

    # 3 variants:
    # v0: 14.0 m, target width ~5.8 m (ratio 0.41), branch cap 2.60 m
    # v1: 16.0 m, target width ~5.1 m (ratio 0.32), branch cap 2.25 m
    # v2: 12.8 m, target width ~5.3 m (ratio 0.41), branch cap 2.35 m
    variants = [
        ("young_fir_0", 101, 14.0, 2.65, 2.60, 0.05),
        ("young_fir_1", 202, 16.0, 2.30, 2.25, 0.04),
        ("young_fir_2", 303, 12.8, 2.40, 2.35, 0.08),
    ]

    for name, seed, height, max_radius, branch_cap, lopsidedness in variants:
        build_young_fir(name, seed, height, max_radius, branch_cap, lopsidedness, sprigs, mat_wood, mat_fol)

    bpy.ops.file.pack_all()

    bpy.ops.export_scene.gltf(
        filepath=args.out,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
    )


if __name__ == "__main__":
    main()
