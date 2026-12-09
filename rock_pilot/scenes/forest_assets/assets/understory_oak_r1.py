import argparse
import math
import os
import random
import sys

import bpy
import bmesh
from mathutils import Matrix, Vector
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

    # Darken/clean fringe pixels that are partially blended with white
    fringe = (~is_bg) & (min_c > 175.0) & (sat < 45.0)
    alpha[fringe] = 0.0

    # Dilate opaque RGB outward into transparent pixels to avoid white mipmap fringe
    rgb = arr[:, :, :3].copy()
    mask = alpha > 128.0
    for _ in range(6):
        if np.all(mask):
            break
        acc = np.zeros_like(rgb)
        cnt = np.zeros(mask.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            shifted_mask = np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
            shifted_rgb = np.roll(np.roll(rgb, dy, axis=0), dx, axis=1)
            # Zero out wrap-around edges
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
    if "Specular IOR Level" in bsdf_f.inputs:
        bsdf_f.inputs["Specular IOR Level"].default_value = 0.2

    tex_f = nt_f.nodes.new("ShaderNodeTexImage")
    img_f = bpy.data.images.load(foliage_rgba_path, check_existing=True)
    tex_f.image = img_f

    # Clip alpha via Greater Than 0.5 so glTF exports alphaMode MASK reliably
    alpha_clip = nt_f.nodes.new("ShaderNodeMath")
    alpha_clip.operation = "GREATER_THAN"
    alpha_clip.inputs[1].default_value = 0.5

    nt_f.links.new(tex_f.outputs["Color"], bsdf_f.inputs["Base Color"])
    nt_f.links.new(tex_f.outputs["Alpha"], alpha_clip.inputs[0])
    nt_f.links.new(alpha_clip.outputs["Value"], bsdf_f.inputs["Alpha"])
    nt_f.links.new(bsdf_f.outputs["BSDF"], out_f.inputs["Surface"])

    return mat_wood, mat_fol


def add_tapered_tube(bm, uv_layer, points, radii, sides=7, mat_idx=0, v_scale=1.0, cap_tip=False):
    """Build a tapered, smooth-shaded tube along a 3D polyline with cylindrical UVs."""
    if len(points) < 2:
        return

    rings = []
    cum_len = 0.0
    prev_n = None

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
            # Parallel transport to minimize twist
            normal = (prev_n - tangent * prev_n.dot(tangent))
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
            for loop, uv in zip(f.loops, ((u0, v_top * v_scale), (u1, v_top * v_scale), (0.5 * (u0 + u1), v_top * v_scale + 0.05))):
                loop[uv_layer].uv = uv


def add_foliage_card(bm, uv_layer, center, normal, up_hint, width, height, uv_rect, mat_idx=1):
    """Add a single double-sided quad foliage card mapped to a sub-rectangle of the atlas."""
    n = normal.normalized()
    right = up_hint.cross(n)
    if right.length < 1e-5:
        right = Vector((1.0, 0.0, 0.0)).cross(n)
    if right.length < 1e-5:
        right = Vector((0.0, 1.0, 0.0)).cross(n)
    right.normalize()
    up = n.cross(right).normalized()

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


def sample_curve(p0, p1, p2, steps):
    pts = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        p = (mt * mt) * p0 + (2.0 * mt * t) * p1 + (t * t) * p2
        pts.append(p)
    return pts


def build_variant(name, seed, mat_wood, mat_fol, autumn=False):
    rng = random.Random(seed)

    # UV sub-rectangles for the 2x4 foliage sheet (v=1 is top row, v=0 is bottom row)
    pad = 0.012
    green_rects = [
        (0.00 + pad, 0.50 + pad, 0.25 - pad, 1.00 - pad),
        (0.25 + pad, 0.50 + pad, 0.50 - pad, 1.00 - pad),
        (0.50 + pad, 0.50 + pad, 0.75 - pad, 1.00 - pad),
        (0.75 + pad, 0.50 + pad, 1.00 - pad, 1.00 - pad),
        (0.00 + pad, 0.00 + pad, 0.25 - pad, 0.50 - pad),
        (0.25 + pad, 0.00 + pad, 0.50 - pad, 0.50 - pad),
    ]
    autumn_rects = [
        (0.50 + pad, 0.00 + pad, 0.75 - pad, 0.50 - pad),
        (0.75 + pad, 0.00 + pad, 1.00 - pad, 0.50 - pad),
    ]
    uv_rects = autumn_rects if autumn else green_rects

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Tree overall dimensions (~9 m tall, crown width 0.85-1.05 x height)
    target_h = rng.uniform(8.6, 9.4)
    trunk_r_base = rng.uniform(0.16, 0.21)
    trunk_r_fork = trunk_r_base * rng.uniform(0.66, 0.76)
    fork_h = rng.uniform(1.8, 2.7)

    # Trunk lean 6-14 degrees
    lean_ang = math.radians(rng.uniform(6.0, 14.0))
    lean_az = rng.uniform(0.0, 2.0 * math.pi)
    lean_dir = Vector((math.cos(lean_az), math.sin(lean_az), 0.0))

    p_base = Vector((0.0, 0.0, 0.0))
    p_fork = lean_dir * (fork_h * math.tan(lean_ang)) + Vector((0.0, 0.0, fork_h))
    p_mid = (p_base + p_fork) * 0.5 + lean_dir * rng.uniform(-0.12, 0.18)

    trunk_pts = sample_curve(p_base, p_mid, p_fork, 6)
    trunk_rads = []
    for i in range(len(trunk_pts)):
        t = i / (len(trunk_pts) - 1)
        flare = 1.28 if i == 0 else (1.06 if i == 1 else 1.0)
        r = (trunk_r_base * (1.0 - t) + trunk_r_fork * t) * flare
        trunk_rads.append(r)

    add_tapered_tube(bm, uv_layer, trunk_pts, trunk_rads, sides=8, mat_idx=0, v_scale=0.65)

    # 3-4 main limbs rising 40-60 deg then spreading outward
    n_limbs = rng.choice([3, 4])
    base_az = rng.uniform(0.0, 2.0 * math.pi)
    lobes = []  # list of (center: Vector, rx, ry, rz)

    for li in range(n_limbs):
        az = base_az + (2.0 * math.pi * li) / n_limbs + rng.uniform(-0.35, 0.35)
        horiz = Vector((math.cos(az), math.sin(az), 0.0))
        limb_len = rng.uniform(3.2, 4.3)
        elev = math.radians(rng.uniform(42.0, 58.0))

        # Slight upward curve then outward spread
        p0 = p_fork - Vector((0.0, 0.0, 0.08))
        p2 = p0 + horiz * (limb_len * math.cos(elev)) + Vector((0.0, 0.0, limb_len * math.sin(elev)))
        p1 = (p0 + p2) * 0.5 + Vector((0.0, 0.0, rng.uniform(0.35, 0.75))) + horiz * rng.uniform(-0.2, 0.25)

        limb_pts = sample_curve(p0, p1, p2, 5)
        r0 = trunk_r_fork * rng.uniform(0.55, 0.68)
        r1 = r0 * rng.uniform(0.35, 0.45)
        limb_rads = [r0 * (1.0 - i / 5.0) + r1 * (i / 5.0) for i in range(6)]
        add_tapered_tube(bm, uv_layer, limb_pts, limb_rads, sides=7, mat_idx=0, v_scale=0.7)

        # Primary lobe near limb end
        lobe_r_xy = rng.uniform(1.15, 1.55)
        lobe_r_z = lobe_r_xy * rng.uniform(0.78, 0.95)
        lobes.append((p2 + horiz * 0.45 + Vector((0.0, 0.0, 0.35)), lobe_r_xy, lobe_r_xy * rng.uniform(0.9, 1.1), lobe_r_z))

        # 2-3 secondary branches off each main limb
        n_sub = rng.choice([2, 3])
        for si in range(n_sub):
            t_attach = rng.uniform(0.45, 0.92)
            idx_f = t_attach * (len(limb_pts) - 1)
            idx0 = min(int(idx_f), len(limb_pts) - 2)
            frac = idx_f - idx0
            s_p0 = limb_pts[idx0].lerp(limb_pts[idx0 + 1], frac)
            s_r0 = (limb_rads[idx0] * (1.0 - frac) + limb_rads[idx0 + 1] * frac) * rng.uniform(0.58, 0.75)

            sub_az = az + rng.uniform(-0.95, 0.95)
            sub_h = Vector((math.cos(sub_az), math.sin(sub_az), 0.0))
            sub_len = rng.uniform(1.6, 2.7)
            sub_elev = math.radians(rng.uniform(18.0, 52.0))

            s_p2 = s_p0 + sub_h * (sub_len * math.cos(sub_elev)) + Vector((0.0, 0.0, sub_len * math.sin(sub_elev)))
            # Keep crown top slightly flattened around target_h - 1.1 m
            max_branch_z = target_h - 1.35
            if s_p2.z > max_branch_z:
                s_p2.z = max_branch_z - rng.uniform(0.0, 0.35)

            # Outer twigs droop slightly at the tip
            s_p1 = (s_p0 + s_p2) * 0.5 + Vector((0.0, 0.0, rng.uniform(0.25, 0.55)))
            sub_pts = sample_curve(s_p0, s_p1, s_p2, 4)
            s_r1 = max(0.018, s_r0 * 0.32)
            sub_rads = [s_r0 * (1.0 - i / 4.0) + s_r1 * (i / 4.0) for i in range(5)]
            add_tapered_tube(bm, uv_layer, sub_pts, sub_rads, sides=6, mat_idx=0, v_scale=0.8, cap_tip=True)

            # Lobe at secondary branch tip
            sr_xy = rng.uniform(0.95, 1.45)
            sr_z = sr_xy * rng.uniform(0.75, 0.92)
            lobe_c = s_p2 + sub_h * 0.3 + Vector((0.0, 0.0, 0.15))
            lobes.append((lobe_c, sr_xy, sr_xy * rng.uniform(0.88, 1.12), sr_z))

    # Add 2 upper-central crown lobes to ensure a full, slightly flattened irregular dome from above
    for ci in range(2):
        c_az = rng.uniform(0.0, 2.0 * math.pi)
        c_rad = rng.uniform(0.4, 1.35)
        c_z = target_h - rng.uniform(1.15, 1.75)
        c_pt = Vector((p_fork.x + math.cos(c_az) * c_rad, p_fork.y + math.sin(c_az) * c_rad, c_z))
        cr_xy = rng.uniform(1.3, 1.65)
        cr_z = cr_xy * rng.uniform(0.72, 0.85)
        lobes.append((c_pt, cr_xy, cr_xy * rng.uniform(0.9, 1.1), cr_z))

    # Populate foliage cards across all lobes (budget ~2,400-2,700 cards -> ~4,800-5,400 tris)
    total_cards_target = 2550
    lobe_weights = [rx * ry * rz for (_, rx, ry, rz) in lobes]
    weight_sum = sum(lobe_weights)

    for (center, rx, ry, rz), w in zip(lobes, lobe_weights):
        n_cards = max(85, int(total_cards_target * (w / weight_sum)))
        for ci in range(n_cards):
            # 72% in outer fluffy shell, 28% in interior for depth
            if ci < int(n_cards * 0.72):
                rad_s = rng.uniform(0.68, 1.05)
            else:
                rad_s = rng.uniform(0.15, 0.68)

            # Uniform random direction on unit sphere
            u = rng.uniform(-1.0, 1.0)
            theta = rng.uniform(0.0, 2.0 * math.pi)
            s_xy = math.sqrt(max(0.0, 1.0 - u * u))
            dir_v = Vector((s_xy * math.cos(theta), s_xy * math.sin(theta), u))

            # Slight lumpiness modulation
            lump = 1.0 + 0.14 * math.sin(3.0 * theta + 2.0 * u)
            pos = center + Vector((dir_v.x * rx * rad_s * lump, dir_v.y * ry * rad_s * lump, dir_v.z * rz * rad_s * lump))

            # Card normal: blend outward radial direction with random 3D tilt so it reads full from every angle
            rand_n = Vector((rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-0.8, 1.0)))
            if rand_n.length < 1e-4:
                rand_n = Vector((0.0, 0.0, 1.0))
            rand_n.normalize()
            card_n = (dir_v * 0.55 + rand_n * 0.45).normalized()

            # Varied roll/up vector
            roll = rng.uniform(0.0, 2.0 * math.pi)
            up_hint = Vector((math.cos(roll), math.sin(roll), rng.uniform(-0.5, 0.8))).normalized()

            size = rng.uniform(0.46, 0.74)
            aspect = rng.uniform(0.88, 1.14)
            uv_rect = rng.choice(uv_rects)
            add_foliage_card(bm, uv_layer, pos, card_n, up_hint, size * aspect, size, uv_rect, mat_idx=1)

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

    build_variant("understory_oak_0", seed=1041, mat_wood=mat_wood, mat_fol=mat_fol, autumn=False)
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
