import argparse
import math
import os
import random
import sys

import bpy
import bmesh
from mathutils import Matrix, Vector


def hex_to_linear_rgba(hex_str):
    hex_str = hex_str.lstrip("#")
    r = int(hex_str[0:2], 16) / 255.0
    g = int(hex_str[2:4], 16) / 255.0
    b = int(hex_str[4:6], 16) / 255.0

    def srgb_to_lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (srgb_to_lin(r), srgb_to_lin(g), srgb_to_lin(b), 1.0)


def make_material(name, hex_color, roughness=0.85, metallic=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(hex_color)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    return mat


def add_box(bm, center, size, mat_idx, rot_matrix=None):
    sx, sy, sz = size
    mat = Matrix.Diagonal((sx, sy, sz, 1.0))
    if rot_matrix is not None:
        mat = rot_matrix.to_4x4() @ mat
    mat = Matrix.Translation(Vector(center)) @ mat
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = set(res["verts"])
    for f in bm.faces:
        if all(v in verts for v in f.verts):
            f.material_index = mat_idx
    return res["verts"]


def add_beveled_stone(bm, center, size, mat_idx, outward_axis, bevel=0.02):
    """
    Create an open stone block (skipping the buried inner face) with a 0.02 m
    chamfer/bevel on all four edges of the outward-facing face (5 quads = 10 tris).
    """
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    bx = min(bevel, hx * 0.35)
    by = min(bevel, hy * 0.35)
    bz = min(bevel, hz * 0.35)

    # Default coordinates of an axis-aligned box
    coords = [
        [cx - hx, cy - hy, cz - hz],  # 0: -X -Y -Z
        [cx + hx, cy - hy, cz - hz],  # 1: +X -Y -Z
        [cx + hx, cy + hy, cz - hz],  # 2: +X +Y -Z
        [cx - hx, cy + hy, cz - hz],  # 3: -X +Y -Z
        [cx - hx, cy - hy, cz + hz],  # 4: -X -Y +Z
        [cx + hx, cy - hy, cz + hz],  # 5: +X -Y +Z
        [cx + hx, cy + hy, cz + hz],  # 6: +X +Y +Z
        [cx - hx, cy + hy, cz + hz],  # 7: -X +Y +Z
    ]

    # Inset the outward face to form a 0.02 m bevel around its perimeter
    if outward_axis == "-Y":
        skip = "+Y"
        for i in (0, 1, 4, 5):
            coords[i][0] += bx if coords[i][0] < cx else -bx
            coords[i][2] += bz if coords[i][2] < cz else -bz
    elif outward_axis == "+Y":
        skip = "-Y"
        for i in (2, 3, 6, 7):
            coords[i][0] += bx if coords[i][0] < cx else -bx
            coords[i][2] += bz if coords[i][2] < cz else -bz
    elif outward_axis == "-X":
        skip = "+X"
        for i in (0, 3, 4, 7):
            coords[i][1] += by if coords[i][1] < cy else -by
            coords[i][2] += bz if coords[i][2] < cz else -bz
    elif outward_axis == "+X":
        skip = "-X"
        for i in (1, 2, 5, 6):
            coords[i][1] += by if coords[i][1] < cy else -by
            coords[i][2] += bz if coords[i][2] < cz else -bz
    else:
        skip = ""

    v = [bm.verts.new(tuple(c)) for c in coords]
    face_defs = [
        ("-Z", (v[0], v[3], v[2], v[1])),
        ("+Z", (v[4], v[5], v[6], v[7])),
        ("-Y", (v[0], v[1], v[5], v[4])),
        ("+Y", (v[2], v[3], v[7], v[6])),
        ("-X", (v[3], v[0], v[4], v[7])),
        ("+X", (v[1], v[2], v[6], v[5])),
    ]
    for tag, fverts in face_defs:
        if tag == skip:
            continue
        f = bm.faces.new(fverts)
        f.material_index = mat_idx


def add_open_box(bm, center, size, mat_idx, skip_axes):
    """Create a box skipping buried inner faces."""
    if isinstance(skip_axes, str):
        skip_axes = {skip_axes}
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    coords = [
        (cx - hx, cy - hy, cz - hz),
        (cx + hx, cy - hy, cz - hz),
        (cx + hx, cy + hy, cz - hz),
        (cx - hx, cy + hy, cz - hz),
        (cx - hx, cy - hy, cz + hz),
        (cx + hx, cy - hy, cz + hz),
        (cx + hx, cy + hy, cz + hz),
        (cx - hx, cy + hy, cz + hz),
    ]
    v = [bm.verts.new(c) for c in coords]
    face_defs = [
        ("-Z", (v[0], v[3], v[2], v[1])),
        ("+Z", (v[4], v[5], v[6], v[7])),
        ("-Y", (v[0], v[1], v[5], v[4])),
        ("+Y", (v[2], v[3], v[7], v[6])),
        ("-X", (v[3], v[0], v[4], v[7])),
        ("+X", (v[1], v[2], v[6], v[5])),
    ]
    for tag, fverts in face_defs:
        if tag in skip_axes:
            continue
        f = bm.faces.new(fverts)
        f.material_index = mat_idx


def add_prism_x(bm, x0, x1, yz_points, mat_idx):
    """Extrude a 2D polygon in the (y, z) plane from x0 to x1."""
    v0 = [bm.verts.new((x0, y, z)) for (y, z) in yz_points]
    v1 = [bm.verts.new((x1, y, z)) for (y, z) in yz_points]
    n = len(yz_points)
    faces = []
    faces.append(bm.faces.new(list(reversed(v0))))
    faces.append(bm.faces.new(v1))
    for i in range(n):
        j = (i + 1) % n
        faces.append(bm.faces.new([v0[i], v0[j], v1[j], v1[i]]))
    for f in faces:
        f.material_index = mat_idx
    return faces


def add_cylinder(bm, base_center, radius, height, segments, mat_idx):
    cx, cy, cz = base_center
    mat = Matrix.Translation((cx, cy, cz + height * 0.5))
    res = bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=height,
        matrix=mat,
    )
    verts = set(res["verts"])
    for f in bm.faces:
        if all(v in verts for v in f.verts):
            f.material_index = mat_idx
    return res["verts"]


def subtract_intervals(base_start, base_end, holes):
    """Return list of (start, end) intervals remaining after subtracting holes."""
    segs = [(base_start, base_end)]
    for hs, he in holes:
        new_segs = []
        for s, e in segs:
            if he <= s or hs >= e:
                new_segs.append((s, e))
            else:
                if hs > s:
                    new_segs.append((s, hs))
                if he < e:
                    new_segs.append((he, e))
        segs = new_segs
    return segs


def pick_stone_mat(rng, stone_mat_indices, cool_mat_idx, prev_was_cool):
    """Pick a stone material; at most ~8% cool blocks, never two cool blocks adjacent."""
    if not prev_was_cool and rng.random() < 0.08:
        return cool_mat_idx, True
    return rng.choice(stone_mat_indices), False


def choose_non_aligned_len(rng, cur, s1, prev_joints):
    """Choose a block length in 0.30-1.00 m whose end joint does not align with prev_joints."""
    rem = s1 - cur
    if rem <= 1.0:
        return rem
    for _ in range(8):
        blen = rng.uniform(0.35, 1.00)
        if rem - blen < 0.30:
            blen = rem * 0.5
        joint = cur + blen
        if all(abs(joint - pj) > 0.11 for pj in prev_joints):
            return blen
    return blen


def build_wall_masonry(bm, rng, L, W, H, mat_idx, stone_mat_indices, cool_mat_idx, front_openings, back_openings):
    """
    Build mortar backing with recessed openings, alternating #9a948d corner quoins
    (0.6 x 0.35 m, protruding 0.03 m), and irregular stone courses (0.22-0.38 m high,
    0.3-1.0 m long, non-aligned vertical joints, 0-0.04 m relief, 0.02 m bevelled edges).
    """
    half_L = L * 0.5
    half_W = W * 0.5
    mortar_inset = 0.03
    recess_depth = 0.14

    # Inner core box
    add_box(
        bm,
        (0.0, 0.0, H * 0.5),
        (L - 2.0 * recess_depth, W - 2.0 * recess_depth, H),
        mat_idx["mortar"],
    )

    # Side wall mortar slabs (-X and +X)
    slab_t = recess_depth - mortar_inset
    add_box(
        bm,
        (-half_L + mortar_inset + slab_t * 0.5, 0.0, H * 0.5),
        (slab_t, W - 2.0 * mortar_inset, H),
        mat_idx["mortar"],
    )
    add_box(
        bm,
        (half_L - mortar_inset - slab_t * 0.5, 0.0, H * 0.5),
        (slab_t, W - 2.0 * mortar_inset, H),
        mat_idx["mortar"],
    )

    # Front (-Y) and back (+Y) mortar slabs with cutouts for openings
    def add_mortar_wall_y(y_sign, openings):
        y_center = y_sign * (half_W - mortar_inset - slab_t * 0.5)
        z_levels = sorted({0.0, H} | {o[2] for o in openings} | {o[3] for o in openings})
        for iz in range(len(z_levels) - 1):
            z0, z1 = z_levels[iz], z_levels[iz + 1]
            if z1 - z0 < 1e-4:
                continue
            zm = 0.5 * (z0 + z1)
            holes = [(o[0], o[1]) for o in openings if o[2] < zm < o[3]]
            segs = subtract_intervals(-half_L + mortar_inset, half_L - mortar_inset, holes)
            for x0, x1 in segs:
                if x1 - x0 < 1e-4:
                    continue
                add_box(
                    bm,
                    (0.5 * (x0 + x1), y_center, zm),
                    (x1 - x0, slab_t, z1 - z0),
                    mat_idx["mortar"],
                )

    add_mortar_wall_y(-1.0, front_openings)
    add_mortar_wall_y(1.0, back_openings)

    # 13 varied courses in 0.22-0.38 m range summing to H = 4.0 m
    raw_heights = [rng.uniform(0.22, 0.38) for _ in range(13)]
    scale = H / sum(raw_heights)
    course_heights = [h * scale for h in raw_heights]
    course_z = [0.0]
    for ch in course_heights:
        course_z.append(course_z[-1] + ch)

    gap = 0.02
    quoin_long = 0.60
    quoin_short = 0.35
    quoin_protrude = 0.03

    # Alternating corner quoins at all 4 corners in #9a948d
    for ci in range(len(course_heights)):
        z0 = course_z[ci] + gap * 0.5
        z1 = course_z[ci + 1] - gap * 0.5
        cz = 0.5 * (z0 + z1)
        ch = z1 - z0
        qx = quoin_long if (ci % 2 == 0) else quoin_short
        qy = quoin_short if (ci % 2 == 0) else quoin_long

        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                cx = sx * (half_L + quoin_protrude - qx * 0.5)
                cy = sy * (half_W + quoin_protrude - qy * 0.5)
                skip = {"+X" if sx < 0 else "-X", "+Y" if sy < 0 else "-Y"}
                add_open_box(bm, (cx, cy, cz), (qx, qy, ch), mat_idx["quoin"], skip)

    # Rough bevelled stone courses on Front (-Y) and Back (+Y) walls
    def fill_y_wall_courses(y_sign, openings):
        out_axis = "-Y" if y_sign < 0 else "+Y"
        prev_joints = []
        for ci in range(len(course_heights)):
            z0 = course_z[ci] + gap * 0.5
            z1 = course_z[ci + 1] - gap * 0.5
            cz = 0.5 * (z0 + z1)
            ch = z1 - z0
            qx = quoin_long if (ci % 2 == 0) else quoin_short

            x_min = -half_L + qx + gap
            x_max = half_L - qx - gap

            holes = []
            for ox0, ox1, oz0, oz1 in openings:
                if oz0 < z1 and oz1 > z0:
                    holes.append((ox0 - 0.02, ox1 + 0.02))
            segs = subtract_intervals(x_min, x_max, holes)

            cur_joints = []
            prev_cool = False
            for s0, s1 in segs:
                cur_x = s0
                while cur_x < s1 - 0.15:
                    blen = choose_non_aligned_len(rng, cur_x, s1, prev_joints)
                    bx0 = cur_x
                    bx1 = min(cur_x + blen - gap, s1)
                    if bx1 - bx0 > 0.12:
                        relief = rng.uniform(0.0, 0.04)
                        b_thick = mortar_inset + relief + 0.03
                        by = y_sign * (half_W + relief - b_thick * 0.5)
                        m_idx, prev_cool = pick_stone_mat(rng, stone_mat_indices, cool_mat_idx, prev_cool)
                        add_beveled_stone(
                            bm,
                            (0.5 * (bx0 + bx1), by, cz),
                            (bx1 - bx0, b_thick, ch),
                            m_idx,
                            out_axis,
                            bevel=0.02,
                        )
                    cur_x += blen
                    if cur_x < s1 - 0.15:
                        cur_joints.append(cur_x)
            prev_joints = cur_joints

    fill_y_wall_courses(-1.0, front_openings)
    fill_y_wall_courses(1.0, back_openings)

    # Rough bevelled stone courses on Left (-X) and Right (+X) walls
    def fill_x_wall_courses(x_sign):
        out_axis = "-X" if x_sign < 0 else "+X"
        prev_joints = []
        for ci in range(len(course_heights)):
            z0 = course_z[ci] + gap * 0.5
            z1 = course_z[ci + 1] - gap * 0.5
            cz = 0.5 * (z0 + z1)
            ch = z1 - z0
            qy = quoin_short if (ci % 2 == 0) else quoin_long

            y_min = -half_W + qy + gap
            y_max = half_W - qy - gap

            cur_joints = []
            prev_cool = False
            cur_y = y_min
            while cur_y < y_max - 0.15:
                blen = choose_non_aligned_len(rng, cur_y, y_max, prev_joints)
                by0 = cur_y
                by1 = min(cur_y + blen - gap, y_max)
                if by1 - by0 > 0.12:
                    relief = rng.uniform(0.0, 0.04)
                    b_thick = mortar_inset + relief + 0.03
                    bx = x_sign * (half_L + relief - b_thick * 0.5)
                    m_idx, prev_cool = pick_stone_mat(rng, stone_mat_indices, cool_mat_idx, prev_cool)
                    add_beveled_stone(
                        bm,
                        (bx, 0.5 * (by0 + by1), cz),
                        (b_thick, by1 - by0, ch),
                        m_idx,
                        out_axis,
                        bevel=0.02,
                    )
                cur_y += blen
                if cur_y < y_max - 0.15:
                    cur_joints.append(cur_y)
            prev_joints = cur_joints

    fill_x_wall_courses(-1.0)
    fill_x_wall_courses(1.0)


def build_gable_details(bm, half_L, half_W, H, ridge_z, roof_half_L, roof_half_W, eave_z, pitch_rad, tan_p, mat_idx):
    """
    Build wooden gable triangles with vertical boards, horizontal tie beams,
    and 0.15 m dark rake fascia boards.
    """
    gable_pts = [(-half_W, H), (half_W, H), (0.0, ridge_z)]
    add_prism_x(bm, -half_L, -half_L + 0.22, gable_pts, mat_idx["wood_dark"])
    add_prism_x(bm, half_L - 0.22, half_L, gable_pts, mat_idx["wood_dark"])

    board_mats = [mat_idx["gable_a"], mat_idx["gable_b"]]
    groove = 0.02
    board_thick = 0.03

    for x_sign in (-1.0, 1.0):
        skip_axis = "+X" if x_sign < 0 else "-X"
        bx = x_sign * (half_L + board_thick * 0.5)
        cur_y = -half_W + 0.05
        idx = 0
        while cur_y < half_W - 0.08:
            bw = 0.19 if (idx % 2 == 0) else 0.17
            by0 = cur_y
            by1 = min(cur_y + bw, half_W - 0.05)
            ym = 0.5 * (by0 + by1)
            top_z = ridge_z - abs(ym) * tan_p - 0.02
            bot_z = H + 0.10
            bh = top_z - bot_z
            if bh > 0.08 and (by1 - by0) > 0.06:
                m_idx = board_mats[(idx + (0 if x_sign < 0 else 1)) % 2]
                add_open_box(
                    bm,
                    (bx, ym, 0.5 * (bot_z + top_z)),
                    (board_thick, by1 - by0, bh),
                    m_idx,
                    skip_axis,
                )
            cur_y += bw + groove
            idx += 1

        # Horizontal tie beam (0.2 x 0.2 m) at wall-top height, protruding 0.1 m
        add_box(bm, (x_sign * half_L, 0.0, H + 0.10), (0.20, 2.0 * half_W + 0.20, 0.20), mat_idx["wood_dark"])

        # 0.15 m dark fascia board along both rake edges at the gable overhang
        slope_len = roof_half_W / math.cos(pitch_rad) + 0.10
        fascia_x = x_sign * (roof_half_L - 0.04)
        for y_sign in (-1.0, 1.0):
            fy = y_sign * (roof_half_W * 0.5)
            fz = 0.5 * (ridge_z + eave_z) + 0.02
            rot = Matrix.Rotation(-y_sign * pitch_rad, 3, "X")
            add_box(bm, (fascia_x, fy, fz), (0.06, slope_len, 0.15), mat_idx["wood_dark"], rot_matrix=rot)


def build_soft_roof_snow(bm, rng, roof_half_L, roof_half_W, ridge_z, dz_roof, tan_p, cos_p, mat_idx):
    """
    Soft accumulated roof snow:
    - 5 strips along the length with thickness randomly 0.20-0.35 m and 0-0.05 m surface offset.
    - Rounded eave lip (0.25 m diameter) drooping 0.12 m below and 0.10 m beyond the metal edge.
    - Gable ends set back 0.08 m from the verge with a 0.15 m rounded bevel so the #3e3f44 edge shows.
    """
    verge_inset = 0.08
    x_outer = roof_half_L - verge_inset
    x_bevel = x_outer - 0.15

    # 5 interior strips between -x_bevel and +x_bevel + 2 bevelled gable ends
    xs = [-x_outer, -x_bevel, -3.16, -1.05, 1.05, 3.16, x_bevel, x_outer]
    nx = len(xs)

    strip_thick_neg = [rng.uniform(0.20, 0.35) for _ in range(nx)]
    strip_thick_pos = [rng.uniform(0.20, 0.35) for _ in range(nx)]
    strip_off_neg = [rng.uniform(0.0, 0.05) for _ in range(nx)]
    strip_off_pos = [rng.uniform(0.0, 0.05) for _ in range(nx)]

    eave_over = 0.10
    eave_droop = 0.12
    snow_half_W = roof_half_W + eave_over

    def metal_top_z(y):
        return ridge_z + dz_roof - abs(y) * tan_p

    eave_metal_z = ridge_z - roof_half_W * tan_p

    # Profile stations: top slope + rounded 0.25 m diameter eave lips + underside
    # Each entry is (y, kind)
    prof_pts = [
        (-snow_half_W, "lip_outer"),
        (-snow_half_W + 0.04, "lip_top"),
        (-roof_half_W, "slope"),
        (-roof_half_W * 0.66, "slope"),
        (-roof_half_W * 0.33, "slope"),
        (-0.18, "ridge_shoulder"),
        (0.0, "ridge"),
        (0.18, "ridge_shoulder"),
        (roof_half_W * 0.33, "slope"),
        (roof_half_W * 0.66, "slope"),
        (roof_half_W, "slope"),
        (snow_half_W - 0.04, "lip_top"),
        (snow_half_W, "lip_outer"),
        (snow_half_W - 0.04, "lip_bot"),
        (roof_half_W - 0.02, "under_eave"),
        (0.0, "under_ridge"),
        (-roof_half_W + 0.02, "under_eave"),
        (-snow_half_W + 0.04, "lip_bot"),
    ]

    rings = []
    for ix, x in enumerate(xs):
        end_scale = 0.08 if (ix == 0 or ix == nx - 1) else 1.0

        ring_verts = []
        for y, kind in prof_pts:
            ay = abs(y)
            frac = min(1.0, ay / roof_half_W)
            base_t = strip_thick_neg[ix] if y < 0 else strip_thick_pos[ix]
            surf_off = strip_off_neg[ix] if y < 0 else strip_off_pos[ix]
            thick = base_t + surf_off + 0.02 * math.sin(frac * math.pi)

            if kind == "slope":
                z = metal_top_z(y) + (thick / cos_p) * end_scale
            elif kind == "ridge_shoulder":
                z = metal_top_z(y) + (thick / cos_p) * end_scale
            elif kind == "ridge":
                avg_t = 0.5 * (strip_thick_neg[ix] + strip_thick_pos[ix]) + 0.5 * (strip_off_neg[ix] + strip_off_pos[ix])
                z = metal_top_z(0.0) + (avg_t / cos_p - 0.04) * end_scale
            elif kind == "lip_top":
                z = eave_metal_z + dz_roof + (0.13) * end_scale
            elif kind == "lip_outer":
                z = eave_metal_z + 0.01 * end_scale
            elif kind == "lip_bot":
                z = eave_metal_z - eave_droop * end_scale
            elif kind == "under_eave":
                z = eave_metal_z - 0.02
            else:  # under_ridge
                z = metal_top_z(0.0) - 0.01

            ring_verts.append(bm.verts.new((x, y, z)))
        rings.append(ring_verts)

    n_prof = len(rings[0])
    for ix in range(nx - 1):
        r0 = rings[ix]
        r1 = rings[ix + 1]
        for ip in range(n_prof):
            jp = (ip + 1) % n_prof
            f = bm.faces.new([r0[ip], r0[jp], r1[jp], r1[ip]])
            f.material_index = mat_idx

    f_left = bm.faces.new(list(reversed(rings[0])))
    f_left.material_index = mat_idx
    f_right = bm.faces.new(rings[-1])
    f_right.material_index = mat_idx


def build_chimney_snow_mound(bm, chim_x, chim_y, ridge_z, dz_roof, tan_p, mat_idx):
    """Add a 0.3 m snow mound with sloping sides around the chimney base on the uphill (+Y) side."""
    def roof_snow_z(y):
        return ridge_z + dz_roof + 0.28 - abs(y) * tan_p

    inner = [
        (chim_x - 0.34, chim_y - 0.32),
        (chim_x + 0.34, chim_y - 0.32),
        (chim_x + 0.34, chim_y + 0.36),
        (chim_x - 0.34, chim_y + 0.36),
    ]
    outer = [
        (chim_x - 0.72, chim_y - 0.60),
        (chim_x + 0.72, chim_y - 0.60),
        (chim_x + 0.78, chim_y + 1.05),
        (chim_x - 0.78, chim_y + 1.05),
    ]
    v_in = [
        bm.verts.new((inner[0][0], inner[0][1], roof_snow_z(inner[0][1]) + 0.14)),
        bm.verts.new((inner[1][0], inner[1][1], roof_snow_z(inner[1][1]) + 0.14)),
        bm.verts.new((inner[2][0], inner[2][1], roof_snow_z(inner[2][1]) + 0.30)),
        bm.verts.new((inner[3][0], inner[3][1], roof_snow_z(inner[3][1]) + 0.30)),
    ]
    v_out = [bm.verts.new((x, y, roof_snow_z(y) - 0.02)) for (x, y) in outer]

    for i in range(4):
        j = (i + 1) % 4
        f = bm.faces.new([v_out[i], v_out[j], v_in[j], v_in[i]])
        f.material_index = mat_idx
    f_top = bm.faces.new(v_in)
    f_top.material_index = mat_idx


def build_snow_drift(bm, half_L, half_W, mat_idx):
    """
    Build a sloped heightfield-style snow drift wedge against the +X end wall
    with no face steeper than 35 degrees:
    - 1.0 m at the wall, falling linearly to 0 m at 2.5 m out (sunk to -0.05 m at foot).
    - Side ends taper smoothly to -0.05 m over 1.45 m so side slope <= 35 deg.
    - Crest rounded with a 0.3 m bevel.
    """
    profile_dx_h = [
        (0.00, 1.00),
        (0.15, 0.96),
        (0.30, 0.88),
        (0.85, 0.66),
        (1.40, 0.44),
        (1.95, 0.22),
        (2.50, -0.05),
    ]

    # Taper side ends over ~1.45 m (extending 0.45 m past half_W to blend with perimeter banks)
    y_stations = [
        (-half_W - 0.45, 0.00),
        (-half_W + 0.05, 0.34),
        (-half_W + 0.55, 0.69),
        (-half_W + 1.00, 1.00),
        (0.0, 1.00),
        (half_W - 1.00, 1.00),
        (half_W - 0.55, 0.69),
        (half_W - 0.05, 0.34),
        (half_W + 0.45, 0.00),
    ]

    grid = []
    for y, y_scale in y_stations:
        row = []
        for dx, h in profile_dx_h:
            if y_scale == 0.0:
                z = -0.05
            else:
                z = -0.05 + (h + 0.05) * y_scale
            row.append(bm.verts.new((half_L + dx, y, z)))
        grid.append(row)

    ny = len(y_stations)
    nx = len(profile_dx_h)
    for iy in range(ny - 1):
        for ix in range(nx - 1):
            v00 = grid[iy][ix]
            v10 = grid[iy + 1][ix]
            v11 = grid[iy + 1][ix + 1]
            v01 = grid[iy][ix + 1]
            f = bm.faces.new([v00, v01, v11, v10])
            f.material_index = mat_idx


def add_wall_snow_bank_y(bm, x0, x1, y_wall, y_sign, mat_idx, taper_start=True, taper_end=True):
    """
    Low bevelled snow bank along a Y wall: 0.25 m at the wall, falling to 0 m over 0.6 m,
    sunk to -0.05 m at the foot and tapered ends (all slopes < 35 deg).
    """
    prof = [(0.0, 0.25), (0.15, 0.21), (0.35, 0.11), (0.60, -0.05)]
    xs = [x0]
    if taper_start and (x1 - x0) > 1.0:
        xs.append(x0 + 0.45)
    if taper_end and (x1 - x0) > 1.0:
        xs.append(x1 - 0.45)
    xs.append(x1)

    grid = []
    for i, x in enumerate(xs):
        scale = 1.0
        if i == 0 and taper_start:
            scale = 0.0
        elif i == len(xs) - 1 and taper_end:
            scale = 0.0
        row = []
        for d, h in prof:
            z = -0.05 if scale == 0.0 else (-0.05 + (h + 0.05) * scale)
            row.append(bm.verts.new((x, y_wall + y_sign * d, z)))
        grid.append(row)

    for ix in range(len(xs) - 1):
        for ip in range(len(prof) - 1):
            v00 = grid[ix][ip]
            v10 = grid[ix + 1][ip]
            v11 = grid[ix + 1][ip + 1]
            v01 = grid[ix][ip + 1]
            if y_sign < 0:
                f = bm.faces.new([v00, v10, v11, v01])
            else:
                f = bm.faces.new([v00, v01, v11, v10])
            f.material_index = mat_idx


def add_wall_snow_bank_x(bm, y0, y1, x_wall, x_sign, mat_idx):
    """
    Low bevelled snow bank along an X wall: 0.25 m at the wall, falling to 0 m over 0.6 m,
    sunk to -0.05 m at the foot and tapered ends (all slopes < 35 deg).
    """
    prof = [(0.0, 0.25), (0.15, 0.21), (0.35, 0.11), (0.60, -0.05)]
    ys = [y0, y0 + 0.45, y1 - 0.45, y1]
    scales = [0.0, 1.0, 1.0, 0.0]

    grid = []
    for y, sc in zip(ys, scales):
        row = []
        for d, h in prof:
            z = -0.05 if sc == 0.0 else (-0.05 + (h + 0.05) * sc)
            row.append(bm.verts.new((x_wall + x_sign * d, y, z)))
        grid.append(row)

    for iy in range(len(ys) - 1):
        for ip in range(len(prof) - 1):
            v00 = grid[iy][ip]
            v10 = grid[iy + 1][ip]
            v11 = grid[iy + 1][ip + 1]
            v01 = grid[iy][ip + 1]
            if x_sign < 0:
                f = bm.faces.new([v00, v01, v11, v10])
            else:
                f = bm.faces.new([v00, v10, v11, v01])
            f.material_index = mat_idx


def add_framed_window(bm, wx, wz, win_size, half_W, y_sign, mat_idx):
    """
    Add a 0.8x0.8 m window with glass recessed 0.12 m, 0.05 m dark wooden frame (#3e3128),
    and #a39d96 lintel & sill (0.18 m tall, 0.2 m wider each side, protruding 0.05 m).
    """
    glass_y = y_sign * (half_W - 0.12)
    add_box(bm, (wx, glass_y, wz), (win_size, 0.04, win_size), mat_idx["window"])

    frame_t = 0.05
    frame_d = 0.08
    fy = y_sign * (half_W - 0.08)
    add_box(bm, (wx - win_size * 0.5 + frame_t * 0.5, fy, wz), (frame_t, frame_d, win_size), mat_idx["wood_dark"])
    add_box(bm, (wx + win_size * 0.5 - frame_t * 0.5, fy, wz), (frame_t, frame_d, win_size), mat_idx["wood_dark"])
    add_box(bm, (wx, fy, wz + win_size * 0.5 - frame_t * 0.5), (win_size, frame_d, frame_t), mat_idx["wood_dark"])
    add_box(bm, (wx, fy, wz - win_size * 0.5 + frame_t * 0.5), (win_size, frame_d, frame_t), mat_idx["wood_dark"])

    lintel_w = win_size + 0.40
    lintel_h = 0.18
    lintel_d = 0.18
    ly = y_sign * (half_W + 0.05 - lintel_d * 0.5)
    add_box(bm, (wx, ly, wz + win_size * 0.5 + lintel_h * 0.5), (lintel_w, lintel_d, lintel_h), mat_idx["stone_trim"])
    add_box(bm, (wx, ly, wz - win_size * 0.5 - lintel_h * 0.5), (lintel_w, lintel_d, lintel_h), mat_idx["stone_trim"])


def add_framed_door(bm, dx, door_w, door_h, half_W, mat_idx):
    """
    Add a 1.0x2.0 m wooden door recessed 0.12 m, 0.05 m dark wooden frame,
    #a39d96 lintel (0.18 m tall, 0.2 m wider each side, protruding 0.05 m),
    and a 0.1 m threshold step in #a39d96.
    """
    y_sign = -1.0
    add_box(bm, (dx, y_sign * (half_W - 0.12), door_h * 0.5), (door_w, 0.06, door_h), mat_idx["wood"])

    frame_t = 0.05
    frame_d = 0.09
    fy = y_sign * (half_W - 0.08)
    add_box(bm, (dx - door_w * 0.5 + frame_t * 0.5, fy, door_h * 0.5), (frame_t, frame_d, door_h), mat_idx["wood_dark"])
    add_box(bm, (dx + door_w * 0.5 - frame_t * 0.5, fy, door_h * 0.5), (frame_t, frame_d, door_h), mat_idx["wood_dark"])
    add_box(bm, (dx, fy, door_h - frame_t * 0.5), (door_w, frame_d, frame_t), mat_idx["wood_dark"])

    lintel_w = door_w + 0.40
    lintel_h = 0.18
    lintel_d = 0.18
    ly = y_sign * (half_W + 0.05 - lintel_d * 0.5)
    add_box(bm, (dx, ly, door_h + lintel_h * 0.5), (lintel_w, lintel_d, lintel_h), mat_idx["stone_trim"])

    # 0.1 m threshold step in #a39d96
    add_box(bm, (dx, y_sign * (half_W + 0.22), 0.05), (door_w + 0.20, 0.50, 0.10), mat_idx["stone_trim"])


def build_mountain_hut():
    rng = random.Random(42)

    mats = {
        "wall": make_material("wall", "#8a8580", roughness=0.92),
        "stone_0": make_material("stone_0", "#76716b", roughness=0.95),
        "stone_1": make_material("stone_1", "#807b74", roughness=0.93),
        "stone_3": make_material("stone_3", "#938e87", roughness=0.91),
        "stone_4": make_material("stone_4", "#9c978f", roughness=0.89),
        "stone_cool": make_material("stone_cool", "#7d8085", roughness=0.92),
        "quoin": make_material("quoin", "#9a948d", roughness=0.90),
        "mortar": make_material("mortar", "#5f5b56", roughness=0.96),
        "stone_trim": make_material("stone_trim", "#a39d96", roughness=0.88),
        "roof": make_material("roof", "#3e3f44", roughness=0.65, metallic=0.35),
        "snow": make_material("snow", "#f3f5f9", roughness=0.80),
        "wood": make_material("wood", "#5a3d28", roughness=0.85),
        "gable_a": make_material("gable_a", "#4a3a2e", roughness=0.88),
        "gable_b": make_material("gable_b", "#5a463a", roughness=0.86),
        "wood_dark": make_material("wood_dark", "#3e3128", roughness=0.88),
        "window": make_material("window", "#2a2a2e", roughness=0.20, metallic=0.1),
        "metal": make_material("metal", "#707070", roughness=0.45, metallic=0.75),
    }
    mat_names = list(mats.keys())
    mat_idx = {name: i for i, name in enumerate(mat_names)}
    stone_mat_indices = [
        mat_idx["stone_0"],
        mat_idx["stone_1"],
        mat_idx["wall"],
        mat_idx["stone_3"],
        mat_idx["stone_4"],
    ]

    bm = bmesh.new()

    L = 10.0
    W = 6.0
    H = 4.0
    half_L = L * 0.5
    half_W = W * 0.5

    pitch_rad = math.radians(30.0)
    tan_p = math.tan(pitch_rad)
    cos_p = math.cos(pitch_rad)

    ridge_z = H + half_W * tan_p
    overhang = 0.5
    roof_half_L = half_L + overhang
    roof_half_W = half_W + overhang
    eave_z = H - overhang * tan_p

    win_size = 0.8
    win_z = 2.1
    front_win_xs = [-3.6, -1.8, 1.8, 3.6]
    back_win_xs = [-2.4, 2.4]
    door_w, door_h = 1.0, 2.0

    front_openings = [(-door_w * 0.5, door_w * 0.5, 0.0, door_h)]
    for wx in front_win_xs:
        front_openings.append((wx - win_size * 0.5, wx + win_size * 0.5, win_z - win_size * 0.5, win_z + win_size * 0.5))

    back_openings = []
    for wx in back_win_xs:
        back_openings.append((wx - win_size * 0.5, wx + win_size * 0.5, win_z - win_size * 0.5, win_z + win_size * 0.5))

    # 1. Irregular bevelled stone masonry walls with alternating #9a948d corner quoins
    build_wall_masonry(
        bm,
        rng,
        L,
        W,
        H,
        mat_idx,
        stone_mat_indices,
        mat_idx["stone_cool"],
        front_openings,
        back_openings,
    )

    # 2. Detailed wooden gable ends (vertical boards, tie beams, rake fascia)
    build_gable_details(
        bm, half_L, half_W, H, ridge_z, roof_half_L, roof_half_W, eave_z, pitch_rad, tan_p, mat_idx
    )

    # 3. Gable roof: dark metal slab (0.15 m thick)
    roof_thick = 0.15
    dz_roof = roof_thick / cos_p
    roof_pts = [
        (-roof_half_W, eave_z),
        (0.0, ridge_z),
        (roof_half_W, eave_z),
        (roof_half_W, eave_z + dz_roof),
        (0.0, ridge_z + dz_roof),
        (-roof_half_W, eave_z + dz_roof),
    ]
    add_prism_x(bm, -roof_half_L, roof_half_L, roof_pts, mat_idx["roof"])

    # Exposed wooden eaves rafters along both long sides
    num_rafters = 11
    for i in range(num_rafters):
        rx = -roof_half_L + 0.25 + i * ((2.0 * roof_half_L - 0.5) / (num_rafters - 1))
        for side in (-1.0, 1.0):
            ry = side * (half_W + overhang * 0.5)
            rz = H - (overhang * 0.5) * tan_p - 0.09
            rot = Matrix.Rotation(-side * pitch_rad, 3, "X")
            add_box(bm, (rx, ry, rz), (0.12, overhang + 0.15, 0.16), mat_idx["wood_dark"], rot_matrix=rot)

    # Ridge purlin
    add_box(bm, (0.0, 0.0, ridge_z - 0.14), (2.0 * roof_half_L - 0.1, 0.22, 0.26), mat_idx["wood_dark"])

    # 4. Soft accumulated roof snow (5 strips, drooping rounded eave lip, bevelled gable ends)
    build_soft_roof_snow(bm, rng, roof_half_L, roof_half_W, ridge_z, dz_roof, tan_p, cos_p, mat_idx["snow"])

    # 5. Recessed front door & windows + back windows
    add_framed_door(bm, 0.0, door_w, door_h, half_W, mat_idx)
    for wx in front_win_xs:
        add_framed_window(bm, wx, win_z, win_size, half_W, -1.0, mat_idx)
    for wx in back_win_xs:
        add_framed_window(bm, wx, win_z, win_size, half_W, 1.0, mat_idx)

    # 6. Short stone chimney + 0.3 m snow mound on uphill side
    chim_x = -1.6
    chim_y = -0.9
    roof_z_at_chim = ridge_z + dz_roof + 0.30 - abs(chim_y) * tan_p
    chim_top_z = roof_z_at_chim + 1.2
    chim_base_z = H - 0.2
    chim_h = chim_top_z - chim_base_z
    add_box(bm, (chim_x, chim_y, chim_base_z + chim_h * 0.5), (0.6, 0.6, chim_h), mat_idx["wall"])
    add_box(bm, (chim_x, chim_y, chim_top_z + 0.06), (0.76, 0.76, 0.12), mat_idx["stone_trim"])
    build_chimney_snow_mound(bm, chim_x, chim_y, ridge_z, dz_roof, tan_p, mat_idx["snow"])

    # 7. Grounded antenna mast fixed to the left gable end (5 m above wall top, crossbar 1 m below top)
    ant_x = -roof_half_L - 0.15
    ant_y = 0.0
    ant_base_z = H
    ant_h = 5.0
    add_cylinder(bm, (ant_x, ant_y, ant_base_z), radius=0.05, height=ant_h, segments=8, mat_idx=mat_idx["metal"])
    # Crossbar 0.6 m long, 1.0 m below top
    add_box(bm, (ant_x, ant_y, ant_base_z + ant_h - 1.0), (0.04, 0.60, 0.04), mat_idx["metal"])
    # Two 0.05 m #707070 brackets at the gable tie beam and at the roof ridge
    bracket_len = (-half_L) - ant_x + 0.05
    bracket_cx = 0.5 * (ant_x + (-half_L))
    add_box(bm, (bracket_cx, ant_y, H + 0.10), (bracket_len, 0.05, 0.05), mat_idx["metal"])
    add_box(bm, (bracket_cx, ant_y, ridge_z - 0.14), (bracket_len, 0.05, 0.05), mat_idx["metal"])

    # 8. Sloped snow drift wedge against the +X end wall (all faces <= 35 deg, foot sunk to -0.05 m)
    build_snow_drift(bm, half_L, half_W, mat_idx["snow"])

    # 9. Low bevelled perimeter snow banks (0.25 m at wall -> -0.05 m over 0.6 m), cleared 1.2 m at door
    add_wall_snow_bank_y(bm, -half_L - 0.25, -0.60, -half_W, -1.0, mat_idx["snow"], taper_start=True, taper_end=True)
    add_wall_snow_bank_y(bm, 0.60, half_L + 0.25, -half_W, -1.0, mat_idx["snow"], taper_start=True, taper_end=True)
    add_wall_snow_bank_y(bm, -half_L - 0.25, half_L + 0.25, half_W, 1.0, mat_idx["snow"], taper_start=True, taper_end=True)
    add_wall_snow_bank_x(bm, -half_W - 0.25, half_W + 0.25, -half_L, -1.0, mat_idx["snow"])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new("mountain_hut_0")
    bm.to_mesh(mesh)
    bm.free()

    for name in mat_names:
        mesh.materials.append(mats[name])

    for poly in mesh.polygons:
        poly.use_smooth = False

    obj = bpy.data.objects.new("mountain_hut_0", mesh)
    bpy.context.collection.objects.link(obj)

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    return obj


def main():
    parser = argparse.ArgumentParser(description="Build mountain_hut asset.")
    parser.add_argument("--tex", type=str, default="", help="Texture folder (unused)")
    parser.add_argument("--out", type=str, required=True, help="Output GLB file path")
    args, _ = parser.parse_known_args(sys.argv[1:])

    bpy.ops.wm.read_factory_settings(use_empty=True)

    obj = build_mountain_hut()

    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()
    eval_mesh.calc_loop_triangles()
    tri_count = len(eval_mesh.loop_triangles)
    eval_obj.to_mesh_clear()

    dims = obj.dimensions
    print(f"mountain_hut_0: {dims.x:.2f}m x {dims.y:.2f}m x {dims.z:.2f}m, {tri_count} triangles")

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    bpy.ops.export_scene.gltf(
        filepath=args.out,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
    )


if __name__ == "__main__":
    main()
