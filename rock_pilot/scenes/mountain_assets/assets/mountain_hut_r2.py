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


def add_open_stone(bm, center, size, mat_idx, skip_axis):
    """Create a 5-faced box (skipping the inner face buried in the wall) to save triangles."""
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    coords = [
        (cx - hx, cy - hy, cz - hz),  # 0
        (cx + hx, cy - hy, cz - hz),  # 1
        (cx + hx, cy + hy, cz - hz),  # 2
        (cx - hx, cy + hy, cz - hz),  # 3
        (cx - hx, cy - hy, cz + hz),  # 4
        (cx + hx, cy - hy, cz + hz),  # 5
        (cx + hx, cy + hy, cz + hz),  # 6
        (cx - hx, cy + hy, cz + hz),  # 7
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
        if tag == skip_axis:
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


def build_wall_masonry(bm, rng, L, W, H, mat_idx, stone_mat_indices, front_openings, back_openings):
    """
    Build mortar backing with recessed openings, alternating corner quoins,
    and staggered rough stone courses on all four walls.
    """
    half_L = L * 0.5
    half_W = W * 0.5
    mortar_inset = 0.03
    recess_depth = 0.12  # backing behind openings so glass sits 0.10 m recessed

    # Inner core box (recessed 0.12 m inside nominal wall face)
    add_box(
        bm,
        (0.0, 0.0, H * 0.5),
        (L - 2.0 * recess_depth, W - 2.0 * recess_depth, H),
        mat_idx["mortar"],
    )

    # Side wall mortar slabs (-X and +X, no openings)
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
        # Collect unique Z split levels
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

    # Course heights: 0.25 - 0.35 m summing to H = 4.0 m (13 courses)
    raw_heights = [rng.uniform(0.26, 0.35) for _ in range(13)]
    scale = H / sum(raw_heights)
    course_heights = [h * scale for h in raw_heights]
    course_z = [0.0]
    for ch in course_heights:
        course_z.append(course_z[-1] + ch)

    gap = 0.025  # mortar groove width
    quoin_long = 0.60
    quoin_short = 0.35

    # Alternating corner quoins at all 4 corners
    for ci in range(len(course_heights)):
        z0 = course_z[ci] + gap * 0.5
        z1 = course_z[ci + 1] - gap * 0.5
        cz = 0.5 * (z0 + z1)
        ch = z1 - z0
        qx = quoin_long if (ci % 2 == 0) else quoin_short
        qy = quoin_short if (ci % 2 == 0) else quoin_long
        protrude = 0.015  # slightly proud of regular stones

        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                cx = sx * (half_L + protrude - qx * 0.5)
                cy = sy * (half_W + protrude - qy * 0.5)
                m_idx = rng.choice(stone_mat_indices)
                add_box(bm, (cx, cy, cz), (qx, qy, ch), m_idx)

    # Regular stone courses on Front (-Y) and Back (+Y) walls
    def fill_y_wall_courses(y_sign, openings):
        skip_axis = "+Y" if y_sign < 0 else "-Y"
        for ci in range(len(course_heights)):
            z0 = course_z[ci] + gap * 0.5
            z1 = course_z[ci + 1] - gap * 0.5
            cz = 0.5 * (z0 + z1)
            ch = z1 - z0
            qx = quoin_long if (ci % 2 == 0) else quoin_short

            # Span between corner quoins
            x_min = -half_L + qx + gap
            x_max = half_L - qx - gap

            # Subtract any openings overlapping this course (including lintel/sill zone)
            holes = []
            for ox0, ox1, oz0, oz1 in openings:
                if oz0 < z1 and oz1 > z0:
                    holes.append((ox0 - 0.02, ox1 + 0.02))
            segs = subtract_intervals(x_min, x_max, holes)

            for s0, s1 in segs:
                cur_x = s0
                # Stagger start on alternating courses
                if ci % 2 == 1 and (s1 - s0) > 0.7:
                    first_len = rng.uniform(0.40, 0.58)
                else:
                    first_len = None

                while cur_x < s1 - 0.15:
                    rem = s1 - cur_x
                    if first_len is not None:
                        blen = min(first_len, rem)
                        first_len = None
                    elif rem <= 0.90:
                        blen = rem
                    else:
                        blen = rng.uniform(0.48, 0.88)
                        if rem - blen < 0.35:
                            blen = rem * 0.5

                    bx0 = cur_x
                    bx1 = min(cur_x + blen - gap, s1)
                    if bx1 - bx0 > 0.12:
                        depth = mortar_inset + rng.uniform(0.0, 0.015)
                        # Block sits flush against mortar_inset and protrudes outward
                        b_thick = depth + 0.02
                        by = y_sign * (half_W - mortar_inset + depth - b_thick * 0.5)
                        m_idx = rng.choice(stone_mat_indices)
                        add_open_stone(
                            bm,
                            (0.5 * (bx0 + bx1), by, cz),
                            (bx1 - bx0, b_thick, ch),
                            m_idx,
                            skip_axis,
                        )
                    cur_x += blen

    fill_y_wall_courses(-1.0, front_openings)
    fill_y_wall_courses(1.0, back_openings)

    # Regular stone courses on Left (-X) and Right (+X) walls
    def fill_x_wall_courses(x_sign):
        skip_axis = "+X" if x_sign < 0 else "-X"
        for ci in range(len(course_heights)):
            z0 = course_z[ci] + gap * 0.5
            z1 = course_z[ci + 1] - gap * 0.5
            cz = 0.5 * (z0 + z1)
            ch = z1 - z0
            qy = quoin_short if (ci % 2 == 0) else quoin_long

            y_min = -half_W + qy + gap
            y_max = half_W - qy - gap

            cur_y = y_min
            if ci % 2 == 1:
                first_len = rng.uniform(0.40, 0.58)
            else:
                first_len = None

            while cur_y < y_max - 0.15:
                rem = y_max - cur_y
                if first_len is not None:
                    blen = min(first_len, rem)
                    first_len = None
                elif rem <= 0.90:
                    blen = rem
                else:
                    blen = rng.uniform(0.48, 0.88)
                    if rem - blen < 0.35:
                        blen = rem * 0.5

                by0 = cur_y
                by1 = min(cur_y + blen - gap, y_max)
                if by1 - by0 > 0.12:
                    depth = mortar_inset + rng.uniform(0.0, 0.015)
                    b_thick = depth + 0.02
                    bx = x_sign * (half_L - mortar_inset + depth - b_thick * 0.5)
                    m_idx = rng.choice(stone_mat_indices)
                    add_open_stone(
                        bm,
                        (bx, 0.5 * (by0 + by1), cz),
                        (b_thick, by1 - by0, ch),
                        m_idx,
                        skip_axis,
                    )
                cur_y += blen

    fill_x_wall_courses(-1.0)
    fill_x_wall_courses(1.0)


def build_soft_roof_snow(bm, roof_half_L, roof_half_W, ridge_z, eave_z, dz_roof, tan_p, cos_p, mat_idx):
    """
    Build a softened, bevelled roof snow layer:
    - Leaves a 0.05 m strip of dark metal visible at both gable verges.
    - Bevels gable ends by 0.15 m.
    - Overhangs the metal eaves by 0.10 m with a rounded lip.
    - Varies thickness between 0.20 m and 0.35 m along the slope.
    """
    verge_inset = 0.05
    x_outer = roof_half_L - verge_inset
    bevel_x = 0.15
    x_inner = x_outer - bevel_x

    # X stations: outer bevelled edge -> inner bevel -> interior stations -> inner bevel -> outer edge
    xs = [-x_outer, -x_inner, -3.5, -1.75, 0.0, 1.75, 3.5, x_inner, x_outer]
    nx = len(xs)

    eave_over = 0.10
    snow_half_W = roof_half_W + eave_over

    # Profile stations across Y (from -snow_half_W to +snow_half_W)
    # Closed loop around the cross-section: top surface (-Y to +Y), then bottom surface (+Y to -Y)
    ys_top = [
        -snow_half_W,
        -snow_half_W + 0.06,
        -roof_half_W,
        -roof_half_W * 0.65,
        -roof_half_W * 0.30,
        -0.18,
        0.0,
        0.18,
        roof_half_W * 0.30,
        roof_half_W * 0.65,
        roof_half_W,
        snow_half_W - 0.06,
        snow_half_W,
    ]
    # Underside return points (hugging the metal roof + rounded eave lip)
    ys_bot = [
        snow_half_W - 0.05,
        roof_half_W,
        0.0,
        -roof_half_W,
        -snow_half_W + 0.05,
    ]

    def metal_top_z(y):
        return ridge_z + dz_roof - abs(y) * tan_p

    rings = []
    for ix, x in enumerate(xs):
        is_end = (ix == 0 or ix == nx - 1)
        # Bevel factor at gable ends (0.35 thickness at outer bevel edge, 1.0 inside)
        end_scale = 0.35 if is_end else 1.0

        ring_verts = []
        # Top profile
        for y in ys_top:
            ay = abs(y)
            frac = min(1.0, ay / snow_half_W)  # 0 at ridge, 1 at eave lip
            # Vary thickness between 0.20 m and 0.35 m along the slope + subtle X wave
            base_thick = 0.275 + 0.065 * math.sin(frac * math.pi * 1.4 - 0.3) + 0.015 * math.cos(x * 0.7)
            base_thick = max(0.20, min(0.35, base_thick))

            # Round off the very edge of the eave lip
            if ay >= snow_half_W - 0.005:
                dz = 0.08 * end_scale
            elif ay >= snow_half_W - 0.08:
                dz = (base_thick * 0.72) * end_scale
            elif ay <= 0.01:
                # Slightly softened ridge crest
                dz = (base_thick / cos_p - 0.03) * end_scale
            else:
                dz = (base_thick / cos_p) * end_scale

            z = metal_top_z(y) + dz
            ring_verts.append(bm.verts.new((x, y, z)))

        # Bottom profile (closing the lip and sitting on the metal roof)
        for y in ys_bot:
            ay = abs(y)
            if ay > roof_half_W + 0.01:
                # Underside of rounded overhanging lip
                z = metal_top_z(y) - 0.03
            else:
                z = metal_top_z(y) - 0.01
            ring_verts.append(bm.verts.new((x, y, z)))

        rings.append(ring_verts)

    n_prof = len(rings[0])
    # Stitch rings along X
    for ix in range(nx - 1):
        r0 = rings[ix]
        r1 = rings[ix + 1]
        for ip in range(n_prof):
            jp = (ip + 1) % n_prof
            f = bm.faces.new([r0[ip], r0[jp], r1[jp], r1[ip]])
            f.material_index = mat_idx

    # End caps at x = -x_outer and x = +x_outer
    f_left = bm.faces.new(list(reversed(rings[0])))
    f_left.material_index = mat_idx
    f_right = bm.faces.new(rings[-1])
    f_right.material_index = mat_idx


def build_snow_drift(bm, half_L, half_W, mat_idx):
    """
    Build a sloping snow drift wedge against the +X end wall:
    - 1.0 m tall against the wall, tapering smoothly to 0.0 m at 2.5 m from the wall.
    - Rounded crest (top bevelled ~0.3 m) and tapered front/back ends.
    """
    # Cross-section in (dx, z) from wall (dx = 0) out to dx = 2.5 m
    # Top bevelled ~0.3 m with rounded crest, smooth concave/linear slope to z = 0
    profile_xz = [
        (0.0, 0.0),
        (0.0, 0.92),
        (0.12, 0.99),
        (0.30, 0.96),
        (0.65, 0.80),
        (1.15, 0.55),
        (1.75, 0.28),
        (2.50, 0.0),
    ]

    # Y stations with slight taper at the front/back ends
    y_stations = [
        (-half_W, 0.55),
        (-half_W + 0.35, 0.92),
        (-half_W + 1.0, 1.0),
        (0.0, 1.0),
        (half_W - 1.0, 1.0),
        (half_W - 0.35, 0.92),
        (half_W, 0.55),
    ]

    rings = []
    for y, h_scale in y_stations:
        ring = []
        for dx, z in profile_xz:
            ring.append(bm.verts.new((half_L + dx, y, z * h_scale)))
        rings.append(ring)

    n_p = len(profile_xz)
    for iy in range(len(rings) - 1):
        r0 = rings[iy]
        r1 = rings[iy + 1]
        for ip in range(n_p):
            jp = (ip + 1) % n_p
            f = bm.faces.new([r0[jp], r0[ip], r1[ip], r1[jp]])
            f.material_index = mat_idx

    f_front = bm.faces.new(rings[0])
    f_front.material_index = mat_idx
    f_back = bm.faces.new(list(reversed(rings[-1])))
    f_back.material_index = mat_idx


def add_framed_window(bm, wx, wz, win_size, half_W, y_sign, mat_idx):
    """Add a recessed 0.8x0.8 m window with wooden frame and lighter stone lintel & sill."""
    recess_y = y_sign * (half_W - 0.10)
    # Dark glass recessed 0.10 m into the wall
    add_box(bm, (wx, recess_y, wz), (win_size, 0.04, win_size), mat_idx["window"])

    # Inner wooden frame around the recessed glass
    frame_t = 0.05
    frame_d = 0.08
    fy = y_sign * (half_W - 0.07)
    add_box(bm, (wx - win_size * 0.5 + frame_t * 0.5, fy, wz), (frame_t, frame_d, win_size), mat_idx["wood"])
    add_box(bm, (wx + win_size * 0.5 - frame_t * 0.5, fy, wz), (frame_t, frame_d, win_size), mat_idx["wood"])
    add_box(bm, (wx, fy, wz + win_size * 0.5 - frame_t * 0.5), (win_size, frame_d, frame_t), mat_idx["wood"])
    add_box(bm, (wx, fy, wz - win_size * 0.5 + frame_t * 0.5), (win_size, frame_d, frame_t), mat_idx["wood"])

    # Lighter stone lintel & sill (#a39d96, 0.15 m tall, protruding 0.05 m)
    lintel_w = win_size + 0.24
    lintel_h = 0.15
    lintel_d = 0.16  # spans from recessed opening out to +0.05 m proud of wall
    ly = y_sign * (half_W + 0.05 - lintel_d * 0.5)
    add_box(bm, (wx, ly, wz + win_size * 0.5 + lintel_h * 0.5), (lintel_w, lintel_d, lintel_h), mat_idx["stone_trim"])
    add_box(bm, (wx, ly, wz - win_size * 0.5 - lintel_h * 0.5), (lintel_w, lintel_d, lintel_h), mat_idx["stone_trim"])


def add_framed_door(bm, dx, door_w, door_h, half_W, mat_idx):
    """Add a recessed 1.0x2.0 m wooden door with wooden frame and lighter stone lintel & sill."""
    y_sign = -1.0
    # Recessed wooden door panel (0.10 m into wall)
    add_box(bm, (dx, y_sign * (half_W - 0.10), door_h * 0.5), (door_w, 0.06, door_h), mat_idx["wood"])

    # Wooden frame
    frame_t = 0.06
    frame_d = 0.09
    fy = y_sign * (half_W - 0.06)
    add_box(bm, (dx - door_w * 0.5 + frame_t * 0.5, fy, door_h * 0.5), (frame_t, frame_d, door_h), mat_idx["wood"])
    add_box(bm, (dx + door_w * 0.5 - frame_t * 0.5, fy, door_h * 0.5), (frame_t, frame_d, door_h), mat_idx["wood"])
    add_box(bm, (dx, fy, door_h - frame_t * 0.5), (door_w, frame_d, frame_t), mat_idx["wood"])

    # Lighter stone lintel (0.15 m tall, protruding 0.05 m)
    lintel_w = door_w + 0.26
    lintel_h = 0.15
    lintel_d = 0.16
    ly = y_sign * (half_W + 0.05 - lintel_d * 0.5)
    add_box(bm, (dx, ly, door_h + lintel_h * 0.5), (lintel_w, lintel_d, lintel_h), mat_idx["stone_trim"])
    # Lighter stone threshold/sill at base
    add_box(bm, (dx, ly, 0.075), (lintel_w, lintel_d, 0.15), mat_idx["stone_trim"])


def build_mountain_hut():
    rng = random.Random(42)

    # Materials
    mats = {
        "wall": make_material("wall", "#8a8580", roughness=0.92),
        "stone_0": make_material("stone_0", "#7a756f", roughness=0.94),
        "stone_1": make_material("stone_1", "#827d77", roughness=0.93),
        "stone_3": make_material("stone_3", "#948f89", roughness=0.91),
        "stone_4": make_material("stone_4", "#9e9993", roughness=0.90),
        "mortar": make_material("mortar", "#66625d", roughness=0.96),
        "stone_trim": make_material("stone_trim", "#a39d96", roughness=0.88),
        "roof": make_material("roof", "#3e3f44", roughness=0.65, metallic=0.35),
        "snow": make_material("snow", "#f3f5f9", roughness=0.80),
        "wood": make_material("wood", "#5a3d28", roughness=0.85),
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

    # Main dimensions
    L = 10.0  # X: -5 to +5
    W = 6.0   # Y: -3 to +3
    H = 4.0   # Z: 0 to 4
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

    # Define front (-Y) and back (+Y) openings: (x0, x1, z0, z1)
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

    # 1. Rough stone masonry walls with staggered courses & alternating corner quoins
    build_wall_masonry(bm, rng, L, W, H, mat_idx, stone_mat_indices, front_openings, back_openings)

    # 2. Wooden gable triangles at X = -5 and X = +5
    gable_pts = [(-half_W, H), (half_W, H), (0.0, ridge_z)]
    add_prism_x(bm, -half_L, -half_L + 0.25, gable_pts, mat_idx["wood"])
    add_prism_x(bm, half_L - 0.25, half_L, gable_pts, mat_idx["wood"])

    # Horizontal timber tie-beams at the base of the gables
    add_box(bm, (-half_L - 0.04, 0.0, H + 0.12), (0.14, W + 0.16, 0.24), mat_idx["wood"])
    add_box(bm, (half_L + 0.04, 0.0, H + 0.12), (0.14, W + 0.16, 0.24), mat_idx["wood"])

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
            add_box(bm, (rx, ry, rz), (0.12, overhang + 0.15, 0.16), mat_idx["wood"], rot_matrix=rot)

    # Ridge purlin projecting slightly at gables
    add_box(bm, (0.0, 0.0, ridge_z - 0.14), (2.0 * roof_half_L - 0.1, 0.22, 0.26), mat_idx["wood"])

    # 4. Softened roof snow layer with bevelled edges, rounded overhanging eaves, and exposed metal verges
    build_soft_roof_snow(bm, roof_half_L, roof_half_W, ridge_z, eave_z, dz_roof, tan_p, cos_p, mat_idx["snow"])

    # 5. Recessed front door & windows + back windows with lighter stone lintels and sills
    add_framed_door(bm, 0.0, door_w, door_h, half_W, mat_idx)
    for wx in front_win_xs:
        add_framed_window(bm, wx, win_z, win_size, half_W, -1.0, mat_idx)
    for wx in back_win_xs:
        add_framed_window(bm, wx, win_z, win_size, half_W, 1.0, mat_idx)

    # 6. Short stone chimney: 0.6 m x 0.6 m x 1.2 m tall above roof
    chim_x = -1.6
    chim_y = -0.9
    roof_z_at_chim = ridge_z + dz_roof + 0.30 - abs(chim_y) * tan_p
    chim_top_z = roof_z_at_chim + 1.2
    chim_base_z = H - 0.2
    chim_h = chim_top_z - chim_base_z
    add_box(bm, (chim_x, chim_y, chim_base_z + chim_h * 0.5), (0.6, 0.6, chim_h), mat_idx["wall"])
    # Stone cap on chimney
    add_box(bm, (chim_x, chim_y, chim_top_z + 0.06), (0.76, 0.76, 0.12), mat_idx["stone_trim"])

    # 7. Single antenna mast: 0.1 m thick and 5.0 m tall, #707070, bracketed to the chimney
    ant_x = chim_x - 0.44
    ant_y = chim_y
    ant_base_z = roof_z_at_chim - 0.25
    ant_h = 5.0
    add_cylinder(bm, (ant_x, ant_y, ant_base_z), radius=0.05, height=ant_h, segments=8, mat_idx=mat_idx["metal"])
    # One 0.6 m crossbar 1.0 m below the top
    add_box(bm, (ant_x, ant_y, ant_base_z + ant_h - 1.0), (0.60, 0.04, 0.04), mat_idx["metal"])
    # 2 small mounting brackets fixing the mast to the chimney
    add_box(bm, (ant_x + 0.16, ant_y, roof_z_at_chim + 0.35), (0.34, 0.06, 0.06), mat_idx["metal"])
    add_box(bm, (ant_x + 0.16, ant_y, roof_z_at_chim + 0.90), (0.34, 0.06, 0.06), mat_idx["metal"])

    # 8. Sloping snow drift wedge against the +X end wall
    build_snow_drift(bm, half_L, half_W, mat_idx["snow"])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new("mountain_hut_0")
    bm.to_mesh(mesh)
    bm.free()

    for name in mat_names:
        mesh.materials.append(mats[name])

    # Flat shading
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

    # Compute dimensions and triangle count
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
