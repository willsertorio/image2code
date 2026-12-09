import argparse
import math
import os
import sys

import bpy
import bmesh
from mathutils import Matrix, Vector


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = argv[1:]
    parser = argparse.ArgumentParser(description="Build alpine village house and church asset.")
    parser.add_argument("--tex", default="", help="Texture directory (unused).")
    parser.add_argument("--out", required=True, help="Output GLB file path.")
    return parser.parse_args(argv)


def srgb_to_linear(c):
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str):
    h = hex_str.lstrip("#")
    r = srgb_to_linear(int(h[0:2], 16) / 255.0)
    g = srgb_to_linear(int(h[2:4], 16) / 255.0)
    b = srgb_to_linear(int(h[4:6], 16) / 255.0)
    return (r, g, b, 1.0)


def make_material(name, hex_color, roughness=0.85):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(hex_color)
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def add_box(bm, cx, cy, cz, sx, sy, sz, mat_idx):
    """Add an axis-aligned box centred at (cx, cy, cz) with size (sx, sy, sz)."""
    mat = Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((sx, sy, sz, 1.0))
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = set(res["verts"])
    for f in bm.faces:
        if all(v in verts for v in f.verts):
            f.material_index = mat_idx


def add_prism_y(bm, profile_xz, y0, y1, mat_idx):
    """Extrude a 2D (x, z) polygon along Y from y0 to y1."""
    n = len(profile_xz)
    v_front = [bm.verts.new((x, y0, z)) for (x, z) in profile_xz]
    v_back = [bm.verts.new((x, y1, z)) for (x, z) in profile_xz]

    faces = []
    faces.append(bm.faces.new(v_front))
    faces.append(bm.faces.new(list(reversed(v_back))))
    for i in range(n):
        j = (i + 1) % n
        faces.append(bm.faces.new([v_front[i], v_front[j], v_back[j], v_back[i]]))

    for f in faces:
        f.material_index = mat_idx


def add_prism_x(bm, profile_yz, x0, x1, mat_idx):
    """Extrude a 2D (y, z) polygon along X from x0 to x1."""
    n = len(profile_yz)
    v_left = [bm.verts.new((x0, y, z)) for (y, z) in profile_yz]
    v_right = [bm.verts.new((x1, y, z)) for (y, z) in profile_yz]

    faces = []
    faces.append(bm.faces.new(v_left))
    faces.append(bm.faces.new(list(reversed(v_right))))
    for i in range(n):
        j = (i + 1) % n
        faces.append(bm.faces.new([v_left[i], v_left[j], v_right[j], v_right[i]]))

    for f in faces:
        f.material_index = mat_idx


def add_pyramid(bm, cx, cy, z0, z1, sx, sy, mat_idx):
    """Add a four-sided pyramid with rectangular base (sx, sy) at z0 and apex at z1."""
    hx, hy = sx / 2.0, sy / 2.0
    v0 = bm.verts.new((cx - hx, cy - hy, z0))
    v1 = bm.verts.new((cx + hx, cy - hy, z0))
    v2 = bm.verts.new((cx + hx, cy + hy, z0))
    v3 = bm.verts.new((cx - hx, cy + hy, z0))
    vt = bm.verts.new((cx, cy, z1))
    faces = [
        bm.faces.new([v0, v3, v2, v1]),
        bm.faces.new([v0, v1, vt]),
        bm.faces.new([v1, v2, vt]),
        bm.faces.new([v2, v3, vt]),
        bm.faces.new([v3, v0, vt]),
    ]
    for f in faces:
        f.material_index = mat_idx


def add_window(bm, x, y, z, normal_axis, sign, mat_window, mat_frame, mat_shutter):
    """Add a 1.0 m x 1.2 m window with frame, mullions, sill, and green shutters."""
    w = 1.0
    h = 1.2
    frame_t = 0.06
    depth = 0.08
    shutter_w = 0.46
    shutter_t = 0.04
    out = sign * 0.04

    if normal_axis == "Y":
        add_box(bm, x, y + sign * 0.02, z, w - 2 * frame_t, 0.04, h - 2 * frame_t, mat_window)
        add_box(bm, x, y + out, z + h / 2 - frame_t / 2, w, depth, frame_t, mat_frame)
        add_box(bm, x, y + out, z - h / 2 + frame_t / 2, w + 0.08, depth + 0.04, frame_t, mat_frame)
        add_box(bm, x - w / 2 + frame_t / 2, y + out, z, frame_t, depth, h, mat_frame)
        add_box(bm, x + w / 2 - frame_t / 2, y + out, z, frame_t, depth, h, mat_frame)
        add_box(bm, x, y + out * 0.85, z, 0.035, 0.04, h - 2 * frame_t, mat_frame)
        add_box(bm, x, y + out * 0.85, z + 0.1, w - 2 * frame_t, 0.04, 0.035, mat_frame)
        add_box(bm, x - w / 2 - shutter_w / 2 - 0.02, y + sign * 0.055, z, shutter_w, shutter_t, h, mat_shutter)
        add_box(bm, x + w / 2 + shutter_w / 2 + 0.02, y + sign * 0.055, z, shutter_w, shutter_t, h, mat_shutter)
    else:
        add_box(bm, x + sign * 0.02, y, z, 0.04, w - 2 * frame_t, h - 2 * frame_t, mat_window)
        add_box(bm, x + out, y, z + h / 2 - frame_t / 2, depth, w, frame_t, mat_frame)
        add_box(bm, x + out, y, z - h / 2 + frame_t / 2, depth + 0.04, w + 0.08, frame_t, mat_frame)
        add_box(bm, x + out, y - w / 2 + frame_t / 2, z, depth, frame_t, h, mat_frame)
        add_box(bm, x + out, y + w / 2 - frame_t / 2, z, depth, frame_t, h, mat_frame)
        add_box(bm, x + out * 0.85, y, z, 0.04, 0.035, h - 2 * frame_t, mat_frame)
        add_box(bm, x + out * 0.85, y, z + 0.1, 0.04, w - 2 * frame_t, 0.035, mat_frame)
        add_box(bm, x + sign * 0.055, y - w / 2 - shutter_w / 2 - 0.02, z, shutter_t, shutter_w, h, mat_shutter)
        add_box(bm, x + sign * 0.055, y + w / 2 + shutter_w / 2 + 0.02, z, shutter_t, shutter_w, h, mat_shutter)


def add_small_window(bm, x, y, z, w, h, sign, mat_window, mat_frame):
    """Small attic gable window on a Y-facing wall."""
    ft = 0.05
    out = sign * 0.04
    add_box(bm, x, y + sign * 0.02, z, w - 2 * ft, 0.04, h - 2 * ft, mat_window)
    add_box(bm, x, y + out, z + h / 2 - ft / 2, w, 0.07, ft, mat_frame)
    add_box(bm, x, y + out, z - h / 2 + ft / 2, w + 0.06, 0.09, ft, mat_frame)
    add_box(bm, x - w / 2 + ft / 2, y + out, z, ft, 0.07, h, mat_frame)
    add_box(bm, x + w / 2 - ft / 2, y + out, z, ft, 0.07, h, mat_frame)


def add_arched_window_x(bm, x_wall, cy, z_bot, w, h, sign, mat_window, mat_frame, segs=4):
    """Add an arched window on an X-facing wall (church long sides)."""
    r = w / 2.0
    z_arch = z_bot + h - r

    # Outer frame arch
    fw = w + 0.14
    fr = fw / 2.0
    frame_prof = [(cy - fr, z_bot - 0.06), (cy + fr, z_bot - 0.06)]
    for i in range(segs + 1):
        ang = math.pi * i / segs
        frame_prof.append((cy + fr * math.cos(ang), z_arch + fr * math.sin(ang)))
    x0 = x_wall if sign > 0 else x_wall - 0.05
    x1 = x_wall + 0.05 if sign > 0 else x_wall
    add_prism_x(bm, frame_prof, x0, x1, mat_frame)

    # Inner dark glass arch
    glass_prof = [(cy - r, z_bot), (cy + r, z_bot)]
    for i in range(segs + 1):
        ang = math.pi * i / segs
        glass_prof.append((cy + r * math.cos(ang), z_arch + r * math.sin(ang)))
    gx0 = x_wall + 0.02 if sign > 0 else x_wall - 0.07
    gx1 = x_wall + 0.07 if sign > 0 else x_wall - 0.02
    add_prism_x(bm, glass_prof, gx0, gx1, mat_window)

    # Stone sill
    add_box(bm, x_wall + sign * 0.06, cy, z_bot - 0.08, 0.14, w + 0.24, 0.10, mat_frame)


def build_house_part(bm, mats, ox, oy):
    """Build the alpine village house centred at (ox, oy, 0)."""
    w_x = 9.0
    d_y = 7.0
    h_ground = 3.0
    h_upper = 3.0
    hw = w_x / 2.0  # 4.5
    hd = d_y / 2.0  # 3.5

    # 1. Ground floor plinth (0.3 m grey plinth) + white plaster walls
    add_box(bm, ox, oy, 0.15, w_x + 0.12, d_y + 0.12, 0.30, mats["plinth"])
    add_box(bm, ox, oy, h_ground / 2.0, w_x, d_y, h_ground, mats["wall"])

    # 2. Horizontal beam band at the floor line (0.15 m tall, #3e2c20)
    add_box(bm, ox, oy, h_ground, w_x + 0.10, d_y + 0.10, 0.15, mats["beam"])

    # 3. Upper floor core + gable walls (25-degree roof pitch)
    pitch_rad = math.radians(25.0)
    slope = math.tan(pitch_rad)
    eave_z = h_ground + h_upper  # 6.0
    ridge_z = eave_z + hw * slope  # 8.0984

    add_box(bm, ox, oy, h_ground + h_upper / 2.0, w_x, d_y, h_upper, mats["wood0"])
    gable_profile = [(ox - hw, eave_z), (ox + hw, eave_z), (ox, ridge_z)]
    add_prism_y(bm, gable_profile, oy - hd, oy + hd, mats["wood0"])

    # Vertical wood boards on upper floor & gables: 0.2 m wide, 0.02 m proud, alternating 3 tones
    wood_cycle = [mats["wood0"], mats["wood1"], mats["wood2"]]
    board_w = 0.20
    board_t = 0.02
    n_x = int(round(w_x / board_w))
    for i in range(n_x):
        bx = ox - hw + (i + 0.5) * board_w
        z_top = ridge_z - abs(bx - ox) * slope - 0.02
        bh = z_top - h_ground
        if bh > 0.05:
            m_idx = wood_cycle[i % 3]
            # Front (-Y) and Back (+Y)
            add_box(bm, bx, oy - hd - board_t / 2.0, h_ground + bh / 2.0, board_w - 0.008, board_t, bh, m_idx)
            add_box(bm, bx, oy + hd + board_t / 2.0, h_ground + bh / 2.0, board_w - 0.008, board_t, bh, m_idx)

    n_y = int(round(d_y / board_w))
    for i in range(n_y):
        by = oy - hd + (i + 0.5) * board_w
        m_idx = wood_cycle[i % 3]
        # Left (-X) and Right (+X)
        add_box(bm, ox - hw - board_t / 2.0, by, h_ground + h_upper / 2.0, board_t, board_w - 0.008, h_upper, m_idx)
        add_box(bm, ox + hw + board_t / 2.0, by, h_ground + h_upper / 2.0, board_t, board_w - 0.008, h_upper, m_idx)

    # 4. Wide gable roof: 25-deg pitch, 1.0 m overhang, 0.25 m dark shingle fascia
    overhang = 1.0
    roof_hw = hw + overhang  # 5.5
    roof_y0 = oy - hd - overhang
    roof_y1 = oy + hd + overhang
    eave_tip_z = eave_z - overhang * slope
    roof_thick = 0.25
    dz_roof = roof_thick / math.cos(pitch_rad)

    roof_profile = [
        (ox - roof_hw, eave_tip_z),
        (ox, ridge_z),
        (ox + roof_hw, eave_tip_z),
        (ox + roof_hw, eave_tip_z + dz_roof),
        (ox, ridge_z + dz_roof),
        (ox - roof_hw, eave_tip_z + dz_roof),
    ]
    add_prism_y(bm, roof_profile, roof_y0, roof_y1, mats["roof"])

    # 5 purlins + angled brackets under front and back gable overhangs
    for px_frac in (0.0, -0.48, 0.48, -0.92, 0.92):
        px = ox + px_frac * hw
        pz = ridge_z - abs(px - ox) * slope - 0.14
        add_box(bm, px, oy, pz, 0.18, d_y + 2.0 * overhang - 0.06, 0.22, mats["beam"])
        # Brackets against front and back gable walls
        for sgn in (-1.0, 1.0):
            by = oy + sgn * (hd + 0.35)
            add_box(bm, px, by, pz - 0.22, 0.14, 0.55, 0.16, mats["beam"])
            add_box(bm, px, oy + sgn * (hd + 0.12), pz - 0.40, 0.14, 0.22, 0.30, mats["beam"])

    # 5. Snow blanket on top of roof: 0.4 m thick, 0.1 m overhang over fascia, 0.1 m bevelled edge
    snow_thick = 0.40
    dz_snow = snow_thick / math.cos(pitch_rad)
    snow_ov = 0.10
    bev = 0.10
    snow_hw = roof_hw + snow_ov
    snow_y0 = roof_y0 - snow_ov
    snow_y1 = roof_y1 + snow_ov
    sb_eave = eave_tip_z + dz_roof
    sb_ridge = ridge_z + dz_roof

    snow_profile = [
        (ox - snow_hw, sb_eave + bev),
        (ox - roof_hw, sb_eave),
        (ox, sb_ridge),
        (ox + roof_hw, sb_eave),
        (ox + snow_hw, sb_eave + bev),
        (ox + snow_hw, sb_eave + dz_snow - bev),
        (ox + snow_hw - bev, sb_eave + dz_snow),
        (ox, sb_ridge + dz_snow),
        (ox - snow_hw + bev, sb_eave + dz_snow),
        (ox - snow_hw, sb_eave + dz_snow - bev),
    ]
    add_prism_y(bm, snow_profile, snow_y0, snow_y1, mats["snow"])

    # 6. Front wooden balcony: 1.0 m deep on -Y side, full width, balusters every 0.15 m
    balc_d = 1.0
    balc_y_center = oy - hd - balc_d / 2.0
    balc_front_y = oy - hd - balc_d
    deck_t = 0.14
    add_box(bm, ox, balc_y_center, h_ground - deck_t / 2.0, w_x, balc_d, deck_t, mats["balcony"])

    # Visible corbel brackets under balcony (7 stepped brackets)
    for i in range(7):
        bx = ox - hw + 0.30 + i * (w_x - 0.60) / 6.0
        add_box(bm, bx, balc_y_center + 0.05, h_ground - deck_t - 0.10, 0.14, balc_d - 0.10, 0.20, mats["beam"])
        add_box(bm, bx, oy - hd - 0.28, h_ground - deck_t - 0.28, 0.12, 0.52, 0.18, mats["beam"])

    # Balcony railing (height 1.0 m)
    rail_h = 1.0
    rail_top_z = h_ground + rail_h
    rail_bot_z = h_ground + 0.12
    add_box(bm, ox, balc_front_y + 0.05, rail_top_z, w_x, 0.10, 0.08, mats["balcony"])
    add_box(bm, ox, balc_front_y + 0.05, rail_bot_z, w_x, 0.08, 0.08, mats["balcony"])
    for sx in (ox - hw + 0.05, ox + hw - 0.05):
        add_box(bm, sx, balc_y_center, rail_top_z, 0.10, balc_d, 0.08, mats["balcony"])
        add_box(bm, sx, balc_y_center, rail_bot_z, 0.08, balc_d, 0.08, mats["balcony"])

    # Corner & intermediate posts
    for i in range(5):
        px = ox - hw + 0.06 + i * (w_x - 0.12) / 4.0
        add_box(bm, px, balc_front_y + 0.06, h_ground + rail_h / 2.0, 0.11, 0.11, rail_h, mats["balcony"])

    # Front balusters every 0.15 m
    n_balusters = int(round((w_x - 0.30) / 0.15)) + 1
    for i in range(n_balusters):
        bx = ox - hw + 0.15 + i * (w_x - 0.30) / (n_balusters - 1)
        add_box(bm, bx, balc_front_y + 0.05, (rail_bot_z + rail_top_z) / 2.0, 0.055, 0.03, rail_top_z - rail_bot_z, mats["balcony"])

    # Side balusters every 0.15 m
    for sx in (ox - hw + 0.05, ox + hw - 0.05):
        for j in range(6):
            by = oy - hd - 0.15 - j * 0.15
            add_box(bm, sx, by, (rail_bot_z + rail_top_z) / 2.0, 0.03, 0.055, rail_top_z - rail_bot_z, mats["balcony"])

    # 7. Front door (1.1 x 2.2 m) + back door (0.9 x 2.0 m)
    # Front door
    fd_w, fd_h = 1.1, 2.2
    add_box(bm, ox, oy - hd - 0.03, fd_h / 2.0, fd_w, 0.08, fd_h, mats["balcony"])
    add_box(bm, ox, oy - hd - 0.05, fd_h + 0.04, fd_w + 0.16, 0.10, 0.08, mats["wood0"])
    add_box(bm, ox - fd_w / 2.0 - 0.04, oy - hd - 0.05, fd_h / 2.0, 0.08, 0.10, fd_h, mats["wood0"])
    add_box(bm, ox + fd_w / 2.0 + 0.04, oy - hd - 0.05, fd_h / 2.0, 0.08, 0.10, fd_h, mats["wood0"])
    add_box(bm, ox, oy - hd - 0.25, 0.075, fd_w + 0.4, 0.50, 0.15, mats["stone"])

    # Back door (0.9 x 2.0 m, #4a3526)
    bd_w, bd_h = 0.9, 2.0
    add_box(bm, ox, oy + hd + 0.03, bd_h / 2.0, bd_w, 0.08, bd_h, mats["balcony"])
    add_box(bm, ox, oy + hd + 0.05, bd_h + 0.04, bd_w + 0.16, 0.10, 0.08, mats["wood0"])
    add_box(bm, ox - bd_w / 2.0 - 0.04, oy + hd + 0.05, bd_h / 2.0, 0.08, 0.10, bd_h, mats["wood0"])
    add_box(bm, ox + bd_w / 2.0 + 0.04, oy + hd + 0.05, bd_h / 2.0, 0.08, 0.10, bd_h, mats["wood0"])
    add_box(bm, ox, oy + hd + 0.22, 0.075, bd_w + 0.36, 0.44, 0.15, mats["stone"])

    # 8. Shuttered windows (1.0 m x 1.2 m) on all 4 walls
    # Front (-Y): 2 ground, 2 upper
    add_window(bm, ox - 2.6, oy - hd, 1.65, "Y", -1.0, mats["window"], mats["balcony"], mats["shutter"])
    add_window(bm, ox + 2.6, oy - hd, 1.65, "Y", -1.0, mats["window"], mats["balcony"], mats["shutter"])
    add_window(bm, ox - 2.6, oy - hd, 4.55, "Y", -1.0, mats["window"], mats["balcony"], mats["shutter"])
    add_window(bm, ox + 2.6, oy - hd, 4.55, "Y", -1.0, mats["window"], mats["balcony"], mats["shutter"])

    # Back (+Y): 2 ground, 2 upper
    add_window(bm, ox - 2.6, oy + hd, 1.65, "Y", 1.0, mats["window"], mats["balcony"], mats["shutter"])
    add_window(bm, ox + 2.6, oy + hd, 1.65, "Y", 1.0, mats["window"], mats["balcony"], mats["shutter"])
    add_window(bm, ox - 2.6, oy + hd, 4.55, "Y", 1.0, mats["window"], mats["balcony"], mats["shutter"])
    add_window(bm, ox + 2.6, oy + hd, 4.55, "Y", 1.0, mats["window"], mats["balcony"], mats["shutter"])

    # Left (-X) and Right (+X): 1 ground, 1 upper each
    add_window(bm, ox - hw, oy, 1.65, "X", -1.0, mats["window"], mats["balcony"], mats["shutter"])
    add_window(bm, ox - hw, oy, 4.55, "X", -1.0, mats["window"], mats["balcony"], mats["shutter"])
    add_window(bm, ox + hw, oy, 1.65, "X", 1.0, mats["window"], mats["balcony"], mats["shutter"])
    add_window(bm, ox + hw, oy, 4.55, "X", 1.0, mats["window"], mats["balcony"], mats["shutter"])

    # Small attic gable windows: 2 front, 2 back (0.5 x 0.6 m)
    add_small_window(bm, ox - 0.75, oy - hd, 6.75, 0.50, 0.60, -1.0, mats["window"], mats["balcony"])
    add_small_window(bm, ox + 0.75, oy - hd, 6.75, 0.50, 0.60, -1.0, mats["window"], mats["balcony"])
    add_small_window(bm, ox - 0.75, oy + hd, 6.75, 0.50, 0.60, 1.0, mats["window"], mats["balcony"])
    add_small_window(bm, ox + 0.75, oy + hd, 6.75, 0.50, 0.60, 1.0, mats["window"], mats["balcony"])

    # 9. Stone chimney: 0.7 x 0.7 x 1.5 m above roof, #8a8580 with 0.08 m #6e6a66 course lines every 0.3 m
    chim_x = ox - 1.6
    chim_y = oy + 0.8
    roof_z_at_chim = ridge_z - abs(chim_x - ox) * slope + dz_roof + dz_snow
    chim_h = 1.5
    chim_base_z = roof_z_at_chim - 0.8
    chim_top_z = roof_z_at_chim + chim_h
    add_box(bm, chim_x, chim_y, (chim_base_z + chim_top_z) / 2.0, 0.70, 0.70, chim_top_z - chim_base_z, mats["stone"])

    # Course lines every 0.3 m
    cz = roof_z_at_chim + 0.15
    while cz < chim_top_z - 0.05:
        add_box(bm, chim_x, chim_y, cz, 0.73, 0.73, 0.08, mats["course"])
        cz += 0.30

    # Chimney cap: 0.9 x 0.9 m slab on 0.2 m posts + 0.1 m snow cap
    post_h = 0.20
    for px in (-0.26, 0.26):
        for py in (-0.26, 0.26):
            add_box(bm, chim_x + px, chim_y + py, chim_top_z + post_h / 2.0, 0.10, 0.10, post_h, mats["stone"])
    cap_z = chim_top_z + post_h + 0.04
    add_box(bm, chim_x, chim_y, cap_z, 0.90, 0.90, 0.08, mats["stone"])
    add_box(bm, chim_x, chim_y, cap_z + 0.09, 0.86, 0.86, 0.10, mats["snow"])


def build_church_part(bm, mats, ox, oy):
    """Build the alpine village church centred at (ox, oy, 0)."""
    w_x = 8.0   # width
    d_y = 12.0  # length
    h_eave = 7.0
    hw = w_x / 2.0  # 4.0
    hd = d_y / 2.0  # 6.0

    # 1. Nave: 12 m long, 8 m wide, 7 m to eaves, plastered #ece8e0 + base plinth
    add_box(bm, ox, oy, 0.25, w_x + 0.16, d_y + 0.16, 0.50, mats["plinth"])
    add_box(bm, ox, oy, h_eave / 2.0, w_x, d_y, h_eave, mats["church_wall"])

    # Gable walls (42-degree pitch)
    pitch_rad = math.radians(42.0)
    slope = math.tan(pitch_rad)
    ridge_z = h_eave + hw * slope  # ~10.60 m
    gable_profile = [(ox - hw, h_eave), (ox + hw, h_eave), (ox, ridge_z)]
    add_prism_y(bm, gable_profile, oy - hd, oy + hd, mats["church_wall"])

    # 2. Gable roof in #7a3a2c under 0.4 m snow cap leaving 0.15 m red-brown edge visible
    ov_x = 0.45
    ov_y = 0.45
    roof_hw = hw + ov_x
    roof_y0 = oy - hd - ov_y
    roof_y1 = oy + hd + ov_y
    eave_tip_z = h_eave - ov_x * slope
    roof_thick = 0.22
    dz_roof = roof_thick / math.cos(pitch_rad)

    roof_profile = [
        (ox - roof_hw, eave_tip_z),
        (ox, ridge_z),
        (ox + roof_hw, eave_tip_z),
        (ox + roof_hw, eave_tip_z + dz_roof),
        (ox, ridge_z + dz_roof),
        (ox - roof_hw, eave_tip_z + dz_roof),
    ]
    add_prism_y(bm, roof_profile, roof_y0, roof_y1, mats["church_roof"])

    # Snow cap: 0.4 m thick, recessed by 0.15 m so a 0.15 m red-brown roof edge is visible
    edge_reveal = 0.15
    snow_hw = roof_hw - edge_reveal
    snow_y0 = roof_y0 + edge_reveal
    snow_y1 = roof_y1 - edge_reveal
    snow_thick = 0.40
    dz_snow = snow_thick / math.cos(pitch_rad)
    sb_eave = eave_tip_z + edge_reveal * slope + dz_roof
    sb_ridge = ridge_z + dz_roof

    snow_profile = [
        (ox - snow_hw, sb_eave),
        (ox, sb_ridge),
        (ox + snow_hw, sb_eave),
        (ox + snow_hw, sb_eave + dz_snow - 0.08),
        (ox + snow_hw - 0.08, sb_eave + dz_snow),
        (ox, sb_ridge + dz_snow),
        (ox - snow_hw + 0.08, sb_eave + dz_snow),
        (ox - snow_hw, sb_eave + dz_snow - 0.08),
    ]
    add_prism_y(bm, snow_profile, snow_y0, snow_y1, mats["snow"])

    # 3. Three arched windows per long side (-X and +X), 0.8 m x 2.0 m, #2a2a2e
    for wy in (oy - 3.6, oy, oy + 3.6):
        add_arched_window_x(bm, ox - hw, wy, 2.2, 0.80, 2.00, -1.0, mats["window"], mats["stone"])
        add_arched_window_x(bm, ox + hw, wy, 2.2, 0.80, 2.00, 1.0, mats["window"], mats["stone"])

    # 4. Entrance door on front (-Y) gable with small snow-covered porch roof
    door_w, door_h = 1.4, 2.5
    add_box(bm, ox, oy - hd - 0.03, door_h / 2.0, door_w, 0.08, door_h, mats["balcony"])
    add_box(bm, ox, oy - hd - 0.05, door_h + 0.06, door_w + 0.20, 0.12, 0.12, mats["stone"])
    add_box(bm, ox - door_w / 2.0 - 0.06, oy - hd - 0.05, door_h / 2.0, 0.12, 0.12, door_h, mats["stone"])
    add_box(bm, ox + door_w / 2.0 + 0.06, oy - hd - 0.05, door_h / 2.0, 0.12, 0.12, door_h, mats["stone"])
    add_box(bm, ox, oy - hd - 0.35, 0.10, door_w + 0.70, 0.70, 0.20, mats["plinth"])

    # Porch canopy (gable rooflet with wooden brackets + snow cap)
    p_hw = 1.35
    p_d = 1.25
    p_eave_z = 2.85
    p_ridge_z = 3.55
    p_y0 = oy - hd - p_d
    p_y1 = oy - hd
    porch_prof = [
        (ox - p_hw, p_eave_z),
        (ox, p_ridge_z),
        (ox + p_hw, p_eave_z),
        (ox + p_hw, p_eave_z + 0.12),
        (ox, p_ridge_z + 0.12),
        (ox - p_hw, p_eave_z + 0.12),
    ]
    add_prism_y(bm, porch_prof, p_y0, p_y1, mats["church_roof"])
    porch_snow = [
        (ox - p_hw + 0.06, p_eave_z + 0.12),
        (ox, p_ridge_z + 0.12),
        (ox + p_hw - 0.06, p_eave_z + 0.12),
        (ox + p_hw - 0.12, p_eave_z + 0.42),
        (ox, p_ridge_z + 0.42),
        (ox - p_hw + 0.12, p_eave_z + 0.42),
    ]
    add_prism_y(bm, porch_snow, p_y0 + 0.06, p_y1, mats["snow"])
    # Porch support brackets
    for sx in (-1.05, 1.05):
        add_box(bm, ox + sx, oy - hd - 0.55, p_eave_z - 0.10, 0.12, 1.05, 0.14, mats["beam"])
        add_box(bm, ox + sx, oy - hd - 0.25, p_eave_z - 0.35, 0.10, 0.45, 0.35, mats["beam"])

    # Small front oculus / gable window above porch
    add_small_window(bm, ox, oy - hd, 5.2, 0.70, 0.70, -1.0, mats["window"], mats["stone"])
    add_small_window(bm, ox, oy - hd, 8.0, 0.40, 0.90, -1.0, mats["window"], mats["stone"])

    # 5. Square bell tower: 4 m x 4 m, stone shaft #8a8580 to 16 m, open belfry with 1 m arched openings,
    #    6 m pointed four-sided spire #3e3f44 with snow collar at base -> 22 m total.
    tw = 4.0
    htw = tw / 2.0  # 2.0
    tx = ox
    ty = oy - hd + htw + 0.8  # near front gable, straddling ridge like reference

    # Solid stone shaft from z = 0 to 13.4 m
    shaft_top = 13.4
    belfry_top = 16.0
    add_box(bm, tx, ty, shaft_top / 2.0, tw, tw, shaft_top, mats["stone"])

    # Open belfry from 13.4 m to 16.0 m with 1.0 m wide arched openings on all 4 sides
    # 4 corner piers (each 1.5 m x 1.5 m? Wait: 4.0 m width - 1.0 m opening = 3.0 m -> 1.5 m each side)
    pier_w = (tw - 1.0) / 2.0  # 1.5 m
    open_h = 2.0  # from 13.4 to 15.4 m (arch top at 15.4, lintel 15.4 to 16.0)
    # 4 corner piers
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            add_box(
                bm,
                tx + sx * (htw - pier_w / 2.0),
                ty + sy * (htw - pier_w / 2.0),
                shaft_top + open_h / 2.0,
                pier_w,
                pier_w,
                open_h,
                mats["stone"],
            )
    # Top cornice / lintel band above openings (15.4 to 16.0 m)
    lintel_h = belfry_top - (shaft_top + open_h)
    add_box(bm, tx, ty, shaft_top + open_h + lintel_h / 2.0, tw, tw, lintel_h, mats["stone"])

    # Small arched spandrel corners inside each 1 m opening + dark bell silhouette inside
    for sx in (-0.42, 0.42):
        add_box(bm, tx + sx, ty - htw + 0.15, shaft_top + open_h - 0.12, 0.22, 0.30, 0.24, mats["stone"])
        add_box(bm, tx + sx, ty + htw - 0.15, shaft_top + open_h - 0.12, 0.22, 0.30, 0.24, mats["stone"])
    for sy in (-0.42, 0.42):
        add_box(bm, tx - htw + 0.15, ty + sy, shaft_top + open_h - 0.12, 0.30, 0.22, 0.24, mats["stone"])
        add_box(bm, tx + htw - 0.15, ty + sy, shaft_top + open_h - 0.12, 0.30, 0.22, 0.24, mats["stone"])

    # Bell hanging inside belfry
    add_pyramid(bm, tx, ty, 14.0, 14.9, 0.70, 0.70, mats["spire"])
    add_box(bm, tx, ty, 15.1, 0.16, 1.20, 0.16, mats["beam"])

    # Snow collar at base of spire (z = 16.0 m)
    add_box(bm, tx, ty, belfry_top + 0.08, tw + 0.40, tw + 0.40, 0.16, mats["spire"])
    add_pyramid(bm, tx, ty, belfry_top + 0.16, belfry_top + 0.95, tw + 0.36, tw + 0.36, mats["snow"])

    # 6 m pointed four-sided spire (#3e3f44) from z = 16.0 m to z = 22.0 m
    add_pyramid(bm, tx, ty, belfry_top + 0.16, 22.0, tw - 0.30, tw - 0.30, mats["spire"])


def build_village_house():
    mat_specs = [
        ("wall", "#e8e4dc", 0.90),
        ("plinth", "#9a968f", 0.92),
        ("wood0", "#5b4230", 0.85),
        ("wood1", "#4f3a2a", 0.85),
        ("wood2", "#66503b", 0.85),
        ("beam", "#3e2c20", 0.88),
        ("balcony", "#4a3526", 0.85),
        ("roof", "#3a3532", 0.90),
        ("snow", "#f3f5f9", 0.75),
        ("window", "#2a2a2e", 0.25),
        ("shutter", "#3f5a3a", 0.80),
        ("stone", "#8a8580", 0.90),
        ("course", "#6e6a66", 0.92),
        ("church_wall", "#ece8e0", 0.90),
        ("church_roof", "#7a3a2c", 0.88),
        ("spire", "#3e3f44", 0.80),
    ]
    materials = [make_material(name, hx, r) for (name, hx, r) in mat_specs]
    mats = {name: idx for idx, (name, _, _) in enumerate(mat_specs)}

    bm = bmesh.new()

    # Place house on -X and church on +X so the combined asset is centred near X = 0, Y = 0
    build_house_part(bm, mats, ox=-5.9, oy=0.0)
    build_church_part(bm, mats, ox=7.1, oy=0.0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        f.smooth = False

    mesh = bpy.data.meshes.new("village_house_0")
    bm.to_mesh(mesh)
    bm.free()

    for mat in materials:
        mesh.materials.append(mat)

    obj = bpy.data.objects.new("village_house_0", mesh)
    bpy.context.scene.collection.objects.link(obj)

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    return obj


def main():
    args = parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    obj = build_village_house()

    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()
    eval_mesh.calc_loop_triangles()
    tri_count = len(eval_mesh.loop_triangles)
    eval_obj.to_mesh_clear()

    bbox = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    xs = [v.x for v in bbox]
    ys = [v.y for v in bbox]
    zs = [v.z for v in bbox]
    sx = max(xs) - min(xs)
    sy = max(ys) - min(ys)
    sz = max(zs) - min(zs)
    print(f"{obj.name}: size=({sx:.2f}, {sy:.2f}, {sz:.2f}) m, tris={tri_count}")

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    bpy.ops.export_scene.gltf(
        filepath=args.out,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
    )


if __name__ == "__main__":
    main()
