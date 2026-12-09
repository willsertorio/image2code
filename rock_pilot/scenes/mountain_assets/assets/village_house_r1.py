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
    parser = argparse.ArgumentParser(description="Build alpine village house asset.")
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


def add_window(bm, x, y, z, normal_axis, sign, mat_window, mat_frame, mat_shutter):
    """Add a 1.0 m x 1.2 m window with frame, mullions, sill, and green shutters."""
    w = 1.0
    h = 1.2
    frame_t = 0.06
    depth = 0.08
    shutter_w = 0.46
    shutter_t = 0.04
    out = sign * 0.03

    if normal_axis == "Y":
        # Glass
        add_box(bm, x, y + sign * 0.01, z, w - 2 * frame_t, 0.04, h - 2 * frame_t, mat_window)
        # Outer frame
        add_box(bm, x, y + out, z + h / 2 - frame_t / 2, w, depth, frame_t, mat_frame)
        add_box(bm, x, y + out, z - h / 2 + frame_t / 2, w + 0.08, depth + 0.04, frame_t, mat_frame)
        add_box(bm, x - w / 2 + frame_t / 2, y + out, z, frame_t, depth, h, mat_frame)
        add_box(bm, x + w / 2 - frame_t / 2, y + out, z, frame_t, depth, h, mat_frame)
        # Mullions
        add_box(bm, x, y + out * 0.8, z, 0.035, 0.04, h - 2 * frame_t, mat_frame)
        add_box(bm, x, y + out * 0.8, z + 0.1, w - 2 * frame_t, 0.04, 0.035, mat_frame)
        # Green shutters
        add_box(bm, x - w / 2 - shutter_w / 2 - 0.02, y + sign * 0.045, z, shutter_w, shutter_t, h, mat_shutter)
        add_box(bm, x + w / 2 + shutter_w / 2 + 0.02, y + sign * 0.045, z, shutter_w, shutter_t, h, mat_shutter)
    else:
        # Normal along X
        add_box(bm, x + sign * 0.01, y, z, 0.04, w - 2 * frame_t, h - 2 * frame_t, mat_window)
        add_box(bm, x + out, y, z + h / 2 - frame_t / 2, depth, w, frame_t, mat_frame)
        add_box(bm, x + out, y, z - h / 2 + frame_t / 2, depth + 0.04, w + 0.08, frame_t, mat_frame)
        add_box(bm, x + out, y - w / 2 + frame_t / 2, z, depth, frame_t, h, mat_frame)
        add_box(bm, x + out, y + w / 2 - frame_t / 2, z, depth, frame_t, h, mat_frame)
        add_box(bm, x + out * 0.8, y, z, 0.04, 0.035, h - 2 * frame_t, mat_frame)
        add_box(bm, x + out * 0.8, y, z + 0.1, 0.04, w - 2 * frame_t, 0.035, mat_frame)
        add_box(bm, x + sign * 0.045, y - w / 2 - shutter_w / 2 - 0.02, z, shutter_t, shutter_w, h, mat_shutter)
        add_box(bm, x + sign * 0.045, y + w / 2 + shutter_w / 2 + 0.02, z, shutter_t, shutter_w, h, mat_shutter)


def add_small_window(bm, x, y, z, sign, mat_window, mat_frame):
    """Small attic gable window (0.55 m x 0.65 m)."""
    w, h = 0.55, 0.65
    ft = 0.05
    out = sign * 0.03
    add_box(bm, x, y + sign * 0.01, z, w - 2 * ft, 0.04, h - 2 * ft, mat_window)
    add_box(bm, x, y + out, z + h / 2 - ft / 2, w, 0.07, ft, mat_frame)
    add_box(bm, x, y + out, z - h / 2 + ft / 2, w + 0.06, 0.09, ft, mat_frame)
    add_box(bm, x - w / 2 + ft / 2, y + out, z, ft, 0.07, h, mat_frame)
    add_box(bm, x + w / 2 - ft / 2, y + out, z, ft, 0.07, h, mat_frame)


def build_village_house():
    materials = [
        make_material("wall", "#e8e4dc", roughness=0.9),
        make_material("wood", "#5b4230", roughness=0.85),
        make_material("balcony", "#4a3526", roughness=0.85),
        make_material("roof", "#3a3532", roughness=0.9),
        make_material("snow", "#f3f5f9", roughness=0.75),
        make_material("window", "#2a2a2e", roughness=0.25),
        make_material("shutter", "#3f5a3a", roughness=0.8),
        make_material("stone", "#8a8580", roughness=0.9),
    ]
    (
        MAT_WALL,
        MAT_WOOD,
        MAT_BALCONY,
        MAT_ROOF,
        MAT_SNOW,
        MAT_WINDOW,
        MAT_SHUTTER,
        MAT_STONE,
    ) = range(len(materials))

    bm = bmesh.new()

    # Main dimensions
    w_x = 9.0
    d_y = 7.0
    h_ground = 3.0
    h_upper = 3.0
    hw = w_x / 2.0  # 4.5
    hd = d_y / 2.0  # 3.5

    # 1. Ground floor: 9m x 7m x 3m, white plaster
    add_box(bm, 0.0, 0.0, h_ground / 2.0, w_x, d_y, h_ground, MAT_WALL)

    # 2. Upper floor: 9m x 7m x 3m, dark weathered wood
    add_box(bm, 0.0, 0.0, h_ground + h_upper / 2.0, w_x, d_y, h_upper, MAT_WOOD)

    # 3. Gable walls above upper floor (25-degree roof pitch)
    pitch_rad = math.radians(25.0)
    slope = math.tan(pitch_rad)
    eave_z = h_ground + h_upper  # 6.0
    ridge_z = eave_z + hw * slope  # 8.0984

    gable_profile = [(-hw, eave_z), (hw, eave_z), (0.0, ridge_z)]
    add_prism_y(bm, gable_profile, -hd, hd, MAT_WOOD)

    # 4. Wide gable roof: 25-deg pitch, 1.0 m overhang on all sides
    overhang = 1.0
    roof_hw = hw + overhang  # 5.5
    roof_y0 = -hd - overhang  # -4.5
    roof_y1 = hd + overhang   # +4.5
    eave_tip_z = eave_z - overhang * slope
    roof_thick = 0.22
    dz_roof = roof_thick / math.cos(pitch_rad)

    roof_profile = [
        (-roof_hw, eave_tip_z),
        (0.0, ridge_z),
        (roof_hw, eave_tip_z),
        (roof_hw, eave_tip_z + dz_roof),
        (0.0, ridge_z + dz_roof),
        (-roof_hw, eave_tip_z + dz_roof),
    ]
    add_prism_y(bm, roof_profile, roof_y0, roof_y1, MAT_ROOF)

    # Purlin beams under the gable overhangs
    for px_frac in (0.0, -0.5, 0.5, -0.92, 0.92):
        px = px_frac * hw
        pz = ridge_z - abs(px) * slope - 0.14
        add_box(bm, px, 0.0, pz, 0.18, d_y + 2.0 * overhang - 0.12, 0.22, MAT_BALCONY)

    # 5. Snow blanket on top of roof: 0.4 m thick, slightly chamfered at eaves
    snow_thick = 0.4
    dz_snow = snow_thick / math.cos(pitch_rad)
    snow_hw = roof_hw + 0.06
    snow_y0 = roof_y0 - 0.06
    snow_y1 = roof_y1 + 0.06
    snow_base_eave = eave_tip_z + dz_roof
    snow_base_ridge = ridge_z + dz_roof

    snow_profile = [
        (-snow_hw, snow_base_eave + 0.08),
        (-roof_hw, snow_base_eave),
        (0.0, snow_base_ridge),
        (roof_hw, snow_base_eave),
        (snow_hw, snow_base_eave + 0.08),
        (snow_hw - 0.10, snow_base_eave + dz_snow),
        (0.0, snow_base_ridge + dz_snow),
        (-snow_hw + 0.10, snow_base_eave + dz_snow),
    ]
    add_prism_y(bm, snow_profile, snow_y0, snow_y1, MAT_SNOW)

    # 6. Front wooden balcony: 1.0 m deep on -Y side, full width
    balc_d = 1.0
    balc_y_center = -hd - balc_d / 2.0  # -4.0
    balc_front_y = -hd - balc_d         # -4.5
    deck_t = 0.14
    add_box(bm, 0.0, balc_y_center, h_ground - deck_t / 2.0, w_x, balc_d, deck_t, MAT_BALCONY)

    # Supporting corbel beams under balcony
    for i in range(7):
        bx = -hw + 0.3 + i * (w_x - 0.6) / 6.0
        add_box(bm, bx, balc_y_center + 0.05, h_ground - deck_t - 0.10, 0.14, balc_d - 0.1, 0.20, MAT_BALCONY)

    # Balcony railing (height 1.0 m)
    rail_h = 1.0
    rail_top_z = h_ground + rail_h
    rail_bot_z = h_ground + 0.12
    # Front top & bottom rails
    add_box(bm, 0.0, balc_front_y + 0.05, rail_top_z, w_x, 0.10, 0.08, MAT_BALCONY)
    add_box(bm, 0.0, balc_front_y + 0.05, rail_bot_z, w_x, 0.08, 0.08, MAT_BALCONY)
    # Side top & bottom rails
    for sx in (-hw + 0.05, hw - 0.05):
        add_box(bm, sx, balc_y_center, rail_top_z, 0.10, balc_d, 0.08, MAT_BALCONY)
        add_box(bm, sx, balc_y_center, rail_bot_z, 0.08, balc_d, 0.08, MAT_BALCONY)

    # Corner & intermediate posts
    for i in range(5):
        px = -hw + 0.06 + i * (w_x - 0.12) / 4.0
        add_box(bm, px, balc_front_y + 0.06, h_ground + rail_h / 2.0, 0.11, 0.11, rail_h, MAT_BALCONY)

    # Front balusters
    n_balusters = 36
    for i in range(n_balusters):
        bx = -hw + 0.20 + i * (w_x - 0.40) / (n_balusters - 1)
        add_box(bm, bx, balc_front_y + 0.05, (rail_bot_z + rail_top_z) / 2.0, 0.08, 0.03, rail_top_z - rail_bot_z, MAT_BALCONY)

    # Side balusters
    for sx in (-hw + 0.05, hw - 0.05):
        for j in range(4):
            by = -hd - 0.18 - j * 0.22
            add_box(bm, sx, by, (rail_bot_z + rail_top_z) / 2.0, 0.03, 0.08, rail_top_z - rail_bot_z, MAT_BALCONY)

    # 7. Front door (1 door, #4a3526) + stone step
    door_w, door_h = 1.1, 2.2
    add_box(bm, 0.0, -hd - 0.03, door_h / 2.0, door_w, 0.08, door_h, MAT_BALCONY)
    # Door frame
    add_box(bm, 0.0, -hd - 0.05, door_h + 0.04, door_w + 0.16, 0.10, 0.08, MAT_WOOD)
    add_box(bm, -door_w / 2.0 - 0.04, -hd - 0.05, door_h / 2.0, 0.08, 0.10, door_h, MAT_WOOD)
    add_box(bm, door_w / 2.0 + 0.04, -hd - 0.05, door_h / 2.0, 0.08, 0.10, door_h, MAT_WOOD)
    # Stone doorstep
    add_box(bm, 0.0, -hd - 0.25, 0.075, door_w + 0.4, 0.50, 0.15, MAT_STONE)

    # 8. Six shuttered windows (1.0 m x 1.2 m)
    # Front ground floor (2)
    add_window(bm, -2.6, -hd, 1.65, "Y", -1.0, MAT_WINDOW, MAT_BALCONY, MAT_SHUTTER)
    add_window(bm, 2.6, -hd, 1.65, "Y", -1.0, MAT_WINDOW, MAT_BALCONY, MAT_SHUTTER)
    # Front upper floor (2)
    add_window(bm, -2.6, -hd, 4.55, "Y", -1.0, MAT_WINDOW, MAT_BALCONY, MAT_SHUTTER)
    add_window(bm, 2.6, -hd, 4.55, "Y", -1.0, MAT_WINDOW, MAT_BALCONY, MAT_SHUTTER)
    # Left (-X) and right (+X) ground floor (2)
    add_window(bm, -hw, 0.0, 1.65, "X", -1.0, MAT_WINDOW, MAT_BALCONY, MAT_SHUTTER)
    add_window(bm, hw, 0.0, 1.65, "X", 1.0, MAT_WINDOW, MAT_BALCONY, MAT_SHUTTER)

    # Two small attic gable windows on the front
    add_small_window(bm, -0.75, -hd, 6.75, -1.0, MAT_WINDOW, MAT_BALCONY)
    add_small_window(bm, 0.75, -hd, 6.75, -1.0, MAT_WINDOW, MAT_BALCONY)

    # 9. Stone chimney: 0.7 m x 0.7 m x 1.5 m above roof
    chim_x = -1.6
    chim_y = 0.8
    roof_z_at_chim = ridge_z - abs(chim_x) * slope + dz_roof + dz_snow
    chim_h = 1.5
    chim_base_z = roof_z_at_chim - 0.8
    chim_top_z = roof_z_at_chim + chim_h
    add_box(bm, chim_x, chim_y, (chim_base_z + chim_top_z) / 2.0, 0.7, 0.7, chim_top_z - chim_base_z, MAT_STONE)
    # Chimney cap + small snow layer
    add_box(bm, chim_x, chim_y, chim_top_z + 0.04, 0.82, 0.82, 0.08, MAT_STONE)
    add_box(bm, chim_x, chim_y, chim_top_z + 0.13, 0.78, 0.78, 0.10, MAT_SNOW)

    # Ensure consistent normals and flat shading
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

    # Compute extents and triangle count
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
