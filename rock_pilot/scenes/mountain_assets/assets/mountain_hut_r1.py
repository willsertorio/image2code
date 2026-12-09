import argparse
import math
import os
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


def add_prism_x(bm, x0, x1, yz_points, mat_idx):
    """Extrude a 2D polygon in the (y, z) plane from x0 to x1."""
    v0 = [bm.verts.new((x0, y, z)) for (y, z) in yz_points]
    v1 = [bm.verts.new((x1, y, z)) for (y, z) in yz_points]
    n = len(yz_points)
    faces = []
    # End caps
    faces.append(bm.faces.new(list(reversed(v0))))
    faces.append(bm.faces.new(v1))
    # Side quads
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


def build_mountain_hut():
    # Materials
    mats = {
        "wall": make_material("wall", "#8a8580", roughness=0.92),
        "roof": make_material("roof", "#3e3f44", roughness=0.65, metallic=0.35),
        "snow": make_material("snow", "#f3f5f9", roughness=0.80),
        "wood": make_material("wood", "#5a3d28", roughness=0.85),
        "window": make_material("window", "#2a2a2e", roughness=0.20, metallic=0.1),
        "metal": make_material("metal", "#707070", roughness=0.45, metallic=0.75),
    }
    mat_names = list(mats.keys())
    mat_idx = {name: i for i, name in enumerate(mat_names)}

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
    sin_p = math.sin(pitch_rad)

    ridge_z = H + half_W * tan_p
    overhang = 0.5
    roof_half_L = half_L + overhang
    roof_half_W = half_W + overhang
    eave_z = H - overhang * tan_p

    # 1. Main stone body (10 m x 6 m x 4 m)
    add_box(bm, (0.0, 0.0, H * 0.5), (L, W, H), mat_idx["wall"])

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
            # Short rafter tail under the overhang
            ry = side * (half_W + overhang * 0.5)
            rz = H - (overhang * 0.5) * tan_p - 0.09
            rot = Matrix.Rotation(-side * pitch_rad, 3, "X")
            add_box(bm, (rx, ry, rz), (0.12, overhang + 0.15, 0.16), mat_idx["wood"], rot_matrix=rot)

    # Ridge purlin projecting slightly at gables
    add_box(bm, (0.0, 0.0, ridge_z - 0.14), (2.0 * roof_half_L - 0.1, 0.22, 0.26), mat_idx["wood"])

    # 4. White snow layer on top of roof (0.3 m thick)
    snow_thick = 0.30
    dz_snow = snow_thick / cos_p
    snow_over = 0.06
    snow_half_W = roof_half_W + snow_over
    snow_eave_z = eave_z + dz_roof - snow_over * tan_p
    snow_pts = [
        (-snow_half_W, snow_eave_z),
        (0.0, ridge_z + dz_roof),
        (snow_half_W, snow_eave_z),
        (snow_half_W, snow_eave_z + dz_snow * 0.85),
        (0.0, ridge_z + dz_roof + dz_snow),
        (-snow_half_W, snow_eave_z + dz_snow * 0.85),
    ]
    add_prism_x(bm, -roof_half_L - 0.04, roof_half_L + 0.04, snow_pts, mat_idx["snow"])

    # 5. Front wall details (-Y side, y = -3.0)
    # 1 wooden door: 1.0 m wide x 2.0 m tall, centred at x = 0.0
    door_w, door_h = 1.0, 2.0
    # Frame
    add_box(bm, (0.0, -half_W - 0.03, door_h * 0.5), (door_w + 0.14, 0.08, door_h + 0.07), mat_idx["wood"])
    # Door panel
    add_box(bm, (0.0, -half_W - 0.05, door_h * 0.5), (door_w, 0.06, door_h), mat_idx["wood"])

    # 4 small windows: 0.8 m x 0.8 m, dark #2a2a2e, set into the long front wall
    win_xs = [-3.6, -1.8, 1.8, 3.6]
    win_z = 2.1
    win_size = 0.8
    for wx in win_xs:
        # Wooden surround / frame
        add_box(bm, (wx, -half_W - 0.03, win_z), (win_size + 0.14, 0.08, win_size + 0.14), mat_idx["wood"])
        # Dark window glass slightly recessed in front of wall
        add_box(bm, (wx, -half_W - 0.06, win_z), (win_size, 0.04, win_size), mat_idx["window"])
        # Wooden sill
        add_box(bm, (wx, -half_W - 0.08, win_z - win_size * 0.5 - 0.05), (win_size + 0.22, 0.14, 0.08), mat_idx["wood"])

    # 6. Short stone chimney: 0.6 m x 0.6 m x 1.2 m tall above roof
    chim_x = -1.6
    chim_y = -0.9
    roof_z_at_chim = ridge_z + dz_roof + dz_snow - abs(chim_y) * tan_p
    chim_top_z = roof_z_at_chim + 1.2
    chim_base_z = H - 0.2  # buried cleanly inside roof
    chim_h = chim_top_z - chim_base_z
    add_box(bm, (chim_x, chim_y, chim_base_z + chim_h * 0.5), (0.6, 0.6, chim_h), mat_idx["wall"])
    # Small stone cap on chimney
    add_box(bm, (chim_x, chim_y, chim_top_z + 0.06), (0.76, 0.76, 0.12), mat_idx["wall"])

    # 7. Small antenna mast: 0.1 m thick and 5 m tall, #707070, beside the hut (-X side)
    ant_x = -half_L - 0.45
    ant_y = -1.2
    ant_h = 5.0
    add_cylinder(bm, (ant_x, ant_y, 0.0), radius=0.05, height=ant_h, segments=8, mat_idx=mat_idx["metal"])
    # Small mounting brackets to the wall and upper dipole elements
    add_box(bm, (ant_x + 0.22, ant_y, 2.5), (0.45, 0.06, 0.06), mat_idx["metal"])
    add_box(bm, (ant_x + 0.22, ant_y, 3.6), (0.45, 0.06, 0.06), mat_idx["metal"])
    add_box(bm, (ant_x, ant_y, ant_h - 0.35), (0.55, 0.04, 0.04), mat_idx["metal"])
    add_box(bm, (ant_x, ant_y, ant_h - 0.70), (0.75, 0.04, 0.04), mat_idx["metal"])

    # 8. Snow drift: 1 m tall against the +X end wall
    # Cross-section in (x, z) extruded along Y from -half_W to +half_W
    drift_pts_xz = [
        (half_L, 0.0),
        (half_L + 2.0, 0.0),
        (half_L + 1.4, 0.28),
        (half_L + 0.8, 0.68),
        (half_L + 0.3, 0.95),
        (half_L, 1.0),
    ]
    v_front = [bm.verts.new((x, -half_W, z)) for (x, z) in drift_pts_xz]
    v_back = [bm.verts.new((x, half_W, z)) for (x, z) in drift_pts_xz]
    n_d = len(drift_pts_xz)
    drift_faces = [
        bm.faces.new(v_front),
        bm.faces.new(list(reversed(v_back))),
    ]
    for i in range(n_d):
        j = (i + 1) % n_d
        drift_faces.append(bm.faces.new([v_front[j], v_front[i], v_back[i], v_back[j]]))
    for f in drift_faces:
        f.material_index = mat_idx["snow"]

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
