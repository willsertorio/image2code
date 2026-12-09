import argparse
import math
import os
import re
import sys
import tempfile

import bpy
import numpy as np
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont


TILE_W = 560
TILE_H = 420
COLS = 4
ROWS = 2
STRIP_H = 38


def parse_args():
    argv = sys.argv[1:]
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    parser = argparse.ArgumentParser(
        description="Render an 8-tile Cycles review sheet for a solid GLB asset."
    )
    parser.add_argument("glb", help="Path to input .glb asset")
    parser.add_argument("out", help="Path to output .jpg review sheet")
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


def sort_variant_key(obj):
    m = re.match(r"^(.*)_(\d+)$", obj.name)
    if m:
        return (0, int(m.group(2)), m.group(1))
    return (1, 0, obj.name)


def ensure_vertex_color_material(obj):
    mesh = obj.data
    color_attrs = getattr(mesh, "color_attributes", None)
    if not color_attrs or len(color_attrs) == 0:
        return

    attr_name = None
    if "Col" in color_attrs:
        attr_name = "Col"
    elif getattr(color_attrs, "active_color", None) is not None:
        attr_name = color_attrs.active_color.name
    else:
        attr_name = color_attrs[0].name

    if not mesh.materials:
        mat = bpy.data.materials.new(name=f"{obj.name}_vcol")
        mat.use_nodes = True
        mesh.materials.append(mat)

    for mat in mesh.materials:
        if mat is None:
            continue
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = None
        for node in nt.nodes:
            if node.type == "BSDF_PRINCIPLED":
                bsdf = node
                break
        if bsdf is None:
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
            if out is None:
                out = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        base_in = bsdf.inputs.get("Base Color")
        if base_in is not None and not base_in.is_linked:
            vcol = nt.nodes.new("ShaderNodeVertexColor")
            vcol.layer_name = attr_name
            nt.links.new(vcol.outputs["Color"], base_in)


def get_mesh_stats(obj):
    mesh = obj.data
    mesh.calc_loop_triangles()
    tri_count = len(mesh.loop_triangles)

    n_verts = len(mesh.vertices)
    if n_verts == 0:
        raise RuntimeError(f"Mesh object '{obj.name}' has no vertices.")

    coords = np.empty(n_verts * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", coords)
    coords = coords.reshape((n_verts, 3))

    mat = np.array(obj.matrix_world, dtype=np.float64)
    world_coords = coords @ mat[:3, :3].T + mat[:3, 3]

    min_pt = world_coords.min(axis=0)
    max_pt = world_coords.max(axis=0)
    extent = max_pt - min_pt
    center = (min_pt + max_pt) * 0.5

    highest_idx = int(np.argmax(world_coords[:, 2]))
    highest_pt = Vector(world_coords[highest_idx].tolist())

    corners = [
        Vector((x, y, z))
        for x in (min_pt[0], max_pt[0])
        for y in (min_pt[1], max_pt[1])
        for z in (min_pt[2], max_pt[2])
    ]

    return {
        "name": obj.name,
        "tris": tri_count,
        "min": Vector(min_pt.tolist()),
        "max": Vector(max_pt.tolist()),
        "extent": Vector(extent.tolist()),
        "center": Vector(center.tolist()),
        "highest": highest_pt,
        "corners": corners,
    }


def setup_cycles(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 3
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 3

    scene.render.threads_mode = "AUTO"
    scene.render.resolution_x = TILE_W
    scene.render.resolution_y = TILE_H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def setup_world(scene):
    world = bpy.data.worlds.new("ReviewWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = hex_to_linear_rgba("#b8c2d2")
    bg.inputs["Strength"].default_value = 0.8
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def setup_sun(scene):
    light_data = bpy.data.lights.new(name="KeySun", type="SUN")
    light_data.energy = 4.0
    light_data.angle = math.radians(2.0)
    light_obj = bpy.data.objects.new(name="KeySun", object_data=light_data)
    scene.collection.objects.link(light_obj)

    az = math.radians(50.0)
    el = math.radians(32.0)
    # Front is -Y, left is -X; 50 deg left of -Y is (-sin(50), -cos(50))
    from_sun = Vector(
        (
            -math.sin(az) * math.cos(el),
            -math.cos(az) * math.cos(el),
            math.sin(el),
        )
    ).normalized()
    light_obj.rotation_euler = (-from_sun).to_track_quat("-Z", "Y").to_euler()
    return light_obj


def setup_ground(scene, max_extent):
    size = max(200.0, max_extent * 40.0)
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0.0, 0.0, 0.0))
    ground = bpy.context.active_object
    ground.name = "ReviewGround"

    mat = bpy.data.materials.new(name="GroundMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba("#dfe3e8")
    bsdf.inputs["Roughness"].default_value = 1.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.0
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = 0.0
    ground.data.materials.append(mat)
    return ground


def create_camera(scene):
    cam_data = bpy.data.cameras.new(name="ReviewCam")
    cam_obj = bpy.data.objects.new(name="ReviewCam", object_data=cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def camera_basis(cam_dir, is_top=False):
    # cam_dir points from target toward camera
    forward = (-cam_dir).normalized()
    if is_top:
        right = Vector((1.0, 0.0, 0.0))
        up = Vector((0.0, 1.0, 0.0))
    else:
        world_up = Vector((0.0, 0.0, 1.0))
        right = forward.cross(world_up).normalized()
        up = right.cross(forward).normalized()
    return right, up, forward


def set_ortho_camera(cam_obj, stats, cam_dir, is_top=False, margin=1.12):
    cam = cam_obj.data
    cam.type = "ORTHO"
    cam.sensor_fit = "HORIZONTAL"

    max_ext = max(stats["extent"].x, stats["extent"].y, stats["extent"].z, 1.0)
    cam.clip_start = max(0.01, max_ext * 0.001)
    cam.clip_end = max(100.0, max_ext * 30.0)

    right, up, forward = camera_basis(cam_dir, is_top=is_top)
    center = stats["center"]

    us = [(c - center).dot(right) for c in stats["corners"]]
    vs = [(c - center).dot(up) for c in stats["corners"]]
    u_mid = 0.5 * (min(us) + max(us))
    v_mid = 0.5 * (min(vs) + max(vs))
    width_proj = max(us) - min(us)
    height_proj = max(vs) - min(vs)

    target = center + right * u_mid + up * v_mid
    aspect = TILE_W / TILE_H
    cam.ortho_scale = max(width_proj * margin, height_proj * aspect * margin, 0.1)

    dist = max_ext * 5.0
    cam_obj.location = target + cam_dir.normalized() * dist
    if is_top:
        cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    else:
        cam_obj.rotation_euler = forward.to_track_quat("-Z", "Y").to_euler()


def set_persp_camera_fit(cam_obj, stats, cam_dir, fov_deg=35.0, margin=1.14):
    cam = cam_obj.data
    cam.type = "PERSP"
    cam.sensor_fit = "HORIZONTAL"
    cam.lens_unit = "FOV"
    hfov = math.radians(fov_deg)
    cam.angle = hfov

    aspect = TILE_W / TILE_H
    tan_h = math.tan(hfov * 0.5)
    tan_v = tan_h / aspect

    max_ext = max(stats["extent"].x, stats["extent"].y, stats["extent"].z, 1.0)
    cam.clip_start = max(0.01, max_ext * 0.001)
    cam.clip_end = max(100.0, max_ext * 30.0)

    right, up, forward = camera_basis(cam_dir, is_top=False)
    cam_dir_n = cam_dir.normalized()
    target = stats["center"]

    dist = max_ext * 0.5
    for c in stats["corners"]:
        rel = c - target
        u = abs(rel.dot(right))
        v = abs(rel.dot(up))
        w = rel.dot(cam_dir_n)
        d_req = max(w + (u * margin) / tan_h, w + (v * margin) / tan_v)
        if d_req > dist:
            dist = d_req

    cam_obj.location = target + cam_dir_n * dist
    cam_obj.rotation_euler = forward.to_track_quat("-Z", "Y").to_euler()


def set_persp_camera_close(cam_obj, stats, cam_dir, fov_deg=35.0):
    cam = cam_obj.data
    cam.type = "PERSP"
    cam.sensor_fit = "HORIZONTAL"
    cam.lens_unit = "FOV"
    hfov = math.radians(fov_deg)
    cam.angle = hfov

    max_ext = max(stats["extent"].x, stats["extent"].y, stats["extent"].z, 1.0)
    cam.clip_start = max(0.01, max_ext * 0.001)
    cam.clip_end = max(100.0, max_ext * 30.0)

    _, _, forward = camera_basis(cam_dir, is_top=False)
    cam_dir_n = cam_dir.normalized()

    target = stats["highest"]
    frame_width = max(stats["extent"].x / 3.0, 0.5)
    dist = (frame_width * 0.5) / math.tan(hfov * 0.5)

    cam_obj.location = target + cam_dir_n * dist
    cam_obj.rotation_euler = forward.to_track_quat("-Z", "Y").to_euler()


def set_visible_variant(variants, active_idx):
    for i, obj in enumerate(variants):
        hide = i != active_idx
        obj.hide_render = hide
        obj.hide_viewport = hide


def load_font(size):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def assemble_sheet(tile_paths, labels, stats_list, out_path):
    sheet_w = TILE_W * COLS
    sheet_h = TILE_H * ROWS + STRIP_H
    sheet = Image.new("RGB", (sheet_w, sheet_h), (28, 30, 34))
    draw = ImageDraw.Draw(sheet)

    label_font = load_font(18)
    strip_font = load_font(16)

    for idx, (path, label) in enumerate(zip(tile_paths, labels)):
        col = idx % COLS
        row = idx // COLS
        x0 = col * TILE_W
        y0 = row * TILE_H
        with Image.open(path) as img:
            sheet.paste(img.convert("RGB"), (x0, y0))

        bbox = draw.textbbox((0, 0), label, font=label_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        pad_x, pad_y = 8, 4
        draw.rectangle(
            [x0 + 8, y0 + 8, x0 + 8 + tw + pad_x * 2, y0 + 8 + th + pad_y * 2],
            fill=(20, 22, 26),
        )
        draw.text(
            (x0 + 8 + pad_x, y0 + 8 + pad_y - bbox[1]),
            label,
            fill=(245, 247, 250),
            font=label_font,
        )

    parts = []
    for st in stats_list:
        ext = st["extent"]
        parts.append(
            f"{st['name']}: {ext.x:.1f} x {ext.y:.1f} x {ext.z:.1f} m, {st['tris']:,} tris"
        )
    strip_text = "   |   ".join(parts)
    tb = draw.textbbox((0, 0), strip_text, font=strip_font)
    th = tb[3] - tb[1]
    ty = TILE_H * ROWS + (STRIP_H - th) // 2 - tb[1]
    draw.text((14, ty), strip_text, fill=(235, 238, 242), font=strip_font)

    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    sheet.save(out_path, format="JPEG", quality=90)


def main():
    args = parse_args()
    if not os.path.isfile(args.glb):
        raise FileNotFoundError(f"Input GLB not found: {args.glb}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    bpy.ops.import_scene.gltf(filepath=os.path.abspath(args.glb))
    bpy.context.view_layer.update()

    variants = [o for o in scene.objects if o.type == "MESH"]
    if not variants:
        raise RuntimeError(f"No mesh objects found in {args.glb}")
    variants.sort(key=sort_variant_key)

    stats_list = []
    for obj in variants:
        ensure_vertex_color_material(obj)
        st = get_mesh_stats(obj)
        stats_list.append(st)
        ext = st["extent"]
        print(
            f"{st['name']}: extent=({ext.x:.2f}, {ext.y:.2f}, {ext.z:.2f}) m, tris={st['tris']}"
        )

    max_extent = max(
        max(st["extent"].x, st["extent"].y, st["extent"].z) for st in stats_list
    )

    setup_cycles(scene)
    setup_world(scene)
    setup_sun(scene)
    setup_ground(scene, max_extent)
    cam_obj = create_camera(scene)

    el6 = math.radians(6.0)
    el15 = math.radians(15.0)
    el20 = math.radians(20.0)
    el35 = math.radians(35.0)
    az45 = math.radians(45.0)

    v0_stats = stats_list[0]
    has_v1 = len(variants) > 1

    tile_specs = [
        ("front", 0, "ortho", Vector((0.0, -math.cos(el6), math.sin(el6))), False),
        ("right", 0, "ortho", Vector((math.cos(el6), 0.0, math.sin(el6))), False),
        ("back", 0, "ortho", Vector((0.0, math.cos(el6), math.sin(el6))), False),
        ("left", 0, "ortho", Vector((-math.cos(el6), 0.0, math.sin(el6))), False),
        ("top", 0, "ortho", Vector((0.0, 0.0, 1.0)), True),
        (
            "three-quarter",
            0,
            "persp",
            Vector(
                (
                    -math.sin(az45) * math.cos(el35),
                    -math.cos(az45) * math.cos(el35),
                    math.sin(el35),
                )
            ),
            False,
        ),
        ("close", 0, "close", Vector((0.0, -math.cos(el15), math.sin(el15))), False),
    ]

    if has_v1:
        tile_specs.append(
            ("variant 1", 1, "ortho", Vector((0.0, -math.cos(el6), math.sin(el6))), False)
        )
    else:
        tile_specs.append(
            (
                "front-right",
                0,
                "persp",
                Vector(
                    (
                        math.sin(az45) * math.cos(el20),
                        -math.cos(az45) * math.cos(el20),
                        math.sin(el20),
                    )
                ),
                False,
            )
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        tile_paths = []
        labels = []
        for idx, (label, var_idx, mode, cam_dir, is_top) in enumerate(tile_specs):
            set_visible_variant(variants, var_idx)
            st = stats_list[var_idx]
            if mode == "ortho":
                set_ortho_camera(cam_obj, st, cam_dir, is_top=is_top)
            elif mode == "persp":
                set_persp_camera_fit(cam_obj, st, cam_dir, fov_deg=35.0)
            elif mode == "close":
                set_persp_camera_close(cam_obj, st, cam_dir, fov_deg=35.0)

            tile_path = os.path.join(tmpdir, f"tile_{idx}.png")
            scene.render.filepath = tile_path
            bpy.ops.render.render(write_still=True)
            tile_paths.append(tile_path)
            labels.append(label)

        assemble_sheet(tile_paths, labels, stats_list, args.out)


if __name__ == "__main__":
    main()
