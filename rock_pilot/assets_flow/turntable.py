import argparse
import math
import os
import sys
import tempfile

import bpy
import bmesh
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont


TILE_W = 448
TILE_H = 640
COLS = 4
ROWS = 2
STRIP_H = 48


def srgb_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgb(hex_str: str) -> tuple[float, float, float]:
    h = hex_str.lstrip("#")
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0
    return (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b))


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = argv[1:]
    parser = argparse.ArgumentParser(description="Render a 4x2 Cycles review sheet for a 3-variant plant GLB.")
    parser.add_argument("glb", help="Path to input GLB file")
    parser.add_argument("out", help="Path to output JPG file")
    return parser.parse_args(argv)


def find_variants() -> list[bpy.types.Object]:
    meshes = [obj for obj in bpy.data.objects if obj.type == "MESH"]
    by_idx: dict[int, bpy.types.Object] = {}
    for obj in meshes:
        for idx in (0, 1, 2):
            if obj.name.endswith(f"_{idx}"):
                by_idx[idx] = obj
                break
    if len(by_idx) == 3:
        return [by_idx[0], by_idx[1], by_idx[2]]
    if len(meshes) >= 3:
        meshes.sort(key=lambda o: o.name)
        return meshes[:3]
    raise RuntimeError(f"Expected 3 variant mesh objects (_0, _1, _2), found {len(meshes)}: {[m.name for m in meshes]}")


def world_bbox(obj: bpy.types.Object) -> tuple[Vector, Vector]:
    bpy.context.view_layer.update()
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [v.x for v in corners]
    ys = [v.y for v in corners]
    zs = [v.z for v in corners]
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def count_triangles(obj: bpy.types.Object) -> int:
    mesh = obj.data
    mesh.calc_loop_triangles()
    return len(mesh.loop_triangles)


def fix_foliage_materials() -> None:
    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        is_foliage = "foliage" in mat.name.lower()
        nt = mat.node_tree
        nodes = nt.nodes
        links = nt.links

        principled = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        if principled is None:
            continue

        alpha_in = principled.inputs.get("Alpha")
        if alpha_in is None:
            continue

        # Check if material is foliage or already has an alpha link
        has_alpha_link = alpha_in.is_linked
        if not is_foliage and not has_alpha_link:
            continue

        img_node = None
        if has_alpha_link:
            src = alpha_in.links[0].from_node
            if src.type == "TEX_IMAGE":
                img_node = src
        if img_node is None:
            base_in = principled.inputs.get("Base Color")
            if base_in and base_in.is_linked and base_in.links[0].from_node.type == "TEX_IMAGE":
                img_node = base_in.links[0].from_node
        if img_node is None:
            img_node = next((n for n in nodes if n.type == "TEX_IMAGE"), None)

        if img_node is None:
            continue

        for lk in list(alpha_in.links):
            links.remove(lk)

        math_node = nodes.new("ShaderNodeMath")
        math_node.operation = "GREATER_THAN"
        math_node.inputs[1].default_value = 0.5
        math_node.location = (img_node.location.x + 260, img_node.location.y - 120)

        links.new(img_node.outputs["Alpha"], math_node.inputs[0])
        links.new(math_node.outputs["Value"], alpha_in)


def setup_world(scene: bpy.types.Scene) -> None:
    world = bpy.data.worlds.new("ReviewWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    bg = nt.nodes.new("ShaderNodeBackground")
    r, g, b = hex_to_linear_rgb("#c9ccd0")
    bg.inputs["Color"].default_value = (r, g, b, 1.0)
    bg.inputs["Strength"].default_value = 1.0

    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def make_matte_material(name: str, hex_color: str) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    principled = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    r, g, b = hex_to_linear_rgb(hex_color)
    principled.inputs["Base Color"].default_value = (r, g, b, 1.0)
    principled.inputs["Roughness"].default_value = 1.0
    if "Specular IOR Level" in principled.inputs:
        principled.inputs["Specular IOR Level"].default_value = 0.0
    return mat


def create_ground(radius: float) -> bpy.types.Object:
    mesh = bpy.data.meshes.new("GroundDisc")
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=True, radius=radius, segments=64)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("GroundDisc", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(make_matte_material("GroundMat", "#8a8d86"))
    return obj


def create_scale_post() -> bpy.types.Object:
    mesh = bpy.data.meshes.new("ScalePost")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= 0.12
        v.co.y *= 0.12
        v.co.z = (v.co.z + 0.5) * 2.0
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("ScalePost", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(make_matte_material("ScalePostMat", "#cc2222"))
    return obj


def setup_cycles(scene: bpy.types.Scene) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 3
    scene.cycles.transparent_max_bounces = 24
    scene.render.film_transparent = False
    scene.render.threads_mode = "AUTO"

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    scene.render.resolution_x = TILE_W
    scene.render.resolution_y = TILE_H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"


def aim_object_at(obj: bpy.types.Object, target: Vector) -> None:
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def orient_sun_from_camera_left(sun_obj: bpy.types.Object, az_deg: float, elev_deg: float = 50.0) -> None:
    az = math.radians(az_deg)
    el = math.radians(elev_deg)
    # Camera is at (cos(az), sin(az), 0) looking at origin; camera left is (sin(az), -cos(az), 0)
    left = Vector((math.sin(az), -math.cos(az), 0.0))
    up = Vector((0.0, 0.0, 1.0))
    from_dir = (math.cos(el) * left + math.sin(el) * up).normalized()
    shine_dir = -from_dir
    sun_obj.rotation_euler = shine_dir.to_track_quat("-Z", "Y").to_euler()


def set_visible_variant(variants: list[bpy.types.Object], active_idx: int) -> None:
    for i, obj in enumerate(variants):
        hidden = i != active_idx
        obj.hide_render = hidden
        obj.hide_viewport = hidden


def load_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def main() -> None:
    args = parse_args()
    glb_path = os.path.abspath(args.glb)
    out_path = os.path.abspath(args.out)

    if not os.path.isfile(glb_path):
        raise FileNotFoundError(f"Input GLB not found: {glb_path}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)

    variants = find_variants()
    fix_foliage_materials()

    stats = []
    for i, obj in enumerate(variants):
        bmin, bmax = world_bbox(obj)
        height = bmax.z - bmin.z
        width = max(bmax.x - bmin.x, bmax.y - bmin.y)
        tris = count_triangles(obj)
        stats.append(
            {
                "obj": obj,
                "bmin": bmin,
                "bmax": bmax,
                "height": height,
                "width": width,
                "tris": tris,
            }
        )
        print(f"variant {i} ({obj.name}): height={height:.2f}m width={width:.2f}m tris={tris}")

    scene = bpy.context.scene
    setup_world(scene)
    setup_cycles(scene)

    max_h = max(s["height"] for s in stats)
    max_w = max(s["width"] for s in stats)
    max_dim = max(max_h, max_w, 2.0)

    create_ground(radius=max(50.0, max_dim * 12.0))
    scale_post = create_scale_post()

    sun_data = bpy.data.lights.new("ReviewSun", type="SUN")
    sun_data.energy = 3.0
    sun_obj = bpy.data.objects.new("ReviewSun", sun_data)
    scene.collection.objects.link(sun_obj)

    cam_data = bpy.data.cameras.new("ReviewCam")
    cam_obj = bpy.data.objects.new("ReviewCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    aspect = TILE_W / TILE_H
    # Common orthographic scale for all side tiles so variant sizes compare directly
    side_vert = max(max_h, 2.0) * 1.16
    side_horiz = max(max_w, 2.8) * 1.16
    side_ortho_scale = max(side_vert, side_horiz / aspect)
    side_target = Vector((0.0, 0.0, max_h * 0.48))
    side_dist = max_dim * 4.0 + 10.0

    v0 = stats[0]
    v0_cx = 0.5 * (v0["bmin"].x + v0["bmax"].x)
    v0_cy = 0.5 * (v0["bmin"].y + v0["bmax"].y)
    v0_dx = v0["bmax"].x - v0["bmin"].x
    v0_dy = v0["bmax"].y - v0["bmin"].y
    top_ortho_scale = max(v0_dy, v0_dx / aspect) * 1.12

    tiles_spec = [
        {"label": "v0 az0", "var": 0, "mode": "side", "az": 0.0},
        {"label": "v0 az90", "var": 0, "mode": "side", "az": 90.0},
        {"label": "v0 az180", "var": 0, "mode": "side", "az": 180.0},
        {"label": "v0 az270", "var": 0, "mode": "side", "az": 270.0},
        {"label": "v0 top", "var": 0, "mode": "top", "az": 0.0},
        {"label": "v1", "var": 1, "mode": "side", "az": 45.0},
        {"label": "v2", "var": 2, "mode": "side", "az": 45.0},
        {"label": "close", "var": 0, "mode": "close", "az": 30.0},
    ]

    rendered_images: list[tuple[str, Image.Image]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, spec in enumerate(tiles_spec):
            set_visible_variant(variants, spec["var"])
            mode = spec["mode"]
            az_deg = spec["az"]
            az = math.radians(az_deg)

            if mode == "side":
                el = math.radians(8.0)
                cam_dir = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
                cam_data.type = "ORTHO"
                cam_data.ortho_scale = side_ortho_scale
                cam_data.clip_start = 0.1
                cam_data.clip_end = side_dist * 4.0
                cam_obj.location = side_target + cam_dir * side_dist
                aim_object_at(cam_obj, side_target)

                # Place red scale post 1.2 m to the right of the trunk in the camera view
                right = Vector((-math.sin(az), math.cos(az), 0.0))
                scale_post.location = right * 1.2
                scale_post.hide_render = False
                scale_post.hide_viewport = False

                orient_sun_from_camera_left(sun_obj, az_deg, 50.0)

            elif mode == "top":
                cam_data.type = "ORTHO"
                cam_data.ortho_scale = top_ortho_scale
                cam_data.clip_start = 0.1
                cam_data.clip_end = max_h + 100.0
                cam_obj.location = Vector((v0_cx, v0_cy, v0["bmax"].z + 20.0))
                cam_obj.rotation_euler = (0.0, 0.0, 0.0)

                scale_post.hide_render = True
                scale_post.hide_viewport = True

                orient_sun_from_camera_left(sun_obj, 0.0, 50.0)

            elif mode == "close":
                cam_data.type = "PERSP"
                cam_data.lens = 50.0
                cam_data.sensor_width = 36.0
                cam_data.sensor_fit = "AUTO"
                cam_data.clip_start = 0.05
                cam_data.clip_end = max_dim * 20.0

                target_z = v0["bmin"].z + 0.5 * v0["height"]
                target = Vector((0.0, 0.0, target_z))
                # Frame ~0.25 of tree height vertically at the outer crown surface
                desired_span = max(0.25 * v0["height"], 0.5)
                vfov_tan = (36.0 * 0.5) / 50.0  # portrait: sensor_fit AUTO uses 36mm on vertical (longer) side
                dist_to_surface = desired_span / (2.0 * vfov_tan)
                crown_radius = 0.35 * v0["width"]
                dist = crown_radius + dist_to_surface

                cam_obj.location = target + Vector((math.cos(az), math.sin(az), 0.0)) * dist
                aim_object_at(cam_obj, target)

                scale_post.hide_render = True
                scale_post.hide_viewport = True

                orient_sun_from_camera_left(sun_obj, az_deg, 50.0)

            tile_path = os.path.join(tmpdir, f"tile_{idx}.png")
            scene.render.filepath = tile_path
            bpy.ops.render.render(write_still=True)

            with Image.open(tile_path) as im:
                rendered_images.append((spec["label"], im.convert("RGB")))

    sheet_w = COLS * TILE_W
    sheet_h = ROWS * TILE_H + STRIP_H
    sheet = Image.new("RGB", (sheet_w, sheet_h), (235, 236, 238))
    draw = ImageDraw.Draw(sheet)

    label_font = load_font(20)
    strip_font = load_font(22)

    for idx, (label, im) in enumerate(rendered_images):
        col = idx % COLS
        row = idx // COLS
        x0 = col * TILE_W
        y0 = row * TILE_H
        sheet.paste(im, (x0, y0))

        bbox = draw.textbbox((0, 0), label, font=label_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        pad_x, pad_y = 8, 4
        draw.rectangle(
            [x0 + 8, y0 + 8, x0 + 8 + tw + 2 * pad_x, y0 + 8 + th + 2 * pad_y],
            fill=(28, 30, 34),
        )
        draw.text((x0 + 8 + pad_x, y0 + 8 + pad_y - bbox[1]), label, fill=(245, 245, 245), font=label_font)

    strip_text = "   |   ".join(
        f"v{i}: H={s['height']:.2f}m  W={s['width']:.2f}m" for i, s in enumerate(stats)
    )
    sb = draw.textbbox((0, 0), strip_text, font=strip_font)
    stw = sb[2] - sb[0]
    sth = sb[3] - sb[1]
    tx = max(16, (sheet_w - stw) // 2)
    ty = ROWS * TILE_H + (STRIP_H - sth) // 2 - sb[1]
    draw.text((tx, ty), strip_text, fill=(25, 27, 30), font=strip_font)

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    sheet.save(out_path, format="JPEG", quality=90)


if __name__ == "__main__":
    main()
