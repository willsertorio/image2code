import math
import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Vector


def parse_args():
    argv = sys.argv
    if "--" in argv:
        args = argv[argv.index("--") + 1 :]
    else:
        args = argv[1:]
    if len(args) != 3:
        print(
            "Usage: <blender python> card_render.py <file.gltf> <out dir> <name>",
            file=sys.stderr,
        )
        sys.exit(2)
    return Path(args[0]).resolve(), Path(args[1]).resolve(), args[2]


def setup_scene():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = False
    scene.cycles.transparent_max_bounces = 32
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    scene.render.resolution_percentage = 100

    # Soft overcast world lighting
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    world = scene.world
    world.use_nodes = True
    nt = world.node_tree
    bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None)
    if bg is None:
        nt.nodes.clear()
        bg = nt.nodes.new("ShaderNodeBackground")
        out = nt.nodes.new("ShaderNodeOutputWorld")
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1.0

    # Sun from 45 deg elevation, front-left (camera is at -Y looking +Y)
    sun_data = bpy.data.lights.new("Sun", type="SUN")
    sun_data.energy = 2.0
    sun_data.angle = math.radians(30.0)
    sun_obj = bpy.data.objects.new("Sun", sun_data)
    scene.collection.objects.link(sun_obj)
    # Direction rays travel: from (-0.5, -0.5, +0.7071) toward origin
    sun_dir = Vector((0.5, 0.5, -math.sqrt(0.5))).normalized()
    sun_obj.rotation_euler = sun_dir.to_track_quat("-Z", "Y").to_euler()

    # Orthographic camera looking horizontally along +Y from -Y side
    cam_data = bpy.data.cameras.new("CardCam")
    cam_data.type = "ORTHO"
    cam_obj = bpy.data.objects.new("CardCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.rotation_euler = Euler((math.radians(90.0), 0.0, 0.0), "XYZ")
    scene.camera = cam_obj

    return scene, cam_obj


def world_bbox(obj):
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [v.x for v in corners]
    ys = [v.y for v in corners]
    zs = [v.z for v in corners]
    return (min(xs), max(xs)), (min(ys), max(ys)), (min(zs), max(zs))


def trim_and_scale(tmp_png: Path, out_png: Path, img_name: str, target_h: int = 1024):
    img = bpy.data.images.load(str(tmp_png), check_existing=False)
    try:
        w, h = img.size[0], img.size[1]
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape((h, w, 4))
    finally:
        bpy.data.images.remove(img)

    mask = arr[:, :, 3] > 0.05
    if not np.any(mask):
        raise RuntimeError(f"Rendered image is completely transparent: {tmp_png}")

    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    # Blender rows start at the bottom, so y0 puts the tree base at the bottom edge
    cropped = np.ascontiguousarray(arr[y0:y1, x0:x1, :])
    ch, cw = cropped.shape[0], cropped.shape[1]

    target_w = max(1, int(round(cw * (target_h / ch))))
    out_img = bpy.data.images.new(img_name, width=cw, height=ch, alpha=True)
    try:
        out_img.pixels.foreach_set(cropped.ravel())
        out_img.scale(target_w, target_h)
        out_img.filepath_raw = str(out_png)
        out_img.file_format = "PNG"
        out_img.save()
    finally:
        bpy.data.images.remove(out_img)

    return target_w, target_h


def main():
    gltf_path, out_dir, name = parse_args()
    if not gltf_path.is_file():
        raise FileNotFoundError(f"glTF file not found: {gltf_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(gltf_path))

    mesh_objs = sorted(
        [o for o in bpy.data.objects if o.type == "MESH"],
        key=lambda o: o.name,
    )
    if not mesh_objs:
        raise RuntimeError(f"No MESH objects found in {gltf_path}")

    variants = mesh_objs[:4]
    print(f"Loaded {gltf_path.name}: {len(mesh_objs)} mesh(es), rendering {len(variants)} variant(s)")

    scene, cam_obj = setup_scene()

    # Ensure all imported meshes start hidden from render
    for o in mesh_objs:
        o.hide_render = True

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_png = Path(tmp_dir) / "render.png"

        for i, obj in enumerate(variants):
            t0 = time.perf_counter()
            for o in mesh_objs:
                o.hide_render = o is not obj

            (x0, x1), (y0, y1), (z0, z1) = world_bbox(obj)
            cx = 0.5 * (x0 + x1)
            cz = 0.5 * (z0 + z1)
            width = x1 - x0
            depth = y1 - y0
            height = z1 - z0

            cam_obj.data.ortho_scale = 1.05 * max(width, height, 1e-4)
            cam_obj.location = Vector((cx, y0 - max(depth, 1.0) - 2.0, cz))
            cam_obj.data.clip_start = 0.1
            cam_obj.data.clip_end = max(1000.0, depth * 4.0 + 100.0)

            scene.render.filepath = str(tmp_png)
            bpy.ops.render.render(write_still=True)

            out_png = out_dir / f"{name}_{i}.png"
            out_w, out_h = trim_and_scale(tmp_png, out_png, f"{name}_{i}", target_h=1024)
            elapsed = time.perf_counter() - t0
            polys = len(obj.data.polygons)
            print(f"  [{i}] {obj.name}: {polys} polygons, {elapsed:.2f}s, {out_w}x{out_h} px -> {out_png.name}")


if __name__ == "__main__":
    main()
