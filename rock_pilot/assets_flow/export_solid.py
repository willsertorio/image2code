import argparse
import os
import re
import shutil
import sys

import bpy
import bmesh
from mathutils import Matrix


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = argv[1:]
    parser = argparse.ArgumentParser(
        description="Split a solid asset GLB into per-variant near and far GLB files."
    )
    parser.add_argument("asset_glb", help="Path to source asset GLB file")
    parser.add_argument("out_dir", help="Output directory for split GLB files")
    parser.add_argument("asset", help="Asset base name (matches <asset>_<i>)")
    return parser.parse_args(argv)


def count_triangles(mesh):
    mesh.calc_loop_triangles()
    return len(mesh.loop_triangles)


def has_color_attribute(mesh):
    return len(mesh.color_attributes) > 0


def set_shading(mesh, smooth):
    if len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [smooth] * len(mesh.polygons))
        mesh.update()


def bake_to_origin(obj):
    mat = obj.matrix_world.copy()
    obj.parent = None
    obj.matrix_world = Matrix.Identity(4)
    if mat != Matrix.Identity(4):
        obj.data.transform(mat)
        obj.data.update()


def select_only(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def export_single_glb(obj, filepath):
    select_only(obj)
    base_kwargs = dict(
        filepath=filepath,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        use_selection=True,
    )
    for color_kwargs in (
        {"export_vertex_color": "ACTIVE"},
        {"export_colors": True},
        {},
    ):
        try:
            bpy.ops.export_scene.gltf(**base_kwargs, **color_kwargs)
            return
        except TypeError:
            continue
    raise RuntimeError(f"Failed to export GLB: {filepath}")


def make_far_copy(src_obj, is_rock):
    far_mesh = src_obj.data.copy()
    far_obj = bpy.data.objects.new(src_obj.name, far_mesh)
    bpy.context.scene.collection.objects.link(far_obj)
    far_obj.matrix_world = Matrix.Identity(4)

    select_only(far_obj)

    dims = far_obj.dimensions
    bound_size = max(dims.x, dims.y, dims.z)
    weld_dist = bound_size * 1e-4

    if weld_dist > 0.0:
        weld_mod = far_obj.modifiers.new(name="Weld", type="WELD")
        weld_mod.merge_threshold = weld_dist
        bpy.ops.object.modifier_apply(modifier=weld_mod.name)

    src_tris = count_triangles(src_obj.data)
    post_weld_tris = count_triangles(far_obj.data)
    target_tris = max(1500.0, src_tris / 14.0)

    if post_weld_tris > target_tris:
        ratio = max(0.001, min(1.0, target_tris / float(post_weld_tris)))
        dec_mod = far_obj.modifiers.new(name="Decimate", type="DECIMATE")
        dec_mod.decimate_type = "COLLAPSE"
        dec_mod.ratio = ratio
        bpy.ops.object.modifier_apply(modifier=dec_mod.name)

    set_shading(far_obj.data, smooth=is_rock)
    return far_obj


def verify_color_attribute(glb_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    meshes = [o.data for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"Verification failed: no mesh found in {glb_path}")
    if not any(has_color_attribute(m) for m in meshes):
        raise RuntimeError(
            f"Verification failed: vertex colour attribute lost in {glb_path}"
        )


def main():
    args = parse_args()
    asset_glb = os.path.abspath(args.asset_glb)
    out_dir = os.path.abspath(args.out_dir)
    asset = args.asset

    if not os.path.isfile(asset_glb):
        raise FileNotFoundError(f"Input GLB not found: {asset_glb}")

    os.makedirs(out_dir, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=asset_glb)

    pattern = re.compile(rf"^{re.escape(asset)}_(\d+)$")
    variants = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        m = pattern.match(obj.name)
        if m:
            variants.append((int(m.group(1)), obj))

    if not variants:
        raise RuntimeError(
            f"No mesh objects matching '{asset}_<i>' found in {asset_glb}"
        )

    variants.sort(key=lambda item: item[0])

    verify_target = None

    for idx, obj in variants:
        bake_to_origin(obj)
        is_rock = has_color_attribute(obj.data)
        near_tris = count_triangles(obj.data)

        near_path = os.path.join(out_dir, f"{asset}_{idx}_near.glb")
        far_path = os.path.join(out_dir, f"{asset}_{idx}_far.glb")

        export_single_glb(obj, near_path)
        near_bytes = os.path.getsize(near_path)
        print(f"{near_path}: {near_tris} tris, {near_bytes} bytes")

        if near_tris < 3000:
            shutil.copyfile(near_path, far_path)
            far_tris = near_tris
        else:
            far_obj = make_far_copy(obj, is_rock=is_rock)
            far_tris = count_triangles(far_obj.data)
            export_single_glb(far_obj, far_path)
            bpy.data.objects.remove(far_obj, do_unlink=True)

        far_bytes = os.path.getsize(far_path)
        print(f"{far_path}: {far_tris} tris, {far_bytes} bytes")

        if is_rock and verify_target is None:
            verify_target = far_path

    if verify_target is not None:
        verify_color_attribute(verify_target)


if __name__ == "__main__":
    main()
