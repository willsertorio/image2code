"""Prepare a generated rock, tree, building, or person mesh: decimate, optionally unify colour, export a light GLB.

usage: <blender python> prep.py src.glb dst.glb <target tris> <r|-> <g|-> <b|-> <kind> [max_tex]
  kind: rock, tree, building, or person
  r g b: target mean base colour in sRGB 0..1, or '-' to leave colour unchanged
  max_tex: optional maximum texture size in pixels (default: 1024 for tree, 2048 otherwise)
"""

import os
import sys
import bpy
import bmesh
import numpy as np


def parse_args():
    argv = sys.argv
    if "--" in argv:
        a = argv[argv.index("--") + 1 :]
    else:
        a = argv[1:]
    if len(a) not in (7, 8):
        raise SystemExit(
            "usage: prep.py src.glb dst.glb <target tris> <r|-> <g|-> <b|-> <kind> [max_tex]"
        )
    src, dst = a[0], a[1]
    target_tris = int(a[2])
    rgb_args = a[3:6]
    if "-" in rgb_args:
        target_rgb = None
    else:
        target_rgb = np.array([float(x) for x in rgb_args], dtype=np.float32)
    kind = a[6].lower()
    if kind not in ("rock", "tree", "building", "person"):
        raise ValueError(
            f"kind must be 'rock', 'tree', 'building', or 'person', got {kind!r}"
        )
    max_tex = int(a[7]) if len(a) == 8 else None
    if max_tex is not None and max_tex <= 0:
        raise ValueError(f"max_tex must be positive, got {max_tex}")
    return src, dst, target_tris, target_rgb, kind, max_tex


def count_tris(mesh_obj):
    mesh_obj.data.calc_loop_triangles()
    return len(mesh_obj.data.loop_triangles)


def main():
    src, dst, target_tris, target_rgb, kind, max_tex = parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=src)

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh objects found in {src}")

    tris_before = {o.name: count_tris(o) for o in meshes}
    total_before = sum(tris_before.values())
    total_after = 0

    for o in meshes:
        n_before = tris_before[o.name]
        share = target_tris * (n_before / max(total_before, 1))
        ratio = min(1.0, share / max(n_before, 1))
        if ratio < 1.0:
            bb = np.array([list(c) for c in o.bound_box], dtype=np.float64)
            diag = float(np.linalg.norm(bb.max(axis=0) - bb.min(axis=0)))
            thresh = max(1e-6, 1e-5 * diag)

            bm = bmesh.new()
            bm.from_mesh(o.data)
            v_before = len(bm.verts)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=thresh)
            v_after = len(bm.verts)
            bm.to_mesh(o.data)
            bm.free()
            o.data.update()
            print(f"weld {o.name}: {v_before} -> {v_after} verts (thresh {thresh:.2e})")

            bpy.context.view_layer.objects.active = o
            if o.data.has_custom_normals:
                bpy.ops.mesh.customdata_custom_splitnormals_clear()

            mod = o.modifiers.new("Decimate", "DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = ratio
            bpy.ops.object.modifier_apply(modifier=mod.name)

            bm = bmesh.new()
            bm.from_mesh(o.data)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(o.data)
            bm.free()
            o.data.update()

        if kind == "building":
            if hasattr(o.data, "shade_auto_smooth"):
                o.data.shade_auto_smooth()
        else:
            for p in o.data.polygons:
                p.use_smooth = True

        n_after = count_tris(o)
        total_after += n_after
        print(f"mesh {o.name}: {n_before} -> {n_after} tris")

    print(f"total tris: {total_before} -> {total_after}")

    max_dim = max_tex if max_tex is not None else (1024 if kind == "tree" else 2048)
    processed_images = set()

    for mat in bpy.data.materials:
        if kind == "tree":
            mat.use_backface_culling = False
        if not mat.use_nodes or not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if node.type != "BSDF_PRINCIPLED":
                continue
            links = node.inputs["Base Color"].links
            if not links or links[0].from_node.type != "TEX_IMAGE":
                continue
            img = links[0].from_node.image
            if img is None or img.name in processed_images:
                continue
            processed_images.add(img.name)

            w, h = img.size
            px = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(px)
            px = px.reshape(-1, 4)
            rgb = px[:, :3]

            if target_rgb is not None and kind not in ("building", "person"):
                lum = rgb.mean(axis=1)
                mask = lum > 0.05
                mean = rgb[mask].mean(axis=0) if np.any(mask) else rgb.mean(axis=0)
                gain = np.clip(target_rgb / np.maximum(mean, 1e-6), 0.5, 2.4)
                rgb[:] = np.clip(rgb * gain, 0.0, 1.0)
                print(
                    f"colour {img.name}: mean {mean.round(3).tolist()} -> gain {gain.round(3).tolist()}"
                )
                img.pixels.foreach_set(px.ravel())
                img.update()

            if max(w, h) > max_dim:
                scale = max_dim / max(w, h)
                new_w = max(1, int(round(w * scale)))
                new_h = max(1, int(round(h * scale)))
                img.scale(new_w, new_h)
                print(f"resize {img.name}: {w}x{h} -> {new_w}x{new_h}")

            img.pack()

    for img in bpy.data.images:
        if img.name in processed_images:
            continue
        w, h = img.size
        if w <= 0 or h <= 0:
            continue
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            img.scale(new_w, new_h)
            print(f"resize {img.name}: {w}x{h} -> {new_w}x{new_h}")
            img.pack()

    if kind == "tree":
        bpy.context.view_layer.update()
        min_z = min(
            (o.matrix_world @ v.co).z
            for o in meshes
            for v in o.data.vertices
        )
        for o in bpy.data.objects:
            if o.parent is None:
                o.location.z -= min_z
        bpy.context.view_layer.update()
        print(f"grounded tree: shifted z by {-min_z:.4f}")

    dst_dir = os.path.dirname(os.path.abspath(dst))
    if dst_dir:
        os.makedirs(dst_dir, exist_ok=True)

    bpy.ops.export_scene.gltf(
        filepath=dst,
        export_format="GLB",
        export_image_format="JPEG",
        export_jpeg_quality=88,
    )

    size_mb = os.path.getsize(dst) / (1024 * 1024)
    print(f"exported {dst}: {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
