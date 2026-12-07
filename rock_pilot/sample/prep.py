"""Prepare a generated rock mesh: decimate, unify stone colour, export a light GLB.
usage: <blender python> prep.py src.glb dst.glb <target tris> [r g b]   (target mean base colour, sRGB 0..1)"""
import bpy, sys, numpy as np
a = sys.argv[1:]
src, dst, target = a[0], a[1], int(a[2])
tgt = np.array([float(x) for x in a[3:6]]) if len(a) >= 6 else np.array([0.56, 0.51, 0.44])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
for o in bpy.data.objects:
    if o.type != 'MESH': continue
    n = len(o.data.polygons)
    m = o.modifiers.new('d', 'DECIMATE'); m.ratio = min(1, target / max(n, 1))
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.modifier_apply(modifier='d')
    for p in o.data.polygons: p.use_smooth = True
    print(o.name, n, '->', len(o.data.polygons))
    for mat in o.data.materials:
        for node in mat.node_tree.nodes:
            if node.type == 'BSDF_PRINCIPLED':
                l = node.inputs['Base Color'].links
                if not l or l[0].from_node.type != 'TEX_IMAGE': continue
                img = l[0].from_node.image
                w, h = img.size
                px = np.empty(w * h * 4, np.float32); img.pixels.foreach_get(px)
                px = px.reshape(-1, 4); rgb = px[:, :3]
                lum = rgb.mean(1); mask = lum > 0.05
                mean = rgb[mask].mean(0)
                gain = np.clip(tgt / mean, 0.5, 2.4)
                # keep 70% of the local hue variation, pull the rest to the target
                rgb[:] = np.clip(rgb * gain, 0, 1)
                print(' colour', mean.round(3), '-> gain', gain.round(3))
                img.pixels.foreach_set(px.ravel()); img.update()
                if w > 2048: img.scale(2048, 2048)
                img.pack()
bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB', export_image_format='JPEG', export_jpeg_quality=88)
