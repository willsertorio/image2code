import bpy
import bmesh
from mathutils import Euler, Matrix

import argparse
import gc
import math
import os
import sys
import tempfile
import time

import numpy as np
from PIL import Image


NEAR_AZIMUTHS_DEG = (0, 30, 60, 90, 120, 150)
FAR_AZIMUTHS_DEG = (0, 60, 120)
NUM_SLABS = 5
CELL_W = 256
CELL_H = 512
NEAR_ATLAS_COLS = 8
NEAR_ATLAS_ROWS = 4
NEAR_ATLAS_W = NEAR_ATLAS_COLS * CELL_W  # 2048
NEAR_ATLAS_H = NEAR_ATLAS_ROWS * CELL_H  # 2048
TOP_NUM_SLABS = 4
TOP_CELL_SIZE = 512
TOP_ATLAS_COLS = 2
TOP_ATLAS_ROWS = 2
TOP_ATLAS_W = TOP_ATLAS_COLS * TOP_CELL_SIZE  # 1024
TOP_ATLAS_H = TOP_ATLAS_ROWS * TOP_CELL_SIZE  # 1024
FAR_ATLAS_W = 4 * CELL_W  # 1024
FAR_ATLAS_H = CELL_H  # 512
WOOD_TARGET_TRIS = 700
WOOD_MAX_TEX = 512


def parse_args():
    argv = sys.argv[1:]
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    parser = argparse.ArgumentParser(
        description="Bake library tree glTF variants into near (wood + foliage slabs) and far (3-card) GLBs."
    )
    parser.add_argument("gltf", help="Path to input .gltf/.glb file")
    parser.add_argument("out_dir", help="Output directory for GLB files")
    parser.add_argument("name", help="Base name for output files (<name>_<i>_near/far.glb)")
    parser.add_argument("--samples", type=int, default=12, help="Cycles samples per render (default: 12)")
    return parser.parse_args(argv)


def is_foliage_material(mat):
    if mat is None:
        return False
    low = mat.name.lower()
    return ("twig" in low) or ("leaf" in low) or ("needle" in low) or ("foliage" in low)


def set_active_scene(scene):
    if bpy.context.window is not None:
        bpy.context.window.scene = scene


def find_upstream_tex_node(socket):
    visited = set()
    stack = [socket]
    while stack:
        sock = stack.pop()
        if not sock.is_linked:
            continue
        for link in sock.links:
            node = link.from_node
            if node in visited:
                continue
            visited.add(node)
            if node.type == "TEX_IMAGE" and node.image is not None:
                return node
            for inp in node.inputs:
                if inp.is_linked:
                    stack.append(inp)
    return None


def image_has_transparency(img):
    if img is None:
        return False
    w, h = img.size[0], img.size[1]
    if w == 0 or h == 0 or img.channels < 4:
        return False
    n_floats = len(img.pixels)
    if n_floats == 0:
        return False
    px = np.empty(n_floats, dtype=np.float32)
    img.pixels.foreach_get(px)
    alpha = px[3::4]
    if alpha.size == 0:
        return False
    return float(alpha.min()) < 0.9


def configure_source_materials():
    for mat in bpy.data.materials:
        try:
            mat.use_backface_culling = False
        except Exception:
            pass

        if not is_foliage_material(mat):
            continue
        if not mat.use_nodes or mat.node_tree is None:
            continue

        tree = mat.node_tree
        bsdf = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue

        tex_node = find_upstream_tex_node(bsdf.inputs["Base Color"])
        if tex_node is None:
            tex_node = find_upstream_tex_node(bsdf.inputs["Alpha"])

        alpha_input = bsdf.inputs["Alpha"]
        for link in list(alpha_input.links):
            tree.links.remove(link)

        if tex_node is not None and image_has_transparency(tex_node.image):
            math_node = tree.nodes.new(type="ShaderNodeMath")
            math_node.operation = "GREATER_THAN"
            math_node.inputs[1].default_value = 0.4
            tree.links.new(tex_node.outputs["Alpha"], math_node.inputs[0])
            tree.links.new(math_node.outputs["Value"], alpha_input)
        else:
            alpha_input.default_value = 1.0


def create_transparent_material():
    mat = bpy.data.materials.new(name="__slab_hide_transparent__")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(transp.outputs["BSDF"], out.inputs["Surface"])
    return mat


def setup_render_scene(scene, samples):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = max(1, int(samples))
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 2
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 32

    scene.render.film_transparent = True
    scene.render.use_persistent_data = True
    scene.render.threads_mode = "AUTO"
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    # Remove any imported lamps
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)

    world = bpy.data.worlds.new("SlabUniformWhiteWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    cam_data = bpy.data.cameras.new("SlabOrthoCam")
    cam_data.type = "ORTHO"
    cam_data.sensor_fit = "VERTICAL"
    cam_obj = bpy.data.objects.new("SlabOrthoCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def bake_and_center_on_trunk(obj):
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    mesh = obj.data
    mat_world = obj.matrix_world.copy()
    obj.parent = None
    obj.matrix_world = Matrix.Identity(4)
    mesh.transform(mat_world)

    n_verts = len(mesh.vertices)
    n_polys = len(mesh.polygons)
    if n_verts == 0 or n_polys == 0:
        raise RuntimeError(f"Variant {obj.name} has empty geometry")

    co = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)

    poly_mat = np.empty(n_polys, dtype=np.int32)
    mesh.polygons.foreach_get("material_index", poly_mat)

    foliage_mat_indices = [
        i for i, m in enumerate(mesh.materials) if is_foliage_material(m)
    ]
    if foliage_mat_indices:
        is_foliage_poly = np.isin(poly_mat, foliage_mat_indices)
    else:
        is_foliage_poly = np.zeros(n_polys, dtype=bool)

    wood_poly_idx = np.flatnonzero(~is_foliage_poly)
    foliage_poly_idx = np.flatnonzero(is_foliage_poly)

    n_loops = len(mesh.loops)
    loop_start = np.empty(n_polys, dtype=np.int32)
    loop_total = np.empty(n_polys, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", loop_start)
    mesh.polygons.foreach_get("loop_total", loop_total)
    loop_verts = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_verts)

    contiguous = (
        loop_start[0] == 0
        and np.all(loop_start[1:] == loop_start[:-1] + loop_total[:-1])
    )

    if wood_poly_idx.size > 0:
        if contiguous:
            is_wood_loop = np.repeat(~is_foliage_poly, loop_total)
        else:
            is_wood_loop = np.zeros(n_loops, dtype=bool)
            for p in wood_poly_idx:
                s = loop_start[p]
                is_wood_loop[s : s + loop_total[p]] = True

        wood_verts = np.unique(loop_verts[is_wood_loop])
        wood_co = co[wood_verts]
    else:
        wood_co = co

    z_thresh = float(np.percentile(wood_co[:, 2], 2.0))
    base_mask = wood_co[:, 2] <= z_thresh
    if np.any(base_mask):
        cx = float(wood_co[base_mask, 0].mean())
        cy = float(wood_co[base_mask, 1].mean())
    else:
        idx_min = int(np.argmin(wood_co[:, 2]))
        cx = float(wood_co[idx_min, 0])
        cy = float(wood_co[idx_min, 1])

    zmin = float(co[:, 2].min())

    co[:, 0] -= cx
    co[:, 1] -= cy
    co[:, 2] -= zmin
    mesh.vertices.foreach_set("co", co.ravel())
    mesh.update()

    radius = float(np.sqrt(co[:, 0] ** 2 + co[:, 1] ** 2).max())
    height = float(co[:, 2].max())
    if radius <= 1e-4 or height <= 1e-4:
        raise RuntimeError(f"Variant {obj.name} has degenerate bounds: radius={radius}, height={height}")

    if foliage_poly_idx.size > 0:
        if contiguous:
            is_foliage_loop = np.repeat(is_foliage_poly, loop_total)
        else:
            is_foliage_loop = np.zeros(n_loops, dtype=bool)
            for p in foliage_poly_idx:
                s = loop_start[p]
                is_foliage_loop[s : s + loop_total[p]] = True
        foliage_verts = np.unique(loop_verts[is_foliage_loop])
        foliage_co = co[foliage_verts]
    else:
        foliage_co = co

    fx_min = float(foliage_co[:, 0].min())
    fx_max = float(foliage_co[:, 0].max())
    fy_min = float(foliage_co[:, 1].min())
    fy_max = float(foliage_co[:, 1].max())
    fz_min = float(foliage_co[:, 2].min())
    fz_max = float(foliage_co[:, 2].max())
    crown_cx = 0.5 * (fx_min + fx_max)
    crown_cy = 0.5 * (fy_min + fy_max)
    crown_size = max(fx_max - fx_min, fy_max - fy_min, 1e-3)
    if fz_max - fz_min < 1e-3:
        fz_min, fz_max = 0.0, height

    crown_bounds = (crown_cx, crown_cy, crown_size, fz_min, fz_max)
    return height, radius, is_foliage_poly, crown_bounds


def dilate_rgb(rgba_u8, iterations=8, alpha_thresh=16):
    out = rgba_u8.copy()
    alpha = out[:, :, 3]
    valid = alpha >= alpha_thresh
    if not np.any(valid) or np.all(valid):
        return out

    rgb = out[:, :, :3].astype(np.float32)
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))

    for _ in range(iterations):
        if np.all(valid):
            break
        rgb_pad = np.pad(rgb * valid[:, :, None], ((1, 1), (1, 1), (0, 0)), mode="constant")
        val_pad = np.pad(valid.astype(np.float32), ((1, 1), (1, 1)), mode="constant")
        h, w = valid.shape
        acc_rgb = np.zeros_like(rgb)
        acc_w = np.zeros((h, w), dtype=np.float32)
        for dy, dx in offsets:
            y0, y1 = 1 + dy, 1 + dy + h
            x0, x1 = 1 + dx, 1 + dx + w
            acc_rgb += rgb_pad[y0:y1, x0:x1, :]
            acc_w += val_pad[y0:y1, x0:x1]

        fill = (~valid) & (acc_w > 0.0)
        if not np.any(fill):
            break
        rgb[fill] = acc_rgb[fill] / acc_w[fill, None]
        valid[fill] = True

    out[:, :, :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    return out


def render_view_to_cell(scene, cam_obj, az_deg, radius, height, clip_start, clip_end, tmp_png):
    theta = math.radians(az_deg)
    dist = 3.0 * radius
    cam_obj.location = (dist * math.sin(theta), -dist * math.cos(theta), 0.5 * height)
    cam_obj.rotation_euler = Euler((0.5 * math.pi, 0.0, theta), "XYZ")
    cam_obj.data.ortho_scale = height
    cam_obj.data.clip_start = max(1e-3, clip_start)
    cam_obj.data.clip_end = max(cam_obj.data.clip_start + 1e-3, clip_end)

    scene.render.filepath = tmp_png
    bpy.ops.render.render(write_still=True)

    with Image.open(tmp_png) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)

    rgba = dilate_rgb(rgba, iterations=12, alpha_thresh=16)
    cell_im = Image.fromarray(rgba, mode="RGBA").resize((CELL_W, CELL_H), Image.Resampling.BILINEAR)
    cell_arr = dilate_rgb(np.asarray(cell_im, dtype=np.uint8), iterations=6, alpha_thresh=16)
    return Image.fromarray(cell_arr, mode="RGBA")


def render_top_view_to_cell(scene, cam_obj, crown_cx, crown_cy, crown_size, cam_z, clip_start, clip_end, tmp_png):
    cam_obj.location = (crown_cx, crown_cy, cam_z)
    cam_obj.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    cam_obj.data.ortho_scale = crown_size
    cam_obj.data.clip_start = max(1e-3, clip_start)
    cam_obj.data.clip_end = max(cam_obj.data.clip_start + 1e-3, clip_end)

    scene.render.filepath = tmp_png
    bpy.ops.render.render(write_still=True)

    with Image.open(tmp_png) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)

    rgba = dilate_rgb(rgba, iterations=12, alpha_thresh=16)
    return Image.fromarray(rgba, mode="RGBA")


def extract_wood_mesh_object(orig_obj, is_foliage_poly, name):
    wood_poly_idx = np.flatnonzero(~is_foliage_poly)
    if wood_poly_idx.size == 0:
        return None

    src = orig_obj.data
    n_verts = len(src.vertices)
    n_polys = len(src.polygons)
    n_loops = len(src.loops)

    co = np.empty(n_verts * 3, dtype=np.float32)
    src.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)

    loop_start = np.empty(n_polys, dtype=np.int32)
    loop_total = np.empty(n_polys, dtype=np.int32)
    src.polygons.foreach_get("loop_start", loop_start)
    src.polygons.foreach_get("loop_total", loop_total)

    poly_mat = np.empty(n_polys, dtype=np.int32)
    src.polygons.foreach_get("material_index", poly_mat)

    loop_verts = np.empty(n_loops, dtype=np.int32)
    src.loops.foreach_get("vertex_index", loop_verts)

    src_uv_layer = src.uv_layers.active
    src_uvs = None
    if src_uv_layer is not None:
        src_uvs = np.empty(n_loops * 2, dtype=np.float32)
        src_uv_layer.data.foreach_get("uv", src_uvs)
        src_uvs = src_uvs.reshape(-1, 2)

    w_starts = loop_start[wood_poly_idx]
    w_totals = loop_total[wood_poly_idx]
    total_w_loops = int(w_totals.sum())

    # Gather wood loop indices
    w_loop_indices = np.empty(total_w_loops, dtype=np.int32)
    pos = 0
    for s, t in zip(w_starts, w_totals):
        w_loop_indices[pos : pos + t] = np.arange(s, s + t, dtype=np.int32)
        pos += t

    w_loop_verts = loop_verts[w_loop_indices]
    unique_v, remapped_v = np.unique(w_loop_verts, return_inverse=True)
    new_co = co[unique_v]

    faces = []
    pos = 0
    for t in w_totals:
        faces.append(remapped_v[pos : pos + t].tolist())
        pos += t

    wood_mesh = bpy.data.meshes.new(name)
    wood_mesh.from_pydata(new_co.tolist(), [], faces)

    # Copy only used non-foliage materials (duplicated so we don't mutate source materials)
    w_poly_mats = poly_mat[wood_poly_idx]
    used_mat_slots = np.unique(w_poly_mats)
    slot_remap = {}
    for old_slot in used_mat_slots:
        if 0 <= old_slot < len(src.materials) and src.materials[old_slot] is not None:
            mat_copy = src.materials[old_slot].copy()
            try:
                mat_copy.use_backface_culling = False
            except Exception:
                pass
            slot_remap[int(old_slot)] = len(wood_mesh.materials)
            wood_mesh.materials.append(mat_copy)
        else:
            slot_remap[int(old_slot)] = 0

    new_poly_mats = np.array([slot_remap[int(m)] for m in w_poly_mats], dtype=np.int32)
    wood_mesh.polygons.foreach_set("material_index", new_poly_mats)
    wood_mesh.polygons.foreach_set("use_smooth", np.ones(len(wood_mesh.polygons), dtype=bool))

    if src_uvs is not None and len(wood_mesh.loops) == total_w_loops:
        dst_uv_layer = wood_mesh.uv_layers.new(name=src_uv_layer.name)
        dst_uv_layer.data.foreach_set("uv", src_uvs[w_loop_indices].ravel())

    wood_mesh.update()
    wood_obj = bpy.data.objects.new(name, wood_mesh)
    return wood_obj


def triangulate_and_decimate_wood(wood_obj, target_tris):
    mesh = wood_obj.data
    if len(mesh.polygons) == 0:
        return 0

    bpy.ops.object.select_all(action="DESELECT")
    wood_obj.hide_viewport = False
    wood_obj.hide_set(False)
    wood_obj.select_set(True)
    bpy.context.view_layer.objects.active = wood_obj

    tri_mod = wood_obj.modifiers.new(name="Triangulate", type="TRIANGULATE")
    tri_mod.quad_method = "FIXED"
    tri_mod.ngon_method = "BEAUTY"
    bpy.ops.object.modifier_apply(modifier=tri_mod.name)

    cur_tris = len(wood_obj.data.polygons)
    if target_tris > 0 and cur_tris > target_tris:
        ratio = max(0.0001, min(1.0, float(target_tris) / float(cur_tris)))
        dec_mod = wood_obj.modifiers.new(name="Decimate", type="DECIMATE")
        dec_mod.decimate_type = "COLLAPSE"
        dec_mod.ratio = ratio
        dec_mod.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=dec_mod.name)

    n_tris = len(wood_obj.data.polygons)
    if n_tris > 0:
        wood_obj.data.polygons.foreach_set("use_smooth", np.ones(n_tris, dtype=bool))
        wood_obj.data.update()
    return n_tris


def pil_image_from_blender_image(img):
    filepath = bpy.path.abspath(img.filepath) if img.filepath else ""
    if filepath and os.path.isfile(filepath):
        with Image.open(filepath) as im:
            return im.convert("RGB")

    w, h = img.size[0], img.size[1]
    if w == 0 or h == 0:
        return None
    ch = img.channels
    px = np.empty(w * h * ch, dtype=np.float32)
    img.pixels.foreach_get(px)
    arr = px.reshape((h, w, ch))
    arr = np.flipud(arr)
    if ch >= 3:
        rgb = arr[:, :, :3]
    else:
        rgb = np.repeat(arr[:, :, :1], 3, axis=2)
    rgb_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(rgb_u8, mode="RGB")


def prepare_wood_textures_jpeg(wood_obj, tmp_dir, max_size=WOOD_MAX_TEX):
    created_images = []
    cache = {}
    for mat in wood_obj.data.materials:
        if mat is None or not mat.use_nodes or mat.node_tree is None:
            continue
        for node in mat.node_tree.nodes:
            if node.type != "TEX_IMAGE" or node.image is None:
                continue
            orig_img = node.image
            key = orig_img.name
            if key not in cache:
                pil_im = pil_image_from_blender_image(orig_img)
                if pil_im is None:
                    continue
                w, h = pil_im.size
                if max(w, h) > max_size:
                    scale = float(max_size) / float(max(w, h))
                    nw = max(1, int(round(w * scale)))
                    nh = max(1, int(round(h * scale)))
                    pil_im = pil_im.resize((nw, nh), Image.Resampling.LANCZOS)
                jpg_path = os.path.join(tmp_dir, f"wood_tex_{len(cache)}.jpg")
                pil_im.save(jpg_path, format="JPEG", quality=85, subsampling=0)
                new_img = bpy.data.images.load(jpg_path, check_existing=False)
                try:
                    new_img.colorspace_settings.name = orig_img.colorspace_settings.name
                except Exception:
                    pass
                cache[key] = new_img
                created_images.append(new_img)
            node.image = cache[key]
    return created_images


def create_atlas_material(mat_name, atlas_png_path):
    img = bpy.data.images.load(atlas_png_path, check_existing=False)
    try:
        img.colorspace_settings.name = "sRGB"
    except Exception:
        pass
    img.pack()

    mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    try:
        mat.use_backface_culling = False
    except Exception:
        pass
    try:
        mat.blend_method = "CLIP"
    except Exception:
        pass
    try:
        mat.alpha_threshold = 0.4
    except Exception:
        pass

    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.9
    bsdf.inputs["Metallic"].default_value = 0.0

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = "CLIP"

    math_node = nt.nodes.new("ShaderNodeMath")
    math_node.operation = "GREATER_THAN"
    math_node.inputs[1].default_value = 0.4

    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], math_node.inputs[0])
    nt.links.new(math_node.outputs["Value"], bsdf.inputs["Alpha"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    return mat, img


def build_quads_object(obj_name, quads, radius, mat):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    for quad in quads:
        verts = [bm.verts.new(co) for co in quad["corners"]]
        face = bm.faces.new(verts)
        face.smooth = True
        for loop, uv in zip(face.loops, quad["uvs"]):
            loop[uv_layer].uv = uv

    mesh = bpy.data.meshes.new(obj_name)
    bm.to_mesh(mesh)
    bm.free()

    mesh.materials.append(mat)

    n_verts = len(mesh.vertices)
    co = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)

    # Custom vertex normals: outward from trunk axis (x, y, 0) + upward (0, 0, 0.6*radius) in Z-up
    # (equivalent to normalize((x, 0, z) + (0, 0.6*radius, 0)) in Y-up after GLB export).
    normals = np.empty_like(co)
    normals[:, 0] = co[:, 0]
    normals[:, 1] = co[:, 1]
    normals[:, 2] = 0.6 * radius
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(lengths, 1e-8)

    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
    mesh.normals_split_custom_set_from_vertices([tuple(n) for n in normals])
    mesh.update()

    obj = bpy.data.objects.new(obj_name, mesh)
    return obj


def make_quad_spec(az_deg, s_mid, half_w, height, col, row, atlas_w, atlas_h):
    theta = math.radians(az_deg)
    right_x, right_y = math.cos(theta), math.sin(theta)
    fwd_x, fwd_y = -math.sin(theta), math.cos(theta)

    cx = s_mid * fwd_x
    cy = s_mid * fwd_y

    bl = (cx - half_w * right_x, cy - half_w * right_y, 0.0)
    br = (cx + half_w * right_x, cy + half_w * right_y, 0.0)
    tr = (cx + half_w * right_x, cy + half_w * right_y, height)
    tl = (cx - half_w * right_x, cy - half_w * right_y, height)

    u0 = (col * CELL_W + 0.5) / float(atlas_w)
    u1 = ((col + 1) * CELL_W - 0.5) / float(atlas_w)
    v1 = 1.0 - (row * CELL_H + 0.5) / float(atlas_h)
    v0 = 1.0 - ((row + 1) * CELL_H - 0.5) / float(atlas_h)

    return {
        "corners": (bl, br, tr, tl),
        "uvs": ((u0, v0), (u1, v0), (u1, v1), (u0, v1)),
    }


def make_top_quad_spec(crown_cx, crown_cy, crown_size, z_mid, col, row, atlas_w, atlas_h):
    half_s = 0.5 * crown_size
    bl = (crown_cx - half_s, crown_cy - half_s, z_mid)
    br = (crown_cx + half_s, crown_cy - half_s, z_mid)
    tr = (crown_cx + half_s, crown_cy + half_s, z_mid)
    tl = (crown_cx - half_s, crown_cy + half_s, z_mid)

    u0 = (col * TOP_CELL_SIZE + 0.5) / float(atlas_w)
    u1 = ((col + 1) * TOP_CELL_SIZE - 0.5) / float(atlas_w)
    v1 = 1.0 - (row * TOP_CELL_SIZE + 0.5) / float(atlas_h)
    v0 = 1.0 - ((row + 1) * TOP_CELL_SIZE - 0.5) / float(atlas_h)

    return {
        "corners": (bl, br, tr, tl),
        "uvs": ((u0, v0), (u1, v0), (u1, v1), (u0, v1)),
    }


def count_mesh_tris(obj):
    if obj is None or obj.data is None:
        return 0
    mesh = obj.data
    n_polys = len(mesh.polygons)
    if n_polys == 0:
        return 0
    loop_total = np.empty(n_polys, dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", loop_total)
    return int(np.maximum(loop_total - 2, 0).sum())


def export_fresh_scene_glb(objects, out_path):
    prev_scene = bpy.context.scene
    exp_scene = bpy.data.scenes.new("TreeSlabsExport")
    set_active_scene(exp_scene)

    for obj in objects:
        exp_scene.collection.objects.link(obj)
        obj.hide_viewport = False
        obj.hide_render = False
        obj.hide_set(False)

    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    if objects:
        bpy.context.view_layer.objects.active = objects[0]

    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        use_selection=True,
        export_image_format="AUTO",
        export_normals=True,
        export_yup=True,
    )

    set_active_scene(prev_scene)
    bpy.data.scenes.remove(exp_scene)


def remove_object_and_data(obj):
    if obj is None:
        return
    mesh = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if mesh is not None and mesh.users == 0:
        bpy.data.meshes.remove(mesh)


def process_variant(render_scene, cam_obj, transparent_mat, orig_obj, idx, out_dir, base_name):
    variant_name = orig_obj.name
    set_active_scene(render_scene)

    orig_obj.hide_render = False
    orig_obj.hide_viewport = False
    orig_obj.hide_set(False)

    height, radius, is_foliage_poly, crown_bounds = bake_and_center_on_trunk(orig_obj)
    crown_cx, crown_cy, crown_size, crown_z_min, crown_z_max = crown_bounds
    width = 2.0 * radius

    # Render at the tree's true aspect ratio (no letterboxing), then resize to 256x512 cell.
    res_y = CELL_H
    res_x = max(32, min(1024, int(round(float(res_y) * width / height))))
    render_scene.render.resolution_x = res_x
    render_scene.render.resolution_y = res_y
    half_w = 0.5 * height * (float(res_x) / float(res_y))

    dist = 3.0 * radius
    slab_thickness = (2.0 * radius) / float(NUM_SLABS)

    with tempfile.TemporaryDirectory(prefix=f"tree_slabs_{idx}_") as tmp_dir:
        tmp_render_png = os.path.join(tmp_dir, "cell.png")
        near_atlas_png = os.path.join(tmp_dir, f"{base_name}_{idx}_near_atlas.png")
        top_atlas_png = os.path.join(tmp_dir, f"{base_name}_{idx}_top_atlas.png")
        far_atlas_png = os.path.join(tmp_dir, f"{base_name}_{idx}_far_atlas.png")

        t_render_start = time.perf_counter()

        # 1. Render 30 vertical foliage slabs with non-foliage materials hidden via transparent BSDF
        orig_mats = list(orig_obj.data.materials)
        for slot_idx, mat in enumerate(orig_mats):
            if not is_foliage_material(mat):
                orig_obj.data.materials[slot_idx] = transparent_mat
        orig_obj.data.update()
        bpy.context.view_layer.update()

        near_atlas = Image.new("RGBA", (NEAR_ATLAS_W, NEAR_ATLAS_H), (0, 0, 0, 0))
        near_quads = []

        cell_idx = 0
        for az_deg in NEAR_AZIMUTHS_DEG:
            for k in range(NUM_SLABS):
                s0 = -radius + k * slab_thickness
                s1 = -radius + (k + 1) * slab_thickness
                s_mid = 0.5 * (s0 + s1)
                cell_im = render_view_to_cell(
                    render_scene,
                    cam_obj,
                    az_deg,
                    radius,
                    height,
                    dist + s0,
                    dist + s1,
                    tmp_render_png,
                )
                col = cell_idx % NEAR_ATLAS_COLS
                row = cell_idx // NEAR_ATLAS_COLS
                near_atlas.paste(cell_im, (col * CELL_W, row * CELL_H))
                near_quads.append(
                    make_quad_spec(az_deg, s_mid, half_w, height, col, row, NEAR_ATLAS_W, NEAR_ATLAS_H)
                )
                cell_idx += 1

        # 1b. Render 4 horizontal top-down foliage slices (wood still hidden)
        render_scene.render.resolution_x = TOP_CELL_SIZE
        render_scene.render.resolution_y = TOP_CELL_SIZE
        top_atlas = Image.new("RGBA", (TOP_ATLAS_W, TOP_ATLAS_H), (0, 0, 0, 0))
        top_quads = []
        top_cam_z = max(height, crown_z_max) + 1.0
        crown_slice_h = (crown_z_max - crown_z_min) / float(TOP_NUM_SLABS)

        for i in range(TOP_NUM_SLABS):
            z0 = crown_z_min + i * crown_slice_h
            z1 = crown_z_min + (i + 1) * crown_slice_h
            z_mid = 0.5 * (z0 + z1)
            eps_top = 1e-3 if i == TOP_NUM_SLABS - 1 else 0.0
            eps_bot = 1e-3 if i == 0 else 0.0
            cell_im = render_top_view_to_cell(
                render_scene,
                cam_obj,
                crown_cx,
                crown_cy,
                crown_size,
                top_cam_z,
                top_cam_z - (z1 + eps_top),
                top_cam_z - (z0 - eps_bot),
                tmp_render_png,
            )
            col = i % TOP_ATLAS_COLS
            row = i // TOP_ATLAS_COLS
            top_atlas.paste(cell_im, (col * TOP_CELL_SIZE, row * TOP_CELL_SIZE))
            top_quads.append(
                make_top_quad_spec(crown_cx, crown_cy, crown_size, z_mid, col, row, TOP_ATLAS_W, TOP_ATLAS_H)
            )

        # 2. Restore all materials and resolution, then render 3 full-tree far cards
        render_scene.render.resolution_x = res_x
        render_scene.render.resolution_y = res_y
        for slot_idx, mat in enumerate(orig_mats):
            orig_obj.data.materials[slot_idx] = mat
        orig_obj.data.update()
        bpy.context.view_layer.update()

        far_atlas = Image.new("RGBA", (FAR_ATLAS_W, FAR_ATLAS_H), (0, 0, 0, 0))
        far_quads = []

        for col, az_deg in enumerate(FAR_AZIMUTHS_DEG):
            cell_im = render_view_to_cell(
                render_scene,
                cam_obj,
                az_deg,
                radius,
                height,
                dist - 1.1 * radius,
                dist + 1.1 * radius,
                tmp_render_png,
            )
            far_atlas.paste(cell_im, (col * CELL_W, 0))
            far_quads.append(
                make_quad_spec(az_deg, 0.0, half_w, height, col, 0, FAR_ATLAS_W, FAR_ATLAS_H)
            )

        render_seconds = time.perf_counter() - t_render_start

        near_atlas.save(near_atlas_png, format="PNG")
        top_atlas.save(top_atlas_png, format="PNG")
        far_atlas.save(far_atlas_png, format="PNG")

        # 3. Extract wood geometry, then remove heavy source variant to free memory
        wood_obj = extract_wood_mesh_object(orig_obj, is_foliage_poly, f"{base_name}_{idx}_wood")
        remove_object_and_data(orig_obj)
        gc.collect()

        # 4. Build and export NEAR GLB (decimated wood + 30 vertical foliage slabs + 4 horizontal top slabs)
        near_path = os.path.join(out_dir, f"{base_name}_{idx}_near.glb")
        wood_temp_images = []
        wood_mats_to_clean = []

        if wood_obj is not None:
            wood_mats_to_clean = [m for m in wood_obj.data.materials if m is not None]
            tmp_scene = bpy.data.scenes.new("WoodDecimateTemp")
            set_active_scene(tmp_scene)
            tmp_scene.collection.objects.link(wood_obj)
            wood_tris = triangulate_and_decimate_wood(wood_obj, WOOD_TARGET_TRIS)
            tmp_scene.collection.objects.unlink(wood_obj)
            set_active_scene(render_scene)
            bpy.data.scenes.remove(tmp_scene)

            if wood_tris == 0:
                remove_object_and_data(wood_obj)
                wood_obj = None
            else:
                wood_temp_images = prepare_wood_textures_jpeg(wood_obj, tmp_dir, max_size=WOOD_MAX_TEX)

        near_mat, near_img = create_atlas_material(f"{base_name}_{idx}_slabs_mat", near_atlas_png)
        near_slabs_obj = build_quads_object(f"{base_name}_{idx}_slabs", near_quads, radius, near_mat)

        top_mat, top_img = create_atlas_material(f"{base_name}_{idx}_top_mat", top_atlas_png)
        top_obj = build_quads_object(f"{base_name}_{idx}_top", top_quads, radius, top_mat)

        near_objects = [near_slabs_obj, top_obj] + ([wood_obj] if wood_obj is not None else [])
        near_tris = sum(count_mesh_tris(o) for o in near_objects)
        export_fresh_scene_glb(near_objects, near_path)
        near_bytes = os.path.getsize(near_path)

        remove_object_and_data(near_slabs_obj)
        remove_object_and_data(top_obj)
        if wood_obj is not None:
            remove_object_and_data(wood_obj)
        if near_mat.users == 0:
            bpy.data.materials.remove(near_mat)
        if near_img.users == 0:
            bpy.data.images.remove(near_img)
        if top_mat.users == 0:
            bpy.data.materials.remove(top_mat)
        if top_img.users == 0:
            bpy.data.images.remove(top_img)
        for m in wood_mats_to_clean:
            if m.users == 0:
                bpy.data.materials.remove(m)
        for im in wood_temp_images:
            if im.users == 0:
                bpy.data.images.remove(im)

        # 5. Build and export FAR GLB (3 full-tree quads)
        far_path = os.path.join(out_dir, f"{base_name}_{idx}_far.glb")
        far_mat, far_img = create_atlas_material(f"{base_name}_{idx}_far_mat", far_atlas_png)
        far_cards_obj = build_quads_object(f"{base_name}_{idx}_far", far_quads, radius, far_mat)
        far_tris = count_mesh_tris(far_cards_obj)
        export_fresh_scene_glb([far_cards_obj], far_path)
        far_bytes = os.path.getsize(far_path)

        remove_object_and_data(far_cards_obj)
        if far_mat.users == 0:
            bpy.data.materials.remove(far_mat)
        if far_img.users == 0:
            bpy.data.images.remove(far_img)

    print(
        f"[tree_slabs] variant={idx} ({variant_name}) | "
        f"height={height:.2f}m radius={radius:.2f}m render={render_seconds:.2f}s top_quads={len(top_quads)} | "
        f"near={os.path.basename(near_path)} tris={near_tris} bytes={near_bytes} | "
        f"far={os.path.basename(far_path)} tris={far_tris} bytes={far_bytes}",
        flush=True,
    )
    gc.collect()


def main():
    args = parse_args()
    gltf_path = os.path.abspath(args.gltf)
    out_dir = os.path.abspath(args.out_dir)

    if not os.path.isfile(gltf_path):
        raise FileNotFoundError(f"Input glTF not found: {gltf_path}")
    os.makedirs(out_dir, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    print(f"[tree_slabs] importing {gltf_path}", flush=True)
    bpy.ops.import_scene.gltf(filepath=gltf_path)

    configure_source_materials()

    render_scene = bpy.context.scene
    cam_obj = setup_render_scene(render_scene, args.samples)
    transparent_mat = create_transparent_material()

    variants = sorted(
        [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.polygons) > 0],
        key=lambda o: o.name,
    )
    if not variants:
        raise RuntimeError(f"No MESH variants found in {gltf_path}")

    # Hide all variants from render initially so only one is visible at a time
    for obj in variants:
        obj.hide_render = True
        obj.hide_viewport = True

    print(
        f"[tree_slabs] found {len(variants)} variant(s): {[o.name for o in variants]} (samples={args.samples})",
        flush=True,
    )

    for idx, orig_obj in enumerate(variants):
        process_variant(
            render_scene,
            cam_obj,
            transparent_mat,
            orig_obj,
            idx,
            out_dir,
            args.name,
        )


if __name__ == "__main__":
    main()
