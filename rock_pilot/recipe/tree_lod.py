import argparse
import gc
import math
import os
import sys
import time

import bpy
import bmesh
import numpy as np
from mathutils import Matrix
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def parse_args():
    argv = sys.argv[1:]
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    parser = argparse.ArgumentParser(
        description="Convert heavy library tree glTF variants into near and far LOD GLBs."
    )
    parser.add_argument("gltf", help="Path to input .gltf/.glb file")
    parser.add_argument("out_dir", help="Output directory for GLB files")
    parser.add_argument("name", help="Base name for output files (<name>_<i>_near/far.glb)")
    parser.add_argument("--near", type=int, default=30000, help="Target triangles for near LOD")
    parser.add_argument("--far", type=int, default=7000, help="Target triangles for far LOD")
    return parser.parse_args(argv)


def downscale_images(max_size=512):
    for img in bpy.data.images:
        w, h = img.size[0], img.size[1]
        if w == 0 or h == 0:
            continue
        max_dim = max(w, h)
        if max_dim > max_size:
            scale = float(max_size) / float(max_dim)
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            img.scale(nw, nh)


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


def configure_materials():
    for mat in bpy.data.materials:
        try:
            mat.use_backface_culling = False
        except Exception:
            pass

        if "twig" not in mat.name.lower():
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
            try:
                mat.blend_method = "CLIP"
            except Exception:
                pass
            try:
                mat.alpha_threshold = 0.4
            except Exception:
                pass
        else:
            alpha_input.default_value = 1.0
            try:
                mat.blend_method = "OPAQUE"
            except Exception:
                pass


def bake_and_center_mesh(obj):
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    mesh = obj.data
    mat_world = obj.matrix_world.copy()
    obj.parent = None
    obj.matrix_world = Matrix.Identity(4)
    mesh.transform(mat_world)

    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return np.zeros((0, 3), dtype=np.float32)

    co = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)

    vmin = co.min(axis=0)
    vmax = co.max(axis=0)
    cx = 0.5 * (vmin[0] + vmax[0])
    cy = 0.5 * (vmin[1] + vmax[1])
    zmin = vmin[2]

    co[:, 0] -= cx
    co[:, 1] -= cy
    co[:, 2] -= zmin

    mesh.vertices.foreach_set("co", co.ravel())
    mesh.update()
    return co


def analyze_variant(mesh, co_base):
    n_verts = len(mesh.vertices)
    n_polys = len(mesh.polygons)
    n_loops = len(mesh.loops)

    poly_mat = np.empty(n_polys, dtype=np.int32)
    mesh.polygons.foreach_get("material_index", poly_mat)

    twig_mat_indices = [
        i for i, m in enumerate(mesh.materials)
        if m is not None and "twig" in m.name.lower()
    ]
    if twig_mat_indices:
        is_twig_poly = np.isin(poly_mat, twig_mat_indices)
    else:
        is_twig_poly = np.zeros(n_polys, dtype=bool)

    loop_start = np.empty(n_polys, dtype=np.int32)
    loop_total = np.empty(n_polys, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", loop_start)
    mesh.polygons.foreach_get("loop_total", loop_total)

    loop_verts = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_verts)

    poly_area = np.empty(n_polys, dtype=np.float32)
    mesh.polygons.foreach_get("area", poly_area)

    twig_poly_idx = np.flatnonzero(is_twig_poly)
    if twig_poly_idx.size == 0:
        return {
            "is_twig_poly": is_twig_poly,
            "twig_poly_idx": twig_poly_idx,
            "n_islands": 0,
            "poly_island": np.zeros(0, dtype=np.int32),
            "island_tris": np.zeros(0, dtype=np.int64),
            "island_area": np.zeros(0, dtype=np.float64),
            "total_twig_area": 0.0,
            "twig_verts": np.zeros(0, dtype=np.int32),
            "twig_vert_island": np.zeros(0, dtype=np.int32),
            "is_wood_vert": np.zeros(n_verts, dtype=bool),
            "co_base": co_base,
        }

    contiguous = (
        n_polys == 0
        or (loop_start[0] == 0 and np.all(loop_start[1:] == loop_start[:-1] + loop_total[:-1]))
    )
    if contiguous:
        is_twig_loop = np.repeat(is_twig_poly, loop_total)
    else:
        is_twig_loop = np.zeros(n_loops, dtype=bool)
        for p in twig_poly_idx:
            s = loop_start[p]
            is_twig_loop[s : s + loop_total[p]] = True

    next_loop = np.arange(n_loops, dtype=np.int32) + 1
    last_loop = loop_start + loop_total - 1
    next_loop[last_loop] = loop_start

    v0 = loop_verts[is_twig_loop]
    v1 = loop_verts[next_loop[is_twig_loop]]

    data = np.ones(v0.size, dtype=np.int8)
    adj = coo_matrix((data, (v0, v1)), shape=(n_verts, n_verts)).tocsr()
    n_comp, vert_labels = connected_components(adj, directed=False, return_labels=True)
    del data, adj, v0, v1, next_loop, last_loop

    twig_poly_comp = vert_labels[loop_verts[loop_start[twig_poly_idx]]]
    unique_comps, poly_island = np.unique(twig_poly_comp, return_inverse=True)
    n_islands = int(unique_comps.size)

    twig_poly_tris = np.maximum(loop_total[twig_poly_idx] - 2, 0)
    island_tris = np.bincount(poly_island, weights=twig_poly_tris, minlength=n_islands).astype(np.int64)
    island_area = np.bincount(poly_island, weights=poly_area[twig_poly_idx], minlength=n_islands)
    total_twig_area = float(island_area.sum())

    comp_to_island = np.full(n_comp, -1, dtype=np.int32)
    comp_to_island[unique_comps] = np.arange(n_islands, dtype=np.int32)

    twig_verts = np.unique(loop_verts[is_twig_loop])
    twig_vert_island = comp_to_island[vert_labels[twig_verts]]

    is_wood_vert = np.zeros(n_verts, dtype=bool)
    if np.any(~is_twig_loop):
        is_wood_vert[loop_verts[~is_twig_loop]] = True

    return {
        "is_twig_poly": is_twig_poly,
        "twig_poly_idx": twig_poly_idx,
        "n_islands": n_islands,
        "poly_island": poly_island,
        "island_tris": island_tris,
        "island_area": island_area,
        "total_twig_area": total_twig_area,
        "twig_verts": twig_verts,
        "twig_vert_island": twig_vert_island,
        "is_wood_vert": is_wood_vert,
        "co_base": co_base,
    }


def duplicate_mesh_object(orig_obj, name):
    mesh_copy = orig_obj.data.copy()
    obj = bpy.data.objects.new(name, mesh_copy)
    bpy.context.scene.collection.objects.link(obj)
    obj.matrix_world = Matrix.Identity(4)
    return obj


def remove_object(obj):
    if obj is None:
        return
    mesh = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if mesh is not None and mesh.users == 0:
        bpy.data.meshes.remove(mesh)


def delete_faces(obj, delete_mask):
    mesh = obj.data
    n_polys = len(mesh.polygons)
    if n_polys == 0:
        return 0
    n_del = int(np.count_nonzero(delete_mask))
    if n_del == 0:
        return n_polys
    if n_del == n_polys:
        mesh.clear_geometry()
        return 0

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    mesh.vertices.foreach_set("select", np.zeros(len(mesh.vertices), dtype=bool))
    mesh.edges.foreach_set("select", np.zeros(len(mesh.edges), dtype=bool))
    mesh.polygons.foreach_set("select", np.asarray(delete_mask, dtype=bool))
    mesh.update()

    bpy.context.tool_settings.mesh_select_mode = (False, False, True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.delete(type="FACE")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.delete_loose(use_verts=True, use_edges=True, use_faces=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    return len(mesh.polygons)


def triangulate_and_decimate(obj, target_tris):
    mesh = obj.data
    if len(mesh.polygons) == 0:
        return 0

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    tri_mod = obj.modifiers.new(name="Triangulate", type="TRIANGULATE")
    tri_mod.quad_method = "FIXED"
    tri_mod.ngon_method = "BEAUTY"
    bpy.ops.object.modifier_apply(modifier=tri_mod.name)

    cur_tris = len(obj.data.polygons)
    if target_tris > 0 and cur_tris > target_tris:
        ratio = max(0.0001, min(1.0, float(target_tris) / float(cur_tris)))
        dec_mod = obj.modifiers.new(name="Decimate", type="DECIMATE")
        dec_mod.decimate_type = "COLLAPSE"
        dec_mod.ratio = ratio
        dec_mod.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=dec_mod.name)

    return len(obj.data.polygons)


def build_lod_and_export(orig_obj, info, level_name, target_tris, out_path, seed):
    t0 = time.perf_counter()

    is_twig_poly = info["is_twig_poly"]
    twig_poly_idx = info["twig_poly_idx"]
    n_islands = info["n_islands"]
    poly_island = info["poly_island"]
    island_tris = info["island_tris"]
    island_area = info["island_area"]
    total_twig_area = info["total_twig_area"]
    twig_verts = info["twig_verts"]
    twig_vert_island = info["twig_vert_island"]
    is_wood_vert = info["is_wood_vert"]
    co_base = info["co_base"]

    n_polys = is_twig_poly.size
    has_wood = bool(np.any(~is_twig_poly))
    has_twig = n_islands > 0

    wood_budget = max(1, int(round(0.2 * target_tris)))
    twig_budget = max(1, int(round(0.8 * target_tris)))

    # 1. Process wood separately first so it never exceeds ~20% of target
    wood_obj = None
    final_wood_tris = 0
    if has_wood:
        wood_obj = duplicate_mesh_object(orig_obj, f"{orig_obj.name}_{level_name}_wood")
        if has_twig:
            delete_faces(wood_obj, is_twig_poly)
        wood_target = wood_budget if has_twig else target_tris
        final_wood_tris = triangulate_and_decimate(wood_obj, wood_target)
        if final_wood_tris == 0:
            remove_object(wood_obj)
            wood_obj = None

    # 2. Process twigs: island selection, scaling, face deletion, decimation
    twig_obj = None
    kept_islands = 0
    scale_factor = 1.0
    if has_twig:
        desired_twig_tris = 3 * twig_budget
        total_twig_tris = int(island_tris.sum())

        if n_islands >= 200 and total_twig_tris > desired_twig_tris:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n_islands)
            cum = np.cumsum(island_tris[perm])
            k = int(np.searchsorted(cum, desired_twig_tris, side="left")) + 1
            k = min(k, n_islands)
            kept_island_mask = np.zeros(n_islands, dtype=bool)
            kept_island_mask[perm[:k]] = True
            kept_islands = k
            kept_twig_area = float(island_area[kept_island_mask].sum())
            if kept_twig_area > 0.0 and total_twig_area > kept_twig_area:
                raw_s = math.sqrt(total_twig_area / kept_twig_area) ** 0.85
                scale_factor = max(1.0, min(4.0, raw_s))
        else:
            kept_island_mask = np.ones(n_islands, dtype=bool)
            kept_islands = n_islands
            scale_factor = 1.0

        twig_obj = duplicate_mesh_object(orig_obj, f"{orig_obj.name}_{level_name}_twig")

        if scale_factor > 1.0001:
            co_scaled = co_base.copy()
            scalable = kept_island_mask[twig_vert_island] & (~is_wood_vert[twig_verts])
            kept_v = twig_verts[scalable]
            kept_vi = twig_vert_island[scalable]

            counts = np.bincount(kept_vi, minlength=n_islands).astype(np.float64)
            cx = np.bincount(kept_vi, weights=co_scaled[kept_v, 0], minlength=n_islands)
            cy = np.bincount(kept_vi, weights=co_scaled[kept_v, 1], minlength=n_islands)
            cz = np.bincount(kept_vi, weights=co_scaled[kept_v, 2], minlength=n_islands)

            valid = counts > 0
            centroids = np.zeros((n_islands, 3), dtype=np.float32)
            centroids[valid, 0] = (cx[valid] / counts[valid]).astype(np.float32)
            centroids[valid, 1] = (cy[valid] / counts[valid]).astype(np.float32)
            centroids[valid, 2] = (cz[valid] / counts[valid]).astype(np.float32)

            c_v = centroids[kept_vi]
            co_scaled[kept_v] = c_v + (co_scaled[kept_v] - c_v) * np.float32(scale_factor)

            twig_obj.data.vertices.foreach_set("co", co_scaled.ravel())
            twig_obj.data.update()
            del co_scaled, centroids, c_v

        keep_poly = np.zeros(n_polys, dtype=bool)
        keep_poly[twig_poly_idx] = kept_island_mask[poly_island]
        delete_faces(twig_obj, ~keep_poly)

        remaining_target = max(1, target_tris - final_wood_tris)
        twig_tris = triangulate_and_decimate(twig_obj, remaining_target)
        if twig_tris == 0:
            remove_object(twig_obj)
            twig_obj = None

    # 3. Combine wood and twigs into a single object
    if wood_obj is not None and twig_obj is not None:
        bpy.ops.object.select_all(action="DESELECT")
        wood_obj.select_set(True)
        twig_obj.select_set(True)
        bpy.context.view_layer.objects.active = twig_obj
        bpy.ops.object.join()
        final_obj = twig_obj
        wood_obj = None
    elif twig_obj is not None:
        final_obj = twig_obj
    elif wood_obj is not None:
        final_obj = wood_obj
    else:
        raise RuntimeError(f"Empty mesh after processing {orig_obj.name} ({level_name})")

    final_obj.name = f"{orig_obj.name}_{level_name}"

    # 4. Shade smooth
    final_mesh = final_obj.data
    final_tris = len(final_mesh.polygons)
    if final_tris > 0:
        final_mesh.polygons.foreach_set("use_smooth", np.ones(final_tris, dtype=bool))
        final_mesh.update()

    # 5. Export only this object as GLB
    bpy.ops.object.select_all(action="DESELECT")
    final_obj.hide_viewport = False
    final_obj.hide_set(False)
    final_obj.select_set(True)
    bpy.context.view_layer.objects.active = final_obj

    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        use_selection=True,
        export_image_format="AUTO",
        export_yup=True,
    )

    size_mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
    elapsed = time.perf_counter() - t0
    print(
        f"[tree_lod] {os.path.basename(out_path)} | variant={orig_obj.name} "
        f"islands={kept_islands}/{n_islands} scale={scale_factor:.2f} "
        f"wood_tris={final_wood_tris} final_tris={final_tris} "
        f"size={size_mb:.2f}MB time={elapsed:.2f}s",
        flush=True,
    )

    remove_object(final_obj)
    gc.collect()


def main():
    args = parse_args()
    gltf_path = os.path.abspath(args.gltf)
    out_dir = os.path.abspath(args.out_dir)

    if not os.path.isfile(gltf_path):
        raise FileNotFoundError(f"Input glTF not found: {gltf_path}")
    os.makedirs(out_dir, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    print(f"[tree_lod] importing {gltf_path}", flush=True)
    bpy.ops.import_scene.gltf(filepath=gltf_path)

    downscale_images(max_size=512)
    configure_materials()

    variants = sorted(
        [o for o in bpy.data.objects if o.type == "MESH"],
        key=lambda o: o.name,
    )[:3]
    if not variants:
        raise RuntimeError(f"No MESH objects found in {gltf_path}")

    print(
        f"[tree_lod] found {len(variants)} variant(s): {[o.name for o in variants]}",
        flush=True,
    )

    levels = [("near", args.near), ("far", args.far)]

    for idx, orig_obj in enumerate(variants):
        co_base = bake_and_center_mesh(orig_obj)
        info = analyze_variant(orig_obj.data, co_base)

        for level_idx, (level_name, target_tris) in enumerate(levels):
            out_path = os.path.join(out_dir, f"{args.name}_{idx}_{level_name}.glb")
            seed = 1000 + idx * 17 + level_idx
            build_lod_and_export(orig_obj, info, level_name, target_tris, out_path, seed)

        del info, co_base
        remove_object(orig_obj)
        gc.collect()


if __name__ == "__main__":
    main()
