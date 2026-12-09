import argparse
import json
import math
import os
import re
import sys
import time

import bpy
import bmesh  # noqa: F401
from mathutils import Euler, Matrix, Vector
import numpy as np


ASSET_NAMES = [
    "main_peak",
    "right_col_ridge",
    "foreground_snow_ridges",
    "generic_alpine_mountain",
    "mountain_hut",
    "village_house",
]

ROCK_ASSETS = {
    "main_peak",
    "right_col_ridge",
    "foreground_snow_ridges",
    "generic_alpine_mountain",
}

TERRAIN_X_MIN = -10000.0
TERRAIN_X_MAX = 10000.0
TERRAIN_Y_MIN = -7000.0
TERRAIN_Y_MAX = 13000.0
TERRAIN_CX = 0.0
TERRAIN_CY = 3000.0
TERRAIN_QUADS = 400
APRON_RADIUS = 45000.0

SUN_AZIMUTH_DEG = 235.0
SUN_ELEVATION_DEG = 32.0
SUN_STRENGTH = 4.0
SUN_ANGLE_DEG = 3.0
SKY_HEX = "#aab4c4"
SKY_STRENGTH = 0.9


def hex_to_srgb_float(hex_str: str) -> np.ndarray:
    s = hex_str.lstrip("#")
    return np.array(
        [int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0],
        dtype=np.float32,
    )


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def compass_to_sun_dir(az_deg: float, el_deg: float) -> Vector:
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    return Vector((
        math.cos(el) * math.sin(az),
        math.cos(el) * math.cos(az),
        math.sin(el),
    )).normalized()


def _value_noise_2d(x: np.ndarray, y: np.ndarray, cell_size: float, seed: int) -> np.ndarray:
    """Deterministic smooth 2D value noise in [-1, 1] without grid-aliasing artifacts."""
    gx = x / cell_size
    gy = y / cell_size
    ix = np.floor(gx).astype(np.int64)
    iy = np.floor(gy).astype(np.int64)
    fx = gx - ix
    fy = gy - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)

    def h2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        n = (a * 374761393 + b * 668265263 + seed * 1442695041) & 0xFFFFFFFF
        n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
        n = n ^ (n >> 16)
        return (n.astype(np.float64) / 2147483647.5) - 1.0

    v00 = h2(ix, iy)
    v10 = h2(ix + 1, iy)
    v01 = h2(ix, iy + 1)
    v11 = h2(ix + 1, iy + 1)

    vx0 = v00 * (1.0 - ux) + v10 * ux
    vx1 = v01 * (1.0 - ux) + v11 * ux
    return vx0 * (1.0 - uy) + vx1 * uy


def _terrain_noise(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Deterministic 1.5 km-scale multi-octave alpine noise (~[-60, +60] m)."""
    n1 = _value_noise_2d(x, y, 1500.0, seed=101)
    n2 = _value_noise_2d(x, y, 750.0, seed=211)
    n3 = _value_noise_2d(x, y, 360.0, seed=307)
    return 44.0 * n1 + 14.0 * n2 + 6.0 * n3


def eval_terrain_height(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Analytic base terrain height h(x, y) in metres."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    # 1. Trough at y 3000..5000 (~ -260 m), dropping smoothly from the origin knoll
    #    so no flat lip blocks the camera's lower rays, and rising back to ~0 m by y 6500.
    trough_start = 0.5 * (1.0 + np.tanh((y - 1150.0) / 550.0))
    trough_end = 0.5 * (1.0 - np.tanh((y - 5450.0) / 620.0))
    trough = -260.0 * trough_start * trough_end

    # 2. Ground at ~0 m under the range (y 6500..8500), rising to +200 m from y 9000 northward
    north_rise = 200.0 * (0.5 * (1.0 + np.tanh((y - 9100.0) / 900.0)))

    # 3. Undulating terrain behind the camera (y < -400), -200 to +150 m
    behind_mask = 0.5 * (1.0 + np.tanh((-y - 800.0) / 800.0))
    behind_undul = behind_mask * (
        -25.0
        + 125.0 * _value_noise_2d(x, y, 2500.0, seed=409)
        + 55.0 * _value_noise_2d(x, y, 1150.0, seed=503)
    )

    z = trough + north_rise + behind_undul

    # 4. Broad side valleys at az 90 deg (+X) and az 250 deg (WSW), target z ~ -350 m
    for az_deg in (90.0, 250.0):
        az = math.radians(az_deg)
        ux, uy = math.sin(az), math.cos(az)
        s = x * ux + y * uy
        p = -x * uy + y * ux
        v_mask = (
            0.5
            * (1.0 + np.tanh((s - 3200.0) / 1200.0))
            * np.exp(-0.5 * (p / 2200.0) ** 2)
        )
        blend = 0.90 * v_mask
        z = z * (1.0 - blend) + (-350.0) * blend

    # 5. Village basin centred at (-5500, -3500), z = -450 m, ~2.5 km wide
    r_vil = np.hypot(x + 5500.0, y + 3500.0)
    vil_mask = np.exp(-0.5 * (r_vil / 1450.0) ** 4)
    z = z * (1.0 - vil_mask) + (-450.0) * vil_mask

    # 6. 1.5 km-scale noise (+-60 m), damped at the camera knoll and village floor
    r_origin = np.hypot(x, y)
    knoll_damp = 1.0 - np.exp(-0.5 * (r_origin / 420.0) ** 2)
    vil_damp = 1.0 - 0.88 * vil_mask
    z = z + _terrain_noise(x, y) * knoll_damp * vil_damp

    # 7. Anchor camera knoll at the origin to z = 0 m
    knoll_anchor = np.exp(-0.5 * (r_origin / 320.0) ** 2)
    z = z * (1.0 - knoll_anchor)

    return z


def eval_terrain_color_srgb(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Compute per-vertex sRGB colours (float32 in [0, 1], shape (..., 3))."""
    eps = 25.0
    dh_dx = (eval_terrain_height(x + eps, y) - eval_terrain_height(x - eps, y)) / (2.0 * eps)
    dh_dy = (eval_terrain_height(x, y + eps) - eval_terrain_height(x, y - eps)) / (2.0 * eps)

    inv_len = 1.0 / np.sqrt(dh_dx * dh_dx + dh_dy * dh_dy + 1.0)
    nx = -dh_dx * inv_len
    ny = -dh_dy * inv_len
    nz = inv_len
    slope_deg = np.degrees(np.arccos(np.clip(nz, 0.0, 1.0)))

    sun_v = compass_to_sun_dir(SUN_AZIMUTH_DEG, SUN_ELEVATION_DEG)
    sun_dot = np.clip(nx * sun_v.x + ny * sun_v.y + nz * sun_v.z, 0.0, 1.0)
    shade_t = np.clip((sun_dot - 0.10) / 0.70, 0.0, 1.0)[..., None]

    # Palette (sRGB float)
    c_snow_lit = hex_to_srgb_float("#f3f5f9")
    c_snow_shd = hex_to_srgb_float("#b8c2d6")
    c_forest = hex_to_srgb_float("#3d4a3a")
    c_meadow1 = hex_to_srgb_float("#6b7355")
    c_meadow2 = hex_to_srgb_float("#9aa08a")
    c_rock_lit = hex_to_srgb_float("#6e6862")
    c_rock_shd = hex_to_srgb_float("#4a4642")

    snow_col = c_snow_shd * (1.0 - shade_t) + c_snow_lit * shade_t
    rock_col = c_rock_shd * (1.0 - shade_t) + c_rock_lit * shade_t

    # Organic value noise for speckles, meadow patches, and band edge jitter
    speckle = 0.5 + 0.35 * _value_noise_2d(x, y, 220.0, seed=701) + 0.15 * _value_noise_2d(x, y, 110.0, seed=709)
    patch = 0.5 + 0.35 * _value_noise_2d(x, y, 650.0, seed=809) + 0.15 * _value_noise_2d(x, y, 280.0, seed=821)
    band_jitter = 18.0 * _value_noise_2d(x, y, 520.0, seed=907)
    z_eff = z + band_jitter

    # Forest speckled with snow (-150 to -350)
    snow_speck_mask = np.clip((speckle - 0.50) / 0.28, 0.0, 1.0)[..., None]
    forest_lit = c_forest * (0.78 + 0.30 * shade_t)
    forest_col = forest_lit * (1.0 - 0.45 * snow_speck_mask) + snow_col * (0.45 * snow_speck_mask)

    # Meadow below -380
    meadow_t = np.clip((patch - 0.38) / 0.32, 0.0, 1.0)[..., None]
    meadow_col = (c_meadow1 * (1.0 - meadow_t) + c_meadow2 * meadow_t) * (0.82 + 0.25 * shade_t)

    # Blend elevation bands
    t_snow_forest = np.clip((-150.0 - z_eff) / 200.0, 0.0, 1.0)[..., None]
    col = snow_col * (1.0 - t_snow_forest) + forest_col * t_snow_forest

    t_forest_meadow = np.clip((-350.0 - z_eff) / 30.0, 0.0, 1.0)[..., None]
    col = col * (1.0 - t_forest_meadow) + meadow_col * t_forest_meadow

    # Steep slopes (> 40 deg) get rock
    t_rock = np.clip((slope_deg - 36.0) / 8.0, 0.0, 1.0)[..., None]
    col = col * (1.0 - t_rock) + rock_col * t_rock

    return np.clip(col, 0.0, 1.0).astype(np.float32)


def make_vertex_color_material(name: str, attr_name: str = "Col", roughness: float = 0.88):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    bsdf.inputs["Roughness"].default_value = roughness

    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.location = (-200, 0)
    vc.layer_name = attr_name

    nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_grid_mesh(name: str, X: np.ndarray, Y: np.ndarray, Z: np.ndarray, col_srgb: np.ndarray, mat):
    ny, nx = X.shape
    n_verts = ny * nx
    coords = np.column_stack((X.ravel(), Y.ravel(), Z.ravel())).astype(np.float32)

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(n_verts)
    mesh.vertices.foreach_set("co", coords.ravel())

    iy = np.arange(ny - 1, dtype=np.int32)[:, None]
    ix = np.arange(nx - 1, dtype=np.int32)[None, :]
    v00 = iy * nx + ix
    v10 = v00 + 1
    v11 = v00 + nx + 1
    v01 = v00 + nx
    quads = np.stack((v00, v10, v11, v01), axis=-1).reshape(-1, 4)
    n_quads = quads.shape[0]

    mesh.loops.add(n_quads * 4)
    mesh.loops.foreach_set("vertex_index", quads.ravel())

    mesh.polygons.add(n_quads)
    mesh.polygons.foreach_set("loop_start", np.arange(0, n_quads * 4, 4, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(n_quads, 4, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(n_quads, dtype=bool))

    col_lin = srgb_to_linear(col_srgb.reshape(-1, 3))
    rgba = np.ones((n_verts, 4), dtype=np.float32)
    rgba[:, :3] = col_lin

    col_attr = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
    col_attr.data.foreach_set("color", rgba.ravel())
    mesh.color_attributes.active_color = col_attr
    mesh.color_attributes.render_color_index = 0

    mesh.materials.append(mat)
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def build_apron_mesh(name: str, mat):
    """Outer apron ring stitched vertex-for-vertex to the 400x400 inner grid out to 45 km."""
    half = 10000.0
    per_side = TERRAIN_QUADS
    t = np.linspace(-half, half, per_side, endpoint=False)
    bottom = np.column_stack((t, np.full_like(t, -half)))
    right = np.column_stack((np.full_like(t, half), t))
    top = np.column_stack((-t, np.full_like(t, half)))
    left = np.column_stack((np.full_like(t, -half), -t))
    inner_xy = np.vstack((bottom, right, top, left))

    n_ang = inner_xy.shape[0]
    radii_inner = np.hypot(inner_xy[:, 0], inner_xy[:, 1])
    dir_xy = inner_xy / radii_inner[:, None]

    n_rings = 16
    u = np.linspace(0.0, 1.0, n_rings) ** 1.7
    r_grid = radii_inner[None, :] * (1.0 - u[:, None]) + APRON_RADIUS * u[:, None]

    X = TERRAIN_CX + dir_xy[None, :, 0] * r_grid
    Y = TERRAIN_CY + dir_xy[None, :, 1] * r_grid
    Z = eval_terrain_height(X, Y)
    col_srgb = eval_terrain_color_srgb(X, Y, Z)

    n_verts = n_rings * n_ang
    coords = np.column_stack((X.ravel(), Y.ravel(), Z.ravel())).astype(np.float32)

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(n_verts)
    mesh.vertices.foreach_set("co", coords.ravel())

    ir = np.arange(n_rings - 1, dtype=np.int32)[:, None]
    ia = np.arange(n_ang, dtype=np.int32)[None, :]
    ia_next = (ia + 1) % n_ang

    v00 = ir * n_ang + ia
    v10 = ir * n_ang + ia_next
    v11 = (ir + 1) * n_ang + ia_next
    v01 = (ir + 1) * n_ang + ia
    quads = np.stack((v00, v10, v11, v01), axis=-1).reshape(-1, 4)
    n_quads = quads.shape[0]

    mesh.loops.add(n_quads * 4)
    mesh.loops.foreach_set("vertex_index", quads.ravel())

    mesh.polygons.add(n_quads)
    mesh.polygons.foreach_set("loop_start", np.arange(0, n_quads * 4, 4, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(n_quads, 4, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(n_quads, dtype=bool))

    col_lin = srgb_to_linear(col_srgb.reshape(-1, 3))
    rgba = np.ones((n_verts, 4), dtype=np.float32)
    rgba[:, :3] = col_lin

    col_attr = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
    col_attr.data.foreach_set("color", rgba.ravel())
    mesh.color_attributes.active_color = col_attr
    mesh.color_attributes.render_color_index = 0

    mesh.materials.append(mat)
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def ensure_rock_vertex_color(mesh: bpy.types.Mesh):
    """Ensure rock asset meshes render their vertex colour attribute in Cycles."""
    if not mesh.color_attributes:
        return
    attr_idx = 0
    for idx, attr in enumerate(mesh.color_attributes):
        if attr.name in ("Col", "COLOR_0"):
            attr_idx = idx
            break
    attr = mesh.color_attributes[attr_idx]
    mesh.color_attributes.active_color = attr
    mesh.color_attributes.render_color_index = attr_idx

    if not mesh.materials:
        mesh.materials.append(make_vertex_color_material(f"{mesh.name}_rock", attr.name, roughness=0.85))
        return

    for mat in mesh.materials:
        if mat is None:
            continue
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if bsdf is None:
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.inputs["Roughness"].default_value = 0.85
        if out is None:
            out = nt.nodes.new("ShaderNodeOutputMaterial")
        if not out.inputs["Surface"].is_linked:
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        base_in = bsdf.inputs["Base Color"]
        needs_relink = True
        if base_in.is_linked:
            from_node = base_in.links[0].from_node
            if from_node.type == "VERTEX_COLOR":
                if not from_node.layer_name or from_node.layer_name not in mesh.color_attributes:
                    from_node.layer_name = attr.name
                needs_relink = False
            elif from_node.type == "ATTRIBUTE":
                if from_node.attribute_name in mesh.color_attributes:
                    needs_relink = False

        if needs_relink:
            for link in list(base_in.links):
                nt.links.remove(link)
            vc = nt.nodes.new("ShaderNodeVertexColor")
            vc.layer_name = attr.name
            vc.location = (bsdf.location.x - 300, bsdf.location.y)
            nt.links.new(vc.outputs["Color"], base_in)


def load_assets(assets_dir: str):
    """Import all GLB assets, bake any parent transform into mesh data, and hide templates."""
    template_col = bpy.data.collections.new("Asset_Templates")
    bpy.context.scene.collection.children.link(template_col)
    template_col.hide_render = True
    template_col.hide_viewport = True

    catalog = {}
    for asset_name in ASSET_NAMES:
        glb_path = os.path.join(assets_dir, f"{asset_name}.glb")
        if not os.path.isfile(glb_path):
            raise FileNotFoundError(f"Missing required asset GLB: {glb_path}")

        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=glb_path)
        new_objs = [o for o in bpy.data.objects if o not in before]

        variants = []
        pattern = re.compile(rf"^{re.escape(asset_name)}_(\d+)(?:\.\d+)?$")
        mesh_objs = [o for o in new_objs if o.type == "MESH"]

        for obj in new_objs:
            for col in list(obj.users_collection):
                col.objects.unlink(obj)
            template_col.objects.link(obj)
            obj.hide_render = True
            obj.hide_viewport = True

        for obj in mesh_objs:
            m = pattern.match(obj.name)
            idx = int(m.group(1)) if m else len(variants)

            mw = obj.matrix_world.copy()
            if obj.parent is not None:
                obj.parent = None
            if mw != Matrix.Identity(4):
                obj.data.transform(mw)
                obj.data.update()
            obj.matrix_world = Matrix.Identity(4)

            if asset_name in ROCK_ASSETS:
                ensure_rock_vertex_color(obj.data)

            verts = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
            obj.data.vertices.foreach_get("co", verts)
            verts = verts.reshape(-1, 3)
            if len(verts):
                z_min = float(verts[:, 2].min())
                z_max = float(verts[:, 2].max())
                height = max(z_max - z_min, 0.1)
                top_idx = int(np.argmax(verts[:, 2]))
                summit_local = (
                    float(verts[top_idx, 0]),
                    float(verts[top_idx, 1]),
                    float(verts[top_idx, 2]),
                )
                flatness = float(np.mean(verts[:, 2] > (z_min + 0.90 * height)))
                span_x = float(verts[:, 0].max() - verts[:, 0].min())
                span_y = float(verts[:, 1].max() - verts[:, 1].min())
            else:
                z_min, z_max, height = 0.0, 1.0, 1.0
                summit_local = (0.0, 0.0, 1.0)
                flatness = 0.0
                span_x, span_y = 1.0, 1.0

            obj.data.calc_loop_triangles()
            tri_count = len(obj.data.loop_triangles)

            variants.append({
                "index": idx,
                "mesh": obj.data,
                "height": height,
                "z_min": z_min,
                "z_max": z_max,
                "summit_local": summit_local,
                "flatness": flatness,
                "span_x": span_x,
                "span_y": span_y,
                "tris": tri_count,
            })

        if not variants:
            raise RuntimeError(f"No mesh variants found in {glb_path}")

        variants.sort(key=lambda v: v["index"])
        catalog[asset_name] = variants

    return catalog


def place_instance(catalog, asset_name: str, variant_idx: int, x: float, y: float, z: float, yaw_deg: float, scale: float, name_suffix: str, placements_log: list):
    variants = catalog[asset_name]
    var = variants[variant_idx % len(variants)]
    obj = bpy.data.objects.new(f"{asset_name}_{var['index']}_{name_suffix}", var["mesh"])
    obj.location = (float(x), float(y), float(z))
    obj.rotation_euler = Euler((0.0, 0.0, math.radians(yaw_deg)), "XYZ")
    obj.scale = (float(scale), float(scale), float(scale))
    bpy.context.scene.collection.objects.link(obj)
    placements_log.append([
        asset_name,
        int(var["index"]),
        round(float(x), 3),
        round(float(y), 3),
        round(float(z), 3),
        round(float(yaw_deg), 3),
        round(float(scale), 4),
    ])
    return obj


def raycast_highest_z(x: float, y: float, target_objs: list, fallback_z: float):
    """Raycast straight down from z=5000 across all target_objs and return (highest_z, hit_name)."""
    bpy.context.view_layer.update()
    origin_w = Vector((float(x), float(y), 5000.0))
    dir_w = Vector((0.0, 0.0, -1.0))

    best_z = None
    best_name = None
    for obj in target_objs:
        if obj is None:
            continue
        inv_m = obj.matrix_world.inverted()
        orig_l = inv_m @ origin_w
        dir_l = (inv_m.to_3x3() @ dir_w).normalized()
        hit, loc_l, _norm, _idx = obj.ray_cast(orig_l, dir_l)
        if hit:
            loc_w = obj.matrix_world @ loc_l
            if best_z is None or loc_w.z > best_z:
                best_z = float(loc_w.z)
                best_name = obj.name

    if best_z is not None:
        return best_z, best_name

    depsgraph = bpy.context.evaluated_depsgraph_get()
    hit, loc_w, _norm, _idx, hit_obj, _mat = bpy.context.scene.ray_cast(depsgraph, origin_w, dir_w)
    if hit:
        return float(loc_w.z), hit_obj.name if hit_obj else "scene"
    return float(fallback_z), "fallback"


def _local_min_terrain(x: float, y: float, radius: float = 450.0) -> float:
    pts_x = np.array([x, x + radius, x - radius, x, x], dtype=np.float64)
    pts_y = np.array([y, y, y, y + radius, y - radius], dtype=np.float64)
    return float(np.min(eval_terrain_height(pts_x, pts_y)))


def build_placements(catalog, terrain_obj):
    placements = []
    counts = {name: 0 for name in ASSET_NAMES}
    total_tris = 0

    def add(asset_name, var_idx, x, y, z, yaw_deg, scale):
        nonlocal total_tris
        idx = counts[asset_name]
        obj = place_instance(catalog, asset_name, var_idx, x, y, z, yaw_deg, scale, f"{idx:03d}", placements)
        counts[asset_name] += 1
        var = catalog[asset_name][var_idx % len(catalog[asset_name])]
        total_tris += var["tris"]
        return obj

    # --- 1. Main peak (front -Y face at yaw 0, summit aligned to x=-60, z=970) ---
    mp_vars = catalog["main_peak"]
    mp_var_idx = 0
    mp_var = mp_vars[mp_var_idx]
    mp_yaw = 0.0
    sx, sy, sz = mp_var["summit_local"]
    mp_scale = 0.95
    mp_x = -60.0 - sx * mp_scale
    mp_y = 7000.0
    mp_ground = _local_min_terrain(mp_x, mp_y, radius=650.0)
    mp_z = 970.0 - sz * mp_scale
    max_mp_z = mp_ground - 0.06 * mp_var["height"] * mp_scale
    if mp_z > max_mp_z:
        mp_z = max_mp_z
        mp_scale = (970.0 - mp_z) / max(sz, 1.0)
        mp_x = -60.0 - sx * mp_scale
    main_peak_obj = add("main_peak", mp_var_idx, mp_x, mp_y, mp_z, mp_yaw, mp_scale)
    print(
        f"main_peak placed: var={mp_var_idx} pos=({mp_x:.1f}, {mp_y:.1f}, {mp_z:.1f}) "
        f"scale={mp_scale:.3f} summit_world=({mp_x + sx * mp_scale:.1f}, {mp_y + sy * mp_scale:.1f}, {mp_z + sz * mp_scale:.1f})"
    )

    # --- 2. Left jagged ridge at (-1500, 7200), yaw 180, crest ~ z 560 ---
    # Pick the sharpest (lowest flatness) generic_alpine_mountain variant, avoiding flat-walled snow blocks
    gam_vars = catalog["generic_alpine_mountain"]
    left_var_idx = int(np.argmin([v["flatness"] for v in gam_vars]))
    left_var = gam_vars[left_var_idx]
    left_ground = _local_min_terrain(-1500.0, 7200.0, radius=550.0)
    left_scale = 0.80
    left_z = 560.0 - left_var["z_max"] * left_scale
    if left_z > left_ground - 0.08 * left_var["height"] * left_scale:
        left_z = left_ground - 0.08 * left_var["height"] * left_scale
        left_scale = (560.0 - left_z) / max(left_var["z_max"], 1.0)
    left_ridge_obj = add("generic_alpine_mountain", left_var_idx, -1500.0, 7200.0, left_z, 180.0, left_scale)

    # --- 3. Right snowy ridge at (1600, 7300), yaw 15 deg, crest ~ z 515 + extension at (2600, 7600) ---
    rc_vars = catalog["right_col_ridge"]
    right_var_idx = 0
    right_var = rc_vars[right_var_idx]
    right_ground = _local_min_terrain(1600.0, 7300.0, radius=550.0)
    right_scale = 0.95
    right_z = 515.0 - right_var["z_max"] * right_scale
    if right_z > right_ground - 0.08 * right_var["height"] * right_scale:
        right_z = right_ground - 0.08 * right_var["height"] * right_scale
        right_scale = (515.0 - right_z) / max(right_var["z_max"], 1.0)
    right_col_obj = add("right_col_ridge", right_var_idx, 1600.0, 7300.0, right_z, 15.0, right_scale)

    ext_var_idx = 1 if len(rc_vars) > 1 else 0
    ext_var = rc_vars[ext_var_idx]
    ext_scale = 0.90
    ext_ground = _local_min_terrain(2600.0, 7600.0, radius=550.0)
    ext_z = ext_ground - 0.08 * ext_var["height"] * ext_scale
    add("right_col_ridge", ext_var_idx, 2600.0, 7600.0, ext_z, -15.0, ext_scale)

    # --- 4. Foreground snow ridges filling lower ~38% of frame, sunk >= 10% ---
    fg_vars = catalog["foreground_snow_ridges"]
    fg0_var = fg_vars[0]
    fg0_scale = 1.80
    fg0_ground = _local_min_terrain(0.0, 3600.0, radius=500.0)
    fg0_z = min(-240.0, fg0_ground - 0.10 * fg0_var["height"] * fg0_scale)
    # Ensure crest reaches ~150-180 m while staying sunk >= 10%
    if fg0_z + fg0_var["z_max"] * fg0_scale < 150.0:
        fg0_scale = (165.0 - fg0_z) / max(fg0_var["z_max"], 1.0)
    add("foreground_snow_ridges", 0, 0.0, 3600.0, fg0_z, 0.0, fg0_scale)

    fg1_idx = 1 if len(fg_vars) > 1 else 0
    fg1_var = fg_vars[fg1_idx]
    fg1_scale = 1.50
    fg1_ground = _local_min_terrain(900.0, 3200.0, radius=450.0)
    fg1_z = min(-240.0, fg1_ground - 0.10 * fg1_var["height"] * fg1_scale)
    if fg1_z + fg1_var["z_max"] * fg1_scale < 145.0:
        fg1_scale = (160.0 - fg1_z) / max(fg1_var["z_max"], 1.0)
    add("foreground_snow_ridges", fg1_idx, 900.0, 3200.0, fg1_z, 20.0, fg1_scale)

    # --- 5. Mountain huts (raycast onto final supporting surfaces, sink 0.5 m) ---
    hut_var = catalog["mountain_hut"][0]
    hut_r_hit, hut_r_surf = raycast_highest_z(
        1000.0, 7300.0, [right_col_obj, main_peak_obj, terrain_obj], float(eval_terrain_height(1000.0, 7300.0))
    )
    hut_r_z = hut_r_hit - hut_var["z_min"] - 0.5
    add("mountain_hut", 0, 1000.0, 7300.0, hut_r_z, -10.0, 1.0)
    print(f"Hut right placed at z={hut_r_z:.2f} on {hut_r_surf}")

    hut_l_hit, hut_l_surf = raycast_highest_z(
        -900.0, 6500.0, [main_peak_obj, left_ridge_obj, terrain_obj], float(eval_terrain_height(-900.0, 6500.0))
    )
    hut_l_z = hut_l_hit - hut_var["z_min"] - 0.5
    add("mountain_hut", 0, -900.0, 6500.0, hut_l_z, 15.0, 1.0)
    print(f"Hut left placed at z={hut_l_z:.2f} on {hut_l_surf}")

    # --- 6. Backdrop rings: 20 items at d = 12/18/26 km, az every ~15 deg +-5 deg, >= 3 km spacing ---
    rng = np.random.default_rng(7321)
    ring_pool = []
    max_uses = {}
    for i, var in enumerate(gam_vars):
        key = ("generic_alpine_mountain", i)
        ring_pool.append(key)
        # Cap flat-topped mesas (high top-10% vertex fraction) at 2 uses max
        max_uses[key] = 2 if var["flatness"] > 0.055 else 8
    for i, _var in enumerate(rc_vars):
        key = ("right_col_ridge", i)
        ring_pool.append(key)
        # Cap ridge/sawtooth variants at 2 uses max
        max_uses[key] = 2

    use_counts = {k: 0 for k in ring_pool}
    ring_distances = [12000.0, 18000.0, 26000.0]
    placed_ring_xy = [(mp_x, mp_y), (-1500.0, 7200.0), (1600.0, 7300.0), (2600.0, 7600.0)]

    # 20 azimuth slots skipping the photo sky corridor (-18..+18 deg)
    base_azs = np.linspace(22.0, 338.0, 20)
    ring_cycle = [ring_distances[i % 3] for i in range(len(base_azs))]
    rng.shuffle(ring_cycle)

    prev_choice = None
    for idx, base_az in enumerate(base_azs):
        d_base = ring_cycle[idx]
        for _attempt in range(30):
            az_deg = float(base_az + rng.uniform(-5.0, 5.0))
            d = float(d_base + rng.uniform(-1000.0, 1000.0))
            az = math.radians(az_deg)
            mx = d * math.sin(az)
            my = d * math.cos(az)

            if any(math.hypot(mx - px, my - py) < 3000.0 for px, py in placed_ring_xy):
                continue

            candidates = [
                c for c in ring_pool
                if c != prev_choice and use_counts[c] < max_uses[c]
            ]
            if not candidates:
                candidates = [c for c in ring_pool if c != prev_choice]
            if not candidates:
                candidates = ring_pool
            choice = candidates[int(rng.integers(0, len(candidates)))]
            asset_name, var_idx = choice

            sc = float(rng.uniform(0.80, 1.60))
            yaw = float(rng.uniform(0.0, 360.0))
            var_h = catalog[asset_name][var_idx]["height"]
            h_min = _local_min_terrain(mx, my, radius=600.0)
            mz = h_min - 0.08 * var_h * sc

            add(asset_name, var_idx, mx, my, mz, yaw, sc)
            placed_ring_xy.append((mx, my))
            use_counts[choice] += 1
            prev_choice = choice
            break

    # --- 7. Village in basin centred at (-5500, -3500), z = -450 m (30 houses + 1 church) ---
    house_vars = catalog["village_house"]
    n_house_vars = len(house_vars)
    vil_cx, vil_cy = -5500.0, -3500.0

    # Church at village centre (tallest variant, scaled up)
    church_var_idx = int(np.argmax([v["height"] for v in house_vars]))
    church_sc = 1.60
    church_hit, _ = raycast_highest_z(
        vil_cx, vil_cy, [terrain_obj], float(eval_terrain_height(vil_cx, vil_cy))
    )
    church_z = church_hit - house_vars[church_var_idx]["z_min"] * church_sc - 0.5
    add("village_house", church_var_idx, vil_cx, vil_cy, church_z, float(rng.uniform(0.0, 360.0)), church_sc)

    placed_houses = [(vil_cx, vil_cy)]
    target_houses = 30
    attempts = 0
    while len(placed_houses) - 1 < target_houses and attempts < 1200:
        attempts += 1
        rad = float(rng.uniform(60.0, 1200.0))
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        hx = vil_cx + rad * math.cos(ang)
        hy = vil_cy + rad * math.sin(ang)

        if any(math.hypot(hx - px, hy - py) < 42.0 for px, py in placed_houses):
            continue

        placed_houses.append((hx, hy))
        var_idx = int(rng.integers(0, n_house_vars))
        sc = float(rng.uniform(1.00, 1.30))
        yaw = float(rng.uniform(0.0, 360.0))
        h_hit, _ = raycast_highest_z(hx, hy, [terrain_obj], float(eval_terrain_height(hx, hy)))
        hz = h_hit - house_vars[var_idx]["z_min"] * sc - 0.5
        add("village_house", var_idx, hx, hy, hz, yaw, sc)

    return main_peak_obj, placements, counts, total_tris


def setup_lighting_and_world(scene):
    world = bpy.data.worlds.new("SkyWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    sky_lin = srgb_to_linear(hex_to_srgb_float(SKY_HEX))
    bg.inputs["Color"].default_value = (float(sky_lin[0]), float(sky_lin[1]), float(sky_lin[2]), 1.0)
    bg.inputs["Strength"].default_value = SKY_STRENGTH
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    sun_data = bpy.data.lights.new(name="Sun", type="SUN")
    sun_data.energy = SUN_STRENGTH
    sun_data.angle = math.radians(SUN_ANGLE_DEG)
    sun_obj = bpy.data.objects.new(name="Sun", object_data=sun_data)
    scene.collection.objects.link(sun_obj)

    sun_dir = compass_to_sun_dir(SUN_AZIMUTH_DEG, SUN_ELEVATION_DEG)
    sun_obj.rotation_euler = (-sun_dir).to_track_quat("-Z", "Y").to_euler()
    return sun_obj


def setup_render(scene, samples: int):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 3
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 3
    scene.cycles.sample_clamp_indirect = 2.0

    scene.render.threads_mode = "AUTO"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 92


def make_camera(name: str, location, rotation_euler, fov_deg: float, sensor_fit: str = "HORIZONTAL", clip_end: float = 120000.0):
    cam_data = bpy.data.cameras.new(name)
    cam_data.clip_start = 5.0
    cam_data.clip_end = clip_end
    cam_data.sensor_fit = sensor_fit
    cam_data.sensor_width = 36.0
    cam_data.sensor_height = 24.0
    if sensor_fit == "VERTICAL":
        cam_data.lens = cam_data.sensor_height / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    else:
        cam_data.lens = cam_data.sensor_width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))

    cam_obj = bpy.data.objects.new(name, cam_data)
    cam_obj.location = location
    cam_obj.rotation_euler = rotation_euler
    bpy.context.scene.collection.objects.link(cam_obj)
    return cam_obj


def look_at_euler(pos: Vector, target: Vector) -> Euler:
    direction = (target - pos).normalized()
    return direction.to_track_quat("-Z", "Y").to_euler()


def build_cameras(catalog, main_peak_obj):
    cameras = {}

    # 1. Photo camera: (0, 0, 30), pitch +5 deg, yaw 0 (+Y), VFOV 16 deg, vertical fit
    photo_cam = make_camera(
        "cam_photo",
        location=(0.0, 0.0, 30.0),
        rotation_euler=Euler((math.radians(95.0), 0.0, 0.0), "XYZ"),
        fov_deg=16.0,
        sensor_fit="VERTICAL",
    )
    cameras["photo"] = (photo_cam, 1200, 800)

    # Focus point F = base of main peak
    fx = float(main_peak_obj.location.x)
    fy = float(main_peak_obj.location.y)
    fz = float(eval_terrain_height(fx, fy))
    focus = Vector((fx, fy, fz))
    D = math.hypot(fx, fy)

    mp_var = catalog["main_peak"][0]
    summit_z = float(main_peak_obj.location.z) + mp_var["z_max"] * float(main_peak_obj.scale.z)
    orbit_target = Vector((fx, fy, fz + (summit_z - fz) / 3.0))

    u0 = Vector((-fx, -fy)).normalized()
    orbit_r = 1.6 * D
    orbit_z = fz + 0.45 * D

    for idx, az_deg in enumerate((0.0, 90.0, 180.0, 270.0)):
        ang = math.radians(az_deg)
        dx = u0.x * math.cos(ang) + u0.y * math.sin(ang)
        dy = -u0.x * math.sin(ang) + u0.y * math.cos(ang)
        pos = Vector((fx + orbit_r * dx, fy + orbit_r * dy, orbit_z))
        cam = make_camera(
            f"cam_orbit{idx}",
            location=pos,
            rotation_euler=look_at_euler(pos, orbit_target),
            fov_deg=45.0,
            sensor_fit="HORIZONTAL",
        )
        cameras[f"orbit{idx}"] = (cam, 960, 640)

    # Drone camera: 2.2 * D above F looking straight down, 50 deg FOV
    drone_cam = make_camera(
        "cam_drone",
        location=(fx, fy, fz + 2.2 * D),
        rotation_euler=Euler((0.0, 0.0, 0.0), "XYZ"),
        fov_deg=50.0,
        sensor_fit="HORIZONTAL",
    )
    cameras["drone"] = (drone_cam, 960, 640)

    return cameras, focus


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    parser = argparse.ArgumentParser(description="Build and render Julian Alps winter scene.")
    parser.add_argument("--assets", required=True, help="Folder containing asset GLBs")
    parser.add_argument("--out", required=True, help="Output folder")
    parser.add_argument(
        "--views",
        default="photo,orbit0,orbit1,orbit2,orbit3,drone",
        help="Comma-separated list of views to render",
    )
    parser.add_argument("--samples", type=int, default=24, help="Cycles samples")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    requested_views = [v.strip() for v in args.views.split(",") if v.strip()]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # 1. Verify terrain relief before building/placing anything
    h_origin = float(eval_terrain_height(0.0, 0.0))
    h_trough = float(eval_terrain_height(0.0, 4000.0))
    h_range = float(eval_terrain_height(0.0, 7500.0))
    h_north = float(eval_terrain_height(0.0, 10500.0))
    h_basin = float(eval_terrain_height(-5500.0, -3500.0))
    print(
        f"Terrain check: origin={h_origin:.1f}m, trough(0,4000)={h_trough:.1f}m, "
        f"range(0,7500)={h_range:.1f}m, north(0,10500)={h_north:.1f}m, basin(-5500,-3500)={h_basin:.1f}m"
    )
    if h_trough > -180.0:
        raise RuntimeError(f"Terrain trough at (0, 4000) too shallow: {h_trough:.1f}m (expected ~ -260m)")

    # 2. Build base terrain (400x400 quads, 20x20 km centred at (0, 3000)) + 45 km stitched apron
    nx = TERRAIN_QUADS + 1
    ny = TERRAIN_QUADS + 1
    xs = np.linspace(TERRAIN_X_MIN, TERRAIN_X_MAX, nx, dtype=np.float64)
    ys = np.linspace(TERRAIN_Y_MIN, TERRAIN_Y_MAX, ny, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    Z = eval_terrain_height(X, Y)
    col_srgb = eval_terrain_color_srgb(X, Y, Z)

    terrain_mat = make_vertex_color_material("terrain_mat", "Col", roughness=0.88)
    terrain_obj = build_grid_mesh("terrain", X, Y, Z, col_srgb, terrain_mat)
    build_apron_mesh("terrain_apron", terrain_mat)

    np.save(os.path.join(args.out, "terrain_heights.npy"), Z.astype(np.float32))
    col_uint8 = np.clip(np.round(col_srgb * 255.0), 0, 255).astype(np.uint8)
    np.save(os.path.join(args.out, "terrain_colors.npy"), col_uint8)

    # 3. Load asset GLBs and place linked instances
    catalog = load_assets(args.assets)
    main_peak_obj, placements, counts, total_tris = build_placements(catalog, terrain_obj)

    # 4. Lighting, world, render settings, cameras
    setup_lighting_and_world(scene)
    setup_render(scene, args.samples)
    cameras, focus = build_cameras(catalog, main_peak_obj)
    scene.camera = cameras["photo"][0]

    # 5. Write placements.json
    meta = {
        "camera": {
            "pos": [0.0, 0.0, 30.0],
            "pitch_deg": 5.0,
            "vfov_deg": 16.0,
        },
        "sun": {
            "azimuth_deg": SUN_AZIMUTH_DEG,
            "elevation_deg": SUN_ELEVATION_DEG,
        },
        "ground_color": "#f3f5f9",
        "focus": [round(float(focus.x), 3), round(float(focus.y), 3), round(float(focus.z), 3)],
        "terrain": {
            "x": [TERRAIN_X_MIN, TERRAIN_X_MAX],
            "y": [TERRAIN_Y_MIN, TERRAIN_Y_MAX],
        },
        "plants": placements,
    }
    with open(os.path.join(args.out, "placements.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # 6. Save scene.blend
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(args.out, "scene.blend"))

    print("Placement counts per asset:")
    for name in ASSET_NAMES:
        print(f"  {name}: {counts[name]}")
    print(f"Total instanced triangles: {total_tris:,}")

    # 7. Render requested views
    for view_name in requested_views:
        if view_name not in cameras:
            raise ValueError(f"Unknown view '{view_name}'. Valid views: {list(cameras.keys())}")
        cam_obj, res_x, res_y = cameras[view_name]
        scene.camera = cam_obj
        scene.render.resolution_x = res_x
        scene.render.resolution_y = res_y
        scene.render.resolution_percentage = 100
        scene.render.filepath = os.path.join(args.out, f"{view_name}.jpg")

        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        dt = time.perf_counter() - t0
        print(f"Rendered {view_name} ({res_x}x{res_y}) in {dt:.2f}s")


if __name__ == "__main__":
    main()
