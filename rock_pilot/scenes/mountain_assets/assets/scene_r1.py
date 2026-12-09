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
APRON_RADIUS = 48000.0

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


def _trig_noise(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Deterministic multi-octave 1.5 km-scale smooth noise (~[-60, +60] m)."""
    k1 = 2.0 * np.pi / 1500.0
    n1 = (
        np.sin(x * k1 * 0.93 + y * k1 * 0.37 + 0.4)
        + np.cos(x * k1 * 0.41 - y * k1 * 0.91 + 1.7)
        + np.sin((x * 0.71 - y * 0.70) * k1 * 1.15 - 0.9)
    ) / 3.0

    k2 = 2.0 * np.pi / 720.0
    n2 = (
        np.sin(x * k2 * 0.85 - y * k2 * 0.52 + 2.3)
        + np.cos(x * k2 * 0.31 + y * k2 * 0.95 - 1.1)
    ) / 2.0

    k3 = 2.0 * np.pi / 340.0
    n3 = (
        np.sin(x * k3 * 0.62 + y * k3 * 0.78 + 0.8)
        + np.cos(x * k3 * 0.88 - y * k3 * 0.47 + 2.9)
    ) / 2.0

    return 44.0 * n1 + 14.0 * n2 + 5.0 * n3


def eval_terrain_height(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Analytic base terrain height h(x, y) in metres."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    # 1. Trough at y 3000..5000 (~ -260 m)
    trough = -265.0 * np.exp(-0.5 * ((y - 4050.0) / 1350.0) ** 2)

    # 2. Rise to 0 m under the range (y 6500..8500), then +200 m from y 9000 northward
    north_rise = 205.0 * (0.5 * (1.0 + np.tanh((y - 9100.0) / 1150.0)))

    # 3. Undulating terrain behind the camera (y < -500), -200 to +150 m
    behind_mask = 0.5 * (1.0 + np.tanh((-y - 1100.0) / 900.0))
    behind_undul = behind_mask * (
        -25.0
        + 105.0 * np.sin(x / 1950.0 + 0.35) * np.cos(y / 1750.0 - 0.25)
        + 65.0 * np.cos((x + 0.8 * y) / 2350.0 + 0.9)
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
            * (1.0 + np.tanh((s - 3200.0) / 1300.0))
            * np.exp(-0.5 * (p / 2200.0) ** 2)
        )
        blend = 0.85 * v_mask
        z = z * (1.0 - blend) + (-350.0) * blend

    # 5. Village basin centred at (-5500, -3500), z = -450 m, ~2.5 km wide
    r_vil = np.hypot(x + 5500.0, y + 3500.0)
    vil_mask = np.exp(-0.5 * (r_vil / 1450.0) ** 4)
    z = z * (1.0 - vil_mask) + (-450.0) * vil_mask

    # 6. 1.5 km-scale noise (+-60 m), damped at the camera knoll and village floor
    r_origin = np.hypot(x, y)
    knoll_damp = 1.0 - np.exp(-0.5 * (r_origin / 550.0) ** 2)
    vil_damp = 1.0 - 0.8 * vil_mask
    z = z + _trig_noise(x, y) * knoll_damp * vil_damp

    # 7. Anchor knoll at the origin to z = 0 m
    knoll_anchor = np.exp(-0.5 * (r_origin / 480.0) ** 2)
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
    shade_t = np.clip((sun_dot - 0.12) / 0.68, 0.0, 1.0)[..., None]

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

    # Deterministic speckle & patch patterns
    speckle = (
        0.5
        + 0.25 * np.sin(x * 0.031 + y * 0.023)
        + 0.25 * np.cos(x * 0.019 - y * 0.037 + 1.2)
    )
    patch = (
        0.5
        + 0.3 * np.sin(x * 0.0045 - y * 0.0038 + 0.5)
        + 0.2 * np.cos(x * 0.0072 + y * 0.0061 - 0.8)
    )
    band_jitter = 14.0 * np.sin(x * 0.0018 + y * 0.0021)
    z_eff = z + band_jitter

    # Forest speckled with snow (-150 to -350)
    snow_speck_mask = np.clip((speckle - 0.52) / 0.25, 0.0, 1.0)[..., None]
    forest_lit = c_forest * (0.78 + 0.30 * shade_t)
    forest_col = forest_lit * (1.0 - 0.45 * snow_speck_mask) + snow_col * (0.45 * snow_speck_mask)

    # Meadow below -380
    meadow_t = np.clip((patch - 0.35) / 0.35, 0.0, 1.0)[..., None]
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
    """Low-res outer apron ring from the 20x20 km square boundary out to 48 km radius."""
    half = 10000.0
    per_side = 40
    # Trace perimeter of square counter-clockwise
    t = np.linspace(-half, half, per_side, endpoint=False)
    bottom = np.column_stack((t, np.full_like(t, -half)))
    right = np.column_stack((np.full_like(t, half), t))
    top = np.column_stack((-t, np.full_like(t, half)))
    left = np.column_stack((np.full_like(t, -half), -t))
    inner_xy = np.vstack((bottom, right, top, left))  # (N_ang, 2) relative to (TERRAIN_CX, TERRAIN_CY)

    n_ang = inner_xy.shape[0]
    radii_inner = np.hypot(inner_xy[:, 0], inner_xy[:, 1])
    dir_xy = inner_xy / radii_inner[:, None]

    n_rings = 24
    u = np.linspace(0.0, 1.0, n_rings) ** 1.65  # finer near the square edge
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

            # Bake any world rotation/scale from glTF hierarchy into mesh so linked duplicates match Z-up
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
            z_min = float(verts[:, 2].min()) if len(verts) else 0.0
            z_max = float(verts[:, 2].max()) if len(verts) else 1.0
            height = max(z_max - z_min, 0.1)

            obj.data.calc_loop_triangles()
            tri_count = len(obj.data.loop_triangles)

            variants.append({
                "index": idx,
                "mesh": obj.data,
                "height": height,
                "z_min": z_min,
                "z_max": z_max,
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


def raycast_z(x: float, y: float, target_objs: list, fallback_z: float) -> float:
    """Raycast straight down from z=5000 onto target_objs (in priority order), then scene."""
    bpy.context.view_layer.update()
    origin_w = Vector((float(x), float(y), 5000.0))
    dir_w = Vector((0.0, 0.0, -1.0))

    for obj in target_objs:
        if obj is None:
            continue
        inv_m = obj.matrix_world.inverted()
        orig_l = inv_m @ origin_w
        dir_l = (inv_m.to_3x3() @ dir_w).normalized()
        hit, loc_l, _norm, _idx = obj.ray_cast(orig_l, dir_l)
        if hit:
            loc_w = obj.matrix_world @ loc_l
            return float(loc_w.z)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    hit, loc_w, _norm, _idx, _obj, _mat = bpy.context.scene.ray_cast(depsgraph, origin_w, dir_w)
    if hit:
        return float(loc_w.z)
    return float(fallback_z)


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

    # --- Photo-view hero landforms ---
    main_peak_obj = add("main_peak", 0, -320.0, 7000.0, -50.0, 0.0, 0.90)
    right_col_obj = add("right_col_ridge", 0, 1500.0, 7300.0, -30.0, 0.0, 0.95)
    add("foreground_snow_ridges", 0, -200.0, 4500.0, -275.0, 0.0, 1.20)

    # --- Mountain huts (raycast onto ridges / terrain, sink 0.5 m) ---
    hut_right_z = raycast_z(1000.0, 7300.0, [right_col_obj, terrain_obj], float(eval_terrain_height(1000.0, 7300.0))) - 0.5
    add("mountain_hut", 0, 1000.0, 7300.0, hut_right_z, -10.0, 1.0)

    hut_left_z = raycast_z(-900.0, 6500.0, [main_peak_obj, terrain_obj], float(eval_terrain_height(-900.0, 6500.0))) - 0.5
    add("mountain_hut", 0, -900.0, 6500.0, hut_left_z, 15.0, 1.0)

    # --- Seeded surrounding rings of generic_alpine_mountain ---
    rng = np.random.default_rng(4207)
    n_mtn_vars = len(catalog["generic_alpine_mountain"])

    def place_mountain_polar(d: float, az_deg: float, scale: float, yaw_deg: float, var_idx: int):
        az = math.radians(az_deg)
        x = d * math.sin(az)
        y = d * math.cos(az)
        h_ground = float(eval_terrain_height(x, y))
        var_h = catalog["generic_alpine_mountain"][var_idx % n_mtn_vars]["height"]
        z = h_ground - 0.05 * var_h * scale
        add("generic_alpine_mountain", var_idx, x, y, z, yaw_deg, scale)

    # Flanking ridges continuing the range outside the photo frustum (half-FOV ~11.9 deg)
    flank_specs = [
        (8200.0, -30.0, 0.95),
        (8800.0, -45.0, 1.05),
        (9200.0, -62.0, 0.90),
        (8100.0, 29.0, 0.92),
        (8900.0, 44.0, 1.08),
        (9400.0, 60.0, 0.95),
    ]
    for i, (d, az, sc) in enumerate(flank_specs):
        yaw = float(rng.uniform(-180.0, 180.0))
        place_mountain_polar(d, az, sc, yaw, i % n_mtn_vars)

    # Mid ring (11..16 km), avoiding the photo corridor (-22..+22 deg)
    mid_azs = np.linspace(26.0, 334.0, 18, endpoint=True)
    for i, base_az in enumerate(mid_azs):
        az = float(base_az + rng.uniform(-5.0, 5.0))
        d = float(rng.uniform(11500.0, 16000.0))
        sc = float(rng.uniform(0.95, 1.45))
        yaw = float(rng.uniform(-180.0, 180.0))
        place_mountain_polar(d, az, sc, yaw, int(rng.integers(0, n_mtn_vars)))

    # Far ring (22..36 km) on the 45 km apron, keeping photo sky corridor (-16..+16 deg) clear
    far_azs = np.linspace(19.0, 341.0, 26, endpoint=True)
    for i, base_az in enumerate(far_azs):
        az = float(base_az + rng.uniform(-4.0, 4.0))
        d = float(rng.uniform(22500.0, 35500.0))
        sc = float(rng.uniform(1.45, 2.35))
        yaw = float(rng.uniform(-180.0, 180.0))
        place_mountain_polar(d, az, sc, yaw, int(rng.integers(0, n_mtn_vars)))

    # --- Village in basin centred at (-5500, -3500) ---
    n_house_vars = len(catalog["village_house"])
    vil_cx, vil_cy = -5500.0, -3500.0
    placed_houses = []
    target_houses = 42
    attempts = 0
    while len(placed_houses) < target_houses and attempts < 800:
        attempts += 1
        # Mix of tight main cluster and outer hamlet scatter within ~900 m radius
        if len(placed_houses) < 26:
            rad = abs(float(rng.normal(0.0, 320.0)))
        else:
            rad = float(rng.uniform(350.0, 880.0))
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        hx = vil_cx + rad * math.cos(ang)
        hy = vil_cy + rad * math.sin(ang)

        if any(math.hypot(hx - px, hy - py) < 34.0 for px, py in placed_houses):
            continue

        placed_houses.append((hx, hy))
        var_idx = int(rng.integers(0, n_house_vars))
        sc = float(rng.uniform(0.90, 1.20))
        yaw = float(rng.uniform(-180.0, 180.0))
        h_ground = float(eval_terrain_height(hx, hy))
        var_h = catalog["village_house"][var_idx]["height"]
        hz = h_ground - 0.05 * var_h * sc
        add("village_house", var_idx, hx, hy, hz, yaw, sc)

    return main_peak_obj, placements, counts, total_tris


def setup_lighting_and_world(scene):
    # World: flat sky-blue-grey #aab4c4, strength 0.9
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

    # Sun light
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


def build_cameras(catalog):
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
    fx, fy = -320.0, 7000.0
    fz = float(eval_terrain_height(fx, fy))
    focus = Vector((fx, fy, fz))
    D = math.hypot(fx, fy)

    peak_h_scaled = catalog["main_peak"][0]["height"] * 0.90
    orbit_target = Vector((fx, fy, -50.0 + peak_h_scaled / 3.0))

    # Unit horizontal vector from F toward photo camera (0, 0)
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

    # 1. Build base terrain (400x400 quads, 20x20 km centred at (0, 3000)) + 45 km outer apron
    nx = TERRAIN_QUADS + 1
    ny = TERRAIN_QUADS + 1
    xs = np.linspace(TERRAIN_X_MIN, TERRAIN_X_MAX, nx, dtype=np.float64)
    ys = np.linspace(TERRAIN_Y_MIN, TERRAIN_Y_MAX, ny, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys, indexing="xy")  # shape (ny, nx), row=y min..max, col=x min..max
    Z = eval_terrain_height(X, Y)
    col_srgb = eval_terrain_color_srgb(X, Y, Z)

    terrain_mat = make_vertex_color_material("terrain_mat", "Col", roughness=0.88)
    terrain_obj = build_grid_mesh("terrain", X, Y, Z, col_srgb, terrain_mat)
    build_apron_mesh("terrain_apron", terrain_mat)

    # Save terrain arrays
    np.save(os.path.join(args.out, "terrain_heights.npy"), Z.astype(np.float32))
    col_uint8 = np.clip(np.round(col_srgb * 255.0), 0, 255).astype(np.uint8)
    np.save(os.path.join(args.out, "terrain_colors.npy"), col_uint8)

    # 2. Load asset GLBs and place linked instances
    catalog = load_assets(args.assets)
    _main_peak_obj, placements, counts, total_tris = build_placements(catalog, terrain_obj)

    # 3. Lighting, world, render settings, cameras
    setup_lighting_and_world(scene)
    setup_render(scene, args.samples)
    cameras, focus = build_cameras(catalog)
    scene.camera = cameras["photo"][0]

    # 4. Write placements.json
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

    # 5. Save scene.blend
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(args.out, "scene.blend"))

    # Print placement stats
    print("Placement counts per asset:")
    for name in ASSET_NAMES:
        print(f"  {name}: {counts[name]}")
    print(f"Total instanced triangles: {total_tris:,}")

    # 6. Render requested views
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
