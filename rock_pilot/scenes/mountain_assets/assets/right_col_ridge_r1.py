import argparse
import math
import os
import sys

import bpy
import bmesh
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Build right_col_ridge rock asset.")
    parser.add_argument("--tex", type=str, default="", help="Texture folder (unused)")
    parser.add_argument("--out", type=str, required=True, help="Output GLB path")
    # Support both direct python execution and blender --python ... -- ...
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = argv[1:]
    return parser.parse_args(argv)


def hex_to_linear_rgb(hex_str):
    hex_str = hex_str.lstrip("#")
    srgb = np.array(
        [int(hex_str[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float64
    )
    linear = np.where(
        srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4
    )
    return linear


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def value_noise_2d(x, y, freq_x, freq_y, rng):
    """Fast deterministic 2D bilinear/quintic value noise on a numpy grid."""
    gx = x * freq_x
    gy = y * freq_y
    x0 = np.floor(gx).astype(np.int64)
    y0 = np.floor(gy).astype(np.int64)
    fx = gx - x0
    fy = gy - y0

    # Quintic fade
    u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    v = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

    # Periodic hash table for speed and determinism
    table_size = 256
    perm = rng.permutation(table_size)
    vals = rng.random(table_size)

    def h(ix, iy):
        return vals[perm[(perm[ix & 255] + (iy & 255)) & 255]]

    n00 = h(x0, y0)
    n10 = h(x0 + 1, y0)
    n01 = h(x0, y0 + 1)
    n11 = h(x0 + 1, y0 + 1)

    nx0 = n00 * (1.0 - u) + n10 * u
    nx1 = n01 * (1.0 - u) + n11 * u
    return (nx0 * (1.0 - v) + nx1 * v) * 2.0 - 1.0


def fbm_2d(x, y, base_freq, octaves, lacunarity, gain, rng):
    total = np.zeros_like(x, dtype=np.float64)
    amp = 1.0
    freq = base_freq
    norm = 0.0
    for _ in range(octaves):
        total += amp * value_noise_2d(x, y, freq, freq, rng)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm


def ridged_2d(x, y, base_freq, octaves, lacunarity, gain, rng):
    total = np.zeros_like(x, dtype=np.float64)
    amp = 1.0
    freq = base_freq
    norm = 0.0
    for _ in range(octaves):
        n = 1.0 - np.abs(value_noise_2d(x, y, freq, freq, rng))
        n = n * n
        total += amp * n
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm


def box_blur_2d(arr, radius):
    """Fast separable box blur using cumulative sums."""
    if radius <= 0:
        return arr.copy()
    k = 2 * radius + 1
    # Blur along axis 1
    pad_x = np.pad(arr, ((0, 0), (radius, radius)), mode="edge")
    cs_x = np.cumsum(pad_x, axis=1)
    cs_x = np.pad(cs_x, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)
    blur_x = (cs_x[:, k:] - cs_x[:, :-k]) / float(k)

    # Blur along axis 0
    pad_y = np.pad(blur_x, ((radius, radius), (0, 0)), mode="edge")
    cs_y = np.cumsum(pad_y, axis=0)
    cs_y = np.pad(cs_y, ((1, 0), (0, 0)), mode="constant", constant_values=0.0)
    blur_y = (cs_y[k:, :] - cs_y[:-k, :]) / float(k)
    return blur_y


def build_heightfield(nx=300, ny=225, seed=42):
    rng = np.random.default_rng(seed)

    width = 2400.0   # X: -1200 .. +1200
    depth = 1800.0   # Y: -900 .. +900
    max_relief = 600.0

    x = np.linspace(-width * 0.5, width * 0.5, nx, dtype=np.float64)
    y = np.linspace(-depth * 0.5, depth * 0.5, ny, dtype=np.float64)
    X, Y = np.meshgrid(x, y)

    # Normalized coordinates
    Xn = X / (width * 0.5)   # -1 .. 1
    Yn = Y / (depth * 0.5)   # -1 .. 1

    # Precompute reusable noise fields
    n_large = fbm_2d(X, Y, 1.0 / 600.0, 3, 2.0, 0.5, rng)
    n_med = fbm_2d(X, Y, 1.0 / 220.0, 4, 2.0, 0.5, rng)
    n_fine = fbm_2d(X, Y, 1.0 / 55.0, 3, 2.1, 0.5, rng)
    r_rock = ridged_2d(X, Y, 1.0 / 90.0, 4, 2.1, 0.52, rng)
    r_fine = ridged_2d(X, Y, 1.0 / 24.0, 3, 2.0, 0.5, rng)

    # ------------------------------------------------------------------
    # 1. LARGE FORM
    # ------------------------------------------------------------------
    # A. Blunt, cliff-fronted knoll (plateau) around X = -320 m, Y = +80 m
    kx = (X + 320.0) / 260.0
    ky = (Y - 90.0) / 170.0
    # Slight angular/spatial perturbation so the cliff rim has natural facets
    ang = np.arctan2(ky, kx)
    rim_jitter = (
        0.055 * np.sin(5.0 * ang + 0.7)
        + 0.035 * np.cos(9.0 * ang - 1.1)
        + 0.045 * n_med
    )
    # Superellipse distance (p = 2.6 gives blunt front/sides like the drawing)
    d_knoll = (np.abs(kx) ** 2.6 + np.abs(ky) ** 2.6) ** (1.0 / 2.6) + rim_jitter

    # Plateau top mask (1 inside top, sharp drop across cliff band 0.92..1.08)
    plateau_mask = 1.0 - smoothstep(0.90, 1.06, d_knoll)
    cliff_band_mask = smoothstep(0.86, 0.96, d_knoll) * (1.0 - smoothstep(1.02, 1.14, d_knoll))
    # Front-facing emphasis for the cliff band (tallest and sharpest on -Y side)
    front_weight = smoothstep(0.35, -0.35, ky)

    # B. Broad snow apron & ridge backbone
    # Main ridge spine Y-position curves gently from left knoll through the col to right ridge
    spine_y = (
        90.0
        + 70.0 * smoothstep(-300.0, 500.0, X)
        - 50.0 * smoothstep(550.0, 1050.0, X)
        + 35.0 * n_large
    )
    dy_spine = Y - spine_y

    # Spine base elevation profile along X (before adding the knoll plateau)
    # - Left end (-1200): starts low/moderate, rises smoothly toward knoll shoulder (~435 m at -450)
    # - Under knoll (-550..-50): ~435 m base below the 120 m cliff
    # - Sweeping snowy col (+50..+650): dips smoothly down to ~270 m around X = +480 m
    # - Right rising ridge (+650..+1100): rises smoothly to ~460 m with a small rocky bump near +1000 m
    knoll_shoulder = 435.0 * np.exp(-((X + 320.0) / 520.0) ** 2)
    col_trough = 260.0 * np.exp(-((X - 380.0) / 560.0) ** 2)
    right_rise = 445.0 * np.exp(-((X - 1020.0) / 420.0) ** 2)
    left_apron = 240.0 * np.exp(-((X + 820.0) / 420.0) ** 2)

    spine_h = np.maximum.reduce([knoll_shoulder, col_trough, right_rise, left_apron])
    # Smoothly blend spine_h so there are no sharp kinks between lobes
    spine_h = (
        0.55 * spine_h
        + 0.45 * (knoll_shoulder * 0.72 + col_trough * 0.35 + right_rise * 0.78 + left_apron * 0.32)
    )
    # Ensure the col around X = +450 m has that graceful sweeping saddle silhouette
    col_dip = 1.0 - 0.24 * np.exp(-((X - 460.0) / 260.0) ** 2)
    spine_h *= col_dip

    # Cross-section perpendicular to spine:
    # Front (-Y): smooth snow slope ~25-30 deg
    # Back (+Y): falls smoothly to ~200 m then down to skirt
    front_dist = np.maximum(0.0, -dy_spine)
    back_dist = np.maximum(0.0, dy_spine)

    # Front slope drops gently at ~26-28 deg near the knoll, softer in the col
    front_decay = np.exp(-((front_dist / 620.0) ** 1.55))
    back_decay = np.exp(-((back_dist / 660.0) ** 1.65))
    cross_profile = np.where(dy_spine < 0.0, front_decay, back_decay)

    Z_base = spine_h * cross_profile

    # Add subtle snow ribs / gullies fanning down the front apron below the knoll
    apron_mask = (
        smoothstep(0.95, 1.35, d_knoll)
        * (1.0 - smoothstep(1.8, 3.0, d_knoll))
        * smoothstep(120.0, -250.0, Y)
    )
    radial_ribs = np.sin(7.0 * ang + 0.4 * n_large) * 14.0
    Z_base += apron_mask * radial_ribs

    # Add the blunt cliff-fronted knoll on top of Z_base
    # Cliff height ~120 m on front face, plateau top around 560-575 m
    knoll_top_h = 562.0 + 14.0 * np.exp(-(kx * kx + ky * ky) * 1.4) + 4.0 * n_large
    # Enforce a 20 m x 20 m flat spot at (-300, 50) height 560 m for the hut
    hut_dist = np.maximum(np.abs(X + 300.0), np.abs(Y - 50.0))
    hut_flat_mask = 1.0 - smoothstep(12.0, 32.0, hut_dist)
    knoll_top_h = knoll_top_h * (1.0 - hut_flat_mask) + 560.0 * hut_flat_mask

    # Blend plateau onto base
    Z = np.maximum(Z_base, Z_base * (1.0 - plateau_mask) + knoll_top_h * plateau_mask)
    # Sharpen the 120 m cliff drop on the front of the knoll
    Z = Z * (1.0 - plateau_mask) + knoll_top_h * plateau_mask

    # ------------------------------------------------------------------
    # 2. MEDIUM STRUCTURE
    # ------------------------------------------------------------------
    # A. Vertical fissures and buttress columns in the 120 m cliff band
    cliff_striations = (
        18.0 * (r_rock - 0.5)
        + 10.0 * np.sin(24.0 * ang + 1.5 * n_med)
        + 7.0 * (r_fine - 0.5)
    )
    Z += cliff_band_mask * (0.65 + 0.35 * front_weight) * cliff_striations

    # B. 3 isolated rock outcrops (40 to 80 m) on the front/left snow slope
    outcrops = [
        (-740.0, -140.0, 55.0, 38.0, 26.0),  # left slope outcrop
        (-610.0, -350.0, 42.0, 30.0, 20.0),  # lower-left outcrop
        (-95.0, -330.0, 48.0, 34.0, 22.0),   # front-center outcrop
    ]
    outcrop_mask = np.zeros_like(Z)
    for ox, oy, rx, ry, oh in outcrops:
        od = np.sqrt(((X - ox) / rx) ** 2 + ((Y - oy) / ry) ** 2) + 0.15 * n_fine
        om = 1.0 - smoothstep(0.35, 1.05, od)
        # Steep front face, gentler snowy back
        Z += om * oh * (0.7 + 0.5 * r_rock)
        outcrop_mask = np.maximum(outcrop_mask, 1.0 - smoothstep(0.45, 0.95, od))

    # C. Far-right rocky buttress at height 250-400 m with snowy ledges
    bx = (X - 960.0) / 160.0
    by = (Y + 110.0) / 130.0
    bd = np.sqrt(bx * bx + by * by) + 0.15 * n_med
    buttress_mask = 1.0 - smoothstep(0.45, 1.15, bd)
    # Stepped ledges on the buttress
    ledge_step = np.sin(Z * 0.085) * 6.0
    Z += buttress_mask * (32.0 * (0.5 + 0.6 * r_rock) + ledge_step)

    # D. Small rocky bump near X = +1000 m on the right crest
    bump_d = np.sqrt(((X - 1010.0) / 95.0) ** 2 + ((Y - 95.0) / 75.0) ** 2)
    bump_mask = 1.0 - smoothstep(0.3, 1.0, bump_d)
    Z += bump_mask * (38.0 + 14.0 * r_rock)

    # ------------------------------------------------------------------
    # 3. FINE RELIEF (strong on rock, almost none on snowfields)
    # ------------------------------------------------------------------
    rock_zone = np.clip(cliff_band_mask * 1.4 + outcrop_mask + buttress_mask * 0.8 + bump_mask * 0.6, 0.0, 1.0)
    snow_undulation = 7.0 * n_large + 2.2 * n_med
    rock_detail = 9.0 * (r_fine - 0.5) + 4.5 * n_fine
    Z += snow_undulation * (1.0 - hut_flat_mask) + rock_zone * rock_detail

    # ------------------------------------------------------------------
    # 4. OUTER RIM SKIRT (smoothly down to z = 0 and -3% below)
    # ------------------------------------------------------------------
    # Elliptical/superellipse footprint mask
    rim_r = (np.abs(Xn) ** 2.4 + np.abs(Yn) ** 2.4) ** (1.0 / 2.4)
    # Taper Z down to 0 between rim_r = 0.72 and 0.96
    rim_fade = 1.0 - smoothstep(0.70, 0.95, rim_r)
    Z = Z * rim_fade

    # Skirt drops smoothly to -3% of max_relief (-18 m) at the very outer edge
    skirt_depth = -0.03 * max_relief
    skirt_mask = smoothstep(0.92, 1.02, rim_r)
    Z = Z * (1.0 - skirt_mask) + skirt_depth * skirt_mask

    # Clamp peak height cleanly near 600 m if needed
    peak = float(np.max(Z))
    if peak > 605.0:
        Z = np.where(Z > 0.0, Z * (600.0 / peak), Z)

    # ------------------------------------------------------------------
    # 5. VERTEX COLOURS (85% snow cover, baked concavity shading)
    # ------------------------------------------------------------------
    dx = width / (nx - 1)
    dy = depth / (ny - 1)
    dz_dy, dz_dx = np.gradient(Z, dy, dx)

    # Surface normal
    inv_len = 1.0 / np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 1.0)
    nx_v = -dz_dx * inv_len
    ny_v = -dz_dy * inv_len
    nz_v = inv_len
    slope_deg = np.degrees(np.arccos(np.clip(nz_v, -1.0, 1.0)))

    # Concavity / AO approximation
    z_smooth = box_blur_2d(Z, radius=7)
    concavity = np.clip((z_smooth - Z) / 28.0, -0.5, 1.0)

    # Directional lighting approximation (sun from front-left-high)
    sun = np.array([-0.45, -0.55, 0.70], dtype=np.float64)
    sun /= np.linalg.norm(sun)
    ndotl = np.clip(nx_v * sun[0] + ny_v * sun[1] + nz_v * sun[2], 0.0, 1.0)

    # Rock mask: cliff band, outcrops, right buttress, and tiny specks along right crest
    # Keep total snow cover ~85%
    cliff_rock = smoothstep(34.0, 48.0, slope_deg) * smoothstep(0.05, 0.25, cliff_band_mask)
    outcrop_rock = outcrop_mask * smoothstep(20.0, 34.0, slope_deg + 14.0 * n_fine)
    buttress_rock = buttress_mask * smoothstep(28.0, 42.0, slope_deg + 8.0 * n_fine)
    # Small scattered rock specks along the right ridge crest
    crest_band = np.exp(-((Y - spine_y) / 55.0) ** 2) * smoothstep(250.0, 950.0, X)
    crest_specks = crest_band * smoothstep(0.74, 0.84, r_fine)
    # Very steep slopes anywhere also expose rock
    steep_rock = smoothstep(46.0, 58.0, slope_deg + 6.0 * n_fine)

    rock_mask = np.clip(
        np.maximum.reduce([cliff_rock, outcrop_rock, buttress_rock, crest_specks, steep_rock]),
        0.0,
        1.0,
    )
    # Keep the flat plateau top and hut spot snowy
    rock_mask *= 1.0 - smoothstep(0.75, 0.92, plateau_mask)

    # Palette (linear RGB)
    snow_lit = hex_to_linear_rgb("#f3f5f9")
    snow_shaded = hex_to_linear_rgb("#b8c2d6")
    rock_lit = hex_to_linear_rgb("#6e6862")
    rock_shaded = hex_to_linear_rgb("#4a4642")

    # Snow shading: sunlit on crests/front-left, cooler & slightly darker in hollows & right col shadow
    snow_shade_t = np.clip(
        0.72 * ndotl + 0.28 - 0.35 * np.maximum(0.0, concavity) + 0.08 * n_med,
        0.0,
        1.0,
    )
    snow_col = snow_shaded[None, None, :] * (1.0 - snow_shade_t[:, :, None]) + snow_lit[None, None, :] * snow_shade_t[:, :, None]

    # Rock shading: darker on the cliff band under the hut and in vertical recesses
    rock_shade_t = np.clip(
        0.65 * ndotl + 0.20 - 0.45 * np.maximum(0.0, concavity) - 0.22 * cliff_band_mask + 0.12 * n_fine,
        0.0,
        1.0,
    )
    rock_col = rock_shaded[None, None, :] * (1.0 - rock_shade_t[:, :, None]) + rock_lit[None, None, :] * rock_shade_t[:, :, None]
    # Subtle warm/cool mineral variation on rock
    rock_col[:, :, 0] *= 1.0 + 0.04 * n_med
    rock_col[:, :, 2] *= 1.0 - 0.03 * n_med

    # Blend snow and rock
    col_rgb = snow_col * (1.0 - rock_mask[:, :, None]) + rock_col * rock_mask[:, :, None]
    col_rgb = np.clip(col_rgb, 0.0, 1.0)

    return X, Y, Z, col_rgb


def create_mesh_object(name, X, Y, Z, col_rgb):
    ny, nx = Z.shape
    num_verts = nx * ny

    # Build vertex array (num_verts, 3)
    verts = np.column_stack((X.ravel(), Y.ravel(), Z.ravel())).astype(np.float32)

    # Build quad/triangle indices in numpy
    idx = np.arange(num_verts, dtype=np.int32).reshape(ny, nx)
    v00 = idx[:-1, :-1].ravel()
    v10 = idx[:-1, 1:].ravel()
    v11 = idx[1:, 1:].ravel()
    v01 = idx[1:, :-1].ravel()

    # Two triangles per cell: (v00, v10, v11) and (v00, v11, v01)
    tri1 = np.column_stack((v00, v10, v11))
    tri2 = np.column_stack((v00, v11, v01))
    tris = np.vstack((tri1, tri2))
    num_tris = tris.shape[0]

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(num_verts)
    mesh.vertices.foreach_set("co", verts.ravel())

    mesh.loops.add(num_tris * 3)
    mesh.loops.foreach_set("vertex_index", tris.ravel())

    mesh.polygons.add(num_tris)
    mesh.polygons.foreach_set("loop_start", np.arange(0, num_tris * 3, 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(num_tris, 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(num_tris, dtype=bool))

    mesh.update(calc_edges=True)

    # Vertex colour attribute "Col"
    col_attr = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
    rgba = np.ones((num_verts, 4), dtype=np.float32)
    rgba[:, :3] = col_rgb.reshape(num_verts, 3).astype(np.float32)
    col_attr.data.foreach_set("color", rgba.ravel())
    mesh.color_attributes.active_color = col_attr
    mesh.color_attributes.render_color_index = 0

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj, num_tris


def create_rock_material():
    mat = bpy.data.materials.new(name="rock")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (300, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    bsdf.inputs["Roughness"].default_value = 0.85

    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.location = (-300, 0)
    vcol.layer_name = "Col"

    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    return mat


def export_glb(filepath):
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    kwargs = dict(
        filepath=filepath,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
    )
    # Try Blender 4/5 vertex color option names
    for opt in (
        {"export_vertex_color": "ACTIVE"},
        {"export_colors": True},
        {},
    ):
        try:
            bpy.ops.export_scene.gltf(**kwargs, **opt)
            return
        except TypeError:
            continue
    raise RuntimeError("Failed to export GLB with any supported vertex colour option.")


def verify_glb_has_vertex_colors(filepath):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=filepath)
    meshes = [o.data for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("Re-imported GLB contains no mesh objects.")
    for m in meshes:
        if not m.color_attributes or len(m.color_attributes) == 0:
            raise RuntimeError(f"Re-imported mesh '{m.name}' has no colour attribute (COLOR_0 missing).")


def main():
    args = parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)

    mat = create_rock_material()

    X, Y, Z, col_rgb = build_heightfield(nx=300, ny=225, seed=42)
    obj, num_tris = create_mesh_object("right_col_ridge_0", X, Y, Z, col_rgb)
    obj.data.materials.append(mat)

    # Apply transforms
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    dims = obj.dimensions
    print(
        f"right_col_ridge_0: size=({dims.x:.1f}m, {dims.y:.1f}m, {dims.z:.1f}m), tris={num_tris}"
    )

    export_glb(args.out)
    verify_glb_has_vertex_colors(args.out)


if __name__ == "__main__":
    main()
