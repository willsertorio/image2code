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
    """Fast deterministic 2D quintic value noise on a numpy grid."""
    gx = x * freq_x
    gy = y * freq_y
    x0 = np.floor(gx).astype(np.int64)
    y0 = np.floor(gy).astype(np.int64)
    fx = gx - x0
    fy = gy - y0

    u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    v = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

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
    pad_x = np.pad(arr, ((0, 0), (radius, radius)), mode="edge")
    cs_x = np.cumsum(pad_x, axis=1)
    cs_x = np.pad(cs_x, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)
    blur_x = (cs_x[:, k:] - cs_x[:, :-k]) / float(k)

    pad_y = np.pad(blur_x, ((radius, radius), (0, 0)), mode="edge")
    cs_y = np.cumsum(pad_y, axis=0)
    cs_y = np.pad(cs_y, ((1, 0), (0, 0)), mode="constant", constant_values=0.0)
    blur_y = (cs_y[k:, :] - cs_y[:-k, :]) / float(k)
    return blur_y


def build_heightfield(nx=300, ny=225, seed=42):
    rng = np.random.default_rng(seed)

    width = 2400.0   # X: -1200 .. +1200
    depth = 1800.0   # Y: -900 .. +900 (front is -Y, back is +Y)
    max_relief = 600.0

    x = np.linspace(-width * 0.5, width * 0.5, nx, dtype=np.float64)
    y = np.linspace(-depth * 0.5, depth * 0.5, ny, dtype=np.float64)
    X, Y = np.meshgrid(x, y)

    Xn = X / (width * 0.5)   # -1 .. 1
    Yn = Y / (depth * 0.5)   # -1 .. 1

    # Deterministic noise fields
    n_large = fbm_2d(X, Y, 1.0 / 650.0, 3, 2.0, 0.5, rng)
    n_med = fbm_2d(X, Y, 1.0 / 210.0, 4, 2.0, 0.5, rng)
    n_fine = fbm_2d(X, Y, 1.0 / 50.0, 3, 2.1, 0.5, rng)
    r_rock = ridged_2d(X, Y, 1.0 / 85.0, 4, 2.1, 0.52, rng)
    r_fine = ridged_2d(X, Y, 1.0 / 22.0, 3, 2.0, 0.5, rng)

    # ------------------------------------------------------------------
    # 1. LARGE FORM (C2-smooth spine, no np.maximum seams)
    # ------------------------------------------------------------------
    # Ridge spine Y-position curves gently from left col to right ridge
    spine_y = (
        95.0
        + 45.0 * smoothstep(-500.0, 400.0, X)
        - 30.0 * smoothstep(550.0, 1050.0, X)
        + 25.0 * n_large
    )
    dy = Y - spine_y

    # Spine elevation profile along X:
    # - Left col (X = -1200..-800): broad smooth snow col at ~350 m
    # - Rise from X = -650 to X = -300: climbs smoothly to ~545-560 m
    # - Ridge from X = -150 to X = +900: nearly level at 525-565 m (never below 500 m)
    # - Right bump at X = +1000: low, rounded rocky bump peaking at 600 m (~40 m above ridge)
    col_to_ridge = 350.0 + 195.0 * smoothstep(-760.0, -300.0, X)
    gentle_undulation = 14.0 * np.sin((X + 50.0) / 260.0) * smoothstep(-350.0, 0.0, X)
    spine_h = col_to_ridge + gentle_undulation

    # Cross-section perpendicular to spine:
    # Front (-Y): smooth snow slope at 25-30 degrees (tan(26 deg) ~ 0.48)
    # Back (+Y): falls smoothly to 200 m
    front_dist = np.maximum(0.0, -dy)
    back_dist = np.maximum(0.0, dy)

    # Smooth rounded crest transitioning to ~26 deg front slope
    front_drop = 0.47 * front_dist * smoothstep(0.0, 150.0, front_dist)
    # Smoothly transition back slope from spine_h down to 200 m over ~650 m
    back_t = smoothstep(0.0, 680.0, back_dist)
    back_drop = (spine_h - 200.0) * back_t

    Z = np.where(dy < 0.0, spine_h - front_drop, spine_h - back_drop)
    Z = np.maximum(Z, 120.0)

    # A. Rounded oval dome knoll at X = -300, height 560 m (300 m wide in X, 200 m deep in Y)
    knoll_y0 = 95.0
    kx = (X + 300.0) / 165.0
    ky = (Y - knoll_y0) / 110.0
    knoll_r2 = kx * kx + ky * ky
    knoll_dome_mask = np.exp(-knoll_r2 * 1.15)
    # Lift the dome smoothly toward 560 m; sides and back fall naturally at 30-35 deg
    knoll_target = 562.0 - 18.0 * knoll_r2
    Z = Z * (1.0 - 0.85 * knoll_dome_mask) + np.maximum(Z, knoll_target) * (0.85 * knoll_dome_mask)

    # B. 120 m vertical grey cliff band ONLY on the front (-Y) face of the knoll
    # Spans ~250 m in X (X = -425..-175), heights 420..540 m, capped below 70 deg
    cliff_x_mask = np.exp(-(((X + 300.0) / 138.0) ** 4))
    # Cliff edge sits around Y = -15 m with 3-4 shallow vertical gullies 15 m deep, 50 m apart
    cliff_gully_wave = np.sin(2.0 * np.pi * (X + 300.0) / 52.0 + 0.4)
    cliff_gully = 15.0 * (0.5 - 0.5 * cliff_gully_wave) * cliff_x_mask
    y_cliff_top = -5.0 + 8.0 * n_med - 0.8 * cliff_gully
    # 70 m horizontal transition for 120 m drop -> max slope ~68 deg (no vertex-colour streaking)
    y_cliff_bot = y_cliff_top - 72.0

    # Above cliff: hold high dome (~542 m); below cliff: drop to front apron (~415 m)
    cliff_t = smoothstep(y_cliff_top, y_cliff_bot, Y)  # 0 at top, 1 at bottom
    cliff_band_mask = cliff_x_mask * smoothstep(y_cliff_top + 18.0, y_cliff_top - 6.0, Y) * (
        1.0 - smoothstep(y_cliff_bot + 6.0, y_cliff_bot - 18.0, Y)
    )

    # Construct the cliff profile cleanly and blend only in front of the knoll
    apron_below_cliff = 418.0 - 0.46 * np.maximum(0.0, y_cliff_bot - Y)
    top_above_cliff = 548.0 - 0.04 * np.maximum(0.0, Y - y_cliff_top)
    cliff_profile = top_above_cliff * (1.0 - cliff_t) + apron_below_cliff * cliff_t
    # Carve the 15 m vertical gullies into the cliff face
    cliff_profile -= cliff_gully * smoothstep(0.05, 0.45, cliff_t) * (1.0 - smoothstep(0.65, 0.98, cliff_t))

    front_knoll_blend = cliff_x_mask * smoothstep(35.0, -5.0, Y) * (1.0 - smoothstep(-200.0, -340.0, Y))
    Z = Z * (1.0 - front_knoll_blend) + cliff_profile * front_knoll_blend

    # Enforce 20 m x 20 m flat spot on top of the knoll at (-300, 80), height 560 m
    hut_dist = np.maximum(np.abs(X + 300.0), np.abs(Y - 80.0))
    hut_flat_mask = 1.0 - smoothstep(10.0, 28.0, hut_dist)
    Z = Z * (1.0 - hut_flat_mask) + 560.0 * hut_flat_mask

    # C. Low, rounded rocky bump at X = +1000 m, peaking at 600 m (~40 m above ridge)
    bump_dx = (X - 1000.0) / 135.0
    bump_dy = (Y - 110.0) / 115.0
    bump_mask = np.exp(-(bump_dx * bump_dx + bump_dy * bump_dy))
    Z += bump_mask * (44.0 + 6.0 * r_rock)

    # ------------------------------------------------------------------
    # 2. MEDIUM STRUCTURE
    # ------------------------------------------------------------------
    # A. Large rock buttress on the FRONT (-Y) face at X = +700..+1100, heights 250..400 m
    # Broken by 3 horizontal snowy ledges 10-15 m deep
    bx = (X - 900.0) / 200.0
    by = (Y + 380.0) / 170.0
    buttress_env = np.exp(-(bx * bx * 1.1 + by * by * 1.1))
    # Only active in the 240-410 m elevation band on the front face
    buttress_h_mask = smoothstep(220.0, 265.0, Z) * (1.0 - smoothstep(385.0, 435.0, Z))
    buttress_mask = buttress_env * buttress_h_mask * smoothstep(-100.0, -220.0, Y)

    # Push buttress forward as a stepped rocky prow with 3 horizontal snowy ledges
    # Ledges at ~280 m, ~330 m, ~380 m (period ~50 m in Z)
    ledge_phase = (Z - 260.0) / 50.0
    ledge_step = np.sin(2.0 * np.pi * ledge_phase)
    # Steep risers where ledge_step is rising, flat snowy shelves where it flattens
    buttress_lift = 42.0 * buttress_env * buttress_h_mask
    Z += buttress_lift * (0.75 + 0.35 * r_rock) + buttress_mask * (13.0 * ledge_step)

    # B. 3 real rock outcrops on the front slope at X = -900, -500, +200 (heights 380..460 m)
    # Each 40-80 m across, standing 10-20 m proud as small steps
    outcrops = [
        (-900.0, -25.0, 38.0, 26.0, 14.0),   # left outcrop (~385 m)
        (-500.0, -110.0, 34.0, 24.0, 16.0),  # mid-left outcrop (~420 m)
        (200.0, -230.0, 40.0, 28.0, 18.0),   # front-right outcrop (~430 m)
    ]
    outcrop_mask = np.zeros_like(Z)
    for ox, oy, rx, ry, oh in outcrops:
        odx = (X - ox) / rx
        ody = (Y - oy) / ry
        od = np.sqrt(odx * odx + ody * ody) + 0.12 * n_fine
        # Step profile: proud on front (-Y), blends smoothly into slope behind (+Y)
        om = 1.0 - smoothstep(0.45, 1.05, od)
        step_bias = smoothstep(0.9, -0.5, ody)
        Z += om * oh * (0.65 + 0.35 * step_bias) * (0.8 + 0.35 * r_rock)
        outcrop_mask = np.maximum(outcrop_mask, (1.0 - smoothstep(0.55, 0.95, od)) * smoothstep(0.5, -0.3, ody))

    # C. 10 scattered rock specks (5-10 m) along the ridge crest from X = 0 to X = +900
    speck_xs = np.linspace(45.0, 865.0, 10)
    speck_mask = np.zeros_like(Z)
    for sx in speck_xs:
        sy_base = 95.0 + 45.0 * smoothstep(-500.0, 400.0, sx) - 30.0 * smoothstep(550.0, 1050.0, sx)
        sy = sy_base + rng.uniform(-22.0, 18.0)
        sr = rng.uniform(6.0, 10.5)
        sd = np.sqrt(((X - sx) / sr) ** 2 + ((Y - sy) / sr) ** 2)
        sm = 1.0 - smoothstep(0.4, 1.0, sd)
        Z += sm * rng.uniform(3.0, 5.5)
        speck_mask = np.maximum(speck_mask, sm)

    # D. Subtle fall-line erosion gullies (3-5 m deep, spaced 60-80 m apart) on front and back slopes
    gully_freq = 2.0 * np.pi / 70.0
    gully_wave = np.sin(X * gully_freq + 1.8 * n_large + 0.6 * n_med)
    # Fade gullies out right on the crest and hut flat spot
    slope_body_mask = smoothstep(45.0, 160.0, np.abs(dy)) * (1.0 - hut_flat_mask)
    Z -= slope_body_mask * 3.8 * (0.5 - 0.5 * gully_wave)

    # ------------------------------------------------------------------
    # 3. FINE RELIEF (strong on rock, almost none on snowfields)
    # ------------------------------------------------------------------
    rock_zone = np.clip(cliff_band_mask * 1.2 + buttress_mask + outcrop_mask + bump_mask * 0.4, 0.0, 1.0)
    snow_undulation = 4.5 * n_large + 1.5 * n_med
    rock_detail = 6.5 * (r_fine - 0.5) + 3.0 * n_fine
    Z += snow_undulation * (1.0 - hut_flat_mask) + rock_zone * rock_detail

    # ------------------------------------------------------------------
    # 4. OUTER RIM SKIRT (smoothly down to z = 0 and -3% below)
    # ------------------------------------------------------------------
    # High-order superellipse keeps the interior footprint intact (col at 350 m, back at 200 m)
    # while tapering smoothly to 0 and -18 m around the outer margin
    rim_r = (np.abs(Xn) ** 6 + np.abs(Yn) ** 6) ** (1.0 / 6.0)
    rim_fade = 1.0 - smoothstep(0.84, 0.97, rim_r)
    Z = Z * rim_fade

    skirt_depth = -0.03 * max_relief
    skirt_mask = smoothstep(0.95, 1.01, rim_r)
    Z = Z * (1.0 - skirt_mask) + skirt_depth * skirt_mask

    # Keep peak height right at ~600 m
    peak = float(np.max(Z))
    if peak > 602.0:
        Z = np.where(Z > 0.0, Z * (600.0 / peak), Z)

    # ------------------------------------------------------------------
    # 5. VERTEX COLOURS (~85% snow cover, baked concavity shading)
    # ------------------------------------------------------------------
    dx = width / (nx - 1)
    dy_step = depth / (ny - 1)
    dz_dy, dz_dx = np.gradient(Z, dy_step, dx)

    inv_len = 1.0 / np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 1.0)
    nx_v = -dz_dx * inv_len
    ny_v = -dz_dy * inv_len
    nz_v = inv_len
    slope_deg = np.degrees(np.arccos(np.clip(nz_v, -1.0, 1.0)))

    # Concavity / AO approximation
    z_smooth = box_blur_2d(Z, radius=7)
    concavity = np.clip((z_smooth - Z) / 24.0, -0.5, 1.0)

    # Directional lighting approximation (sun from front-left-high)
    sun = np.array([-0.45, -0.55, 0.70], dtype=np.float64)
    sun /= np.linalg.norm(sun)
    ndotl = np.clip(nx_v * sun[0] + ny_v * sun[1] + nz_v * sun[2], 0.0, 1.0)

    # Rock mask: ONLY on front cliff band, outcrops, front buttress risers (snow on ledge tops),
    # crest specks, and subtle rock on the right 600 m bump
    cliff_rock = cliff_band_mask * smoothstep(36.0, 50.0, slope_deg + 4.0 * n_fine)
    # Buttress: rock on steep risers, snow stays on horizontal ledge tops (low slope_deg)
    buttress_rock = buttress_mask * smoothstep(32.0, 44.0, slope_deg + 5.0 * n_fine)
    outcrop_rock = outcrop_mask * smoothstep(22.0, 34.0, slope_deg + 8.0 * n_fine)
    bump_rock = bump_mask * smoothstep(28.0, 40.0, slope_deg + 10.0 * r_fine)

    rock_mask = np.clip(
        np.maximum.reduce([cliff_rock, buttress_rock, outcrop_rock, speck_mask, bump_rock]),
        0.0,
        1.0,
    )
    # Keep hut flat spot and knoll top snowy
    rock_mask *= 1.0 - hut_flat_mask

    # Palette (linear RGB)
    snow_lit = hex_to_linear_rgb("#f3f5f9")
    snow_shaded = hex_to_linear_rgb("#b8c2d6")
    rock_lit = hex_to_linear_rgb("#6e6862")
    rock_shaded = hex_to_linear_rgb("#4a4642")

    # Snow shading: sunlit on crests, cooler & darker in gullies/hollows
    snow_shade_t = np.clip(
        0.70 * ndotl + 0.30 - 0.38 * np.maximum(0.0, concavity) + 0.06 * n_med,
        0.0,
        1.0,
    )
    snow_col = (
        snow_shaded[None, None, :] * (1.0 - snow_shade_t[:, :, None])
        + snow_lit[None, None, :] * snow_shade_t[:, :, None]
    )

    # Rock shading: darkest on the cliff band under the hut and in vertical gullies
    rock_shade_t = np.clip(
        0.65 * ndotl + 0.18 - 0.45 * np.maximum(0.0, concavity) - 0.25 * cliff_band_mask + 0.10 * n_fine,
        0.0,
        1.0,
    )
    rock_col = (
        rock_shaded[None, None, :] * (1.0 - rock_shade_t[:, :, None])
        + rock_lit[None, None, :] * rock_shade_t[:, :, None]
    )
    rock_col[:, :, 0] *= 1.0 + 0.03 * n_med
    rock_col[:, :, 2] *= 1.0 - 0.03 * n_med

    col_rgb = snow_col * (1.0 - rock_mask[:, :, None]) + rock_col * rock_mask[:, :, None]
    col_rgb = np.clip(col_rgb, 0.0, 1.0)

    return X, Y, Z, col_rgb


def create_mesh_object(name, X, Y, Z, col_rgb):
    ny, nx = Z.shape
    num_verts = nx * ny

    verts = np.column_stack((X.ravel(), Y.ravel(), Z.ravel())).astype(np.float32)

    idx = np.arange(num_verts, dtype=np.int32).reshape(ny, nx)
    v00 = idx[:-1, :-1].ravel()
    v10 = idx[:-1, 1:].ravel()
    v11 = idx[1:, 1:].ravel()
    v01 = idx[1:, :-1].ravel()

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
