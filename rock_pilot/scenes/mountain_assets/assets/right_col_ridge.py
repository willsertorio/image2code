import argparse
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
    n_huge = fbm_2d(X, Y, 1.0 / 900.0, 2, 2.0, 0.5, rng)
    n_large = fbm_2d(X, Y, 1.0 / 480.0, 3, 2.0, 0.5, rng)
    n_med = fbm_2d(X, Y, 1.0 / 150.0, 3, 2.0, 0.5, rng)
    n_lump = fbm_2d(X, Y, 1.0 / 40.0, 3, 2.0, 0.5, rng)  # 30-50 m snow lumpiness
    n_fine = fbm_2d(X, Y, 1.0 / 22.0, 3, 2.1, 0.5, rng)
    r_rock = ridged_2d(X, Y, 1.0 / 65.0, 4, 2.1, 0.52, rng)
    r_fine = ridged_2d(X, Y, 1.0 / 20.0, 3, 2.0, 0.5, rng)

    # ------------------------------------------------------------------
    # 1. LARGE FORM: sum of shaped features, continuous cross-sections
    # ------------------------------------------------------------------
    # Gently curving crest line around Y = +100 m (no straight seam)
    crest_y = (
        100.0
        + 40.0 * np.sin((X + 250.0) / 520.0)
        + 30.0 * n_large
    )
    dy = Y - crest_y

    # Crest height profile along X:
    # - 350 m at X = -1200 (broad smooth snow col)
    # - Rising to a dome at X = -300 peaking at 560 m
    # - Saddle at X = -100 dipping to ~525 m
    # - Gently undulating ridge of 520..580 m to X = +900
    # - 600 m rounded bump near X = +960..+1000
    base_ramp = 350.0 + 195.0 * smoothstep(-1050.0, -320.0, X)
    ridge_undul = (
        22.0 * np.sin((X - 180.0) / 210.0)
        * smoothstep(-120.0, 120.0, X)
        * (1.0 - smoothstep(820.0, 1100.0, X))
    )
    saddle_dip = -24.0 * np.exp(-(((X + 100.0) / 115.0) ** 2))
    crest_h = base_ramp + ridge_undul + saddle_dip

    # Continuous C-infinity rounded cross-section from crest_y (no plateau edge, no seam)
    crest_round = 75.0
    front_dist = np.sqrt(np.maximum(0.0, -dy) ** 2 + crest_round * crest_round) - crest_round
    back_dist = np.sqrt(np.maximum(0.0, dy) ** 2 + crest_round * crest_round) - crest_round

    # Front (-Y): 25-30 deg (tan(27.5 deg) ~ 0.52) running continuously to 0 m
    front_slope = 0.52 + 0.03 * n_huge
    # Back (+Y): 15-20 deg (tan(18.5 deg) ~ 0.335) falling smoothly toward 200 m
    back_slope = 0.34 + 0.025 * n_huge

    Z = crest_h - front_slope * front_dist - back_slope * back_dist
    Z = np.maximum(Z, 0.0)

    # Shaped 2D dome at X = -300, Y = +100 (radius ~250 m in X, ~180 m in Y) peaking at 560 m
    dome_dx = (X + 300.0) / 245.0
    dome_dy = (Y - 100.0) / 180.0
    dome_r2 = dome_dx * dome_dx + dome_dy * dome_dy
    dome_mask = np.exp(-dome_r2 * 1.15)
    Z += 34.0 * dome_mask

    # Rounded bump near X = +960..+1000 reaching ~600 m
    bump_dx = (X - 960.0) / 190.0
    bump_dy = (Y - 95.0) / 180.0
    bump_mask = np.exp(-(bump_dx * bump_dx + bump_dy * bump_dy))
    Z += bump_mask * (62.0 + 7.0 * r_rock)

    # ------------------------------------------------------------------
    # 2. CLIFF BAND ON FRONT FACE UNDER THE DOME (250 m wide, 420-540 m, 60-70 deg)
    # ------------------------------------------------------------------
    cliff_x_mask = smoothstep(-445.0, -405.0, X) * (1.0 - smoothstep(-195.0, -155.0, X))
    # Gently curved top edge following the front of the dome (not a straight rectangle)
    cliff_arc = 32.0 * (((X + 300.0) / 145.0) ** 2)
    cliff_crag = 12.0 * n_med + 7.0 * (r_rock - 0.5)
    y_cliff_top = -15.0 + cliff_arc + 10.0 * n_med - 0.4 * cliff_crag
    # 56 m horizontal drop for 120 m vertical -> ~65 deg slope (60-70 deg)
    y_cliff_bot = y_cliff_top - 56.0

    cliff_t = smoothstep(y_cliff_top, y_cliff_bot, Y)  # 0 at top (545 m), 1 at bottom (420 m)
    cliff_face_mask = (
        cliff_x_mask
        * smoothstep(y_cliff_top + 10.0, y_cliff_top - 4.0, Y)
        * (1.0 - smoothstep(y_cliff_bot + 4.0, y_cliff_bot - 10.0, Y))
    )

    # Smooth snowy apron below the cliff at ~27 deg
    apron_below = 420.0 - 0.51 * np.maximum(0.0, y_cliff_bot - Y)
    # Rounded dome top above the cliff
    top_above = 545.0 + 16.0 * smoothstep(y_cliff_top, y_cliff_top + 75.0, Y)
    cliff_profile = top_above * (1.0 - cliff_t) + apron_below * cliff_t

    # 2 thin snow ledges on the cliff face (around t = 0.33 and t = 0.67)
    ledge1 = np.exp(-(((cliff_t - 0.33) / 0.05) ** 2))
    ledge2 = np.exp(-(((cliff_t - 0.67) / 0.05) ** 2))
    cliff_ledge_mask = np.clip(ledge1 + ledge2, 0.0, 1.0) * cliff_face_mask
    cliff_profile += 5.5 * (ledge1 + ledge2) * cliff_face_mask
    cliff_profile += cliff_crag * cliff_face_mask * (1.0 - 0.7 * cliff_ledge_mask)

    front_knoll_blend = (
        cliff_x_mask
        * smoothstep(60.0, 10.0, Y)
        * (1.0 - smoothstep(-240.0, -420.0, Y))
    )
    Z = Z * (1.0 - front_knoll_blend) + cliff_profile * front_knoll_blend

    # 20 m x 20 m flat spot on top of the dome at (-300, 95), height 560 m
    hut_dist = np.maximum(np.abs(X + 300.0), np.abs(Y - 95.0))
    hut_flat_mask = 1.0 - smoothstep(10.0, 26.0, hut_dist)
    Z = Z * (1.0 - hut_flat_mask) + 560.0 * hut_flat_mask

    # ------------------------------------------------------------------
    # 3. RIGHT BUTTRESS, 3 FRONT OUTCROPS, IRREGULAR RIDGE SPECKS, GULLIES
    # ------------------------------------------------------------------
    # A. Proud rock buttress on front face: X = +700..+1100, heights 250..400 m, 45-55 deg toward -Y
    bx_mask = smoothstep(670.0, 730.0, X) * (1.0 - smoothstep(1050.0, 1120.0, X))
    # Target the front slope band where Z is 250..400 m (roughly Y = -460..-130)
    by_mask = smoothstep(-500.0, -400.0, Y) * (1.0 - smoothstep(-140.0, -60.0, Y))
    buttress_h_mask = smoothstep(225.0, 265.0, Z) * (1.0 - smoothstep(395.0, 445.0, Z))
    buttress_mask = bx_mask * by_mask * buttress_h_mask

    # Proud prow pushing forward and steepening the -Y face to 45-55 deg, broken by 3 snow ledges
    # 3 snow ledges at ~285 m, ~330 m, ~375 m
    b_ledge_phase = (Z - 262.5) / 45.0
    b_ledge_wave = np.sin(2.0 * np.pi * b_ledge_phase)
    # Smoothly lift the upper part of the buttress so its front face is steep and proud (no trough!)
    buttress_lift = 48.0 * smoothstep(-430.0, -230.0, Y) * (0.80 + 0.30 * r_rock)
    Z += buttress_mask * (buttress_lift + 11.0 * b_ledge_wave)

    # B. 3 front rock outcrops at X = -900, -500, +200 between heights 380 and 460 m (50-80 m across)
    # Place Y right where the front slope sits at ~390..440 m
    outcrops = [
        (-900.0, -60.0, 38.0, 28.0, 22.0),   # left outcrop (~380-400 m)
        (-500.0, -150.0, 40.0, 30.0, 25.0),  # mid-left outcrop (~410-440 m)
        (200.0, -165.0, 42.0, 32.0, 26.0),   # front-right outcrop (~410-445 m)
    ]
    outcrop_mask = np.zeros_like(Z)
    for ox, oy, rx, ry, oh in outcrops:
        odx = (X - ox) / rx
        ody = (Y - oy) / ry
        od = np.sqrt(odx * odx + ody * ody) + 0.16 * n_fine
        om = 1.0 - smoothstep(0.42, 1.02, od)
        step_bias = smoothstep(0.85, -0.50, ody)
        Z += om * oh * (0.62 + 0.38 * step_bias) * (0.85 + 0.30 * r_rock)
        outcrop_mask = np.maximum(
            outcrop_mask,
            (1.0 - smoothstep(0.55, 0.98, od)) * smoothstep(0.45, -0.35, ody),
        )

    # C. 10 irregular rock specks (8-15 m) at uneven spacing (60-150 m) from X = 0 to +900
    speck_xs = [45.0, 130.0, 265.0, 340.0, 470.0, 540.0, 635.0, 745.0, 815.0, 895.0]
    speck_mask = np.zeros_like(Z)
    for sx in speck_xs:
        sy_base = 100.0 + 40.0 * np.sin((sx + 250.0) / 520.0)
        sy = sy_base + rng.uniform(-45.0, 35.0)
        srx = rng.uniform(9.0, 15.0)
        sry = rng.uniform(8.0, 13.0)
        sd = np.sqrt(((X - sx) / srx) ** 2 + ((Y - sy) / sry) ** 2) + 0.22 * n_fine
        sm = 1.0 - smoothstep(0.35, 1.0, sd)
        Z += sm * rng.uniform(4.5, 8.0)
        speck_mask = np.maximum(speck_mask, sm)

    # D. Irregular meandering gullies (3-5 m deep, spacing 50-110 m)
    warp_x = X + 60.0 * n_large + 24.0 * n_med
    warp_y = Y * 0.22 + 32.0 * n_med
    g1 = np.abs(value_noise_2d(warp_x, warp_y, 1.0 / 92.0, 1.0 / 260.0, rng))
    g2 = np.abs(value_noise_2d(warp_x + 137.0, warp_y - 89.0, 1.0 / 56.0, 1.0 / 180.0, rng))
    gully_depth = (1.0 - smoothstep(0.0, 0.30, g1)) * 3.5 + (1.0 - smoothstep(0.0, 0.26, g2)) * 2.2
    slope_body_mask = smoothstep(55.0, 175.0, np.abs(dy)) * (1.0 - hut_flat_mask) * (1.0 - cliff_face_mask)
    Z -= slope_body_mask * gully_depth

    # ------------------------------------------------------------------
    # 4. FINE RELIEF: 30-50 m snow lumpiness + sharp rock crags
    # ------------------------------------------------------------------
    rock_zone = np.clip(cliff_face_mask * 1.2 + buttress_mask + outcrop_mask + bump_mask * 0.35, 0.0, 1.0)
    snow_lumpiness = 5.5 * n_large + 3.5 * n_lump
    rock_detail = 7.0 * (r_fine - 0.5) + 3.5 * n_fine
    Z += snow_lumpiness * (1.0 - hut_flat_mask) + rock_zone * rock_detail

    # ------------------------------------------------------------------
    # 5. IRREGULAR LOBED FOOTPRINT (±150 m) & CLEAN MONOTONIC SKIRT (NO HOLES!)
    # ------------------------------------------------------------------
    theta = np.arctan2(Yn, Xn)
    # ±150 m irregular variation (~0.12 in normalized radius)
    lobe_mod = (
        0.08 * np.sin(3.0 * theta + 0.6)
        + 0.06 * np.cos(5.0 * theta - 1.1)
        + 0.04 * np.sin(7.0 * theta + 2.0)
        + 0.09 * n_large
    )
    r_ellip = np.sqrt(Xn * Xn + Yn * Yn) - lobe_mod

    # Smooth broad fade over the outer ~30% so all flanks roll gently to 0 m
    rim_fade = 1.0 - smoothstep(0.64, 0.94, r_ellip)
    Z = np.maximum(Z, 0.0) * rim_fade

    # Clamp strictly >= 0 inside the footprint so no islands ever dip below z = 0
    Z = np.maximum(Z, 0.0)

    # Normalize peak height to ~600 m
    peak = float(np.max(Z))
    if peak > 602.0 or peak < 588.0:
        Z = Z * (600.0 / max(peak, 1.0))

    # Clean outer skirt ONLY on the outermost 4% of the rectangular grid boundary
    # so the asset merges into terrain without any interior holes or z-fighting
    edge_dist = np.maximum(np.abs(Xn), np.abs(Yn))
    skirt_mask = smoothstep(0.96, 1.0, edge_dist)
    skirt_depth = -0.03 * max_relief
    Z = Z * (1.0 - skirt_mask) + skirt_depth * skirt_mask

    # ------------------------------------------------------------------
    # 6. VERTEX COLOURS (~85% snow, bold dark cliff band, >=60% rock buttress,
    #    shaded away-facing snow #b8c2d6)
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
    concavity = np.clip((z_smooth - Z) / 22.0, -0.5, 1.0)

    # Directional lighting approximation (sun from front-left-high)
    sun = np.array([-0.42, -0.60, 0.68], dtype=np.float64)
    sun /= np.linalg.norm(sun)
    ndotl = np.clip(nx_v * sun[0] + ny_v * sun[1] + nz_v * sun[2], 0.0, 1.0)

    # Rock masks:
    # 1) Cliff band: solidly rock across its 250 m x 120 m face, broken only by the 2 thin snow ledges
    cliff_rock = cliff_face_mask * (1.0 - 0.90 * cliff_ledge_mask)
    # 2) Right buttress: at least 60-75% painted with rock colours, broken by 3 snow ledges
    buttress_ledge_snow = smoothstep(0.45, 0.85, b_ledge_wave)
    buttress_rock = buttress_mask * (1.0 - 0.92 * buttress_ledge_snow)
    # 3) 3 front outcrops: bare rock on downhill faces
    outcrop_rock = outcrop_mask * smoothstep(14.0, 26.0, slope_deg + 8.0 * n_fine)
    # 4) Right rocky bump at ~600 m (light rock patches on steepest spots)
    bump_rock = bump_mask * smoothstep(28.0, 40.0, slope_deg + 10.0 * r_fine)

    rock_mask = np.clip(
        np.maximum.reduce([cliff_rock, buttress_rock, outcrop_rock, speck_mask, bump_rock]),
        0.0,
        1.0,
    )
    rock_mask *= 1.0 - hut_flat_mask

    # Palette (linear RGB)
    snow_lit = hex_to_linear_rgb("#f3f5f9")
    snow_shaded = hex_to_linear_rgb("#b8c2d6")
    rock_lit = hex_to_linear_rgb("#6e6862")
    rock_shaded = hex_to_linear_rgb("#4a4642")

    # Snow shading: lit on front-facing slopes, clearly #b8c2d6 on away-facing slopes & gullies
    snow_shade_t = np.clip(
        0.88 * ndotl + 0.08 - 0.42 * np.maximum(0.0, concavity) + 0.06 * n_lump,
        0.0,
        1.0,
    )
    snow_col = (
        snow_shaded[None, None, :] * (1.0 - snow_shade_t[:, :, None])
        + snow_lit[None, None, :] * snow_shade_t[:, :, None]
    )

    # Rock shading: darkest on the cliff band under the hut (#4a4642 shaded, #6e6862 lit)
    rock_shade_t = np.clip(
        0.72 * ndotl + 0.10 - 0.45 * np.maximum(0.0, concavity) - 0.25 * cliff_face_mask + 0.10 * n_fine,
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
