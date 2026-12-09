import argparse
import os
import numpy as np
import bpy


def hex_to_linear(hex_str: str) -> np.ndarray:
    """Convert #RRGGBB hex string to linear RGB numpy array (3,)."""
    hex_str = hex_str.lstrip("#")
    srgb = np.array(
        [int(hex_str[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32
    )
    linear = np.where(
        srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4
    )
    return linear.astype(np.float32)


def value_noise_2d(
    x: np.ndarray, y: np.ndarray, scale: float, seed: int
) -> np.ndarray:
    """Deterministic 2D smooth value noise in [0, 1] using numpy."""
    rng = np.random.default_rng(seed)
    table_size = 256
    grid = rng.random((table_size, table_size), dtype=np.float32)

    xs = x / scale
    ys = y / scale

    xi = np.floor(xs).astype(np.int32)
    yi = np.floor(ys).astype(np.int32)
    xf = (xs - xi).astype(np.float32)
    yf = (ys - yi).astype(np.float32)

    u = xf * xf * xf * (xf * (xf * 6.0 - 15.0) + 10.0)
    v = yf * yf * yf * (yf * (yf * 6.0 - 15.0) + 10.0)

    x0 = xi % table_size
    y0 = yi % table_size
    x1 = (x0 + 1) % table_size
    y1 = (y0 + 1) % table_size

    n00 = grid[y0, x0]
    n10 = grid[y0, x1]
    n01 = grid[y1, x0]
    n11 = grid[y1, x1]

    nx0 = n00 * (1.0 - u) + n10 * u
    nx1 = n01 * (1.0 - u) + n11 * u
    return nx0 * (1.0 - v) + nx1 * v


def fbm_2d(
    x: np.ndarray,
    y: np.ndarray,
    scale: float,
    octaves: int,
    seed: int,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
) -> np.ndarray:
    """Fractal Brownian motion in [-1, 1]."""
    total = np.zeros_like(x, dtype=np.float32)
    amp = 1.0
    freq_scale = scale
    norm = 0.0
    for i in range(octaves):
        n = value_noise_2d(x, y, freq_scale, seed + i * 37) * 2.0 - 1.0
        total += n * amp
        norm += amp
        amp *= persistence
        freq_scale /= lacunarity
    return total / norm


def ridged_2d(
    x: np.ndarray,
    y: np.ndarray,
    scale: float,
    octaves: int,
    seed: int,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
) -> np.ndarray:
    """Ridged multifractal noise in [0, 1]."""
    total = np.zeros_like(x, dtype=np.float32)
    amp = 1.0
    freq_scale = scale
    norm = 0.0
    for i in range(octaves):
        n = value_noise_2d(x, y, freq_scale, seed + i * 53) * 2.0 - 1.0
        r = 1.0 - np.abs(n)
        r = r * r
        total += r * amp
        norm += amp
        amp *= persistence
        freq_scale /= lacunarity
    return total / norm


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def piecewise_cosine_1d(x: np.ndarray, knots_x, knots_h) -> np.ndarray:
    """Smooth C1 piecewise raised-cosine interpolation through control knots."""
    out = np.zeros_like(x, dtype=np.float32)
    for i in range(len(knots_x) - 1):
        x0, x1 = knots_x[i], knots_x[i + 1]
        h0, h1 = knots_h[i], knots_h[i + 1]
        mask = (x >= x0) & (x <= x1)
        t = np.clip((x - x0) / (x1 - x0), 0.0, 1.0)
        s = 0.5 - 0.5 * np.cos(np.pi * t)
        out = np.where(mask, h0 + (h1 - h0) * s, out)
    return out


def build_heightfield(nx: int = 380, ny: int = 190):
    """Build the 3500m x 1500m foreground snow ridges heightfield and vertex colours."""
    width = 3500.0
    depth = 1500.0

    x_1d = np.linspace(-width * 0.5, width * 0.5, nx, dtype=np.float32)
    y_1d = np.linspace(-depth * 0.5, depth * 0.5, ny, dtype=np.float32)
    X, Y = np.meshgrid(x_1d, y_1d)

    # -------------------------------------------------------------------------
    # 1. LARGE FORM: 3 distinct rounded snow ridges + 150 m saddles
    #    Crests at X = -1100 (300 m), X = 0 (220 m), X = +1100 (340 m)
    #    Saddles at X = -550 (150 m), X = +550 (150 m)
    #    Front slope rises from 0 m at Y = -650 m at 25-35 deg;
    #    flat margin around the ridges kept <= 100 m.
    # -------------------------------------------------------------------------
    crest_y = (
        50.0
        + 40.0 * np.sin(X * 0.0021 + 0.35)
        + 20.0 * np.cos(X * 0.0042 - 0.6)
    )
    xw = X + fbm_2d(X, Y, 700.0, 2, seed=101) * 30.0

    knots_x = [-1750.0, -1550.0, -1100.0, -550.0, 0.0, 550.0, 1100.0, 1550.0, 1750.0]
    knots_h = [0.0, 175.0, 300.0, 150.0, 225.0, 150.0, 340.0, 195.0, 0.0]
    crest_h = piecewise_cosine_1d(xw, knots_x, knots_h)

    dy_front = np.maximum(0.0, crest_y - Y)
    dy_back = np.maximum(0.0, Y - crest_y)

    # Front run reaches 0 m at Y = -670 m (leaving <= 80 m margin to -750 m)
    front_run = np.maximum(crest_y + 670.0, 540.0)
    t_front = np.clip(dy_front / front_run, 0.0, 1.0)
    # Fuller rounded crest with a bold 25-35 deg mid-front slope
    prof_front = (0.5 * (1.0 + np.cos(np.pi * t_front))) ** 0.78

    # Back run reaches 0 m at Y = +700 m (~20-25 deg back slope)
    back_run = np.maximum(700.0 - crest_y, 540.0)
    t_back = np.clip(dy_back / back_run, 0.0, 1.0)
    prof_back = (0.5 * (1.0 + np.cos(np.pi * t_back))) ** 0.80

    y_profile = np.where(Y <= crest_y, prof_front, prof_back)
    Z = crest_h * y_profile

    # -------------------------------------------------------------------------
    # 2. DOWNSLOPE GULLIES & PILLOWY SNOW DRIFTS
    #    3 gullies per ridge on the front faces, 18-30 m deep.
    # -------------------------------------------------------------------------
    gully_specs = [
        # (x_center, depth_m, half_width_m)
        (-1330.0, 24.0, 72.0),
        (-1090.0, 28.0, 80.0),
        (-850.0, 20.0, 70.0),
        (-225.0, 22.0, 72.0),
        (20.0, 26.0, 78.0),
        (255.0, 19.0, 68.0),
        (860.0, 24.0, 75.0),
        (1115.0, 30.0, 82.0),
        (1355.0, 22.0, 74.0),
    ]

    front_gully_mask = smoothstep(crest_y + 20.0, crest_y - 95.0, Y) * smoothstep(
        -640.0, -390.0, Y
    )
    gully_depth_map = np.zeros_like(Z, dtype=np.float32)
    for idx, (gx, gd, gw) in enumerate(gully_specs):
        curve = 32.0 * np.sin((Y - crest_y) * 0.0058 + idx * 1.3)
        g = np.exp(-0.5 * (((X - (gx + curve)) / gw) ** 2))
        gully_depth_map += g * gd

    gully_cut = gully_depth_map * front_gully_mask * smoothstep(25.0, 95.0, Z)
    Z -= gully_cut

    # Broad pillowy snow drift lobes softening ridges and hollows
    drifts = fbm_2d(X * 0.72, Y * 1.05, 290.0, 3, seed=205) * 14.0
    Z += drifts * smoothstep(25.0, 100.0, Z)

    # -------------------------------------------------------------------------
    # 3. LEFT DARK ROCK BUTTRESS (X = -1500 to -1000 m, heights 80-250 m)
    #    6 irregular vertical ribs running downslope, 30-60 m wide,
    #    10-15 m proud, 60 deg side faces, tapering to snow at top & bottom.
    # -------------------------------------------------------------------------
    warp_l = fbm_2d(X, Y, 135.0, 2, seed=311) * 32.0
    bl_x_mask = smoothstep(-1510.0, -1430.0, X + warp_l) * (
        1.0 - smoothstep(-1050.0, -980.0, X + warp_l)
    )
    bl_z_mask = smoothstep(70.0, 110.0, Z) * (1.0 - smoothstep(225.0, 265.0, Z))
    bl_front_mask = smoothstep(crest_y - 5.0, crest_y - 80.0, Y)
    bl_mask = bl_x_mask * bl_z_mask * bl_front_mask

    # Steepen the buttress mid-slope to ~55-65 deg
    y_mid_l = -240.0 + fbm_2d(X, Y, 170.0, 2, seed=317) * 28.0
    steep_l = np.tanh((Y - y_mid_l) / 52.0) * 34.0
    Z += steep_l * bl_mask

    # 6 irregular vertical ribs running downslope (along Y)
    rib_specs = [
        # (rx, half_width, height, curve_amp, phase)
        (-1440.0, 24.0, 14.0, 14.0, 0.2),
        (-1368.0, 29.0, 16.0, -12.0, 1.1),
        (-1285.0, 21.0, 13.0, 15.0, 2.3),
        (-1210.0, 30.0, 16.0, -11.0, 3.0),
        (-1120.0, 24.0, 14.0, 13.0, 4.2),
        (-1048.0, 22.0, 12.0, -10.0, 5.1),
    ]
    ribs_l = np.zeros_like(Z, dtype=np.float32)
    rib_face_mask = np.zeros_like(Z, dtype=np.float32)
    for rx, rw, rh, camp, ph in rib_specs:
        rcurve = camp * np.sin((Y + 240.0) * 0.0085 + ph)
        dist_r = np.abs(X - (rx + rcurve)) / rw
        # Steep 60 deg side flanks with flat-ish slabby spine
        rib_v = 1.0 - smoothstep(0.45, 1.0, dist_r)
        ribs_l = np.maximum(ribs_l, rib_v * rh)
        rib_face_mask = np.maximum(rib_face_mask, 1.0 - smoothstep(0.65, 1.0, dist_r))

    # Deep clefts between ribs
    cleft_mask = np.clip((1.0 - rib_face_mask) * bl_mask, 0.0, 1.0)
    clefts_l = cleft_mask * 10.0
    rock_detail_l = (ridged_2d(X, Y, 38.0, 3, seed=331) - 0.5) * 8.0
    Z += (ribs_l - clefts_l + rock_detail_l) * bl_mask

    # -------------------------------------------------------------------------
    # 4. RIGHT CRAG AT X = +800 m (heights 80-200 m, ~300 m wide)
    #    4 chunky stepped benches: 20-40 m deep snow-capped treads,
    #    15-30 m tall 60 deg risers with jagged, offset outlines.
    # -------------------------------------------------------------------------
    bench_specs = [
        # (x_center, half_w, y_riser, tread_depth, riser_h, seed_off)
        (760.0, 115.0, -145.0, 42.0, 24.0, 1),
        (835.0, 125.0, -220.0, 38.0, 26.0, 2),
        (735.0, 120.0, -295.0, 36.0, 22.0, 3),
        (820.0, 110.0, -365.0, 34.0, 20.0, 4),
    ]
    crag_riser_mask = np.zeros_like(Z, dtype=np.float32)
    crag_recess_mask = np.zeros_like(Z, dtype=np.float32)

    for bx, bw, by_riser, t_depth, rh, s_off in bench_specs:
        # Jagged, fractured front outline for each bench
        jagged_y = fbm_2d(X, Y, 55.0, 3, seed=410 + s_off * 17) * 18.0
        jagged_x = fbm_2d(X, Y, 65.0, 2, seed=450 + s_off * 19) * 22.0

        dx_b = np.abs(X - bx + jagged_x) / bw
        x_env = 1.0 - smoothstep(0.75, 1.05, dx_b)

        # Steep 60 deg riser at y = by_riser + jagged_y (over ~16 m of Y)
        y_rel = Y - (by_riser + jagged_y)
        riser_step = smoothstep(-10.0, 8.0, y_rel)
        # Taper back into the slope behind the snow-capped tread
        back_taper = 1.0 - smoothstep(t_depth, t_depth + 45.0, y_rel)
        bench_h = riser_step * back_taper * x_env * rh
        Z += bench_h

        # Mark the steep front riser face for solid rock colouring
        riser_band = smoothstep(-14.0, -4.0, y_rel) * (1.0 - smoothstep(4.0, 14.0, y_rel))
        crag_riser_mask = np.maximum(crag_riser_mask, riser_band * x_env)

        # Mark the shadowed recess at the base of each riser
        recess_band = smoothstep(-20.0, -10.0, y_rel) * (1.0 - smoothstep(-6.0, 2.0, y_rel))
        crag_recess_mask = np.maximum(crag_recess_mask, recess_band * x_env)

    # Add angular block fracture detail to the right crag risers
    crag_detail = (ridged_2d(X, Y, 35.0, 3, seed=433) - 0.5) * 9.0
    Z += crag_detail * np.clip(crag_riser_mask + crag_recess_mask, 0.0, 1.0)

    # -------------------------------------------------------------------------
    # 5. 10 ANGULAR ROCK KNOBS (10-30 m tall, irregular spacing 80-400 m apart,
    #    on crests and 30-100 m down the front faces, 50+ deg downhill rock face)
    # -------------------------------------------------------------------------
    knobs = [
        # (cx, cy_offset, rx, ry, height, angle_deg)
        (-1410.0, -15.0, 48.0, 34.0, 22.0, 16.0),
        (-1060.0, -75.0, 56.0, 40.0, 28.0, -22.0),
        (-920.0, -10.0, 44.0, 32.0, 18.0, 10.0),
        (-590.0, -85.0, 50.0, 36.0, 21.0, -15.0),
        (-210.0, -20.0, 58.0, 42.0, 27.0, 24.0),
        (-95.0, -95.0, 46.0, 34.0, 19.0, -18.0),
        (280.0, -30.0, 52.0, 38.0, 23.0, 14.0),
        (610.0, -15.0, 45.0, 32.0, 16.0, -12.0),
        (1080.0, -65.0, 60.0, 42.0, 29.0, 20.0),
        (1340.0, -25.0, 50.0, 36.0, 22.0, -16.0),
    ]
    knob_rock_mask = np.zeros_like(Z, dtype=np.float32)
    knob_shadow_mask = np.zeros_like(Z, dtype=np.float32)

    for idx, (cx, cy_off, rx, ry, oh, ang_deg) in enumerate(knobs):
        cy_crest = (
            50.0
            + 40.0 * np.sin(cx * 0.0021 + 0.35)
            + 20.0 * np.cos(cx * 0.0042 - 0.6)
        )
        cy = cy_crest + cy_off
        rad = np.radians(ang_deg)
        dx_raw = X - cx
        dy_raw = Y - cy
        dx_rot = dx_raw * np.cos(rad) + dy_raw * np.sin(rad)
        dy_rot = -dx_raw * np.sin(rad) + dy_raw * np.cos(rad)

        # Angular/faceted distance metric (L1/L-inf blend + ridged warp)
        k_warp = fbm_2d(X, Y, 42.0, 2, seed=500 + idx * 13) * 0.22
        ax = np.abs(dx_rot / rx + k_warp)
        # Steep 55-65 deg downhill (-Y) face, gentle uphill (+Y) snow-blended back
        ay = np.where(
            dy_rot < 0.0,
            (-dy_rot) / (ry * 0.28),
            dy_rot / (ry * 1.25),
        )
        ang_dist = np.maximum(ax, ay) * 0.65 + (ax + ay) * 0.35
        knob_h = (1.0 - smoothstep(0.35, 1.0, ang_dist)) * oh
        Z += knob_h

        # Solid rock face on the steep downhill side of each knob
        face_m = (1.0 - smoothstep(0.55, 1.0, ang_dist)) * smoothstep(
            ry * 0.05, -ry * 0.18, dy_rot
        )
        knob_rock_mask = np.maximum(knob_rock_mask, face_m)
        knob_shadow_mask = np.maximum(
            knob_shadow_mask, face_m * smoothstep(-ry * 0.12, -ry * 0.30, dy_rot)
        )

    # -------------------------------------------------------------------------
    # 6. FLAT SHOULDER FOR HUT: 30 m x 30 m at X = -1300 m, height 280 m
    # -------------------------------------------------------------------------
    hut_x, hut_y, hut_z = -1300.0, 45.0, 280.0
    dist_hut = np.sqrt((X - hut_x) ** 2 + (Y - hut_y) ** 2)
    hut_blend = 1.0 - smoothstep(18.0, 72.0, dist_hut)
    Z = Z * (1.0 - hut_blend) + hut_z * hut_blend

    # -------------------------------------------------------------------------
    # 7. CLAMP <= 348 m AND SMOOTHSTEP FALLOFF TO EXACTLY 0 m OVER OUTER 300 m
    #    No base slab, no skirt, no solidify thickness.
    # -------------------------------------------------------------------------
    Z = np.clip(Z, 0.0, 348.0)

    dist_edge_x = (width * 0.5) - np.abs(X)
    dist_edge_y = (depth * 0.5) - np.abs(Y)
    fade_x = smoothstep(0.0, 300.0, dist_edge_x)
    fade_y = smoothstep(0.0, 300.0, dist_edge_y)
    Z = np.maximum(0.0, Z * fade_x * fade_y)

    # Explicitly enforce outermost vertex ring to exactly 0.0 m
    Z[0, :] = 0.0
    Z[-1, :] = 0.0
    Z[:, 0] = 0.0
    Z[:, -1] = 0.0

    # -------------------------------------------------------------------------
    # 8. VERTEX COLOURS (Col): clean snow + solid rock patches
    # -------------------------------------------------------------------------
    dx = width / (nx - 1)
    dy = depth / (ny - 1)
    dz_dy, dz_dx = np.gradient(Z, dy, dx)
    norm_len = np.sqrt(dz_dx**2 + dz_dy**2 + 1.0)
    nx_v = -dz_dx / norm_len
    ny_v = -dz_dy / norm_len
    nz_v = 1.0 / norm_len
    slope_deg = np.degrees(np.arccos(np.clip(nz_v, -1.0, 1.0)))

    # Solid rock masks for left buttress (ribs + clefts), right crag risers, and knobs
    left_buttress_rock = bl_mask * np.clip(
        rib_face_mask * 0.95 + cleft_mask * 0.85, 0.0, 1.0
    ) * smoothstep(26.0, 38.0, slope_deg)
    right_crag_rock = np.clip(crag_riser_mask + crag_recess_mask * 0.85, 0.0, 1.0)
    steep_rock = smoothstep(48.0, 56.0, slope_deg) * smoothstep(25.0, 55.0, Z)

    rock_factor = np.clip(
        np.maximum(
            np.maximum(left_buttress_rock, right_crag_rock),
            np.maximum(knob_rock_mask, steep_rock),
        ),
        0.0,
        1.0,
    )

    # Directional sunlight from upper-left-front (-X, -Y, +Z)
    light_dir = np.array([-0.40, -0.55, 0.73], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    ndotl = np.clip(
        nx_v * light_dir[0] + ny_v * light_dir[1] + nz_v * light_dir[2],
        0.0,
        1.0,
    )

    snow_lit = hex_to_linear("#f3f5f9")
    snow_shd = hex_to_linear("#b8c2d6")
    rock_lit = hex_to_linear("#6a645e")
    rock_shd = hex_to_linear("#44403c")

    # Snow shading: sun-facing slopes #f3f5f9, gullies and lee slopes #b8c2d6
    gully_shade = np.clip(gully_cut / 22.0, 0.0, 1.0)
    snow_t = np.clip(
        smoothstep(0.28, 0.82, ndotl) - gully_shade * 0.65, 0.0, 1.0
    )
    snow_col = (
        snow_shd[None, None, :] * (1.0 - snow_t[:, :, None])
        + snow_lit[None, None, :] * snow_t[:, :, None]
    )

    # Rock shading: rib faces & risers #6a645e, clefts & recesses #44403c
    dark_recess = np.clip(
        cleft_mask * 0.90 + crag_recess_mask * 0.90 + knob_shadow_mask * 0.75,
        0.0,
        1.0,
    )
    rock_t = np.clip(
        smoothstep(0.15, 0.70, ndotl) * (1.0 - dark_recess), 0.0, 1.0
    )
    rock_col = (
        rock_shd[None, None, :] * (1.0 - rock_t[:, :, None])
        + rock_lit[None, None, :] * rock_t[:, :, None]
    )

    rgb = (
        snow_col * (1.0 - rock_factor[:, :, None])
        + rock_col * rock_factor[:, :, None]
    )
    rgb = np.clip(rgb, 0.0, 1.0)
    rgba = np.concatenate(
        [rgb, np.ones((ny, nx, 1), dtype=np.float32)], axis=2
    )

    return X, Y, Z, rgba


def create_mesh_object(
    name: str, X: np.ndarray, Y: np.ndarray, Z: np.ndarray, rgba: np.ndarray
):
    """Create a Blender mesh object from heightfield arrays with vertex colour attribute Col."""
    ny, nx = Z.shape
    verts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

    iy, ix = np.meshgrid(
        np.arange(ny - 1, dtype=np.int32),
        np.arange(nx - 1, dtype=np.int32),
        indexing="ij",
    )
    v00 = (iy * nx + ix).ravel()
    v10 = (iy * nx + (ix + 1)).ravel()
    v01 = ((iy + 1) * nx + ix).ravel()
    v11 = ((iy + 1) * nx + (ix + 1)).ravel()

    tris1 = np.stack([v00, v10, v11], axis=-1)
    tris2 = np.stack([v00, v11, v01], axis=-1)
    faces = np.concatenate([tris1, tris2], axis=0)

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()

    mesh.polygons.foreach_set(
        "use_smooth", np.ones(len(mesh.polygons), dtype=bool)
    )

    col_attr = mesh.color_attributes.new(
        name="Col", type="FLOAT_COLOR", domain="POINT"
    )
    col_attr.data.foreach_set("color", rgba.reshape(-1).astype(np.float32))
    mesh.color_attributes.active_color = col_attr
    mesh.color_attributes.render_color_index = 0

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def create_rock_material():
    """Create the 'rock' Principled BSDF material driven by vertex colour attribute 'Col'."""
    mat = bpy.data.materials.new(name="rock")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out_node = nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (300, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    bsdf.inputs["Roughness"].default_value = 0.85

    vcol = nodes.new("ShaderNodeVertexColor")
    vcol.location = (-300, 0)
    vcol.layer_name = "Col"

    links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    return mat


def export_glb(out_path: str):
    """Export scene to GLB with vertex colours enabled."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    base_kwargs = dict(
        filepath=out_path,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
    )
    for vc_opt in (
        {"export_vertex_color": "ACTIVE"},
        {"export_vertex_color": "MATERIAL"},
        {"export_colors": True},
        {},
    ):
        try:
            bpy.ops.export_scene.gltf(**base_kwargs, **vc_opt)
            return
        except TypeError:
            continue
    raise RuntimeError("Failed to export GLB with any vertex colour option.")


def verify_glb(out_path: str):
    """Re-import the GLB into a fresh scene and verify that vertex colours exist."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=out_path)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"Re-imported GLB {out_path} contains no meshes.")
    for obj in meshes:
        if len(obj.data.color_attributes) == 0:
            raise RuntimeError(
                f"Re-imported mesh '{obj.name}' has no colour attributes!"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Generate foreground_snow_ridges rock asset."
    )
    parser.add_argument("--tex", type=str, default="", help="Texture folder (unused)")
    parser.add_argument("--out", type=str, required=True, help="Output GLB path")
    args = parser.parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)

    X, Y, Z, rgba = build_heightfield(nx=380, ny=190)
    obj = create_mesh_object("foreground_snow_ridges_0", X, Y, Z, rgba)

    mat = create_rock_material()
    obj.data.materials.append(mat)

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    dims = obj.dimensions
    tri_count = len(obj.data.polygons)
    print(
        f"foreground_snow_ridges_0: size=({dims.x:.1f}m, {dims.y:.1f}m, {dims.z:.1f}m), tris={tri_count}"
    )

    export_glb(args.out)
    verify_glb(args.out)


if __name__ == "__main__":
    main()
