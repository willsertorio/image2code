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
    # 1. LARGE FORM: 3 clearly separate rounded snow ridges + 150 m saddles
    #    Crests at X = -1100 (300 m), X = 0 (220 m), X = +1100 (340 m)
    #    Saddles at X = -550 (150 m), X = +550 (150 m)
    #    Crest line sits at Y = 0 to +100 m (not at the back edge).
    # -------------------------------------------------------------------------
    crest_y = (
        45.0
        + 35.0 * np.sin(X * 0.0020 + 0.4)
        + 18.0 * np.cos(X * 0.0045 - 0.5)
    )
    xw = X + fbm_2d(X, Y, 750.0, 2, seed=101) * 35.0

    knots_x = [-1750.0, -1100.0, -550.0, 0.0, 550.0, 1100.0, 1750.0]
    knots_h = [0.0, 300.0, 150.0, 225.0, 150.0, 340.0, 0.0]
    crest_h = piecewise_cosine_1d(xw, knots_x, knots_h)

    # Cross-section perpendicular to crest (along Y):
    # Front (-Y): descends at ~25-35 deg to 0 m by Y = -650 m
    # Back (+Y): descends more gently (~20 deg) to 0 m by Y = +750 m
    dy_front = np.maximum(0.0, crest_y - Y)
    dy_back = np.maximum(0.0, Y - crest_y)

    # Front run reaches 0 by Y = -650 (run ~ 650 + crest_y)
    front_run = np.maximum(crest_y + 650.0, 520.0)
    t_front = np.clip(dy_front / front_run, 0.0, 1.0)
    # Soft rounded top (~150 m radius) transitioning into 25-35 deg front slope
    prof_front = (0.5 * (1.0 + np.cos(np.pi * t_front))) ** 0.92

    # Back run reaches 0 by Y = +750 (~20 deg slope)
    back_run = np.maximum(750.0 - crest_y, 550.0)
    t_back = np.clip(dy_back / back_run, 0.0, 1.0)
    prof_back = (0.5 * (1.0 + np.cos(np.pi * t_back))) ** 0.85

    y_profile = np.where(Y <= crest_y, prof_front, prof_back)
    Z = crest_h * y_profile

    # -------------------------------------------------------------------------
    # 2. MEDIUM-SCALE SNOW STRUCTURE: downslope gullies & soft drift lobes
    #    2-3 gullies per ridge on front faces, 15-30 m deep, 150-250 m apart.
    # -------------------------------------------------------------------------
    gully_specs = [
        # (x_center, depth_m, half_width_m)
        (-1310.0, 22.0, 82.0),
        (-1090.0, 26.0, 90.0),
        (-870.0, 18.0, 78.0),
        (-210.0, 20.0, 82.0),
        (35.0, 24.0, 88.0),
        (250.0, 17.0, 78.0),
        (870.0, 22.0, 86.0),
        (1110.0, 28.0, 92.0),
        (1340.0, 20.0, 84.0),
    ]

    front_gully_mask = smoothstep(crest_y + 15.0, crest_y - 110.0, Y) * smoothstep(
        -600.0, -380.0, Y
    )
    gully_depth_map = np.zeros_like(Z, dtype=np.float32)
    for idx, (gx, gd, gw) in enumerate(gully_specs):
        curve = 28.0 * np.sin((Y - crest_y) * 0.0055 + idx * 1.4)
        g = np.exp(-0.5 * (((X - (gx + curve)) / gw) ** 2))
        gully_depth_map += g * gd

    gully_cut = gully_depth_map * front_gully_mask * smoothstep(30.0, 110.0, Z)
    Z -= gully_cut

    # Broad pillowy snow drift lobes softening every ridge and hollow
    drifts = fbm_2d(X * 0.75, Y * 1.05, 320.0, 3, seed=205) * 12.0
    Z += drifts * smoothstep(25.0, 110.0, Z)

    # -------------------------------------------------------------------------
    # 3. SCULPTED ROCK BUTTRESSES (embedded directly into the heightfield)
    # -------------------------------------------------------------------------
    # (a) Left dark rock buttress: X = -1500 to -1000 m on front slope,
    #     heights 80-250 m, 6 irregular vertical ribs 40-60 m apart standing
    #     8-15 m proud, faces at 55-70 deg, tapering organically into the snow.
    warp_l = fbm_2d(X, Y, 140.0, 2, seed=311) * 40.0
    bl_x_mask = smoothstep(-1520.0, -1410.0, X + warp_l) * (
        1.0 - smoothstep(-1080.0, -970.0, X + warp_l)
    )
    bl_z_mask = smoothstep(65.0, 110.0, Z) * (1.0 - smoothstep(230.0, 270.0, Z))
    bl_front_mask = smoothstep(crest_y - 10.0, crest_y - 90.0, Y)
    bl_mask = bl_x_mask * bl_z_mask * bl_front_mask

    # Steepen the existing slope inside the buttress to ~60 deg via an S-curve
    # along Y centered on the mid-slope (Y ~ -230 m)
    y_mid_l = -225.0 + fbm_2d(X, Y, 180.0, 2, seed=317) * 35.0
    steep_l = np.tanh((Y - y_mid_l) / 55.0) * 38.0
    Z += steep_l * bl_mask

    # 6 irregular vertical ribs (40-60 m apart, varying widths, 8-15 m proud)
    rib_specs = [
        # (rx, half_width, height, curve_amp)
        (-1445.0, 22.0, 12.0, 14.0),
        (-1385.0, 26.0, 15.0, -12.0),
        (-1325.0, 20.0, 11.0, 16.0),
        (-1258.0, 28.0, 15.0, -10.0),
        (-1192.0, 23.0, 13.0, 12.0),
        (-1125.0, 25.0, 14.0, -15.0),
        (-1062.0, 20.0, 10.0, 10.0),
    ]
    ribs_l = np.zeros_like(Z, dtype=np.float32)
    clefts_l = np.zeros_like(Z, dtype=np.float32)
    for idx, (rx, rw, rh, camp) in enumerate(rib_specs):
        rcurve = camp * np.sin((Y + 225.0) * 0.012 + idx)
        dist_r = np.abs(X - (rx + rcurve)) / rw
        # Sharp slabby rib profile
        rib_v = np.clip(1.0 - dist_r * dist_r, 0.0, 1.0) ** 1.35
        ribs_l = np.maximum(ribs_l, rib_v * rh)
    # Clefts sit between the ribs
    clefts_l = (1.0 - np.clip(ribs_l / 12.0, 0.0, 1.0)) * 9.0
    rock_detail_l = (ridged_2d(X, Y, 45.0, 3, seed=331) - 0.5) * 10.0
    Z += (ribs_l - clefts_l + rock_detail_l) * bl_mask

    # (b) Right crag at X = +800 m (+620 to +980 m), heights 80-200 m,
    #     3-4 irregular stepped benches 20-40 m deep, 60 deg risers, jagged outline.
    warp_r = fbm_2d(X, Y, 130.0, 3, seed=401) * 48.0
    br_x_mask = smoothstep(600.0, 695.0, X + warp_r) * (
        1.0 - smoothstep(905.0, 1000.0, X + warp_r)
    )
    br_z_mask = smoothstep(65.0, 105.0, Z) * (1.0 - smoothstep(195.0, 235.0, Z))
    br_front_mask = smoothstep(crest_y - 15.0, crest_y - 95.0, Y)
    br_mask = br_x_mask * br_z_mask * br_front_mask

    # Warped elevation coordinate for 4 irregular stepped benches (~30 m vertical step)
    z_step_coord = Z + fbm_2d(X, Y, 95.0, 3, seed=419) * 18.0
    step_size = 32.0
    step_phase = (z_step_coord / step_size) - np.floor(z_step_coord / step_size)
    # Sharp riser (60 deg) over 28% of phase, gentle bench over 72%
    riser_shape = smoothstep(0.0, 0.28, step_phase)
    terraced_z = (np.floor(z_step_coord / step_size) + riser_shape) * step_size
    terrace_delta = np.clip(terraced_z - z_step_coord, -16.0, 16.0)
    # Add steepening and fractured block detail
    rock_detail_r = (ridged_2d(X, Y, 42.0, 3, seed=433) - 0.5) * 12.0
    Z += (terrace_delta * 1.15 + rock_detail_r) * br_mask

    # -------------------------------------------------------------------------
    # 4. 10 IRREGULAR ROCK OUTCROPS (10-30 m tall, merged into the slope,
    #    steep >= 50 deg downhill rock face + snow cap, varied X and Y)
    # -------------------------------------------------------------------------
    outcrops = [
        # (cx, cy_offset_from_crest, rx, ry, height, angle_deg)
        (-1360.0, -35.0, 56.0, 42.0, 24.0, 12.0),
        (-1020.0, -145.0, 62.0, 46.0, 28.0, -18.0),
        (-860.0, -40.0, 50.0, 38.0, 19.0, 8.0),
        (-460.0, -120.0, 54.0, 40.0, 22.0, -14.0),
        (-180.0, -30.0, 60.0, 44.0, 27.0, 15.0),
        (85.0, -175.0, 58.0, 42.0, 25.0, -10.0),
        (360.0, -45.0, 48.0, 36.0, 17.0, 20.0),
        (1060.0, -35.0, 64.0, 46.0, 29.0, -12.0),
        (1240.0, -160.0, 58.0, 42.0, 26.0, 16.0),
        (1390.0, -50.0, 52.0, 38.0, 21.0, -8.0),
    ]
    outcrop_rock_mask = np.zeros_like(Z, dtype=np.float32)
    for idx, (cx, cy_off, rx, ry, oh, ang_deg) in enumerate(outcrops):
        cy_crest = (
            45.0
            + 35.0 * np.sin(cx * 0.0020 + 0.4)
            + 18.0 * np.cos(cx * 0.0045 - 0.5)
        )
        cy = cy_crest + cy_off
        rad = np.radians(ang_deg)
        dx_raw = X - cx
        dy_raw = Y - cy
        dx_rot = dx_raw * np.cos(rad) + dy_raw * np.sin(rad)
        dy_rot = -dx_raw * np.sin(rad) + dy_raw * np.cos(rad)

        # Organic warp so knobs don't look like smooth pebbles
        owarp = fbm_2d(X, Y, 55.0, 2, seed=500 + idx * 13) * 0.18
        dx_o = dx_rot / rx + owarp
        # Steep downhill (-Y) cliff face, gentle uphill (+Y) snow-merged shoulder
        dy_o = np.where(
            dy_rot < 0.0,
            (-dy_rot) / (ry * 0.32),
            dy_rot / (ry * 1.25),
        )
        r2 = dx_o**2 + dy_o**2
        knob = smoothstep(1.0, 0.25, r2)
        Z += knob * oh

        # Track the steep downhill face of each knob for clean rock colouring
        downhill_face = smoothstep(0.95, 0.35, r2) * smoothstep(
            ry * 0.05, -ry * 0.22, dy_rot
        )
        outcrop_rock_mask = np.maximum(outcrop_rock_mask, downhill_face)

    # -------------------------------------------------------------------------
    # 5. FLAT SHOULDER FOR HUT: 30 m x 30 m at X = -1300 m, height 280 m
    # -------------------------------------------------------------------------
    hut_x, hut_y, hut_z = -1300.0, 40.0, 280.0
    dist_hut = np.sqrt((X - hut_x) ** 2 + (Y - hut_y) ** 2)
    hut_blend = 1.0 - smoothstep(18.0, 75.0, dist_hut)
    Z = Z * (1.0 - hut_blend) + hut_z * hut_blend

    # -------------------------------------------------------------------------
    # 6. CLAMP RELIEF <= 350 m AND FADE ALL 4 EDGES TO EXACTLY 0 m OVER 300 m
    #    Every height >= 0.0 (no negative skirt, no plate edge, no holes).
    # -------------------------------------------------------------------------
    Z = np.clip(Z, 0.0, 348.0)

    dist_edge_x = (width * 0.5) - np.abs(X)
    dist_edge_y = (depth * 0.5) - np.abs(Y)
    fade_x = smoothstep(0.0, 300.0, dist_edge_x)
    fade_y = smoothstep(0.0, 300.0, dist_edge_y)
    Z = np.maximum(0.0, Z * fade_x * fade_y)

    # -------------------------------------------------------------------------
    # 7. VERTEX COLOURS (Col): clean slope/orientation snow + dark rock faces
    # -------------------------------------------------------------------------
    dx = width / (nx - 1)
    dy = depth / (ny - 1)
    dz_dy, dz_dx = np.gradient(Z, dy, dx)
    norm_len = np.sqrt(dz_dx**2 + dz_dy**2 + 1.0)
    nx_v = -dz_dx / norm_len
    ny_v = -dz_dy / norm_len
    nz_v = 1.0 / norm_len
    slope_deg = np.degrees(np.arccos(np.clip(nz_v, -1.0, 1.0)))

    # Rock shows on steep faces (> 45 deg) and on the buttress/outcrop faces
    buttress_area = np.clip(bl_mask + br_mask, 0.0, 1.0)
    rock_by_slope = smoothstep(43.0, 50.0, slope_deg)
    rock_in_buttress = buttress_area * smoothstep(34.0, 44.0, slope_deg)
    rock_in_outcrop = outcrop_rock_mask * smoothstep(36.0, 46.0, slope_deg)
    rock_factor = np.clip(
        np.maximum(rock_by_slope, np.maximum(rock_in_buttress, rock_in_outcrop))
        * smoothstep(18.0, 45.0, Z),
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

    # Clean snow shading: sun-facing slopes #f3f5f9, gullies and lee sides #b8c2d6
    gully_shade = np.clip(gully_cut / 28.0, 0.0, 1.0)
    snow_t = np.clip(
        smoothstep(0.28, 0.85, ndotl) - gully_shade * 0.35, 0.0, 1.0
    )
    snow_col = (
        snow_shd[None, None, :] * (1.0 - snow_t[:, :, None])
        + snow_lit[None, None, :] * snow_t[:, :, None]
    )

    # Rock shading: risers/ribs #6a645e, clefts and shaded facets #44403c
    cleft_shade = np.clip((clefts_l / 9.0) * bl_mask, 0.0, 1.0)
    rock_t = np.clip(
        smoothstep(0.18, 0.75, ndotl) - cleft_shade * 0.55, 0.0, 1.0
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
