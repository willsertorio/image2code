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
    max_relief = 350.0

    x_1d = np.linspace(-width * 0.5, width * 0.5, nx, dtype=np.float32)
    y_1d = np.linspace(-depth * 0.5, depth * 0.5, ny, dtype=np.float32)
    X, Y = np.meshgrid(x_1d, y_1d)

    # -------------------------------------------------------------------------
    # 1. LARGE FORM: 3 rolling left-to-right snow ridges + 150 m saddles
    #    Crest summits: X=-1100 (300m), X=0 (220m), X=+1100 (340m) at Y=+100m
    #    Saddles: X=-550 (150m), X=+550 (150m)
    # -------------------------------------------------------------------------
    # Gentle organic meander of the crest line in Y
    crest_y = (
        100.0
        + 32.0 * np.sin(X * 0.0021 + 0.5)
        + 18.0 * np.cos(X * 0.0048 - 0.6)
    )
    # Subtle X warp so the three mounds feel natural rather than mechanical
    xw = X + fbm_2d(X, Y, 700.0, 2, seed=101) * 45.0

    knots_x = [-1750.0, -1100.0, -550.0, 0.0, 550.0, 1100.0, 1750.0]
    knots_h = [0.0, 300.0, 150.0, 220.0, 150.0, 340.0, 0.0]
    crest_h = piecewise_cosine_1d(xw, knots_x, knots_h)

    # Cross-section perpendicular to crest (along Y):
    # Front (-Y): slopes down at ~25-35 deg to 0 m at Y = -750
    # Back (+Y): slopes down more gently (~20-26 deg) to 0 m at Y = +750
    dy_front = np.maximum(0.0, crest_y - Y)
    dy_back = np.maximum(0.0, Y - crest_y)

    # Front run length scales with height so slopes stay in the 25-35 deg range
    front_run = np.clip(crest_h / np.tan(np.radians(28.0)) + 160.0, 380.0, 760.0)
    t_front = np.clip(dy_front / front_run, 0.0, 1.0)
    # Rounded crest transitioning smoothly to 0 at foot
    prof_front = 0.5 * (1.0 + np.cos(np.pi * t_front))

    # Back run length: gentler ~20-24 deg slope reaching 0 by Y = +750
    back_run = np.maximum(750.0 - crest_y, 350.0)
    t_back = np.clip(dy_back / back_run, 0.0, 1.0)
    prof_back = (0.5 * (1.0 + np.cos(np.pi * t_back))) ** 0.82

    y_profile = np.where(Y <= crest_y, prof_front, prof_back)
    Z = crest_h * y_profile

    # -------------------------------------------------------------------------
    # 2. MEDIUM-SCALE SNOW STRUCTURE: soft drift lobes & front-face gullies
    # -------------------------------------------------------------------------
    # 2-3 shallow gullies per ridge on the front face (15-30m deep, 150-250m apart)
    gully_centers = [
        -1320.0, -1080.0, -860.0,   # left ridge
        -220.0, 40.0, 240.0,        # middle ridge
        860.0, 1120.0, 1340.0,      # right ridge
    ]
    gully_depths = [22.0, 26.0, 18.0, 20.0, 24.0, 16.0, 22.0, 28.0, 20.0]
    gully_widths = [85.0, 95.0, 80.0, 85.0, 90.0, 80.0, 90.0, 95.0, 85.0]

    front_slope_mask = smoothstep(crest_y + 20.0, crest_y - 120.0, Y) * smoothstep(
        -680.0, -480.0, Y
    )
    gullies = np.zeros_like(Z, dtype=np.float32)
    for idx, (gx, gd, gw) in enumerate(
        zip(gully_centers, gully_depths, gully_widths)
    ):
        # Slight downslope curve for each gully
        curve = 30.0 * np.sin((Y - crest_y) * 0.006 + idx * 1.3)
        g = np.exp(-0.5 * (((X - (gx + curve)) / gw) ** 2))
        gullies += g * gd

    Z -= gullies * front_slope_mask * smoothstep(40.0, 140.0, Z)

    # Broad pillowy snow drift lobes softening every ridge and hollow
    drifts = fbm_2d(X * 0.8, Y * 1.1, 280.0, 3, seed=205) * 14.0
    Z += drifts * smoothstep(25.0, 120.0, Z)

    # -------------------------------------------------------------------------
    # 3. SCULPTED ROCK BUTTRESSES (real steep >55 deg faces in the heightfield)
    # -------------------------------------------------------------------------
    # (a) Left dark rock buttress: X = -1500 to -1000 m, heights ~100 to 250 m
    #     150 m tall, 6 parallel vertical slab ribs (50-60 m apart, 10-15 m proud)
    #     with steep front faces at 55-70 deg.
    bx_l_mask = smoothstep(-1530.0, -1440.0, X) * (
        1.0 - smoothstep(-1050.0, -960.0, X)
    )
    # 6 parallel vertical ribs spaced ~55 m apart
    rib_phase = (X + 1500.0) * (2.0 * np.pi / 58.0)
    rib_shape = 0.5 + 0.5 * np.cos(rib_phase)
    # Sharpen ribs slightly for slabby vertical columns
    rib_height = (rib_shape ** 1.4) * 14.0 - 4.0

    # Push the cliff edge forward in Y slightly along each rib so ribs stand proud
    cliff_y_l = -255.0 - rib_shape * 18.0 + 10.0 * np.sin(X * 0.012)
    # Steep front riser: 150 m rise over ~80 m in Y -> ~62 deg face!
    buttress_l_step = smoothstep(cliff_y_l - 85.0, cliff_y_l + 5.0, Y)
    # Back blend smoothly into the ridge above Y = -100
    buttress_l_back = 1.0 - smoothstep(-120.0, 40.0, Y)
    # Target elevation of the buttress shelf (~248 m at top, 95 m at base)
    buttress_l_target = 95.0 + (153.0 + rib_height) * buttress_l_step
    # Apply only where it carves/projects a real cliff on the front face
    bl_weight = bx_l_mask * buttress_l_back
    Z = Z * (1.0 - bl_weight) + np.maximum(Z, buttress_l_target) * bl_weight
    # Add vertical cleft incisions right on the steep face
    cleft_l = (1.0 - rib_shape) * 11.0 * bx_l_mask * smoothstep(
        cliff_y_l - 95.0, cliff_y_l - 35.0, Y
    ) * (1.0 - smoothstep(cliff_y_l - 10.0, cliff_y_l + 30.0, Y))
    Z -= cleft_l

    # (b) Centre-right craggy rock face: X = +800 m (+620 to +980 m),
    #     heights 80-200 m (120 m tall), stepped fractured blocks:
    #     3 benches (20-40 m wide) with 60 deg risers.
    bx_r_mask = smoothstep(610.0, 680.0, X) * (1.0 - smoothstep(930.0, 1000.0, X))
    # Blocky fracture offset along X (low-freq stepped blocks, no pixel noise)
    block_id = np.floor((X - 600.0) / 48.0)
    block_off = np.sin(block_id * 2.7 + 0.8) * 14.0
    block_h_off = np.cos(block_id * 3.1 + 0.4) * 9.0

    cy_r = -230.0 + block_off
    # 3 stepped benches with steep (~60 deg) risers:
    # Riser 1: 80 -> 122 m, Riser 2: 122 -> 162 m, Riser 3: 162 -> 202 m
    r1 = smoothstep(cy_r - 115.0, cy_r - 92.0, Y)
    r2 = smoothstep(cy_r - 62.0, cy_r - 40.0, Y)
    r3 = smoothstep(cy_r - 12.0, cy_r + 10.0, Y)
    buttress_r_target = 80.0 + 42.0 * r1 + 40.0 * r2 + 40.0 * r3 + block_h_off
    buttress_r_back = 1.0 - smoothstep(20.0, 120.0, Y)
    br_weight = bx_r_mask * buttress_r_back
    Z = Z * (1.0 - br_weight) + np.maximum(Z, buttress_r_target) * br_weight

    # -------------------------------------------------------------------------
    # 4. 10 SMALL CREST OUTCROPS (10-30 m sharp-edged knobs, snow cap on top,
    #    steep >55 deg rock face on downhill -Y side)
    # -------------------------------------------------------------------------
    outcrops = [
        # (cx, cy_offset_from_crest, rx, ry, height)
        (-1380.0, -30.0, 52.0, 38.0, 24.0),
        (-1140.0, -25.0, 58.0, 42.0, 28.0),
        (-920.0, -35.0, 46.0, 34.0, 20.0),
        (-420.0, -20.0, 44.0, 32.0, 18.0),
        (-130.0, -25.0, 55.0, 40.0, 26.0),
        (110.0, -30.0, 50.0, 36.0, 22.0),
        (460.0, -25.0, 42.0, 32.0, 16.0),
        (960.0, -20.0, 56.0, 40.0, 27.0),
        (1180.0, -25.0, 60.0, 42.0, 29.0),
        (1370.0, -30.0, 48.0, 35.0, 21.0),
    ]
    for cx, cy_off, rx, ry, oh in outcrops:
        cy = (
            100.0
            + 32.0 * np.sin(cx * 0.0021 + 0.5)
            + 18.0 * np.cos(cx * 0.0048 - 0.6)
            + cy_off
        )
        dx_o = (X - cx) / rx
        # Asymmetric Y: steep cliff on downhill (-Y) side, gentle snow cap on top/+Y
        dy_o = np.where(
            Y < cy - ry * 0.15,
            (cy - ry * 0.15 - Y) / (ry * 0.28),
            (Y - (cy - ry * 0.15)) / (ry * 0.95),
        )
        r2 = dx_o**2 + dy_o**2
        knob = np.clip(1.0 - r2, 0.0, 1.0)
        # Flat-ish snow cap on top, sharp cliff edge on downhill side
        knob = smoothstep(0.0, 0.65, knob)
        Z += knob * oh

    # -------------------------------------------------------------------------
    # 5. FLAT SHOULDER FOR HUT: 30m x 30m at X = -1300 m, height 280 m
    # -------------------------------------------------------------------------
    hut_x, hut_y, hut_z = -1300.0, 70.0, 280.0
    dist_hut = np.sqrt((X - hut_x) ** 2 + (Y - hut_y) ** 2)
    hut_blend = 1.0 - smoothstep(18.0, 70.0, dist_hut)
    Z = Z * (1.0 - hut_blend) + hut_z * hut_blend

    # -------------------------------------------------------------------------
    # 6. CLAMP RELIEF <= 350 m AND FADE ALL 4 EDGES OVER OUTER 300 m TO 0 m
    # -------------------------------------------------------------------------
    Z = np.clip(Z, 0.0, 348.0)

    dist_edge_x = (width * 0.5) - np.abs(X)
    dist_edge_y = (depth * 0.5) - np.abs(Y)
    fade_x = smoothstep(0.0, 300.0, dist_edge_x)
    fade_y = smoothstep(0.0, 300.0, dist_edge_y)
    Z *= fade_x * fade_y

    # Gentle 3% subterranean skirt right at the outer 45 m so it merges cleanly
    # into ground terrain without any vertical wall or step.
    min_edge_dist = np.minimum(dist_edge_x, dist_edge_y)
    skirt = (1.0 - smoothstep(0.0, 45.0, min_edge_dist)) * (0.03 * max_relief)
    Z -= skirt

    # -------------------------------------------------------------------------
    # 7. VERTEX COLOURS (Col): clean rock where slope > 45 deg, pillowy snow
    # -------------------------------------------------------------------------
    dx = width / (nx - 1)
    dy = depth / (ny - 1)
    dz_dy, dz_dx = np.gradient(Z, dy, dx)
    norm_len = np.sqrt(dz_dx**2 + dz_dy**2 + 1.0)
    nx_v = -dz_dx / norm_len
    ny_v = -dz_dy / norm_len
    nz_v = 1.0 / norm_len
    slope_deg = np.degrees(np.arccos(np.clip(nz_v, -1.0, 1.0)))

    # Concavity (Laplacian) for baked shading in gullies, hollows, and rock clefts
    d2z_dx2 = np.gradient(dz_dx, dx, axis=1)
    d2z_dy2 = np.gradient(dz_dy, dy, axis=0)
    laplacian = d2z_dx2 + d2z_dy2
    concavity = np.clip(laplacian * 28.0, -1.0, 1.0)

    # Clean, solid rock patches strictly where slope exceeds 45 deg (no noise dither)
    rock_factor = smoothstep(42.0, 48.0, slope_deg) * smoothstep(15.0, 40.0, Z)

    # Directional sunlight from upper-left-front (-X, -Y, +Z)
    light_dir = np.array([-0.42, -0.52, 0.74], dtype=np.float32)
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

    # Snow shading: strong readable contrast from #f3f5f9 (lit) to #b8c2d6 (gullies/lee)
    snow_t = np.clip(
        smoothstep(0.22, 0.86, ndotl) - concavity * 0.42, 0.0, 1.0
    )
    snow_col = (
        snow_shd[None, None, :] * (1.0 - snow_t[:, :, None])
        + snow_lit[None, None, :] * snow_t[:, :, None]
    )

    # Rock shading: #6a645e on lit faces, #44403c in clefts and shaded facets
    rock_t = np.clip(
        smoothstep(0.15, 0.78, ndotl) - concavity * 0.45, 0.0, 1.0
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
