import argparse
import os
import sys
import numpy as np
import bpy
import bmesh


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

    # Quintic smoothstep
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
    lacunarity: float = 2.1,
) -> np.ndarray:
    """Ridged multifractal noise in [0, 1]."""
    total = np.zeros_like(x, dtype=np.float32)
    amp = 1.0
    freq_scale = scale
    norm = 0.0
    weight = np.ones_like(x, dtype=np.float32)
    for i in range(octaves):
        n = value_noise_2d(x, y, freq_scale, seed + i * 53) * 2.0 - 1.0
        r = 1.0 - np.abs(n)
        r = r * r * weight
        weight = np.clip(r * 1.8, 0.2, 1.0)
        total += r * amp
        norm += amp
        amp *= persistence
        freq_scale /= lacunarity
    return total / norm


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_heightfield(nx: int = 360, ny: int = 180):
    """Build the 3500m x 1500m foreground snow ridges heightfield and vertex colours."""
    width = 3500.0
    depth = 1500.0
    max_relief = 350.0

    x_1d = np.linspace(-width * 0.5, width * 0.5, nx, dtype=np.float32)
    y_1d = np.linspace(-depth * 0.5, depth * 0.5, ny, dtype=np.float32)
    X, Y = np.meshgrid(x_1d, y_1d)

    # Gentle domain warp for natural, pillowy snow forms
    warp_x = fbm_2d(X, Y, 650.0, 3, seed=101) * 90.0
    warp_y = fbm_2d(X, Y, 650.0, 3, seed=202) * 70.0
    Xw = X + warp_x
    Yw = Y + warp_y

    # -------------------------------------------------------------------------
    # 1. LARGE FORM: 3 smooth rounded snow ridges (300m, 220m, 340m) + 150m saddles
    # -------------------------------------------------------------------------
    # Continuous undulating spine running left-to-right at Y ~ 60..140 m
    spine_y = (
        90.0
        + 45.0 * np.sin(X * 0.0022 + 0.4)
        + 25.0 * np.cos(X * 0.0045 - 0.8)
    )
    dy_spine = (Yw - spine_y) / 420.0
    # Base saddle ridge (~150 m)
    base_spine = 152.0 * np.exp(-0.5 * (dy_spine**2) * 1.15)

    # Left ridge: ~300 m, centred around X = -1180 m
    r_left = np.exp(
        -0.5 * (((Xw + 1180.0) / 430.0) ** 2 + ((Yw - 80.0) / 360.0) ** 2)
    )
    # Middle ridge: ~220 m, centred around X = -60 m
    r_mid = np.exp(
        -0.5 * (((Xw + 60.0) / 360.0) ** 2 + ((Yw - 110.0) / 350.0) ** 2)
    )
    # Right ridge: ~340 m, centred around X = +1160 m
    r_right = np.exp(
        -0.5 * (((Xw - 1160.0) / 470.0) ** 2 + ((Yw - 130.0) / 380.0) ** 2)
    )

    # Combine smoothly using smooth maximum / additive domes over the 150m spine
    Z = base_spine.copy()
    Z = np.maximum(Z, 300.0 * r_left)
    Z = np.maximum(Z, 222.0 * r_mid)
    Z = np.maximum(Z, 338.0 * r_right)

    # Soften the junctions between spine and ridges so saddles sit smoothly at ~150m
    Z = 0.65 * Z + 0.35 * (
        base_spine * 0.62 + 175.0 * r_left + 105.0 * r_mid + 210.0 * r_right
    )

    # Secondary foreground rolling snow swells (-Y side) for pillowy depth
    lobe_fl = 135.0 * np.exp(
        -0.5 * (((Xw + 1180.0) / 340.0) ** 2 + ((Yw + 240.0) / 210.0) ** 2)
    )
    lobe_fm = 110.0 * np.exp(
        -0.5 * (((Xw + 180.0) / 380.0) ** 2 + ((Yw + 260.0) / 220.0) ** 2)
    )
    lobe_fr = 145.0 * np.exp(
        -0.5 * (((Xw - 860.0) / 340.0) ** 2 + ((Yw + 230.0) / 210.0) ** 2)
    )
    Z = np.maximum(Z, lobe_fl)
    Z = np.maximum(Z, lobe_fm)
    Z = np.maximum(Z, lobe_fr)

    # Broad smooth snow drifts softening every slope
    drifts = fbm_2d(X * 0.7, Y * 1.2, 320.0, 3, seed=303) * 14.0
    Z += drifts * smoothstep(20.0, 120.0, Z)

    # -------------------------------------------------------------------------
    # 2. MEDIUM STRUCTURE: Rock buttresses & scattered crest outcrops
    # -------------------------------------------------------------------------
    rock_mask = np.zeros_like(Z, dtype=np.float32)

    # (a) Left dark rock buttress: X = -1500 to -1000 m, ~150 m tall, forward-facing vertical slabs
    bx_l = (X + 1240.0) / 230.0
    by_l = (Y + 260.0) / 140.0
    # Steep front (-Y), gentler snow-draped back (+Y)
    buttress_l_env = np.exp(-0.5 * (bx_l**2)) * np.where(
        Y < -260.0,
        np.exp(-0.5 * ((Y + 260.0) / 75.0) ** 2),
        np.exp(-0.5 * ((Y + 260.0) / 170.0) ** 2),
    )
    # Vertical slab flutes running down the front face
    slabs_l = (
        ridged_2d(X * 1.8, Y * 0.35, 55.0, 3, seed=401) * 18.0
        + fbm_2d(X * 2.2, Y * 0.4, 28.0, 2, seed=402) * 8.0
    )
    buttress_l_h = 155.0 * buttress_l_env + slabs_l * buttress_l_env
    Z = np.maximum(Z, buttress_l_h)
    # Mark front steep face of left buttress as rock
    front_l = smoothstep(-190.0, -310.0, Y) * np.exp(-0.5 * (bx_l**2) * 1.1)
    rock_mask = np.maximum(rock_mask, np.clip(front_l * 1.35, 0.0, 1.0))

    # (b) Centre-right craggy rock face: X = +800 m, ~120 m tall, fractured blocks
    bx_r = (X - 810.0) / 190.0
    buttress_r_env = np.exp(-0.5 * (bx_r**2)) * np.where(
        Y < -240.0,
        np.exp(-0.5 * ((Y + 240.0) / 70.0) ** 2),
        np.exp(-0.5 * ((Y + 240.0) / 160.0) ** 2),
    )
    # Fractured blocky crags
    blocks_r = (
        ridged_2d(X * 1.2, Y * 1.2, 48.0, 4, seed=501) * 20.0
        + np.floor(fbm_2d(X, Y, 65.0, 2, seed=502) * 4.0) * 3.5
    )
    buttress_r_h = 128.0 * buttress_r_env + blocks_r * buttress_r_env
    Z = np.maximum(Z, buttress_r_h)
    front_r = smoothstep(-170.0, -290.0, Y) * np.exp(-0.5 * (bx_r**2) * 1.15)
    rock_mask = np.maximum(rock_mask, np.clip(front_r * 1.35, 0.0, 1.0))

    # (c) Scattered rock outcrops (10 to 30 m) along the crests
    outcrops = [
        # (cx, cy, rx, ry, height)
        (-1480.0, 20.0, 95.0, 65.0, 26.0),
        (-1050.0, 90.0, 80.0, 55.0, 22.0),
        (-210.0, 50.0, 95.0, 65.0, 28.0),
        (95.0, 70.0, 85.0, 55.0, 24.0),
        (-80.0, -140.0, 75.0, 50.0, 18.0),
        (980.0, 110.0, 100.0, 65.0, 26.0),
        (1380.0, 140.0, 85.0, 55.0, 20.0),
        (150.0, -220.0, 65.0, 45.0, 15.0),
    ]
    for idx, (cx, cy, rx, ry, oh) in enumerate(outcrops):
        o_env = np.exp(
            -0.5 * (((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2)
        )
        o_crag = ridged_2d(X, Y, 35.0, 3, seed=600 + idx * 17)
        Z += o_env * oh * (0.45 + 0.55 * o_crag)
        # Expose rock mostly on the front/steeper side of each outcrop
        o_front = o_env * smoothstep(cy + ry * 0.4, cy - ry * 0.6, Y)
        rock_mask = np.maximum(rock_mask, np.clip(o_front * 1.4, 0.0, 1.0))

    # Fine rocky relief ONLY on rock_mask areas; keep snowfields smooth and pillowy
    fine_rock = (
        ridged_2d(X, Y, 24.0, 3, seed=707) * 6.5
        + fbm_2d(X, Y, 14.0, 2, seed=708) * 2.5
    )
    Z += fine_rock * rock_mask

    # -------------------------------------------------------------------------
    # 3. FLAT SHOULDER FOR HUT: 30m x 30m at X = -1300 m, height 280 m
    # -------------------------------------------------------------------------
    hut_x, hut_y, hut_z = -1300.0, 55.0, 280.0
    dist_hut = np.sqrt((X - hut_x) ** 2 + (Y - hut_y) ** 2)
    # Flat 30m x 30m core (radius 18m), smooth blend out to 75m
    hut_blend = 1.0 - smoothstep(18.0, 75.0, dist_hut)
    Z = Z * (1.0 - hut_blend) + hut_z * hut_blend
    # Ensure the hut shoulder is snow-covered
    rock_mask *= 1.0 - hut_blend

    # -------------------------------------------------------------------------
    # 4. CLAMP RELIEF <= 350 m AND APPLY OUTER RIM SKIRT (-3% = -10.5 m)
    # -------------------------------------------------------------------------
    Z = np.clip(Z, 0.0, 348.0)

    # Smooth edge taper to 0 near the footprint boundary
    ex = np.abs(X) / (width * 0.5)
    ey = np.abs(Y) / (depth * 0.5)
    edge_t = np.maximum(ex, ey)
    rim_fade = 1.0 - smoothstep(0.84, 0.97, edge_t)
    Z *= rim_fade

    # Skirt: outer 3% of footprint drops smoothly to -10.5 m (-3% of 350 m)
    skirt_depth = 0.03 * max_relief
    skirt = smoothstep(0.95, 1.0, edge_t) * skirt_depth
    Z -= skirt

    # -------------------------------------------------------------------------
    # 5. VERTEX COLOURS (Col): ~85% snow, 15% rock
    # -------------------------------------------------------------------------
    dx = width / (nx - 1)
    dy = depth / (ny - 1)
    dz_dy, dz_dx = np.gradient(Z, dy, dx)
    # Surface normals
    norm_len = np.sqrt(dz_dx**2 + dz_dy**2 + 1.0)
    nx_v = -dz_dx / norm_len
    ny_v = -dz_dy / norm_len
    nz_v = 1.0 / norm_len
    slope_deg = np.degrees(np.arccos(np.clip(nz_v, -1.0, 1.0)))

    # Concavity (Laplacian) for soft baked shading in hollows/gullies
    d2z_dx2 = np.gradient(dz_dx, dx, axis=1)
    d2z_dy2 = np.gradient(dz_dy, dy, axis=0)
    laplacian = d2z_dx2 + d2z_dy2
    concavity = np.clip(laplacian * 18.0, -1.0, 1.0)  # positive in hollows

    # Final rock vs snow blend: rock on steep parts of rock_mask, with snow streaks on ledges
    rock_noise = fbm_2d(X, Y, 38.0, 3, seed=808)
    ledge_snow = smoothstep(32.0, 18.0, slope_deg) * 0.55
    rock_factor = smoothstep(
        0.32,
        0.62,
        rock_mask * (0.75 + 0.35 * smoothstep(22.0, 48.0, slope_deg))
        + rock_noise * 0.16
        - ledge_snow,
    )
    # Keep skirt and very low flat areas snow
    rock_factor *= smoothstep(10.0, 35.0, Z)

    # Soft directional lighting (from upper-left-front, matching reference)
    light_dir = np.array([-0.45, -0.55, 0.70], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    ndotl = np.clip(
        nx_v * light_dir[0] + ny_v * light_dir[1] + nz_v * light_dir[2],
        0.0,
        1.0,
    )

    # Palette from brief (converted to linear RGB)
    snow_lit = hex_to_linear("#f3f5f9")
    snow_shd = hex_to_linear("#b8c2d6")
    rock_lit = hex_to_linear("#6a645e")
    rock_shd = hex_to_linear("#44403c")

    # Snow shading: combine directional light, concavity (hollows bluer/darker), subtle drift tint
    snow_var = fbm_2d(X, Y, 140.0, 2, seed=901) * 0.08
    snow_t = np.clip(
        ndotl * 0.85 + 0.18 - concavity * 0.25 + snow_var, 0.0, 1.0
    )
    snow_col = (
        snow_shd[None, None, :] * (1.0 - snow_t[:, :, None])
        + snow_lit[None, None, :] * snow_t[:, :, None]
    )

    # Rock shading: darker in recesses/crevices, slight warm/cool mineral variation
    rock_var = fbm_2d(X, Y, 32.0, 3, seed=902) * 0.14
    rock_t = np.clip(
        ndotl * 0.78 + 0.10 - concavity * 0.35 + rock_var, 0.0, 1.0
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

    # Build triangulated faces (2 triangles per grid cell)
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

    # Smooth shading
    mesh.polygons.foreach_set(
        "use_smooth", np.ones(len(mesh.polygons), dtype=bool)
    )

    # Vertex colour attribute "Col"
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

    X, Y, Z, rgba = build_heightfield(nx=360, ny=180)
    obj = create_mesh_object("foreground_snow_ridges_0", X, Y, Z, rgba)

    mat = create_rock_material()
    obj.data.materials.append(mat)

    # Apply transforms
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
