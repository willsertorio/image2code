import sys
import os
import argparse
import math
import numpy as np

import bpy
import bmesh


# ---------------------------------------------------------------------------
# Deterministic 2D procedural noise in NumPy
# ---------------------------------------------------------------------------

def _make_perm(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = np.arange(256, dtype=np.int32)
    rng.shuffle(p)
    return np.concatenate([p, p])


def value_noise_2d(x: np.ndarray, y: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Fast vectorized 2D value noise in [0, 1] with quintic interpolation."""
    xi = np.floor(x).astype(np.int32)
    yi = np.floor(y).astype(np.int32)
    xf = x - xi
    yf = y - yi

    xi &= 255
    yi &= 255

    u = xf * xf * xf * (xf * (xf * 6.0 - 15.0) + 10.0)
    v = yf * yf * yf * (yf * (yf * 6.0 - 15.0) + 10.0)

    aa = perm[perm[xi] + yi] / 255.0
    ab = perm[perm[xi] + yi + 1] / 255.0
    ba = perm[perm[xi + 1] + yi] / 255.0
    bb = perm[perm[xi + 1] + yi + 1] / 255.0

    x1 = aa + u * (ba - aa)
    x2 = ab + u * (bb - ab)
    return x1 + v * (x2 - x1)


def fbm_2d(
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    octaves: int = 4,
    lacunarity: float = 2.05,
    gain: float = 0.5,
) -> np.ndarray:
    """Fractal Brownian motion in [-1, 1]."""
    perm = _make_perm(seed)
    total = np.zeros_like(x, dtype=np.float64)
    amp = 1.0
    freq = 1.0
    norm = 0.0
    for i in range(octaves):
        n = value_noise_2d(x * freq + i * 17.3, y * freq + i * 31.7, perm) * 2.0 - 1.0
        total += n * amp
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm


def ridged_mf_2d(
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    octaves: int = 4,
    lacunarity: float = 2.05,
    gain: float = 0.5,
) -> np.ndarray:
    """Ridged multifractal noise in [0, 1]."""
    perm = _make_perm(seed)
    total = np.zeros_like(x, dtype=np.float64)
    amp = 1.0
    freq = 1.0
    weight = np.ones_like(x, dtype=np.float64)
    norm = 0.0
    for i in range(octaves):
        n = value_noise_2d(x * freq + i * 23.1, y * freq + i * 11.9, perm) * 2.0 - 1.0
        signal = 1.0 - np.abs(n)
        signal = signal * signal * weight
        weight = np.clip(signal * 1.8, 0.0, 1.0)
        total += signal * amp
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def hex_to_linear_rgb(hex_str: str) -> np.ndarray:
    s = hex_str.lstrip("#")
    rgb = np.array([int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float64)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


# ---------------------------------------------------------------------------
# Shared alpine structure helpers
# ---------------------------------------------------------------------------

def apply_limestone_bands(
    z: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    dx: float,
    seed: int,
    strength: float = 1.0,
    min_z: float = 250.0,
) -> np.ndarray:
    """Quantize height above min_z into 20-40 m stepped limestone terraces.

    Produces near-vertical risers (>60 deg) and gentler ledges (8-15 deg),
    with ±30% spacing variation and 400 m wavelength, 30 m amplitude warping.
    """
    gy, gx = np.gradient(z, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    # Mask: active above 250 m on slopes where bands can form (not flat plateau tops)
    above_base = smoothstep(min_z - 40.0, min_z + 45.0, z)
    slope_mask = smoothstep(18.0, 32.0, slope_deg)
    band_mask = above_base * slope_mask * strength

    # Warp band lines with 400 m wavelength, 30 m amplitude low-frequency noise
    warp = fbm_2d(X / 400.0, Y / 400.0, seed + 101, octaves=3) * 30.0
    z_w = z + warp

    # Varying terrace spacing by ±30% around 30 m (21-39 m) via monotonic height warp
    u = z_w / 30.0 + 0.28 * np.sin(z_w / 85.0) + 0.16 * np.cos(z_w / 145.0)
    f = u - np.floor(u)

    # Stair profile: flat-ish ledge (0..0.52), steep riser (0.52..0.95)
    f_step = f * 0.22 + 0.78 * smoothstep(0.46, 0.90, f)
    delta = (f_step - f) * 30.0

    z_out = z + delta * band_mask
    return z_out


def apply_lower_snow_roll_and_taper(
    z: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    seed: int,
    half_size: float = 1500.0,
    skirt_depth: float = 24.0,
) -> np.ndarray:
    """Add smooth rolling 5-15 m snow undulations in the lower 200 m and
    taper smoothly to 0 over the outer 300 m with a gentle 3% skirt below z=0.
    """
    # Gentle 5-15 m rolling snow undulations in the lower 200 m
    roll = fbm_2d(X / 340.0, Y / 340.0, seed + 404, octaves=3) * 11.0
    low_snow_mask = (1.0 - smoothstep(150.0, 240.0, z)) * smoothstep(4.0, 45.0, z)
    z = z + roll * low_snow_mask

    # Smooth taper to 0 over the outer 300 m (from 1200 m to 1460 m)
    # Use smooth circular/rounded-square blend so there is no square plinth
    d_box = np.maximum(np.abs(X), np.abs(Y))
    d_rad = np.hypot(X, Y)
    d = np.maximum(d_box, 0.88 * d_rad)

    fade = 1.0 - smoothstep(half_size - 320.0, half_size - 45.0, d)
    z = np.maximum(0.0, z) * fade

    # Gentle skirt continuing ~3% below z=0 at the very outer rim
    skirt = smoothstep(half_size - 55.0, half_size, d_box) * skirt_depth
    z = z - skirt
    return z


# ---------------------------------------------------------------------------
# Variant A: Pointed Pyramid
# ---------------------------------------------------------------------------

def build_variant_a(X: np.ndarray, Y: np.ndarray, dx: float) -> np.ndarray:
    seed = 1001

    # Offset summit 150 m off-centre for asymmetry
    cx, cy = -120.0, 90.0
    Xs = X - cx
    Ys = Y - cy

    # Gentle coordinate warp so ridges are organic, not ruler-straight
    wx = fbm_2d(X / 680.0, Y / 680.0, seed + 1, octaves=3) * 75.0
    wy = fbm_2d(X / 680.0, Y / 680.0, seed + 2, octaves=3) * 75.0
    Xw = Xs + wx
    Yw = Ys + wy

    r = np.hypot(Xw, Yw)
    theta = np.arctan2(Yw, Xw)  # [-pi, pi]

    # 3 main ridges at 0, 120, 240 degrees
    ridge_angles = np.radians([0.0, 120.0, 240.0])
    d_angles = []
    for ang in ridge_angles:
        da = np.abs(np.arctan2(np.sin(theta - ang), np.cos(theta - ang)))
        d_angles.append(da)
    d_angles = np.stack(d_angles, axis=0)
    min_da = np.min(d_angles, axis=0)

    # Face between 0° and 120° (centred at 60°) is a steep ~50° rock wall.
    # The other two faces (centred at 180° and -60°) are ~35° concave snow faces.
    da_steep = np.abs(np.arctan2(np.sin(theta - np.radians(60.0)), np.cos(theta - np.radians(60.0))))
    steep_face_w = 1.0 - smoothstep(np.radians(18.0), np.radians(52.0), da_steep)

    # Sharp ridged-noise crests standing 60-100 m proud of the faces
    ridge_width = np.radians(18.0)
    ridge_crest = np.exp(-min_da / ridge_width)
    crest_noise = ridged_mf_2d(X / 260.0, Y / 260.0, seed + 15, octaves=3)

    # Base pyramid profile:
    # Steep 50° face drops faster (smaller horizontal scale);
    # 35° snow faces have a broader, concave profile.
    face_scale = 1220.0 - 440.0 * steep_face_w
    eff_scale = face_scale * (1.0 - ridge_crest) + 1300.0 * ridge_crest

    t = np.clip(r / eff_scale, 0.0, 1.3)
    # Concave profile on snow faces (exponent 1.45), steeper upper wall on 50° face
    concave_exp = 1.45 - 0.25 * steep_face_w
    z = 835.0 * np.maximum(0.0, 1.0 - t) ** concave_exp

    # Ridges stand 60-100 m proud of faces
    z += ridge_crest * (70.0 + 35.0 * crest_noise) * smoothstep(1300.0, 180.0, r)

    # 2-3 rocky teeth per ridge (40-80 m bumps at irregular distances 300-900 m)
    teeth_specs = [
        # (ridge_idx, radius, width_r, width_ang_deg, height)
        (0, 320.0, 85.0, 9.5, 62.0),
        (0, 610.0, 105.0, 10.5, 76.0),
        (0, 880.0, 95.0, 11.0, 48.0),
        (1, 380.0, 95.0, 9.0, 72.0),
        (1, 760.0, 110.0, 10.5, 65.0),
        (2, 340.0, 90.0, 9.0, 68.0),
        (2, 650.0, 105.0, 10.0, 78.0),
        (2, 910.0, 95.0, 11.0, 50.0),
    ]
    for r_idx, r0, wr, wang, h_tooth in teeth_specs:
        da = d_angles[r_idx]
        tooth = np.exp(-0.5 * ((r - r0) / wr) ** 2 - 0.5 * (da / np.radians(wang)) ** 2)
        z += tooth * h_tooth

    # Cut 4-6 couloirs (20-40 m wide, 15-30 m deep) running downhill on each face
    couloir_angles_deg = [
        24.0, 45.0, 66.0, 86.0, 102.0,          # face 0-120°
        142.0, 165.0, 188.0, 212.0, 226.0,      # face 120-240°
        -98.0, -76.0, -54.0, -34.0, -16.0,      # face 240-360°
    ]
    couloir_carve = np.zeros_like(X)
    for i, c_deg in enumerate(couloir_angles_deg):
        c_ang = np.radians(c_deg)
        # Slight downhill meander so couloirs aren't straight radial lines
        meander = 0.08 * np.sin(r / 170.0 + i * 1.7) + 0.05 * np.cos(r / 95.0 - i * 0.9)
        da_c = np.abs(np.arctan2(np.sin(theta - c_ang - meander), np.cos(theta - c_ang - meander)))
        # Arc width ~25-35 m -> angular width scales as width / r
        half_w = (14.0 + (i % 3) * 4.5) / np.maximum(r, 140.0)
        depth = 18.0 + (i % 4) * 3.5
        c_profile = np.exp(-0.5 * (da_c / half_w) ** 2)
        couloir_carve += c_profile * depth

    couloir_mask = smoothstep(160.0, 320.0, r) * smoothstep(180.0, 340.0, z) * (1.0 - 0.7 * ridge_crest)
    z -= couloir_carve * couloir_mask

    # Horizontal stepped limestone cliff bands above 250 m
    z = apply_limestone_bands(z, X, Y, dx, seed + 20, strength=1.0, min_z=250.0)

    # Normalize summit to ~900 m
    z_max = np.max(z)
    if z_max > 1.0:
        z *= 900.0 / z_max

    z = apply_lower_snow_roll_and_taper(z, X, Y, seed)
    return z


# ---------------------------------------------------------------------------
# Variant B: Long Saw-Tooth Ridge
# ---------------------------------------------------------------------------

def build_variant_b(X: np.ndarray, Y: np.ndarray, dx: float) -> np.ndarray:
    seed = 2002

    # Natural meandering spine along X
    y_spine = (
        95.0 * np.sin(X / 520.0 + 0.35)
        + 45.0 * np.cos(X / 260.0 - 0.6)
        + fbm_2d(X / 550.0, Y / 550.0, seed + 1, octaves=2) * 45.0
    )
    dy = Y - y_spine

    # Along-X envelope (3000 m long, tapering smoothly over outer 300 m)
    x_env = 1.0 - smoothstep(1060.0, 1400.0, np.abs(X))

    # Continuous crest along X: base ridge at ~640 m (saddles never drop below ~600 m)
    crest_base = 635.0 + 25.0 * np.sin(X / 420.0) + fbm_2d(X / 300.0, np.zeros_like(X), seed + 3, octaves=3) * 28.0

    # 6 jagged towers of different heights (720-850 m) and widths (80-250 m) at irregular spacing
    towers = [
        # (x_pos, width_x, height_boost)
        (-1010.0, 115.0, 115.0),
        (-630.0, 185.0, 195.0),
        (-170.0, 95.0, 155.0),
        (150.0, 220.0, 215.0),
        (580.0, 130.0, 165.0),
        (960.0, 105.0, 105.0),
    ]
    tower_field = np.zeros_like(X)
    for tx, wx, th in towers:
        dx_t = np.abs(X - tx) / wx
        # Sharp asymmetric ridge tooth
        tower_field = np.maximum(tower_field, th * np.exp(-1.1 * (dx_t ** 1.35)))

    crest_h = (crest_base + tower_field) * x_env

    # Footprint depth in Y ~1500 m, tapering smoothly (not a rectangular block):
    # North side (+Y, dy > 0): steep 55-65° rock (~520 m horizontal run)
    # South side (-Y, dy < 0, facing camera): 30-35° stepped snow slope (~950 m horizontal run)
    # Modulate width slightly along X for organic footprint
    width_var = 1.0 + 0.16 * np.sin(X / 460.0 + 0.8) + 0.10 * fbm_2d(X / 400.0, Y / 400.0, seed + 4, octaves=2)
    north_run = 540.0 * width_var
    south_run = 960.0 * width_var

    north_dist = np.maximum(0.0, dy)
    south_dist = np.maximum(0.0, -dy)

    north_fall = np.maximum(0.0, 1.0 - north_dist / north_run) ** 1.55
    south_fall = np.maximum(0.0, 1.0 - south_dist / south_run) ** 1.25
    cross_fall = np.where(dy >= 0.0, north_fall, south_fall)

    z = crest_h * cross_fall

    # Secondary rocky spurs descending from towers toward south (-Y)
    spur_field = np.zeros_like(X)
    for idx, (tx, wx, th) in enumerate(towers):
        spur_x = tx + south_dist * (0.16 if idx % 2 == 0 else -0.14)
        spur = np.exp(-0.5 * ((X - spur_x) / (wx * 0.55)) ** 2) * np.exp(-south_dist / 420.0)
        spur_field += spur * (0.32 * th) * (dy < 0.0)
    z += spur_field * x_env

    # Cut gullies/couloirs on the steep north face (+Y) and a few on the south face
    gully_x = X + 0.12 * dy * np.sin(X / 310.0)
    gully_n = ridged_mf_2d(gully_x / 120.0, Y / 450.0, seed + 12, octaves=3)
    gully_carve = np.maximum(0.0, 0.52 - gully_n) * 65.0
    north_gully_mask = smoothstep(20.0, 140.0, dy) * smoothstep(180.0, 340.0, z)
    south_gully_mask = smoothstep(40.0, 220.0, -dy) * smoothstep(220.0, 380.0, z) * 0.45
    z -= gully_carve * (north_gully_mask + south_gully_mask)

    # Horizontal stepped limestone cliff bands (3-4 bands of ~30 m on south side)
    z = apply_limestone_bands(z, X, Y, dx, seed + 20, strength=1.05, min_z=250.0)

    # Normalize highest tower to ~850 m
    z_max = np.max(z)
    if z_max > 1.0:
        z *= 850.0 / z_max

    z = apply_lower_snow_roll_and_taper(z, X, Y, seed)
    return z


# ---------------------------------------------------------------------------
# Variant C: Broad Flat-Topped Massif
# ---------------------------------------------------------------------------

def build_variant_c(X: np.ndarray, Y: np.ndarray, dx: float) -> np.ndarray:
    seed = 3003

    # Organic plateau footprint (~680 m radius, slightly wider in X)
    theta = np.arctan2(Y, X)
    r_plat = (
        670.0
        + 90.0 * np.cos(2.0 * theta - 0.25)
        + 55.0 * np.sin(3.0 * theta + 0.7)
        + fbm_2d(X / 480.0, Y / 480.0, seed + 1, octaves=3) * 75.0
    )
    r = np.hypot(X, Y)

    # One side (+Y, back) is a long ramp down to the base;
    # the other 3 sides (-Y front, -X left, +X right) have 150 m+ vertical cliff bands
    da_ramp = np.abs(np.arctan2(np.sin(theta - np.radians(90.0)), np.cos(theta - np.radians(90.0))))
    ramp_w = 1.0 - smoothstep(np.radians(26.0), np.radians(64.0), da_ramp)

    # Plateau top at ~750 m with a gentle ~10° snowy tilt
    # tan(10°) ≈ 0.176; tilt gently toward +Y (ramp side) and slightly -X
    tilt = -0.14 * Y + 0.04 * X
    plateau_z = 750.0 + np.clip(tilt, -85.0, 85.0)
    plateau_z += fbm_2d(X / 420.0, Y / 420.0, seed + 2, octaves=3) * 14.0

    dr = r - r_plat

    # 150 m+ steep cliff drop on 3 sides, then concave snow apron down to base
    cliff_drop = smoothstep(-20.0, 125.0, dr)
    apron_drop = smoothstep(85.0, 640.0, dr)
    z_steep = plateau_z * (1.0 - 0.34 * cliff_drop) * (1.0 - apron_drop) ** 1.2

    # Long ramp on +Y side
    ramp_drop = smoothstep(-35.0, 720.0, dr)
    z_ramp = plateau_z * (1.0 - ramp_drop) ** 1.12

    z = z_steep * (1.0 - ramp_w) + z_ramp * ramp_w

    # Apply stepped limestone cliff bands (keep plateau top smooth snow)
    on_plateau = 1.0 - smoothstep(-50.0, 35.0, dr)
    z_banded = apply_limestone_bands(z, X, Y, dx, seed + 20, strength=1.15, min_z=250.0)
    z = z * (0.9 * on_plateau) + z_banded * (1.0 - 0.9 * on_plateau)

    # Normalize plateau peak to ~810 m (centre ~750 m)
    z_max = np.max(z)
    if z_max > 1.0:
        z *= 810.0 / z_max

    z = apply_lower_snow_roll_and_taper(z, X, Y, seed)
    return z


# ---------------------------------------------------------------------------
# Vertex colour baking (Col)
# ---------------------------------------------------------------------------

def compute_vertex_colours(
    z: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    dx: float,
    seed: int,
) -> np.ndarray:
    """Compute per-vertex RGBA linear colours matching the brief's palette."""
    gy, gx = np.gradient(z, dx)
    inv_len = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    nx = -gx * inv_len
    ny = -gy * inv_len
    nz = inv_len
    slope_deg = np.degrees(np.arccos(np.clip(nz, 0.0, 1.0)))

    # Curvature: positive on convex crests, negative in concave hollows/gullies
    z_avg = (
        np.roll(z, 1, axis=0)
        + np.roll(z, -1, axis=0)
        + np.roll(z, 1, axis=1)
        + np.roll(z, -1, axis=1)
    ) * 0.25
    convexity = (z - z_avg) / (dx * 0.25)
    convexity_clamped = np.clip(convexity, -1.0, 1.0)
    concavity = np.maximum(0.0, -convexity_clamped)

    # Noise for natural snow/rock edge variation
    n_med = fbm_2d(X / 190.0, Y / 190.0, seed + 501, octaves=3)
    # Fine deterministic per-vertex jitter (±8% value on rock)
    rng = np.random.default_rng(seed + 999)
    rock_jitter = rng.uniform(-0.08, 0.08, size=z.shape)

    # Snow/rock rule: rock where slope > 45° and on sharp convex crests above 240 m
    crest_expose = np.clip(convexity_clamped - 0.18, 0.0, 1.0) * smoothstep(230.0, 420.0, z)
    gully_snow = concavity * 12.0

    eff_slope = slope_deg + n_med * 5.0 + crest_expose * 22.0 - gully_snow
    # Lower 200 m and outer skirt are always smooth snow (prevents dark grey border)
    low_snow_bias = (1.0 - smoothstep(140.0, 230.0, z)) * 35.0
    eff_slope -= low_snow_bias

    # Threshold around 45° targeting 75-80% snow cover
    snow_mask = 1.0 - smoothstep(42.0, 49.0, eff_slope)
    # Guarantee outer rim / skirt (z < 25 m) is 100% snow
    snow_mask = np.where(z < 25.0, 1.0, snow_mask)

    # Brief palette (linear RGB)
    snow_lit = hex_to_linear_rgb("#f3f5f9")
    snow_shd = hex_to_linear_rgb("#b8c2d6")
    rock_lit = hex_to_linear_rgb("#6e6862")
    rock_shd = hex_to_linear_rgb("#4a4642")

    # Directional sun from upper front-left (-X, -Y, +Z)
    sun = np.array([-0.40, -0.50, 0.77], dtype=np.float64)
    sun /= np.linalg.norm(sun)
    ndotl = np.clip(nx * sun[0] + ny * sun[1] + nz * sun[2], 0.0, 1.0)

    ao = np.clip(1.0 - 0.42 * concavity, 0.50, 1.0)
    shade = np.clip(0.30 + 0.70 * ndotl, 0.0, 1.0) * ao

    # Snow colour: lit #f3f5f9, shaded #b8c2d6 away from sun & in hollows
    snow_t = np.clip(shade - 0.14 * concavity, 0.0, 1.0)
    snow_col = snow_shd[None, None, :] + (snow_lit - snow_shd)[None, None, :] * snow_t[..., None]

    # Rock colour: lit #6e6862, shaded #4a4642, plus ±8% fine value jitter
    rock_t = np.clip(shade + n_med * 0.12, 0.0, 1.0)
    rock_col = rock_shd[None, None, :] + (rock_lit - rock_shd)[None, None, :] * rock_t[..., None]
    rock_col = np.clip(rock_col * (1.0 + rock_jitter[..., None]), 0.0, 1.0)

    rgb = rock_col * (1.0 - snow_mask[..., None]) + snow_col * snow_mask[..., None]
    rgba = np.ones((z.shape[0], z.shape[1], 4), dtype=np.float32)
    rgba[..., :3] = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    return rgba


# ---------------------------------------------------------------------------
# Blender mesh & material creation
# ---------------------------------------------------------------------------

def create_rock_material() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="rock")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.85

    col_node = nt.nodes.new("ShaderNodeVertexColor")
    col_node.layer_name = "Col"

    nt.links.new(col_node.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_heightfield_object(
    name: str,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    rgba: np.ndarray,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    ny, nx = Z.shape
    n_verts = ny * nx

    coords = np.empty((n_verts, 3), dtype=np.float32)
    coords[:, 0] = X.ravel()
    coords[:, 1] = Y.ravel()
    coords[:, 2] = Z.ravel()

    iy, ix = np.meshgrid(np.arange(ny - 1, dtype=np.int32), np.arange(nx - 1, dtype=np.int32), indexing="ij")
    v00 = (iy * nx + ix).ravel()
    v10 = v00 + 1
    v01 = v00 + nx
    v11 = v01 + 1

    n_cells = (ny - 1) * (nx - 1)
    n_tris = n_cells * 2
    tris = np.empty((n_tris, 3), dtype=np.int32)
    tris[0::2, 0] = v00
    tris[0::2, 1] = v10
    tris[0::2, 2] = v11
    tris[1::2, 0] = v00
    tris[1::2, 1] = v11
    tris[1::2, 2] = v01

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(n_verts)
    mesh.vertices.foreach_set("co", coords.ravel())

    mesh.loops.add(n_tris * 3)
    mesh.loops.foreach_set("vertex_index", tris.ravel())

    mesh.polygons.add(n_tris)
    mesh.polygons.foreach_set("loop_start", np.arange(0, n_tris * 3, 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(n_tris, 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(n_tris, dtype=bool))

    mesh.update()

    col_attr = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
    col_attr.data.foreach_set("color", rgba.reshape(-1, 4).ravel())
    mesh.color_attributes.active_color = col_attr
    mesh.color_attributes.render_color_index = 0

    mesh.materials.append(mat)

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def export_and_verify_glb(out_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    base_kwargs = dict(
        filepath=out_path,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
    )
    exported = False
    for extra in (
        {"export_vertex_color": "MATERIAL"},
        {"export_vertex_color": "ACTIVE"},
        {"export_colors": True},
        {},
    ):
        try:
            bpy.ops.export_scene.gltf(**base_kwargs, **extra)
            exported = True
            break
        except TypeError:
            continue

    if not exported:
        raise RuntimeError("Failed to export GLB with any supported vertex color option.")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=out_path)
    meshes = [obj.data for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError("Re-imported GLB contains no mesh objects.")
    for m in meshes:
        if len(m.color_attributes) == 0:
            raise RuntimeError(f"Re-imported mesh '{m.name}' has no color attribute (COLOR_0 missing).")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Build generic_alpine_mountain variants.")
    parser.add_argument("--tex", type=str, default="", help="Texture folder (unused)")
    parser.add_argument("--out", type=str, required=True, help="Output GLB path")
    args = parser.parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Regular heightfield grid: 260 x 260 -> 134,162 tris per variant (< 150,000 limit)
    grid_n = 260
    half_size = 1500.0
    xs = np.linspace(-half_size, half_size, grid_n, dtype=np.float64)
    ys = np.linspace(-half_size, half_size, grid_n, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    dx = (2.0 * half_size) / (grid_n - 1)

    mat = create_rock_material()

    builders = [
        ("generic_alpine_mountain_0", build_variant_a, 1001),
        ("generic_alpine_mountain_1", build_variant_b, 2002),
        ("generic_alpine_mountain_2", build_variant_c, 3003),
    ]

    for name, builder_fn, seed in builders:
        Z = builder_fn(X, Y, dx)
        rgba = compute_vertex_colours(Z, X, Y, dx, seed)
        obj = create_heightfield_object(name, X, Y, Z, rgba, mat)

        ext_x = float(np.max(X) - np.min(X))
        ext_y = float(np.max(Y) - np.min(Y))
        ext_z = float(np.max(Z) - np.min(Z))
        tri_count = len(obj.data.polygons)
        print(f"{name}: size=({ext_x:.1f}, {ext_y:.1f}, {ext_z:.1f}) m, tris={tri_count}")

    export_and_verify_glb(args.out)


if __name__ == "__main__":
    main()
