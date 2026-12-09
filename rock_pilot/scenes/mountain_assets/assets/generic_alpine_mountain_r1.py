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
    octaves: int = 5,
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
    octaves: int = 5,
    lacunarity: float = 2.1,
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

def apply_cliff_bands_and_couloirs(
    z: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    dx: float,
    seed: int,
    band_strength: float = 1.0,
    couloir_strength: float = 1.0,
) -> np.ndarray:
    """Add horizontal stepped limestone cliff bands (20-40 m), couloirs, and fine rock relief."""
    # Compute base slope
    gy, gx = np.gradient(z, dx)
    slope = np.hypot(gx, gy)
    slope_deg = np.degrees(np.arctan(slope))

    # Lower 200 m is smooth, rolling snow
    above_base = smoothstep(140.0, 260.0, z)

    # 1. Horizontal stepped limestone cliff bands (20 to 40 m tall)
    # Slight geological dip + warp so strata are natural, not ruler-flat
    strata_warp = (
        fbm_2d(X / 650.0, Y / 650.0, seed + 101, octaves=3) * 22.0
        + 0.015 * X
        - 0.010 * Y
    )
    z_strata = z + strata_warp
    # Combine 32 m primary strata and 20 m secondary strata
    band_phase_1 = (z_strata / 34.0) * 2.0 * np.pi
    band_phase_2 = (z_strata / 21.0) * 2.0 * np.pi
    # Asymmetric terrace wave: steeper risers, flatter ledges
    terrace = (
        np.sin(band_phase_1) + 0.35 * np.sin(2.0 * band_phase_1 - 0.6)
        + 0.45 * np.sin(band_phase_2 + 1.1)
    )
    band_mask = above_base * smoothstep(22.0, 42.0, slope_deg) * (1.0 - 0.45 * smoothstep(72.0, 85.0, slope_deg))
    z = z + terrace * 7.5 * band_strength * band_mask

    # 2. Couloirs (20-40 m wide gullies running down the fall line)
    # Evaluate ridged noise stretched along the local gradient direction
    r = np.hypot(X, Y) + 1e-6
    theta = np.arctan2(Y, X)
    # Mix radial couloirs and directional noise couloirs
    coul_ang = ridged_mf_2d(
        np.cos(theta) * 6.5 + X / 420.0,
        np.sin(theta) * 6.5 + Y / 420.0,
        seed + 202,
        octaves=4,
    )
    coul_fine = ridged_mf_2d(X / 110.0, Y / 110.0, seed + 209, octaves=4)
    gully = (1.0 - coul_ang) * 0.65 + (1.0 - coul_fine) * 0.35
    gully_carve = np.maximum(0.0, gully - 0.32) ** 1.4
    coul_mask = above_base * smoothstep(18.0, 45.0, slope_deg) * smoothstep(100.0, 320.0, r)
    z = z - gully_carve * 42.0 * couloir_strength * coul_mask

    # 3. Fine ridged multifractal relief (stronger on steep rock, minimal on snowfields)
    gy2, gx2 = np.gradient(z, dx)
    slope2_deg = np.degrees(np.arctan(np.hypot(gx2, gy2)))
    rock_mask = above_base * smoothstep(32.0, 52.0, slope2_deg)
    fine_rock = ridged_mf_2d(X / 95.0, Y / 95.0, seed + 303, octaves=5) - 0.45
    z = z + fine_rock * 18.0 * rock_mask

    # Gentle rolling snow undulations in the lower 200 m
    snow_roll = fbm_2d(X / 360.0, Y / 360.0, seed + 404, octaves=3)
    low_mask = (1.0 - above_base) * smoothstep(5.0, 60.0, z)
    z = z + snow_roll * 14.0 * low_mask

    return z


def apply_skirt(z: np.ndarray, X: np.ndarray, Y: np.ndarray, half_size: float = 1500.0, skirt_depth: float = 27.0) -> np.ndarray:
    """Bring the outer rim smoothly down to z=0 and continue 3% below (skirt)."""
    # Use a soft rounded-square distance so the whole 3000x3000 footprint is utilized
    nx = np.abs(X) / half_size
    ny = np.abs(Y) / half_size
    d_box = np.maximum(nx, ny)
    d_rad = np.hypot(nx, ny)
    d = 0.55 * d_box + 0.45 * np.minimum(d_rad, 1.0)

    # Smoothly taper height to 0 between d=0.78 and d=0.93
    fade = 1.0 - smoothstep(0.76, 0.93, d)
    z = np.maximum(0.0, z) * fade

    # Drop smoothly below z=0 from d=0.92 to d=1.00
    skirt = smoothstep(0.91, 1.0, d) * skirt_depth
    z = z - skirt
    return z


# ---------------------------------------------------------------------------
# Variant A: Pointed Pyramid
# ---------------------------------------------------------------------------

def build_variant_a(X: np.ndarray, Y: np.ndarray, dx: float) -> np.ndarray:
    seed = 1001
    # Slight organic warp of coordinates for natural ridges
    wx = fbm_2d(X / 750.0, Y / 750.0, seed + 1, octaves=3) * 95.0
    wy = fbm_2d(X / 750.0, Y / 750.0, seed + 2, octaves=3) * 95.0
    Xw = X + wx
    Yw = Y + wy

    r = np.hypot(Xw, Yw)
    theta = np.arctan2(Yw, Xw)  # [-pi, pi]

    # 3 main ridges at 0, 120, 240 degrees
    ridge_angles = np.radians([0.0, 120.0, 240.0])

    # Angular distance to nearest ridge
    d_angles = []
    for ang in ridge_angles:
        da = np.abs(np.arctan2(np.sin(theta - ang), np.cos(theta - ang)))
        d_angles.append(da)
    d_angles = np.stack(d_angles, axis=0)
    min_da = np.min(d_angles, axis=0)

    # Face slope asymmetry:
    # Face between 240° and 360° (centered at -60°, facing front -Y) is steep rock (~50 deg)
    # Other two faces (centered at 60° and 180°) are ~35 deg snow faces
    da_steep_face = np.abs(np.arctan2(np.sin(theta - np.radians(-60.0)), np.cos(theta - np.radians(-60.0))))
    steep_face_w = 1.0 - smoothstep(np.radians(22.0), np.radians(58.0), da_steep_face)

    # Sharp arête crest factor: 1 on ridge, drops sharply into faces
    ridge_sharp = np.exp(-min_da / np.radians(20.0))

    # Base pyramid profile:
    # Along ridge: gentle concave drop from 900 m at r=0 to 0 at r=1360 m
    # On steep face: drops faster (~50 deg upper slope -> tan 50 ≈ 1.19)
    # On snow faces: drops at ~35 deg (tan 35 ≈ 0.70)
    face_scale = 1120.0 - 340.0 * steep_face_w
    eff_scale = face_scale * (1.0 - ridge_sharp) + 1260.0 * ridge_sharp

    t = np.clip(r / eff_scale, 0.0, 1.4)
    # Concave alpine profile (steeper near summit, gentler snow apron below)
    z = 885.0 * np.maximum(0.0, 1.0 - t) ** (1.28 + 0.35 * steep_face_w * (1.0 - ridge_sharp))

    # Add 2-3 rocky teeth along each of the 3 ridges
    teeth_specs = [
        # (ridge_idx, radius, width_r, width_ang_deg, height)
        (0, 340.0, 110.0, 9.0, 75.0),
        (0, 680.0, 125.0, 10.0, 85.0),
        (0, 980.0, 110.0, 11.0, 55.0),
        (1, 370.0, 115.0, 9.0, 80.0),
        (1, 740.0, 130.0, 10.0, 72.0),
        (2, 320.0, 105.0, 8.5, 88.0),
        (2, 640.0, 120.0, 9.5, 92.0),
        (2, 950.0, 115.0, 10.5, 60.0),
    ]
    for r_idx, r0, wr, wang, h_tooth in teeth_specs:
        da = d_angles[r_idx]
        tooth = np.exp(-0.5 * ((r - r0) / wr) ** 2 - 0.5 * (da / np.radians(wang)) ** 2)
        z += tooth * h_tooth

    # Crisp ridge crease boost
    z += ridge_sharp * 55.0 * smoothstep(1300.0, 250.0, r)

    # Secondary rocky buttresses radiating between ridges
    buttress = ridged_mf_2d(
        np.cos(theta) * 3.8 + X / 600.0,
        np.sin(theta) * 3.8 + Y / 600.0,
        seed + 55,
        octaves=4,
    )
    z += (buttress - 0.35) * 75.0 * smoothstep(1350.0, 300.0, r) * smoothstep(80.0, 320.0, z)

    # Medium & fine structure
    z = apply_cliff_bands_and_couloirs(z, X, Y, dx, seed + 10, band_strength=0.95, couloir_strength=1.05)

    # Normalize summit to ~900 m
    z_max = np.max(z)
    if z_max > 1.0:
        z *= 900.0 / z_max

    z = apply_skirt(z, X, Y)
    return z


# ---------------------------------------------------------------------------
# Variant B: Long Saw-Tooth Ridge
# ---------------------------------------------------------------------------

def build_variant_b(X: np.ndarray, Y: np.ndarray, dx: float) -> np.ndarray:
    seed = 2002

    # Natural meandering spine along X
    y_spine = (
        110.0 * np.sin(X / 520.0 + 0.4)
        + 55.0 * np.cos(X / 240.0 - 0.7)
        + fbm_2d(X / 500.0, Y / 500.0, seed + 1, octaves=2) * 50.0
    )
    dy = Y - y_spine

    # Along-X envelope (3000 m long, tapering near ±1350 m)
    x_env = 1.0 - smoothstep(1050.0, 1400.0, np.abs(X))

    # Base crest height ~700 m with 6 jagged towers reaching 760-850 m
    crest_h = 680.0 * x_env
    towers = [
        # (x_pos, width_x, height_boost)
        (-960.0, 130.0, 115.0),
        (-570.0, 135.0, 165.0),
        (-190.0, 125.0, 150.0),
        (200.0, 130.0, 175.0),
        (590.0, 135.0, 140.0),
        (950.0, 125.0, 110.0),
    ]
    tower_field = np.zeros_like(X)
    for tx, wx, th in towers:
        # Sharp triangular/ridged tower profile along X
        dx_t = np.abs(X - tx) / wx
        tower_field += th * np.exp(-1.15 * (dx_t ** 1.45))

    # Carve sharp cols between towers
    col_wave = 0.5 + 0.5 * np.cos((X + 190.0) / 385.0 * 2.0 * np.pi)
    crest_h = (crest_h - 65.0 * (1.0 - col_wave) * x_env + tower_field) * x_env

    # North side (+Y, dy > 0): steep and rocky (~55 deg upper slope)
    # South side (-Y, dy < 0, facing camera): broader stepped snow slope (~34 deg)
    north_dist = np.maximum(0.0, dy)
    south_dist = np.maximum(0.0, -dy)

    north_fall = np.maximum(0.0, 1.0 - north_dist / 820.0) ** 1.65
    south_fall = np.maximum(0.0, 1.0 - south_dist / 1180.0) ** 1.25
    cross_fall = np.where(dy >= 0.0, north_fall, south_fall)

    z = crest_h * cross_fall

    # Secondary rocky spurs descending from each tower toward the south (-Y)
    spur_field = np.zeros_like(X)
    for idx, (tx, wx, th) in enumerate(towers):
        spur_x = tx + (south_dist * (0.18 if idx % 2 == 0 else -0.15))
        spur = np.exp(-0.5 * ((X - spur_x) / (wx * 0.65)) ** 2) * np.exp(-south_dist / 580.0)
        spur_field += spur * (0.45 * th) * (dy < 0.0)
    z += spur_field * x_env

    # Medium & fine structure (stronger cliff bands on south side)
    z = apply_cliff_bands_and_couloirs(z, X, Y, dx, seed + 10, band_strength=1.1, couloir_strength=1.15)

    # Normalize highest tower to ~850 m
    z_max = np.max(z)
    if z_max > 1.0:
        z *= 850.0 / z_max

    z = apply_skirt(z, X, Y)
    return z


# ---------------------------------------------------------------------------
# Variant C: Broad Flat-Topped Massif
# ---------------------------------------------------------------------------

def build_variant_c(X: np.ndarray, Y: np.ndarray, dx: float) -> np.ndarray:
    seed = 3003

    # Organic plateau footprint (slightly wider along X, ~750 m radius)
    theta = np.arctan2(Y, X)
    r_plat = (
        720.0
        + 95.0 * np.cos(2.0 * theta - 0.3)
        + 65.0 * np.sin(3.0 * theta + 0.8)
        + fbm_2d(X / 520.0, Y / 520.0, seed + 1, octaves=3) * 85.0
    )
    r = np.hypot(X, Y)

    # One side (+Y, back) is a long ramp down to the base;
    # the other three sides (-Y front, -X left, +X right) have 150 m+ vertical cliff bands
    da_ramp = np.abs(np.arctan2(np.sin(theta - np.radians(90.0)), np.cos(theta - np.radians(90.0))))
    ramp_w = 1.0 - smoothstep(np.radians(28.0), np.radians(68.0), da_ramp)

    # Plateau top at ~750 m with gentle ~10 deg snowy tilt (sloping slightly toward +Y and -X)
    tilt = -0.10 * Y + 0.05 * X
    plateau_z = 755.0 + np.clip(tilt, -65.0, 65.0)
    plateau_z += fbm_2d(X / 420.0, Y / 420.0, seed + 2, octaves=3) * 16.0

    # Cliff drop on the 3 steep sides:
    # From r_plat to r_plat + 140 m, drop ~260 m steeply (creating 150+ m vertical cliff bands),
    # then transition to a rolling snow talus apron down to r = 1380 m
    dr = r - r_plat
    cliff_drop = smoothstep(-25.0, 155.0, dr)
    apron_drop = smoothstep(100.0, 680.0, dr)

    z_steep_side = plateau_z * (1.0 - 0.36 * cliff_drop) * (1.0 - apron_drop) ** 1.15

    # Long ramp on the +Y side: smooth ~22-28 deg descent from plateau edge to base
    ramp_drop = smoothstep(-40.0, 740.0, dr)
    z_ramp_side = plateau_z * (1.0 - ramp_drop) ** 1.1

    z = z_steep_side * (1.0 - ramp_w) + z_ramp_side * ramp_w

    # Prominent stepped horizontal limestone cliff bands around the 3 steep sides
    strata_warp = fbm_2d(X / 500.0, Y / 500.0, seed + 5, octaves=3) * 14.0
    band_zone = smoothstep(320.0, 440.0, z) * (1.0 - smoothstep(690.0, 745.0, z)) * (1.0 - ramp_w)
    # 3-4 distinct cliff tiers (35 m each)
    tier_phase = ((z + strata_warp) / 42.0) * 2.0 * np.pi
    tiers = np.sin(tier_phase) + 0.4 * np.sin(2.0 * tier_phase - 0.5)
    z += tiers * 14.0 * band_zone

    # Medium & fine structure (keep plateau top smooth snow)
    on_plateau = 1.0 - smoothstep(-60.0, 40.0, dr)
    z_mod = apply_cliff_bands_and_couloirs(z, X, Y, dx, seed + 10, band_strength=1.15, couloir_strength=0.85)
    z = z * (0.85 * on_plateau) + z_mod * (1.0 - 0.85 * on_plateau)

    # Keep plateau near ~780-820 m max
    z_max = np.max(z)
    if z_max > 1.0:
        z *= 820.0 / z_max

    z = apply_skirt(z, X, Y)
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
    # Surface gradients & normals
    gy, gx = np.gradient(z, dx)
    inv_len = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    nx = -gx * inv_len
    ny = -gy * inv_len
    nz = inv_len
    slope_deg = np.degrees(np.arccos(np.clip(nz, 0.0, 1.0)))

    # Concavity (positive in hollows/gullies/ledges, negative on convex ridges)
    z_avg = (
        np.roll(z, 1, axis=0)
        + np.roll(z, -1, axis=0)
        + np.roll(z, 1, axis=1)
        + np.roll(z, -1, axis=1)
    ) * 0.25
    concavity = (z_avg - z) / (dx * 0.25)
    concavity_clamped = np.clip(concavity, -1.0, 1.0)

    # Noise for natural snow/rock transitions and rock colour variation
    n_med = fbm_2d(X / 180.0, Y / 180.0, seed + 501, octaves=4)
    n_fine = fbm_2d(X / 45.0, Y / 45.0, seed + 502, octaves=3)
    n_strata = np.sin((z + n_med * 18.0) / 30.0 * 2.0 * np.pi)

    # Snow mask: ~75-80% snow cover
    # Rock shows on slopes > 45 deg and on sharp convex ridge crests
    ridge_expose = np.clip(-concavity_clamped - 0.15, 0.0, 1.0) * smoothstep(220.0, 480.0, z)
    gully_snow = np.clip(concavity_clamped, 0.0, 1.0) * 14.0
    ledge_snow = np.clip(n_strata, 0.0, 1.0) * 6.0 * smoothstep(200.0, 350.0, z)

    # Effective slope threshold around 45 deg
    eff_slope = slope_deg + n_med * 7.5 + n_fine * 3.5 + ridge_expose * 22.0 - gully_snow - ledge_snow
    # Lower 200 m is mostly snow
    low_snow_bias = (1.0 - smoothstep(140.0, 240.0, z)) * 18.0
    eff_slope -= low_snow_bias

    snow_mask = 1.0 - smoothstep(42.0, 50.0, eff_slope)

    # Brief palette (converted to linear RGB for Blender Color Attribute)
    snow_lit = hex_to_linear_rgb("#f3f5f9")
    snow_shd = hex_to_linear_rgb("#b8c2d6")
    rock_lit = hex_to_linear_rgb("#6e6862")
    rock_shd = hex_to_linear_rgb("#4a4642")

    # Soft directional light from upper front-left + concavity shading
    sun = np.array([-0.38, -0.52, 0.76], dtype=np.float64)
    sun /= np.linalg.norm(sun)
    ndotl = np.clip(nx * sun[0] + ny * sun[1] + nz * sun[2], 0.0, 1.0)

    # Hollows/concavities are slightly darker and cooler
    ao = np.clip(1.0 - 0.45 * np.maximum(0.0, concavity_clamped), 0.45, 1.0)
    shade = np.clip(0.32 + 0.68 * ndotl, 0.0, 1.0) * ao

    # Snow colour: lit vs shaded (bluer in hollows and shaded slopes)
    snow_t = np.clip(shade + n_fine * 0.04 - 0.15 * np.maximum(0.0, concavity_clamped), 0.0, 1.0)
    snow_col = snow_shd[None, None, :] + (snow_lit - snow_shd)[None, None, :] * snow_t[..., None]

    # Rock colour: lit vs shaded + stratification & warm/cool variation
    rock_t = np.clip(shade + n_med * 0.14 + n_strata * 0.08, 0.0, 1.0)
    rock_col = rock_shd[None, None, :] + (rock_lit - rock_shd)[None, None, :] * rock_t[..., None]
    # Slight warm/cool mineral variation on rock
    warm_shift = np.array([0.015, 0.005, -0.015], dtype=np.float64)
    rock_col = np.clip(rock_col + n_fine[..., None] * warm_shift[None, None, :], 0.0, 1.0)

    # Blend rock and snow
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

    # Build triangle indices directly (2 tris per grid cell)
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

    # Vertex colour attribute named "Col"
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

    # Try Blender 5.x / 4.x glTF exporter vertex colour options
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

    # Re-import into a fresh scene and verify colour attribute exists on all meshes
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
