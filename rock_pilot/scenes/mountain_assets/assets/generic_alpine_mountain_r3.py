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

def apply_segmented_limestone_bands(
    z: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    dx: float,
    seed: int,
    band_spacing: float = 78.0,
    strength: float = 1.0,
    min_z: float = 240.0,
    min_slope: float = 30.0,
) -> np.ndarray:
    """Apply 6-10 bold, segmented limestone cliff bands (25-40 m steps) where slope > 30 deg.

    Each band has a steep riser (>70 deg) and a gentler snow ledge (8-15 deg),
    warped by 400 m wavelength / 30 m amplitude noise, and broken into 100-400 m
    long segments so they never read as continuous washboard rings.
    """
    gy, gx = np.gradient(z, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    above_base = smoothstep(min_z - 35.0, min_z + 40.0, z)
    slope_mask = smoothstep(min_slope - 3.0, min_slope + 6.0, slope_deg)

    # Warp band elevations with 400 m wavelength, 30 m amplitude noise
    warp = fbm_2d(X / 400.0, Y / 400.0, seed + 101, octaves=3) * 30.0
    z_w = z + warp

    # 6-10 bold bands over ~650 m relief -> spacing ~75-85 m with irregular variation
    u = z_w / band_spacing + 0.22 * np.sin(z_w / 140.0) + 0.14 * np.cos(z_w / 210.0)
    band_idx = np.floor(u)
    f = u - band_idx

    # Break each band into segments 100-400 m long using phase-shifted noise per band
    seg_noise = fbm_2d(
        X / 260.0 + band_idx * 1.73,
        Y / 260.0 - band_idx * 2.19,
        seed + 137,
        octaves=2,
    )
    seg_mask = smoothstep(-0.18, 0.22, seg_noise)

    # Bold cliff-and-ledge profile:
    # f in [0.0, 0.58]: gentle snow ledge (slope ~8-15 deg)
    # f in [0.58, 0.88]: steep rock riser (>70 deg, ~25-35 m tall)
    f_step = f * 0.18 + 0.82 * smoothstep(0.54, 0.86, f)
    delta = (f_step - f) * (band_spacing * 0.52)

    band_mask = above_base * slope_mask * seg_mask * strength
    return z + delta * band_mask


def apply_rock_crag_detail(
    z: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    dx: float,
    seed: int,
    amp: float = 16.0,
) -> np.ndarray:
    """Add ridged multifractal rock relief on steep slopes, leaving snowfields smooth."""
    gy, gx = np.gradient(z, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    steep_mask = smoothstep(32.0, 48.0, slope_deg) * smoothstep(180.0, 300.0, z)
    crag = (ridged_mf_2d(X / 110.0, Y / 110.0, seed + 303, octaves=4) - 0.35) * amp
    return z + crag * steep_mask


def apply_radial_falloff(
    z: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    seed: int,
    r_inner: float = 1200.0,
    r_outer: float = 1500.0,
) -> np.ndarray:
    """Add gentle rolling snow undulations in the lower 200 m and multiply by a
    smoothstep falloff from 1 at r_inner (1200 m) to 0 at r_outer (1500 m),
    so all outer edges sit at exactly z = 0 with zero slope.
    """
    roll = fbm_2d(X / 340.0, Y / 340.0, seed + 404, octaves=3) * 10.0
    low_snow_mask = (1.0 - smoothstep(140.0, 230.0, z)) * smoothstep(10.0, 55.0, z)
    z = np.maximum(0.0, z + roll * low_snow_mask)

    r = np.hypot(X, Y)
    falloff = 1.0 - smoothstep(r_inner, r_outer, r)
    return z * falloff


# ---------------------------------------------------------------------------
# Variant A: Pointed Pyramid
# ---------------------------------------------------------------------------

def build_variant_a(X: np.ndarray, Y: np.ndarray, dx: float) -> np.ndarray:
    seed = 1001

    # Summit 150 m off-centre for asymmetry
    cx, cy = -120.0, 90.0
    Xs = X - cx
    Ys = Y - cy

    # Organic coordinate warp so ridges are not ruler-straight
    wx = fbm_2d(X / 620.0, Y / 620.0, seed + 1, octaves=3) * 65.0
    wy = fbm_2d(X / 620.0, Y / 620.0, seed + 2, octaves=3) * 65.0
    Xw = Xs + wx
    Yw = Ys + wy

    r = np.hypot(Xw, Yw)
    theta = np.arctan2(Yw, Xw)

    # 3 main ridges at 0, 120, 240 degrees
    ridge_angles = np.radians([0.0, 120.0, 240.0])
    d_angles = []
    for ang in ridge_angles:
        da = np.abs(np.arctan2(np.sin(theta - ang), np.cos(theta - ang)))
        d_angles.append(da)
    d_angles = np.stack(d_angles, axis=0)
    min_da = np.min(d_angles, axis=0)

    # Face between 0° and 120° (centred at 60°): steep 50°+ rock wall
    da_steep = np.abs(np.arctan2(np.sin(theta - np.radians(60.0)), np.cos(theta - np.radians(60.0))))
    steep_face_w = 1.0 - smoothstep(np.radians(14.0), np.radians(52.0), da_steep)

    # Base cone/faces:
    # Steep face drops rapidly (50-55 deg -> run ~680 m for 880 m rise)
    # Other two faces are ~35 deg concave snow slopes (run ~1180 m)
    face_run = 1180.0 - 500.0 * steep_face_w
    t_face = np.clip(r / face_run, 0.0, 1.0)
    face_exp = 1.48 - 0.42 * steep_face_w  # concave on snow faces, straight/steep on rock face
    z_faces = 820.0 * (1.0 - t_face) ** face_exp

    # Drop each face between ridges by 60-100 m as a concave hollow
    hollow_mask = smoothstep(np.radians(10.0), np.radians(42.0), min_da) * smoothstep(80.0, 320.0, r) * smoothstep(1250.0, 480.0, r)
    z_faces = np.maximum(0.0, z_faces - 85.0 * hollow_mask)

    # Build 3 sharp ridge crests (exponent ~2) standing ~80 m above the faces
    ridge_angular_fall = np.maximum(0.0, 1.0 - min_da / np.radians(32.0)) ** 2.0
    ridge_radial = 900.0 * np.maximum(0.0, 1.0 - r / 1280.0) ** 1.18
    crest_noise = ridged_mf_2d(X / 240.0, Y / 240.0, seed + 15, octaves=3)
    z_ridges = ridge_radial * ridge_angular_fall + 42.0 * ridge_angular_fall * crest_noise * smoothstep(1200.0, 200.0, r)

    # Combine as max(faces, ridges) with a slight smooth blend
    z = np.maximum(z_faces, z_ridges)

    # Add 2-3 rocky teeth of 40-80 m per ridge at 300, 550, and 850 m from the summit
    teeth_specs = [
        # (ridge_idx, radius, width_r, width_ang_deg, height)
        (0, 300.0, 75.0, 8.5, 68.0),
        (0, 550.0, 90.0, 9.5, 78.0),
        (0, 850.0, 95.0, 10.0, 52.0),
        (1, 300.0, 80.0, 8.5, 72.0),
        (1, 550.0, 95.0, 9.5, 64.0),
        (2, 300.0, 75.0, 8.5, 66.0),
        (2, 550.0, 90.0, 9.5, 80.0),
        (2, 850.0, 90.0, 10.0, 48.0),
    ]
    for r_idx, r0, wr, wang, h_tooth in teeth_specs:
        da = d_angles[r_idx]
        tooth = np.exp(-0.5 * ((r - r0) / wr) ** 2 - 0.5 * (da / np.radians(wang)) ** 2)
        z += tooth * h_tooth

    # Cut 4-6 V-section couloirs per face (20-40 m wide, 20-30 m deep)
    # running straight downhill from 50-100 m below crest to the 250 m level
    couloir_angles_deg = [
        22.0, 42.0, 62.0, 82.0, 100.0,          # face 0-120°
        142.0, 164.0, 186.0, 208.0, 224.0,      # face 120-240°
        -98.0, -76.0, -54.0, -34.0, -16.0,      # face 240-360°
    ]
    couloir_carve = np.zeros_like(X)
    for i, c_deg in enumerate(couloir_angles_deg):
        c_ang = np.radians(c_deg)
        da_c = np.abs(np.arctan2(np.sin(theta - c_ang), np.cos(theta - c_ang)))
        # Half-width 15-20 m (total 30-40 m wide)
        half_w_ang = (15.0 + (i % 3) * 2.5) / np.maximum(r, 120.0)
        depth = 22.0 + (i % 3) * 4.0
        # V cross-section
        v_prof = np.maximum(0.0, 1.0 - da_c / half_w_ang)
        couloir_carve = np.maximum(couloir_carve, v_prof * depth)

    couloir_mask = smoothstep(100.0, 220.0, r) * smoothstep(230.0, 310.0, z) * (1.0 - smoothstep(790.0, 860.0, z))
    z = np.maximum(0.0, z - couloir_carve * couloir_mask)

    # Bold segmented limestone cliff bands (6-10 bands)
    z = apply_segmented_limestone_bands(z, X, Y, dx, seed + 20, band_spacing=80.0, strength=1.0, min_z=240.0, min_slope=30.0)

    # Craggy rock relief on steep slopes
    z = apply_rock_crag_detail(z, X, Y, dx, seed + 30, amp=18.0)

    # Normalize summit to ~900 m
    z_max = np.max(z)
    if z_max > 1.0:
        z *= 900.0 / z_max

    z = apply_radial_falloff(z, X, Y, seed, r_inner=1200.0, r_outer=1500.0)
    return z


# ---------------------------------------------------------------------------
# Variant B: Long Saw-Tooth Ridge
# ---------------------------------------------------------------------------

def build_variant_b(X: np.ndarray, Y: np.ndarray, dx: float) -> np.ndarray:
    seed = 2002

    # Natural meandering spine along X
    y_spine = (
        85.0 * np.sin(X / 540.0 + 0.4)
        + 40.0 * np.cos(X / 270.0 - 0.5)
        + fbm_2d(X / 550.0, Y / 550.0, seed + 1, octaves=2) * 35.0
    )
    dy = Y - y_spine

    # Continuous crest along X: saddles no lower than 600 m
    crest_base = 615.0 + 20.0 * np.sin(X / 450.0) + fbm_2d(X / 320.0, np.zeros_like(X), seed + 3, octaves=3) * 22.0

    # 6 jagged towers of specified heights (720, 850, 760, 800, 735, 780 m)
    # and widths (80-250 m) at irregular X spacing
    towers = [
        # (x_pos, width_x, target_height)
        (-980.0, 110.0, 720.0),
        (-560.0, 210.0, 850.0),
        (-190.0, 90.0, 760.0),
        (180.0, 240.0, 800.0),
        (610.0, 120.0, 735.0),
        (950.0, 150.0, 780.0),
    ]
    crest_h = crest_base.copy()
    for tx, wx, th in towers:
        dx_t = np.abs(X - tx) / wx
        tooth_h = crest_base + np.maximum(0.0, th - crest_base) * np.exp(-1.25 * (dx_t ** 1.45))
        crest_h = np.maximum(crest_h, tooth_h)

    # Asymmetric flanks:
    # North (+Y, dy > 0): steep 55-65° rock (~480 m run)
    # South (-Y, dy < 0, facing camera): 30-35° stepped snow slope (~1020 m run)
    width_var = 1.0 + 0.14 * np.sin(X / 440.0 + 0.7)
    north_run = 480.0 * width_var
    south_run = 1020.0 * width_var

    north_dist = np.maximum(0.0, dy)
    south_dist = np.maximum(0.0, -dy)

    north_fall = np.maximum(0.0, 1.0 - north_dist / north_run) ** 1.35
    south_fall = np.maximum(0.0, 1.0 - south_dist / south_run) ** 1.25
    cross_fall = np.where(dy >= 0.0, north_fall, south_fall)

    z = crest_h * cross_fall

    # Secondary rocky spurs descending from towers toward south (-Y)
    for idx, (tx, wx, th) in enumerate(towers):
        spur_x = tx + south_dist * (0.15 if idx % 2 == 0 else -0.13)
        spur = np.exp(-0.5 * ((X - spur_x) / (wx * 0.45)) ** 2) * np.exp(-south_dist / 420.0)
        z += spur * (0.22 * (th - 500.0)) * (dy < 0.0)

    # Cut gullies on the steep north face (+Y) and a few couloirs on the south face
    gully_x = X + 0.10 * dy * np.sin(X / 300.0)
    gully_n = ridged_mf_2d(gully_x / 115.0, Y / 420.0, seed + 12, octaves=3)
    gully_carve = np.maximum(0.0, 0.50 - gully_n) * 70.0
    north_gully_mask = smoothstep(15.0, 120.0, dy) * smoothstep(180.0, 320.0, z)
    south_gully_mask = smoothstep(40.0, 200.0, -dy) * smoothstep(240.0, 360.0, z) * 0.45
    z = np.maximum(0.0, z - gully_carve * (north_gully_mask + south_gully_mask))

    # 3-4 bold cliff bands of ~30 m on the south side and north flank
    z = apply_segmented_limestone_bands(z, X, Y, dx, seed + 20, band_spacing=90.0, strength=1.05, min_z=240.0, min_slope=28.0)

    # Craggy rock relief on steep slopes
    z = apply_rock_crag_detail(z, X, Y, dx, seed + 30, amp=16.0)

    # Normalize highest tower to ~850 m
    z_max = np.max(z)
    if z_max > 1.0:
        z *= 850.0 / z_max

    # Smooth falloff in X over the last 300 m (1180..1480 m) and in Y (so no vertical front wall or side steps)
    x_falloff = 1.0 - smoothstep(1180.0, 1480.0, np.abs(X))
    y_falloff = 1.0 - smoothstep(900.0, 1350.0, np.abs(Y))

    roll = fbm_2d(X / 340.0, Y / 340.0, seed + 404, octaves=3) * 9.0
    low_snow_mask = (1.0 - smoothstep(140.0, 230.0, z)) * smoothstep(10.0, 55.0, z)
    z = np.maximum(0.0, z + roll * low_snow_mask) * x_falloff * y_falloff
    return z


# ---------------------------------------------------------------------------
# Variant C: Broad Flat-Topped Massif
# ---------------------------------------------------------------------------

def build_variant_c(X: np.ndarray, Y: np.ndarray, dx: float) -> np.ndarray:
    seed = 3003

    theta = np.arctan2(Y, X)
    r = np.hypot(X, Y)

    # Organic plateau footprint (~650 m radius, slightly elongated along X)
    r_plat = (
        650.0
        + 95.0 * np.cos(2.0 * theta - 0.2)
        + 50.0 * np.sin(3.0 * theta + 0.65)
        + fbm_2d(X / 460.0, Y / 460.0, seed + 1, octaves=3) * 70.0
    )

    # 4th side (+Y, back) is a long ramp down to the base;
    # the other 3 sides (-Y front, -X left, +X right) have 150 m+ vertical cliffs
    da_ramp = np.abs(np.arctan2(np.sin(theta - np.radians(90.0)), np.cos(theta - np.radians(90.0))))
    ramp_w = 1.0 - smoothstep(np.radians(24.0), np.radians(60.0), da_ramp)

    # Plateau top at 750 m with a gentle ~10° snowy tilt toward +Y (ramp side)
    tilt = -0.15 * Y + 0.03 * X
    plateau_z = 750.0 + np.clip(tilt, -90.0, 90.0)
    plateau_z += fbm_2d(X / 440.0, Y / 440.0, seed + 2, octaves=3) * 12.0

    dr = r - r_plat

    # 150 m+ steep cliff drop on 3 sides, then concave snow apron down to base
    cliff_drop = smoothstep(-15.0, 95.0, dr)
    apron_drop = smoothstep(75.0, 620.0, dr)
    z_steep = plateau_z * (1.0 - 0.36 * cliff_drop) * (1.0 - apron_drop) ** 1.25

    # Long smooth ramp on +Y side
    ramp_drop = smoothstep(-30.0, 740.0, dr)
    z_ramp = plateau_z * (1.0 - ramp_drop) ** 1.15

    z = z_steep * (1.0 - ramp_w) + z_ramp * ramp_w

    # Bold segmented limestone cliff bands on the cliff walls (keep plateau top smooth snow)
    on_plateau = 1.0 - smoothstep(-45.0, 30.0, dr)
    z_banded = apply_segmented_limestone_bands(z, X, Y, dx, seed + 20, band_spacing=75.0, strength=1.15, min_z=240.0, min_slope=30.0)
    z = z * (0.95 * on_plateau) + z_banded * (1.0 - 0.95 * on_plateau)

    # Craggy rock relief on the steep cliff bands
    z = apply_rock_crag_detail(z, X, Y, dx, seed + 30, amp=14.0)

    # Normalize plateau peak to ~810 m (centre ~750 m)
    z_max = np.max(z)
    if z_max > 1.0:
        z *= 810.0 / z_max

    z = apply_radial_falloff(z, X, Y, seed, r_inner=1200.0, r_outer=1500.0)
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

    # Curvature: positive on convex crests, negative in concave hollows/couloir floors
    z_avg = (
        np.roll(z, 1, axis=0)
        + np.roll(z, -1, axis=0)
        + np.roll(z, 1, axis=1)
        + np.roll(z, -1, axis=1)
    ) * 0.25
    convexity = (z - z_avg) / (dx * 0.22)
    convexity_clamped = np.clip(convexity, -1.0, 1.0)
    concavity = np.maximum(0.0, -convexity_clamped)

    n_med = fbm_2d(X / 180.0, Y / 180.0, seed + 501, octaves=3)
    rng = np.random.default_rng(seed + 999)
    rock_jitter = rng.uniform(-0.08, 0.08, size=z.shape)

    # Rock where slope > 45° or on positive-curvature crests above 220 m;
    # snow in concave couloir floors and on gentle ledges
    crest_expose = np.clip(convexity_clamped - 0.12, 0.0, 1.0) * smoothstep(210.0, 380.0, z)
    gully_snow = concavity * 18.0

    eff_slope = slope_deg + n_med * 5.0 + crest_expose * 28.0 - gully_snow
    # Lower 200 m is smooth snow
    low_snow_bias = (1.0 - smoothstep(140.0, 225.0, z)) * 38.0
    eff_slope -= low_snow_bias

    snow_mask = 1.0 - smoothstep(41.0, 47.0, eff_slope)
    snow_mask = np.where(z < 20.0, 1.0, snow_mask)

    # Brief palette (linear RGB)
    snow_lit = hex_to_linear_rgb("#f3f5f9")
    snow_shd = hex_to_linear_rgb("#b8c2d6")
    rock_lit = hex_to_linear_rgb("#6e6862")
    rock_shd = hex_to_linear_rgb("#4a4642")

    # Directional sun from upper front-left (-X, -Y, +Z)
    sun = np.array([-0.42, -0.48, 0.77], dtype=np.float64)
    sun /= np.linalg.norm(sun)
    ndotl = np.clip(nx * sun[0] + ny * sun[1] + nz * sun[2], 0.0, 1.0)

    ao = np.clip(1.0 - 0.48 * concavity, 0.45, 1.0)
    shade = np.clip(0.22 + 0.78 * ndotl, 0.0, 1.0) * ao

    # Darken shaded snow toward #b8c2d6
    snow_t = np.clip(shade - 0.18 * concavity, 0.0, 1.0)
    snow_col = snow_shd[None, None, :] + (snow_lit - snow_shd)[None, None, :] * snow_t[..., None]

    # Rock colour with ±8% fine value jitter
    rock_t = np.clip(shade + n_med * 0.14, 0.0, 1.0)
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

    # Regular heightfield grid: 272 x 272 -> 146,882 tris per variant (< 150,000 limit)
    grid_n = 272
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
