import sys
import os
import argparse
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
    octaves: int = 3,
    lacunarity: float = 2.0,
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
    octaves: int = 3,
    lacunarity: float = 2.0,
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
# Shared alpine structure & cleanup helpers
# ---------------------------------------------------------------------------

def clamp_spikes_and_smooth_crest(z: np.ndarray, crest_z: float = 750.0) -> np.ndarray:
    """Clamp any vertex rising >15 m above the mean of its 8 neighbours,
    then run 2 passes of Laplacian smoothing (factor 0.3) above crest_z.
    """
    out = z.copy()
    # 8-neighbour mean (interior)
    nb_mean = (
        out[:-2, :-2] + out[:-2, 1:-1] + out[:-2, 2:]
        + out[1:-1, :-2] + out[1:-1, 2:]
        + out[2:, :-2] + out[2:, 1:-1] + out[2:, 2:]
    ) / 8.0
    out[1:-1, 1:-1] = np.minimum(out[1:-1, 1:-1], nb_mean + 15.0)

    # 2 passes of Laplacian smoothing (factor 0.3) on the crest zone above 750 m
    for _ in range(2):
        nb4 = (
            out[:-2, 1:-1] + out[2:, 1:-1] + out[1:-1, :-2] + out[1:-1, 2:]
        ) * 0.25
        mask = smoothstep(crest_z - 25.0, crest_z + 15.0, out[1:-1, 1:-1])
        out[1:-1, 1:-1] = out[1:-1, 1:-1] + 0.3 * mask * (nb4 - out[1:-1, 1:-1])

    return out


def apply_segmented_limestone_bands(
    z: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    dx: float,
    seed: int,
    band_spacing: float = 82.0,
    strength: float = 1.0,
    min_z: float = 240.0,
    min_slope: float = 30.0,
) -> np.ndarray:
    """Apply 6-10 bold, segmented limestone cliff bands (25-40 m tall) where slope > 30 deg.

    Uses a smooth-floor step offset so risers are steep (>=70 deg) and ledges are
    gentle (8-15 deg), masked with 1D contour noise so bands break into 100-400 m segments.
    All noise wavelengths are >= 120 m.
    """
    gy, gx = np.gradient(z, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    above_base = smoothstep(min_z - 30.0, min_z + 35.0, z)
    slope_mask = smoothstep(min_slope - 3.0, min_slope + 6.0, slope_deg)

    # Warp band elevation gently (400 m wavelength, 24 m amplitude)
    warp = fbm_2d(X / 400.0, Y / 400.0, seed + 101, octaves=2) * 24.0
    z_w = z + warp

    u = z_w / band_spacing
    band_idx = np.floor(u)
    f = u - band_idx

    # 1D-like contour segmentation along angle/arc length (100-400 m segments)
    theta = np.arctan2(Y, X)
    r = np.maximum(np.hypot(X, Y), 200.0)
    arc = theta * r
    seg_noise = fbm_2d(
        arc / 260.0 + band_idx * 3.17,
        band_idx * 1.91 + np.zeros_like(arc),
        seed + 137,
        octaves=2,
    )
    seg_mask = smoothstep(-0.15, 0.25, seg_noise)

    # Smooth-floor offset: flat ledge on f in [0, 0.62], steep riser on [0.62, 0.90]
    f_step = f * 0.16 + 0.84 * smoothstep(0.58, 0.88, f)
    offset = (f - f_step) * (band_spacing * 0.45)

    mask = above_base * slope_mask * seg_mask * strength
    return np.maximum(0.0, z - offset * mask)


def apply_coarse_rock_relief(
    z: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    dx: float,
    seed: int,
    amp: float = 12.0,
) -> np.ndarray:
    """Add coarse ridged rock relief (wavelength >= 60 m) on steep slopes only."""
    gy, gx = np.gradient(z, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    steep_mask = smoothstep(34.0, 48.0, slope_deg) * smoothstep(200.0, 320.0, z)
    # Base wavelength 180 m, 2 octaves -> min wavelength 90 m (> 30 m)
    crag = (ridged_mf_2d(X / 180.0, Y / 180.0, seed + 303, octaves=2) - 0.35) * amp
    return np.maximum(0.0, z + crag * steep_mask)


def apply_radial_falloff(
    z: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Gentle rolling snow in lower 200 m, then multiply by smoothstep(1500, 1200, r)
    so every vertex with r >= 1500 m has z = 0 exactly.
    """
    roll = fbm_2d(X / 360.0, Y / 360.0, seed + 404, octaves=2) * 8.0
    low_snow = (1.0 - smoothstep(130.0, 220.0, z)) * smoothstep(12.0, 55.0, z)
    z = np.maximum(0.0, z + roll * low_snow)

    r = np.hypot(X, Y)
    falloff = smoothstep(1500.0, 1200.0, r)
    z = z * falloff
    z = np.where(r >= 1500.0, 0.0, z)
    return z


# ---------------------------------------------------------------------------
# Variant A: Pointed Pyramid
# ---------------------------------------------------------------------------

def build_variant_a(X: np.ndarray, Y: np.ndarray, dx: float) -> np.ndarray:
    seed = 1001

    # Summit 150 m off-centre at (150, 0)
    cx, cy = 150.0, 0.0
    Xs = X - cx
    Ys = Y - cy

    # Gentle large-scale warp (wavelength >= 300 m) for natural ridge curvature
    wx = fbm_2d(X / 640.0, Y / 640.0, seed + 1, octaves=2) * 45.0
    wy = fbm_2d(X / 640.0, Y / 640.0, seed + 2, octaves=2) * 45.0
    Xw = Xs + wx
    Yw = Ys + wy

    d = np.hypot(Xw, Yw)
    theta = np.arctan2(Yw, Xw)

    # Base concave profile: 900 * (1 - d/1500)^1.6
    base = 900.0 * np.maximum(0.0, 1.0 - d / 1500.0) ** 1.6

    # 3 main ridges at 0, 120, 240 degrees:
    # ridge_i = 900 * (1 - d/1500)^1.3 * exp(-(perp_dist / 120)^2)
    ridge_angles_deg = [0.0, 120.0, 240.0]
    h = base.copy()
    ridge_perps = []
    ridge_alongs = []

    for ang_deg in ridge_angles_deg:
        ang = np.radians(ang_deg)
        ca, sa = np.cos(ang), np.sin(ang)
        along = Xw * ca + Yw * sa
        perp = np.abs(-Xw * sa + Yw * ca)
        # Distance to the positive half-ray so the ridge starts cleanly at the summit
        d_ray = np.hypot(np.maximum(0.0, -along), perp)
        ridge_i = 900.0 * (np.maximum(0.0, 1.0 - d / 1500.0) ** 1.3) * np.exp(-((d_ray / 120.0) ** 2))
        h = np.maximum(h, ridge_i)
        ridge_perps.append(d_ray)
        ridge_alongs.append(along)

    # Dig each face 80 m down as a hollow between the ridges
    min_d_ray = np.minimum(np.minimum(ridge_perps[0], ridge_perps[1]), ridge_perps[2])
    hollow_mask = smoothstep(90.0, 260.0, min_d_ray) * smoothstep(120.0, 340.0, d) * smoothstep(1300.0, 500.0, d)
    h = np.maximum(0.0, h - 80.0 * hollow_mask)

    # Front-facing face (facing -Y, between 240° and 360°/0°, centred at -60°):
    # steepen to reach 50°+ rock face
    da_front = np.abs(np.arctan2(np.sin(theta - np.radians(-60.0)), np.cos(theta - np.radians(-60.0))))
    front_face_w = (1.0 - smoothstep(np.radians(15.0), np.radians(48.0), da_front)) * smoothstep(110.0, 260.0, min_d_ray)
    # Steepen by pulling the lower-mid slope inward/downward
    steep_cut = 140.0 * front_face_w * smoothstep(140.0, 420.0, d) * smoothstep(1150.0, 520.0, d)
    h = np.maximum(0.0, h - steep_cut)

    # Add 2-3 teeth of +40-80 m (Gaussians of 60 m radius) on each ridge at 300, 550, 850 m
    teeth_specs = [
        (0, 300.0, 62.0), (0, 550.0, 74.0), (0, 850.0, 48.0),
        (1, 300.0, 68.0), (1, 550.0, 58.0),
        (2, 300.0, 64.0), (2, 550.0, 78.0), (2, 850.0, 46.0),
    ]
    for r_idx, r_pos, h_tooth in teeth_specs:
        ang = np.radians(ridge_angles_deg[r_idx])
        tx = cx + r_pos * np.cos(ang)
        ty = cy + r_pos * np.sin(ang)
        dist2 = (X - tx) ** 2 + (Y - ty) ** 2
        h += h_tooth * np.exp(-0.5 * dist2 / (60.0 ** 2))

    # Apply 6-10 bold, segmented limestone cliff bands where slope > 30 deg
    h = apply_segmented_limestone_bands(h, X, Y, dx, seed + 20, band_spacing=84.0, strength=1.0, min_z=240.0, min_slope=30.0)

    # Cut 4-6 V-couloirs per face (30 m wide, 25 m deep) from 80 m below crest to 250 m level
    couloir_angles_deg = [
        20.0, 40.0, 60.0, 80.0, 100.0,
        142.0, 164.0, 186.0, 208.0, 224.0,
        -100.0, -80.0, -60.0, -40.0, -20.0,
    ]
    couloir_carve = np.zeros_like(X)
    for c_deg in couloir_angles_deg:
        c_ang = np.radians(c_deg)
        ca, sa = np.cos(c_ang), np.sin(c_ang)
        along = Xw * ca + Yw * sa
        perp = np.abs(-Xw * sa + Yw * ca)
        # 30 m wide -> half-width 15 m, V cross-section, 25 m deep
        v_prof = np.maximum(0.0, 1.0 - perp / 18.0) * (along > 90.0)
        couloir_carve = np.maximum(couloir_carve, v_prof * 25.0)

    couloir_mask = smoothstep(230.0, 300.0, h) * (1.0 - smoothstep(790.0, 840.0, h))
    h = np.maximum(0.0, h - couloir_carve * couloir_mask)

    # Coarse rock relief (wavelength >= 90 m)
    h = apply_coarse_rock_relief(h, X, Y, dx, seed + 30, amp=12.0)

    # Normalize summit to 900 m
    z_max = np.max(h)
    if z_max > 1.0:
        h *= 900.0 / z_max

    h = clamp_spikes_and_smooth_crest(h, crest_z=750.0)
    h = apply_radial_falloff(h, X, Y, seed)
    return h


# ---------------------------------------------------------------------------
# Variant B: Long Saw-Tooth Ridge
# ---------------------------------------------------------------------------

def build_variant_b(X: np.ndarray, Y: np.ndarray, dx: float) -> np.ndarray:
    seed = 2002

    # Gentle natural meander of the ridge spine along X (wavelength >= 300 m)
    y_spine = 55.0 * np.sin(X / 520.0 + 0.3) + 25.0 * np.cos(X / 280.0 - 0.4)
    dy = Y - y_spine

    # Crest(x): 600 m in saddles + 6 sharp towers (ridged exponent 2) at irregular X
    crest = np.full_like(X, 600.0)
    towers = [
        # (x_pos, half_width_x, target_height)
        (-1020.0, 105.0, 720.0),
        (-590.0, 210.0, 850.0),
        (-180.0, 95.0, 760.0),
        (210.0, 240.0, 800.0),
        (640.0, 115.0, 735.0),
        (980.0, 165.0, 780.0),
    ]
    for tx, wx, th in towers:
        t_prof = np.maximum(0.0, 1.0 - np.abs(X - tx) / wx) ** 2.0
        crest = np.maximum(crest, 600.0 + (th - 600.0) * t_prof)

    # Asymmetric profile(y):
    # North flank (dy > 0): drops at ~60° (tan 60° = 1.73 -> 500 m drop in ~290 m) to 300 m, then to 0 at |y|=750 m
    # South flank (dy < 0): drops at ~33° (tan 33° = 0.65 -> 750 m drop in ~1150 m), smoothly reaching 0 at |y|=750 m
    north_dist = np.maximum(0.0, dy)
    south_dist = np.maximum(0.0, -dy)

    north_prof = np.maximum(0.0, 1.0 - north_dist / 520.0) ** 1.65
    south_prof = np.maximum(0.0, 1.0 - south_dist / 750.0) ** 1.15
    profile_y = np.where(dy >= 0.0, north_prof, south_prof)

    z = crest * profile_y

    # Y falloff to 0 at |y| = 750 m and X falloff over last 300 m (1200..1500 m)
    y_fall = smoothstep(750.0, 580.0, np.abs(Y))
    x_fall = smoothstep(1500.0, 1200.0, np.abs(X))
    z = z * y_fall * x_fall

    # 3-4 bold 30 m cliff bands on the south flank (and steep north)
    z = apply_segmented_limestone_bands(z, X, Y, dx, seed + 20, band_spacing=92.0, strength=1.05, min_z=220.0, min_slope=28.0)

    # Coarse rock relief (wavelength >= 90 m)
    z = apply_coarse_rock_relief(z, X, Y, dx, seed + 30, amp=11.0)

    # Normalize highest tower to 850 m
    z_max = np.max(z)
    if z_max > 1.0:
        z *= 850.0 / z_max

    z = clamp_spikes_and_smooth_crest(z, crest_z=750.0)

    # Re-enforce exact 0 at |y| >= 750 or |x| >= 1500
    z = z * smoothstep(750.0, 620.0, np.abs(Y)) * smoothstep(1500.0, 1200.0, np.abs(X))
    z = np.where((np.abs(Y) >= 750.0) | (np.abs(X) >= 1500.0), 0.0, z)
    return z


# ---------------------------------------------------------------------------
# Variant C: Broad Flat-Topped Massif
# ---------------------------------------------------------------------------

def build_variant_c(X: np.ndarray, Y: np.ndarray, dx: float) -> np.ndarray:
    seed = 3003

    theta = np.arctan2(Y, X)
    r = np.hypot(X, Y)

    # Organic plateau footprint (~650 m radius)
    r_plat = (
        650.0
        + 90.0 * np.cos(2.0 * theta - 0.2)
        + 45.0 * np.sin(3.0 * theta + 0.6)
        + fbm_2d(X / 480.0, Y / 480.0, seed + 1, octaves=2) * 55.0
    )

    # +Y side is a long ramp down to base; other 3 sides have 150 m+ vertical cliffs
    da_ramp = np.abs(np.arctan2(np.sin(theta - np.radians(90.0)), np.cos(theta - np.radians(90.0))))
    ramp_w = 1.0 - smoothstep(np.radians(24.0), np.radians(60.0), da_ramp)

    # Plateau at 750 m with gentle ~10° snowy tilt toward +Y (ramp side)
    tilt = -0.16 * Y + 0.02 * X
    plateau_z = 750.0 + np.clip(tilt, -85.0, 85.0)
    plateau_z += fbm_2d(X / 460.0, Y / 460.0, seed + 2, octaves=2) * 10.0

    dr = r - r_plat

    # 150 m+ steep cliff drop on 3 sides, then snow apron to base
    cliff_drop = smoothstep(-10.0, 85.0, dr)
    apron_drop = smoothstep(70.0, 620.0, dr)
    z_steep = plateau_z * (1.0 - 0.34 * cliff_drop) * (1.0 - apron_drop) ** 1.25

    # Long smooth ramp on +Y side
    ramp_drop = smoothstep(-30.0, 740.0, dr)
    z_ramp = plateau_z * (1.0 - ramp_drop) ** 1.15

    z = z_steep * (1.0 - ramp_w) + z_ramp * ramp_w

    # Bold segmented limestone cliff bands on the cliff walls (keep plateau top smooth)
    on_plateau = 1.0 - smoothstep(-45.0, 25.0, dr)
    z_banded = apply_segmented_limestone_bands(z, X, Y, dx, seed + 20, band_spacing=78.0, strength=1.1, min_z=240.0, min_slope=30.0)
    z = z * (0.95 * on_plateau) + z_banded * (1.0 - 0.95 * on_plateau)

    z = apply_coarse_rock_relief(z, X, Y, dx, seed + 30, amp=10.0)

    z_max = np.max(z)
    if z_max > 1.0:
        z *= 810.0 / z_max

    z = clamp_spikes_and_smooth_crest(z, crest_z=750.0)
    z = apply_radial_falloff(z, X, Y, seed)
    return z


# ---------------------------------------------------------------------------
# Vertex colour baking (Col) — fine detail lives here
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
    convexity = np.clip((z - z_avg) / (dx * 0.22), -1.0, 1.0)
    concavity = np.maximum(0.0, -convexity)

    # Multi-scale colour noise (fine detail in vertex colour only)
    n_med = fbm_2d(X / 160.0, Y / 160.0, seed + 501, octaves=3)
    n_fine = fbm_2d(X / 35.0, Y / 35.0, seed + 509, octaves=2)
    rng = np.random.default_rng(seed + 999)
    rock_jitter = rng.uniform(-0.08, 0.08, size=z.shape)

    # Rock where slope > 45° or on positive-curvature crests above 220 m;
    # snow on gentle ledges (8-15°), concave couloir floors, and lower 200 m
    crest_expose = np.clip(convexity - 0.14, 0.0, 1.0) * smoothstep(220.0, 380.0, z)
    gully_snow = concavity * 20.0

    eff_slope = slope_deg + n_med * 5.0 + n_fine * 3.0 + crest_expose * 26.0 - gully_snow
    low_snow_bias = (1.0 - smoothstep(140.0, 220.0, z)) * 40.0
    eff_slope -= low_snow_bias

    snow_mask = 1.0 - smoothstep(42.0, 47.0, eff_slope)
    snow_mask = np.where(z < 18.0, 1.0, snow_mask)

    # Brief palette (linear RGB)
    snow_lit = hex_to_linear_rgb("#f3f5f9")
    snow_shd = hex_to_linear_rgb("#b8c2d6")
    rock_lit = hex_to_linear_rgb("#6e6862")
    rock_shd = hex_to_linear_rgb("#4a4642")

    # Sun from upper front-left (-X, -Y, +Z) so away-facing snow shades to #b8c2d6
    sun = np.array([-0.42, -0.50, 0.76], dtype=np.float64)
    sun /= np.linalg.norm(sun)
    ndotl = np.clip(nx * sun[0] + ny * sun[1] + nz * sun[2], 0.0, 1.0)

    ao = np.clip(1.0 - 0.45 * concavity, 0.48, 1.0)
    shade = np.clip(0.20 + 0.80 * ndotl, 0.0, 1.0) * ao

    snow_t = np.clip(shade - 0.16 * concavity, 0.0, 1.0)
    snow_col = snow_shd[None, None, :] + (snow_lit - snow_shd)[None, None, :] * snow_t[..., None]

    rock_t = np.clip(shade + n_med * 0.12 + n_fine * 0.08, 0.0, 1.0)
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
    """Create a single mesh from the heightfield, trimming flat exterior z=0 triangles
    so no flat z=0 border remains outside the mountain footprint.
    """
    ny, nx = Z.shape

    iy, ix = np.meshgrid(np.arange(ny - 1, dtype=np.int32), np.arange(nx - 1, dtype=np.int32), indexing="ij")
    v00 = (iy * nx + ix).ravel()
    v10 = v00 + 1
    v01 = v00 + nx
    v11 = v01 + 1

    z_flat = Z.ravel()
    # Keep only cells that have at least one vertex with z > 0.01 m
    keep_cell = (z_flat[v00] > 0.01) | (z_flat[v10] > 0.01) | (z_flat[v01] > 0.01) | (z_flat[v11] > 0.01)
    v00 = v00[keep_cell]
    v10 = v10[keep_cell]
    v01 = v01[keep_cell]
    v11 = v11[keep_cell]

    n_cells = len(v00)
    n_tris = n_cells * 2
    tris = np.empty((n_tris, 3), dtype=np.int32)
    tris[0::2, 0] = v00
    tris[0::2, 1] = v10
    tris[0::2, 2] = v11
    tris[1::2, 0] = v00
    tris[1::2, 1] = v11
    tris[1::2, 2] = v01

    # Compact to only referenced vertices
    used_verts, inv_idx = np.unique(tris, return_inverse=True)
    tris_compact = inv_idx.reshape(-1, 3).astype(np.int32)

    coords = np.empty((len(used_verts), 3), dtype=np.float32)
    coords[:, 0] = X.ravel()[used_verts]
    coords[:, 1] = Y.ravel()[used_verts]
    coords[:, 2] = z_flat[used_verts]
    rgba_compact = rgba.reshape(-1, 4)[used_verts]

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(used_verts))
    mesh.vertices.foreach_set("co", coords.ravel())

    mesh.loops.add(n_tris * 3)
    mesh.loops.foreach_set("vertex_index", tris_compact.ravel())

    mesh.polygons.add(n_tris)
    mesh.polygons.foreach_set("loop_start", np.arange(0, n_tris * 3, 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(n_tris, 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(n_tris, dtype=bool))

    mesh.update()

    col_attr = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
    col_attr.data.foreach_set("color", rgba_compact.ravel())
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

    # Regular square heightfield grid: 304 x 304 (9.9 m spacing);
    # with exterior z=0 corners trimmed, each variant stays under 150,000 tris.
    grid_n = 304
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

        verts = np.array([v.co for v in obj.data.vertices], dtype=np.float64)
        ext = verts.max(axis=0) - verts.min(axis=0)
        tri_count = len(obj.data.polygons)
        print(f"{name}: size=({ext[0]:.1f}, {ext[1]:.1f}, {ext[2]:.1f}) m, tris={tri_count}")

    # Verify only the 3 variant meshes exist in the scene (no ground planes or plinths)
    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    assert len(mesh_objs) == 3, f"Expected 3 variant meshes, found {len(mesh_objs)}"

    export_and_verify_glb(args.out)


if __name__ == "__main__":
    main()
