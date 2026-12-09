import argparse
import math
import os
import sys

import bpy
import bmesh
import numpy as np


# ---------------------------------------------------------------------------
# Deterministic Noise & Math Helpers (pure NumPy)
# ---------------------------------------------------------------------------

def srgb_to_linear(c):
    """Convert sRGB float or array in [0, 1] to linear RGB."""
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def hex_to_linear_rgb(hex_str):
    h = hex_str.lstrip("#")
    rgb = np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)
    return srgb_to_linear(rgb)


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_perm_table(seed):
    rng = np.random.default_rng(seed)
    p = np.arange(256, dtype=np.int32)
    rng.shuffle(p)
    return np.concatenate([p, p])


def value_noise_2d(x, y, perm):
    """Fast vectorized 2D value noise in [0, 1]."""
    xi = np.floor(x).astype(np.int32)
    yi = np.floor(y).astype(np.int32)
    xf = x - xi
    yf = y - yi

    u = xf * xf * (3.0 - 2.0 * xf)
    v = yf * yf * (3.0 - 2.0 * yf)

    x0 = xi & 255
    x1 = (x0 + 1) & 255
    y0 = yi & 255
    y1 = (y0 + 1) & 255

    aa = perm[perm[x0] + y0] / 255.0
    ba = perm[perm[x1] + y0] / 255.0
    ab = perm[perm[x0] + y1] / 255.0
    bb = perm[perm[x1] + y1] / 255.0

    nx0 = aa + u * (ba - aa)
    nx1 = ab + u * (bb - ab)
    return nx0 + v * (nx1 - nx0)


def fbm_2d(x, y, perm, octaves=5, lacunarity=2.05, gain=0.5):
    val = np.zeros_like(x, dtype=np.float64)
    amp = 0.5
    freq = 1.0
    norm = 0.0
    for _ in range(octaves):
        val += amp * value_noise_2d(x * freq, y * freq, perm)
        norm += amp
        freq *= lacunarity
        amp *= gain
    return val / norm


def ridged_fbm_2d(x, y, perm, octaves=5, lacunarity=2.1, gain=0.5):
    val = np.zeros_like(x, dtype=np.float64)
    amp = 0.5
    freq = 1.0
    weight = np.ones_like(x, dtype=np.float64)
    norm = 0.0
    for _ in range(octaves):
        n = value_noise_2d(x * freq, y * freq, perm)
        r = 1.0 - np.abs(2.0 * n - 1.0)
        r = r * r * weight
        weight = np.clip(r * 1.8, 0.2, 1.0)
        val += r * amp
        norm += amp
        freq *= lacunarity
        amp *= gain
    return val / norm


def smooth_max(a, b, k=40.0):
    """Smooth maximum with transition radius k (metres)."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.maximum(a, b) + h * h * k * 0.25


# ---------------------------------------------------------------------------
# Ridge-Based Alpine Heightfield Builder
# ---------------------------------------------------------------------------

def ridge_segment_height(X, Y, p0, p1, slope_pos, slope_neg, concavity=0.35):
    """
    Evaluate height contributed by a 3D ridge segment p0=(x0,y0,z0) -> p1=(x1,y1,z1).
    slope_pos: tan(angle) on the +normal side of the segment (left of p0->p1).
    slope_neg: tan(angle) on the -normal side of the segment (right of p0->p1).
    concavity: >0 makes slopes steeper near the crest and gentler lower down.
    """
    ax, ay, az = p0
    bx, by, bz = p1
    dx = bx - ax
    dy = by - ay
    seg_len2 = dx * dx + dy * dy + 1e-9
    seg_len = math.sqrt(seg_len2)

    px = X - ax
    py = Y - ay
    t = np.clip((px * dx + py * dy) / seg_len2, 0.0, 1.0)

    cx = ax + t * dx
    cy = ay + t * dy
    cz = az + t * (bz - az)

    rx = X - cx
    ry = Y - cy
    dist = np.sqrt(rx * rx + ry * ry + 1e-6)

    # Signed side relative to segment direction (-dy, dx) is left normal
    cross = (rx * (-dy) + ry * dx) / seg_len
    side_blend = smoothstep(-60.0, 60.0, cross)
    slope = slope_neg + side_blend * (slope_pos - slope_neg)

    # Slightly concave alpine profile
    drop = slope * dist / (1.0 + concavity * (dist / 1000.0))
    return cz - drop


def build_heightfield(nx=300, ny=240, seed=42):
    """
    Build the 3200 m (X) x 2400 m (Y) x 1100 m (Z) heightfield for main_peak.
    Front faces -Y; left is -X; +Z is up.
    """
    width = 3200.0
    depth = 2400.0
    max_relief = 1100.0

    x = np.linspace(-width * 0.5, width * 0.5, nx, dtype=np.float64)
    y = np.linspace(-depth * 0.5, depth * 0.5, ny, dtype=np.float64)
    X, Y = np.meshgrid(x, y, indexing="xy")

    perm1 = make_perm_table(seed)
    perm2 = make_perm_table(seed + 101)
    perm3 = make_perm_table(seed + 211)

    # Subtle domain warp for organic, non-geometric ridgelines
    warp_x = (fbm_2d(X / 450.0 + 3.1, Y / 450.0 + 1.7, perm1, octaves=3) - 0.5) * 45.0
    warp_y = (fbm_2d(X / 450.0 + 8.4, Y / 450.0 + 5.2, perm2, octaves=3) - 0.5) * 45.0
    Xw = X + warp_x
    Yw = Y + warp_y

    H = np.full_like(X, -500.0)

    # ------------------------------------------------------------------
    # 1. Primary Summit Pyramid & Ridges
    #    Summit at X = +250, Y = +200 (behind centre), Z = 1100
    # ------------------------------------------------------------------
    # Front-left ridge: summit -> notch at (-500, 20, 800)
    # Left of segment (p0->p1 going -X) is -Y (front snow face, ~36 deg -> tan=0.73)
    # Right of segment is +Y (back face, ~43 deg -> tan=0.93)
    fl_pts = [
        (250.0, 200.0, 1100.0),
        (50.0, 130.0, 965.0),
        (-220.0, 70.0, 855.0),
        (-500.0, 20.0, 800.0),
    ]
    for i in range(len(fl_pts) - 1):
        seg = ridge_segment_height(Xw, Yw, fl_pts[i], fl_pts[i + 1],
                                   slope_pos=0.72, slope_neg=0.92, concavity=0.45)
        H = smooth_max(H, seg, k=35.0)

    # Toothy left ridge: 4 jagged sub-summits between X=-700 and -1100
    # Heights: 860, 830, 870, 820, then drop to 600, then spur at -1480 (700m), edge 300m
    left_chain = [
        (-500.0, 20.0, 800.0),
        (-610.0, 10.0, 775.0),
        (-700.0, 0.0, 860.0),
        (-760.0, -10.0, 765.0),
        (-820.0, -20.0, 830.0),
        (-890.0, -30.0, 755.0),
        (-960.0, -40.0, 870.0),
        (-1030.0, -50.0, 750.0),
        (-1100.0, -60.0, 820.0),
        (-1280.0, -90.0, 600.0),
        (-1460.0, -130.0, 700.0),
        (-1560.0, -150.0, 320.0),
    ]
    for i in range(len(left_chain) - 1):
        seg = ridge_segment_height(Xw, Yw, left_chain[i], left_chain[i + 1],
                                   slope_pos=0.82, slope_neg=1.05, concavity=0.40)
        H = smooth_max(H, seg, k=22.0)

    # Front-centre arete separating smooth snow left face from steep dark right face
    # Goes from summit forward (-Y) and slightly left
    front_arete = [
        (250.0, 200.0, 1100.0),
        (215.0, 40.0, 955.0),
        (140.0, -140.0, 760.0),
        (20.0, -340.0, 560.0),
        (-140.0, -520.0, 430.0),
    ]
    for i in range(len(front_arete) - 1):
        # Going -Y: left of segment is +X (steep dark right face, ~52 deg -> tan=1.28)
        # Right of segment is -X (smooth snow face, ~36 deg -> tan=0.73)
        seg = ridge_segment_height(Xw, Yw, front_arete[i], front_arete[i + 1],
                                   slope_pos=1.25, slope_neg=0.72, concavity=0.35)
        H = smooth_max(H, seg, k=28.0)

    # Right ridge: falls steeply (~50 deg) from summit to (+900, 0, 500)
    # Includes shoulder bump ~40 m below summit (30 m tall)
    right_pts = [
        (250.0, 200.0, 1100.0),
        (335.0, 175.0, 1060.0),
        (560.0, 100.0, 810.0),
        (900.0, 0.0, 500.0),
        (1220.0, -80.0, 240.0),
    ]
    for i in range(len(right_pts) - 1):
        # Going +X: left of segment is +Y (back), right is -Y (front-right dark face)
        seg = ridge_segment_height(Xw, Yw, right_pts[i], right_pts[i + 1],
                                   slope_pos=1.05, slope_neg=1.22, concavity=0.30)
        H = smooth_max(H, seg, k=25.0)

    # Small shoulder bump 40 m below summit on right ridge, 30 m tall
    shoulder_d2 = ((X - 335.0) / 55.0) ** 2 + ((Y - 175.0) / 50.0) ** 2
    H += 32.0 * np.exp(-shoulder_d2)

    # Rear ridge: runs backward (+Y) and fades to 400 m at back edge
    rear_pts = [
        (250.0, 200.0, 1100.0),
        (275.0, 550.0, 820.0),
        (295.0, 900.0, 570.0),
        (300.0, 1120.0, 400.0),
    ]
    for i in range(len(rear_pts) - 1):
        seg = ridge_segment_height(Xw, Yw, rear_pts[i], rear_pts[i + 1],
                                   slope_pos=0.95, slope_neg=1.05, concavity=0.35)
        H = smooth_max(H, seg, k=35.0)

    # Lower rocky rib in front of main pyramid at X=-200, height 350 m
    rib_pts = [
        (-160.0, -340.0, 460.0),
        (-200.0, -580.0, 350.0),
        (-230.0, -820.0, 190.0),
    ]
    for i in range(len(rib_pts) - 1):
        seg = ridge_segment_height(Xw, Yw, rib_pts[i], rib_pts[i + 1],
                                   slope_pos=1.10, slope_neg=0.80, concavity=0.30)
        H = smooth_max(H, seg, k=25.0)

    # Broad lower snow apron so slopes below 300 m are smooth rolling snow
    apron = 240.0 * np.exp(-((X + 200.0) / 1350.0) ** 2 - ((Y + 250.0) / 950.0) ** 2)
    H = smooth_max(H, apron, k=80.0)
    H = np.maximum(H, 0.0)

    # ------------------------------------------------------------------
    # 2. Medium Structure: Vertical Ribs, Couloirs, Gully, Cliff Bands
    # ------------------------------------------------------------------

    # 5 vertical rock ribs on front-centre to right face (X in [140, 820], Y in [-450, 180])
    rib_xs = [190.0, 330.0, 470.0, 620.0, 770.0]
    for idx, rx0 in enumerate(rib_xs):
        # Slight fan outward as Y decreases
        rx_line = rx0 + (150.0 - Y) * (0.12 + 0.05 * idx)
        dist_rib = np.abs(X - rx_line)
        rib_profile = np.exp(-(dist_rib / 26.0) ** 2)
        y_mask = smoothstep(-520.0, -250.0, Y) * smoothstep(220.0, 80.0, Y)
        h_mask = smoothstep(260.0, 420.0, H) * smoothstep(1060.0, 920.0, H)
        H += 34.0 * rib_profile * y_mask * h_mask

    # Two snow couloirs, 30 m wide, running down the front face at X = 0 and X = +450 m
    couloir_mask = np.zeros_like(H)
    for cx0, c_depth in [(0.0, 32.0), (450.0, 36.0)]:
        meander = (fbm_2d(Y / 300.0 + cx0 * 0.01, np.zeros_like(Y), perm3, octaves=2) - 0.5) * 28.0
        cx_line = cx0 + meander + (Y * 0.06)
        d_c = np.abs(X - cx_line)
        c_prof = np.exp(-(d_c / 20.0) ** 2)
        c_y = smoothstep(-750.0, -450.0, Y) * smoothstep(180.0, 40.0, Y)
        c_h = smoothstep(200.0, 340.0, H) * smoothstep(1020.0, 850.0, H)
        c_val = c_prof * c_y * c_h
        H -= c_depth * c_val
        couloir_mask = np.maximum(couloir_mask, c_val)

    # Dark gully on the right side of the lower rocky rib (X ~ -90, Y in [-800, -320])
    gully_dist = np.abs(X - (-90.0 + (Y + 550.0) * 0.12))
    gully_prof = np.exp(-(gully_dist / 32.0) ** 2)
    gully_y = smoothstep(-850.0, -680.0, Y) * smoothstep(-260.0, -400.0, Y)
    gully_mask = gully_prof * gully_y
    H -= 38.0 * gully_mask

    # Wide rocky buttress zone of stepped cliff bands (20 to 40 m tall) at H in [340, 620]
    # Positioned below the main pyramid on the front side
    buttress_x = smoothstep(-480.0, -250.0, X) * smoothstep(980.0, 720.0, X)
    buttress_y = smoothstep(-860.0, -620.0, Y) * smoothstep(-60.0, -240.0, Y)
    buttress_h = smoothstep(290.0, 380.0, H) * smoothstep(640.0, 550.0, H)
    buttress_mask = buttress_x * buttress_y * buttress_h

    step_h = 36.0
    ledge_warp = (fbm_2d(X / 260.0 + 1.3, Y / 260.0 + 4.7, perm2, octaves=3) - 0.5) * 24.0
    phase = (H + ledge_warp) / step_h
    p_floor = np.floor(phase)
    p_frac = phase - p_floor
    # Flat ledge for 0..0.38, steep cliff for 0.38..1.0
    step_curve = smoothstep(0.32, 0.88, p_frac)
    H_terraced = (p_floor + step_curve) * step_h - ledge_warp
    H = H * (1.0 - 0.85 * buttress_mask) + H_terraced * (0.85 * buttress_mask)

    # ------------------------------------------------------------------
    # 3. Fine Relief: Ridged Multifractal Noise (strong on rock, weak on snow)
    # ------------------------------------------------------------------
    # Compute preliminary slope to modulate fine relief
    dy_g, dx_g = np.gradient(H, y[1] - y[0], x[1] - x[0])
    prelim_slope = np.degrees(np.arctan(np.sqrt(dx_g * dx_g + dy_g * dy_g)))

    # Smooth snowface mask (upper front-left face of pyramid)
    snow_face_mask = (
        smoothstep(-480.0, -220.0, X)
        * smoothstep(180.0, -20.0, X)
        * smoothstep(-450.0, -180.0, Y)
        * smoothstep(220.0, 80.0, Y)
    )

    rock_roughness_weight = smoothstep(32.0, 50.0, prelim_slope) * (1.0 - 0.75 * snow_face_mask)
    # Also add jaggedness along the toothy left ridge
    tooth_zone = (
        smoothstep(-1520.0, -1380.0, X)
        * smoothstep(-520.0, -640.0, X)
        * np.exp(-((Y + 30.0) / 160.0) ** 2)
    )
    rock_roughness_weight = np.clip(rock_roughness_weight + 0.85 * tooth_zone, 0.0, 1.2)

    ridged_med = ridged_fbm_2d(X / 160.0 + 2.3, Y / 160.0 + 7.1, perm1, octaves=4)
    ridged_fine = ridged_fbm_2d(X / 45.0 + 9.2, Y / 45.0 + 3.4, perm3, octaves=4)
    gentle_roll = fbm_2d(X / 320.0 + 4.0, Y / 320.0 + 6.0, perm2, octaves=3) - 0.5

    H += (ridged_med - 0.35) * 32.0 * rock_roughness_weight
    H += (ridged_fine - 0.35) * 11.0 * rock_roughness_weight
    H += gentle_roll * 18.0 * smoothstep(420.0, 180.0, H)

    # Preserve exact summit peak height ~1100 m
    H = np.maximum(H, 0.0)
    peak_val = np.max(H)
    if peak_val > 1e-3:
        H *= (max_relief / peak_val)

    # ------------------------------------------------------------------
    # 4. Outer Rim Attenuation & 3% Skirt Below Z = 0
    # ------------------------------------------------------------------
    nx_norm = np.abs(X) / (width * 0.5)
    ny_norm = np.abs(Y) / (depth * 0.5)
    # Rounded-rectangle radial distance
    r = (nx_norm ** 4 + ny_norm ** 4) ** 0.25

    # Smoothly bring height to 0 between r = 0.82 and r = 0.96
    rim_fade = 1.0 - smoothstep(0.82, 0.96, r)
    H = H * rim_fade

    # Skirt dipping 3% of relief (-33 m) between r = 0.95 and r = 1.00
    skirt_depth = 0.03 * max_relief
    skirt = -skirt_depth * smoothstep(0.95, 1.00, r)
    H = H + skirt

    aux = {
        "couloir_mask": couloir_mask,
        "gully_mask": gully_mask,
        "buttress_mask": buttress_mask,
        "tooth_zone": tooth_zone,
        "snow_face_mask": snow_face_mask,
        "perm1": perm1,
        "perm2": perm2,
        "perm3": perm3,
    }
    return X, Y, H, aux


# ---------------------------------------------------------------------------
# Vertex Colour Baking (NumPy)
# ---------------------------------------------------------------------------

def bake_vertex_colors(X, Y, H, aux):
    """
    Compute per-vertex RGBA linear colours for `Col`.
    Snow: #f3f5f9 lit, #b8c2d6 shaded (with blue tint away from upper-left light).
    Rock: #6e6862 lit, #4a4642 shaded, #3a3734 in deep gullies.
    """
    dx = X[0, 1] - X[0, 0]
    dy = Y[1, 0] - Y[0, 0]
    dH_dy, dH_dx = np.gradient(H, dy, dx)

    # Surface normal
    inv_len = 1.0 / np.sqrt(dH_dx * dH_dx + dH_dy * dH_dy + 1.0)
    nx = -dH_dx * inv_len
    ny = -dH_dy * inv_len
    nz = inv_len

    slope_deg = np.degrees(np.arccos(np.clip(nz, -1.0, 1.0)))

    # Local concavity (Laplacian) for ambient occlusion & hollow shading
    d2_dx2 = np.gradient(dH_dx, dx, axis=1)
    d2_dy2 = np.gradient(dH_dy, dy, axis=0)
    laplacian = d2_dx2 + d2_dy2
    # Positive laplacian = concave hollow/gully; negative = convex ridge
    concavity = np.clip(laplacian * 18.0, -1.0, 1.0)
    hollow = np.clip(concavity, 0.0, 1.0)
    convex = np.clip(-concavity, 0.0, 1.0)

    # Upper-left-front light direction
    light_dir = np.array([-0.55, -0.45, 0.70], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)
    ndotl = np.clip(nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2], 0.0, 1.0)
    # Soft wrap lighting so relief reads clearly
    lit_factor = smoothstep(0.05, 0.85, ndotl * 0.85 + 0.15 - 0.25 * hollow)

    # Noise for natural rock/snow breakup
    n_med = fbm_2d(X / 90.0 + 1.2, Y / 90.0 + 3.7, aux["perm1"], octaves=4)
    n_fine = fbm_2d(X / 28.0 + 5.5, Y / 28.0 + 2.1, aux["perm3"], octaves=3)
    n_var = fbm_2d(X / 180.0 + 7.8, Y / 180.0 + 0.9, aux["perm2"], octaves=3)

    # Snow mask: ~75% cover
    # Snow sits on < 40 deg, rock on > 45 deg, with noise, ledges, couloirs, and right-face bias
    snow_thresh = 43.0 + (n_med - 0.5) * 9.0 + (n_fine - 0.5) * 4.0
    # Lower slopes below 300 m are smooth rolling snow
    snow_thresh += 10.0 * smoothstep(340.0, 180.0, H)
    # Couloirs hold snow
    snow_thresh += 16.0 * aux["couloir_mask"]
    # Upper front-left face is broad smooth snow
    snow_thresh += 12.0 * aux["snow_face_mask"]
    # Wind-scoured convex ridges & toothy left ridge show more rock
    snow_thresh -= 8.0 * convex
    snow_thresh -= 10.0 * aux["tooth_zone"]
    # Steep right face shows dark rock
    right_face = smoothstep(140.0, 320.0, X) * smoothstep(-350.0, -50.0, Y) * smoothstep(320.0, 500.0, H)
    snow_thresh -= 7.0 * right_face
    # Dark gully next to lower rib
    snow_thresh -= 14.0 * aux["gully_mask"]

    snow_mask = 1.0 - smoothstep(snow_thresh - 4.0, snow_thresh + 4.0, slope_deg)
    # Ensure snow sits on flat ledges in the cliff band zone
    ledge_snow = smoothstep(36.0, 24.0, slope_deg) * aux["buttress_mask"]
    snow_mask = np.clip(np.maximum(snow_mask, ledge_snow), 0.0, 1.0)

    # Palette in linear RGB
    snow_lit = hex_to_linear_rgb("#f3f5f9")
    snow_shaded = hex_to_linear_rgb("#b8c2d6")
    snow_hollow_tint = np.array([0.86, 0.91, 1.04], dtype=np.float32)

    rock_lit = hex_to_linear_rgb("#6e6862")
    rock_shaded = hex_to_linear_rgb("#4a4642")
    rock_gully = hex_to_linear_rgb("#3a3734")

    # Compute snow colour with blue tint facing away from upper-left light & in hollows
    away_from_light = np.clip(1.0 - lit_factor, 0.0, 1.0)
    s_t = lit_factor[..., None]
    snow_col = snow_shaded * (1.0 - s_t) + snow_lit * s_t
    # Blue/cool tint in hollows and shaded snow
    cool_strength = np.clip(0.35 * hollow + 0.20 * away_from_light, 0.0, 0.65)[..., None]
    snow_col = snow_col * (1.0 - cool_strength + cool_strength * snow_hollow_tint)
    # Subtle micro-variation
    snow_col *= (0.96 + 0.06 * n_fine[..., None])

    # Compute rock colour with gully darkening & warm/cool variation
    r_t = lit_factor[..., None]
    rock_col = rock_shaded * (1.0 - r_t) + rock_lit * r_t
    gully_dark = np.clip(0.70 * hollow + 0.65 * aux["gully_mask"], 0.0, 1.0)[..., None]
    rock_col = rock_col * (1.0 - gully_dark) + rock_gully * gully_dark

    # Slight warm/cool mineral variation (avoiding green/brown)
    cool_rock = np.array([0.94, 0.96, 1.04], dtype=np.float32)
    warm_rock = np.array([1.03, 1.00, 0.96], dtype=np.float32)
    var_t = n_var[..., None]
    rock_col *= (cool_rock * (1.0 - var_t) + warm_rock * var_t)
    rock_col *= (0.85 + 0.30 * n_fine[..., None])

    # Blend rock and snow
    sm = snow_mask[..., None]
    rgb = rock_col * (1.0 - sm) + snow_col * sm
    rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)

    alpha = np.ones((rgb.shape[0], rgb.shape[1], 1), dtype=np.float32)
    rgba = np.concatenate([rgb, alpha], axis=-1)
    return rgba


# ---------------------------------------------------------------------------
# Blender Mesh, Material, Export & Verification
# ---------------------------------------------------------------------------

def create_rock_material(name="rock"):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out_node = nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (300, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    bsdf.inputs["Roughness"].default_value = 0.85

    col_node = nodes.new("ShaderNodeVertexColor")
    col_node.layer_name = "Col"
    col_node.location = (-280, 0)

    links.new(col_node.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    return mat


def build_blender_mesh(name, X, Y, H, rgba, mat):
    ny, nx = H.shape
    verts = np.stack([X.ravel(), Y.ravel(), H.ravel()], axis=-1).astype(np.float32)

    # Build quad indices as two triangles per cell (vectorized)
    j = np.arange(ny - 1, dtype=np.int32)
    i = np.arange(nx - 1, dtype=np.int32)
    jj, ii = np.meshgrid(j, i, indexing="ij")
    v00 = (jj * nx + ii).ravel()
    v10 = v00 + 1
    v01 = v00 + nx
    v11 = v01 + 1

    # Triangulate consistently
    tri1 = np.stack([v00, v10, v11], axis=-1)
    tri2 = np.stack([v00, v11, v01], axis=-1)
    tris = np.concatenate([tri1, tri2], axis=0)

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.ravel())

    num_tris = len(tris)
    mesh.loops.add(num_tris * 3)
    mesh.loops.foreach_set("vertex_index", tris.ravel())

    mesh.polygons.add(num_tris)
    mesh.polygons.foreach_set("loop_start", np.arange(0, num_tris * 3, 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(num_tris, 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(num_tris, dtype=bool))

    mesh.update(calc_edges=True)

    # Vertex colour attribute `Col` on POINT domain
    col_attr = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
    col_attr.data.foreach_set("color", rgba.reshape(-1, 4).ravel())
    mesh.color_attributes.active_color = col_attr
    mesh.color_attributes.render_color_index = 0

    mesh.materials.append(mat)

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)

    # Apply transforms explicitly
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.select_set(False)

    return obj, num_tris


def export_glb_with_vertex_colors(out_path):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    base_kwargs = {
        "filepath": out_path,
        "export_format": "GLB",
        "export_yup": True,
        "export_apply": True,
    }
    # Try Blender 4.x/5.x vertex colour export option names
    option_candidates = [
        {"export_vertex_color": "ACTIVE"},
        {"export_colors": True},
        {},
    ]
    last_err = None
    for extra in option_candidates:
        try:
            bpy.ops.export_scene.gltf(**base_kwargs, **extra)
            return
        except TypeError as exc:
            last_err = exc
    raise RuntimeError(f"GLB export failed with all vertex color options: {last_err}")


def verify_glb_has_vertex_colors(glb_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    meshes = [o.data for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"Re-imported GLB {glb_path} contains no mesh objects.")
    for m in meshes:
        if len(m.color_attributes) == 0:
            raise RuntimeError(f"Re-imported mesh '{m.name}' has no colour attribute (COLOR_0 missing).")


def parse_args():
    parser = argparse.ArgumentParser(description="Build main_peak GLB asset.")
    parser.add_argument("--tex", default="", help="Texture folder (unused for rock).")
    parser.add_argument("--out", required=True, help="Output GLB file path.")
    # Handle Blender passing extra args or direct python execution
    argv = sys.argv[1:]
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    return parser.parse_args(argv)


def main():
    args = parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)

    X, Y, H, aux = build_heightfield(nx=300, ny=240, seed=42)
    rgba = bake_vertex_colors(X, Y, H, aux)

    mat = create_rock_material("rock")
    obj, num_tris = build_blender_mesh("main_peak_0", X, Y, H, rgba, mat)

    dims = obj.dimensions
    print(f"main_peak_0: size=({dims.x:.1f}, {dims.y:.1f}, {dims.z:.1f}) m, tris={num_tris}")

    export_glb_with_vertex_colors(args.out)
    verify_glb_has_vertex_colors(args.out)


if __name__ == "__main__":
    main()
