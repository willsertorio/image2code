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


def smooth_max(a, b, k=24.0):
    """Smooth maximum with transition radius k (metres)."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.maximum(a, b) + h * h * k * 0.25


# ---------------------------------------------------------------------------
# Ridge-Segment Heightfield Primitives
# ---------------------------------------------------------------------------

def ridge_polyline_height(X, Y, pts, slope_left_deg, slope_right_deg, blend_w=24.0):
    """
    h(x, y) = max over ridge segments of (crest_height_along_segment - d_perp * tan(side_slope)).
    slope_left_deg: slope on the left normal (-dy, dx) side of each segment p[i] -> p[i+1].
    slope_right_deg: slope on the right normal (dy, -dx) side.
    """
    tan_l = math.tan(math.radians(slope_left_deg))
    tan_r = math.tan(math.radians(slope_right_deg))

    best_h = np.full_like(X, -3000.0)
    for i in range(len(pts) - 1):
        ax, ay, az = pts[i]
        bx, by, bz = pts[i + 1]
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
        d_perp = np.sqrt(rx * rx + ry * ry + 1e-6)

        cross = (rx * (-dy) + ry * dx) / seg_len
        side = smoothstep(-blend_w, blend_w, cross)
        tan_s = tan_r + side * (tan_l - tan_r)

        seg_h = cz - d_perp * tan_s
        best_h = np.maximum(best_h, seg_h)
    return best_h


def narrow_rib_segment(X, Y, ax, ay, bx, by, width=30.0, height_proud=20.0):
    """
    Evaluate a narrow vertical rock rib segment standing `height_proud` m above the face.
    Returns (rib_delta, dist_from_axis, along_mask).
    """
    dx = bx - ax
    dy = by - ay
    seg_len2 = dx * dx + dy * dy + 1e-9
    px = X - ax
    py = Y - ay
    t = (px * dx + py * dy) / seg_len2
    t_clamped = np.clip(t, 0.0, 1.0)

    cx = ax + t_clamped * dx
    cy = ay + t_clamped * dy
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2 + 1e-6)

    # Smooth taper at both ends of the segment
    end_taper = smoothstep(-0.08, 0.12, t) * smoothstep(1.08, 0.88, t)
    half_w = width * 0.5
    # Crisp triangular/ridged cross-section for a rocky rib
    prof = np.clip(1.0 - dist / (half_w * 1.35), 0.0, 1.0) ** 1.35
    return height_proud * prof * end_taper, dist, end_taper


def rocky_tooth_height(X, Y, cx, cy, cz, sub_offsets, side_slope_deg=60.0, lean_deg=8.0):
    """
    Build a jagged rocky tooth with 2-3 sub-points ~15 m apart, 60 deg side slope,
    and an asymmetric lean up to 10 deg.
    """
    tan_s = math.tan(math.radians(side_slope_deg))
    lean_shift = math.tan(math.radians(lean_deg))
    h = np.full_like(X, -3000.0)
    for ox, oy, oz in sub_offsets:
        px = cx + ox
        py = cy + oy
        pz = cz + oz
        dx = X - px
        dy = Y - py
        # Asymmetric lean tilts the tooth slightly along X
        dx_tilted = dx - lean_shift * np.clip(120.0 - np.abs(dx), 0.0, 120.0) * 0.25
        d = np.sqrt(dx_tilted * dx_tilted + (dy * 1.12) ** 2 + 1e-6)
        sub_h = pz - d * tan_s
        h = np.maximum(h, sub_h)
    return h


# ---------------------------------------------------------------------------
# Main Heightfield Builder
# ---------------------------------------------------------------------------

def build_heightfield(nx=306, ny=244, seed=42):
    """
    Build the 3200 m (X) x 2400 m (Y) x 1100 m (Z) heightfield for main_peak.
    Front faces -Y; left is -X; +Z is up.
    """
    width = 3200.0
    depth = 2400.0
    max_relief = 1100.0

    # Uniform grid (~10.5 m spacing) so summit, teeth, and spur all have crisp resolution
    x = np.linspace(-width * 0.5, width * 0.5, nx, dtype=np.float64)
    y = np.linspace(-depth * 0.5, depth * 0.5, ny, dtype=np.float64)
    X, Y = np.meshgrid(x, y, indexing="xy")

    perm1 = make_perm_table(seed)
    perm2 = make_perm_table(seed + 101)
    perm3 = make_perm_table(seed + 211)

    # Organic coordinate warp (zero near the summit so summit stays at exact (+250, +200))
    dist_summit = np.sqrt((X - 250.0) ** 2 + (Y - 200.0) ** 2)
    warp_mask = smoothstep(40.0, 260.0, dist_summit)
    warp_x = (fbm_2d(X / 420.0 + 1.7, Y / 420.0 + 3.1, perm1, octaves=3) - 0.5) * 44.0 * warp_mask
    warp_y = (fbm_2d(X / 420.0 + 6.3, Y / 420.0 + 2.4, perm2, octaves=3) - 0.5) * 44.0 * warp_mask
    Xw = X + warp_x
    Yw = Y + warp_y

    # ------------------------------------------------------------------
    # 1. Core Pyramid Ridges:
    #    Summit at (250, 200, 1100).
    #    At 300 m horizontal from (250,200), height <= 850 m.
    #    At 600 m horizontal from (250,200), height <= 650 m.
    #    Ground between ridges drops >= 300 m within 400 m of any crest.
    # ------------------------------------------------------------------
    # Front-left ridge: concave drop from summit to notch, then to left teeth & spur
    # Going -X: left normal is -Y (front snow face, 38 deg), right normal is +Y (back, 50 deg)
    fl_pts = [
        (250.0, 200.0, 1100.0),
        (10.0, 130.0, 845.0),     # ~250 m from summit -> <= 850 m
        (-280.0, 45.0, 650.0),    # ~552 m from summit -> <= 650 m
        (-500.0, 0.0, 680.0),     # notch before teeth
        (-640.0, 0.0, 795.0),     # col into teeth
        (-1120.0, 0.0, 795.0),    # col out of teeth
        (-1300.0, 0.0, 600.0),
        (-1550.0, -50.0, 700.0),  # final rocky spur
        (-1600.0, 0.0, 300.0),
    ]
    H_fl = ridge_polyline_height(Xw, Yw, fl_pts, slope_left_deg=38.0, slope_right_deg=50.0, blend_w=26.0)

    # Right ridge: straight 50 deg drop from summit to (900, 100, 500) and down to base
    # Going +X: left normal is +Y (back, 55 deg), right normal is -Y (front-right rock face, 55 deg)
    right_pts = [
        (250.0, 200.0, 1100.0),
        (575.0, 150.0, 780.0),
        (900.0, 100.0, 500.0),
        (1220.0, 40.0, 180.0),
        (1450.0, 0.0, 0.0),
    ]
    H_right = ridge_polyline_height(Xw, Yw, right_pts, slope_left_deg=55.0, slope_right_deg=55.0, blend_w=24.0)

    # Rear ridge: runs backward (+Y) to (300, 1200, 400)
    # Going +Y: left normal is -X (38 deg), right normal is +X (55 deg)
    rear_pts = [
        (250.0, 200.0, 1100.0),
        (268.0, 520.0, 820.0),
        (285.0, 860.0, 580.0),
        (300.0, 1200.0, 400.0),
    ]
    H_rear = ridge_polyline_height(Xw, Yw, rear_pts, slope_left_deg=44.0, slope_right_deg=55.0, blend_w=28.0)

    # Subtle front-centre arete dividing the smooth snow left face (38 deg) from steep dark right face (55 deg)
    # Going -Y: left normal is +X (55 deg rock), right normal is -X (38 deg snow)
    arete_pts = [
        (250.0, 200.0, 1100.0),
        (180.0, -70.0, 835.0),
        (80.0, -340.0, 570.0),
        (-50.0, -640.0, 310.0),
    ]
    H_arete = ridge_polyline_height(Xw, Yw, arete_pts, slope_left_deg=55.0, slope_right_deg=38.0, blend_w=26.0)

    H = smooth_max(H_fl, H_right, k=36.0)
    H = smooth_max(H, H_rear, k=36.0)
    H = smooth_max(H, H_arete, k=32.0)

    # Small shoulder bump 40 m below summit on right ridge, 30 m tall
    sh_d2 = ((X - 305.0) / 34.0) ** 2 + ((Y - 190.0) / 32.0) ** 2
    H += 30.0 * np.exp(-sh_d2)

    # ------------------------------------------------------------------
    # 2. Four Jagged Rocky Teeth on the Left Ridge Crest
    #    X = -700, -820, -940, -1060; heights = 860, 830, 870, 820 m
    #    Cols at 795 m; 2-3 sub-points 15 m apart; 60 deg side slope; lean <= 10 deg
    # ------------------------------------------------------------------
    teeth_specs = [
        (-700.0, 0.0, 860.0, [(0.0, 0.0, 0.0), (-15.0, -4.0, -18.0), (15.0, 5.0, -24.0)], 8.0),
        (-820.0, 0.0, 830.0, [(0.0, 0.0, 0.0), (15.0, -5.0, -15.0), (-15.0, 4.0, -22.0)], -9.0),
        (-940.0, 0.0, 870.0, [(0.0, 0.0, 0.0), (-15.0, 3.0, -16.0), (16.0, -5.0, -25.0)], 9.5),
        (-1060.0, 0.0, 820.0, [(0.0, 0.0, 0.0), (-15.0, -4.0, -18.0)], -7.5),
    ]
    tooth_rock_mask = np.zeros_like(H)
    for cx, cy, cz, subs, lean_deg in teeth_specs:
        th = rocky_tooth_height(X, Y, cx, cy, cz, subs, side_slope_deg=60.0, lean_deg=lean_deg)
        tooth_rock_mask = np.maximum(tooth_rock_mask, smoothstep(-10.0, 20.0, th - (H - 35.0)))
        H = smooth_max(H, th, k=8.0)

    # Lower forward rocky rib at X = -200 m, height 350 m
    fwd_rib_pts = [
        (-160.0, -420.0, 410.0),
        (-200.0, -640.0, 350.0),
        (-240.0, -860.0, 140.0),
    ]
    H_fwd_rib = ridge_polyline_height(Xw, Yw, fwd_rib_pts, slope_left_deg=54.0, slope_right_deg=38.0, blend_w=20.0)
    H = smooth_max(H, H_fwd_rib, k=20.0)

    # Dark gully on the right side of the lower rocky rib
    gully_dist = np.abs(X - (-95.0 + (Y + 600.0) * 0.08))
    gully_mask = np.exp(-(gully_dist / 24.0) ** 2) * smoothstep(-860.0, -680.0, Y) * smoothstep(-320.0, -460.0, Y)
    H -= 28.0 * gully_mask

    # ------------------------------------------------------------------
    # 3. Five Vertical Rock Ribs on Front-Right Face (X = +150 to +700)
    #    Spaced 90 m apart, 30 m wide, 20 m proud, 50 deg gullies between them
    # ------------------------------------------------------------------
    rib_gully_mask = np.zeros_like(H)
    rib_starts_x = [200.0, 290.0, 380.0, 470.0, 560.0]
    for idx, rx_top in enumerate(rib_starts_x):
        ry_top = 150.0 - idx * 14.0
        rx_bot = rx_top + 70.0 + idx * 10.0
        ry_bot = -340.0 + idx * 18.0

        rib_delta, _, end_taper = narrow_rib_segment(
            Xw, Yw, rx_top, ry_top, rx_bot, ry_bot, width=30.0, height_proud=20.0
        )
        h_gate = smoothstep(480.0, 530.0, H) * smoothstep(1060.0, 960.0, H)
        H += rib_delta * h_gate

        # 50 deg gully between adjacent ribs
        if idx < len(rib_starts_x) - 1:
            gx_top = rx_top + 45.0
            gy_top = ry_top - 7.0
            gx_bot = rx_bot + 45.0
            gy_bot = ry_bot + 9.0
            g_delta, _, _ = narrow_rib_segment(
                Xw, Yw, gx_top, gy_top, gx_bot, gy_bot, width=34.0, height_proud=18.0
            )
            g_val = (g_delta / 18.0) * h_gate
            H -= 18.0 * g_val
            rib_gully_mask = np.maximum(rib_gully_mask, g_val)

    # Two snow couloirs, 30 m wide, running down the front face at X = 0 and X = +450 m
    couloir_mask = np.zeros_like(H)
    for cx0, c_depth in [(0.0, 20.0), (450.0, 22.0)]:
        meander = (fbm_2d(Y / 260.0 + cx0 * 0.01, np.zeros_like(Y), perm3, octaves=2) - 0.5) * 16.0
        d_c = np.abs(X - (cx0 + meander + Y * 0.03))
        c_prof = np.exp(-(d_c / 15.0) ** 2)
        c_y = smoothstep(-780.0, -520.0, Y) * smoothstep(140.0, 10.0, Y)
        c_h = smoothstep(200.0, 320.0, H) * smoothstep(960.0, 820.0, H)
        c_val = c_prof * c_y * c_h
        H -= c_depth * c_val
        couloir_mask = np.maximum(couloir_mask, c_val)

    # ------------------------------------------------------------------
    # 4. Stepped Terraces at 400-600 m on the Front Buttress
    #    30 m vertical steps with ~25 m flat ledges (receive snow automatically)
    # ------------------------------------------------------------------
    buttress_x = smoothstep(-520.0, -260.0, X) * smoothstep(460.0, 220.0, X)
    buttress_y = smoothstep(-820.0, -580.0, Y) * smoothstep(-140.0, -320.0, Y)
    buttress_h = smoothstep(375.0, 415.0, H) * smoothstep(615.0, 575.0, H)
    buttress_mask = buttress_x * buttress_y * buttress_h

    step_h = 30.0
    ledge_warp = (fbm_2d(X / 240.0 + 2.1, Y / 240.0 + 5.3, perm2, octaves=3) - 0.5) * 18.0
    phase = (H + ledge_warp) / step_h
    p_floor = np.floor(phase)
    p_frac = phase - p_floor
    # Flat ledge for 0..0.45, steep cliff riser for 0.45..0.85
    step_curve = smoothstep(0.45, 0.85, p_frac)
    H_terraced = (p_floor + step_curve) * step_h - ledge_warp
    H = H * (1.0 - 0.90 * buttress_mask) + H_terraced * (0.90 * buttress_mask)

    # ------------------------------------------------------------------
    # 5. Fine Relief: Ridged Multifractal Noise (strong on steep rock, minimal on snow)
    # ------------------------------------------------------------------
    dH_dy = np.gradient(H, y, axis=0)
    dH_dx = np.gradient(H, x, axis=1)
    prelim_slope = np.degrees(np.arctan(np.sqrt(dH_dx * dH_dx + dH_dy * dH_dy)))

    rock_roughness = np.clip(smoothstep(42.0, 54.0, prelim_slope) + 0.65 * tooth_rock_mask, 0.0, 1.1)
    ridged_med = ridged_fbm_2d(X / 130.0 + 2.3, Y / 130.0 + 7.1, perm1, octaves=4)
    ridged_fine = ridged_fbm_2d(X / 36.0 + 9.2, Y / 36.0 + 3.4, perm3, octaves=4)
    gentle_roll = fbm_2d(X / 340.0 + 4.0, Y / 340.0 + 6.0, perm2, octaves=3) - 0.5

    H += (ridged_med - 0.35) * 20.0 * rock_roughness
    H += (ridged_fine - 0.35) * 7.5 * rock_roughness
    H += gentle_roll * 14.0 * smoothstep(300.0, 80.0, H)

    # ------------------------------------------------------------------
    # 6. Edge Falloff (last 400 m -> 0, with 150 m irregular outline noise)
    #    Clamp at 0 so there is no wall or plate; subtle 3% skirt on outermost ring.
    # ------------------------------------------------------------------
    dist_x_edge = (width * 0.5) - np.abs(X)
    dist_y_edge = (depth * 0.5) - np.abs(Y)
    dist_edge = np.minimum(dist_x_edge, dist_y_edge)

    outline_noise = (fbm_2d(X / 500.0 + 3.7, Y / 500.0 + 1.4, perm2, octaves=3) - 0.5) * 150.0
    eff_dist = dist_edge + outline_noise
    edge_falloff = smoothstep(0.0, 400.0, eff_dist)

    H = np.maximum(H, 0.0) * edge_falloff

    # Normalize peak height to 1100 m
    peak_val = np.max(H)
    if peak_val > 1e-3:
        H *= (max_relief / peak_val)

    # Subtle 3% skirt dipping below z = 0 only on the outermost boundary ring
    r_box = np.maximum(np.abs(X) / (width * 0.5), np.abs(Y) / (depth * 0.5))
    skirt_depth = 0.03 * max_relief
    H = H - skirt_depth * smoothstep(0.985, 1.00, r_box)

    aux = {
        "x": x,
        "y": y,
        "couloir_mask": couloir_mask,
        "gully_mask": gully_mask,
        "rib_gully_mask": rib_gully_mask,
        "tooth_rock_mask": tooth_rock_mask,
        "perm1": perm1,
        "perm2": perm2,
        "perm3": perm3,
    }
    return X, Y, H, aux


# ---------------------------------------------------------------------------
# Vertex Colour Baking (Purely Surface-Normal & Light-Direction Driven)
# ---------------------------------------------------------------------------

def bake_vertex_colors(X, Y, H, aux):
    """
    Paint purely from the surface normal:
      - Rock where slope > 45 deg (#6e6862 lit, #4a4642 shaded, #3a3734 in deep gullies)
      - Snow where slope < 40 deg (#f3f5f9 lit, #b8c2d6 shaded with slight blue tint)
      - Blend over 40-45 deg with 30 m vertex noise
      - Teeth painted rock (#6e6862 lit / #4a4642 shaded)
    """
    x = aux["x"]
    y = aux["y"]
    dH_dy = np.gradient(H, y, axis=0)
    dH_dx = np.gradient(H, x, axis=1)

    inv_len = 1.0 / np.sqrt(dH_dx * dH_dx + dH_dy * dH_dy + 1.0)
    nx = -dH_dx * inv_len
    ny = -dH_dy * inv_len
    nz = inv_len

    slope_deg = np.degrees(np.arccos(np.clip(nz, -1.0, 1.0)))

    # Local concavity (Laplacian) for subtle hollow shading
    d2_dx2 = np.gradient(dH_dx, x, axis=1)
    d2_dy2 = np.gradient(dH_dy, y, axis=0)
    concavity = np.clip((d2_dx2 + d2_dy2) * 12.0, -1.0, 1.0)
    hollow = np.clip(concavity, 0.0, 1.0)

    # Upper-left-front light direction
    light_dir = np.array([-0.55, -0.45, 0.70], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)
    ndotl = np.clip(nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2], 0.0, 1.0)
    lit_factor = smoothstep(0.08, 0.82, ndotl * 0.88 + 0.12 - 0.18 * hollow)

    # 30 m vertex noise to break up the 40-45 deg snow/rock boundary
    n_30m = fbm_2d(X / 30.0 + 1.9, Y / 30.0 + 4.3, aux["perm1"], octaves=3)
    n_var = fbm_2d(X / 150.0 + 6.2, Y / 150.0 + 1.1, aux["perm2"], octaves=3)

    noisy_slope = slope_deg + (n_30m - 0.5) * 7.0
    # Teeth are all rock; couloirs hold snow; dark gully stays dark rock
    noisy_slope += 18.0 * aux["tooth_rock_mask"]
    noisy_slope -= 14.0 * aux["couloir_mask"]
    noisy_slope += 14.0 * aux["gully_mask"]

    snow_mask = 1.0 - smoothstep(40.0, 45.0, noisy_slope)

    # Keep the outermost skirt at z <= 1 m snow-coloured
    snow_mask = np.where(H <= 1.0, 1.0, snow_mask)

    # Palette in linear RGB
    snow_lit = hex_to_linear_rgb("#f3f5f9")
    snow_shaded = hex_to_linear_rgb("#b8c2d6")
    snow_cool_tint = np.array([0.88, 0.93, 1.05], dtype=np.float32)

    rock_lit = hex_to_linear_rgb("#6e6862")
    rock_shaded = hex_to_linear_rgb("#4a4642")
    rock_gully = hex_to_linear_rgb("#3a3734")

    # Snow shading with slight blue tint away from upper-left light
    s_t = lit_factor[..., None]
    snow_col = snow_shaded * (1.0 - s_t) + snow_lit * s_t
    away = np.clip(1.0 - lit_factor, 0.0, 1.0)
    cool_str = np.clip(0.28 * hollow + 0.24 * away, 0.0, 0.55)[..., None]
    snow_col = snow_col * (1.0 - cool_str + cool_str * snow_cool_tint)
    snow_col *= (0.97 + 0.05 * n_30m[..., None])

    # Rock shading with #3a3734 in deep gullies & between the 5 vertical ribs
    r_t = lit_factor[..., None]
    rock_col = rock_shaded * (1.0 - r_t) + rock_lit * r_t
    gully_dark = np.clip(
        0.45 * hollow + 0.85 * aux["gully_mask"] + 0.85 * aux["rib_gully_mask"],
        0.0,
        1.0,
    )[..., None]
    rock_col = rock_col * (1.0 - gully_dark) + rock_gully * gully_dark

    # Subtle mineral variation
    cool_rock = np.array([0.96, 0.98, 1.03], dtype=np.float32)
    warm_rock = np.array([1.03, 1.00, 0.96], dtype=np.float32)
    var_t = n_var[..., None]
    rock_col *= (cool_rock * (1.0 - var_t) + warm_rock * var_t)
    rock_col *= (0.90 + 0.20 * n_30m[..., None])

    sm = snow_mask[..., None]
    rgb = rock_col * (1.0 - sm) + snow_col * sm
    rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)

    alpha = np.ones((rgb.shape[0], rgb.shape[1], 1), dtype=np.float32)
    return np.concatenate([rgb, alpha], axis=-1)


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

    j = np.arange(ny - 1, dtype=np.int32)
    i = np.arange(nx - 1, dtype=np.int32)
    jj, ii = np.meshgrid(j, i, indexing="ij")
    v00 = (jj * nx + ii).ravel()
    v10 = v00 + 1
    v01 = v00 + nx
    v11 = v01 + 1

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
    argv = sys.argv[1:]
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    return parser.parse_args(argv)


def main():
    args = parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)

    X, Y, H, aux = build_heightfield(nx=306, ny=244, seed=42)
    rgba = bake_vertex_colors(X, Y, H, aux)

    mat = create_rock_material("rock")
    obj, num_tris = build_blender_mesh("main_peak_0", X, Y, H, rgba, mat)

    dims = obj.dimensions
    print(f"main_peak_0: size=({dims.x:.1f}, {dims.y:.1f}, {dims.z:.1f}) m, tris={num_tris}")

    export_glb_with_vertex_colors(args.out)
    verify_glb_has_vertex_colors(args.out)


if __name__ == "__main__":
    main()
