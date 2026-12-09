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


def smooth_max(a, b, k=20.0):
    """Smooth maximum with transition radius k (metres)."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.maximum(a, b) + h * h * k * 0.25


# ---------------------------------------------------------------------------
# Ridge-Line Profile Heightfield Builder
# ---------------------------------------------------------------------------

def ridge_polyline_height(X, Y, pts, slope_left_deg, slope_right_deg, concavity=0.14, blend_w=28.0):
    """
    Evaluate height of a polyline ridge with a crisp V cross-section:
      elevation = crest_height - dist_to_crest * tan(slope) / (1 + concavity * dist / 1000)
    slope_left_deg: slope on the left normal (-dy, dx) side of each segment p[i] -> p[i+1].
    slope_right_deg: slope on the right normal (dy, -dx) side.
    """
    tan_l = math.tan(math.radians(slope_left_deg))
    tan_r = math.tan(math.radians(slope_right_deg))

    best_h = np.full_like(X, -2000.0)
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
        dist = np.sqrt(rx * rx + ry * ry + 1e-6)

        # Signed side relative to segment direction: (-dy, dx) is left normal
        cross = (rx * (-dy) + ry * dx) / seg_len
        side = smoothstep(-blend_w, blend_w, cross)
        tan_s = tan_r + side * (tan_l - tan_r)

        drop = tan_s * dist / (1.0 + concavity * (dist / 1000.0))
        seg_h = cz - drop
        best_h = np.maximum(best_h, seg_h)
    return best_h


def asymmetric_tooth(X, Y, cx, cy, cz, sub_offsets, slope_l=56.0, slope_r=62.0, slope_f=54.0, slope_b=60.0, lean_x=0.0):
    """
    Build an irregular jagged rocky tooth with 2-3 sub-points and slight lean.
    """
    h = np.full_like(X, -2000.0)
    tan_l = math.tan(math.radians(slope_l))
    tan_r = math.tan(math.radians(slope_r))
    tan_f = math.tan(math.radians(slope_f))
    tan_b = math.tan(math.radians(slope_b))

    for ox, oy, oz, scale in sub_offsets:
        px = cx + ox
        py = cy + oy
        pz = cz + oz
        # Apply slight lean along X
        dx = X - px
        dy = Y - py
        # Asymmetric slopes on -X/+X and -Y/+Y
        sx = np.where(dx < 0.0, tan_l, tan_r) * scale
        sy = np.where(dy < 0.0, tan_f, tan_b) * scale
        # Lean shifts the apparent distance slightly
        dx_lean = dx - lean_x * np.clip(1.0 - np.abs(dx) / 140.0, 0.0, 1.0) * 18.0
        sub_h = pz - np.sqrt((dx_lean * sx) ** 2 + (dy * sy) ** 2 + 1e-6)
        h = np.maximum(h, sub_h)
    return h


def build_heightfield(nx=306, ny=244, seed=42):
    """
    Build the 3200 m (X) x 2400 m (Y) x 1100 m (Z) heightfield for main_peak.
    Front faces -Y; left is -X; +Z is up.
    """
    width = 3200.0
    depth = 2400.0
    max_relief = 1100.0

    u = np.linspace(-1.0, 1.0, nx, dtype=np.float64)
    v = np.linspace(-1.0, 1.0, ny, dtype=np.float64)
    # Slightly denser in the centre for sharp summit/ribs/teeth
    x = (width * 0.5) * (0.76 * u + 0.24 * (u ** 3))
    y = (depth * 0.5) * (0.76 * v + 0.24 * (v ** 3))
    X, Y = np.meshgrid(x, y, indexing="xy")

    perm1 = make_perm_table(seed)
    perm2 = make_perm_table(seed + 101)
    perm3 = make_perm_table(seed + 211)

    # Mild organic warp so ridges aren't ruler-straight
    warp_x = (fbm_2d(X / 480.0 + 2.1, Y / 480.0 + 1.3, perm1, octaves=3) - 0.5) * 26.0
    warp_y = (fbm_2d(X / 480.0 + 7.4, Y / 480.0 + 4.9, perm2, octaves=3) - 0.5) * 26.0
    Xw = X + warp_x
    Yw = Y + warp_y

    # ------------------------------------------------------------------
    # 1. Primary Summit Pyramid & Three Main Ridges
    #    Summit at X = +250, Y = +200, Z = 1100
    #    At 300 m horizontal distance from summit, height <= 850 m
    # ------------------------------------------------------------------
    # Front-left ridge: summit -> notch at (-500, 40, 800), 35 deg with slight concavity
    # Going -X: left normal is -Y (front snow face, 38 deg), right normal is +Y (back, 48 deg)
    fl_pts = [
        (250.0, 200.0, 1100.0),
        (50.0, 155.0, 910.0),
        (-160.0, 108.0, 825.0),
        (-500.0, 40.0, 795.0),
    ]
    H_fl = ridge_polyline_height(Xw, Yw, fl_pts, slope_left_deg=38.0, slope_right_deg=50.0, concavity=0.22)

    # Front-centre arete separating bright snow left face (38 deg) from steep dark right face (55 deg)
    # Going -Y: left normal is +X (steep dark rock face, 55 deg), right normal is -X (smooth snow face, 38 deg)
    arete_pts = [
        (250.0, 200.0, 1100.0),
        (190.0, -30.0, 870.0),
        (100.0, -280.0, 620.0),
        (-30.0, -560.0, 380.0),
        (-160.0, -860.0, 160.0),
    ]
    H_arete = ridge_polyline_height(Xw, Yw, arete_pts, slope_left_deg=55.0, slope_right_deg=38.0, concavity=0.16, blend_w=22.0)

    # Right ridge: falls steeply (50 deg) from summit to (+900, 0, 500), then down to 0
    # Going +X: left normal is +Y (back, 52 deg), right normal is -Y (front-right dark rock face, 55 deg)
    right_pts = [
        (250.0, 200.0, 1100.0),
        (460.0, 135.0, 860.0),
        (690.0, 65.0, 660.0),
        (900.0, 0.0, 500.0),
        (1180.0, -80.0, 220.0),
        (1420.0, -140.0, 0.0),
    ]
    H_right = ridge_polyline_height(Xw, Yw, right_pts, slope_left_deg=52.0, slope_right_deg=55.0, concavity=0.12, blend_w=22.0)

    # Rear ridge: runs backward (+Y) and fades to 400 m near back edge
    rear_pts = [
        (250.0, 200.0, 1100.0),
        (270.0, 480.0, 810.0),
        (290.0, 760.0, 540.0),
        (300.0, 960.0, 360.0),
    ]
    H_rear = ridge_polyline_height(Xw, Yw, rear_pts, slope_left_deg=50.0, slope_right_deg=52.0, concavity=0.15)

    # Combine main pyramid ridges cleanly (no radial seams)
    H = smooth_max(H_fl, H_arete, k=28.0)
    H = smooth_max(H, H_right, k=24.0)
    H = smooth_max(H, H_rear, k=28.0)

    # Small shoulder bump 40 m below summit on right ridge, 30 m tall
    sh_d2 = ((X - 315.0) / 36.0) ** 2 + ((Y - 180.0) / 34.0) ** 2
    H += 30.0 * np.exp(-sh_d2)

    # ------------------------------------------------------------------
    # 2. Toothy Left Ridge: 4 Irregular Sub-Summits + 700 m Spur
    # ------------------------------------------------------------------
    # Base col ridge carrying the teeth (cols at 790-810 m)
    left_col_pts = [
        (-500.0, 40.0, 795.0),
        (-640.0, 22.0, 795.0),
        (-760.0, 6.0, 800.0),
        (-880.0, -10.0, 805.0),
        (-1000.0, -25.0, 790.0),
        (-1160.0, -50.0, 660.0),
        (-1280.0, -72.0, 595.0),
        (-1420.0, -98.0, 620.0),
        (-1540.0, -120.0, 290.0),
    ]
    H_left_base = ridge_polyline_height(Xw, Yw, left_col_pts, slope_left_deg=40.0, slope_right_deg=54.0, concavity=0.20)
    H = smooth_max(H, H_left_base, k=20.0)

    # 4 irregular jagged rocky teeth at X = -700, -820, -940, -1060 m
    # Heights: 860, 830, 870, 820 m; each with 2-3 sub-points & asymmetric lean
    tooth_specs = [
        (-700.0, 14.0, 860.0, [(0.0, 0.0, 0.0, 1.0), (-18.0, -8.0, -22.0, 1.15), (16.0, 6.0, -30.0, 1.2)], 55.0, 63.0, 0.14),
        (-820.0, -2.0, 830.0, [(0.0, 0.0, 0.0, 1.05), (15.0, -6.0, -18.0, 1.2), (-20.0, 8.0, -28.0, 1.1)], 62.0, 54.0, -0.15),
        (-940.0, -18.0, 870.0, [(0.0, 0.0, 0.0, 0.95), (-16.0, 5.0, -15.0, 1.1), (20.0, -10.0, -26.0, 1.2)], 54.0, 64.0, 0.16),
        (-1060.0, -34.0, 820.0, [(0.0, 0.0, 0.0, 1.05), (-14.0, -6.0, -20.0, 1.15)], 60.0, 55.0, -0.12),
    ]
    for cx, cy, cz, subs, sl, sr, lean in tooth_specs:
        th = asymmetric_tooth(Xw, Yw, cx, cy, cz, subs, slope_l=sl, slope_r=sr, slope_f=52.0, slope_b=58.0, lean_x=lean)
        H = smooth_max(H, th, k=10.0)

    # Final rocky spur at X = -1430 m (700 m) falling to 300 m near left edge
    spur_h = asymmetric_tooth(
        Xw, Yw, -1430.0, -100.0, 700.0,
        [(0.0, 0.0, 0.0, 0.95), (-22.0, -10.0, -35.0, 1.05), (18.0, 8.0, -28.0, 1.1)],
        slope_l=54.0, slope_r=50.0, slope_f=48.0, slope_b=54.0, lean_x=-0.10
    )
    H = smooth_max(H, spur_h, k=14.0)

    # Forward lower rocky rib in front of main pyramid at X = -200 m, height 350 m
    fwd_rib_pts = [
        (-160.0, -450.0, 410.0),
        (-200.0, -660.0, 350.0),
        (-240.0, -900.0, 140.0),
    ]
    H_fwd_rib = ridge_polyline_height(Xw, Yw, fwd_rib_pts, slope_left_deg=54.0, slope_right_deg=38.0, concavity=0.18)
    H = smooth_max(H, H_fwd_rib, k=18.0)

    H = np.maximum(H, 0.0)

    # ------------------------------------------------------------------
    # 3. Medium Structure:
    #    - 5 Vertical Rock Ribs on Right Face (90 m apart, 25-40 m wide, 15-25 m proud)
    #    - Two Snow Couloirs (30 m wide) at X = 0 and X = +450 m
    #    - Dark Gully right of lower rocky rib
    #    - Stepped Cliff Bands (20-40 m tall) at 400-600 m on front buttress
    # ------------------------------------------------------------------
    rib_xs = [250.0, 340.0, 430.0, 520.0, 610.0]
    rib_gully_mask = np.zeros_like(H)
    for idx, rx0 in enumerate(rib_xs):
        # Ribs fan slightly down the fall line from summit/right ridge toward -Y/+X
        rx_line = rx0 + (160.0 - Y) * (0.12 + 0.04 * idx)
        rib_w = 16.0 + 3.0 * (idx % 3)  # half-width ~16-22 m -> 32-44 m wide
        dist_rib = np.abs(X - rx_line)
        rib_prof = np.exp(-(dist_rib / rib_w) ** 2)

        y_mask = smoothstep(-520.0, -280.0, Y) * smoothstep(200.0, 80.0, Y)
        h_mask = smoothstep(460.0, 540.0, H) * smoothstep(1060.0, 960.0, H)
        H += (20.0 + 4.0 * (idx % 2)) * rib_prof * y_mask * h_mask

        # Gullies between the 5 ribs
        if idx < len(rib_xs) - 1:
            gx_line = rx_line + 45.0
            dist_g = np.abs(X - gx_line)
            g_prof = np.exp(-(dist_g / 15.0) ** 2) * y_mask * h_mask
            H -= 16.0 * g_prof
            rib_gully_mask = np.maximum(rib_gully_mask, g_prof)

    # Two snow couloirs, 30 m wide, running down the front face at X = 0 and X = +450 m
    couloir_mask = np.zeros_like(H)
    for cx0, c_depth in [(0.0, 24.0), (450.0, 26.0)]:
        meander = (fbm_2d(Y / 280.0 + cx0 * 0.01, np.zeros_like(Y), perm3, octaves=2) - 0.5) * 18.0
        cx_line = cx0 + meander + (Y * 0.04)
        d_c = np.abs(X - cx_line)
        c_prof = np.exp(-(d_c / 15.0) ** 2)
        c_y = smoothstep(-820.0, -520.0, Y) * smoothstep(160.0, 20.0, Y)
        c_h = smoothstep(180.0, 300.0, H) * smoothstep(980.0, 840.0, H)
        c_val = c_prof * c_y * c_h
        H -= c_depth * c_val
        couloir_mask = np.maximum(couloir_mask, c_val)

    # Dark gully on the right side of the lower rocky rib (X ~ -95, Y in [-850, -380])
    gully_dist = np.abs(X - (-95.0 + (Y + 600.0) * 0.08))
    gully_prof = np.exp(-(gully_dist / 24.0) ** 2)
    gully_y = smoothstep(-880.0, -700.0, Y) * smoothstep(-320.0, -460.0, Y)
    gully_mask = gully_prof * gully_y
    H -= 30.0 * gully_mask

    # Stepped cliff bands (20-40 m tall) at 400-600 m strictly on the lower front buttress
    buttress_x = smoothstep(-480.0, -280.0, X) * smoothstep(520.0, 320.0, X)
    buttress_y = smoothstep(-860.0, -640.0, Y) * smoothstep(-160.0, -340.0, Y)
    buttress_h = smoothstep(370.0, 420.0, H) * smoothstep(610.0, 560.0, H)
    buttress_mask = buttress_x * buttress_y * buttress_h

    step_h = 32.0
    ledge_warp = (fbm_2d(X / 260.0 + 1.3, Y / 260.0 + 4.7, perm2, octaves=3) - 0.5) * 14.0
    phase = (H + ledge_warp) / step_h
    p_floor = np.floor(phase)
    p_frac = phase - p_floor
    # Flat snow ledge for 0..0.44, steep rock cliff for 0.44..0.88
    step_curve = smoothstep(0.42, 0.86, p_frac)
    H_terraced = (p_floor + step_curve) * step_h - ledge_warp
    H = H * (1.0 - 0.85 * buttress_mask) + H_terraced * (0.85 * buttress_mask)

    # ------------------------------------------------------------------
    # 4. Fine Relief: Ridged Multifractal Noise (strong on steep rock, minimal on snow)
    # ------------------------------------------------------------------
    dH_dy = np.gradient(H, y, axis=0)
    dH_dx = np.gradient(H, x, axis=1)
    prelim_slope = np.degrees(np.arctan(np.sqrt(dH_dx * dH_dx + dH_dy * dH_dy)))

    tooth_zone = (
        smoothstep(-1520.0, -1380.0, X)
        * smoothstep(-560.0, -660.0, X)
        * np.exp(-((Y + 20.0) / 150.0) ** 2)
    )

    rock_roughness = smoothstep(42.0, 54.0, prelim_slope)
    rock_roughness = np.clip(rock_roughness + 0.75 * tooth_zone, 0.0, 1.15)

    ridged_med = ridged_fbm_2d(X / 140.0 + 2.3, Y / 140.0 + 7.1, perm1, octaves=4)
    ridged_fine = ridged_fbm_2d(X / 38.0 + 9.2, Y / 38.0 + 3.4, perm3, octaves=4)
    gentle_roll = fbm_2d(X / 320.0 + 4.0, Y / 320.0 + 6.0, perm2, octaves=3) - 0.5

    H += (ridged_med - 0.35) * 22.0 * rock_roughness
    H += (ridged_fine - 0.35) * 8.0 * rock_roughness
    H += gentle_roll * 12.0 * smoothstep(320.0, 100.0, H)

    # ------------------------------------------------------------------
    # 5. Smooth Outer 400 m Falloff to 0 m (Irregular Outline, No Steep Wall)
    #    + Subtle 3% Skirt Below Z = 0 on the Very Outer Rim
    # ------------------------------------------------------------------
    nx_norm = X / (width * 0.5)
    ny_norm = Y / (depth * 0.5)
    r_ellip = np.sqrt(nx_norm * nx_norm + ny_norm * ny_norm)
    outline_noise = (fbm_2d(X / 620.0 + 4.2, Y / 620.0 + 1.9, perm2, octaves=3) - 0.5) * 0.18
    r_org = r_ellip + outline_noise

    # Gentle falloff over the outer ~400 m so height reaches 0 smoothly without a steep ring
    rim_fade = 1.0 - smoothstep(0.76, 0.98, r_org)
    H = np.maximum(H, 0.0) * rim_fade

    # Normalize peak height to 1100 m
    peak_val = np.max(H)
    if peak_val > 1e-3:
        H *= (max_relief / peak_val)

    # 3% skirt dipping below z = 0 only on the outermost boundary ring
    r_box = np.maximum(np.abs(nx_norm), np.abs(ny_norm))
    skirt_depth = 0.03 * max_relief
    skirt = -skirt_depth * smoothstep(0.97, 1.00, r_box)
    H = H + skirt

    aux = {
        "x": x,
        "y": y,
        "couloir_mask": couloir_mask,
        "gully_mask": gully_mask,
        "rib_gully_mask": rib_gully_mask,
        "buttress_mask": buttress_mask,
        "tooth_zone": tooth_zone,
        "perm1": perm1,
        "perm2": perm2,
        "perm3": perm3,
    }
    return X, Y, H, aux


# ---------------------------------------------------------------------------
# Vertex Colour Baking (Slope-Driven, Pure NumPy)
# ---------------------------------------------------------------------------

def bake_vertex_colors(X, Y, H, aux):
    """
    Paint strictly by slope (not height):
      - Rock > 45 deg: #6e6862 lit, #4a4642 shaded, #3a3734 in deep gullies
      - Snow < 40 deg: #f3f5f9 lit, #b8c2d6 shaded (slight blue tint away from upper-left light)
      - Blend over 40-45 deg with 20-50 m vertex noise for broken natural boundary.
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

    # Local concavity (Laplacian) for hollow shading
    d2_dx2 = np.gradient(dH_dx, x, axis=1)
    d2_dy2 = np.gradient(dH_dy, y, axis=0)
    laplacian = d2_dx2 + d2_dy2
    concavity = np.clip(laplacian * 14.0, -1.0, 1.0)
    hollow = np.clip(concavity, 0.0, 1.0)
    convex = np.clip(-concavity, 0.0, 1.0)

    # Upper-left-front light direction
    light_dir = np.array([-0.55, -0.45, 0.70], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)
    ndotl = np.clip(nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2], 0.0, 1.0)
    lit_factor = smoothstep(0.05, 0.85, ndotl * 0.85 + 0.15 - 0.22 * hollow)

    # 20-50 m vertex noise to break up the 40-45 deg snow/rock boundary
    n_40m = fbm_2d(X / 42.0 + 1.2, Y / 42.0 + 3.7, aux["perm1"], octaves=4)
    n_20m = fbm_2d(X / 20.0 + 5.5, Y / 20.0 + 2.1, aux["perm3"], octaves=3)
    n_var = fbm_2d(X / 160.0 + 7.8, Y / 160.0 + 0.9, aux["perm2"], octaves=3)

    # Slope threshold centered at 42.5 deg (snow < 40, rock > 45)
    noisy_slope = slope_deg + (n_40m - 0.5) * 6.5 + (n_20m - 0.5) * 3.5
    # Wind-scoured convex crests & teeth show slightly more rock
    noisy_slope += 4.5 * convex + 5.0 * aux["tooth_zone"]
    # Couloirs & thin streaks in rib gullies hold snow
    noisy_slope -= 14.0 * aux["couloir_mask"]
    # Dark gully right of lower rib stays dark rock
    noisy_slope += 14.0 * aux["gully_mask"]

    # Smooth blend over 40-45 deg
    snow_mask = 1.0 - smoothstep(40.0, 45.0, noisy_slope)

    # Flat ledges in the stepped cliff band zone hold snow
    ledge_snow = smoothstep(35.0, 24.0, slope_deg) * aux["buttress_mask"]
    snow_mask = np.clip(np.maximum(snow_mask, ledge_snow), 0.0, 1.0)

    # Thin snow streaks in the very bottoms of the rib gullies
    streak_noise = smoothstep(0.52, 0.72, n_20m)
    rib_snow_streak = aux["rib_gully_mask"] * streak_noise * 0.75
    snow_mask = np.clip(np.maximum(snow_mask, rib_snow_streak), 0.0, 1.0)

    # Ensure the outermost skirt at z <= 0 stays snow-coloured (never dark)
    snow_mask = np.where(H <= 1.0, 1.0, snow_mask)

    # Palette in linear RGB
    snow_lit = hex_to_linear_rgb("#f3f5f9")
    snow_shaded = hex_to_linear_rgb("#b8c2d6")
    snow_hollow_tint = np.array([0.86, 0.92, 1.05], dtype=np.float32)

    rock_lit = hex_to_linear_rgb("#6e6862")
    rock_shaded = hex_to_linear_rgb("#4a4642")
    rock_gully = hex_to_linear_rgb("#3a3734")

    # Snow colour with slight blue tint away from upper-left light & in hollows
    away_from_light = np.clip(1.0 - lit_factor, 0.0, 1.0)
    s_t = lit_factor[..., None]
    snow_col = snow_shaded * (1.0 - s_t) + snow_lit * s_t
    cool_strength = np.clip(0.32 * hollow + 0.22 * away_from_light, 0.0, 0.60)[..., None]
    snow_col = snow_col * (1.0 - cool_strength + cool_strength * snow_hollow_tint)
    snow_col *= (0.97 + 0.05 * n_20m[..., None])

    # Rock colour with deep gully darkening & subtle mineral variation
    r_t = lit_factor[..., None]
    rock_col = rock_shaded * (1.0 - r_t) + rock_lit * r_t
    gully_dark = np.clip(
        0.55 * hollow + 0.75 * aux["gully_mask"] + 0.75 * aux["rib_gully_mask"],
        0.0,
        1.0,
    )[..., None]
    rock_col = rock_col * (1.0 - gully_dark) + rock_gully * gully_dark

    cool_rock = np.array([0.95, 0.97, 1.03], dtype=np.float32)
    warm_rock = np.array([1.03, 1.00, 0.96], dtype=np.float32)
    var_t = n_var[..., None]
    rock_col *= (cool_rock * (1.0 - var_t) + warm_rock * var_t)
    rock_col *= (0.88 + 0.24 * n_20m[..., None])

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
