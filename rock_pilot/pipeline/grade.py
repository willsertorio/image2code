#!/usr/bin/env python3
"""Colour-grade plan-view rock albedo toward the stone in photo.png."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, median_filter


def rgb_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image to float32 CIELAB (L in 0..100, a/b centered at 0)."""
    rgb_f32 = rgb_u8.astype(np.float32) / 255.0
    return cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2LAB)


def lab_to_rgb(lab_f32: np.ndarray) -> np.ndarray:
    """Convert float32 CIELAB image back to uint8 RGB."""
    lab_clean = lab_f32.astype(np.float32).copy()
    lab_clean[:, :, 0] = np.clip(lab_clean[:, :, 0], 0.0, 100.0)
    rgb_f32 = cv2.cvtColor(lab_clean, cv2.COLOR_LAB2RGB)
    return np.clip(np.round(rgb_f32 * 255.0), 0, 255).astype(np.uint8)


def find_photo_rock_mask(photo_rgb: np.ndarray) -> np.ndarray:
    """Segment rock pixels in the ground-level photograph using skyline and HSV rules."""
    orig_h, orig_w = photo_rgb.shape[:2]
    max_dim = 1024
    scale = min(1.0, max_dim / float(max(orig_h, orig_w)))
    work_w = max(1, int(round(orig_w * scale)))
    work_h = max(1, int(round(orig_h * scale)))

    if scale < 1.0:
        work_rgb = cv2.resize(photo_rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work_rgb = photo_rgb

    rgb_f32 = work_rgb.astype(np.float32) / 255.0

    # 1. Skyline per column: first row where smoothed luminance drops clearly below sky's,
    #    or where the downward vertical gradient is strongest
    lum = (
        0.299 * rgb_f32[:, :, 0]
        + 0.587 * rgb_f32[:, :, 1]
        + 0.114 * rgb_f32[:, :, 2]
    )
    sigma = max(2.0, 0.008 * work_h)
    lum_smooth = cv2.GaussianBlur(lum, (0, 0), sigmaX=sigma, sigmaY=sigma)

    top_rows = max(3, int(round(0.05 * work_h)))
    max_sky_row = max(top_rows + 1, int(round(0.85 * work_h)))
    sky_lum = np.median(lum_smooth[:top_rows, :], axis=0)
    drop_thresh = np.maximum(0.10, 0.18 * sky_lum)

    dropped = lum_smooth[top_rows:max_sky_row, :] < (
        sky_lum[None, :] - drop_thresh[None, :]
    )
    has_drop = np.any(dropped, axis=0)
    y_drop = top_rows + np.argmax(dropped, axis=0)

    dy = cv2.Sobel(lum_smooth, cv2.CV_32F, 0, 1, ksize=5)
    y_grad = top_rows + np.argmax(-dy[top_rows:max_sky_row, :], axis=0)

    skyline = np.where(has_drop, y_drop, y_grad).astype(np.float32)
    med_k = max(3, int(round(0.13 * work_w)) | 1)
    skyline = median_filter(skyline, size=med_k, mode="nearest")

    yy = np.arange(work_h, dtype=np.float32)[:, None]
    below_skyline = yy >= (skyline[None, :] + 0.02 * work_h)

    # 2. HSV rock selection (H in 0..360 deg, S and V in 0..1)
    hsv = cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2HSV)
    H = hsv[:, :, 0]
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]

    in_rock_hsv = (
        (H >= 8.0)
        & (H <= 50.0)
        & (S >= 0.12)
        & (S <= 0.75)
        & (V >= 0.12)
        & (V <= 0.92)
    )

    # Exclude water (bluish or grey with S < 0.10 in bottom quarter)
    bottom_quarter = yy >= (0.75 * work_h)
    is_bluish = (H >= 170.0) & (H <= 265.0) & (S >= 0.08)
    is_water = is_bluish | (bottom_quarter & (S < 0.10))

    # Exclude lighthouse white wall and saturated reds
    is_white_wall = (V > 0.80) & (S < 0.25)
    is_sat_red = ((H < 8.0) | (H > 345.0)) & (S > 0.50)
    is_lighthouse = is_white_wall | is_sat_red

    rock = below_skyline & in_rock_hsv & (~is_water) & (~is_lighthouse)

    # Clean with a 5 px opening
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    rock_final = cv2.morphologyEx(rock.astype(np.uint8), cv2.MORPH_OPEN, k_open) > 0

    if scale < 1.0:
        rock_full = (
            cv2.resize(
                rock_final.astype(np.uint8),
                (orig_w, orig_h),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
    else:
        rock_full = rock_final

    return rock_full


def save_photo_mask_viz(photo_rgb: np.ndarray, mask: np.ndarray, out_path: Path) -> None:
    """Save diagnostic visualization of kept rock pixels in photo.png."""
    h, w = photo_rgb.shape[:2]
    gray = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2GRAY)
    dim_bg = np.stack(
        [
            (gray * 0.22).astype(np.uint8),
            (gray * 0.24).astype(np.uint8),
            (gray * 0.30).astype(np.uint8),
        ],
        axis=-1,
    )
    vis = np.where(mask[:, :, None], photo_rgb, dim_bg)

    mask_u8 = mask.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edge = (cv2.dilate(mask_u8, k) - cv2.erode(mask_u8, k)) > 0
    vis[edge] = np.array([80, 240, 140], dtype=np.uint8)

    max_dim = 1280
    if max(h, w) > max_dim:
        s = max_dim / float(max(h, w))
        vis = cv2.resize(
            vis, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA
        )
    Image.fromarray(vis).save(out_path, quality=92)


def map_lightness(
    L: np.ndarray,
    mask: np.ndarray,
    target_mean: float = 58.0,
    lo_bound: float = 18.0,
    hi_bound: float = 82.0,
) -> np.ndarray:
    """Match L mean to target_mean and compress 1st..99th percentiles into lo..hi."""
    vals = L[mask].astype(np.float64)
    orig_mean = float(np.mean(vals))
    L_shift = L.astype(np.float64) + (target_mean - orig_mean)
    vals_shift = L_shift[mask]
    p1, p99 = np.percentile(vals_shift, [1.0, 99.0])

    if p1 >= lo_bound and p99 <= hi_bound:
        return np.clip(L_shift, 0.0, 100.0).astype(np.float32)

    lo_target = max(lo_bound, min(float(p1), target_mean - 10.0))
    hi_target = min(hi_bound, max(float(p99), target_mean + 10.0))
    span_in = max(float(p99 - p1), 1e-6)
    span_out = max(hi_target - lo_target, 1e-6)

    u_all = (L_shift - float(p1)) / span_in
    u_mask = u_all[mask]

    def apply_curve(u: np.ndarray, gamma: float) -> np.ndarray:
        out = np.empty_like(u, dtype=np.float64)
        in_range = (u >= 0.0) & (u <= 1.0)
        below = u < 0.0
        above = u > 1.0
        out[in_range] = lo_target + span_out * np.power(u[in_range], gamma)
        out[below] = lo_target + u[below] * span_out
        out[above] = hi_target + (u[above] - 1.0) * span_out
        return np.clip(out, 0.0, 100.0)

    g_lo, g_hi = 0.2, 5.0
    m_lo = float(np.mean(apply_curve(u_mask, g_lo)))
    m_hi = float(np.mean(apply_curve(u_mask, g_hi)))
    if target_mean >= m_lo:
        gamma = g_lo
    elif target_mean <= m_hi:
        gamma = g_hi
    else:
        for _ in range(40):
            g_mid = 0.5 * (g_lo + g_hi)
            m_mid = float(np.mean(apply_curve(u_mask, g_mid)))
            if m_mid > target_mean:
                g_lo = g_mid
            else:
                g_hi = g_mid
        gamma = 0.5 * (g_lo + g_hi)

    return apply_curve(u_all, gamma).astype(np.float32)


def make_fbm_noise(height: int, width: int, size_m: float, seed: int = 42) -> np.ndarray:
    """Generate smooth multi-octave zero-mean unit-std spatial noise scaled in metres."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((height, width), dtype=np.float32)
    w_sum = 0.0
    aspect = width / float(max(height, 1))
    for i, wl_m in enumerate((3.0, 1.4, 0.6, 0.25)):
        weight = 0.5**i
        gh = min(height, max(4, int(round(size_m / wl_m))))
        gw = min(width, max(4, int(round((size_m * aspect) / wl_m))))
        grid = rng.standard_normal((gh, gw)).astype(np.float32)
        acc += weight * cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC)
        w_sum += weight
    acc /= max(w_sum, 1e-6)
    std = float(np.std(acc))
    if std > 1e-6:
        acc = (acc - float(np.mean(acc))) / std
    return acc


def save_before_after_preview(
    before_rgb: np.ndarray, after_rgb: np.ndarray, out_path: Path, target_h: int = 1024
) -> None:
    """Save side-by-side before | after preview with exact height target_h."""
    h, w = before_rgb.shape[:2]
    target_w = max(1, int(round(w * (target_h / float(h)))))
    interp = cv2.INTER_AREA if target_h < h else cv2.INTER_CUBIC
    left = cv2.resize(before_rgb, (target_w, target_h), interpolation=interp)
    right = cv2.resize(after_rgb, (target_w, target_h), interpolation=interp)
    preview = np.concatenate([left, right], axis=1)
    Image.fromarray(preview).save(out_path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grade plan-view albedo colours toward the rock in photo.png."
    )
    parser.add_argument("--work", required=True, help="Work folder containing pipeline files.")
    args = parser.parse_args()

    work = Path(args.work)
    if not work.is_dir():
        raise FileNotFoundError(f"Work folder does not exist: {work}")

    photo_path = work / "photo.png"
    albedo_path = work / "albedo.png"
    mask_path = work / "mask.png"
    height_path = work / "height.npy"
    meta_path = work / "meta.json"

    for p in (photo_path, albedo_path, mask_path, height_path, meta_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required input file not found: {p}")

    print(f"Loading inputs from {work} ...")
    photo_rgb = np.asarray(Image.open(photo_path).convert("RGB"), dtype=np.uint8)
    albedo_rgb = np.asarray(Image.open(albedo_path).convert("RGB"), dtype=np.uint8)
    mask_u8 = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    height_raw = np.load(height_path).astype(np.float32)

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    if "size_m" not in meta or "water_z" not in meta:
        raise KeyError("meta.json must contain 'size_m' and 'water_z'")
    size_m = float(meta["size_m"])
    water_z = float(meta["water_z"])

    alb_h, alb_w = albedo_rgb.shape[:2]
    if mask_u8.shape[:2] != (alb_h, alb_w):
        mask_u8 = cv2.resize(mask_u8, (alb_w, alb_h), interpolation=cv2.INTER_LINEAR)
    rock_mask = mask_u8 >= 128
    if not np.any(rock_mask):
        raise RuntimeError("mask.png contains no rock pixels.")

    if height_raw.ndim != 2:
        raise ValueError(f"height.npy must be 2D, got shape {height_raw.shape}")
    if not np.all(np.isfinite(height_raw)):
        raise ValueError("height.npy contains non-finite values.")
    if height_raw.shape != (alb_h, alb_w):
        height = cv2.resize(height_raw, (alb_w, alb_h), interpolation=cv2.INTER_LINEAR)
    else:
        height = height_raw

    # Step 1: Segment rock pixels in photo.png
    print("Detecting rock pixels in photo.png ...")
    photo_rock_mask = find_photo_rock_mask(photo_rgb)
    kept_share = float(np.mean(photo_rock_mask)) * 100.0
    print(f"Photo rock mask kept: {kept_share:.1f}% of pixels")
    save_photo_mask_viz(photo_rgb, photo_rock_mask, work / "grade_photo_mask.jpg")
    if kept_share < 15.0:
        print(
            f"ERROR: Photo rock mask kept only {kept_share:.1f}% of pixels (minimum 15.0%).",
            file=sys.stderr,
        )
        sys.exit(1)

    # Step 2: CIELAB statistics and Reinhard a,b transfer (35% cast removal, 100% blend) + L mapping
    photo_lab = rgb_to_lab(photo_rgb)
    photo_L = photo_lab[:, :, 0][photo_rock_mask]
    photo_a = photo_lab[:, :, 1][photo_rock_mask]
    photo_b = photo_lab[:, :, 2][photo_rock_mask]

    photo_L_mean = float(np.mean(photo_L))
    photo_a_mean = float(np.mean(photo_a))
    photo_b_mean = float(np.mean(photo_b))
    photo_a_std = float(np.std(photo_a))
    photo_b_std = float(np.std(photo_b))
    print(
        f"Photo rock mean Lab: L={photo_L_mean:.2f}, a={photo_a_mean:.2f}, b={photo_b_mean:.2f} "
        f"(std a={photo_a_std:.2f}, b={photo_b_std:.2f})"
    )

    # Remove 35% of mean shift from neutral (0, 0), keep spread
    target_a_mean = photo_a_mean * 0.65
    target_b_mean = photo_b_mean * 0.65
    target_a_std = photo_a_std
    target_b_std = photo_b_std

    albedo_lab = rgb_to_lab(albedo_rgb)
    L_orig = albedo_lab[:, :, 0].copy()
    a_orig = albedo_lab[:, :, 1].copy()
    b_orig = albedo_lab[:, :, 2].copy()

    before_L_mean = float(np.mean(L_orig[rock_mask]))
    before_a_mean = float(np.mean(a_orig[rock_mask]))
    before_b_mean = float(np.mean(b_orig[rock_mask]))
    print(
        f"Albedo mean Lab before: L={before_L_mean:.2f}, a={before_a_mean:.2f}, b={before_b_mean:.2f}"
    )

    alb_a_std = float(np.std(a_orig[rock_mask]))
    alb_b_std = float(np.std(b_orig[rock_mask]))
    scale_a = min(4.0, target_a_std / max(alb_a_std, 1e-6))
    scale_b = min(4.0, target_b_std / max(alb_b_std, 1e-6))

    a_new = (a_orig - before_a_mean) * scale_a + target_a_mean
    b_new = (b_orig - before_b_mean) * scale_b + target_b_mean

    # Ensure mean b rose by at least 4.0 and mean a by at least 1.5 compared to input
    min_da = 1.5
    min_db = 4.0
    delta_a = float(np.mean(a_new[rock_mask])) - before_a_mean
    delta_b = float(np.mean(b_new[rock_mask])) - before_b_mean

    if delta_a >= min_da and delta_b >= min_db:
        shift_factor = 1.0
    else:
        if delta_a > 1e-3 and delta_b > 1e-3:
            req_factor = max(min_da / delta_a, min_db / delta_b)
            if req_factor <= 4.0:
                shift_factor = req_factor
                new_da = delta_a * shift_factor
                new_db = delta_b * shift_factor
            else:
                new_da = max(delta_a, min_da)
                new_db = max(delta_b, min_db)
                shift_factor = float(np.hypot(new_da, new_db) / np.hypot(delta_a, delta_b))
        else:
            new_da = max(delta_a, min_da)
            new_db = max(delta_b, min_db)
            denom = max(float(np.hypot(delta_a, delta_b)), 1e-3)
            shift_factor = float(np.hypot(new_da, new_db) / denom)
        a_new = a_new + (new_da - delta_a)
        b_new = b_new + (new_db - delta_b)

    final_da = float(np.mean(a_new[rock_mask])) - before_a_mean
    final_db = float(np.mean(b_new[rock_mask])) - before_b_mean
    print(
        f"a,b transfer shift factor: {shift_factor:.2f} "
        f"(delta_a={final_da:+.2f}, delta_b={final_db:+.2f})"
    )
    assert final_db >= min_db - 1e-4, f"Expected mean b rise >= {min_db}, got {final_db:.2f}"
    assert final_da >= min_da - 1e-4, f"Expected mean a rise >= {min_da}, got {final_da:.2f}"

    L_new = map_lightness(L_orig, rock_mask, target_mean=58.0, lo_bound=18.0, hi_bound=82.0)

    # Step 3: Height- and waterline-driven local variation
    print("Applying height and waterline variation ...")
    h_rock = height[rock_mask]
    h_p70 = float(np.percentile(h_rock, 70.0))
    h_p95 = float(np.percentile(h_rock, 95.0))
    h_above_water = height - water_z

    noise_wet = make_fbm_noise(alb_h, alb_w, size_m=size_m, seed=42)
    noise_top = make_fbm_noise(alb_h, alb_w, size_m=size_m, seed=137)

    # Wet / dark lichen band below ~1.2 m above water, edge broken by noise
    band_top = 1.2 * np.clip(1.0 + 0.35 * noise_wet, 0.45, 1.75)
    wet_t = np.clip(1.0 - h_above_water / band_top, 0.0, 1.0)
    wet_w = wet_t * wet_t * (3.0 - 2.0 * wet_t)

    # Dry tops above 70th height percentile: lighten by +4 L and reduce saturation slightly
    top_span = max(h_p95 - h_p70, 0.25)
    top_t = np.clip((height + 0.15 * top_span * noise_top - h_p70) / top_span, 0.0, 1.0)
    top_w = (top_t * top_t * (3.0 - 2.0 * top_t)) * (1.0 - wet_w)

    L_new = L_new + 4.0 * top_w
    a_new = a_new * (1.0 - 0.16 * top_w)
    b_new = b_new * (1.0 - 0.10 * top_w)

    # Darken progressively to -22 L at waterline (clamped so L never goes under 10)
    L_new = np.maximum(L_new - 22.0 * wet_w, np.minimum(L_new, 10.0))
    brown_mix = 0.45 * wet_w
    a_new = a_new * (1.0 - brown_mix) + 3.5 * brown_mix
    b_new = b_new * (1.0 - brown_mix) + 8.0 * brown_mix

    # Step 4: Joints stay dark (do not lighten pixels whose original L is below 30)
    protect_t = np.clip((35.0 - L_orig) / 5.0, 0.0, 1.0)
    protect_w = protect_t * protect_t * (3.0 - 2.0 * protect_t)
    L_new = np.minimum(L_new, L_orig) * protect_w + L_new * (1.0 - protect_w)
    L_new = np.clip(L_new, 0.0, 100.0)

    after_L_mean = float(np.mean(L_new[rock_mask]))
    after_a_mean = float(np.mean(a_new[rock_mask]))
    after_b_mean = float(np.mean(b_new[rock_mask]))
    p1_after, p99_after = np.percentile(L_new[rock_mask], [1.0, 99.0])
    print(
        f"Albedo mean Lab after:  L={after_L_mean:.2f}, a={after_a_mean:.2f}, b={after_b_mean:.2f} "
        f"(L p1..p99={p1_after:.1f}..{p99_after:.1f})"
    )

    graded_lab = np.stack([L_new, a_new, b_new], axis=-1).astype(np.float32)
    graded_rgb = lab_to_rgb(graded_lab)

    # Step 5: Edge extension outside the mask so mip-mapping does not bleed
    if not np.all(rock_mask):
        print("Extending graded colours outside mask ...")
        _, indices = distance_transform_edt(~rock_mask, return_indices=True)
        graded_rgb = graded_rgb[indices[0], indices[1]]

    out_albedo = work / "albedo_graded.png"
    out_preview = work / "grade_preview.jpg"
    Image.fromarray(graded_rgb).save(out_albedo)
    save_before_after_preview(albedo_rgb, graded_rgb, out_preview, target_h=1024)
    print(f"Saved {out_albedo.name}, {out_preview.name}, and grade_photo_mask.jpg")


if __name__ == "__main__":
    main()
