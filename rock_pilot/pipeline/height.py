#!/usr/bin/env python3
"""Convert a plan-view rock outcrop image (top.png) into albedo, mask, and heightfield."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

try:
    from skimage.feature import peak_local_max as _skimage_peak_local_max
    from skimage.segmentation import watershed as _skimage_watershed

    _HAS_SKIMAGE = True
except ImportError:
    _skimage_peak_local_max = None
    _skimage_watershed = None
    _HAS_SKIMAGE = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate mask, albedo, joints, blocks, and metric heightfield from top.png."
    )
    parser.add_argument("--work", required=True, type=Path, help="Working directory.")
    parser.add_argument(
        "--size-m",
        type=float,
        default=120.0,
        help="Real width in metres covered by the full image frame (default: 120.0).",
    )
    parser.add_argument(
        "--relief-m",
        type=float,
        default=0.0,
        help="Total base relief in metres; 0 uses 0.085 * outcrop width (default: 0).",
    )
    parser.add_argument(
        "--res",
        type=int,
        default=2048,
        help="Side length of the square working grid in pixels (default: 2048).",
    )
    return parser.parse_args()


def radius_ellipse_kernel(radius_m: float, pixel_m: float) -> np.ndarray:
    r_px = max(1, int(round(radius_m / pixel_m)))
    d = 2 * r_px + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    denom = edge1 - edge0
    if abs(denom) < 1e-6:
        return (x >= edge1).astype(np.float32)
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def fractal_noise_2d(
    res: int,
    pixel_m: float,
    wavelengths_m: tuple[float, ...],
    weights: tuple[float, ...],
    seed: int,
    ridged: bool = False,
) -> np.ndarray:
    """Isotropic band-limited multi-octave noise (regular or ridged) normalized to std=1."""
    rng = np.random.default_rng(seed)
    size_m = res * pixel_m
    acc = np.zeros((res, res), dtype=np.float32)

    for wl_m, w in zip(wavelengths_m, weights):
        grid_n = int(np.clip(round(size_m / max(wl_m / 8.0, pixel_m)), 16, res))
        raw = rng.standard_normal((grid_n, grid_n)).astype(np.float32)
        sigma = 1.6 if grid_n < res else max(0.8, (wl_m / 4.0) / pixel_m)
        smooth = cv2.GaussianBlur(raw, (0, 0), sigmaX=sigma)
        if grid_n != res:
            smooth = cv2.resize(smooth, (res, res), interpolation=cv2.INTER_CUBIC)
        smooth -= float(smooth.mean())
        std = float(smooth.std())
        if std > 1e-6:
            smooth /= std
        if ridged:
            smooth = 1.0 - np.abs(smooth)
            smooth -= float(smooth.mean())
            rstd = float(smooth.std())
            if rstd > 1e-6:
                smooth /= rstd
        acc += np.float32(w) * smooth

    acc -= float(acc.mean())
    acc_std = float(acc.std())
    if acc_std > 1e-6:
        acc /= acc_std
    return acc.astype(np.float32)


def load_top_image(work_dir: Path, res: int) -> np.ndarray:
    top_path = work_dir / "top.png"
    if not top_path.is_file():
        alt_path = work_dir / "top.jpg"
        if alt_path.is_file():
            top_path = alt_path
        else:
            raise FileNotFoundError(
                f"Neither {work_dir / 'top.png'} nor {work_dir / 'top.jpg'} exists."
            )

    with Image.open(top_path) as img:
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 0, 255, 255))
            img_rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            img_rgb = img.convert("RGB")
        resized = img_rgb.resize((res, res), Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.uint8)


def load_plan_mask(plan_mask_path: Path, res: int) -> np.ndarray:
    with Image.open(plan_mask_path) as img:
        gray = img.convert("L")
        if gray.size != (res, res):
            gray = gray.resize((res, res), Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.uint8)
    mask = arr >= 128
    if not mask.any():
        raise RuntimeError(
            f"Plan mask {plan_mask_path} has no rock pixels after resampling to {res}x{res}."
        )
    return mask


def load_macro_height(macro_path: Path, res: int) -> np.ndarray:
    macro = np.load(macro_path).astype(np.float32)
    if macro.ndim != 2:
        raise RuntimeError(f"Expected 2D array in {macro_path}, got shape {macro.shape}.")
    if not np.isfinite(macro).all():
        raise RuntimeError(f"Non-finite values found in {macro_path}.")
    if macro.shape != (res, res):
        macro = cv2.resize(macro, (res, res), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    return macro


def detect_magenta(rgb: np.ndarray) -> np.ndarray:
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # Pure magenta, saturated magenta hue, plus anti-aliased fringe where R and B exceed G.
    is_magenta_rgb = (r > 190) & (g < 100) & (b > 190)
    is_magenta_hsv = (h >= 135) & (h <= 165) & (s > 60) & (v > 55)
    is_magenta_fringe = (
        (h >= 132) & (h <= 168) & (s > 45) & (v > 50) & ((r - g) > 25) & ((b - g) > 25)
    )
    return is_magenta_rgb | is_magenta_hsv | is_magenta_fringe


def build_rock_mask(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    magenta = detect_magenta(rgb)
    raw_mask = ~magenta

    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw_mask.astype(np.uint8), connectivity=8
    )
    if num_cc <= 1:
        raise RuntimeError("No rock pixels detected after magenta background removal.")

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_area = int(areas.max())
    min_keep_area = 0.005 * largest_area
    keep_lut = np.zeros(num_cc, dtype=bool)
    keep_lut[1:] = areas >= min_keep_area
    mask = keep_lut[labels]

    # Include magenta regions fully enclosed by rock and smaller than 1% of the outcrop area.
    outcrop_area = int(mask.sum())
    filled_all = ndimage.binary_fill_holes(mask)
    holes = filled_all & (~mask)
    if holes.any():
        num_h, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(
            holes.astype(np.uint8), connectivity=8
        )
        max_hole_area = 0.01 * outcrop_area
        fill_lut = np.zeros(num_h, dtype=bool)
        fill_lut[1:] = h_stats[1:, cv2.CC_STAT_AREA] < max_hole_area
        mask |= fill_lut[h_labels]

    # Erode by 3 px isotropically so no exterior magenta fringe survives.
    mask = ndimage.distance_transform_edt(mask) > 3.0
    if not mask.any():
        raise RuntimeError("Rock mask became empty after 3 px erosion.")

    interior_magenta = mask & magenta
    return mask, interior_magenta


def build_albedo(rgb: np.ndarray, mask: np.ndarray, interior_magenta: np.ndarray) -> np.ndarray:
    res = rgb.shape[0]

    # Inpaint enclosed magenta regions (with a 3 px collar for anti-aliased fringe) from clean rock.
    if interior_magenta.any():
        collar_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        inpaint_interior = (
            cv2.dilate(interior_magenta.astype(np.uint8), collar_kernel) > 0
        ) & mask
        if not (mask & (~inpaint_interior)).any():
            inpaint_interior = interior_magenta.copy()
    else:
        inpaint_interior = np.zeros_like(mask, dtype=bool)

    valid_rock = mask & (~inpaint_interior)
    if not valid_rock.any():
        raise RuntimeError("No non-magenta rock pixels available for albedo inpainting.")

    _, nearest_valid_idx = ndimage.distance_transform_edt(~valid_rock, return_indices=True)
    clean_base = rgb[nearest_valid_idx[0], nearest_valid_idx[1]]

    if inpaint_interior.any():
        max_hole_r = float(ndimage.distance_transform_edt(inpaint_interior).max())
        inpaint_r = max(5, min(25, int(np.ceil(max_hole_r)) + 2))
        rock_clean = cv2.inpaint(
            clean_base,
            (inpaint_interior.astype(np.uint8) * 255),
            inpaintRadius=inpaint_r,
            flags=cv2.INPAINT_TELEA,
        )
        still_mag = mask & detect_magenta(rock_clean)
        if still_mag.any():
            rock_clean[still_mag] = clean_base[still_mag]
    else:
        rock_clean = clean_base.copy()

    # Extend cleaned rock colours outside the mask with a smooth fade.
    if (~mask).any():
        dist_out, nearest_idx = ndimage.distance_transform_edt(~mask, return_indices=True)
        extended = rock_clean[nearest_idx[0], nearest_idx[1]]

        band_px = max(16, int(round(res * 0.015)))
        band_mask = ((dist_out > 0.0) & (dist_out <= band_px)).astype(np.uint8) * 255
        if band_mask.any():
            inpainted = cv2.inpaint(extended, band_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        else:
            inpainted = extended.copy()

        blur_sigma = max(12.0, band_px * 0.8)
        blurred = cv2.GaussianBlur(inpainted.astype(np.float32), (0, 0), sigmaX=blur_sigma)

        t = np.clip((dist_out - 0.5 * band_px) / max(0.5 * band_px, 1.0), 0.0, 1.0)
        t = (t * t * (3.0 - 2.0 * t)).astype(np.float32)

        blended = inpainted.astype(np.float32) * (1.0 - t[:, :, None]) + blurred * t[:, :, None]
        albedo = np.clip(np.round(blended), 0, 255).astype(np.uint8)
        albedo[mask] = rock_clean[mask]
    else:
        albedo = rock_clean.copy()
    return albedo


def estimate_depth_layers(
    albedo: np.ndarray, mask: np.ndarray, res: int, pixel_m: float, outcrop_width_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return broad mound [0, 1] and middle-scale depth band-pass (std 0.18 m inside mask)."""
    import torch
    from transformers import pipeline as hf_pipeline

    depth_in = albedo.copy()
    depth_in[~mask] = (128, 128, 128)
    pil_in = Image.fromarray(depth_in, mode="RGB")

    depth_pipe = hf_pipeline(
        "depth-estimation",
        model="depth-anything/Depth-Anything-V2-Large-hf",
        device="cpu",
    )
    proc = getattr(depth_pipe, "image_processor", None) or getattr(
        depth_pipe, "feature_extractor", None
    )
    if proc is None:
        raise RuntimeError("Depth pipeline exposes neither image_processor nor feature_extractor.")
    proc.size = {"height": 1036, "width": 1036}

    with torch.inference_mode():
        result = depth_pipe(pil_in)

    pred = result["predicted_depth"]
    if isinstance(pred, torch.Tensor):
        depth = pred.detach().cpu().numpy().squeeze().astype(np.float32)
    else:
        depth = np.asarray(pred, dtype=np.float32).squeeze()

    if depth.ndim != 2:
        raise RuntimeError(f"Unexpected predicted_depth shape: {depth.shape}")

    if depth.shape != (res, res):
        depth = cv2.resize(depth, (res, res), interpolation=cv2.INTER_CUBIC)

    vals = depth[mask]
    p_lo, p_hi = np.percentile(vals, [1.0, 99.5])
    if p_hi <= p_lo + 1e-6:
        raise RuntimeError(
            f"Degenerate depth range inside mask: p1={p_lo:.6f}, p99.5={p_hi:.6f}"
        )

    base = np.clip((depth - p_lo) / (p_hi - p_lo), 0.0, 1.0).astype(np.float32)
    base[~mask] = 0.0

    mask_f = mask.astype(np.float32)

    def norm_blur(sigma_px: float) -> np.ndarray:
        num = cv2.GaussianBlur(base * mask_f, (0, 0), sigmaX=sigma_px)
        den = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=sigma_px)
        return np.where(mask & (den > 1e-6), num / np.maximum(den, 1e-6), 0.0).astype(np.float32)

    # Broad mound shape: normalized Gaussian blur of ~4% of outcrop width.
    broad_sigma_px = max(1.0, (0.04 * outcrop_width_m) / pixel_m)
    base_broad = norm_blur(broad_sigma_px)

    # Middle-scale slab rounding/tilt: Gaussian 0.6 m minus Gaussian 5.0 m, normalized to std=0.18 m.
    sigma_lo_px = max(1.0, 0.6 / pixel_m)
    sigma_hi_px = max(sigma_lo_px + 2.0, 5.0 / pixel_m)
    bp_raw = (norm_blur(sigma_lo_px) - norm_blur(sigma_hi_px)).astype(np.float32)
    bp_vals = bp_raw[mask]
    bp_mean = float(bp_vals.mean())
    bp_std = float(bp_vals.std())
    if bp_std > 1e-6:
        depth_mid = np.where(mask, ((bp_raw - bp_mean) / bp_std) * 0.18, 0.0).astype(np.float32)
    else:
        depth_mid = np.zeros_like(base, dtype=np.float32)

    return base_broad, depth_mid


def prepare_shore_fields(
    mask: np.ndarray, pixel_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Precompute mask interior distance, touching-border distance, and shore wander noise."""
    res = mask.shape[0]
    touch_top = bool(mask[:5, :].any())
    touch_bottom = bool(mask[-5:, :].any())
    touch_left = bool(mask[:, :5].any())
    touch_right = bool(mask[:, -5:].any())
    touching_borders: list[str] = []

    ys = np.arange(res, dtype=np.float32)[:, None]
    xs = np.arange(res, dtype=np.float32)[None, :]
    dist_border_m = np.full((res, res), np.float32(1e6), dtype=np.float32)
    if touch_top:
        touching_borders.append("top")
        dist_border_m = np.minimum(dist_border_m, ys * pixel_m)
    if touch_bottom:
        touching_borders.append("bottom")
        dist_border_m = np.minimum(dist_border_m, (res - 1 - ys) * pixel_m)
    if touch_left:
        touching_borders.append("left")
        dist_border_m = np.minimum(dist_border_m, xs * pixel_m)
    if touch_right:
        touching_borders.append("right")
        dist_border_m = np.minimum(dist_border_m, (res - 1 - xs) * pixel_m)

    padded = np.pad(mask, 1, mode="constant", constant_values=True)
    if touch_top:
        padded[0, :] = False
    if touch_bottom:
        padded[-1, :] = False
    if touch_left:
        padded[:, 0] = False
    if touch_right:
        padded[:, -1] = False
    dist_in_px = ndimage.distance_transform_edt(padded)[1:-1, 1:-1].astype(np.float32)
    dist_in_m = np.maximum(dist_in_px - 1.0, 0.0) * pixel_m

    shore_noise = fractal_noise_2d(
        res=res,
        pixel_m=pixel_m,
        wavelengths_m=(15.0, 8.5, 5.0, 3.0),
        weights=(1.0, 0.70, 0.45, 0.25),
        seed=501,
        ridged=False,
    )
    return dist_in_m, dist_border_m, shore_noise, touching_borders


def compute_shore_geometry(
    mask: np.ndarray,
    dist_in_m: np.ndarray,
    dist_border_m: np.ndarray,
    shore_noise: np.ndarray,
    touching_borders: list[str],
    size_m: float,
    outcrop_width_m: float,
    shore_band_frac: float = 0.06,
) -> dict[str, np.ndarray]:
    """Compute shore profile reaching >= +0.5 m within 3 m of the outline, with 6% shore band."""
    shore_scale = shore_band_frac / 0.06
    shore_band_m = shore_band_frac * outcrop_width_m
    border_band_m = shore_band_frac * size_m

    t_outline = smoothstep(shore_band_m, 0.0, dist_in_m)
    t_border = (
        smoothstep(border_band_m, 0.0, dist_border_m)
        if touching_borders
        else np.zeros_like(t_outline)
    )
    shore_band_t = np.where(mask, np.maximum(t_outline, t_border), 0.0).astype(np.float32)
    in_shore_band = mask & ((dist_in_m <= shore_band_m) | (dist_border_m <= border_band_m))

    max_dist_m = float(dist_in_m[mask].max())
    if max_dist_m <= 1e-6:
        zeros = np.zeros_like(dist_in_m, dtype=np.float32)
        return {
            "shore": zeros,
            "rim_rise": zeros,
            "underwater_z": np.full_like(zeros, -1.5),
            "shore_band_t": shore_band_t,
            "in_shore_band": in_shore_band,
            "edge_drop_m": np.float32(0.35),
        }

    # Moderate wandering waterline scaled with shore_scale.
    wander_m = np.clip(shore_noise, -1.8, 1.8) * np.float32(0.55 * shore_scale)
    recess_m = np.full(
        dist_in_m.shape,
        np.float32(min(0.45 * shore_scale, 0.025 * outcrop_width_m)),
        dtype=np.float32,
    )
    if touching_borders:
        border_recess = np.float32(0.35 * border_band_m) * smoothstep(
            1.5 * border_band_m, 0.0, dist_border_m
        )
        recess_m = np.maximum(recess_m, border_recess)

    eff_dist_m = dist_in_m + wander_m - recess_m

    # Fast coastal shoulder so the shore profile reaches >= +0.5 m within 3 m of the outline.
    above_d = np.maximum(eff_dist_m, 0.0)
    rim_rise = (0.70 * smoothstep(0.0, 2.1, above_d)).astype(np.float32)
    rim_rise[~mask] = 0.0

    # Broad dome ramp above water.
    edge_rel = min((0.22 * outcrop_width_m) / max_dist_m, 0.65)
    s = smoothstep(0.0, max(edge_rel, 1e-4), above_d / max_dist_m)
    shore = np.power(s, 0.75).astype(np.float32)
    shore[~mask] = 0.0

    # Smooth underwater slope where eff_dist_m < 0.
    underwater_z = (-1.5 * smoothstep(0.0, -2.5, eff_dist_m)).astype(np.float32)
    underwater_z[~mask] = -1.5

    edge_drop_m = np.float32(np.clip(0.38 * shore_scale, 0.12, 1.20))
    return {
        "shore": shore,
        "rim_rise": rim_rise,
        "underwater_z": underwater_z,
        "shore_band_t": shore_band_t,
        "in_shore_band": in_shore_band,
        "edge_drop_m": edge_drop_m,
    }


def build_sheeting_steps(
    base_broad: np.ndarray,
    shore: np.ndarray,
    mask: np.ndarray,
    pixel_m: float,
) -> tuple[np.ndarray, int, float]:
    """Build 3 to 5 wandering granite sheeting/exfoliation terrace risers."""
    res = base_broad.shape[0]
    rng = np.random.default_rng(303)
    n_steps = int(rng.integers(3, 6))  # 3, 4, or 5 steps

    b_field = (base_broad * shore).astype(np.float32)
    b_smooth = cv2.GaussianBlur(b_field, (0, 0), sigmaX=max(2.0, 1.5 / pixel_m))
    wander = fractal_noise_2d(
        res=res,
        pixel_m=pixel_m,
        wavelengths_m=(35.0, 20.0, 11.0),
        weights=(1.0, 0.60, 0.30),
        seed=304,
        ridged=False,
    )
    b_pert = (b_smooth + 0.065 * np.clip(wander, -2.0, 2.0)).astype(np.float32)

    active = mask & (b_smooth > 0.08)
    if not active.any():
        return np.zeros_like(base_broad, dtype=np.float32), 0, 0.0

    vals = b_pert[active]
    lo_lv = float(np.percentile(vals, 20.0))
    hi_lv = float(np.percentile(vals, 85.0))
    if hi_lv <= lo_lv + 1e-4:
        return np.zeros_like(base_broad, dtype=np.float32), 0, 0.0

    levels = np.linspace(lo_lv, hi_lv, n_steps)
    gy, gx = np.gradient(b_pert, pixel_m)
    grad_mag = np.maximum(np.hypot(gx, gy), 0.008).astype(np.float32)

    terrace = np.zeros((res, res), dtype=np.float32)
    total_riser_m = 0.0
    for c_k in levels:
        riser_m = float(rng.uniform(0.25, 0.60))
        total_riser_m += riser_m
        sd_m = (b_pert - np.float32(c_k)) / grad_mag
        terrace += np.float32(riser_m) * smoothstep(-0.075, 0.075, sd_m)

    terrace *= smoothstep(0.0, 0.12, shore)
    terrace[~mask] = 0.0
    return terrace.astype(np.float32), n_steps, total_riser_m


def _find_local_maxima(
    dt_smooth: np.ndarray, mask: np.ndarray, min_dist_px: int, min_peak_m: float
) -> np.ndarray:
    """Return (N, 2) array of (y, x) marker coordinates separated by >= min_dist_px."""
    min_dist_px = max(1, int(min_dist_px))
    if _HAS_SKIMAGE and _skimage_peak_local_max is not None:
        coords = _skimage_peak_local_max(
            dt_smooth,
            min_distance=min_dist_px,
            threshold_abs=min_peak_m,
            exclude_border=False,
        )
        if len(coords) == 0:
            return np.empty((0, 2), dtype=np.int32)
        coords = coords[mask[coords[:, 0], coords[:, 1]]]
        return coords.astype(np.int32)

    # Fallback: separable maximum-filter test followed by greedy Euclidean NMS.
    r_pre = max(2, int(round(min_dist_px * 0.70)))
    local_max = ndimage.maximum_filter(dt_smooth, size=2 * r_pre + 1)
    cand = (dt_smooth >= local_max - 1e-7) & (dt_smooth > min_peak_m) & mask
    cy, cx = np.where(cand)
    if len(cy) == 0:
        return np.empty((0, 2), dtype=np.int32)

    vals = dt_smooth[cy, cx]
    order = np.argsort(-vals, kind="stable")
    cy = cy[order]
    cx = cx[order]

    min_d2 = float(min_dist_px * min_dist_px)
    kept_y: list[int] = []
    kept_x: list[int] = []
    for y_i, x_i in zip(cy.tolist(), cx.tolist()):
        ok = True
        for ky, kx in zip(kept_y, kept_x):
            dy = y_i - ky
            dx = x_i - kx
            if dy * dy + dx * dx < min_d2:
                ok = False
                break
        if ok:
            kept_y.append(y_i)
            kept_x.append(x_i)

    if not kept_y:
        return np.empty((0, 2), dtype=np.int32)
    return np.column_stack([kept_y, kept_x]).astype(np.int32)


def _clean_watershed_lines(labels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill 0-pixels inside mask that touch only one block label; keep inter-block lines as 0."""
    out = labels.copy()
    max_id = int(out.max())
    if max_id <= 0:
        return out
    big = max_id + 10

    for _ in range(3):
        wy, wx = np.where((out == 0) & mask)
        if len(wy) == 0:
            break
        lp = np.pad(out, 1, mode="constant", constant_values=0)
        py, px = wy + 1, wx + 1
        nbrs = np.stack(
            [
                lp[py - 1, px - 1],
                lp[py - 1, px],
                lp[py - 1, px + 1],
                lp[py, px - 1],
                lp[py, px + 1],
                lp[py + 1, px - 1],
                lp[py + 1, px],
                lp[py + 1, px + 1],
            ],
            axis=0,
        )
        nbrs_pos = np.where(nbrs > 0, nbrs, big)
        min_pos = nbrs_pos.min(axis=0)
        max_pos = nbrs.max(axis=0)
        single = (max_pos > 0) & (min_pos == max_pos)
        if not single.any():
            break
        out[wy[single], wx[single]] = max_pos[single]
    return out


def _enforce_watershed_lines(labels: np.ndarray, k_map: np.ndarray) -> np.ndarray:
    """Ensure no two different positive labels are directly 4-adjacent without a 0 separator."""
    out = labels.copy()
    h_diff = (out[:, :-1] > 0) & (out[:, 1:] > 0) & (out[:, :-1] != out[:, 1:])
    if h_diff.any():
        hy, hx = np.where(h_diff)
        choose_right = (k_map[hy, hx + 1] > k_map[hy, hx]).astype(np.intp)
        out[hy, hx + choose_right] = 0
    v_diff = (out[:-1, :] > 0) & (out[1:, :] > 0) & (out[:-1, :] != out[1:, :])
    if v_diff.any():
        vy, vx = np.where(v_diff)
        choose_down = (k_map[vy + 1, vx] > k_map[vy, vx]).astype(np.intp)
        out[vy + choose_down, vx] = 0
    return out


def _extract_boundary_pairs(
    labels: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (wy, wx, u, v) for watershed-line pixels separating two distinct blocks u < v."""
    wy, wx = np.where((labels == 0) & mask)
    if len(wy) == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, empty, empty

    max_id = int(labels.max())
    big = max_id + 10
    lp = np.pad(labels, 1, mode="constant", constant_values=0)
    py, px = wy + 1, wx + 1
    nbrs = np.stack(
        [
            lp[py - 1, px - 1],
            lp[py - 1, px],
            lp[py - 1, px + 1],
            lp[py, px - 1],
            lp[py, px + 1],
            lp[py + 1, px - 1],
            lp[py + 1, px],
            lp[py + 1, px + 1],
        ],
        axis=0,
    )
    nbrs_pos = np.where(nbrs > 0, nbrs, big)
    u = nbrs_pos.min(axis=0).astype(np.int32)
    v = nbrs.max(axis=0).astype(np.int32)
    valid = (u < v) & (v > 0) & (u < big)
    return wy[valid], wx[valid], u[valid], v[valid]


def segment_blocks_watershed(
    albedo: np.ndarray, mask: np.ndarray, pixel_m: float
) -> dict[str, object]:
    """Segment rock into closed slabs via watershed on black-hat darkness K and extract joints."""
    res = albedo.shape[0]
    pixel_area_m2 = pixel_m * pixel_m

    # Luminance in [0, 1] from cleaned, edge-extended albedo.
    lum = (
        0.2126 * albedo[:, :, 0].astype(np.float32)
        + 0.7152 * albedo[:, :, 1].astype(np.float32)
        + 0.0722 * albedo[:, :, 2].astype(np.float32)
    ) / 255.0
    lum_u8 = np.clip(np.round(lum * 255.0), 0, 255).astype(np.uint8)

    # Darkness map K: black-hat of luminance at two radii (~0.4 m and ~1.2 m),
    # normalized 0..1, lightly blurred (0.15 m).
    k_small = radius_ellipse_kernel(0.40, pixel_m)
    k_large = radius_ellipse_kernel(1.20, pixel_m)
    bh_small = cv2.morphologyEx(lum_u8, cv2.MORPH_BLACKHAT, k_small).astype(np.float32) / 255.0
    bh_large = cv2.morphologyEx(lum_u8, cv2.MORPH_BLACKHAT, k_large).astype(np.float32) / 255.0

    s_small = max(float(np.percentile(bh_small[mask], 99.5)), 1e-4)
    s_large = max(float(np.percentile(bh_large[mask], 99.5)), 1e-4)
    k_comb = 0.55 * np.clip(bh_small / s_small, 0.0, 1.0) + 0.45 * np.clip(
        bh_large / s_large, 0.0, 1.0
    )

    k_blur_sigma = max(0.8, 0.15 / pixel_m)
    k_blur = cv2.GaussianBlur(k_comb.astype(np.float32), (0, 0), sigmaX=k_blur_sigma)
    k_lo_n, k_hi_n = np.percentile(k_blur[mask], [1.0, 99.5])
    if k_hi_n <= k_lo_n + 1e-6:
        k_hi_n = k_lo_n + 1.0
    k_map = np.clip((k_blur - k_lo_n) / (k_hi_n - k_lo_n), 0.0, 1.0).astype(np.float32)
    k_map[~mask] = 0.0

    # Threshold K to isolate bright slab interiors, then smooth distance transform.
    k_mask_u8 = np.clip(np.round(k_map[mask] * 255.0), 0, 255).astype(np.uint8)
    otsu_u8, _ = cv2.threshold(k_mask_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k_p60, k_p85 = np.percentile(k_map[mask], [60.0, 85.0])
    k_thresh = float(np.clip(otsu_u8 / 255.0, k_p60, k_p85))

    slab_bright = mask & (k_map < k_thresh)
    if not slab_bright.any():
        slab_bright = mask.copy()
    dt_m = ndimage.distance_transform_edt(slab_bright).astype(np.float32) * pixel_m
    dt_sigma_px = max(1.0, 0.45 / pixel_m)
    dt_smooth = cv2.GaussianBlur(dt_m, (0, 0), sigmaX=dt_sigma_px)
    dt_smooth[~mask] = 0.0

    # Iteratively adjust minimum marker distance (>= 2.5 m) to target 120..260 markers.
    target_lo, target_hi, target_mid = 120, 260, 200
    d_lo, d_hi = 2.5, 16.0
    min_dist_m = 3.5
    min_peak_m = 0.20

    best_coords = np.empty((0, 2), dtype=np.int32)
    best_dist_err = float("inf")
    best_min_dist_m = min_dist_m

    for it in range(1, 9):
        min_dist_px = max(1, int(round(min_dist_m / pixel_m)))
        coords = _find_local_maxima(dt_smooth, mask, min_dist_px, min_peak_m)
        n_m = len(coords)
        print(
            f"      marker iter {it:2d}: min_dist={min_dist_m:5.2f}m "
            f"markers={n_m} (backend={'skimage' if _HAS_SKIMAGE else 'scipy+cv2'})"
        )
        err = 0.0 if (target_lo <= n_m <= target_hi) else abs(n_m - target_mid)
        if err < best_dist_err or (
            err == best_dist_err and abs(n_m - target_mid) < abs(len(best_coords) - target_mid)
        ):
            best_dist_err = err
            best_coords = coords
            best_min_dist_m = min_dist_m

        if target_lo <= n_m <= target_hi:
            break
        if n_m > target_hi:
            d_lo = min_dist_m
            min_dist_m = 0.5 * (min_dist_m + d_hi)
        else:
            d_hi = min_dist_m
            min_dist_m = 0.5 * (d_lo + min_dist_m)
            if abs(min_dist_m - d_lo) < 0.05 and n_m < target_lo:
                min_peak_m = max(0.03, min_peak_m * 0.5)

    # Fallback pass with lighter smoothing if still below 120 markers at 2.5 m.
    if len(best_coords) < target_lo:
        dt_light = cv2.GaussianBlur(dt_m, (0, 0), sigmaX=max(0.8, 0.20 / pixel_m))
        dt_light[~mask] = 0.0
        coords_alt = _find_local_maxima(
            dt_light, mask, max(1, int(round(2.5 / pixel_m))), 0.05
        )
        print(
            f"      marker fallback: min_dist= 2.50m markers={len(coords_alt)} (lighter DT blur)"
        )
        if abs(len(coords_alt) - target_mid) < abs(len(best_coords) - target_mid):
            best_coords = coords_alt
            best_min_dist_m = 2.5

    if len(best_coords) == 0:
        raise RuntimeError("Watershed marker detection produced zero markers inside rock mask.")

    markers = np.zeros((res, res), dtype=np.int32)
    for idx, (ry, rx) in enumerate(best_coords, start=1):
        markers[int(ry), int(rx)] = idx

    # Ensure every connected component of mask contains at least one marker.
    n_mc, mc_lbl = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    next_id = len(best_coords) + 1
    for cid in range(1, n_mc):
        comp = mc_lbl == cid
        if not (markers[comp] > 0).any():
            cy_c, cx_c = np.where(comp)
            pick = int(np.argmax(dt_m[cy_c, cx_c]))
            markers[int(cy_c[pick]), int(cx_c[pick])] = next_id
            next_id += 1

    n_markers_final = int(markers.max())
    print(
        f"      watershed markers: {n_markers_final} "
        f"(min_dist={best_min_dist_m:.2f}m, k_thresh={k_thresh:.3f})"
    )

    # Run watershed with closed boundaries following dark ridges of K.
    if _HAS_SKIMAGE and _skimage_watershed is not None:
        ws_labels = _skimage_watershed(
            k_map, markers, mask=mask, watershed_line=True
        ).astype(np.int32)
    else:
        k_u8 = np.clip(np.round(k_map * 255.0), 0, 255).astype(np.uint8)
        k_bgr = np.ascontiguousarray(np.stack([k_u8, k_u8, k_u8], axis=-1))
        ws_in = markers.copy()
        ext_id = n_markers_final + 1
        ws_in[~mask] = ext_id
        cv2.watershed(k_bgr, ws_in)
        ws_labels = np.where(mask & (ws_in > 0) & (ws_in != ext_id), ws_in, 0).astype(np.int32)

    ws_labels = _clean_watershed_lines(ws_labels, mask)
    ws_labels = _enforce_watershed_lines(ws_labels, k_map)

    # Compute initial regions and boundary darkness graph.
    max_lbl = int(ws_labels.max())
    init_counts = np.bincount(ws_labels.ravel(), minlength=max_lbl + 1)
    active_ids = np.where(init_counts[1:] > 0)[0] + 1
    num_blocks_before = int(len(active_ids))

    wy, wx, bu, bv = _extract_boundary_pairs(ws_labels, mask)
    stride = max_lbl + 10
    keys = bu.astype(np.int64) * stride + bv.astype(np.int64)
    uniq_keys, inv, edge_cnts = np.unique(keys, return_inverse=True, return_counts=True)
    edge_sum_k = np.bincount(inv, weights=k_map[wy, wx].astype(np.float64), minlength=len(uniq_keys))

    adj: dict[int, dict[int, list[float]]] = {int(r): {} for r in active_ids.tolist()}
    for key_val, sk, cnt in zip(uniq_keys.tolist(), edge_sum_k.tolist(), edge_cnts.tolist()):
        u = int(key_val // stride)
        v = int(key_val % stride)
        if u in adj and v in adj and u != v:
            adj[u][v] = [float(sk), float(cnt)]
            adj[v][u] = [float(sk), float(cnt)]

    area_map: dict[int, float] = {
        int(r): float(init_counts[r]) * pixel_area_m2 for r in active_ids.tolist()
    }
    parent: dict[int, int] = {int(r): int(r) for r in active_ids.tolist()}

    def find_root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def merge_regions(a: int, b: int) -> int:
        ra, rb = find_root(a), find_root(b)
        if ra == rb:
            return ra
        if area_map[rb] > area_map[ra]:
            ra, rb = rb, ra
        parent[rb] = ra
        area_map[ra] += area_map[rb]
        del area_map[rb]
        adj[ra].pop(rb, None)
        adj[rb].pop(ra, None)
        for nb, pair_stats in list(adj[rb].items()):
            adj[nb].pop(rb, None)
            if nb in adj[ra]:
                adj[ra][nb][0] += pair_stats[0]
                adj[ra][nb][1] += pair_stats[1]
                adj[nb][ra][0] += pair_stats[0]
                adj[nb][ra][1] += pair_stats[1]
            else:
                adj[ra][nb] = [pair_stats[0], pair_stats[1]]
                adj[nb][ra] = [pair_stats[0], pair_stats[1]]
        del adj[rb]
        return ra

    # Pass 1: merge tiny regions (< 4 m^2) into their neighbor with the weakest (lowest-K) seam.
    while True:
        tiny = [r for r, a_m2 in area_map.items() if a_m2 < 4.0 and adj[r]]
        if not tiny:
            break
        tiny.sort(key=lambda r: area_map[r])
        r = tiny[0]
        best_nb = min(adj[r].keys(), key=lambda nb: adj[r][nb][0] / max(adj[r][nb][1], 1.0))
        merge_regions(r, best_nb)

    # Pass 2: merge neighboring regions with mean K below a low threshold (no dark line between),
    # keeping slabs within ~4..150 m^2 and preserving >= 100 blocks when available.
    merge_k_thresh = float(np.clip(np.percentile(k_map[mask], 62.0), 0.10, 0.24))
    min_blocks_floor = min(105, len(area_map))
    max_slab_area_m2 = 150.0

    while len(area_map) > min_blocks_floor:
        best_pair = None
        best_mean_k = merge_k_thresh
        for u, nbr_dict in adj.items():
            for v, (sk, cnt) in nbr_dict.items():
                if u >= v:
                    continue
                if area_map[u] + area_map[v] > max_slab_area_m2:
                    continue
                mk = sk / max(cnt, 1.0)
                if mk < best_mean_k:
                    best_mean_k = mk
                    best_pair = (u, v)
        if best_pair is None:
            break
        merge_regions(best_pair[0], best_pair[1])

    # Compact merged region IDs to 1..num_blocks_after.
    roots = sorted(area_map.keys())
    root_to_compact = {r: idx for idx, r in enumerate(roots, start=1)}
    remap = np.zeros(max_lbl + 1, dtype=np.int32)
    for r in active_ids.tolist():
        remap[r] = root_to_compact[find_root(r)]

    merged_ws = remap[ws_labels]
    merged_ws = _clean_watershed_lines(merged_ws, mask)
    merged_ws = _enforce_watershed_lines(merged_ws, k_map)

    num_blocks_after = int(len(roots))
    merged_areas = np.array([area_map[r] for r in roots], dtype=np.float64)
    print(
        f"      blocks before merge: {num_blocks_before}, after merge: {num_blocks_after} "
        f"(merge_k_thresh={merge_k_thresh:.3f}, "
        f"area min={merged_areas.min():.1f}m^2 med={np.median(merged_areas):.1f}m^2 "
        f"max={merged_areas.max():.1f}m^2)"
    )

    # Extract final inter-block watershed lines and compute per-segment mean K, width, and depth.
    ly, lx, lu, lv = _extract_boundary_pairs(merged_ws, mask)
    ws_line_mask = np.zeros((res, res), dtype=bool)
    ws_line_mask[ly, lx] = True

    line_width_m = np.zeros((res, res), dtype=np.float32)
    line_depth_m = np.zeros((res, res), dtype=np.float32)

    if len(ly) > 0:
        f_stride = num_blocks_after + 10
        f_keys = lu.astype(np.int64) * f_stride + lv.astype(np.int64)
        f_uniq, f_inv, f_cnts = np.unique(f_keys, return_inverse=True, return_counts=True)
        f_sum_k = np.bincount(f_inv, weights=k_map[ly, lx].astype(np.float64), minlength=len(f_uniq))
        seg_mean_k = (f_sum_k / np.maximum(f_cnts, 1)).astype(np.float32)

        k_p30 = float(np.percentile(seg_mean_k, 30.0))
        k_lo = float(np.percentile(seg_mean_k, 5.0))
        k_hi = float(np.percentile(seg_mean_k, 95.0))

        t_w = np.clip((seg_mean_k - k_lo) / max(k_hi - k_lo, 1e-4), 0.0, 1.0)
        seg_width_m = (0.10 + (0.45 - 0.10) * t_w).astype(np.float32)

        t_d = np.clip((seg_mean_k - k_p30) / max(k_hi - k_p30, 1e-4), 0.0, 1.0)
        seg_depth_m = np.where(
            seg_mean_k <= k_p30,
            np.float32(0.06),
            (0.20 + (1.00 - 0.20) * t_d).astype(np.float32),
        ).astype(np.float32)

        line_width_m[ly, lx] = seg_width_m[f_inv]
        line_depth_m[ly, lx] = seg_depth_m[f_inv]
        print(
            f"      watershed segments: {len(f_uniq)} "
            f"(seg_K p30={k_p30:.3f}, p95={k_hi:.3f}, "
            f"width med={float(np.median(seg_width_m)):.2f}m)"
        )

    dist_to_line_px, nearest_idx = ndimage.distance_transform_edt(
        ~ws_line_mask, return_indices=True
    )
    dist_to_line_m = dist_to_line_px.astype(np.float32) * pixel_m
    nearest_w_m = line_width_m[nearest_idx[0], nearest_idx[1]]
    nearest_d_m = line_depth_m[nearest_idx[0], nearest_idx[1]]

    # Fine grain: band-pass of luminance (sigma ~0.05 m minus sigma ~0.4 m), about +-0.03 m.
    sigma_fine = max(0.5, 0.05 / pixel_m)
    sigma_coarse = max(sigma_fine + 1.5, 0.40 / pixel_m)
    bp = cv2.GaussianBlur(lum, (0, 0), sigmaX=sigma_fine) - cv2.GaussianBlur(
        lum, (0, 0), sigmaX=sigma_coarse
    )
    bp_scale = max(float(np.percentile(np.abs(bp[mask]), 98.0)), 1e-4)
    grain = (np.clip(bp / bp_scale, -1.5, 1.5) * 0.03).astype(np.float32)
    grain[~mask] = 0.0

    # Precompute ridged meso-noise field (applied to block tops once joint_mask is set).
    ridged_raw = fractal_noise_2d(
        res=res,
        pixel_m=pixel_m,
        wavelengths_m=(3.0, 1.6, 0.85, 0.42),
        weights=(1.0, 0.65, 0.42, 0.28),
        seed=401,
        ridged=True,
    )
    r_p95 = max(float(np.percentile(np.abs(ridged_raw[mask]), 95.0)), 1e-4)
    meso_base = (np.clip(ridged_raw / r_p95, -1.6, 1.6) * 0.04).astype(np.float32)

    return {
        "merged_ws": merged_ws,
        "num_blocks_before": num_blocks_before,
        "num_blocks_after": num_blocks_after,
        "ws_line_mask": ws_line_mask,
        "dist_to_line_m": dist_to_line_m,
        "nearest_w_m": nearest_w_m,
        "nearest_d_m": nearest_d_m,
        "grain": grain,
        "meso_base": meso_base,
    }


def build_weathering_pits(
    not_joint: np.ndarray,
    dist_to_block_edge_m: np.ndarray,
    mask_area_m2: float,
    pixel_m: float,
) -> tuple[np.ndarray, int]:
    """Generate sparse weathering pits on block tops."""
    res = not_joint.shape[0]
    pits_depth = np.zeros((res, res), dtype=np.float32)
    n_pits_target = max(1, int(round(mask_area_m2 / 25.0)))
    pit_candidates = not_joint & (dist_to_block_edge_m > 0.35)
    cand_ys, cand_xs = np.where(pit_candidates)
    num_pits = 0
    if len(cand_ys) > 0:
        rng_pits = np.random.default_rng(404)
        n_pick = min(n_pits_target, len(cand_ys))
        chosen = rng_pits.choice(len(cand_ys), size=n_pick, replace=False)
        for idx in chosen:
            cy = int(cand_ys[idx])
            cx = int(cand_xs[idx])
            rad_m = 0.5 * float(rng_pits.uniform(0.20, 0.60))
            depth_m = float(rng_pits.uniform(0.03, 0.10))
            rad_px = max(1, int(np.ceil(rad_m / pixel_m)))
            y0, y1 = max(0, cy - rad_px), min(res, cy + rad_px + 1)
            x0, x1 = max(0, cx - rad_px), min(res, cx + rad_px + 1)
            yy = (np.arange(y0, y1, dtype=np.float32)[:, None] - cy) * pixel_m
            xx = (np.arange(x0, x1, dtype=np.float32)[None, :] - cx) * pixel_m
            rr = np.hypot(xx, yy) / rad_m
            base_pit = np.maximum(1.0 - rr * rr, 0.0)
            bowl = (depth_m * np.power(base_pit, 1.5)).astype(np.float32)
            pits_depth[y0:y1, x0:x1] = np.maximum(pits_depth[y0:y1, x0:x1], bowl)
            num_pits += 1
    pits_depth[~not_joint] = 0.0
    return pits_depth, num_pits


def build_surface_and_height(
    seg: dict[str, object],
    mask: np.ndarray,
    base_broad: np.ndarray,
    depth_mid: np.ndarray,
    terrace: np.ndarray,
    shore_geom: dict[str, np.ndarray],
    dist_in_m: np.ndarray,
    base_scale_m: float,
    relief_m: float,
    pixel_m: float,
) -> dict[str, object]:
    """Build joints, block elevations, pits, and combined heightfield for a given shore band."""
    res = mask.shape[0]
    pixel_area_m2 = pixel_m * pixel_m

    merged_ws: np.ndarray = seg["merged_ws"]
    dist_to_line_m: np.ndarray = seg["dist_to_line_m"]
    nearest_w_m: np.ndarray = seg["nearest_w_m"]
    nearest_d_m: np.ndarray = seg["nearest_d_m"]
    grain: np.ndarray = seg["grain"]
    meso_base: np.ndarray = seg["meso_base"]

    shore: np.ndarray = shore_geom["shore"]
    rim_rise: np.ndarray = shore_geom["rim_rise"]
    underwater_z: np.ndarray = shore_geom["underwater_z"]
    shore_band_t: np.ndarray = shore_geom["shore_band_t"]
    in_shore_band: np.ndarray = shore_geom["in_shore_band"]
    edge_drop_m = float(shore_geom["edge_drop_m"])

    # Widen joints mildly in the shore band (up to 2x right at the water edge).
    target_w_m = nearest_w_m * (1.0 + 1.0 * shore_band_t)
    target_r_m = np.maximum(0.0, 0.5 * target_w_m - 0.25 * pixel_m)
    joint_mask = mask & (nearest_w_m > 0.0) & (dist_to_line_m <= target_r_m)
    joint_share = float(joint_mask[mask].mean())

    # Symmetric V-shaped joint profile centered on the watershed lines.
    v_half_m = np.maximum(target_r_m + 0.5 * pixel_m, pixel_m)
    v_profile = np.where(
        joint_mask,
        np.clip(1.0 - dist_to_line_m / v_half_m, 0.0, 1.0),
        0.0,
    ).astype(np.float32)

    not_joint = mask & (~joint_mask)
    raw_block_labels = np.where(not_joint, merged_ws, 0).astype(np.int32)
    raw_max = int(raw_block_labels.max())
    raw_counts = np.bincount(raw_block_labels.ravel(), minlength=raw_max + 1)
    present_ids = np.where(raw_counts[1:] > 0)[0] + 1
    compact_lut = np.zeros(raw_max + 1, dtype=np.int32)
    compact_lut[present_ids] = np.arange(1, len(present_ids) + 1, dtype=np.int32)
    block_labels = compact_lut[raw_block_labels]
    num_blocks = int(len(present_ids))

    # Block areas, centroids, and maximum inscribed distance from block edges.
    flat_lbl = block_labels.ravel()
    counts = np.bincount(flat_lbl, minlength=num_blocks + 1)
    ys_grid, xs_grid = np.indices((res, res), dtype=np.float32)
    sum_x = np.bincount(flat_lbl, weights=xs_grid.ravel(), minlength=num_blocks + 1)
    sum_y = np.bincount(flat_lbl, weights=ys_grid.ravel(), minlength=num_blocks + 1)

    block_areas_m2 = counts[1:].astype(np.float64) * pixel_area_m2
    cx_arr = np.where(counts > 0, (sum_x / np.maximum(counts, 1)) * pixel_m, 0.0).astype(np.float32)
    cy_arr = np.where(counts > 0, (sum_y / np.maximum(counts, 1)) * pixel_m, 0.0).astype(np.float32)

    dist_to_block_edge_m = ndimage.distance_transform_edt(not_joint).astype(np.float32) * pixel_m
    max_d_per_block = np.zeros(num_blocks + 1, dtype=np.float32)
    np.maximum.at(max_d_per_block, flat_lbl, dist_to_block_edge_m.ravel())
    max_d_per_block = np.maximum(max_d_per_block, pixel_m)

    # Blocks touching the shore band: only 25% sink (by 0.3 to 0.9 m), 15% become shore boulders.
    mask_area_m2 = float(mask.sum()) * pixel_area_m2
    shore_touch_set = set(np.unique(block_labels[in_shore_band]).tolist())
    shore_touch_set.discard(0)

    eligible_perched = [
        lbl
        for lbl in range(1, num_blocks + 1)
        if (lbl not in shore_touch_set) and (2.0 <= block_areas_m2[lbl - 1] <= 30.0)
    ]
    p_perched = (
        min(0.16, (0.08 * num_blocks) / len(eligible_perched)) if eligible_perched else 0.0
    )

    offsets = np.zeros(num_blocks + 1, dtype=np.float32)
    gx_arr = np.zeros(num_blocks + 1, dtype=np.float32)
    gy_arr = np.zeros(num_blocks + 1, dtype=np.float32)
    dome_amp_arr = np.zeros(num_blocks + 1, dtype=np.float32)
    is_boulder_arr = np.zeros(num_blocks + 1, dtype=bool)

    num_perched = 0
    num_shore_sunk = 0
    num_shore_boulders = 0

    for lbl in range(1, num_blocks + 1):
        # Seed from original merged ID so block behavior stays stable across shore iterations.
        orig_id = int(present_ids[lbl - 1])
        rng = np.random.default_rng(1000 + orig_id)
        area = block_areas_m2[lbl - 1]
        slope = float(rng.uniform(0.0, 0.06))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        gx_arr[lbl] = slope * np.cos(angle)
        gy_arr[lbl] = slope * np.sin(angle)

        if lbl in shore_touch_set and area <= 0.25 * mask_area_m2:
            u = float(rng.random())
            if u < 0.25:
                offsets[lbl] = float(rng.uniform(-0.9, -0.3))
                num_shore_sunk += 1
            elif u < 0.40:
                raise_m = float(rng.uniform(0.3, 0.9))
                offsets[lbl] = raise_m
                dome_amp_arr[lbl] = 0.25 * raise_m
                is_boulder_arr[lbl] = True
                num_shore_boulders += 1
            else:
                offsets[lbl] = float(rng.uniform(-0.45, 0.45))
        elif (lbl not in shore_touch_set) and (2.0 <= area <= 30.0) and (rng.random() < p_perched):
            raise_m = float(rng.uniform(0.6, 1.6))
            offsets[lbl] = raise_m
            dome_amp_arr[lbl] = 0.25 * raise_m
            is_boulder_arr[lbl] = True
            num_perched += 1
        else:
            offsets[lbl] = float(rng.uniform(-0.45, 0.45))

    y_m = np.arange(res, dtype=np.float32)[:, None] * pixel_m
    x_m = np.arange(res, dtype=np.float32)[None, :] * pixel_m
    block_plane = (
        offsets[block_labels]
        + gx_arr[block_labels] * (x_m - cx_arr[block_labels])
        + gy_arr[block_labels] * (y_m - cy_arr[block_labels])
    ).astype(np.float32)
    block_plane[block_labels == 0] = 0.0

    r_norm = np.clip(dist_to_block_edge_m / max_d_per_block[block_labels], 0.0, 1.0)
    dome_profile = (1.0 - (1.0 - r_norm) ** 2).astype(np.float32)
    dome_h = (dome_amp_arr[block_labels] * dome_profile).astype(np.float32)

    is_boulder_px = is_boulder_arr[block_labels]
    shoulder_block = smoothstep(0.0, 0.10, dist_to_block_edge_m)
    shoulder_boulder = smoothstep(0.0, 0.25, dist_to_block_edge_m)
    shoulder = np.where(is_boulder_px, shoulder_boulder, shoulder_block).astype(np.float32)

    raw_block_h = block_plane + dome_h
    pos_block_h = np.maximum(raw_block_h, 0.0) * shoulder
    neg_block_h = np.minimum(raw_block_h, 0.0)
    block_height = np.where(not_joint, pos_block_h + neg_block_h, 0.0).astype(np.float32)

    if joint_mask.any():
        _, nearest_nj_idx = ndimage.distance_transform_edt(~not_joint, return_indices=True)
        neg_ext = neg_block_h[nearest_nj_idx[0], nearest_nj_idx[1]]
        neg_ext_smooth = cv2.GaussianBlur(neg_ext, (0, 0), sigmaX=1.5)
        block_height = np.where(joint_mask, neg_ext_smooth, block_height).astype(np.float32)

    meso = np.where(not_joint, meso_base * shoulder, 0.0).astype(np.float32)
    pits_depth, num_pits = build_weathering_pits(
        not_joint, dist_to_block_edge_m, mask_area_m2, pixel_m
    )

    # Combine broad base (with coastal shoulder reaching >= +0.5 m within 3 m), terraces,
    # blocks, middle-scale depth band-pass, meso relief, pits, and fine grain.
    dome_scale_m = max(base_scale_m - 0.70, 0.50 * relief_m)
    base_above = rim_rise + dome_scale_m * base_broad * shore
    base_z = np.where(shore > 0.0, base_above, underwater_z).astype(np.float32)

    z_no_joint = (
        base_z + terrace + block_height + depth_mid + meso - pits_depth + grain
    ).astype(np.float32)

    # Interior V-carve plus sea-cut shore joints (down to -0.60 m right at the shore).
    z_normal_center = z_no_joint - nearest_d_m
    sea_cut_w = smoothstep(0.0, 0.60, shore_band_t)
    z_sea_center = np.minimum(z_normal_center, np.float32(-0.60))
    z_target_center = (1.0 - sea_cut_w) * z_normal_center + sea_cut_w * z_sea_center
    actual_joint_carve = np.where(
        joint_mask, np.maximum(z_no_joint - z_target_center, 0.0) * v_profile, 0.0
    ).astype(np.float32)

    height = z_no_joint - actual_joint_carve

    # Smoothly taper outermost mask rim to -1.5 m so no cliff forms at the mask boundary.
    edge_drop_t = smoothstep(edge_drop_m, 0.0, dist_in_m)
    height = height * (1.0 - edge_drop_t) + np.float32(-1.5) * edge_drop_t
    height = np.where(mask, np.maximum(height, np.float32(-1.5)), np.float32(-1.5)).astype(
        np.float32
    )

    # Final smoothing sigma = 0.35 px.
    height = cv2.GaussianBlur(height, (0, 0), sigmaX=0.35).astype(np.float32)
    height = np.where(mask, np.maximum(height, np.float32(-1.5)), np.float32(-1.5)).astype(
        np.float32
    )

    below_water_share = float((height[mask] < 0.0).mean())

    return {
        "height": height,
        "base_z": base_z,
        "joint_mask": joint_mask,
        "joint_share": joint_share,
        "actual_joint_carve": actual_joint_carve,
        "block_labels": block_labels,
        "num_blocks": num_blocks,
        "block_areas_m2": block_areas_m2,
        "block_offsets": offsets[1:].copy(),
        "offsets_lut": offsets,
        "num_perched": num_perched,
        "num_shore_sunk": num_shore_sunk,
        "num_shore_boulders": num_shore_boulders,
        "num_pits": num_pits,
        "below_water_share": below_water_share,
    }


def build_photo_surface_and_height(
    seg: dict[str, object],
    mask: np.ndarray,
    macro: np.ndarray,
    pixel_m: float,
    water_z: float = 0.0,
) -> dict[str, object]:
    """Build photo-scale joints, blocks, meso/pits/grain directly on metric macro form."""
    res = mask.shape[0]
    pixel_area_m2 = pixel_m * pixel_m

    merged_ws: np.ndarray = seg["merged_ws"]
    dist_to_line_m: np.ndarray = seg["dist_to_line_m"]
    nearest_w_m: np.ndarray = seg["nearest_w_m"]
    nearest_d_m: np.ndarray = seg["nearest_d_m"]
    grain: np.ndarray = seg["grain"]
    meso_base: np.ndarray = seg["meso_base"]

    # Wet-band distance within 3 m of the mask edge (actual sea pixels only).
    if (~mask).any():
        dist_to_sea_m = ndimage.distance_transform_edt(mask).astype(np.float32) * pixel_m
        _, nearest_in_idx = ndimage.distance_transform_edt(~mask, return_indices=True)
        macro_ext = macro[nearest_in_idx[0], nearest_in_idx[1]]
    else:
        dist_to_sea_m = np.full((res, res), np.float32(1e6), dtype=np.float32)
        macro_ext = macro

    wet_band_t = np.where(mask, smoothstep(3.0, 0.0, dist_to_sea_m), 0.0).astype(np.float32)

    # Steep macro slope detection (> 45 deg: boulder sides and dome faces).
    macro_for_grad = cv2.GaussianBlur(macro_ext, (0, 0), sigmaX=max(1.0, 0.15 / pixel_m))
    m_gy, m_gx = np.gradient(macro_for_grad, pixel_m)
    macro_slope_deg = np.degrees(np.arctan(np.hypot(m_gx, m_gy))).astype(np.float32)
    steep_t = smoothstep(35.0, 45.0, macro_slope_deg)
    steep_macro_share_gt45 = float((macro_slope_deg[mask] > 45.0).mean())

    # Widen joints mildly in the 3 m wet band (up to 2x right at the mask edge).
    target_w_m = nearest_w_m * (1.0 + 1.0 * wet_band_t)
    target_r_m = np.maximum(0.0, 0.5 * target_w_m - 0.25 * pixel_m)
    joint_mask = mask & (nearest_w_m > 0.0) & (dist_to_line_m <= target_r_m)
    joint_share = float(joint_mask[mask].mean())

    v_half_m = np.maximum(target_r_m + 0.5 * pixel_m, pixel_m)
    v_profile = np.where(
        joint_mask,
        np.clip(1.0 - dist_to_line_m / v_half_m, 0.0, 1.0),
        0.0,
    ).astype(np.float32)

    not_joint = mask & (~joint_mask)
    raw_block_labels = np.where(not_joint, merged_ws, 0).astype(np.int32)
    raw_max = int(raw_block_labels.max())
    raw_counts = np.bincount(raw_block_labels.ravel(), minlength=raw_max + 1)
    present_ids = np.where(raw_counts[1:] > 0)[0] + 1
    compact_lut = np.zeros(raw_max + 1, dtype=np.int32)
    compact_lut[present_ids] = np.arange(1, len(present_ids) + 1, dtype=np.int32)
    block_labels = compact_lut[raw_block_labels]
    num_blocks = int(len(present_ids))

    flat_lbl = block_labels.ravel()
    counts = np.bincount(flat_lbl, minlength=num_blocks + 1)
    ys_grid, xs_grid = np.indices((res, res), dtype=np.float32)
    sum_x = np.bincount(flat_lbl, weights=xs_grid.ravel(), minlength=num_blocks + 1)
    sum_y = np.bincount(flat_lbl, weights=ys_grid.ravel(), minlength=num_blocks + 1)

    block_areas_m2 = counts[1:].astype(np.float64) * pixel_area_m2
    cx_arr = np.where(counts > 0, (sum_x / np.maximum(counts, 1)) * pixel_m, 0.0).astype(np.float32)
    cy_arr = np.where(counts > 0, (sum_y / np.maximum(counts, 1)) * pixel_m, 0.0).astype(np.float32)

    dist_to_block_edge_m = ndimage.distance_transform_edt(not_joint).astype(np.float32) * pixel_m
    mask_area_m2 = float(mask.sum()) * pixel_area_m2

    # Halved block offsets (-0.2..+0.2 m), tilt up to 3%, no perched boulders, no shore sinking.
    offsets = np.zeros(num_blocks + 1, dtype=np.float32)
    gx_arr = np.zeros(num_blocks + 1, dtype=np.float32)
    gy_arr = np.zeros(num_blocks + 1, dtype=np.float32)

    for lbl in range(1, num_blocks + 1):
        orig_id = int(present_ids[lbl - 1])
        rng = np.random.default_rng(1000 + orig_id)
        slope = float(rng.uniform(0.0, 0.03))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        gx_arr[lbl] = slope * np.cos(angle)
        gy_arr[lbl] = slope * np.sin(angle)
        offsets[lbl] = float(rng.uniform(-0.20, 0.20))

    y_m = np.arange(res, dtype=np.float32)[:, None] * pixel_m
    x_m = np.arange(res, dtype=np.float32)[None, :] * pixel_m
    block_plane = (
        offsets[block_labels]
        + gx_arr[block_labels] * (x_m - cx_arr[block_labels])
        + gy_arr[block_labels] * (y_m - cy_arr[block_labels])
    ).astype(np.float32)
    block_plane[block_labels == 0] = 0.0

    # Reduce block offsets to zero where macro slope > 45 deg so walls stay clean.
    flat_weight = (1.0 - steep_t).astype(np.float32)
    shoulder = smoothstep(0.0, 0.10, dist_to_block_edge_m)
    raw_block_h = (block_plane * flat_weight).astype(np.float32)
    pos_block_h = np.maximum(raw_block_h, 0.0) * shoulder
    neg_block_h = np.minimum(raw_block_h, 0.0)
    block_height = np.where(not_joint, pos_block_h + neg_block_h, 0.0).astype(np.float32)

    if joint_mask.any():
        _, nearest_nj_idx = ndimage.distance_transform_edt(~not_joint, return_indices=True)
        neg_ext = neg_block_h[nearest_nj_idx[0], nearest_nj_idx[1]]
        neg_ext_smooth = cv2.GaussianBlur(neg_ext, (0, 0), sigmaX=1.5)
        block_height = np.where(
            joint_mask, neg_ext_smooth * flat_weight, block_height
        ).astype(np.float32)

    meso = np.where(not_joint, meso_base * shoulder, 0.0).astype(np.float32)
    pits_depth, num_pits = build_weathering_pits(
        not_joint, dist_to_block_edge_m, mask_area_m2, pixel_m
    )

    base_z = np.where(mask, macro, np.float32(-1.5)).astype(np.float32)
    z_no_joint = (base_z + block_height + meso - pits_depth + grain).astype(np.float32)

    # Reduce joint depth by half where macro slope > 45 deg.
    joint_depth_scale = (1.0 - 0.5 * steep_t).astype(np.float32)
    actual_joint_carve = np.where(
        joint_mask, nearest_d_m * joint_depth_scale * v_profile, 0.0
    ).astype(np.float32)

    height = z_no_joint - actual_joint_carve
    height = np.where(mask, np.maximum(height, np.float32(-1.5)), np.float32(-1.5)).astype(
        np.float32
    )

    # Final smoothing sigma = 0.35 px, keeping sea cells strictly at -1.5 m.
    height = cv2.GaussianBlur(height, (0, 0), sigmaX=0.35).astype(np.float32)
    height = np.where(mask, np.maximum(height, np.float32(-1.5)), np.float32(-1.5)).astype(
        np.float32
    )

    below_water_share = float((height[mask] < water_z).mean())

    return {
        "height": height,
        "base_z": base_z,
        "joint_mask": joint_mask,
        "joint_share": joint_share,
        "actual_joint_carve": actual_joint_carve,
        "block_labels": block_labels,
        "num_blocks": num_blocks,
        "block_areas_m2": block_areas_m2,
        "block_offsets": offsets[1:].copy(),
        "offsets_lut": offsets,
        "num_perched": 0,
        "num_shore_sunk": 0,
        "num_shore_boulders": 0,
        "num_pits": num_pits,
        "below_water_share": below_water_share,
        "steep_macro_share_gt45": steep_macro_share_gt45,
    }


def main() -> None:
    args = parse_args()
    work_dir: Path = args.work
    if not work_dir.is_dir():
        raise FileNotFoundError(f"Work directory does not exist: {work_dir}")
    if args.size_m <= 0:
        raise ValueError(f"--size-m must be positive, got {args.size_m}")
    if args.relief_m < 0:
        raise ValueError(f"--relief-m must be >= 0, got {args.relief_m}")
    if args.res < 64:
        raise ValueError(f"--res must be >= 64, got {args.res}")

    macro_path = work_dir / "macro.npy"
    plan_mask_path = work_dir / "plan_mask.png"
    layout_path = work_dir / "layout.json"
    photo_mode = macro_path.is_file() and plan_mask_path.is_file() and layout_path.is_file()
    if macro_path.is_file() and not photo_mode:
        missing = [p.name for p in (plan_mask_path, layout_path) if not p.is_file()]
        raise FileNotFoundError(
            f"macro.npy exists in {work_dir}, but required photo-scale files are missing: {missing}"
        )

    res = args.res
    t_total = time.perf_counter()

    if photo_mode:
        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        for req_key in ("size_m", "camera", "anchor_world"):
            if req_key not in layout:
                raise KeyError(f"layout.json is missing required key: {req_key!r}")
        size_m = float(layout["size_m"])
        if size_m <= 0:
            raise ValueError(f"layout.json size_m must be positive, got {size_m}")
        water_z = float(layout.get("water_z", 0.0))
        pixel_m = size_m / res

        # Step 1: Load top image and plan_mask.png (photo-scale mode).
        t0 = time.perf_counter()
        print(
            f"[1/5] Photo-scale mode: loading top view and plan_mask.png from {work_dir} "
            f"({res}x{res}, size_m={size_m:.2f})..."
        )
        rgb = load_top_image(work_dir, res)
        mask = load_plan_mask(plan_mask_path, res)
        interior_magenta = np.zeros_like(mask, dtype=bool)
        magenta_pixels_before = 0
        Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(work_dir / "mask.png")

        ys, xs = np.where(mask)
        bbox_w_m = float(xs.max() - xs.min() + 1) * pixel_m
        bbox_h_m = float(ys.max() - ys.min() + 1) * pixel_m
        outcrop_width_m = 0.5 * (bbox_w_m + bbox_h_m)
        mask_share = float(mask.mean())
        print(
            f"      done in {time.perf_counter() - t0:.2f}s "
            f"(mask_share={mask_share:.4f}, outcrop_width_m={outcrop_width_m:.2f})"
        )

        # Step 2: Albedo with sea pixels replaced by edge-extended rock colour.
        t0 = time.perf_counter()
        print("[2/5] Building edge-extended albedo.png (replacing sea pixels)...")
        albedo = build_albedo(rgb, mask, interior_magenta)
        Image.fromarray(albedo, mode="RGB").save(work_dir / "albedo.png")
        print(f"      done in {time.perf_counter() - t0:.2f}s")

        # Step 3: Load macro.npy (bicubic-resampled to res, in metres as-is).
        t0 = time.perf_counter()
        print(f"[3/5] Loading macro.npy (bicubic to {res}x{res}, metric as-is)...")
        macro = load_macro_height(macro_path, res)
        macro_min = float(macro[mask].min())
        macro_max = float(macro[mask].max())
        relief_m = macro_max - macro_min
        print(
            f"      done in {time.perf_counter() - t0:.2f}s "
            f"(macro min={macro_min:.2f}m, max={macro_max:.2f}m, relief_m={relief_m:.2f}m)"
        )

        # Step 4: Watershed block segmentation and closed joint network.
        t0 = time.perf_counter()
        print("[4/5] Segmenting blocks via watershed and extracting closed joints...")
        seg = segment_blocks_watershed(albedo, mask, pixel_m)
        print(f"      done in {time.perf_counter() - t0:.2f}s")

        # Step 5: Combine photo-scale heightfield and write outputs.
        t0 = time.perf_counter()
        print("[5/5] Combining photo-scale heightfield and writing outputs...")
        best_res = build_photo_surface_and_height(
            seg=seg,
            mask=mask,
            macro=macro,
            pixel_m=pixel_m,
            water_z=water_z,
        )
        print(
            f"      steep_macro_share_gt45={float(best_res['steep_macro_share_gt45']):.4f}"
        )
    else:
        size_m = float(args.size_m)
        water_z = 0.0
        pixel_m = size_m / res

        # Step 1: Load image and build mask (including small enclosed magenta holes).
        t0 = time.perf_counter()
        print(f"[1/6] Loading top view from {work_dir} and building rock mask ({res}x{res})...")
        rgb = load_top_image(work_dir, res)
        mask, interior_magenta = build_rock_mask(rgb)
        magenta_pixels_before = int(interior_magenta.sum())
        Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(work_dir / "mask.png")

        ys, xs = np.where(mask)
        bbox_w_m = float(xs.max() - xs.min() + 1) * pixel_m
        bbox_h_m = float(ys.max() - ys.min() + 1) * pixel_m
        outcrop_width_m = 0.5 * (bbox_w_m + bbox_h_m)
        relief_m = float(args.relief_m) if args.relief_m > 0.0 else 0.085 * outcrop_width_m
        mask_share = float(mask.mean())
        print(
            f"      done in {time.perf_counter() - t0:.2f}s "
            f"(mask_share={mask_share:.4f}, outcrop_width_m={outcrop_width_m:.2f}, "
            f"relief_m={relief_m:.2f}, magenta_pixels_before={magenta_pixels_before})"
        )

        # Step 2: Albedo with interior magenta inpainting and extended edge colours.
        t0 = time.perf_counter()
        print("[2/6] Building magenta-free edge-extended albedo.png...")
        albedo = build_albedo(rgb, mask, interior_magenta)
        Image.fromarray(albedo, mode="RGB").save(work_dir / "albedo.png")
        print(f"      done in {time.perf_counter() - t0:.2f}s")

        # Step 3: Broad mound and middle-scale slab band-pass from Depth-Anything-V2-Large-hf.
        t0 = time.perf_counter()
        print("[3/6] Running Depth-Anything-V2-Large-hf at 1036x1036 (broad + 0.6..5m band-pass)...")
        base_broad, depth_mid = estimate_depth_layers(albedo, mask, res, pixel_m, outcrop_width_m)
        depth_mid_std = float(np.std(depth_mid[mask]))
        print(f"      done in {time.perf_counter() - t0:.2f}s (depth_mid_std_m={depth_mid_std:.4f})")

        # Step 4: Shore base fields and granite sheeting terraces.
        t0 = time.perf_counter()
        print("[4/6] Preparing shoreline fields and sheeting terraces...")
        dist_in_m, dist_border_m, shore_noise, touching_borders = prepare_shore_fields(
            mask, pixel_m
        )
        init_shore_geom = compute_shore_geometry(
            mask,
            dist_in_m,
            dist_border_m,
            shore_noise,
            touching_borders,
            size_m,
            outcrop_width_m,
            0.06,
        )
        terrace, n_steps, total_riser_m = build_sheeting_steps(
            base_broad, init_shore_geom["shore"], mask, pixel_m
        )
        print(
            f"      done in {time.perf_counter() - t0:.2f}s "
            f"(sheeting_steps={n_steps}, total_riser_m={total_riser_m:.2f}, "
            f"touching_borders={touching_borders or 'none'})"
        )

        # Step 5: Watershed block segmentation and closed joint network.
        t0 = time.perf_counter()
        print("[5/6] Segmenting blocks via watershed and extracting closed joints...")
        seg = segment_blocks_watershed(albedo, mask, pixel_m)
        print(f"      done in {time.perf_counter() - t0:.2f}s")

        # Step 6: Build heightfield with automatic shore-band calibration (0.03..0.10 below water).
        t0 = time.perf_counter()
        print("[6/6] Combining heightfield, calibrating shoreline, and writing outputs...")
        base_scale_m = max(relief_m - 0.55 * total_riser_m, 0.55 * relief_m)

        shore_band_frac = 0.06
        frac_lo, frac_hi = 0.015, 0.18
        lo_hit = False
        hi_hit = False
        best_res = None
        best_bw_err = float("inf")

        for s_it in range(1, 5):
            shore_geom = compute_shore_geometry(
                mask,
                dist_in_m,
                dist_border_m,
                shore_noise,
                touching_borders,
                size_m,
                outcrop_width_m,
                shore_band_frac=shore_band_frac,
            )
            res_cur = build_surface_and_height(
                seg=seg,
                mask=mask,
                base_broad=base_broad,
                depth_mid=depth_mid,
                terrace=terrace,
                shore_geom=shore_geom,
                dist_in_m=dist_in_m,
                base_scale_m=base_scale_m,
                relief_m=relief_m,
                pixel_m=pixel_m,
            )
            bws = float(res_cur["below_water_share"])
            print(
                f"      shore iter {s_it}: shore_band_frac={shore_band_frac:.4f} "
                f"below_water_share={bws:.4f} joint_share={float(res_cur['joint_share']):.4f} "
                f"num_blocks={int(res_cur['num_blocks'])}"
            )

            err = 0.0 if (0.03 <= bws <= 0.10) else abs(bws - 0.065)
            if err < best_bw_err:
                best_bw_err = err
                best_res = res_cur

            if 0.03 <= bws <= 0.10:
                break
            if bws > 0.10:
                frac_hi = shore_band_frac
                hi_hit = True
                if lo_hit:
                    shore_band_frac = 0.5 * (frac_lo + frac_hi)
                else:
                    ratio = float(np.clip(0.065 / max(bws, 1e-4), 0.35, 0.80))
                    shore_band_frac = max(frac_lo, shore_band_frac * ratio)
            else:
                frac_lo = shore_band_frac
                lo_hit = True
                if hi_hit:
                    shore_band_frac = 0.5 * (frac_lo + frac_hi)
                else:
                    ratio = float(np.clip(0.065 / max(bws, 0.005), 1.25, 2.20))
                    shore_band_frac = min(frac_hi, shore_band_frac * ratio)

        assert best_res is not None
        layout = None

    height: np.ndarray = best_res["height"]
    base_z: np.ndarray = best_res["base_z"]
    joint_share = float(best_res["joint_share"])
    actual_joint_carve: np.ndarray = best_res["actual_joint_carve"]
    block_labels: np.ndarray = best_res["block_labels"]
    num_blocks = int(best_res["num_blocks"])
    block_areas_m2: np.ndarray = best_res["block_areas_m2"]
    block_offsets: np.ndarray = best_res["block_offsets"]
    offsets_lut: np.ndarray = best_res["offsets_lut"]
    below_water_share = float(best_res["below_water_share"])

    print(
        f"      final blocks/joints: num_blocks={num_blocks}, joint_share={joint_share:.4f}, "
        f"below_water_share={below_water_share:.4f}, "
        f"perched={best_res['num_perched']}, shore_sunk={best_res['num_shore_sunk']}, "
        f"shore_boulders={best_res['num_shore_boulders']}, pits={best_res['num_pits']}"
    )
    if num_blocks < 40:
        print(
            f"ERROR: num_blocks={num_blocks} is below minimum required 40.",
            file=sys.stderr,
        )
        sys.exit(1)

    median_block_area_m2 = float(np.median(block_areas_m2))
    block_offset_p05_m = float(np.percentile(block_offsets, 5.0))
    block_offset_p95_m = float(np.percentile(block_offsets, 95.0))

    detail = (height - base_z).astype(np.float32)
    detail_std = float(np.std(detail[mask]))

    height_min = float(height[mask].min())
    height_max = float(height[mask].max())

    gy, gx = np.gradient(height, pixel_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
    max_slope_deg = float(slope_deg.max())
    steep_share_gt60 = float((slope_deg[mask] > 60.0).mean())

    np.save(work_dir / "height.npy", height)

    # Full-range 16-bit height.png mapping -1.5 m..height_max -> 0..65535.
    h_span = max(float(height_max) - (-1.5), 1e-4)
    height_norm = np.clip((height.astype(np.float64) + 1.5) / h_span, 0.0, 1.0)
    height_u16 = np.round(height_norm * 65535.0).astype(np.uint16)
    if not cv2.imwrite(str(work_dir / "height.png"), height_u16):
        raise RuntimeError(f"Failed to write {work_dir / 'height.png'}")
    h16_p10, h16_p50, h16_p90 = np.percentile(height_u16[mask], [10.0, 50.0, 90.0])
    print(
        f"      height.png uint16: min={int(height_u16.min())}, max={int(height_u16.max())}, "
        f"mask p10/p50/p90={h16_p10:.0f}/{h16_p50:.0f}/{h16_p90:.0f}"
    )

    joints_u8 = np.clip(np.round((actual_joint_carve / 1.00) * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(joints_u8, mode="L").save(work_dir / "joints.png")

    # Write blocks.png: each block shaded by its offset in [40, 255], joints and outside black.
    block_grey_lut = np.zeros(num_blocks + 1, dtype=np.uint8)
    if photo_mode:
        norm_off = np.clip((offsets_lut[1:] + 0.25) / 0.50, 0.0, 1.0)
    else:
        norm_off = np.clip((offsets_lut[1:] + 1.00) / 2.60, 0.0, 1.0)
    block_grey_lut[1:] = np.clip(np.round(40.0 + norm_off * 215.0), 40, 255).astype(np.uint8)
    blocks_u8 = block_grey_lut[block_labels]
    Image.fromarray(blocks_u8, mode="L").save(work_dir / "blocks.png")

    if not photo_mode:
        # Assert no magenta-like pixel remains inside the mask in albedo.png.
        magenta_pixels_after = int((mask & detect_magenta(albedo)).sum())
        assert magenta_pixels_after == 0, (
            f"Found {magenta_pixels_after} magenta-like pixels inside rock mask after inpainting."
        )

    meta: dict[str, object] = {
        "res": res,
        "size_m": size_m,
        "pixel_m": pixel_m,
        "relief_m": relief_m,
        "water_z": water_z,
        "height_min": height_min,
        "height_max": height_max,
        "mask_share": mask_share,
        "below_water_share": below_water_share,
        "joint_share": joint_share,
        "outcrop_width_m": outcrop_width_m,
        "num_blocks": num_blocks,
        "median_block_area_m2": median_block_area_m2,
        "block_offset_p05_m": block_offset_p05_m,
        "block_offset_p95_m": block_offset_p95_m,
        "max_slope_deg": max_slope_deg,
        "steep_share_gt60": steep_share_gt60,
        "magenta_pixels_before": magenta_pixels_before,
    }
    if photo_mode and layout is not None:
        meta["mode"] = "photo"
        meta["camera"] = layout["camera"]
        meta["anchor_world"] = layout["anchor_world"]

    (work_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"      done in {time.perf_counter() - t0:.2f}s")

    print("--- Summary ---")
    for key, val in meta.items():
        if isinstance(val, float):
            print(f"  {key}: {val:.4f}")
        else:
            print(f"  {key}: {val}")
    print(f"  detail_std_m: {detail_std:.4f}")
    print(f"  total_time_s: {time.perf_counter() - t_total:.2f}")


if __name__ == "__main__":
    main()
