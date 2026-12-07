#!/usr/bin/env python3
"""Photo-scale layout builder: turn one photograph + scene.json into a metric plan layout."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    maximum_filter,
    median_filter,
)


def load_depth_model():
    """Load Depth Anything V2 Large (cached locally first, then hub, then smaller fallbacks)."""
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation, pipeline

    model_ids = [
        "depth-anything/Depth-Anything-V2-Large-hf",
        "depth-anything/Depth-Anything-V2-Base-hf",
        "depth-anything/Depth-Anything-V2-Small-hf",
    ]
    last_err = None
    for mid in model_ids:
        for local_only in (True, False):
            try:
                print(f"[layout] Loading depth model {mid} (local_files_only={local_only})...")
                processor = AutoImageProcessor.from_pretrained(mid, local_files_only=local_only)
                model = AutoModelForDepthEstimation.from_pretrained(mid, local_files_only=local_only)
                pipe = pipeline(
                    "depth-estimation",
                    model=model,
                    image_processor=processor,
                    device=-1,
                )
                print(f"[layout] Loaded depth model: {mid}")
                return pipe
            except Exception as exc:
                last_err = exc
    raise RuntimeError(f"Could not load any Depth Anything V2 model: {last_err}")


def run_depth_model(pipe, pil_img: Image.Image) -> np.ndarray:
    """Run depth estimation and return float32 relative inverse depth at (H, W)."""
    W, H = pil_img.size
    out = pipe(pil_img)
    pred = out.get("predicted_depth", None)
    if pred is not None:
        arr = pred.detach().cpu().numpy().astype(np.float32)
        arr = np.squeeze(arr)
        if arr.ndim != 2:
            raise RuntimeError(f"Unexpected predicted_depth shape: {arr.shape}")
        if arr.shape != (H, W):
            arr = cv2.resize(arr, (W, H), interpolation=cv2.INTER_LINEAR)
    else:
        arr = np.asarray(out["depth"], dtype=np.float32)
        if arr.shape != (H, W):
            arr = cv2.resize(arr, (W, H), interpolation=cv2.INTER_LINEAR)
    if not np.all(np.isfinite(arr)):
        raise RuntimeError("Depth model returned non-finite values.")
    return arr


def build_camera(W: int, H: int, vfov_deg: float, pitch_up_deg: float, cam_z: float) -> dict:
    """Construct pinhole intrinsics and camera basis vectors in world coordinates (+x right, +y north, +z up)."""
    vfov_rad = math.radians(vfov_deg)
    pitch_rad = math.radians(pitch_up_deg)
    fy = (H * 0.5) / math.tan(vfov_rad * 0.5)
    fx = fy
    cx = W * 0.5
    cy = H * 0.5

    c_right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    c_fwd = np.array([0.0, math.cos(pitch_rad), math.sin(pitch_rad)], dtype=np.float64)
    c_up = np.array([0.0, -math.sin(pitch_rad), math.cos(pitch_rad)], dtype=np.float64)
    c_down = -c_up
    cam_pos = np.array([0.0, 0.0, float(cam_z)], dtype=np.float64)

    return {
        "W": W,
        "H": H,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "vfov_deg": float(vfov_deg),
        "vfov_rad": vfov_rad,
        "pitch_up_deg": float(pitch_up_deg),
        "pitch_rad": pitch_rad,
        "aspect": float(W) / float(H),
        "pos": cam_pos,
        "right": c_right,
        "fwd": c_fwd,
        "up": c_up,
        "down": c_down,
    }


def pixel_to_ray(cam: dict, u: np.ndarray | float, v: np.ndarray | float) -> np.ndarray:
    """Convert image pixel coordinates (u right, v down) to unit world ray directions."""
    x_c = (np.asarray(u, dtype=np.float64) - cam["cx"]) / cam["fx"]
    y_c = (np.asarray(v, dtype=np.float64) - cam["cy"]) / cam["fy"]
    d = (
        x_c[..., None] * cam["right"]
        + y_c[..., None] * cam["down"]
        + cam["fwd"]
    )
    norm = np.linalg.norm(d, axis=-1, keepdims=True)
    return d / np.maximum(norm, 1e-12)


def solve_anchor_distance(cam: dict, anchor: dict) -> tuple[float, np.ndarray]:
    """Solve distance D from camera to anchor base and 3D anchor_world via exact pinhole vertical triangulation."""
    bx, by = float(anchor["base_px"][0]), float(anchor["base_px"][1])
    tx, ty = float(anchor["top_px"][0]), float(anchor["top_px"][1])
    h_real = float(anchor["height_m"])
    if h_real <= 0 or not math.isfinite(h_real):
        raise ValueError(f"Invalid anchor height_m: {h_real}")

    r_base = pixel_to_ray(cam, bx * cam["W"], by * cam["H"])
    r_top = pixel_to_ray(cam, tx * cam["W"], ty * cam["H"])

    # P_top - P_base = [0, 0, h_real]  =>  t_top * r_top - t_base * r_base = [0, 0, h_real]
    A = np.column_stack([r_top, -r_base])
    b = np.array([0.0, 0.0, h_real], dtype=np.float64)
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    t_top, t_base = float(sol[0]), float(sol[1])

    if not (math.isfinite(t_base) and math.isfinite(t_top) and t_base > 0.0 and t_top > 0.0):
        raise RuntimeError(f"Non-finite or non-positive anchor distance solution: t_base={t_base}, t_top={t_top}")

    anchor_world = cam["pos"] + t_base * r_base
    return t_base, anchor_world


def segment_sky(
    rgb: np.ndarray,
    d_raw: np.ndarray,
    anchor: dict,
) -> np.ndarray:
    """Segment sky using top-border connectivity, smoothness, brightness, and depth model near-zero response."""
    H, W, _ = rgb.shape
    rgb_f = rgb.astype(np.float32) / 255.0
    gray = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]

    # Local smoothness via gradient magnitude on slightly blurred luminance
    gray_s = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gx = cv2.Sobel(gray_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_s, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    # Depth normalized to [0, 1]
    d_min = float(np.percentile(d_raw, 0.5))
    d_max = float(np.percentile(d_raw, 99.5))
    d_span = max(d_max - d_min, 1e-6)
    d_norm = np.clip((d_raw - d_min) / d_span, 0.0, 1.0)

    # Estimate anchor base rock depth for separation from sky
    bx, by = float(anchor["base_px"][0]), float(anchor["base_px"][1])
    tx, ty = float(anchor["top_px"][0]), float(anchor["top_px"][1])
    h_anch = max(abs(by - ty) * H, 10.0)
    cx_anch = 0.5 * (bx + tx) * W
    anch_x0 = max(0, int(cx_anch - 0.6 * h_anch))
    anch_x1 = min(W, int(cx_anch + 0.6 * h_anch))

    by_px = int(np.clip(by * H, 0, H - 1))
    bx_px = int(np.clip(bx * W, 0, W - 1))
    r0 = min(H - 1, by_px + max(2, int(0.01 * H)))
    r1 = min(H, by_px + max(8, int(0.04 * H)))
    c0 = max(0, bx_px - max(8, int(0.03 * W)))
    c1 = min(W, bx_px + max(8, int(0.03 * W)))
    d_anchor_rock = float(np.median(d_norm[r0:r1, c0:c1])) if (r1 > r0 and c1 > c0) else 0.2

    # Sample top strip outside anchor x-band for sky seed statistics
    top_h = max(8, int(0.06 * H))
    top_mask = np.zeros((H, W), dtype=bool)
    top_mask[:top_h, :] = True
    top_mask[:top_h, anch_x0:anch_x1] = False

    seed_mask = top_mask & (grad < 0.08) & (gray > 0.20)
    if np.count_nonzero(seed_mask) < 50:
        seed_mask = top_mask & (d_norm < 0.10)

    if np.count_nonzero(seed_mask) < 20:
        print("[layout] Warning: no clear sky detected in top border.")
        return np.zeros((H, W), dtype=bool)

    sky_d_med = float(np.median(d_norm[seed_mask]))
    sky_d_mad = float(np.median(np.abs(d_norm[seed_mask] - sky_d_med)))
    sky_l_p10 = float(np.percentile(gray[seed_mask], 10))

    # Depth threshold: low relative inverse depth, strictly below anchor rock depth
    d_thresh = sky_d_med + max(6.0 * sky_d_mad, 0.035)
    if d_anchor_rock > sky_d_med + 0.02:
        d_thresh = min(d_thresh, sky_d_med + 0.45 * (d_anchor_rock - sky_d_med))
    d_thresh = float(np.clip(d_thresh, 0.015, 0.14))

    lum_thresh = max(0.22, min(0.55, sky_l_p10 - 0.18))
    cand = (d_norm <= d_thresh) & (grad < 0.14) & (gray >= lum_thresh)

    # Also allow very low-depth smooth pixels even if slightly dimmer at dusk horizon
    cand |= (d_norm <= min(d_thresh * 0.65, sky_d_med + 0.02)) & (grad < 0.07) & (gray >= 0.18)

    # Close tiny speckles inside sky
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cand_u8 = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, k3)

    # Keep only connected components touching the top edge (row 0)
    n_lbl, labels = cv2.connectedComponents(cand_u8, connectivity=4)
    top_labels = np.unique(labels[0, :])
    top_labels = top_labels[top_labels > 0]
    if len(top_labels) == 0:
        return np.zeros((H, W), dtype=bool)

    sky_mask = np.isin(labels, top_labels)
    # Fill tiny enclosed holes inside sky (e.g. sensor noise), but not large foreground objects
    inv_u8 = (~sky_mask).astype(np.uint8)
    n_inv, inv_lbl, stats, _ = cv2.connectedComponentsWithStats(inv_u8, connectivity=4)
    for lbl in range(1, n_inv):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area < 0.0005 * H * W:
            # Check it doesn't touch bottom border
            if stats[lbl, cv2.CC_STAT_TOP] + stats[lbl, cv2.CC_STAT_HEIGHT] < H - 1:
                sky_mask[inv_lbl == lbl] = True

    return sky_mask


def calibrate_depth(
    d_raw: np.ndarray,
    rays: np.ndarray,
    cam: dict,
    D: float,
    anchor: dict,
    sea_box: list[float],
    sky_mask: np.ndarray,
    rgb: np.ndarray,
) -> tuple[float, float, dict]:
    """Solve inverse_depth = a * d_raw + b by balanced weighted least squares."""
    H, W = d_raw.shape
    xs = []
    ys = []
    ws = []
    groups = {}

    # 1. Sky pixels -> 0 (erode sky away from horizon boundary)
    if np.any(sky_mask):
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        sky_inner = cv2.erode(sky_mask.astype(np.uint8), k_erode) > 0
        if np.count_nonzero(sky_inner) < 100:
            sky_inner = sky_mask
        d_sky = d_raw[sky_inner].astype(np.float64)
        # Trim upper 10% in case of any haze/structure leak
        p90 = np.percentile(d_sky, 90)
        d_sky = d_sky[d_sky <= p90]
        if len(d_sky) > 4000:
            idx = np.linspace(0, len(d_sky) - 1, 4000, dtype=np.int64)
            d_sky = d_sky[idx]
        y_sky = np.zeros_like(d_sky)
        w_sky = np.full_like(d_sky, 1.0 / max(len(d_sky), 1))
        xs.append(d_sky)
        ys.append(y_sky)
        ws.append(w_sky)
        groups["sky"] = (d_sky, y_sky)

    # 2. Anchor base neighbourhood (rock directly below base_px) -> 1 / D
    bx, by = float(anchor["base_px"][0]), float(anchor["base_px"][1])
    u_b = bx * W
    v_b = by * H
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s_ch = hsv[..., 1].astype(np.float32) / 255.0
    v_ch = hsv[..., 2].astype(np.float32) / 255.0
    likely_white_or_black = ((v_ch > 0.72) & (s_ch < 0.18)) | (v_ch < 0.14)

    d_anch = np.array([], dtype=np.float64)
    for dy_hi in (0.045, 0.08, 0.12):
        y0 = int(np.clip(v_b + 0.008 * H, 0, H - 1))
        y1 = int(np.clip(v_b + dy_hi * H, y0 + 1, H))
        x0 = int(np.clip(u_b - 0.035 * W, 0, W - 1))
        x1 = int(np.clip(u_b + 0.035 * W, x0 + 1, W))
        patch_valid = (~sky_mask[y0:y1, x0:x1]) & (~likely_white_or_black[y0:y1, x0:x1])
        if np.count_nonzero(patch_valid) >= 25:
            d_anch = d_raw[y0:y1, x0:x1][patch_valid].astype(np.float64)
            break
    if len(d_anch) < 10:
        y0 = int(np.clip(v_b, 0, H - 1))
        y1 = int(np.clip(v_b + 0.05 * H, y0 + 1, H))
        x0 = int(np.clip(u_b - 0.04 * W, 0, W - 1))
        x1 = int(np.clip(u_b + 0.04 * W, x0 + 1, W))
        d_anch = d_raw[y0:y1, x0:x1][~sky_mask[y0:y1, x0:x1]].astype(np.float64)
    if len(d_anch) == 0:
        raise RuntimeError("No valid pixels found in anchor base neighbourhood for depth calibration.")

    # Trim extreme 15% tails in anchor patch
    lo, hi = np.percentile(d_anch, [15, 85])
    d_anch_trim = d_anch[(d_anch >= lo) & (d_anch <= hi)]
    if len(d_anch_trim) >= 5:
        d_anch = d_anch_trim
    y_anch = np.full_like(d_anch, 1.0 / D)
    w_anch = np.full_like(d_anch, 1.0 / max(len(d_anch), 1))
    xs.append(d_anch)
    ys.append(y_anch)
    ws.append(w_anch)
    groups["anchor"] = (d_anch, y_anch)

    # 3. Sea box pixels -> 1 / t_sea where ray meets z = 0
    sx0, sy0, sx1, sy1 = [float(v) for v in sea_box]
    if sx0 > sx1:
        sx0, sx1 = sx1, sx0
    if sy0 > sy1:
        sy0, sy1 = sy1, sy0
    ix0 = int(np.clip(math.floor(sx0 * W), 0, W - 1))
    ix1 = int(np.clip(math.ceil(sx1 * W), ix0 + 1, W))
    iy0 = int(np.clip(math.floor(sy0 * H), 0, H - 1))
    iy1 = int(np.clip(math.ceil(sy1 * H), iy0 + 1, H))

    sea_rays = rays[iy0:iy1, ix0:ix1]
    sea_d_patch = d_raw[iy0:iy1, ix0:ix1].astype(np.float64)
    sea_sky_patch = sky_mask[iy0:iy1, ix0:ix1]
    rz = sea_rays[..., 2]
    cam_z = cam["pos"][2]
    valid_sea = (~sea_sky_patch) & (rz < -1e-4)
    t_sea = np.where(valid_sea, -cam_z / np.minimum(rz, -1e-4), np.nan)
    valid_sea &= np.isfinite(t_sea) & (t_sea > 1.0) & (t_sea < 10.0 * D)

    if np.count_nonzero(valid_sea) < 10:
        raise RuntimeError("sea_px_box has fewer than 10 valid downward-pointing pixels.")

    d_sea = sea_d_patch[valid_sea]
    y_sea = 1.0 / t_sea[valid_sea]
    # Trim depth outliers within sea box (e.g. small stray rock corner)
    d_med = np.median(d_sea)
    d_mad = np.median(np.abs(d_sea - d_med))
    if d_mad > 1e-9:
        keep = np.abs(d_sea - d_med) <= 3.5 * d_mad
        if np.count_nonzero(keep) >= 10:
            d_sea = d_sea[keep]
            y_sea = y_sea[keep]
    if len(d_sea) > 4000:
        idx = np.linspace(0, len(d_sea) - 1, 4000, dtype=np.int64)
        d_sea = d_sea[idx]
        y_sea = y_sea[idx]
    w_sea = np.full_like(d_sea, 1.0 / max(len(d_sea), 1))
    xs.append(d_sea)
    ys.append(y_sea)
    ws.append(w_sea)
    groups["sea"] = (d_sea, y_sea)

    x_all = np.concatenate(xs)
    y_all = np.concatenate(ys)
    w_all = np.concatenate(ws)

    w_sqrt = np.sqrt(w_all)
    A = np.column_stack([x_all * w_sqrt, w_sqrt])
    rhs = y_all * w_sqrt
    params, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
    a, b = float(params[0]), float(params[1])

    if not (math.isfinite(a) and math.isfinite(b) and a > 0.0):
        raise RuntimeError(f"Invalid affine depth calibration: a={a}, b={b}")

    residuals = {}
    for name, (gx, gy) in groups.items():
        pred = a * gx + b
        err = pred - gy
        residuals[name] = {
            "mae_inv_m": float(np.mean(np.abs(err))),
            "rmse_inv_m": float(np.sqrt(np.mean(err * err))),
            "mean_pred_inv_m": float(np.mean(pred)),
            "mean_target_inv_m": float(np.mean(gy)),
        }
    all_err = (a * x_all + b) - y_all
    residuals["weighted_rmse_inv_m"] = float(np.sqrt(np.sum(w_all * all_err * all_err) / np.sum(w_all)))
    return a, b, residuals


def classify_pixels(
    rgb: np.ndarray,
    world_pts: np.ndarray,
    sky_mask: np.ndarray,
    anchor: dict,
    anchor_world: np.ndarray,
    sea_box: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify non-sky pixels into anchor/man-made (drop), sea, and terrain."""
    H, W, _ = rgb.shape
    non_sky = ~sky_mask

    # --- 1. Anchor & man-made / human mask ---
    bx, by = float(anchor["base_px"][0]), float(anchor["base_px"][1])
    tx, ty = float(anchor["top_px"][0]), float(anchor["top_px"][1])
    bx_px, by_px = bx * W, by * H
    tx_px, ty_px = tx * W, ty * H
    h_anch = max(abs(by_px - ty_px), 10.0)
    cx_anch = 0.5 * (bx_px + tx_px)
    w_base = max(abs(bx_px - tx_px), 0.45 * h_anch)
    w_wide = 1.6 * w_base

    ax0 = max(0, int(math.floor(cx_anch - 0.5 * w_wide)))
    ax1 = min(W, int(math.ceil(cx_anch + 0.5 * w_wide)))
    ay0 = max(0, int(math.floor(min(ty_px, by_px) - 0.08 * h_anch)))
    ay1 = min(H, int(math.ceil(max(ty_px, by_px) + 0.04 * h_anch)))

    core_x0 = max(0, int(math.floor(cx_anch - 0.5 * w_base)))
    core_x1 = min(W, int(math.ceil(cx_anch + 0.5 * w_base)))
    y_base_int = int(np.clip(round(max(ty_px, by_px)), 0, H - 1))

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h_deg = hsv[..., 0].astype(np.float32) * 2.0  # 0..360
    s_ch = hsv[..., 1].astype(np.float32) / 255.0
    v_ch = hsv[..., 2].astype(np.float32) / 255.0

    is_white_wall = (v_ch > 0.62) & (s_ch < 0.22)
    is_sat_red = ((h_deg < 18.0) | (h_deg > 342.0)) & (s_ch > 0.30) & (v_ch > 0.14)
    is_near_black = v_ch < 0.16

    wide_box = np.zeros((H, W), dtype=bool)
    wide_box[ay0:ay1, ax0:ax1] = True

    core_above_base = np.zeros((H, W), dtype=bool)
    core_above_base[ay0:y_base_int, core_x0:core_x1] = True

    above_base_row = np.zeros((H, W), dtype=bool)
    above_base_row[ay0 : min(H, y_base_int + max(2, int(0.01 * h_anch))), ax0:ax1] = True

    world_z = world_pts[..., 2]
    elevated_in_box = above_base_row & (world_z > (anchor_world[2] + 0.30))

    anchor_mask = non_sky & (
        core_above_base
        | elevated_in_box
        | (wide_box & (is_white_wall | is_sat_red | is_near_black))
    )

    # Also catch any remaining structure inside the widened box above base_px that has sky directly above it
    # (handles side sheds, railings, towers with shaded walls)
    sky_cum = np.cumsum(sky_mask, axis=0) > 0
    anchor_mask |= non_sky & above_base_row & sky_cum

    # Clean up thin edges / windows inside anchor mask
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    am_u8 = cv2.morphologyEx(anchor_mask.astype(np.uint8), cv2.MORPH_CLOSE, k5)
    am_u8 = cv2.dilate(am_u8, k3, iterations=1)
    anchor_mask = (am_u8 > 0) & non_sky

    # --- 2. Sea mask ---
    sx0, sy0, sx1, sy1 = [float(v) for v in sea_box]
    if sx0 > sx1:
        sx0, sx1 = sx1, sx0
    if sy0 > sy1:
        sy0, sy1 = sy1, sy0
    ix0 = int(np.clip(math.floor(sx0 * W), 0, W - 1))
    ix1 = int(np.clip(math.ceil(sx1 * W), ix0 + 1, W))
    iy0 = int(np.clip(math.floor(sy0 * H), 0, H - 1))
    iy1 = int(np.clip(math.ceil(sy1 * H), iy0 + 1, H))

    sea_seed = np.zeros((H, W), dtype=bool)
    sea_seed[iy0:iy1, ix0:ix1] = True
    sea_seed &= non_sky & (~anchor_mask)

    rgb_f = rgb.astype(np.float32) / 255.0
    r_c, g_c, b_c = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
    gray = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c

    # Local texture (9x9 local std)
    mean_g = cv2.blur(gray, (9, 9))
    mean_g2 = cv2.blur(gray * gray, (9, 9))
    local_std = np.sqrt(np.maximum(mean_g2 - mean_g * mean_g, 0.0))

    # Bluish-grey colour test (also calibrated loosely to sea_seed colour)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    if np.any(sea_seed):
        sea_lab_med = np.median(lab[sea_seed], axis=0)
        lab_dist = np.linalg.norm(lab - sea_lab_med, axis=-1)
        similar_to_seed = lab_dist < 22.0
    else:
        similar_to_seed = np.zeros((H, W), dtype=bool)

    bluish_grey = (b_c >= r_c - 0.05) | ((s_ch < 0.22) & (b_c >= r_c - 0.08)) | similar_to_seed
    low_texture = local_std < 0.12
    low_z = world_z <= 0.7

    sea_cand = (non_sky & (~anchor_mask) & low_z & bluish_grey & low_texture) | sea_seed
    n_lbl, labels = cv2.connectedComponents(sea_cand.astype(np.uint8), connectivity=8)
    seed_labels = np.unique(labels[sea_seed])
    seed_labels = seed_labels[seed_labels > 0]
    sea_mask = np.isin(labels, seed_labels) | sea_seed

    # Close small foam holes inside connected sea (only where z <= 0.7)
    sea_closed = cv2.morphologyEx(sea_mask.astype(np.uint8), cv2.MORPH_CLOSE, k5) > 0
    sea_mask = (sea_closed & non_sky & (~anchor_mask) & low_z) | sea_seed

    terrain_mask = non_sky & (~anchor_mask) & (~sea_mask)
    return anchor_mask, sea_mask, terrain_mask


def splat_highest_to_grid(
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    pts_z: np.ndarray,
    pts_rad: np.ndarray,
    tile_min_x: float,
    tile_min_y: float,
    size_m: float,
    res: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Splat points as circular discs of radius pts_rad keeping the highest z per cell.

    Returns (seen_mask, best_point_index_grid) where best_point_index_grid is -1 if unseen.
    """
    cell_m = size_m / float(res)
    col = np.floor((pts_x - tile_min_x) / cell_m).astype(np.int64)
    row = np.floor((tile_min_y + size_m - pts_y) / cell_m).astype(np.int64)

    in_bounds = (col >= 0) & (col < res) & (row >= 0) & (row < res) & np.isfinite(pts_z)
    if not np.any(in_bounds):
        return np.zeros((res, res), dtype=bool), np.full((res, res), -1, dtype=np.int64)

    idx_valid = np.nonzero(in_bounds)[0].astype(np.int64)
    col_v = col[in_bounds]
    row_v = row[in_bounds]
    z_v = pts_z[in_bounds]
    rad_v = pts_rad[in_bounds]

    # Pack (quantized_z << 26) | point_index into strictly positive int64
    if len(pts_x) >= (1 << 26):
        raise RuntimeError(f"Point count {len(pts_x)} exceeds 26-bit index capacity.")
    z_q = np.clip(np.round((z_v + 1000.0) * 10000.0), 1, (1 << 36) - 1).astype(np.int64)
    keys_v = (z_q << 26) | idx_valid

    key_grid = np.zeros((res, res), dtype=np.int64)
    unique_rads = np.unique(rad_v)
    for r in unique_rads:
        m = rad_v == r
        g = np.zeros((res, res), dtype=np.int64)
        np.maximum.at(g, (row_v[m], col_v[m]), keys_v[m])
        if r > 0:
            yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
            fp = (xx * xx + yy * yy) <= (r * r)
            g = maximum_filter(g, footprint=fp, mode="constant", cval=0)
        np.maximum(key_grid, g, out=key_grid)

    seen = key_grid > 0
    best_idx = np.full((res, res), -1, dtype=np.int64)
    best_idx[seen] = key_grid[seen] & ((1 << 26) - 1)
    return seen, best_idx


def build_macro_height(
    terrain_z: np.ndarray,
    cell_is_terrain: np.ndarray,
    cell_is_sea: np.ndarray,
    tile_min_x: float,
    tile_min_y: float,
    size_m: float,
    res: int,
    cam: dict,
) -> np.ndarray:
    """Fill unseen plan cells (occluded, beyond skyline, outside wedge, sea) and smooth macro height."""
    cell_m = size_m / float(res)
    cam_x, cam_y, cam_z = cam["pos"]

    # Grid cell center coordinates (row 0 = north, col 0 = west)
    xs = tile_min_x + (np.arange(res, dtype=np.float64) + 0.5) * cell_m
    ys = tile_min_y + size_m - (np.arange(res, dtype=np.float64) + 0.5) * cell_m
    X, Y = np.meshgrid(xs, ys)

    dx = X - cam_x
    dy = Y - cam_y
    R = np.hypot(dx, dy)
    AZ = np.arctan2(dx, dy)  # 0 = north (+y), + = right (+x)

    # Horizontal half-FOV of camera frame
    az_max = math.atan((cam["W"] * 0.5 / cam["fx"]) / max(math.cos(cam["pitch_rad"]), 0.15))
    in_wedge = (dy > 0.0) & (np.abs(AZ) <= az_max)

    # --- 1. Polar analysis inside view wedge: horizon sight-line slope and skyline range ---
    n_az = 1024
    n_r = 1024
    r_max = float(np.max(R)) + 1.0

    ia_grid = np.clip(np.floor((AZ + az_max) / (2.0 * az_max) * n_az).astype(np.int64), 0, n_az - 1)
    ir_grid = np.clip(np.floor((R / r_max) * n_r).astype(np.int64), 0, n_r - 1)

    seen_in_w = cell_is_terrain & in_wedge
    slope_bin = np.full((n_az, n_r), -np.inf, dtype=np.float64)
    if np.any(seen_in_w):
        slopes_seen = (terrain_z[seen_in_w].astype(np.float64) - cam_z) / np.maximum(R[seen_in_w], 0.5)
        np.maximum.at(slope_bin, (ia_grid[seen_in_w], ir_grid[seen_in_w]), slopes_seen)

    # Slight 3-bin azimuth dilation of occluder slopes to prevent single-ray cracks
    slope_bin_dil = maximum_filter(slope_bin, size=(3, 1), mode="nearest")
    # Cumulative max along range: highest sight-line slope from camera over any nearer occluder
    s_horizon = np.maximum.accumulate(slope_bin_dil, axis=1)

    # Skyline range r_sky(az), first-seen range r_first(az), and crest height z_crest(az)
    r_sky = np.full(n_az, np.nan, dtype=np.float64)
    r_first = np.full(n_az, np.nan, dtype=np.float64)
    z_crest = np.full(n_az, np.nan, dtype=np.float64)

    ia_seen = ia_grid[seen_in_w]
    r_seen = R[seen_in_w]
    z_seen = terrain_z[seen_in_w].astype(np.float64)

    # Sort by azimuth bin for fast vectorized per-bin statistics
    order = np.argsort(ia_seen)
    ia_s = ia_seen[order]
    r_s = r_seen[order]
    z_s = z_seen[order]
    uniq_ia, start_idx, counts = np.unique(ia_s, return_index=True, return_counts=True)
    for u_ia, s_i, cnt in zip(uniq_ia, start_idx, counts):
        rv = r_s[s_i : s_i + cnt]
        zv = z_s[s_i : s_i + cnt]
        r_hi = float(np.percentile(rv, 98))
        r_lo = float(np.percentile(rv, 2))
        r_sky[u_ia] = r_hi
        r_first[u_ia] = r_lo
        near_crest = rv >= (r_hi - 5.0)
        if np.any(near_crest):
            z_crest[u_ia] = float(np.percentile(zv[near_crest], 85))
        else:
            z_crest[u_ia] = float(np.max(zv))

    # Interpolate any missing azimuth bins and smooth gently
    idx_all = np.arange(n_az, dtype=np.float64)
    valid_sky = np.isfinite(r_sky)
    if np.any(valid_sky):
        r_sky = np.interp(idx_all, idx_all[valid_sky], r_sky[valid_sky])
        r_first = np.interp(idx_all, idx_all[valid_sky], r_first[valid_sky])
        z_crest = np.interp(idx_all, idx_all[valid_sky], z_crest[valid_sky])
        r_sky = gaussian_filter1d(median_filter(r_sky, size=9, mode="nearest"), sigma=3.0, mode="nearest")
        z_crest = gaussian_filter1d(median_filter(z_crest, size=9, mode="nearest"), sigma=3.0, mode="nearest")
    else:
        r_sky[:] = 0.5 * size_m
        r_first[:] = 4.0
        z_crest[:] = cam_z

    r_sky_map = r_sky[ia_grid]
    r_first_map = r_first[ia_grid]
    z_crest_map = z_crest[ia_grid]

    # Line-of-sight upper bound for hidden cells inside view wedge
    s_hor_map = s_horizon[ia_grid, ir_grid]
    has_occ = np.isfinite(s_hor_map)
    z_los_max = np.where(has_occ, cam_z + R * s_hor_map - 0.05, np.inf)

    # Bottom-of-frame sight line for unseen cells closer than first seen rock
    pitch_bot = cam["pitch_rad"] - 0.5 * cam["vfov_rad"]
    z_bot_frame = cam_z + R * math.tan(pitch_bot)
    before_first = in_wedge & (R < r_first_map) & (~cell_is_terrain) & (~cell_is_sea)
    z_los_max = np.where(before_first, np.minimum(z_los_max, z_bot_frame - 0.05), z_los_max)

    in_wedge_front = in_wedge & (R <= r_sky_map)
    beyond_skyline = in_wedge & (R > r_sky_map)
    outside_wedge = ~in_wedge

    # --- 2. Fill occluded cells inside view wedge (front) by iterative normalized convolution ---
    z_cam_ground = cam_z - 1.6
    cam_foot_seed = (R <= 2.2) & (~cell_is_terrain) & (~cell_is_sea)

    known_mask = cell_is_terrain | cell_is_sea | cam_foot_seed
    z_known = np.zeros((res, res), dtype=np.float64)
    z_known[cell_is_terrain] = terrain_z[cell_is_terrain].astype(np.float64)
    z_known[cell_is_sea] = -1.5
    z_known[cam_foot_seed] = z_cam_ground

    # Multi-scale normalized convolution initialization so even wide occluded valleys get smooth seeds
    z_work = z_known.copy()
    unfilled = in_wedge_front & (~known_mask)
    num_base = np.where(known_mask, z_known, 0.0)
    den_base = known_mask.astype(np.float64)
    init_done = known_mask.copy()
    for sig in (6.0, 16.0, 40.0, 96.0):
        rem = unfilled & (~init_done)
        if not np.any(rem):
            break
        ns = gaussian_filter(num_base, sigma=sig, mode="nearest")
        ds = gaussian_filter(den_base, sigma=sig, mode="nearest")
        ok = rem & (ds > 1e-4)
        z_work[ok] = ns[ok] / ds[ok]
        init_done[ok] = True
    still_rem = unfilled & (~init_done)
    if np.any(still_rem):
        z_work[still_rem] = float(np.median(z_known[known_mask])) if np.any(known_mask) else 0.0

    # Clamp initial fill to line of sight
    z_work[unfilled] = np.minimum(z_work[unfilled], z_los_max[unfilled])

    # Iterative relaxation with sight-line clamping (harmonic-like smooth fill)
    for sig, n_iter in ((8.0, 10), (4.0, 10), (2.0, 8)):
        for _ in range(n_iter):
            blurred = gaussian_filter(z_work, sigma=sig, mode="nearest")
            z_work[unfilled] = np.minimum(blurred[unfilled], z_los_max[unfilled])
            z_work[known_mask] = z_known[known_mask]

    # --- 3. Beyond the skyline: 8 m plateau at crest height, then 25 deg slope to z = -2 ---
    d_past = np.maximum(R - r_sky_map, 0.0)
    slope_25 = math.tan(math.radians(25.0))
    z_beyond = np.where(
        d_past <= 8.0,
        z_crest_map,
        np.maximum(z_crest_map - (d_past - 8.0) * slope_25, -2.0),
    )
    # Keep behind-skyline terrain hidden below the crest sight line
    z_beyond = np.minimum(z_beyond, z_los_max)
    beyond_unseen = beyond_skyline & (~cell_is_terrain) & (~cell_is_sea)
    z_work[beyond_unseen] = z_beyond[beyond_unseen]

    # --- 4. Outside view wedge: extend nearest in-wedge profile for 10 m, then slope 20 deg to z = -2 ---
    dist_px, nearest_idx = distance_transform_edt(~in_wedge, return_indices=True)
    dist_m = dist_px * cell_m
    z_near = z_work[nearest_idx[0], nearest_idx[1]]
    near_is_sea = cell_is_sea[nearest_idx[0], nearest_idx[1]]
    slope_20 = math.tan(math.radians(20.0))

    z_out = np.where(
        near_is_sea,
        -1.5,
        np.where(
            dist_m <= 10.0,
            z_near,
            np.maximum(z_near - (dist_m - 10.0) * slope_20, -2.0),
        ),
    )
    out_unseen = outside_wedge & (~cell_is_terrain) & (~cell_is_sea)
    z_work[out_unseen] = z_out[out_unseen]

    # Keep rock under and just around the camera at camera z - 1.6
    near_cam = (R <= 5.0) & (~cell_is_terrain) & (~cell_is_sea)
    if np.any(near_cam):
        w_cam = np.clip((5.0 - R[near_cam]) / 3.0, 0.0, 1.0)
        w_cam = w_cam * w_cam * (3.0 - 2.0 * w_cam)  # smoothstep
        blended = w_cam * z_cam_ground + (1.0 - w_cam) * z_work[near_cam]
        # Respect sight line in front of camera
        blended = np.minimum(blended, z_los_max[near_cam])
        z_work[near_cam] = blended

    # --- 5. Sea cells at z = -1.5 ---
    z_work[cell_is_sea] = -1.5

    # --- 6. Smooth with 0.8 m Gaussian (preserves > 3 m boulder forms) ---
    sigma_px = 0.8 / cell_m
    macro = gaussian_filter(z_work, sigma=sigma_px, mode="nearest").astype(np.float32)
    return macro


def make_hillshade(macro: np.ndarray, rock_mask: np.ndarray, cell_m: float) -> np.ndarray:
    """Render a shaded relief RGB image of macro.npy."""
    # row increases southward (-y), col increases eastward (+x)
    dz_drow, dz_dcol = np.gradient(macro.astype(np.float64), cell_m)
    dz_dx = dz_dcol
    dz_dy = -dz_drow

    nx = -dz_dx
    ny = -dz_dy
    nz = np.ones_like(nx)
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx /= n_len
    ny /= n_len
    nz /= n_len

    # Low sun from WSW for strong relief readability
    sun_az = math.radians(-115.0)
    sun_el = math.radians(28.0)
    lx = math.cos(sun_el) * math.sin(sun_az)
    ly = math.cos(sun_el) * math.cos(sun_az)
    lz = math.sin(sun_el)

    shade = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    shade = 0.25 + 0.75 * shade

    # Subtle elevation tint on rock
    z_rock = macro[rock_mask]
    z_lo = float(np.percentile(z_rock, 2)) if len(z_rock) > 0 else 0.0
    z_hi = float(np.percentile(z_rock, 98)) if len(z_rock) > 0 else 10.0
    z_t = np.clip((macro - z_lo) / max(z_hi - z_lo, 1e-3), 0.0, 1.0)

    r = shade * (145.0 + 70.0 * z_t)
    g = shade * (135.0 + 65.0 * z_t)
    b = shade * (120.0 + 60.0 * z_t)

    # Subtle 2 m contour lines on rock
    contour = np.abs(((macro + 100.0) % 2.0) - 1.0) > 0.96
    r = np.where(contour & rock_mask, r * 0.72, r)
    g = np.where(contour & rock_mask, g * 0.72, g)
    b = np.where(contour & rock_mask, b * 0.72, b)

    img = np.stack([r, g, b], axis=-1)
    # Sea colour
    img[~rock_mask] = np.array([32.0, 48.0, 64.0])
    return np.clip(img, 0, 255).astype(np.uint8)


def world_to_grid_px(
    x: float, y: float, tile_min_x: float, tile_min_y: float, size_m: float, res: int
) -> tuple[int, int]:
    """Convert world (x, y) to plan grid (col, row)."""
    cell_m = size_m / float(res)
    col = int(round((x - tile_min_x) / cell_m - 0.5))
    row = int(round((tile_min_y + size_m - y) / cell_m - 0.5))
    return col, row


def save_preview(
    out_path: Path,
    rgb: np.ndarray,
    sky_mask: np.ndarray,
    sea_mask: np.ndarray,
    anchor_mask: np.ndarray,
    anchor: dict,
    sea_box: list[float],
    ortho: np.ndarray,
    macro: np.ndarray,
    rock_mask: np.ndarray,
    tile_min_x: float,
    tile_min_y: float,
    size_m: float,
    res: int,
    cam: dict,
    anchor_world: np.ndarray,
) -> None:
    """Create side-by-side preview: tinted photo | ortho.png | shaded relief with camera/wedge/anchor."""
    H, W, _ = rgb.shape
    tinted = rgb.astype(np.float32)
    tinted[sky_mask] = tinted[sky_mask] * 0.62 + np.array([90.0, 180.0, 255.0]) * 0.38
    tinted[sea_mask] = tinted[sea_mask] * 0.50 + np.array([20.0, 80.0, 230.0]) * 0.50
    tinted[anchor_mask] = tinted[anchor_mask] * 0.45 + np.array([255.0, 50.0, 30.0]) * 0.55
    p1 = np.clip(tinted, 0, 255).astype(np.uint8)

    # Draw anchor base/top and sea box on photo panel
    bx, by = int(round(anchor["base_px"][0] * W)), int(round(anchor["base_px"][1] * H))
    tx, ty = int(round(anchor["top_px"][0] * W)), int(round(anchor["top_px"][1] * H))
    cv2.line(p1, (bx, by), (tx, ty), (255, 255, 0), 2, cv2.LINE_AA)
    cv2.circle(p1, (bx, by), 5, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.circle(p1, (tx, ty), 5, (255, 255, 0), -1, cv2.LINE_AA)
    sx0, sy0, sx1, sy1 = [float(v) for v in sea_box]
    cv2.rectangle(
        p1,
        (int(round(min(sx0, sx1) * W)), int(round(min(sy0, sy1) * H))),
        (int(round(max(sx0, sx1) * W)), int(round(max(sy0, sy1) * H))),
        (0, 220, 255),
        2,
    )

    cell_m = size_m / float(res)
    p3 = make_hillshade(macro, rock_mask, cell_m)

    # Overlay camera, view wedge, and anchor on hillshade
    cam_c, cam_r = world_to_grid_px(cam["pos"][0], cam["pos"][1], tile_min_x, tile_min_y, size_m, res)
    az_max = math.atan((cam["W"] * 0.5 / cam["fx"]) / max(math.cos(cam["pitch_rad"]), 0.15))
    ray_len = size_m * 1.4
    for sign in (-1.0, 1.0):
        ex = cam["pos"][0] + ray_len * math.sin(sign * az_max)
        ey = cam["pos"][1] + ray_len * math.cos(sign * az_max)
        ec, er = world_to_grid_px(ex, ey, tile_min_x, tile_min_y, size_m, res)
        cv2.line(p3, (cam_c, cam_r), (ec, er), (255, 240, 40), 2, cv2.LINE_AA)

    anc_c, anc_r = world_to_grid_px(anchor_world[0], anchor_world[1], tile_min_x, tile_min_y, size_m, res)
    cv2.circle(p3, (cam_c, cam_r), 10, (0, 255, 120), -1, cv2.LINE_AA)
    cv2.circle(p3, (cam_c, cam_r), 10, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(
        p3, "CAM", (max(5, cam_c + 14), max(24, cam_r + 6)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 120), 2, cv2.LINE_AA,
    )
    if 0 <= anc_c < res and 0 <= anc_r < res:
        cv2.drawMarker(p3, (anc_c, anc_r), (255, 60, 40), cv2.MARKER_CROSS, 24, 3, cv2.LINE_AA)
        cv2.circle(p3, (anc_c, anc_r), 10, (255, 240, 60), 2, cv2.LINE_AA)
        cv2.putText(
            p3, "ANCHOR", (min(res - 110, anc_c + 14), max(24, anc_r - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 240, 60), 2, cv2.LINE_AA,
        )

    # Resize all three panels to uniform height
    panel_h = 640
    p1_r = cv2.resize(p1, (int(round(panel_h * W / H)), panel_h), interpolation=cv2.INTER_AREA)
    p2_r = cv2.resize(ortho, (panel_h, panel_h), interpolation=cv2.INTER_AREA)
    p3_r = cv2.resize(p3, (panel_h, panel_h), interpolation=cv2.INTER_AREA)

    for panel, title in (
        (p1_r, "Photo + masks (sky/sea/anchor)"),
        (p2_r, "ortho.png (magenta=unseen)"),
        (p3_r, "macro hillshade + wedge + anchor"),
    ):
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 30), (20, 20, 20), -1)
        cv2.putText(panel, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 1, cv2.LINE_AA)

    combined = np.concatenate([p1_r, p2_r, p3_r], axis=1)
    Image.fromarray(combined).save(out_path, quality=92)


def reproject_and_check_skyline(
    out_path: Path,
    rgb: np.ndarray,
    sky_mask: np.ndarray,
    anchor_mask: np.ndarray,
    macro: np.ndarray,
    rock_mask: np.ndarray,
    ortho: np.ndarray,
    tile_min_x: float,
    tile_min_y: float,
    size_m: float,
    res: int,
    cam: dict,
) -> float:
    """Z-buffer point render of macro grid into camera; save side-by-side and return skyline MAD (% of H)."""
    H, W, _ = rgb.shape
    cell_m = size_m / float(res)

    xs = tile_min_x + (np.arange(res, dtype=np.float64) + 0.5) * cell_m
    ys = tile_min_y + size_m - (np.arange(res, dtype=np.float64) + 0.5) * cell_m
    X, Y = np.meshgrid(xs, ys)
    # Render sea at z = 0, rock at macro height
    Z = np.where(rock_mask, macro.astype(np.float64), 0.0)

    dx = X - cam["pos"][0]
    dy = Y - cam["pos"][1]
    dz = Z - cam["pos"][2]

    z_cam = dx * cam["fwd"][0] + dy * cam["fwd"][1] + dz * cam["fwd"][2]
    x_cam = dx * cam["right"][0] + dy * cam["right"][1] + dz * cam["right"][2]
    y_cam = dx * cam["down"][0] + dy * cam["down"][1] + dz * cam["down"][2]

    valid = z_cam > 0.5
    u = np.where(valid, cam["fx"] * (x_cam / np.maximum(z_cam, 0.5)) + cam["cx"], -100.0)
    v = np.where(valid, cam["fy"] * (y_cam / np.maximum(z_cam, 0.5)) + cam["cy"], -100.0)

    ui = np.round(u).astype(np.int64)
    vi = np.round(v).astype(np.int64)
    in_img = valid & (ui >= -12) & (ui < W + 12) & (vi >= -12) & (vi < H + 12)

    flat_ortho = ortho.reshape(-1, 3)
    flat_idx = np.nonzero(in_img.ravel())[0].astype(np.int64)
    ui_v = ui.ravel()[flat_idx]
    vi_v = vi.ravel()[flat_idx]
    zc_v = z_cam.ravel()[flat_idx]

    # Splat radius in image pixels based on grid cell angular size
    rad_v = np.clip(np.ceil(0.85 * cam["fx"] * cell_m / zc_v).astype(np.int64), 0, 10)

    # Larger inv_z_cam = closer to camera wins
    inv_z_q = np.clip(np.round((1.0 / zc_v) * 1e8), 1, (1 << 36) - 1).astype(np.int64)
    keys_v = (inv_z_q << 26) | flat_idx

    # Clip center coordinates slightly inside padded canvas for clean edge splats
    pad = 12
    Hp, Wp = H + 2 * pad, W + 2 * pad
    ui_p = ui_v + pad
    vi_p = vi_v + pad
    ok_p = (ui_p >= 0) & (ui_p < Wp) & (vi_p >= 0) & (vi_p < Hp)
    ui_p = ui_p[ok_p]
    vi_p = vi_p[ok_p]
    rad_p = rad_v[ok_p]
    keys_p = keys_v[ok_p]

    key_buf = np.zeros((Hp, Wp), dtype=np.int64)
    for r in np.unique(rad_p):
        m = rad_p == r
        g = np.zeros((Hp, Wp), dtype=np.int64)
        np.maximum.at(g, (vi_p[m], ui_p[m]), keys_p[m])
        if r > 0:
            g = maximum_filter(g, size=int(2 * r + 1), mode="constant", cval=0)
        np.maximum(key_buf, g, out=key_buf)

    key_crop = key_buf[pad : pad + H, pad : pad + W]
    hit = key_crop > 0
    reproj = np.full((H, W, 3), np.array([196, 214, 232], dtype=np.uint8), dtype=np.uint8)
    hit_idx = key_crop[hit] & ((1 << 26) - 1)
    reproj[hit] = flat_ortho[hit_idx]

    # Skyline comparison per column (photo terrain vs reprojected surface)
    photo_terrain_or_sea = (~sky_mask) & (~anchor_mask)
    photo_has_sky = np.any(sky_mask, axis=0)
    photo_has_ground = np.any(photo_terrain_or_sea, axis=0)
    reproj_has_hit = np.any(hit, axis=0)

    v_photo = np.argmax(photo_terrain_or_sea, axis=0).astype(np.float64)
    v_reproj = np.argmax(hit, axis=0).astype(np.float64)

    comp_cols = photo_has_sky & photo_has_ground & reproj_has_hit & (v_photo > 0)
    if np.any(comp_cols):
        skyline_mad_pct = float(100.0 * np.mean(np.abs(v_reproj[comp_cols] - v_photo[comp_cols])) / H)
    else:
        skyline_mad_pct = float("nan")

    # Side-by-side comparison image
    left = rgb.copy()
    right = reproj.copy()
    cv2.rectangle(left, (0, 0), (W, 30), (20, 20, 20), -1)
    cv2.putText(left, "Original photo", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.rectangle(right, (0, 0), (W, 30), (20, 20, 20), -1)
    cv2.putText(
        right,
        f"Macro reprojection (skyline MAD: {skyline_mad_pct:.2f}% H)",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    side_by_side = np.concatenate([left, right], axis=1)
    Image.fromarray(side_by_side).save(out_path, quality=92)
    return skyline_mad_pct


def main() -> None:
    parser = argparse.ArgumentParser(description="Build metric plan layout from photo.png and scene.json.")
    parser.add_argument("--work", required=True, help="Work folder containing photo.png and scene.json.")
    args = parser.parse_args()

    work = Path(args.work)
    photo_path = work / "photo.png"
    scene_path = work / "scene.json"
    if not photo_path.is_file():
        raise FileNotFoundError(f"Missing input photo: {photo_path}")
    if not scene_path.is_file():
        raise FileNotFoundError(f"Missing input scene file: {scene_path}")

    with open(scene_path, "r", encoding="utf-8") as f:
        scene = json.load(f)

    vfov_deg = float(scene["vfov_deg"])
    pitch_up_deg = float(scene["pitch_up_deg"])
    cam_z = float(scene["camera_height_above_sea_m"])
    anchor = scene["anchor"]
    sea_box = scene["sea_px_box"]

    if cam_z <= 0.0 or not math.isfinite(cam_z):
        print(f"[layout] Error: invalid camera_height_above_sea_m={cam_z}", file=sys.stderr)
        sys.exit(1)

    pil_img = Image.open(photo_path).convert("RGB")
    rgb = np.asarray(pil_img, dtype=np.uint8)
    H, W, _ = rgb.shape
    print(f"[layout] Loaded photo {photo_path} ({W}x{H}), vfov={vfov_deg} deg, pitch={pitch_up_deg} deg, cam_z={cam_z} m")

    # Step 1: Camera
    cam = build_camera(W, H, vfov_deg, pitch_up_deg, cam_z)

    # Step 2: Anchor distance D and anchor_world
    D, anchor_world = solve_anchor_distance(cam, anchor)
    if not (math.isfinite(D) and D > 0.0 and np.all(np.isfinite(anchor_world))):
        print(f"[layout] Error: non-finite anchor distance D={D} or anchor_world={anchor_world}", file=sys.stderr)
        sys.exit(1)
    print(
        f"[layout] Anchor distance D = {D:.3f} m; "
        f"anchor_world = [{anchor_world[0]:.3f}, {anchor_world[1]:.3f}, {anchor_world[2]:.3f}] m"
    )

    # Step 3: Depth model, sky segmentation, and least-squares affine calibration
    pipe = load_depth_model()
    d_raw = run_depth_model(pipe, pil_img)
    print(f"[layout] Raw depth model range: [{float(d_raw.min()):.4f}, {float(d_raw.max()):.4f}]")

    sky_mask = segment_sky(rgb, d_raw, anchor)
    print(f"[layout] Sky mask share: {100.0 * np.mean(sky_mask):.2f}%")

    # Precompute unit rays for every pixel
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64) + 0.5, np.arange(H, dtype=np.float64) + 0.5)
    rays = pixel_to_ray(cam, uu, vv)

    a, b, residuals = calibrate_depth(d_raw, rays, cam, D, anchor, sea_box, sky_mask, rgb)
    print(f"[layout] Depth calibration: inv_depth = {a:.6e} * model + {b:.6e}")
    for gname in ("sky", "anchor", "sea"):
        if gname in residuals:
            rinfo = residuals[gname]
            extra = ""
            if gname == "anchor" and rinfo["mean_pred_inv_m"] > 1e-6:
                extra = f" (pred D={1.0 / rinfo['mean_pred_inv_m']:.2f} m vs {D:.2f} m)"
            elif gname == "sea" and rinfo["mean_pred_inv_m"] > 1e-6:
                extra = f" (pred mean dist={1.0 / rinfo['mean_pred_inv_m']:.2f} m vs {1.0 / rinfo['mean_target_inv_m']:.2f} m)"
            print(
                f"[layout]   residual[{gname}]: MAE={rinfo['mae_inv_m']:.6f} 1/m, "
                f"RMSE={rinfo['rmse_inv_m']:.6f} 1/m{extra}"
            )
    print(f"[layout]   weighted RMSE = {residuals['weighted_rmse_inv_m']:.6f} 1/m")

    # Clamp depth to [4, 4*D] metres
    inv_depth = a * d_raw.astype(np.float64) + b
    inv_min = 1.0 / (4.0 * D)
    inv_max = 1.0 / 4.0
    depth_m = 1.0 / np.clip(inv_depth, inv_min, inv_max)

    # Step 4: Unproject every non-sky pixel to world points and classify
    world_pts = cam["pos"][None, None, :] + depth_m[..., None] * rays
    anchor_mask, sea_mask, terrain_mask = classify_pixels(rgb, world_pts, sky_mask, anchor, anchor_world, sea_box)
    print(
        f"[layout] Pixel classes: sky={100.0 * np.mean(sky_mask):.1f}%, "
        f"anchor={100.0 * np.mean(anchor_mask):.1f}%, "
        f"sea={100.0 * np.mean(sea_mask):.1f}%, "
        f"terrain={100.0 * np.mean(terrain_mask):.1f}%"
    )

    # Dilate sky by 2 px before terrain splatting to avoid horizon depth-bleed floaters
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sky_rim = cv2.dilate(sky_mask.astype(np.uint8), k3, iterations=1) > 0
    splat_terrain_mask = terrain_mask & (~sky_rim)

    # Step 5: Plan tile
    res = 1024
    size_m = float(round(1.25 * D / 10.0) * 10.0)
    if not (math.isfinite(size_m) and size_m >= 10.0):
        print(f"[layout] Error: invalid tile size_m={size_m}", file=sys.stderr)
        sys.exit(1)
    tile_min_x = -0.5 * size_m
    tile_min_y = -0.04 * size_m
    cell_m = size_m / float(res)
    print(
        f"[layout] Plan tile: size_m={size_m:.1f} m, res={res}, cell={cell_m:.4f} m, "
        f"tile_min_xy=[{tile_min_x:.2f}, {tile_min_y:.2f}]"
    )

    # Step 6a & 7: Splat terrain and sea points as distance-scaled discs (highest z wins)
    t_pts = world_pts[splat_terrain_mask]
    t_dist = depth_m[splat_terrain_mask]
    t_rgb = rgb[splat_terrain_mask]
    t_rad = np.clip(np.round(2.4 * (t_dist / cam["fx"]) / cell_m).astype(np.int64), 0, 6)

    seen_terrain, best_t_idx = splat_highest_to_grid(
        t_pts[:, 0], t_pts[:, 1], t_pts[:, 2], t_rad,
        tile_min_x, tile_min_y, size_m, res,
    )
    terrain_z = np.full((res, res), np.nan, dtype=np.float32)
    terrain_z[seen_terrain] = t_pts[best_t_idx[seen_terrain], 2].astype(np.float32)

    s_pts = world_pts[sea_mask]
    s_dist = depth_m[sea_mask]
    s_rad = np.clip(np.round(2.8 * (s_dist / cam["fx"]) / cell_m).astype(np.int64), 0, 6)
    seen_sea, _ = splat_highest_to_grid(
        s_pts[:, 0], s_pts[:, 1], s_pts[:, 2], s_rad,
        tile_min_x, tile_min_y, size_m, res,
    )

    cell_is_terrain = seen_terrain & (~seen_sea | (terrain_z > -0.15))
    cell_is_sea = seen_sea & (~cell_is_terrain)
    seen_any = cell_is_terrain | cell_is_sea
    seen_share = float(np.mean(seen_any))
    print(f"[layout] Plan cells seen by photo: {100.0 * seen_share:.2f}% (terrain={100.0 * np.mean(cell_is_terrain):.2f}%, sea={100.0 * np.mean(cell_is_sea):.2f}%)")

    # Step 6b: Fill unseen cells and smooth macro height
    print("[layout] Filling occluded, beyond-skyline, and outside-wedge height cells...")
    macro = build_macro_height(
        terrain_z, cell_is_terrain, cell_is_sea,
        tile_min_x, tile_min_y, size_m, res, cam,
    )
    if not np.all(np.isfinite(macro)):
        print("[layout] Error: macro height map contains non-finite values.", file=sys.stderr)
        sys.exit(1)

    macro_min = float(np.min(macro))
    macro_max = float(np.max(macro))
    print(f"[layout] macro.npy range: [{macro_min:.3f}, {macro_max:.3f}] m")

    # Step 8: plan_mask.png (white = rock: macro > -0.3 and not sea; black = sea)
    rock_mask = (macro > -0.3) & (~cell_is_sea)

    # Step 7: ortho.png and seen.png
    ortho = np.full((res, res, 3), np.array([255, 0, 255], dtype=np.uint8), dtype=np.uint8)
    ortho[cell_is_terrain] = t_rgb[best_t_idx[cell_is_terrain]]
    ortho[~rock_mask] = np.array([32, 48, 64], dtype=np.uint8)

    np.save(work / "macro.npy", macro.astype(np.float32))
    Image.fromarray(ortho).save(work / "ortho.png")
    Image.fromarray((seen_any.astype(np.uint8) * 255)).save(work / "seen.png")
    Image.fromarray((rock_mask.astype(np.uint8) * 255)).save(work / "plan_mask.png")

    # Step 9: layout.json
    layout_data = {
        "size_m": size_m,
        "res": res,
        "tile_min_xy": [tile_min_x, tile_min_y],
        "camera": {
            "pos": [float(cam["pos"][0]), float(cam["pos"][1]), float(cam["pos"][2])],
            "yaw_deg": 0.0,
            "pitch_up_deg": float(pitch_up_deg),
            "vfov_deg": float(vfov_deg),
            "aspect": float(cam["aspect"]),
        },
        "anchor_world": [float(anchor_world[0]), float(anchor_world[1]), float(anchor_world[2])],
        "water_z": 0.0,
        "D": float(D),
        "a": float(a),
        "b": float(b),
        "seen_share": seen_share,
        "macro_min": macro_min,
        "macro_max": macro_max,
    }
    with open(work / "layout.json", "w", encoding="utf-8") as f:
        json.dump(layout_data, f, indent=2)

    # Step 10: layout_preview.jpg
    save_preview(
        work / "layout_preview.jpg",
        rgb, sky_mask, sea_mask, anchor_mask, anchor, sea_box,
        ortho, macro, rock_mask,
        tile_min_x, tile_min_y, size_m, res, cam, anchor_world,
    )

    # Step 11: Self-check reprojection & skyline error
    skyline_mad_pct = reproject_and_check_skyline(
        work / "layout_reprojection.jpg",
        rgb, sky_mask, anchor_mask, macro, rock_mask, ortho,
        tile_min_x, tile_min_y, size_m, res, cam,
    )
    print(f"[layout] Skyline mean absolute difference: {skyline_mad_pct:.2f}% of image height")
    print("[layout] Done.")


if __name__ == "__main__":
    main()
