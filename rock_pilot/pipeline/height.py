#!/usr/bin/env python3
"""Convert a plan-view rock outcrop image (top.png) into albedo, mask, and heightfield."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from transformers import pipeline as hf_pipeline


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
        default=1536,
        help="Side length of the square working grid in pixels (default: 1536).",
    )
    return parser.parse_args()


def odd_kernel_size(metres: float, pixel_m: float, minimum: int = 3) -> int:
    k = max(minimum, int(round(metres / pixel_m)))
    if k % 2 == 0:
        k += 1
    return k


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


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
    return albedo


def estimate_base_height(
    albedo: np.ndarray, mask: np.ndarray, res: int, pixel_m: float, outcrop_width_m: float
) -> np.ndarray:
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

    # Keep only the broad mound shape: normalized Gaussian blur of ~4% of outcrop width.
    broad_sigma_px = max(1.0, (0.04 * outcrop_width_m) / pixel_m)
    mask_f = mask.astype(np.float32)
    num = cv2.GaussianBlur(base * mask_f, (0, 0), sigmaX=broad_sigma_px)
    den = cv2.GaussianBlur(mask_f, (0, 0), sigmaX=broad_sigma_px)
    base_broad = np.where(mask & (den > 1e-6), num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
    return base_broad


def compute_shore_profile(
    mask: np.ndarray, pixel_m: float, outcrop_width_m: float
) -> np.ndarray:
    dist_in_px = ndimage.distance_transform_edt(mask).astype(np.float32)
    dist_in_m = np.maximum(dist_in_px - 1.0, 0.0) * pixel_m
    max_dist_m = float(dist_in_m[mask].max())
    if max_dist_m <= 1e-6:
        return np.zeros_like(dist_in_m, dtype=np.float32)

    # Distance measured relative to largest inscribed distance; smoothstep over ~28% of width.
    d_rel = dist_in_m / max_dist_m
    edge_rel = min((0.28 * outcrop_width_m) / max_dist_m, 0.70)
    s = smoothstep(0.0, max(edge_rel, 1e-4), d_rel)
    shore = np.power(s, 0.8).astype(np.float32)
    shore[~mask] = 0.0
    return shore


def extract_surface_detail(
    albedo: np.ndarray, mask: np.ndarray, pixel_m: float
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    res = albedo.shape[0]
    pixel_area_m2 = pixel_m * pixel_m

    # Luminance in [0, 1] from cleaned, edge-extended albedo.
    lum = (
        0.2126 * albedo[:, :, 0].astype(np.float32)
        + 0.7152 * albedo[:, :, 1].astype(np.float32)
        + 0.0722 * albedo[:, :, 2].astype(np.float32)
    ) / 255.0

    # Local brightness for normalization.
    bg_sigma_px = max(3.0, 1.0 / pixel_m)
    local_bg = np.maximum(cv2.GaussianBlur(lum, (0, 0), sigmaX=bg_sigma_px), 0.10)

    # Multi-scale black-hat (~0.15 m, ~0.4 m, ~1.0 m).
    scales_m = (0.15, 0.40, 1.00)
    scale_weights = (1.0, 0.90, 0.80)
    bh_norm_list = []
    for scale_m, weight in zip(scales_m, scale_weights):
        k = odd_kernel_size(scale_m, pixel_m, minimum=3)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bh = cv2.morphologyEx(lum, cv2.MORPH_BLACKHAT, kernel)
        bh_norm_list.append((bh / local_bg) * weight)

    bh_combined = np.maximum.reduce(bh_norm_list).astype(np.float32)

    # Soft thresholding adapted to rock contrast inside the mask.
    bh_in = bh_combined[mask]
    lo = float(np.clip(np.percentile(bh_in, 70.0), 0.10, 0.20))
    hi = float(np.clip(np.percentile(bh_in, 98.5), lo + 0.20, 0.60))
    j_raw = smoothstep(lo, hi, bh_combined)
    j_raw[~mask] = 0.0

    # Remove specks shorter than ~1.0 m; do NOT blur joints.
    cand = (j_raw > 0.06) & mask
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(
        cand.astype(np.uint8), connectivity=8
    )
    if num_cc > 1:
        widths = stats[1:, cv2.CC_STAT_WIDTH].astype(np.float32)
        heights = stats[1:, cv2.CC_STAT_HEIGHT].astype(np.float32)
        diag_m = np.hypot(widths, heights) * pixel_m
        keep_lut = np.zeros(num_cc, dtype=bool)
        keep_lut[1:] = diag_m >= 1.0
        j_clean = np.where(keep_lut[labels], j_raw, 0.0).astype(np.float32)
    else:
        j_clean = np.zeros_like(j_raw)

    # Close joints by 1 px so adjacent blocks separate cleanly.
    joint_bin = mask & (j_clean > 0.15)
    k3_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    joint_mask = (
        cv2.morphologyEx(joint_bin.astype(np.uint8), cv2.MORPH_CLOSE, k3_rect) > 0
    ) & mask

    # V-shaped joints: depth proportional to local width via EDT inside joint_mask, unblurred.
    d_joint_m = ndimage.distance_transform_edt(joint_mask).astype(np.float32) * pixel_m
    local_half_w_m = d_joint_m.copy()
    geodesic_steps = max(4, int(round(0.60 / pixel_m)))
    for _ in range(geodesic_steps):
        local_half_w_m = np.where(
            joint_mask, cv2.dilate(local_half_w_m, k3_rect), 0.0
        ).astype(np.float32)

    local_width_m = np.maximum(2.0 * local_half_w_m - pixel_m, pixel_m)
    w_t = np.clip((local_width_m - pixel_m) / max(0.60 - pixel_m, 0.10), 0.0, 1.0)
    target_depth_m = (0.25 + (1.20 - 0.25) * w_t).astype(np.float32)
    v_profile = np.where(
        joint_mask,
        np.clip(d_joint_m / np.maximum(local_half_w_m, 1e-6), 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    joint_carve = np.where(joint_mask, target_depth_m * v_profile, 0.0).astype(np.float32)

    # Label connected not-joint regions inside mask (4-connected so diagonal joints separate).
    not_joint = mask & (~joint_mask)
    num_b, raw_b_labels, b_stats, _ = cv2.connectedComponentsWithStats(
        not_joint.astype(np.uint8), connectivity=4
    )
    if num_b <= 1:
        raise RuntimeError("No non-joint rock blocks found inside mask.")

    raw_areas_m2 = b_stats[1:, cv2.CC_STAT_AREA].astype(np.float64) * pixel_area_m2
    valid_ids = np.where(raw_areas_m2 >= 0.3)[0] + 1
    if len(valid_ids) == 0:
        valid_ids = np.array([int(np.argmax(raw_areas_m2)) + 1], dtype=np.int32)

    is_valid = np.zeros(num_b, dtype=bool)
    is_valid[valid_ids] = True
    small_ids = np.where(~is_valid[1:])[0] + 1

    # Merge regions smaller than 0.3 m^2 into their largest neighbouring valid block.
    remap = np.arange(num_b, dtype=np.int32)
    if len(small_ids) > 0:
        valid_mask = is_valid[raw_b_labels]
        _, nearest_v_idx = ndimage.distance_transform_edt(~valid_mask, return_indices=True)
        nearest_v_lbl = raw_b_labels[nearest_v_idx[0], nearest_v_idx[1]]
        max_pad = max(8, int(round(1.0 / pixel_m)))

        for sid in small_ids:
            x0 = int(b_stats[sid, cv2.CC_STAT_LEFT])
            y0 = int(b_stats[sid, cv2.CC_STAT_TOP])
            bw = int(b_stats[sid, cv2.CC_STAT_WIDTH])
            bh = int(b_stats[sid, cv2.CC_STAT_HEIGHT])

            cx0 = max(0, x0 - max_pad)
            cy0 = max(0, y0 - max_pad)
            cx1 = min(res, x0 + bw + max_pad)
            cy1 = min(res, y0 + bh + max_pad)

            crop_lbl = raw_b_labels[cy0:cy1, cx0:cx1]
            crop_valid = is_valid[crop_lbl]
            if crop_valid.any():
                reg_crop = crop_lbl == sid
                dist_crop = ndimage.distance_transform_edt(~reg_crop)
                d_min = float(dist_crop[crop_valid].min())
                nbrs = np.unique(crop_lbl[crop_valid & (dist_crop <= d_min + 2.5)])
                best_lbl = int(nbrs[np.argmax(raw_areas_m2[nbrs - 1])])
            else:
                reg_box = raw_b_labels[y0 : y0 + bh, x0 : x0 + bw] == sid
                nbrs = np.unique(nearest_v_lbl[y0 : y0 + bh, x0 : x0 + bw][reg_box])
                best_lbl = int(nbrs[np.argmax(raw_areas_m2[nbrs - 1])])
            remap[sid] = best_lbl

    merged_labels = remap[raw_b_labels]
    compact_lut = np.zeros(num_b, dtype=np.int32)
    compact_lut[valid_ids] = np.arange(1, len(valid_ids) + 1, dtype=np.int32)
    block_labels = compact_lut[merged_labels]
    num_blocks = int(len(valid_ids))

    # Compute final block areas and centroids.
    flat_lbl = block_labels.ravel()
    counts = np.bincount(flat_lbl, minlength=num_blocks + 1)
    ys_grid, xs_grid = np.indices((res, res), dtype=np.float32)
    sum_x = np.bincount(flat_lbl, weights=xs_grid.ravel(), minlength=num_blocks + 1)
    sum_y = np.bincount(flat_lbl, weights=ys_grid.ravel(), minlength=num_blocks + 1)

    block_areas_m2 = counts[1:].astype(np.float64) * pixel_area_m2
    cx_arr = np.where(counts > 0, (sum_x / np.maximum(counts, 1)) * pixel_m, 0.0).astype(np.float32)
    cy_arr = np.where(counts > 0, (sum_y / np.maximum(counts, 1)) * pixel_m, 0.0).astype(np.float32)

    # Deterministic per-block level offset and small random tilt (up to 4% slope).
    offsets = np.zeros(num_blocks + 1, dtype=np.float32)
    gx_arr = np.zeros(num_blocks + 1, dtype=np.float32)
    gy_arr = np.zeros(num_blocks + 1, dtype=np.float32)

    for lbl in range(1, num_blocks + 1):
        rng = np.random.default_rng(lbl)
        amp = 0.60 if block_areas_m2[lbl - 1] > 40.0 else 0.35
        offsets[lbl] = float(rng.uniform(-amp, amp))
        slope = float(rng.uniform(0.0, 0.04))
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        gx_arr[lbl] = slope * np.cos(angle)
        gy_arr[lbl] = slope * np.sin(angle)

    y_m = np.arange(res, dtype=np.float32)[:, None] * pixel_m
    x_m = np.arange(res, dtype=np.float32)[None, :] * pixel_m
    block_plane = (
        offsets[block_labels]
        + gx_arr[block_labels] * (x_m - cx_arr[block_labels])
        + gy_arr[block_labels] * (y_m - cy_arr[block_labels])
    ).astype(np.float32)
    block_plane[block_labels == 0] = 0.0

    # Flat-topped block shoulder: rounds off over 0.30 m into the nearest joint.
    dist_to_joint_m = ndimage.distance_transform_edt(~joint_mask).astype(np.float32) * pixel_m
    shoulder = smoothstep(0.0, 0.30, dist_to_joint_m)
    block_height = np.where(not_joint, block_plane * shoulder, 0.0).astype(np.float32)

    # Fine grain: band-pass of luminance (sigma ~0.05 m minus sigma ~0.4 m), about +-0.03 m.
    sigma_fine = max(0.5, 0.05 / pixel_m)
    sigma_coarse = max(sigma_fine + 1.5, 0.40 / pixel_m)
    bp = cv2.GaussianBlur(lum, (0, 0), sigmaX=sigma_fine) - cv2.GaussianBlur(
        lum, (0, 0), sigmaX=sigma_coarse
    )
    bp_scale = max(float(np.percentile(np.abs(bp[mask]), 98.0)), 1e-4)
    grain = (np.clip(bp / bp_scale, -1.5, 1.5) * 0.03).astype(np.float32)
    grain[~mask] = 0.0

    return (
        joint_mask,
        joint_carve,
        block_labels,
        block_height,
        grain,
        block_areas_m2,
        offsets[1:].copy(),
        offsets,
    )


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

    res = args.res
    size_m = float(args.size_m)
    pixel_m = size_m / res
    t_total = time.perf_counter()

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

    # Step 3: Broad base height from Depth-Anything-V2-Large-hf.
    t0 = time.perf_counter()
    print("[3/6] Running Depth-Anything-V2-Large-hf at 1036x1036 and blurring broad mound...")
    base_broad = estimate_base_height(albedo, mask, res, pixel_m, outcrop_width_m)
    print(f"      done in {time.perf_counter() - t0:.2f}s")

    # Step 4: Long shore profile.
    t0 = time.perf_counter()
    print("[4/6] Computing long shore profile...")
    shore = compute_shore_profile(mask, pixel_m, outcrop_width_m)
    print(f"      done in {time.perf_counter() - t0:.2f}s")

    # Step 5: Surface detail (V-shaped joints, stepped tilted blocks, fine grain).
    t0 = time.perf_counter()
    print("[5/6] Extracting V-shaped joints, stepped blocks, and fine grain...")
    (
        joint_mask,
        joint_carve,
        block_labels,
        block_height,
        grain,
        block_areas_m2,
        block_offsets,
        offsets_lut,
    ) = extract_surface_detail(albedo, mask, pixel_m)
    joint_share = float(joint_mask[mask].mean())
    num_blocks = int(len(block_areas_m2))
    median_block_area_m2 = float(np.median(block_areas_m2))
    block_offset_p05_m = float(np.percentile(block_offsets, 5.0))
    block_offset_p95_m = float(np.percentile(block_offsets, 95.0))
    print(
        f"      done in {time.perf_counter() - t0:.2f}s "
        f"(joint_share={joint_share:.4f}, num_blocks={num_blocks}, "
        f"median_block_area_m2={median_block_area_m2:.2f})"
    )

    # Step 6: Combine heightfield, compute slope stats, verify no magenta, and write outputs.
    t0 = time.perf_counter()
    print("[6/6] Combining heightfield and writing outputs...")
    detail = ((block_height - joint_carve + grain) * shore).astype(np.float32)
    detail[~mask] = 0.0
    detail_std = float(np.std(detail[mask]))

    height = relief_m * base_broad * shore + detail
    height = np.where(mask, np.maximum(height, 0.0), 0.0).astype(np.float32)
    height = cv2.GaussianBlur(height, (0, 0), sigmaX=0.5).astype(np.float32)
    height = np.where(mask, np.maximum(height, 0.0), 0.0).astype(np.float32)

    height_min = float(height[mask].min())
    height_max = float(height[mask].max())

    gy, gx = np.gradient(height, pixel_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
    max_slope_deg = float(slope_deg.max())
    steep_share_gt60 = float((slope_deg[mask] > 60.0).mean())

    np.save(work_dir / "height.npy", height)

    if height_max > 0.0:
        height_u16 = np.clip(np.round((height / height_max) * 65535.0), 0, 65535).astype(np.uint16)
    else:
        height_u16 = np.zeros_like(height, dtype=np.uint16)
    if not cv2.imwrite(str(work_dir / "height.png"), height_u16):
        raise RuntimeError(f"Failed to write {work_dir / 'height.png'}")

    joints_u8 = np.clip(np.round((joint_carve / 1.20) * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(joints_u8, mode="L").save(work_dir / "joints.png")

    # Write blocks.png: each block shaded by its offset in [40, 255], joints and outside black.
    block_grey_lut = np.zeros(num_blocks + 1, dtype=np.uint8)
    norm_off = np.clip((offsets_lut[1:] + 0.60) / 1.20, 0.0, 1.0)
    block_grey_lut[1:] = np.clip(np.round(40.0 + norm_off * 215.0), 40, 255).astype(np.uint8)
    blocks_u8 = block_grey_lut[block_labels]
    Image.fromarray(blocks_u8, mode="L").save(work_dir / "blocks.png")

    # Assert no magenta-like pixel remains inside the mask in albedo.png.
    magenta_pixels_after = int((mask & detect_magenta(albedo)).sum())
    assert magenta_pixels_after == 0, (
        f"Found {magenta_pixels_after} magenta-like pixels inside rock mask after inpainting."
    )

    meta = {
        "res": res,
        "size_m": size_m,
        "pixel_m": pixel_m,
        "relief_m": relief_m,
        "height_min": height_min,
        "height_max": height_max,
        "mask_share": mask_share,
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
