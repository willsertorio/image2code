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
        description="Generate mask, albedo, joints, and metric heightfield from top.png."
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
        help="Total base relief in metres; 0 uses 0.22 * outcrop width (default: 0).",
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


def build_rock_mask(rgb: np.ndarray) -> np.ndarray:
    res = rgb.shape[0]
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # Pure magenta plus high-saturation magenta hue to catch anti-aliased fringe.
    is_magenta_rgb = (r > 200) & (g < 90) & (b > 200)
    is_magenta_hsv = (h >= 135) & (h <= 165) & (s > 65) & (v > 60)
    raw_mask = ~(is_magenta_rgb | is_magenta_hsv)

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

    # Fill interior holes smaller than 0.2% of the frame.
    filled_all = ndimage.binary_fill_holes(mask)
    holes = filled_all & (~mask)
    if holes.any():
        num_h, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(
            holes.astype(np.uint8), connectivity=8
        )
        max_hole_area = 0.002 * (res * res)
        fill_lut = np.zeros(num_h, dtype=bool)
        fill_lut[1:] = h_stats[1:, cv2.CC_STAT_AREA] < max_hole_area
        mask |= fill_lut[h_labels]

    # Erode by 3 px isotropically so no magenta fringe survives.
    mask = ndimage.distance_transform_edt(mask) > 3.0
    if not mask.any():
        raise RuntimeError("Rock mask became empty after 3 px erosion.")

    return mask


def build_albedo(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    res = rgb.shape[0]
    dist_out, nearest_idx = ndimage.distance_transform_edt(~mask, return_indices=True)
    extended = rgb[nearest_idx[0], nearest_idx[1]]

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
    albedo[mask] = rgb[mask]
    return albedo


def estimate_base_height(albedo: np.ndarray, mask: np.ndarray, res: int) -> np.ndarray:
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
    return base


def apply_rim_profile(
    base: np.ndarray, mask: np.ndarray, pixel_m: float, outcrop_width_m: float
) -> np.ndarray:
    dist_in_px = ndimage.distance_transform_edt(mask).astype(np.float32)
    dist_in_m = np.maximum(dist_in_px - 1.0, 0.0) * pixel_m
    rim_width_m = max(0.06 * outcrop_width_m, pixel_m)
    t = np.clip(dist_in_m / rim_width_m, 0.0, 1.0)
    rim = t * t * (3.0 - 2.0 * t)
    return (base * rim).astype(np.float32)


def extract_surface_detail(
    albedo: np.ndarray, mask: np.ndarray, pixel_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Luminance in [0, 1] from extended albedo so borders have no dark jump.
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
    u = np.clip((bh_combined - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
    j_raw = (u * u * (3.0 - 2.0 * u)).astype(np.float32)
    j_raw[~mask] = 0.0

    # Remove specks shorter than ~1.0 m.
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

    # Slight blur to soften pixel stair-stepping without losing joint crispness.
    j_blur_sigma = max(0.6, min(1.0, 0.07 / pixel_m))
    joints = cv2.GaussianBlur(j_clean, (0, 0), sigmaX=j_blur_sigma)
    joints = np.clip(joints, 0.0, 1.0).astype(np.float32)
    joints[~mask] = 0.0

    # Estimate local joint width so depth scales from 0.15 m (hairlines) to 0.60 m (wide joints).
    joint_bin = mask & (joints > 0.15)
    half_w_m = ndimage.distance_transform_edt(joint_bin).astype(np.float32) * pixel_m
    dil_k = odd_kernel_size(0.90, pixel_m, minimum=3)
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))
    local_half_w_m = cv2.dilate(half_w_m, dil_kernel)
    local_width_m = 2.0 * cv2.GaussianBlur(
        local_half_w_m, (0, 0), sigmaX=max(1.0, 0.20 / pixel_m)
    )
    w_t = np.clip((local_width_m - 0.15) / (1.00 - 0.15), 0.0, 1.0)
    joint_depth = (0.15 + (0.60 - 0.15) * w_t).astype(np.float32)

    # Block doming: distance transform of not-joint area capped at 1.5 m, smoothed, normalised 0..1.
    not_joint = mask & (~joint_bin)
    d_m = ndimage.distance_transform_edt(not_joint).astype(np.float32) * pixel_m
    d_norm = np.minimum(d_m, 1.5) / 1.5
    # Convex shoulder profile so blocks curve gently on top and drop crisply into joints.
    d_curved = 1.0 - (1.0 - d_norm) ** 2
    d_smooth = cv2.GaussianBlur(d_curved, (0, 0), sigmaX=max(1.5, 0.25 / pixel_m))
    d_vals = d_smooth[mask]
    d_lo, d_hi = np.percentile(d_vals, [1.0, 99.5])
    if d_hi > d_lo + 1e-6:
        blocks = np.clip((d_smooth - d_lo) / (d_hi - d_lo), 0.0, 1.0).astype(np.float32)
    else:
        blocks = np.zeros_like(d_smooth, dtype=np.float32)
    blocks[~mask] = 0.0

    # Fine grain: band-pass of luminance (sigma ~0.05 m minus sigma ~0.4 m), about +-0.03 m.
    sigma_fine = max(0.5, 0.05 / pixel_m)
    sigma_coarse = max(sigma_fine + 1.5, 0.40 / pixel_m)
    bp = cv2.GaussianBlur(lum, (0, 0), sigmaX=sigma_fine) - cv2.GaussianBlur(
        lum, (0, 0), sigmaX=sigma_coarse
    )
    bp_scale = max(float(np.percentile(np.abs(bp[mask]), 98.0)), 1e-4)
    grain = (np.clip(bp / bp_scale, -1.5, 1.5) * 0.03).astype(np.float32)
    grain[~mask] = 0.0

    return joints, joint_bin, joint_depth, blocks, grain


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

    # Step 1: Load image and build mask.
    t0 = time.perf_counter()
    print(f"[1/6] Loading top view from {work_dir} and building rock mask ({res}x{res})...")
    rgb = load_top_image(work_dir, res)
    mask = build_rock_mask(rgb)
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(work_dir / "mask.png")

    ys, xs = np.where(mask)
    bbox_w_m = float(xs.max() - xs.min() + 1) * pixel_m
    bbox_h_m = float(ys.max() - ys.min() + 1) * pixel_m
    outcrop_width_m = 0.5 * (bbox_w_m + bbox_h_m)
    relief_m = float(args.relief_m) if args.relief_m > 0.0 else 0.22 * outcrop_width_m
    mask_share = float(mask.mean())
    print(
        f"      done in {time.perf_counter() - t0:.2f}s "
        f"(mask_share={mask_share:.4f}, outcrop_width_m={outcrop_width_m:.2f}, relief_m={relief_m:.2f})"
    )

    # Step 2: Albedo with extended edge colours.
    t0 = time.perf_counter()
    print("[2/6] Building edge-extended albedo.png...")
    albedo = build_albedo(rgb, mask)
    Image.fromarray(albedo, mode="RGB").save(work_dir / "albedo.png")
    print(f"      done in {time.perf_counter() - t0:.2f}s")

    # Step 3: Base height from Depth-Anything-V2-Large-hf.
    t0 = time.perf_counter()
    print("[3/6] Running Depth-Anything-V2-Large-hf at 1036x1036...")
    base = estimate_base_height(albedo, mask, res)
    print(f"      done in {time.perf_counter() - t0:.2f}s")

    # Step 4: Rim profile.
    t0 = time.perf_counter()
    print("[4/6] Applying rim profile to base height...")
    base_rimmed = apply_rim_profile(base, mask, pixel_m, outcrop_width_m)
    print(f"      done in {time.perf_counter() - t0:.2f}s")

    # Step 5: Surface detail (joints, block doming, fine grain).
    t0 = time.perf_counter()
    print("[5/6] Extracting joints, block doming, and fine grain...")
    joints, joint_bin, joint_depth, blocks, grain = extract_surface_detail(albedo, mask, pixel_m)
    joint_share = float(joint_bin[mask].mean())
    print(f"      done in {time.perf_counter() - t0:.2f}s (joint_share={joint_share:.4f})")

    # Step 6: Combine heightfield and save outputs.
    t0 = time.perf_counter()
    print("[6/6] Combining heightfield and writing outputs...")
    k_block = 0.8
    detail = (0.9 * (blocks - 0.5) * k_block - joints * joint_depth + grain).astype(np.float32)
    detail[~mask] = 0.0
    detail_std = float(np.std(detail[mask]))

    height = relief_m * base_rimmed + detail
    height = np.where(mask, np.maximum(height, 0.0), 0.0).astype(np.float32)
    height = cv2.GaussianBlur(height, (0, 0), sigmaX=0.6).astype(np.float32)
    height = np.where(mask, np.maximum(height, 0.0), 0.0).astype(np.float32)

    height_min = float(height[mask].min())
    height_max = float(height[mask].max())

    np.save(work_dir / "height.npy", height)

    if height_max > 0.0:
        height_u16 = np.clip(np.round((height / height_max) * 65535.0), 0, 65535).astype(np.uint16)
    else:
        height_u16 = np.zeros_like(height, dtype=np.uint16)
    if not cv2.imwrite(str(work_dir / "height.png"), height_u16):
        raise RuntimeError(f"Failed to write {work_dir / 'height.png'}")

    joints_u8 = np.clip(np.round(joints * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(joints_u8, mode="L").save(work_dir / "joints.png")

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
