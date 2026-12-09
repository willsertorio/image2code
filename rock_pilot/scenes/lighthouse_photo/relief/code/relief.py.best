#!/usr/bin/env python3
"""Relief-layers pipeline CLI: canvas, merge, depth, split, pack, motionmask."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt


def _even(val: float) -> int:
    return max(2, int(round(val / 2.0)) * 2)


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def _load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def _save_rgb(path: Path, arr: np.ndarray, quality: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    if quality is not None:
        im.save(path, quality=quality)
    else:
        im.save(path)


def _save_gray(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path)


def _is_near_magenta(rgb_u8: np.ndarray, tol: int = 40) -> np.ndarray:
    arr = rgb_u8.astype(np.int16)
    return (
        (np.abs(arr[:, :, 0] - 255) <= tol)
        & (np.abs(arr[:, :, 1] - 0) <= tol)
        & (np.abs(arr[:, :, 2] - 255) <= tol)
    )


def _guided_filter(
    guide: np.ndarray, src: np.ndarray, radius: int, eps: float
) -> np.ndarray:
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, ksize)
    corr_i = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    corr_ip = cv2.boxFilter(guide * src, cv2.CV_32F, ksize)
    var_i = np.maximum(corr_i - mean_i * mean_i, 0.0)
    cov_ip = corr_ip - mean_i * mean_p
    a_gf = cov_ip / (var_i + eps)
    b_gf = mean_p - a_gf * mean_i
    mean_a = cv2.boxFilter(a_gf, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b_gf, cv2.CV_32F, ksize)
    return (mean_a * guide + mean_b).astype(np.float32)


def _median_filter_f32(arr: np.ndarray, ksize: int) -> np.ndarray:
    if ksize < 3:
        return arr
    if ksize % 2 == 0:
        ksize += 1
    if ksize in (3, 5):
        return cv2.medianBlur(arr.astype(np.float32), ksize)
    lo = float(arr.min())
    hi = float(arr.max())
    if hi <= lo + 1e-12:
        return arr.copy()
    u8 = np.clip(np.round((arr - lo) / (hi - lo) * 255.0), 0, 255).astype(np.uint8)
    med_u8 = cv2.medianBlur(u8, ksize)
    return (lo + (med_u8.astype(np.float32) / 255.0) * (hi - lo)).astype(np.float32)


def _erode_valid_mask(
    visible: np.ndarray, k_erode: np.ndarray | None
) -> np.ndarray:
    if k_erode is None:
        return visible.copy()
    valid = cv2.erode(visible.astype(np.uint8), k_erode) > 0
    n_cc, cc_labels = cv2.connectedComponents(visible.astype(np.uint8), connectivity=8)
    if n_cc > 1:
        valid_labels = np.unique(cc_labels[valid])
        has_valid = np.zeros(n_cc, dtype=bool)
        has_valid[valid_labels] = True
        has_valid[0] = True
        missing = ~has_valid[cc_labels]
        if np.any(missing):
            valid |= missing
    return valid


def _outward_fill(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if not np.all(valid) and np.any(valid):
        _, indices = distance_transform_edt(~valid, return_indices=True)
        return arr[indices[0], indices[1]]
    return arr.copy()


def _build_sky_row_fill(
    wide: np.ndarray,
    dilated_land: np.ndarray,
    sky_mask: np.ndarray,
) -> np.ndarray:
    h, w = dilated_land.shape
    known = sky_mask & (~dilated_land)
    wide_f = wide.astype(np.float32)

    if not np.any(known):
        if np.any(sky_mask):
            mean_rgb = wide_f[sky_mask].mean(axis=0)
        else:
            mean_rgb = wide_f.mean(axis=(0, 1))
        return np.broadcast_to(mean_rgb[None, None, :], (h, w, 3)).astype(np.float32).copy()

    xs_all = np.arange(w, dtype=np.float32)
    k_counts_x = known.sum(axis=0)
    valid_x = k_counts_x > 0
    col_mean = np.zeros((w, 3), dtype=np.float32)
    k_sum_x = (wide_f * known[:, :, None]).sum(axis=0)
    col_mean[valid_x] = k_sum_x[valid_x] / k_counts_x[valid_x, None]
    if not np.all(valid_x):
        valid_xs = np.flatnonzero(valid_x).astype(np.float32)
        for c in range(3):
            col_mean[:, c] = np.interp(xs_all, valid_xs, col_mean[valid_x, c])

    filled = wide_f.copy()
    last_k_row: np.ndarray | None = None
    for y in range(h):
        xs_k = np.flatnonzero(known[y])
        if xs_k.size > 0:
            if xs_k.size < w:
                xs_kf = xs_k.astype(np.float32)
                row = np.empty((w, 3), dtype=np.float32)
                for c in range(3):
                    row[:, c] = np.interp(xs_all, xs_kf, wide_f[y, xs_k, c])
                filled[y] = row
            else:
                row = wide_f[y]
            last_k_row = row
        else:
            if last_k_row is not None:
                filled[y] = last_k_row
            else:
                filled[y] = col_mean

    sigma_blur = max(1.0, 0.02 * w)
    return cv2.GaussianBlur(filled, (0, 0), sigmaX=sigma_blur, sigmaY=sigma_blur)


def cmd_canvas(args: argparse.Namespace) -> None:
    photo_path = Path(args.photo)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)

    parts = args.aspect.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid aspect ratio '{args.aspect}', expected W:H (e.g. 16:9)")
    aw, ah = float(parts[0]), float(parts[1])
    if aw <= 0 or ah <= 0:
        raise ValueError(f"Aspect ratio must be positive: '{args.aspect}'")
    aspect = aw / ah

    canvas_w = _even(args.canvas_width)
    canvas_h = _even(canvas_w / aspect)

    width_scale = (
        float(args.width_scale)
        if args.width_scale is not None
        else (1.5 if args.crop is not None else 1.7)
    )
    if width_scale <= 0:
        raise ValueError(f"Invalid width-scale: {width_scale}")

    canvas = np.empty((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:, :] = (255, 0, 255)
    mask = np.full((canvas_h, canvas_w), 255, dtype=np.uint8)

    if args.crop is None:
        with Image.open(photo_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            orig_w, orig_h = im.size
            scale = (canvas_w / width_scale) / orig_w
            if orig_h * scale > canvas_h:
                scale = canvas_h / orig_h
            photo_w = min(canvas_w, _even(orig_w * scale))
            photo_h = min(canvas_h, _even(orig_h * scale))
            resized = im.resize((photo_w, photo_h), Image.Resampling.LANCZOS)
            photo_arr = np.asarray(resized, dtype=np.uint8)

        x0 = (canvas_w - photo_w) // 2
        y0 = (canvas_h - photo_h) // 2
        x1 = x0 + photo_w
        y1 = y0 + photo_h

        canvas[y0:y1, x0:x1] = photo_arr
        mask[y0:y1, x0:x1] = 0

        _save_rgb(work / "canvas_in.png", canvas)
        _save_gray(work / "canvas_mask.png", mask)
        _save_rgb(work / "photo_crop.png", canvas[y0:y1, x0:x1])

        meta = {
            "canvas_w": canvas_w,
            "canvas_h": canvas_h,
            "photo_box": [x0, y0, x1, y1],
            "photo_w": photo_w,
            "photo_h": photo_h,
        }
        (work / "canvas.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"[canvas] {canvas_w}x{canvas_h}, photo {photo_w}x{photo_h} "
            f"at box [{x0}, {y0}, {x1}, {y1}]"
        )
    else:
        cx0, cy0, cx1, cy1 = [float(v) for v in args.crop]
        if not (0.0 <= cx0 < cx1 <= 1.0 and 0.0 <= cy0 < cy1 <= 1.0):
            raise ValueError(
                f"Invalid --crop {args.crop}: require 0 <= X0 < X1 <= 1 and 0 <= Y0 < Y1 <= 1"
            )

        with Image.open(photo_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            orig_w, orig_h = im.size
            crop_orig_w = (cx1 - cx0) * orig_w
            crop_orig_h = (cy1 - cy0) * orig_h
            scale = (canvas_w / width_scale) / crop_orig_w
            if crop_orig_h * scale > canvas_h:
                scale = canvas_h / crop_orig_h
            scaled_w = max(2, int(round(orig_w * scale)))
            scaled_h = max(2, int(round(orig_h * scale)))
            resized = im.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
            photo_arr = np.asarray(resized, dtype=np.uint8)

        sx0 = int(round(canvas_w / 2.0 - 0.5 * (cx0 + cx1) * scaled_w))
        sy0 = int(round(canvas_h / 2.0 - 0.5 * (cy0 + cy1) * scaled_h))
        sx1 = sx0 + scaled_w
        sy1 = sy0 + scaled_h

        dst_x0 = max(0, sx0)
        dst_y0 = max(0, sy0)
        dst_x1 = min(canvas_w, sx1)
        dst_y1 = min(canvas_h, sy1)
        if dst_x1 > dst_x0 and dst_y1 > dst_y0:
            src_x0 = dst_x0 - sx0
            src_y0 = dst_y0 - sy0
            src_x1 = src_x0 + (dst_x1 - dst_x0)
            src_y1 = src_y0 + (dst_y1 - dst_y0)
            canvas[dst_y0:dst_y1, dst_x0:dst_x1] = photo_arr[src_y0:src_y1, src_x0:src_x1]
            mask[dst_y0:dst_y1, dst_x0:dst_x1] = 0

        px0 = max(0, max(sx0, int(round(sx0 + cx0 * scaled_w))))
        px1 = min(canvas_w, min(sx1, int(round(sx0 + cx1 * scaled_w))))
        py0 = max(0, max(sy0, int(round(sy0 + cy0 * scaled_h))))
        py1 = min(canvas_h, min(sy1, int(round(sy0 + cy1 * scaled_h))))
        photo_w = px1 - px0
        photo_h = py1 - py0

        magenta_frac = float(np.mean(mask > 0))

        _save_rgb(work / "canvas_in.png", canvas)
        _save_gray(work / "canvas_mask.png", mask)
        _save_rgb(work / "photo_crop.png", canvas[py0:py1, px0:px1])

        meta = {
            "canvas_w": canvas_w,
            "canvas_h": canvas_h,
            "photo_box": [px0, py0, px1, py1],
            "photo_w": photo_w,
            "photo_h": photo_h,
            "source_box": [sx0, sy0, sx1, sy1],
            "magenta_frac": magenta_frac,
        }
        (work / "canvas.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"[canvas] {canvas_w}x{canvas_h}, crop {photo_w}x{photo_h} "
            f"at box [{px0}, {py0}, {px1}, {py1}], source [{sx0}, {sy0}, {sx1}, {sy1}]"
        )
        if magenta_frac < 0.001:
            wide = _outward_fill(canvas, mask == 0) if magenta_frac > 0.0 else canvas
            _save_rgb(work / "wide.png", wide)
            print(f"[canvas] no outpaint needed (magenta_frac={magenta_frac:.6f})")
        else:
            print(f"[canvas] outpaint needed (magenta_frac={magenta_frac:.4f})")


def cmd_merge(args: argparse.Namespace) -> None:
    gen_path = Path(args.generated)
    base_path = Path(args.base)
    mask_path = Path(args.mask)
    out_path = Path(args.out)
    feather = float(args.feather)

    base_u8 = _load_rgb(base_path)
    h, w = base_u8.shape[:2]

    with Image.open(gen_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if im.size != (w, h):
            im = im.resize((w, h), Image.Resampling.LANCZOS)
        gen_u8 = np.asarray(im, dtype=np.uint8)

    with Image.open(mask_path) as im:
        im = im.convert("L")
        if im.size != (w, h):
            im = im.resize((w, h), Image.Resampling.NEAREST)
        mask_u8 = np.asarray(im, dtype=np.uint8)

    base = base_u8.astype(np.float32)
    gen = gen_u8.astype(np.float32)

    mask_bin = mask_u8 > 127
    base_magenta = _is_near_magenta(base_u8, tol=40)
    unmasked = (~mask_bin) & (~base_magenta)
    effective_mask = mask_bin | base_magenta
    dist_out = cv2.distanceTransform(
        (~effective_mask).astype(np.uint8), cv2.DIST_L2, 5
    )

    gains = [1.0, 1.0, 1.0]
    offsets = [0.0, 0.0, 0.0]
    gen_matched = gen.copy()

    fit_mask = unmasked & (dist_out >= 20.0)
    sel = fit_mask if int(fit_mask.sum()) >= 10 else unmasked

    if int(sel.sum()) >= 10:
        base_blur = cv2.GaussianBlur(base, (0, 0), sigmaX=6.0, sigmaY=6.0)
        gen_blur = cv2.GaussianBlur(gen, (0, 0), sigmaX=6.0, sigmaY=6.0)
        for c in range(3):
            gv = gen_blur[sel, c].astype(np.float64)
            bv = base_blur[sel, c].astype(np.float64)
            gm = float(gv.mean())
            bm = float(bv.mean())
            std_g = float(gv.std())
            std_b = float(bv.std())
            if std_g > 1e-6:
                gain = float(np.clip(std_b / std_g, 0.92, 1.08))
            else:
                gain = 1.0
            offset = float(bm - gain * gm)
            gains[c] = gain
            offsets[c] = offset
            gen_matched[:, :, c] = np.clip(gain * gen[:, :, c] + offset, 0.0, 255.0)
        mad = float(np.mean(np.abs(gen_matched[unmasked] - base[unmasked])))
    else:
        mad = 0.0

    # Keep alpha=1 everywhere inside the mask or where base is magenta so base
    # magenta can never blend into the output; feather outward into non-magenta base.
    if feather > 0.0:
        alpha = np.clip(1.0 - dist_out / feather, 0.0, 1.0)
    else:
        alpha = effective_mask.astype(np.float32)

    alpha[effective_mask] = 1.0
    out = alpha[:, :, None] * gen_matched + (1.0 - alpha[:, :, None]) * base
    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)

    leak_count = int(_is_near_magenta(out_u8, tol=40).sum())
    if leak_count > 0:
        raise RuntimeError(
            f"Magenta leak detected in merged output: {leak_count} pixels within 40 of (255, 0, 255)"
        )

    _save_rgb(out_path, out_u8)
    print(
        f"[merge] gains=({gains[0]:.4f}, {gains[1]:.4f}, {gains[2]:.4f}) "
        f"offsets=({offsets[0]:.2f}, {offsets[1]:.2f}, {offsets[2]:.2f}) "
        f"unmasked_mad={mad:.3f}"
    )


def cmd_depth(args: argparse.Namespace) -> None:
    import onnxruntime as ort

    t0 = time.perf_counter()
    img_path = Path(args.image)
    out_npy = Path(args.out)
    model_path = Path(args.model)

    rgb = _load_rgb(img_path)
    orig_h, orig_w = rgb.shape[:2]

    scale = float(args.long_side) / max(orig_w, orig_h)
    in_w = max(14, int(round((orig_w * scale) / 14.0)) * 14)
    in_h = max(14, int(round((orig_h * scale) / 14.0)) * 14)

    resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_CUBIC)
    x = resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = (x - mean) / std
    x = np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None, ...], dtype=np.float32)

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    raw_out = sess.run(None, {input_name: x})[0]
    pred = np.squeeze(raw_out).astype(np.float32)
    if pred.ndim != 2:
        raise RuntimeError(f"Unexpected depth output shape: {raw_out.shape}")

    disp = cv2.resize(pred, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC).astype(
        np.float32
    )

    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, disp)

    d_min = float(disp.min())
    d_max = float(disp.max())
    if d_max > d_min:
        vis = (disp - d_min) / (d_max - d_min)
    else:
        vis = np.zeros_like(disp)
    vis_u8 = np.clip(np.round(vis * 255.0), 0, 255).astype(np.uint8)
    preview_path = out_npy.with_suffix(".png")
    _save_gray(preview_path, vis_u8)

    elapsed = time.perf_counter() - t0
    print(
        f"[depth] {orig_w}x{orig_h} (net {in_w}x{in_h}) "
        f"min={d_min:.4f} max={d_max:.4f} time={elapsed:.2f}s"
    )


def _kmeans_1d(values: np.ndarray, k: int, iters: int = 20) -> np.ndarray:
    qs = np.linspace(0.5 / k, 1.0 - 0.5 / k, k)
    centres = np.quantile(values, qs).astype(np.float64)
    for _ in range(iters):
        centres.sort()
        mids = 0.5 * (centres[:-1] + centres[1:])
        assign = np.searchsorted(mids, values)
        for c in range(k):
            sel = values[assign == c]
            if sel.size > 0:
                centres[c] = float(sel.mean())
    centres.sort()
    return centres


def cmd_split(args: argparse.Namespace) -> None:
    work = Path(args.work)
    wide = _load_rgb(work / "wide.png")
    disp = np.load(work / "disp_wide.npy").astype(np.float32)
    h, w = disp.shape
    if wide.shape[:2] != (h, w):
        raise ValueError(
            f"wide.png shape {wide.shape[:2]} does not match disp_wide.npy {(h, w)}"
        )

    disp_lo = float(np.percentile(disp, 0.5))
    disp_hi = float(np.percentile(disp, 99.5))
    if disp_hi <= disp_lo:
        raise ValueError(f"Degenerate disparity range: lo={disp_lo}, hi={disp_hi}")

    disp_norm = np.clip((disp - disp_lo) / (disp_hi - disp_lo), 0.0, 1.0).astype(
        np.float32
    )
    np.save(work / "disp_norm.npy", disp_norm)

    # Sky mask
    if args.sky == "auto":
        top_h = max(1, int(round(h * 0.4)))
        top_u8 = np.clip(np.round(disp_norm[:top_h, :] * 255.0), 0, 255).astype(np.uint8)
        otsu_val, _ = cv2.threshold(top_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        sky_threshold = float(np.clip(otsu_val / 255.0, 0.02, 0.2))

        cand = (disp_norm < sky_threshold).astype(np.uint8)
        _, cc_labels = cv2.connectedComponents(cand, connectivity=8)
        top_labels = [int(v) for v in np.unique(cc_labels[0, :]) if v != 0]
        sky_u8 = np.isin(cc_labels, top_labels).astype(np.uint8) * 255

        k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        sky_u8 = cv2.morphologyEx(sky_u8, cv2.MORPH_CLOSE, k9)

        inv = (sky_u8 == 0).astype(np.uint8)
        n_inv, inv_labels, inv_stats, _ = cv2.connectedComponentsWithStats(
            inv, connectivity=8
        )
        min_hole_area = 0.005 * h * w
        for lbl in range(1, n_inv):
            if inv_stats[lbl, cv2.CC_STAT_AREA] < min_hole_area:
                sky_u8[inv_labels == lbl] = 255

        sky_frac = float(np.mean(sky_u8 > 0))
        if sky_frac < 0.02:
            sky_mask = np.zeros((h, w), dtype=bool)
            sky_frac = 0.0
            sky_threshold = 0.0
        else:
            sky_mask = sky_u8 > 0
    else:
        sky_mask = np.zeros((h, w), dtype=bool)
        sky_frac = 0.0
        sky_threshold = 0.0

    land_mask = ~sky_mask
    land_disp = disp_norm[land_mask]
    if land_disp.size == 0:
        raise ValueError("No land pixels remain after sky segmentation")

    log_land = np.log(land_disp.astype(np.float64) + 0.05)

    n = int(args.bands)
    if n < 1:
        raise ValueError("--bands must be >= 1")

    thresholds: list[float] = []
    while n >= 1:
        if n == 1:
            thresholds = []
            break
        centres = _kmeans_1d(log_land, n, iters=20)
        log_mids = 0.5 * (centres[:-1] + centres[1:])
        cand_thresh = [float(np.exp(m) - 0.05) for m in log_mids]
        idx = np.searchsorted(cand_thresh, land_disp)
        band_assign = (n - 1) - idx
        land_fracs = [float(np.mean(band_assign == k)) for k in range(n)]
        if min(land_fracs) >= args.min_band_frac:
            thresholds = cand_thresh
            break
        print(
            f"[split] n={n} had min band frac {min(land_fracs):.4f} < {args.min_band_frac}; retrying with {n - 1}"
        )
        n -= 1

    # Assign label image: 0..n-1 for land (0 = nearest), sky filled with n-1 before
    # median filtering so sky border does not inject invalid labels, then restored.
    idx_full = np.searchsorted(thresholds, disp_norm) if n > 1 else np.zeros((h, w), dtype=np.int64)
    label_img = ((n - 1) - idx_full).astype(np.uint8)
    label_img[sky_mask] = n - 1
    label_img = cv2.medianBlur(label_img, 7)
    label_img[sky_mask] = 255

    # Reassign thin structures standing against the sky (railings, poles, branches)
    # from sky_mask to their nearest land band so they are removed by sky inpaint
    # and rendered once on the land band.
    thin_to_land = 0
    if np.any(sky_mask) and np.any(land_mask):
        rgb_f = wide.astype(np.float32)
        sky_f = sky_mask.astype(np.float32)
        sigma_sky = max(15.0, 0.025 * min(h, w))
        w_blur = cv2.GaussianBlur(sky_f, (0, 0), sigmaX=sigma_sky, sigmaY=sigma_sky)
        num_blur = cv2.GaussianBlur(
            rgb_f * sky_f[:, :, None], (0, 0), sigmaX=sigma_sky, sigmaY=sigma_sky
        )
        local_sky = num_blur / np.maximum(w_blur[:, :, None], 1e-6)
        diff = np.linalg.norm(rgb_f - local_sky, axis=-1)

        sky_diffs = diff[sky_mask]
        med_d = float(np.median(sky_diffs))
        mad_d = float(np.median(np.abs(sky_diffs - med_d)))
        color_thresh = max(20.0, med_d + 3.0 * 1.4826 * mad_d)

        cand = sky_mask & (diff > color_thresh)
        if np.any(cand):
            dist_to_land = cv2.distanceTransform(
                sky_mask.astype(np.uint8), cv2.DIST_L2, 5
            )
            near_land = dist_to_land <= 10.0
            k3 = np.ones((3, 3), dtype=np.uint8)
            cand_conn = cv2.dilate(cand.astype(np.uint8), k3) > 0
            n_cc, cc_labels = cv2.connectedComponents(
                cand_conn.astype(np.uint8), connectivity=8
            )
            if n_cc > 1:
                keep_labels = np.unique(cc_labels[cand & near_land])
                keep_labels = keep_labels[keep_labels != 0]
                if keep_labels.size > 0:
                    thin_mask = np.isin(cc_labels, keep_labels) & cand
                    thin_mask = (
                        cv2.dilate(thin_mask.astype(np.uint8), k3) > 0
                    ) & sky_mask

                    _, nearest_idx = distance_transform_edt(
                        ~land_mask, return_indices=True
                    )
                    label_img[thin_mask] = label_img[
                        nearest_idx[0][thin_mask], nearest_idx[1][thin_mask]
                    ]
                    sky_mask[thin_mask] = False
                    land_mask = ~sky_mask
                    sky_frac = float(np.mean(sky_mask))
                    thin_to_land = int(thin_mask.sum())

    masks_dir = work / "masks"
    inpaint_dir = work / "inpaint"
    masks_dir.mkdir(parents=True, exist_ok=True)
    inpaint_dir.mkdir(parents=True, exist_ok=True)

    band_masks: list[np.ndarray] = []
    band_fracs: list[float] = []
    for k in range(n):
        bm = (label_img == k).astype(np.uint8) * 255
        band_masks.append(bm)
        band_fracs.append(float(np.mean(label_img == k)))
        _save_gray(masks_dir / f"band_{k}.png", bm)

    _save_gray(masks_dir / "sky.png", sky_mask.astype(np.uint8) * 255)

    split_meta = {
        "bands": n,
        "thresholds": thresholds,
        "sky_threshold": sky_threshold,
        "band_fracs": band_fracs,
        "sky_frac": sky_frac,
        "disp_lo": disp_lo,
        "disp_hi": disp_hi,
        "thin_to_land": thin_to_land,
    }
    (work / "split.json").write_text(
        json.dumps(split_meta, indent=2) + "\n", encoding="utf-8"
    )

    k_band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    for k in range(1, n):
        nearer = np.zeros((h, w), dtype=np.uint8)
        for j in range(k):
            nearer |= band_masks[j]
        dilated = cv2.dilate(nearer, k_band)
        inp = wide.copy()
        inp[dilated > 0] = (255, 0, 255)
        _save_rgb(inpaint_dir / f"band_{k}_in.png", inp)
        _save_gray(inpaint_dir / f"band_{k}_mask.png", dilated)

    if sky_frac > 0.0:
        k_sky = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
        land_u8 = land_mask.astype(np.uint8) * 255
        dilated_land = cv2.dilate(land_u8, k_sky)
        sky_inp = wide.copy()
        sky_inp[dilated_land > 0] = (255, 0, 255)
        _save_rgb(inpaint_dir / "sky_in.png", sky_inp)
        _save_gray(inpaint_dir / "sky_mask.png", dilated_land)

    # Preview at half size with tinted bands and untouched sky
    palette = [
        (255, 70, 70),
        (255, 180, 40),
        (60, 220, 90),
        (40, 190, 255),
        (180, 90, 255),
        (255, 100, 200),
    ]
    preview = wide.astype(np.float32)
    for k in range(n):
        col = np.array(palette[k % len(palette)], dtype=np.float32)
        sel = label_img == k
        preview[sel] = 0.65 * preview[sel] + 0.35 * col
    preview_u8 = np.clip(np.round(preview), 0, 255).astype(np.uint8)
    preview_half = cv2.resize(
        preview_u8, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA
    )
    _save_rgb(work / "split_preview.jpg", preview_half, quality=88)

    print(
        f"[split] bands={n} thresholds={[round(t, 4) for t in thresholds]} "
        f"sky_thresh={sky_threshold:.4f} sky_frac={sky_frac:.4f} "
        f"band_fracs={[round(f, 4) for f in band_fracs]}"
    )


def _fit_disparity_affine(
    d_src: np.ndarray, d_ref: np.ndarray, mask: np.ndarray
) -> tuple[float, float, float]:
    x = d_src[mask].astype(np.float64)
    y = d_ref[mask].astype(np.float64)
    if x.size < 10:
        raise ValueError(f"Too few pixels ({x.size}) to fit disparity scale")

    def _lsq(xv: np.ndarray, yv: np.ndarray) -> tuple[float, float]:
        xm = float(xv.mean())
        ym = float(yv.mean())
        vx = float(np.mean((xv - xm) ** 2))
        if vx > 1e-12:
            p_val = float(np.mean((xv - xm) * (yv - ym)) / vx)
        else:
            p_val = 1.0
        q_val = float(ym - p_val * xm)
        return p_val, q_val

    p, q = _lsq(x, y)
    res = np.abs(y - (p * x + q))
    cutoff = float(np.percentile(res, 90.0))
    keep = res <= cutoff
    if int(keep.sum()) >= 10:
        p, q = _lsq(x[keep], y[keep])

    med_res = float(np.median(np.abs(y - (p * x + q))))
    return p, q, med_res


def cmd_pack(args: argparse.Namespace) -> None:
    work = Path(args.work)
    canvas_meta = json.loads((work / "canvas.json").read_text(encoding="utf-8"))
    split_meta = json.loads((work / "split.json").read_text(encoding="utf-8"))

    w = int(canvas_meta["canvas_w"])
    h = int(canvas_meta["canvas_h"])
    photo_box = [int(v) for v in canvas_meta["photo_box"]]
    n = int(split_meta["bands"])
    thresholds = [float(t) for t in split_meta["thresholds"]]
    sky_threshold = float(split_meta["sky_threshold"])
    sky_frac = float(split_meta["sky_frac"])
    thin_to_land = int(split_meta.get("thin_to_land", 0))

    fov = float(args.fov)
    near = float(args.near)
    far = float(args.far)
    grid_w = max(2, int(args.grid))
    grid_h = max(2, int(round(grid_w * h / w)))
    edge_trust = int(args.edge_trust)
    far_solid = bool(args.far_solid)
    flatten_px = float(args.flatten)
    tear_frac = float(args.tear)

    if near <= 0 or far <= near:
        raise ValueError(f"Invalid near/far depths: near={near}, far={far}")
    if fov <= 0 or fov >= 180:
        raise ValueError(f"Invalid fov: {fov}")
    if flatten_px < 0:
        raise ValueError(f"Invalid flatten radius: {flatten_px}")
    if tear_frac < 0:
        raise ValueError(f"Invalid tear fraction: {tear_frac}")

    wide = _load_rgb(work / "wide.png")
    disp_norm = np.load(work / "disp_norm.npy").astype(np.float32)
    sky_mask = _load_gray(work / "masks" / "sky.png") > 127
    band_masks = [_load_gray(work / "masks" / f"band_{k}.png") > 127 for k in range(n)]
    land_mask = ~sky_mask
    has_sky = sky_frac > 0.0 and bool(np.any(sky_mask))

    # a. Focal length in canvas pixels
    photo_w = photo_box[2] - photo_box[0]
    f_px = (photo_w / 2.0) / math.tan(math.radians(fov / 2.0))

    # c. Metric mapping constants a, b
    d_near = 1.0
    d_far = float(np.percentile(disp_norm[land_mask], 0.5))
    if d_far >= d_near - 1e-4:
        raise ValueError(f"Degenerate land disparity: d_far={d_far} >= d_near={d_near}")
    a = (1.0 / near - 1.0 / far) / (d_near - d_far)
    b = (1.0 / near) - a * d_near

    inv_z_min = 1.0 / (far * 1.5)
    inv_z_max = 1.0 / (near * 0.8)
    inv_max = inv_z_max

    def _disp_to_z(d: np.ndarray) -> np.ndarray:
        inv_z = np.clip(a * d + b, inv_z_min, inv_z_max)
        return (1.0 / inv_z).astype(np.float32)

    pack_dir = work / "pack"
    pack_dir.mkdir(parents=True, exist_ok=True)

    cell_px = w / float(grid_w)
    rim_px = max(edge_trust, int(round(3.5 * cell_px)))
    k_rim = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * rim_px + 1, 2 * rim_px + 1)
    )

    # Precompute canvas-to-grid-triangle mapping for dropping boundary / discontinuity triangles
    v_px = np.round(np.linspace(0, w - 1, grid_w)).astype(np.int32)
    v_py = np.round(np.linspace(0, h - 1, grid_h)).astype(np.int32)
    fx = np.arange(w, dtype=np.float32) * ((grid_w - 1) / float(max(1, w - 1)))
    fy = np.arange(h, dtype=np.float32) * ((grid_h - 1) / float(max(1, h - 1)))
    cell_gx = np.minimum(np.floor(fx).astype(np.int32), grid_w - 2)
    cell_gy = np.minimum(np.floor(fy).astype(np.int32), grid_h - 2)
    tx = fx - cell_gx
    ty = fy - cell_gy
    in_tri_a = (tx[None, :] + ty[:, None]) <= 1.0
    k_grid_edge = np.ones((13, 13), dtype=np.uint8)

    k_near_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    k_dil3 = np.ones((3, 3), dtype=np.uint8)
    k_tear = np.ones((5, 5), dtype=np.uint8)
    k_sky_near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    k_alpha_erode2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_color_erode3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    near_sky = (
        (cv2.dilate(sky_mask.astype(np.uint8), k_sky_near) > 0)
        if np.any(sky_mask)
        else np.zeros((h, w), dtype=bool)
    )
    has_near_sky = bool(np.any(near_sky)) and (not far_solid)

    def _trim_sky_edge(raw_bool: np.ndarray) -> np.ndarray:
        eroded = cv2.erode(raw_bool.astype(np.uint8), k_alpha_erode2) > 0
        opened = cv2.dilate(eroded.astype(np.uint8), k_alpha_erode2) > 0
        thin_part = raw_bool & (~opened)
        trimmed = eroded | thin_part
        return np.where(near_sky, trimmed, raw_bool)

    def _fill_plate_color(plate_rgb: np.ndarray, vis_mask: np.ndarray) -> np.ndarray:
        if has_near_sky:
            visible_in3 = cv2.erode(vis_mask.astype(np.uint8), k_color_erode3) > 0
            color_src = np.where(near_sky, visible_in3, vis_mask) & (~sky_mask)
            if not np.any(color_src):
                color_src = vis_mask & (~sky_mask)
            if not np.any(color_src):
                color_src = vis_mask
        else:
            color_src = vis_mask
        return _outward_fill(plate_rgb, color_src)

    layers_meta: list[dict] = []

    for k in range(n):
        is_farthest = k == n - 1

        # 1. Build band visible mask, erode rim at sky / farther-band boundaries,
        #    outward-fill rim and padding depths, and fit disparity on cleaned depths.
        if k == 0:
            plate = wide
            if far_solid and is_farthest:
                raw_alpha = np.ones((h, w), dtype=np.float32)
            else:
                raw_alpha = band_masks[0].astype(np.float32)

            if has_near_sky:
                raw_alpha = _trim_sky_edge(raw_alpha > 0.5).astype(np.float32)

            visible = raw_alpha > 0.5
            if far_solid and is_farthest:
                trust = np.ones((h, w), dtype=bool)
                rim_refilled = 0
                d_fitted = disp_norm
            else:
                trust = _erode_valid_mask(visible, k_rim)
                rim_refilled = int((visible & (~trust)).sum())
                d_fitted = _outward_fill(disp_norm, trust)
        else:
            plate = _load_rgb(work / "plates" / f"band_{k}.png")
            d_raw = np.load(work / f"disp_band_{k}.npy").astype(np.float32)
            inpaint_mask = _load_gray(work / "inpaint" / f"band_{k}_mask.png") > 127

            ge_mask = np.zeros((h, w), dtype=bool)
            for j in range(k, n):
                ge_mask |= band_masks[j]
            unchanged = ge_mask & (~inpaint_mask)

            if has_sky and not far_solid:
                ge_trust = _erode_valid_mask(ge_mask, k_rim)
                fit_sel0 = unchanged & ge_trust
            else:
                fit_sel0 = unchanged
            if int(fit_sel0.sum()) < 100:
                fit_sel0 = unchanged if int(unchanged.sum()) >= 100 else ge_mask

            p0, q0, _ = _fit_disparity_affine(d_raw, disp_norm, fit_sel0)
            d_init = (p0 * d_raw + q0).astype(np.float32)

            if far_solid and is_farthest:
                raw_alpha = np.ones((h, w), dtype=np.float32)
            else:
                if has_sky and not far_solid:
                    plate_sky = (d_init < sky_threshold) & (sky_mask | inpaint_mask)
                else:
                    plate_sky = np.zeros((h, w), dtype=bool)

                if not is_farthest:
                    t_low = thresholds[n - 2 - k]
                    own_alpha = (d_init >= t_low) | band_masks[k]
                else:
                    own_alpha = ~plate_sky

                nearer_union = np.zeros((h, w), dtype=np.uint8)
                for j in range(k):
                    nearer_union |= band_masks[j].astype(np.uint8)
                nearer_dilated = cv2.dilate(nearer_union, k_near_dil) > 0

                raw_alpha = ((own_alpha | nearer_dilated) & (~plate_sky)).astype(
                    np.float32
                )

            if has_near_sky:
                raw_alpha = _trim_sky_edge(raw_alpha > 0.5).astype(np.float32)

            visible = raw_alpha > 0.5
            if far_solid and is_farthest:
                trust = np.ones((h, w), dtype=bool)
                rim_refilled = 0
                d_raw_clean = d_raw
            else:
                trust = _erode_valid_mask(visible, k_rim)
                rim_refilled = int((visible & (~trust)).sum())
                d_raw_clean = _outward_fill(d_raw, trust)

            fit_sel = unchanged & trust
            if int(fit_sel.sum()) < 100:
                fit_sel = fit_sel0

            p, q, med_res = _fit_disparity_affine(d_raw_clean, disp_norm, fit_sel)
            print(
                f"[pack] band {k} disp fit: p={p:.6f} q={q:.6f} median_abs_res={med_res:.5f}"
            )
            d_fitted = (p * d_raw_clean + q).astype(np.float32)

        # 2. Metric depth (clamp farthest band <= far under --far-solid)
        z_map = _disp_to_z(d_fitted)
        if far_solid and is_farthest:
            z_map = np.minimum(z_map, np.float32(far))
            inv_z_min_layer = 1.0 / far
        else:
            inv_z_min_layer = inv_z_min

        # 3. Hard binary silhouette alpha (255 on band pixels, 0 elsewhere) and colour fill
        visible = raw_alpha > 0.5
        alpha_u8 = np.where(visible, 255, 0).astype(np.uint8)

        z_filled = z_map
        plate_filled = _fill_plate_color(plate, visible)

        # 4. Flatten (guided filter on inverse depth + median of PX / 2)
        if flatten_px > 0.0:
            inv_z = (1.0 / z_filled).astype(np.float32)
            guide = (
                cv2.cvtColor(plate_filled, cv2.COLOR_RGB2GRAY).astype(np.float32)
                / 255.0
            )
            r_flat = max(1, int(round(flatten_px)))
            inv_z = _guided_filter(guide, inv_z, radius=r_flat, eps=0.0025)
            inv_z = np.clip(inv_z, inv_z_min_layer, inv_z_max).astype(np.float32)
            k_med = int(round(flatten_px / 2.0))
            if k_med >= 3:
                inv_z = _median_filter_f32(inv_z, k_med)
            z_filled = (1.0 / inv_z).astype(np.float32)

        # 5. Tear (cut far side of depth jumps, drop < 60 px islands, refill)
        if tear_frac > 0.0 and not is_farthest:
            inv_z = (1.0 / z_filled).astype(np.float32)
            before_count = int(visible.sum())
            if before_count > 0:
                p2, p98 = np.percentile(inv_z[visible], [2.0, 98.0])
                inv_range = float(p98 - p2)
            else:
                inv_range = 0.0

            if inv_range > 1e-8:
                inv_dil = cv2.dilate(inv_z, k_tear)
                inv_ero = cv2.erode(inv_z, k_tear)
                jump = inv_dil - inv_ero
                edge_zone = (jump / inv_range) > tear_frac
                local_mid = 0.5 * (inv_dil + inv_ero)
                cut = edge_zone & (inv_z < local_mid)
                alpha_u8[cut] = 0

                # Remove alpha islands smaller than 60 px
                n_cc, cc_labels = cv2.connectedComponents(
                    (alpha_u8 > 0).astype(np.uint8), connectivity=8
                )
                if n_cc > 1:
                    vis_counts = np.bincount(
                        cc_labels.ravel(),
                        weights=(alpha_u8 > 127).astype(np.int32).ravel(),
                        minlength=n_cc,
                    )
                    small = vis_counts < 60
                    small[0] = False
                    if np.any(small):
                        alpha_u8[small[cc_labels]] = 0

            visible = alpha_u8 > 127
            after_count = int(visible.sum())
            removed_frac = (
                float(before_count - after_count) / before_count
                if before_count > 0
                else 0.0
            )
            print(
                f"[pack] band {k} tear: removed_frac={removed_frac:.4f} "
                f"({before_count - after_count}/{before_count} px)"
            )

            valid = _erode_valid_mask(visible, k_rim)
            inv_z = _outward_fill(inv_z, valid)
            z_filled = (1.0 / inv_z).astype(np.float32)
            plate_filled = _fill_plate_color(plate, visible)

        # 6. Median, grid downsample, clamp
        z_med = cv2.medianBlur(z_filled.astype(np.float32), 5)
        inv_z_full = (1.0 / z_med).astype(np.float32)
        inv_z_grid = cv2.resize(
            inv_z_full, (grid_w, grid_h), interpolation=cv2.INTER_AREA
        )

        alpha_grid = cv2.resize(
            alpha_u8.astype(np.float32) / 255.0,
            (grid_w, grid_h),
            interpolation=cv2.INTER_AREA,
        )
        inv_z_dil = cv2.dilate(inv_z_grid, k_dil3)
        clamp_floor = 0.97 * inv_z_dil
        clamp_sel = (alpha_grid < 0.98) & (inv_z_grid < clamp_floor)
        clamped_count = int(clamp_sel.sum())
        inv_z_grid = np.where(clamp_sel, clamp_floor, inv_z_grid)

        # 7. Drop grid triangles straddling the band mask or spanning a depth jump
        if far_solid and is_farthest:
            dropped_tris = 0
        else:
            vis_grid = visible[np.ix_(v_py, v_px)]
            v00 = vis_grid[:-1, :-1]
            v10 = vis_grid[1:, :-1]
            v01 = vis_grid[:-1, 1:]
            v11 = vis_grid[1:, 1:]

            a_in = v00 & v10 & v01
            b_in = v10 & v11 & v01
            a_active = v00 | v10 | v01
            b_active = v10 | v11 | v01

            d00 = inv_z_grid[:-1, :-1]
            d10 = inv_z_grid[1:, :-1]
            d01 = inv_z_grid[:-1, 1:]
            d11 = inv_z_grid[1:, 1:]

            a_max = np.maximum(np.maximum(d00, d10), d01)
            a_min = np.minimum(np.minimum(d00, d10), d01)
            a_ratio = a_max / np.maximum(a_min, 1e-12)

            b_max = np.maximum(np.maximum(d10, d11), d01)
            b_min = np.minimum(np.minimum(d10, d11), d01)
            b_ratio = b_max / np.maximum(b_min, 1e-12)

            if is_farthest:
                near_out_g = cv2.dilate((~vis_grid).astype(np.uint8), k_grid_edge) > 0
                cell_near_edge = (
                    near_out_g[:-1, :-1]
                    | near_out_g[1:, :-1]
                    | near_out_g[:-1, 1:]
                    | near_out_g[1:, 1:]
                )
                z_ratio_thresh = np.where(cell_near_edge, 1.03, 1.12)
            else:
                z_ratio_thresh = 1.03

            a_drop = (~a_in) | (a_ratio > z_ratio_thresh)
            b_drop = (~b_in) | (b_ratio > z_ratio_thresh)
            dropped_tris = int((a_active & a_drop).sum() + (b_active & b_drop).sum())

            tri_dropped = np.where(
                in_tri_a,
                a_drop[cell_gy[:, None], cell_gx[None, :]],
                b_drop[cell_gy[:, None], cell_gx[None, :]],
            )
            alpha_u8[tri_dropped] = 0
            visible = alpha_u8 > 127

        depth_u16 = np.clip(
            np.round(65535.0 * inv_z_grid / inv_max), 0, 65535
        ).astype("<u2")

        depth_name = f"layer_{k}_depth.bin"
        color_name = f"layer_{k}.jpg"
        alpha_name = f"layer_{k}_alpha.png"

        depth_u16.tofile(pack_dir / depth_name)
        _save_rgb(pack_dir / color_name, plate_filled, quality=90)
        _save_gray(pack_dir / alpha_name, alpha_u8)

        coverage = float(np.mean(visible))
        z_median = float(np.median(z_map[visible])) if np.any(visible) else float(far)
        layers_meta.append(
            {
                "k": k,
                "color": color_name,
                "alpha": alpha_name,
                "depth": depth_name,
                "z_median": z_median,
                "coverage": coverage,
            }
        )
        print(
            f"[pack] layer {k}: coverage={coverage:.4f} z_median={z_median:.2f}m "
            f"clamped={clamped_count} rim_refilled={rim_refilled} dropped_tris={dropped_tris}"
        )

    # g. Sky plate & background colour: use painted sky inside dilated land margin
    #    (29 px ellipse + 4 px = 37 px ellipse), or pure-sky row interpolation fallback,
    #    feathered outside the dilated land margin.
    painted_frac = 0.0
    fallback_frac = 0.0
    sky_source = "none"
    if has_sky:
        k_sky_margin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))
        dilated_land = cv2.dilate(land_mask.astype(np.uint8), k_sky_margin) > 0
        dist_out_sky = cv2.distanceTransform(
            (~dilated_land).astype(np.uint8), cv2.DIST_L2, 5
        )
        sky_feather = 7.0
        sky_blend = np.clip(1.0 - dist_out_sky / sky_feather, 0.0, 1.0).astype(
            np.float32
        )

        sky_candidates = [
            work / "plates" / "sky.png",
            work / "plates" / "sky_out.png",
            work / "plates" / "sky_painted.png",
            work / "inpaint" / "sky_out.png",
            work / "inpaint" / "sky.png",
            work / "inpaint" / "sky_painted.png",
            work / "sky.png",
            work / "sky_out.png",
            work / "sky_painted.png",
        ]
        sky_inpaint_path = next((p for p in sky_candidates if p.is_file()), None)

        if sky_inpaint_path is not None:
            with Image.open(sky_inpaint_path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                if im.size != (w, h):
                    im = im.resize((w, h), Image.Resampling.LANCZOS)
                sky_fill = np.asarray(im, dtype=np.float32)
            painted_frac = float(np.mean(dilated_land))
            sky_source = str(sky_inpaint_path)
        else:
            sky_fill = _build_sky_row_fill(wide, dilated_land, sky_mask)
            fallback_frac = float(np.mean(dilated_land))
            sky_source = "fallback"

        sky_f = (
            sky_blend[:, :, None] * sky_fill
            + (1.0 - sky_blend[:, :, None]) * wide.astype(np.float32)
        )
        sky_plate = np.clip(np.round(sky_f), 0, 255).astype(np.uint8)

        if np.any(dilated_land):
            bg_rgb = [int(round(v)) for v in sky_f[dilated_land].mean(axis=0)]
        else:
            bg_rgb = [int(round(v)) for v in sky_f.mean(axis=(0, 1))]

        flip = np.fliplr(sky_plate)
        tiled = np.concatenate([flip, sky_plate, flip], axis=1)
        th, tw = tiled.shape[:2]
        if tw > 6144:
            new_w = 6144
            new_h = max(1, int(round(th * (6144.0 / tw))))
            tiled = np.asarray(
                Image.fromarray(tiled, mode="RGB").resize(
                    (new_w, new_h), Image.Resampling.LANCZOS
                ),
                dtype=np.uint8,
            )
        _save_rgb(pack_dir / "sky.jpg", tiled, quality=88)
        sky_meta = {"file": "sky.jpg", "tiles": 3}
    else:
        top_rows = max(1, int(round(h * 0.05)))
        bg_rgb = [int(round(v)) for v in wide[:top_rows, :, :].mean(axis=(0, 1))]
        sky_meta = None

    print(
        f"[pack] sky texture: source={sky_source} painted_frac={painted_frac:.4f} "
        f"fallback_frac={fallback_frac:.4f} thin_to_land={thin_to_land}"
    )

    # h. Pivot depth (central third of photo_box, nearest visible land surface)
    x0, y0, x1, y1 = photo_box
    pw = x1 - x0
    ph = y1 - y0
    cx0 = int(round(x0 + pw / 3.0))
    cx1 = int(round(x0 + 2.0 * pw / 3.0))
    cy0 = int(round(y0 + ph / 3.0))
    cy1 = int(round(y0 + 2.0 * ph / 3.0))

    z_wide = _disp_to_z(disp_norm)
    roi_land = land_mask[cy0:cy1, cx0:cx1]
    if np.any(roi_land):
        pivot_z = float(np.median(z_wide[cy0:cy1, cx0:cx1][roi_land]))
    else:
        pivot_z = float(np.median(z_wide[land_mask]))

    pack_meta = {
        "canvas_w": w,
        "canvas_h": h,
        "photo_box": photo_box,
        "f": f_px,
        "fov_photo_deg": fov,
        "grid_w": grid_w,
        "grid_h": grid_h,
        "inv_max": inv_max,
        "near": near,
        "far": far,
        "layers": layers_meta,
        "sky": sky_meta,
        "background": bg_rgb,
        "pivot_z": pivot_z,
    }
    if (pack_dir / "motion_mask.png").is_file():
        pack_meta["motion_mask"] = "motion_mask.png"

    (pack_dir / "pack.json").write_text(
        json.dumps(pack_meta, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[pack] f={f_px:.2f}px grid={grid_w}x{grid_h} pivot_z={pivot_z:.2f}m bg={bg_rgb}"
    )


def cmd_motionmask(args: argparse.Namespace) -> None:
    gen_path = Path(args.generated)
    work = Path(args.work)

    canvas_meta = json.loads((work / "canvas.json").read_text(encoding="utf-8"))
    w = int(canvas_meta["canvas_w"])
    h = int(canvas_meta["canvas_h"])

    with Image.open(gen_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if im.size != (w, h):
            im = im.resize((w, h), Image.Resampling.LANCZOS)
        gen = np.asarray(im, dtype=np.int16)

    r = gen[:, :, 0]
    g = gen[:, :, 1]
    b = gen[:, :, 2]

    water_raw = (b > 140) & ((b - r) > 60) & ((b - g) > 60)
    veg_raw = (g > 140) & ((g - r) > 60) & ((g - b) > 60)

    water_u8 = cv2.medianBlur(water_raw.astype(np.uint8) * 255, 9)
    veg_u8 = cv2.medianBlur(veg_raw.astype(np.uint8) * 255, 9)

    sky_path = work / "masks" / "sky.png"
    if sky_path.is_file():
        with Image.open(sky_path) as im:
            im = im.convert("L")
            if im.size != (w, h):
                im = im.resize((w, h), Image.Resampling.NEAREST)
            sky_u8 = (np.asarray(im, dtype=np.uint8) > 127).astype(np.uint8) * 255
    else:
        sky_u8 = np.zeros((h, w), dtype=np.uint8)

    water_frac = float(np.mean(water_u8 > 127))
    veg_frac = float(np.mean(veg_u8 > 127))
    sky_frac = float(np.mean(sky_u8 > 127))

    water_f = cv2.GaussianBlur(water_u8.astype(np.float32), (0, 0), sigmaX=6.0, sigmaY=6.0)
    veg_f = cv2.GaussianBlur(veg_u8.astype(np.float32), (0, 0), sigmaX=6.0, sigmaY=6.0)
    sky_f = cv2.GaussianBlur(sky_u8.astype(np.float32), (0, 0), sigmaX=6.0, sigmaY=6.0)

    motion_rgb = np.clip(
        np.round(np.stack([water_f, veg_f, sky_f], axis=-1)), 0, 255
    ).astype(np.uint8)

    pack_dir = work / "pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    _save_rgb(pack_dir / "motion_mask.png", motion_rgb)

    pack_json_path = pack_dir / "pack.json"
    if pack_json_path.is_file():
        pack_meta = json.loads(pack_json_path.read_text(encoding="utf-8"))
        pack_meta["motion_mask"] = "motion_mask.png"
        pack_json_path.write_text(
            json.dumps(pack_meta, indent=2) + "\n", encoding="utf-8"
        )

    print(
        f"[motionmask] water={water_frac:.4f} veg={veg_frac:.4f} sky={sky_frac:.4f}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="relief.py",
        description="Automated relief-layers pipeline for landscape photographs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_canvas = sub.add_parser("canvas", help="Place photo on a magenta canvas for outpainting.")
    p_canvas.add_argument("photo", help="Path to input photograph.")
    p_canvas.add_argument("work", help="Working directory.")
    p_canvas.add_argument("--width-scale", type=float, default=None)
    p_canvas.add_argument("--aspect", default="16:9")
    p_canvas.add_argument("--canvas-width", type=int, default=2752)
    p_canvas.add_argument(
        "--crop",
        nargs=4,
        type=float,
        default=None,
        metavar=("X0", "Y0", "X1", "Y1"),
        help="Comparison crop box as fractions 0..1 of the photo.",
    )
    p_canvas.set_defaults(func=cmd_canvas)

    p_merge = sub.add_parser("merge", help="Colour-match and blend generated image into base.")
    p_merge.add_argument("generated", help="Generated image from image model.")
    p_merge.add_argument("base", help="Base image with magenta regions.")
    p_merge.add_argument("mask", help="8-bit mask (white = painted region).")
    p_merge.add_argument("out", help="Output merged image path.")
    p_merge.add_argument("--feather", type=float, default=12.0)
    p_merge.set_defaults(func=cmd_merge)

    p_depth = sub.add_parser("depth", help="Run Depth Anything V2 ONNX model.")
    p_depth.add_argument("image", help="Input RGB image.")
    p_depth.add_argument("out", help="Output .npy path.")
    p_depth.add_argument("--model", required=True, help="Path to ONNX model.")
    p_depth.add_argument("--long-side", type=int, default=1036)
    p_depth.set_defaults(func=cmd_depth)

    p_split = sub.add_parser("split", help="Segment sky and land depth bands.")
    p_split.add_argument("work", help="Working directory.")
    p_split.add_argument("--bands", type=int, required=True, help="Target number of land bands.")
    p_split.add_argument("--sky", choices=("auto", "none"), default="auto")
    p_split.add_argument("--min-band-frac", type=float, default=0.06)
    p_split.set_defaults(func=cmd_split)

    p_pack = sub.add_parser("pack", help="Pack relief layers and metadata for web viewer.")
    p_pack.add_argument("work", help="Working directory.")
    p_pack.add_argument("--fov", type=float, required=True, help="Horizontal FOV of original photo (deg).")
    p_pack.add_argument("--near", type=float, required=True, help="Nearest land depth (m).")
    p_pack.add_argument("--far", type=float, required=True, help="Farthest land depth (m).")
    p_pack.add_argument("--grid", type=int, default=640)
    p_pack.add_argument("--edge-feather", type=float, default=3.0)
    p_pack.add_argument("--edge-trust", type=int, default=9)
    p_pack.add_argument(
        "--far-solid",
        action="store_true",
        help="Keep all pixels in the farthest band (alpha 255, depth <= far) and do not exclude sky in other bands.",
    )
    p_pack.add_argument(
        "--flatten",
        type=float,
        default=0.0,
        help="Edge-preserving depth flattening radius in px (0 = off).",
    )
    p_pack.add_argument(
        "--tear",
        type=float,
        default=0.0,
        help="Open band alpha where local inverse-depth jump exceeds this fraction of band range (0 = off).",
    )
    p_pack.set_defaults(func=cmd_pack)

    p_motion = sub.add_parser(
        "motionmask",
        help="Build RGB motion mask (water, vegetation, sky) from flat-colour segmentation.",
    )
    p_motion.add_argument("generated", help="Flat-colour generated image (blue=water, green=veg, black=other).")
    p_motion.add_argument("work", help="Working directory.")
    p_motion.set_defaults(func=cmd_motionmask)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
