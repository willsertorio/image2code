#!/usr/bin/env python3
"""Relief-layers pipeline CLI: canvas, merge, depth, geometry, split, pack, motionmask."""

from __future__ import annotations

import argparse
import heapq
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, watershed_ift

_MERGE_FEATHER_DEFAULT = 12.0
_UPRIGHT_DOWN_FRAC = 0.12
_UPRIGHT_HORIZ_FRAC = 0.003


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


def _harmonise_sky_margins(
    sky_f: np.ndarray,
    kept_sky: np.ndarray,
    sky_mask: np.ndarray,
    photo_rect: tuple[int, int, int, int],
    merge_feather: float = _MERGE_FEATHER_DEFAULT,
) -> tuple[np.ndarray, int]:
    h, w = sky_f.shape[:2]
    rx0, ry0, rx1, ry1 = photo_rect
    rx0 = max(0, min(w, rx0))
    ry0 = max(0, min(h, ry0))
    rx1 = max(rx0, min(w, rx1))
    ry1 = max(ry0, min(h, ry1))

    has_left = rx0 > 0
    has_right = rx1 < w
    has_top = ry0 > 0
    has_bot = ry1 < h

    if not (has_left or has_right or has_top or has_bot):
        return sky_f, 0
    if rx1 <= rx0 or ry1 <= ry0:
        return sky_f, 0

    pw = rx1 - rx0
    ph = ry1 - ry0

    # Grow untrusted zone inward past the merge feather band on every painted side.
    inward_x = max(
        int(math.ceil(2.0 * merge_feather)),
        int(math.ceil(0.025 * pw)),
    )
    inward_y = max(
        int(math.ceil(2.0 * merge_feather)),
        int(math.ceil(0.025 * ph)),
    )
    max_inward_x = max(0, (pw - 8) // (4 if (has_left and has_right) else 2))
    max_inward_y = max(0, (ph - 8) // (4 if (has_top and has_bot) else 2))
    inward_x = min(inward_x, max_inward_x)
    inward_y = min(inward_y, max_inward_y)

    tx0 = rx0 + inward_x if has_left else 0
    tx1 = rx1 - inward_x if has_right else w
    ty0 = ry0 + inward_y if has_top else 0
    ty1 = ry1 - inward_y if has_bot else h

    if tx1 <= tx0 or ty1 <= ty0:
        return sky_f, 0

    real_sky = kept_sky
    if not np.any(real_sky[ty0:ty1, tx0:tx1]):
        real_sky = sky_mask
    if not np.any(real_sky[ty0:ty1, tx0:tx1]):
        return sky_f, 0

    ramp_x = max(8, int(round(0.03 * pw)))
    ramp_y = max(8, int(round(0.03 * ph)))
    ramp_x = min(
        ramp_x,
        max(1, (tx1 - tx0) // (2 if (has_left and has_right) else 1)),
    )
    ramp_y = min(
        ramp_y,
        max(1, (ty1 - ty0) // (2 if (has_top and has_bot) else 1)),
    )

    strip_w = max(8, min(ramp_x, int(round(0.03 * pw))))
    strip_h = max(8, min(ramp_y, int(round(0.03 * ph))))
    sigma_y = max(1.0, 0.02 * h)
    sigma_x = max(1.0, 0.02 * w)

    def _vertical_edge_profile(x_start: int, x_end: int) -> np.ndarray:
        ys_valid: list[int] = []
        vals: list[np.ndarray] = []
        for mask_cand in (real_sky, sky_mask):
            for col_a, col_b in ((x_start, x_end), (tx0, tx1)):
                ys_valid.clear()
                vals.clear()
                for y in range(ty0, ty1):
                    sel = mask_cand[y, col_a:col_b]
                    if np.any(sel):
                        ys_valid.append(y)
                        vals.append(np.median(sky_f[y, col_a:col_b][sel], axis=0))
                if ys_valid:
                    break
            if ys_valid:
                break
        ys_arr = np.asarray(ys_valid, dtype=np.float64)
        vals_arr = np.asarray(vals, dtype=np.float64)
        all_y = np.arange(h, dtype=np.float64)
        prof = np.empty((h, 3), dtype=np.float32)
        for c in range(3):
            prof[:, c] = np.interp(all_y, ys_arr, vals_arr[:, c]).astype(np.float32)
        return gaussian_filter1d(prof, sigma=sigma_y, axis=0, mode="nearest").astype(
            np.float32
        )

    def _horizontal_edge_profile(y_start: int, y_end: int) -> np.ndarray:
        xs_valid: list[int] = []
        vals: list[np.ndarray] = []
        for mask_cand in (real_sky, sky_mask):
            for row_a, row_b in ((y_start, y_end), (ty0, ty1)):
                xs_valid.clear()
                vals.clear()
                for x in range(tx0, tx1):
                    sel = mask_cand[row_a:row_b, x]
                    if np.any(sel):
                        xs_valid.append(x)
                        vals.append(np.median(sky_f[row_a:row_b, x][sel], axis=0))
                if xs_valid:
                    break
            if xs_valid:
                break
        xs_arr = np.asarray(xs_valid, dtype=np.float64)
        vals_arr = np.asarray(vals, dtype=np.float64)
        all_x = np.arange(w, dtype=np.float64)
        prof = np.empty((w, 3), dtype=np.float32)
        for c in range(3):
            prof[:, c] = np.interp(all_x, xs_arr, vals_arr[:, c]).astype(np.float32)
        return gaussian_filter1d(prof, sigma=sigma_x, axis=0, mode="nearest").astype(
            np.float32
        )

    left_col = (
        _vertical_edge_profile(tx0, min(tx1, tx0 + strip_w)) if has_left else None
    )
    right_col = (
        _vertical_edge_profile(max(tx0, tx1 - strip_w), tx1) if has_right else None
    )
    top_row = (
        _horizontal_edge_profile(ty0, min(ty1, ty0 + strip_h)) if has_top else None
    )
    if has_bot:
        bot_src = sky_f[ty1 - 1, tx0:tx1].astype(np.float64)
        all_x = np.arange(w, dtype=np.float64)
        xs_in = np.arange(tx0, tx1, dtype=np.float64)
        bot_row = np.empty((w, 3), dtype=np.float32)
        for c in range(3):
            bot_row[:, c] = np.interp(all_x, xs_in, bot_src[:, c]).astype(np.float32)
        bot_row = gaussian_filter1d(
            bot_row, sigma=sigma_x, axis=0, mode="nearest"
        ).astype(np.float32)
    else:
        bot_row = None

    ys_grid, xs_grid = np.indices((h, w), dtype=np.float32)

    # Smooth cross-fade weights: 1.0 in untrusted zone, ramping to 0.0 inside trusted edge.
    def _smooth_inv(t: np.ndarray) -> np.ndarray:
        tc = np.clip(t, 0.0, 1.0)
        return 1.0 - tc * tc * (3.0 - 2.0 * tc)

    w_keep = np.ones((h, w), dtype=np.float32)
    p_sum = np.zeros((h, w), dtype=np.float32)
    ext_num = np.zeros((h, w, 3), dtype=np.float32)

    if left_col is not None:
        w_left = _smooth_inv((xs_grid - float(tx0)) / float(ramp_x))
        w_keep *= 1.0 - w_left
        p_left = w_left * (
            1.0 + np.maximum(float(tx0) - xs_grid, 0.0) / float(ramp_x)
        )
        p_sum += p_left
        ext_num += p_left[:, :, None] * left_col[:, None, :]

    if right_col is not None:
        w_right = _smooth_inv((float(tx1 - 1) - xs_grid) / float(ramp_x))
        w_keep *= 1.0 - w_right
        p_right = w_right * (
            1.0 + np.maximum(xs_grid - float(tx1 - 1), 0.0) / float(ramp_x)
        )
        p_sum += p_right
        ext_num += p_right[:, :, None] * right_col[:, None, :]

    if top_row is not None:
        w_top = _smooth_inv((ys_grid - float(ty0)) / float(ramp_y))
        w_keep *= 1.0 - w_top
        p_top = w_top * (
            1.0 + np.maximum(float(ty0) - ys_grid, 0.0) / float(ramp_y)
        )
        p_sum += p_top
        ext_num += p_top[:, :, None] * top_row[None, :, :]

    if bot_row is not None:
        w_bot = _smooth_inv((float(ty1 - 1) - ys_grid) / float(ramp_y))
        w_keep *= 1.0 - w_bot
        p_bot = w_bot * (
            1.0 + np.maximum(ys_grid - float(ty1 - 1), 0.0) / float(ramp_y)
        )
        p_sum += p_bot
        ext_num += p_bot[:, :, None] * bot_row[None, :, :]

    w_rebuild = 1.0 - w_keep
    ext_f = np.where(
        p_sum[:, :, None] > 1e-6,
        ext_num / np.maximum(p_sum[:, :, None], 1e-6),
        sky_f,
    ).astype(np.float32)

    outside_photo = np.ones((h, w), dtype=bool)
    outside_photo[ry0:ry1, rx0:rx1] = False

    # Preserve subtle high-frequency cloud texture only far outside photo_rect.
    hf_sigma = max(12.0, 0.03 * w)
    out_f = outside_photo.astype(np.float32)
    num = cv2.GaussianBlur(
        sky_f * out_f[:, :, None], (0, 0), sigmaX=hf_sigma, sigmaY=hf_sigma
    )
    den = cv2.GaussianBlur(out_f, (0, 0), sigmaX=hf_sigma, sigmaY=hf_sigma)
    sky_low_out = np.where(
        den[:, :, None] > 1e-4, num / np.maximum(den[:, :, None], 1e-4), sky_f
    )
    sky_hf = sky_f - sky_low_out

    dx_out = np.maximum(np.maximum(rx0 - xs_grid, 0.0), xs_grid - (rx1 - 1))
    dy_out = np.maximum(np.maximum(ry0 - ys_grid, 0.0), ys_grid - (ry1 - 1))
    d_out = np.hypot(dx_out, dy_out)
    feather_w = max(8.0, 0.04 * w)
    t_out = np.clip(d_out / feather_w, 0.0, 1.0)
    hf_inward_taper = t_out * t_out * (3.0 - 2.0 * t_out)

    taper_w = max(8.0, 0.04 * w)
    d_outer_x = np.minimum(xs_grid, (w - 1) - xs_grid)
    outer_taper = np.clip(d_outer_x / taper_w, 0.0, 1.0)
    hf_mask = (
        (outside_photo & sky_mask).astype(np.float32)
        * outer_taper
        * hf_inward_taper
    )
    rebuilt_out = np.clip(ext_f + 0.25 * hf_mask[:, :, None] * sky_hf, 0.0, 255.0)

    out = sky_f.copy()
    out[outside_photo] = rebuilt_out[outside_photo]

    inside_sky = (~outside_photo) & sky_mask & (w_rebuild > 0.0)
    if np.any(inside_sky):
        blended_in = (
            (1.0 - w_rebuild[:, :, None]) * sky_f + w_rebuild[:, :, None] * ext_f
        )
        out[inside_sky] = np.clip(blended_in[inside_sky], 0.0, 255.0)

    # Check horizontal adjacent-column step across old border vs untouched real sky.
    if has_left or has_right:
        col_diff = np.abs(out[:, 1:, :] - out[:, :-1, :])
        both_sky = sky_mask[:, 1:] & sky_mask[:, :-1]

        def _max_col_step(cols: list[int]) -> float:
            best = 0.0
            for x in cols:
                sel = both_sky[:, x - 1]
                if int(sel.sum()) >= 4:
                    step = float(np.max(np.median(col_diff[sel, x - 1, :], axis=0)))
                    if step > best:
                        best = step
            return best

        border_cols: list[int] = []
        if has_left:
            border_cols.extend(range(max(1, rx0 - 2), min(w, rx0 + 3)))
        if has_right:
            border_cols.extend(range(max(1, rx1 - 2), min(w, rx1 + 3)))

        int_x0 = max(1, tx0 + (ramp_x if has_left else 0) + 1)
        int_x1 = min(w, tx1 - (ramp_x if has_right else 0) - 1)
        interior_cols = list(range(int_x0, int_x1)) if int_x1 > int_x0 else []

        border_step = _max_col_step(border_cols)
        interior_step = _max_col_step(interior_cols)
        print(
            f"[pack] sky border step: border_max={border_step:.3f} "
            f"interior_max={interior_step:.3f}"
        )

    harmonised_px = int((outside_photo | inside_sky).sum())
    return out.astype(np.float32), harmonised_px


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


def cmd_geometry(args: argparse.Namespace) -> None:
    import onnxruntime as ort
    from scipy.optimize import least_squares

    t0 = time.perf_counter()
    img_path = Path(args.image)
    out_npy = Path(args.out)
    model_path = Path(args.model)

    rgb = _load_rgb(img_path)
    orig_h, orig_w = rgb.shape[:2]

    scale = float(args.long_side) / max(orig_w, orig_h)
    in_w = max(14, int(round((orig_w * scale) / 14.0)) * 14)
    in_h = max(14, int(round((orig_h * scale) / 14.0)) * 14)

    resized = np.asarray(
        Image.fromarray(rgb, mode="RGB").resize((in_w, in_h), Image.Resampling.LANCZOS),
        dtype=np.float32,
    ) / 255.0
    x = np.ascontiguousarray(np.transpose(resized, (2, 0, 1))[None, ...], dtype=np.float32)
    num_tokens = np.array(int(args.tokens), dtype=np.int64)

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    raw_outs = sess.run(out_names, {"image": x, "num_tokens": num_tokens})
    out_map = dict(zip(out_names, raw_outs))

    points = np.asarray(out_map["points"][0], dtype=np.float64)
    mask_net = np.asarray(out_map["mask"][0], dtype=np.float32)
    metric_scale = float(np.squeeze(out_map["metric_scale"]))

    mh, mw = points.shape[:2]
    a = mw / float(mh)
    d = math.sqrt(a * a + 1.0)
    u_lin = ((np.arange(mw, dtype=np.float64) + 0.5) / mw * 2.0 - 1.0) * (a / d)
    v_lin = ((np.arange(mh, dtype=np.float64) + 0.5) / mh * 2.0 - 1.0) * (1.0 / d)
    u_grid, v_grid = np.meshgrid(u_lin, v_lin)

    valid_net = (
        (mask_net > 0.5)
        & np.isfinite(points[:, :, 0])
        & np.isfinite(points[:, :, 1])
        & np.isfinite(points[:, :, 2])
    )
    valid_idx = np.flatnonzero(valid_net)
    if valid_idx.size == 0:
        raise RuntimeError("MoGe-2 predicted no valid pixels")

    rng = np.random.default_rng(0)
    n_sample = min(valid_idx.size, max(1, int(round(0.02 * valid_idx.size))))
    sample_idx = rng.choice(valid_idx, size=n_sample, replace=False)

    px = points[:, :, 0].ravel()[sample_idx]
    py = points[:, :, 1].ravel()[sample_idx]
    pz = points[:, :, 2].ravel()[sample_idx]
    pu = u_grid.ravel()[sample_idx]
    pv = v_grid.ravel()[sample_idx]

    s_min = float(-np.min(pz)) + 1e-4
    s0 = max(0.0, s_min + 0.1)

    def _focal_for_shift(s_val: float) -> tuple[float, np.ndarray, np.ndarray]:
        inv_zs = 1.0 / (pz + s_val)
        rx = px * inv_zs
        ry = py * inv_zs
        denom = float(np.sum(rx * rx + ry * ry))
        f_val = float(np.sum(rx * pu + ry * pv) / denom) if denom > 1e-12 else 1.0
        return f_val, rx, ry

    def _residuals(params: np.ndarray) -> np.ndarray:
        f_val, rx, ry = _focal_for_shift(float(params[0]))
        return np.concatenate([f_val * rx - pu, f_val * ry - pv])

    opt = least_squares(
        _residuals,
        x0=np.array([s0], dtype=np.float64),
        bounds=(np.array([s_min], dtype=np.float64), np.array([np.inf], dtype=np.float64)),
        loss="soft_l1",
        f_scale=0.01,
    )
    shift = float(opt.x[0])
    f_norm, _, _ = _focal_for_shift(shift)
    if f_norm <= 0.0:
        raise RuntimeError(f"Non-positive recovered focal length: {f_norm}")

    f_px = float(f_norm * math.hypot(orig_w, orig_h) / 2.0)
    fov_x_deg = float(math.degrees(2.0 * math.atan(orig_w / (2.0 * f_px))))

    z_m_net = ((points[:, :, 2] + shift) * metric_scale).astype(np.float32)
    z_m = cv2.resize(z_m_net, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR).astype(
        np.float32
    )
    mask_full = (
        cv2.resize(mask_net, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR) > 0.5
    )

    z_m = np.maximum(z_m, np.float32(0.05))
    inv_depth = np.zeros((orig_h, orig_w), dtype=np.float32)
    inv_depth[mask_full] = (1.0 / z_m[mask_full]).astype(np.float32)

    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, inv_depth)

    p995 = float(np.percentile(inv_depth, 99.5))
    if p995 > 0.0:
        vis = np.clip(inv_depth / p995, 0.0, 1.0)
    else:
        vis = np.zeros_like(inv_depth)
    vis_u8 = np.clip(np.round(vis * 255.0), 0, 255).astype(np.uint8)
    _save_gray(out_npy.with_suffix(".png"), vis_u8)

    valid_frac = float(np.mean(mask_full))
    if np.any(mask_full):
        pcts = np.percentile(z_m[mask_full], [1, 10, 50, 90, 99])
        depth_pcts = {
            "1": float(pcts[0]),
            "10": float(pcts[1]),
            "50": float(pcts[2]),
            "90": float(pcts[3]),
            "99": float(pcts[4]),
        }
    else:
        depth_pcts = {"1": 0.0, "10": 0.0, "50": 0.0, "90": 0.0, "99": 0.0}

    meta = {
        "f_px": f_px,
        "fov_x_deg": fov_x_deg,
        "metric_scale": metric_scale,
        "shift": shift,
        "valid_frac": valid_frac,
        "depth_m_percentiles": depth_pcts,
    }
    out_npy.with_suffix(".json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    elapsed = time.perf_counter() - t0
    print(
        f"[geometry] {orig_w}x{orig_h} (net {in_w}x{in_h}) "
        f"f_px={f_px:.2f} fov_x_deg={fov_x_deg:.2f} valid_frac={valid_frac:.4f} "
        f"depth_m(p1/10/50/90/99)="
        f"{depth_pcts['1']:.2f}/{depth_pcts['10']:.2f}/{depth_pcts['50']:.2f}/"
        f"{depth_pcts['90']:.2f}/{depth_pcts['99']:.2f} time={elapsed:.2f}s"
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


def _norm_conv_rgb(
    plate_f: np.ndarray, weight_f: np.ndarray, sigma: float
) -> tuple[np.ndarray, np.ndarray]:
    h, w = weight_f.shape
    scale = min(1.0, 12.0 / max(sigma, 1e-6))
    weighted = plate_f * weight_f[:, :, None]
    if scale < 0.95:
        dw = max(8, int(round(w * scale)))
        dh = max(8, int(round(h * scale)))
        num_ds = cv2.resize(weighted, (dw, dh), interpolation=cv2.INTER_AREA)
        den_ds = cv2.resize(weight_f, (dw, dh), interpolation=cv2.INTER_AREA)
        sx = sigma * (dw / float(w))
        sy = sigma * (dh / float(h))
        num_ds = cv2.GaussianBlur(
            num_ds, (0, 0), sigmaX=sx, sigmaY=sy, borderType=cv2.BORDER_REPLICATE
        )
        den_ds = cv2.GaussianBlur(
            den_ds, (0, 0), sigmaX=sx, sigmaY=sy, borderType=cv2.BORDER_REPLICATE
        )
        num = cv2.resize(num_ds, (w, h), interpolation=cv2.INTER_LINEAR)
        den = cv2.resize(den_ds, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        num = cv2.GaussianBlur(
            weighted, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE
        )
        den = cv2.GaussianBlur(
            weight_f, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE
        )
    return num.astype(np.float32), den.astype(np.float32)


def _haze_fill_far_plate(
    plate: np.ndarray,
    inpaint_mask: np.ndarray,
    nearer_masks: list[np.ndarray],
) -> tuple[np.ndarray, float, float]:
    h, w = inpaint_mask.shape
    nearer_union = np.zeros((h, w), dtype=bool)
    for m in nearer_masks:
        nearer_union |= m

    src_raw = (~inpaint_mask) & (~nearer_union)
    r_erode = max(3, int(round(0.004 * w)))
    k_erode_s = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * r_erode + 1, 2 * r_erode + 1)
    )
    src_mask = cv2.erode(src_raw.astype(np.uint8), k_erode_s) > 0
    src_count = int(src_mask.sum())
    src_frac = float(src_count) / float(h * w)
    if src_count < 500:
        return plate, 0.0, src_frac

    plate_f = plate.astype(np.float32)
    s_f = src_mask.astype(np.float32)
    mean_col = plate_f[src_mask].mean(axis=0).astype(np.float32)

    sigma1 = max(2.0, 0.025 * w)
    num1, den1 = _norm_conv_rgb(plate_f, s_f, sigma1)

    if float(den1.min()) < 1e-2:
        num2, den2 = _norm_conv_rgb(plate_f, s_f, 4.0 * sigma1)
        a2 = np.clip((den2 - 1e-3) / 9e-3, 0.0, 1.0)
        s2 = np.where(
            den2[:, :, None] > 1e-6,
            num2 / np.maximum(den2[:, :, None], 1e-6),
            mean_col[None, None, :],
        )
        fallback = a2[:, :, None] * s2 + (1.0 - a2[:, :, None]) * mean_col[None, None, :]
    else:
        fallback = np.broadcast_to(mean_col[None, None, :], (h, w, 3))

    a1 = np.clip((den1 - 1e-3) / 9e-3, 0.0, 1.0)
    s1 = np.where(
        den1[:, :, None] > 1e-6,
        num1 / np.maximum(den1[:, :, None], 1e-6),
        fallback,
    )
    smooth = a1[:, :, None] * s1 + (1.0 - a1[:, :, None]) * fallback

    r_dil = max(3, int(round(0.004 * w)))
    k_dil_r = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * r_dil + 1, 2 * r_dil + 1)
    )
    replace_mask = cv2.dilate(inpaint_mask.astype(np.uint8), k_dil_r) > 0

    sigma_w = max(2.0, 0.003 * w)
    weight = cv2.GaussianBlur(
        replace_mask.astype(np.float32), (0, 0), sigmaX=sigma_w, sigmaY=sigma_w
    )
    weight = np.clip(weight, 0.0, 1.0)
    weight[inpaint_mask] = 1.0

    blended = plate_f * (1.0 - weight[:, :, None]) + smooth * weight[:, :, None]
    new_plate = np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8)
    replaced_frac = float(np.mean(replace_mask))
    return new_plate, replaced_frac, src_frac


def _merge_small_pieces(
    labels: np.ndarray, n_seeds: int, min_area: int
) -> tuple[np.ndarray, int, dict[int, set[int]]]:
    areas = np.bincount(labels.ravel(), minlength=n_seeds + 1)

    a_h = labels[:, :-1]
    b_h = labels[:, 1:]
    m_h = (a_h > 0) & (b_h > 0) & (a_h != b_h)

    a_v = labels[:-1, :]
    b_v = labels[1:, :]
    m_v = (a_v > 0) & (b_v > 0) & (a_v != b_v)

    u = np.concatenate([a_h[m_h], a_v[m_v]]).astype(np.int64)
    v = np.concatenate([b_h[m_h], b_v[m_v]]).astype(np.int64)

    adj: dict[int, dict[int, int]] = {
        p: {} for p in range(1, n_seeds + 1) if areas[p] > 0
    }
    if u.size > 0:
        lo = np.minimum(u, v)
        hi = np.maximum(u, v)
        stride = np.int64(n_seeds + 1)
        uniq_keys, counts = np.unique(lo * stride + hi, return_counts=True)
        for key, cnt in zip(uniq_keys.tolist(), counts.tolist()):
            p = int(key // int(stride))
            q = int(key % int(stride))
            adj[p][q] = cnt
            adj[q][p] = cnt

    area_map = {p: int(areas[p]) for p in adj}
    active = set(adj.keys())
    parent = {p: p for p in active}

    heap: list[tuple[int, int]] = [
        (area_map[p], p) for p in active if area_map[p] < min_area
    ]
    heapq.heapify(heap)

    while heap:
        a_val, p = heapq.heappop(heap)
        if p not in active or area_map[p] != a_val:
            continue
        if a_val >= min_area:
            break
        nbs = adj[p]
        if not nbs:
            continue
        q = max(nbs.items(), key=lambda kv: (kv[1], area_map[kv[0]]))[0]
        parent[p] = q
        active.remove(p)
        area_map[q] += a_val

        for r, w_pr in list(nbs.items()):
            del adj[r][p]
            if r != q:
                adj[q][r] = adj[q].get(r, 0) + w_pr
                adj[r][q] = adj[r].get(q, 0) + w_pr
        del adj[p]

        if area_map[q] < min_area:
            heapq.heappush(heap, (area_map[q], q))

    def _find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    sorted_roots = sorted(active)
    root_to_new = {r: idx + 1 for idx, r in enumerate(sorted_roots)}
    n_pieces = len(sorted_roots)

    lut = np.zeros(n_seeds + 1, dtype=np.int32)
    for old_id in parent:
        lut[old_id] = root_to_new[_find(old_id)]

    new_labels = lut[labels]
    final_adj: dict[int, set[int]] = {
        root_to_new[r]: {root_to_new[nb] for nb in adj[r]} for r in sorted_roots
    }
    return new_labels, n_pieces, final_adj


def _assign_piece_inv_depths(
    labels: np.ndarray,
    inv_w: np.ndarray,
    dist_w: np.ndarray,
    n_pieces: int,
    adj: dict[int, set[int]],
    inv_z_min: float,
    inv_z_max: float,
) -> np.ndarray:
    wh, ww = labels.shape
    piece_inv = np.zeros(n_pieces + 1, dtype=np.float64)
    orig_med = np.zeros(n_pieces + 1, dtype=np.float64)
    piece_area = np.zeros(n_pieces + 1, dtype=np.float64)

    flat_lbl = labels.ravel()
    nz = flat_lbl > 0
    nz_lbl = flat_lbl[nz]
    nz_idx = np.flatnonzero(nz)
    order = np.argsort(nz_lbl, kind="mergesort")
    sorted_lbl = nz_lbl[order]
    sorted_idx = nz_idx[order]

    counts = np.bincount(sorted_lbl, minlength=n_pieces + 1)
    ends = np.cumsum(counts)
    starts = ends - counts

    ys_all = (sorted_idx // ww).astype(np.int32)
    inv_all = inv_w.ravel()[sorted_idx]
    dist_all = dist_w.ravel()[sorted_idx]

    for p in range(1, n_pieces + 1):
        s = int(starts[p])
        e = int(ends[p])
        if e <= s:
            piece_inv[p] = inv_z_min
            orig_med[p] = inv_z_min
            piece_area[p] = 1.0
            continue
        vals = inv_all[s:e]
        ys = ys_all[s:e]
        ds = dist_all[s:e]

        piece_area[p] = float(e - s)
        orig_med[p] = float(np.median(vals))

        y_min = int(ys.min())
        y_max = int(ys.max())
        y_cut = y_min + (y_max - y_min) / 3.0
        lower = ys >= y_cut
        if np.any(lower):
            vals_l = vals[lower]
            ds_l = ds[lower]
        else:
            vals_l = vals
            ds_l = ds

        if ds_l.size >= 16:
            d_thr = float(np.percentile(ds_l, 25.0))
            dense = ds_l >= d_thr
            vals_sub = vals_l[dense] if np.any(dense) else vals_l
        else:
            vals_sub = vals_l

        # Median of the nearest 50% of pixels in the lower, denser part = 75th percentile
        body_val = float(np.percentile(vals_sub, 75.0))
        piece_inv[p] = float(np.clip(body_val, inv_z_min, inv_z_max))

    # Enforce original median near/far order across all touching piece pairs
    edges: list[tuple[int, int]] = []
    outgoing: dict[int, list[int]] = {p: [] for p in range(1, n_pieces + 1)}
    for p, nbs in adj.items():
        for q in nbs:
            if p < q:
                if orig_med[p] > orig_med[q]:
                    edges.append((p, q))
                    outgoing[p].append(q)
                elif orig_med[q] > orig_med[p]:
                    edges.append((q, p))
                    outgoing[q].append(p)

    if edges:
        for _ in range(60):
            changed = False
            for u, v in edges:
                if piece_inv[u] < piece_inv[v]:
                    wu = piece_area[u]
                    wv = piece_area[v]
                    mid = (wu * piece_inv[u] + wv * piece_inv[v]) / (wu + wv)
                    piece_inv[u] = mid
                    piece_inv[v] = mid
                    changed = True
            if not changed:
                break

        desc_order = sorted(
            range(1, n_pieces + 1), key=lambda p: orig_med[p], reverse=True
        )
        for u in desc_order:
            xu = piece_inv[u]
            for v in outgoing[u]:
                if piece_inv[v] > xu:
                    piece_inv[v] = xu

    piece_inv[1:] = np.clip(piece_inv[1:], inv_z_min, inv_z_max)
    return piece_inv.astype(np.float32)


def _split_band_pieces(
    visible: np.ndarray,
    z_pre_flat: np.ndarray,
    inv_z_min: float,
    inv_z_max: float,
    grid_w: int,
    grid_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    h, w = visible.shape
    if not np.any(visible):
        inv_grid = np.full((grid_h, grid_w), inv_z_min, dtype=np.float32)
        return (
            inv_grid,
            np.zeros((h, w), dtype=np.int32),
            np.array([0.0], dtype=np.float32),
            0,
        )

    scale = min(1.0, 1376.0 / float(max(w, h)))
    ww = max(32, int(round(w * scale)))
    wh = max(32, int(round(h * scale)))

    if scale < 0.999:
        vis_w = (
            cv2.resize(
                visible.astype(np.float32), (ww, wh), interpolation=cv2.INTER_AREA
            )
            > 0.25
        )
        inv_w = cv2.resize(
            (1.0 / z_pre_flat).astype(np.float32),
            (ww, wh),
            interpolation=cv2.INTER_LINEAR,
        )
    else:
        vis_w = visible.copy()
        inv_w = (1.0 / z_pre_flat).astype(np.float32)

    if not np.any(vis_w):
        vis_w = (
            cv2.resize(
                visible.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST
            )
            > 0
        )

    p5, p95 = np.percentile(inv_w[vis_w], [5.0, 95.0])
    inv_span = max(float(p95 - p5), 1e-6)

    inv_ext = _outward_fill(inv_w, vis_w)
    inv_med = cv2.medianBlur(inv_ext.astype(np.float32), 5)

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    jump_d = (cv2.dilate(inv_med, k5) - cv2.erode(inv_med, k5)) / inv_span

    dist_vis = cv2.distanceTransform(vis_w.astype(np.uint8), cv2.DIST_L2, 5)
    sigma_d = max(1.5, 0.002 * ww)
    dist_vis_s = cv2.GaussianBlur(dist_vis, (0, 0), sigmaX=sigma_d, sigmaY=sigma_d)

    # Separate solid object bodies across depth steps and silhouette concavities
    depth_step_thresh = 0.14
    body_mask = vis_w & (jump_d <= depth_step_thresh)
    dist_body = cv2.distanceTransform(body_mask.astype(np.uint8), cv2.DIST_L2, 5)
    dist_body_s = cv2.GaussianBlur(dist_body, (0, 0), sigmaX=sigma_d, sigmaY=sigma_d)

    r_peak_x = max(5, int(round(0.011 * ww)))
    r_peak_y = max(7, int(round(0.017 * ww)))
    k_peak = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * r_peak_x + 1, 2 * r_peak_y + 1)
    )
    max_body = cv2.dilate(dist_body_s, k_peak)
    r_min_peak = max(2.5, 0.0025 * ww)
    peaks = body_mask & (dist_body_s >= r_min_peak) & (dist_body_s >= max_body - 1e-6)

    n_peaks, markers = cv2.connectedComponents(peaks.astype(np.uint8), connectivity=8)
    markers = markers.astype(np.int32)
    next_id = int(n_peaks)

    # Ensure every connected component of vis_w has at least one seed
    n_cc, cc_vis = cv2.connectedComponents(vis_w.astype(np.uint8), connectivity=8)
    has_seed = np.zeros(n_cc, dtype=bool)
    has_seed[0] = True
    seed_ccs = np.unique(cc_vis[markers > 0])
    has_seed[seed_ccs] = True
    missing_ccs = np.flatnonzero(~has_seed)
    if missing_ccs.size > 0:
        miss_mask = ~has_seed[cc_vis]
        miss_idx = np.flatnonzero(miss_mask)
        miss_lbl = cc_vis.ravel()[miss_idx]
        miss_dist = dist_vis.ravel()[miss_idx]
        order_m = np.argsort(miss_lbl, kind="mergesort")
        s_lbl = miss_lbl[order_m]
        s_idx = miss_idx[order_m]
        s_dist = miss_dist[order_m]
        splits = np.flatnonzero(np.diff(s_lbl)) + 1
        starts_m = np.concatenate([[0], splits])
        ends_m = np.concatenate([splits, [s_lbl.size]])
        m_flat = markers.ravel()
        for a_i, b_i in zip(starts_m.tolist(), ends_m.tolist()):
            best_pos = a_i + int(np.argmax(s_dist[a_i:b_i]))
            m_flat[s_idx[best_pos]] = next_id
            next_id += 1

    n_seeds = next_id - 1

    # Watershed topography: depth barriers in solid bodies + silhouette concavities.
    # Downweight depth barriers inside thin tips so tips attach to the body below them.
    r_thin = max(4.0, 0.005 * ww)
    body_weight = np.clip(dist_vis / r_thin, 0.0, 1.0)
    jump_norm = np.clip(jump_d / 0.35, 0.0, 1.0) * body_weight
    dist_ref = max(float(np.percentile(dist_vis_s[vis_w], 95.0)), 1.0)
    concav = 1.0 - np.clip(dist_vis_s / dist_ref, 0.0, 1.0)
    topo_f = np.clip(0.65 * jump_norm + 0.35 * concav, 0.0, 1.0)

    topo_u16 = np.full((wh, ww), 65535, dtype=np.uint16)
    topo_u16[vis_w] = np.clip(np.round(topo_f[vis_w] * 60000.0), 0, 60000).astype(
        np.uint16
    )

    ws_labels = watershed_ift(
        np.ascontiguousarray(topo_u16), np.ascontiguousarray(markers)
    )
    ws_labels = ws_labels.astype(np.int32)
    ws_labels[~vis_w] = 0

    min_piece_area = max(16, int(round(0.0005 * wh * ww)))
    labels_w, n_pieces, adj = _merge_small_pieces(ws_labels, n_seeds, min_piece_area)

    piece_inv = _assign_piece_inv_depths(
        labels_w, inv_w, dist_vis, n_pieces, adj, inv_z_min, inv_z_max
    )

    # Outward-fill piece IDs so rims and grid cells keep exact constant piece depth
    labels_filled = _outward_fill(labels_w, labels_w > 0)

    gy = np.clip(
        np.round((np.arange(grid_h) + 0.5) * (wh / float(grid_h)) - 0.5).astype(
            np.int32
        ),
        0,
        wh - 1,
    )
    gx = np.clip(
        np.round((np.arange(grid_w) + 0.5) * (ww / float(grid_w)) - 0.5).astype(
            np.int32
        ),
        0,
        ww - 1,
    )
    grid_labels = labels_filled[gy[:, None], gx[None, :]]
    inv_z_grid = piece_inv[grid_labels].astype(np.float32)

    # Full-resolution piece labels for preview
    if scale < 0.999:
        fy = np.clip(
            np.round((np.arange(h) + 0.5) * (wh / float(h)) - 0.5).astype(np.int32),
            0,
            wh - 1,
        )
        fx = np.clip(
            np.round((np.arange(w) + 0.5) * (ww / float(w)) - 0.5).astype(np.int32),
            0,
            ww - 1,
        )
        full_labels = labels_filled[fy[:, None], fx[None, :]]
        full_labels = np.where(visible, full_labels, np.int32(0))
    else:
        full_labels = labels_w

    piece_z = np.zeros(n_pieces + 1, dtype=np.float32)
    if n_pieces > 0:
        piece_z[1:] = (1.0 / piece_inv[1:]).astype(np.float32)

    return inv_z_grid, full_labels, piece_z, n_pieces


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

    fov = float(args.fov)
    near = float(args.near)
    far = float(args.far)
    grid_w = int(args.grid)
    grid_h = int(round(grid_w * h / w))
    edge_feather = float(args.edge_feather)
    edge_trust = int(args.edge_trust)
    far_solid = bool(args.far_solid)
    flatten_px = float(args.flatten)
    tear_frac = float(args.tear)
    use_pieces = bool(args.pieces)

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

    z_photo = _disp_to_z(disp_norm)
    inv_ref = (1.0 / z_photo).astype(np.float32)

    pack_dir = work / "pack"
    pack_dir.mkdir(parents=True, exist_ok=True)

    k_near_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    k_dil3 = np.ones((3, 3), dtype=np.uint8)
    k_tear = np.ones((5, 5), dtype=np.uint8)
    k_erode = (
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * edge_trust + 1, 2 * edge_trust + 1)
        )
        if edge_trust > 0
        else None
    )
    k_sky_near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    k_alpha_erode2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_color_erode3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    r_rim = max(3, int(round(0.004 * w)))
    k_rim = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * r_rim + 1, 2 * r_rim + 1)
    )
    near_sky = (
        (cv2.dilate(sky_mask.astype(np.uint8), k_sky_near) > 0)
        if np.any(sky_mask)
        else np.zeros((h, w), dtype=bool)
    )
    has_near_sky = bool(np.any(near_sky)) and (not far_solid)

    # Clean sky estimate & thin-part reassignment to land bands
    sky_eroded12 = np.zeros((h, w), dtype=bool)
    thin_masks = [np.zeros((h, w), dtype=bool) for _ in range(n)]
    thin_groups_by_band: list[list[tuple[np.ndarray, np.ndarray, int, int]]] = [
        [] for _ in range(n)
    ]
    thin_all = np.zeros((h, w), dtype=bool)

    if has_sky:
        k_sky_erode12 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        sky_eroded12 = cv2.erode(sky_mask.astype(np.uint8), k_sky_erode12) > 0
        if not np.any(sky_eroded12):
            sky_eroded12 = sky_mask.copy()

        sky_init = _outward_fill(wide, sky_eroded12)
        k_med = max(31, int(round(0.015 * w)) | 1)
        sky_med = cv2.medianBlur(sky_init, k_med).astype(np.float32)

        sky_e12_f = sky_eroded12.astype(np.float32)
        sigma_clean = max(12.0, k_med / 2.5)
        num = cv2.GaussianBlur(
            sky_med * sky_e12_f[:, :, None],
            (0, 0),
            sigmaX=sigma_clean,
            sigmaY=sigma_clean,
        )
        den = cv2.GaussianBlur(
            sky_e12_f, (0, 0), sigmaX=sigma_clean, sigmaY=sigma_clean
        )
        clean_sky = np.where(
            den[:, :, None] > 1e-4,
            num / np.maximum(den[:, :, None], 1e-4),
            sky_med,
        ).astype(np.float32)

        band_owner = np.full((h, w), -1, dtype=np.int32)
        for k in range(n):
            band_owner[band_masks[k]] = k
        any_band = band_owner >= 0

        if np.any(any_band):
            dist_to_land, nearest_land_idx = distance_transform_edt(
                ~any_band, return_distances=True, return_indices=True
            )
            nearest_land_y, nearest_land_x = nearest_land_idx

            wide_f = wide.astype(np.float32)
            color_diff = np.max(np.abs(wide_f - clean_sky), axis=2)
            cand = sky_mask & (color_diff > 22.0) & (dist_to_land <= 0.06 * w)

            grad_mag = np.zeros((h, w), dtype=np.float32)
            for c in range(3):
                gx = cv2.Sobel(wide_f[:, :, c], cv2.CV_32F, 1, 0, ksize=3) * 0.125
                gy = cv2.Sobel(wide_f[:, :, c], cv2.CV_32F, 0, 1, ksize=3) * 0.125
                grad_mag = np.maximum(grad_mag, np.hypot(gx, gy))

            n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(
                cand.astype(np.uint8), connectivity=8
            )
            max_group_area = 0.005 * h * w
            near_thresh = 0.025 * w

            for lbl in range(1, n_cc):
                area = int(cc_stats[lbl, cv2.CC_STAT_AREA])
                if area > max_group_area:
                    continue
                left = int(cc_stats[lbl, cv2.CC_STAT_LEFT])
                top = int(cc_stats[lbl, cv2.CC_STAT_TOP])
                bw = int(cc_stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(cc_stats[lbl, cv2.CC_STAT_HEIGHT])

                comp_tight = cc_labels[top : top + bh, left : left + bw] == lbl
                dists = dist_to_land[top : top + bh, left : left + bw][comp_tight]
                min_dist = float(dists.min())
                max_dist = float(dists.max())
                if not (min_dist <= 5.0 or max_dist <= near_thresh):
                    continue

                y0_b = max(0, top - 1)
                y1_b = min(h, top + bh + 1)
                x0_b = max(0, left - 1)
                x1_b = min(w, left + bw + 1)
                comp_box = (cc_labels[y0_b:y1_b, x0_b:x1_b] == lbl).astype(np.uint8)
                boundary = (
                    cv2.dilate(comp_box, k_dil3) ^ cv2.erode(comp_box, k_dil3)
                ) > 0
                mean_grad = (
                    float(grad_mag[y0_b:y1_b, x0_b:x1_b][boundary].mean())
                    if np.any(boundary)
                    else 0.0
                )
                if mean_grad < 10.0:
                    continue

                rel_ys, rel_xs = np.nonzero(comp_tight)
                ys = rel_ys + top
                xs = rel_xs + left
                best_i = int(np.argmin(dists))
                py = int(ys[best_i])
                px = int(xs[best_i])
                ly = int(nearest_land_y[py, px])
                lx = int(nearest_land_x[py, px])
                owner_k = int(band_owner[ly, lx])
                if 0 <= owner_k < n:
                    thin_masks[owner_k][ys, xs] = True
                    thin_all[ys, xs] = True
                    thin_groups_by_band[owner_k].append((ys, xs, ly, lx))

        for k in range(n):
            print(
                f"[pack] thin parts band {k}: groups={len(thin_groups_by_band[k])} "
                f"frac={float(np.mean(thin_masks[k])):.6f}"
            )

    def _fill_plate_color(
        plate_rgb: np.ndarray,
        vis_mask: np.ndarray,
        thin_mask: np.ndarray,
        use_near_sky: bool = has_near_sky,
    ) -> np.ndarray:
        if use_near_sky:
            visible_in3 = cv2.erode(vis_mask.astype(np.uint8), k_color_erode3) > 0
            color_src = (
                np.where(near_sky, visible_in3, vis_mask) & (~sky_mask)
            ) | thin_mask
            if not np.any(color_src):
                color_src = (vis_mask & (~sky_mask)) | thin_mask
            if not np.any(color_src):
                color_src = vis_mask
        else:
            color_src = vis_mask | thin_mask
        return _outward_fill(plate_rgb, color_src)

    if use_pieces:
        pieces_preview = wide.astype(np.float32)
        preview_claimed = np.zeros((h, w), dtype=bool)
        pieces_rng = np.random.default_rng(42)

    layers_meta: list[dict] = []

    for k in range(n):
        is_farthest = k == n - 1
        thin_k = thin_masks[k]
        has_thin_k = bool(np.any(thin_k))

        # 1. Fit disparity
        if k == 0:
            plate = wide
            d_fitted = disp_norm
            inpaint_mask = None
        else:
            plate = _load_rgb(work / "plates" / f"band_{k}.png")
            d_raw = np.load(work / f"disp_band_{k}.npy").astype(np.float32)
            inpaint_mask = _load_gray(work / "inpaint" / f"band_{k}_mask.png") > 127

            ge_mask = np.zeros((h, w), dtype=bool)
            for j in range(k, n):
                ge_mask |= band_masks[j]
            unchanged = ge_mask & (~inpaint_mask)
            fit_sel = unchanged if int(unchanged.sum()) >= 100 else ge_mask

            p, q, med_res = _fit_disparity_affine(d_raw, disp_norm, fit_sel)
            print(
                f"[pack] band {k} disp fit: p={p:.6f} q={q:.6f} median_abs_res={med_res:.5f}"
            )
            d_fitted = (p * d_raw + q).astype(np.float32)

        plate_guide: np.ndarray | None = None
        if (
            far_solid
            and is_farthest
            and k > 0
            and inpaint_mask is not None
            and bool(np.any(inpaint_mask))
        ):
            plate_guide = plate
            plate, replaced_frac, src_frac = _haze_fill_far_plate(
                plate, inpaint_mask, band_masks[:k]
            )
            print(
                f"[pack] band {k} haze fill: replaced_frac={replaced_frac:.4f} "
                f"src_frac={src_frac:.4f}"
            )

        if k > 0 and has_thin_k:
            plate = plate.copy()
            plate[thin_k] = wide[thin_k]
            if plate_guide is not None:
                plate_guide = plate_guide.copy()
                plate_guide[thin_k] = wide[thin_k]

        # 2. Metric depth (clamp farthest band <= far under --far-solid)
        z_map = _disp_to_z(d_fitted)
        if far_solid and is_farthest:
            z_map = np.minimum(z_map, np.float32(far))
            inv_z_min_layer = 1.0 / far
        else:
            inv_z_min_layer = inv_z_min

        for ys, xs, ly, lx in thin_groups_by_band[k]:
            z_map[ys, xs] = z_map[ly, lx]

        # 3. Alpha mask (under --far-solid, keep full canvas only when no sky exists)
        far_solid_full = far_solid and is_farthest and (not has_sky)
        layer_near_sky = has_near_sky or (far_solid and is_farthest and has_sky)

        if far_solid_full:
            raw_alpha = np.ones((h, w), dtype=np.float32)
        elif far_solid and is_farthest:
            all_land = np.zeros((h, w), dtype=bool)
            for bm in band_masks:
                all_land |= bm
            raw_alpha = (all_land & (~sky_mask)).astype(np.float32)
        elif k == 0:
            raw_alpha = band_masks[0].astype(np.float32)
        else:
            if has_sky and not far_solid:
                plate_sky = (d_fitted < sky_threshold) & (sky_mask | inpaint_mask)
            else:
                plate_sky = np.zeros((h, w), dtype=bool)

            if not is_farthest:
                t_low = thresholds[n - 2 - k]
                own_alpha = d_fitted >= t_low
            else:
                own_alpha = ~plate_sky

            nearer_union = np.zeros((h, w), dtype=np.uint8)
            for j in range(k):
                nearer_union |= band_masks[j].astype(np.uint8)
            nearer_dilated = cv2.dilate(nearer_union, k_near_dil) > 0

            raw_alpha = ((own_alpha | nearer_dilated) & (~plate_sky)).astype(np.float32)

        # Erode alpha by 2 px where it borders the sky (within 6 px of masks/sky.png)
        if layer_near_sky:
            raw_bool = raw_alpha > 0.5
            eroded_raw = cv2.erode(raw_bool.astype(np.uint8), k_alpha_erode2) > 0
            raw_alpha = np.where(near_sky, eroded_raw, raw_bool).astype(np.float32)

        # Add thin parts after sky-border erosion and before edge feather
        if has_thin_k:
            raw_alpha[thin_k] = 1.0

        if far_solid_full:
            alpha_f = raw_alpha
        elif edge_feather > 0.0:
            alpha_f = cv2.GaussianBlur(
                raw_alpha, (0, 0), sigmaX=edge_feather, sigmaY=edge_feather
            )
        else:
            alpha_f = raw_alpha
        alpha_u8 = np.clip(np.round(alpha_f * 255.0), 0, 255).astype(np.uint8)
        visible = alpha_u8 > 127

        # 4. Outward fill (edge-trust erosion + EDT fill of depth and colour)
        valid = _erode_valid_mask(visible, k_erode)
        if has_thin_k:
            valid |= thin_k
        z_filled = _outward_fill(z_map, valid)
        z_pre_flat = z_filled if (use_pieces and not is_farthest) else None
        plate_filled = _fill_plate_color(
            plate, visible, thin_k, use_near_sky=layer_near_sky
        )

        # 5. Flatten (guided filter on inverse depth + median of PX / 2)
        if flatten_px > 0.0:
            inv_z = (1.0 / z_filled).astype(np.float32)
            guide_src = plate_guide if plate_guide is not None else plate_filled
            guide = (
                cv2.cvtColor(guide_src, cv2.COLOR_RGB2GRAY).astype(np.float32)
                / 255.0
            )
            r_flat = max(1, int(round(flatten_px)))
            inv_z = _guided_filter(guide, inv_z, radius=r_flat, eps=0.0025)
            inv_z = np.clip(inv_z, inv_z_min_layer, inv_z_max).astype(np.float32)
            k_med_flat = int(round(flatten_px / 2.0))
            if k_med_flat >= 3:
                inv_z = _median_filter_f32(inv_z, k_med_flat)
            z_filled = (1.0 / inv_z).astype(np.float32)

        # 5b. Upright (propagate nearer inverse depth upward and across silhouettes)
        if flatten_px > 0.0 and not is_farthest:
            old_inv = (1.0 / z_filled).astype(np.float32)
            vis_count = int(visible.sum())
            if vis_count > 0:
                m = np.where(visible, old_inv, np.float32(0.0))
                up_h_rows = max(1, int(round(_UPRIGHT_DOWN_FRAC * h)))
                k_up = np.ones((up_h_rows + 1, 1), dtype=np.uint8)
                up = cv2.dilate(
                    m,
                    k_up,
                    anchor=(0, 0),
                    borderType=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )

                r_up = max(1, int(round(_UPRIGHT_HORIZ_FRAC * w)))
                up_vis = np.where(visible, up, np.float32(0.0))
                k_horiz = np.ones((1, 2 * r_up + 1), dtype=np.uint8)
                up_h = cv2.dilate(
                    up_vis,
                    k_horiz,
                    borderType=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )

                vis_f = visible.astype(np.float32)
                sigma_up = float(r_up)
                num_up = cv2.GaussianBlur(
                    up_h * vis_f, (0, 0), sigmaX=sigma_up, sigmaY=sigma_up
                )
                den_up = cv2.GaussianBlur(
                    vis_f, (0, 0), sigmaX=sigma_up, sigmaY=sigma_up
                )
                up_smooth = np.where(
                    den_up > 1e-6,
                    num_up / np.maximum(den_up, 1e-6),
                    old_inv,
                ).astype(np.float32)

                new_inv = np.where(visible, np.maximum(old_inv, up_smooth), old_inv)
                new_inv = np.clip(new_inv, inv_z_min_layer, inv_z_max).astype(
                    np.float32
                )

                z_upright = np.where(
                    visible, (1.0 / new_inv).astype(np.float32), z_filled
                )
                z_filled = _outward_fill(z_upright, visible)

                increased = visible & (new_inv > old_inv * np.float32(1.01))
                inc_count = int(increased.sum())
                changed_frac = float(inc_count) / vis_count
                median_ratio = (
                    float(np.median(new_inv[increased] / old_inv[increased]))
                    if inc_count > 0
                    else 1.0
                )
            else:
                changed_frac = 0.0
                median_ratio = 1.0

            print(
                f"[pack] band {k} upright: changed_frac={changed_frac:.4f} "
                f"median_ratio={median_ratio:.4f}"
            )

        # 6. Tear (cut far side of depth jumps, drop < 60 px islands, refill)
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

            valid = _erode_valid_mask(visible, k_erode)
            if has_thin_k:
                valid |= thin_k
            inv_z = _outward_fill(inv_z, valid)
            z_filled = (1.0 / inv_z).astype(np.float32)
            plate_filled = _fill_plate_color(
                plate, visible, thin_k, use_near_sky=layer_near_sky
            )

        # Final sky clip for farthest layer so sky plate is never occluded
        if has_sky and is_farthest:
            land_all = np.zeros((h, w), dtype=bool)
            for bm in band_masks:
                land_all |= bm
            land_all |= thin_all

            far_raw = land_all.copy()
            eroded_far = cv2.erode(far_raw.astype(np.uint8), k_alpha_erode2) > 0
            far_raw = np.where(near_sky, eroded_far, far_raw)
            if has_thin_k:
                far_raw |= thin_k

            far_alpha_f = far_raw.astype(np.float32)
            if edge_feather > 0.0:
                far_alpha_f = cv2.GaussianBlur(
                    far_alpha_f, (0, 0), sigmaX=edge_feather, sigmaY=edge_feather
                )
            far_alpha_u8 = np.clip(np.round(far_alpha_f * 255.0), 0, 255).astype(
                np.uint8
            )
            far_alpha_u8[~land_all] = 0

            alpha_u8 = np.minimum(alpha_u8, far_alpha_u8)
            alpha_u8[~land_all] = 0
            visible = visible & land_all & (alpha_u8 > 127)

        # 7. Median, rim depth fill, grid downsample (or rigid pieces when --pieces is on)
        piece_count: int | None = None
        if use_pieces and not is_farthest:
            assert z_pre_flat is not None
            inv_z_grid, full_labels, piece_z, piece_count = _split_band_pieces(
                visible,
                z_pre_flat,
                inv_z_min_layer,
                inv_z_max,
                grid_w,
                grid_h,
            )
            clamped_count = 0
            if piece_count > 0:
                z_lo_p = float(np.min(piece_z[1:]))
                z_hi_p = float(np.max(piece_z[1:]))
            else:
                z_lo_p = 0.0
                z_hi_p = 0.0
            print(
                f"[pack] band {k}: {piece_count} pieces, "
                f"z from {z_lo_p:.2f} to {z_hi_p:.2f}"
            )

            draw_mask = visible & (~preview_claimed) & (full_labels > 0)
            if piece_count > 0 and np.any(draw_mask):
                hsv = np.empty((piece_count, 1, 3), dtype=np.uint8)
                hsv[:, 0, 0] = pieces_rng.integers(0, 180, size=piece_count, dtype=np.uint8)
                hsv[:, 0, 1] = pieces_rng.integers(165, 256, size=piece_count, dtype=np.uint8)
                hsv[:, 0, 2] = pieces_rng.integers(180, 256, size=piece_count, dtype=np.uint8)
                rgb_pal = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[:, 0, :].astype(np.float32)
                piece_colors = np.zeros((piece_count + 1, 3), dtype=np.float32)
                piece_colors[1:] = rgb_pal
                pieces_preview[draw_mask] = (
                    0.55 * pieces_preview[draw_mask]
                    + 0.45 * piece_colors[full_labels[draw_mask]]
                )
                preview_claimed |= draw_mask
        else:
            if use_pieces:
                piece_count = 1
            z_med = cv2.medianBlur(z_filled.astype(np.float32), 5)
            inv_z_full = (1.0 / z_med).astype(np.float32)

            final_mask = alpha_u8 > 127
            core = cv2.erode(final_mask.astype(np.uint8), k_rim) > 0
            if np.all(core):
                rim_valid = core
            elif np.any(core):
                dist_from_core = distance_transform_edt(~core)
                far_from_core = dist_from_core > (2 * r_rim + 1)
                rim_valid = core | (final_mask & far_from_core)
            else:
                rim_valid = final_mask.copy()

            if np.any(rim_valid):
                rim_filled_px = int((final_mask & (~rim_valid)).sum())
                inv_z_full = _outward_fill(inv_z_full, rim_valid)
            else:
                rim_filled_px = 0
            print(f"[pack] layer {k}: rim depth filled px={rim_filled_px} r={r_rim}")

            if k > 0:
                nearer = np.zeros((h, w), dtype=bool)
                for j in range(k):
                    nearer |= band_masks[j]
                ring = (
                    inpaint_mask & (~nearer) & (~sky_mask)
                    if inpaint_mask is not None
                    else np.zeros((h, w), dtype=bool)
                )
                inv_before = inv_z_full.copy()
                if np.any(nearer):
                    limit_nearer = np.clip(
                        inv_ref * np.float32(0.94), inv_z_min, inv_max
                    ).astype(np.float32)
                    inv_z_full = np.where(
                        nearer, np.minimum(inv_z_full, limit_nearer), inv_z_full
                    )
                if np.any(ring):
                    limit_ring = np.clip(inv_ref, inv_z_min, inv_max).astype(
                        np.float32
                    )
                    inv_z_full = np.where(
                        ring, np.minimum(inv_z_full, limit_ring), inv_z_full
                    )
                inv_z_full = np.clip(inv_z_full, inv_z_min, inv_max).astype(
                    np.float32
                )
                clamped_count = int(
                    np.sum((nearer | ring) & (inv_z_full < inv_before))
                )
            else:
                clamped_count = 0

            inv_z_grid = cv2.resize(
                inv_z_full, (grid_w, grid_h), interpolation=cv2.INTER_AREA
            )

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
        layer_entry: dict = {
            "k": k,
            "color": color_name,
            "alpha": alpha_name,
            "depth": depth_name,
            "z_median": z_median,
            "coverage": coverage,
        }
        if piece_count is not None:
            layer_entry["pieces"] = piece_count
        layers_meta.append(layer_entry)
        print(
            f"[pack] layer {k}: coverage={coverage:.4f} z_median={z_median:.2f}m "
            f"clamped={clamped_count}"
        )

    if use_pieces:
        pieces_preview_u8 = np.clip(np.round(pieces_preview), 0, 255).astype(np.uint8)
        _save_rgb(work / "pieces_preview.jpg", pieces_preview_u8, quality=88)

    # g. Sky plate & background colour (synthesized from cleaned sky and 12 px eroded mask)
    if has_sky:
        k_ring3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        thin_ring = (
            (cv2.dilate(thin_all.astype(np.uint8), k_ring3) > 0)
            if np.any(thin_all)
            else np.zeros((h, w), dtype=bool)
        )
        kept_sky = sky_eroded12 & (~thin_ring)
        if not np.any(kept_sky):
            kept_sky = sky_mask & (~thin_ring)
        if not np.any(kept_sky):
            kept_sky = sky_mask.copy()

        _, sky_indices = distance_transform_edt(~kept_sky, return_indices=True)
        sky_ext = wide[sky_indices[0], sky_indices[1]].astype(np.float32)

        haze_sigma = max(1.0, 0.025 * w)
        sky_blurred = cv2.GaussianBlur(
            sky_ext, (0, 0), sigmaX=haze_sigma, sigmaY=haze_sigma
        )

        dist_out_sky = cv2.distanceTransform(
            (~kept_sky).astype(np.uint8), cv2.DIST_L2, 5
        )
        haze_alpha = np.clip(dist_out_sky / 24.0, 0.0, 1.0)
        sky_f = (
            (1.0 - haze_alpha[:, :, None]) * sky_ext
            + haze_alpha[:, :, None] * sky_blurred
        )

        if "source_box" in canvas_meta:
            sx0, sy0, sx1, sy1 = [int(v) for v in canvas_meta["source_box"]]
            photo_rect = (
                max(0, min(w, sx0)),
                max(0, min(h, sy0)),
                max(0, min(w, sx1)),
                max(0, min(h, sy1)),
            )
        else:
            photo_rect = (photo_box[0], photo_box[1], photo_box[2], photo_box[3])

        sky_f, harmonised_px = _harmonise_sky_margins(
            sky_f, kept_sky, sky_mask, photo_rect
        )
        print(f"[pack] sky margins harmonised: px={harmonised_px}")

        sky_plate = np.clip(np.round(sky_f), 0, 255).astype(np.uint8)

        filled_mask = ~kept_sky
        if np.any(filled_mask):
            bg_rgb = [int(round(v)) for v in sky_f[filled_mask].mean(axis=0)]
        else:
            bg_rgb = [int(round(v)) for v in sky_f.mean(axis=(0, 1))]

        left_pad = (
            np.repeat(sky_plate[:, :1, :], w, axis=1)
            if photo_rect[0] > 0
            else np.fliplr(sky_plate)
        )
        right_pad = (
            np.repeat(sky_plate[:, -1:, :], w, axis=1)
            if photo_rect[2] < w
            else np.fliplr(sky_plate)
        )
        tiled = np.concatenate([left_pad, sky_plate, right_pad], axis=1)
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
    p_merge.add_argument("--feather", type=float, default=_MERGE_FEATHER_DEFAULT)
    p_merge.set_defaults(func=cmd_merge)

    p_depth = sub.add_parser("depth", help="Run Depth Anything V2 ONNX model.")
    p_depth.add_argument("image", help="Input RGB image.")
    p_depth.add_argument("out", help="Output .npy path.")
    p_depth.add_argument("--model", required=True, help="Path to ONNX model.")
    p_depth.add_argument("--long-side", type=int, default=1036)
    p_depth.set_defaults(func=cmd_depth)

    p_geom = sub.add_parser("geometry", help="Run MoGe-2 ONNX model for metric inverse depth.")
    p_geom.add_argument("image", help="Input RGB image.")
    p_geom.add_argument("out", help="Output .npy path.")
    p_geom.add_argument("--model", required=True, help="Path to MoGe-2 ONNX model.")
    p_geom.add_argument("--long-side", type=int, default=1036)
    p_geom.add_argument("--tokens", type=int, default=2500)
    p_geom.set_defaults(func=cmd_geometry)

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
        help="Keep all land pixels in the farthest band (full canvas only when no sky exists, depth <= far) and do not exclude sky in other bands.",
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
    p_pack.add_argument(
        "--pieces",
        action="store_true",
        help="Split non-farthest bands into rigid constant-depth upright pieces.",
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
