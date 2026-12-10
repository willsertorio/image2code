#!/usr/bin/env python3
"""video_layers builder: convert a short video clip into a 3D depth-layer pack."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _run_cmd(cmd: list[str]) -> None:
    """Run an external command and raise with stderr on failure."""
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {res.returncode}): {' '.join(cmd)}\n{res.stderr.strip()}"
        )


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


# ---------------------------------------------------------------------------
# Step 1: clip
# ---------------------------------------------------------------------------


def cmd_clip(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    video_path = Path(args.video)
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    if args.width <= 0 or args.width % 2 != 0:
        raise ValueError(f"--width must be a positive even integer, got {args.width}")
    if args.fps <= 0 or args.depth_fps <= 0 or args.dur <= 0:
        raise ValueError("--fps, --depth-fps, and --dur must be positive")

    work_dir = Path(args.work_dir)
    pack_dir = work_dir / "pack"
    frames_dir = work_dir / "frames"
    pack_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Clear any stale depth frames
    for old in frames_dir.glob("*.png"):
        old.unlink()

    mp4_path = pack_dir / "clip.mp4"
    webm_path = pack_dir / "clip.webm"
    vf = f"scale={args.width}:-2:flags=lanczos,fps={args.fps}"

    print(
        f"[clip] cutting [{args.start:.2f}s, {args.start + args.dur:.2f}s] "
        f"width={args.width} fps={args.fps} from {video_path}"
    )

    _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{args.start}",
            "-i",
            str(video_path),
            "-t",
            f"{args.dur}",
            "-an",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-crf",
            "21",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "15",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ]
    )

    _run_cmd(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{args.start}",
            "-i",
            str(video_path),
            "-t",
            f"{args.dur}",
            "-an",
            "-vf",
            vf,
            "-c:v",
            "libvpx-vp9",
            "-crf",
            "32",
            "-b:v",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "15",
            "-row-mt",
            "1",
            "-deadline",
            "good",
            "-cpu-used",
            "2",
            str(webm_path),
        ]
    )

    # Read clip.mp4 to get exact frame count, dimensions, and extract depth frames
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open encoded clip: {mp4_path}")

    frames_bgr: list[np.ndarray] = []
    width = 0
    height = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if width == 0:
            height, width = frame.shape[:2]
        frames_bgr.append(frame)
    cap.release()

    total_frames = len(frames_bgr)
    if total_frames == 0:
        raise RuntimeError(f"Encoded clip has 0 frames: {mp4_path}")

    fps = float(args.fps)
    depth_fps = float(args.depth_fps)
    duration = total_frames / fps

    # Frame k is the clip frame nearest to time k / depth_fps
    frame_indices: list[int] = []
    times: list[float] = []
    k = 0
    while True:
        t_target = k / depth_fps
        idx = int(round(t_target * fps))
        if idx >= total_frames:
            break
        if not frame_indices or idx != frame_indices[-1]:
            frame_indices.append(idx)
            times.append(idx / fps)
        k += 1

    if not frame_indices:
        raise RuntimeError("No depth frames selected")

    for i, idx in enumerate(frame_indices):
        out_png = frames_dir / f"{i:04d}.png"
        ok = cv2.imwrite(str(out_png), frames_bgr[idx])
        if not ok:
            raise RuntimeError(f"Failed to write depth frame: {out_png}")

    clip_info = {
        "width": int(width),
        "height": int(height),
        "fps": fps,
        "duration": float(duration),
        "total_video_frames": int(total_frames),
        "depth_fps": depth_fps,
        "n_frames": len(times),
        "frame_indices": frame_indices,
        "times": times,
    }
    (work_dir / "clip_info.json").write_text(
        json.dumps(clip_info, indent=2) + "\n", encoding="utf-8"
    )

    elapsed = time.perf_counter() - t0
    print(
        f"[clip] done: {width}x{height} {total_frames} frames ({duration:.2f}s @ {fps:g}fps), "
        f"{len(times)} depth frames @ {depth_fps:g}fps, "
        f"mp4={_format_size(mp4_path.stat().st_size)}, "
        f"webm={_format_size(webm_path.stat().st_size)}, time={elapsed:.2f}s"
    )


# ---------------------------------------------------------------------------
# Step 2: geometry
# ---------------------------------------------------------------------------


def _infer_moge_frame(
    rgb: np.ndarray,
    sess: Any,
    out_names: list[str],
    long_side: int,
    tokens: int,
) -> dict[str, Any]:
    """Run MoGe-2 ONNX on one RGB frame and recover per-frame focal and shift."""
    orig_h, orig_w = rgb.shape[:2]

    scale = float(long_side) / max(orig_w, orig_h)
    in_w = max(14, int(round((orig_w * scale) / 14.0)) * 14)
    in_h = max(14, int(round((orig_h * scale) / 14.0)) * 14)

    resized = (
        np.asarray(
            Image.fromarray(rgb, mode="RGB").resize(
                (in_w, in_h), Image.Resampling.LANCZOS
            ),
            dtype=np.float32,
        )
        / 255.0
    )
    x = np.ascontiguousarray(
        np.transpose(resized, (2, 0, 1))[None, ...], dtype=np.float32
    )
    num_tokens = np.array(int(tokens), dtype=np.int64)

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
        bounds=(
            np.array([s_min], dtype=np.float64),
            np.array([np.inf], dtype=np.float64),
        ),
        loss="soft_l1",
        f_scale=0.01,
    )
    shift = float(opt.x[0])
    f_norm, _, _ = _focal_for_shift(shift)
    if f_norm <= 0.0:
        raise RuntimeError(f"Non-positive recovered focal length: {f_norm}")

    f_px = float(f_norm * math.hypot(orig_w, orig_h) / 2.0)

    return {
        "f_px": f_px,
        "f_norm": f_norm,
        "shift": shift,
        "metric_scale": metric_scale,
        "points_z": points[:, :, 2].astype(np.float32),
        "mask_net": mask_net,
        "px": px,
        "py": py,
        "pz": pz,
        "pu": pu,
        "pv": pv,
        "s_min": s_min,
        "in_w": in_w,
        "in_h": in_h,
    }


def _solve_shift_fixed_focal(rec: dict[str, Any], f_norm_clip: float) -> float:
    px = rec["px"]
    py = rec["py"]
    pz = rec["pz"]
    pu = rec["pu"]
    pv = rec["pv"]
    s_min = rec["s_min"]
    s0 = max(s_min + 1e-4, float(rec["shift"]))

    def _residuals(params: np.ndarray) -> np.ndarray:
        inv_zs = 1.0 / (pz + float(params[0]))
        return np.concatenate(
            [f_norm_clip * px * inv_zs - pu, f_norm_clip * py * inv_zs - pv]
        )

    opt = least_squares(
        _residuals,
        x0=np.array([s0], dtype=np.float64),
        bounds=(
            np.array([s_min], dtype=np.float64),
            np.array([np.inf], dtype=np.float64),
        ),
        loss="soft_l1",
        f_scale=0.01,
    )
    return float(opt.x[0])


def cmd_geometry(args: argparse.Namespace) -> None:
    import onnxruntime as ort

    t0 = time.perf_counter()
    work_dir = Path(args.work_dir)
    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(f"MoGe-2 ONNX model not found: {model_path}")

    clip_info_path = work_dir / "clip_info.json"
    if not clip_info_path.is_file():
        raise FileNotFoundError(f"Missing {clip_info_path}; run 'clip' first")
    clip_info = json.loads(clip_info_path.read_text(encoding="utf-8"))

    orig_w = int(clip_info["width"])
    orig_h = int(clip_info["height"])
    depth_fps = float(clip_info["depth_fps"])
    n_frames = int(clip_info["n_frames"])

    frames_dir = work_dir / "frames"
    frame_paths = [frames_dir / f"{k:04d}.png" for k in range(n_frames)]
    for fp in frame_paths:
        if not fp.is_file():
            raise FileNotFoundError(f"Missing extracted depth frame: {fp}")

    geo_dir = work_dir / "geo"
    geo_dir.mkdir(parents=True, exist_ok=True)
    for old in geo_dir.glob("*.npy"):
        old.unlink()

    print(
        f"[geometry] loading {model_path} for {n_frames} frames "
        f"(long_side={args.long_side}, tokens={args.tokens})"
    )
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]

    raw_records: list[dict[str, Any]] = []
    for k, fp in enumerate(frame_paths):
        tf0 = time.perf_counter()
        rgb = _load_rgb(fp)
        rec = _infer_moge_frame(rgb, sess, out_names, args.long_side, args.tokens)
        raw_records.append(rec)
        print(
            f"[geometry] infer {k + 1}/{n_frames}: "
            f"net={rec['in_w']}x{rec['in_h']} f_px={rec['f_px']:.2f} "
            f"time={time.perf_counter() - tf0:.2f}s"
        )

    # 1. Lens consistency: single clip focal (median) + re-solve shift per frame
    f_px_raw = np.array([r["f_px"] for r in raw_records], dtype=np.float64)
    f_clip = float(np.median(f_px_raw))
    fov_x_deg = float(math.degrees(2.0 * math.atan(orig_w / (2.0 * f_clip))))
    f_norm_clip = float(f_clip / (math.hypot(orig_w, orig_h) / 2.0))

    z_stack = np.empty((n_frames, orig_h, orig_w), dtype=np.float32)
    sky_raw = np.empty((n_frames, orig_h, orig_w), dtype=bool)
    shifts_fixed: list[float] = []

    for k, rec in enumerate(raw_records):
        shift_fixed = _solve_shift_fixed_focal(rec, f_norm_clip)
        shifts_fixed.append(shift_fixed)

        z_m_net = ((rec["points_z"].astype(np.float64) + shift_fixed) * rec["metric_scale"])
        finite = np.isfinite(z_m_net)
        if np.any(finite):
            fill_val = float(np.max(z_m_net[finite]))
        else:
            fill_val = 100.0
        z_m_net = np.where(finite, z_m_net, fill_val).astype(np.float32)

        z_m = cv2.resize(
            z_m_net, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
        ).astype(np.float32)
        mask_full = (
            cv2.resize(
                rec["mask_net"], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
            )
            > 0.5
        )
        z_stack[k] = np.maximum(z_m, np.float32(0.05))
        sky_raw[k] = ~mask_full

    # 2. Sky temporal consistency: majority in a 5-frame window
    sky_clean = np.empty_like(sky_raw)
    for k in range(n_frames):
        s0 = max(0, k - 2)
        s1 = min(n_frames, k + 3)
        win_len = s1 - s0
        sky_count = np.sum(sky_raw[s0:s1], axis=0)
        sky_clean[k] = sky_count > (win_len / 2.0)

    # 3. Scale temporal consistency: smooth median log depth (Gaussian, sigma=0.5s)
    raw_log_z = np.full(n_frames, np.nan, dtype=np.float64)
    for k in range(n_frames):
        valid = ~sky_clean[k]
        if np.any(valid):
            raw_log_z[k] = float(np.median(np.log(z_stack[k][valid])))

    valid_log = np.isfinite(raw_log_z)
    if not np.any(valid_log):
        raise RuntimeError("All frames are 100% sky; cannot estimate depth scale")
    if not np.all(valid_log):
        idx_all = np.arange(n_frames, dtype=np.float64)
        raw_log_z = np.interp(idx_all, idx_all[valid_log], raw_log_z[valid_log])

    sigma_frames = 0.5 * depth_fps
    if n_frames > 1 and sigma_frames > 0.0:
        smoothed_log_z = ndimage.gaussian_filter1d(
            raw_log_z, sigma=sigma_frames, mode="nearest"
        )
    else:
        smoothed_log_z = raw_log_z.copy()

    scale_corrs = np.exp(smoothed_log_z - raw_log_z)

    per_frame_meta: list[dict[str, Any]] = []
    median_depths: list[float] = []

    for k in range(n_frames):
        sc = float(scale_corrs[k])
        z_corr = np.maximum(z_stack[k] * np.float32(sc), np.float32(0.05))
        valid = ~sky_clean[k]
        sky_frac = float(np.mean(sky_clean[k]))

        inv_depth = np.zeros((orig_h, orig_w), dtype=np.float32)
        inv_depth[valid] = (1.0 / z_corr[valid]).astype(np.float32)
        np.save(geo_dir / f"{k:04d}.npy", inv_depth)

        med_z = float(np.median(z_corr[valid])) if np.any(valid) else 0.0
        median_depths.append(med_z)

        per_frame_meta.append(
            {
                "frame": k,
                "f_px_raw": float(f_px_raw[k]),
                "shift_raw": float(raw_records[k]["shift"]),
                "shift_fixed": float(shifts_fixed[k]),
                "metric_scale": float(raw_records[k]["metric_scale"]),
                "scale_corr": sc,
                "sky_frac": sky_frac,
                "median_depth_m": med_z,
            }
        )
        print(
            f"[geometry] frame {k:04d}: f_px={f_px_raw[k]:.2f} "
            f"scale_corr={sc:.4f} sky_frac={sky_frac:.4f}"
        )

    geo_meta = {
        "f_px": f_clip,
        "fov_x_deg": fov_x_deg,
        "per_frame": per_frame_meta,
    }
    (geo_dir / "geo_meta.json").write_text(
        json.dumps(geo_meta, indent=2) + "\n", encoding="utf-8"
    )

    elapsed = time.perf_counter() - t0
    print(
        f"[geometry] clip summary: f_px={f_clip:.2f} fov_x_deg={fov_x_deg:.2f} "
        f"median_depth_first={median_depths[0]:.2f}m "
        f"median_depth_last={median_depths[-1]:.2f}m time={elapsed:.2f}s"
    )


# ---------------------------------------------------------------------------
# Step 3: pack
# ---------------------------------------------------------------------------


def _temporal_edge_preserving_smooth(inv_grid: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Light temporal Gaussian (sigma frames), gated at 10% relative change."""
    n_frames = inv_grid.shape[0]
    if n_frames <= 1 or sigma <= 0.0:
        return inv_grid.copy()

    radius = max(1, int(math.ceil(3.0 * sigma)))
    out = np.empty_like(inv_grid)

    for t in range(n_frames):
        cur = inv_grid[t]
        num = np.zeros_like(cur, dtype=np.float64)
        den = np.zeros_like(cur, dtype=np.float64)
        for dt in range(-radius, radius + 1):
            t2 = t + dt
            if t2 < 0 or t2 >= n_frames:
                continue
            w = math.exp(-0.5 * (dt / sigma) ** 2)
            nb = inv_grid[t2]
            ok = np.abs(nb - cur) <= 0.10 * np.maximum(cur, nb)
            w_arr = np.where(ok, w, 0.0)
            num += w_arr * nb
            den += w_arr
        out[t] = (num / np.maximum(den, 1e-12)).astype(np.float32)

    return out


def _depth_edges(
    inv: np.ndarray, thresh: float = 0.06
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (edge, edge_near, diff_h, diff_v) for a 2D inverse-depth grid."""
    gh, gw = inv.shape
    a_h = inv[:, :-1]
    b_h = inv[:, 1:]
    diff_h = np.abs(a_h - b_h) > thresh * np.maximum(a_h, b_h)

    a_v = inv[:-1, :]
    b_v = inv[1:, :]
    diff_v = np.abs(a_v - b_v) > thresh * np.maximum(a_v, b_v)

    edge = np.zeros((gh, gw), dtype=bool)
    edge[:, :-1] |= diff_h
    edge[:, 1:] |= diff_h
    edge[:-1, :] |= diff_v
    edge[1:, :] |= diff_v

    edge_near = np.zeros((gh, gw), dtype=bool)
    edge_near[:, :-1] |= diff_h & (a_h > b_h)
    edge_near[:, 1:] |= diff_h & (b_h > a_h)
    edge_near[:-1, :] |= diff_v & (a_v > b_v)
    edge_near[1:, :] |= diff_v & (b_v > a_v)

    return edge, edge_near, diff_h, diff_v


def _remove_small_islands(
    inv: np.ndarray, min_size: int = 6, thresh: float = 0.06
) -> np.ndarray:
    """Replace edge-bounded connected islands smaller than min_size with their surrounding majority side."""
    gh, gw = inv.shape
    _, _, diff_h, diff_v = _depth_edges(inv, thresh=thresh)

    n_nodes = gh * gw
    idx = np.arange(n_nodes, dtype=np.int32).reshape(gh, gw)

    ok_h = ~diff_h
    u_h = idx[:, :-1][ok_h]
    v_h = idx[:, 1:][ok_h]

    ok_v = ~diff_v
    u_v = idx[:-1, :][ok_v]
    v_v = idx[1:, :][ok_v]

    u = np.concatenate([u_h, u_v])
    v = np.concatenate([v_h, v_v])
    graph = coo_matrix((np.ones(u.size, dtype=np.int8), (u, v)), shape=(n_nodes, n_nodes))
    n_comp, labels_flat = connected_components(graph, directed=False, return_labels=True)
    labels = labels_flat.reshape(gh, gw)
    counts = np.bincount(labels_flat, minlength=n_comp)

    small_mask = counts[labels] < min_size
    if not np.any(small_mask) or np.all(small_mask):
        return inv

    out = inv.copy()
    sy, sx = np.nonzero(small_mask)
    sl = labels[sy, sx]
    order = np.argsort(sl)
    sy, sx, sl = sy[order], sx[order], sl[order]
    split_pts = np.flatnonzero(np.diff(sl)) + 1
    starts = np.concatenate(([0], split_pts))
    ends = np.concatenate((split_pts, [sl.size]))

    unresolved = np.zeros((gh, gw), dtype=bool)
    for s, e in zip(starts, ends):
        cy = sy[s:e]
        cx = sx[s:e]
        nb_labels: list[np.ndarray] = []
        nb_vals: list[np.ndarray] = []
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny = cy + dy
            nx = cx + dx
            in_b = (ny >= 0) & (ny < gh) & (nx >= 0) & (nx < gw)
            ny, nx = ny[in_b], nx[in_b]
            ok = ~small_mask[ny, nx]
            if np.any(ok):
                nb_labels.append(labels[ny[ok], nx[ok]])
                nb_vals.append(inv[ny[ok], nx[ok]])
        if nb_labels:
            all_lbl = np.concatenate(nb_labels)
            all_val = np.concatenate(nb_vals)
            uniq, u_counts = np.unique(all_lbl, return_counts=True)
            maj_lbl = uniq[int(np.argmax(u_counts))]
            maj_vals = all_val[all_lbl == maj_lbl]
            out[cy, cx] = np.float32(np.median(maj_vals))
        else:
            unresolved[cy, cx] = True

    if np.any(unresolved):
        sj, si = ndimage.distance_transform_edt(
            small_mask, return_distances=False, return_indices=True
        )
        out[unresolved] = inv[sj[unresolved], si[unresolved]]

    return out


def _smooth_edge_classification(inv: np.ndarray, thresh: float = 0.06) -> np.ndarray:
    """Apply radius-1 morphological open+close to near/far classification along depth edges."""
    gh, gw = inv.shape
    edge, _, _, _ = _depth_edges(inv, thresh=thresh)
    if not np.any(edge):
        return inv

    sq3 = np.ones((3, 3), dtype=bool)
    edge_band = ndimage.binary_dilation(edge, structure=sq3, iterations=2)

    local_max = ndimage.maximum_filter(inv, size=5, mode="nearest")
    local_min = ndimage.minimum_filter(inv, size=5, mode="nearest")
    local_mid = 0.5 * (local_max + local_min)

    is_near = inv > local_mid
    cleaned = ndimage.binary_opening(is_near, structure=sq3)
    cleaned = ndimage.binary_closing(cleaned, structure=sq3)

    flip_to_far = edge_band & is_near & (~cleaned)
    flip_to_near = edge_band & (~is_near) & cleaned

    if not (np.any(flip_to_far) or np.any(flip_to_near)):
        return inv

    out = inv.copy()
    r = 2
    dy5, dx5 = np.mgrid[-r : r + 1, -r : r + 1]
    dy5 = dy5.ravel()
    dx5 = dx5.ravel()

    confirmed_far = (~is_near) & (~cleaned)
    confirmed_near = is_near & cleaned

    for flip_mask, src_primary, src_fallback in (
        (flip_to_far, confirmed_far, ~is_near),
        (flip_to_near, confirmed_near, is_near),
    ):
        ys, xs = np.nonzero(flip_mask)
        if ys.size == 0:
            continue
        ny = np.clip(ys[:, None] + dy5[None, :], 0, gh - 1)
        nx = np.clip(xs[:, None] + dx5[None, :], 0, gw - 1)
        nb_inv = inv[ny, nx]
        nb_ok = src_primary[ny, nx]
        has_ok = np.any(nb_ok, axis=1)
        if np.any(~has_ok):
            nb_ok[~has_ok] = src_fallback[ny[~has_ok], nx[~has_ok]]
            has_ok = np.any(nb_ok, axis=1)
        if np.any(has_ok):
            vals = np.where(nb_ok[has_ok], nb_inv[has_ok], np.nan)
            out[ys[has_ok], xs[has_ok]] = np.nanmedian(vals, axis=1).astype(np.float32)

    return out


def _clean_depth_frame(
    inv: np.ndarray, grid_w: int, thresh: float = 0.06
) -> np.ndarray:
    """Despeckle, consolidate ragged fine structures, and make depth edges coherent."""
    # 1) Edge-preserving despeckle: odd-sized median in inv is order-identical to
    # median in log-depth and keeps exact near/far values without creating ramps.
    if grid_w >= 320:
        cur = ndimage.median_filter(inv, size=5, mode="nearest").astype(np.float32)
    else:
        cur = ndimage.median_filter(inv, size=3, mode="nearest").astype(np.float32)
        cur = ndimage.median_filter(cur, size=3, mode="nearest").astype(np.float32)

    # 3) Consolidate ragged fine structures (foliage): where >40% (>10 of 25) cells
    # in a 5x5 neighbourhood are edge cells, replace with the local 5x5 median so
    # the region is one continuous surface leaving only its outer silhouette as an edge.
    edge, _, _, _ = _depth_edges(cur, thresh=thresh)
    edge_count_5x5 = ndimage.convolve(
        edge.astype(np.int32), np.ones((5, 5), dtype=np.int32), mode="nearest"
    )
    ragged = edge_count_5x5 > 10
    if np.any(ragged):
        med5 = ndimage.median_filter(cur, size=5, mode="nearest").astype(np.float32)
        cur = np.where(ragged, med5, cur)

    # 2) Coherent edges: remove small islands (< 6 cells), smooth near/far
    # classification along each edge with radius-1 open+close, and remove tiny remnants.
    cur = _remove_small_islands(cur, min_size=6, thresh=thresh)
    cur = _smooth_edge_classification(cur, thresh=thresh)
    cur = _remove_small_islands(cur, min_size=6, thresh=thresh)
    return cur


def _compute_far_and_fill(
    inv: np.ndarray, radius: int
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute robust far inverse depth and safe (dx, dy) fill offsets for one grid frame."""
    gh, gw = inv.shape
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disc = (xx * xx + yy * yy) <= radius * radius

    edge, edge_near, _, _ = _depth_edges(inv, thresh=0.06)

    near_edge = ndimage.binary_dilation(edge, structure=disc)
    eroded = ndimage.grey_erosion(inv, footprint=disc)

    replaced = near_edge & (inv > 0.0) & (eroded <= inv * 0.94)
    clearly_far = ~replaced

    far = inv.copy().astype(np.float32)

    if np.any(edge_near) and np.any(replaced):
        # Robust far depth for each edge cell: median of clearly-far cells within radius 3
        r_far = 3
        y3, x3 = np.ogrid[-r_far : r_far + 1, -r_far : r_far + 1]
        disc3 = (x3 * x3 + y3 * y3) <= r_far * r_far
        dy3, dx3 = np.nonzero(disc3)
        dy3 = dy3 - r_far
        dx3 = dx3 - r_far

        ys, xs = np.nonzero(edge_near)
        ny = np.clip(ys[:, None] + dy3[None, :], 0, gh - 1)
        nx = np.clip(xs[:, None] + dx3[None, :], 0, gw - 1)
        nb_inv = inv[ny, nx]
        cur_thresh = inv[ys, xs][:, None] * 0.94

        far_edge = eroded.astype(np.float32, copy=True)
        nb_ok = clearly_far[ny, nx] & (nb_inv <= cur_thresh)
        has_ok = np.any(nb_ok, axis=1)
        if np.any(~has_ok):
            fb_ok = (~edge_near[ny[~has_ok], nx[~has_ok]]) & (
                nb_inv[~has_ok] <= cur_thresh[~has_ok]
            )
            nb_ok[~has_ok] = fb_ok
            has_ok = np.any(nb_ok, axis=1)
        if np.any(has_ok):
            vals = np.where(nb_ok[has_ok], nb_inv[has_ok], np.nan)
            far_edge[ys[has_ok], xs[has_ok]] = np.nanmedian(vals, axis=1).astype(
                np.float32
            )

        # Smooth far-side values along the edge contour (masked Gaussian, sigma=1.5)
        en_f = edge_near.astype(np.float32)
        num_e = ndimage.gaussian_filter(
            np.where(edge_near, far_edge, np.float32(0.0)), sigma=1.5, mode="nearest"
        )
        den_e = ndimage.gaussian_filter(en_f, sigma=1.5, mode="nearest")
        far_edge_smooth = np.where(
            edge_near & (den_e > 1e-6),
            num_e / np.maximum(den_e, np.float32(1e-6)),
            far_edge,
        ).astype(np.float32)

        # Propagate smoothed edge far depth into the backing band behind the near side
        ej, ei = ndimage.distance_transform_edt(
            ~edge_near, return_distances=False, return_indices=True
        )
        far_prop = far_edge_smooth[ej, ei]

        rep_f = replaced.astype(np.float32)
        num_r = ndimage.gaussian_filter(
            np.where(replaced, far_prop, np.float32(0.0)), sigma=1.0, mode="nearest"
        )
        den_r = ndimage.gaussian_filter(rep_f, sigma=1.0, mode="nearest")
        far_rep = np.where(
            replaced & (den_r > 1e-6),
            num_r / np.maximum(den_r, np.float32(1e-6)),
            far_prop,
        ).astype(np.float32)

        far = np.where(replaced, np.minimum(far_rep, inv), inv).astype(np.float32)
        replaced = replaced & (far <= inv * 0.94)
        far = np.where(replaced, far, inv).astype(np.float32)

    # Fill offsets: only from clearly-far cells at least 1 cell away from the edge
    fill = np.zeros((gh, gw, 2), dtype=np.int8)
    sq3 = np.ones((3, 3), dtype=bool)
    edge_near_buf = ndimage.binary_dilation(edge_near, structure=sq3)
    not_rep = ~replaced
    safe_far = not_rep & (~edge_near_buf)
    if not np.any(safe_far):
        safe_far = not_rep

    if np.any(replaced) and np.any(safe_far):
        jj, ii = np.indices((gh, gw), dtype=np.int32)
        src_j, src_i = ndimage.distance_transform_edt(
            ~safe_far, return_distances=False, return_indices=True
        )
        near_inv = inv[src_j, src_i]
        matched = np.zeros((gh, gw), dtype=bool)
        matched[replaced] = (
            np.abs(near_inv[replaced] - far[replaced])
            <= 0.10 * np.maximum(far[replaced], near_inv[replaced])
        )

        # Sky far band
        rem_sky = replaced & (~matched) & (far <= 0.0)
        if np.any(rem_sky):
            cand = safe_far & (inv <= 0.0)
            if not np.any(cand):
                cand = not_rep & (inv <= 0.0)
            if np.any(cand):
                sj, si = ndimage.distance_transform_edt(
                    ~cand, return_distances=False, return_indices=True
                )
                src_j[rem_sky] = sj[rem_sky]
                src_i[rem_sky] = si[rem_sky]
                matched[rem_sky] = True

        # Positive far values grouped into log-spaced bands
        rem_pos = replaced & (~matched) & (far > 0.0)
        if np.any(rem_pos):
            f_min = float(np.min(far[rem_pos]))
            f_max = float(np.max(far[rem_pos]))
            step = 1.06
            n_bands = max(
                1,
                min(
                    32,
                    int(math.ceil(math.log(max(f_max / f_min, 1.0)) / math.log(step))),
                ),
            )
            edges = np.geomspace(f_min, f_max * 1.001, n_bands + 1)
            for b in range(n_bands):
                lo, hi = float(edges[b]), float(edges[b + 1])
                in_band = rem_pos & (far >= lo) & (far < hi)
                if not np.any(in_band):
                    continue
                cand = safe_far & (inv >= lo * 0.90) & (inv <= hi * 1.10)
                if not np.any(cand):
                    cand = (~edge_near_buf) & (inv >= lo * 0.90) & (inv <= hi * 1.10)
                if not np.any(cand):
                    cand = safe_far & (inv <= hi * 1.10)
                if not np.any(cand):
                    cand = not_rep & (inv <= hi * 1.10)
                if np.any(cand):
                    sj, si = ndimage.distance_transform_edt(
                        ~cand, return_distances=False, return_indices=True
                    )
                    src_j[in_band] = sj[in_band]
                    src_i[in_band] = si[in_band]
                    matched[in_band] = True

        dx = np.clip(src_i - ii, -127, 127).astype(np.int8)
        dy = np.clip(src_j - jj, -127, 127).astype(np.int8)
        fill[replaced, 0] = dx[replaced]
        fill[replaced, 1] = dy[replaced]

    return far, fill, float(np.mean(edge)), float(np.mean(replaced))


def _write_depth_preview(
    mp4_path: Path,
    preview_path: Path,
    inv_grid: np.ndarray,
    inv_max: float,
    times: list[float],
    fps: float,
    width: int,
    height: int,
) -> None:
    """Write half-size side-by-side clip + turbo inverse-depth preview MP4."""
    hw = max(2, (width // 2) - ((width // 2) % 2))
    hh = max(2, (height // 2) - ((height // 2) % 2))
    out_w = hw * 2
    out_h = hh

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open clip for preview: {mp4_path}")

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{fps}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "23",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(preview_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    times_arr = np.asarray(times, dtype=np.float64)
    n_depth = inv_grid.shape[0]
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_cur = frame_idx / fps
            if n_depth == 1 or t_cur <= times_arr[0]:
                inv_cur = inv_grid[0]
            elif t_cur >= times_arr[-1]:
                inv_cur = inv_grid[-1]
            else:
                hi = int(np.searchsorted(times_arr, t_cur, side="right"))
                lo = hi - 1
                alpha = float(
                    (t_cur - times_arr[lo]) / max(times_arr[hi] - times_arr[lo], 1e-9)
                )
                inv_cur = (1.0 - alpha) * inv_grid[lo] + alpha * inv_grid[hi]

            left = cv2.resize(frame, (hw, hh), interpolation=cv2.INTER_AREA)
            inv_res = cv2.resize(inv_cur, (hw, hh), interpolation=cv2.INTER_LINEAR)
            norm = np.clip(inv_res / max(inv_max, 1e-9), 0.0, 1.0)
            u8 = np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)
            right = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
            right[inv_res <= 0.0] = 0

            combo = np.hstack([left, right])
            proc.stdin.write(combo.tobytes())
            frame_idx += 1
    finally:
        cap.release()
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"Failed writing depth_preview.mp4 (exit {ret}): {stderr.strip()}")


def cmd_pack(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    work_dir = Path(args.work_dir)
    pack_dir = work_dir / "pack"
    geo_dir = work_dir / "geo"
    frames_dir = work_dir / "frames"

    clip_info_path = work_dir / "clip_info.json"
    geo_meta_path = geo_dir / "geo_meta.json"
    if not clip_info_path.is_file():
        raise FileNotFoundError(f"Missing {clip_info_path}; run 'clip' first")
    if not geo_meta_path.is_file():
        raise FileNotFoundError(f"Missing {geo_meta_path}; run 'geometry' first")

    clip_info = json.loads(clip_info_path.read_text(encoding="utf-8"))
    geo_meta = json.loads(geo_meta_path.read_text(encoding="utf-8"))

    width = int(clip_info["width"])
    height = int(clip_info["height"])
    fps = float(clip_info["fps"])
    duration = float(clip_info["duration"])
    depth_fps = float(clip_info["depth_fps"])
    n_frames = int(clip_info["n_frames"])
    times = [float(t) for t in clip_info["times"]]

    grid_w = int(args.grid)
    if grid_w < 4:
        raise ValueError(f"--grid must be >= 4, got {grid_w}")
    grid_h = max(4, int(round(grid_w * height / float(width))))

    u_idx = np.round(np.linspace(0, width - 1, grid_w)).astype(np.int32)
    v_idx = np.round(np.linspace(0, height - 1, grid_h)).astype(np.int32)

    inv_grid = np.empty((n_frames, grid_h, grid_w), dtype=np.float32)

    # Sample background colour while loading full-res geometry and frames
    sky_samples: list[np.ndarray] = []
    sub_rgb_samples: list[np.ndarray] = []
    sub_inv_samples: list[np.ndarray] = []

    print(f"[pack] sampling {n_frames} depth grids at {grid_w}x{grid_h}")
    for k in range(n_frames):
        npy_path = geo_dir / f"{k:04d}.npy"
        png_path = frames_dir / f"{k:04d}.png"
        if not npy_path.is_file():
            raise FileNotFoundError(f"Missing geometry file: {npy_path}")
        if not png_path.is_file():
            raise FileNotFoundError(f"Missing depth frame image: {png_path}")

        inv_full = np.load(npy_path).astype(np.float32, copy=False)
        inv_med = cv2.medianBlur(inv_full, 5)
        inv_grid[k] = inv_med[v_idx[:, None], u_idx[None, :]]

        rgb = _load_rgb(png_path)
        rgb_sub = rgb[::8, ::8]
        inv_sub = inv_full[::8, ::8]
        sky_mask = inv_sub <= 0.0
        if np.any(sky_mask):
            sky_samples.append(rgb_sub[sky_mask])
        sub_rgb_samples.append(rgb_sub.reshape(-1, 3))
        sub_inv_samples.append(inv_sub.ravel())

    # Background colour: median of sky pixels, or farthest 5% if no sky
    if sky_samples:
        all_sky = np.concatenate(sky_samples, axis=0)
        bg_med = np.median(all_sky, axis=0)
    else:
        all_rgb = np.concatenate(sub_rgb_samples, axis=0)
        all_inv = np.concatenate(sub_inv_samples, axis=0)
        p5 = float(np.percentile(all_inv, 5.0))
        far_mask = all_inv <= p5
        bg_med = np.median(all_rgb[far_mask], axis=0)
    background = [int(round(float(c))) for c in bg_med]

    # inv_max = 99.5th percentile over all frames * 1.05; clip
    inv_max = float(np.percentile(inv_grid, 99.5)) * 1.05
    if inv_max <= 0.0:
        inv_max = float(np.max(inv_grid))
    if inv_max <= 0.0:
        inv_max = 1.0
    inv_grid = np.clip(inv_grid, 0.0, inv_max)

    # Edge-preserving temporal Gaussian smoothing (sigma=1 depth frame, 10% gate)
    inv_smooth = _temporal_edge_preserving_smooth(inv_grid, sigma=1.0)
    inv_smooth = np.clip(inv_smooth, 0.0, inv_max)

    # Despeckle, consolidate ragged foliage, and enforce coherent edges on the
    # temporally consistent depth grids so edges stay smooth and stable in time
    print(f"[pack] cleaning depth edges and despeckling {n_frames} frames")
    inv_clean = np.empty_like(inv_smooth)
    for k in range(n_frames):
        inv_clean[k] = np.clip(_clean_depth_frame(inv_smooth[k], grid_w), 0.0, inv_max)

    # far.bin and fill.bin
    radius = max(3, grid_w // 28)
    far_grid = np.empty_like(inv_clean)
    fill_grid = np.empty((n_frames, grid_h, grid_w, 2), dtype=np.int8)
    edge_fracs: list[float] = []
    replaced_fracs: list[float] = []

    print(f"[pack] computing far and fill layers (R={radius})")
    for k in range(n_frames):
        far_k, fill_k, e_frac, r_frac = _compute_far_and_fill(inv_clean[k], radius)
        far_grid[k] = np.clip(far_k, 0.0, inv_max)
        fill_grid[k] = fill_k
        edge_fracs.append(e_frac)
        replaced_fracs.append(r_frac)

    # pivot_z per depth frame: median depth of non-sky vertices in central third, smoothed (sigma=0.5s)
    j0 = grid_h // 3
    j1 = grid_h - grid_h // 3
    i0 = grid_w // 3
    i1 = grid_w - grid_w // 3
    pivot_raw = np.empty(n_frames, dtype=np.float64)
    for k in range(n_frames):
        center = inv_clean[k, j0:j1, i0:i1]
        pos = center[center > 0.0]
        if pos.size == 0:
            pos = inv_clean[k][inv_clean[k] > 0.0]
        pivot_raw[k] = float(np.median(1.0 / pos)) if pos.size > 0 else 10.0

    sigma_frames = 0.5 * depth_fps
    if n_frames > 1 and sigma_frames > 0.0:
        pivot_smooth = ndimage.gaussian_filter1d(
            pivot_raw, sigma=sigma_frames, mode="nearest"
        )
    else:
        pivot_smooth = pivot_raw
    pivot_z = [float(z) for z in pivot_smooth]

    # Write binary files and meta.json
    pack_dir.mkdir(parents=True, exist_ok=True)
    depth_bin_path = pack_dir / "depth.bin"
    far_bin_path = pack_dir / "far.bin"
    fill_bin_path = pack_dir / "fill.bin"
    meta_path = pack_dir / "meta.json"

    depth_u16 = np.clip(np.round(inv_clean / inv_max * 65535.0), 0, 65535).astype("<u2")
    far_u16 = np.clip(np.round(far_grid / inv_max * 65535.0), 0, 65535).astype("<u2")
    fill_i8 = np.ascontiguousarray(fill_grid, dtype=np.int8)

    depth_u16.tofile(depth_bin_path)
    far_u16.tofile(far_bin_path)
    fill_i8.tofile(fill_bin_path)

    meta = {
        "width": width,
        "height": height,
        "fps": fps,
        "duration": duration,
        "n_frames": n_frames,
        "depth_fps": depth_fps,
        "times": times,
        "grid_w": grid_w,
        "grid_h": grid_h,
        "inv_max": inv_max,
        "f_px": float(geo_meta["f_px"]),
        "fov_x_deg": float(geo_meta["fov_x_deg"]),
        "pivot_z": pivot_z,
        "background": background,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Side-by-side depth preview video
    mp4_path = pack_dir / "clip.mp4"
    preview_path = work_dir / "depth_preview.mp4"
    if mp4_path.is_file():
        print(f"[pack] writing {preview_path}")
        _write_depth_preview(
            mp4_path, preview_path, inv_clean, inv_max, times, fps, width, height
        )

    pos_all = inv_clean[inv_clean > 0.0]
    if pos_all.size > 0:
        z_min = float(1.0 / np.max(pos_all))
        z_max = float(1.0 / np.min(pos_all))
    else:
        z_min = 0.0
        z_max = 0.0

    ef = np.asarray(edge_fracs, dtype=np.float64)
    rf = np.asarray(replaced_fracs, dtype=np.float64)

    file_sizes = []
    for name in ("clip.mp4", "clip.webm", "depth.bin", "far.bin", "fill.bin", "meta.json"):
        p = pack_dir / name
        if p.is_file():
            file_sizes.append(f"{name}={_format_size(p.stat().st_size)}")

    elapsed = time.perf_counter() - t0
    print(
        f"[pack] summary: n_frames={n_frames} grid={grid_w}x{grid_h} "
        f"inv_max={inv_max:.4f} z_range=[{z_min:.2f}m, {z_max:.2f}m] "
        f"edge_frac(min/med/max)={ef.min():.4f}/{np.median(ef):.4f}/{ef.max():.4f} "
        f"replaced_frac(min/med/max)={rf.min():.4f}/{np.median(rf):.4f}/{rf.max():.4f} "
        f"background={background} time={elapsed:.2f}s"
    )
    print(f"[pack] files: {', '.join(file_sizes)}")


# ---------------------------------------------------------------------------
# Step all & CLI
# ---------------------------------------------------------------------------


def cmd_all(args: argparse.Namespace) -> None:
    cmd_clip(args)
    cmd_geometry(args)
    cmd_pack(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a video_layers 3D depth-layer pack from a short video clip."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # clip
    p_clip = sub.add_parser("clip", help="Cut and encode clip.mp4/clip.webm and extract depth frames")
    p_clip.add_argument("video", help="Input video file")
    p_clip.add_argument("work_dir", help="Working output directory")
    p_clip.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    p_clip.add_argument("--dur", type=float, default=10.0, help="Duration in seconds")
    p_clip.add_argument("--width", type=int, default=1280, help="Output width (even)")
    p_clip.add_argument("--fps", type=float, default=30.0, help="Output constant frame rate")
    p_clip.add_argument("--depth-fps", type=float, default=6.0, help="Depth frame rate")
    p_clip.set_defaults(func=cmd_clip)

    # geometry
    p_geo = sub.add_parser("geometry", help="Run MoGe-2 ONNX and enforce temporal consistency")
    p_geo.add_argument("work_dir", help="Working output directory")
    p_geo.add_argument("--model", required=True, help="Path to MoGe-2 ONNX model")
    p_geo.add_argument("--long-side", type=int, default=644, help="MoGe-2 input long side")
    p_geo.add_argument("--tokens", type=int, default=1200, help="MoGe-2 num_tokens input")
    p_geo.set_defaults(func=cmd_geometry)

    # pack
    p_pack = sub.add_parser("pack", help="Build depth/far/fill binaries, meta.json, and preview")
    p_pack.add_argument("work_dir", help="Working output directory")
    p_pack.add_argument("--grid", type=int, default=224, help="Depth grid width")
    p_pack.set_defaults(func=cmd_pack)

    # all
    p_all = sub.add_parser("all", help="Run clip, geometry, and pack in sequence")
    p_all.add_argument("video", help="Input video file")
    p_all.add_argument("work_dir", help="Working output directory")
    p_all.add_argument("--model", required=True, help="Path to MoGe-2 ONNX model")
    p_all.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    p_all.add_argument("--dur", type=float, default=10.0, help="Duration in seconds")
    p_all.add_argument("--width", type=int, default=1280, help="Output width (even)")
    p_all.add_argument("--fps", type=float, default=30.0, help="Output constant frame rate")
    p_all.add_argument("--depth-fps", type=float, default=6.0, help="Depth frame rate")
    p_all.add_argument("--grid", type=int, default=224, help="Depth grid width")
    p_all.add_argument("--long-side", type=int, default=644, help="MoGe-2 input long side")
    p_all.add_argument("--tokens", type=int, default=1200, help="MoGe-2 num_tokens input")
    p_all.set_defaults(func=cmd_all)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
