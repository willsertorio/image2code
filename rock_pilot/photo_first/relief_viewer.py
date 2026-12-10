#!/usr/bin/env python3
"""Build a self-contained HTML 3D relief-layer viewer from a packed scene."""

from __future__ import annotations

import argparse
import base64
import html
import json
import sys
from pathlib import Path
from typing import Any


MIME_BY_EXT = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

MOTION_KEYS = ("sky_drift", "fog_drift", "sway", "water")


def parse_motion_arg(raw: str | None) -> dict[str, float]:
    motion = {k: 0.0 for k in MOTION_KEYS}
    if raw is None:
        return motion
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid --motion JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("--motion must be a JSON object")
    unknown = set(parsed.keys()) - set(MOTION_KEYS)
    if unknown:
        raise ValueError(f"Unknown --motion keys: {', '.join(sorted(unknown))}")
    for key in MOTION_KEYS:
        if key in parsed and parsed[key] is not None:
            val = float(parsed[key])
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"--motion {key} must be in [0, 1], got {val}")
            motion[key] = val
    return motion


def file_to_data_uri(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing asset file: {path}")
    mime = MIME_BY_EXT.get(path.suffix.lower())
    if mime is None:
        raise ValueError(f"Unsupported image extension for {path}")
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def file_to_base64(path: Path, expected_bytes: int | None = None) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing binary file: {path}")
    raw = path.read_bytes()
    if expected_bytes is not None and len(raw) != expected_bytes:
        raise ValueError(
            f"Unexpected byte size for {path}: got {len(raw)}, expected {expected_bytes}"
        )
    return base64.b64encode(raw).decode("ascii")


def load_pack_payload(pack_dir: Path) -> dict[str, Any]:
    pack_json_path = pack_dir / "pack.json"
    if not pack_json_path.is_file():
        raise FileNotFoundError(f"pack.json not found in {pack_dir}")

    pack = json.loads(pack_json_path.read_text(encoding="utf-8"))

    required_keys = [
        "canvas_w",
        "canvas_h",
        "photo_box",
        "f",
        "grid_w",
        "grid_h",
        "inv_max",
        "near",
        "far",
        "layers",
        "background",
        "pivot_z",
    ]
    missing = [k for k in required_keys if k not in pack]
    if missing:
        raise ValueError(f"pack.json missing required keys: {', '.join(missing)}")

    grid_w = int(pack["grid_w"])
    grid_h = int(pack["grid_h"])
    expected_depth_bytes = grid_w * grid_h * 2

    embedded_layers = []
    for layer in pack["layers"]:
        color_path = pack_dir / layer["color"]
        alpha_path = pack_dir / layer["alpha"]
        depth_path = pack_dir / layer["depth"]
        embedded_layers.append(
            {
                "k": int(layer["k"]),
                "z_median": float(layer.get("z_median", 0.0)),
                "coverage": float(layer.get("coverage", 0.0)),
                "pieces": int(layer.get("pieces") or 0),
                "color": file_to_data_uri(color_path),
                "alpha": file_to_data_uri(alpha_path),
                "depth": file_to_base64(depth_path, expected_bytes=expected_depth_bytes),
            }
        )

    embedded_sky = None
    if pack.get("sky") is not None:
        sky_info = pack["sky"]
        sky_path = pack_dir / sky_info["file"]
        embedded_sky = {
            "image": file_to_data_uri(sky_path),
            "tiles": int(sky_info.get("tiles", 3)),
        }

    embedded_motion_mask = None
    mm_entry = pack.get("motion_mask")
    if mm_entry is not None:
        mm_rel = mm_entry.get("file") if isinstance(mm_entry, dict) else mm_entry
        if mm_rel:
            embedded_motion_mask = file_to_data_uri(pack_dir / mm_rel)

    return {
        "canvas_w": float(pack["canvas_w"]),
        "canvas_h": float(pack["canvas_h"]),
        "photo_box": [float(v) for v in pack["photo_box"]],
        "f": float(pack["f"]),
        "fov_photo_deg": float(pack.get("fov_photo_deg", 0.0)),
        "grid_w": grid_w,
        "grid_h": grid_h,
        "inv_max": float(pack["inv_max"]),
        "near": float(pack["near"]),
        "far": float(pack["far"]),
        "background": [float(v) for v in pack["background"]],
        "pivot_z": float(pack["pivot_z"]),
        "layers": embedded_layers,
        "sky": embedded_sky,
        "motion_mask": embedded_motion_mask,
    }


def build_html(
    payload: dict[str, Any],
    orbit_deg: float,
    up_deg: float,
    down_deg: float,
    title: str,
    motion: dict[str, float] | None = None,
) -> str:
    motion_cfg = {k: float((motion or {}).get(k, 0.0)) for k in MOTION_KEYS}
    config = {
        "orbitDeg": float(orbit_deg),
        "upDeg": float(up_deg),
        "downDeg": float(down_deg),
        "motion": motion_cfg,
    }

    bg = payload["background"]
    if max(bg) <= 1.0:
        bg_255 = [int(round(c * 255)) for c in bg]
    else:
        bg_255 = [int(round(c)) for c in bg]
    bg_css = f"rgb({bg_255[0]}, {bg_255[1]}, {bg_255[2]})"

    # Escape </ so JSON can never terminate a <script> element.
    pack_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    config_json = json.dumps(config, separators=(",", ":")).replace("</", "<\\/")
    safe_title = html.escape(title, quote=True)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=no" />
  <title>{safe_title}</title>
  <style>
    html, body {{
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: {bg_css};
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      user-select: none;
      -webkit-user-select: none;
    }}
    #viewport {{
      position: fixed;
      inset: 0;
      width: 100%;
      height: 100%;
      display: block;
      touch-action: none;
    }}
    #status {{
      position: fixed;
      top: 50%;
      left: 50%;
      transform: translate(-50%, -50%);
      padding: 10px 18px;
      border-radius: 999px;
      background: rgba(15, 18, 22, 0.72);
      color: #f0f2f5;
      font-size: 14px;
      letter-spacing: 0.02em;
      pointer-events: none;
      z-index: 20;
    }}
    #controls {{
      position: fixed;
      bottom: 16px;
      left: 50%;
      transform: translateX(-50%);
      display: flex;
      gap: 6px;
      padding: 6px 8px;
      border-radius: 999px;
      background: rgba(15, 18, 22, 0.56);
      backdrop-filter: blur(8px);
      -webkit-backdrop-filter: blur(8px);
      border: 1px solid rgba(255, 255, 255, 0.14);
      z-index: 10;
    }}
    #controls.hidden {{
      display: none;
    }}
    #controls button {{
      appearance: none;
      border: 1px solid rgba(255, 255, 255, 0.16);
      background: rgba(255, 255, 255, 0.08);
      color: #f2f4f7;
      font-size: 12px;
      line-height: 1;
      padding: 7px 12px;
      border-radius: 999px;
      cursor: pointer;
      transition: background 0.15s ease, border-color 0.15s ease;
    }}
    #controls button:hover {{
      background: rgba(255, 255, 255, 0.18);
    }}
    #controls button.active {{
      background: rgba(255, 255, 255, 0.28);
      border-color: rgba(255, 255, 255, 0.55);
    }}
  </style>
  <script type="importmap">
  {{
    "imports": {{
      "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
      "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
    }}
  }}
  </script>
</head>
<body>
  <canvas id="viewport"></canvas>
  <div id="status">Loading...</div>
  <div id="controls" class="hidden">
    <button type="button" data-action="photo">Photo</button>
    <button type="button" data-action="left">Left</button>
    <button type="button" data-action="right">Right</button>
    <button type="button" data-action="high">High</button>
    <button type="button" data-action="motion" id="btn-motion">Motion</button>
  </div>

  <script id="pack-data" type="application/json">{pack_json}</script>
  <script id="viewer-config" type="application/json">{config_json}</script>

  <script type="module">
    import * as THREE from "three";
    import {{ OrbitControls }} from "three/addons/controls/OrbitControls.js";

    window.__ready = false;

    const SKY_FOLLOW = 0.5;
    const SKIRT_FRAC = 0.35;
    const PIECE_SKIRT_K = 40;

    const statusEl = document.getElementById("status");
    const controlsEl = document.getElementById("controls");
    const motionBtn = document.getElementById("btn-motion");
    const canvas = document.getElementById("viewport");

    const PACK = JSON.parse(document.getElementById("pack-data").textContent);
    const CFG = JSON.parse(document.getElementById("viewer-config").textContent);
    const MOTION_CFG = CFG.motion || {{ sky_drift: 0, fog_drift: 0, sway: 0, water: 0 }};

    const params = new URLSearchParams(window.location.search);
    const viewParam = params.has("view") ? params.get("view").trim().toLowerCase() : null;
    const motionParam = params.has("motion") ? params.get("motion").trim().toLowerCase() : null;
    const tRaw = params.has("t") ? Number(params.get("t")) : NaN;
    const frozenTime = Number.isFinite(tRaw) ? tRaw : null;
    const prefersReducedMotion = Boolean(
      window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );

    const hasAnyMotion =
      MOTION_CFG.sky_drift > 0 ||
      MOTION_CFG.fog_drift > 0 ||
      MOTION_CFG.sway > 0 ||
      MOTION_CFG.water > 0;

    if (!hasAnyMotion) {{
      motionBtn.style.display = "none";
    }}

    function showError(msg) {{
      statusEl.textContent = msg;
      statusEl.style.display = "block";
    }}

    function degToRad(deg) {{
      return deg * Math.PI / 180;
    }}

    function clamp(v, lo, hi) {{
      return Math.max(lo, Math.min(hi, v));
    }}

    function mirrorIndex(k, n) {{
      if (n <= 1) return 0;
      const period = 2 * (n - 1);
      let m = k % period;
      if (m < 0) m += period;
      return m <= (n - 1) ? m : period - m;
    }}

    function mirrorGridFloat(src, gridW, gridH, padX, padY) {{
      const extW = gridW + 2 * padX;
      const extH = gridH + 2 * padY;
      const dst = new Float32Array(extW * extH);
      for (let ej = 0; ej < extH; ej++) {{
        const mj = mirrorIndex(ej - padY, gridH);
        const srcRow = mj * gridW;
        const dstRow = ej * extW;
        for (let ei = 0; ei < extW; ei++) {{
          const mi = mirrorIndex(ei - padX, gridW);
          dst[dstRow + ei] = src[srcRow + mi];
        }}
      }}
      return dst;
    }}

    function clusterCornerDepths(z0, z1, z2, z3) {{
      const sorted = [z0, z1, z2, z3].sort((a, b) => a - b);
      const levels = [];
      let clusterMin = sorted[0];
      let sum = sorted[0];
      let count = 1;
      for (let k = 1; k < 4; k++) {{
        const d = sorted[k];
        if (d <= clusterMin * 1.02) {{
          sum += d;
          count += 1;
        }} else {{
          levels.push(sum / count);
          clusterMin = d;
          sum = d;
          count = 1;
        }}
      }}
      levels.push(sum / count);
      return levels;
    }}

    function mirrorCornerCoord(c, cellIdx, farCellIdx) {{
      if (farCellIdx > cellIdx) {{
        return 2 * farCellIdx - c;
      }}
      if (farCellIdx < cellIdx) {{
        return 2 * (farCellIdx + 1) - c;
      }}
      return c;
    }}

    function computePieceSkirts(depths, opaqueExt, extW, extH, maxRadius) {{
      const cellW = extW - 1;
      const cellH = extH - 1;
      const nCells = cellW * cellH;
      const cellOpaque = new Uint8Array(nCells);
      const cellSeam = new Uint8Array(nCells);
      const cellDepth = new Float32Array(nCells);
      const cellBucket = new Int32Array(nCells);
      cellBucket.fill(-1);

      const invLogStep = 1.0 / Math.log(1.01);

      for (let j = 0; j < cellH; j++) {{
        const row0 = j * extW;
        const row1 = (j + 1) * extW;
        const cRow = j * cellW;
        for (let i = 0; i < cellW; i++) {{
          const v00 = row0 + i;
          const v10 = v00 + 1;
          const v01 = row1 + i;
          const v11 = v01 + 1;
          const c = cRow + i;
          if (!(opaqueExt[v00] || opaqueExt[v10] || opaqueExt[v01] || opaqueExt[v11])) {{
            continue;
          }}
          cellOpaque[c] = 1;
          const z00 = depths[v00];
          const z10 = depths[v10];
          const z01 = depths[v01];
          const z11 = depths[v11];
          const zMin = Math.min(z00, z10, z01, z11);
          const zMax = Math.max(z00, z10, z01, z11);
          if (zMax > zMin * 1.02) {{
            cellSeam[c] = 1;
            cellDepth[c] = zMin;
          }} else {{
            const zMean = 0.25 * (z00 + z10 + z01 + z11);
            cellDepth[c] = zMean;
            cellBucket[c] = Math.round(Math.log(Math.max(zMean, 1e-6)) * invLogStep);
          }}
        }}
      }}

      const DX = [-1, 1, 0, 0, -1, 1, -1, 1];
      const DY = [0, 0, -1, 1, -1, -1, 1, 1];

      const bucketSeeds = new Map();
      for (let j = 0; j < cellH; j++) {{
        const cRow = j * cellW;
        for (let i = 0; i < cellW; i++) {{
          const c = cRow + i;
          const b = cellBucket[c];
          if (b < 0) continue;
          let isBoundary = false;
          for (let d = 0; d < 8; d++) {{
            const ni = i + DX[d];
            const nj = j + DY[d];
            if (ni < 0 || ni >= cellW || nj < 0 || nj >= cellH) continue;
            const nb = cellBucket[nj * cellW + ni];
            if (nb !== b) {{
              isBoundary = true;
              break;
            }}
          }}
          if (isBoundary) {{
            let arr = bucketSeeds.get(b);
            if (!arr) {{
              arr = [];
              bucketSeeds.set(b, arr);
            }}
            arr.push(c);
          }}
        }}
      }}

      const maxDistSq = maxRadius * maxRadius;
      const bestSrc = new Int32Array(nCells);
      bestSrc.fill(-1);
      const bestDistSq = new Int32Array(nCells);
      bestDistSq.fill(maxDistSq + 1);
      const bestZ = new Float32Array(nCells);

      const visitedStamp = new Int32Array(nCells);
      const qCell = new Int32Array(nCells);
      const qSrc = new Int32Array(nCells);
      const qStep = new Uint8Array(nCells);

      const sortedBuckets = Array.from(bucketSeeds.keys()).sort((a, b) => b - a);
      let stamp = 0;

      for (let bi = 0; bi < sortedBuckets.length; bi++) {{
        const b = sortedBuckets[bi];
        const seeds = bucketSeeds.get(b);
        stamp += 1;
        let qHead = 0;
        let qTail = 0;

        for (let s = 0; s < seeds.length; s++) {{
          const sc = seeds[s];
          visitedStamp[sc] = stamp;
          qCell[qTail] = sc;
          qSrc[qTail] = sc;
          qStep[qTail] = 0;
          qTail += 1;
        }}

        while (qHead < qTail) {{
          const u = qCell[qHead];
          const src = qSrc[qHead];
          const step = qStep[qHead];
          qHead += 1;
          if (step >= maxRadius) continue;

          const ui = u % cellW;
          const uj = (u - ui) / cellW;
          const srcI = src % cellW;
          const srcJ = (src - srcI) / cellW;
          const srcZ = cellDepth[src];
          const nextStep = step + 1;

          for (let d = 0; d < 8; d++) {{
            const vi = ui + DX[d];
            const vj = uj + DY[d];
            if (vi < 0 || vi >= cellW || vj < 0 || vj >= cellH) continue;
            const v = vj * cellW + vi;
            if (visitedStamp[v] === stamp) continue;
            if (!cellOpaque[v]) continue;
            if (cellBucket[v] === b) continue;

            const dxi = vi - srcI;
            const dyj = vj - srcJ;
            const distSq = dxi * dxi + dyj * dyj;
            if (distSq > maxDistSq) continue;

            if (!cellSeam[v] && cellDepth[v] > srcZ * 1.02) continue;

            visitedStamp[v] = stamp;

            if (!cellSeam[v] && srcZ > cellDepth[v] * 1.02) {{
              if (distSq < bestDistSq[v] || (distSq === bestDistSq[v] && srcZ < bestZ[v])) {{
                bestDistSq[v] = distSq;
                bestSrc[v] = src;
                bestZ[v] = srcZ;
              }}
            }}

            if (nextStep < maxRadius) {{
              qCell[qTail] = v;
              qSrc[qTail] = src;
              qStep[qTail] = nextStep;
              qTail += 1;
            }}
          }}
        }}
      }}

      return {{ bestSrc, bestZ }};
    }}

    function boxBlurRGBAFloat1D(src, dst, width, height, radius, horizontal) {{
      const len = horizontal ? width : height;
      const count = horizontal ? height : width;
      const step = horizontal ? 4 : width * 4;
      const lineStep = horizontal ? width * 4 : 4;
      const invWin = 1.0 / (2 * radius + 1);

      for (let line = 0; line < count; line++) {{
        const base = line * lineStep;
        let sr = 0.0;
        let sg = 0.0;
        let sb = 0.0;
        let sw = 0.0;
        for (let k = -radius; k <= radius; k++) {{
          const idx = base + clamp(k, 0, len - 1) * step;
          sr += src[idx];
          sg += src[idx + 1];
          sb += src[idx + 2];
          sw += src[idx + 3];
        }}
        for (let x = 0; x < len; x++) {{
          const outIdx = base + x * step;
          dst[outIdx] = sr * invWin;
          dst[outIdx + 1] = sg * invWin;
          dst[outIdx + 2] = sb * invWin;
          dst[outIdx + 3] = sw * invWin;

          const addIdx = base + clamp(x + radius + 1, 0, len - 1) * step;
          const subIdx = base + clamp(x - radius, 0, len - 1) * step;
          sr += src[addIdx] - src[subIdx];
          sg += src[addIdx + 1] - src[subIdx + 1];
          sb += src[addIdx + 2] - src[subIdx + 2];
          sw += src[addIdx + 3] - src[subIdx + 3];
        }}
      }}
    }}

    function buildAlphaWeightedBlurCanvas(colorImg, alphaImg, radiusFrac) {{
      const srcW = colorImg.naturalWidth || colorImg.width || Math.round(PACK.canvas_w);
      const srcH = colorImg.naturalHeight || colorImg.height || Math.round(PACK.canvas_h);
      const scale = Math.min(1.0, 512.0 / Math.max(srcW, srcH, 1));
      const bw = Math.max(2, Math.round(srcW * scale));
      const bh = Math.max(2, Math.round(srcH * scale));

      const colCanvas = document.createElement("canvas");
      colCanvas.width = bw;
      colCanvas.height = bh;
      const colCtx = colCanvas.getContext("2d", {{ willReadFrequently: true }});
      colCtx.drawImage(colorImg, 0, 0, bw, bh);
      const colImgData = colCtx.getImageData(0, 0, bw, bh);
      const colData = colImgData.data;

      const alpCanvas = document.createElement("canvas");
      alpCanvas.width = bw;
      alpCanvas.height = bh;
      const alpCtx = alpCanvas.getContext("2d", {{ willReadFrequently: true }});
      alpCtx.drawImage(alphaImg, 0, 0, bw, bh);
      const alpData = alpCtx.getImageData(0, 0, bw, bh).data;

      const nPix = bw * bh;
      const bufA = new Float32Array(nPix * 4);
      const bufB = new Float32Array(nPix * 4);
      for (let i = 0; i < nPix; i++) {{
        const p = i * 4;
        const w = alpData[p] / 255.0;
        bufA[p] = colData[p] * w;
        bufA[p + 1] = colData[p + 1] * w;
        bufA[p + 2] = colData[p + 2] * w;
        bufA[p + 3] = w;
      }}

      const boxRadius = Math.max(1, Math.round(radiusFrac * bw * 0.6));
      for (let pass = 0; pass < 3; pass++) {{
        boxBlurRGBAFloat1D(bufA, bufB, bw, bh, boxRadius, true);
        boxBlurRGBAFloat1D(bufB, bufA, bw, bh, boxRadius, false);
      }}

      for (let i = 0; i < nPix; i++) {{
        const p = i * 4;
        const w = bufA[p + 3];
        if (w > 1e-4) {{
          colData[p] = clamp(Math.round(bufA[p] / w), 0, 255);
          colData[p + 1] = clamp(Math.round(bufA[p + 1] / w), 0, 255);
          colData[p + 2] = clamp(Math.round(bufA[p + 2] / w), 0, 255);
        }}
        colData[p + 3] = 255;
      }}
      colCtx.putImageData(colImgData, 0, 0);
      return colCanvas;
    }}

    function decodeBase64ToBytes(b64) {{
      const bin = atob(b64);
      const len = bin.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i++) {{
        bytes[i] = bin.charCodeAt(i);
      }}
      return bytes;
    }}

    function loadImage(src) {{
      return new Promise((resolve, reject) => {{
        const img = new Image();
        img.onload = () => {{
          if (typeof img.decode === "function") {{
            img.decode().then(() => resolve(img)).catch(() => resolve(img));
          }} else {{
            resolve(img);
          }}
        }};
        img.onerror = () => reject(new Error("Failed to decode embedded image."));
        img.src = src;
      }});
    }}

    function makeTexture(img, isSRGB, maxAniso) {{
      const tex = new THREE.Texture(img);
      tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      tex.generateMipmaps = true;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.anisotropy = maxAniso;
      tex.wrapS = THREE.ClampToEdgeWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.needsUpdate = true;
      return tex;
    }}

    function makeMaskTexture(img) {{
      const tex = new THREE.Texture(img);
      tex.colorSpace = THREE.NoColorSpace;
      tex.generateMipmaps = false;
      tex.minFilter = THREE.LinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.wrapS = THREE.MirroredRepeatWrapping;
      tex.wrapT = THREE.MirroredRepeatWrapping;
      tex.needsUpdate = true;
      return tex;
    }}

    function buildOpaqueGrid(alphaImg, gridW, gridH) {{
      const off = document.createElement("canvas");
      off.width = gridW;
      off.height = gridH;
      const ctx = off.getContext("2d", {{ willReadFrequently: true }});
      ctx.drawImage(alphaImg, 0, 0, gridW, gridH);
      const rgba = ctx.getImageData(0, 0, gridW, gridH).data;

      const opaque = new Uint8Array(gridW * gridH);
      for (let i = 0; i < gridW * gridH; i++) {{
        opaque[i] = rgba[i * 4] >= 250 ? 1 : 0;
      }}
      return opaque;
    }}

    function computeNearBoundary(opaque, w, h) {{
      const nearBoundary = new Uint8Array(w * h);
      for (let j = 0; j < h; j++) {{
        const j0 = Math.max(0, j - 1);
        const j1 = Math.min(h - 1, j + 1);
        for (let i = 0; i < w; i++) {{
          const i0 = Math.max(0, i - 1);
          const i1 = Math.min(w - 1, i + 1);
          let hasNonOpaque = 0;
          for (let jj = j0; jj <= j1 && !hasNonOpaque; jj++) {{
            const row = jj * w;
            for (let ii = i0; ii <= i1; ii++) {{
              if (opaque[row + ii] === 0) {{
                hasNonOpaque = 1;
                break;
              }}
            }}
          }}
          nearBoundary[j * w + i] = hasNonOpaque;
        }}
      }}
      return nearBoundary;
    }}

    function computeSwayHeight(motionMaskImg, opaque, gridW, gridH) {{
      const n = gridW * gridH;
      const swayHeight = new Float32Array(n);
      if (!motionMaskImg) return swayHeight;

      const off = document.createElement("canvas");
      off.width = gridW;
      off.height = gridH;
      const ctx = off.getContext("2d", {{ willReadFrequently: true }});
      ctx.drawImage(motionMaskImg, 0, 0, gridW, gridH);
      const rgba = ctx.getImageData(0, 0, gridW, gridH).data;

      const denom = Math.max(1, gridH - 1);
      for (let i = 0; i < gridW; i++) {{
        let lowestVegJ = -1;
        for (let j = gridH - 1; j >= 0; j--) {{
          const idx = j * gridW + i;
          if (opaque[idx] && rgba[idx * 4 + 1] >= 26) {{
            lowestVegJ = j;
            break;
          }}
        }}
        if (lowestVegJ < 0) {{
          for (let j = gridH - 1; j >= 0; j--) {{
            const idx = j * gridW + i;
            if (rgba[idx * 4 + 1] >= 26) {{
              lowestVegJ = j;
              break;
            }}
          }}
        }}
        if (lowestVegJ < 0) continue;
        const lowestVNorm = lowestVegJ / denom;
        for (let j = 0; j < gridH; j++) {{
          const vNorm = j / denom;
          const hFrac = Math.max(0.0, lowestVNorm - vNorm);
          const t = clamp(hFrac / 0.15, 0.0, 1.0);
          swayHeight[j * gridW + i] = t * t * (3.0 - 2.0 * t);
        }}
      }}
      return swayHeight;
    }}

    const LAYER_STATIC_VERTEX_SHADER = `
      varying vec2 vUv;
      void main() {{
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }}
    `;

    const LAYER_VERTEX_SHADER = `
      attribute float aSwayHeight;

      uniform sampler2D uMotionMask;
      uniform float uTime;
      uniform float uMotionGain;
      uniform float uSway;
      uniform float uHasMotionMask;
      uniform float uCanvasW;
      uniform float uFocal;
      uniform float uPivotZ;

      varying vec2 vUv;

      void main() {{
        vUv = uv;
        vec3 pos = position;

        if (uSway > 0.0 && uMotionGain > 0.0 && uHasMotionMask > 0.5 && aSwayHeight > 0.0) {{
          float vegG = texture2D(uMotionMask, uv).g;
          if (vegG > 0.001) {{
            float depth = max(-pos.z, 0.001);
            float normScale = max(uPivotZ, 0.001);
            float phase = (pos.x / normScale) * 2.5 + (depth / normScale) * 1.7;
            const float TWO_PI = 6.28318530718;
            float w1 = TWO_PI / 3.1;
            float w2 = TWO_PI / 5.3;
            float waveX = 0.62 * sin(uTime * w1 + phase)
                        + 0.38 * sin(uTime * w2 + phase * 1.37 + 1.1);
            float waveZ = 0.62 * sin(uTime * w1 + phase + 0.9)
                        + 0.38 * sin(uTime * w2 + phase * 1.37 + 2.3);
            float amp = uSway * uMotionGain * 0.0035 * (uCanvasW / max(uFocal, 1.0)) * depth * vegG * aSwayHeight;
            pos.x += amp * waveX;
            pos.z += amp * 0.35 * waveZ;
          }}
        }}

        gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
      }}
    `;

    const LAYER_FRAGMENT_SHADER = `
      const float STRETCH_FADE_START = 6.0;
      const float STRETCH_FADE_END = 10.0;

      uniform sampler2D uMap;
      uniform sampler2D uAlphaMap;
      uniform sampler2D uMotionMask;
      uniform float uTime;
      uniform float uMotionGain;
      uniform float uFogDrift;
      uniform float uIsFarthest;
      uniform vec3 uFogColorSrgb;
      uniform float uWater;
      uniform float uHasMotionMask;
      uniform float uCanvasW;
      uniform float uCanvasH;
      uniform vec2 uTexSize;

      varying vec2 vUv;

      float hash21(vec2 p) {{
        p = fract(p * vec2(123.34, 456.21));
        p += dot(p, p + 45.32);
        return fract(p.x * p.y);
      }}

      float smoothNoise(vec2 p) {{
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        float a = hash21(i);
        float b = hash21(i + vec2(1.0, 0.0));
        float c = hash21(i + vec2(0.0, 1.0));
        float d = hash21(i + vec2(1.0, 1.0));
        return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
      }}

      void main() {{
        vec2 uvTexel = vUv * uTexSize;
        vec2 dx = dFdx(uvTexel);
        vec2 dy = dFdy(uvTexel);
        float a = dot(dx, dx);
        float b = dot(dy, dy);
        float c = dot(dx, dy);
        float diff = a - b;
        float disc = sqrt(max(0.0, 0.25 * diff * diff + c * c));
        float halfSum = 0.5 * (a + b);
        float sMaxSq = halfSum + disc;
        float sMinSq = max(0.0, halfSum - disc);
        float stretch = sqrt(sMaxSq / max(sMinSq, 1e-12));
        float stretchFade = 1.0 - smoothstep(STRETCH_FADE_START, STRETCH_FADE_END, stretch);

        float alpha = texture2D(uAlphaMap, vUv).g * stretchFade;
        if (alpha < 0.5) discard;

        vec2 sampleUv = vUv;
        float hOverW = uCanvasH / max(uCanvasW, 1.0);
        float wOverH = uCanvasW / max(uCanvasH, 1.0);

        if (uWater > 0.0 && uMotionGain > 0.0 && uHasMotionMask > 0.5) {{
          float waterR = texture2D(uMotionMask, vUv).r;
          if (waterR > 0.001) {{
            const float TWO_PI = 6.28318530718;
            float freqX = 1.0 / 0.015;
            float freqY = freqX * hOverW * 3.0;
            vec2 wp = vec2(vUv.x * freqX, vUv.y * freqY);
            float p1 = dot(wp, vec2(0.85, 0.52)) * TWO_PI - uTime * 2.1;
            float p2 = dot(wp, vec2(-0.78, 0.62)) * TWO_PI - uTime * 1.65 + 1.7;
            float wn1 = smoothNoise(wp * 0.7 + vec2(uTime * 0.25, -uTime * 0.18)) * 2.0 - 1.0;
            float wn2 = smoothNoise(wp * 0.7 + vec2(-uTime * 0.21, uTime * 0.15) + 13.7) * 2.0 - 1.0;
            float rx = 0.42 * sin(p1) + 0.38 * sin(p2) + 0.20 * wn1;
            float ry = 0.42 * cos(p1) - 0.38 * cos(p2) + 0.20 * wn2;
            vec2 waterOffset = vec2(rx * 0.0012, ry * 0.0008 * wOverH);
            sampleUv += waterOffset * uWater * uMotionGain * waterR;
          }}
        }}

        vec4 texelColor = texture2D(uMap, sampleUv);

        if (uFogDrift > 0.0 && uMotionGain > 0.0) {{
          float fogAmt = uFogDrift * uMotionGain;
          float f1 = 1.0 / 0.15;
          float f2 = 1.0 / 0.06;
          vec2 p1 = vec2((vUv.x - uTime / 60.0) * f1, vUv.y * hOverW * f1);
          vec2 p2 = vec2((vUv.x - uTime / 35.0) * f2 + 17.3, vUv.y * hOverW * f2 + 9.2);
          float n1 = smoothNoise(p1) * 2.0 - 1.0;
          float n2 = smoothNoise(p2) * 2.0 - 1.0;
          float fogNoise = 0.65 * n1 + 0.35 * n2;

          vec3 colSrgb = pow(max(texelColor.rgb, vec3(0.0)), vec3(1.0 / 2.2));
          if (uIsFarthest > 0.5) {{
            if (fogNoise > 0.0) {{
              colSrgb = mix(colSrgb, uFogColorSrgb, 0.12 * fogNoise * fogAmt);
            }}
            colSrgb = clamp(colSrgb * (1.0 + 0.07 * fogNoise * fogAmt), 0.0, 1.0);
          }} else {{
            float dist = length(colSrgb - uFogColorSrgb) / 1.7320508;
            float hazeWeight = 1.0 - smoothstep(0.10, 0.30, dist);
            if (hazeWeight > 0.001) {{
              float w = hazeWeight * fogAmt;
              if (fogNoise > 0.0) {{
                colSrgb = mix(colSrgb, uFogColorSrgb, 0.18 * fogNoise * w);
              }}
              colSrgb = clamp(colSrgb * (1.0 + 0.07 * fogNoise * w), 0.0, 1.0);
            }}
          }}
          texelColor.rgb = pow(colSrgb, vec3(2.2));
        }}

        gl_FragColor = vec4(texelColor.rgb, 1.0);
        #include <colorspace_fragment>
      }}
    `;

    const SKY_VERTEX_SHADER = `
      varying vec2 vUv;
      void main() {{
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }}
    `;

    const SKY_FRAGMENT_SHADER = `
      uniform sampler2D uMap;
      uniform float uTime;
      uniform float uMotionGain;
      uniform float uSkyDrift;
      uniform float uTiles;
      varying vec2 vUv;
      void main() {{
        vec2 uv = vUv;
        uv.x -= uTime * uSkyDrift * uMotionGain * (0.003 / max(uTiles, 1.0));
        vec4 texelColor = texture2D(uMap, uv);
        gl_FragColor = vec4(texelColor.rgb, 1.0);
        #include <colorspace_fragment>
      }}
    `;

    function buildLayerMesh(layer, colorImg, alphaImg, maxAniso, renderOrder, isFarthest, motionCtx) {{
      const gridW = PACK.grid_w;
      const gridH = PACK.grid_h;
      const canvasW = PACK.canvas_w;
      const canvasH = PACK.canvas_h;
      const cx = canvasW * 0.5;
      const cy = canvasH * 0.5;
      const f = PACK.f;
      const invMax = PACK.inv_max;
      const farFallback = PACK.far * 1.5;

      const padX = Math.max(1, Math.ceil((gridW - 1) * SKIRT_FRAC));
      const padY = Math.max(1, Math.ceil((gridH - 1) * SKIRT_FRAC));
      const extW = gridW + 2 * padX;
      const extH = gridH + 2 * padY;

      const depthBytes = decodeBase64ToBytes(layer.depth);
      const depthView = new DataView(depthBytes.buffer, depthBytes.byteOffset, depthBytes.byteLength);

      const nVerts = extW * extH;
      const positions = new Float32Array(nVerts * 3);
      const uvs = new Float32Array(nVerts * 2);
      const depths = new Float32Array(nVerts);

      for (let ej = 0; ej < extH; ej++) {{
        const gj = ej - padY;
        const mj = mirrorIndex(gj, gridH);
        const vNorm = gj / (gridH - 1);
        const v = vNorm * canvasH;
        const dy = -(v - cy) / f;
        const uvY = 1.0 - vNorm;
        const dstRow = ej * extW;
        const srcRow = mj * gridW;
        for (let ei = 0; ei < extW; ei++) {{
          const gi = ei - padX;
          const mi = mirrorIndex(gi, gridW);
          const idx = dstRow + ei;
          const uNorm = gi / (gridW - 1);
          const u = uNorm * canvasW;
          const dx = (u - cx) / f;

          const raw = depthView.getUint16((srcRow + mi) * 2, true);
          const z = raw === 0 ? farFallback : 1.0 / ((raw / 65535.0) * invMax);
          depths[idx] = z;

          const p3 = idx * 3;
          positions[p3] = dx * z;
          positions[p3 + 1] = dy * z;
          positions[p3 + 2] = -z;

          const p2 = idx * 2;
          uvs[p2] = uNorm;
          uvs[p2 + 1] = uvY;
        }}
      }}

      const opaqueOrig = buildOpaqueGrid(alphaImg, gridW, gridH);
      const opaqueExt = new Uint8Array(nVerts);
      for (let ej = 0; ej < extH; ej++) {{
        const mj = mirrorIndex(ej - padY, gridH);
        const srcRow = mj * gridW;
        const dstRow = ej * extW;
        for (let ei = 0; ei < extW; ei++) {{
          const mi = mirrorIndex(ei - padX, gridW);
          opaqueExt[dstRow + ei] = opaqueOrig[srcRow + mi];
        }}
      }}
      const nearBoundary = computeNearBoundary(opaqueExt, extW, extH);

      const maxTris = (extW - 1) * (extH - 1) * 2;
      const tempIndices = new Uint32Array(maxTris * 3);
      let outCount = 0;

      function tryPushTri(a, b, c) {{
        const za = depths[a];
        const zb = depths[b];
        const zc = depths[c];
        const zMin = Math.min(za, zb, zc);
        const zMax = Math.max(za, zb, zc);
        const zMean = (za + zb + zc) / 3.0;
        const stretched = (zMax - zMin) > 0.12 * zMean;
        if (stretched && (nearBoundary[a] || nearBoundary[b] || nearBoundary[c])) {{
          return;
        }}
        tempIndices[outCount++] = a;
        tempIndices[outCount++] = b;
        tempIndices[outCount++] = c;
      }}

      const isPiecewise = Number(layer.pieces) > 0;
      const extraQuadPosCorners = [];
      const extraQuadUvCorners = [];
      const extraQuadDepths = [];

      for (let j = 0; j < extH - 1; j++) {{
        const row0 = j * extW;
        const row1 = (j + 1) * extW;
        for (let i = 0; i < extW - 1; i++) {{
          const v00 = row0 + i;
          const v10 = row0 + i + 1;
          const v01 = row1 + i;
          const v11 = row1 + i + 1;
          if (isPiecewise) {{
            const z00 = depths[v00];
            const z10 = depths[v10];
            const z01 = depths[v01];
            const z11 = depths[v11];
            const zMin = Math.min(z00, z10, z01, z11);
            const zMax = Math.max(z00, z10, z01, z11);
            if (zMax > zMin * 1.02) {{
              const levels = clusterCornerDepths(z00, z10, z01, z11);
              for (let l = 0; l < levels.length; l++) {{
                extraQuadPosCorners.push(v00, v10, v01, v11);
                extraQuadUvCorners.push(v00, v10, v01, v11);
                extraQuadDepths.push(levels[l]);
              }}
              continue;
            }}
          }}
          tryPushTri(v00, v01, v10);
          tryPushTri(v10, v01, v11);
        }}
      }}

      if (isPiecewise) {{
        const skirts = computePieceSkirts(depths, opaqueExt, extW, extH, PIECE_SKIRT_K);
        const cellW = extW - 1;
        const cellH = extH - 1;
        const maxCanvasEi = padX + gridW - 1;
        const maxCanvasEj = padY + gridH - 1;

        for (let j = 0; j < cellH; j++) {{
          const row0 = j * extW;
          const row1 = (j + 1) * extW;
          const cRow = j * cellW;
          for (let i = 0; i < cellW; i++) {{
            const c = cRow + i;
            const src = skirts.bestSrc[c];
            if (src < 0) continue;

            const fi = src % cellW;
            const fj = (src - fi) / cellW;
            const farZ = skirts.bestZ[c];

            const cEi0 = clamp(mirrorCornerCoord(i, i, fi), padX, maxCanvasEi);
            const cEi1 = clamp(mirrorCornerCoord(i + 1, i, fi), padX, maxCanvasEi);
            const cEj0 = clamp(mirrorCornerCoord(j, j, fj), padY, maxCanvasEj);
            const cEj1 = clamp(mirrorCornerCoord(j + 1, j, fj), padY, maxCanvasEj);

            const v00 = row0 + i;
            const v10 = v00 + 1;
            const v01 = row1 + i;
            const v11 = v01 + 1;

            const mv00 = cEj0 * extW + cEi0;
            const mv10 = cEj0 * extW + cEi1;
            const mv01 = cEj1 * extW + cEi0;
            const mv11 = cEj1 * extW + cEi1;

            if (!(opaqueExt[mv00] && opaqueExt[mv10] && opaqueExt[mv01] && opaqueExt[mv11])) {{
              continue;
            }}

            extraQuadPosCorners.push(v00, v10, v01, v11);
            extraQuadUvCorners.push(mv00, mv10, mv01, mv11);
            extraQuadDepths.push(farZ);
          }}
        }}
      }}

      const nExtraQuads = extraQuadDepths.length;
      const totalVerts = nVerts + nExtraQuads * 4;
      let finalPositions = positions;
      let finalUvs = uvs;
      let indices;

      if (nExtraQuads > 0) {{
        finalPositions = new Float32Array(totalVerts * 3);
        finalPositions.set(positions);
        finalUvs = new Float32Array(totalVerts * 2);
        finalUvs.set(uvs);

        indices = new Uint32Array(outCount + nExtraQuads * 6);
        indices.set(tempIndices.subarray(0, outCount));
        let idxPtr = outCount;

        for (let q = 0; q < nExtraQuads; q++) {{
          const zLevel = extraQuadDepths[q];
          const baseV = nVerts + q * 4;
          const cOff = q * 4;
          for (let c = 0; c < 4; c++) {{
            const srcPosV = extraQuadPosCorners[cOff + c];
            const srcUvV = extraQuadUvCorners[cOff + c];
            const dstV = baseV + c;
            const scale = zLevel / depths[srcPosV];
            const sp3 = srcPosV * 3;
            const dp3 = dstV * 3;
            finalPositions[dp3] = positions[sp3] * scale;
            finalPositions[dp3 + 1] = positions[sp3 + 1] * scale;
            finalPositions[dp3 + 2] = -zLevel;
            const sp2 = srcUvV * 2;
            const dp2 = dstV * 2;
            finalUvs[dp2] = uvs[sp2];
            finalUvs[dp2 + 1] = uvs[sp2 + 1];
          }}
          const q00 = baseV;
          const q10 = baseV + 1;
          const q01 = baseV + 2;
          const q11 = baseV + 3;
          indices[idxPtr++] = q00;
          indices[idxPtr++] = q01;
          indices[idxPtr++] = q10;
          indices[idxPtr++] = q10;
          indices[idxPtr++] = q01;
          indices[idxPtr++] = q11;
        }}
      }} else {{
        indices = tempIndices.subarray(0, outCount);
      }}

      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.BufferAttribute(finalPositions, 3));
      geom.setAttribute("uv", new THREE.BufferAttribute(finalUvs, 2));
      geom.setIndex(new THREE.BufferAttribute(indices, 1));

      const colorTex = makeTexture(colorImg, true, maxAniso);
      colorTex.wrapS = THREE.MirroredRepeatWrapping;
      colorTex.wrapT = THREE.MirroredRepeatWrapping;
      const alphaTex = makeTexture(alphaImg, false, maxAniso);
      alphaTex.wrapS = THREE.MirroredRepeatWrapping;
      alphaTex.wrapT = THREE.MirroredRepeatWrapping;

      const texW = colorImg.naturalWidth || colorImg.width || canvasW;
      const texH = colorImg.naturalHeight || colorImg.height || canvasH;
      const useMotion = Boolean(motionCtx && motionCtx.enabled);

      if (useMotion) {{
        function extendScalarAttr(baseArr) {{
          if (nExtraQuads === 0) return baseArr;
          const out = new Float32Array(totalVerts);
          out.set(baseArr);
          for (let q = 0; q < nExtraQuads; q++) {{
            const baseV = nVerts + q * 4;
            const cOff = q * 4;
            out[baseV] = baseArr[extraQuadUvCorners[cOff]];
            out[baseV + 1] = baseArr[extraQuadUvCorners[cOff + 1]];
            out[baseV + 2] = baseArr[extraQuadUvCorners[cOff + 2]];
            out[baseV + 3] = baseArr[extraQuadUvCorners[cOff + 3]];
          }}
          return out;
        }}

        const swayHeight = MOTION_CFG.sway > 0 && motionCtx.motionMaskImg
          ? extendScalarAttr(
              mirrorGridFloat(
                computeSwayHeight(motionCtx.motionMaskImg, opaqueOrig, gridW, gridH),
                gridW,
                gridH,
                padX,
                padY
              )
            )
          : new Float32Array(totalVerts);
        geom.setAttribute("aSwayHeight", new THREE.BufferAttribute(swayHeight, 1));
      }}

      const uniforms = {{
        uMap: {{ value: colorTex }},
        uAlphaMap: {{ value: alphaTex }},
        uMotionMask: {{ value: motionCtx.motionMaskTex }},
        uTime: motionCtx.timeUniform,
        uMotionGain: motionCtx.gainUniform,
        uFogDrift: {{ value: useMotion ? MOTION_CFG.fog_drift : 0.0 }},
        uIsFarthest: {{ value: isFarthest ? 1.0 : 0.0 }},
        uFogColorSrgb: {{ value: motionCtx.fogColorSrgb }},
        uWater: {{ value: useMotion && motionCtx.hasMask ? MOTION_CFG.water : 0.0 }},
        uHasMotionMask: {{ value: useMotion && motionCtx.hasMask ? 1.0 : 0.0 }},
        uCanvasW: {{ value: canvasW }},
        uCanvasH: {{ value: canvasH }},
        uTexSize: {{ value: new THREE.Vector2(texW, texH) }},
      }};
      if (useMotion) {{
        uniforms.uSway = {{ value: motionCtx.hasMask ? MOTION_CFG.sway : 0.0 }};
        uniforms.uFocal = {{ value: f }};
        uniforms.uPivotZ = {{ value: PACK.pivot_z }};
      }}

      const mat = new THREE.ShaderMaterial({{
        uniforms,
        vertexShader: useMotion ? LAYER_VERTEX_SHADER : LAYER_STATIC_VERTEX_SHADER,
        fragmentShader: LAYER_FRAGMENT_SHADER,
        side: THREE.DoubleSide,
        depthTest: true,
        depthWrite: true,
      }});
      mat.extensions.derivatives = true;

      const mesh = new THREE.Mesh(geom, mat);
      mesh.renderOrder = renderOrder;
      mesh.frustumCulled = false;

      if (isPiecewise) {{
        let maxPieceZ = 0.0;
        for (let j = 0; j < gridH; j++) {{
          const srcRow = j * gridW;
          const extRow = (j + padY) * extW + padX;
          for (let i = 0; i < gridW; i++) {{
            if (!opaqueOrig[srcRow + i]) continue;
            const raw = depthView.getUint16((srcRow + i) * 2, true);
            if (raw === 0) continue;
            const z = depths[extRow + i];
            if (z > maxPieceZ) maxPieceZ = z;
          }}
        }}

        if (maxPieceZ > 0.0) {{
          const backingZ = maxPieceZ * 1.03;
          const backPositions = new Float32Array(nVerts * 3);
          for (let ej = 0; ej < extH; ej++) {{
            const gj = ej - padY;
            const vNorm = gj / (gridH - 1);
            const v = vNorm * canvasH;
            const dy = -(v - cy) / f;
            const dstRow = ej * extW;
            for (let ei = 0; ei < extW; ei++) {{
              const gi = ei - padX;
              const uNorm = gi / (gridW - 1);
              const u = uNorm * canvasW;
              const dx = (u - cx) / f;
              const p3 = (dstRow + ei) * 3;
              backPositions[p3] = dx * backingZ;
              backPositions[p3 + 1] = dy * backingZ;
              backPositions[p3 + 2] = -backingZ;
            }}
          }}

          const backTempIndices = new Uint32Array(maxTris * 3);
          let backCount = 0;
          for (let j = 0; j < extH - 1; j++) {{
            const row0 = j * extW;
            const row1 = (j + 1) * extW;
            for (let i = 0; i < extW - 1; i++) {{
              const v00 = row0 + i;
              const v10 = v00 + 1;
              const v01 = row1 + i;
              const v11 = v01 + 1;
              if (!(opaqueExt[v00] || opaqueExt[v10] || opaqueExt[v01] || opaqueExt[v11])) {{
                continue;
              }}
              backTempIndices[backCount++] = v00;
              backTempIndices[backCount++] = v01;
              backTempIndices[backCount++] = v10;
              backTempIndices[backCount++] = v10;
              backTempIndices[backCount++] = v01;
              backTempIndices[backCount++] = v11;
            }}
          }}

          if (backCount > 0) {{
            const backGeom = new THREE.BufferGeometry();
            backGeom.setAttribute("position", new THREE.BufferAttribute(backPositions, 3));
            backGeom.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
            backGeom.setIndex(new THREE.BufferAttribute(backTempIndices.subarray(0, backCount), 1));

            const blurCanvas = buildAlphaWeightedBlurCanvas(colorImg, alphaImg, 0.015);
            const blurTex = makeTexture(blurCanvas, true, maxAniso);
            blurTex.wrapS = THREE.MirroredRepeatWrapping;
            blurTex.wrapT = THREE.MirroredRepeatWrapping;

            const backMat = new THREE.MeshBasicMaterial({{
              map: blurTex,
              alphaMap: alphaTex,
              alphaTest: 0.5,
              side: THREE.DoubleSide,
              depthTest: true,
              depthWrite: true,
            }});

            const backingMesh = new THREE.Mesh(backGeom, backMat);
            backingMesh.renderOrder = renderOrder;
            backingMesh.frustumCulled = false;

            const group = new THREE.Group();
            group.add(mesh);
            group.add(backingMesh);
            return group;
          }}
        }}
      }}

      return mesh;
    }}

    function buildSkyMesh(skyImg, tiles, maxAniso, motionCtx) {{
      const radius = PACK.far * 3.0;
      const canvasW = PACK.canvas_w;
      const canvasH = PACK.canvas_h;
      const cx = canvasW * 0.5;
      const cy = canvasH * 0.5;
      const f = PACK.f;

      const thetaHalf = Math.atan(cx / f);
      const thetaImgHalf = thetaHalf * tiles;
      const thetaSpanHalf = Math.min(Math.PI, Math.max(thetaImgHalf, degToRad(100)));
      const yHalf = (cy / f) * radius;
      const yTop = yHalf * 3.0;
      const yBot = -yHalf * 3.0;

      const segU = Math.max(64, Math.ceil((2.0 * thetaSpanHalf) / degToRad(3)));
      const segV = 24;
      const nVerts = (segU + 1) * (segV + 1);
      const positions = new Float32Array(nVerts * 3);
      const uvs = new Float32Array(nVerts * 2);

      for (let j = 0; j <= segV; j++) {{
        const vNorm = j / segV;
        const y = yTop + (yBot - yTop) * vNorm;
        const uvY = 2.0 - 3.0 * vNorm;
        for (let i = 0; i <= segU; i++) {{
          const uNorm = i / segU;
          const theta = -thetaSpanHalf + (2.0 * thetaSpanHalf) * uNorm;
          const uvX = 0.5 + theta / (2.0 * thetaImgHalf);
          const idx = j * (segU + 1) + i;
          const p3 = idx * 3;
          positions[p3] = radius * Math.sin(theta);
          positions[p3 + 1] = y;
          positions[p3 + 2] = -radius * Math.cos(theta);
          const p2 = idx * 2;
          uvs[p2] = uvX;
          uvs[p2 + 1] = uvY;
        }}
      }}

      const indices = new Uint32Array(segU * segV * 6);
      let ptr = 0;
      for (let j = 0; j < segV; j++) {{
        const r0 = j * (segU + 1);
        const r1 = (j + 1) * (segU + 1);
        for (let i = 0; i < segU; i++) {{
          const v00 = r0 + i;
          const v10 = r0 + i + 1;
          const v01 = r1 + i;
          const v11 = r1 + i + 1;
          indices[ptr++] = v00;
          indices[ptr++] = v01;
          indices[ptr++] = v10;
          indices[ptr++] = v10;
          indices[ptr++] = v01;
          indices[ptr++] = v11;
        }}
      }}

      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geom.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
      geom.setIndex(new THREE.BufferAttribute(indices, 1));

      const skyTex = makeTexture(skyImg, true, maxAniso);
      skyTex.wrapS = THREE.MirroredRepeatWrapping;
      skyTex.wrapT = THREE.MirroredRepeatWrapping;

      let mat;
      if (motionCtx && motionCtx.enabled && MOTION_CFG.sky_drift > 0) {{
        mat = new THREE.ShaderMaterial({{
          uniforms: {{
            uMap: {{ value: skyTex }},
            uTime: motionCtx.timeUniform,
            uMotionGain: motionCtx.gainUniform,
            uSkyDrift: {{ value: MOTION_CFG.sky_drift }},
            uTiles: {{ value: tiles }},
          }},
          vertexShader: SKY_VERTEX_SHADER,
          fragmentShader: SKY_FRAGMENT_SHADER,
          side: THREE.DoubleSide,
          depthTest: false,
          depthWrite: false,
          fog: false,
          toneMapped: false,
        }});
      }} else {{
        mat = new THREE.MeshBasicMaterial({{
          map: skyTex,
          side: THREE.DoubleSide,
          depthTest: false,
          depthWrite: false,
          fog: false,
          toneMapped: false,
        }});
      }}

      const mesh = new THREE.Mesh(geom, mat);
      mesh.renderOrder = 0;
      mesh.frustumCulled = false;
      return mesh;
    }}

    function computeCoverFovDeg(winW, winH) {{
      const [x0, y0, x1, y1] = PACK.photo_box;
      const cx = PACK.canvas_w * 0.5;
      const cy = PACK.canvas_h * 0.5;
      const halfW = Math.max(1.0, Math.min(cx - x0, x1 - cx));
      const halfH = Math.max(1.0, Math.min(cy - y0, y1 - cy));
      const aspect = Math.max(1e-6, winW / Math.max(1, winH));
      const tanHalfFov = Math.min(halfH, halfW / aspect) / PACK.f;
      return 2.0 * Math.atan(tanHalfFov) * (180.0 / Math.PI);
    }}

    async function main() {{
      let renderer;
      try {{
        renderer = new THREE.WebGLRenderer({{
          canvas,
          antialias: true,
          alpha: false,
          powerPreference: "high-performance",
        }});
      }} catch (err) {{
        showError("WebGL is not available in this browser.");
        return;
      }}

      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.toneMapping = THREE.NoToneMapping;
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      const maxAniso = renderer.capabilities.getMaxAnisotropy();

      const scene = new THREE.Scene();
      const bg = PACK.background;
      const bgScale = Math.max(bg[0], bg[1], bg[2]) > 1.0 ? 1.0 / 255.0 : 1.0;
      const fogColorSrgb = new THREE.Vector3(
        bg[0] * bgScale,
        bg[1] * bgScale,
        bg[2] * bgScale
      );
      scene.background = new THREE.Color().setRGB(
        fogColorSrgb.x,
        fogColorSrgb.y,
        fogColorSrgb.z,
        THREE.SRGBColorSpace
      );

      const skyRadius = PACK.far * 3.0;
      const skyCornerDist = Math.hypot(
        skyRadius,
        3.0 * ((PACK.canvas_h * 0.5) / PACK.f) * skyRadius
      );
      const nearPlane = Math.max(0.01, PACK.near * 0.1);
      const farPlane = Math.max(PACK.far * 10.0, PACK.pivot_z * 10.0, skyCornerDist * 2.0);
      const camera = new THREE.PerspectiveCamera(45, 1, nearPlane, farPlane);

      function updateProjection() {{
        const w = Math.max(1, window.innerWidth);
        const h = Math.max(1, window.innerHeight);
        renderer.setSize(w, h, false);
        camera.aspect = w / h;
        camera.fov = computeCoverFovDeg(w, h);
        camera.updateProjectionMatrix();
      }}
      updateProjection();
      window.addEventListener("resize", updateProjection);

      // Load all embedded images in parallel.
      const skyPromise = PACK.sky ? loadImage(PACK.sky.image) : Promise.resolve(null);
      const motionMaskPromise = PACK.motion_mask ? loadImage(PACK.motion_mask) : Promise.resolve(null);
      const layerPromises = PACK.layers.map(async (layer) => {{
        const [colorImg, alphaImg] = await Promise.all([
          loadImage(layer.color),
          loadImage(layer.alpha),
        ]);
        return {{ layer, colorImg, alphaImg }};
      }});

      const [skyImg, motionMaskImg, loadedLayers] = await Promise.all([
        skyPromise,
        motionMaskPromise,
        Promise.all(layerPromises),
      ]);

      let motionEnabled = false;
      if (hasAnyMotion) {{
        if (motionParam === "0" || motionParam === "false") {{
          motionEnabled = false;
        }} else if (motionParam === "1" || motionParam === "true") {{
          motionEnabled = true;
        }} else if (frozenTime !== null) {{
          motionEnabled = true;
        }} else {{
          motionEnabled = !prefersReducedMotion;
        }}
      }}

      const sharedTimeUniform = {{ value: frozenTime !== null ? frozenTime : 0.0 }};
      const sharedMotionGainUniform = {{ value: motionEnabled ? 1.0 : 0.0 }};
      let motionClockSec = sharedTimeUniform.value;

      const dummyMaskTex = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1);
      dummyMaskTex.needsUpdate = true;
      const motionMaskTex = motionMaskImg ? makeMaskTexture(motionMaskImg) : dummyMaskTex;

      const motionCtx = {{
        enabled: hasAnyMotion,
        hasMask: Boolean(motionMaskImg),
        motionMaskImg,
        motionMaskTex,
        fogColorSrgb,
        timeUniform: sharedTimeUniform,
        gainUniform: sharedMotionGainUniform,
      }};

      let skyMesh = null;
      if (skyImg && PACK.sky) {{
        skyMesh = buildSkyMesh(skyImg, PACK.sky.tiles, maxAniso, motionCtx);
        scene.add(skyMesh);
      }}

      // Draw far layers first (higher k = farther).
      loadedLayers.sort((a, b) => b.layer.k - a.layer.k);
      for (let i = 0; i < loadedLayers.length; i++) {{
        const item = loadedLayers[i];
        const isFarthest = i === 0;
        const mesh = buildLayerMesh(
          item.layer,
          item.colorImg,
          item.alphaImg,
          maxAniso,
          i + 1,
          isFarthest,
          motionCtx
        );
        scene.add(mesh);
      }}

      // OrbitControls around pivot (0, 0, -pivot_z).
      const pivotZ = PACK.pivot_z;
      const pivot = new THREE.Vector3(0, 0, -pivotZ);
      const reqOrbitDeg = CFG.orbitDeg;
      const reqUpDeg = CFG.upDeg;
      const reqDownDeg = CFG.downDeg;
      let orbitRad = degToRad(reqOrbitDeg);
      let upRad = degToRad(reqUpDeg);
      let downRad = degToRad(reqDownDeg);

      let zNear = Infinity;
      for (let i = 0; i < PACK.layers.length; i++) {{
        const zm = Number(PACK.layers[i].z_median);
        if (Number.isFinite(zm) && zm > 0 && zm < zNear) {{
          zNear = zm;
        }}
      }}
      if (!Number.isFinite(zNear)) {{
        const pn = Number(PACK.near);
        zNear = Number.isFinite(pn) && pn > 0 ? pn : 0;
      }}

      if (zNear > 0 && pivotZ > 0) {{
        const MAX_NEAR_PARALLAX_TAN = 0.12;
        const maxTravel = MAX_NEAR_PARALLAX_TAN * zNear;
        const capRad = Math.asin(Math.min(1, maxTravel / pivotZ));
        orbitRad = Math.min(orbitRad, capRad);
        upRad = Math.min(upRad, capRad);
        downRad = Math.min(downRad, capRad);
        CFG.orbitDeg = orbitRad * (180 / Math.PI);
        CFG.upDeg = upRad * (180 / Math.PI);
        CFG.downDeg = downRad * (180 / Math.PI);
      }}

      console.log(
        "[relief-viewer] near-parallax cap: zNear=" + zNear.toFixed(3) +
        " pivotZ=" + pivotZ.toFixed(3) +
        " orbit=" + reqOrbitDeg.toFixed(2) + "->" + CFG.orbitDeg.toFixed(2) + "deg" +
        " up=" + reqUpDeg.toFixed(2) + "->" + CFG.upDeg.toFixed(2) + "deg" +
        " down=" + reqDownDeg.toFixed(2) + "->" + CFG.downDeg.toFixed(2) + "deg"
      );

      const photoPolar = Math.PI * 0.5;

      camera.position.set(0, 0, 0);
      camera.up.set(0, 1, 0);

      const controls = new OrbitControls(camera, canvas);
      controls.target.copy(pivot);
      controls.enablePan = false;
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.rotateSpeed = 0.35;
      controls.zoomSpeed = 0.3;
      controls.minAzimuthAngle = -orbitRad;
      controls.maxAzimuthAngle = orbitRad;
      controls.minPolarAngle = Math.max(0.001, photoPolar - upRad);
      controls.maxPolarAngle = Math.min(Math.PI - 0.001, photoPolar + downRad);
      controls.minDistance = zNear > 0
        ? Math.max(pivotZ * 0.85, pivotZ - 0.3 * zNear)
        : pivotZ * 0.85;
      controls.maxDistance = pivotZ * 1.1;

      const _spherical = new THREE.Spherical();
      const _offset = new THREE.Vector3();

      function setCameraSpherical(r, phi, theta) {{
        _spherical.set(r, phi, theta);
        _offset.setFromSpherical(_spherical);
        camera.position.copy(controls.target).add(_offset);
      }}

      function updateSky() {{
        if (!skyMesh) return;
        const az = controls.getAzimuthalAngle();
        const el = photoPolar - controls.getPolarAngle();
        skyMesh.position.copy(camera.position);
        skyMesh.rotation.set(-el * SKY_FOLLOW, az * SKY_FOLLOW, 0, "YXZ");
      }}

      function presetAngles(name) {{
        switch (name) {{
          case "photo":
            return {{ theta: 0, phi: photoPolar, r: pivotZ }};
          case "left":
            return {{ theta: -orbitRad, phi: photoPolar, r: pivotZ }};
          case "right":
            return {{ theta: orbitRad, phi: photoPolar, r: pivotZ }};
          case "halfleft":
            return {{ theta: -orbitRad * 0.5, phi: photoPolar, r: pivotZ }};
          case "halfright":
            return {{ theta: orbitRad * 0.5, phi: photoPolar, r: pivotZ }};
          case "high":
            return {{ theta: 0, phi: Math.max(0.001, photoPolar - upRad), r: pivotZ }};
          default:
            return null;
        }}
      }}

      if (viewParam !== null) {{
        const p = presetAngles(viewParam);
        if (p) {{
          setCameraSpherical(p.r, p.phi, p.theta);
        }}
      }}

      controls.enableDamping = false;
      controls.update();
      controls.enableDamping = true;
      updateSky();

      let transition = null;
      controls.addEventListener("start", () => {{
        transition = null;
      }});

      function syncMotionButton() {{
        motionBtn.classList.toggle("active", motionEnabled);
      }}
      syncMotionButton();

      function startPresetMove(name) {{
        const dest = presetAngles(name);
        if (!dest) return;
        _offset.copy(camera.position).sub(controls.target);
        _spherical.setFromVector3(_offset);
        transition = {{
          startSec: performance.now() * 0.001,
          duration: 0.8,
          fromR: _spherical.radius,
          fromPhi: _spherical.phi,
          fromTheta: _spherical.theta,
          toR: dest.r,
          toPhi: dest.phi,
          toTheta: dest.theta,
        }};
      }}

      controlsEl.addEventListener("click", (e) => {{
        const btn = e.target.closest("button[data-action]");
        if (!btn) return;
        const action = btn.dataset.action;
        if (action === "motion") {{
          motionEnabled = !motionEnabled;
          syncMotionButton();
        }} else {{
          startPresetMove(action);
        }}
      }});

      window.addEventListener("keydown", (e) => {{
        if (e.ctrlKey || e.metaKey || e.altKey) return;
        if (e.key === "h" || e.key === "H") {{
          controlsEl.classList.toggle("hidden");
        }}
      }});

      // Render loop.
      let lastFrameSec = performance.now() * 0.001;
      let renderedFrames = 0;

      function animate(nowMs) {{
        requestAnimationFrame(animate);
        const nowSec = nowMs * 0.001;
        const dt = clamp(nowSec - lastFrameSec, 0.0, 0.1);
        lastFrameSec = nowSec;

        if (hasAnyMotion) {{
          if (frozenTime !== null) {{
            sharedTimeUniform.value = frozenTime;
            sharedMotionGainUniform.value = motionEnabled ? 1.0 : 0.0;
          }} else {{
            const targetGain = motionEnabled ? 1.0 : 0.0;
            const gainDamp = 1.0 - Math.exp(-8.0 * dt);
            sharedMotionGainUniform.value +=
              (targetGain - sharedMotionGainUniform.value) * gainDamp;
            if (motionEnabled || sharedMotionGainUniform.value > 1e-4) {{
              motionClockSec += dt;
              sharedTimeUniform.value = motionClockSec;
            }}
          }}
        }}

        if (transition) {{
          const t = clamp((nowSec - transition.startSec) / transition.duration, 0, 1);
          const ease = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
          const r = transition.fromR + (transition.toR - transition.fromR) * ease;
          const phi = transition.fromPhi + (transition.toPhi - transition.fromPhi) * ease;
          const theta = transition.fromTheta + (transition.toTheta - transition.fromTheta) * ease;
          setCameraSpherical(r, phi, theta);
          controls.enableDamping = false;
          controls.update();
          controls.enableDamping = true;
          if (t >= 1) {{
            transition = null;
          }}
        }} else {{
          controls.update();
        }}

        updateSky();
        renderer.render(scene, camera);

        if (!window.__ready) {{
          renderedFrames += 1;
          if (renderedFrames >= 2) {{
            statusEl.style.display = "none";
            window.__ready = true;
          }}
        }}
      }}

      requestAnimationFrame(animate);
    }}

    main().catch((err) => {{
      console.error(err);
      showError("Failed to initialize viewer: " + (err && err.message ? err.message : String(err)));
    }});
  </script>
</body>
</html>
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a self-contained HTML relief-layer viewer from a pack directory."
    )
    parser.add_argument("pack_dir", type=Path, help="Directory containing pack.json and assets")
    parser.add_argument("out_html", type=Path, help="Output self-contained HTML file path")
    parser.add_argument(
        "--orbit-deg",
        type=float,
        default=35.0,
        help="Horizontal azimuth limit in degrees (default: 35)",
    )
    parser.add_argument(
        "--up-deg",
        type=float,
        default=12.0,
        help="Upper elevation limit in degrees (default: 12)",
    )
    parser.add_argument(
        "--down-deg",
        type=float,
        default=4.0,
        help="Lower elevation limit in degrees (default: 4)",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Relief Viewer",
        help="HTML page title (default: 'Relief Viewer')",
    )
    parser.add_argument(
        "--motion",
        type=str,
        default=None,
        help=(
            'JSON object of motion strengths in 0..1: '
            '{"sky_drift":0..1,"fog_drift":0..1,"sway":0..1,"water":0..1}'
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    pack_dir: Path = args.pack_dir
    out_html: Path = args.out_html
    motion = parse_motion_arg(args.motion)

    print(f"Loading pack from {pack_dir} ...")
    payload = load_pack_payload(pack_dir)
    n_layers = len(payload["layers"])
    has_sky = payload["sky"] is not None
    has_motion_mask = payload["motion_mask"] is not None
    print(
        f"Embedded {n_layers} layer(s), sky={'yes' if has_sky else 'no'}, "
        f"motion_mask={'yes' if has_motion_mask else 'no'}, "
        f"grid={payload['grid_w']}x{payload['grid_h']}"
    )
    if any(v > 0.0 for v in motion.values()):
        motion_desc = ", ".join(f"{k}={motion[k]:.2f}" for k in MOTION_KEYS)
        print(f"Motion enabled: {motion_desc}")

    page_html = build_html(
        payload=payload,
        orbit_deg=args.orbit_deg,
        up_deg=args.up_deg,
        down_deg=args.down_deg,
        title=args.title,
        motion=motion,
    )

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_bytes = page_html.encode("utf-8")
    out_html.write_bytes(out_bytes)
    size_mb = len(out_bytes) / (1024.0 * 1024.0)
    print(f"Wrote {out_html} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
