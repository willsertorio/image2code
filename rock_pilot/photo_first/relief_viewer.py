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
    }


def build_html(
    payload: dict[str, Any],
    orbit_deg: float,
    up_deg: float,
    down_deg: float,
    title: str,
) -> str:
    config = {
        "orbitDeg": float(orbit_deg),
        "upDeg": float(up_deg),
        "downDeg": float(down_deg),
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
</head>
<body>
  <canvas id="viewport"></canvas>
  <div id="status">Loading...</div>
  <div id="controls">
    <button type="button" data-action="photo">Photo</button>
    <button type="button" data-action="left">Left</button>
    <button type="button" data-action="right">Right</button>
    <button type="button" data-action="high">High</button>
    <button type="button" data-action="sway" id="btn-sway">Sway</button>
  </div>

  <script id="pack-data" type="application/json">{pack_json}</script>
  <script id="viewer-config" type="application/json">{config_json}</script>

  <script type="module">
    import * as THREE from "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js";

    window.__ready = false;

    const SKY_FOLLOW = 0.8;

    const statusEl = document.getElementById("status");
    const controlsEl = document.getElementById("controls");
    const swayBtn = document.getElementById("btn-sway");
    const canvas = document.getElementById("viewport");

    const PACK = JSON.parse(document.getElementById("pack-data").textContent);
    const CFG = JSON.parse(document.getElementById("viewer-config").textContent);

    const params = new URLSearchParams(window.location.search);
    const viewParam = params.has("view") ? params.get("view").trim().toLowerCase() : null;
    if (params.get("ui") === "0") {{
      controlsEl.classList.add("hidden");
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

    function buildNearBoundaryMask(alphaImg, gridW, gridH) {{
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

      const nearBoundary = new Uint8Array(gridW * gridH);
      for (let j = 0; j < gridH; j++) {{
        const j0 = Math.max(0, j - 1);
        const j1 = Math.min(gridH - 1, j + 1);
        for (let i = 0; i < gridW; i++) {{
          const i0 = Math.max(0, i - 1);
          const i1 = Math.min(gridW - 1, i + 1);
          let hasNonOpaque = 0;
          for (let jj = j0; jj <= j1 && !hasNonOpaque; jj++) {{
            const row = jj * gridW;
            for (let ii = i0; ii <= i1; ii++) {{
              if (opaque[row + ii] === 0) {{
                hasNonOpaque = 1;
                break;
              }}
            }}
          }}
          nearBoundary[j * gridW + i] = hasNonOpaque;
        }}
      }}
      return nearBoundary;
    }}

    function buildLayerMesh(layer, colorImg, alphaImg, maxAniso, renderOrder) {{
      const gridW = PACK.grid_w;
      const gridH = PACK.grid_h;
      const canvasW = PACK.canvas_w;
      const canvasH = PACK.canvas_h;
      const cx = canvasW * 0.5;
      const cy = canvasH * 0.5;
      const f = PACK.f;
      const invMax = PACK.inv_max;
      const farFallback = PACK.far * 1.5;

      const depthBytes = decodeBase64ToBytes(layer.depth);
      const depthView = new DataView(depthBytes.buffer, depthBytes.byteOffset, depthBytes.byteLength);

      const nVerts = gridW * gridH;
      const positions = new Float32Array(nVerts * 3);
      const uvs = new Float32Array(nVerts * 2);
      const depths = new Float32Array(nVerts);

      for (let j = 0; j < gridH; j++) {{
        const vNorm = j / (gridH - 1);
        const v = vNorm * canvasH;
        const dy = -(v - cy) / f;
        const uvY = 1.0 - vNorm;
        for (let i = 0; i < gridW; i++) {{
          const idx = j * gridW + i;
          const uNorm = i / (gridW - 1);
          const u = uNorm * canvasW;
          const dx = (u - cx) / f;

          const raw = depthView.getUint16(idx * 2, true);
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

      const nearBoundary = buildNearBoundaryMask(alphaImg, gridW, gridH);
      const maxTris = (gridW - 1) * (gridH - 1) * 2;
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

      for (let j = 0; j < gridH - 1; j++) {{
        const row0 = j * gridW;
        const row1 = (j + 1) * gridW;
        for (let i = 0; i < gridW - 1; i++) {{
          const v00 = row0 + i;
          const v10 = row0 + i + 1;
          const v01 = row1 + i;
          const v11 = row1 + i + 1;
          tryPushTri(v00, v01, v10);
          tryPushTri(v10, v01, v11);
        }}
      }}

      const indices = tempIndices.subarray(0, outCount);
      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geom.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
      geom.setIndex(new THREE.BufferAttribute(indices, 1));

      const colorTex = makeTexture(colorImg, true, maxAniso);
      const alphaTex = makeTexture(alphaImg, false, maxAniso);

      const mat = new THREE.MeshBasicMaterial({{
        map: colorTex,
        alphaMap: alphaTex,
        alphaTest: 0.5,
        side: THREE.DoubleSide,
        depthTest: true,
        depthWrite: true,
      }});

      const mesh = new THREE.Mesh(geom, mat);
      mesh.renderOrder = renderOrder;
      mesh.frustumCulled = false;
      return mesh;
    }}

    function buildSkyMesh(skyImg, tiles, maxAniso) {{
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
      const mat = new THREE.MeshBasicMaterial({{
        map: skyTex,
        side: THREE.DoubleSide,
        depthTest: false,
        depthWrite: false,
        fog: false,
        toneMapped: false,
      }});

      const mesh = new THREE.Mesh(geom, mat);
      mesh.renderOrder = 0;
      mesh.frustumCulled = false;
      return mesh;
    }}

    function computeContainFovDeg(winW, winH) {{
      const [x0, y0, x1, y1] = PACK.photo_box;
      const cx = PACK.canvas_w * 0.5;
      const cy = PACK.canvas_h * 0.5;
      const halfW = Math.max(cx - x0, x1 - cx);
      const halfH = Math.max(cy - y0, y1 - cy);
      const aspect = Math.max(1e-6, winW / Math.max(1, winH));
      const tanHalfFov = Math.max(halfH, halfW / aspect) / PACK.f;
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
      scene.background = new THREE.Color().setRGB(
        bg[0] * bgScale,
        bg[1] * bgScale,
        bg[2] * bgScale,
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

      let baseFovDeg = 45;
      let currFovFactor = 1.0;

      function updateProjection() {{
        const w = Math.max(1, window.innerWidth);
        const h = Math.max(1, window.innerHeight);
        renderer.setSize(w, h, false);
        camera.aspect = w / h;
        baseFovDeg = computeContainFovDeg(w, h);
        camera.fov = baseFovDeg * currFovFactor;
        camera.updateProjectionMatrix();
      }}
      updateProjection();
      window.addEventListener("resize", updateProjection);

      // Load all embedded images in parallel.
      const skyPromise = PACK.sky ? loadImage(PACK.sky.image) : Promise.resolve(null);
      const layerPromises = PACK.layers.map(async (layer) => {{
        const [colorImg, alphaImg] = await Promise.all([
          loadImage(layer.color),
          loadImage(layer.alpha),
        ]);
        return {{ layer, colorImg, alphaImg }};
      }});

      const [skyImg, loadedLayers] = await Promise.all([
        skyPromise,
        Promise.all(layerPromises),
      ]);

      let skyMesh = null;
      if (skyImg && PACK.sky) {{
        skyMesh = buildSkyMesh(skyImg, PACK.sky.tiles, maxAniso);
        scene.add(skyMesh);
      }}

      // Draw far layers first (higher k = farther).
      loadedLayers.sort((a, b) => b.layer.k - a.layer.k);
      for (let i = 0; i < loadedLayers.length; i++) {{
        const item = loadedLayers[i];
        const mesh = buildLayerMesh(item.layer, item.colorImg, item.alphaImg, maxAniso, i + 1);
        scene.add(mesh);
      }}

      // Orbit state around pivot (0, 0, -pivot_z).
      const pivotZ = PACK.pivot_z;
      const pivot = new THREE.Vector3(0, 0, -pivotZ);
      const orbitRad = degToRad(CFG.orbitDeg);
      const upRad = degToRad(CFG.upDeg);
      const downRad = degToRad(CFG.downDeg);
      const minR = pivotZ * 0.7;
      const maxR = pivotZ * 1.25;

      let currAz = 0;
      let currEl = 0;
      let currR = pivotZ;
      let targetAz = 0;
      let targetEl = 0;
      let targetR = pivotZ;

      let swayEnabled = viewParam === null;
      let swayActive = false;
      let swayPhase = 0;
      const swayAmp = orbitRad * 0.6;
      const swayPeakSpeed = degToRad(3.5);
      const swayOmega = swayAmp > 1e-4 ? swayPeakSpeed / swayAmp : 0;

      let lastInputSec = performance.now() * 0.001;
      let transition = null;

      function syncSwayButton() {{
        swayBtn.classList.toggle("active", swayEnabled);
      }}
      syncSwayButton();

      function presetAngles(name) {{
        switch (name) {{
          case "photo":
            return {{ az: 0, el: 0, r: pivotZ }};
          case "left":
            return {{ az: -orbitRad, el: 0, r: pivotZ }};
          case "right":
            return {{ az: orbitRad, el: 0, r: pivotZ }};
          case "halfleft":
            return {{ az: -orbitRad * 0.5, el: 0, r: pivotZ }};
          case "halfright":
            return {{ az: orbitRad * 0.5, el: 0, r: pivotZ }};
          case "high":
            return {{ az: 0, el: upRad, r: pivotZ }};
          default:
            return null;
        }}
      }}

      if (viewParam !== null) {{
        const p = presetAngles(viewParam);
        if (p) {{
          currAz = targetAz = p.az;
          currEl = targetEl = p.el;
          currR = targetR = p.r;
        }}
      }}

      function applyCamera() {{
        const rHoriz = currR * Math.cos(currEl);
        camera.position.set(
          rHoriz * Math.sin(currAz),
          currR * Math.sin(currEl),
          -pivotZ + rHoriz * Math.cos(currAz)
        );
        camera.up.set(0, 1, 0);
        camera.lookAt(pivot);
        if (skyMesh) {{
          skyMesh.position.copy(camera.position);
          skyMesh.rotation.set(-currEl * SKY_FOLLOW, currAz * SKY_FOLLOW, 0, "YXZ");
        }}
        const azFrac = orbitRad > 1e-6 ? Math.abs(currAz) / orbitRad : 0;
        const elFrac = upRad > 1e-6 ? currEl / upRad : 0;
        const t = clamp(Math.max(azFrac, elFrac, 0), 0, 1);
        currFovFactor = 1.0 - 0.22 * t;
        const nextFov = baseFovDeg * currFovFactor;
        if (Math.abs(camera.fov - nextFov) > 1e-4) {{
          camera.fov = nextFov;
          camera.updateProjectionMatrix();
        }}
      }}
      applyCamera();

      function markInput() {{
        lastInputSec = performance.now() * 0.001;
        swayActive = false;
      }}

      function startPresetMove(name) {{
        const dest = presetAngles(name);
        if (!dest) return;
        markInput();
        transition = {{
          startSec: performance.now() * 0.001,
          duration: 0.8,
          fromAz: currAz,
          fromEl: currEl,
          fromR: currR,
          toAz: dest.az,
          toEl: dest.el,
          toR: dest.r,
        }};
      }}

      controlsEl.addEventListener("click", (e) => {{
        const btn = e.target.closest("button[data-action]");
        if (!btn) return;
        const action = btn.dataset.action;
        if (action === "sway") {{
          swayEnabled = !swayEnabled;
          syncSwayButton();
          transition = null;
          if (swayEnabled) {{
            swayActive = true;
            if (swayAmp > 1e-4) {{
              swayPhase = Math.asin(clamp(currAz / swayAmp, -1, 1));
            }}
            lastInputSec = -999;
          }} else {{
            swayActive = false;
            targetAz = currAz;
          }}
        }} else {{
          startPresetMove(action);
        }}
      }});

      // Pointer drag (mouse + one-finger touch) and two-finger pinch zoom.
      const pointers = new Map();
      let prevPinchDist = null;

      function getPinchDist() {{
        const pts = Array.from(pointers.values());
        if (pts.length < 2) return null;
        const dx = pts[0].x - pts[1].x;
        const dy = pts[0].y - pts[1].y;
        return Math.hypot(dx, dy);
      }}

      canvas.addEventListener("pointerdown", (e) => {{
        canvas.setPointerCapture(e.pointerId);
        pointers.set(e.pointerId, {{ x: e.clientX, y: e.clientY }});
        transition = null;
        markInput();
        if (pointers.size === 2) {{
          prevPinchDist = getPinchDist();
        }}
      }});

      canvas.addEventListener("pointermove", (e) => {{
        const prev = pointers.get(e.pointerId);
        if (!prev) return;
        const dx = e.clientX - prev.x;
        const dy = e.clientY - prev.y;
        prev.x = e.clientX;
        prev.y = e.clientY;
        transition = null;
        markInput();

        if (pointers.size === 1) {{
          const scale = Math.min(window.innerWidth, window.innerHeight) || 800;
          const sens = 1.6 / scale;
          targetAz = clamp(targetAz - dx * sens, -orbitRad, orbitRad);
          targetEl = clamp(targetEl + dy * sens, -downRad, upRad);
        }} else if (pointers.size === 2) {{
          const dist = getPinchDist();
          if (prevPinchDist && dist && dist > 1) {{
            targetR = clamp(targetR * (prevPinchDist / dist), minR, maxR);
          }}
          prevPinchDist = dist;
        }}
      }});

      function releasePointer(e) {{
        pointers.delete(e.pointerId);
        if (pointers.size < 2) {{
          prevPinchDist = null;
        }}
      }}
      canvas.addEventListener("pointerup", releasePointer);
      canvas.addEventListener("pointercancel", releasePointer);

      canvas.addEventListener("wheel", (e) => {{
        e.preventDefault();
        transition = null;
        markInput();
        const factor = Math.exp(e.deltaY * 0.001);
        targetR = clamp(targetR * factor, minR, maxR);
      }}, {{ passive: false }});

      // Render loop.
      let lastFrameSec = performance.now() * 0.001;
      let renderedFrames = 0;

      function animate(nowMs) {{
        requestAnimationFrame(animate);
        const nowSec = nowMs * 0.001;
        const dt = clamp(nowSec - lastFrameSec, 0.0, 0.1);
        lastFrameSec = nowSec;

        if (transition) {{
          const t = clamp((nowSec - transition.startSec) / transition.duration, 0, 1);
          const ease = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
          currAz = transition.fromAz + (transition.toAz - transition.fromAz) * ease;
          currEl = transition.fromEl + (transition.toEl - transition.fromEl) * ease;
          currR = transition.fromR + (transition.toR - transition.fromR) * ease;
          targetAz = currAz;
          targetEl = currEl;
          targetR = currR;
          if (t >= 1) {{
            transition = null;
            lastInputSec = nowSec;
          }}
        }} else {{
          if (swayEnabled && pointers.size === 0 && (nowSec - lastInputSec) >= 4.0) {{
            if (!swayActive) {{
              swayActive = true;
              if (swayAmp > 1e-4) {{
                swayPhase = Math.asin(clamp(currAz / swayAmp, -1, 1));
              }}
            }}
            swayPhase += swayOmega * dt;
            targetAz = swayAmp * Math.sin(swayPhase);
          }}

          const damp = 1.0 - Math.exp(-10.0 * dt);
          currAz += (targetAz - currAz) * damp;
          currEl += (targetEl - currEl) * damp;
          currR += (targetR - currR) * damp;
        }}

        applyCamera();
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    pack_dir: Path = args.pack_dir
    out_html: Path = args.out_html

    print(f"Loading pack from {pack_dir} ...")
    payload = load_pack_payload(pack_dir)
    n_layers = len(payload["layers"])
    has_sky = payload["sky"] is not None
    print(
        f"Embedded {n_layers} layer(s), sky={'yes' if has_sky else 'no'}, "
        f"grid={payload['grid_w']}x{payload['grid_h']}"
    )

    page_html = build_html(
        payload=payload,
        orbit_deg=args.orbit_deg,
        up_deg=args.up_deg,
        down_deg=args.down_deg,
        title=args.title,
    )

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_bytes = page_html.encode("utf-8")
    out_html.write_bytes(out_bytes)
    size_mb = len(out_bytes) / (1024.0 * 1024.0)
    print(f"Wrote {out_html} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
