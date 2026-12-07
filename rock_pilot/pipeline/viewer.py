#!/usr/bin/env python3
"""Build a self-contained Three.js HTML viewer for a generated 3D rock."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """Convert sRGB values in [0, 1] to linear RGB."""
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def gaussian_blur_fft(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Exact 2D isotropic Gaussian blur on float32 array using numpy FFT."""
    if sigma <= 0.0:
        return arr.astype(np.float32, copy=True)

    h, w = arr.shape
    pad = min(int(math.ceil(3.0 * sigma)), min(h, w) - 1)
    if pad > 0:
        padded = np.pad(arr.astype(np.float32), pad, mode="reflect")
    else:
        padded = arr.astype(np.float32, copy=False)

    hp, wp = padded.shape
    fy = np.fft.fftfreq(hp)[:, None]
    fx = np.fft.rfftfreq(wp)[None, :]
    kernel_f = np.exp(-2.0 * (math.pi * sigma) ** 2 * (fy * fy + fx * fx))
    blurred = np.fft.irfft2(np.fft.rfft2(padded) * kernel_f, s=(hp, wp))
    if pad > 0:
        blurred = blurred[pad : pad + h, pad : pad + w]
    return blurred.astype(np.float32, copy=False)


def build_normal_map(height: np.ndarray, pixel_size: float, out_size: int = 2048) -> bytes:
    """Compute world-space normal map in three.js axes (x, z, -y) from heightfield."""
    dh_drow, dh_dcol = np.gradient(height.astype(np.float32), pixel_size)

    # Blender (x=east, y=north, z=up) -> three.js (x=east, y=up, z=south)
    # row increases southward (+Z in three.js), col increases eastward (+X in three.js)
    nx = -dh_dcol
    ny = np.ones_like(height, dtype=np.float32)
    nz = -dh_drow

    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    rgb = np.empty((height.shape[0], height.shape[1], 3), dtype=np.uint8)
    rgb[..., 0] = np.clip(np.rint((nx * 0.5 + 0.5) * 255.0), 0.0, 255.0).astype(np.uint8)
    rgb[..., 1] = np.clip(np.rint((ny * 0.5 + 0.5) * 255.0), 0.0, 255.0).astype(np.uint8)
    rgb[..., 2] = np.clip(np.rint((nz * 0.5 + 0.5) * 255.0), 0.0, 255.0).astype(np.uint8)

    img = Image.fromarray(rgb, mode="RGB")
    if img.size != (out_size, out_size):
        img = img.resize((out_size, out_size), Image.Resampling.BILINEAR)

    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


def build_cavity_map(
    height: np.ndarray,
    joints_img: Image.Image,
    mask_img: Image.Image,
    size_m: float,
    out_size: int = 1024,
) -> bytes:
    """Compute AO-like cavity map from heightfield minus 0.5 m Gaussian blur + joints."""
    h_img = Image.fromarray(height.astype(np.float32), mode="F")
    if h_img.size != (out_size, out_size):
        h_img = h_img.resize((out_size, out_size), Image.Resampling.BILINEAR)
    h_small = np.asarray(h_img, dtype=np.float32)

    sigma_px = 0.5 / (size_m / float(out_size))
    h_blur = gaussian_blur_fft(h_small, sigma_px)
    diff = h_small - h_blur

    # Negative diff = hollow/crevice; map to darker cavity while keeping flats/ridges near 1.0
    cavity_h = np.exp(np.minimum(diff, 0.0) / 0.25)
    cavity_h = np.clip(cavity_h, 0.12, 1.0)

    j_gray = joints_img.convert("L")
    if j_gray.size != (out_size, out_size):
        j_gray = j_gray.resize((out_size, out_size), Image.Resampling.BILINEAR)
    joints = np.asarray(j_gray, dtype=np.float32) / 255.0

    m_gray = mask_img.convert("L")
    if m_gray.size != (out_size, out_size):
        m_gray = m_gray.resize((out_size, out_size), Image.Resampling.BILINEAR)
    mask = np.asarray(m_gray, dtype=np.float32) / 255.0

    cavity = cavity_h * (1.0 - 0.65 * joints)
    # Keep outside-mask padding neutral so shoreline edges don't bleed artifacts
    cavity = cavity * mask + (1.0 - mask) * np.minimum(cavity_h, 0.85)
    cavity_u8 = np.clip(np.rint(cavity * 255.0), 0.0, 255.0).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(cavity_u8, mode="L").save(buf, format="JPEG", quality=86, subsampling=0)
    return buf.getvalue()


def build_detail_texture(detail_img: Image.Image, out_size: int = 1024) -> tuple[bytes, list[float]]:
    """Resize detail image to 1024 JPEG and compute its linear mean RGB."""
    rgb_img = detail_img.convert("RGB")
    if rgb_img.size != (out_size, out_size):
        rgb_img = rgb_img.resize((out_size, out_size), Image.Resampling.LANCZOS)

    arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
    lin = srgb_to_linear(arr)
    mean_lin = np.maximum(lin.mean(axis=(0, 1)), 1e-4)

    buf = io.BytesIO()
    rgb_img.save(buf, format="JPEG", quality=86)
    return buf.getvalue(), [float(mean_lin[0]), float(mean_lin[1]), float(mean_lin[2])]


def build_graded_albedo(albedo_img: Image.Image, max_size: int = 2048, quality: int = 90) -> bytes:
    """Encode graded albedo image as JPEG (quality 90, at most 2048 on longest side)."""
    rgb_img = albedo_img.convert("RGB")
    w, h = rgb_img.size
    longest = max(w, h)
    if longest > max_size:
        scale = max_size / float(longest)
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        rgb_img = rgb_img.resize(new_size, Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    rgb_img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def build_compare_photo(
    photo_img: Image.Image, target_width: int = 960, quality: int = 85
) -> tuple[bytes, float]:
    """Encode reference photograph as JPEG (at most 960 wide) and return (bytes, aspect)."""
    rgb_img = photo_img.convert("RGB")
    w, h = rgb_img.size
    aspect = float(w) / float(max(h, 1))
    if w > target_width:
        new_h = max(1, int(round(h * (target_width / float(w)))))
        rgb_img = rgb_img.resize((target_width, new_h), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    rgb_img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue(), aspect


def world_to_three(
    pt_world: list[float] | tuple[float, float, float],
    tile_center_xy: tuple[float, float],
) -> list[float]:
    """Convert world (x, y, z) shifted by tile centre into three.js (x, z, -y)."""
    cx, cy = tile_center_xy
    wx, wy, wz = float(pt_world[0]), float(pt_world[1]), float(pt_world[2])
    return [wx - cx, wz, -(wy - cy)]


def find_lighthouse_spot(
    height: np.ndarray,
    mask_img: Image.Image,
    size_m: float,
    blur_m: float = 3.0,
    min_edge_dist_m: float = 12.0,
) -> dict[str, float]:
    """Find the broadest high area of the rock (>= min_edge_dist_m from outline)."""
    h, w = height.shape
    pixel_size_x = size_m / float(w)
    pixel_size_y = size_m / float(h)
    pixel_size = 0.5 * (pixel_size_x + pixel_size_y)

    m_gray = mask_img.convert("L")
    if m_gray.size != (w, h):
        m_gray = m_gray.resize((w, h), Image.Resampling.BILINEAR)
    mask_bool = np.asarray(m_gray, dtype=np.uint8) >= 128

    # Pad with 1-px False border so image edges count as outline too
    padded_mask = np.pad(mask_bool, 1, mode="constant", constant_values=False)
    dist_m = distance_transform_edt(padded_mask)[1:-1, 1:-1] * pixel_size

    sigma_px = blur_m / pixel_size
    h_blur = gaussian_blur_fft(height, sigma_px)

    valid = dist_m >= min_edge_dist_m
    if not np.any(valid):
        max_d = float(dist_m.max())
        if max_d > 0.0:
            valid = dist_m >= (0.7 * max_d)
            print(
                f"Warning: max distance from outline is {max_d:.2f} m (< {min_edge_dist_m:.1f} m); "
                f"falling back to >= {0.7 * max_d:.2f} m"
            )
        else:
            valid = np.ones((h, w), dtype=bool)
            print("Warning: empty mask; falling back to full heightfield for lighthouse spot")

    scores = np.where(valid, h_blur, -np.inf)
    best_idx = int(np.argmax(scores))
    best_r, best_c = divmod(best_idx, w)

    # Three.js coordinates: +X east (col), +Z south (row), +Y up (height)
    lh_x = ((best_c + 0.5) / float(w) - 0.5) * size_m
    lh_z = ((best_r + 0.5) / float(h) - 0.5) * size_m
    lh_y = float(height[best_r, best_c])
    lh_blur_y = float(h_blur[best_r, best_c])
    lh_edge_dist = float(dist_m[best_r, best_c])

    return {
        "x": float(lh_x),
        "y": lh_y,
        "z": float(lh_z),
        "blur_y": lh_blur_y,
        "edge_dist_m": lh_edge_dist,
        "row": int(best_r),
        "col": int(best_c),
    }


def fmt_size(n_bytes: int) -> str:
    if n_bytes >= 1024 * 1024:
        return f"{n_bytes / (1024 * 1024):.2f} MB ({n_bytes:,} B)"
    return f"{n_bytes / 1024:.1f} KB ({n_bytes:,} B)"


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Rock Viewer</title>
<style>
  html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: #20242c;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  canvas {
    display: block;
    width: 100%;
    height: 100%;
  }
  #compare-overlay {
    position: fixed;
    top: 0;
    left: 50%;
    transform: translateX(-50%);
    height: 100%;
    width: auto;
    opacity: 0.5;
    pointer-events: none;
    z-index: 5;
    display: none;
  }
  #ui {
    position: fixed;
    top: 12px;
    left: 12px;
    z-index: 10;
    background: rgba(20, 22, 26, 0.72);
    color: #f0f2f5;
    padding: 8px 10px;
    border-radius: 6px;
    font-size: 12px;
    line-height: 1.4;
    backdrop-filter: blur(4px);
    -webkit-backdrop-filter: blur(4px);
    user-select: none;
  }
  #ui .row {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    align-items: center;
  }
  #ui .row + .row {
    margin-top: 6px;
  }
  #ui button {
    appearance: none;
    border: 1px solid rgba(255, 255, 255, 0.22);
    background: rgba(255, 255, 255, 0.1);
    color: #f4f6f8;
    padding: 4px 8px;
    border-radius: 4px;
    font: inherit;
    cursor: pointer;
  }
  #ui button:hover {
    background: rgba(255, 255, 255, 0.22);
  }
  #ui button.active {
    background: rgba(255, 226, 192, 0.28);
    border-color: rgba(255, 226, 192, 0.65);
  }
  #ui label {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    margin-left: 4px;
    cursor: pointer;
  }
  #stats {
    color: rgba(240, 242, 245, 0.8);
    font-variant-numeric: tabular-nums;
    font-size: 11px;
  }
</style>
<script type="importmap">
{
  "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
  }
}
</script>
</head>
<body>
<img id="compare-overlay" alt="Reference photograph">
<div id="ui">
  <div class="row">
    <button id="btn-photo" type="button" class="active">Photo</button>
    <button id="btn-far" type="button">Far</button>
    <button id="btn-drone" type="button">Drone</button>
    <button id="btn-standing" type="button">Standing</button>
    <button id="btn-top" type="button">Top</button>
    <label><input id="chk-clay" type="checkbox">Clay</label>
    <label id="lbl-compare" style="display:none"><input id="chk-compare" type="checkbox">Compare</label>
  </div>
  <div class="row">
    <span id="stats">Loading...</span>
  </div>
</div>

<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const META = __META_JSON__;
const DETAIL_MEAN = __DETAIL_MEAN_JSON__;
const GLB_B64 = "__GLB_B64__";
const ALBEDO_B64 = "__ALBEDO_B64__";
const ASSETS_B64 = "__ASSETS_B64__";
const NORMAL_B64 = "__NORMAL_B64__";
const CAVITY_B64 = "__CAVITY_B64__";
const DETAIL_B64 = "__DETAIL_B64__";
const PHOTO_B64 = "__PHOTO_B64__";

const isPhotoMode = META.mode === 'photo' && !!META.photo_camera;
const photoCamera = isPhotoMode ? META.photo_camera : null;
const sizeM = Number(META.size_m);
const waterZ = Number(META.water_z);
const lhSpot = META.lighthouse_spot || { x: 0, y: waterZ + 2.0, z: 0 };
const DEG = Math.PI / 180.0;

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(
  isPhotoMode ? Number(photoCamera.vfov_deg) : 22,
  window.innerWidth / window.innerHeight,
  0.1,
  6000
);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.minDistance = 1.5;
controls.maxDistance = isPhotoMode ? Math.max(2.5 * sizeM, 250.0) : 2.5 * sizeM;
controls.maxPolarAngle = Math.PI * 0.495;

const viewerState = {
  scene,
  camera,
  renderer,
  controls,
  ready: false
};
window.__viewer = viewerState;

// Shared low evening sun vector:
// Photo mode: low (8 deg), 115 deg clockwise from viewing direction (right and somewhat behind camera)
// Default mode: elevation 9 deg, azimuth 0.60 rad
const sunElev = isPhotoMode ? 8.0 * DEG : 9.0 * DEG;
const sunAz = isPhotoMode ? ((Number(photoCamera.yaw_deg) || 0.0) + 115.0) * DEG : 0.60;
const sunDir = new THREE.Vector3(
  Math.sin(sunAz) * Math.cos(sunElev),
  Math.sin(sunElev),
  -Math.cos(sunAz) * Math.cos(sunElev)
).normalize();

const uTime = { value: 0.0 };

const seaUniforms = {
  uTime,
  uUp: { value: new THREE.Vector3(0, 1, 0) },
  uRight: { value: new THREE.Vector3(1, 0, 0) },
  uFwd: { value: new THREE.Vector3(0, 0, -1) },
  uSunDir: { value: sunDir.clone() },
  uSeaD: { value: waterZ }
};

// Lights
const sunLight = new THREE.DirectionalLight('#FFD2AC', 3.4);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(4096, 4096);
sunLight.shadow.bias = -0.0003;
sunLight.shadow.normalBias = Math.max(0.015, sizeM * 0.00055);
sunLight.shadow.radius = 2.5;
scene.add(sunLight);
scene.add(sunLight.target);

const hemiLight = new THREE.HemisphereLight('#C2BCC6', '#8C7868', 1.25);
scene.add(hemiLight);

const LH_NOISE = /* glsl */ `
float lhHash(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float lhNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(lhHash(i), lhHash(i + vec2(1.0, 0.0)), u.x),
    mix(lhHash(i + vec2(0.0, 1.0)), lhHash(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

vec3 lhToLinear(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}

vec3 lhToSrgb(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}
`;

const LH_SKY = /* glsl */ `
uniform vec3 uSunDir;

vec3 lhSky(vec3 d) {
  float el = degrees(asin(clamp(d.y, 0.0, 1.0)));
  vec3 zenith = vec3(158.0, 154.0, 166.0) / 255.0;
  if (el >= 45.0) return zenith;

  float az = atan(d.x, -d.z);
  float sunAz = atan(uSunDir.x, -uSunDir.z);
  float w = pow(0.5 + 0.5 * cos(az - sunAz), 3.0);

  vec3 w0 = vec3(245.0, 200.0, 134.0) / 255.0;
  vec3 w1 = vec3(243.0, 205.0, 146.0) / 255.0;
  vec3 w2 = vec3(237.0, 207.0, 166.0) / 255.0;
  vec3 w3 = vec3(222.0, 202.0, 175.0) / 255.0;
  vec3 w4 = vec3(208.0, 197.0, 187.0) / 255.0;
  vec3 w5 = vec3(201.0, 193.0, 191.0) / 255.0;
  vec3 w6 = vec3(169.0, 163.0, 171.0) / 255.0;

  vec3 d0 = vec3(160.0, 114.0, 130.0) / 255.0;
  vec3 d1 = vec3(163.0, 118.0, 133.0) / 255.0;
  vec3 d2 = vec3(159.0, 123.0, 124.0) / 255.0;
  vec3 d3 = vec3(135.0, 128.0, 146.0) / 255.0;
  vec3 d4 = vec3(128.0, 126.0, 158.0) / 255.0;
  vec3 d5 = vec3(138.0, 136.0, 161.0) / 255.0;
  vec3 d6 = vec3(150.0, 147.0, 164.0) / 255.0;

  vec3 wc;
  vec3 dc;
  if (el < 2.0) {
    float t = el / 2.0;
    wc = mix(w0, w1, t);
    dc = mix(d0, d1, t);
  } else if (el < 5.0) {
    float t = (el - 2.0) / 3.0;
    wc = mix(w1, w2, t);
    dc = mix(d1, d2, t);
  } else if (el < 9.0) {
    float t = (el - 5.0) / 4.0;
    wc = mix(w2, w3, t);
    dc = mix(d2, d3, t);
  } else if (el < 14.0) {
    float t = (el - 9.0) / 5.0;
    wc = mix(w3, w4, t);
    dc = mix(d3, d4, t);
  } else if (el < 21.0) {
    float t = (el - 14.0) / 7.0;
    wc = mix(w4, w5, t);
    dc = mix(d4, d5, t);
  } else if (el < 32.0) {
    float t = (el - 21.0) / 11.0;
    wc = mix(w5, w6, t);
    dc = mix(d5, d6, t);
  } else {
    float t = (el - 32.0) / 13.0;
    wc = mix(w6, zenith, t);
    dc = mix(d6, zenith, t);
  }

  return mix(dc, wc, w);
}
`;

const LH_WAVES = /* glsl */ `
vec2 lhWv(vec2 q, float ang, float L, float s, float ph, float fp) {
  float k = 6.2832 / L;
  float w = sqrt(9.81 * k);
  vec2 dr = vec2(cos(ang), sin(ang));
  float grp = 0.55 + 0.90 * smoothstep(0.25, 0.80, lhNoise(vec2(q.x / (0.55 * L), q.y / (2.2 * L)) + ph * 7.0));
  float warp = 3.2 * lhNoise(vec2(q.x / (0.65 * L), q.y / (2.5 * L)) + ph * 3.0 + 11.0);
  return dr * s * grp * cos(k * dot(dr, q) - w * uTime + ph + warp) * (1.0 - smoothstep(0.08, 0.24, fp / L));
}

vec2 lhWaveSlope(vec2 q, float fp, float dist, float sinElev) {
  float a0 = atan(-0.50, -0.85);
  float swellGraze = smoothstep(0.008, 0.065, sinElev);
  float medFade = (1.0 - smoothstep(160.0, 340.0, dist)) * smoothstep(0.02, 0.12, sinElev);
  float smallFade = (1.0 - smoothstep(70.0, 250.0, dist)) * smoothstep(0.03, 0.18, sinElev);

  vec2 swell = lhWv(q, a0 - 0.48, 38.0, 0.032, 0.0, fp)
             + lhWv(q, a0 + 0.38, 26.0, 0.036, 1.7, fp);
  vec2 med = lhWv(q, a0 - 0.75, 17.0, 0.048, 3.9, fp);
  vec2 small = lhWv(q, a0 + 0.20, 11.0, 0.066, 5.2, fp)
             + lhWv(q, a0 - 0.32,  7.0, 0.064, 2.4, fp)
             + lhWv(q, a0 + 0.55,  4.4, 0.058, 0.8, fp)
             + lhWv(q, a0 - 0.14,  2.7, 0.052, 4.6, fp)
             + lhWv(q, a0 + 0.42,  1.6, 0.046, 1.3, fp)
             + lhWv(q, a0 - 0.62,  0.95, 0.038, 3.1, fp)
             + lhWv(q, a0 + 0.12,  0.55, 0.030, 5.7, fp);

  return swell * swellGraze + med * medFade + small * smallFade;
}

float lhWvH(vec2 q, float ang, float L, float s, float ph) {
  float k = 6.2832 / L;
  float w = sqrt(9.81 * k);
  vec2 dr = vec2(cos(ang), sin(ang));
  return (s / k) * sin(k * dot(dr, q) - w * uTime + ph);
}

float lhWaveHeight(vec2 q) {
  float a0 = atan(-0.50, -0.85);
  return lhWvH(q, a0 - 0.48, 38.0, 0.032, 0.0)
       + lhWvH(q, a0 + 0.38, 26.0, 0.036, 1.7)
       + lhWvH(q, a0 - 0.75, 17.0, 0.048, 3.9)
       + lhWvH(q, a0 + 0.20, 11.0, 0.066, 5.2);
}
`;

const LH_SEA = /* glsl */ `
uniform float uTime;
uniform vec3 uUp;
uniform vec3 uRight;
uniform vec3 uFwd;
uniform float uSeaD;
${LH_WAVES}

float lhNoiseAz(float az, float k, float off, float y) {
  float a = lhNoise(vec2(az * k + off, y));
  float az2 = az - sign(az) * 6.2831853;
  float b = lhNoise(vec2(az2 * k + off, y));
  return mix(a, b, 0.5 * smoothstep(2.2, 3.14159, abs(az)));
}

vec3 lhSeaWaves(vec3 ro, vec3 dIn) {
  float e = min(dot(dIn, uUp), -0.0015);
  vec3 d = normalize(dIn + uUp * (e - dot(dIn, uUp)));
  float h = max(dot(ro, uUp) - uSeaD, 0.5);
  float dist = h / (-e);
  vec3 p = ro + d * dist;
  vec2 q = vec2(dot(p, uRight), dot(p, uFwd));
  float fp = dist * 0.00055 / (-e);

  vec2 sl = lhWaveSlope(q, fp, dist, -e);
  vec3 n = normalize(uUp - uRight * sl.x - uFwd * sl.y);
  float cn = max(dot(n, -d), 0.0);
  float fr = (0.03 + 0.97 * pow(1.0 - min(cn + 0.05, 1.0), 5.0)) * 0.70;
  vec3 r = reflect(d, n);
  if (dot(r, uUp) < 0.02) r = normalize(r + uUp * (0.02 - dot(r, uUp)));
  vec3 refl = lhToLinear(mix(lhSky(normalize(r + uUp * 0.06)), vec3(0.60, 0.60, 0.68), 0.10));

  // body colour: dark blue-grey, lighter on wave faces turned toward the sun and toward the viewer
  vec2 sunH = normalize(vec2(dot(uSunDir, uRight), dot(uSunDir, uFwd)));
  float face = -dot(sl, sunH);
  float tilt = -(sl.x * dot(d, uRight) + sl.y * dot(d, uFwd));
  float sw = mix(0.22, 0.10, smoothstep(0.25, 0.80, -e));
  float shade = smoothstep(-sw, sw, 0.6 * face + 0.8 * tilt);
  vec3 body = lhToLinear(mix(vec3(0.075, 0.090, 0.115), vec3(0.200, 0.225, 0.255), shade));

  vec3 col = mix(body, refl, fr);

  // broad wind patches, low contrast
  col *= 0.94 + 0.12 * lhNoise(q / 45.0 + uTime * 0.010);
  col *= mix(vec3(0.50, 0.58, 0.74), vec3(1.0), smoothstep(60.0, 320.0, dist));

  // sun path: soft sheen plus sharp glitter toward the sun
  float rs = max(dot(r, uSunDir), 0.0);
  col += lhToLinear(vec3(1.0, 0.86, 0.70)) * (0.14 * pow(rs, 24.0) + 0.90 * pow(rs, 260.0));

  return lhToSrgb(col);
}

vec2 lhGw(vec2 lhQ, float lhAng, float lhL, float lhA, float lhPh, float lhFp) {
  float lhK = 6.2832 / lhL;
  float lhW = sqrt(9.81 * lhK);
  vec2 lhDr = vec2(cos(lhAng), sin(lhAng));
  float lhGrp = 1.8 * smoothstep(0.30, 0.80, lhNoise(vec2(lhQ.x / (0.45 * lhL), lhQ.y / (2.6 * lhL)) + lhPh * 7.0));
  float lhWarp = 4.0 * lhNoise(vec2(lhQ.x / (0.6 * lhL), lhQ.y / (3.0 * lhL)) + lhPh * 3.0 + 11.0);
  return lhDr * lhK * lhA * lhGrp * cos(lhK * dot(lhDr, lhQ) - lhW * uTime + lhPh + lhWarp) * (1.0 - smoothstep(0.08, 0.24, lhFp / lhL));
}

vec3 lhSeaOpen(vec3 ro, vec3 dIn) {
  float e = min(dot(dIn, uUp), -0.0015);
  vec3 d = normalize(dIn + uUp * (e - dot(dIn, uUp)));
  float h = max(dot(ro, uUp) - uSeaD, 0.5);
  float dist = h / (-e);
  vec3 p = ro + d * dist;
  vec2 q = vec2(dot(p, uRight), dot(p, uFwd));
  float fp = dist * 0.00055 / (-e);

  // Beyond ~250 m keep only the large swell, faded gently with distance and grazing angle
  float lhA0 = atan(-0.50, -0.85);
  float lhMedFade = 1.0 - smoothstep(220.0, 380.0, dist);
  vec2 lhSl =
      lhGw(q, lhA0 - 0.55, 40.0, 0.22, 0.0, fp)
    + lhGw(q, lhA0 + 0.42, 27.0, 0.15, 1.7, fp)
    + lhGw(q, lhA0 - 0.25, 17.0, 0.10, 3.9, fp) * lhMedFade;
  lhSl *= exp(-dist / 1200.0) * smoothstep(0.010, 0.075, -e);

  vec3 lhN = normalize(uUp - uRight * lhSl.x - uFwd * lhSl.y);
  float lhTilt = -(lhSl.x * dot(d, uRight) + lhSl.y * dot(d, uFwd));
  float lhCn = max(dot(lhN, -d), 0.0);
  float lhF = (0.02 + 0.98 * pow(1.0 - min(lhCn + 0.10, 1.0), 5.0)) * 0.45;
  vec3 lhR = reflect(d, lhN);
  if (dot(lhR, uUp) < 0.02) {
    lhR = normalize(lhR + uUp * (0.02 - dot(lhR, uUp)));
  }
  vec3 lhRefl = lhToLinear(mix(lhSky(normalize(lhR + uUp * 0.20)), vec3(0.62, 0.60, 0.70), 0.45));
  vec3 lhBody = lhToLinear(mix(vec3(0.125, 0.110, 0.120), vec3(0.250, 0.238, 0.265), smoothstep(-0.08, 0.10, lhTilt)));
  vec3 lhCol = mix(lhBody, lhRefl, lhF);
  float lhPatch = 0.62 + 0.50 * lhNoise(vec2(q.x / 48.0, q.y / 300.0) + uTime * 0.010) + 0.26 * lhNoise(vec2(q.x / 17.0, q.y / 105.0) + 31.0 - uTime * 0.016);
  lhCol *= mix(1.0, lhPatch, 1.0 - smoothstep(600.0, 1400.0, dist));
  float lhAzs = atan(dot(d, uRight), dot(d, uFwd));
  float lhLd = log(max(dist, 1.0));
  float lhRow = lhLd * 19.0 + 3.0 * lhNoiseAz(lhAzs, 9.0, 5.0, lhLd * 2.0);
  float lhD1 = lhNoiseAz(lhAzs, 48.0, uTime * 0.15, lhRow);
  float lhD2 = lhNoiseAz(lhAzs, 105.0, -uTime * 0.22 + 13.0, lhRow * 1.9 + 7.0);
  float lhGust = smoothstep(0.30, 0.70, lhNoiseAz(lhAzs, 7.0, 2.0, lhLd * 3.0 + uTime * 0.004));
  float lhDv = smoothstep(0.015, 0.045, -e) * (1.0 - smoothstep(900.0, 2200.0, dist));
  float lhDash = (0.6 * smoothstep(0.58, 0.78, lhD1) + 0.4 * smoothstep(0.60, 0.80, lhD2) * smoothstep(0.025, 0.055, -e)) * (0.35 + 0.65 * lhGust) * lhDv;
  float lhTrough = (1.0 - smoothstep(0.22, 0.42, lhD1)) * (0.35 + 0.65 * lhGust) * lhDv;
  lhCol = mix(lhCol, lhRefl, 0.24 * lhDash);
  lhCol *= 1.0 - 0.18 * lhTrough;
  float lhRs = max(dot(lhR, uSunDir), 0.0);
  lhCol += lhToLinear(vec3(1.0, 0.86, 0.70)) * (0.14 * pow(lhRs, 24.0) + 0.45 * pow(lhRs, 200.0));
  vec3 lhDh = d - uUp * dot(d, uUp);
  vec3 lhHDir = dot(lhDh, lhDh) > 1e-8 ? normalize(lhDh) : uFwd;
  lhCol = mix(lhCol, lhToLinear(lhSky(normalize(lhHDir + uUp * 0.004))), 0.35 * exp(e / 0.003));
  return lhToSrgb(lhCol);
}

vec3 lhSea(vec3 ro, vec3 dIn) {
  float lhE = min(dot(dIn, uUp), -0.0015);
  float lhDist = max(dot(ro, uUp) - uSeaD, 0.5) / (-lhE);
  float lhFar = smoothstep(250.0, 700.0, lhDist);
  if (lhFar <= 0.001) return lhSeaWaves(ro, dIn);
  if (lhFar >= 0.999) return lhSeaOpen(ro, dIn);
  return mix(lhSeaWaves(ro, dIn), lhSeaOpen(ro, dIn), lhFar);
}

vec4 lhMist(vec3 lhRo, vec3 lhD) {
  float lhHc = max(dot(lhRo, uUp) - uSeaD, 0.5);
  float lhDy = dot(lhD, uUp);
  float lhT;
  float lhTau;
  if (lhDy < 0.0) {
    lhT = lhHc / max(-lhDy, 0.0015);
    lhTau = 0.0050 * (1.0 - exp(-lhHc / 3.0)) / max(-lhDy, 0.0015) * smoothstep(300.0, 1500.0, lhT);
  } else {
    lhT = 30000.0;
    lhTau = 0.0050 * (1.0 - exp(-lhHc / 3.0)) / 0.0015 * exp(-lhDy / 0.006);
  }
  float lhAz = atan(dot(lhD, uRight), dot(lhD, uFwd));
  lhTau *= 0.65 + 0.7 * lhNoiseAz(lhAz, 9.0, uTime * 0.012, log(lhT) * 1.5 + uTime * 0.004);
  float lhAmt = 1.0 - exp(-lhTau);
  vec3 lhDh = lhD - uUp * lhDy;
  vec3 lhHDir = dot(lhDh, lhDh) > 1e-8 ? normalize(lhDh) : uFwd;
  vec3 lhCol = mix(lhSky(normalize(lhHDir + uUp * 0.012)), vec3(0.70, 0.66, 0.67), 0.12 + 0.18 * clamp(-lhDy / 0.02, 0.0, 1.0));
  return vec4(lhCol, lhAmt);
}
`;

// Background sky + far sea dome
const bgMaterial = new THREE.ShaderMaterial({
  uniforms: seaUniforms,
  side: THREE.BackSide,
  depthTest: false,
  depthWrite: false,
  toneMapped: false,
  vertexShader: /* glsl */ `
    varying vec3 vDir;
    void main() {
      vDir = position;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    varying vec3 vDir;
    ${LH_NOISE}
    ${LH_SKY}
    ${LH_SEA}
    void main() {
      vec3 d = normalize(vDir);
      vec3 col;
      if (d.y >= 0.0) {
        col = lhSky(d);
      } else {
        float t = (cameraPosition.y - uSeaD) / max(-d.y, 1e-5);
        if (t * length(d.xz) < 2500.0) {
          col = vec3(0.12);
        } else {
          col = lhSea(cameraPosition, d);
        }
      }
      vec4 m = lhMist(cameraPosition, d);
      col = mix(col, m.rgb, m.a);
      col += (lhHash(gl_FragCoord.xy) - 0.5) / 255.0;
      gl_FragColor = vec4(col, 1.0);
    }
  `
});

const bgMesh = new THREE.Mesh(new THREE.SphereGeometry(5000, 48, 24), bgMaterial);
bgMesh.renderOrder = -10;
bgMesh.frustumCulled = false;
bgMesh.position.copy(camera.position);
scene.add(bgMesh);

// PMREM environment rendered once from the same sky dome (linear output for IBL)
{
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  const envMat = new THREE.ShaderMaterial({
    uniforms: seaUniforms,
    side: THREE.BackSide,
    depthWrite: false,
    toneMapped: false,
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        vDir = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec3 vDir;
      ${LH_NOISE}
      ${LH_SKY}
      ${LH_SEA}
      void main() {
        vec3 d = normalize(vDir);
        vec3 envRo = vec3(0.0, uSeaD + 12.0, 0.0);
        vec3 col = (d.y >= 0.0) ? lhSky(d) : lhSea(envRo, d);
        vec4 m = lhMist(envRo, d);
        col = mix(col, m.rgb, m.a);
        gl_FragColor = vec4(lhToLinear(col), 1.0);
      }
    `
  });
  const envSphere = new THREE.Mesh(new THREE.SphereGeometry(50, 32, 16), envMat);
  envScene.add(envSphere);
  const envRT = pmrem.fromScene(envScene, 0.04);
  scene.environment = envRT.texture;
  envSphere.geometry.dispose();
  envMat.dispose();
  pmrem.dispose();
}

// Sea disc following the camera in x and z
const seaGeo = new THREE.CircleGeometry(3000, 64);
seaGeo.rotateX(-Math.PI / 2);

const seaMaterial = new THREE.ShaderMaterial({
  uniforms: seaUniforms,
  toneMapped: false,
  vertexShader: /* glsl */ `
    varying vec3 vRay;
    void main() {
      vec4 wp = modelMatrix * vec4(position, 1.0);
      vRay = wp.xyz - cameraPosition;
      gl_Position = projectionMatrix * viewMatrix * wp;
    }
  `,
  fragmentShader: /* glsl */ `
    varying vec3 vRay;
    ${LH_NOISE}
    ${LH_SKY}
    ${LH_SEA}
    void main() {
      vec3 d = normalize(vRay);
      vec3 col = lhSea(cameraPosition, d);
      vec4 m = lhMist(cameraPosition, d);
      col = mix(col, m.rgb, m.a);
      col += (lhHash(gl_FragCoord.xy) - 0.5) / 255.0;
      gl_FragColor = vec4(col, 1.0);
    }
  `
});

const seaMesh = new THREE.Mesh(seaGeo, seaMaterial);
seaMesh.castShadow = false;
seaMesh.receiveShadow = false;
seaMesh.frustumCulled = false;
seaMesh.position.set(camera.position.x, waterZ, camera.position.z);
scene.add(seaMesh);

function decodeBase64ToArrayBuffer(b64) {
  const bin = atob(b64);
  const len = bin.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return bytes.buffer;
}

function loadImageTexture(mime, b64, options) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const tex = new THREE.Texture(img);
      tex.colorSpace = options.colorSpace;
      tex.wrapS = options.wrap;
      tex.wrapT = options.wrap;
      tex.flipY = options.flipY;
      tex.generateMipmaps = true;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.anisotropy = options.anisotropy;
      tex.needsUpdate = true;
      resolve(tex);
    };
    img.onerror = (err) => reject(new Error('Failed to decode embedded texture: ' + err));
    img.src = 'data:' + mime + ';base64,' + b64;
  });
}

function createRockMaterial(baseMap, baseColor, worldNormalTex, cavityTex, detailTex) {
  const mat = new THREE.MeshStandardMaterial({
    map: baseMap || null,
    color: baseColor ? baseColor.clone() : new THREE.Color(0xffffff),
    roughness: 0.85,
    metalness: 0.0
  });
  mat.customProgramCacheKey = () => 'rock-textured-v1';
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uWorldNormalMap = { value: worldNormalTex };
    shader.uniforms.uCavityMap = { value: cavityTex };
    shader.uniforms.uDetailMap = { value: detailTex };
    shader.uniforms.uDetailMean = { value: new THREE.Vector3(DETAIL_MEAN[0], DETAIL_MEAN[1], DETAIL_MEAN[2]) };
    shader.uniforms.uWaterZ = { value: waterZ };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        varying vec3 vRockWorldPos;
        varying vec3 vRockWorldNormal;
        varying vec2 vRockUv;`
      )
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
        vRockWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
        vRockWorldNormal = normalize(mat3(modelMatrix) * objectNormal);
        vRockUv = uv;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform sampler2D uWorldNormalMap;
        uniform sampler2D uCavityMap;
        uniform sampler2D uDetailMap;
        uniform vec3 uDetailMean;
        uniform float uWaterZ;
        varying vec3 vRockWorldPos;
        varying vec3 vRockWorldNormal;
        varying vec2 vRockUv;

        const mat2 ROCK_ROT37 = mat2(0.7986355, -0.6018150, 0.6018150, 0.7986355);
        const vec3 ROCK_LUMA = vec3(0.2126, 0.7152, 0.0722);

        vec3 rockTriWeights(vec3 n) {
          vec3 w = pow(abs(n), vec3(4.0));
          return w / max(w.x + w.y + w.z, 1e-5);
        }

        vec3 rockSampleDetail2Scale(vec2 p) {
          vec3 c1 = texture2D(uDetailMap, p / 1.5).rgb;
          vec3 c2 = texture2D(uDetailMap, (ROCK_ROT37 * p) / 6.0).rgb;
          return c1 * 0.6 + c2 * 0.4;
        }

        vec3 rockSampleTriplanar(vec3 wp, vec3 w) {
          vec3 cx = rockSampleDetail2Scale(wp.zy);
          vec3 cy = rockSampleDetail2Scale(wp.xz);
          vec3 cz = rockSampleDetail2Scale(wp.xy);
          return cx * w.x + cy * w.y + cz * w.z;
        }`
      )
      .replace(
        '#include <map_fragment>',
        `#include <map_fragment>
        vec3 rockGeoN = normalize(vRockWorldNormal);
        vec3 rockTriW = rockTriWeights(rockGeoN);
        float rockCamDist = distance(cameraPosition, vRockWorldPos);

        vec3 rockDetailLin = rockSampleTriplanar(vRockWorldPos, rockTriW);
        vec3 rockDetailRatio = rockDetailLin / uDetailMean;
        vec3 rockDetailFactor = clamp(vec3(1.0) + (rockDetailRatio - vec3(1.0)) * 1.8, 0.4, 1.6);
        float rockDetailWeight = mix(1.0, 0.4, smoothstep(25.0, 80.0, rockCamDist));
        diffuseColor.rgb *= mix(vec3(1.0), rockDetailFactor, rockDetailWeight);

        float rockCavity = texture2D(uCavityMap, vRockUv).r;
        diffuseColor.rgb *= mix(1.0, rockCavity, 0.6);

        float rockWet = 1.0 - smoothstep(uWaterZ, uWaterZ + 0.35, vRockWorldPos.y);
        diffuseColor.rgb *= mix(1.0, 0.6, rockWet);`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        roughnessFactor = clamp(roughnessFactor + (1.0 - rockCavity) * 0.15, 0.0, 1.0);
        roughnessFactor = mix(roughnessFactor, 0.4, rockWet);`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        vec3 rockMapN = normalize(texture2D(uWorldNormalMap, vRockUv).xyz * 2.0 - 1.0);
        float rockSteepBlend = smoothstep(0.62, 0.28, rockGeoN.y);
        vec3 rockWorldN = normalize(mix(rockMapN, rockGeoN, rockSteepBlend));

        if (rockCamDist < 15.5) {
          float microFade = 1.0 - smoothstep(3.0, 15.0, rockCamDist);
          vec3 upRef = abs(rockWorldN.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
          vec3 tanT = normalize(cross(upRef, rockWorldN));
          vec3 tanB = cross(rockWorldN, tanT);
          float eps = 0.004;
          float meanLum = max(dot(uDetailMean, ROCK_LUMA), 0.05);
          float h0 = dot(rockDetailLin, ROCK_LUMA) / meanLum;
          float hT = dot(rockSampleTriplanar(vRockWorldPos + tanT * eps, rockTriW), ROCK_LUMA) / meanLum;
          float hB = dot(rockSampleTriplanar(vRockWorldPos + tanB * eps, rockTriW), ROCK_LUMA) / meanLum;
          vec3 detailGrad = tanT * (hT - h0) + tanB * (hB - h0);
          rockWorldN = normalize(rockWorldN - detailGrad * (0.42 * microFade));
        }

        normal = normalize(mat3(viewMatrix) * rockWorldN);`
      );
  };
  return mat;
}

function createClayMaterial(worldNormalTex) {
  const mat = new THREE.MeshStandardMaterial({
    color: 0xb2b6bc,
    roughness: 0.88,
    metalness: 0.0
  });
  mat.customProgramCacheKey = () => 'rock-clay-v1';
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uWorldNormalMap = { value: worldNormalTex };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        varying vec3 vRockWorldPos;
        varying vec3 vRockWorldNormal;
        varying vec2 vRockUv;`
      )
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
        vRockWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
        vRockWorldNormal = normalize(mat3(modelMatrix) * objectNormal);
        vRockUv = uv;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform sampler2D uWorldNormalMap;
        varying vec3 vRockWorldPos;
        varying vec3 vRockWorldNormal;
        varying vec2 vRockUv;`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        vec3 rockGeoN = normalize(vRockWorldNormal);
        vec3 rockMapN = normalize(texture2D(uWorldNormalMap, vRockUv).xyz * 2.0 - 1.0);
        float rockSteepBlend = smoothstep(0.62, 0.28, rockGeoN.y);
        vec3 rockWorldN = normalize(mix(rockMapN, rockGeoN, rockSteepBlend));
        normal = normalize(mat3(viewMatrix) * rockWorldN);`
      );
  };
  return mat;
}

function fitShadowCameraToBox(light, box, direction) {
  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  box.getCenter(center);
  box.getSize(size);
  const radius = size.length() * 0.5;

  light.position.copy(center).addScaledVector(direction, Math.max(radius * 2.5, sizeM * 1.5));
  light.target.position.copy(center);
  light.updateMatrixWorld(true);
  light.target.updateMatrixWorld(true);

  const shadowCam = light.shadow.camera;
  shadowCam.position.copy(light.position);
  shadowCam.lookAt(center);
  shadowCam.updateMatrixWorld(true);
  const invLightMat = shadowCam.matrixWorldInverse;

  const corners = [
    new THREE.Vector3(box.min.x, box.min.y, box.min.z),
    new THREE.Vector3(box.min.x, box.min.y, box.max.z),
    new THREE.Vector3(box.min.x, box.max.y, box.min.z),
    new THREE.Vector3(box.min.x, box.max.y, box.max.z),
    new THREE.Vector3(box.max.x, box.min.y, box.min.z),
    new THREE.Vector3(box.max.x, box.min.y, box.max.z),
    new THREE.Vector3(box.max.x, box.max.y, box.min.z),
    new THREE.Vector3(box.max.x, box.max.y, box.max.z)
  ];

  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (const c of corners) {
    c.applyMatrix4(invLightMat);
    if (c.x < minX) minX = c.x;
    if (c.x > maxX) maxX = c.x;
    if (c.y < minY) minY = c.y;
    if (c.y > maxY) maxY = c.y;
    if (c.z < minZ) minZ = c.z;
    if (c.z > maxZ) maxZ = c.z;
  }

  const padXY = Math.max((maxX - minX) * 0.06, 0.5);
  const padZ = Math.max((maxZ - minZ) * 0.15, 2.0);
  shadowCam.left = minX - padXY;
  shadowCam.right = maxX + padXY;
  shadowCam.bottom = minY - padXY;
  shadowCam.top = maxY + padXY;
  shadowCam.near = Math.max(0.5, -maxZ - padZ);
  shadowCam.far = Math.max(shadowCam.near + 5.0, -minZ + padZ);
  shadowCam.updateProjectionMatrix();
}

const raycaster = new THREE.Raycaster();
const downDir = new THREE.Vector3(0, -1, 0);

function raycastSurfaceY(meshes, x, z, startY = 200.0) {
  raycaster.set(new THREE.Vector3(x, startY, z), downDir);
  const hits = raycaster.intersectObjects(meshes, false);
  if (hits.length > 0) {
    return hits[0].point.y;
  }
  return null;
}

function findNodeByPattern(root, regex) {
  if (regex.test(root.name || '')) return root;
  for (const child of root.children) {
    const found = findNodeByPattern(child, regex);
    if (found) return found;
  }
  return null;
}

function collectSnapNodes(root, outList) {
  for (const child of root.children) {
    const name = (child.name || '').toLowerCase();
    if (name.includes('lighthouse')) {
      continue;
    }
    if (name.includes('person') || name.includes('handrail')) {
      outList.push(child);
      continue;
    }
    collectSnapNodes(child, outList);
  }
}

const statsEl = document.getElementById('stats');
const btnPhoto = document.getElementById('btn-photo');
const btnFar = document.getElementById('btn-far');
const btnDrone = document.getElementById('btn-drone');
const btnStanding = document.getElementById('btn-standing');
const btnTop = document.getElementById('btn-top');
const chkClay = document.getElementById('chk-clay');
const lblCompare = document.getElementById('lbl-compare');
const chkCompare = document.getElementById('chk-compare');
const compareOverlay = document.getElementById('compare-overlay');
const presetButtons = [btnPhoto, btnFar, btnDrone, btnStanding, btnTop];

let activeView = 'photo';

function updateCompareOverlayLayout() {
  if (!PHOTO_B64 || !compareOverlay) return;
  const aspect = (photoCamera && Number(photoCamera.aspect) > 0)
    ? Number(photoCamera.aspect)
    : (compareOverlay.naturalWidth > 0 && compareOverlay.naturalHeight > 0
        ? compareOverlay.naturalWidth / compareOverlay.naturalHeight
        : 1.5);
  compareOverlay.style.height = window.innerHeight + 'px';
  compareOverlay.style.width = (window.innerHeight * aspect) + 'px';
}

function setCompareVisible(visible) {
  if (!PHOTO_B64) return;
  chkCompare.checked = visible;
  compareOverlay.style.display = visible ? 'block' : 'none';
  if (visible) {
    updateCompareOverlayLayout();
  }
}

function setActiveButton(activeBtn) {
  for (const b of presetButtons) {
    b.classList.toggle('active', b === activeBtn);
  }
}

function setCameraProjection(fovDeg) {
  camera.fov = fovDeg;
  camera.near = 0.1;
  camera.far = 6000;
  camera.updateProjectionMatrix();
}

function updateMaxPolarAngle() {
  const minCamY = waterZ + 0.14;
  const dist = Math.max(camera.position.distanceTo(controls.target), 0.1);
  const cosLimit = THREE.MathUtils.clamp((minCamY - controls.target.y) / dist, -0.96, 0.96);
  controls.maxPolarAngle = Math.min(Math.PI * 0.75, Math.acos(cosLimit));
}

function syncControlsAfterPreset() {
  updateMaxPolarAngle();
  const prevDamping = controls.enableDamping;
  controls.enableDamping = false;
  controls.update();
  controls.enableDamping = prevDamping;
  bgMesh.position.copy(camera.position);
  seaMesh.position.set(camera.position.x, waterZ, camera.position.z);
}

let modelLoaded = false;
let triangleCount = 0;
let rockCenter = new THREE.Vector3(0, waterZ + 1.0, 0);
let rockBox = new THREE.Box3();
let rockMeshes = [];
const rockMaterialPairs = [];
const assetMaterialPairs = [];
const lhSinkDepth = isPhotoMode ? 0.4 : 0.5;
let lhWorldAnchor = new THREE.Vector3(lhSpot.x, lhSpot.y, lhSpot.z);
let lhWorldBaseY = lhSpot.y - lhSinkDepth;
let lhWorldTopY = lhSpot.y + 15.7;

function applyPhotoView() {
  activeView = 'photo';
  setActiveButton(btnPhoto);

  if (isPhotoMode && photoCamera) {
    setCameraProjection(Number(photoCamera.vfov_deg));

    const camPos = new THREE.Vector3(
      Number(photoCamera.pos[0]),
      Number(photoCamera.pos[1]),
      Number(photoCamera.pos[2])
    );
    const yaw = (Number(photoCamera.yaw_deg) || 0.0) * DEG;
    const pitch = (Number(photoCamera.pitch_up_deg) || 0.0) * DEG;

    const optDir = new THREE.Vector3(
      Math.sin(yaw) * Math.cos(pitch),
      Math.sin(pitch),
      -Math.cos(yaw) * Math.cos(pitch)
    ).normalize();

    const toAnchor = new THREE.Vector3().subVectors(lhWorldAnchor, camPos);
    const anchorAlong = toAnchor.dot(optDir);
    const targetDist = anchorAlong > 2.0 ? Math.min(100.0, anchorAlong) : 100.0;

    if (controls.maxDistance < targetDist * 1.5) {
      controls.maxDistance = targetDist * 1.5;
    }

    camera.position.copy(camPos);
    controls.target.copy(camPos).addScaledVector(optDir, targetDist);
    syncControlsAfterPreset();
    return;
  }

  setCameraProjection(22);

  const dist = 1.1 * sizeM;
  const swX = -Math.SQRT1_2;
  const swZ = Math.SQRT1_2;
  const camX = lhWorldAnchor.x + swX * dist;
  const camY = waterZ + 4.0;
  const camZ = lhWorldAnchor.z + swZ * dist;

  // View direction from camera to lighthouse (horizontal NE)
  const viewDir = new THREE.Vector3(lhWorldAnchor.x - camX, 0.0, lhWorldAnchor.z - camZ).normalize();
  const rightDir = new THREE.Vector3(-viewDir.z, 0.0, viewDir.x);

  const halfH = dist * Math.tan(0.5 * camera.fov * DEG);
  const halfW = halfH * camera.aspect;

  // Shift target left so the lighthouse stands in the right third of the frame
  const targetShiftLeft = 0.42 * halfW;
  const lhHeight = Math.max(lhWorldTopY - lhWorldBaseY, 4.0);
  const desiredTargetY = lhWorldBaseY + 0.36 * lhHeight;
  const targetY = Math.max(desiredTargetY, lhWorldTopY - 0.80 * halfH);

  camera.position.set(camX, camY, camZ);
  controls.target.set(
    lhWorldAnchor.x - rightDir.x * targetShiftLeft,
    targetY,
    lhWorldAnchor.z - rightDir.z * targetShiftLeft
  );
  syncControlsAfterPreset();
}

function applyFarView() {
  activeView = 'far';
  setCompareVisible(false);
  setActiveButton(btnFar);
  setCameraProjection(40);
  const target = isPhotoMode ? lhWorldAnchor : rockCenter;
  const dist = (isPhotoMode ? 1.0 : 0.9) * sizeM;
  const elev = 20.0 * DEG;
  const horiz = dist * Math.cos(elev);
  const vert = dist * Math.sin(elev);
  controls.target.copy(target);
  camera.position.set(
    target.x - horiz * Math.SQRT1_2,
    target.y + vert,
    target.z + horiz * Math.SQRT1_2
  );
  syncControlsAfterPreset();
}

function applyDroneView() {
  activeView = 'drone';
  setCompareVisible(false);
  setActiveButton(btnDrone);
  setCameraProjection(40);
  const target = isPhotoMode ? lhWorldAnchor : rockCenter;
  const dist = (isPhotoMode ? 0.6 : 0.72) * sizeM;
  const elev = 42.0 * DEG;
  const horiz = dist * Math.cos(elev);
  const vert = dist * Math.sin(elev);
  controls.target.copy(target);
  camera.position.set(
    target.x - horiz * 0.62,
    target.y + vert,
    target.z + horiz * 0.78
  );
  syncControlsAfterPreset();
}

function applyStandingView() {
  activeView = 'standing';
  setCompareVisible(false);
  setActiveButton(btnStanding);
  setCameraProjection(40);

  // 12 m south-west of the lighthouse base (three.js axes: -X west, +Z south)
  const swX = -Math.SQRT1_2;
  const swZ = Math.SQRT1_2;

  let standX = lhWorldAnchor.x + swX * 12.0;
  let standZ = lhWorldAnchor.z + swZ * 12.0;
  let hitY = null;
  let fallbackHit = null;

  // Cast straight down from y = 200 against ROCK mesh only; step 2 m inward on miss
  for (let d = 12.0; d >= 2.0; d -= 2.0) {
    const tx = lhWorldAnchor.x + swX * d;
    const tz = lhWorldAnchor.z + swZ * d;
    const y = raycastSurfaceY(rockMeshes, tx, tz, 200.0);
    if (y !== null) {
      if (fallbackHit === null) {
        fallbackHit = { x: tx, z: tz, y };
      }
      if (y >= waterZ) {
        standX = tx;
        standZ = tz;
        hitY = y;
        break;
      }
    }
  }

  if (hitY === null) {
    if (fallbackHit !== null) {
      standX = fallbackHit.x;
      standZ = fallbackHit.z;
      hitY = Math.max(fallbackHit.y, waterZ);
    } else {
      standX = lhWorldAnchor.x + swX * 4.0;
      standZ = lhWorldAnchor.z + swZ * 4.0;
      hitY = Math.max(lhWorldBaseY, waterZ);
    }
  }

  camera.position.set(standX, hitY + 1.7, standZ);
  controls.target.set(lhWorldAnchor.x, lhWorldBaseY + 2.0, lhWorldAnchor.z);
  syncControlsAfterPreset();
}

function applyTopView() {
  activeView = 'top';
  setCompareVisible(false);
  setActiveButton(btnTop);
  setCameraProjection(40);
  controls.target.copy(rockCenter);
  camera.position.set(
    rockCenter.x,
    rockCenter.y + 1.55 * sizeM,
    rockCenter.z + 0.008 * sizeM
  );
  syncControlsAfterPreset();
}

btnPhoto.addEventListener('click', applyPhotoView);
btnFar.addEventListener('click', applyFarView);
btnDrone.addEventListener('click', applyDroneView);
btnStanding.addEventListener('click', applyStandingView);
btnTop.addEventListener('click', applyTopView);

chkClay.addEventListener('change', () => {
  const useClay = chkClay.checked;
  for (const pair of rockMaterialPairs) {
    pair.mesh.material = useClay ? pair.clayMat : pair.rockMat;
  }
  for (const pair of assetMaterialPairs) {
    pair.mesh.material = useClay ? pair.clayMat : pair.origMat;
  }
});

if (isPhotoMode && PHOTO_B64) {
  lblCompare.style.display = 'inline-flex';
  compareOverlay.onload = updateCompareOverlayLayout;
  compareOverlay.src = 'data:image/jpeg;base64,' + PHOTO_B64;
  chkCompare.addEventListener('change', () => {
    if (chkCompare.checked) {
      if (activeView !== 'photo') {
        applyPhotoView();
      }
      setCompareVisible(true);
    } else {
      setCompareVisible(false);
    }
  });
}

async function init() {
  const maxAniso = renderer.capabilities.getMaxAnisotropy();
  const glbBuffer = decodeBase64ToArrayBuffer(GLB_B64);
  const loader = new GLTFLoader();

  const gltf = await new Promise((resolve, reject) => {
    loader.parse(glbBuffer, '', resolve, reject);
  });

  const root = gltf.scene;
  root.updateMatrixWorld(true);

  let baseFlipY = false;
  root.traverse((obj) => {
    if (obj.isMesh) {
      rockMeshes.push(obj);
      const origMat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
      if (origMat && origMat.map) {
        baseFlipY = origMat.map.flipY;
      }
    }
  });

  const texPromises = [
    loadImageTexture('image/png', NORMAL_B64, {
      colorSpace: THREE.NoColorSpace,
      wrap: THREE.ClampToEdgeWrapping,
      flipY: baseFlipY,
      anisotropy: maxAniso
    }),
    loadImageTexture('image/jpeg', CAVITY_B64, {
      colorSpace: THREE.NoColorSpace,
      wrap: THREE.ClampToEdgeWrapping,
      flipY: baseFlipY,
      anisotropy: maxAniso
    }),
    loadImageTexture('image/jpeg', DETAIL_B64, {
      colorSpace: THREE.SRGBColorSpace,
      wrap: THREE.RepeatWrapping,
      flipY: true,
      anisotropy: maxAniso
    }),
    ALBEDO_B64
      ? loadImageTexture('image/jpeg', ALBEDO_B64, {
          colorSpace: THREE.SRGBColorSpace,
          wrap: THREE.ClampToEdgeWrapping,
          flipY: false,
          anisotropy: maxAniso
        })
      : Promise.resolve(null)
  ];

  const [worldNormalTex, cavityTex, detailTex, gradedAlbedoTex] = await Promise.all(texPromises);

  const clayMat = createClayMaterial(worldNormalTex);
  const assetClayMat = new THREE.MeshStandardMaterial({
    color: 0xb2b6bc,
    roughness: 0.88,
    metalness: 0.0
  });

  triangleCount = 0;
  for (const mesh of rockMeshes) {
    const geom = mesh.geometry;
    triangleCount += geom.index
      ? Math.round(geom.index.count / 3)
      : Math.round(geom.attributes.position.count / 3);

    const origMat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
    let baseMap = origMat && origMat.map ? origMat.map : null;
    let baseColor = origMat && origMat.color ? origMat.color : null;
    if (gradedAlbedoTex) {
      baseMap = gradedAlbedoTex;
      baseColor = new THREE.Color(0xffffff);
    } else if (baseMap) {
      baseMap.anisotropy = maxAniso;
    }
    const rockMat = createRockMaterial(baseMap, baseColor, worldNormalTex, cavityTex, detailTex);

    mesh.material = rockMat;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    rockMaterialPairs.push({ mesh, rockMat, clayMat });
  }

  scene.add(root);
  root.updateMatrixWorld(true);

  rockBox.setFromObject(root);
  const centerXZ = new THREE.Vector3();
  rockBox.getCenter(centerXZ);
  const visibleMinY = Math.max(rockBox.min.y, waterZ);
  const targetY = visibleMinY + Math.max(rockBox.max.y - visibleMinY, 0.3) / 3.0;
  rockCenter.set(centerXZ.x, targetY, centerXZ.z);

  // Lighthouse anchor from anchor_world (photo mode) or Python heightfield analysis (default mode)
  const spotHitY = raycastSurfaceY(rockMeshes, lhSpot.x, lhSpot.z, 200.0);
  const spotSurfY = spotHitY !== null ? spotHitY : lhSpot.y;
  lhWorldAnchor.set(lhSpot.x, spotSurfY, lhSpot.z);
  lhWorldBaseY = spotSurfY - lhSinkDepth;
  lhWorldTopY = lhWorldBaseY + 16.2;

  const shadowBox = rockBox.clone();

  if (ASSETS_B64) {
    const assetsBuffer = decodeBase64ToArrayBuffer(ASSETS_B64);
    const assetsGltf = await new Promise((resolve, reject) => {
      loader.parse(assetsBuffer, '', resolve, reject);
    });

    const assetsRoot = assetsGltf.scene;
    if (isPhotoMode && photoCamera && Number(photoCamera.yaw_deg)) {
      assetsRoot.rotation.y = -Number(photoCamera.yaw_deg) * DEG;
    }
    assetsRoot.updateMatrixWorld(true);

    // Measure lighthouse base centre in the asset's frame
    let lhBaseCenterX = -0.7;
    let lhBaseCenterZ = 3.0;
    let lhLocalBaseY = 10.2;
    const lhNode = findNodeByPattern(assetsRoot, /lighthouse/i);
    if (lhNode) {
      const lhLocalBox = new THREE.Box3().setFromObject(lhNode);
      if (!lhLocalBox.isEmpty()) {
        lhBaseCenterX = 0.5 * (lhLocalBox.min.x + lhLocalBox.max.x);
        lhBaseCenterZ = 0.5 * (lhLocalBox.min.z + lhLocalBox.max.z);
        lhLocalBaseY = lhLocalBox.min.y;
      }
    }

    // Translate the whole group so the lighthouse base sits lhSinkDepth into the rock surface
    assetsRoot.position.set(
      lhSpot.x - lhBaseCenterX,
      (spotSurfY - lhSinkDepth) - lhLocalBaseY,
      lhSpot.z - lhBaseCenterZ
    );
    assetsRoot.updateMatrixWorld(true);

    // Snap people and handrail individually to the rock surface below them
    const snapNodes = [];
    collectSnapNodes(assetsRoot, snapNodes);
    for (const node of snapNodes) {
      node.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(node);
      if (box.isEmpty()) continue;
      const cx = 0.5 * (box.min.x + box.max.x);
      const cz = 0.5 * (box.min.z + box.max.z);
      const hitY = raycastSurfaceY(rockMeshes, cx, cz, 200.0);
      if (hitY !== null) {
        const deltaY = (hitY - 0.03) - box.min.y;
        const worldPos = new THREE.Vector3();
        node.getWorldPosition(worldPos);
        worldPos.y += deltaY;
        if (node.parent) {
          node.parent.worldToLocal(worldPos);
        }
        node.position.copy(worldPos);
        node.updateMatrixWorld(true);
      }
    }

    assetsRoot.traverse((obj) => {
      if (obj.isMesh) {
        const geom = obj.geometry;
        triangleCount += geom.index
          ? Math.round(geom.index.count / 3)
          : Math.round(geom.attributes.position.count / 3);

        obj.castShadow = true;
        obj.receiveShadow = true;

        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const m of mats) {
          if (m && m.map) m.map.anisotropy = maxAniso;
        }
        assetMaterialPairs.push({
          mesh: obj,
          origMat: obj.material,
          clayMat: assetClayMat
        });
      }
    });

    scene.add(assetsRoot);
    assetsRoot.updateMatrixWorld(true);

    let lhBaseRadius = 2.4;
    if (lhNode) {
      const lhWorldBox = new THREE.Box3().setFromObject(lhNode);
      if (!lhWorldBox.isEmpty()) {
        lhWorldAnchor.set(
          0.5 * (lhWorldBox.min.x + lhWorldBox.max.x),
          lhWorldBox.min.y,
          0.5 * (lhWorldBox.min.z + lhWorldBox.max.z)
        );
        lhWorldBaseY = lhWorldBox.min.y;
        lhWorldTopY = lhWorldBox.max.y;

        // Measure base footprint radius from lower vertices of the lighthouse
        const vTmp = new THREE.Vector3();
        let maxR2 = 0.0;
        lhNode.traverse((obj) => {
          if (!obj.isMesh || !obj.geometry || !obj.geometry.attributes.position) return;
          const pos = obj.geometry.attributes.position;
          for (let i = 0; i < pos.count; i++) {
            vTmp.fromBufferAttribute(pos, i).applyMatrix4(obj.matrixWorld);
            if (vTmp.y <= lhWorldBaseY + 1.5) {
              const dx = vTmp.x - lhWorldAnchor.x;
              const dz = vTmp.z - lhWorldAnchor.z;
              const r2 = dx * dx + dz * dz;
              if (r2 > maxR2) maxR2 = r2;
            }
          }
        });
        if (maxR2 > 0.04) {
          lhBaseRadius = Math.sqrt(maxR2);
        } else {
          const sx = lhWorldBox.max.x - lhWorldBox.min.x;
          const sz = lhWorldBox.max.z - lhWorldBox.min.z;
          lhBaseRadius = 0.5 * Math.max(sx, sz);
        }
      }
    }

    // Add a 0.6 m high dark concrete cylindrical plinth slightly wider than the base
    const plinthHeight = 0.6;
    const plinthRadius = lhBaseRadius + 0.35;
    const plinthGeo = new THREE.CylinderGeometry(plinthRadius, plinthRadius, plinthHeight, 32);
    const plinthMat = new THREE.MeshStandardMaterial({
      color: 0x3a3c40,
      roughness: 0.92,
      metalness: 0.0
    });
    const plinthMesh = new THREE.Mesh(plinthGeo, plinthMat);
    plinthMesh.name = 'LighthousePlinth';
    plinthMesh.position.set(
      lhWorldAnchor.x,
      lhWorldBaseY - 0.15,
      lhWorldAnchor.z
    );
    plinthMesh.castShadow = true;
    plinthMesh.receiveShadow = true;
    scene.add(plinthMesh);
    plinthMesh.updateMatrixWorld(true);

    triangleCount += plinthGeo.index
      ? Math.round(plinthGeo.index.count / 3)
      : Math.round(plinthGeo.attributes.position.count / 3);
    assetMaterialPairs.push({
      mesh: plinthMesh,
      origMat: plinthMat,
      clayMat: assetClayMat
    });

    const assetsBox = new THREE.Box3().setFromObject(assetsRoot);
    if (!assetsBox.isEmpty()) {
      shadowBox.union(assetsBox);
    }
    shadowBox.union(new THREE.Box3().setFromObject(plinthMesh));
  }

  fitShadowCameraToBox(sunLight, shadowBox, sunDir);
  applyPhotoView();

  modelLoaded = true;
  statsEl.textContent = triangleCount.toLocaleString() + ' tris · -- fps';
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  updateCompareOverlayLayout();
});

let frameCount = 0;
let fpsLastTime = performance.now();
let currentFps = 0;

function animate(now) {
  requestAnimationFrame(animate);

  uTime.value = now * 0.001;

  // Dynamically limit polar angle so camera can never go below the sea
  updateMaxPolarAngle();
  controls.update();

  const minCamY = waterZ + 0.14;
  if (camera.position.y < minCamY) {
    camera.position.y = minCamY;
    camera.lookAt(controls.target);
  }

  bgMesh.position.copy(camera.position);
  seaMesh.position.set(camera.position.x, waterZ, camera.position.z);

  renderer.render(scene, camera);

  if (modelLoaded && !viewerState.ready) {
    viewerState.ready = true;
  }

  frameCount++;
  const elapsed = now - fpsLastTime;
  if (elapsed >= 500) {
    currentFps = Math.round((frameCount * 1000) / elapsed);
    frameCount = 0;
    fpsLastTime = now;
    if (modelLoaded) {
      statsEl.textContent = triangleCount.toLocaleString() + ' tris · ' + currentFps + ' fps';
    }
  }
}

init().catch((err) => {
  console.error(err);
  statsEl.textContent = 'Error: ' + (err && err.message ? err.message : String(err));
});

requestAnimationFrame(animate);
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a self-contained Three.js HTML viewer from work folder assets."
    )
    parser.add_argument("--work", required=True, help="Work folder containing rock.glb and maps.")
    parser.add_argument(
        "--assets",
        default=None,
        help="Optional path to assets .glb (default: <work>/assets.glb if it exists).",
    )
    args = parser.parse_args()

    work = Path(args.work)
    if not work.is_dir():
        raise FileNotFoundError(f"Work folder not found: {work}")

    required = {
        "glb": work / "rock.glb",
        "height": work / "height.npy",
        "mask": work / "mask.png",
        "joints": work / "joints.png",
        "detail": work / "detail.png",
        "meta": work / "meta.json",
    }
    for name, path in required.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing required input ({name}): {path}")

    if args.assets is not None:
        assets_path: Path | None = Path(args.assets)
        if not assets_path.is_file():
            raise FileNotFoundError(f"Assets file not found: {assets_path}")
    else:
        default_assets = work / "assets.glb"
        assets_path = default_assets if default_assets.is_file() else None

    albedo_graded_path = work / "albedo_graded.png"
    has_graded_albedo = albedo_graded_path.is_file()

    meta = json.loads(required["meta"].read_text(encoding="utf-8"))
    for key in ("size_m", "res", "water_z"):
        if key not in meta:
            raise KeyError(f"meta.json is missing required key: {key}")

    size_m = float(meta["size_m"])
    res = int(meta["res"])
    water_z = float(meta["water_z"])
    pixel_size = size_m / float(res)

    layout_path = work / "layout.json"
    is_photo_mode = (
        meta.get("mode") == "photo"
        and "camera" in meta
        and "anchor_world" in meta
        and layout_path.is_file()
    )

    print(
        f"Loaded meta.json: mode={'photo' if is_photo_mode else 'default'}, "
        f"size_m={size_m:.3f}, res={res}, water_z={water_z:.3f}, pixel_size={pixel_size:.5f} m"
    )

    height = np.load(required["height"]).astype(np.float32)
    if height.ndim != 2:
        raise ValueError(f"Expected 2D height.npy, got shape {height.shape}")
    if not np.all(np.isfinite(height)):
        finite_min = float(np.nanmin(height[np.isfinite(height)])) if np.any(np.isfinite(height)) else water_z
        height = np.where(np.isfinite(height), height, finite_min).astype(np.float32)
    print(f"Loaded height.npy: shape={height.shape}, min={float(height.min()):.3f} m, max={float(height.max()):.3f} m")

    photo_bytes = b""
    photo_aspect_from_img: float | None = None

    if is_photo_mode:
        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        for key in ("tile_min_xy", "camera", "anchor_world"):
            if key not in layout:
                raise KeyError(f"layout.json is missing required key: {key}")

        tile_min_xy = layout["tile_min_xy"]
        tile_center_xy = (
            float(tile_min_xy[0]) + 0.5 * size_m,
            float(tile_min_xy[1]) + 0.5 * size_m,
        )

        cam_cfg = {**meta["camera"], **layout["camera"]}
        for key in ("pos", "pitch_up_deg", "vfov_deg"):
            if key not in cam_cfg:
                raise KeyError(f"camera configuration is missing required key: {key}")

        anchor_world = layout.get("anchor_world", meta["anchor_world"])
        cam_three = world_to_three(cam_cfg["pos"], tile_center_xy)
        anchor_three = world_to_three(anchor_world, tile_center_xy)

        photo_path = work / "photo.png"
        if photo_path.is_file():
            print(f"Encoding compare photo JPEG (960 wide) from {photo_path}...")
            with Image.open(photo_path) as photo_img:
                photo_bytes, photo_aspect_from_img = build_compare_photo(
                    photo_img, target_width=960, quality=85
                )
        else:
            print(f"Warning: {photo_path} not found; Compare overlay will be unavailable")

        photo_aspect = float(
            cam_cfg.get("aspect", photo_aspect_from_img if photo_aspect_from_img is not None else 1.5)
        )
        yaw_deg = float(cam_cfg.get("yaw_deg", 0.0))
        pitch_up_deg = float(cam_cfg["pitch_up_deg"])
        vfov_deg = float(cam_cfg["vfov_deg"])

        print(
            f"Photo-scale layout: tile_min_xy=({float(tile_min_xy[0]):.2f}, {float(tile_min_xy[1]):.2f}), "
            f"tile_center=({tile_center_xy[0]:.2f}, {tile_center_xy[1]:.2f})"
        )
        print(
            f"Photo camera: world={cam_cfg['pos']} -> three=({cam_three[0]:.2f}, {cam_three[1]:.2f}, {cam_three[2]:.2f}), "
            f"yaw={yaw_deg:.2f} deg, pitch_up={pitch_up_deg:.2f} deg, vfov={vfov_deg:.2f} deg, aspect={photo_aspect:.4f}"
        )
        print(
            f"Anchor: world={anchor_world} -> three=({anchor_three[0]:.2f}, {anchor_three[1]:.2f}, {anchor_three[2]:.2f})"
        )

        meta_payload = {
            "mode": "photo",
            "size_m": size_m,
            "res": res,
            "water_z": water_z,
            "lighthouse_spot": {
                "x": anchor_three[0],
                "y": anchor_three[1],
                "z": anchor_three[2],
            },
            "photo_camera": {
                "pos": cam_three,
                "yaw_deg": yaw_deg,
                "pitch_up_deg": pitch_up_deg,
                "vfov_deg": vfov_deg,
                "aspect": photo_aspect,
            },
        }
    else:
        print("Finding broadest high area for lighthouse placement (3 m blur, >= 12 m from outline)...")
        with Image.open(required["mask"]) as mask_img:
            lh_spot = find_lighthouse_spot(
                height,
                mask_img=mask_img,
                size_m=size_m,
                blur_m=3.0,
                min_edge_dist_m=12.0,
            )
        print(
            f"Lighthouse spot: x={lh_spot['x']:.2f} m, z={lh_spot['z']:.2f} m, "
            f"surface_y={lh_spot['y']:.2f} m, blur3m_y={lh_spot['blur_y']:.2f} m, "
            f"edge_dist={lh_spot['edge_dist_m']:.2f} m (row={lh_spot['row']}, col={lh_spot['col']})"
        )

        meta_payload = {
            "mode": "default",
            "size_m": size_m,
            "res": res,
            "water_z": water_z,
            "lighthouse_spot": {
                "x": lh_spot["x"],
                "y": lh_spot["y"],
                "z": lh_spot["z"],
            },
        }

    print("Building 2048x2048 world-space normal map PNG...")
    normal_bytes = build_normal_map(height, pixel_size=pixel_size, out_size=2048)

    print("Building 1024x1024 cavity map JPEG...")
    with Image.open(required["joints"]) as joints_img, Image.open(required["mask"]) as mask_img:
        cavity_bytes = build_cavity_map(
            height,
            joints_img=joints_img,
            mask_img=mask_img,
            size_m=size_m,
            out_size=1024,
        )

    print("Preparing 1024x1024 detail texture JPEG...")
    with Image.open(required["detail"]) as detail_img:
        detail_bytes, detail_mean = build_detail_texture(detail_img, out_size=1024)
    print(
        f"Detail linear mean RGB: ({detail_mean[0]:.4f}, {detail_mean[1]:.4f}, {detail_mean[2]:.4f})"
    )

    albedo_bytes = b""
    if has_graded_albedo:
        print(f"Encoding graded albedo JPEG (max 2048, quality 90) from {albedo_graded_path}...")
        with Image.open(albedo_graded_path) as albedo_img:
            albedo_bytes = build_graded_albedo(albedo_img, max_size=2048, quality=90)
    else:
        print("No albedo_graded.png found; using texture embedded inside rock.glb")

    assets_bytes = b""
    if assets_path is not None:
        print(f"Embedding assets GLB from {assets_path}...")
        assets_bytes = assets_path.read_bytes()
    else:
        print("No assets.glb found; viewer will display rock only")

    glb_bytes = required["glb"].read_bytes()

    glb_b64 = base64.b64encode(glb_bytes).decode("ascii")
    albedo_b64 = base64.b64encode(albedo_bytes).decode("ascii") if albedo_bytes else ""
    assets_b64 = base64.b64encode(assets_bytes).decode("ascii") if assets_bytes else ""
    normal_b64 = base64.b64encode(normal_bytes).decode("ascii")
    cavity_b64 = base64.b64encode(cavity_bytes).decode("ascii")
    detail_b64 = base64.b64encode(detail_bytes).decode("ascii")
    photo_b64 = base64.b64encode(photo_bytes).decode("ascii") if photo_bytes else ""

    html = (
        HTML_TEMPLATE
        .replace("__META_JSON__", json.dumps(meta_payload))
        .replace("__DETAIL_MEAN_JSON__", json.dumps(detail_mean))
        .replace("__GLB_B64__", glb_b64)
        .replace("__ALBEDO_B64__", albedo_b64)
        .replace("__ASSETS_B64__", assets_b64)
        .replace("__NORMAL_B64__", normal_b64)
        .replace("__CAVITY_B64__", cavity_b64)
        .replace("__DETAIL_B64__", detail_b64)
        .replace("__PHOTO_B64__", photo_b64)
    )

    out_path = work / "viewer.html"
    html_bytes = html.encode("utf-8")
    out_path.write_bytes(html_bytes)

    print("Embedded part sizes:")
    print(f"  rock.glb     : raw {fmt_size(len(glb_bytes))} | base64 {fmt_size(len(glb_b64))}")
    if albedo_bytes:
        print(f"  albedo.jpg   : raw {fmt_size(len(albedo_bytes))} | base64 {fmt_size(len(albedo_b64))}")
    if assets_bytes:
        print(f"  assets.glb   : raw {fmt_size(len(assets_bytes))} | base64 {fmt_size(len(assets_b64))}")
    print(f"  normal.png   : raw {fmt_size(len(normal_bytes))} | base64 {fmt_size(len(normal_b64))}")
    print(f"  cavity.jpg   : raw {fmt_size(len(cavity_bytes))} | base64 {fmt_size(len(cavity_b64))}")
    print(f"  detail.jpg   : raw {fmt_size(len(detail_bytes))} | base64 {fmt_size(len(detail_b64))}")
    if photo_bytes:
        print(f"  photo.jpg    : raw {fmt_size(len(photo_bytes))} | base64 {fmt_size(len(photo_b64))}")
    print(f"Wrote {out_path}: {fmt_size(len(html_bytes))}")


if __name__ == "__main__":
    main()
