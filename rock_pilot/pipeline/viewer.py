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
    background: #c8dae8;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  canvas {
    display: block;
    width: 100%;
    height: 100%;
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
<div id="ui">
  <div class="row">
    <button id="btn-far" type="button" class="active">Far</button>
    <button id="btn-drone" type="button">Drone</button>
    <button id="btn-standing" type="button">Standing</button>
    <button id="btn-top" type="button">Top</button>
    <label><input id="chk-clay" type="checkbox">Clay</label>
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
const NORMAL_B64 = "__NORMAL_B64__";
const CAVITY_B64 = "__CAVITY_B64__";
const DETAIL_B64 = "__DETAIL_B64__";

const sizeM = Number(META.size_m);
const waterZ = Number(META.water_z);
const DEG = Math.PI / 180.0;

const SKY_ZENITH = new THREE.Color(0x88b0d8);
const SKY_MID = new THREE.Color(0xc2d6e8);
const SKY_HORIZON = new THREE.Color(0xefe4d6);
const SKY_GROUND = new THREE.Color(0x52504c);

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
  40,
  window.innerWidth / window.innerHeight,
  0.15,
  Math.max(2000, sizeM * 30)
);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.minDistance = 3.0;
controls.maxDistance = 2.5 * sizeM;
controls.maxPolarAngle = Math.PI * 0.495;

const viewerState = {
  scene,
  camera,
  renderer,
  controls,
  ready: false
};
window.__viewer = viewerState;

// Low warm sun: elevation 18 deg, from west-south-west (22.5 deg south of west)
const sunElev = 18.0 * DEG;
const wswAngle = 22.5 * DEG;
const sunDir = new THREE.Vector3(
  -Math.cos(wswAngle) * Math.cos(sunElev),
  Math.sin(sunElev),
  Math.sin(wswAngle) * Math.cos(sunElev)
).normalize();

const sunLight = new THREE.DirectionalLight(0xffe2c0, 3.2);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(4096, 4096);
sunLight.shadow.bias = -0.00025;
sunLight.shadow.normalBias = Math.max(0.015, sizeM * 0.00055);
scene.add(sunLight);
scene.add(sunLight.target);

const hemiLight = new THREE.HemisphereLight(0xbfd3e6, 0x6b6258, 0.9);
scene.add(hemiLight);

function createSkyMaterial(sunDirection, includeSunGlow) {
  return new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      uZenith: { value: SKY_ZENITH },
      uMid: { value: SKY_MID },
      uHorizon: { value: SKY_HORIZON },
      uGround: { value: SKY_GROUND },
      uSunDir: { value: sunDirection.clone() },
      uSunGlow: { value: includeSunGlow ? 1.0 : 0.35 }
    },
    vertexShader: `
      varying vec3 vWorldDir;
      void main() {
        vWorldDir = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 uZenith;
      uniform vec3 uMid;
      uniform vec3 uHorizon;
      uniform vec3 uGround;
      uniform vec3 uSunDir;
      uniform float uSunGlow;
      varying vec3 vWorldDir;
      void main() {
        vec3 dir = normalize(vWorldDir);
        float y = dir.y;
        vec3 col;
        if (y >= 0.0) {
          float t1 = smoothstep(0.0, 0.24, y);
          float t2 = smoothstep(0.18, 0.88, y);
          col = mix(uHorizon, uMid, t1);
          col = mix(col, uZenith, t2);
        } else {
          float tg = smoothstep(0.0, -0.18, y);
          col = mix(uHorizon, uGround, tg);
        }
        float sunAmt = max(dot(dir, normalize(uSunDir)), 0.0);
        col += vec3(1.0, 0.87, 0.70) * pow(sunAmt, 14.0) * 0.14 * uSunGlow;
        gl_FragColor = vec4(col, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `
  });
}

// Sky sphere
const skyRadius = Math.max(600, sizeM * 14);
const skySphere = new THREE.Mesh(
  new THREE.SphereGeometry(skyRadius, 40, 24),
  createSkyMaterial(sunDir, true)
);
skySphere.frustumCulled = false;
scene.add(skySphere);

// PMREM environment generated from the same sky gradient colours
{
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  const envSphere = new THREE.Mesh(
    new THREE.SphereGeometry(50, 32, 16),
    createSkyMaterial(sunDir, false)
  );
  envScene.add(envSphere);
  const envRT = pmrem.fromScene(envScene, 0.04);
  scene.environment = envRT.texture;
  envSphere.geometry.dispose();
  envSphere.material.dispose();
  pmrem.dispose();
}

// Flat dark-grey disc under the rock fading smoothly into the horizon haze
const discRadius = Math.max(sizeM * 8.0, 260.0);
const discUniforms = {
  uDiscCenterXZ: { value: new THREE.Vector2(0, 0) },
  uFadeStart: { value: Math.max(sizeM * 0.85, 10.0) },
  uFadeEnd: { value: discRadius * 0.72 },
  uHazeColor: { value: SKY_HORIZON.clone() }
};
const discMat = new THREE.MeshLambertMaterial({
  color: 0x3b3d40
});
discMat.customProgramCacheKey = () => 'ground-disc-v1';
discMat.onBeforeCompile = (shader) => {
  shader.uniforms.uDiscCenterXZ = discUniforms.uDiscCenterXZ;
  shader.uniforms.uFadeStart = discUniforms.uFadeStart;
  shader.uniforms.uFadeEnd = discUniforms.uFadeEnd;
  shader.uniforms.uHazeColor = discUniforms.uHazeColor;

  shader.vertexShader = shader.vertexShader
    .replace(
      '#include <common>',
      `#include <common>
      varying vec3 vDiscWorldPos;`
    )
    .replace(
      '#include <project_vertex>',
      `#include <project_vertex>
      vDiscWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;`
    );

  shader.fragmentShader = shader.fragmentShader
    .replace(
      '#include <common>',
      `#include <common>
      uniform vec2 uDiscCenterXZ;
      uniform float uFadeStart;
      uniform float uFadeEnd;
      uniform vec3 uHazeColor;
      varying vec3 vDiscWorldPos;`
    )
    .replace(
      '#include <dithering_fragment>',
      `float discDist = length(vDiscWorldPos.xz - uDiscCenterXZ);
      float hazeT = smoothstep(uFadeStart, uFadeEnd, discDist);
      gl_FragColor.rgb = mix(gl_FragColor.rgb, uHazeColor, hazeT);
      #include <dithering_fragment>`
    );
};

const discMesh = new THREE.Mesh(
  new THREE.CircleGeometry(discRadius, 96),
  discMat
);
discMesh.rotation.x = -Math.PI * 0.5;
discMesh.position.y = waterZ - 0.02;
discMesh.receiveShadow = true;
scene.add(discMesh);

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

function raycastSurfaceY(meshes, x, z, maxY) {
  raycaster.set(new THREE.Vector3(x, maxY + 10.0, z), downDir);
  const hits = raycaster.intersectObjects(meshes, false);
  if (hits.length > 0) {
    return hits[0].point.y;
  }
  return null;
}

const statsEl = document.getElementById('stats');
const btnFar = document.getElementById('btn-far');
const btnDrone = document.getElementById('btn-drone');
const btnStanding = document.getElementById('btn-standing');
const btnTop = document.getElementById('btn-top');
const chkClay = document.getElementById('chk-clay');
const presetButtons = [btnFar, btnDrone, btnStanding, btnTop];

function setActiveButton(activeBtn) {
  for (const b of presetButtons) {
    b.classList.toggle('active', b === activeBtn);
  }
}

let modelLoaded = false;
let triangleCount = 0;
let rockCenter = new THREE.Vector3(0, waterZ + 1.0, 0);
let rockBox = new THREE.Box3();
let rockMeshes = [];
const rockMaterialPairs = [];

function applyFarView() {
  setActiveButton(btnFar);
  const dist = 0.9 * sizeM;
  const elev = 20.0 * DEG;
  const horiz = dist * Math.cos(elev);
  const vert = dist * Math.sin(elev);
  controls.target.copy(rockCenter);
  camera.position.set(
    rockCenter.x - horiz * Math.SQRT1_2,
    rockCenter.y + vert,
    rockCenter.z + horiz * Math.SQRT1_2
  );
  controls.update();
}

function applyDroneView() {
  setActiveButton(btnDrone);
  const dist = 0.72 * sizeM;
  const elev = 42.0 * DEG;
  const horiz = dist * Math.cos(elev);
  const vert = dist * Math.sin(elev);
  controls.target.copy(rockCenter);
  camera.position.set(
    rockCenter.x - horiz * 0.62,
    rockCenter.y + vert,
    rockCenter.z + horiz * 0.78
  );
  controls.update();
}

function applyStandingView() {
  setActiveButton(btnStanding);
  // Locate southern shore above waterZ along centre X
  let southShoreZ = rockBox.max.z;
  const samples = 48;
  for (let i = 0; i <= samples; i++) {
    const z = THREE.MathUtils.lerp(rockBox.max.z, rockCenter.z, i / samples);
    const y = raycastSurfaceY(rockMeshes, rockCenter.x, z, rockBox.max.y);
    if (y !== null && y >= waterZ + 0.02) {
      southShoreZ = z;
      break;
    }
  }

  let standX = rockCenter.x;
  let standZ = rockCenter.z + 0.35 * (southShoreZ - rockCenter.z);
  let surfY = raycastSurfaceY(rockMeshes, standX, standZ, rockBox.max.y);

  if (surfY === null || surfY < waterZ) {
    // Search nearby spiral for valid dry rock surface
    const step = Math.max(0.3, sizeM * 0.02);
    outer: for (let r = 1; r <= 12; r++) {
      for (let a = 0; a < 12; a++) {
        const ang = (a / 12) * Math.PI * 2.0;
        const tx = standX + Math.cos(ang) * step * r;
        const tz = standZ + Math.sin(ang) * step * r;
        const ty = raycastSurfaceY(rockMeshes, tx, tz, rockBox.max.y);
        if (ty !== null && ty >= waterZ + 0.02) {
          standX = tx;
          standZ = tz;
          surfY = ty;
          break outer;
        }
      }
    }
  }
  if (surfY === null) {
    surfY = Math.max(waterZ + 0.5, rockCenter.y);
  }

  const eyePos = new THREE.Vector3(standX, surfY + 1.7, standZ);
  const nwDir = new THREE.Vector3(-Math.SQRT1_2, 0.0, -Math.SQRT1_2);
  const lookDist = Math.max(4.5, Math.min(sizeM * 0.28, 18.0));
  const targetX = standX + nwDir.x * lookDist;
  const targetZ = standZ + nwDir.z * lookDist;
  const aheadY = raycastSurfaceY(rockMeshes, targetX, targetZ, rockBox.max.y);

  let targetY = eyePos.y - lookDist * 0.06;
  if (aheadY !== null) {
    const desired = aheadY + 0.65;
    targetY = THREE.MathUtils.clamp(desired, eyePos.y - lookDist * 0.18, eyePos.y + lookDist * 0.10);
  }

  camera.position.copy(eyePos);
  controls.target.set(targetX, targetY, targetZ);
  controls.update();
}

function applyTopView() {
  setActiveButton(btnTop);
  controls.target.copy(rockCenter);
  camera.position.set(
    rockCenter.x,
    rockCenter.y + 1.55 * sizeM,
    rockCenter.z + 0.008 * sizeM
  );
  controls.update();
}

btnFar.addEventListener('click', applyFarView);
btnDrone.addEventListener('click', applyDroneView);
btnStanding.addEventListener('click', applyStandingView);
btnTop.addEventListener('click', applyTopView);

chkClay.addEventListener('change', () => {
  const useClay = chkClay.checked;
  for (const pair of rockMaterialPairs) {
    pair.mesh.material = useClay ? pair.clayMat : pair.rockMat;
  }
});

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

  const [worldNormalTex, cavityTex, detailTex] = await Promise.all([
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
    })
  ]);

  const clayMat = createClayMaterial(worldNormalTex);

  triangleCount = 0;
  for (const mesh of rockMeshes) {
    const geom = mesh.geometry;
    triangleCount += geom.index
      ? Math.round(geom.index.count / 3)
      : Math.round(geom.attributes.position.count / 3);

    const origMat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
    const baseMap = origMat && origMat.map ? origMat.map : null;
    if (baseMap) {
      baseMap.anisotropy = maxAniso;
    }
    const baseColor = origMat && origMat.color ? origMat.color : null;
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

  discMesh.position.set(rockCenter.x, waterZ - 0.02, rockCenter.z);
  discUniforms.uDiscCenterXZ.value.set(rockCenter.x, rockCenter.z);

  fitShadowCameraToBox(sunLight, rockBox, sunDir);
  applyFarView();

  modelLoaded = true;
  statsEl.textContent = triangleCount.toLocaleString() + ' tris · -- fps';
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

let frameCount = 0;
let fpsLastTime = performance.now();
let currentFps = 0;

function animate(now) {
  requestAnimationFrame(animate);

  // Dynamically limit polar angle so camera can never go below the disc
  const minCamY = waterZ + 0.14;
  const dist = Math.max(camera.position.distanceTo(controls.target), 0.1);
  const clearance = controls.target.y - minCamY;
  if (clearance > 0.0) {
    const cosLimit = THREE.MathUtils.clamp(-clearance / dist, -0.96, 0.96);
    controls.maxPolarAngle = Math.min(Math.PI * 0.58, Math.acos(cosLimit));
  } else {
    controls.maxPolarAngle = Math.PI * 0.492;
  }

  controls.update();

  if (camera.position.y < minCamY) {
    camera.position.y = minCamY;
    camera.lookAt(controls.target);
  }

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

    meta = json.loads(required["meta"].read_text(encoding="utf-8"))
    for key in ("size_m", "res", "water_z"):
        if key not in meta:
            raise KeyError(f"meta.json is missing required key: {key}")

    size_m = float(meta["size_m"])
    res = int(meta["res"])
    water_z = float(meta["water_z"])
    pixel_size = size_m / float(res)
    print(f"Loaded meta.json: size_m={size_m:.3f}, res={res}, water_z={water_z:.3f}, pixel_size={pixel_size:.5f} m")

    height = np.load(required["height"]).astype(np.float32)
    if height.ndim != 2:
        raise ValueError(f"Expected 2D height.npy, got shape {height.shape}")
    if not np.all(np.isfinite(height)):
        finite_min = float(np.nanmin(height[np.isfinite(height)])) if np.any(np.isfinite(height)) else water_z
        height = np.where(np.isfinite(height), height, finite_min).astype(np.float32)
    print(f"Loaded height.npy: shape={height.shape}, min={float(height.min()):.3f} m, max={float(height.max()):.3f} m")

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

    glb_bytes = required["glb"].read_bytes()

    glb_b64 = base64.b64encode(glb_bytes).decode("ascii")
    normal_b64 = base64.b64encode(normal_bytes).decode("ascii")
    cavity_b64 = base64.b64encode(cavity_bytes).decode("ascii")
    detail_b64 = base64.b64encode(detail_bytes).decode("ascii")

    meta_payload = {
        "size_m": size_m,
        "res": res,
        "water_z": water_z,
    }

    html = (
        HTML_TEMPLATE
        .replace("__META_JSON__", json.dumps(meta_payload))
        .replace("__DETAIL_MEAN_JSON__", json.dumps(detail_mean))
        .replace("__GLB_B64__", glb_b64)
        .replace("__NORMAL_B64__", normal_b64)
        .replace("__CAVITY_B64__", cavity_b64)
        .replace("__DETAIL_B64__", detail_b64)
    )

    out_path = work / "viewer.html"
    html_bytes = html.encode("utf-8")
    out_path.write_bytes(html_bytes)

    print("Embedded part sizes:")
    print(f"  rock.glb     : raw {fmt_size(len(glb_bytes))} | base64 {fmt_size(len(glb_b64))}")
    print(f"  normal.png   : raw {fmt_size(len(normal_bytes))} | base64 {fmt_size(len(normal_b64))}")
    print(f"  cavity.jpg   : raw {fmt_size(len(cavity_bytes))} | base64 {fmt_size(len(cavity_b64))}")
    print(f"  detail.jpg   : raw {fmt_size(len(detail_bytes))} | base64 {fmt_size(len(detail_b64))}")
    print(f"Wrote {out_path}: {fmt_size(len(html_bytes))}")


if __name__ == "__main__":
    main()
