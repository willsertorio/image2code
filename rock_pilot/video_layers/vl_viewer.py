#!/usr/bin/env python3
"""Generate the interactive 3D video-layers web viewer from a pack directory."""

from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import sys
from pathlib import Path

ASSET_FILES = ("clip.mp4", "clip.webm", "depth.bin", "far.bin", "fill.bin")

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=no">
<title>__TITLE__</title>
<style>
  html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: #000;
    touch-action: none;
    user-select: none;
    -webkit-user-select: none;
  }
  canvas {
    display: block;
    width: 100%;
    height: 100%;
  }
  #hud {
    position: fixed;
    left: 50%;
    bottom: 20px;
    transform: translateX(-50%);
    display: none;
    gap: 8px;
    padding: 8px 12px;
    border-radius: 999px;
    background: rgba(15, 18, 22, 0.72);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.35);
    z-index: 10;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }
  #hud.visible {
    display: flex;
    align-items: center;
  }
  #hud button {
    appearance: none;
    border: 1px solid rgba(255, 255, 255, 0.2);
    background: rgba(255, 255, 255, 0.08);
    color: #f2f4f8;
    font-size: 13px;
    line-height: 1;
    padding: 8px 12px;
    border-radius: 999px;
    cursor: pointer;
    white-space: nowrap;
  }
  #hud button:hover {
    background: rgba(255, 255, 255, 0.18);
  }
  #hud button:active {
    background: rgba(255, 255, 255, 0.26);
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
<video id="clipVideo" muted loop playsinline preload="auto" crossorigin="anonymous" style="display:none">
  <source src="clip.mp4" type="video/mp4">
  <source src="clip.webm" type="video/webm">
</video>
<div id="hud" role="toolbar" aria-label="Viewer controls">
  <button id="btnPlayPause" type="button">Pause</button>
  <button id="btnLeft" type="button">Left</button>
  <button id="btnRight" type="button">Right</button>
  <button id="btnClip" type="button">Clip view</button>
</div>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const META = __META_JSON__;
const CONFIG = __CONFIG_JSON__;

window.__ready = false;

function fail(err) {
  const msg = err && err.message ? err.message : String(err);
  if (!window.__error) {
    window.__error = msg;
  }
  console.error('[vl_viewer]', msg);
}

window.addEventListener('error', (ev) => {
  fail(ev.error || ev.message || 'Unhandled error');
});
window.addEventListener('unhandledrejection', (ev) => {
  fail(ev.reason || 'Unhandled promise rejection');
});

const params = new URLSearchParams(window.location.search);
const tParam = params.get('t');
const hasTargetTime = tParam !== null && tParam !== '';
const targetTime = hasTargetTime ? Number(tParam) : null;
const viewParam = (params.get('view') || 'clip').toLowerCase();
// ui=0 is accepted and ignored (UI is hidden by default).

const DEG2RAD = Math.PI / 180;
const orbitRad = CONFIG.orbitDeg * DEG2RAD;
const upRad = CONFIG.upDeg * DEG2RAD;
const downRad = CONFIG.downDeg * DEG2RAD;

const video = document.getElementById('clipVideo');
const hud = document.getElementById('hud');
const btnPlayPause = document.getElementById('btnPlayPause');
const btnLeft = document.getElementById('btnLeft');
const btnRight = document.getElementById('btnRight');
const btnClip = document.getElementById('btnClip');

const renderer = new THREE.WebGLRenderer({
  antialias: true,
  preserveDrawingBuffer: hasTargetTime,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;

const bg = Array.isArray(META.background) && META.background.length >= 3
  ? META.background
  : [0, 0, 0];
const bgScale = Math.max(bg[0], bg[1], bg[2]) > 1 ? 1 / 255 : 1;
const bgColor = new THREE.Color().setRGB(
  bg[0] * bgScale,
  bg[1] * bgScale,
  bg[2] * bgScale,
  THREE.SRGBColorSpace,
);
renderer.setClearColor(bgColor, 1);
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();

const clipW = META.width;
const clipH = META.height;
const halfW = (clipW - 1) * 0.5;
const halfH = (clipH - 1) * 0.5;
const focalPx = META.f_px;

const nearPlane = Math.max(0.01, Math.min(0.1, 0.2 / Math.max(META.inv_max, 0.01)));
const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, nearPlane, 2000);
camera.position.set(0, 0, 0);
camera.up.set(0, 1, 0);

function updateCameraProjection() {
  const w = Math.max(1, window.innerWidth);
  const h = Math.max(1, window.innerHeight);
  const aspect = w / h;
  const tanHalfY = Math.min(halfH / focalPx, (halfW / focalPx) / aspect);
  camera.aspect = aspect;
  camera.fov = 2 * Math.atan(tanHalfY) * (180 / Math.PI);
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}
updateCameraProjection();

const controls = new OrbitControls(camera, renderer.domElement);
controls.enablePan = false;
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.rotateSpeed = 0.35;
controls.zoomSpeed = 0.3;
controls.minAzimuthAngle = -orbitRad;
controls.maxAzimuthAngle = orbitRad;
controls.minPolarAngle = Math.PI * 0.5 - upRad;
controls.maxPolarAngle = Math.PI * 0.5 + downRad;
controls.enabled = false;

const videoTex = new THREE.VideoTexture(video);
videoTex.colorSpace = THREE.SRGBColorSpace;
videoTex.minFilter = THREE.LinearFilter;
videoTex.magFilter = THREE.LinearFilter;
videoTex.generateMipmaps = false;

let mediaTime = 0;
let hasMediaTime = false;
if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) {
  const onVideoFrame = (_now, metadata) => {
    mediaTime = metadata.mediaTime;
    hasMediaTime = true;
    video.requestVideoFrameCallback(onVideoFrame);
  };
  video.requestVideoFrameCallback(onVideoFrame);
}
video.addEventListener('seeking', () => {
  hasMediaTime = false;
});

function getClipTime() {
  if (hasTargetTime && Number.isFinite(targetTime) && video.paused) {
    return hasMediaTime ? mediaTime : video.currentTime;
  }
  return hasMediaTime ? mediaTime : video.currentTime;
}

function getFrameSample(t) {
  const maxFrame = Math.max(0, META.n_frames - 1);
  const p = Math.max(0, Math.min(maxFrame, t * META.depth_fps));
  const layer0 = Math.floor(p);
  const layer1 = Math.min(maxFrame, layer0 + 1);
  const frac = p - layer0;
  return { layer0, layer1, frac };
}

function getPivotZ(layer0, layer1, frac) {
  const arr = META.pivot_z;
  if (Array.isArray(arr) && arr.length > 0) {
    const p0 = arr[Math.min(layer0, arr.length - 1)];
    const p1 = arr[Math.min(layer1, arr.length - 1)];
    return Math.max(0.1, p0 * (1 - frac) + p1 * frac);
  }
  return Math.max(0.1, Number(arr) || 5.0);
}

const commonUniforms = {
  uVideo: { value: videoTex },
  uDepthTex: { value: null },
  uFarTex: { value: null },
  uFillTex: { value: null },
  uLayer0: { value: 0 },
  uLayer1: { value: 0 },
  uLayerFrac: { value: 0 },
  uGridW: { value: META.grid_w },
  uGridH: { value: META.grid_h },
  uClipW: { value: clipW },
  uClipH: { value: clipH },
  uFocalPx: { value: focalPx },
  uZSky: { value: 1000.0 },
};

const FRAG_SHADER = `
uniform sampler2D uVideo;
in vec2 vUv;
void main() {
  gl_FragColor = texture(uVideo, vUv);
  #include <colorspace_fragment>
}
`;

const VERT_COMMON = `
precision highp sampler2DArray;
uniform sampler2DArray uDepthTex;
uniform int uLayer0;
uniform int uLayer1;
uniform float uLayerFrac;
uniform float uGridW;
uniform float uGridH;
uniform float uClipW;
uniform float uClipH;
uniform float uFocalPx;
uniform float uZSky;

float sampleArray(sampler2DArray tex, vec2 g) {
  vec2 uv = (g + 0.5) / vec2(uGridW, uGridH);
  float d0 = texture(tex, vec3(uv, float(uLayer0))).r;
  float d1 = texture(tex, vec3(uv, float(uLayer1))).r;
  return mix(d0, d1, uLayerFrac);
}

vec3 rayPos(vec2 g, float inv) {
  float z = 1.0 / max(inv, 1.0 / uZSky);
  vec2 uv01 = g / vec2(uGridW - 1.0, uGridH - 1.0);
  float u = uv01.x * (uClipW - 1.0);
  float v = uv01.y * (uClipH - 1.0);
  float cx = (uClipW - 1.0) * 0.5;
  float cy = (uClipH - 1.0) * 0.5;
  return vec3(
    (u - cx) / uFocalPx * z,
    -(v - cy) / uFocalPx * z,
    -z
  );
}
`;

const VERT_FRONT = VERT_COMMON + `
in vec2 aGrid;
in vec2 aCell;
out vec2 vUv;

void main() {
  float invFloor = 1.0 / uZSky;
  float e00 = max(sampleArray(uDepthTex, aCell + vec2(0.0, 0.0)), invFloor);
  float e10 = max(sampleArray(uDepthTex, aCell + vec2(1.0, 0.0)), invFloor);
  float e01 = max(sampleArray(uDepthTex, aCell + vec2(0.0, 1.0)), invFloor);
  float e11 = max(sampleArray(uDepthTex, aCell + vec2(1.0, 1.0)), invFloor);

  float eMax = max(max(e00, e10), max(e01, e11));
  float eMin = min(min(e00, e10), min(e01, e11));

  float useInv = (eMax <= eMin * 1.06)
    ? max(sampleArray(uDepthTex, aGrid), invFloor)
    : eMax;

  vec3 pos = rayPos(aGrid, useInv);
  vUv = vec2(aGrid.x / (uGridW - 1.0), 1.0 - aGrid.y / (uGridH - 1.0));
  gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
}
`;

const VERT_FAR_SEAM = VERT_COMMON + `
in vec2 aGrid;
in vec2 aCell;
out vec2 vUv;

void main() {
  float invFloor = 1.0 / uZSky;
  float e00 = max(sampleArray(uDepthTex, aCell + vec2(0.0, 0.0)), invFloor);
  float e10 = max(sampleArray(uDepthTex, aCell + vec2(1.0, 0.0)), invFloor);
  float e01 = max(sampleArray(uDepthTex, aCell + vec2(0.0, 1.0)), invFloor);
  float e11 = max(sampleArray(uDepthTex, aCell + vec2(1.0, 1.0)), invFloor);

  float eMax = max(max(e00, e10), max(e01, e11));
  float eMin = min(min(e00, e10), min(e01, e11));

  vUv = vec2(aGrid.x / (uGridW - 1.0), 1.0 - aGrid.y / (uGridH - 1.0));
  if (eMax <= eMin * 1.06) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  vec3 pos = rayPos(aGrid, eMin);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
}
`;

const VERT_BACKING = `
precision highp sampler2DArray;
uniform sampler2DArray uFarTex;
uniform sampler2DArray uFillTex;
uniform int uLayer0;
uniform int uLayer1;
uniform float uLayerFrac;
uniform float uGridW;
uniform float uGridH;
uniform float uClipW;
uniform float uClipH;
uniform float uFocalPx;
uniform float uZSky;

in vec2 aGrid;
out vec2 vUv;

float sampleArray(sampler2DArray tex, vec2 g) {
  vec2 uv = (g + 0.5) / vec2(uGridW, uGridH);
  float d0 = texture(tex, vec3(uv, float(uLayer0))).r;
  float d1 = texture(tex, vec3(uv, float(uLayer1))).r;
  return mix(d0, d1, uLayerFrac);
}

vec3 rayPos(vec2 g, float inv) {
  float z = 1.0 / max(inv, 1.0 / uZSky);
  vec2 uv01 = g / vec2(uGridW - 1.0, uGridH - 1.0);
  float u = uv01.x * (uClipW - 1.0);
  float v = uv01.y * (uClipH - 1.0);
  float cx = (uClipW - 1.0) * 0.5;
  float cy = (uClipH - 1.0) * 0.5;
  return vec3(
    (u - cx) / uFocalPx * z,
    -(v - cy) / uFocalPx * z,
    -z
  );
}

void main() {
  float farInv = sampleArray(uFarTex, aGrid);
  vec3 pos = rayPos(aGrid, farInv) * 1.002;

  int fillLayer = (uLayerFrac < 0.5) ? uLayer0 : uLayer1;
  vec2 texUv = (aGrid + 0.5) / vec2(uGridW, uGridH);
  vec2 fillOff = texture(uFillTex, vec3(texUv, float(fillLayer))).rg;
  vec2 sampleGrid = aGrid + fillOff;
  vUv = vec2(
    clamp(sampleGrid.x / (uGridW - 1.0), 0.0, 1.0),
    clamp(1.0 - sampleGrid.y / (uGridH - 1.0), 0.0, 1.0)
  );
  gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
}
`;

function buildCellGeometry(gridW, gridH) {
  const cellsX = gridW - 1;
  const cellsY = gridH - 1;
  const nVerts = cellsX * cellsY * 6;
  const positions = new Float32Array(nVerts * 3);
  const aGrid = new Float32Array(nVerts * 2);
  const aCell = new Float32Array(nVerts * 2);

  let p = 0;
  let g = 0;
  let c = 0;
  for (let cj = 0; cj < cellsY; cj++) {
    for (let ci = 0; ci < cellsX; ci++) {
      const verts = [
        [ci, cj],
        [ci, cj + 1],
        [ci + 1, cj],
        [ci + 1, cj],
        [ci, cj + 1],
        [ci + 1, cj + 1],
      ];
      for (let k = 0; k < 6; k++) {
        const vx = verts[k][0];
        const vy = verts[k][1];
        positions[p++] = vx;
        positions[p++] = vy;
        positions[p++] = 0;
        aGrid[g++] = vx;
        aGrid[g++] = vy;
        aCell[c++] = ci;
        aCell[c++] = cj;
      }
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('aGrid', new THREE.BufferAttribute(aGrid, 2));
  geom.setAttribute('aCell', new THREE.BufferAttribute(aCell, 2));
  return geom;
}

function buildBackingGeometry(gridW, gridH) {
  const nVerts = gridW * gridH;
  const positions = new Float32Array(nVerts * 3);
  const aGrid = new Float32Array(nVerts * 2);

  let p = 0;
  let g = 0;
  for (let j = 0; j < gridH; j++) {
    for (let i = 0; i < gridW; i++) {
      positions[p++] = i;
      positions[p++] = j;
      positions[p++] = 0;
      aGrid[g++] = i;
      aGrid[g++] = j;
    }
  }

  const cellsX = gridW - 1;
  const cellsY = gridH - 1;
  const indices = nVerts > 65535
    ? new Uint32Array(cellsX * cellsY * 6)
    : new Uint16Array(cellsX * cellsY * 6);

  let idx = 0;
  for (let j = 0; j < cellsY; j++) {
    for (let i = 0; i < cellsX; i++) {
      const v00 = j * gridW + i;
      const v10 = v00 + 1;
      const v01 = v00 + gridW;
      const v11 = v01 + 1;
      indices[idx++] = v00;
      indices[idx++] = v01;
      indices[idx++] = v10;
      indices[idx++] = v10;
      indices[idx++] = v01;
      indices[idx++] = v11;
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('aGrid', new THREE.BufferAttribute(aGrid, 2));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));
  return geom;
}

async function fetchBinary(url) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${url}: HTTP ${resp.status}`);
  }
  return resp.arrayBuffer();
}

function makeDepthArrayTexture(uint16Arr, lut, gridW, gridH, nFrames) {
  const halfArr = new Uint16Array(uint16Arr.length);
  for (let i = 0; i < uint16Arr.length; i++) {
    halfArr[i] = lut[uint16Arr[i]];
  }
  const tex = new THREE.DataArrayTexture(halfArr, gridW, gridH, nFrames);
  tex.format = THREE.RedFormat;
  tex.type = THREE.HalfFloatType;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

function makeFillArrayTexture(int8Arr, gridW, gridH, nFrames) {
  const halfLut = new Uint16Array(256);
  for (let i = -128; i <= 127; i++) {
    halfLut[i + 128] = THREE.DataUtils.toHalfFloat(i);
  }
  const halfArr = new Uint16Array(int8Arr.length);
  for (let i = 0; i < int8Arr.length; i++) {
    halfArr[i] = halfLut[int8Arr[i] + 128];
  }
  const tex = new THREE.DataArrayTexture(halfArr, gridW, gridH, nFrames);
  tex.format = THREE.RGFormat;
  tex.type = THREE.HalfFloatType;
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

// Playback, camera, and ease state
let isPlaying = false;
let currentPivotZ = getPivotZ(0, 0, 0);
let easeState = null;

function setClipViewPose(pivotZ) {
  currentPivotZ = pivotZ;
  controls.target.set(0, 0, -pivotZ);
  controls.minDistance = 0.9 * pivotZ;
  controls.maxDistance = 1.1 * pivotZ;
  camera.position.set(0, 0, 0);
  camera.lookAt(0, 0, -pivotZ);
}

function setSphericalPose(theta, phi, radius, pivotZ) {
  currentPivotZ = pivotZ;
  controls.target.set(0, 0, -pivotZ);
  controls.minDistance = 0.9 * pivotZ;
  controls.maxDistance = 1.1 * pivotZ;
  const sph = new THREE.Spherical(radius, phi, theta);
  const offset = new THREE.Vector3().setFromSpherical(sph);
  camera.position.copy(controls.target).add(offset);
  camera.lookAt(controls.target);
}

function getCurrentSpherical() {
  const offset = camera.position.clone().sub(controls.target);
  return new THREE.Spherical().setFromVector3(offset);
}

function easeInOutCubic(x) {
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

function startEase(toTheta, toPhi, toRadius, durationSec, onComplete = null) {
  const from = getCurrentSpherical();
  easeState = {
    startTime: performance.now(),
    durationMs: durationSec * 1000,
    fromTheta: from.theta,
    fromPhi: from.phi,
    fromRadius: from.radius,
    toTheta,
    toPhi,
    toRadius,
    onComplete,
  };
}

function syncHudLabel() {
  btnPlayPause.textContent = isPlaying ? 'Pause' : 'Play';
}

function pauseForOrbit() {
  easeState = null;
  if (isPlaying) {
    video.pause();
    isPlaying = false;
  }
  const sample = getFrameSample(getClipTime());
  const pz = getPivotZ(sample.layer0, sample.layer1, sample.frac);
  setClipViewPose(pz);
  controls.enabled = true;
  controls.enableDamping = false;
  controls.update();
  controls.enableDamping = true;
  syncHudLabel();
}

function resumePlaybackWithEase() {
  if (isPlaying) return;
  const pz = currentPivotZ;
  const sph = getCurrentSpherical();
  const alreadyAtClip =
    Math.abs(sph.theta) < 1e-4 &&
    Math.abs(sph.phi - Math.PI * 0.5) < 1e-4 &&
    Math.abs(sph.radius - pz) < 1e-4;

  const finishResume = () => {
    easeState = null;
    controls.enabled = false;
    setClipViewPose(currentPivotZ);
    isPlaying = true;
    syncHudLabel();
    video.play().catch((err) => fail(err));
  };

  if (alreadyAtClip) {
    finishResume();
  } else {
    controls.enabled = false;
    startEase(0, Math.PI * 0.5, pz, 0.5, finishResume);
  }
}

function togglePlayPause() {
  if (isPlaying) {
    pauseForOrbit();
  } else {
    resumePlaybackWithEase();
  }
}

function applyViewPreset(name, pivotZ) {
  let theta = 0;
  let phi = Math.PI * 0.5;
  switch (name) {
    case 'halfleft':
      theta = -0.5 * orbitRad;
      break;
    case 'left':
      theta = -orbitRad;
      break;
    case 'halfright':
      theta = 0.5 * orbitRad;
      break;
    case 'right':
      theta = orbitRad;
      break;
    case 'high':
      phi = Math.PI * 0.5 - upRad;
      break;
    case 'clip':
    default:
      theta = 0;
      phi = Math.PI * 0.5;
      break;
  }
  setSphericalPose(theta, phi, pivotZ, pivotZ);
  controls.enableDamping = false;
  controls.update();
  controls.enableDamping = true;
}

controls.addEventListener('start', () => {
  if (easeState) {
    easeState = null;
  }
});

// Click/tap without dragging toggles play/pause
let pointerDownPos = null;
renderer.domElement.addEventListener('pointerdown', (ev) => {
  if (ev.button !== 0 && ev.pointerType === 'mouse') return;
  pointerDownPos = { x: ev.clientX, y: ev.clientY };
});
renderer.domElement.addEventListener('pointerup', (ev) => {
  if (!pointerDownPos) return;
  const dx = ev.clientX - pointerDownPos.x;
  const dy = ev.clientY - pointerDownPos.y;
  pointerDownPos = null;
  if (Math.hypot(dx, dy) < 6) {
    togglePlayPause();
  }
});

window.addEventListener('keydown', (ev) => {
  if (ev.code === 'Space') {
    ev.preventDefault();
    togglePlayPause();
  } else if (ev.key === 'h' || ev.key === 'H') {
    hud.classList.toggle('visible');
  }
});

btnPlayPause.addEventListener('click', (ev) => {
  ev.stopPropagation();
  togglePlayPause();
});
btnLeft.addEventListener('click', (ev) => {
  ev.stopPropagation();
  if (isPlaying) pauseForOrbit();
  controls.enabled = true;
  startEase(-orbitRad, Math.PI * 0.5, currentPivotZ, 0.8);
});
btnRight.addEventListener('click', (ev) => {
  ev.stopPropagation();
  if (isPlaying) pauseForOrbit();
  controls.enabled = true;
  startEase(orbitRad, Math.PI * 0.5, currentPivotZ, 0.8);
});
btnClip.addEventListener('click', (ev) => {
  ev.stopPropagation();
  if (isPlaying) return;
  controls.enabled = true;
  startEase(0, Math.PI * 0.5, currentPivotZ, 0.8);
});

window.addEventListener('resize', updateCameraProjection);

function waitForVideoLoaded(videoEl) {
  return new Promise((resolve, reject) => {
    if (videoEl.readyState >= 2) {
      resolve();
      return;
    }
    const sources = videoEl.querySelectorAll('source');
    const lastSource = sources.length > 0 ? sources[sources.length - 1] : null;
    const cleanup = () => {
      videoEl.removeEventListener('loadeddata', onLoaded);
      videoEl.removeEventListener('canplay', onLoaded);
      videoEl.removeEventListener('error', onErr);
      if (lastSource) lastSource.removeEventListener('error', onErr);
    };
    const onLoaded = () => {
      if (videoEl.readyState >= 2) {
        cleanup();
        resolve();
      }
    };
    const onErr = () => {
      cleanup();
      const code = videoEl.error ? videoEl.error.code : 'unknown';
      reject(new Error(`Video failed to load (code ${code})`));
    };
    videoEl.addEventListener('loadeddata', onLoaded);
    videoEl.addEventListener('canplay', onLoaded);
    videoEl.addEventListener('error', onErr);
    if (lastSource) lastSource.addEventListener('error', onErr);
    videoEl.load();
  });
}

function seekVideo(videoEl, sec) {
  return new Promise((resolve, reject) => {
    const clamped = Math.max(0, Math.min(META.duration || videoEl.duration || sec, sec));
    if (Math.abs(videoEl.currentTime - clamped) < 1e-4 && videoEl.readyState >= 2) {
      resolve();
      return;
    }
    const onSeeked = () => {
      cleanup();
      resolve();
    };
    const onErr = () => {
      cleanup();
      reject(new Error('Video seek failed'));
    };
    const cleanup = () => {
      videoEl.removeEventListener('seeked', onSeeked);
      videoEl.removeEventListener('error', onErr);
    };
    videoEl.addEventListener('seeked', onSeeked);
    videoEl.addEventListener('error', onErr);
    videoEl.currentTime = clamped;
  });
}

function nextFrame() {
  return new Promise((resolve) => requestAnimationFrame(resolve));
}

function updateDepthUniforms(t) {
  const sample = getFrameSample(t);
  commonUniforms.uLayer0.value = sample.layer0;
  commonUniforms.uLayer1.value = sample.layer1;
  commonUniforms.uLayerFrac.value = sample.frac;
  return sample;
}

function renderOnce() {
  const now = performance.now();
  if (easeState) {
    const raw = (now - easeState.startTime) / Math.max(1, easeState.durationMs);
    const t = Math.min(1, Math.max(0, raw));
    const k = easeInOutCubic(t);
    const theta = easeState.fromTheta + (easeState.toTheta - easeState.fromTheta) * k;
    const phi = easeState.fromPhi + (easeState.toPhi - easeState.fromPhi) * k;
    const radius = easeState.fromRadius + (easeState.toRadius - easeState.fromRadius) * k;
    setSphericalPose(theta, phi, radius, currentPivotZ);
    if (t >= 1) {
      const done = easeState.onComplete;
      easeState = null;
      if (done) {
        done();
      } else {
        controls.enableDamping = false;
        controls.update();
        controls.enableDamping = true;
      }
    }
  } else if (isPlaying) {
    const sample = updateDepthUniforms(getClipTime());
    const pz = getPivotZ(sample.layer0, sample.layer1, sample.frac);
    setClipViewPose(pz);
  } else if (controls.enabled) {
    controls.update();
  }

  renderer.render(scene, camera);
}

function animate() {
  requestAnimationFrame(animate);
  renderOnce();
}

async function init() {
  const [depthBuf, farBuf, fillBuf] = await Promise.all([
    fetchBinary('depth.bin'),
    fetchBinary('far.bin'),
    fetchBinary('fill.bin'),
  ]);

  const expectedCount = META.n_frames * META.grid_h * META.grid_w;
  if (depthBuf.byteLength !== expectedCount * 2) {
    throw new Error(`depth.bin size mismatch: got ${depthBuf.byteLength}, expected ${expectedCount * 2}`);
  }
  if (farBuf.byteLength !== expectedCount * 2) {
    throw new Error(`far.bin size mismatch: got ${farBuf.byteLength}, expected ${expectedCount * 2}`);
  }
  if (fillBuf.byteLength !== expectedCount * 2) {
    throw new Error(`fill.bin size mismatch: got ${fillBuf.byteLength}, expected ${expectedCount * 2}`);
  }

  const depthU16 = new Uint16Array(depthBuf);
  const farU16 = new Uint16Array(farBuf);
  const fillI8 = new Int8Array(fillBuf);

  let minNonZero = 65536;
  for (let i = 0; i < depthU16.length; i++) {
    const v = depthU16[i];
    if (v > 0 && v < minNonZero) {
      minNonZero = v;
    }
  }
  const minInv = minNonZero < 65536 ? (minNonZero / 65535.0) * META.inv_max : 0;
  const zSky = minInv > 0 ? 4.0 / minInv : 1000.0;
  commonUniforms.uZSky.value = zSky;

  camera.far = Math.max(1000.0, zSky * 2.5);
  camera.updateProjectionMatrix();

  const invLut = new Uint16Array(65536);
  for (let v = 0; v < 65536; v++) {
    invLut[v] = THREE.DataUtils.toHalfFloat((v / 65535.0) * META.inv_max);
  }

  commonUniforms.uDepthTex.value = makeDepthArrayTexture(depthU16, invLut, META.grid_w, META.grid_h, META.n_frames);
  commonUniforms.uFarTex.value = makeDepthArrayTexture(farU16, invLut, META.grid_w, META.grid_h, META.n_frames);
  commonUniforms.uFillTex.value = makeFillArrayTexture(fillI8, META.grid_w, META.grid_h, META.n_frames);

  const cellGeom = buildCellGeometry(META.grid_w, META.grid_h);
  const backingGeom = buildBackingGeometry(META.grid_w, META.grid_h);

  const frontMat = new THREE.ShaderMaterial({
    uniforms: commonUniforms,
    vertexShader: VERT_FRONT,
    fragmentShader: FRAG_SHADER,
    depthTest: true,
    depthWrite: true,
    transparent: false,
    side: THREE.DoubleSide,
  });
  const farSeamMat = new THREE.ShaderMaterial({
    uniforms: commonUniforms,
    vertexShader: VERT_FAR_SEAM,
    fragmentShader: FRAG_SHADER,
    depthTest: true,
    depthWrite: true,
    transparent: false,
    side: THREE.DoubleSide,
  });
  const backingMat = new THREE.ShaderMaterial({
    uniforms: commonUniforms,
    vertexShader: VERT_BACKING,
    fragmentShader: FRAG_SHADER,
    depthTest: true,
    depthWrite: true,
    transparent: false,
    side: THREE.DoubleSide,
  });

  const meshA = new THREE.Mesh(cellGeom, frontMat);
  const meshB = new THREE.Mesh(cellGeom, farSeamMat);
  const meshC = new THREE.Mesh(backingGeom, backingMat);
  meshA.frustumCulled = false;
  meshB.frustumCulled = false;
  meshC.frustumCulled = false;
  scene.add(meshA, meshB, meshC);

  await waitForVideoLoaded(video);

  if (hasTargetTime) {
    if (!Number.isFinite(targetTime)) {
      throw new Error(`Invalid t parameter: ${tParam}`);
    }
    video.pause();
    isPlaying = false;
    await seekVideo(video, targetTime);
    if (video.readyState < 2) {
      await waitForVideoLoaded(video);
    }
    const sample = updateDepthUniforms(targetTime);
    const pz = getPivotZ(sample.layer0, sample.layer1, sample.frac);
    controls.enabled = true;
    applyViewPreset(viewParam, pz);
    syncHudLabel();

    videoTex.needsUpdate = true;
    renderer.render(scene, camera);
    await nextFrame();
    videoTex.needsUpdate = true;
    renderer.render(scene, camera);
    window.__ready = true;
    animate();
  } else {
    isPlaying = true;
    controls.enabled = false;
    syncHudLabel();
    await video.play();
    const sample = updateDepthUniforms(getClipTime());
    const pz = getPivotZ(sample.layer0, sample.layer1, sample.frac);
    setClipViewPose(pz);

    videoTex.needsUpdate = true;
    renderer.render(scene, camera);
    await nextFrame();
    renderer.render(scene, camera);
    window.__ready = true;
    animate();
  }
}

init().catch(fail);
</script>
</body>
</html>
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write the 3D video-layers web viewer from a pack directory."
    )
    parser.add_argument("pack_dir", type=Path, help="Input pack directory.")
    parser.add_argument("out_dir", type=Path, help="Output directory for index.html and assets.")
    parser.add_argument("--orbit-deg", type=float, default=5.0, help="Horizontal orbit limit in degrees (default: 5).")
    parser.add_argument("--up-deg", type=float, default=2.0, help="Upward polar limit in degrees (default: 2).")
    parser.add_argument("--down-deg", type=float, default=1.0, help="Downward polar limit in degrees (default: 1).")
    parser.add_argument("--title", type=str, default="Video Layers", help="HTML page title.")
    return parser.parse_args(argv)


def embed_json(obj: object) -> str:
    return json.dumps(obj, separators=(",", ":")).replace("</", "<\\/")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    pack_dir: Path = args.pack_dir
    out_dir: Path = args.out_dir

    if not pack_dir.is_dir():
        raise FileNotFoundError(f"Pack directory does not exist: {pack_dir}")

    meta_path = pack_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing meta.json in pack directory: {meta_path}")

    for name in ASSET_FILES:
        src = pack_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing required pack asset: {src}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    print(
        f"[vl_viewer] pack={pack_dir} "
        f"{meta['width']}x{meta['height']} "
        f"n_frames={meta['n_frames']} grid={meta['grid_w']}x{meta['grid_h']} "
        f"depth_fps={meta['depth_fps']}"
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    for name in ASSET_FILES:
        src = pack_dir / name
        dst = out_dir / name
        if dst.exists() and os.path.samefile(src, dst):
            continue
        shutil.copy2(src, dst)
    print(f"[vl_viewer] copied {len(ASSET_FILES)} assets into {out_dir}")

    config = {
        "orbitDeg": float(args.orbit_deg),
        "upDeg": float(args.up_deg),
        "downDeg": float(args.down_deg),
    }

    page = (
        HTML_TEMPLATE.replace("__TITLE__", html.escape(args.title, quote=True))
        .replace("__META_JSON__", embed_json(meta))
        .replace("__CONFIG_JSON__", embed_json(config))
    )

    index_path = out_dir / "index.html"
    index_path.write_text(page, encoding="utf-8")
    print(
        f"[vl_viewer] wrote {index_path} ({index_path.stat().st_size} bytes) "
        f"orbit=+-{args.orbit_deg}deg up={args.up_deg}deg down={args.down_deg}deg"
    )


if __name__ == "__main__":
    main()
