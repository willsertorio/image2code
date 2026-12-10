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
<meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=no, viewport-fit=cover">
<title>__TITLE__</title>
<style>
  html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: #000;
    display: flex;
    align-items: center;
    justify-content: center;
    touch-action: none;
    user-select: none;
    -webkit-user-select: none;
  }
  canvas {
    display: block;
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
  #playerBar {
    position: fixed;
    left: 0;
    right: 0;
    bottom: 0;
    z-index: 8;
    display: flex;
    align-items: center;
    gap: 10px;
    height: 44px;
    padding: 0 12px env(safe-area-inset-bottom, 0px);
    background: linear-gradient(to top, rgba(0, 0, 0, 0.58) 0%, rgba(0, 0, 0, 0.22) 65%, rgba(0, 0, 0, 0) 100%);
    color: #fff;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    box-sizing: content-box;
    touch-action: none;
  }
  #playerBar.hidden {
    display: none;
  }
  #barPlayBtn {
    flex: 0 0 auto;
    width: 40px;
    height: 40px;
    border-radius: 50%;
    border: none;
    background: rgba(255, 255, 255, 0.14);
    color: #fff;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 0;
    cursor: pointer;
    -webkit-tap-highlight-color: transparent;
  }
  #barPlayBtn:hover {
    background: rgba(255, 255, 255, 0.24);
  }
  #barPlayBtn:active {
    background: rgba(255, 255, 255, 0.34);
  }
  #barPlayBtn svg {
    width: 18px;
    height: 18px;
    fill: currentColor;
    display: block;
    pointer-events: none;
  }
  #scrubTrack {
    flex: 1 1 auto;
    height: 36px;
    display: flex;
    align-items: center;
    cursor: pointer;
    touch-action: none;
    position: relative;
  }
  #scrubRail {
    position: relative;
    width: 100%;
    height: 4px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.28);
    overflow: visible;
    pointer-events: none;
  }
  #scrubFill {
    position: absolute;
    left: 0;
    top: 0;
    bottom: 0;
    width: 0%;
    border-radius: 999px;
    background: #fff;
  }
  #scrubThumb {
    position: absolute;
    top: 50%;
    left: 0%;
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: #fff;
    transform: translate(-50%, -50%);
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.45);
  }
  #timeLabel {
    flex: 0 0 auto;
    font-size: 12px;
    line-height: 1;
    font-variant-numeric: tabular-nums;
    letter-spacing: 0.01em;
    color: rgba(255, 255, 255, 0.92);
    text-shadow: 0 1px 2px rgba(0, 0, 0, 0.5);
    white-space: nowrap;
    min-width: 68px;
    text-align: right;
  }
  #pauseHint {
    position: fixed;
    left: 50%;
    bottom: calc(54px + env(safe-area-inset-bottom, 0px));
    transform: translateX(-50%);
    z-index: 8;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(0, 0, 0, 0.48);
    color: rgba(255, 255, 255, 0.94);
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    font-size: 13px;
    line-height: 1.2;
    white-space: nowrap;
    pointer-events: none;
    opacity: 0;
    transition: opacity 0.25s ease;
  }
  #pauseHint.visible {
    opacity: 1;
  }
  #pauseHint.hidden {
    display: none;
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
<div id="pauseHint" aria-live="polite">Drag to look around</div>
<div id="playerBar" role="region" aria-label="Playback controls">
  <button id="barPlayBtn" type="button" aria-label="Pause">
    <svg id="iconPlay" viewBox="0 0 24 24" aria-hidden="true" style="display:none"><polygon points="7,4 20,12 7,20"/></svg>
    <svg id="iconPause" viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/></svg>
  </button>
  <div id="scrubTrack" role="slider" aria-label="Seek" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
    <div id="scrubRail">
      <div id="scrubFill"></div>
      <div id="scrubThumb"></div>
    </div>
  </div>
  <div id="timeLabel">0:00 / 0:00</div>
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
const hideUi = params.get('ui') === '0';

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
const playerBar = document.getElementById('playerBar');
const barPlayBtn = document.getElementById('barPlayBtn');
const iconPlay = document.getElementById('iconPlay');
const iconPause = document.getElementById('iconPause');
const scrubTrack = document.getElementById('scrubTrack');
const scrubFill = document.getElementById('scrubFill');
const scrubThumb = document.getElementById('scrubThumb');
const timeLabel = document.getElementById('timeLabel');
const pauseHint = document.getElementById('pauseHint');

if (hideUi) {
  playerBar.classList.add('hidden');
  pauseHint.classList.add('hidden');
}

const renderer = new THREE.WebGLRenderer({
  antialias: true,
  preserveDrawingBuffer: hasTargetTime,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;
renderer.toneMappingExposure = 1.0;

const bg = Array.isArray(META.background) && META.background.length >= 3
  ? META.background
  : [0, 0, 0];
const bgScale = Math.max(bg[0], bg[1], bg[2]) > 1 ? 1 / 255 : 1;
const bgColor = new THREE.Color(
  bg[0] * bgScale,
  bg[1] * bgScale,
  bg[2] * bgScale,
);
renderer.setClearColor(bgColor, 1);
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();

const clipW = META.width;
const clipH = META.height;
const halfW = (clipW - 1) * 0.5;
const halfH = (clipH - 1) * 0.5;
const defaultFocalPx = Array.isArray(META.f_px) ? Number(META.f_px[0]) : Number(META.f_px);

function getIntrinsic(field, fallback, layer0, layer1, frac, mustBePositive) {
  const val = META[field];
  if (Array.isArray(val) && val.length > 0) {
    const v0 = Number(val[Math.min(layer0, val.length - 1)]);
    const v1 = Number(val[Math.min(layer1, val.length - 1)]);
    if (Number.isFinite(v0) && Number.isFinite(v1) && (!mustBePositive || (v0 > 0 && v1 > 0))) {
      return v0 * (1 - frac) + v1 * frac;
    }
  }
  const num = Number(val);
  if (Number.isFinite(num) && (!mustBePositive || num > 0)) {
    return num;
  }
  return fallback;
}

function getFrameIntrinsics(layer0, layer1, frac) {
  const f = getIntrinsic('f_px', defaultFocalPx, layer0, layer1, frac, true);
  const fx = getIntrinsic('fx', f, layer0, layer1, frac, true);
  const fy = getIntrinsic('fy', f, layer0, layer1, frac, true);
  const cx = getIntrinsic('cx', halfW, layer0, layer1, frac, false);
  const cy = getIntrinsic('cy', halfH, layer0, layer1, frac, false);
  return { fx, fy, cx, cy };
}

let currentIntrinsics = getFrameIntrinsics(0, 0, 0);
let maxOrbitZoom = 1.0;

const nearPlane = Math.max(0.01, Math.min(0.1, 0.2 / Math.max(META.inv_max, 0.01)));
const camera = new THREE.PerspectiveCamera(45, clipW / clipH, nearPlane, 2000);
camera.position.set(0, 0, 0);
camera.up.set(0, 1, 0);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enablePan = false;
controls.enableZoom = false;
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.rotateSpeed = 0.35;
controls.minAzimuthAngle = -orbitRad;
controls.maxAzimuthAngle = orbitRad;
controls.minPolarAngle = Math.PI * 0.5 - upRad;
controls.maxPolarAngle = Math.PI * 0.5 + downRad;
controls.enabled = true;

const _orbitOffset = new THREE.Vector3();
const _orbitSph = new THREE.Spherical();

function computeOrbitZoom() {
  if (maxOrbitZoom <= 1.0) return 1.0;
  _orbitOffset.copy(camera.position).sub(controls.target);
  if (_orbitOffset.lengthSq() < 1e-12) return 1.0;
  _orbitSph.setFromVector3(_orbitOffset);
  const yaw = _orbitSph.theta;
  const pitch = Math.PI * 0.5 - _orbitSph.phi;
  const normYaw = orbitRad > 1e-6 ? Math.abs(yaw) / orbitRad : 0;
  const normPitch = pitch >= 0
    ? (upRad > 1e-6 ? pitch / upRad : 0)
    : (downRad > 1e-6 ? -pitch / downRad : 0);
  const mag = Math.min(1.0, Math.hypot(normYaw, normPitch));
  if (mag <= 1e-4) return 1.0;
  const s = mag * mag * (3.0 - 2.0 * mag);
  return 1.0 + (maxOrbitZoom - 1.0) * s;
}

function applyCameraProjection(intrinsics, zoom) {
  const z = Math.max(1.0, Number.isFinite(zoom) ? zoom : 1.0);
  const { fx, fy, cx, cy } = intrinsics;
  const near = camera.near;
  const far = camera.far;
  const left = ((0 - cx) / fx) * near / z;
  const right = (((clipW - 1) - cx) / fx) * near / z;
  const top = -((0 - cy) / fy) * near / z;
  const bottom = -(((clipH - 1) - cy) / fy) * near / z;

  camera.projectionMatrix.makePerspective(left, right, top, bottom, near, far);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();

  const baseTanHalfY = halfH / fy;
  const tanHalfY = baseTanHalfY / z;
  const tanHalfX = (halfW / fx) / z;
  camera.fov = 2 * Math.atan(tanHalfY) * (180 / Math.PI);
  camera.aspect = tanHalfX / tanHalfY;

  window.__fovInfo = {
    base: baseTanHalfY,
    fixed: baseTanHalfY / maxOrbitZoom,
    current: tanHalfY,
    zoom: z,
  };
}

function updateCanvasSize() {
  const winW = Math.max(1, window.innerWidth);
  const winH = Math.max(1, window.innerHeight);
  const clipAspect = clipW / clipH;
  let canvasW;
  let canvasH;
  if (winW / winH > clipAspect) {
    canvasH = winH;
    canvasW = Math.round(winH * clipAspect);
  } else {
    canvasW = winW;
    canvasH = Math.round(winW / clipAspect);
  }
  canvasW = Math.max(1, canvasW);
  canvasH = Math.max(1, canvasH);
  renderer.setSize(canvasW, canvasH);
  applyCameraProjection(currentIntrinsics, computeOrbitZoom());
}

const videoTex = new THREE.VideoTexture(video);
videoTex.colorSpace = THREE.NoColorSpace;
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

function getClipDuration() {
  if (Number.isFinite(META.duration) && META.duration > 0) return META.duration;
  if (Number.isFinite(video.duration) && video.duration > 0) return video.duration;
  return 0;
}

function formatTime(sec) {
  const s = Math.max(0, Math.floor(Number.isFinite(sec) ? sec : 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${rem < 10 ? '0' : ''}${rem}`;
}

let lastTimeText = '';
function updateProgressUI(t) {
  if (hideUi) return;
  const dur = getClipDuration();
  const clamped = dur > 0 ? Math.max(0, Math.min(dur, t)) : 0;
  const pct = dur > 0 ? (clamped / dur) * 100 : 0;
  const pctStr = `${pct.toFixed(3)}%`;
  scrubFill.style.width = pctStr;
  scrubThumb.style.left = pctStr;
  scrubTrack.setAttribute('aria-valuenow', String(Math.round(pct)));
  const totalSec = Math.round(dur);
  const curSec = Math.min(totalSec, Math.floor(clamped));
  const text = `${formatTime(curSec)} / ${formatTime(totalSec)}`;
  if (text !== lastTimeText) {
    lastTimeText = text;
    timeLabel.textContent = text;
  }
}

let hintShown = false;
let pauseHintTimer = null;
function showHintOnce() {
  if (hideUi || hintShown) return;
  hintShown = true;
  if (pauseHintTimer !== null) {
    clearTimeout(pauseHintTimer);
    pauseHintTimer = null;
  }
  pauseHint.classList.add('visible');
  pauseHintTimer = window.setTimeout(() => {
    pauseHint.classList.remove('visible');
    pauseHintTimer = null;
  }, 3000);
}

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

let fallbackPivotZ = null;

function getPivotZ(layer0, layer1, frac) {
  const arr = META.pivot_z;
  if (Array.isArray(arr) && arr.length > 0) {
    const p0 = Number(arr[Math.min(layer0, arr.length - 1)]);
    const p1 = Number(arr[Math.min(layer1, arr.length - 1)]);
    if (Number.isFinite(p0) && Number.isFinite(p1) && p0 > 0 && p1 > 0) {
      return Math.max(0.1, p0 * (1 - frac) + p1 * frac);
    }
  }
  if (fallbackPivotZ && fallbackPivotZ.length > 0) {
    const p0 = fallbackPivotZ[Math.min(layer0, fallbackPivotZ.length - 1)];
    const p1 = fallbackPivotZ[Math.min(layer1, fallbackPivotZ.length - 1)];
    return Math.max(0.1, p0 * (1 - frac) + p1 * frac);
  }
  return Math.max(0.1, Number(arr) || 5.0);
}

const commonUniforms = {
  uVideo: { value: videoTex },
  uDepthTex: { value: null },
  uDilatedDepthTex: { value: null },
  uFarTex: { value: null },
  uFillTex: { value: null },
  uLayer0: { value: 0 },
  uLayer1: { value: 0 },
  uLayerFrac: { value: 0 },
  uGridW: { value: META.grid_w },
  uGridH: { value: META.grid_h },
  uClipW: { value: clipW },
  uClipH: { value: clipH },
  uFx: { value: currentIntrinsics.fx },
  uFy: { value: currentIntrinsics.fy },
  uCx: { value: currentIntrinsics.cx },
  uCy: { value: currentIntrinsics.cy },
  uZSky: { value: 1000.0 },
};

const FRAG_SHADER = `
uniform sampler2D uVideo;
in vec2 vUv;
void main() {
  gl_FragColor = vec4(texture(uVideo, vUv).rgb, 1.0);
}
`;

const FRAG_FAR = `
precision highp sampler2DArray;
uniform sampler2D uVideo;
uniform sampler2DArray uDepthTex;
uniform sampler2DArray uDilatedDepthTex;
uniform sampler2DArray uFillTex;
uniform int uLayer0;
uniform int uLayer1;
uniform float uLayerFrac;
uniform float uGridW;
uniform float uGridH;
uniform float uZSky;

in vec2 vUv;
in float vFarInv;
in vec2 vFillOff;

float sampleLayer(sampler2DArray tex, vec2 g, int layer) {
  vec2 uv = (g + 0.5) / vec2(uGridW, uGridH);
  return texture(tex, vec3(uv, float(layer))).r;
}

vec2 uvToGrid(vec2 uv) {
  return vec2(uv.x * (uGridW - 1.0), (1.0 - uv.y) * (uGridH - 1.0));
}

vec2 gridToUv(vec2 g) {
  return vec2(
    clamp(g.x / (uGridW - 1.0), 0.0, 1.0),
    clamp(1.0 - g.y / (uGridH - 1.0), 0.0, 1.0)
  );
}

void main() {
  float invFloor = 1.0 / uZSky;
  float farInv = max(vFarInv, invFloor);
  float thresh = farInv * 1.06;
  int depthLayer = (uLayerFrac < 0.5) ? uLayer0 : uLayer1;

  vec2 g0 = uvToGrid(vUv);
  float invMax = max(sampleLayer(uDilatedDepthTex, g0, depthLayer), invFloor);
  if (invMax <= thresh) {
    gl_FragColor = vec4(texture(uVideo, vUv).rgb, 1.0);
    return;
  }

  vec2 dir = vFillOff;
  float dirLen = length(dir);
  if (dirLen <= 0.25) {
    vec2 fUv = (g0 + 0.5) / vec2(uGridW, uGridH);
    dir = texture(uFillTex, vec3(fUv, float(depthLayer))).rg;
    dirLen = length(dir);
  }
  if (dirLen <= 0.25) {
    float iUL = sampleLayer(uDepthTex, g0 + vec2(-0.75, -0.75), depthLayer);
    float iUR = sampleLayer(uDepthTex, g0 + vec2( 0.75, -0.75), depthLayer);
    float iDL = sampleLayer(uDepthTex, g0 + vec2(-0.75,  0.75), depthLayer);
    float iDR = sampleLayer(uDepthTex, g0 + vec2( 0.75,  0.75), depthLayer);
    dir = vec2((iUL + iDL) - (iUR + iDR), (iUL + iUR) - (iDL + iDR));
    dirLen = length(dir);
  }
  if (dirLen > 1e-5) {
    dir /= dirLen;
  } else {
    dir = vec2(1.0, 0.0);
  }

  vec2 gMax = vec2(uGridW - 1.0, uGridH - 1.0);
  vec2 gFinal = g0;
  bool cleared = false;
  const float STEP = 0.6;
  for (int s = 1; s <= 20; s++) {
    vec2 g = clamp(g0 + dir * (float(s) * STEP), vec2(0.0), gMax);
    float d = max(sampleLayer(uDilatedDepthTex, g, depthLayer), invFloor);
    gFinal = g;
    if (d <= thresh) {
      cleared = true;
      vec2 gNext = clamp(g + dir * 1.0, vec2(0.0), gMax);
      if (max(sampleLayer(uDilatedDepthTex, gNext, depthLayer), invFloor) <= thresh) {
        gFinal = gNext;
      }
      break;
    }
  }

  vec2 uvFinal = gridToUv(gFinal);
  vec2 cellUv = vec2(1.0 / (uGridW - 1.0), 1.0 / (uGridH - 1.0));
  vec2 r = cleared ? (cellUv * 0.6) : (cellUv * 2.5);
  vec3 col = 0.25 * (
    texture(uVideo, clamp(uvFinal + vec2(-r.x, -r.y), 0.0, 1.0)).rgb +
    texture(uVideo, clamp(uvFinal + vec2( r.x, -r.y), 0.0, 1.0)).rgb +
    texture(uVideo, clamp(uvFinal + vec2(-r.x,  r.y), 0.0, 1.0)).rgb +
    texture(uVideo, clamp(uvFinal + vec2( r.x,  r.y), 0.0, 1.0)).rgb
  );
  gl_FragColor = vec4(col, 1.0);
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
uniform float uFx;
uniform float uFy;
uniform float uCx;
uniform float uCy;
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
  return vec3(
    (u - uCx) / uFx * z,
    -(v - uCy) / uFy * z,
    -z
  );
}
`;

const VERT_FRONT = VERT_COMMON + `
uniform sampler2DArray uDilatedDepthTex;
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

  float dV = max(sampleArray(uDepthTex, aGrid), invFloor);
  float useInv = dV;
  if (eMax > eMin * 1.06) {
    float dNearV = max(sampleArray(uDilatedDepthTex, aGrid), invFloor);
    useInv = (dV * 1.06 >= dNearV) ? dV : dNearV;
  }

  vec3 pos = rayPos(aGrid, useInv);
  vUv = vec2(aGrid.x / (uGridW - 1.0), 1.0 - aGrid.y / (uGridH - 1.0));
  gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
}
`;

const VERT_FAR_SEAM = VERT_COMMON + `
uniform sampler2DArray uFillTex;
in vec2 aGrid;
in vec2 aCell;
out vec2 vUv;
out float vFarInv;
out vec2 vFillOff;

void main() {
  float invFloor = 1.0 / uZSky;
  float e00 = max(sampleArray(uDepthTex, aCell + vec2(0.0, 0.0)), invFloor);
  float e10 = max(sampleArray(uDepthTex, aCell + vec2(1.0, 0.0)), invFloor);
  float e01 = max(sampleArray(uDepthTex, aCell + vec2(0.0, 1.0)), invFloor);
  float e11 = max(sampleArray(uDepthTex, aCell + vec2(1.0, 1.0)), invFloor);

  float eMax = max(max(e00, e10), max(e01, e11));
  float eMin = min(min(e00, e10), min(e01, e11));

  vUv = vec2(aGrid.x / (uGridW - 1.0), 1.0 - aGrid.y / (uGridH - 1.0));
  vFarInv = eMin;
  int fillLayer = (uLayerFrac < 0.5) ? uLayer0 : uLayer1;
  vec2 texUv = (aGrid + 0.5) / vec2(uGridW, uGridH);
  vFillOff = texture(uFillTex, vec3(texUv, float(fillLayer))).rg;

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
uniform float uFx;
uniform float uFy;
uniform float uCx;
uniform float uCy;
uniform float uZSky;

in vec2 aGrid;
out vec2 vUv;
out float vFarInv;
out vec2 vFillOff;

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
  return vec3(
    (u - uCx) / uFx * z,
    -(v - uCy) / uFy * z,
    -z
  );
}

void main() {
  float farInv = sampleArray(uFarTex, aGrid);
  vec3 pos = rayPos(aGrid, farInv) * 1.002;
  vFarInv = max(farInv, 1.0 / uZSky);

  int fillLayer = (uLayerFrac < 0.5) ? uLayer0 : uLayer1;
  vec2 texUv = (aGrid + 0.5) / vec2(uGridW, uGridH);
  vec2 fillOff = texture(uFillTex, vec3(texUv, float(fillLayer))).rg;
  vFillOff = fillOff;
  vec2 sampleGrid = aGrid + fillOff;
  vUv = vec2(
    clamp(sampleGrid.x / (uGridW - 1.0), 0.0, 1.0),
    clamp(1.0 - sampleGrid.y / (uGridH - 1.0), 0.0, 1.0)
  );
  gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
}
`;

// Border ring smoothing and worst-case orbit-limit zoom calculation
let borderVerts = null;
let borderDepthU16 = null;
let borderFarU16 = null;
let frameStride = META.grid_w * META.grid_h;

function buildBorderRing(gridW, gridH) {
  const verts = [];
  const pushVert = (i, j) => {
    const u = (i / (gridW - 1)) * (clipW - 1);
    const v = (j / (gridH - 1)) * (clipH - 1);
    const side =
      (i === 0 ? 1 : 0) |
      (i === gridW - 1 ? 2 : 0) |
      (j === 0 ? 4 : 0) |
      (j === gridH - 1 ? 8 : 0);
    verts.push({
      idx: j * gridW + i,
      u,
      v,
      side,
    });
  };
  for (let i = 0; i < gridW; i++) pushVert(i, 0);
  for (let j = 1; j < gridH; j++) pushVert(gridW - 1, j);
  for (let i = gridW - 2; i >= 0; i--) pushVert(i, gridH - 1);
  for (let j = gridH - 2; j >= 1; j--) pushVert(0, j);
  return verts;
}

function smoothClosedArray(src, radius, passes) {
  const n = src.length;
  let cur = Float64Array.from(src);
  let nxt = new Float64Array(n);
  const win = 2 * radius + 1;
  for (let p = 0; p < passes; p++) {
    let sum = 0;
    for (let k = -radius; k <= radius; k++) {
      sum += cur[((k % n) + n) % n];
    }
    for (let i = 0; i < n; i++) {
      nxt[i] = sum / win;
      const outIdx = (((i - radius) % n) + n) % n;
      const inIdx = (i + radius + 1) % n;
      sum += cur[inIdx] - cur[outIdx];
    }
    const tmp = cur;
    cur = nxt;
    nxt = tmp;
  }
  return cur;
}

function smoothBorderDepths(depthU16, farU16, verts, nFrames, gridW, gridH) {
  const ringLen = verts.length;
  const radius = Math.max(4, Math.min(12, Math.round(Math.min(gridW, gridH) * 0.08)));
  const dRing = new Float64Array(ringLen);
  const fRing = new Float64Array(ringLen);
  const stride = gridW * gridH;

  for (let f = 0; f < nFrames; f++) {
    const base = f * stride;
    const pz = getPivotZ(f, f, 0);
    const maxBorderU16 = META.inv_max > 0
      ? Math.min(65535, Math.round((3.0 / Math.max(pz, 0.1)) / META.inv_max * 65535))
      : 65535;

    for (let k = 0; k < ringLen; k++) {
      const idx = base + verts[k].idx;
      dRing[k] = depthU16[idx];
      fRing[k] = farU16[idx];
    }
    const dSmooth = smoothClosedArray(dRing, radius, 3);
    const fSmooth = smoothClosedArray(fRing, radius, 3);
    for (let k = 0; k < ringLen; k++) {
      const idx = base + verts[k].idx;
      const dVal = Math.max(0, Math.min(maxBorderU16, Math.round(dSmooth[k])));
      const fVal = Math.max(0, Math.min(dVal, Math.round(fSmooth[k])));
      depthU16[idx] = dVal;
      farU16[idx] = fVal;
    }
  }
}

function computeDilatedDepth(depthU16, nFrames, gridW, gridH) {
  const stride = gridW * gridH;
  const tmp = new Uint16Array(stride);
  const out = new Uint16Array(depthU16.length);

  for (let f = 0; f < nFrames; f++) {
    const base = f * stride;
    for (let j = 0; j < gridH; j++) {
      const row = j * gridW;
      for (let i = 0; i < gridW; i++) {
        const iL = i > 0 ? i - 1 : 0;
        const iR = i + 1 < gridW ? i + 1 : gridW - 1;
        let m = depthU16[base + row + i];
        const vL = depthU16[base + row + iL];
        const vR = depthU16[base + row + iR];
        if (vL > m) m = vL;
        if (vR > m) m = vR;
        tmp[row + i] = m;
      }
    }
    for (let j = 0; j < gridH; j++) {
      const jU = j > 0 ? j - 1 : 0;
      const jD = j + 1 < gridH ? j + 1 : gridH - 1;
      const row = j * gridW;
      const rowU = jU * gridW;
      const rowD = jD * gridW;
      for (let i = 0; i < gridW; i++) {
        let m = tmp[row + i];
        const vU = tmp[rowU + i];
        const vD = tmp[rowD + i];
        if (vU > m) m = vU;
        if (vD > m) m = vD;
        out[base + row + i] = m;
      }
    }
  }
  return out;
}

const _camFwd = new THREE.Vector3();
const _camRight = new THREE.Vector3();
const _camUp = new THREE.Vector3();
const _worldUp = new THREE.Vector3(0, 1, 0);

function computeMaxOrbitZoom() {
  if (!borderVerts || !borderDepthU16 || !borderFarU16) {
    return 1.0;
  }

  const phiUp = Math.PI * 0.5 - upRad;
  const phiMid = Math.PI * 0.5;
  const phiDown = Math.PI * 0.5 + downRad;

  const poseAngles = [
    [-orbitRad, phiUp],
    [orbitRad, phiUp],
    [-orbitRad, phiDown],
    [orbitRad, phiDown],
    [0, phiUp],
    [0, phiDown],
    [-orbitRad, phiMid],
    [orbitRad, phiMid],
  ];

  const poses = poseAngles.map(([theta, phi]) => {
    const sinPhi = Math.sin(phi);
    const ox = sinPhi * Math.sin(theta);
    const oy = Math.cos(phi);
    const oz = sinPhi * Math.cos(theta);
    _camFwd.set(-ox, -oy, -oz).normalize();
    _camRight.crossVectors(_camFwd, _worldUp).normalize();
    _camUp.crossVectors(_camRight, _camFwd);
    return {
      ox, oy, oz,
      fx: _camFwd.x, fy: _camFwd.y, fz: _camFwd.z,
      rxC: _camRight.x, ryC: _camRight.y, rzC: _camRight.z,
      uxC: _camUp.x, uyC: _camUp.y, uzC: _camUp.z,
    };
  });

  const verts = borderVerts;
  const nFrames = META.n_frames;
  const step = (verts.length * nFrames * poses.length > 500000) ? 2 : 1;
  const invScale = META.inv_max / 65535.0;
  const invFloor = 1.0 / commonUniforms.uZSky.value;
  const margin = 1.015;

  let neededZoom = 1.0;

  for (let f = 0; f < nFrames; f++) {
    const pivotZ = getPivotZ(f, f, 0);
    const base = f * frameStride;
    const intr = getFrameIntrinsics(f, f, 0);
    const needLeft = intr.cx / intr.fx;
    const needRight = ((clipW - 1) - intr.cx) / intr.fx;
    const needTop = intr.cy / intr.fy;
    const needBottom = ((clipH - 1) - intr.cy) / intr.fy;

    for (let p = 0; p < poses.length; p++) {
      const pose = poses[p];
      const px = pose.ox * pivotZ;
      const py = pose.oy * pivotZ;
      const pz = -pivotZ + pose.oz * pivotZ;
      const fxC = pose.fx, fyC = pose.fy, fzC = pose.fz;
      const rxC = pose.rxC, ryC = pose.ryC, rzC = pose.rzC;
      const uxC = pose.uxC, uyC = pose.uyC, uzC = pose.uzC;

      let minLeft = Infinity;
      let minRight = Infinity;
      let minTop = Infinity;
      let minBottom = Infinity;

      for (let k = 0; k < verts.length; k += step) {
        const bv = verts[k];
        const rx = (bv.u - intr.cx) / intr.fx;
        const ry = -(bv.v - intr.cy) / intr.fy;
        const idx = base + bv.idx;
        const dInv = borderDepthU16[idx] * invScale;
        const fInv = borderFarU16[idx] * invScale;
        const zFront = 1.0 / Math.max(dInv, invFloor);
        const zBack = 1.002 / Math.max(fInv, invFloor);
        const side = bv.side;

        for (let pass = 0; pass < 2; pass++) {
          const z = pass === 0 ? zFront : zBack;
          const vx = rx * z - px;
          const vy = ry * z - py;
          const vz = -z - pz;
          const d = vx * fxC + vy * fyC + vz * fzC;
          if (d <= 1e-4) continue;
          const nx = (vx * rxC + vy * ryC + vz * rzC) / d;
          const ny = (vx * uxC + vy * uyC + vz * uzC) / d;
          if (side & 1) {
            if (-nx < minLeft) minLeft = -nx;
          }
          if (side & 2) {
            if (nx < minRight) minRight = nx;
          }
          if (side & 4) {
            if (ny < minTop) minTop = ny;
          }
          if (side & 8) {
            if (-ny < minBottom) minBottom = -ny;
          }
        }
      }

      if (Number.isFinite(minLeft) && minLeft > 1e-4) {
        neededZoom = Math.max(neededZoom, (needLeft * margin) / minLeft);
      }
      if (Number.isFinite(minRight) && minRight > 1e-4) {
        neededZoom = Math.max(neededZoom, (needRight * margin) / minRight);
      }
      if (Number.isFinite(minTop) && minTop > 1e-4) {
        neededZoom = Math.max(neededZoom, (needTop * margin) / minTop);
      }
      if (Number.isFinite(minBottom) && minBottom > 1e-4) {
        neededZoom = Math.max(neededZoom, (needBottom * margin) / minBottom);
      }
    }
  }

  return Math.max(1.0, Math.min(1.0 / 0.45, neededZoom));
}

updateCanvasSize();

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

function makeDepthArrayTexture(uint16Arr, lut, gridW, gridH, nFrames, filter = THREE.LinearFilter) {
  const halfArr = new Uint16Array(uint16Arr.length);
  for (let i = 0; i < uint16Arr.length; i++) {
    halfArr[i] = lut[uint16Arr[i]];
  }
  const tex = new THREE.DataArrayTexture(halfArr, gridW, gridH, nFrames);
  tex.format = THREE.RedFormat;
  tex.type = THREE.HalfFloatType;
  tex.minFilter = filter;
  tex.magFilter = filter;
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

function computeMedianPivotZ(depthU16, nFrames, stride) {
  const pivots = new Float64Array(nFrames);
  const invScale = META.inv_max / 65535.0;
  for (let f = 0; f < nFrames; f++) {
    const base = f * stride;
    const vals = [];
    for (let i = 0; i < stride; i++) {
      const v = depthU16[base + i];
      if (v > 0) vals.push(v);
    }
    if (vals.length === 0) {
      pivots[f] = 5.0;
    } else {
      vals.sort((a, b) => a - b);
      const medInv = vals[vals.length >> 1] * invScale;
      pivots[f] = medInv > 1e-6 ? 1.0 / medInv : 5.0;
    }
  }
  return pivots;
}

// Playback, camera, and ease state
let isPlaying = false;
let currentPivotZ = getPivotZ(0, 0, 0);
let easeState = null;

const _pivotOffset = new THREE.Vector3();

function setClipViewPose(pivotZ) {
  currentPivotZ = Math.max(0.1, pivotZ);
  controls.target.set(0, 0, -currentPivotZ);
  controls.minDistance = currentPivotZ;
  controls.maxDistance = currentPivotZ;
  camera.position.set(0, 0, 0);
  camera.lookAt(0, 0, -currentPivotZ);
}

function setSphericalPose(theta, phi, radius, pivotZ) {
  currentPivotZ = Math.max(0.1, pivotZ);
  controls.target.set(0, 0, -currentPivotZ);
  controls.minDistance = currentPivotZ;
  controls.maxDistance = currentPivotZ;
  const sph = new THREE.Spherical(radius, phi, theta);
  const offset = new THREE.Vector3().setFromSpherical(sph);
  camera.position.copy(controls.target).add(offset);
  camera.lookAt(controls.target);
}

function updatePivot(newPz) {
  const safeNew = Math.max(0.1, newPz);
  if (Math.abs(safeNew - currentPivotZ) > 1e-7) {
    const scale = currentPivotZ > 1e-6 ? safeNew / currentPivotZ : 1.0;
    _pivotOffset.copy(camera.position).sub(controls.target).multiplyScalar(scale);
    controls.target.set(0, 0, -safeNew);
    camera.position.copy(controls.target).add(_pivotOffset);
    currentPivotZ = safeNew;
  } else {
    controls.target.set(0, 0, -safeNew);
    currentPivotZ = safeNew;
  }
  controls.minDistance = safeNew;
  controls.maxDistance = safeNew;
}

function getCurrentSpherical() {
  const offset = camera.position.clone().sub(controls.target);
  return new THREE.Spherical().setFromVector3(offset);
}

function easeInOutCubic(x) {
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

function startEase(toTheta, toPhi, toRelRadius, durationSec, onComplete = null) {
  controls.enableDamping = false;
  controls.update();
  controls.enableDamping = true;
  const from = getCurrentSpherical();
  const fromRelRadius = currentPivotZ > 1e-6 ? from.radius / currentPivotZ : 1.0;
  easeState = {
    startTime: performance.now(),
    durationMs: durationSec * 1000,
    fromTheta: from.theta,
    fromPhi: from.phi,
    fromRelRadius,
    toTheta,
    toPhi,
    toRelRadius,
    onComplete,
  };
}

function easeToClipView(durationSec = 0.6) {
  startEase(0, Math.PI * 0.5, 1.0, durationSec);
}

function syncHudLabel() {
  btnPlayPause.textContent = isPlaying ? 'Pause' : 'Play';
  iconPlay.style.display = isPlaying ? 'none' : 'block';
  iconPause.style.display = isPlaying ? 'block' : 'none';
  barPlayBtn.setAttribute('aria-label', isPlaying ? 'Pause' : 'Play');
}

function pausePlayback() {
  if (!isPlaying) return;
  video.pause();
  isPlaying = false;
  syncHudLabel();
}

function resumePlayback() {
  if (isPlaying) return;
  pendingScrubTime = null;
  isPlaying = true;
  syncHudLabel();
  video.play().catch((err) => fail(err));
}

function togglePlayPause() {
  if (isPlaying) {
    pausePlayback();
  } else {
    resumePlayback();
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

// Prevent bar interactions from bubbling to the scene or starting an orbit
for (const evName of [
  'pointerdown', 'pointermove', 'pointerup', 'pointercancel',
  'mousedown', 'mousemove', 'mouseup',
  'touchstart', 'touchmove', 'touchend', 'touchcancel',
  'click', 'wheel',
]) {
  playerBar.addEventListener(evName, (ev) => {
    ev.stopPropagation();
  });
}

barPlayBtn.addEventListener('click', (ev) => {
  ev.stopPropagation();
  togglePlayPause();
});

let isScrubbing = false;
let scrubPointerId = null;
let scrubDisplayTime = null;
let pendingScrubTime = null;

video.addEventListener('seeked', () => {
  videoTex.needsUpdate = true;
  if (pendingScrubTime !== null) {
    const nextT = pendingScrubTime;
    pendingScrubTime = null;
    if (Math.abs(video.currentTime - nextT) > 1e-4) {
      hasMediaTime = false;
      video.currentTime = nextT;
    }
  }
});

function scrubTimeFromClientX(clientX) {
  const rect = scrubTrack.getBoundingClientRect();
  const dur = getClipDuration();
  if (rect.width <= 0 || dur <= 0) return 0;
  const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
  return frac * dur;
}

function applyScrubSeek(t) {
  const dur = getClipDuration();
  const clamped = Math.max(0, Math.min(dur, t));
  scrubDisplayTime = clamped;
  const sample = updateDepthUniforms(clamped);
  const pz = getPivotZ(sample.layer0, sample.layer1, sample.frac);
  updatePivot(pz);
  controls.enableDamping = false;
  controls.update();
  controls.enableDamping = true;
  applyCameraProjection(currentIntrinsics, computeOrbitZoom());
  updateProgressUI(clamped);

  if (video.seeking) {
    pendingScrubTime = clamped;
  } else {
    pendingScrubTime = null;
    hasMediaTime = false;
    if (Math.abs(video.currentTime - clamped) > 1e-4) {
      video.currentTime = clamped;
    }
  }
}

scrubTrack.addEventListener('pointerdown', (ev) => {
  if (ev.button !== 0 && ev.pointerType === 'mouse') return;
  if (isScrubbing) return;
  ev.preventDefault();
  ev.stopPropagation();
  isScrubbing = true;
  scrubPointerId = ev.pointerId;
  try {
    scrubTrack.setPointerCapture(ev.pointerId);
  } catch (_) {}
  if (isPlaying) {
    pausePlayback();
  }
  applyScrubSeek(scrubTimeFromClientX(ev.clientX));
});

scrubTrack.addEventListener('pointermove', (ev) => {
  if (!isScrubbing || ev.pointerId !== scrubPointerId) return;
  ev.preventDefault();
  ev.stopPropagation();
  applyScrubSeek(scrubTimeFromClientX(ev.clientX));
});

function endScrub(ev) {
  if (!isScrubbing || ev.pointerId !== scrubPointerId) return;
  ev.stopPropagation();
  isScrubbing = false;
  scrubPointerId = null;
  if (scrubTrack.hasPointerCapture && scrubTrack.hasPointerCapture(ev.pointerId)) {
    try {
      scrubTrack.releasePointerCapture(ev.pointerId);
    } catch (_) {}
  }
  if (ev.type === 'pointerup') {
    applyScrubSeek(scrubTimeFromClientX(ev.clientX));
  }
  scrubDisplayTime = null;
}

scrubTrack.addEventListener('pointerup', endScrub);
scrubTrack.addEventListener('pointercancel', endScrub);
scrubTrack.addEventListener('lostpointercapture', endScrub);

// Single tap/click (< 6px, < 300ms) toggles play/pause; double tap/click eases to clip view
const TAP_MAX_DIST = 6;
const TAP_MAX_MS = 300;
const DOUBLE_TAP_MS = 280;
const DOUBLE_TAP_DIST = 30;

const activePointers = new Set();
let pointerDownInfo = null;
let lastTapInfo = null;
let singleTapTimer = null;

function cancelPendingTap() {
  if (singleTapTimer !== null) {
    clearTimeout(singleTapTimer);
    singleTapTimer = null;
  }
  lastTapInfo = null;
}

renderer.domElement.addEventListener('pointerdown', (ev) => {
  if (isScrubbing) return;
  if (ev.button !== 0 && ev.pointerType === 'mouse') return;
  activePointers.add(ev.pointerId);
  if (activePointers.size > 1) {
    pointerDownInfo = null;
    cancelPendingTap();
    return;
  }
  pointerDownInfo = {
    pointerId: ev.pointerId,
    x: ev.clientX,
    y: ev.clientY,
    time: performance.now(),
  };
});

renderer.domElement.addEventListener('pointermove', (ev) => {
  if (!pointerDownInfo || ev.pointerId !== pointerDownInfo.pointerId) return;
  if (Math.hypot(ev.clientX - pointerDownInfo.x, ev.clientY - pointerDownInfo.y) >= TAP_MAX_DIST) {
    pointerDownInfo = null;
    cancelPendingTap();
  }
});

renderer.domElement.addEventListener('pointerup', (ev) => {
  activePointers.delete(ev.pointerId);
  if (!pointerDownInfo || ev.pointerId !== pointerDownInfo.pointerId) return;
  const info = pointerDownInfo;
  pointerDownInfo = null;

  const now = performance.now();
  const dist = Math.hypot(ev.clientX - info.x, ev.clientY - info.y);
  const elapsed = now - info.time;
  if (dist >= TAP_MAX_DIST || elapsed >= TAP_MAX_MS) {
    cancelPendingTap();
    return;
  }

  if (
    lastTapInfo &&
    (now - lastTapInfo.time) <= DOUBLE_TAP_MS &&
    Math.hypot(ev.clientX - lastTapInfo.x, ev.clientY - lastTapInfo.y) <= DOUBLE_TAP_DIST
  ) {
    cancelPendingTap();
    easeToClipView(0.6);
    return;
  }

  cancelPendingTap();
  lastTapInfo = { x: ev.clientX, y: ev.clientY, time: now };
  singleTapTimer = window.setTimeout(() => {
    singleTapTimer = null;
    lastTapInfo = null;
    togglePlayPause();
  }, DOUBLE_TAP_MS);
});

renderer.domElement.addEventListener('pointercancel', (ev) => {
  activePointers.delete(ev.pointerId);
  if (pointerDownInfo && ev.pointerId === pointerDownInfo.pointerId) {
    pointerDownInfo = null;
  }
  cancelPendingTap();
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
  startEase(-orbitRad, Math.PI * 0.5, 1.0, 0.8);
});
btnRight.addEventListener('click', (ev) => {
  ev.stopPropagation();
  startEase(orbitRad, Math.PI * 0.5, 1.0, 0.8);
});
btnClip.addEventListener('click', (ev) => {
  ev.stopPropagation();
  easeToClipView(0.6);
});

window.addEventListener('resize', updateCanvasSize);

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
  currentIntrinsics = getFrameIntrinsics(sample.layer0, sample.layer1, sample.frac);
  commonUniforms.uFx.value = currentIntrinsics.fx;
  commonUniforms.uFy.value = currentIntrinsics.fy;
  commonUniforms.uCx.value = currentIntrinsics.cx;
  commonUniforms.uCy.value = currentIntrinsics.cy;
  return sample;
}

function renderOnce() {
  const now = performance.now();

  if (isPlaying) {
    const clipT = getClipTime();
    const sample = updateDepthUniforms(clipT);
    const pz = getPivotZ(sample.layer0, sample.layer1, sample.frac);
    updatePivot(pz);
    updateProgressUI(clipT);
  } else if (!isScrubbing && pendingScrubTime === null) {
    updateProgressUI(getClipTime());
  }

  if (easeState) {
    const raw = (now - easeState.startTime) / Math.max(1, easeState.durationMs);
    const t = Math.min(1, Math.max(0, raw));
    const k = easeInOutCubic(t);
    const theta = easeState.fromTheta + (easeState.toTheta - easeState.fromTheta) * k;
    const phi = easeState.fromPhi + (easeState.toPhi - easeState.fromPhi) * k;
    const relRadius = easeState.fromRelRadius + (easeState.toRelRadius - easeState.fromRelRadius) * k;
    setSphericalPose(theta, phi, relRadius * currentPivotZ, currentPivotZ);
    if (t >= 1) {
      const done = easeState.onComplete;
      easeState = null;
      controls.enableDamping = false;
      controls.update();
      controls.enableDamping = true;
      if (done) {
        done();
      }
    }
  } else {
    controls.update();
  }

  applyCameraProjection(currentIntrinsics, computeOrbitZoom());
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

  fallbackPivotZ = computeMedianPivotZ(depthU16, META.n_frames, frameStride);

  borderVerts = buildBorderRing(META.grid_w, META.grid_h);
  smoothBorderDepths(depthU16, farU16, borderVerts, META.n_frames, META.grid_w, META.grid_h);
  borderDepthU16 = depthU16;
  borderFarU16 = farU16;

  const dilatedDepthU16 = computeDilatedDepth(depthU16, META.n_frames, META.grid_w, META.grid_h);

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
  maxOrbitZoom = computeMaxOrbitZoom();
  applyCameraProjection(currentIntrinsics, computeOrbitZoom());

  const invLut = new Uint16Array(65536);
  for (let v = 0; v < 65536; v++) {
    invLut[v] = THREE.DataUtils.toHalfFloat((v / 65535.0) * META.inv_max);
  }

  commonUniforms.uDepthTex.value = makeDepthArrayTexture(depthU16, invLut, META.grid_w, META.grid_h, META.n_frames);
  commonUniforms.uDilatedDepthTex.value = makeDepthArrayTexture(
    dilatedDepthU16, invLut, META.grid_w, META.grid_h, META.n_frames, THREE.NearestFilter
  );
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
    toneMapped: false,
    side: THREE.DoubleSide,
  });
  const farSeamMat = new THREE.ShaderMaterial({
    uniforms: commonUniforms,
    vertexShader: VERT_FAR_SEAM,
    fragmentShader: FRAG_FAR,
    depthTest: true,
    depthWrite: true,
    transparent: false,
    toneMapped: false,
    side: THREE.DoubleSide,
  });
  const backingMat = new THREE.ShaderMaterial({
    uniforms: commonUniforms,
    vertexShader: VERT_BACKING,
    fragmentShader: FRAG_FAR,
    depthTest: true,
    depthWrite: true,
    transparent: false,
    toneMapped: false,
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
    applyCameraProjection(currentIntrinsics, computeOrbitZoom());
    syncHudLabel();
    updateProgressUI(targetTime);
    showHintOnce();

    videoTex.needsUpdate = true;
    renderer.render(scene, camera);
    await nextFrame();
    videoTex.needsUpdate = true;
    applyCameraProjection(currentIntrinsics, computeOrbitZoom());
    renderer.render(scene, camera);
    window.__ready = true;
    animate();
  } else {
    isPlaying = true;
    controls.enabled = true;
    syncHudLabel();
    await video.play();
    const clipT = getClipTime();
    const sample = updateDepthUniforms(clipT);
    const pz = getPivotZ(sample.layer0, sample.layer1, sample.frac);
    setClipViewPose(pz);
    controls.enableDamping = false;
    controls.update();
    controls.enableDamping = true;
    applyCameraProjection(currentIntrinsics, computeOrbitZoom());
    updateProgressUI(clipT);

    videoTex.needsUpdate = true;
    renderer.render(scene, camera);
    await nextFrame();
    applyCameraProjection(currentIntrinsics, computeOrbitZoom());
    renderer.render(scene, camera);
    window.__ready = true;
    showHintOnce();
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
