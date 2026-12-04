import * as THREE from 'three';
import { DURATION, loadCameraData, applyCamera } from './camera.js';
import * as relief from './relief.js';

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.NoToneMapping;
renderer.outputColorSpace = THREE.SRGBColorSpace;

document.body.style.margin = '0';
document.body.style.overflow = 'hidden';
renderer.domElement.style.display = 'block';
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x2f6fc4);

const camera = new THREE.PerspectiveCamera(
  37.06,
  window.innerWidth / window.innerHeight,
  0.3,
  3000
);

const ctx = { scene, camera, renderer, assets: {} };

let currentTime = 0;
let playing = true;
let lastNow = performance.now();
let built = false;

function renderAt(t) {
  currentTime = t;
  applyCamera(camera, t);
  relief.update(ctx, t);
  renderer.render(scene, camera);
}

function setTime(t) {
  playing = false;
  const clamped = Number.isFinite(t) ? Math.max(0, Math.min(DURATION, t)) : 0;
  if (built) {
    renderAt(clamped);
  } else {
    currentTime = clamped;
  }
}

function play() {
  playing = true;
  lastNow = performance.now();
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  if (built) {
    renderAt(currentTime);
  }
});

window.__scene = {
  camera,
  renderer,
  scene,
  ready: false,
  duration: DURATION,
  setTime,
  play,
};

function loop(now) {
  requestAnimationFrame(loop);
  const dt = Math.max(0, Math.min((now - lastNow) / 1000, 0.1));
  lastNow = now;
  if (playing) {
    let t = currentTime + dt;
    if (t >= DURATION) {
      t -= DURATION;
    }
    renderAt(t);
  }
}

async function start() {
  await loadCameraData();
  await relief.build(ctx);
  built = true;
  renderAt(currentTime);
  window.__scene.ready = true;
  lastNow = performance.now();
  requestAnimationFrame(loop);
}

start();
