import * as THREE from 'three';
import { DURATION, applyCamera } from './camera.js';
import * as terrain from './terrain.js';
import * as rocks from './rocks.js';
import * as backdrop from './backdrop.js';
import * as trees from './trees.js';

const MODULES = [terrain, rocks, backdrop, trees];

document.body.style.margin = '0';
document.body.style.overflow = 'hidden';

const existingCanvas = document.querySelector('canvas');
const renderer = new THREE.WebGLRenderer(
  existingCanvas ? { antialias: true, canvas: existingCanvas } : { antialias: true }
);
if (!existingCanvas) {
  document.body.appendChild(renderer.domElement);
}
renderer.domElement.style.display = 'block';
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.95;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.shadowMap.autoUpdate = false;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x6f9fd8);

const camera = new THREE.PerspectiveCamera(
  46,
  window.innerWidth / window.innerHeight,
  0.3,
  9000
);

const hemiLight = new THREE.HemisphereLight(0xb6bbc4, 0xd9c9b0, 1.2);
scene.add(hemiLight);

const sunLight = new THREE.DirectionalLight(0xfff4e4, 2.9);
sunLight.target.position.set(-20, 30, -90);
sunLight.position.set(-340, 808, -410);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(4096, 4096);
sunLight.shadow.camera.left = -170;
sunLight.shadow.camera.right = 170;
sunLight.shadow.camera.top = 170;
sunLight.shadow.camera.bottom = -170;
sunLight.shadow.camera.near = 300;
sunLight.shadow.camera.far = 1500;
sunLight.shadow.camera.updateProjectionMatrix();
sunLight.shadow.bias = -0.0004;
sunLight.shadow.normalBias = 0.05;
scene.add(sunLight);
scene.add(sunLight.target);

const bounceLight = new THREE.DirectionalLight(0xffeedd, 0.9);
bounceLight.target.position.set(-55, 50, -60);
bounceLight.position.set(-55 + 304, 50 + 177, -60 + 355); // target + 500 m along the unit direction (0.608, 0.355, 0.710)
bounceLight.castShadow = false;
scene.add(bounceLight);
scene.add(bounceLight.target);

const ctx = { scene, camera, renderer, assets: {} };

let currentTime = 0;
let playing = false;
let lastTimestamp = null;

function clampTime(t) {
  return Math.max(0, Math.min(DURATION, t));
}

function renderAt(t) {
  const clamped = clampTime(t);
  applyCamera(camera, clamped);
  for (const mod of MODULES) {
    if (typeof mod.update === 'function') {
      mod.update(ctx, clamped);
    }
  }
  renderer.render(scene, camera);
}

function setTime(t) {
  playing = false;
  lastTimestamp = null;
  currentTime = clampTime(t);
  renderAt(currentTime);
}

function play() {
  playing = true;
  lastTimestamp = null;
}

window.__scene = {
  camera,
  renderer,
  scene,
  ready: false,
  duration: DURATION,
  setTime,
  play,
};

window.addEventListener('resize', () => {
  const width = window.innerWidth;
  const height = window.innerHeight;
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderer.setSize(width, height);
  renderAt(currentTime);
});

function tick(now) {
  requestAnimationFrame(tick);
  if (!playing) {
    return;
  }
  if (lastTimestamp !== null) {
    const dt = Math.min(Math.max((now - lastTimestamp) / 1000, 0), 0.1);
    currentTime += dt;
    if (currentTime >= DURATION) {
      currentTime %= DURATION;
    }
    renderAt(currentTime);
  }
  lastTimestamp = now;
}

async function init() {
  for (const mod of MODULES) {
    await mod.build(ctx);
  }
  const blockout = scene.getObjectByName('terrain-blockout');
  if (blockout) {
    for (const name of ['rock-columns', 'hoodoos-and-pinnacle', 'cliff-ridge', 'distant-hills']) {
      const obj = blockout.getObjectByName(name);
      if (obj) obj.visible = false;
    }
  }
  const noReceiveShadow = new Set(['sky-dome', 'far-hills', 'mid-hills']);
  scene.traverse((o) => {
    if (o.isMesh && !noReceiveShadow.has(o.name)) {
      o.receiveShadow = true;
    }
  });
  renderer.shadowMap.needsUpdate = true;
  currentTime = 0;
  renderAt(0);
  window.__scene.ready = true;
  playing = true;
  lastTimestamp = null;
  requestAnimationFrame(tick);
}

init();
