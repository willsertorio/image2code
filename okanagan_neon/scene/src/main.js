import * as THREE from 'three';
import { DURATION, FOV, NEAR, FAR, applyCamera } from './camera.js';
import * as terrain from './terrain.js';
import * as rocks from './rocks.js';
import * as snags from './snags.js';
import * as trees from './trees.js';
import * as deadfall from './deadfall.js';
import * as brush from './brush.js';
import * as sky from './sky.js';

const modules = [terrain, rocks, snags, trees, deadfall, brush, sky];

function setupPageStyles() {
  const rootStyle = document.documentElement.style;
  rootStyle.margin = '0';
  rootStyle.height = '100%';
  rootStyle.overflow = 'hidden';
  rootStyle.background = '#000';

  const bodyStyle = document.body.style;
  bodyStyle.margin = '0';
  bodyStyle.height = '100%';
  bodyStyle.overflow = 'hidden';
  bodyStyle.background = '#000';
}

function createRenderer() {
  const existingCanvas = document.querySelector('canvas');
  const options = { antialias: true };
  if (existingCanvas) {
    options.canvas = existingCanvas;
  }

  const renderer = new THREE.WebGLRenderer(options);
  renderer.setPixelRatio(1);
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate = false;

  const canvas = renderer.domElement;
  canvas.style.display = 'block';
  canvas.style.width = '100vw';
  canvas.style.height = '100vh';

  if (!existingCanvas) {
    document.body.appendChild(canvas);
  }

  return renderer;
}

function addLights(scene) {
  const hemi = new THREE.HemisphereLight('#cfe0ff', '#7a7468', 1.0);
  hemi.name = 'hemiLight';
  scene.add(hemi);

  const sun = new THREE.DirectionalLight('#fff0d8', 2.7);
  sun.name = 'sunLight';
  sun.target.position.set(0, 6, -30);
  sun.position.set(-60, 149, -110);
  sun.castShadow = true;
  sun.shadow.mapSize.set(4096, 4096);
  sun.shadow.camera.left = -90;
  sun.shadow.camera.right = 90;
  sun.shadow.camera.top = 90;
  sun.shadow.camera.bottom = -90;
  sun.shadow.camera.near = 20;
  sun.shadow.camera.far = 440;
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.radius = 2;
  sun.shadow.bias = -0.0005;
  sun.shadow.normalBias = 0.05;
  scene.add(sun);
  scene.add(sun.target);
  sun.target.updateMatrixWorld();
}

setupPageStyles();

const renderer = createRenderer();
const scene = new THREE.Scene();
scene.background = new THREE.Color('#2f6fd0');

const initialAspect = window.innerWidth / Math.max(window.innerHeight, 1);
const camera = new THREE.PerspectiveCamera(FOV, initialAspect, NEAR, FAR);
applyCamera(camera, 0);

addLights(scene);

const ctx = {
  scene,
  camera,
  renderer,
  skipBlockoutLandmarks: true,
  assets: {
    textureLoader: new THREE.TextureLoader(),
    textures: new Map(),
  },
};

let time = 0;
let playing = true;
let lastNow = null;

function renderAt(t) {
  applyCamera(camera, t);
  for (let i = 0; i < modules.length; i++) {
    const mod = modules[i];
    if (typeof mod.update === 'function') {
      mod.update(ctx, t);
    }
  }
  renderer.render(scene, camera);
}

function setTime(t) {
  playing = false;
  time = THREE.MathUtils.clamp(Number(t) || 0, 0, DURATION);
  renderAt(time);
}

function play() {
  playing = true;
  lastNow = null;
}

function onResize() {
  const width = window.innerWidth;
  const height = Math.max(window.innerHeight, 1);
  renderer.setPixelRatio(1);
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderAt(time);
}

window.addEventListener('resize', onResize);

window.__scene = {
  camera,
  renderer,
  scene,
  ready: false,
  duration: DURATION,
  setTime,
  play,
};

function tick(now) {
  if (playing) {
    if (lastNow !== null) {
      const dt = Math.min(Math.max((now - lastNow) * 0.001, 0), 0.1);
      time += dt;
      if (time >= DURATION) {
        time = time % DURATION;
      }
    }
    lastNow = now;
    renderAt(time);
  }
  requestAnimationFrame(tick);
}

async function init() {
  for (let i = 0; i < modules.length; i++) {
    const mod = modules[i];
    if (typeof mod.build === 'function') {
      await mod.build(ctx);
    }
  }

  const terrainMesh = scene.getObjectByName('terrain');
  if (terrainMesh) {
    terrainMesh.receiveShadow = true;
    terrainMesh.castShadow = false;
  }
  const skyMesh = scene.getObjectByName('sky');
  if (skyMesh) {
    skyMesh.castShadow = false;
    skyMesh.receiveShadow = false;
  }
  renderer.shadowMap.needsUpdate = true;

  time = 0;
  renderAt(0);
  window.__scene.ready = true;

  playing = true;
  lastNow = null;
  requestAnimationFrame(tick);
}

init();
