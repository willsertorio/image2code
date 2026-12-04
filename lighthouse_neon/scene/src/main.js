import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import * as sky from './sky.js';
import * as rocks from './rocks.js';
import * as rockmat from './rockmat.js';
import * as lighthouse from './lighthouse.js';
import * as water from './water.js';

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;
renderer.domElement.style.display = 'block';
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(
  22,
  window.innerWidth / window.innerHeight,
  0.5,
  3000
);
camera.position.set(-14, 4, 106);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(-14, 12, 0);
controls.enablePan = false;
controls.enableDamping = true;
controls.minDistance = 96;
controls.maxDistance = 118;
controls.minPolarAngle = THREE.MathUtils.degToRad(92);
controls.maxPolarAngle = THREE.MathUtils.degToRad(94.6);
controls.minAzimuthAngle = THREE.MathUtils.degToRad(-14);
controls.maxAzimuthAngle = THREE.MathUtils.degToRad(35);
controls.update();

window.__scene = { camera, controls, renderer, scene, ready: false };

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
});

const ctx = { scene, camera, renderer, controls, assets: { base: 'assets/' } };
const modules = [sky, rocks, rockmat, lighthouse, water];

const clock = new THREE.Clock();
let elapsed = 0;

function animate() {
  requestAnimationFrame(animate);
  const delta = Math.min(clock.getDelta(), 0.1);
  elapsed += delta;
  for (const m of modules) {
    m.update?.(ctx, elapsed, delta);
  }
  controls.update();
  renderer.render(scene, camera);
  if (!window.__scene.ready) {
    window.__scene.ready = true;
  }
}

async function init() {
  for (const m of modules) {
    await m.build(ctx);
  }
  clock.start();
  animate();
}

init();
