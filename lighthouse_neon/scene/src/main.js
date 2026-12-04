import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import * as sky from './sky.js';
import * as rocks from './rocks.js';
import * as rockmat from './rockmat.js';
import * as scanrocks from './scanrocks.js';
import * as vegetation from './vegetation.js';
import * as lighthouse from './lighthouse.js';
import * as water from './water.js';

const width = window.innerWidth;
const height = window.innerHeight;
const pixelRatio = Math.min(window.devicePixelRatio, 1.5);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(pixelRatio);
renderer.setSize(width, height);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.domElement.style.display = 'block';
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(22, width / height, 0.5, 3000);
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

let shadowFrames = 10;
controls.addEventListener('change', () => {
  shadowFrames = Math.max(shadowFrames, 2);
});

const renderTarget = new THREE.WebGLRenderTarget(
  width * pixelRatio,
  height * pixelRatio,
  { type: THREE.HalfFloatType, samples: 4 }
);
const composer = new EffectComposer(renderer, renderTarget);

const renderPass = new RenderPass(scene, camera);
composer.addPass(renderPass);

const gtaoPass = new GTAOPass(scene, camera, width, height);
gtaoPass.output = GTAOPass.OUTPUT.Default;
gtaoPass.blendIntensity = 1.0;
gtaoPass.updateGtaoMaterial({
  radius: 1.5,
  distanceExponent: 1.5,
  thickness: 1.5,
  scale: 1.2,
  samples: 6,
  screenSpaceRadius: false,
});
gtaoPass.updatePdMaterial({
  lumaPhi: 10,
  depthPhi: 2,
  normalPhi: 3,
  radius: 4,
  radiusExponent: 1,
  rings: 2,
  samples: 6,
});
composer.addPass(gtaoPass);

const outputPass = new OutputPass();
composer.addPass(outputPass);

const FilmShader = {
  uniforms: {
    tDiffuse: { value: null },
    uTime: { value: 0 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform float uTime;
    varying vec2 vUv;
    float filmHash(vec2 p) {
      vec3 p3 = fract(vec3(p.xyx) * 0.1031);
      p3 += dot(p3, p3.yzx + 33.33);
      return fract((p3.x + p3.y) * p3.z);
    }
    void main() {
      vec3 col = clamp(texture2D(tDiffuse, vUv).rgb, 0.0, 1.0);
      // gentle S-curve: shadows a little deeper, highlights almost unchanged
      vec3 sCurve = col * col * (3.0 - 2.0 * col);
      col = mix(col, sCurve, 0.22);
      // faint vignette, about 6% darker in the corners
      vec2 d = (vUv - 0.5) * vec2(1.0, 0.8);
      col *= 1.0 - 0.07 * smoothstep(0.30, 0.75, length(d));
      // fine film grain, new pattern 24 times a second, about +/- 3 levels of 255
      float frame = mod(floor(uTime * 24.0), 240.0);
      float g = filmHash(gl_FragCoord.xy + frame * vec2(37.0, 17.0)) + filmHash(gl_FragCoord.xy * 1.37 + frame * vec2(11.0, 53.0)) - 1.0;
      col += g * 0.013;
      gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
    }
  `,
};
const filmPass = new ShaderPass(FilmShader);
composer.addPass(filmPass);

function sizeGtao(w, h, pr) { gtaoPass.setSize(Math.max(1, Math.round(w * pr * 0.5)), Math.max(1, Math.round(h * pr * 0.5))); }
composer.setPixelRatio(pixelRatio);
composer.setSize(width, height);
sizeGtao(width, height, pixelRatio);

window.__scene = { camera, controls, renderer, scene, ready: false };

window.addEventListener('resize', () => {
  const w = window.innerWidth;
  const h = window.innerHeight;
  const pr = Math.min(window.devicePixelRatio, 1.5);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setPixelRatio(pr);
  renderer.setSize(w, h);
  composer.setPixelRatio(pr);
  composer.setSize(w, h);
  sizeGtao(w, h, pr);
  shadowFrames = Math.max(shadowFrames, 2);
});

const ctx = { scene, camera, renderer, controls, assets: { base: 'assets/' }, composer };
const modules = [sky, rocks, rockmat, scanrocks, vegetation, lighthouse, water];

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
  filmPass.uniforms.uTime.value = elapsed;
  if (shadowFrames > 0) {
    renderer.shadowMap.needsUpdate = true;
    shadowFrames--;
  }
  composer.render(delta);
  if (!window.__scene.ready) {
    window.__scene.ready = true;
  }
}

async function init() {
  for (const m of modules) {
    await m.build(ctx);
  }
  scene.updateMatrixWorld(true);
  scene.traverse((obj) => {
    if (obj.isMesh) {
      const name = (obj.name || '').toLowerCase();
      if (name !== 'water' && !name.includes('sky')) {
        obj.matrixAutoUpdate = false;
      }
    }
  });
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.needsUpdate = true;
  clock.start();
  animate();
}

init();
