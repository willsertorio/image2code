import * as THREE from 'three';
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';

const U_CENTER_OVERRIDE = null;
const EXPOSURE = 1.05;
const SKY_SATURATION = 1.6;
const BLUE_TINT = [0.78, 0.92, 1.10];
const CLOUD_SAT0 = 0.16;
const CLOUD_SAT1 = 0.38;
const CLOUD_GAIN = 1.0;
const CLOUD_GAMMA = 1.3;
const CLOUD_TINT = [0.80, 0.91, 1.13];
const CLOUD_RIGHT_DARK = 0.88;
const CLOUD_LOW_DARK = 1.0;
const ELEV_SHIFT_DEG = 0;

let skyMesh = null;

function smoothstep(edge0, edge1, x) {
  const t = THREE.MathUtils.clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function srgbByteToLinear(c) {
  const x = c / 255;
  return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}

function analyzeSky(image) {
  const W = 1024;
  const H = 512;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx2d = canvas.getContext('2d');
  ctx2d.drawImage(image, 0, 0, W, H);
  const { data } = ctx2d.getImageData(0, 0, W, H);

  const rowTop = Math.max(0, Math.round((0.5 - 22 / 180) * H));
  const rowBot = Math.min(H - 1, Math.round((0.5 - 8 / 180) * H));
  const rowCount = rowBot - rowTop + 1;

  const cloud = new Float32Array(W);
  const clearLumSumCol = new Float32Array(W);
  const clearCountCol = new Int32Array(W);

  for (let i = 0; i < W; i++) {
    let cloudPixels = 0;
    let lumSum = 0;
    let clearPixels = 0;
    for (let y = rowTop; y <= rowBot; y++) {
      const idx = (y * W + i) * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];
      const mx = Math.max(r, g, b);
      const mn = Math.min(r, g, b);
      const sat = mx > 0 ? (mx - mn) / mx : 0;
      if (sat < 0.28) {
        cloudPixels++;
      } else {
        const lr = srgbByteToLinear(r);
        const lg = srgbByteToLinear(g);
        const lb = srgbByteToLinear(b);
        lumSum += 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
        clearPixels++;
      }
    }
    cloud[i] = cloudPixels / rowCount;
    clearLumSumCol[i] = lumSum;
    clearCountCol[i] = clearPixels;
  }

  const half = 122;
  let bestK = 0;
  let bestScore = -Infinity;
  for (let k = 0; k < W; k++) {
    let rightSum = 0;
    let leftSum = 0;
    for (let d = 1; d <= half; d++) {
      rightSum += cloud[(k + d) % W];
      leftSum += cloud[(k - d + W) % W];
    }
    const score = (rightSum - leftSum) / half;
    if (score > bestScore) {
      bestScore = score;
      bestK = k;
    }
  }

  const uCenter =
    typeof U_CENTER_OVERRIDE === 'number'
      ? U_CENTER_OVERRIDE
      : (bestK + 0.5) / W;

  const centerK =
    typeof U_CENTER_OVERRIDE === 'number'
      ? ((Math.floor(uCenter * W) % W) + W) % W
      : bestK;

  let clearLumTotal = 0;
  let clearCountTotal = 0;
  for (let d = 1; d <= half; d++) {
    const col = (centerK - d + W) % W;
    clearLumTotal += clearLumSumCol[col];
    clearCountTotal += clearCountCol[col];
  }

  const clearLum = clearCountTotal > 0 ? clearLumTotal / clearCountTotal : 0.21;
  const uGain = THREE.MathUtils.clamp(0.21 / Math.max(clearLum, 1e-4), 1.0, 2.6);

  return { uCenter, uGain };
}

function createSkyDome(skyTex, uShift, uGain) {
  const geometry = new THREE.SphereGeometry(5000, 48, 24);
  const material = new THREE.ShaderMaterial({
    uniforms: {
      uMap: { value: skyTex },
      uShift: { value: uShift },
      uElevShift: { value: THREE.MathUtils.degToRad(ELEV_SHIFT_DEG) },
      uGain: { value: uGain },
      uSaturation: { value: SKY_SATURATION },
      uBlueTint: { value: new THREE.Vector3(...BLUE_TINT) },
      uCloudSat0: { value: CLOUD_SAT0 },
      uCloudSat1: { value: CLOUD_SAT1 },
      uCloudGain: { value: CLOUD_GAIN },
      uCloudGamma: { value: CLOUD_GAMMA },
      uCloudTint: { value: new THREE.Vector3(...CLOUD_TINT) },
      uCloudRightDark: { value: CLOUD_RIGHT_DARK },
      uCloudLowDark: { value: CLOUD_LOW_DARK },
    },
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vDir = position;
        vec4 clip = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        gl_Position = clip.xyww;
      }
    `,
    fragmentShader: `
      const vec3 BANK_TINT = vec3(0.70, 0.98, 1.75);
      uniform sampler2D uMap;
      uniform float uShift;
      uniform float uElevShift;
      uniform float uGain;
      uniform float uSaturation;
      uniform vec3 uBlueTint;
      uniform float uCloudSat0;
      uniform float uCloudSat1;
      uniform float uCloudGain;
      uniform float uCloudGamma;
      uniform vec3 uCloudTint;
      uniform float uCloudRightDark;
      uniform float uCloudLowDark;
      varying vec3 vDir;

      void main() {
        vec3 d = normalize(vDir);
        float elev = asin(clamp(d.y, -1.0, 1.0)) + uElevShift;
        float u = fract(atan(d.z, d.x) / 6.28318530718 + 0.5 + uShift);
        float v = clamp(elev / 3.14159265 + 0.5, 0.001, 0.999);
        vec3 raw = texture2D(uMap, vec2(u, v)).rgb;
        float mx = max(raw.r, max(raw.g, raw.b));
        float mn = min(raw.r, min(raw.g, raw.b));
        float sat = mx > 0.0 ? (mx - mn) / mx : 0.0;
        float cloudness = 1.0 - smoothstep(uCloudSat0, uCloudSat1, sat);

        vec3 blue = raw * uGain;
        float lb = dot(blue, vec3(0.2126, 0.7152, 0.0722));
        blue = mix(vec3(lb), blue, uSaturation);
        blue *= uBlueTint;

        vec3 cld = pow(max(raw * uCloudGain, 0.0), vec3(uCloudGamma));
        cld *= uCloudTint;
        float az = atan(d.x, -d.z);
        cld *= mix(1.0, uCloudRightDark, smoothstep(0.10, 0.70, az));
        cld *= mix(uCloudLowDark, 1.0, smoothstep(0.04, 0.30, asin(clamp(d.y, -1.0, 1.0))));

        vec3 col = mix(blue, cld, cloudness);
        float cl = dot(col, vec3(0.2126, 0.7152, 0.0722));
        float blueness = (raw.b - raw.r) / max(raw.b, 0.001);
        float cloudW = max(cloudness, 1.0 - smoothstep(0.08, 0.30, blueness));
        float el = asin(clamp(d.y, -1.0, 1.0));
        float k = smoothstep(0.22, 0.72, cl);
        k += 0.16 * (1.0 - smoothstep(0.10, 0.26, el));
        k -= 0.16 * smoothstep(0.30, 0.75, az) * smoothstep(0.14, 0.36, el);
        k = clamp(k, 0.0, 1.0);
        vec3 cDark = vec3(0.10, 0.15, 0.27);
        vec3 cMid = vec3(0.24, 0.33, 0.50);
        vec3 cLite = vec3(0.80, 0.85, 0.92);
        vec3 ramp = k < 0.5 ? mix(cDark, cMid, k * 2.0) : mix(cMid, cLite, k * 2.0 - 1.0);
        col = mix(col, ramp, 0.9 * cloudW);
        col = clamp(col, 0.0, 1.0);
        float gMax = max(col.r, max(col.g, col.b));
        float gMin = min(col.r, min(col.g, col.b));
        float gSat = (gMax - gMin) / max(gMax, 0.001);
        float gL = dot(col, vec3(0.2126, 0.7152, 0.0722));
        float bankW = 1.0 - smoothstep(0.62, 0.82, gSat);
        float gShade = mix(1.30, 0.62, smoothstep(0.10, 0.38, el));
        vec3 gSlate = gL * gShade * BANK_TINT;
        float gKeepWhite = 0.55 * smoothstep(0.55, 0.90, gL);
        col = mix(col, gSlate, bankW * (1.0 - gKeepWhite));
        col = clamp(col, 0.0, 1.0);
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }
    `,
    side: THREE.BackSide,
    depthWrite: false,
    depthTest: true,
    depthFunc: THREE.LessEqualDepth,
    fog: false,
    toneMapped: false,
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'sky';
  mesh.frustumCulled = false;
  mesh.renderOrder = -10;
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  return mesh;
}

function createDistantRidge(camera) {
  const dist = Math.min(camera.far * 0.7, 700);
  const origin = camera.position;

  const segX = 64;
  const segY = 4;
  const pxMin = 0.35;
  const pxMax = 1.35;
  const botPy = -0.35;

  const ridgeTopColor = new THREE.Color('#3f5271');
  const ridgeLowColor = new THREE.Color('#5f7392');
  const tmpColor = new THREE.Color();

  const vertCount = (segX + 1) * (segY + 1);
  const positions = new Float32Array(vertCount * 3);
  const colors = new Float32Array(vertCount * 3);

  let vi = 0;
  for (let iy = 0; iy <= segY; iy++) {
    const v = iy / segY;
    for (let ix = 0; ix <= segX; ix++) {
      const u = ix / segX;
      const px = THREE.MathUtils.lerp(pxMin, pxMax, u);
      const topPy =
        THREE.MathUtils.lerp(-0.04, 0.05, smoothstep(0.50, 0.80, px)) +
        0.003 * Math.sin(px * 19.0) +
        0.0018 * Math.sin(px * 43.0 + 1.2);
      const py = THREE.MathUtils.lerp(botPy, topPy, v);

      const p = vi * 3;
      positions[p] = origin.x + px * dist;
      positions[p + 1] = origin.y + py * dist;
      positions[p + 2] = origin.z - dist;

      const blend = smoothstep(0.0, 0.25, topPy - py);
      tmpColor.copy(ridgeTopColor).lerp(ridgeLowColor, blend);
      colors[p] = tmpColor.r;
      colors[p + 1] = tmpColor.g;
      colors[p + 2] = tmpColor.b;
      vi++;
    }
  }

  const indices = [];
  const stride = segX + 1;
  for (let iy = 0; iy < segY; iy++) {
    for (let ix = 0; ix < segX; ix++) {
      const a = iy * stride + ix;
      const b = a + 1;
      const c = (iy + 1) * stride + ix;
      const d = c + 1;
      indices.push(a, b, d, a, d, c);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();

  const material = new THREE.MeshBasicMaterial({
    vertexColors: true,
    fog: false,
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'distantRidge';
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  return mesh;
}

export async function build(ctx) {
  const { scene, camera, renderer } = ctx;

  const textureLoader =
    ctx.assets && ctx.assets.textureLoader
      ? ctx.assets.textureLoader
      : new THREE.TextureLoader();
  const rgbeLoader = new RGBELoader();

  const [skyTex, envTex] = await Promise.all([
    textureLoader.loadAsync('assets/sky/aristea_wreck_puresky_8k.jpg'),
    rgbeLoader.loadAsync('assets/sky/aristea_wreck_puresky_1k.hdr'),
  ]);

  skyTex.colorSpace = THREE.SRGBColorSpace;
  skyTex.generateMipmaps = false;
  skyTex.minFilter = THREE.LinearFilter;
  skyTex.magFilter = THREE.LinearFilter;
  skyTex.wrapS = THREE.RepeatWrapping;
  skyTex.needsUpdate = true;

  const { uCenter, uGain } = analyzeSky(skyTex.image);
  const uShift = uCenter - 0.25;

  scene.background = null;

  skyMesh = createSkyDome(skyTex, uShift, uGain);
  skyMesh.position.copy(camera.position);
  scene.add(skyMesh);

  envTex.mapping = THREE.EquirectangularReflectionMapping;
  scene.environment = envTex;
  scene.environmentIntensity = 1.2;
  scene.environmentRotation.set(0, (uCenter - 0.25) * 2 * Math.PI, 0);

  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = EXPOSURE;

  const hemiLight = scene.getObjectByName('hemiLight');
  if (hemiLight) {
    hemiLight.intensity = 0.40;
  }

  const sunLight = scene.getObjectByName('sunLight');
  if (sunLight) {
    sunLight.color.set('#ffe9c8');
    sunLight.intensity = 3.4;
  }

  scene.add(createDistantRidge(camera));
}

export function update(ctx, t) {
  if (skyMesh) {
    skyMesh.position.copy(ctx.camera.position);
  }
}
