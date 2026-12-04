import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { heightAt, mixAt, LANDMARKS } from './terrain.js';

const DEG2RAD = THREE.MathUtils.DEG2RAD;
const clamp = THREE.MathUtils.clamp;

const SHRUB_MODEL = 'assets/models/shrub_02/shrub_02_1k.gltf';
const GRASS_MODEL = 'assets/models/grass_medium_02/grass_medium_02_1k.gltf';

const SHRUB_TINTS = [
  [1.0, 1.0, 1.0],
  [1.0, 0.99, 0.97],
  [1.02, 1.0, 0.96],
];

function mulberry32(seed) {
  let a = seed >>> 0;
  return function rand() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash2(ix, iz) {
  let n = Math.imul(ix, 374761393) + Math.imul(iz, 668265263);
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  n = (n ^ (n >>> 16)) >>> 0;
  return n / 4294967295;
}

function clump(x, z) {
  const sx = x / 7;
  const sz = z / 7;
  const ix = Math.floor(sx);
  const iz = Math.floor(sz);
  const fx = sx - ix;
  const fz = sz - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz);
  const b = hash2(ix + 1, iz);
  const c = hash2(ix, iz + 1);
  const d = hash2(ix + 1, iz + 1);
  const ab = a + (b - a) * ux;
  const cd = c + (d - c) * ux;
  return ab + (cd - ab) * uz;
}

function collectMeshes(root) {
  root.updateMatrixWorld(true);
  const meshes = [];
  root.traverse((obj) => {
    if (obj.isMesh && obj.geometry) meshes.push(obj);
  });
  return meshes;
}

function prepareSourceMeshes(srcMeshes) {
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  return srcMeshes.map((srcMesh) => {
    const geo = srcMesh.geometry.clone();
    geo.applyMatrix4(srcMesh.matrixWorld);
    geo.computeBoundingBox();
    const box = geo.boundingBox;
    box.getSize(size);
    box.getCenter(center);
    geo.translate(-center.x, -box.min.y, -center.z);
    const srcMat = Array.isArray(srcMesh.material) ? srcMesh.material[0] : srcMesh.material;
    return {
      geo,
      map: srcMat ? srcMat.map : null,
      sx: Math.max(size.x, 1e-4),
      sy: Math.max(size.y, 1e-4),
      sz: Math.max(size.z, 1e-4),
    };
  });
}

function computeRowMean(renderer, rt, rowY, pixelBuf) {
  renderer.readRenderTargetPixels(rt, 0, rowY, 2048, 512, pixelBuf);
  let sum = 0;
  let count = 0;
  for (let i = 0; i < pixelBuf.length; i += 4) {
    if (pixelBuf[i + 3] > 127) {
      sum += pixelBuf[i] + pixelBuf[i + 1] + pixelBuf[i + 2];
      count++;
    }
  }
  if (count === 0) return 0.2;
  return sum / (count * 3 * 255);
}

function bakeAtlas(renderer, shrubMeshes, grassMeshes) {
  const rt = new THREE.WebGLRenderTarget(2048, 1024, {
    depthBuffer: true,
    generateMipmaps: true,
    minFilter: THREE.LinearMipmapLinearFilter,
    magFilter: THREE.LinearFilter,
  });

  const prevTarget = renderer.getRenderTarget();
  const prevClearColor = new THREE.Color();
  renderer.getClearColor(prevClearColor);
  const prevClearAlpha = renderer.getClearAlpha();
  const prevAutoClear = renderer.autoClear;
  const prevToneMapping = renderer.toneMapping;

  renderer.autoClear = false;
  renderer.toneMapping = THREE.NoToneMapping;

  const tempScene = new THREE.Scene();
  const shrubBg = new THREE.Color('#6a5c5a');
  const grassBg = new THREE.Color('#6f7440');
  const aspects = new Float32Array(8);

  const preparedShrubs = prepareSourceMeshes(shrubMeshes);
  const preparedGrass = prepareSourceMeshes(grassMeshes);

  const SHRUB_SCALES = [1.0, 0.92, 0.80, 0.95, 0.72];
  const SHRUB_OFFSETS = [0, -0.12, 0.14, 0.06, -0.08];
  const SHRUB_GREYS = [1.0, 0.82, 0.70, 0.90, 0.75];

  const GRASS_SCALES = [1.0, 0.9, 0.8];
  const GRASS_OFFSETS = [0, -0.5, 0.5];
  const GRASS_GREYS = [1.0, 0.85, 0.75];

  const bakeCell = (preparedList, c, copies, row, cellIndex, bg) => {
    const isShrub = copies === 5;
    const scales = isShrub ? SHRUB_SCALES : GRASS_SCALES;
    const offsets = isShrub ? SHRUB_OFFSETS : GRASS_OFFSETS;
    const greys = isShrub ? SHRUB_GREYS : GRASS_GREYS;

    const H0 = preparedList[c % preparedList.length].sy;
    let maxHalfW = 1e-4;
    const tempMeshes = [];
    const tempMats = [];

    for (let k = 0; k < copies; k++) {
      const src = preparedList[(c + k) % preparedList.length];
      const s = (H0 / src.sy) * scales[k];
      const px = offsets[k] * H0;
      const rotDeg = isShrub ? k * 37 + c * 20 : k * 60;

      const halfExtent = Math.abs(px) + s * 0.5 * Math.hypot(src.sx, src.sz);
      if (halfExtent > maxHalfW) maxHalfW = halfExtent;

      const mat = new THREE.MeshBasicMaterial({
        map: src.map,
        alphaTest: 0.5,
        side: THREE.DoubleSide,
        color: new THREE.Color().setScalar(greys[k]),
      });
      const tempMesh = new THREE.Mesh(src.geo, mat);
      tempMesh.scale.setScalar(s);
      tempMesh.rotation.y = rotDeg * DEG2RAD;
      tempMesh.position.set(px, 0, 0);
      tempScene.add(tempMesh);
      tempMeshes.push(tempMesh);
      tempMats.push(mat);
    }

    const H = H0 * 1.04;
    const W = 1.02 * 2 * maxHalfW;
    aspects[cellIndex] = W / H;

    const orthoCam = new THREE.OrthographicCamera(-W / 2, W / 2, H, 0, 0.1, 100);
    orthoCam.position.set(0, 0, 50);
    orthoCam.lookAt(0, 0, 0);
    orthoCam.updateProjectionMatrix();
    orthoCam.updateMatrixWorld(true);

    rt.viewport.set(c * 512, row * 512, 512, 512);
    rt.scissor.set(c * 512, row * 512, 512, 512);
    rt.scissorTest = true;
    renderer.setRenderTarget(rt);
    renderer.setClearColor(bg, 0);
    renderer.clear();
    renderer.render(tempScene, orthoCam);

    for (let k = 0; k < tempMeshes.length; k++) {
      tempScene.remove(tempMeshes[k]);
      tempMats[k].dispose();
    }
  };

  for (let col = 0; col < 4; col++) {
    bakeCell(preparedShrubs, col, 5, 1, col, shrubBg);
  }
  for (let col = 0; col < 4; col++) {
    bakeCell(preparedGrass, col, 3, 0, 4 + col, grassBg);
  }

  for (let i = 0; i < preparedShrubs.length; i++) preparedShrubs[i].geo.dispose();
  for (let i = 0; i < preparedGrass.length; i++) preparedGrass[i].geo.dispose();

  rt.scissorTest = false;
  rt.viewport.set(0, 0, 2048, 1024);
  rt.scissor.set(0, 0, 2048, 1024);
  renderer.setRenderTarget(prevTarget);
  renderer.setClearColor(prevClearColor, prevClearAlpha);
  renderer.autoClear = prevAutoClear;
  renderer.toneMapping = prevToneMapping;

  const pixelBuf = new Uint8Array(2048 * 512 * 4);
  const shrubMean = computeRowMean(renderer, rt, 512, pixelBuf);
  const grassMean = computeRowMean(renderer, rt, 0, pixelBuf);

  return { rt, aspects, shrubMean, grassMean };
}

function nearLandmark(x, z) {
  const dx1 = x - LANDMARKS.tallSnag.x;
  const dz1 = z - LANDMARKS.tallSnag.z;
  if (dx1 * dx1 + dz1 * dz1 < 1.0) return true;
  const dx2 = x - LANDMARKS.stump.x;
  const dz2 = z - LANDMARKS.stump.z;
  return dx2 * dx2 + dz2 * dz2 < 1.0;
}

const SHADOW_LANES = [
  { x: LANDMARKS.tallSnag.x, z: LANDMARKS.tallSnag.z, len: 10 },
  { x: LANDMARKS.stump.x, z: LANDMARKS.stump.z, len: 5 },
  { x: LANDMARKS.snagA.x, z: LANDMARKS.snagA.z, len: 10 },
  { x: LANDMARKS.snagB.x, z: LANDMARKS.snagB.z, len: 9 },
];

function laneDistance(x, z) {
  let best = Infinity;
  for (let i = 0; i < SHADOW_LANES.length; i++) {
    const L = SHADOW_LANES[i];
    const dx = x - L.x;
    const dz = z - L.z;
    const t = clamp(dx * 0.6 + dz * 0.8, 0, L.len);
    const d = Math.hypot(dx - 0.6 * t, dz - 0.8 * t);
    if (d < best) best = d;
  }
  return best;
}

const TS = LANDMARKS;
const TRUNK_SHADOWS = [
  { x0: TS.tallSnag.x, z0: TS.tallSnag.z, x1: TS.tallSnag.x + 5.3, z1: TS.tallSnag.z + 7.05, w0: 0.45, w1: 0.25 },
  { x0: TS.stump.x, z0: TS.stump.z, x1: TS.stump.x + 2.5, z1: TS.stump.z + 3.3, w0: 0.36, w1: 0.28 },
  { x0: TS.snagA.x, z0: TS.snagA.z, x1: TS.snagA.x + 6.7, z1: TS.snagA.z + 6.6, w0: 0.32, w1: 0.16 },
  { x0: TS.snagB.x, z0: TS.snagB.z, x1: TS.snagB.x + 4.4, z1: TS.snagB.z + 5.8, w0: 0.24, w1: 0.12 },
];

function inTrunkShadow(x, z) {
  for (let i = 0; i < TRUNK_SHADOWS.length; i++) {
    const S = TRUNK_SHADOWS[i];
    const ex = S.x1 - S.x0;
    const ez = S.z1 - S.z0;
    const t = clamp(((x - S.x0) * ex + (z - S.z0) * ez) / (ex * ex + ez * ez), 0, 1);
    const d = Math.hypot(x - (S.x0 + ex * t), z - (S.z0 + ez * t));
    if (d < S.w0 + (S.w1 - S.w0) * t + 0.25) return true;
  }
  return false;
}

export async function build(ctx) {
  const rand = mulberry32(4242);
  const randRange = (min, max) => min + (max - min) * rand();
  const pick = (arr) => arr[Math.floor(rand() * arr.length)];

  const loader = new GLTFLoader();
  const [shrubGltf, grassGltf] = await Promise.all([
    loader.loadAsync(SHRUB_MODEL),
    loader.loadAsync(GRASS_MODEL),
  ]);

  const shrubMeshes = collectMeshes(shrubGltf.scene);
  const grassMeshes = collectMeshes(grassGltf.scene);
  const { rt, aspects, shrubMean, grassMean } = bakeAtlas(ctx.renderer, shrubMeshes, grassMeshes);

  const GRASS_MAIN_TARGET = 9000;
  const GRASS_LANE_TARGET = 1120;
  const MAX_CARDS = (1300 + 1600 + 150 + 300 + 700) * 3 + (GRASS_MAIN_TARGET + GRASS_LANE_TARGET) * 2;
  const positions = new Float32Array(MAX_CARDS * 4 * 3);
  const normals = new Float32Array(MAX_CARDS * 4 * 3);
  const uvs = new Float32Array(MAX_CARDS * 4 * 2);
  const colors = new Float32Array(MAX_CARDS * 4 * 3);
  const indices = new Uint32Array(MAX_CARDS * 6);

  const du = 1 / 2048;
  const dv = 1 / 1024;
  let cardCount = 0;

  function addCard(cx, cz, angle, height, tilt, cell, flipU, tint) {
    if (cardCount >= MAX_CARDS) return;
    const width = height * aspects[cell];
    const ca = Math.cos(angle);
    const sa = Math.sin(angle);
    const hw = width * 0.5;

    const x0 = cx - ca * hw;
    const z0 = cz - sa * hw;
    const y0 = heightAt(x0, z0) - 0.08;

    const x1 = cx + ca * hw;
    const z1 = cz + sa * hw;
    const y1 = heightAt(x1, z1) - 0.08;

    const lean = height * Math.tan(tilt);
    const lx = -sa * lean;
    const lz = ca * lean;

    const x2 = x0 + lx;
    const y2 = y0 + height;
    const z2 = z0 + lz;

    const x3 = x1 + lx;
    const y3 = y1 + height;
    const z3 = z1 + lz;

    const e1x = x1 - x0;
    const e1y = y1 - y0;
    const e1z = z1 - z0;
    let nx = e1y * lz - e1z * height;
    let ny = e1z * lx - e1x * lz;
    let nz = e1x * height - e1y * lx;
    const nLen = Math.hypot(nx, ny, nz) || 1;
    nx /= nLen;
    ny /= nLen;
    nz /= nLen;

    const vBase = cardCount * 4;
    let p = vBase * 3;
    positions[p] = x0; positions[p + 1] = y0; positions[p + 2] = z0;
    positions[p + 3] = x1; positions[p + 4] = y1; positions[p + 5] = z1;
    positions[p + 6] = x2; positions[p + 7] = y2; positions[p + 8] = z2;
    positions[p + 9] = x3; positions[p + 10] = y3; positions[p + 11] = z3;

    normals[p] = nx; normals[p + 1] = ny; normals[p + 2] = nz;
    normals[p + 3] = nx; normals[p + 4] = ny; normals[p + 5] = nz;
    normals[p + 6] = nx; normals[p + 7] = ny; normals[p + 8] = nz;
    normals[p + 9] = nx; normals[p + 10] = ny; normals[p + 11] = nz;

    colors[p] = tint[0]; colors[p + 1] = tint[1]; colors[p + 2] = tint[2];
    colors[p + 3] = tint[0]; colors[p + 4] = tint[1]; colors[p + 5] = tint[2];
    colors[p + 6] = tint[0]; colors[p + 7] = tint[1]; colors[p + 8] = tint[2];
    colors[p + 9] = tint[0]; colors[p + 10] = tint[1]; colors[p + 11] = tint[2];

    const col = cell & 3;
    const isShrub = cell < 4;
    const u0 = col * 0.25 + du;
    const u1 = (col + 1) * 0.25 - du;
    const uL = flipU ? u1 : u0;
    const uR = flipU ? u0 : u1;
    const vBot = (isShrub ? 0.5 : 0.0) + dv;
    const vTop = (isShrub ? 1.0 : 0.5) - dv;

    const uBase = vBase * 2;
    uvs[uBase] = uL; uvs[uBase + 1] = vBot;
    uvs[uBase + 2] = uR; uvs[uBase + 3] = vBot;
    uvs[uBase + 4] = uL; uvs[uBase + 5] = vTop;
    uvs[uBase + 6] = uR; uvs[uBase + 7] = vTop;

    const iBase = cardCount * 6;
    indices[iBase] = vBase;
    indices[iBase + 1] = vBase + 1;
    indices[iBase + 2] = vBase + 3;
    indices[iBase + 3] = vBase;
    indices[iBase + 4] = vBase + 3;
    indices[iBase + 5] = vBase + 2;

    cardCount++;
  }

  // A) Scrub bushes (3 crossed vertical planes at 0, 60, 120 deg)
  const bushRegions = [
    { xMin: -35, xMax: 55, zMin: -16, zMax: 22, count: 1300, hMin: 0.6, hMax: 1.5, rockFace: false, c0: 0.38 },
    { xMin: -95, xMax: -10, zMin: -72, zMax: 10, count: 1600, hMin: 0.6, hMax: 1.5, rockFace: false, c0: 0.32 },
    { xMin: -15, xMax: 75, zMin: -62, zMax: -14, count: 150, hMin: 0.5, hMax: 1.1, rockFace: true },
    { xMin: -70, xMax: 60, zMin: -100, zMax: -62, count: 300, hMin: 0.8, hMax: 1.6, rockFace: false, c0: 0.35 },
    { xMin: 4, xMax: 60, zMin: -14, zMax: 13, count: 700, hMin: 0.8, hMax: 1.7, rockFace: false, rockMax: 0.75, dense: true },
  ];

  for (let r = 0; r < bushRegions.length; r++) {
    const reg = bushRegions[r];
    const rockMax = reg.rockMax !== undefined ? reg.rockMax : 0.45;
    const dense = Boolean(reg.dense);
    const maxAttempts = reg.count * 30;
    let placed = 0;

    for (let attempt = 0; attempt < maxAttempts && placed < reg.count; attempt++) {
      const x = randRange(reg.xMin, reg.xMax);
      const z = randRange(reg.zMin, reg.zMax);
      if (nearLandmark(x, z) || laneDistance(x, z) < 1.6) continue;
      if (Math.hypot(x + 9, z - 9) < 5.5 && rand() < 0.85) continue;

      const m = mixAt(x, z);
      if (reg.rockFace) {
        if (m.rock >= 0.5 && rand() >= 0.05) continue;
      } else {
        if (m.rock > rockMax) continue;
        let prob;
        if (dense) {
          prob = clamp(0.3 + 1.1 * clump(x, z), 0, 1) * (1 - 0.4 * m.grass);
        } else {
          const u = clamp((clump(x, z) - reg.c0) / 0.26, 0, 1);
          prob = u * u * (3 - 2 * u) * (1 - 0.5 * m.grass);
        }
        if (rand() > prob) continue;
      }

      const h = reg.hMin + (reg.hMax - reg.hMin) * Math.pow(rand(), 1.5);
      const a0 = randRange(0, Math.PI);
      const b = randRange(0.82, 1.06);
      const patch = 0.84 + 0.26 * clump(x * 0.35 + 40, z * 0.35 - 25);
      const sh = clamp((x + 2) / 6, 0, 1) * clamp((z + 12) / 8, 0, 1);
      const shade = 1 - 0.50 * sh;
      const f = clamp((-25 - z) / 40, 0, 1);
      const band = r === 4 ? [1.02, 0.99, 0.96] : [1, 1, 1];
      const k = b * patch * shade * (1 - 0.06 * f);
      const baseTint = pick(SHRUB_TINTS);
      const tint = [
        baseTint[0] * band[0] * k * (1 - 0.02 * f),
        baseTint[1] * band[1] * k,
        baseTint[2] * band[2] * k * (1 - 0.05 * f),
      ];
      const cell = Math.floor(rand() * 4);

      const angles = [
        a0 + randRange(-8, 8) * DEG2RAD,
        a0 + (60 + randRange(-8, 8)) * DEG2RAD,
        a0 + (120 + randRange(-8, 8)) * DEG2RAD,
      ];
      const tilts = [
        randRange(4, 12) * DEG2RAD,
        -randRange(4, 12) * DEG2RAD,
        randRange(2, 8) * DEG2RAD,
      ];

      for (let c = 0; c < 3; c++) {
        addCard(x, z, angles[c], h, tilts[c], cell, rand() < 0.5, tint);
      }
      placed++;
    }
  }

  // B) Grass tufts (2 crossed planes)
  {
    const maxAttempts = GRASS_MAIN_TARGET * 30;
    let placed = 0;

    for (let attempt = 0; attempt < maxAttempts && placed < GRASS_MAIN_TARGET; attempt++) {
      const x = randRange(-70, 55);
      const z = randRange(-60, 24);
      const m = mixAt(x, z);
      if (m.grass <= 0.25 || m.rock >= 0.3) continue;
      if (clump(x, z) > 0.6 && rand() < 0.6) continue;
      if (z < -12 && rand() > 0.55) continue;

      const h = randRange(0.30, 0.60);
      const a0 = randRange(0, Math.PI);
      const b = randRange(0.78, 1.0);
      const straw = rand() < 0.10;
      const sh = clamp((x + 2) / 6, 0, 1) * clamp((z + 12) / 8, 0, 1);
      const patch = 0.86 + 0.22 * clump(x * 0.35 + 40, z * 0.35 - 25);
      const shad = inTrunkShadow(x, z) ? 0.3 : 1.0;
      const f = clamp((-12 - z) / 40, 0, 1);
      const k = b * patch * (1 - 0.45 * sh) * shad * (1 - 0.15 * f);
      const tint = [
        (straw ? 1.08 : 1.0) * k,
        (straw ? 1.02 : 1.0) * k,
        (straw ? 0.88 : 1.0) * k,
      ];
      const cell = 4 + Math.floor(rand() * 4);

      addCard(x, z, a0, h, 8 * DEG2RAD, cell, rand() < 0.5, tint);
      addCard(x, z, a0 + Math.PI * 0.5, h, -8 * DEG2RAD, cell, rand() < 0.5, tint);
      placed++;
    }
  }

  // B2) Short lane grass (2 crossed planes)
  {
    const maxAttempts = GRASS_LANE_TARGET * 30;
    let placed = 0;

    for (let attempt = 0; attempt < maxAttempts && placed < GRASS_LANE_TARGET; attempt++) {
      const L = pick(SHADOW_LANES);
      const t = randRange(-1.0, L.len + 1.0);
      const s = randRange(-2.4, 2.4);
      const x = L.x + 0.6 * t - 0.8 * s;
      const z = L.z + 0.8 * t + 0.6 * s;
      if (mixAt(x, z).rock >= 0.3 || nearLandmark(x, z)) continue;

      const h = randRange(0.22, 0.38);
      const a0 = randRange(0, Math.PI);
      const b = randRange(0.78, 1.0);
      const straw = rand() < 0.10;
      const sh = clamp((x + 2) / 6, 0, 1) * clamp((z + 12) / 8, 0, 1);
      const patch = 0.86 + 0.22 * clump(x * 0.35 + 40, z * 0.35 - 25);
      const shad = inTrunkShadow(x, z) ? 0.3 : 1.0;
      const k = b * patch * (1 - 0.45 * sh) * shad;
      const tint = [
        (straw ? 1.08 : 1.0) * k,
        (straw ? 1.02 : 1.0) * k,
        (straw ? 0.88 : 1.0) * k,
      ];
      const cell = 4 + Math.floor(rand() * 4);

      addCard(x, z, a0, h, 8 * DEG2RAD, cell, rand() < 0.5, tint);
      addCard(x, z, a0 + Math.PI * 0.5, h, -8 * DEG2RAD, cell, rand() < 0.5, tint);
      placed++;
    }
  }

  const vCount = cardCount * 4;
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions.subarray(0, vCount * 3), 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(normals.subarray(0, vCount * 3), 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs.subarray(0, vCount * 2), 2));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors.subarray(0, vCount * 3), 3));
  geometry.setIndex(new THREE.BufferAttribute(indices.subarray(0, cardCount * 6), 1));

  const shrubTargetColor = new THREE.Color('#6a6161');
  const grassTargetColor = new THREE.Color('#7a8656');
  const shrubTarget = new THREE.Vector3(shrubTargetColor.r, shrubTargetColor.g, shrubTargetColor.b);
  const grassTarget = new THREE.Vector3(grassTargetColor.r, grassTargetColor.g, grassTargetColor.b);

  const material = new THREE.MeshStandardMaterial({
    map: rt.texture,
    vertexColors: true,
    roughness: 1,
    metalness: 0,
    side: THREE.DoubleSide,
  });
  material.customProgramCacheKey = () => 'brush-baked-v6';
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uShrubMean = { value: shrubMean };
    shader.uniforms.uGrassMean = { value: grassMean };
    shader.uniforms.uShrubTarget = { value: shrubTarget };
    shader.uniforms.uGrassTarget = { value: grassTarget };
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        '#include <common>\nuniform float uShrubMean;\nuniform float uGrassMean;\nuniform vec3 uShrubTarget;\nuniform vec3 uGrassTarget;'
      )
      .replace(
        '#include <map_fragment>',
        `#ifdef USE_MAP
          vec4 texel = texture2D( map, vMapUv, 0.0 );
          float distToCam = length( vViewPosition );
          float isShrub = step( 0.5, vMapUv.y );
          float cardV = clamp( ( vMapUv.y - isShrub * 0.5 ) * 2.0, 0.0, 1.0 );
          float cellU = fract( vMapUv.x * 4.0 );
          float far = smoothstep( 25.0, 70.0, distToCam );
          float dome = 1.0 - smoothstep( 0.70, 1.0, length( vec2( ( cellU - 0.5 ) * 2.0, cardV ) ) );
          float a = texel.a * mix( 1.15, 2.8, smoothstep( 10.0, 60.0, distToCam ) ) * mix( 1.0, dome, far );
          if ( a < 0.34 ) discard;
          float rowMean = mix( uGrassMean, uShrubMean, isShrub );
          vec3 rowTarget = mix( uGrassTarget, uShrubTarget, isShrub );
          float rel = clamp( dot( texel.rgb, vec3( 0.3333 ) ) / max( rowMean, 0.001 ), 0.70, 1.25 );
          vec3 alb = rowTarget * rel;
          diffuseColor.rgb *= alb * mix( 0.62, 1.10, cardV );
          diffuseColor.a = 1.0;
        #endif`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        vec3 brushUp = normalize( ( viewMatrix * vec4( 0.0, 1.0, 0.0, 0.0 ) ).xyz );
        normal = normalize( brushUp * 0.8 + normal * 0.2 );`
      )
      .replace(
        '#include <opaque_fragment>',
        'outgoingLight = diffuseColor.rgb;\n#include <opaque_fragment>'
      );
  };

  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'brush';
  mesh.castShadow = true;
  mesh.receiveShadow = false;
  mesh.frustumCulled = false;
  mesh.customDepthMaterial = new THREE.MeshDepthMaterial({
    depthPacking: THREE.RGBADepthPacking,
    map: rt.texture,
    alphaTest: 0.5,
    side: THREE.DoubleSide,
  });

  ctx.scene.add(mesh);

  // Baked trunk shadow ribbons
  const sPos = [];
  const sUv = [];
  const sIdx = [];
  let sVertBase = 0;

  for (let s = 0; s < TRUNK_SHADOWS.length; s++) {
    const { x0, z0, x1, z1, w0, w1 } = TRUNK_SHADOWS[s];
    const dx = x1 - x0;
    const dz = z1 - z0;
    const len = Math.hypot(dx, dz);
    const N = Math.ceil(len / 0.4);
    const px = -dz / len;
    const pz = dx / len;

    for (let i = 0; i <= N; i++) {
      const t = i / N;
      const cx = x0 + dx * t;
      const cz = z0 + dz * t;
      const hw = 2.0 * (w0 + (w1 - w0) * t);
      const lx = cx - px * hw;
      const lz = cz - pz * hw;
      const rx = cx + px * hw;
      const rz = cz + pz * hw;

      sPos.push(
        lx, heightAt(lx, lz) + 0.10, lz,
        cx, heightAt(cx, cz) + 0.10, cz,
        rx, heightAt(rx, rz) + 0.10, rz
      );
      sUv.push(0, t, 0.5, t, 1, t);
    }

    for (let i = 0; i < N; i++) {
      const r0 = sVertBase + i * 3;
      const r1 = r0 + 3;
      sIdx.push(
        r0, r0 + 1, r1 + 1,
        r0, r1 + 1, r1,
        r0 + 1, r0 + 2, r1 + 2,
        r0 + 1, r1 + 2, r1 + 1
      );
    }
    sVertBase += (N + 1) * 3;
  }

  const shadowGeo = new THREE.BufferGeometry();
  shadowGeo.setAttribute('position', new THREE.Float32BufferAttribute(sPos, 3));
  shadowGeo.setAttribute('uv', new THREE.Float32BufferAttribute(sUv, 2));
  shadowGeo.setIndex(sIdx);

  const sData = new Uint8Array(64 * 4);
  for (let i = 0; i < 64; i++) {
    const u = i / 63;
    const alpha = u < 0.36 ? u / 0.36 : u > 0.64 ? (1 - u) / 0.36 : 1;
    sData[i * 4] = 15;
    sData[i * 4 + 1] = 18;
    sData[i * 4 + 2] = 12;
    sData[i * 4 + 3] = Math.round(alpha * 255);
  }
  const shadowTex = new THREE.DataTexture(sData, 64, 1, THREE.RGBAFormat);
  shadowTex.colorSpace = THREE.SRGBColorSpace;
  shadowTex.wrapS = THREE.ClampToEdgeWrapping;
  shadowTex.wrapT = THREE.ClampToEdgeWrapping;
  shadowTex.magFilter = THREE.LinearFilter;
  shadowTex.minFilter = THREE.LinearFilter;
  shadowTex.needsUpdate = true;

  const shadowMat = new THREE.MeshBasicMaterial({
    map: shadowTex,
    transparent: true,
    opacity: 0.7,
    depthWrite: false,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: -4,
    polygonOffsetUnits: -4,
    fog: false,
  });

  const shadowMesh = new THREE.Mesh(shadowGeo, shadowMat);
  shadowMesh.name = 'trunkShadows';
  shadowMesh.renderOrder = 5;
  shadowMesh.castShadow = false;
  shadowMesh.receiveShadow = false;
  shadowMesh.frustumCulled = false;

  ctx.scene.add(shadowMesh);
}
