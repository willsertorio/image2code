import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { heightAt } from './terrain.js';

const TALL_COLUMNS = [
  { x: -72, z: 10, radius: 6.5, topY: 98 },
  { x: -57, z: 9, radius: 5.5, topY: 90 },
  { x: -66, z: -2, radius: 6.0, topY: 96 },
  { x: -52, z: -4, radius: 5.0, topY: 84 },
  { x: -64, z: -14, radius: 5.5, topY: 88 },
  { x: -78, z: -16, radius: 6.0, topY: 94 },
  { x: -54, z: -28, radius: 4.3, topY: 80 },
  { x: -56, z: -39, radius: 4.5, topY: 88 },
  { x: -62, z: -26, radius: 5.1, topY: 92 },
  { x: -65, z: -40, radius: 6.0, topY: 86 },
  { x: -75, z: -30, radius: 6.5, topY: 96 },
  { x: -55, z: -47, radius: 4.5, topY: 74 },
  { x: -63, z: -58, radius: 8.0, topY: 98 },   // central monolith
  { x: -66, z: -72, radius: 4.8, topY: 58 },
  { x: -76, z: -46, radius: 7.0, topY: 102 },
  { x: -77, z: -68, radius: 7.0, topY: 100 },
  { x: -90, z: -58, radius: 7.5, topY: 104 },
  { x: -73, z: -83, radius: 4.6, topY: 60 },
  { x: -76, z: -78, radius: 6.2, topY: 86 },
  { x: -82, z: -93, radius: 5.3, topY: 78 },
  { x: -86, z: -88, radius: 6.5, topY: 96 },
  { x: -91, z: -104, radius: 5.5, topY: 84 },
  { x: -99, z: -114, radius: 6.0, topY: 88 },
  { x: -100, z: -98, radius: 7.0, topY: 102 },
  { x: -113, z: -110, radius: 7.0, topY: 100 },
  { x: -110, z: -124, radius: 6.0, topY: 92 },
  { x: -122, z: -140, radius: 6.5, topY: 98 },
  { x: -86, z: 12, radius: 7.0, topY: 106 },
  { x: -60, z: 22, radius: 6.0, topY: 100 },
  { x: -76, z: 24, radius: 6.5, topY: 106 },
  { x: -68, z: 36, radius: 6.0, topY: 102 },
  { x: -84, z: 40, radius: 6.5, topY: 108 },
  { x: -47, z: -46, radius: 4.5, topY: 72 },
  { x: -49, z: -32, radius: 4.5, topY: 78 },
  { x: -47, z: -18, radius: 4.8, topY: 82 },
  { x: -62, z: -88, radius: 5.0, topY: 54 },
  { x: -56, z: -86, radius: 4.0, topY: 48 },
  { x: -70, z: -98, radius: 5.5, topY: 72 },
];

const OUTCROP = { x: -41, z: -37, radius: 2.4 };

const HOODOOS = [
  { x: -41.5, z: -94.8, height: 7.5 },
  { x: -38.3, z: -93.4, height: 6.4 },
  { x: -33.6, z: -91.3, height: 7.8 },
];

const PINNACLE = { x: -50, z: -68, height: 18 };

const COLOR_COLUMN = new THREE.Color(0xa9aaa8);
const COLOR_LICHEN = new THREE.Color(0x8f9464);
const COLOR_PALE = new THREE.Color(0xf6f0e6);
const COLOR_RUBBLE_GREYS = [
  new THREE.Color(0xb8b3ab),
  new THREE.Color(0xa7a29a),
  new THREE.Color(0xc9c3ba),
];
const COLOR_PINNACLE = new THREE.Color(0xcfcac2);
const COLOR_HOODOO = new THREE.Color(0xa8a198);

function mulberry32(seed) {
  let a = seed >>> 0;
  return function rand() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash3(ix, iy, iz) {
  let h =
    Math.imul(ix, 374761393) +
    Math.imul(iy, 668265263) +
    Math.imul(iz, 2147483647);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function valueNoise3(x, y, z) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fy = y - iy;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);

  const n000 = hash3(ix, iy, iz);
  const n100 = hash3(ix + 1, iy, iz);
  const n010 = hash3(ix, iy + 1, iz);
  const n110 = hash3(ix + 1, iy + 1, iz);
  const n001 = hash3(ix, iy, iz + 1);
  const n101 = hash3(ix + 1, iy, iz + 1);
  const n011 = hash3(ix, iy + 1, iz + 1);
  const n111 = hash3(ix + 1, iy + 1, iz + 1);

  const nx00 = n000 + (n100 - n000) * ux;
  const nx10 = n010 + (n110 - n010) * ux;
  const nx01 = n001 + (n101 - n001) * ux;
  const nx11 = n011 + (n111 - n011) * ux;

  const nxy0 = nx00 + (nx10 - nx00) * uy;
  const nxy1 = nx01 + (nx11 - nx01) * uy;
  return (nxy0 + (nxy1 - nxy0) * uz) * 2 - 1;
}

function fbm3(x, y, z, octaves = 3) {
  let sum = 0;
  let amp = 0.5;
  let freq = 1;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    sum += amp * valueNoise3(x * freq, y * freq, z * freq);
    norm += amp;
    amp *= 0.5;
    freq *= 2.03;
  }
  return sum / norm;
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

function randRange(rand, lo, hi) {
  return lo + (hi - lo) * rand();
}

function cleftOcclusion(wx, wy, wz, selfColIndex) {
  let maxOcc = 0;
  for (let j = 0; j < TALL_COLUMNS.length; j++) {
    if (j === selfColIndex) continue;
    const other = TALL_COLUMNS[j];
    if (other.topY <= wy) continue;
    const dist = Math.hypot(wx - other.x, wz - other.z);
    const ratio = dist / other.radius;
    const occ = smoothstep(1.7, 1.0, ratio);
    if (occ > maxOcc) maxOcc = occ;
  }
  return maxOcc;
}

function buildColumnGeometry(opts) {
  const {
    x,
    z,
    baseRadius,
    topRadius,
    topY,
    buryDepth,
    radialSegments,
    heightRings,
    fluteAmp1,
    fluteAmp2,
    noiseAmp,
    creviceCount,
    crevicePinch = 0.1,
    blockStep = 0,
    blockShift = 0,
    maxLean,
    capPeak,
    baseFlare,
    topRoundStart = 0.94,
    baseColor,
    hasLichen,
    darkCrevices,
    cleftColIndex = -1,
    rand,
  } = opts;

  const groundY = heightAt(x, z);
  const baseY = groundY - buryDepth;
  const visH = Math.max(1, topY - groundY);

  const k1 = rand() < 0.5 ? 3 : 4;
  const k2 = 6 + Math.floor(rand() * 3);
  const phi1 = rand() * Math.PI * 2;
  const phi2 = rand() * Math.PI * 2;
  const leanAngle = rand() * Math.PI * 2;
  const leanMag = maxLean * randRange(rand, 0.3, 1.0);
  const leanX = Math.cos(leanAngle) * leanMag;
  const leanZ = Math.sin(leanAngle) * leanMag;

  const ringYs = new Float32Array(heightRings);
  for (let r = 0; r < heightRings; r++) {
    ringYs[r] = baseY + (r / (heightRings - 1)) * (topY - baseY);
  }

  const creviceYs = [];
  const locked = new Set();
  const loY = groundY + 0.22 * visH;
  const hiY = groundY + 0.85 * visH;
  for (let c = 0; c < creviceCount; c++) {
    const targetY =
      loY + ((c + randRange(rand, 0.25, 0.75)) / creviceCount) * (hiY - loY);
    let bestR = -1;
    let bestDiff = Infinity;
    for (let r = 2; r < heightRings - 3; r++) {
      let ok = true;
      for (const lr of locked) {
        if (Math.abs(r - lr) < 3) ok = false;
      }
      if (!ok) continue;
      const diff = Math.abs(ringYs[r] - targetY);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestR = r;
      }
    }
    if (bestR >= 0) {
      locked.add(bestR);
      const cy = ringYs[bestR];
      creviceYs.push(cy);
      if (cy - ringYs[bestR - 1] > 0.42) {
        ringYs[bestR - 1] = Math.max(ringYs[bestR - 2] + 0.05, cy - 0.35);
      }
      if (ringYs[bestR + 1] - cy > 0.42) {
        ringYs[bestR + 1] = Math.min(ringYs[bestR + 2] - 0.05, cy + 0.35);
      }
    }
  }

  creviceYs.sort((a, b) => a - b);
  const blockCount = creviceYs.length + 1;
  const blockScales = new Float32Array(blockCount);
  const blockOffX = new Float32Array(blockCount);
  const blockOffZ = new Float32Array(blockCount);
  for (let b = 0; b < blockCount; b++) {
    blockScales[b] = blockStep > 0 ? 1 + blockStep * (rand() * 2 - 1) : 1;
    if (b > 0 && blockShift > 0) {
      blockOffX[b] = blockShift * baseRadius * (rand() * 2 - 1);
      blockOffZ[b] = blockShift * baseRadius * (rand() * 2 - 1);
    }
  }
  const topB = blockCount - 1;
  if (topB > 0) {
    blockScales[topB] = Math.min(blockScales[topB], blockScales[topB - 1] * 0.95);
    blockOffX[topB] = blockOffX[topB - 1];
    blockOffZ[topB] = blockOffZ[topB - 1];
  }
  const topOffX = blockOffX[blockCount - 1];
  const topOffZ = blockOffZ[blockCount - 1];

  const stride = radialSegments + 1;
  const ringVerts = heightRings * stride;
  const totalVerts = ringVerts + 2;
  const botCenterIdx = ringVerts;
  const topCenterIdx = ringVerts + 1;

  const positions = new Float32Array(totalVerts * 3);
  const uvs = new Float32Array(totalVerts * 2);
  const creviceMeta = new Float32Array(totalVerts);
  const fluteMeta = new Float32Array(totalVerts);
  const hMeta = new Float32Array(totalVerts);

  const uRepeat = Math.max(2, Math.round((2 * Math.PI * baseRadius) / 5));

  function profileAt(y) {
    const h = (y - groundY) / visH;
    let creviceFactor = 0;
    let blockIdx = 0;
    for (let c = 0; c < creviceYs.length; c++) {
      if (creviceYs[c] < y) blockIdx++;
      const d = Math.abs(y - creviceYs[c]) / 0.35;
      if (d < 1) {
        const p = 0.5 * (1 + Math.cos(Math.PI * d));
        if (p > creviceFactor) creviceFactor = p;
      }
    }

    const step1 = smoothstep(0.035, 0.068, h);
    const step2 = smoothstep(0.105, 0.148, h);
    const baseProf = 1 + (baseFlare - 1) * (1 - 0.52 * step1 - 0.48 * step2);
    const taper = 1 + (topRadius / baseRadius - 1) * clamp(h, 0, 1);
    const topRound = 1 - 0.25 * smoothstep(topRoundStart, 1.0, h);
    const pinch = 1 - crevicePinch * creviceFactor;
    const prof = baseProf * taper * topRound * pinch * blockScales[blockIdx];

    const leanT = clamp(h, 0, 1);
    return {
      h,
      creviceFactor,
      prof,
      cx: x + leanX * leanT + blockOffX[blockIdx],
      cz: z + leanZ * leanT + blockOffZ[blockIdx],
    };
  }

  function surfaceAt(theta, y) {
    const { prof, cx, cz } = profileAt(y);
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    const flute =
      fluteAmp1 * Math.sin(k1 * theta + phi1) +
      fluteAmp2 * Math.sin(k2 * theta + phi2);
    const nVal = fbm3(
      (cx + cosT * baseRadius) * 0.2,
      y * 0.2,
      (cz + sinT * baseRadius) * 0.2,
      3
    );
    const rad = baseRadius * prof * (1 + flute + noiseAmp * nVal);
    return {
      x: cx + cosT * rad,
      y,
      z: cz + sinT * rad,
      nx: cosT,
      nz: sinT,
    };
  }

  for (let r = 0; r < heightRings; r++) {
    const y = ringYs[r];
    const { h, creviceFactor, prof, cx, cz } = profileAt(y);

    for (let s = 0; s <= radialSegments; s++) {
      const idx = r * stride + s;
      const sWrap = s === radialSegments ? 0 : s;
      const theta = (sWrap / radialSegments) * Math.PI * 2;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);

      const flute =
        fluteAmp1 * Math.sin(k1 * theta + phi1) +
        fluteAmp2 * Math.sin(k2 * theta + phi2);
      const nVal = fbm3(
        (cx + cosT * baseRadius) * 0.2,
        y * 0.2,
        (cz + sinT * baseRadius) * 0.2,
        3
      );
      const rad = baseRadius * prof * (1 + flute + noiseAmp * nVal);

      positions[idx * 3] = cx + cosT * rad;
      positions[idx * 3 + 1] = y;
      positions[idx * 3 + 2] = cz + sinT * rad;

      uvs[idx * 2] = (s / radialSegments) * uRepeat;
      uvs[idx * 2 + 1] = y / 9;

      creviceMeta[idx] = creviceFactor;
      fluteMeta[idx] = flute;
      hMeta[idx] = h;
    }
  }

  positions[botCenterIdx * 3] = x;
  positions[botCenterIdx * 3 + 1] = baseY;
  positions[botCenterIdx * 3 + 2] = z;
  uvs[botCenterIdx * 2] = 0.5 * uRepeat;
  uvs[botCenterIdx * 2 + 1] = baseY / 9;
  hMeta[botCenterIdx] = -0.5;

  positions[topCenterIdx * 3] = x + leanX + topOffX;
  positions[topCenterIdx * 3 + 1] = topY + capPeak;
  positions[topCenterIdx * 3 + 2] = z + leanZ + topOffZ;
  uvs[topCenterIdx * 2] = 0.5 * uRepeat;
  uvs[topCenterIdx * 2 + 1] = (topY + capPeak) / 9;
  hMeta[topCenterIdx] = 1.02;

  const indices = [];
  for (let r = 0; r < heightRings - 1; r++) {
    const row0 = r * stride;
    const row1 = (r + 1) * stride;
    for (let s = 0; s < radialSegments; s++) {
      const v00 = row0 + s;
      const v01 = v00 + 1;
      const v10 = row1 + s;
      const v11 = v10 + 1;
      indices.push(v00, v10, v01, v10, v11, v01);
    }
  }

  const topRow = (heightRings - 1) * stride;
  for (let s = 0; s < radialSegments; s++) {
    indices.push(topCenterIdx, topRow + s + 1, topRow + s);
    indices.push(botCenterIdx, s, s + 1);
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();

  const normAttr = geometry.getAttribute('normal');
  for (let r = 0; r < heightRings; r++) {
    const i0 = r * stride;
    const i1 = i0 + radialSegments;
    let nx = normAttr.getX(i0) + normAttr.getX(i1);
    let ny = normAttr.getY(i0) + normAttr.getY(i1);
    let nz = normAttr.getZ(i0) + normAttr.getZ(i1);
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len;
    ny /= len;
    nz /= len;
    normAttr.setXYZ(i0, nx, ny, nz);
    normAttr.setXYZ(i1, nx, ny, nz);
  }

  const colors = new Float32Array(totalVerts * 3);
  const tmpColor = new THREE.Color();
  const lichenCol = new THREE.Color();

  for (let i = 0; i < totalVerts; i++) {
    const wx = positions[i * 3];
    const wy = positions[i * 3 + 1];
    const wz = positions[i * 3 + 2];
    const ny = normAttr.getY(i);

    const lowN = fbm3(wx * 0.08, wy * 0.08, wz * 0.08, 3);
    let shade = 1 + 0.12 * lowN;

    if (darkCrevices) {
      shade *= 1 - 0.5 * creviceMeta[i];
      const trough = smoothstep(0.02, -0.2, fluteMeta[i]);
      shade *= 1 - 0.22 * trough;
      const streakN = fbm3(wx * 0.55, wy * 0.02, wz * 0.55, 2);
      const streak = smoothstep(-0.22, -0.62, streakN);
      shade *= 1 - 0.18 * streak;
      const facet = smoothstep(
        0.05,
        0.4,
        fbm3(wx * 0.1 + 50, wy * 0.06, wz * 0.1 - 20, 3)
      );
      shade *= 1 + 0.45 * facet;
    } else {
      shade *= 1 - 0.3 * creviceMeta[i];
    }

    tmpColor.copy(baseColor).multiplyScalar(Math.max(0.45, shade));

    if (hasLichen) {
      let lichenMix = 0;
      if (ny > 0.55 && hMeta[i] > 0.85) {
        const upMix = smoothstep(0.55, 0.85, ny);
        const topMix = smoothstep(0.85, 0.94, hMeta[i]);
        const patch = smoothstep(
          -0.15,
          0.45,
          fbm3(wx * 0.24 + 13.7, wy * 0.24, wz * 0.24 - 7.3, 3)
        );
        lichenMix = Math.max(lichenMix, 0.4 * upMix * topMix * patch);
      }
      if (hMeta[i] > 0.12) {
        const faceHeightMix = smoothstep(0.12, 0.3, hMeta[i]);
        const vertMix = smoothstep(0.75, 0.35, ny);
        const facePatch = smoothstep(
          0.16,
          0.3,
          fbm3(wx * 0.12 + 31.4, wy * 0.12 - 17.2, wz * 0.12 + 9.8, 3)
        );
        lichenMix = Math.max(
          lichenMix,
          0.55 * faceHeightMix * vertMix * facePatch
        );
      }
      if (lichenMix > 0) {
        lichenCol.copy(COLOR_LICHEN).multiplyScalar(1 + 0.1 * lowN);
        tmpColor.lerp(lichenCol, lichenMix);
      }
    }

    if (cleftColIndex >= 0) {
      const occ = cleftOcclusion(wx, wy, wz, cleftColIndex);
      tmpColor.multiplyScalar(1 - 0.7 * occ);
    }

    colors[i * 3] = tmpColor.r;
    colors[i * 3 + 1] = tmpColor.g;
    colors[i * 3 + 2] = tmpColor.b;
  }

  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

  return {
    geometry,
    topCenter: new THREE.Vector3(x + leanX + topOffX, topY, z + leanZ + topOffZ),
    groundY,
    visH,
    creviceYs,
    surfaceAt,
  };
}

function buildBoulderGeometry(opts) {
  const {
    x,
    y,
    z,
    rx,
    ry,
    rz,
    widthSegs,
    heightSegs,
    noiseAmp,
    maxTilt = 0.26,
    baseColor,
    hasLichen,
    lichenStrength = 0.7,
    darkenUnderside,
    cleftColIndex = -1,
    rand,
  } = opts;

  const geom = new THREE.SphereGeometry(1, widthSegs, heightSegs);
  const pos = geom.getAttribute('position');
  const uv = geom.getAttribute('uv');

  const seedX = randRange(rand, -50, 50);
  const seedY = randRange(rand, -50, 50);
  const seedZ = randRange(rand, -50, 50);

  const spinMat = new THREE.Matrix4().makeRotationFromEuler(
    new THREE.Euler(
      rand() * Math.PI * 2,
      rand() * Math.PI * 2,
      rand() * Math.PI * 2
    )
  );
  const tiltMat = new THREE.Matrix4().makeRotationFromEuler(
    new THREE.Euler(
      randRange(rand, -maxTilt, maxTilt),
      rand() * Math.PI * 2,
      randRange(rand, -maxTilt, maxTilt)
    )
  );
  const v = new THREE.Vector3();

  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    const n = fbm3(
      v.x * 1.85 + seedX,
      v.y * 1.85 + seedY,
      v.z * 1.85 + seedZ,
      3
    );
    v.multiplyScalar(1 + noiseAmp * n);
    v.applyMatrix4(spinMat);
    v.set(v.x * rx, v.y * ry, v.z * rz);
    v.applyMatrix4(tiltMat);
    pos.setXYZ(i, v.x + x, v.y + y, v.z + z);
  }

  const uvRep = Math.max(1, Math.round(((rx + rz) * 0.5) * 0.75));
  for (let i = 0; i < uv.count; i++) {
    uv.setXY(i, uv.getX(i) * uvRep, uv.getY(i) * uvRep);
  }

  geom.computeVertexNormals();

  if (baseColor) {
    const norm = geom.getAttribute('normal');
    const colors = new Float32Array(pos.count * 3);
    const tmpColor = new THREE.Color();
    const lichenCol = new THREE.Color();

    for (let i = 0; i < pos.count; i++) {
      const wx = pos.getX(i);
      const wy = pos.getY(i);
      const wz = pos.getZ(i);
      const ny = norm.getY(i);

      const lowN = fbm3(wx * 0.12, wy * 0.12, wz * 0.12, 3);
      let shade = 1 + 0.12 * lowN;
      if (darkenUnderside) {
        shade *= 0.8 + 0.2 * smoothstep(-0.45, 0.35, ny);
      }

      tmpColor.copy(baseColor).multiplyScalar(Math.max(0.45, shade));

      if (hasLichen && ny > 0.55) {
        const upMix = smoothstep(0.55, 0.85, ny);
        const patch = smoothstep(
          -0.15,
          0.45,
          fbm3(wx * 0.28 + 19.1, wy * 0.28, wz * 0.28 - 11.4, 3)
        );
        lichenCol.copy(COLOR_LICHEN).multiplyScalar(1 + 0.1 * lowN);
        tmpColor.lerp(lichenCol, lichenStrength * upMix * patch);
      }

      if (cleftColIndex >= 0) {
        const occ = cleftOcclusion(wx, wy, wz, cleftColIndex);
        tmpColor.multiplyScalar(1 - 0.7 * occ);
      }

      colors[i * 3] = tmpColor.r;
      colors[i * 3 + 1] = tmpColor.g;
      colors[i * 3 + 2] = tmpColor.b;
    }
    geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  }

  return geom;
}

function distToPinnacle(x, z) {
  return Math.hypot(x - PINNACLE.x, z - PINNACLE.z);
}

function isNearFeature(x, z, minDist) {
  for (const h of HOODOOS) {
    if (Math.hypot(x - h.x, z - h.z) < minDist) return true;
  }
  return Math.hypot(x - PINNACLE.x, z - PINNACLE.z) < minDist;
}

function isInsideColumn(x, z) {
  for (const col of TALL_COLUMNS) {
    if (Math.hypot(x - col.x, z - col.z) < col.radius * 1.1) return true;
  }
  return Math.hypot(x - OUTCROP.x, z - OUTCROP.z) < OUTCROP.radius * 1.1;
}

export async function build(ctx) {
  const rand = mulberry32(482917);

  const loader = new THREE.TextureLoader();
  const [diffTex, cliffNorTex, boulderNorTex] = await Promise.all([
    loader.loadAsync('assets/rock_boulder_dry_diff_1k.jpg'),
    loader.loadAsync('assets/cliff_side_nor_1k.jpg'),
    loader.loadAsync('assets/rock_boulder_dry_nor_1k.jpg'),
  ]);

  diffTex.colorSpace = THREE.SRGBColorSpace;
  const maxAniso = ctx.renderer
    ? Math.min(4, ctx.renderer.capabilities.getMaxAnisotropy())
    : 1;
  for (const tex of [diffTex, cliffNorTex, boulderNorTex]) {
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.anisotropy = maxAniso;
  }

  const columnGeoms = [];
  const boulderGeoms = [];
  const hoodooPinGeoms = [];
  const scrubGeoms = [];

  const maxCapTilt = (8 * Math.PI) / 180;

  for (let colIdx = 0; colIdx < TALL_COLUMNS.length; colIdx++) {
    const col = TALL_COLUMNS[colIdx];
    const isMonolith = col.x === -63 && col.z === -58;
    const built = buildColumnGeometry({
      x: col.x,
      z: col.z,
      baseRadius: col.radius,
      topRadius: col.radius,
      topY: col.topY,
      buryDepth: 8,
      radialSegments: isMonolith ? 64 : 48,
      heightRings: 64,
      fluteAmp1: isMonolith ? 0.2 : 0.16,
      fluteAmp2: 0.09,
      noiseAmp: 0.1,
      creviceCount: 6 + Math.floor(rand() * 3),
      crevicePinch: 0.3,
      blockStep: 0.14,
      blockShift: 0.1,
      maxLean: 0.8,
      capPeak: 0.3,
      baseFlare: 1.18,
      baseColor: COLOR_COLUMN,
      hasLichen: true,
      darkCrevices: true,
      cleftColIndex: colIdx,
      rand,
    });
    columnGeoms.push(built.geometry);

    const tc = built.topCenter;
    const capCount = 2 + Math.floor(rand() * 3);
    const capBaseAngle = rand() * Math.PI * 2;
    const capSpots = [];

    for (let i = 0; i < capCount; i++) {
      const widthFrac =
        capCount === 2
          ? randRange(rand, 0.76, 0.9)
          : capCount === 3
            ? randRange(rand, 0.68, 0.88)
            : randRange(rand, 0.6, 0.8);
      const width = col.radius * widthFrac;
      const rx = width * 0.5;
      const rz = rx * randRange(rand, 0.9, 1.12);
      const ry = rx * randRange(rand, 0.7, 0.95);

      const angle =
        capBaseAngle +
        (i / capCount) * Math.PI * 2 +
        randRange(rand, -0.18, 0.18);
      const distMult =
        capCount === 2
          ? randRange(rand, 0.84, 0.96)
          : capCount === 3
            ? randRange(rand, 0.92, 1.06)
            : randRange(rand, 1.1, 1.24);
      const dist = rx * distMult;

      const bx = tc.x + Math.cos(angle) * dist;
      const bz = tc.z + Math.sin(angle) * dist;
      const by = tc.y + ry * 0.4;

      boulderGeoms.push(
        buildBoulderGeometry({
          x: bx,
          y: by,
          z: bz,
          rx,
          ry,
          rz,
          widthSegs: 20,
          heightSegs: 14,
          noiseAmp: 0.22,
          maxTilt: maxCapTilt,
          baseColor: COLOR_COLUMN,
          hasLichen: true,
          lichenStrength: 0.12,
          darkenUnderside: true,
          cleftColIndex: colIdx,
          rand,
        })
      );
      capSpots.push({ x: bx, y: by, z: bz, rx, ry, rz });
    }

    const talusCount = 10 + Math.floor(rand() * 7);
    for (let i = 0; i < talusCount; i++) {
      const a =
        rand() < 0.7 ? randRange(rand, -1.7, 1.7) : rand() * Math.PI * 2;
      const dist = col.radius * randRange(rand, 1.0, 2.6);
      const tx = col.x + Math.cos(a) * dist;
      const tz = col.z + Math.sin(a) * dist;
      if (isNearFeature(tx, tz, 7) || distToPinnacle(tx, tz) < 10) continue;
      const rx = 0.4 + 3.0 * Math.pow(rand(), 2.2);
      const rz = rx * randRange(rand, 0.7, 1.3);
      const ry = rx * randRange(rand, 0.55, 0.9);
      const ty = heightAt(tx, tz) - 0.25 * ry;
      const talusColor =
        rand() < 0.75
          ? COLOR_RUBBLE_GREYS[Math.floor(rand() * COLOR_RUBBLE_GREYS.length)]
          : COLOR_PALE;
      boulderGeoms.push(
        buildBoulderGeometry({
          x: tx,
          y: ty,
          z: tz,
          rx,
          ry,
          rz,
          widthSegs: 14,
          heightSegs: 10,
          noiseAmp: 0.3,
          baseColor: talusColor,
          hasLichen: false,
          darkenUnderside: true,
          rand,
        })
      );
    }

    const scrubCount = 9 + Math.floor(rand() * 6);
    const ledgeScrubCount = Math.round(scrubCount / 3);
    const summitScrubCount = scrubCount - ledgeScrubCount;

    for (let i = 0; i < summitScrubCount; i++) {
      const spot = capSpots[Math.floor(rand() * capSpots.length)];
      const a = rand() * Math.PI * 2;
      const frac = randRange(rand, 0.08, 0.62);
      const dx = Math.cos(a) * spot.rx * frac;
      const dz = Math.sin(a) * spot.rz * frac;
      const sx = spot.x + dx;
      const sz = spot.z + dz;
      const srx = randRange(rand, 0.6, 1.3);
      const srz = srx * randRange(rand, 0.78, 1.15);
      const sry = srx * randRange(rand, 0.7, 1.0);
      const domeY =
        spot.y + spot.ry * Math.sqrt(Math.max(0.15, 1 - frac * frac));
      const sy = domeY + sry * 0.3;
      scrubGeoms.push(
        buildBoulderGeometry({
          x: sx,
          y: sy,
          z: sz,
          rx: srx,
          ry: sry,
          rz: srz,
          widthSegs: 10,
          heightSegs: 7,
          noiseAmp: 0.35,
          baseColor: null,
          hasLichen: false,
          darkenUnderside: false,
          rand,
        })
      );
    }

    for (let i = 0; i < ledgeScrubCount; i++) {
      const theta = randRange(rand, -Math.PI * 0.4, Math.PI * 0.4);
      const useCrevice =
        built.creviceYs.length > 0 && (i % 2 === 1 || rand() < 0.45);
      let ly;
      if (useCrevice) {
        ly = built.creviceYs[Math.floor(rand() * built.creviceYs.length)];
      } else {
        const ledgeH =
          rand() < 0.5
            ? randRange(rand, 0.045, 0.065)
            : randRange(rand, 0.115, 0.14);
        ly = built.groundY + ledgeH * built.visH;
      }
      const surf = built.surfaceAt(theta, ly);
      const srx = randRange(rand, 0.5, 1.3);
      const srz = srx * randRange(rand, 0.78, 1.15);
      const sry = randRange(rand, 0.25, 0.45);
      const sx = surf.x - surf.nx * (srx * 0.25);
      const sz = surf.z - surf.nz * (srx * 0.25);
      const sy = surf.y + sry * 0.35;
      scrubGeoms.push(
        buildBoulderGeometry({
          x: sx,
          y: sy,
          z: sz,
          rx: srx,
          ry: sry,
          rz: srz,
          widthSegs: 10,
          heightSegs: 7,
          noiseAmp: 0.22,
          baseColor: null,
          hasLichen: false,
          darkenUnderside: false,
          rand,
        })
      );
    }
  }

  for (const col of TALL_COLUMNS) {
    const stubCount = 2 + Math.floor(rand() * 2);
    for (let i = 0; i < stubCount; i++) {
      const a = randRange(rand, -1.3, 1.3);
      const d = col.radius * randRange(rand, 0.95, 1.3);
      const sx = col.x + Math.cos(a) * d;
      const sz = col.z + Math.sin(a) * d;
      const sr = randRange(rand, 2.2, 4.0);
      const h = randRange(rand, 5, 20);
      if (isNearFeature(sx, sz, 8) || distToPinnacle(sx, sz) < 12) continue;
      if (sx > -0.754 * Math.abs(sz) - 1.35 * sr - 3) continue;

      const stubBuilt = buildColumnGeometry({
        x: sx,
        z: sz,
        baseRadius: sr,
        topRadius: sr * 0.8,
        topY: heightAt(sx, sz) + h,
        buryDepth: 6,
        radialSegments: 28,
        heightRings: 20,
        fluteAmp1: 0.14,
        fluteAmp2: 0.08,
        noiseAmp: 0.12,
        creviceCount: 3,
        crevicePinch: 0.2,
        blockStep: 0.12,
        blockShift: 0.08,
        maxLean: 0.3,
        capPeak: 0.4,
        baseFlare: 1.3,
        topRoundStart: 0.7,
        baseColor: COLOR_COLUMN,
        hasLichen: true,
        darkCrevices: true,
        cleftColIndex: -1,
        rand,
      });
      columnGeoms.push(stubBuilt.geometry);

      const rx = sr * 0.7;
      const rz = rx * randRange(rand, 0.9, 1.12);
      const ry = rx * 0.8;
      boulderGeoms.push(
        buildBoulderGeometry({
          x: stubBuilt.topCenter.x,
          y: stubBuilt.topCenter.y + ry * 0.3,
          z: stubBuilt.topCenter.z,
          rx,
          ry,
          rz,
          widthSegs: 18,
          heightSegs: 12,
          noiseAmp: 0.22,
          maxTilt: maxCapTilt,
          baseColor: COLOR_COLUMN,
          hasLichen: true,
          lichenStrength: 0.12,
          darkenUnderside: true,
          cleftColIndex: -1,
          rand,
        })
      );
    }
  }

  {
    const gy = heightAt(OUTCROP.x, OUTCROP.z);
    const built = buildColumnGeometry({
      x: OUTCROP.x,
      z: OUTCROP.z,
      baseRadius: OUTCROP.radius,
      topRadius: OUTCROP.radius * 0.85,
      topY: gy + 3.5,
      buryDepth: 4,
      radialSegments: 32,
      heightRings: 16,
      fluteAmp1: 0.09,
      fluteAmp2: 0.05,
      noiseAmp: 0.06,
      creviceCount: 1,
      maxLean: 0.2,
      capPeak: 0.25,
      baseFlare: 1.2,
      topRoundStart: 0.82,
      baseColor: COLOR_PALE,
      hasLichen: false,
      darkCrevices: false,
      cleftColIndex: -1,
      rand,
    });
    boulderGeoms.push(built.geometry);

    const tc = built.topCenter;
    const baseA = rand() * Math.PI * 2;
    for (let i = 0; i < 2; i++) {
      const rx = OUTCROP.radius * randRange(rand, 0.38, 0.46);
      const rz = rx * randRange(rand, 0.9, 1.12);
      const ry = rx * randRange(rand, 0.45, 0.58);
      const a = baseA + i * Math.PI + randRange(rand, -0.2, 0.2);
      const d = rx * randRange(rand, 0.82, 0.96);
      boulderGeoms.push(
        buildBoulderGeometry({
          x: tc.x + Math.cos(a) * d,
          y: tc.y + ry * 0.25,
          z: tc.z + Math.sin(a) * d,
          rx,
          ry,
          rz,
          widthSegs: 18,
          heightSegs: 12,
          noiseAmp: 0.14,
          maxTilt: maxCapTilt,
          baseColor: COLOR_PALE,
          hasLichen: false,
          darkenUnderside: true,
          cleftColIndex: -1,
          rand,
        })
      );
    }
  }

  for (const h of HOODOOS) {
    const gy = heightAt(h.x, h.z);
    const built = buildColumnGeometry({
      x: h.x,
      z: h.z,
      baseRadius: 1.25,
      topRadius: 0.95,
      topY: gy + h.height - 0.5,
      buryDepth: 2,
      radialSegments: 24,
      heightRings: 20,
      fluteAmp1: 0.1,
      fluteAmp2: 0.05,
      noiseAmp: 0.12,
      creviceCount: 2,
      crevicePinch: 0.18,
      blockStep: 0.08,
      maxLean: 0.5,
      capPeak: 0.2,
      baseFlare: 1.15,
      topRoundStart: 0.85,
      baseColor: COLOR_HOODOO,
      hasLichen: false,
      darkCrevices: false,
      rand,
    });
    hoodooPinGeoms.push(built.geometry);

    const rx = 1.1 * randRange(rand, 0.95, 1.05);
    const rz = 1.1 * randRange(rand, 0.95, 1.05);
    const ry = 0.7 * randRange(rand, 0.95, 1.05);
    hoodooPinGeoms.push(
      buildBoulderGeometry({
        x: built.topCenter.x,
        y: built.topCenter.y + ry * 0.1,
        z: built.topCenter.z,
        rx,
        ry,
        rz,
        widthSegs: 18,
        heightSegs: 14,
        noiseAmp: 0.12,
        maxTilt: maxCapTilt,
        baseColor: COLOR_HOODOO,
        hasLichen: false,
        darkenUnderside: true,
        rand,
      })
    );
  }

  {
    const gy = heightAt(PINNACLE.x, PINNACLE.z);
    const built = buildColumnGeometry({
      x: PINNACLE.x,
      z: PINNACLE.z,
      baseRadius: 2.0,
      topRadius: 1.0,
      topY: gy + PINNACLE.height - 0.45,
      buryDepth: 3,
      radialSegments: 24,
      heightRings: 28,
      fluteAmp1: 0.2,
      fluteAmp2: 0.07,
      noiseAmp: 0.3,
      creviceCount: 5,
      crevicePinch: 0.2,
      blockStep: 0.1,
      maxLean: 0.05,
      capPeak: 0.25,
      baseFlare: 1.25,
      topRoundStart: 0.8,
      baseColor: COLOR_PINNACLE,
      hasLichen: false,
      darkCrevices: true,
      rand,
    });
    hoodooPinGeoms.push(built.geometry);

    const rx = 1.1 * randRange(rand, 0.97, 1.03);
    const rz = 1.1 * randRange(rand, 0.97, 1.03);
    const ry = 0.9 * randRange(rand, 0.97, 1.03);
    hoodooPinGeoms.push(
      buildBoulderGeometry({
        x: built.topCenter.x,
        y: built.topCenter.y + ry * 0.2,
        z: built.topCenter.z,
        rx,
        ry,
        rz,
        widthSegs: 16,
        heightSegs: 12,
        noiseAmp: 0.2,
        maxTilt: maxCapTilt,
        baseColor: COLOR_PINNACLE,
        hasLichen: false,
        darkenUnderside: true,
        rand,
      })
    );
  }

  let scattered = 0;
  let attempts = 0;
  while (scattered < 70 && attempts < 2000) {
    attempts++;
    const bx = randRange(rand, -75, 45);
    const bz = randRange(rand, -115, 25);
    const s = -0.51 * (bx - 131) + 0.86 * (bz + 174);
    const a = Math.abs(s) - 5;
    if (a <= 90) continue;
    if (isNearFeature(bx, bz, 7) || distToPinnacle(bx, bz) < 8) continue;
    if (isInsideColumn(bx, bz)) continue;

    const rx = randRange(rand, 0.25, 1.25);
    const rz = rx * randRange(rand, 0.78, 1.2);
    const ry = rx * randRange(rand, 0.7, 0.95);
    const by = heightAt(bx, bz) - 0.3 * (2 * ry);

    boulderGeoms.push(
      buildBoulderGeometry({
        x: bx,
        y: by,
        z: bz,
        rx,
        ry,
        rz,
        widthSegs: 14,
        heightSegs: 10,
        noiseAmp: 0.18,
        baseColor: COLOR_PALE,
        hasLichen: false,
        darkenUnderside: true,
        rand,
      })
    );
    scattered++;
  }

  const columnMat = new THREE.MeshStandardMaterial({
    map: diffTex,
    normalMap: cliffNorTex,
    normalScale: new THREE.Vector2(1.1, 1.1),
    vertexColors: true,
    roughness: 1,
    metalness: 0,
  });

  columnMat.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <map_fragment>',
      `#include <map_fragment>
  float gLum = dot(diffuseColor.rgb, vec3(0.3, 0.59, 0.11));
  diffuseColor.rgb = vec3(gLum) * vec3(1.05, 1.0, 0.93);`
    );
  };

  const boulderMat = new THREE.MeshStandardMaterial({
    map: diffTex,
    normalMap: boulderNorTex,
    normalScale: new THREE.Vector2(1.2, 1.2),
    vertexColors: true,
    roughness: 1,
    metalness: 0,
  });

  boulderMat.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <map_fragment>',
      `#include <map_fragment>
  float bLum = dot(diffuseColor.rgb, vec3(0.3, 0.59, 0.11));
  diffuseColor.rgb = mix(diffuseColor.rgb, vec3(bLum), 0.75);`
    );
  };

  const scrubMat = new THREE.MeshLambertMaterial({
    color: 0x41463a,
  });

  const columnsMesh = new THREE.Mesh(
    mergeGeometries(columnGeoms, false),
    columnMat
  );
  columnsMesh.name = 'rock-columns';

  const bouldersMesh = new THREE.Mesh(
    mergeGeometries(boulderGeoms, false),
    boulderMat
  );
  bouldersMesh.name = 'rock-boulders';

  const hoodoosPinMesh = new THREE.Mesh(
    mergeGeometries(hoodooPinGeoms, false),
    boulderMat
  );
  hoodoosPinMesh.name = 'hoodoos-pinnacle';

  const scrubMesh = new THREE.Mesh(
    mergeGeometries(scrubGeoms, false),
    scrubMat
  );
  scrubMesh.name = 'column-scrub';

  for (const g of columnGeoms) g.dispose();
  for (const g of boulderGeoms) g.dispose();
  for (const g of hoodooPinGeoms) g.dispose();
  for (const g of scrubGeoms) g.dispose();

  const group = new THREE.Group();
  group.name = 'rocks';
  for (const mesh of [columnsMesh, bouldersMesh, hoodoosPinMesh, scrubMesh]) {
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    group.add(mesh);
  }

  ctx.scene.add(group);
  return group;
}
