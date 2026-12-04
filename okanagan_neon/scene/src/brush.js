import * as THREE from 'three';
import { heightAt, mixAt, LANDMARKS } from './terrain.js';

const DEG2RAD = THREE.MathUtils.DEG2RAD;
const clamp = THREE.MathUtils.clamp;

const BUSH_COLORS = ['#4c4446', '#5e5558', '#70676a', '#7c7376', '#5c524c'];
const BUSH_TIP_COLOR = '#93888c';
const GRASS_COLORS = ['#69774a', '#7b8652', '#57663c', '#627041'];
const GRASS_STRAW = '#9c9268';
const TWIG_COLORS = ['#a39d93', '#8a847b', '#b8b2a7'];
const TWIG_DARK = '#4a4340';

const BUSH_TINTS = [
  [1.0, 0.98, 0.98],
  [1.05, 0.98, 0.92],
  [0.97, 0.99, 1.0],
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

function buildAtlas(rand) {
  const CELL = 256;
  const canvas = document.createElement('canvas');
  canvas.width = 1024;
  canvas.height = 512;
  const ctx2d = canvas.getContext('2d');
  ctx2d.clearRect(0, 0, canvas.width, canvas.height);
  ctx2d.lineCap = 'round';
  ctx2d.lineJoin = 'round';

  const randRange = (min, max) => min + (max - min) * rand();
  const randInt = (min, max) => min + Math.floor(rand() * (max - min + 1));
  const pick = (arr) => arr[Math.floor(rand() * arr.length)];

  // Cells 0-3 (top row): four leafless scrub bushes
  for (let col = 0; col < 4; col++) {
    const ox = col * CELL;
    const oy = 0;

    const twig = (x, y, angle, length, width, depth) => {
      let nx = x + Math.cos(angle) * length;
      let ny = y + Math.sin(angle) * length;
      const pad = 14 + width * 0.5;
      const minB = pad;
      const maxB = CELL - pad;

      let clipped = false;
      if (nx < minB || nx > maxB || ny < minB || ny > maxB) {
        let scale = 1;
        const dx = nx - x;
        const dy = ny - y;
        if (nx < minB && dx < 0) scale = Math.min(scale, (minB - x) / dx);
        if (nx > maxB && dx > 0) scale = Math.min(scale, (maxB - x) / dx);
        if (ny < minB && dy < 0) scale = Math.min(scale, (minB - y) / dy);
        if (ny > maxB && dy > 0) scale = Math.min(scale, (maxB - y) / dy);
        scale = clamp(scale, 0, 1) * randRange(0.45, 0.85);
        if (scale < 0.15) return;
        nx = x + dx * scale;
        ny = y + dy * scale;
        clipped = true;
      }

      const ex = (nx - 128) / 110;
      const ey = (ny - 134) / 114;
      if (ey < 0 && ex * ex + ey * ey > 1.04) {
        const shrink = randRange(0.35, 0.72);
        nx = x + (nx - x) * shrink;
        ny = y + (ny - y) * shrink;
        clipped = true;
      }

      ctx2d.strokeStyle =
        depth >= 3 && rand() < 0.28 ? BUSH_TIP_COLOR : pick(BUSH_COLORS);
      ctx2d.lineWidth = width;
      ctx2d.beginPath();
      ctx2d.moveTo(ox + x, oy + y);
      ctx2d.lineTo(ox + nx, oy + ny);
      ctx2d.stroke();

      if (depth >= 3 || clipped) return;

      const nextW = Math.max(1.2, width * 0.62);
      const endCount = rand() < 0.55 ? 2 : 3;
      for (let i = 0; i < endCount; i++) {
        const sign = i === 0 ? -1 : i === 1 ? 1 : rand() < 0.5 ? -1 : 1;
        let childAngle = angle + sign * randRange(0.25, 0.6);
        childAngle += (-Math.PI * 0.5 - childAngle) * 0.15;
        twig(nx, ny, childAngle, length * randRange(0.6, 0.75), nextW, depth + 1);
      }

      const midT = randRange(0.4, 0.6);
      const mx = x + (nx - x) * midT;
      const my = y + (ny - y) * midT;
      const midSign = rand() < 0.5 ? -1 : 1;
      let midAngle = angle + midSign * randRange(0.25, 0.6);
      midAngle += (-Math.PI * 0.5 - midAngle) * 0.15;
      twig(mx, my, midAngle, length * randRange(0.6, 0.75), nextW, depth + 1);
    };

    const stems = randInt(12, 16);
    for (let i = 0; i < stems; i++) {
      const t = stems > 1 ? i / (stems - 1) : 0.5;
      const deg = -80 + 160 * t + randRange(-6, 6);
      const angle = -Math.PI * 0.5 + deg * DEG2RAD;
      const domeScale = 0.58 + 0.42 * Math.cos(deg * DEG2RAD);
      const len = randRange(70, 105) * domeScale;
      const rx = 128 + randRange(-10, 10);
      const ry = 240 - randRange(0, 4);
      twig(rx, ry, angle, len, 3, 0);
    }
  }

  // Cells 4-5 (bottom row, left): two grass tufts
  for (let col = 0; col < 2; col++) {
    const ox = col * CELL;
    const oy = CELL;
    for (let i = 0; i < 80; i++) {
      const bx = 128 + randRange(-100, 100);
      const by = 242 - randRange(0, 5);
      const edgeFrac = Math.abs(bx - 128) / 100;
      const maxH = 200 - 70 * edgeFrac * edgeFrac;
      const h = randRange(70, Math.max(85, maxH));
      const outward = ((bx - 128) / 100) * randRange(12, 42);
      const bend = clamp(outward + randRange(-26, 26), -60, 60);
      const tx = clamp(bx + bend, 16, 240);
      const ty = clamp(by - h, 16, 236);
      const cpx = clamp(bx + bend * 0.35, 16, 240);
      const cpy = by - h * randRange(0.45, 0.7);

      ctx2d.strokeStyle = i % 6 === 0 ? GRASS_STRAW : pick(GRASS_COLORS);
      ctx2d.lineWidth = randRange(3, 4);
      ctx2d.beginPath();
      ctx2d.moveTo(ox + bx, oy + by);
      ctx2d.quadraticCurveTo(ox + cpx, oy + cpy, ox + tx, oy + ty);
      ctx2d.stroke();
    }
  }

  // Cells 6-7 (bottom row, right): two dead twig piles
  for (let col = 2; col < 4; col++) {
    const ox = col * CELL;
    const oy = CELL;
    for (let i = 0; i < 30; i++) {
      const cx = randRange(54, 202);
      const cy = randRange(154, 234);
      const steep = rand() < 0.2;
      const deg = steep
        ? (rand() < 0.5 ? -1 : 1) * randRange(35, 68)
        : randRange(-35, 35);
      const ang = deg * DEG2RAD;
      const halfLen = randRange(80, 220) * 0.5;
      const dx = Math.cos(ang) * halfLen;
      const dy = Math.sin(ang) * halfLen;

      const x0 = clamp(cx - dx, 15, 241);
      const y0 = clamp(cy - dy, 138, 241);
      const x1 = clamp(cx + dx, 15, 241);
      const y1 = clamp(cy + dy, 138, 241);
      const mx = (x0 + x1) * 0.5 + randRange(-4, 4);
      const my = (y0 + y1) * 0.5 + randRange(-4, 4);

      ctx2d.strokeStyle = rand() < 0.16 ? TWIG_DARK : pick(TWIG_COLORS);
      ctx2d.lineWidth = randRange(2, 4);
      ctx2d.beginPath();
      ctx2d.moveTo(ox + x0, oy + y0);
      ctx2d.quadraticCurveTo(ox + mx, oy + my, ox + x1, oy + y1);
      ctx2d.stroke();
    }
  }

  const atlas = new THREE.CanvasTexture(canvas);
  atlas.colorSpace = THREE.SRGBColorSpace;
  atlas.generateMipmaps = true;
  atlas.minFilter = THREE.LinearMipmapLinearFilter;
  atlas.magFilter = THREE.LinearFilter;
  atlas.anisotropy = 4;
  atlas.needsUpdate = true;
  return atlas;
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

  const atlas = buildAtlas(rand);

  const MAX_CARDS = (560 + 900 + 150 + 200 + 420) * 3 + 4500 * 2 + 700 * 2 + 140 * 2;
  const positions = new Float32Array(MAX_CARDS * 4 * 3);
  const normals = new Float32Array(MAX_CARDS * 4 * 3);
  const uvs = new Float32Array(MAX_CARDS * 4 * 2);
  const colors = new Float32Array(MAX_CARDS * 4 * 3);
  const indices = new Uint32Array(MAX_CARDS * 6);

  let cardCount = 0;

  function addCard(cx, cz, angle, width, height, tilt, cell, flipU, colBottom, colTop) {
    if (cardCount >= MAX_CARDS) return;
    const ca = Math.cos(angle);
    const sa = Math.sin(angle);
    const hw = width * 0.5;

    const x0 = cx - ca * hw;
    const z0 = cz - sa * hw;
    const y0 = heightAt(x0, z0) - 0.12;

    const x1 = cx + ca * hw;
    const z1 = cz + sa * hw;
    const y1 = heightAt(x1, z1) - 0.12;

    const lean = height * Math.tan(tilt);
    const lx = -sa * lean;
    const lz = ca * lean;

    const x2 = x0 + lx;
    const y2 = y0 + height;
    const z2 = z0 + lz;

    const x3 = x1 + lx;
    const y3 = y1 + height;
    const z3 = z1 + lz;

    const vBase = cardCount * 4;
    let p = vBase * 3;
    positions[p] = x0; positions[p + 1] = y0; positions[p + 2] = z0;
    positions[p + 3] = x1; positions[p + 4] = y1; positions[p + 5] = z1;
    positions[p + 6] = x2; positions[p + 7] = y2; positions[p + 8] = z2;
    positions[p + 9] = x3; positions[p + 10] = y3; positions[p + 11] = z3;

    normals[p] = 0; normals[p + 1] = 1; normals[p + 2] = 0;
    normals[p + 3] = 0; normals[p + 4] = 1; normals[p + 5] = 0;
    normals[p + 6] = 0; normals[p + 7] = 1; normals[p + 8] = 0;
    normals[p + 9] = 0; normals[p + 10] = 1; normals[p + 11] = 0;

    colors[p] = colBottom[0]; colors[p + 1] = colBottom[1]; colors[p + 2] = colBottom[2];
    colors[p + 3] = colBottom[0]; colors[p + 4] = colBottom[1]; colors[p + 5] = colBottom[2];
    colors[p + 6] = colTop[0]; colors[p + 7] = colTop[1]; colors[p + 8] = colTop[2];
    colors[p + 9] = colTop[0]; colors[p + 10] = colTop[1]; colors[p + 11] = colTop[2];

    const col = cell & 3;
    const row = cell >> 2;
    const u0 = col * 0.25;
    const u1 = u0 + 0.25;
    const uL = flipU ? u1 : u0;
    const uR = flipU ? u0 : u1;
    const vBot = row === 0 ? 0.5 : 0.0;
    const vTop = row === 0 ? 1.0 : 0.5;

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

  // A) Scrub bushes
  const bushRegions = [
    { xMin: -35, xMax: 55, zMin: -16, zMax: 22, count: 560, hMin: 0.6, hMax: 1.4, rockFace: false, bright: 1.0 },
    { xMin: -95, xMax: -10, zMin: -72, zMax: 10, count: 900, hMin: 0.8, hMax: 1.9, rockFace: false, bright: 1.25, cards: 2 },
    { xMin: -15, xMax: 75, zMin: -62, zMax: -14, count: 150, hMin: 0.5, hMax: 1.1, rockFace: true, bright: 1.0 },
    { xMin: -70, xMax: 60, zMin: -100, zMax: -62, count: 200, hMin: 0.8, hMax: 1.6, rockFace: false, bright: 1.1, cards: 2 },
    { xMin: 4, xMax: 60, zMin: -14, zMax: 13, count: 420, hMin: 0.8, hMax: 1.7, rockFace: false, bright: 0.85, rockMax: 0.75, dense: true },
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
      if (nearLandmark(x, z) || laneDistance(x, z) < 2.3) continue;

      const m = mixAt(x, z);
      if (reg.rockFace) {
        if (m.rock >= 0.5 && rand() >= 0.05) continue;
      } else {
        if (m.rock > rockMax) continue;
        const prob = dense
          ? clamp(0.3 + 1.1 * clump(x, z), 0, 1) * (1 - 0.4 * m.grass)
          : clamp(-0.1 + 1.5 * clump(x, z), 0, 1) * (1 - 0.7 * m.grass);
        if (rand() > prob) continue;
      }

      const h = randRange(reg.hMin, reg.hMax);
      const a0 = randRange(0, Math.PI);
      const b = randRange(0.7, 1.05) * (reg.rockFace ? 0.7 : 1.0) * reg.bright * 0.78;
      const tint = pick(BUSH_TINTS);
      const colTop = [tint[0] * b, tint[1] * b, tint[2] * b];
      const colBottom = [colTop[0] * 0.4, colTop[1] * 0.4, colTop[2] * 0.4];

      const angles = [
        a0 + randRange(-12, 12) * DEG2RAD,
        a0 + (60 + randRange(-12, 12)) * DEG2RAD,
        a0 + (120 + randRange(-12, 12)) * DEG2RAD,
      ];
      const tilts = [
        randRange(10, 25) * DEG2RAD,
        -randRange(10, 25) * DEG2RAD,
        randRange(5, 15) * DEG2RAD,
      ];

      for (let c = 0; c < 3; c++) {
        const w = h * randRange(1.2, 1.5);
        const cell = Math.floor(rand() * 4);
        const flip = rand() < 0.5;
        if (c < (reg.cards || 3)) addCard(x, z, angles[c], w, h, tilts[c], cell, flip, colBottom, colTop);
      }
      placed++;
    }
  }

  // B) Grass tufts
  {
    const target = 4500;
    const maxAttempts = target * 30;
    let placed = 0;

    for (let attempt = 0; attempt < maxAttempts && placed < target; attempt++) {
      const x = randRange(-70, 55);
      const z = randRange(-60, 24);
      const m = mixAt(x, z);
      if (m.grass <= 0.35 || m.rock >= 0.3) continue;
      if (clump(x, z) > 0.6 && rand() < 0.6) continue;

      const h = randRange(0.4, 0.8);
      const w = randRange(1.0, 1.7);
      const a0 = randRange(0, Math.PI);
      const b = randRange(0.6, 0.82);
      const shift = randRange(-0.08, 0.08);
      const shad = inTrunkShadow(x, z) ? 0.3 : 1.0;
      const colTop = [
        b * (1 + shift) * shad,
        b * (1 + Math.abs(shift) * 0.25) * shad,
        b * (1 - Math.max(0, shift) * 0.6) * shad,
      ];
      const colBottom = [colTop[0] * 0.7, colTop[1] * 0.7, colTop[2] * 0.7];

      addCard(x, z, a0, w, h, 8 * DEG2RAD, rand() < 0.5 ? 4 : 5, rand() < 0.5, colBottom, colTop);
      addCard(x, z, a0 + Math.PI * 0.5, w, h, -8 * DEG2RAD, rand() < 0.5 ? 4 : 5, rand() < 0.5, colBottom, colTop);
      placed++;
    }
  }

  // B2) Short lane grass
  {
    const target = 700;
    const maxAttempts = target * 30;
    let placed = 0;

    for (let attempt = 0; attempt < maxAttempts && placed < target; attempt++) {
      const L = pick(SHADOW_LANES);
      const t = randRange(-1.0, L.len + 1.0);
      const s = randRange(-2.4, 2.4);
      const x = L.x + 0.6 * t - 0.8 * s;
      const z = L.z + 0.8 * t + 0.6 * s;
      if (mixAt(x, z).rock >= 0.3 || nearLandmark(x, z)) continue;

      const h = randRange(0.22, 0.38);
      const w = randRange(0.6, 1.0);
      const a0 = randRange(0, Math.PI);
      const b = randRange(0.85, 1.02);
      const shift = randRange(-0.08, 0.08);
      const shad = inTrunkShadow(x, z) ? 0.3 : 1.0;
      const colTop = [
        b * (1 + shift) * shad,
        b * (1 + Math.abs(shift) * 0.25) * shad,
        b * (1 - Math.max(0, shift) * 0.6) * shad,
      ];
      const colBottom = [colTop[0] * 0.8, colTop[1] * 0.8, colTop[2] * 0.8];

      addCard(x, z, a0, w, h, 8 * DEG2RAD, rand() < 0.5 ? 4 : 5, rand() < 0.5, colBottom, colTop);
      addCard(x, z, a0 + Math.PI * 0.5, w, h, -8 * DEG2RAD, rand() < 0.5 ? 4 : 5, rand() < 0.5, colBottom, colTop);
      placed++;
    }
  }

  // C) Dead twig piles
  {
    const target = 140;
    const maxAttempts = target * 30;
    let placed = 0;

    for (let attempt = 0; attempt < maxAttempts && placed < target; attempt++) {
      const x = randRange(-32, 40);
      const z = randRange(-14, 20);
      if (laneDistance(x, z) < 2.3) continue;
      const m = mixAt(x, z);
      if (m.rock >= 0.6) continue;

      const h = randRange(0.5, 0.9);
      const w = randRange(1.8, 3.2);
      const a0 = randRange(0, Math.PI);
      const g = randRange(0.7, 0.9);
      const colTop = [g, g, g];
      const colBottom = [g * 0.85, g * 0.85, g * 0.85];

      addCard(x, z, a0, w, h, 20 * DEG2RAD, rand() < 0.5 ? 6 : 7, rand() < 0.5, colBottom, colTop);
      addCard(x, z, a0 + Math.PI * 0.5, w, h, -20 * DEG2RAD, rand() < 0.5 ? 6 : 7, rand() < 0.5, colBottom, colTop);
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

  const material = new THREE.MeshLambertMaterial({
    map: atlas,
    vertexColors: true,
    alphaTest: 0.22,
    alphaToCoverage: true,
    side: THREE.DoubleSide,
  });
  material.customProgramCacheKey = () => 'brush-upnormal';
  material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <normal_fragment_maps>',
      'normal = normalize((viewMatrix * vec4(0.0, 1.0, 0.0, 0.0)).xyz);'
    );
  };

  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'brush';
  mesh.castShadow = true;
  mesh.receiveShadow = false;
  mesh.frustumCulled = false;
  mesh.customDepthMaterial = new THREE.MeshDepthMaterial({
    depthPacking: THREE.RGBADepthPacking,
    map: atlas,
    alphaTest: 0.22,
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

  const shadowCanvas = document.createElement('canvas');
  shadowCanvas.width = 64;
  shadowCanvas.height = 4;
  const sCtx = shadowCanvas.getContext('2d');
  const grad = sCtx.createLinearGradient(0, 0, 64, 0);
  grad.addColorStop(0, 'rgba(15,18,12,0)');
  grad.addColorStop(0.36, 'rgba(15,18,12,1)');
  grad.addColorStop(0.64, 'rgba(15,18,12,1)');
  grad.addColorStop(1, 'rgba(15,18,12,0)');
  sCtx.fillStyle = grad;
  sCtx.fillRect(0, 0, 64, 4);

  const shadowTex = new THREE.CanvasTexture(shadowCanvas);
  shadowTex.colorSpace = THREE.SRGBColorSpace;
  shadowTex.wrapS = THREE.ClampToEdgeWrapping;
  shadowTex.wrapT = THREE.ClampToEdgeWrapping;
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
