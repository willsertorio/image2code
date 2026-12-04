import * as THREE from 'three';
import { heightAt } from './terrain.js';

const RIDGE_X_MIN = -220;
const RIDGE_X_MAX = 1500;
const RIDGE_STEP = 3;
const RIDGE_SLOPE = 0.17308;
const RIDGE_ALONG_SCALE = Math.hypot(1, RIDGE_SLOPE);
const RIDGE_NX = -0.1705;
const RIDGE_NZ = 0.9853;

const TALUS_DS = [
  300, 285, 270, 255, 240, 225, 210, 195, 180, 165, 150, 135, 120, 105, 90, 75, 60, 45, 30,
];
const CLIFF_FACE_ROWS = [
  [30, 0],
  [27, 0.12],
  [24, 0.3],
  [21, 0.5],
  [18, 0.7],
  [15, 0.88],
  [12, 1.0],
];

const SKY_STOPS = [
  { deg: 0, color: new THREE.Color(0xb9cbdd) },
  { deg: 4, color: new THREE.Color(0xa9c1da) },
  { deg: 10, color: new THREE.Color(0x88abd0) },
  { deg: 20, color: new THREE.Color(0x6492c6) },
  { deg: 45, color: new THREE.Color(0x4676b4) },
];

let skyDome = null;

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function createRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash1(i) {
  let h = Math.imul(i | 0, 374761393) + 668265263;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function noise1(x) {
  const i = Math.floor(x);
  const f = x - i;
  const u = f * f * (3 - 2 * f);
  const a = hash1(i);
  const b = hash1(i + 1);
  return (a + (b - a) * u) * 2 - 1;
}

function hash2(ix, iz) {
  let h = Math.imul(ix | 0, 374761393) + Math.imul(iz | 0, 668265263) + 0x27d4eb2d;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function noise2(x, z) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const n00 = hash2(ix, iz);
  const n10 = hash2(ix + 1, iz);
  const n01 = hash2(ix, iz + 1);
  const n11 = hash2(ix + 1, iz + 1);
  const nx0 = n00 + (n10 - n00) * ux;
  const nx1 = n01 + (n11 - n01) * ux;
  return (nx0 + (nx1 - nx0) * uz) * 2 - 1;
}

function crestHeight(x) {
  let base;
  if (x <= -140) {
    base = 40;
  } else if (x <= 0) {
    base = 55 + 91 * Math.sqrt((x + 140) / 140);
  } else if (x <= 290) {
    base = 146 + (6 * x) / 290;
  } else if (x <= 300) {
    base = 152 + 14 * smoothstep(290, 300, x);
  } else if (x <= 390) {
    base = 166;
  } else if (x <= 400) {
    base = 166 - 17 * smoothstep(390, 400, x);
  } else if (x <= 430) {
    base = 149;
  } else if (x <= 445) {
    base = 149 + 9 * smoothstep(430, 445, x);
  } else {
    base = 158;
  }
  const towers =
    10 * smoothstep(-0.1, 0.1, noise1(x / 46 + 3.7)) +
    6 * smoothstep(0.0, 0.12, noise1(x / 19 + 11.2)) -
    12 * smoothstep(0.45, 0.6, noise1(x / 83 + 29.5));
  const relief = (towers + 3 * noise1(x / 38) + 2 * noise1(x / 13)) * smoothstep(-140, -60, x);
  return base + relief;
}

function createTalusTexture(maxAniso) {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const c = canvas.getContext('2d');
  const rng = createRng(133742);

  c.fillStyle = '#e6e4dc';
  c.fillRect(0, 0, size, size);

  const wrapOffsets = (coord, r) => {
    const out = [0];
    if (coord - r < 0) out.push(size);
    if (coord + r > size) out.push(-size);
    return out;
  };

  for (let i = 0; i < 60; i++) {
    const cx = rng() * size;
    const cy = rng() * size;
    const r = 14 + rng() * 22;
    const alpha = 0.22 + rng() * 0.25;
    const oxs = wrapOffsets(cx, r);
    const oys = wrapOffsets(cy, r);
    for (const ox of oxs) {
      for (const oy of oys) {
        const g = c.createRadialGradient(cx + ox, cy + oy, 0, cx + ox, cy + oy, r);
        g.addColorStop(0, `rgba(255, 254, 248, ${alpha.toFixed(3)})`);
        g.addColorStop(1, 'rgba(255, 254, 248, 0)');
        c.fillStyle = g;
        c.beginPath();
        c.arc(cx + ox, cy + oy, r, 0, Math.PI * 2);
        c.fill();
      }
    }
  }

  for (let i = 0; i < 2600; i++) {
    const cx = rng() * size;
    const cy = rng() * size;
    const r = 1.5 + rng() * 3;
    const shade = (rng() - 0.5) * 28;
    const red = clamp(Math.round(118 + shade), 0, 255);
    const grn = clamp(Math.round(120 + shade), 0, 255);
    const blu = clamp(Math.round(98 + shade), 0, 255);
    const alpha = 0.5 + rng() * 0.4;
    c.fillStyle = `rgba(${red}, ${grn}, ${blu}, ${alpha.toFixed(3)})`;
    const oxs = wrapOffsets(cx, r);
    const oys = wrapOffsets(cy, r);
    for (const ox of oxs) {
      for (const oy of oys) {
        c.beginPath();
        c.arc(cx + ox, cy + oy, r, 0, Math.PI * 2);
        c.fill();
      }
    }
  }

  for (let i = 0; i < 160; i++) {
    const cx = rng() * size;
    const cy = rng() * size;
    const r = 10 + rng() * 16;
    const oxs = wrapOffsets(cx, r);
    const oys = wrapOffsets(cy, r);
    for (const ox of oxs) {
      for (const oy of oys) {
        const g = c.createRadialGradient(cx + ox, cy + oy, 0, cx + ox, cy + oy, r);
        g.addColorStop(0, 'rgba(96, 98, 78, 0.35)');
        g.addColorStop(1, 'rgba(96, 98, 78, 0)');
        c.fillStyle = g;
        c.beginPath();
        c.arc(cx + ox, cy + oy, r, 0, Math.PI * 2);
        c.fill();
      }
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.anisotropy = maxAniso;
  tex.needsUpdate = true;
  return tex;
}

function createCliffTexture(maxAniso) {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const c = canvas.getContext('2d');
  const rng = createRng(987654);

  c.fillStyle = '#e4e0d8';
  c.fillRect(0, 0, size, size);

  for (let i = 0; i < 40; i++) {
    const x = rng() * size;
    const w = 5 + rng() * 18;
    const alpha = 0.04 + rng() * 0.07;
    c.fillStyle = `rgba(60, 54, 48, ${alpha.toFixed(3)})`;
    c.fillRect(x, 0, w, size);
    if (x + w > size) {
      c.fillRect(x - size, 0, w, size);
    }
  }

  for (let i = 0; i < 70; i++) {
    const cx = rng() * size;
    const cy = rng() * size;
    const r = 14 + rng() * 34;
    const a = 0.1 + rng() * 0.14;
    const oxs = [0];
    if (cx - r < 0) oxs.push(size);
    if (cx + r > size) oxs.push(-size);
    for (const ox of oxs) {
      const g = c.createRadialGradient(cx + ox, cy, 0, cx + ox, cy, r);
      g.addColorStop(0, `rgba(48, 43, 38, ${a.toFixed(3)})`);
      g.addColorStop(1, 'rgba(48, 43, 38, 0)');
      c.fillStyle = g;
      c.beginPath();
      c.arc(cx + ox, cy, r, 0, Math.PI * 2);
      c.fill();
    }
  }

  for (let i = 0; i < 45; i++) {
    const cx = rng() * size;
    const cy = rng() * size;
    const r = 10 + rng() * 26;
    const a = 0.14 + rng() * 0.16;
    const oxs = [0];
    if (cx - r < 0) oxs.push(size);
    if (cx + r > size) oxs.push(-size);
    for (const ox of oxs) {
      const g = c.createRadialGradient(cx + ox, cy, 0, cx + ox, cy, r);
      g.addColorStop(0, `rgba(255, 250, 240, ${a.toFixed(3)})`);
      g.addColorStop(1, 'rgba(255, 250, 240, 0)');
      c.fillStyle = g;
      c.beginPath();
      c.arc(cx + ox, cy, r, 0, Math.PI * 2);
      c.fill();
    }
  }

  for (let i = 0; i < 70; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const w = 14 + rng() * 50;
    const h = 1 + rng() * 2;
    const alpha = 0.16 + rng() * 0.18;
    c.fillStyle = `rgba(34, 31, 28, ${alpha.toFixed(3)})`;
    c.fillRect(x, y, w, h);
    if (x + w > size) {
      c.fillRect(x - size, y, w, h);
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.anisotropy = maxAniso;
  tex.needsUpdate = true;
  return tex;
}

function buildGridIndices(rows, cols) {
  const indices = new Uint32Array((rows - 1) * (cols - 1) * 6);
  let ptr = 0;
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols - 1; c++) {
      const v00 = r * cols + c;
      const v01 = v00 + 1;
      const v10 = v00 + cols;
      const v11 = v10 + 1;
      indices[ptr++] = v00;
      indices[ptr++] = v01;
      indices[ptr++] = v10;
      indices[ptr++] = v01;
      indices[ptr++] = v11;
      indices[ptr++] = v10;
    }
  }
  return indices;
}

function buildRidgeMeshes(maxAniso) {
  const cols = Math.round((RIDGE_X_MAX - RIDGE_X_MIN) / RIDGE_STEP) + 1;
  const xs = new Float32Array(cols);
  const pzs = new Float32Array(cols);
  const alongs = new Float32Array(cols);
  const crestTs = new Float32Array(cols);
  const cliffHs = new Float32Array(cols);
  const footYs = new Float32Array(cols);
  const extras = new Float32Array(cols);
  const talusSeamYs = new Float32Array(cols);

  for (let c = 0; c < cols; c++) {
    const x = RIDGE_X_MIN + c * RIDGE_STEP;
    const pz = -690 + (x + 140) * RIDGE_SLOPE;
    const T = crestHeight(x);
    const ch = Math.max(0, 0.68 * (T - 40));
    const fy = T - ch;
    const fx = x + RIDGE_NX * 30;
    const fz = pz + RIDGE_NZ * 30;
    xs[c] = x;
    pzs[c] = pz;
    alongs[c] = (x - RIDGE_X_MIN) * RIDGE_ALONG_SCALE;
    crestTs[c] = T;
    cliffHs[c] = ch;
    footYs[c] = fy;
    extras[c] = Math.max(0, fy - heightAt(fx, fz));
  }

  const hazeColor = new THREE.Color(0xa9bbcf);
  const tmpColor = new THREE.Color();

  // 1. ridge-talus
  const talusRows = TALUS_DS.length;
  const talusCount = talusRows * cols;
  const talusPos = new Float32Array(talusCount * 3);
  const talusCol = new Float32Array(talusCount * 4);
  const talusUv = new Float32Array(talusCount * 2);

  const talusBottom = new THREE.Color(0xbdb393);
  const talusMid = new THREE.Color(0x8f8a6c);
  const talusTop = new THREE.Color(0x666349);
  const rowBaseColor = new THREE.Color();

  for (let r = 0; r < talusRows; r++) {
    const d = TALUS_DS[r];
    const uFrac = (300 - d) / 270;
    const w = Math.pow(uFrac, 1.5);
    const alpha = smoothstep(0.08, 0.45, uFrac);
    if (uFrac <= 0.5) {
      rowBaseColor.copy(talusBottom).lerp(talusMid, uFrac * 2);
    } else {
      rowBaseColor.copy(talusMid).lerp(talusTop, (uFrac - 0.5) * 2);
    }
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      const vx = xs[c] + RIDGE_NX * d;
      const vz = pzs[c] + RIDGE_NZ * d;
      const extra = extras[c];
      const vy = heightAt(vx, vz) + extra * w + 0.6 - (extra < 1 ? 5 : 0);
      if (r === talusRows - 1) talusSeamYs[c] = vy;

      talusPos[idx * 3] = vx;
      talusPos[idx * 3 + 1] = vy;
      talusPos[idx * 3 + 2] = vz;

      const vary = 1 + 0.22 * noise2(vx / 60, vz / 60) + 0.12 * noise2(vx / 17, vz / 17);
      tmpColor.copy(rowBaseColor).multiplyScalar(vary).lerp(hazeColor, 0.1);
      talusCol[idx * 4] = tmpColor.r;
      talusCol[idx * 4 + 1] = tmpColor.g;
      talusCol[idx * 4 + 2] = tmpColor.b;
      talusCol[idx * 4 + 3] = alpha;

      talusUv[idx * 2] = alongs[c] / 140;
      talusUv[idx * 2 + 1] = d / 140;
    }
  }

  const talusGeo = new THREE.BufferGeometry();
  talusGeo.setAttribute('position', new THREE.BufferAttribute(talusPos, 3));
  talusGeo.setAttribute('color', new THREE.BufferAttribute(talusCol, 4));
  talusGeo.setAttribute('uv', new THREE.BufferAttribute(talusUv, 2));
  talusGeo.setIndex(new THREE.BufferAttribute(buildGridIndices(talusRows, cols), 1));
  talusGeo.computeVertexNormals();

  const talusMesh = new THREE.Mesh(
    talusGeo,
    new THREE.MeshBasicMaterial({
      map: createTalusTexture(maxAniso),
      vertexColors: true,
      transparent: true,
      toneMapped: false,
      fog: false,
    })
  );
  talusMesh.name = 'ridge-talus';
  talusMesh.renderOrder = -1;
  talusMesh.castShadow = false;

  // 2. ridge-cliff
  const backRows = [
    { d: 4, yFn: (T) => T - 1, v: 1.05 },
    { d: -40, yFn: (T) => T - 8, v: 1.3 },
    { d: -160, yFn: (T) => T - 30, v: 2.0 },
    { d: -320, yFn: () => 20, v: 3.0 },
  ];
  const cliffRows = CLIFF_FACE_ROWS.length + backRows.length;
  const cliffCount = cliffRows * cols;
  const cliffPos = new Float32Array(cliffCount * 3);
  const cliffCol = new Float32Array(cliffCount * 3);
  const cliffUv = new Float32Array(cliffCount * 2);

  const cliffDark = new THREE.Color(0x2e2a26);
  const cliffLit = new THREE.Color(0x70665a);
  const cliffScrub = new THREE.Color(0x55533f);
  const topBackColor = new THREE.Color(0x77745f).lerp(hazeColor, 0.12);

  for (let c = 0; c < cols; c++) {
    const x = xs[c];
    const pz = pzs[c];
    const T = crestTs[c];
    const ch = cliffHs[c];
    const fy = footYs[c];
    const r1 = 1 - Math.abs(noise1(x / 24));
    const fluteBase = smoothstep(0, 25, ch) * (8 * r1 + 4 * noise1(x / 9 + 50));
    const block = noise1(x / 31 + 7.7);
    let L = clamp(0.38 + 0.34 * smoothstep(0.25, 0.8, r1) + 0.28 * block, 0, 1);
    const cleft = smoothstep(0.88, 0.97, Math.abs(noise1(x / 11 + 40)));
    L *= 1 - 0.6 * cleft;
    const uCoord = alongs[c] / 170;

    for (let r = 0; r < CLIFF_FACE_ROWS.length; r++) {
      const [baseD, q] = CLIFF_FACE_ROWS[r];
      const flute = smoothstep(0, 0.25, q) * fluteBase;
      const d = baseD + flute;
      const idx = r * cols + c;
      const vy = r === 0 ? talusSeamYs[c] : fy + q * ch;

      cliffPos[idx * 3] = x + RIDGE_NX * d;
      cliffPos[idx * 3 + 1] = vy;
      cliffPos[idx * 3 + 2] = pz + RIDGE_NZ * d;

      const Lr = clamp(
        L + 0.22 * noise2(x / 26 + 5.0, q * 3.2 + 1.7) + 0.12 * noise2(x / 9 + 31.0, q * 6.0 + 8.0),
        0,
        1
      );
      tmpColor.copy(cliffDark).lerp(cliffLit, Lr);
      tmpColor.multiplyScalar((0.82 + 0.18 * q) * (q > 0.9 ? 1.1 : 1));
      if (q < 0.3) {
        tmpColor.lerp(cliffScrub, 0.6 * (1 - q / 0.3));
      }
      tmpColor.lerp(hazeColor, 0.12);
      cliffCol[idx * 3] = tmpColor.r;
      cliffCol[idx * 3 + 1] = tmpColor.g;
      cliffCol[idx * 3 + 2] = tmpColor.b;

      cliffUv[idx * 2] = uCoord;
      cliffUv[idx * 2 + 1] = q;
    }

    for (let b = 0; b < backRows.length; b++) {
      const r = CLIFF_FACE_ROWS.length + b;
      const row = backRows[b];
      const idx = r * cols + c;
      cliffPos[idx * 3] = x + RIDGE_NX * row.d;
      cliffPos[idx * 3 + 1] = row.yFn(T);
      cliffPos[idx * 3 + 2] = pz + RIDGE_NZ * row.d;

      cliffCol[idx * 3] = topBackColor.r;
      cliffCol[idx * 3 + 1] = topBackColor.g;
      cliffCol[idx * 3 + 2] = topBackColor.b;

      cliffUv[idx * 2] = uCoord;
      cliffUv[idx * 2 + 1] = row.v;
    }
  }

  const cliffGeo = new THREE.BufferGeometry();
  cliffGeo.setAttribute('position', new THREE.BufferAttribute(cliffPos, 3));
  cliffGeo.setAttribute('color', new THREE.BufferAttribute(cliffCol, 3));
  cliffGeo.setAttribute('uv', new THREE.BufferAttribute(cliffUv, 2));
  cliffGeo.setIndex(new THREE.BufferAttribute(buildGridIndices(cliffRows, cols), 1));
  cliffGeo.computeVertexNormals();

  const cliffMesh = new THREE.Mesh(
    cliffGeo,
    new THREE.MeshBasicMaterial({
      map: createCliffTexture(maxAniso),
      vertexColors: true,
      toneMapped: false,
      fog: false,
    })
  );
  cliffMesh.name = 'ridge-cliff';
  cliffMesh.castShadow = false;

  return [talusMesh, cliffMesh];
}

function buildCurtainMesh({ name, x0, z0, x1, z1, step, topYFn, topHex, bottomHex }) {
  const len = Math.hypot(x1 - x0, z1 - z0);
  const segs = Math.max(1, Math.round(len / step));
  const cols = segs + 1;
  const positions = new Float32Array(cols * 2 * 3);
  const colors = new Float32Array(cols * 2 * 3);
  const indices = new Uint32Array(segs * 6);

  const topCol = new THREE.Color(topHex);
  const botCol = new THREE.Color(bottomHex);

  for (let i = 0; i < cols; i++) {
    const u = i / segs;
    const x = x0 + (x1 - x0) * u;
    const z = z0 + (z1 - z0) * u;
    const topY = topYFn(x, z, u * len, len);

    const bIdx = i * 2;
    const tIdx = bIdx + 1;
    positions[bIdx * 3] = x;
    positions[bIdx * 3 + 1] = 30;
    positions[bIdx * 3 + 2] = z;
    positions[tIdx * 3] = x;
    positions[tIdx * 3 + 1] = topY;
    positions[tIdx * 3 + 2] = z;

    colors[bIdx * 3] = botCol.r;
    colors[bIdx * 3 + 1] = botCol.g;
    colors[bIdx * 3 + 2] = botCol.b;
    colors[tIdx * 3] = topCol.r;
    colors[tIdx * 3 + 1] = topCol.g;
    colors[tIdx * 3 + 2] = topCol.b;
  }

  let ptr = 0;
  for (let i = 0; i < segs; i++) {
    const b0 = i * 2;
    const t0 = b0 + 1;
    const b1 = b0 + 2;
    const t1 = b0 + 3;
    indices[ptr++] = b0;
    indices[ptr++] = b1;
    indices[ptr++] = t0;
    indices[ptr++] = b1;
    indices[ptr++] = t1;
    indices[ptr++] = t0;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));

  const mesh = new THREE.Mesh(
    geo,
    new THREE.MeshBasicMaterial({
      vertexColors: true,
      toneMapped: false,
      fog: false,
      side: THREE.DoubleSide,
    })
  );
  mesh.name = name;
  return mesh;
}

function buildFarHills() {
  const gauss = (x, cx, w) => Math.exp(-0.5 * ((x - cx) / w) ** 2);
  return buildCurtainMesh({
    name: 'far-hills',
    x0: -2700,
    z0: -2300,
    x1: 700,
    z1: -2300,
    step: 25,
    topHex: 0x93a3b5,
    bottomHex: 0xa9b9ca,
    topYFn: (x) => {
      const mound = 125 * gauss(x, -1250, 480) + 40 * gauss(x, -560, 260);
      const endFade = smoothstep(-2700, -2400, x) * (1 - smoothstep(400, 700, x));
      const slowNoise = 8 * (0.7 * noise1(x / 180 + 11.3) + 0.3 * noise1(x / 65 + 37.1));
      return 110 + (mound + slowNoise) * endFade;
    },
  });
}

function buildMidHills() {
  return buildCurtainMesh({
    name: 'mid-hills',
    x0: -1800,
    z0: -2050,
    x1: -150,
    z1: -1150,
    step: 20,
    topHex: 0x5f665e,
    bottomHex: 0x7b827c,
    topYFn: (_x, _z, s, len) => {
      const endFade = smoothstep(0, 180, s) * (1 - smoothstep(len - 180, len, s));
      const n = 0.65 * noise1(s / 130 + 7.3) + 0.35 * noise1(s / 75 + 23.1);
      const bump = clamp(0.5 + 0.5 * n, 0, 1);
      const interiorY = 104 + 24 * bump;
      return 90 + (interiorY - 90) * endFade;
    },
  });
}

function buildSkyDome() {
  const radius = 8000;
  const geo = new THREE.SphereGeometry(radius, 48, 32);
  const pos = geo.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  const tmp = new THREE.Color();

  for (let i = 0; i < pos.count; i++) {
    const dirY = clamp(pos.getY(i) / radius, -1, 1);
    const deg = (Math.asin(dirY) * 180) / Math.PI;

    if (deg <= SKY_STOPS[0].deg) {
      tmp.copy(SKY_STOPS[0].color);
    } else if (deg >= SKY_STOPS[SKY_STOPS.length - 1].deg) {
      tmp.copy(SKY_STOPS[SKY_STOPS.length - 1].color);
    } else {
      for (let s = 0; s < SKY_STOPS.length - 1; s++) {
        const a = SKY_STOPS[s];
        const b = SKY_STOPS[s + 1];
        if (deg >= a.deg && deg <= b.deg) {
          const t = (deg - a.deg) / (b.deg - a.deg);
          tmp.copy(a.color).lerp(b.color, t);
          break;
        }
      }
    }

    colors[i * 3] = tmp.r;
    colors[i * 3 + 1] = tmp.g;
    colors[i * 3 + 2] = tmp.b;
  }

  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

  const mesh = new THREE.Mesh(
    geo,
    new THREE.MeshBasicMaterial({
      vertexColors: true,
      side: THREE.BackSide,
      toneMapped: false,
      fog: false,
      depthWrite: false,
    })
  );
  mesh.name = 'sky-dome';
  mesh.renderOrder = -10;
  mesh.frustumCulled = false;
  return mesh;
}

export async function build(ctx) {
  const maxAniso = ctx.renderer
    ? Math.min(8, ctx.renderer.capabilities.getMaxAnisotropy())
    : 1;

  const group = new THREE.Group();
  group.name = 'backdrop';

  const [talusMesh, cliffMesh] = buildRidgeMeshes(maxAniso);
  group.add(talusMesh);
  group.add(cliffMesh);
  group.add(buildFarHills());
  group.add(buildMidHills());

  skyDome = buildSkyDome();
  if (ctx.camera) {
    skyDome.position.copy(ctx.camera.position);
  }
  group.add(skyDome);

  ctx.scene.add(group);
  return group;
}

export function update(ctx, _t) {
  if (skyDome && ctx.camera) {
    skyDome.position.copy(ctx.camera.position);
  }
}
