import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { heightAt } from './terrain.js';

const ROAD_OX = 131;
const ROAD_OZ = -174;
const ROAD_DX = 0.86;
const ROAD_DZ = 0.51;

const LANDMARKS = [
  [-41.5, -94.8],
  [-38.3, -93.4],
  [-33.6, -91.3],
];

const ROCK_COLUMNS = [
  [-72, 10, 6.5], [-57, 9, 5.5], [-66, -2, 6.0], [-52, -4, 5.0], [-64, -14, 5.5], [-78, -16, 6.0],
  [-54, -28, 4.3], [-56, -39, 4.5], [-62, -26, 5.1], [-65, -40, 6.0], [-75, -30, 6.5], [-55, -47, 4.5],
  [-63, -58, 8.0], [-66, -72, 4.8], [-76, -46, 7.0], [-77, -68, 7.0], [-90, -58, 7.5], [-73, -83, 4.6],
  [-76, -78, 6.2], [-82, -93, 5.3], [-86, -88, 6.5], [-91, -104, 5.5], [-99, -114, 6.0], [-100, -98, 7.0],
  [-113, -110, 7.0], [-110, -124, 6.0], [-122, -140, 6.5], [-86, 12, 7.0], [-60, 22, 6.0], [-76, 24, 6.5],
  [-68, 36, 6.0], [-84, 40, 6.5], [-47, -46, 4.5], [-49, -32, 4.5], [-47, -18, 4.8], [-62, -88, 5.0],
  [-56, -86, 4.0], [-70, -98, 5.5],
];

const UP = new THREE.Vector3(0, 1, 0);

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randRange(rng, min, max) {
  return min + (max - min) * rng();
}

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function hash3(ix, iy, iz) {
  let h =
    Math.imul(ix, 374761393) +
    Math.imul(iy, 668265263) +
    Math.imul(iz, 2147483647);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function valueNoise3D(x, y, z) {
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

function noise2(x, z) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const n00 = hash3(ix, 0, iz);
  const n10 = hash3(ix + 1, 0, iz);
  const n01 = hash3(ix, 0, iz + 1);
  const n11 = hash3(ix + 1, 0, iz + 1);
  const nx0 = n00 + (n10 - n00) * ux;
  const nx1 = n01 + (n11 - n01) * ux;
  return (nx0 + (nx1 - nx0) * uz) * 2 - 1;
}

function roadToWorld(u, s) {
  return [
    ROAD_OX + ROAD_DX * u - ROAD_DZ * s,
    ROAD_OZ + ROAD_DZ * u + ROAD_DX * s,
  ];
}

function worldToRoad(x, z) {
  const dx = x - ROAD_OX;
  const dz = z - ROAD_OZ;
  return [ROAD_DX * dx + ROAD_DZ * dz, -ROAD_DZ * dx + ROAD_DX * dz];
}

function isPaleSlope(x, z, s) {
  return s > 55 && 0.86 * x - 0.5 * z < 35;
}

function inRock(x, z) {
  for (let i = 0; i < ROCK_COLUMNS.length; i++) {
    const [cx, cz, radius] = ROCK_COLUMNS[i];
    if (Math.hypot(x - cx, z - cz) < radius * 1.4 + 3.5) return true;
  }
  if (Math.hypot(x + 50, z + 68) < 7) return true;
  if (Math.hypot(x + 43, z + 67) < 5) return true;
  if (Math.hypot(x + 41, z + 37) < 4.5) return true;
  return false;
}

function distToSegmentSq(px, pz, ax, az, bx, bz) {
  const dx = bx - ax;
  const dz = bz - az;
  const lenSq = dx * dx + dz * dz;
  let t = ((px - ax) * dx + (pz - az) * dz) / lenSq;
  if (t < 0) t = 0;
  else if (t > 1) t = 1;
  const cx = ax + t * dx - px;
  const cz = az + t * dz - pz;
  return cx * cx + cz * cz;
}

function makeBasis(dir) {
  const ref = Math.abs(dir.y) < 0.9 ? UP : new THREE.Vector3(1, 0, 0);
  const u = new THREE.Vector3().crossVectors(ref, dir).normalize();
  const v = new THREE.Vector3().crossVectors(dir, u).normalize();
  return [u, v];
}

function createTwigTexture() {
  const size = 256;
  const cx = size * 0.5;
  const cy = size * 0.5;
  const maxR = 114;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const g = canvas.getContext('2d');

  g.fillStyle = '#000000';
  g.fillRect(0, 0, size, size);

  g.lineCap = 'round';
  g.lineJoin = 'round';
  g.strokeStyle = 'rgb(255,255,255)';

  const rng = mulberry32(88421);
  const widths = [2.2, 1.7, 1.3, 1.0];

  function clampPoint(px, py) {
    const dx = px - cx;
    const dy = py - cy;
    const r = Math.hypot(dx, dy);
    if (r > maxR) {
      const k = maxR / r;
      return [cx + dx * k, cy + dy * k];
    }
    return [px, py];
  }

  function strokeBranch(x0, y0, angle, len, depth) {
    const bend = randRange(rng, -0.22, 0.22);
    const [mx, my] = clampPoint(
      x0 + Math.cos(angle + bend) * (len * 0.52),
      y0 + Math.sin(angle + bend) * (len * 0.52)
    );
    const [x1, y1] = clampPoint(
      x0 + Math.cos(angle) * len,
      y0 + Math.sin(angle) * len
    );

    g.lineWidth = widths[depth];
    g.beginPath();
    g.moveTo(x0, y0);
    g.quadraticCurveTo(mx, my, x1, y1);
    g.stroke();

    if (depth >= 3) return;

    const forks =
      depth === 0
        ? [
            [0.42, 1],
            [0.68, -1],
            [1.0, 1],
            [1.0, -1],
          ]
        : depth === 1
        ? [
            [0.48, 1],
            [0.75, -1],
            [1.0, 1],
            [1.0, -1],
          ]
        : [
            [0.52, rng() < 0.5 ? 1 : -1],
            [1.0, 1],
            [1.0, -1],
          ];

    for (const [frac, side] of forks) {
      const sx = x0 + (x1 - x0) * frac;
      const sy = y0 + (y1 - y0) * frac;
      const spread =
        frac < 1
          ? side * randRange(rng, 0.45, 0.95)
          : side * randRange(rng, 0.25, 0.72);
      const nextLen = len * randRange(rng, 0.72, 0.88);
      strokeBranch(sx, sy, angle + spread, nextLen, depth + 1);
    }
  }

  const mainCount = 7;
  for (let i = 0; i < mainCount; i++) {
    const a = (i / mainCount) * Math.PI * 2 + randRange(rng, -0.2, 0.2);
    strokeBranch(cx, cy, a, randRange(rng, 16, 40), 0);
  }

  const imgData = g.getImageData(0, 0, size, size).data;
  let sum = 0;
  for (let i = 0; i < imgData.length; i += 4) {
    sum += imgData[i];
  }
  const mean = sum / (size * size * 255);

  const tex = new THREE.CanvasTexture(canvas);
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.userData.mean = mean;
  tex.needsUpdate = true;
  return tex;
}

function buildBareTreeTemplate(seed) {
  const rng = mulberry32(seed);
  const wPos = [];
  const wIdx = [];
  const cPos = [];
  const cNor = [];
  const cUv = [];
  const cIdx = [];

  const level2Tips = [];

  function addTube(p0, dir, len, rStart) {
    const r0 = Math.max(0.03, rStart);
    const r1 = Math.max(0.03, r0 * 0.6);
    const rMid = Math.max(0.03, 0.5 * (r0 + r1));

    const [bu, bv] = makeBasis(dir);
    const phi = rng() * Math.PI * 2;
    const bendMag = len * randRange(rng, 0.05, 0.1);
    const bend = bu
      .clone()
      .multiplyScalar(Math.cos(phi) * bendMag)
      .addScaledVector(bv, Math.sin(phi) * bendMag);

    const pMid = p0.clone().addScaledVector(dir, len * 0.5).add(bend);
    const p1 = p0.clone().addScaledVector(dir, len);

    const t0 = pMid.clone().sub(p0).normalize();
    const t1 = p1.clone().sub(pMid).normalize();
    const tMid = t0.clone().add(t1).normalize();

    const [u0, v0] = makeBasis(t0);
    const uMid = u0
      .clone()
      .addScaledVector(tMid, -u0.dot(tMid))
      .normalize();
    const vMid = new THREE.Vector3().crossVectors(tMid, uMid).normalize();
    const u1 = uMid
      .clone()
      .addScaledVector(t1, -uMid.dot(t1))
      .normalize();
    const v1 = new THREE.Vector3().crossVectors(t1, u1).normalize();

    const base = wPos.length / 3;
    const rings = [
      [p0, r0, u0, v0],
      [pMid, rMid, uMid, vMid],
      [p1, r1, u1, v1],
    ];
    for (const [pt, rad, u, v] of rings) {
      for (let i = 0; i < 3; i++) {
        const a = (i / 3) * Math.PI * 2;
        const ca = Math.cos(a) * rad;
        const sa = Math.sin(a) * rad;
        wPos.push(
          pt.x + u.x * ca + v.x * sa,
          pt.y + u.y * ca + v.y * sa,
          pt.z + u.z * ca + v.z * sa
        );
      }
    }

    for (let seg = 0; seg < 2; seg++) {
      const a = base + seg * 3;
      const b = a + 3;
      for (let i = 0; i < 3; i++) {
        const ni = (i + 1) % 3;
        wIdx.push(a + i, a + ni, b + i);
        wIdx.push(a + ni, b + ni, b + i);
      }
    }

    return { p0, pMid, p1, dir };
  }

  function pointOnBranch(br, frac) {
    if (frac <= 0.5) {
      return br.p0.clone().lerp(br.pMid, frac * 2);
    }
    return br.pMid.clone().lerp(br.p1, (frac - 0.5) * 2);
  }

  function childDirection(parentDir, azHint) {
    const [u, v] = makeBasis(parentDir);
    const axis = u
      .clone()
      .multiplyScalar(Math.cos(azHint))
      .addScaledVector(v, Math.sin(azHint))
      .normalize();
    const angle = THREE.MathUtils.degToRad(randRange(rng, 25, 50));
    return parentDir
      .clone()
      .applyAxisAngle(axis, angle)
      .addScaledVector(UP, 0.25)
      .normalize();
  }

  const trunkLen = randRange(rng, 1.6, 2.6);
  const trunkLean = THREE.MathUtils.degToRad(randRange(rng, 0, 15));
  const trunkAz = rng() * Math.PI * 2;
  const trunkDir = new THREE.Vector3(
    Math.sin(trunkLean) * Math.cos(trunkAz),
    Math.cos(trunkLean),
    Math.sin(trunkLean) * Math.sin(trunkAz)
  ).normalize();
  const trunk = addTube(
    new THREE.Vector3(0, 0, 0),
    trunkDir,
    trunkLen,
    randRange(rng, 0.15, 0.18)
  );

  const l1BaseAz = rng() * Math.PI * 2;
  const l1Fracs = [1.0, 1.0, 1.0, 0.7];
  for (let i = 0; i < 4; i++) {
    const start = pointOnBranch(trunk, l1Fracs[i]);
    const az = l1BaseAz + (i * Math.PI * 2) / 4 + randRange(rng, -0.32, 0.32);
    const tilt = THREE.MathUtils.degToRad(randRange(rng, 40, 65));
    const dir1 = new THREE.Vector3(
      Math.sin(tilt) * Math.cos(az),
      Math.cos(tilt),
      Math.sin(tilt) * Math.sin(az)
    ).normalize();
    const b1 = addTube(start, dir1, randRange(rng, 2.0, 2.8), 0.09);

    const l2Fracs = [0.45, 0.75, 1.0];
    const l2BaseAz = rng() * Math.PI * 2;
    for (let j = 0; j < 3; j++) {
      const s2 = pointOnBranch(b1, l2Fracs[j]);
      const az2 = l2BaseAz + (j * Math.PI * 2) / 3 + randRange(rng, -0.4, 0.4);
      const dir2 = childDirection(b1.dir, az2);
      const b2 = addTube(s2, dir2, randRange(rng, 1.3, 1.9), 0.052);
      level2Tips.push(b2.p1);

      const l3BaseAz = rng() * Math.PI * 2;
      for (let k = 0; k < 3; k++) {
        const s3 = pointOnBranch(b2, l2Fracs[k]);
        const az3 =
          l3BaseAz + (k * Math.PI * 2) / 3 + randRange(rng, -0.45, 0.45);
        const dir3 = childDirection(b2.dir, az3);
        addTube(s3, dir3, randRange(rng, 0.8, 1.2), 0.032);
      }
    }
  }

  function addQuad(corners) {
    const base = cPos.length / 3;
    const uvs = [
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
    ];
    for (let i = 0; i < 4; i++) {
      const p = corners[i];
      cPos.push(p.x, p.y, p.z);
      cNor.push(0, 1, 0);
      cUv.push(uvs[i][0], uvs[i][1]);
    }
    cIdx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }

  function addHorizontalCard(tip, halfSize) {
    const yaw = rng() * Math.PI * 2;
    const tilt = THREE.MathUtils.degToRad(randRange(rng, 0, 20));
    const tiltAxis = new THREE.Vector3(Math.cos(yaw), 0, Math.sin(yaw));
    const qYaw = new THREE.Quaternion().setFromAxisAngle(UP, rng() * Math.PI * 2);
    const qTilt = new THREE.Quaternion().setFromAxisAngle(tiltAxis, tilt);
    const q = qTilt.multiply(qYaw);

    const hCenter = new THREE.Vector3(tip.x, tip.y + 0.3, tip.z);
    addQuad([
      new THREE.Vector3(-halfSize, 0, -halfSize).applyQuaternion(q).add(hCenter),
      new THREE.Vector3(halfSize, 0, -halfSize).applyQuaternion(q).add(hCenter),
      new THREE.Vector3(halfSize, 0, halfSize).applyQuaternion(q).add(hCenter),
      new THREE.Vector3(-halfSize, 0, halfSize).applyQuaternion(q).add(hCenter),
    ]);
  }

  for (let i = 0; i < level2Tips.length; i++) {
    const tip = level2Tips[i];
    addHorizontalCard(tip, 1.8);

    if (i % 2 === 0) {
      const az = rng() * Math.PI * 2;
      const rx = Math.cos(az) * 1.8;
      const rz = Math.sin(az) * 1.8;
      const vh = 1.3;
      addQuad([
        new THREE.Vector3(tip.x - rx, tip.y - vh, tip.z - rz),
        new THREE.Vector3(tip.x + rx, tip.y - vh, tip.z + rz),
        new THREE.Vector3(tip.x + rx, tip.y + vh, tip.z + rz),
        new THREE.Vector3(tip.x - rx, tip.y + vh, tip.z - rz),
      ]);
    }
  }

  const woodGeo = new THREE.BufferGeometry();
  woodGeo.setAttribute('position', new THREE.Float32BufferAttribute(wPos, 3));
  woodGeo.setIndex(wIdx);
  woodGeo.computeVertexNormals();

  const twigGeo = new THREE.BufferGeometry();
  twigGeo.setAttribute('position', new THREE.Float32BufferAttribute(cPos, 3));
  twigGeo.setAttribute('normal', new THREE.Float32BufferAttribute(cNor, 3));
  twigGeo.setAttribute('uv', new THREE.Float32BufferAttribute(cUv, 2));
  twigGeo.setIndex(cIdx);

  return { woodGeo, twigGeo };
}

function buildBareBushGeometry() {
  const pos = [];
  const nor = [];
  const uv = [];
  const idx = [];

  function addQuad(corners) {
    const base = pos.length / 3;
    const uvs = [
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
    ];
    for (let i = 0; i < 4; i++) {
      const p = corners[i];
      pos.push(p[0], p[1], p[2]);
      nor.push(0, 1, 0);
      uv.push(uvs[i][0], uvs[i][1]);
    }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }

  for (const deg of [0, 60, 120]) {
    const a = THREE.MathUtils.degToRad(deg);
    const rx = Math.cos(a) * 1.3;
    const rz = Math.sin(a) * 1.3;
    addQuad([
      [-rx, -0.1, -rz],
      [rx, -0.1, rz],
      [rx, 1.9, rz],
      [-rx, 1.9, -rz],
    ]);
  }

  addQuad([
    [-1.4, 1.2, -1.4],
    [1.4, 1.2, -1.4],
    [1.4, 1.2, 1.4],
    [-1.4, 1.2, 1.4],
  ]);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geo.setIndex(idx);
  return geo;
}

function buildGreenTreeTemplate(seed) {
  const rng = mulberry32(seed);
  const parts = [];

  let trunk = new THREE.CylinderGeometry(0.16, 0.26, 3.4, 6, 1, false);
  trunk.translate(0, 1.7, 0);
  if (trunk.index) trunk = trunk.toNonIndexed();
  trunk.deleteAttribute('uv');
  const tCount = trunk.attributes.position.count;
  const tCol = new Float32Array(tCount * 3);
  const trunkColor = new THREE.Color(0x3a332d);
  for (let i = 0; i < tCount; i++) {
    tCol[i * 3] = trunkColor.r;
    tCol[i * 3 + 1] = trunkColor.g;
    tCol[i * 3 + 2] = trunkColor.b;
  }
  trunk.setAttribute('color', new THREE.BufferAttribute(tCol, 3));
  parts.push(trunk);

  const colDown = new THREE.Color(0x454a36);
  const colUp = new THREE.Color(0x7a7d5c);
  const tmpCol = new THREE.Color();

  const baseAz = rng() * Math.PI * 2;
  for (let b = 0; b < 14; b++) {
    let blob = new THREE.IcosahedronGeometry(1, 2);
    if (blob.index) blob = blob.toNonIndexed();
    blob.deleteAttribute('uv');

    const rx = randRange(rng, 0.7, 1.5);
    const ry = randRange(rng, 0.55, 1.1);
    const rz = randRange(rng, 0.7, 1.5);

    const a = baseAz + (b * Math.PI * 2) / 14 + randRange(rng, -0.65, 0.65);
    const dist = b === 0 ? randRange(rng, 0, 1.1) : randRange(rng, 0.8, 3.3);
    const cx = Math.cos(a) * dist;
    const cz = Math.sin(a) * dist;
    const cy = randRange(rng, 2.8, 6.2);

    const ox = rng() * 50;
    const oy = rng() * 50;
    const oz = rng() * 50;

    const pos = blob.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const vx = pos.getX(i);
      const vy = pos.getY(i);
      const vz = pos.getZ(i);
      const n = valueNoise3D(vx * 1.9 + ox, vy * 1.9 + oy, vz * 1.9 + oz);
      const d = 1 + 0.42 * n;
      pos.setXYZ(i, vx * rx * d + cx, vy * ry * d + cy, vz * rz * d + cz);
    }
    blob.computeVertexNormals();

    const nor = blob.attributes.normal;
    const cols = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) {
      const ny = nor.getY(i);
      const t = Math.max(0, Math.min(1, (ny + 1) * 0.5));
      const cn = valueNoise3D(
        pos.getX(i) * 1.4 + ox,
        pos.getY(i) * 1.4 + oy,
        pos.getZ(i) * 1.4 + oz
      );
      tmpCol.lerpColors(colDown, colUp, t).multiplyScalar(1 + 0.15 * cn);
      cols[i * 3] = tmpCol.r;
      cols[i * 3 + 1] = tmpCol.g;
      cols[i * 3 + 2] = tmpCol.b;
    }
    blob.setAttribute('color', new THREE.BufferAttribute(cols, 3));
    parts.push(blob);
  }

  const merged = mergeGeometries(parts, false);
  for (const p of parts) p.dispose();
  return merged;
}

function buildShrubGeometry() {
  let geo = new THREE.IcosahedronGeometry(1, 1);
  if (geo.index) geo = geo.toNonIndexed();
  geo.deleteAttribute('uv');

  const pos = geo.attributes.position;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < pos.count; i++) {
    const vx = pos.getX(i);
    const vy = pos.getY(i);
    const vz = pos.getZ(i);
    const n = valueNoise3D(vx * 2.1 + 7.3, vy * 2.1 + 13.7, vz * 2.1 + 3.1);
    const d = 1 + 0.2 * n;
    const ny = vy * d * 0.6;
    pos.setXYZ(i, vx * d, ny, vz * d);
    if (ny < minY) minY = ny;
    if (ny > maxY) maxY = ny;
  }
  geo.computeVertexNormals();

  const spanY = Math.max(0.001, maxY - minY);
  const cols = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    const g = 0.6 + 0.4 * ((pos.getY(i) - minY) / spanY);
    cols[i * 3] = g;
    cols[i * 3 + 1] = g;
    cols[i * 3 + 2] = g;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(cols, 3));
  return geo;
}

export async function build(ctx) {
  const group = new THREE.Group();
  group.name = 'trees';

  const rng = mulberry32(42071);
  const dummy = new THREE.Object3D();
  const tmpColor = new THREE.Color();

  // 1. Bare tree templates & materials
  const twigTex = createTwigTexture();
  const bareWoodMat = new THREE.MeshLambertMaterial({ color: 0x2e2622 });
  const bareTwigMat = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    alphaMap: twigTex,
    transparent: true,
    opacity: Math.min(1, 0.25 / twigTex.userData.mean),
    depthWrite: false,
    side: THREE.DoubleSide,
    toneMapped: false,
    fog: false,
  });

  const twigColA = new THREE.Color(0x453b33);
  const twigColB = new THREE.Color(0x675a4d);
  const twigRedA = new THREE.Color(0x55423a);
  const twigRedB = new THREE.Color(0x6a5247);

  function setTwigColor(out, isRed, tint) {
    if (isRed) out.lerpColors(twigRedA, twigRedB, tint);
    else out.lerpColors(twigColA, twigColB, tint);
  }

  const bareTemplates = [101, 202, 303, 404].map((s) =>
    buildBareTreeTemplate(s)
  );

  // 2. Bare tree placement
  const bareBuckets = [[], [], [], []];
  const barePlaced = [];

  for (let i = 0; i < 8000 && barePlaced.length < 1500; i++) {
    let x, z, s;
    if (i % 4 !== 3) {
      x = randRange(rng, -110, 45);
      z = randRange(rng, -170, 15);
      [, s] = worldToRoad(x, z);
    } else {
      const u = randRange(rng, -300, 160);
      s = randRange(rng, -110, 260);
      [x, z] = roadToWorld(u, s);
    }

    const d = 0.86 * x - 0.5 * z;
    const pale = isPaleSlope(x, z, s);
    const prob = pale ? (d > 8 ? 0.4 : 0.9) : 0.02;
    if (rng() > prob) continue;

    if (Math.abs(s) < 12) continue;
    if (inRock(x, z)) continue;
    if (x * x + z * z < 14 * 14) continue;

    const sight2 = distToSegmentSq(x, z, -5, -12, -38, -93);
    const hoodooDist = Math.hypot(x + 37.7, z + 93.1);
    if (sight2 < 100 && hoodooDist < 24) continue;

    let blocked = false;
    for (let k = 0; k < LANDMARKS.length; k++) {
      const dx = x - LANDMARKS[k][0];
      const dz = z - LANDMARKS[k][1];
      if (dx * dx + dz * dz < 49) {
        blocked = true;
        break;
      }
    }
    if (blocked) continue;

    for (let k = 0; k < barePlaced.length; k++) {
      const dx = x - barePlaced[k][0];
      const dz = z - barePlaced[k][1];
      if (dx * dx + dz * dz < 5.3) {
        blocked = true;
        break;
      }
    }
    if (blocked) continue;

    const tpl = Math.floor(rng() * 4);
    const yaw = rng() * Math.PI * 2;
    const scaleMult = pale ? (d > 8 ? 0.65 : 1) : 0.7;
    const r = rng();
    let scale = (0.55 + 1.3 * r * r) * scaleMult;
    if (sight2 < 100) scale = Math.min(scale, 0.42);
    const sx = randRange(rng, 0.65, 1.45);
    const sy = randRange(rng, 0.75, 1.3);
    const sz = randRange(rng, 0.65, 1.45);
    const lx = randRange(rng, -0.18, 0.18);
    const lz = randRange(rng, -0.18, 0.18);
    const y = heightAt(x, z) - 0.3 * scale;
    const isRed = rng() < 0.12;
    const tint = rng();

    barePlaced.push([x, z]);
    bareBuckets[tpl].push({ x, y, z, yaw, scale, sx, sy, sz, lx, lz, isRed, tint });
  }

  // Extra foreground tree (opening frame)
  {
    const fx = -9;
    const fz = -9;
    const fScale = 1.5;
    const fy = heightAt(fx, fz) - 0.3 * fScale;
    barePlaced.push([fx, fz]);
    bareBuckets[0].push({
      x: fx,
      y: fy,
      z: fz,
      yaw: 0.4,
      scale: fScale,
      sx: 1,
      sy: 1,
      sz: 1,
      lx: 0,
      lz: 0,
      isRed: false,
      tint: 0.25,
    });
  }

  for (let t = 0; t < 4; t++) {
    const list = bareBuckets[t];
    if (list.length === 0) continue;
    const { woodGeo, twigGeo } = bareTemplates[t];
    const woodMesh = new THREE.InstancedMesh(woodGeo, bareWoodMat, list.length);
    const twigMesh = new THREE.InstancedMesh(twigGeo, bareTwigMat, list.length);
    woodMesh.name = `bare-wood-${t}`;
    twigMesh.name = `bare-twigs-${t}`;
    woodMesh.castShadow = true;
    twigMesh.castShadow = false;

    for (let i = 0; i < list.length; i++) {
      const it = list[i];
      dummy.position.set(it.x, it.y, it.z);
      dummy.rotation.set(it.lx, it.yaw, it.lz);
      dummy.scale.set(it.scale * it.sx, it.scale * it.sy, it.scale * it.sz);
      dummy.updateMatrix();
      woodMesh.setMatrixAt(i, dummy.matrix);
      twigMesh.setMatrixAt(i, dummy.matrix);
      setTwigColor(tmpColor, it.isRed, it.tint);
      twigMesh.setColorAt(i, tmpColor);
    }

    woodMesh.instanceMatrix.needsUpdate = true;
    twigMesh.instanceMatrix.needsUpdate = true;
    twigMesh.instanceColor.needsUpdate = true;
    woodMesh.computeBoundingSphere();
    twigMesh.computeBoundingSphere();
    group.add(woodMesh, twigMesh);
  }

  // 2b. Bare bushes (cards only)
  const bushList = [];
  for (let i = 0; i < 8000; i++) {
    let x, z, s;
    if (i % 4 !== 3) {
      x = randRange(rng, -110, 45);
      z = randRange(rng, -170, 15);
      [, s] = worldToRoad(x, z);
    } else {
      const u = randRange(rng, -300, 160);
      s = randRange(rng, -110, 260);
      [x, z] = roadToWorld(u, s);
    }

    const d = 0.86 * x - 0.5 * z;
    const pale = isPaleSlope(x, z, s);
    const prob = pale ? (d > 8 ? 0.4 : 0.9) : 0.035;
    if (rng() > prob) continue;

    if (Math.abs(s) < 10) continue;
    if (inRock(x, z)) continue;
    if (x * x + z * z < 64) continue;

    const sight2 = distToSegmentSq(x, z, -5, -12, -38, -93);
    const hoodooDist = Math.hypot(x + 37.7, z + 93.1);
    if (sight2 < 100 && hoodooDist < 18) continue;

    let blocked = false;
    for (let k = 0; k < LANDMARKS.length; k++) {
      const dx = x - LANDMARKS[k][0];
      const dz = z - LANDMARKS[k][1];
      if (dx * dx + dz * dz < 25) {
        blocked = true;
        break;
      }
    }
    if (blocked) continue;

    const scaleMult = pale ? (d > 8 ? 0.65 : 1) : 0.7;
    let scale = randRange(rng, 0.5, 1.3) * scaleMult;
    if (sight2 < 100) scale *= 0.6;
    bushList.push({
      x,
      y: heightAt(x, z) - 0.1,
      z,
      yaw: rng() * Math.PI * 2,
      scale,
      sx: randRange(rng, 0.6, 1.4),
      sy: randRange(rng, 0.7, 1.2),
      sz: randRange(rng, 0.6, 1.4),
      isRed: rng() < 0.12,
      tint: rng(),
    });
  }

  const bushGeo = buildBareBushGeometry();
  const bushMesh = new THREE.InstancedMesh(bushGeo, bareTwigMat, bushList.length);
  bushMesh.name = 'bare-bushes';
  bushMesh.castShadow = false;
  for (let i = 0; i < bushList.length; i++) {
    const it = bushList[i];
    dummy.position.set(it.x, it.y, it.z);
    dummy.rotation.set(0, it.yaw, 0);
    dummy.scale.set(it.scale * it.sx, it.scale * it.sy, it.scale * it.sz);
    dummy.updateMatrix();
    bushMesh.setMatrixAt(i, dummy.matrix);
    setTwigColor(tmpColor, it.isRed, it.tint);
    bushMesh.setColorAt(i, tmpColor);
  }
  bushMesh.instanceMatrix.needsUpdate = true;
  bushMesh.instanceColor.needsUpdate = true;
  bushMesh.computeBoundingSphere();
  group.add(bushMesh);

  // 3. Foliated green trees
  const greenMat = new THREE.MeshLambertMaterial({ vertexColors: true });
  const greenTemplates = [buildGreenTreeTemplate(505), buildGreenTreeTemplate(606)];
  const greenBuckets = [[], []];
  const greenPlaced = [];

  function placeGreenZone(count, sampler) {
    let placed = 0;
    let attempts = 0;
    while (placed < count && attempts < count * 80) {
      attempts++;
      const pt = sampler();
      if (!pt) continue;
      const [x, z] = pt;
      if (inRock(x, z)) continue;

      let tooClose = false;
      for (let k = 0; k < greenPlaced.length; k++) {
        const dx = x - greenPlaced[k][0];
        const dz = z - greenPlaced[k][1];
        if (dx * dx + dz * dz < 484) {
          tooClose = true;
          break;
        }
      }
      if (tooClose) continue;

      const tpl = rng() < 0.5 ? 0 : 1;
      const scale = randRange(rng, 1.6, 2.5);
      const yaw = rng() * Math.PI * 2;
      const y = heightAt(x, z) - 0.3;
      greenPlaced.push([x, z]);
      greenBuckets[tpl].push({ x, y, z, yaw, scale });
      placed++;
    }
  }

  placeGreenZone(7, () => {
    const u = randRange(rng, -420, 420);
    const s = (rng() < 0.5 ? 1 : -1) * randRange(rng, 17, 32);
    return roadToWorld(u, s);
  });

  placeGreenZone(2, () => {
    const u = randRange(rng, -300, 300);
    const s = randRange(rng, 35, 120);
    const [x, z] = roadToWorld(u, s);
    if (isPaleSlope(x, z, s)) return null;
    return [x, z];
  });

  placeGreenZone(4, () => {
    const u = randRange(rng, -350, 400);
    const s = randRange(rng, -160, -35);
    return roadToWorld(u, s);
  });

  const greenGroup = new THREE.Group();
  greenGroup.name = 'green-trees';
  for (let t = 0; t < 2; t++) {
    const list = greenBuckets[t];
    if (list.length === 0) continue;
    const mesh = new THREE.InstancedMesh(greenTemplates[t], greenMat, list.length);
    mesh.name = `green-trees-${t}`;
    mesh.castShadow = true;
    for (let i = 0; i < list.length; i++) {
      const it = list[i];
      dummy.position.set(it.x, it.y, it.z);
      dummy.rotation.set(0, it.yaw, 0);
      dummy.scale.setScalar(it.scale);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
    mesh.computeBoundingSphere();
    greenGroup.add(mesh);
  }
  group.add(greenGroup);

  // 4. Shrubs and distant scrub
  const shrubGeo = buildShrubGeometry();
  const shrubMat = new THREE.MeshLambertMaterial({ vertexColors: true });
  const shrubColors = [
    new THREE.Color(0x66664a),
    new THREE.Color(0x777153),
    new THREE.Color(0x5a5b45),
  ];

  const allTrees = barePlaced.concat(greenPlaced);
  const shrubList = [];
  let shrubAttempts = 0;
  while (shrubList.length < 70 && shrubAttempts < 5000) {
    shrubAttempts++;
    const u = randRange(rng, -350, 300);
    const s = randRange(rng, 12, 140);
    const [x, z] = roadToWorld(u, s);
    if (isPaleSlope(x, z, s)) continue;

    let tooClose = false;
    for (let k = 0; k < allTrees.length; k++) {
      const dx = x - allTrees[k][0];
      const dz = z - allTrees[k][1];
      if (dx * dx + dz * dz < 4) {
        tooClose = true;
        break;
      }
    }
    if (tooClose) continue;

    const w = randRange(rng, 1.0, 3.0);
    const y = heightAt(x, z) + 0.3 * w;
    const yaw = rng() * Math.PI * 2;
    const col = shrubColors[Math.floor(rng() * shrubColors.length)];
    shrubList.push({ x, y, z, yaw, w, col });
  }

  const shrubMesh = new THREE.InstancedMesh(shrubGeo, shrubMat, shrubList.length);
  shrubMesh.name = 'shrubs';
  shrubMesh.castShadow = true;
  for (let i = 0; i < shrubList.length; i++) {
    const it = shrubList[i];
    dummy.position.set(it.x, it.y, it.z);
    dummy.rotation.set(0, it.yaw, 0);
    dummy.scale.set(it.w * 0.5, it.w * 0.85, it.w * 0.5);
    dummy.updateMatrix();
    shrubMesh.setMatrixAt(i, dummy.matrix);
    shrubMesh.setColorAt(i, it.col);
  }
  shrubMesh.instanceMatrix.needsUpdate = true;
  shrubMesh.instanceColor.needsUpdate = true;
  shrubMesh.computeBoundingSphere();
  group.add(shrubMesh);

  const farColA = new THREE.Color(0x5c5d48);
  const farColB = new THREE.Color(0x7c775e);
  const farList = [];
  let farAttempts = 0;
  while (farList.length < 5000 && farAttempts < 250000) {
    farAttempts++;
    const x = randRange(rng, -900, 1300);
    const z = randRange(rng, -1100, 60);
    if (z <= -380 + 0.173 * (x + 140)) continue;

    const [u, s] = worldToRoad(x, z);
    if (Math.abs(s) <= 14) continue;
    const inBareRect = u >= -300 && u <= 160 && s >= -110 && s <= 260;
    if (!(s < -14 || (s > 14 && !inBareRect))) continue;
    if (
      noise2(x / 110, z / 110) + 0.5 * noise2(x / 35, z / 35) <=
      0.12 + 0.45 * rng()
    ) {
      continue;
    }

    const dist = Math.hypot(x, z);
    const r = rng();
    const w = (0.8 + 2.6 * r * r) * (1 + dist / 600);
    const y = heightAt(x, z) + 0.2 * w;
    const yaw = rng() * Math.PI * 2;
    farList.push({ x, y, z, yaw, w, tint: rng() });
  }

  const farMesh = new THREE.InstancedMesh(shrubGeo, shrubMat, farList.length);
  farMesh.name = 'far-scrub';
  farMesh.castShadow = false;
  for (let i = 0; i < farList.length; i++) {
    const it = farList[i];
    dummy.position.set(it.x, it.y, it.z);
    dummy.rotation.set(0, it.yaw, 0);
    dummy.scale.set(it.w * 0.5, it.w * 0.6, it.w * 0.5);
    dummy.updateMatrix();
    farMesh.setMatrixAt(i, dummy.matrix);
    tmpColor.lerpColors(farColA, farColB, it.tint);
    farMesh.setColorAt(i, tmpColor);
  }
  farMesh.instanceMatrix.needsUpdate = true;
  farMesh.instanceColor.needsUpdate = true;
  farMesh.computeBoundingSphere();
  group.add(farMesh);

  ctx.scene.add(group);
  return group;
}
