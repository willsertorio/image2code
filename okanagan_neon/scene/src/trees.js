import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { heightAt, LANDMARKS } from './terrain.js';

const DEG2RAD = THREE.MathUtils.DEG2RAD;
const clamp = THREE.MathUtils.clamp;
const UP = new THREE.Vector3(0, 1, 0);
const ONE = new THREE.Vector3(1, 1, 1);
const SINK = 0.4;

function smoothstep(a, b, v) {
  const u = clamp((v - a) / (b - a), 0, 1);
  return u * u * (3 - 2 * u);
}

function createRng(seed) {
  let a = seed >>> 0;
  return function rand() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function range(rand, min, max) {
  return min + (max - min) * rand();
}

function setUniformColor(geo, color) {
  const count = geo.attributes.position.count;
  const arr = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const j = i * 3;
    arr[j] = color.r;
    arr[j + 1] = color.g;
    arr[j + 2] = color.b;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(arr, 3));
}

const C_CONIFER_TRUNK = new THREE.Color('#43382e');
const C_CONIFER_APEX = new THREE.Color('#1c2f20');
const C_CONIFER_RIM = new THREE.Color('#3b5a36');
const C_CONIFER_CAP = new THREE.Color('#152418');

const C_PINE_TRUNK_LOW = new THREE.Color('#4b3d31');
const C_PINE_TRUNK_HIGH = new THREE.Color('#5a4a3a');
const C_PINE_FOL_LOW = new THREE.Color('#18281b');
const C_PINE_FOL_HIGH = new THREE.Color('#3a5a33');

function buildConifer(x, z, height, rand, out) {
  const baseY = heightAt(x, z) - SINK;

  const trunkH = height * 0.9;
  const rTop = 0.03 + 0.006 * height;
  const rBot = 0.06 + 0.014 * height;
  const trunkGeo = new THREE.CylinderGeometry(rTop, rBot, trunkH, 6, 1);
  trunkGeo.translate(x, baseY + trunkH * 0.5, z);
  setUniformColor(trunkGeo, C_CONIFER_TRUNK);
  out.push(trunkGeo);

  const crownBase = height * range(rand, 0.16, 0.28);
  const crownH = height - crownBase;
  const maxR = height * range(rand, 0.15, 0.20);
  const tierCount = clamp(Math.round(height * 0.9), 8, 11);

  const brightness = range(rand, 0.85, 1.15);
  const isOlive = rand() < 0.25;
  const tr = brightness * (isOlive ? 1.08 : 1.0);
  const tg = brightness;
  const tb = brightness * (isOlive ? 0.8 : 1.0);

  const apexCol = new THREE.Color(C_CONIFER_APEX.r * tr, C_CONIFER_APEX.g * tg, C_CONIFER_APEX.b * tb);
  const rimCol = new THREE.Color(C_CONIFER_RIM.r * tr, C_CONIFER_RIM.g * tg, C_CONIFER_RIM.b * tb);
  const capCol = new THREE.Color(C_CONIFER_CAP.r * tr, C_CONIFER_CAP.g * tg, C_CONIFER_CAP.b * tb);

  for (let i = 0; i < tierCount; i++) {
    const f = i / tierCount;
    const y0 = crownBase + f * crownH;
    const yApex = i === tierCount - 1 ? height : Math.min(height, y0 + (2.1 * crownH) / tierCount);
    const tierH = Math.max(0.25, yApex - y0);

    let radius = maxR * Math.pow(1 - f, 0.8) * range(rand, 0.78, 1.18);
    if (i === 0) radius *= 0.8;
    radius = Math.max(0.18, radius);

    const tierGeo = new THREE.ConeGeometry(radius, tierH, 9, 1);
    const pos = tierGeo.attributes.position;
    const colors = new Float32Array(pos.count * 3);

    const p1 = range(rand, 0, Math.PI * 2);
    const p2 = range(rand, 0, Math.PI * 2);
    const p3 = range(rand, 0, Math.PI * 2);
    const p4 = range(rand, 0, Math.PI * 2);

    for (let v = 0; v < pos.count; v++) {
      let vx = pos.getX(v);
      let vy = pos.getY(v);
      let vz = pos.getZ(v);
      const r = Math.hypot(vx, vz);
      let col;

      if (vy > 0) {
        col = apexCol;
      } else if (r > 1e-4) {
        const ang = Math.atan2(vz, vx);
        const radScale =
          1 +
          0.32 * Math.sin(2 * ang + p1) +
          0.22 * Math.sin(3 * ang + p2) +
          0.18 * Math.sin(4 * ang + p3);
        vx *= radScale;
        vz *= radScale;
        vy -= tierH * (0.15 + 0.2 * Math.sin(3 * ang + p4));
        pos.setXYZ(v, vx, vy, vz);
        col = rimCol;
      } else {
        col = capCol;
      }

      const j = v * 3;
      colors[j] = col.r;
      colors[j + 1] = col.g;
      colors[j + 2] = col.b;
    }

    tierGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    const rotY = range(rand, 0, Math.PI * 2);
    const shiftDist = rand() * 0.12 * radius;
    const shiftAng = range(rand, 0, Math.PI * 2);
    const sx = Math.cos(shiftAng) * shiftDist;
    const sz = Math.sin(shiftAng) * shiftDist;

    tierGeo.rotateY(rotY);
    tierGeo.translate(x + sx, baseY + y0 + tierH * 0.5, z + sz);
    tierGeo.computeVertexNormals();
    out.push(tierGeo);
  }
}

function placeConifers(rand, out) {
  const placed = [];
  const landmarks = [...LANDMARKS.leftConifers, ...LANDMARKS.skylineConifers];

  function canPlace(x, z) {
    if (x >= -11 && x <= 1 && z < -60) return false;
    for (let i = 0; i < placed.length; i++) {
      const p = placed[i];
      if (Math.hypot(x - p.x, z - p.z) < 1.6) return false;
    }
    return true;
  }

  for (let i = 0; i < landmarks.length; i++) {
    const t = landmarks[i];
    placed.push({ x: t.x, z: t.z });
    buildConifer(t.x, t.z, t.height, rand, out);
  }

  for (let i = 0; i < landmarks.length; i++) {
    const t = landmarks[i];
    const compCount = rand() < 0.5 ? 1 : 2;
    for (let c = 0; c < compCount; c++) {
      for (let tries = 0; tries < 40; tries++) {
        const dist = range(rand, 1.8, 4.5);
        const ang = range(rand, 0, Math.PI * 2);
        const cx = t.x + Math.cos(ang) * dist;
        const cz = t.z + Math.sin(ang) * dist;
        if (canPlace(cx, cz)) {
          placed.push({ x: cx, z: cz });
          buildConifer(cx, cz, t.height * range(rand, 0.45, 0.85), rand, out);
          break;
        }
      }
    }
  }

  const regions = [
    { count: 14, xMin: -82, xMax: -42, zMin: -95, zMax: -45, hMin: 6, hMax: 12 },
    { count: 8, xMin: -95, xMax: -56, zMin: -60, zMax: -18, hMin: 7, hMax: 12 },
    { count: 6, xMin: 6, xMax: 45, zMin: -92, zMax: -64, hMin: 3, hMax: 5.5 },
  ];

  for (let r = 0; r < regions.length; r++) {
    const reg = regions[r];
    for (let n = 0; n < reg.count; n++) {
      for (let tries = 0; tries < 40; tries++) {
        const px = range(rand, reg.xMin, reg.xMax);
        const pz = range(rand, reg.zMin, reg.zMax);
        if (canPlace(px, pz)) {
          placed.push({ x: px, z: pz });
          buildConifer(px, pz, range(rand, reg.hMin, reg.hMax), rand, out);
          break;
        }
      }
    }
  }
}

function buildIsolatedPine(rand, out) {
  const { x, z, height } = LANDMARKS.isolatedPine;
  const baseY = heightAt(x, z) - SINK;
  const leanSlope = Math.tan(3 * DEG2RAD);

  function trunkCenter(localY) {
    const frac = clamp(localY / height, 0, 1);
    return {
      cx: localY * leanSlope + 0.32 * Math.sin(frac * Math.PI * 2),
      cz: 0.14 * Math.sin(frac * Math.PI * 1.5),
    };
  }

  const trunkGeo = new THREE.CylinderGeometry(0.11, 0.24, height, 8, 8);
  trunkGeo.translate(0, height * 0.5, 0);
  const tPos = trunkGeo.attributes.position;
  const tCols = new Float32Array(tPos.count * 3);
  const tmpCol = new THREE.Color();

  for (let i = 0; i < tPos.count; i++) {
    const vx = tPos.getX(i);
    const vy = tPos.getY(i);
    const vz = tPos.getZ(i);
    const { cx, cz } = trunkCenter(vy);
    tPos.setXYZ(i, x + vx + cx, baseY + vy, z + vz + cz);

    const frac = clamp(vy / height, 0, 1);
    tmpCol.copy(C_PINE_TRUNK_LOW).lerp(C_PINE_TRUNK_HIGH, frac);
    const j = i * 3;
    tCols[j] = tmpCol.r;
    tCols[j + 1] = tmpCol.g;
    tCols[j + 2] = tmpCol.b;
  }
  trunkGeo.setAttribute('color', new THREE.BufferAttribute(tCols, 3));
  trunkGeo.computeVertexNormals();
  out.push(trunkGeo);

  const upperAzBase = range(rand, 0, Math.PI * 2);
  const lowerAzBase = upperAzBase + Math.PI / 3 + range(rand, -0.3, 0.3);

  const clumpSpecs = [
    {
      localY: height - 0.6,
      dist: range(rand, 0.0, 0.3),
      az: range(rand, 0, Math.PI * 2),
      sx: range(rand, 1.5, 1.9),
      sy: range(rand, 0.75, 0.85),
      sz: range(rand, 1.5, 1.9),
      hasBranch: false,
    },
  ];

  for (let i = 0; i < 3; i++) {
    clumpSpecs.push({
      localY: height * range(rand, 0.84, 0.88),
      dist: range(rand, 1.2, 2.0),
      az: upperAzBase + (i * Math.PI * 2) / 3 + range(rand, -0.38, 0.38),
      sx: range(rand, 1.5, 2.1),
      sy: range(rand, 0.78, 1.05),
      sz: range(rand, 1.5, 2.1),
      hasBranch: i === 0,
    });
  }

  for (let i = 0; i < 3; i++) {
    clumpSpecs.push({
      localY: height * range(rand, 0.74, 0.76),
      dist: range(rand, 1.5, 2.3),
      az: lowerAzBase + (i * Math.PI * 2) / 3 + range(rand, -0.38, 0.38),
      sx: range(rand, 1.5, 2.1),
      sy: range(rand, 0.75, 0.92),
      sz: range(rand, 1.5, 2.1),
      hasBranch: true,
    });
  }

  const minFolY = baseY + 0.66 * height;
  const maxFolY = baseY + height + 0.3;
  const quat = new THREE.Quaternion();
  const mat = new THREE.Matrix4();
  const dir = new THREE.Vector3();
  const mid = new THREE.Vector3();
  const startPt = new THREE.Vector3();
  const endPt = new THREE.Vector3();

  for (let c = 0; c < clumpSpecs.length; c++) {
    const sp = clumpSpecs[c];
    const { cx, cz } = trunkCenter(sp.localY);
    const wx = x + cx + Math.cos(sp.az) * sp.dist;
    const wy = baseY + sp.localY;
    const wz = z + cz + Math.sin(sp.az) * sp.dist;

    const geo = new THREE.SphereGeometry(1, 8, 6);
    const pos = geo.attributes.position;
    const cols = new Float32Array(pos.count * 3);

    const p1 = range(rand, 0, Math.PI * 2);
    const p2 = range(rand, 0, Math.PI * 2);
    const p3 = range(rand, 0, Math.PI * 2);

    for (let i = 0; i < pos.count; i++) {
      const vx = pos.getX(i);
      const vy = pos.getY(i);
      const vz = pos.getZ(i);
      const invLen = 1 / (Math.hypot(vx, vy, vz) || 1);
      const dx = vx * invLen;
      const dy = vy * invLen;
      const dz = vz * invLen;

      const disp =
        0.25 * (Math.sin(3 * dx + p1) + Math.sin(4 * dy + p2) + Math.sin(3 * dz + p3)) / 3;
      const r = 1 + disp;

      const px = wx + dx * r * sp.sx;
      const py = clamp(wy + dy * r * sp.sy, minFolY, maxFolY);
      const pz = wz + dz * r * sp.sz;
      pos.setXYZ(i, px, py, pz);

      const blend = smoothstep(-0.65, 0.65, dy);
      tmpCol.copy(C_PINE_FOL_LOW).lerp(C_PINE_FOL_HIGH, blend);
      const j = i * 3;
      cols[j] = tmpCol.r;
      cols[j + 1] = tmpCol.g;
      cols[j + 2] = tmpCol.b;
    }

    geo.setAttribute('color', new THREE.BufferAttribute(cols, 3));
    geo.computeVertexNormals();
    out.push(geo);

    if (sp.hasBranch) {
      const yAttach = clamp(sp.localY - range(rand, 0.45, 0.85), 0.68 * height, 0.85 * height);
      const tc = trunkCenter(yAttach);
      startPt.set(x + tc.cx, baseY + yAttach, z + tc.cz);
      endPt.set(wx, wy - 0.15, wz);
      dir.subVectors(endPt, startPt);
      const len = dir.length();
      if (len > 0.2) {
        dir.divideScalar(len);
        mid.addVectors(startPt, endPt).multiplyScalar(0.5);

        const bGeo = new THREE.CylinderGeometry(0.02, 0.05, len, 5, 1);
        setUniformColor(bGeo, C_PINE_TRUNK_LOW);
        quat.setFromUnitVectors(UP, dir);
        mat.compose(mid, quat, ONE);
        bGeo.applyMatrix4(mat);
        out.push(bGeo);
      }
    }
  }
}

function buildMergedMesh(geoms, material, name) {
  const merged = mergeGeometries(geoms, false);
  for (let i = 0; i < geoms.length; i++) {
    geoms[i].dispose();
  }
  const mesh = new THREE.Mesh(merged, material);
  mesh.name = name;
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

export async function build(ctx) {
  const rand = createRng(777);
  const material = new THREE.MeshLambertMaterial({ vertexColors: true });

  const coniferGeoms = [];
  const pineGeoms = [];

  placeConifers(rand, coniferGeoms);
  buildIsolatedPine(rand, pineGeoms);

  if (coniferGeoms.length > 0) {
    ctx.scene.add(buildMergedMesh(coniferGeoms, material, 'conifers'));
  }
  if (pineGeoms.length > 0) {
    ctx.scene.add(buildMergedMesh(pineGeoms, material, 'isolatedPine'));
  }
}
