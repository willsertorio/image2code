import * as THREE from 'three';
import { heightAt } from './rocks.js';

const SCANROCK_ZONES = new Set(['dome', 'slopes']);

const CLUMP_TYPES = {
  tuft: {
    radius: 0.4,
    count: 30,
    wMin: 0.09,
    wMax: 0.15,
    hMin: 0.6,
    hMax: 1.1,
    baseColor: new THREE.Color('#4c3f28'),
    tipColor: new THREE.Color('#9a8250'),
  },
  turf: {
    radius: 0.75,
    count: 50,
    wMin: 0.1,
    wMax: 0.18,
    hMin: 0.2,
    hMax: 0.45,
    baseColor: new THREE.Color('#4a3d26'),
    tipColor: new THREE.Color('#8a7444'),
  },
};

const MAT_SEGMENTS = 10;
const MAT_COLOR_A = new THREE.Color('#5e4d31');
const MAT_COLOR_B = new THREE.Color('#7c6841');

const PLACEMENT_ZONES = [
  // 1. Left skyline fringe
  { type: 'tuft', clumps: 34, xMin: -41, xMax: -34.5, zMin: 0, zMax: 5, clusters: 7, spread: 0.7 },
  // 2. Far-left skyline
  { type: 'tuft', clumps: 14, xMin: -49.5, xMax: -42, zMin: 0, zMax: 5, clusters: 5, spread: 0.7 },
  // 3. Ridge band turf
  { type: 'turf', clumps: 120, mat: [0.8, 1.4], xMin: -30.5, xMax: -21, zMin: 3, zMax: 24 },
  // 4. Ridge band tufts along the crest
  { type: 'tuft', clumps: 26, hScale: 0.8, xMin: -30.5, xMax: -21, zMin: 3, zMax: 8 },
  // 5. Dome face joints
  {
    type: 'turf',
    clumps: 12,
    mat: [0.5, 0.9],
    hMin: 0.15,
    hMax: 0.30,
    xMin: -5,
    xMax: 0.5,
    zMin: 19,
    zMax: 26,
    hollows: true,
    sightlineGuard: true,
  },
  // 6. Small upper patch
  {
    type: 'turf',
    clumps: 3,
    mat: [0.4, 0.7],
    hMin: 0.15,
    hMax: 0.30,
    xMin: -0.5,
    xMax: 1.5,
    zMin: 16.5,
    zMax: 19,
    hollows: true,
    sightlineGuard: true,
  },
];

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randRange(rand, min, max) {
  return min + rand() * (max - min);
}

function isAllowed(x, z) {
  if (x * x + z * z < 36) return false;
  if (x > -12 && z > 55) return false;
  return true;
}

export async function build(ctx) {
  const rand = mulberry32(9917);

  ctx.scene.updateMatrixWorld(true);
  const targets = [];
  ctx.scene.traverse((obj) => {
    if (obj.isMesh && obj.name === 'scanrock' && SCANROCK_ZONES.has(obj.userData?.zone)) {
      targets.push(obj);
    }
  });

  const raycaster = new THREE.Raycaster();
  const rayOrigin = new THREE.Vector3();
  const rayDir = new THREE.Vector3(0, -1, 0);

  function surfaceY(x, z) {
    let y = heightAt(x, z);
    if (targets.length > 0) {
      rayOrigin.set(x, 60, z);
      raycaster.set(rayOrigin, rayDir);
      const hits = raycaster.intersectObjects(targets, false);
      if (hits.length > 0 && hits[0].point.y > y) {
        y = hits[0].point.y;
      }
    }
    return y;
  }

  const clumps = [];
  let totalBlades = 0;
  let totalMats = 0;

  for (const zone of PLACEMENT_ZONES) {
    const type = CLUMP_TYPES[zone.type];
    const scale = zone.hScale ?? 1;
    const baseHMin = (zone.hMin ?? type.hMin) * scale;
    const baseHMax = (zone.hMax ?? type.hMax) * scale;

    let clusterCenters = null;
    if (zone.clusters) {
      clusterCenters = [];
      for (let c = 0; c < zone.clusters; c++) {
        clusterCenters.push({
          x: randRange(rand, zone.xMin, zone.xMax),
          z: randRange(rand, zone.zMin, zone.zMax),
        });
      }
    }

    for (let i = 0; i < zone.clumps; i++) {
      let rx;
      let rz;
      if (clusterCenters) {
        const center = clusterCenters[Math.floor(rand() * clusterCenters.length)];
        const spread = zone.spread ?? 0;
        rx = THREE.MathUtils.clamp(center.x + randRange(rand, -spread, spread), zone.xMin, zone.xMax);
        rz = THREE.MathUtils.clamp(center.z + randRange(rand, -spread, spread), zone.zMin, zone.zMax);
      } else {
        rx = randRange(rand, zone.xMin, zone.xMax);
        rz = randRange(rand, zone.zMin, zone.zMax);
      }

      let cx = rx;
      let cz = rz;
      let yc = Infinity;

      if (zone.hollows) {
        for (let c = 0; c < 6; c++) {
          const dist = Math.sqrt(rand()) * 1.3;
          const ang = rand() * Math.PI * 2;
          const tx = rx + Math.cos(ang) * dist;
          const tz = rz + Math.sin(ang) * dist;
          if (!isAllowed(tx, tz)) continue;
          const ty = surfaceY(tx, tz);
          if (ty < yc) {
            yc = ty;
            cx = tx;
            cz = tz;
          }
        }
        if (yc === Infinity) continue;
      } else {
        if (!isAllowed(cx, cz)) continue;
        yc = surfaceY(cx, cz);
      }

      if (zone.sightlineGuard && yc + 0.6 > 11.9 - 0.078 * cz) {
        continue;
      }

      const clumpHScale = zone.type === 'tuft' ? randRange(rand, 0.6, 1.25) : 1;
      const hMin = baseHMin * clumpHScale;
      const hMax = baseHMax * clumpHScale;
      const matRadius = zone.mat ? randRange(rand, zone.mat[0], zone.mat[1]) : 0;

      clumps.push({ cx, cz, yc, type, hMin, hMax, matRadius });
      totalBlades += type.count;
      if (matRadius > 0) totalMats++;
    }
  }

  const positions = new Float32Array(totalBlades * 5 * 3);
  const normals = new Float32Array(totalBlades * 5 * 3);
  const colors = new Float32Array(totalBlades * 5 * 3);
  const indices = new Uint32Array(totalBlades * 3 * 3);

  const matVertsPerClump = 1 + MAT_SEGMENTS * 2;
  const matTrisPerClump = MAT_SEGMENTS * 3;
  const matPositions = new Float32Array(totalMats * matVertsPerClump * 3);
  const matNormals = new Float32Array(totalMats * matVertsPerClump * 3);
  const matColors = new Float32Array(totalMats * matVertsPerClump * 4);
  const matIndices = new Uint32Array(totalMats * matTrisPerClump * 3);

  const matNLen = Math.hypot(0, 1, 0.3);
  const matNx = 0;
  const matNy = 1 / matNLen;
  const matNz = 0.3 / matNLen;
  const matColor = new THREE.Color();

  let vCursor = 0;
  let iCursor = 0;
  let mVCursor = 0;
  let mICursor = 0;

  for (const clump of clumps) {
    const { cx, cz, yc, type, hMin, hMax, matRadius } = clump;
    const centerBaseY = heightAt(cx, cz);
    const { baseColor, tipColor, radius, count, wMin, wMax } = type;
    const mr = 0.5 * (baseColor.r + tipColor.r);
    const mg = 0.5 * (baseColor.g + tipColor.g);
    const mb = 0.5 * (baseColor.b + tipColor.b);

    if (matRadius > 0) {
      const yOffset = yc - centerBaseY;
      matColor.copy(MAT_COLOR_A).lerp(MAT_COLOR_B, rand());
      const cr = matColor.r;
      const cg = matColor.g;
      const cb = matColor.b;
      const rr = cr * 0.9;
      const rg = cg * 0.9;
      const rb = cb * 0.9;

      const cIdx = mVCursor;
      const innerStart = cIdx + 1;
      const outerStart = cIdx + 1 + MAT_SEGMENTS;

      let mp = cIdx * 3;
      let mc = cIdx * 4;
      matPositions[mp] = cx;
      matPositions[mp + 1] = yc + 0.25;
      matPositions[mp + 2] = cz;
      matNormals[mp] = matNx;
      matNormals[mp + 1] = matNy;
      matNormals[mp + 2] = matNz;
      matColors[mc] = cr;
      matColors[mc + 1] = cg;
      matColors[mc + 2] = cb;
      matColors[mc + 3] = 0.9;

      for (let s = 0; s < MAT_SEGMENTS; s++) {
        const ang = (s * Math.PI * 2) / MAT_SEGMENTS;
        const cosA = Math.cos(ang);
        const sinA = Math.sin(ang);
        const rad = matRadius * randRange(rand, 0.75, 1.25);

        const ivIdx = innerStart + s;
        const ivx = cx + cosA * (0.55 * rad);
        const ivz = cz + sinA * (0.55 * rad);
        const ivy = heightAt(ivx, ivz) + yOffset + 0.12;
        mp = ivIdx * 3;
        mc = ivIdx * 4;
        matPositions[mp] = ivx;
        matPositions[mp + 1] = ivy;
        matPositions[mp + 2] = ivz;
        matNormals[mp] = matNx;
        matNormals[mp + 1] = matNy;
        matNormals[mp + 2] = matNz;
        matColors[mc] = rr;
        matColors[mc + 1] = rg;
        matColors[mc + 2] = rb;
        matColors[mc + 3] = 0.9;

        const ovIdx = outerStart + s;
        const ovx = cx + cosA * rad;
        const ovz = cz + sinA * rad;
        const ovy = heightAt(ovx, ovz) + yOffset - 0.05;
        mp = ovIdx * 3;
        mc = ovIdx * 4;
        matPositions[mp] = ovx;
        matPositions[mp + 1] = ovy;
        matPositions[mp + 2] = ovz;
        matNormals[mp] = matNx;
        matNormals[mp + 1] = matNy;
        matNormals[mp + 2] = matNz;
        matColors[mc] = rr;
        matColors[mc + 1] = rg;
        matColors[mc + 2] = rb;
        matColors[mc + 3] = 0.0;
      }

      mVCursor += matVertsPerClump;

      for (let s = 0; s < MAT_SEGMENTS; s++) {
        const next = (s + 1) % MAT_SEGMENTS;
        const i0 = innerStart + s;
        const i1 = innerStart + next;
        const o0 = outerStart + s;
        const o1 = outerStart + next;

        matIndices[mICursor++] = cIdx;
        matIndices[mICursor++] = i1;
        matIndices[mICursor++] = i0;

        matIndices[mICursor++] = i0;
        matIndices[mICursor++] = i1;
        matIndices[mICursor++] = o1;

        matIndices[mICursor++] = i0;
        matIndices[mICursor++] = o1;
        matIndices[mICursor++] = o0;
      }
    }

    const scatterRadius = matRadius > 0 ? 0.7 * matRadius : radius;

    for (let b = 0; b < count; b++) {
      const dist = Math.sqrt(rand()) * scatterRadius;
      const ang = rand() * Math.PI * 2;
      const bx = cx + Math.cos(ang) * dist;
      const bz = cz + Math.sin(ang) * dist;
      const dy = THREE.MathUtils.clamp(heightAt(bx, bz) - centerBaseY, -0.3, 0.3);
      const ry = yc + dy - 0.12;

      const h = randRange(rand, hMin, hMax);
      const w = randRange(rand, wMin, wMax);
      const leanAng = rand() * Math.PI * 2;
      const lx = Math.cos(leanAng);
      const lz = Math.sin(leanAng);
      const k = randRange(rand, 0.15, 0.45);
      const a = randRange(rand, -0.7, 0.7);
      const ax = Math.cos(a);
      const az = Math.sin(a);

      const hw0 = w * 0.5;
      const hw1 = w * 0.3;

      const c1x = bx + lx * k * h * 0.25;
      const c1y = ry + h * 0.5;
      const c1z = bz + lz * k * h * 0.25;

      const c2x = bx + lx * k * h;
      const c2y = ry + h;
      const c2z = bz + lz * k * h;

      let nx = 0.3 * lx;
      let ny = 1.0;
      let nz = 0.3 * lz + 0.3;
      const nLen = Math.hypot(nx, ny, nz);
      nx /= nLen;
      ny /= nLen;
      nz /= nLen;

      const bright = randRange(rand, 0.8, 1.15);
      const br = baseColor.r * bright;
      const bg = baseColor.g * bright;
      const bb = baseColor.b * bright;
      const midR = mr * bright;
      const midG = mg * bright;
      const midB = mb * bright;
      const tr = tipColor.r * bright;
      const tg = tipColor.g * bright;
      const tb = tipColor.b * bright;

      const v0 = vCursor;
      let p = v0 * 3;

      // v0: base left
      positions[p] = bx - ax * hw0;
      positions[p + 1] = ry;
      positions[p + 2] = bz - az * hw0;
      normals[p] = nx; normals[p + 1] = ny; normals[p + 2] = nz;
      colors[p] = br; colors[p + 1] = bg; colors[p + 2] = bb;

      // v1: base right
      p += 3;
      positions[p] = bx + ax * hw0;
      positions[p + 1] = ry;
      positions[p + 2] = bz + az * hw0;
      normals[p] = nx; normals[p + 1] = ny; normals[p + 2] = nz;
      colors[p] = br; colors[p + 1] = bg; colors[p + 2] = bb;

      // v2: mid left
      p += 3;
      positions[p] = c1x - ax * hw1;
      positions[p + 1] = c1y;
      positions[p + 2] = c1z - az * hw1;
      normals[p] = nx; normals[p + 1] = ny; normals[p + 2] = nz;
      colors[p] = midR; colors[p + 1] = midG; colors[p + 2] = midB;

      // v3: mid right
      p += 3;
      positions[p] = c1x + ax * hw1;
      positions[p + 1] = c1y;
      positions[p + 2] = c1z + az * hw1;
      normals[p] = nx; normals[p + 1] = ny; normals[p + 2] = nz;
      colors[p] = midR; colors[p + 1] = midG; colors[p + 2] = midB;

      // v4: tip
      p += 3;
      positions[p] = c2x;
      positions[p + 1] = c2y;
      positions[p + 2] = c2z;
      normals[p] = nx; normals[p + 1] = ny; normals[p + 2] = nz;
      colors[p] = tr; colors[p + 1] = tg; colors[p + 2] = tb;

      indices[iCursor++] = v0;
      indices[iCursor++] = v0 + 1;
      indices[iCursor++] = v0 + 3;
      indices[iCursor++] = v0;
      indices[iCursor++] = v0 + 3;
      indices[iCursor++] = v0 + 2;
      indices[iCursor++] = v0 + 2;
      indices[iCursor++] = v0 + 3;
      indices[iCursor++] = v0 + 4;

      vCursor += 5;
    }
  }

  const material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    side: THREE.DoubleSide,
    roughness: 1.0,
    metalness: 0,
  });

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.computeBoundingSphere();

  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'vegetation';
  mesh.castShadow = false;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  ctx.scene.add(mesh);

  if (totalMats > 0) {
    const matMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      roughness: 1.0,
      metalness: 0,
    });

    const matGeometry = new THREE.BufferGeometry();
    matGeometry.setAttribute('position', new THREE.BufferAttribute(matPositions, 3));
    matGeometry.setAttribute('normal', new THREE.BufferAttribute(matNormals, 3));
    matGeometry.setAttribute('color', new THREE.BufferAttribute(matColors, 4));
    matGeometry.setIndex(new THREE.BufferAttribute(matIndices, 1));
    matGeometry.computeBoundingSphere();

    const matMesh = new THREE.Mesh(matGeometry, matMaterial);
    matMesh.name = 'vegetation_mats';
    matMesh.renderOrder = 2;
    matMesh.castShadow = false;
    matMesh.receiveShadow = true;
    matMesh.frustumCulled = false;
    ctx.scene.add(matMesh);
  }
}
