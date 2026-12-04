import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { heightAt, mixAt, zoneAt, LANDMARKS } from './terrain.js';
import { applyCamera, FOV } from './camera.js';

const RIDGE_SLAB_COUNT = 28;
const OUTCROP_SLAB_COUNT = 0;
const OUTCROP_BOULDER_COUNT = 24;
const LOOSE_BOULDER_COUNT = 3;
const GRID_STEP = 2;
const MAX_RIDGE_DIST = 120;
const SEED = 20250317;

const ASSET_PATHS = {
  rockFace01: 'assets/models/rock_face_01/rock_face_01_2k.gltf',
  mossBoulders: 'assets/models/rock_moss_set_02/rock_moss_set_02_1k.gltf',
};

const RIDGE_SLAB_PALETTE = ['#c6bda9', '#bdb5a4', '#b3ad9f', '#c9bea6'].map(
  (hex) => new THREE.Color(hex)
);
const BOULDER_COLOR_LIGHT = new THREE.Color('#ffffff');
const BOULDER_COLOR_DARK = new THREE.Color('#dcdfe4');

const UP = new THREE.Vector3(0, 1, 0);
const RIGHT = new THREE.Vector3(1, 0, 0);
const _v0 = new THREE.Vector3();
const _v1 = new THREE.Vector3();
const _v2 = new THREE.Vector3();

function makeRng(seed) {
  let a = seed >>> 0;
  return function rng() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randRange(rng, min, max) {
  return min + (max - min) * rng();
}

function shuffleInPlace(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

function makeCamAt(t) {
  const cam = new THREE.PerspectiveCamera(FOV, 16 / 9, 0.1, 12000);
  applyCamera(cam, t);
  cam.updateProjectionMatrix();
  return cam;
}

function projectPoint(cam, x, y, z) {
  _v0.set(x, y, z);
  _v1.copy(_v0).applyMatrix4(cam.matrixWorldInverse);
  if (_v1.z >= -cam.near) return null;
  const dist = _v1.length();
  _v2.copy(_v0).project(cam);
  return { ndcX: _v2.x, ndcY: _v2.y, dist };
}

function isUnoccluded(cam, x, y, z) {
  const cx = cam.position.x;
  const cy = cam.position.y;
  const cz = cam.position.z;
  const ty = y + 0.8;
  const steps = [0.25, 0.4, 0.55, 0.7, 0.82, 0.92];
  for (let i = 0; i < steps.length; i++) {
    const f = steps[i];
    const sx = cx + (x - cx) * f;
    const sy = cy + (ty - cy) * f;
    const sz = cz + (z - cz) * f;
    if (heightAt(sx, sz) > sy + 0.4) return false;
  }
  return true;
}

function terrainNormal(x, z, step = 6) {
  const dhdx = (heightAt(x + step, z) - heightAt(x - step, z)) / (2 * step);
  const dhdz = (heightAt(x, z + step) - heightAt(x, z - step)) / (2 * step);
  return new THREE.Vector3(-dhdx, 1, -dhdz).normalize();
}

function prepareRockFace(gltf) {
  gltf.scene.updateMatrixWorld(true);
  let targetMesh = null;
  let maxVerts = -1;
  gltf.scene.traverse((obj) => {
    if (obj.isMesh && obj.geometry && obj.geometry.attributes.position) {
      const count = obj.geometry.attributes.position.count;
      if (count > maxVerts) {
        maxVerts = count;
        targetMesh = obj;
      }
    }
  });

  const geometry = targetMesh.geometry.clone();
  geometry.applyMatrix4(targetMesh.matrixWorld);

  const pos = geometry.attributes.position;
  const index = geometry.index;
  const centroid = new THREE.Vector3();
  for (let i = 0; i < pos.count; i++) {
    centroid.x += pos.getX(i);
    centroid.y += pos.getY(i);
    centroid.z += pos.getZ(i);
  }
  centroid.divideScalar(Math.max(pos.count, 1));

  const normalSum = new THREE.Vector3();
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();
  const c = new THREE.Vector3();
  const e1 = new THREE.Vector3();
  const e2 = new THREE.Vector3();
  const cross = new THREE.Vector3();
  const triCount = Math.floor((index ? index.count : pos.count) / 3);
  for (let t = 0; t < triCount; t++) {
    const i0 = index ? index.getX(t * 3) : t * 3;
    const i1 = index ? index.getX(t * 3 + 1) : t * 3 + 1;
    const i2 = index ? index.getX(t * 3 + 2) : t * 3 + 2;
    a.fromBufferAttribute(pos, i0);
    b.fromBufferAttribute(pos, i1);
    c.fromBufferAttribute(pos, i2);
    e1.subVectors(b, a);
    e2.subVectors(c, a);
    cross.crossVectors(e1, e2);
    normalSum.add(cross);
  }
  const N = normalSum.lengthSq() > 1e-10 ? normalSum.normalize() : UP.clone();

  const ref = Math.abs(N.y) < 0.9 ? UP : RIGHT;
  const U = new THREE.Vector3().crossVectors(ref, N).normalize();
  const V = new THREE.Vector3().crossVectors(N, U).normalize();

  let covUU = 0;
  let covUV = 0;
  let covVV = 0;
  for (let i = 0; i < pos.count; i++) {
    const dx = pos.getX(i) - centroid.x;
    const dy = pos.getY(i) - centroid.y;
    const dz = pos.getZ(i) - centroid.z;
    const u = dx * U.x + dy * U.y + dz * U.z;
    const v = dx * V.x + dy * V.y + dz * V.z;
    covUU += u * u;
    covUV += u * v;
    covVV += v * v;
  }
  const theta = 0.5 * Math.atan2(2 * covUV, covUU - covVV);
  const L = new THREE.Vector3()
    .addScaledVector(U, Math.cos(theta))
    .addScaledVector(V, Math.sin(theta))
    .normalize();
  const Z = new THREE.Vector3().crossVectors(L, N).normalize();

  geometry.translate(-centroid.x, -centroid.y, -centroid.z);
  const rotMat = new THREE.Matrix4().set(
    L.x, L.y, L.z, 0,
    N.x, N.y, N.z, 0,
    Z.x, Z.y, Z.z, 0,
    0, 0, 0, 1
  );
  geometry.applyMatrix4(rotMat);
  geometry.computeBoundingBox();

  const size = geometry.boundingBox.getSize(new THREE.Vector3());
  if (size.z > size.x) {
    geometry.rotateY(Math.PI * 0.5);
    geometry.computeBoundingBox();
    geometry.boundingBox.getSize(size);
  }
  geometry.computeBoundingSphere();

  const material = targetMesh.material.clone();
  material.color.set('#f0ece4');
  material.envMapIntensity = 0.8;
  if (material.normalScale) {
    material.normalScale = material.normalScale.clone().multiplyScalar(1.5);
  }
  if (material.aoMap) {
    material.aoMapIntensity = 0.5;
  }
  material.customProgramCacheKey = () => 'rock-slab-strata-v1';
  material.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vRockW;')
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
vec4 rkWp = vec4(transformed, 1.0);
#ifdef USE_INSTANCING
rkWp = instanceMatrix * rkWp;
#endif
rkWp = modelMatrix * rkWp;
vRockW = rkWp.xyz;`
      );
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vRockW;')
      .replace(
        '#include <map_fragment>',
        `#include <map_fragment>
float rkL = dot(diffuseColor.rgb, vec3(0.299, 0.587, 0.114));
diffuseColor.rgb = mix(vec3(rkL), diffuseColor.rgb, 0.35);
diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.55, 0.53, 0.49), 0.30);
float rkQ = vRockW.y + 0.30 * vRockW.x + 0.22 * sin(vRockW.x * 0.37 + vRockW.z * 0.23) + 0.10 * sin(vRockW.z * 1.1 + vRockW.x * 0.6);
float rkFade = 1.0 - smoothstep(95.0, 135.0, distance(vRockW, cameraPosition));
float rkQf = rkQ / 0.5;
float rkWf = max(fwidth(rkQf), 1e-4);
float rkFf = fract(rkQf);
float rkMask = 0.55 + 0.45 * sin(vRockW.x * 0.9 + floor(rkQf) * 2.4);
float rkFine = (1.0 - smoothstep(0.07, 0.07 + rkWf, abs(rkFf - 0.5))) * rkMask * (1.0 - smoothstep(0.25, 0.6, rkWf));
float rkLitF = smoothstep(0.57, 0.62, rkFf) * (1.0 - smoothstep(0.70, 0.88, rkFf));
float rkQc = rkQ / 2.0 + 0.13;
float rkWc = max(fwidth(rkQc), 1e-4);
float rkFc = fract(rkQc);
float rkCoarse = 1.0 - smoothstep(0.04, 0.04 + rkWc, abs(rkFc - 0.5));
float rkLitC = smoothstep(0.54, 0.57, rkFc) * (1.0 - smoothstep(0.62, 0.72, rkFc));
float rkQj = (0.9 * vRockW.x - 0.45 * vRockW.z + 0.8 * sin(vRockW.z * 0.31)) / 4.5;
float rkWj = max(fwidth(rkQj), 1e-4);
float rkJoint = (1.0 - smoothstep(0.012, 0.012 + rkWj, abs(fract(rkQj) - 0.5))) * step(0.0, sin(rkQ * 1.7 + floor(rkQj) * 3.1));
diffuseColor.rgb *= 1.0 - 0.38 * rkFine * rkFade;
diffuseColor.rgb *= 1.0 + 0.10 * rkLitF * rkFade;
diffuseColor.rgb *= 1.0 - 0.55 * rkCoarse * rkFade;
diffuseColor.rgb *= 1.0 + 0.14 * rkLitC * rkFade;
diffuseColor.rgb *= 1.0 - 0.30 * rkJoint * rkFade;`
      );
  };

  return {
    geometry,
    material,
    lenX: size.x,
    lenZ: size.z,
    minY: geometry.boundingBox.min.y,
    maxY: geometry.boundingBox.max.y,
  };
}

function prepareBoulders(gltf) {
  gltf.scene.updateMatrixWorld(true);
  const meshes = [];
  gltf.scene.traverse((obj) => {
    if (obj.isMesh && obj.geometry && obj.geometry.attributes.position) {
      meshes.push(obj);
    }
  });
  const indexCount = (m) =>
    m.geometry.index ? m.geometry.index.count : m.geometry.attributes.position.count;
  meshes.sort((a, b) => indexCount(a) - indexCount(b) || a.name.localeCompare(b.name));
  const selected = meshes.slice(0, 3);

  const clonedMaterials = new Map();
  return selected.map((mesh) => {
    const geometry = mesh.geometry.clone();
    geometry.applyMatrix4(mesh.matrixWorld);
    geometry.computeBoundingBox();
    const box = geometry.boundingBox;
    const cx = (box.min.x + box.max.x) * 0.5;
    const cz = (box.min.z + box.max.z) * 0.5;
    geometry.translate(-cx, -box.min.y, -cz);
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
    const size = geometry.boundingBox.getSize(new THREE.Vector3());

    let material = clonedMaterials.get(mesh.material);
    if (!material) {
      material = mesh.material.clone();
      material.color.set('#eef0f4');
      material.envMapIntensity = 0.8;
      material.customProgramCacheKey = () => 'rock-boulder-desat-v1';
      material.onBeforeCompile = (shader) => {
        shader.fragmentShader = shader.fragmentShader.replace(
          '#include <map_fragment>',
          `#include <map_fragment>
float rkL = dot(diffuseColor.rgb, vec3(0.299, 0.587, 0.114));
diffuseColor.rgb = mix(vec3(rkL), diffuseColor.rgb, 0.35);`
        );
      };
      clonedMaterials.set(mesh.material, material);
    }

    return {
      geometry,
      material,
      radius: 0.5 * Math.hypot(size.x, size.z),
      height: size.y,
    };
  });
}

function collectRidgeCandidates(pathCams) {
  const candidates = [];
  for (let x = -60; x <= 96; x += GRID_STEP) {
    for (let z = -84; z <= 8; z += GRID_STEP) {
      const zone = zoneAt(x, z);
      const onRidge = zone === 'rock' || zone === 'ledge' || (x > 8 && z < -2 && zone !== 'knoll');
      if (!onRidge) continue;
      if (mixAt(x, z).rock < 0.3) continue;

      const y = heightAt(x, z);
      let visible = false;
      for (let i = 0; i < pathCams.length; i++) {
        const cam = pathCams[i];
        const proj = projectPoint(cam, x, y, z);
        if (!proj) continue;
        if (Math.abs(proj.ndcX) < 1.15 && Math.abs(proj.ndcY) < 1.15 && proj.dist < MAX_RIDGE_DIST) {
          if (isUnoccluded(cam, x, y, z)) {
            visible = true;
            break;
          }
        }
      }
      if (visible) {
        candidates.push({ x, y, z });
      }
    }
  }
  return candidates;
}

function samplePoissonCenters(candidates, count, area, rng) {
  const shuffled = shuffleInPlace(candidates.slice(), rng);
  let minDist = 0.8 * Math.sqrt(area / count);
  let picked = [];

  while (minDist >= 0.25) {
    const minDistSq = minDist * minDist;
    picked = [];
    for (let i = 0; i < shuffled.length; i++) {
      const c = shuffled[i];
      let ok = true;
      for (let j = 0; j < picked.length; j++) {
        const dx = c.x - picked[j].x;
        const dz = c.z - picked[j].z;
        if (dx * dx + dz * dz < minDistSq) {
          ok = false;
          break;
        }
      }
      if (ok) {
        picked.push(c);
        if (picked.length >= count) break;
      }
    }
    if (picked.length >= count) break;
    minDist *= 0.8;
  }

  picked.sort((a, b) => a.x - b.x || a.z - b.z);
  return picked.slice(0, count);
}

function makeSlabMatrix(x, z, baseScale, face, thickness, embedFrac, rng, flipHalf, fixedRatio) {
  const n = terrainNormal(x, z, 6);
  const xAxis = new THREE.Vector3().crossVectors(n, UP);
  if (xAxis.lengthSq() < 1e-6) {
    xAxis.set(1, 0, 0).addScaledVector(n, -n.x);
  }
  xAxis.normalize();

  let twist = randRange(rng, -10, 10) * THREE.MathUtils.DEG2RAD;
  if (flipHalf) twist += Math.PI;
  xAxis.applyAxisAngle(n, twist).normalize();

  const zAxis = new THREE.Vector3().crossVectors(xAxis, n).normalize();
  const rotMat = new THREE.Matrix4().makeBasis(xAxis, n, zAxis);
  const quat = new THREE.Quaternion().setFromRotationMatrix(rotMat);

  const r1 = fixedRatio ? fixedRatio[0] : randRange(rng, 0.85, 1.2);
  const r2 = fixedRatio ? fixedRatio[1] : randRange(rng, 0.85, 1.2);
  const spanY = Math.max(face.maxY - face.minY, 1e-4);
  const ky = thickness / spanY;
  const scale = new THREE.Vector3(baseScale * r1, ky, baseScale * r2);

  const pos = new THREE.Vector3(x, heightAt(x, z), z).addScaledVector(
    n,
    -ky * (face.minY + embedFrac * spanY)
  );
  return new THREE.Matrix4().compose(pos, quat, scale);
}

function findKnollBounds() {
  let sumX = 0;
  let sumZ = 0;
  let count = 0;
  for (let x = -22; x <= 2; x += 0.5) {
    for (let z = 0; z <= 20; z += 0.5) {
      if (zoneAt(x, z) !== 'knoll') continue;
      sumX += x;
      sumZ += z;
      count++;
    }
  }
  return {
    cx: sumX / Math.max(count, 1),
    cz: sumZ / Math.max(count, 1),
  };
}

function isHiddenAtT0(cam0, x, topY, z) {
  const proj = projectPoint(cam0, x, topY, z);
  return !proj || proj.ndcY < -1.03 || proj.ndcX < -1.04 || proj.ndcX > 1.04;
}

function placeOutcropBoulders(knoll, boulders, matricesByBoulder, colorsByBoulder, cam0, cam12, cam17, rng) {
  let ox = knoll.cx;
  let oz = knoll.cz;
  for (let shift = 0; shift < 8; shift++) {
    if (isHiddenAtT0(cam0, ox, heightAt(ox, oz) + 0.4, oz)) break;
    oz += 0.5;
  }

  const placed = [];
  const quat = new THREE.Quaternion();
  const tiltQ = new THREE.Quaternion();
  const yawQ = new THREE.Quaternion();
  const tiltAxis = new THREE.Vector3();
  const pos = new THREE.Vector3();
  const scale = new THREE.Vector3();
  const rx = 6.5;
  const rz = 4.5;
  const minSpacing = 0.9;

  for (let i = 0; i < OUTCROP_BOULDER_COUNT; i++) {
    const bIdx = i % boulders.length;
    const b = boulders[bIdx];
    const uScale = randRange(rng, 0.5, 1.1);
    const sx = uScale * randRange(rng, 0.8, 1.3);
    const sz = uScale * randRange(rng, 0.8, 1.3);
    const effR = b.radius * Math.max(sx, sz);

    let tiltAngle = randRange(rng, 0, 12) * THREE.MathUtils.DEG2RAD;
    if (effR * Math.sin(tiltAngle) > 0.2) {
      tiltAngle = Math.asin(Math.min(0.2 / Math.max(effR, 1e-4), 1));
    }
    const tiltLift = effR * Math.sin(tiltAngle);
    const maxSy = ((0.4 - tiltLift) / 0.45) / Math.max(b.height, 1e-4);
    const sy = Math.min(uScale * randRange(rng, 0.35, 0.55), maxSy);
    const scaledH = b.height * sy;
    const isInner = i < OUTCROP_BOULDER_COUNT / 2;

    let chosen = null;
    for (let attempt = 0; attempt < 300; attempt++) {
      let r = Math.sqrt(rng());
      if (isInner) r = r * r;
      const angle = randRange(rng, 0, Math.PI * 2);
      const bx = ox + Math.cos(angle) * rx * r;
      const bz = oz + Math.sin(angle) * rz * r;
      const baseY = heightAt(bx, bz) - 0.55 * scaledH;
      const topY = baseY + scaledH + tiltLift;

      if (!isHiddenAtT0(cam0, bx, topY, bz)) continue;
      if (!isHiddenAtT0(cam0, bx, topY, bz - effR)) continue;
      if (!isHiddenAtT0(cam0, bx - effR * 0.7, topY, bz - effR * 0.7)) continue;
      if (!isHiddenAtT0(cam0, bx + effR * 0.7, topY, bz - effR * 0.7)) continue;

      const p12 = projectPoint(cam12, bx, baseY + 0.5 * scaledH, bz);
      const p17 = projectPoint(cam17, bx, baseY + 0.5 * scaledH, bz);
      const inBL12 = p12 && p12.ndcX > -1.08 && p12.ndcX < -0.05 && p12.ndcY > -1.06 && p12.ndcY < -0.3;
      const inBL17 = p17 && p17.ndcX > -1.08 && p17.ndcX < -0.05 && p17.ndcY > -1.06 && p17.ndcY < -0.3;
      if (!inBL12 && !inBL17) continue;

      let tooClose = false;
      for (let j = 0; j < placed.length; j++) {
        if (Math.hypot(bx - placed[j].x, bz - placed[j].z) < minSpacing) {
          tooClose = true;
          break;
        }
      }
      if (tooClose) continue;

      chosen = { x: bx, y: baseY, z: bz };
      break;
    }

    if (!chosen) {
      const bx = ox + randRange(rng, -3.5, 3.0);
      let bz = oz + randRange(rng, 0.0, 3.5);
      for (let s = 0; s < 16; s++) {
        const bY = heightAt(bx, bz) - 0.55 * scaledH;
        const tY = bY + scaledH + tiltLift;
        if (isHiddenAtT0(cam0, bx, tY, bz) && isHiddenAtT0(cam0, bx, tY, bz - effR)) {
          chosen = { x: bx, y: bY, z: bz };
          break;
        }
        bz += 0.5;
      }
      if (!chosen) {
        chosen = { x: bx, y: heightAt(bx, bz) - 0.55 * scaledH, z: bz };
      }
    }

    placed.push(chosen);
    const tiltAxisAngle = randRange(rng, 0, Math.PI * 2);
    tiltAxis.set(Math.cos(tiltAxisAngle), 0, Math.sin(tiltAxisAngle));
    tiltQ.setFromAxisAngle(tiltAxis, tiltAngle);
    yawQ.setFromAxisAngle(UP, randRange(rng, 0, Math.PI * 2));
    quat.copy(tiltQ).multiply(yawQ);
    pos.set(chosen.x, chosen.y, chosen.z);
    scale.set(sx, sy, sz);
    matricesByBoulder[bIdx].push(new THREE.Matrix4().compose(pos, quat, scale));
    colorsByBoulder[bIdx].push(
      new THREE.Color().copy(BOULDER_COLOR_DARK).lerp(BOULDER_COLOR_LIGHT, rng())
    );
  }
}

function placeLooseBoulders(boulders, matricesByBoulder, colorsByBoulder, cam8, rng) {
  const avoid = [LANDMARKS.tallSnag, LANDMARKS.stump, LANDMARKS.snagA, LANDMARKS.snagB];
  const candidates = [];

  for (let x = -16; x <= 20; x += 1) {
    for (let z = -12; z <= 10; z += 1) {
      const zone = zoneAt(x, z);
      if (zone !== 'ground' && zone !== 'brush') continue;
      if (mixAt(x, z).rock >= 0.4) continue;

      let nearLandmark = false;
      for (let i = 0; i < avoid.length; i++) {
        if (Math.hypot(x - avoid[i].x, z - avoid[i].z) < 2.6) {
          nearLandmark = true;
          break;
        }
      }
      if (nearLandmark) continue;

      const y = heightAt(x, z);
      const proj = projectPoint(cam8, x, y + 0.5, z);
      if (!proj) continue;
      if (Math.abs(proj.ndcX) < 0.85 && proj.ndcY > -0.82 && proj.ndcY < -0.15 && proj.dist > 14 && proj.dist < 42) {
        candidates.push({ x, y, z });
      }
    }
  }

  shuffleInPlace(candidates, rng);
  const chosen = [];
  for (let i = 0; i < candidates.length && chosen.length < LOOSE_BOULDER_COUNT; i++) {
    const c = candidates[i];
    let ok = true;
    for (let j = 0; j < chosen.length; j++) {
      if (Math.hypot(c.x - chosen[j].x, c.z - chosen[j].z) < 5.0) {
        ok = false;
        break;
      }
    }
    if (ok) chosen.push(c);
  }

  const quat = new THREE.Quaternion();
  const pos = new THREE.Vector3();
  const scale = new THREE.Vector3();

  for (let i = 0; i < chosen.length; i++) {
    const bIdx = (OUTCROP_BOULDER_COUNT + i) % boulders.length;
    const b = boulders[bIdx];
    const uScale = randRange(rng, 0.8, 1.4);
    const sx = uScale * randRange(rng, 0.9, 1.1);
    const sy = uScale * randRange(rng, 0.85, 1.05);
    const sz = uScale * randRange(rng, 0.9, 1.1);
    const baseY = heightAt(chosen[i].x, chosen[i].z) - 0.4 * (b.height * sy);

    quat.setFromAxisAngle(UP, randRange(rng, 0, Math.PI * 2));
    pos.set(chosen[i].x, baseY, chosen[i].z);
    scale.set(sx, sy, sz);
    matricesByBoulder[bIdx].push(new THREE.Matrix4().compose(pos, quat, scale));
    colorsByBoulder[bIdx].push(
      new THREE.Color().copy(BOULDER_COLOR_DARK).lerp(BOULDER_COLOR_LIGHT, rng())
    );
  }
}

function makeInstancedMesh(name, geometry, material, matrices, colors = null) {
  const inst = new THREE.InstancedMesh(geometry, material, matrices.length);
  inst.name = name;
  for (let i = 0; i < matrices.length; i++) {
    inst.setMatrixAt(i, matrices[i]);
    if (colors) inst.setColorAt(i, colors[i]);
  }
  inst.instanceMatrix.needsUpdate = true;
  if (colors && inst.instanceColor) inst.instanceColor.needsUpdate = true;
  inst.castShadow = true;
  inst.receiveShadow = true;
  inst.computeBoundingSphere();
  return inst;
}

export async function build(ctx) {
  const loader = new GLTFLoader();
  const [face01Gltf, bouldersGltf] = await Promise.all([
    loader.loadAsync(ASSET_PATHS.rockFace01),
    loader.loadAsync(ASSET_PATHS.mossBoulders),
  ]);

  const face01 = prepareRockFace(face01Gltf);
  const boulders = prepareBoulders(bouldersGltf);

  const rng = makeRng(SEED);
  const cam0 = makeCamAt(0);
  const cam8 = makeCamAt(8);
  const cam12 = makeCamAt(12);
  const cam17 = makeCamAt(17);

  const candidates = collectRidgeCandidates([cam0, cam8, cam17]);
  const area = candidates.length * GRID_STEP * GRID_STEP;
  const ridgeScale = THREE.MathUtils.clamp(
    Math.sqrt((1.5 * area) / RIDGE_SLAB_COUNT / (face01.lenX * face01.lenZ)),
    2.4,
    3.6
  );

  const centers = samplePoissonCenters(candidates, RIDGE_SLAB_COUNT, area, rng);
  const slabMatrices = [];
  const slabColors = [];

  for (let i = 0; i < centers.length; i++) {
    const c = centers[i];
    const thickness = randRange(rng, 1.3, 1.9);
    slabMatrices.push(
      makeSlabMatrix(c.x, c.z, ridgeScale, face01, thickness, 0.6, rng, i % 2 === 1)
    );
    slabColors.push(RIDGE_SLAB_PALETTE[Math.floor(rng() * RIDGE_SLAB_PALETTE.length)]);
  }

  const knoll = findKnollBounds();
  const matricesByBoulder = boulders.map(() => []);
  const colorsByBoulder = boulders.map(() => []);
  if (OUTCROP_SLAB_COUNT === 0) {
    placeOutcropBoulders(
      knoll,
      boulders,
      matricesByBoulder,
      colorsByBoulder,
      cam0,
      cam12,
      cam17,
      rng
    );
  }
  placeLooseBoulders(boulders, matricesByBoulder, colorsByBoulder, cam8, rng);

  const group = new THREE.Group();
  group.name = 'rocks';
  group.add(
    makeInstancedMesh('rockFace01', face01.geometry, face01.material, slabMatrices, slabColors)
  );

  for (let i = 0; i < boulders.length; i++) {
    if (matricesByBoulder[i].length > 0) {
      group.add(
        makeInstancedMesh(
          `boulders_${i}`,
          boulders[i].geometry,
          boulders[i].material,
          matricesByBoulder[i],
          colorsByBoulder[i]
        )
      );
    }
  }

  ctx.scene.add(group);
}
