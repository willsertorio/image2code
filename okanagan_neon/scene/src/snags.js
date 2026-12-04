import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { heightAt, LANDMARKS } from './terrain.js';

const DEG2RAD = THREE.MathUtils.DEG2RAD;
const clamp = THREE.MathUtils.clamp;
const UP = new THREE.Vector3(0, 1, 0);

const MODEL_PATHS = {
  trunk: 'assets/models/dead_quiver_trunk/dead_quiver_trunk_2k.gltf',
  stump: 'assets/models/tree_stump_01/tree_stump_01_2k.gltf',
  branches: 'assets/models/dry_branches_medium_01/dry_branches_medium_01_1k.gltf',
};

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

function setQuatFromUp(quat, dir) {
  if (dir.y < -0.999) {
    quat.setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI);
  } else {
    quat.setFromUnitVectors(UP, dir);
  }
}

function triangleCount(geo) {
  return geo.index ? geo.index.count / 3 : geo.attributes.position.count / 3;
}

function collectMeshes(root) {
  root.updateMatrixWorld(true);
  const meshes = [];
  root.traverse((obj) => {
    if (obj.isMesh && obj.geometry) {
      meshes.push(obj);
    }
  });
  return meshes;
}

function getBaseMaterial(mesh) {
  return Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
}

function prepareModelGeometry(mesh) {
  const geo = mesh.geometry.clone();
  geo.applyMatrix4(mesh.matrixWorld);
  geo.computeBoundingBox();
  const box = geo.boundingBox;
  const center = new THREE.Vector3();
  box.getCenter(center);
  geo.translate(-center.x, -box.min.y, -center.z);
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

function prepareTrunkGeometry(mesh) {
  const geo = prepareModelGeometry(mesh);
  const h = Math.max(geo.boundingBox.max.y - geo.boundingBox.min.y, 1e-5);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const y = clamp(pos.getY(i) / h, 0, 1);
    const taper = 1 - 0.35 * Math.pow(y, 1.5);
    const x = pos.getX(i) * taper + 0.05 * Math.sin(y * 3.1 + 0.6) * y;
    const z = pos.getZ(i) * taper + 0.035 * Math.sin(y * 2.3 + 1.9) * y;
    pos.setXYZ(i, x, y, z);
  }
  pos.needsUpdate = true;
  geo.computeVertexNormals();
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

function prepareBranchGeometry(mesh) {
  const geo = mesh.geometry.clone();
  geo.applyMatrix4(mesh.matrixWorld);
  geo.computeBoundingBox();
  const size = new THREE.Vector3();
  geo.boundingBox.getSize(size);

  if (size.x >= size.y && size.x >= size.z) {
    geo.rotateZ(Math.PI * 0.5);
  } else if (size.z >= size.y && size.z >= size.x) {
    geo.rotateX(-Math.PI * 0.5);
  }

  geo.computeBoundingBox();
  const box = geo.boundingBox;
  const h = Math.max(box.max.y - box.min.y, 1e-5);
  const cx = (box.min.x + box.max.x) * 0.5;
  const cz = (box.min.z + box.max.z) * 0.5;
  const pos = geo.attributes.position;

  let botR = 0;
  let botN = 0;
  let topR = 0;
  let topN = 0;
  for (let i = 0; i < pos.count; i++) {
    const fy = (pos.getY(i) - box.min.y) / h;
    const r = Math.hypot(pos.getX(i) - cx, pos.getZ(i) - cz);
    if (fy < 0.2) {
      botR += r;
      botN++;
    } else if (fy > 0.8) {
      topR += r;
      topN++;
    }
  }
  if (botN > 0 && topN > 0 && topR / topN > botR / botN) {
    geo.rotateX(Math.PI);
    geo.computeBoundingBox();
  }

  const b2 = geo.boundingBox;
  const h2 = Math.max(b2.max.y - b2.min.y, 1e-5);
  let baseX = 0;
  let baseZ = 0;
  let baseN = 0;
  for (let i = 0; i < pos.count; i++) {
    if (pos.getY(i) <= b2.min.y + 0.12 * h2) {
      baseX += pos.getX(i);
      baseZ += pos.getZ(i);
      baseN++;
    }
  }
  const center = new THREE.Vector3();
  b2.getCenter(center);
  const tx = baseN > 0 ? baseX / baseN : center.x;
  const tz = baseN > 0 ? baseZ / baseN : center.z;
  geo.translate(-tx, -b2.min.y, -tz);
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

function buildCheapSnagGeometry(rand, copyUv1) {
  const geo = new THREE.CylinderGeometry(0.35, 1, 1, 7, 5);
  geo.translate(0, 0.5, 0);

  const ampX = range(rand, 0.5, 1.4) * (rand() < 0.5 ? -1 : 1);
  const ampZ = range(rand, 0.4, 1.2) * (rand() < 0.5 ? -1 : 1);
  const freqX = range(rand, 1.0, 1.5) * Math.PI;
  const freqZ = range(rand, 1.0, 1.6) * Math.PI;
  const pos = geo.attributes.position;

  for (let i = 0; i < pos.count; i++) {
    const y = clamp(pos.getY(i), 0, 1);
    const env = Math.sin(Math.min(1, y * 1.5) * Math.PI * 0.5) * (1 - 0.15 * y);
    const ox = ampX * env * Math.sin(y * freqX);
    const oz = ampZ * env * Math.sin(y * freqZ);
    pos.setXYZ(i, pos.getX(i) + ox, y, pos.getZ(i) + oz);
  }
  pos.needsUpdate = true;
  if (copyUv1 && geo.attributes.uv) {
    geo.setAttribute('uv1', geo.attributes.uv.clone());
  }
  geo.computeVertexNormals();
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

function createTrunkMaterial(sourceMat) {
  const mat = sourceMat.clone();
  mat.metalness = 0;
  mat.customProgramCacheKey = () => 'deadwood-burn-v4';
  mat.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        '#include <common>\nattribute float aBurn;\nvarying float vBurn;\nvarying float vH;'
      )
      .replace(
        '#include <begin_vertex>',
        '#include <begin_vertex>\nvH = position.y;\nvBurn = aBurn;'
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        '#include <common>\nvarying float vBurn;\nvarying float vH;'
      )
      .replace(
        '#include <map_fragment>',
        `#include <map_fragment>
float dwL = dot(diffuseColor.rgb, vec3(0.299, 0.587, 0.114));
vec3 dwPale = mix(vec3(dwL), diffuseColor.rgb, 0.5) * mix(0.62, 1.12, smoothstep(0.25, 0.75, dwL)) + 0.03;
vec3 dwChar = vec3(0.0375, 0.03075, 0.02625) + 0.0825 * dwL * vec3(1.0, 0.88, 0.76);
dwChar *= mix(0.35, 1.0, step(0.55, vBurn));
float dwEdge = vH + 0.035 * sin(vH * 37.0 + vBurn * 50.0) + 0.12 * (dwL - 0.5);
float dwPaleW = smoothstep(vBurn - 0.05, vBurn + 0.05, dwEdge) * (1.0 - smoothstep(0.90, 0.99, vH));
diffuseColor.rgb = mix(dwChar, dwPale, dwPaleW);`
      )
      .replace(
        '#include <opaque_fragment>',
        'outgoingLight += diffuseColor.rgb * vec3(0.30, 0.25, 0.19) * dwPaleW;\n#include <opaque_fragment>'
      );
  };
  mat.needsUpdate = true;
  return mat;
}

function createHeroDepthMaterial() {
  const mat = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
  mat.customProgramCacheKey = () => 'deadwood-depth-v2';
  mat.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader.replace(
      '#include <begin_vertex>',
      '#include <begin_vertex>\n transformed.xz += normalize(vec3(normal.x, 0.0, normal.z) + 1e-5).xz * 0.02;'
    );
  };
  return mat;
}

function distToCameraSegmentXZ(x, z) {
  const ax = -5.5;
  const az = 17.1;
  const bx = 5.9;
  const bz = 30.1;
  const dx = bx - ax;
  const dz = bz - az;
  const t = clamp(((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz), 0, 1);
  return Math.hypot(x - (ax + dx * t), z - (az + dz * t));
}

function generateSnagPlacements(rand) {
  const { tallSnag, stump, snagA, snagB, faceTrunk } = LANDMARKS;

  const placedBases = [
    { x: tallSnag.x, z: tallSnag.z },
    { x: stump.x, z: stump.z },
    { x: snagA.x, z: snagA.z },
    { x: snagB.x, z: snagB.z },
    { x: faceTrunk.x, z: faceTrunk.z },
  ];

  const makeLandmarkRec = (lm, kind, burn) => {
    const leanDeg = lm.leanDeg || 0;
    return {
      kind,
      x: lm.x,
      z: lm.z,
      height: lm.height,
      leanRad: Math.abs(leanDeg) * DEG2RAD,
      leanAz: leanDeg >= 0 ? 0 : Math.PI,
      burn,
    };
  };

  const landmarkSnags = [
    makeLandmarkRec(tallSnag, 'tallSnag', 0.50),
    makeLandmarkRec(snagA, 'snagA', 1.5),
    makeLandmarkRec(snagB, 'snagB', 1.5),
    makeLandmarkRec(faceTrunk, 'faceTrunk', 0.7),
  ];

  function canPlace(x, z, clearAB) {
    if (z > 10) return false;
    if (z > -8 && x > -32 && x < 13) return false;
    if (clearAB) {
      if (Math.hypot(x - snagA.x, z - snagA.z) < 3.0) return false;
      if (Math.hypot(x - snagB.x, z - snagB.z) < 3.0) return false;
    }
    for (let i = 0; i < placedBases.length; i++) {
      const b = placedBases[i];
      if (Math.hypot(x - b.x, z - b.z) < 1.8) return false;
    }
    return true;
  }

  const regions = [
    { count: 44, xMin: -62, xMax: -9, zMin: -62, zMax: 4, hMin: 4, hMax: 10, maxLean: 14, clearAB: false },
    { count: 14, xMin: 4, xMax: 45, zMin: -14, zMax: 9, hMin: 3.5, hMax: 9, maxLean: 8, clearAB: true },
    { count: 30, xMin: -18, xMax: 70, zMin: -62, zMax: -16, hMin: 3, hMax: 8.5, maxLean: 18, clearAB: false },
    { count: 30, xMin: -70, xMax: 40, zMin: -95, zMax: -62, hMin: 5, hMax: 11, maxLean: 6, clearAB: false },
    { count: 20, xMin: -90, xMax: -48, zMin: -70, zMax: 0, hMin: 4, hMax: 9, maxLean: 10, clearAB: false },
  ];

  const scattered = [];
  for (let rIdx = 0; rIdx < regions.length; rIdx++) {
    const reg = regions[rIdx];
    for (let n = 0; n < reg.count; n++) {
      let px = 0;
      let pz = 0;
      let placed = false;
      for (let tries = 0; tries < 40; tries++) {
        px = range(rand, reg.xMin, reg.xMax);
        pz = range(rand, reg.zMin, reg.zMax);
        if (canPlace(px, pz, reg.clearAB)) {
          placed = true;
          break;
        }
      }
      if (!placed) continue;
      placedBases.push({ x: px, z: pz });

      scattered.push({
        kind: 'scattered',
        x: px,
        z: pz,
        height: range(rand, reg.hMin, reg.hMax),
        leanRad: range(rand, 0, reg.maxLean) * DEG2RAD,
        leanAz: range(rand, 0, Math.PI * 2),
        burn: null,
        camDist: distToCameraSegmentXZ(px, pz),
      });
    }
  }

  return { landmarkSnags, scattered };
}

function trunkAxisDir(snag, out) {
  const sinL = Math.sin(snag.leanRad);
  return out
    .set(sinL * Math.cos(snag.leanAz), Math.cos(snag.leanRad), sinL * Math.sin(snag.leanAz))
    .normalize();
}

function populateSnagInstances(mesh, snags, isHero, rand) {
  const count = snags.length;
  const burns = new Float32Array(count);
  const cWhite = new THREE.Color('#fff3e2');
  const cTintLow = new THREE.Color('#6e6963');
  const cTintHigh = new THREE.Color('#a39c93');
  const tmpCol = new THREE.Color();

  const pos = new THREE.Vector3();
  const scale = new THREE.Vector3();
  const axisDir = new THREE.Vector3();
  const qYaw = new THREE.Quaternion();
  const qLean = new THREE.Quaternion();
  const quat = new THREE.Quaternion();
  const mat4 = new THREE.Matrix4();

  for (let i = 0; i < count; i++) {
    const s = snags[i];
    const yaw = range(rand, 0, Math.PI * 2);
    qYaw.setFromAxisAngle(UP, yaw);
    trunkAxisDir(s, axisDir);
    setQuatFromUp(qLean, axisDir);
    quat.multiplyQuaternions(qLean, qYaw);

    let sxz;
    if (isHero) {
      if (s.kind === 'tallSnag') {
        sxz = 2.7;
      } else if (s.kind === 'faceTrunk') {
        sxz = 1.5;
      } else if (s.kind === 'snagA' || s.kind === 'snagB') {
        sxz = 2.0;
      } else {
        sxz = range(rand, 1.3, 1.9);
      }
    } else {
      sxz = range(rand, 0.10, 0.18);
    }

    pos.set(s.x, heightAt(s.x, s.z) - 0.3, s.z);
    scale.set(sxz, s.height, sxz);
    mat4.compose(pos, quat, scale);
    mesh.setMatrixAt(i, mat4);

    burns[i] = s.burn !== null ? s.burn : rand() < 0.88 ? 1.5 : range(rand, 0.6, 0.9);

    if (s.kind === 'tallSnag') {
      tmpCol.copy(cWhite);
    } else {
      tmpCol.copy(cTintLow).lerp(cTintHigh, rand());
    }
    mesh.setColorAt(i, tmpCol);
  }

  mesh.geometry.setAttribute('aBurn', new THREE.InstancedBufferAttribute(burns, 1));
  mesh.instanceMatrix.needsUpdate = true;
  if (mesh.instanceColor) {
    mesh.instanceColor.needsUpdate = true;
  }
  mesh.computeBoundingSphere();
}

function buildBranchStubsMesh(branchSrcMesh, heroSnags, rand) {
  const branchGeo = prepareBranchGeometry(branchSrcMesh);
  const branchMat = getBaseMaterial(branchSrcMesh).clone();
  branchMat.color.set('#4a433d');
  branchMat.metalness = 0;

  const placements = [];
  const addStubsFor = (snag, fracs) => {
    const baseYaw = range(rand, 0, Math.PI * 2);
    for (let i = 0; i < fracs.length && placements.length < 13; i++) {
      const yaw = baseYaw + (i * Math.PI * 2) / fracs.length + range(rand, -0.45, 0.45);
      placements.push({ snag, frac: fracs[i], yaw });
    }
  };

  const tall = heroSnags.find((s) => s.kind === 'tallSnag');
  const snagA = heroSnags.find((s) => s.kind === 'snagA');
  const snagB = heroSnags.find((s) => s.kind === 'snagB');

  if (tall) addStubsFor(tall, [0.55, 0.75]);
  if (snagA) addStubsFor(snagA, [0.55, 0.72, 0.88]);
  if (snagB) addStubsFor(snagB, [0.58, 0.80]);

  for (let i = 0; i < heroSnags.length && placements.length < 13; i++) {
    const s = heroSnags[i];
    if (s.kind === 'tallSnag' || s.kind === 'snagA' || s.kind === 'snagB') continue;
    addStubsFor(s, [range(rand, 0.55, 0.85)]);
  }

  const branchMesh = new THREE.InstancedMesh(branchGeo, branchMat, placements.length);
  branchMesh.name = 'branchStubs';
  branchMesh.castShadow = true;
  branchMesh.receiveShadow = true;

  const axisDir = new THREE.Vector3();
  const basePos = new THREE.Vector3();
  const bDir = new THREE.Vector3();
  const scale = new THREE.Vector3();
  const qRoll = new THREE.Quaternion();
  const qAim = new THREE.Quaternion();
  const quat = new THREE.Quaternion();
  const mat4 = new THREE.Matrix4();

  for (let i = 0; i < placements.length; i++) {
    const { snag, frac, yaw } = placements[i];
    trunkAxisDir(snag, axisDir);
    basePos
      .set(snag.x, heightAt(snag.x, snag.z) - 0.3, snag.z)
      .addScaledVector(axisDir, frac * snag.height);

    const elev = range(rand, 5, 30) * DEG2RAD;
    const cosE = Math.cos(elev);
    bDir.set(cosE * Math.cos(yaw), Math.sin(elev), cosE * Math.sin(yaw)).normalize();

    qRoll.setFromAxisAngle(UP, range(rand, 0, Math.PI * 2));
    setQuatFromUp(qAim, bDir);
    quat.multiplyQuaternions(qAim, qRoll);

    const sc = range(rand, 1.0, 1.7);
    scale.set(sc, sc, sc);
    mat4.compose(basePos, quat, scale);
    branchMesh.setMatrixAt(i, mat4);
  }

  branchMesh.instanceMatrix.needsUpdate = true;
  branchMesh.computeBoundingSphere();
  return branchMesh;
}

export async function build(ctx) {
  const rand = createRng(20250417);
  const loader = new GLTFLoader();

  const [trunkGltf, stumpGltf, branchesGltf] = await Promise.all([
    loader.loadAsync(MODEL_PATHS.trunk),
    loader.loadAsync(MODEL_PATHS.stump),
    loader.loadAsync(MODEL_PATHS.branches),
  ]);

  const trunkSrcMesh = collectMeshes(trunkGltf.scene)[0];
  const stumpSrcMesh = collectMeshes(stumpGltf.scene)[0];
  const branchMeshes = collectMeshes(branchesGltf.scene);
  branchMeshes.sort((a, b) => triangleCount(a.geometry) - triangleCount(b.geometry));
  const branchSrcMesh = branchMeshes[0];

  const { landmarkSnags, scattered } = generateSnagPlacements(rand);

  const sortedScattered = scattered.slice().sort((a, b) => a.camDist - b.camDist);
  const nearestCount = Math.min(Math.max(0, 12 - landmarkSnags.length), sortedScattered.length);
  const heroSnags = landmarkSnags.concat(sortedScattered.slice(0, nearestCount));
  const cheapSnags = sortedScattered.slice(nearestCount);

  const trunkGeo = prepareTrunkGeometry(trunkSrcMesh);
  const trunkMat = createTrunkMaterial(getBaseMaterial(trunkSrcMesh));

  const group = new THREE.Group();
  group.name = 'deadwood';

  const heroMesh = new THREE.InstancedMesh(trunkGeo, trunkMat, heroSnags.length);
  heroMesh.name = 'heroTrunks';
  heroMesh.castShadow = true;
  heroMesh.receiveShadow = false;
  heroMesh.customDepthMaterial = createHeroDepthMaterial();
  populateSnagInstances(heroMesh, heroSnags, true, rand);
  group.add(heroMesh);

  if (cheapSnags.length > 0) {
    const cheapGeo = buildCheapSnagGeometry(rand, Boolean(trunkGeo.attributes.uv1));
    const cheapMesh = new THREE.InstancedMesh(cheapGeo, trunkMat, cheapSnags.length);
    cheapMesh.name = 'otherSnags';
    cheapMesh.castShadow = true;
    cheapMesh.receiveShadow = true;
    populateSnagInstances(cheapMesh, cheapSnags, false, rand);
    group.add(cheapMesh);
  }

  const stumpGeo = prepareModelGeometry(stumpSrcMesh);
  const stumpSize = new THREE.Vector3();
  stumpGeo.boundingBox.getSize(stumpSize);
  const stumpMat = getBaseMaterial(stumpSrcMesh).clone();
  stumpMat.color.set('#dcab90');
  stumpMat.metalness = 0;
  stumpMat.customProgramCacheKey = () => 'deadwood-stump-v4';
  stumpMat.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <opaque_fragment>',
      'outgoingLight += diffuseColor.rgb * vec3(0.20, 0.17, 0.15);\noutgoingLight = mix(vec3(dot(outgoingLight, vec3(0.299, 0.587, 0.114))), outgoingLight, 0.64);\n#include <opaque_fragment>'
    );
  };
  stumpMat.needsUpdate = true;

  const stumpMesh = new THREE.Mesh(stumpGeo, stumpMat);
  stumpMesh.name = 'foregroundStump';
  const STUMP_BURY = 2.4;
  const STUMP_VISIBLE = LANDMARKS.stump.height + 0.8;
  const stumpScaleY = (STUMP_VISIBLE + STUMP_BURY) / Math.max(stumpSize.y, 1e-5);
  const stumpScaleXZ = 1.05 / Math.max(Math.max(stumpSize.x, stumpSize.z), 1e-5);
  stumpMesh.scale.set(stumpScaleXZ, stumpScaleY, stumpScaleXZ);
  stumpMesh.rotation.y = range(rand, 0, Math.PI * 2);
  stumpMesh.position.set(
    LANDMARKS.stump.x - 0.12,
    heightAt(LANDMARKS.stump.x, LANDMARKS.stump.z) - STUMP_BURY,
    LANDMARKS.stump.z
  );
  stumpMesh.castShadow = true;
  stumpMesh.receiveShadow = true;
  group.add(stumpMesh);

  const branchMesh = buildBranchStubsMesh(branchSrcMesh, heroSnags, rand);
  group.add(branchMesh);

  ctx.scene.add(group);
}
