import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { heightAt } from './terrain.js';

const DEG2RAD = THREE.MathUtils.DEG2RAD;
const UP = new THREE.Vector3(0, 1, 0);
const X_AXIS = new THREE.Vector3(1, 0, 0);
const Z_AXIS = new THREE.Vector3(0, 0, 1);

const MODEL_PATHS = {
  log: 'assets/models/dead_tree_trunk_02/dead_tree_trunk_02_1k.gltf',
  branches: 'assets/models/dry_branches_medium_01/dry_branches_medium_01_1k.gltf',
  bark: 'assets/models/dead_quiver_trunk/dead_quiver_trunk_2k.gltf',
};

const KEEP_OUT = [
  { x: 0, z: 0, r: 2 },
  { x: 0.5, z: 6.5, r: 2 },
  { x: 15, z: 1.4, r: 2 },
  { x: 20, z: 2, r: 2 },
  { x: -9, z: 9, r: 5 },
];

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

function isClear(x, z) {
  for (let i = 0; i < KEEP_OUT.length; i++) {
    const k = KEEP_OUT[i];
    if (Math.hypot(x - k.x, z - k.z) < k.r) return false;
  }
  return true;
}

function poleClearsSnags(x0, z0, x1, z1) {
  for (let i = 0; i < 5; i++) {
    const t = i / 4;
    const px = x0 + (x1 - x0) * t;
    const pz = z0 + (z1 - z0) * t;
    if (Math.hypot(px, pz) < 1.3 || Math.hypot(px - 0.5, pz - 6.5) < 1.3) {
      return false;
    }
  }
  return true;
}

function sampleDisk(rand, cx, cz, radius) {
  const angle = rand() * Math.PI * 2;
  const dist = Math.sqrt(rand()) * radius;
  return { x: cx + Math.cos(angle) * dist, z: cz + Math.sin(angle) * dist };
}

function prepareLyingGeometry(mesh) {
  const geo = mesh.geometry.clone();
  geo.applyMatrix4(mesh.matrixWorld);
  geo.computeBoundingBox();
  const size = new THREE.Vector3();
  geo.boundingBox.getSize(size);

  if (size.y >= size.x && size.y >= size.z) {
    geo.rotateZ(-Math.PI * 0.5);
  } else if (size.z >= size.x && size.z >= size.y) {
    geo.rotateY(Math.PI * 0.5);
  }

  geo.computeBoundingBox();
  geo.boundingBox.getSize(size);
  if (size.y > size.z) {
    geo.rotateX(Math.PI * 0.5);
  }

  geo.computeBoundingBox();
  const box = geo.boundingBox;
  const cx = (box.min.x + box.max.x) * 0.5;
  const cz = (box.min.z + box.max.z) * 0.5;
  geo.translate(-cx, -box.min.y, -cz);

  if (!geo.attributes.normal) {
    geo.computeVertexNormals();
  }
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

function applySelfLight(material) {
  material.envMapIntensity = 0.5;
  material.customProgramCacheKey = () => 'deadfall-v2';
  material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <opaque_fragment>',
      'outgoingLight += diffuseColor.rgb * 0.14;\n#include <opaque_fragment>'
    );
  };
  material.needsUpdate = true;
  return material;
}

function repeatBarkTexture(tex) {
  if (!tex) return null;
  const cloned = tex.clone();
  cloned.wrapS = THREE.RepeatWrapping;
  cloned.wrapT = THREE.RepeatWrapping;
  cloned.repeat.set(1, 3);
  cloned.needsUpdate = true;
  return cloned;
}

function buildBigLogs(logSrcMesh) {
  const geo = prepareLyingGeometry(logSrcMesh);
  const mat = applySelfLight(getBaseMaterial(logSrcMesh).clone());

  const specs = [
    { x: 8.5, z: 13, yawDeg: 25, scale: 1.5, color: '#5a4f47' },
    { x: -14, z: -4, yawDeg: -30, scale: 1.7, color: '#6e675f' },
    { x: 12, z: -8, yawDeg: 70, scale: 1.4, color: '#6e675f' },
  ];
  const count = triangleCount(geo) > 90000 ? 2 : 3;

  const mesh = new THREE.InstancedMesh(geo, mat, count);
  mesh.name = 'fallenLogs';
  mesh.castShadow = true;
  mesh.receiveShadow = true;

  const color = new THREE.Color();
  const pos = new THREE.Vector3();
  const scale = new THREE.Vector3();
  const qYaw = new THREE.Quaternion();
  const qPitch = new THREE.Quaternion();
  const quat = new THREE.Quaternion();
  const mat4 = new THREE.Matrix4();

  for (let i = 0; i < count; i++) {
    const s = specs[i];
    const yaw = s.yawDeg * DEG2RAD;
    const dx = Math.cos(yaw);
    const dz = -Math.sin(yaw);
    const half = 2 * s.scale;
    const yPlus = heightAt(s.x + dx * half, s.z + dz * half);
    const yMinus = heightAt(s.x - dx * half, s.z - dz * half);
    const pitch = Math.atan2(yPlus - yMinus, 2 * half);

    qYaw.setFromAxisAngle(UP, yaw);
    qPitch.setFromAxisAngle(Z_AXIS, pitch);
    quat.multiplyQuaternions(qYaw, qPitch);

    pos.set(s.x, heightAt(s.x, s.z) - 0.30 * s.scale, s.z);
    scale.set(s.scale, s.scale, s.scale);
    mat4.compose(pos, quat, scale);
    mesh.setMatrixAt(i, mat4);
    color.set(s.color);
    mesh.setColorAt(i, color);
  }

  mesh.instanceMatrix.needsUpdate = true;
  mesh.instanceColor.needsUpdate = true;
  mesh.computeBoundingSphere();
  return mesh;
}

function buildFallenPoles(barkSrcMesh, rand) {
  const geo = new THREE.CylinderGeometry(0.75, 1.0, 1, 7, 3, false);
  geo.rotateZ(-Math.PI * 0.5);
  geo.computeBoundingBox();
  geo.computeBoundingSphere();

  const srcMat = getBaseMaterial(barkSrcMesh);
  const mat = applySelfLight(
    new THREE.MeshStandardMaterial({
      map: repeatBarkTexture(srcMat ? srcMat.map : null),
      normalMap: repeatBarkTexture(srcMat ? srcMat.normalMap : null),
      roughness: 1,
      metalness: 0,
    })
  );

  const regions = [
    {
      kind: 'box',
      xMin: 2,
      xMax: 58,
      zMin: -72,
      zMax: -22,
      count: 70,
      lMin: 8,
      lMax: 16,
      rMin: 0.055,
      rMax: 0.10,
      charcoal: 0.85,
      alignXShare: 0.7,
      tol: 0.55,
      lift: 0.22,
    },
    {
      kind: 'box',
      xMin: -30,
      xMax: 30,
      zMin: -25,
      zMax: 22,
      count: 95,
      lMin: 3,
      lMax: 8,
      rMin: 0.06,
      rMax: 0.13,
      charcoal: 0.5,
      alignXShare: 0,
      tol: 0.35,
      lift: 0,
    },
    {
      kind: 'box',
      xMin: -70,
      xMax: -10,
      zMin: -70,
      zMax: -20,
      count: 45,
      lMin: 4,
      lMax: 9,
      rMin: 0.06,
      rMax: 0.12,
      charcoal: 0.55,
      alignXShare: 0,
      tol: 0.35,
      lift: 0,
    },
    {
      kind: 'disk',
      cx: -13,
      cz: 5,
      radius: 4.5,
      count: 14,
      lMin: 2,
      lMax: 4.5,
      rMin: 0.035,
      rMax: 0.06,
      charcoal: 0,
      alignXShare: 0,
      tol: 0.35,
      lift: 0,
    },
    {
      kind: 'disk',
      cx: 6,
      cz: 14,
      radius: 5.5,
      count: 12,
      lMin: 4,
      lMax: 8,
      rMin: 0.10,
      rMax: 0.17,
      charcoal: 1,
      alignXShare: 0,
      tol: 0.35,
      lift: 0,
    },
  ];

  const total = 236;
  const mesh = new THREE.InstancedMesh(geo, mat, total);
  mesh.name = 'fallenPoles';
  mesh.castShadow = true;
  mesh.receiveShadow = true;

  const cCharLow = new THREE.Color('#2a2624');
  const cCharHigh = new THREE.Color('#463d36');
  const cGreyLow = new THREE.Color('#625f5a');
  const cGreyHigh = new THREE.Color('#8a867f');
  const tmpColor = new THREE.Color();

  const e0 = new THREE.Vector3();
  const e1 = new THREE.Vector3();
  const mid = new THREE.Vector3();
  const dir = new THREE.Vector3();
  const scale = new THREE.Vector3();
  const quat = new THREE.Quaternion();
  const mat4 = new THREE.Matrix4();

  const sampleRegionPoint = (reg) => {
    for (let k = 0; k < 40; k++) {
      const p =
        reg.kind === 'disk'
          ? sampleDisk(rand, reg.cx, reg.cz, reg.radius)
          : { x: range(rand, reg.xMin, reg.xMax), z: range(rand, reg.zMin, reg.zMax) };
      if (isClear(p.x, p.z)) return p;
    }
    return reg.kind === 'disk' ? { x: reg.cx, z: reg.cz } : { x: (reg.xMin + reg.xMax) * 0.5, z: (reg.zMin + reg.zMax) * 0.5 };
  };

  let idx = 0;
  for (let rIdx = 0; rIdx < regions.length; rIdx++) {
    const reg = regions[rIdx];
    for (let n = 0; n < reg.count && idx < total; n++) {
      const r = range(rand, reg.rMin, reg.rMax);
      const baseLen = range(rand, reg.lMin, reg.lMax);
      const minLen = baseLen * 0.65;
      let len = baseLen;
      const isCharcoal = rand() < reg.charcoal;

      let accepted = false;
      for (let attempt = 0; attempt < 40; attempt++) {
        const pt = sampleRegionPoint(reg);
        if (isClear(pt.x, pt.z)) {
          const yaw =
            reg.alignXShare > 0 && rand() < reg.alignXShare
              ? range(rand, -40, 40) * DEG2RAD
              : rand() * Math.PI * 2;
          const dx = Math.cos(yaw) * len * 0.5;
          const dz = Math.sin(yaw) * len * 0.5;

          const x0 = pt.x - dx;
          const z0 = pt.z - dz;
          const x1 = pt.x + dx;
          const z1 = pt.z + dz;

          if (poleClearsSnags(x0, z0, x1, z1)) {
            const y0 = heightAt(x0, z0) + r * 0.6 + reg.lift;
            const y1 = heightAt(x1, z1) + r * 0.6 + reg.lift;
            const yc = heightAt(pt.x, pt.z);

            if (Math.abs(yc - (y0 + y1) * 0.5) <= reg.tol) {
              e0.set(x0, y0, z0);
              e1.set(x1, y1, z1);
              accepted = true;
              break;
            }
          }
        }
        len = Math.max(minLen, len * 0.96);
      }

      if (accepted) {
        mid.addVectors(e0, e1).multiplyScalar(0.5);
        dir.subVectors(e1, e0);
        const actualLen = Math.max(dir.length(), 1e-4);
        dir.multiplyScalar(1 / actualLen);

        if (dir.x < -0.999) {
          quat.setFromAxisAngle(UP, Math.PI);
        } else {
          quat.setFromUnitVectors(X_AXIS, dir);
        }

        scale.set(actualLen, r, r);
        mat4.compose(mid, quat, scale);
      } else {
        mid.set(0, 0, 0);
        quat.identity();
        scale.set(0, 0, 0);
        mat4.compose(mid, quat, scale);
      }
      mesh.setMatrixAt(idx, mat4);

      if (isCharcoal) {
        tmpColor.copy(cCharLow).lerp(cCharHigh, rand());
      } else {
        tmpColor.copy(cGreyLow).lerp(cGreyHigh, rand());
      }
      mesh.setColorAt(idx, tmpColor);
      idx++;
    }
  }

  mesh.instanceMatrix.needsUpdate = true;
  mesh.instanceColor.needsUpdate = true;
  mesh.computeBoundingSphere();
  return mesh;
}

function buildBranches(branchSrcMeshes, rand) {
  const meshesToUse = branchSrcMeshes.slice(0, 3);
  const perMesh = 30;
  const total = meshesToUse.length * perMesh;

  const placements = [];
  const pushPoint = (sampler) => {
    for (let tries = 0; tries < 50; tries++) {
      const p = sampler();
      if (isClear(p.x, p.z)) {
        placements.push(p);
        return;
      }
    }
    placements.push(sampler());
  };

  for (let i = 0; i < 40 && placements.length < total; i++) {
    pushPoint(() => sampleDisk(rand, -13, 5, 5));
  }
  for (let i = 0; i < 22 && placements.length < total; i++) {
    pushPoint(() => sampleDisk(rand, 6, 14, 5.5));
  }
  while (placements.length < total) {
    pushPoint(() => ({ x: range(rand, -25, 25), z: range(rand, -15, 20) }));
  }

  const cLow = new THREE.Color('#6f7277');
  const cHigh = new THREE.Color('#9a9da1');
  const tmpColor = new THREE.Color();
  const pos = new THREE.Vector3();
  const scale = new THREE.Vector3();
  const tiltAxis = new THREE.Vector3();
  const qYaw = new THREE.Quaternion();
  const qTilt = new THREE.Quaternion();
  const quat = new THREE.Quaternion();
  const mat4 = new THREE.Matrix4();

  const outMeshes = [];
  for (let m = 0; m < meshesToUse.length; m++) {
    const src = meshesToUse[m];
    const geo = prepareLyingGeometry(src);
    const mat = applySelfLight(getBaseMaterial(src).clone());
    const inst = new THREE.InstancedMesh(geo, mat, perMesh);
    inst.name = `fallenBranches_${m}`;
    inst.castShadow = true;
    inst.receiveShadow = true;

    for (let i = 0; i < perMesh; i++) {
      const pt = placements[i * meshesToUse.length + m];
      const sc = range(rand, 1.4, 2.6);
      const yaw = rand() * Math.PI * 2;
      const tiltAng = range(rand, 0, 4) * DEG2RAD;
      const tiltDir = rand() * Math.PI * 2;

      tiltAxis.set(Math.cos(tiltDir), 0, Math.sin(tiltDir));
      qYaw.setFromAxisAngle(UP, yaw);
      qTilt.setFromAxisAngle(tiltAxis, tiltAng);
      quat.multiplyQuaternions(qTilt, qYaw);

      pos.set(pt.x, heightAt(pt.x, pt.z) - 0.06 * sc, pt.z);
      scale.set(sc, sc, sc);
      mat4.compose(pos, quat, scale);
      inst.setMatrixAt(i, mat4);

      tmpColor.copy(cLow).lerp(cHigh, rand());
      inst.setColorAt(i, tmpColor);
    }

    inst.instanceMatrix.needsUpdate = true;
    inst.instanceColor.needsUpdate = true;
    inst.computeBoundingSphere();
    outMeshes.push(inst);
  }

  return outMeshes;
}

export async function build(ctx) {
  const rand = createRng(4242);
  const loader = new GLTFLoader();

  const [logGltf, branchesGltf, barkGltf] = await Promise.all([
    loader.loadAsync(MODEL_PATHS.log),
    loader.loadAsync(MODEL_PATHS.branches),
    loader.loadAsync(MODEL_PATHS.bark),
  ]);

  const logSrcMesh = collectMeshes(logGltf.scene)[0];
  const branchSrcMeshes = collectMeshes(branchesGltf.scene);
  const barkSrcMesh = collectMeshes(barkGltf.scene)[0];

  const group = new THREE.Group();
  group.name = 'deadfall';

  if (logSrcMesh) {
    group.add(buildBigLogs(logSrcMesh));
  }
  if (barkSrcMesh) {
    group.add(buildFallenPoles(barkSrcMesh, rand));
  }
  if (branchSrcMeshes.length > 0) {
    const branchMeshes = buildBranches(branchSrcMeshes, rand);
    for (let i = 0; i < branchMeshes.length; i++) {
      group.add(branchMeshes[i]);
    }
  }

  ctx.scene.add(group);
}
