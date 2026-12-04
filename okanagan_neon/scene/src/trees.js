import * as THREE from 'three';
import { heightAt, LANDMARKS } from './terrain.js';

const SINK = 0.4;

const TREE_ASSETS = {
  fir_a: 'assets/trees/fir_a.png',
  fir_b: 'assets/trees/fir_b.png',
  fir_c: 'assets/trees/fir_c.png',
  pine_a: 'assets/trees/pine_a.png',
  pine_b: 'assets/trees/pine_b.png',
  pine_c: 'assets/trees/pine_c.png',
  firs_a: 'assets/trees/firs_a.png',
  firs_b: 'assets/trees/firs_b.png',
  firs_c: 'assets/trees/firs_c.png',
};

const PINE_KEYS = ['pine_a', 'pine_b', 'pine_c'];
const YOUNG_FIR_KEYS = ['firs_a', 'firs_b', 'firs_c'];

const C_TINT_MIN = new THREE.Color('#c9d1b9');
const C_TINT_MAX = new THREE.Color('#ffffff');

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

function placeConifers(rand) {
  const placed = [];
  const records = [];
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
    records.push({ x: t.x, z: t.z, height: t.height, type: 'conifer' });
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
          records.push({ x: cx, z: cz, height: t.height * range(rand, 0.45, 0.85), type: 'conifer' });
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
          records.push({ x: px, z: pz, height: range(rand, reg.hMin, reg.hMax), type: 'conifer' });
          break;
        }
      }
    }
  }

  return records;
}

function buildCrossedQuadGeometry() {
  const angles = [0, Math.PI / 3, (2 * Math.PI) / 3];
  const corners = [
    [-0.5, 0, 0, 0],
    [0.5, 0, 1, 0],
    [0.5, 1, 1, 1],
    [-0.5, 1, 0, 1],
  ];

  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];

  let base = 0;
  for (let a = 0; a < angles.length; a++) {
    const cos = Math.cos(angles[a]);
    const sin = Math.sin(angles[a]);

    for (let pass = 0; pass < 2; pass++) {
      for (let c = 0; c < 4; c++) {
        const [x0, y0, u, v] = corners[c];
        const x = x0 * cos;
        const y = y0;
        const z = -x0 * sin;
        positions.push(x, y, z);

        const nx = x * 2.2;
        const ny = 0.45;
        const nz = z * 2.2;
        const invLen = 1 / Math.hypot(nx, ny, nz);
        normals.push(nx * invLen, ny * invLen, nz * invLen);

        uvs.push(u, v);
      }

      if (pass === 0) {
        indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
      } else {
        indices.push(base, base + 2, base + 1, base, base + 3, base + 2);
      }
      base += 4;
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeBoundingSphere();
  return geometry;
}

function createTreeMaterial(map) {
  const material = new THREE.MeshStandardMaterial({
    color: '#7d9468',
    map,
    alphaTest: 0.5,
    roughness: 1,
    metalness: 0,
    side: THREE.FrontSide,
    envMapIntensity: 0.3,
  });
  material.customProgramCacheKey = () => 'conifer-cutout-v2';
  material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <map_fragment>',
        `#include <map_fragment>
float cutA = diffuseColor.a;
float cutL = dot( diffuseColor.rgb, vec3( 0.3, 0.6, 0.1 ) );
diffuseColor.rgb = max( mix( vec3( cutL ), diffuseColor.rgb, 1.35 ), vec3( 0.0 ) );
diffuseColor.rgb *= mix( 0.30, 1.0, smoothstep( 0.5, 0.95, cutA ) ) * mix( 0.70, 1.08, vMapUv.y );`
      )
      .replace(
        '#include <opaque_fragment>',
        'outgoingLight += diffuseColor.rgb * vec3(0.10, 0.12, 0.08);\n#include <opaque_fragment>'
      );
  };
  return material;
}

function pickImageKey(record, rand) {
  if (record.type === 'pine') {
    if (record.x < -25) {
      return rand() < 0.5 ? 'fir_a' : 'fir_b';
    }
    return PINE_KEYS[Math.floor(rand() * PINE_KEYS.length)];
  }
  if (record.height >= 8.5) {
    const p = rand();
    if (p < 0.5) return 'fir_a';
    if (p < 0.92) return 'fir_b';
    if (record.x < -25) return rand() < 0.5 ? 'fir_a' : 'fir_b';
    return PINE_KEYS[Math.floor(rand() * PINE_KEYS.length)];
  }
  return YOUNG_FIR_KEYS[Math.floor(rand() * YOUNG_FIR_KEYS.length)];
}

export async function build(ctx) {
  const loader = new THREE.TextureLoader();
  const keys = Object.keys(TREE_ASSETS);
  const loaded = await Promise.all(
    keys.map(async (key) => {
      const tex = await loader.loadAsync(TREE_ASSETS[key]);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = 4;
      return [key, tex];
    })
  );
  const textures = Object.fromEntries(loaded);

  const placeRand = createRng(777);
  const records = placeConifers(placeRand);

  const choiceRand = createRng(1337);
  const iso = LANDMARKS.isolatedPine;

  const buckets = Object.fromEntries(keys.map((k) => [k, []]));

  for (let i = 0; i < records.length; i++) {
    const rec = records[i];
    if (Math.hypot(rec.x - iso.x, rec.z - iso.z) < 9) continue;
    if (rec.x > 4 && choiceRand() >= 0.3) continue;

    let key = pickImageKey(rec, choiceRand);
    let tex = textures[key];
    let aspect = tex.image && tex.image.height ? tex.image.width / tex.image.height : 0.5;
    let h = rec.height * range(choiceRand, 0.95, 1.15);
    const wJitter = range(choiceRand, 0.9, 1.15);
    let w = h * aspect * wJitter;
    let extraSink = 0;

    if (rec.x < -25 && rec.z > -58) {
      const u0 = 0.5 + (rec.x + 5.5) / ((17.1 - rec.z) * 1.851); // horizontal screen position at t = 0, 0 = left edge
      if (u0 < 0.13) {
        key = choiceRand() < 0.5 ? 'fir_a' : 'fir_b';
        tex = textures[key];
        aspect = tex.image && tex.image.height ? tex.image.width / tex.image.height : 0.5;
        h = Math.max(rec.height, 9.5) * range(choiceRand, 0.80, 0.95);
        w = h * aspect * wJitter;
      } else {
        key = YOUNG_FIR_KEYS[Math.floor(choiceRand() * YOUNG_FIR_KEYS.length)];
        tex = textures[key];
        aspect = tex.image && tex.image.height ? tex.image.width / tex.image.height : 0.5;
        h = Math.min(h, 5.0) * 0.9;
        w = h * aspect * wJitter;
      }
    }

    if (rec.x < -25) {
      w *= 0.85;
      extraSink = 0.15 * h;
    } else if (rec.x <= 4) {
      const factor = choiceRand() < 0.75 ? range(choiceRand, 0.5, 0.8) : range(choiceRand, 0.95, 1.15);
      h *= factor;
      w *= factor;
    }

    const yaw = range(choiceRand, 0, Math.PI * 2);
    const tint = choiceRand();

    buckets[key].push({
      x: rec.x,
      y: heightAt(rec.x, rec.z) - SINK - extraSink,
      z: rec.z,
      w,
      h,
      yaw,
      color: new THREE.Color().copy(C_TINT_MIN).lerp(C_TINT_MAX, tint),
    });
  }

  const skylinePair = [
    { key: 'fir_a', x: -25.5, z: -84, h: 15.5 },
    { key: 'fir_b', x: -28, z: -82, h: 13 },
    { key: 'firs_a', x: 19, z: -82, h: 4.5 },
    { key: 'firs_b', x: 22, z: -80, h: 3.6 },
  ];
  for (let i = 0; i < skylinePair.length; i++) {
    const sp = skylinePair[i];
    const tex = textures[sp.key];
    const aspect = tex.image && tex.image.height ? tex.image.width / tex.image.height : 0.5;
    buckets[sp.key].push({
      x: sp.x,
      y: heightAt(sp.x, sp.z) - SINK,
      z: sp.z,
      w: sp.h * aspect,
      h: sp.h,
      yaw: range(choiceRand, 0, Math.PI * 2),
      color: new THREE.Color('#c4cfb4'),
    });
  }

  const isoTex = textures.fir_c;
  const isoAspect = isoTex.image && isoTex.image.height ? isoTex.image.width / isoTex.image.height : 0.5;
  const isoH = iso.height * 1.5;
  const isoW = isoH * isoAspect * 1.15;
  const isoY = heightAt(iso.x, iso.z) - SINK;
  const isoYaw = range(choiceRand, 0, Math.PI * 2);
  buckets.fir_c.push(
    {
      x: iso.x,
      y: isoY,
      z: iso.z,
      w: isoW,
      h: isoH,
      yaw: isoYaw,
      color: new THREE.Color('#a9b796'),
    },
    {
      x: iso.x,
      y: isoY,
      z: iso.z,
      w: isoW * 0.9,
      h: isoH,
      yaw: isoYaw + 0.52,
      color: new THREE.Color('#a9b796'),
    },
    {
      x: iso.x,
      y: isoY,
      z: iso.z,
      w: isoW * 0.8,
      h: isoH,
      yaw: isoYaw + 1.05,
      color: new THREE.Color('#a9b796'),
    }
  );

  const sharedGeo = buildCrossedQuadGeometry();
  const group = new THREE.Group();
  group.name = 'conifers';

  const dummy = new THREE.Object3D();

  for (let k = 0; k < keys.length; k++) {
    const key = keys[k];
    const items = buckets[key];
    if (items.length === 0) continue;

    const tex = textures[key];
    const mat = createTreeMaterial(tex);
    const mesh = new THREE.InstancedMesh(sharedGeo, mat, items.length);
    mesh.name = `conifers_${key}`;
    mesh.castShadow = true;
    mesh.receiveShadow = false;
    mesh.customDepthMaterial = new THREE.MeshDepthMaterial({
      depthPacking: THREE.RGBADepthPacking,
      map: tex,
      alphaTest: 0.5,
    });

    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      dummy.position.set(it.x, it.y, it.z);
      dummy.rotation.set(0, it.yaw, 0);
      dummy.scale.set(it.w, it.h, it.w);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      mesh.setColorAt(i, it.color);
    }

    mesh.instanceMatrix.needsUpdate = true;
    mesh.instanceColor.needsUpdate = true;
    mesh.computeBoundingSphere();
    group.add(mesh);
  }

  ctx.scene.add(group);
}
