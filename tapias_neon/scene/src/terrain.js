import * as THREE from 'three';

const ROAD = {
  originX: 131,
  originZ: -174,
  dirX: 0.86,
  dirZ: 0.51,
  width: 7,
  halfLength: 2500,
  y: 2.25,
  shelfHalfWidth: 5,
  segments: 100,
  color: 0x3a3632,
};

const TERRAIN = {
  gridCells: 360,
  centerX: -10,
  centerZ: -60,
  linearSpan: 400,
  cubicSpan: 4100,
  baseY: 2,
  nearSlope: 0.065,
  steepSlope: 0.204,
  kinkDist: 80,
  kinkSmoothK: 8,
  nearCap: 85,
  farSlope: 0.16,
  farCap: 95,
  capSmoothK: 12,
  slopeColorBlend: 10,
  roadColorBlend: 6,
  valleyColor: 0xc9b27a,
  slopeColor: 0xd2ccc6,
  farColor: 0xb3a777,
};

const RIDGE = {
  x0: -140,
  z0: -690,
  x1: 900,
  z1: -510,
  xEnd: 1500,
  baseY: 20,
  depth: 300,
  color: 0x5a5048,
  startY: 45,
  plateauStartY: 150,
  plateauEndY: 156,
  plateauEndX: 290,
  bumpAmp: 4,
  bumpPeriod: 40,
  peakStartX: 300,
  peakEndX: 390,
  peakY: 168,
  notchStartX: 395,
  notchEndX: 430,
  notchY: 148,
  farStartX: 440,
  farY: 160,
};

const DISTANT_HILLS = {
  baseY: 40,
  color: 0x8e9fb0,
  mounds: [
    { x: -1750, z: -2310, width: 700, depth: 650, topY: 175 },
    { x: -1500, z: -2290, width: 740, depth: 650, topY: 195 },
    { x: -1250, z: -2320, width: 780, depth: 650, topY: 215 },
    { x: -1000, z: -2285, width: 760, depth: 650, topY: 205 },
    { x: -750, z: -2305, width: 700, depth: 650, topY: 185 },
    { x: -500, z: -2290, width: 650, depth: 650, topY: 170 },
  ],
};

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function smoothMax(a, b, k) {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.max(a, b) + h * h * k * 0.25;
}

function smoothMin(a, b, k) {
  return -smoothMax(-a, -b, k);
}

function signedRoadDistance(x, z) {
  return -ROAD.dirZ * (x - ROAD.originX) + ROAD.dirX * (z - ROAD.originZ);
}

function hash2(ix, iz) {
  let h = Math.imul(ix, 374761393) + Math.imul(iz, 668265263);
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

function fbm2(x, z) {
  const n1 = noise2(x, z);
  const n2 = noise2(x * 2.03 + 17.3, z * 2.03 - 11.7);
  return (n1 + 0.5 * n2) / 1.5;
}

export function heightAt(x, z) {
  const s = signedRoadDistance(x, z);
  const a = Math.max(0, Math.abs(s) - ROAD.shelfHalfWidth);

  let base;
  if (s >= 0) {
    const steep = smoothMax(a - TERRAIN.kinkDist, 0, TERRAIN.kinkSmoothK);
    const raw = TERRAIN.baseY + TERRAIN.nearSlope * a + TERRAIN.steepSlope * steep;
    base = smoothMin(raw, TERRAIN.nearCap, TERRAIN.capSmoothK);
  } else {
    const raw = TERRAIN.baseY + TERRAIN.farSlope * a;
    base = smoothMin(raw, TERRAIN.farCap, TERRAIN.capSmoothK);
  }

  const relief =
    (1.3 * fbm2(x / 45, z / 45) + 0.3 * noise2(x / 9, z / 9)) *
    smoothstep(0, 30, a);
  return base + relief;
}

function createGroundMaterial(textures) {
  const material = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 1,
    metalness: 0,
    normalMap: textures.rockNorTex,
    normalScale: new THREE.Vector2(0.8, 0.8),
  });

  material.customProgramCacheKey = () => 'ground-v4';

  const uniforms = {
    uRockTex: { value: textures.rockTex },
    uDryGroundTex: { value: textures.dryGroundTex },
    uAsphaltTex: { value: textures.asphaltTex },
    uColValley: { value: new THREE.Color(0xa39985) },
    uColSlope: { value: new THREE.Color(0xb3aaa5) },
    uColPink: { value: new THREE.Color(0xc4ad9f) },
    uColFar: { value: new THREE.Color(0x8f8a72) },
    uColDarkRock: { value: new THREE.Color(0x8a8480) },
    uColScrub: { value: new THREE.Color(0x8c8862) },
    uColBare: { value: new THREE.Color(0xc4bba8) },
    uColShoulder: { value: new THREE.Color(0xcfc5b1) },
    uColRoad: { value: new THREE.Color(0x443d37) },
    uColLitter: { value: new THREE.Color(0x6e6862) },
    uColStraw: { value: new THREE.Color(0xb09f78) },
    uColOlive: { value: new THREE.Color(0x7e7c5c) },
  };

  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
varying vec3 vGroundPos;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
vGroundPos = (modelMatrix * vec4(transformed, 1.0)).xyz;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
varying vec3 vGroundPos;
uniform sampler2D uRockTex;
uniform sampler2D uDryGroundTex;
uniform sampler2D uAsphaltTex;
uniform vec3 uColValley;
uniform vec3 uColSlope;
uniform vec3 uColPink;
uniform vec3 uColFar;
uniform vec3 uColDarkRock;
uniform vec3 uColScrub;
uniform vec3 uColBare;
uniform vec3 uColShoulder;
uniform vec3 uColRoad;
uniform vec3 uColLitter;
uniform vec3 uColStraw;
uniform vec3 uColOlive;
float gRoadMask;

float gHash2(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float gNoise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float n00 = gHash2(i);
  float n10 = gHash2(i + vec2(1.0, 0.0));
  float n01 = gHash2(i + vec2(0.0, 1.0));
  float n11 = gHash2(i + vec2(1.0, 1.0));
  float nx0 = mix(n00, n10, u.x);
  float nx1 = mix(n01, n11, u.x);
  return mix(nx0, nx1, u.y) * 2.0 - 1.0;
}

float fbm(vec2 p) {
  float sum = 0.0;
  float amp = 0.5;
  float norm = 0.0;
  mat2 m = mat2(0.8, 0.6, -0.6, 0.8);
  for (int i = 0; i < 3; i++) {
    sum += amp * gNoise2(p);
    norm += amp;
    p = m * p * 2.03 + vec2(19.1, 7.3);
    amp *= 0.5;
  }
  return sum / norm;
}

vec2 rot37(vec2 v) {
  return vec2(0.7986355 * v.x - 0.6018150 * v.y, 0.6018150 * v.x + 0.7986355 * v.y);
}

float relL(sampler2D t, vec2 uv) {
  float l = dot(texture2D(t, uv).rgb, vec3(0.3, 0.59, 0.11));
  float m = dot(textureLod(t, uv, 10.0).rgb, vec3(0.3, 0.59, 0.11));
  return clamp(l / max(m, 0.04), 0.55, 1.5);
}`
      )
      .replace(
        '#include <map_fragment>',
        `{
  vec2 p = vGroundPos.xz;
  float s = -0.51 * (p.x - 131.0) + 0.86 * (p.y + 174.0);
  float alongRoad = 0.86 * (p.x - 131.0) + 0.51 * (p.y + 174.0);
  float absS = abs(s);
  float a = max(0.0, absS - 5.0);

  float n1 = fbm(p * 0.012);
  float n2 = fbm(p * 0.11 + vec2(17.0));
  float n3 = fbm(p * 0.45 + vec2(5.0));
  float n4 = fbm(p * 0.035 + vec2(40.0));
  float n5 = fbm(p * 0.05 + vec2(71.0, 13.0));
  float n6 = fbm(p * 0.2 + vec2(-23.0, 9.0));

  vec2 pr = rot37(p);
  float rockDetail = 0.5 * (relL(uRockTex, p / 3.5) + relL(uRockTex, pr / 17.0 + vec2(0.37)));
  float dryDetail = 0.5 * (relL(uDryGroundTex, p / 3.5) + relL(uDryGroundTex, pr / 17.0 + vec2(0.37)));
  rockDetail = clamp(pow(rockDetail, 1.5), 0.45, 1.25);
  dryDetail = clamp(pow(dryDetail, 1.4), 0.5, 1.25);

  float pix = max(fwidth(p.x), fwidth(p.y));
  float fade = 1.0 - smoothstep(0.15, 0.9, pix);
  float fadeMid = 1.0 - smoothstep(0.6, 2.5, pix);
  float st = gNoise2(p * 1.9 + vec2(3.0));
  float st2 = gNoise2(p * 5.1 + vec2(11.0));
  float stones = fade * smoothstep(0.35, 0.6, st + 0.4 * st2);
  float rubble = fade * smoothstep(0.35, 0.6, -st + 0.4 * st2);
  float clumpN = gNoise2(p * 0.5 + vec2(31.0)) + 0.5 * gNoise2(p * 1.2 + vec2(7.0));
  float clumpDark = fadeMid * smoothstep(0.3, 0.7, clumpN);
  float clumpLight = fadeMid * smoothstep(0.3, 0.7, -clumpN);

  float d = 0.86 * p.x - 0.5 * p.y;
  float edge = 35.0 - d + 24.0 * n1 + 14.0 * n5 + 12.0 * n2 + 6.0 * n3;
  float paleMix = step(0.0, s) * smoothstep(-3.5, 3.5, edge) * smoothstep(44.0, 58.0, a + 16.0 * n1 + 10.0 * n5 + 6.0 * n2);

  float farSide = step(s, 0.0);
  vec3 tanBase = mix(uColValley, uColFar, farSide * smoothstep(8.0, 45.0, a));
  float olivePatch = 0.5 * smoothstep(0.0, 0.3, n5 + 0.3 * n2);
  tanBase = mix(tanBase, uColOlive, olivePatch);
  float scrubPatch = 0.45 * smoothstep(0.05, 0.3, n2);
  tanBase = mix(tanBase, uColScrub, scrubPatch);
  float strawPatch = 0.55 * smoothstep(0.08, 0.3, n6 - 0.3 * n5);
  tanBase = mix(tanBase, uColStraw, strawPatch);
  float barePatch = 0.6 * smoothstep(0.1, 0.32, -n2 - 0.3 * n6);
  tanBase = mix(tanBase, uColBare, barePatch);
  float edgePink = step(0.0, s) * 0.4 * (1.0 - smoothstep(0.0, 22.0, abs(edge)));
  tanBase = mix(tanBase, uColPink, edgePink);
  vec3 tanCol = tanBase * dryDetail * (1.0 + 0.10 * stones - 0.22 * rubble);

  vec3 slopeBase = mix(uColSlope, uColPink, 0.5 * smoothstep(0.0, 0.3, n4));
  float darkRockPatch = 0.6 * smoothstep(0.12, 0.40, n2 + 0.5 * n3);
  slopeBase = mix(slopeBase, uColDarkRock, darkRockPatch);
  float litter = 0.45 * smoothstep(0.1, 0.32, n6 + 0.4 * n3);
  slopeBase = mix(slopeBase, uColLitter, litter);
  float ochre = 0.45 * (1.0 - smoothstep(6.0, 38.0, edge)) * smoothstep(0.0, 0.25, n2 - 0.3 * n6);
  slopeBase = mix(slopeBase, uColStraw, ochre);
  vec3 slopeCol = slopeBase * rockDetail * (1.0 + 0.16 * stones - 0.38 * rubble);

  vec3 albedo = mix(tanCol, slopeCol, paleMix);

  albedo *= (0.96 + 0.07 * n1 + 0.06 * n3);
  albedo *= (1.0 - 0.2 * clumpDark + 0.1 * clumpLight);

  float trackC = -58.0 + 9.0 * sin(s * 0.045) + 14.0 * n1;
  float trackD = abs(alongRoad - trackC);
  float trackMask = (1.0 - smoothstep(1.0, 2.6, trackD + 1.0 * n3)) * smoothstep(6.0, 14.0, s) * (1.0 - smoothstep(120.0, 160.0, s));
  albedo = mix(albedo, uColBare * dryDetail * 1.06, 0.6 * trackMask);

  float shoulderMix = 0.85 * (1.0 - smoothstep(9.0, 17.0, absS + 3.0 * n2));
  albedo = mix(albedo, uColShoulder * dryDetail, shoulderMix);

  float w = max(fwidth(s), 0.2);
  float roadMask = 1.0 - smoothstep(6.0 - w, 6.0 + w, absS);
  gRoadMask = roadMask;
  float asphaltDetail = clamp(0.6 * relL(uAsphaltTex, p / 2.2) + 0.4 * relL(uAsphaltTex, pr / 0.9 + vec2(0.21)), 0.9, 1.12);
  float fineGrain = 1.0 + 0.05 * fade * gNoise2(p * 9.0 + vec2(2.0));
  vec3 roadCol = uColRoad * asphaltDetail * fineGrain;
  albedo = mix(albedo, roadCol, roadMask);

  diffuseColor.rgb = albedo;
}`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
normal = normalize(mix(normal, nonPerturbedNormal, gRoadMask));`
      );
  };

  return material;
}

function buildGroundMesh(textures) {
  const cells = TERRAIN.gridCells;
  const stride = cells + 1;
  const vertexCount = stride * stride;

  const positions = new Float32Array(vertexCount * 3);
  const uvs = new Float32Array(vertexCount * 2);

  let ptr = 0;
  let uvPtr = 0;
  for (let iz = 0; iz <= cells; iz++) {
    const v = (iz / cells) * 2 - 1;
    const z = TERRAIN.centerZ + TERRAIN.linearSpan * v + TERRAIN.cubicSpan * v * v * v;

    for (let ix = 0; ix <= cells; ix++) {
      const u = (ix / cells) * 2 - 1;
      const x = TERRAIN.centerX + TERRAIN.linearSpan * u + TERRAIN.cubicSpan * u * u * u;
      const y = heightAt(x, z);

      positions[ptr] = x;
      positions[ptr + 1] = y;
      positions[ptr + 2] = z;
      ptr += 3;

      uvs[uvPtr] = x / 9;
      uvs[uvPtr + 1] = z / 9;
      uvPtr += 2;
    }
  }

  const indices = new Uint32Array(cells * cells * 6);
  let idx = 0;
  for (let iz = 0; iz < cells; iz++) {
    for (let ix = 0; ix < cells; ix++) {
      const a = iz * stride + ix;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      indices[idx++] = a;
      indices[idx++] = c;
      indices[idx++] = b;
      indices[idx++] = b;
      indices[idx++] = c;
      indices[idx++] = d;
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.computeVertexNormals();

  const material = createGroundMaterial(textures);

  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'ground';
  mesh.receiveShadow = true;
  return mesh;
}

function ridgeTopY(x) {
  if (x <= RIDGE.x0) return RIDGE.startY;
  if (x < 0) {
    const t = smoothstep(RIDGE.x0, 0, x);
    return RIDGE.startY + (RIDGE.plateauStartY - RIDGE.startY) * t;
  }

  const plateauAt = (px) => {
    const u = px / RIDGE.plateauEndX;
    const base = RIDGE.plateauStartY + (RIDGE.plateauEndY - RIDGE.plateauStartY) * u;
    return base + RIDGE.bumpAmp * Math.sin((px / RIDGE.bumpPeriod) * Math.PI * 2);
  };

  if (x <= RIDGE.plateauEndX) return plateauAt(x);
  if (x < RIDGE.peakStartX) {
    const startH = plateauAt(RIDGE.plateauEndX);
    const t = smoothstep(RIDGE.plateauEndX, RIDGE.peakStartX, x);
    return startH + (RIDGE.peakY - startH) * t;
  }
  if (x <= RIDGE.peakEndX) return RIDGE.peakY;
  if (x < RIDGE.notchStartX) {
    const t = smoothstep(RIDGE.peakEndX, RIDGE.notchStartX, x);
    return RIDGE.peakY + (RIDGE.notchY - RIDGE.peakY) * t;
  }
  if (x <= RIDGE.notchEndX) return RIDGE.notchY;
  if (x < RIDGE.farStartX) {
    const t = smoothstep(RIDGE.notchEndX, RIDGE.farStartX, x);
    return RIDGE.notchY + (RIDGE.farY - RIDGE.notchY) * t;
  }
  return RIDGE.farY;
}

function buildCliffRidgeMesh() {
  const xs = [];
  for (let x = RIDGE.x0; x <= 290; x += 10) xs.push(x);
  xs.push(295, 300, 315, 330, 345, 360, 375, 390, 395, 405, 415, 425, 430, 440, 460, 480, 500);
  for (let x = 550; x <= RIDGE.xEnd; x += 50) xs.push(x);

  const lineDx = RIDGE.x1 - RIDGE.x0;
  const lineDz = RIDGE.z1 - RIDGE.z0;
  const lineLen = Math.hypot(lineDx, lineDz);
  const slope = lineDz / lineDx;
  const backX = (lineDz / lineLen) * RIDGE.depth;
  const backZ = -(lineDx / lineLen) * RIDGE.depth;

  const fb = [];
  const ft = [];
  const bt = [];
  const bb = [];

  for (const x of xs) {
    const z = RIDGE.z0 + (x - RIDGE.x0) * slope;
    const topY = ridgeTopY(x);
    fb.push([x, RIDGE.baseY, z]);
    ft.push([x, topY, z]);
    bt.push([x + backX, topY, z + backZ]);
    bb.push([x + backX, RIDGE.baseY, z + backZ]);
  }

  const positions = [];
  const indices = [];

  const addStrip = (rowA, rowB) => {
    const baseIndex = positions.length / 3;
    const count = rowA.length;
    for (let i = 0; i < count; i++) {
      positions.push(rowA[i][0], rowA[i][1], rowA[i][2]);
      positions.push(rowB[i][0], rowB[i][1], rowB[i][2]);
    }
    for (let i = 0; i < count - 1; i++) {
      const a0 = baseIndex + i * 2;
      const b0 = a0 + 1;
      const a1 = a0 + 2;
      const b1 = a0 + 3;
      indices.push(a0, a1, b0, a1, b1, b0);
    }
  };

  const addQuad = (p0, p1, p2, p3) => {
    const baseIndex = positions.length / 3;
    positions.push(
      p0[0], p0[1], p0[2],
      p1[0], p1[1], p1[2],
      p2[0], p2[1], p2[2],
      p3[0], p3[1], p3[2]
    );
    indices.push(baseIndex, baseIndex + 1, baseIndex + 3, baseIndex + 1, baseIndex + 2, baseIndex + 3);
  };

  addStrip(fb, ft);
  addStrip(ft, bt);
  addStrip(bt, bb);

  const last = xs.length - 1;
  addQuad(fb[0], ft[0], bt[0], bb[0]);
  addQuad(fb[last], bb[last], bt[last], ft[last]);

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();

  const material = new THREE.MeshLambertMaterial({
    color: RIDGE.color,
    flatShading: false,
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'cliff-ridge';
  return mesh;
}

function buildDistantHills() {
  const group = new THREE.Group();
  group.name = 'distant-hills';

  const unitSphere = new THREE.SphereGeometry(1, 24, 14);
  const material = new THREE.MeshLambertMaterial({
    color: DISTANT_HILLS.color,
    flatShading: false,
  });

  for (const m of DISTANT_HILLS.mounds) {
    const mesh = new THREE.Mesh(unitSphere, material);
    mesh.position.set(m.x, DISTANT_HILLS.baseY, m.z);
    mesh.scale.set(m.width * 0.5, m.topY - DISTANT_HILLS.baseY, m.depth * 0.5);
    group.add(mesh);
  }

  return group;
}

export async function build(ctx) {
  const loader = new THREE.TextureLoader();
  const [rockTex, dryGroundTex, asphaltTex, rockNorTex] = await Promise.all([
    loader.loadAsync('assets/rock_boulder_dry_diff_1k.jpg'),
    loader.loadAsync('assets/dry_ground_rocks_diff_1k.jpg'),
    loader.loadAsync('assets/asphalt_02_diff_1k.jpg'),
    loader.loadAsync('assets/rock_boulder_dry_nor_1k.jpg'),
  ]);

  const maxAniso = ctx.renderer
    ? Math.min(8, ctx.renderer.capabilities.getMaxAnisotropy())
    : 1;
  for (const tex of [rockTex, dryGroundTex, asphaltTex]) {
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.anisotropy = maxAniso;
  }
  rockNorTex.wrapS = THREE.RepeatWrapping;
  rockNorTex.wrapT = THREE.RepeatWrapping;
  rockNorTex.anisotropy = maxAniso;

  const root = new THREE.Group();
  root.name = 'terrain-blockout';

  root.add(buildGroundMesh({ rockTex, dryGroundTex, asphaltTex, rockNorTex }));
  root.add(buildCliffRidgeMesh());
  root.add(buildDistantHills());

  ctx.scene.add(root);
  return root;
}
