import * as THREE from 'three';

const clamp = THREE.MathUtils.clamp;

function ss(a, b, v) {
  const u = clamp((v - a) / (b - a), 0, 1);
  return u * u * (3 - 2 * u);
}

function hash2(ix, iz) {
  let n = Math.imul(ix, 374761393) + Math.imul(iz, 668265263);
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  n = (n ^ (n >>> 16)) >>> 0;
  return n / 2147483647.5 - 1;
}

function vnoise(x, z) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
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

function fbm(x, z) {
  const sum =
    0.5 * vnoise(x, z) +
    0.25 * vnoise(x * 2, z * 2) +
    0.125 * vnoise(x * 4, z * 4);
  return sum / 0.875;
}

function periodicVNoise(u, v, freq, offX, offZ) {
  const x = u * freq;
  const z = v * freq;
  const fx0 = Math.floor(x);
  const fz0 = Math.floor(z);
  const ix0 = ((fx0 % freq) + freq) % freq;
  const iz0 = ((fz0 % freq) + freq) % freq;
  const ix1 = (ix0 + 1) % freq;
  const iz1 = (iz0 + 1) % freq;
  const fx = x - fx0;
  const fz = z - fz0;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);

  const a = hash2(ix0 + offX, iz0 + offZ);
  const b = hash2(ix1 + offX, iz0 + offZ);
  const c = hash2(ix0 + offX, iz1 + offZ);
  const d = hash2(ix1 + offX, iz1 + offZ);

  const ab = a + (b - a) * ux;
  const cd = c + (d - c) * ux;
  return ab + (cd - ab) * uz;
}

function periodicFbm(u, v, baseFreq, offX, offZ) {
  const sum =
    0.5 * periodicVNoise(u, v, baseFreq, offX, offZ) +
    0.25 * periodicVNoise(u, v, baseFreq * 2, offX + 131, offZ + 271) +
    0.125 * periodicVNoise(u, v, baseFreq * 4, offX + 419, offZ + 563);
  return clamp((sum / 0.875) * 0.5 + 0.5, 0, 1);
}

function buildNoiseTexture() {
  const size = 256;
  const data = new Uint8Array(size * size * 4);
  let idx = 0;
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      data[idx++] = Math.round(periodicFbm(u, v, 8, 17, 53) * 255);
      data[idx++] = Math.round(periodicFbm(u, v, 8, 911, 317) * 255);
      data[idx++] = Math.round(periodicFbm(u, v, 6, 1741, 829) * 255);
      data[idx++] = Math.round(periodicFbm(u, v, 24, 2657, 1451) * 255);
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

function evalTerrain(x, z) {
  let h = -0.06 * clamp(x, -80, 120);
  const front = -12 + 0.9 * Math.min(0, x) + 0.3 * clamp(x, 0, 40);
  const run = 30 + 0.3 * clamp(x, 0, 40);
  const u = clamp((front - z) / run, 0, 1);
  const faceFade = ss(-40, -15, x) * (1 - 0.8 * ss(40, 90, x));
  const crestH = (15.6 + 0.05 * clamp(x, 0, 60)) * (1 + 0.06 * fbm(x * 0.07, 5.5));
  const prof = 0.65 * u + 0.35 * u * u * (3 - 2 * u);
  const base = crestH * prof;
  const STEP = 4.5;
  const n1 = fbm(x * 0.06, z * 0.06);
  const s0 = base / STEP + 0.06 * x + 0.35 * n1;
  const s = s0 + 0.3 * Math.sin(2.4 * s0 + 1.0);
  const fl = Math.floor(s);
  const stepped = fl + ss(0.45, 0.9, s - fl);
  const terr = base + (stepped - s) * STEP;
  const k = 0.55 * ss(0.03, 0.2, u) * (1 - 0.6 * ss(0.85, 1.0, u));
  h += (base + (terr - base) * k * 0.22 - 0.62 * k) * faceFade;
  h += 2 * ss(-50, -72, z) * ss(20, 5, x);
  h += 9 * ss(-10, -55, x) * ss(30, -20, z);
  h += 6 * ss(-35, -70, z) * ss(-10, -35, x);
  const shoulder = 5.5 * Math.exp(-(((x + 34) / 12) ** 2 + ((z + 52) / 14) ** 2));
  h += shoulder;
  const leftHill = 4 * Math.exp(-((x + 50) ** 2 + (z + 30) ** 2) / 400);
  h += leftHill;
  const kShape = Math.exp(-(((x + 9) / 5) ** 2 + ((z - 9) / 4) ** 2));
  const knoll = 2.5 * kShape * (1 + 0.45 * fbm(x * 0.4 + 7.3, z * 0.4 - 3.1));
  h += 0.45 * knoll;
  const ledge = 1.0 * Math.exp(-(((x - 27) / 13) ** 2 + ((z + 6) / 3) ** 2));
  h += ledge;
  h -= 90 * ss(55, 110, x) * ss(-30, -160, z);
  h += 0.30 * fbm(x * 0.12, z * 0.12)
     + 0.12 * fbm(x * 0.45 + 31.7, z * 0.45 - 12.3) * (0.5 + Math.min(knoll, 1.5) + k * faceFade)
     + 0.25 * fbm(x * 0.9 + 3.3, z * 0.9 + 8.1) * Math.min(knoll, 1);
  return { h, u, faceFade, leftHill, knoll, ledge, shoulder, s, k, front };
}

function zoneFromTerms(x, z, terms) {
  if (terms.knoll > 0.5) return 'knoll';
  if (terms.ledge > 0.4) return 'ledge';
  if (terms.u > 0.15 && terms.faceFade > 0.25 && x > -42 && terms.u < 1.02 - 0.5 * ss(-12, -33, x)) return 'rock';
  if (terms.leftHill > 1.5) return 'lefthill';
  if (x < -12) return 'leftslope';
  if (z < 1) return 'brush';
  return 'ground';
}

function mixFromTerms(x, z, t) {
  const n = fbm(x * 0.18 + 11, z * 0.18 - 7);
  const n2 = fbm(x * 0.6 + 3, z * 0.6 + 9);
  const uu = t.u + 0.2 * n + 0.1 * n2;
  const uMin = 0.15 - 0.12 * ss(-5, 12, x);
  const uMax = 1.02 - 0.5 * ss(-12, -33, x);
  let rock = ss(uMin, uMin + 0.08, uu) * (1 - ss(uMax - 0.06, uMax + 0.04, uu))
           * ss(0.2, 0.4, t.faceFade + 0.35 * n) * ss(-80, -58, z);
  const faceRock = rock;
  const mossAmt = clamp(0.9 * ss(0.22, 0.42, fbm(x * 0.25 + 70, z * 0.25 - 30))
                      + 0.7 * ss(0.72, 0.95, t.u) * ss(-0.2, 0.3, n2), 0, 0.95);
  rock *= 1 - mossAmt;
  const apron = ss(8, 22, x + 6 * n) * ss(t.front + 9, t.front + 4, z + 3 * n) * (1 - ss(0.25, 0.35, t.u));
  rock = Math.max(rock, 0.95 * apron);
  rock = Math.max(rock, ss(0.25, 0.55, t.ledge + 0.2 * n));
  rock = Math.max(rock, ss(0.35, 0.75, t.knoll + 0.5 * n2) * ss(0.05, 0.3, t.knoll));
  const outMask = ss(-15, 5, z) * (x < 0 ? ss(2.5, 5, z) : 1);
  rock = Math.max(rock, 0.85 * ss(0.5, 0.7, fbm(x * 0.33 + 40, z * 0.33 + 17)) * outMask);
  let g = 0.5 + 0.55 * fbm(x * 0.3 - 5, z * 0.3 + 13) + 0.25 * n2;
  if (x > -12 && z < 1) g -= 0.25;
  const grass = (1 - rock) * clamp(g + faceRock * mossAmt, 0, 1);
  return { rock, grass };
}

export function heightAt(x, z) {
  return evalTerrain(x, z).h;
}

export function zoneAt(x, z) {
  return zoneFromTerms(x, z, evalTerrain(x, z));
}

export function mixAt(x, z) {
  return mixFromTerms(x, z, evalTerrain(x, z));
}

export const LANDMARKS = {
  tallSnag: { x: 0, z: 0, height: 12.6 },
  stump: { x: 0.5, z: 6.5, height: 5.5 },
  snagA: { x: 15, z: 1.4, height: 12, leanDeg: 8 },
  snagB: { x: 20, z: 2, height: 10.4 },
  faceTrunk: { x: -4.5, z: -27.5, height: 6.5, leanDeg: -10 },
  isolatedPine: { x: -5, z: -83, height: 13 },
  leftConifers: [
    { x: -44, z: -27, height: 10.5 },
    { x: -41, z: -30, height: 9.5 },
    { x: -46, z: -31, height: 9 },
    { x: -38, z: -25, height: 7 },
    { x: -49, z: -34, height: 8.5 },
    { x: -36, z: -33, height: 6.5 },
    { x: -52, z: -38, height: 8 },
  ],
  skylineConifers: [
    { x: -38, z: -78, height: 9.5 },
    { x: -34, z: -84, height: 11 },
    { x: -30, z: -76, height: 8.5 },
    { x: -26, z: -88, height: 10.5 },
    { x: -22, z: -80, height: 12 },
    { x: -17, z: -86, height: 10 },
    { x: -13, z: -78, height: 9 },
    { x: -9, z: -90, height: 11.5 },
    { x: 2, z: -84, height: 8.5 },
    { x: 23, z: -83, height: 8 },
  ],
  distantRidge: { x: 2700, y: -110, z: -3000, width: 4600, height: 450, depth: 200 },
};

const TEXTURE_PATHS = {
  rockDiff: 'assets/rock_boulder_dry_diff_1k.jpg',
  rockNorm: 'assets/rock_boulder_dry_nor_1k.jpg',
  grassDiff: 'assets/grass_ground_diff_1k.jpg',
  burnDiff: 'assets/burned_ground_01_diff_1k.jpg',
};

function buildAxisLines(minVal, coreMin, coreMax, maxVal, step, growth) {
  const neg = [];
  let v = coreMin;
  let s = step * growth;
  while (v > minVal) {
    v = Math.max(minVal, v - s);
    neg.push(v);
    s *= growth;
  }
  neg.reverse();

  const lines = neg;
  const count = Math.round((coreMax - coreMin) / step);
  for (let i = 0; i <= count; i++) {
    lines.push(coreMin + i * step);
  }

  v = coreMax;
  s = step * growth;
  while (v < maxVal) {
    v = Math.min(maxVal, v + s);
    lines.push(v);
    s *= growth;
  }
  return lines;
}

function createTerrainMaterial(textures) {
  const material = new THREE.MeshLambertMaterial({ vertexColors: true });
  material.customProgramCacheKey = () => 'terrain-triplanar-v2';

  material.onBeforeCompile = (shader) => {
    shader.uniforms.uRockDiff = { value: textures.rockDiff };
    shader.uniforms.uRockNorm = { value: textures.rockNorm };
    shader.uniforms.uGrassDiff = { value: textures.grassDiff };
    shader.uniforms.uBurnDiff = { value: textures.burnDiff };
    shader.uniforms.uNoise = { value: textures.noiseTex };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
attribute vec3 aMix;
attribute float aStrata;
varying vec3 vWPos;
varying vec3 vWNrm;
varying vec3 vMix;
varying float vStrata;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
vWPos = position;
vWNrm = normal;
vMix = aMix;
vStrata = aStrata;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
const vec3 ROCK_TINT = vec3(1.20, 1.19, 1.15);
const vec3 GRASS_TINT = vec3(0.80, 0.84, 0.60);
const vec3 BURN_TINT = vec3(0.60, 0.55, 0.60);
uniform sampler2D uRockDiff;
uniform sampler2D uRockNorm;
uniform sampler2D uGrassDiff;
uniform sampler2D uBurnDiff;
uniform sampler2D uNoise;
varying vec3 vWPos;
varying vec3 vWNrm;
varying vec3 vMix;
varying float vStrata;

vec3 triplanarSample(sampler2D tex, vec3 pos, vec3 bw, float scale, float uvOff) {
  return texture2D(tex, pos.zy / scale + uvOff).rgb * bw.x
       + texture2D(tex, pos.xz / scale + uvOff).rgb * bw.y
       + texture2D(tex, pos.xy / scale + uvOff).rgb * bw.z;
}`
      )
      .replace(
        '#include <map_fragment>',
        `vec3 nW = normalize(vWNrm);
vec3 bw = pow(abs(nW), vec3(4.0));
bw /= (bw.x + bw.y + bw.z + 1e-5);

vec4 nzA = texture2D(uNoise, vWPos.xz / 23.0);
vec4 nzB = texture2D(uNoise, vWPos.xz / 6.1 + 0.31);

vec3 rockSmall = triplanarSample(uRockDiff, vWPos, bw, 5.0, 0.0);
vec3 rockLarge = triplanarSample(uRockDiff, vWPos, bw, 19.0, 0.37);
vec3 rockCol = mix(rockSmall, rockLarge, 0.4) * ROCK_TINT;
rockCol = mix(vec3(dot(rockCol, vec3(0.3333))), rockCol, 0.22) * vec3(1.16, 1.12, 1.05);
float st = sin((vWPos.y + 0.30 * vWPos.x) * 1.3 + 2.0 * sin(vWPos.x * 0.21));
rockCol *= mix(vec3(0.96, 0.97, 0.99), vec3(1.08, 1.01, 0.90), smoothstep(0.3, 0.95, st));
rockCol *= 0.88 + 0.24 * nzA.g;
rockCol *= vec3( 0.72, 0.74, 0.84 );
rockCol *= mix( 0.60, 1.08, nzA.b );

vec3 grassSmall = texture2D(uGrassDiff, vWPos.xz / 2.7).rgb;
vec3 grassLarge = texture2D(uGrassDiff, vWPos.xz / 11.0 + 0.37).rgb;
vec3 grassCol = mix(grassSmall, grassLarge, 0.4) * GRASS_TINT;
grassCol = mix( vec3( dot( grassCol, vec3( 0.3333 ) ) ), grassCol, 0.55 ) * vec3( 0.78, 0.92, 0.74 );

vec3 burnSmall = texture2D(uBurnDiff, vWPos.xz / 1.8).rgb;
vec3 burnLarge = texture2D(uBurnDiff, vWPos.xz / 7.0 + 0.37).rgb;
vec3 burnCol = mix(burnSmall, burnLarge, 0.4) * BURN_TINT;
burnCol = mix(vec3(dot(burnCol, vec3(0.3333))), burnCol, 0.3) * vec3(0.80, 0.78, 0.84);
burnCol = mix( vec3( dot( burnCol, vec3( 0.3333 ) ) ), burnCol, 0.55 ) * vec3( 1.9, 1.9, 1.85 );

float detailVal = dot(burnSmall, vec3(0.2126, 0.7152, 0.0722)) - 0.3;
float rw = smoothstep(0.38, 0.62, vMix.x + 0.5 * detailVal);
float gw = smoothstep(0.3, 0.7, vMix.y / max(1.0 - vMix.x, 0.05) + 0.6 * detailVal);

float loose = 1.0 - smoothstep(0.1, 0.3, vMix.z);
float pieces = smoothstep(0.40, 0.56, nzB.r + 0.5 * (nzA.a - 0.5) + 0.4 * detailVal);
rw *= mix(1.0, pieces, 0.85 * loose);
float rl = dot(rockCol, vec3(0.3333));
rockCol = mix(rockCol, vec3(rl) * vec3(0.84, 0.84, 0.83) * (0.85 + 0.3 * nzB.g), 0.8 * loose);

vec3 albedo = mix(mix(burnCol, grassCol, gw), rockCol, rw);

float crkBig = smoothstep(0.955, 0.985, 1.0 - abs(2.0 * nzA.b - 1.0)) * smoothstep(0.35, 0.5, nzA.r);
float crkSmall = smoothstep(0.93, 0.975, 1.0 - abs(2.0 * nzB.b - 1.0)) * smoothstep(0.4, 0.55, nzB.g);
albedo *= mix(1.0, 0.42, max(crkBig, 0.75 * crkSmall) * rw);

float faceW = rw * (1.0 - loose);
float lineFade = 1.0 - smoothstep(90.0, 130.0, distance(vWPos, cameraPosition));
float q = vWPos.y + 0.30 * vWPos.x + 0.9 * (nzA.r - 0.5) + 0.25 * (nzB.g - 0.5);
float qf = q / 0.8;
float wF = max(fwidth(qf), 1e-4);
float fineL = (1.0 - smoothstep(0.10, 0.10 + wF, abs(fract(qf) - 0.5))) * smoothstep(0.10, 0.35, nzB.r);
float qc = q / 2.1;
float wC = max(fwidth(qc), 1e-4);
float fc = fract(qc);
float coarseL = 1.0 - smoothstep(0.06, 0.06 + wC, abs(fc - 0.5));
float litEdge = smoothstep(0.535, 0.56, fc) * (1.0 - smoothstep(0.60, 0.68, fc));
float qj = (0.9 * vWPos.x - 0.45 * vWPos.z + 3.0 * (nzA.g - 0.5)) / 4.5;
float wJ = max(fwidth(qj), 1e-4);
float jointL = (1.0 - smoothstep(0.02, 0.02 + wJ, abs(fract(qj) - 0.5))) * smoothstep(0.45, 0.55, nzB.a);
float lineK = faceW * lineFade;
albedo *= 1.0 - 0.50 * fineL * lineK;
albedo *= 1.0 - 0.70 * coarseL * lineK;
albedo *= 1.0 + 0.18 * litEdge * lineK;
albedo *= 1.0 - 0.42 * jointL * lineK;

diffuseColor.rgb = albedo;`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `vec3 tNrmX = texture2D(uRockNorm, vWPos.zy / 5.0).xyz * 2.0 - 1.0;
vec3 tNrmY = texture2D(uRockNorm, vWPos.xz / 5.0).xyz * 2.0 - 1.0;
vec3 tNrmZ = texture2D(uRockNorm, vWPos.xy / 5.0).xyz * 2.0 - 1.0;
float nStr = mix(0.3, 1.0, rw);
vec3 uNrmX = vec3(nW.x, nW.y + tNrmX.y * nStr, nW.z + tNrmX.x * nStr);
vec3 uNrmY = vec3(nW.x + tNrmY.x * nStr, nW.y, nW.z + tNrmY.y * nStr);
vec3 uNrmZ = vec3(nW.x + tNrmZ.x * nStr, nW.y + tNrmZ.y * nStr, nW.z);
vec3 nPerturbedWorld = normalize(uNrmX * bw.x + uNrmY * bw.y + uNrmZ * bw.z);
normal = normalize((viewMatrix * vec4(nPerturbedWorld, 0.0)).xyz);`
      );
  };

  return material;
}

function buildTerrainMesh(textures) {
  const xs = buildAxisLines(-700, -70, 80, 800, 0.5, 1.18);
  const zs = buildAxisLines(-800, -100, 45, 90, 0.5, 1.18);

  const nx = xs.length;
  const nz = zs.length;
  const cols = nx - 1;
  const rows = nz - 1;
  const vertCount = nx * nz;

  const positions = new Float32Array(vertCount * 3);
  const colors = new Float32Array(vertCount * 3);
  const aMix = new Float32Array(vertCount * 3);
  const aStrata = new Float32Array(vertCount);

  let p = 0;
  let vi = 0;
  for (let iz = 0; iz < nz; iz++) {
    const z = zs[iz];
    for (let ix = 0; ix < nx; ix++) {
      const x = xs[ix];
      const terms = evalTerrain(x, z);
      const mix = mixFromTerms(x, z, terms);

      positions[p] = x;
      positions[p + 1] = terms.h;
      positions[p + 2] = z;

      aMix[p] = mix.rock;
      aMix[p + 1] = mix.grass;
      aMix[p + 2] = terms.k * terms.faceFade;

      aStrata[vi] = terms.s;

      const macro = 1 + 0.13 * fbm(x * 0.05, z * 0.05);
      const warm = 0.04 * fbm(x * 0.03 + 50, z * 0.03);
      colors[p] = macro * (1 + warm);
      colors[p + 1] = macro;
      colors[p + 2] = macro * (1 - warm);

      p += 3;
      vi++;
    }
  }

  const indices = new Uint32Array(cols * rows * 6);
  let k = 0;
  for (let iz = 0; iz < rows; iz++) {
    for (let ix = 0; ix < cols; ix++) {
      const a = iz * nx + ix;
      const b = a + 1;
      const c = a + nx;
      const d = c + 1;

      indices[k++] = a;
      indices[k++] = c;
      indices[k++] = b;

      indices[k++] = b;
      indices[k++] = c;
      indices[k++] = d;
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.setAttribute('aMix', new THREE.BufferAttribute(aMix, 3));
  geometry.setAttribute('aStrata', new THREE.BufferAttribute(aStrata, 1));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.computeVertexNormals();

  const material = createTerrainMaterial(textures);
  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'terrain';
  return mesh;
}

async function loadTexture(ctx, path, isColor) {
  const tex = await ctx.assets.textureLoader.loadAsync(path);
  if (isColor) {
    tex.colorSpace = THREE.SRGBColorSpace;
  }
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = 8;
  ctx.assets.textures.set(path, tex);
  return tex;
}

export async function build(ctx) {
  const [rockDiff, rockNorm, grassDiff, burnDiff] = await Promise.all([
    loadTexture(ctx, TEXTURE_PATHS.rockDiff, true),
    loadTexture(ctx, TEXTURE_PATHS.rockNorm, false),
    loadTexture(ctx, TEXTURE_PATHS.grassDiff, true),
    loadTexture(ctx, TEXTURE_PATHS.burnDiff, true),
  ]);
  const noiseTex = buildNoiseTexture();

  ctx.scene.add(buildTerrainMesh({ rockDiff, rockNorm, grassDiff, burnDiff, noiseTex }));
}
