import * as THREE from 'three';

function hash2D(ix, iy, seed) {
  let h = (Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return (h >>> 0) / 4294967295;
}

function fade(t) {
  return t * t * t * (t * (t * 6 - 15) + 10);
}

function tileableValueNoise(u, v, period, seed) {
  const fx = u * period;
  const fy = v * period;
  const ix = Math.floor(fx);
  const iy = Math.floor(fy);
  const tx = fade(fx - ix);
  const ty = fade(fy - iy);

  const x0 = ((ix % period) + period) % period;
  const y0 = ((iy % period) + period) % period;
  const x1 = (x0 + 1) % period;
  const y1 = (y0 + 1) % period;

  const v00 = hash2D(x0, y0, seed);
  const v10 = hash2D(x1, y0, seed);
  const v01 = hash2D(x0, y1, seed);
  const v11 = hash2D(x1, y1, seed);

  const a = v00 + (v10 - v00) * tx;
  const b = v01 + (v11 - v01) * tx;
  return a + (b - a) * ty;
}

function buildFbmChannel(size, basePeriod, octaves, seed) {
  const raw = new Float32Array(size * size);
  let minVal = Infinity;
  let maxVal = -Infinity;

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      let sum = 0;
      let amp = 0.5;
      let period = basePeriod;
      for (let o = 0; o < octaves; o++) {
        sum += amp * tileableValueNoise(u, v, period, seed + o * 1013);
        period *= 2;
        amp *= 0.5;
      }
      const idx = y * size + x;
      raw[idx] = sum;
      if (sum < minVal) minVal = sum;
      if (sum > maxVal) maxVal = sum;
    }
  }

  const out = new Uint8Array(size * size);
  const scale = maxVal > minVal ? 255 / (maxVal - minVal) : 0;
  for (let i = 0; i < raw.length; i++) {
    const byte = Math.round((raw[i] - minVal) * scale);
    out[i] = byte < 0 ? 0 : byte > 255 ? 255 : byte;
  }
  return out;
}

function createNoiseTexture() {
  const size = 256;
  const r = buildFbmChannel(size, 4, 4, 17);
  const g = buildFbmChannel(size, 4, 4, 131);
  const b = buildFbmChannel(size, 4, 4, 523);

  const data = new Uint8Array(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    const p = i * 4;
    data[p] = r[i];
    data[p + 1] = g[i];
    data[p + 2] = b[i];
    data[p + 3] = 255;
  }

  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

const VERTEX_SHADER = /* glsl */ `
varying vec3 vDir;
void main() {
  vDir = position;
  vec4 mv = viewMatrix * vec4(position, 0.0);
  gl_Position = projectionMatrix * vec4(mv.xyz, 1.0);
}
`;

const FRAGMENT_SHADER = /* glsl */ `
uniform sampler2D uNoise;
uniform vec3 uSkyHorizon;
uniform vec3 uSkyMid;
uniform vec3 uSkyZenith;
uniform vec3 uCoreLight;
uniform vec3 uCoreDark;
uniform vec3 uCorePale;
uniform vec3 uCloudWhite;
uniform vec3 uStreakWhite;
uniform vec3 uRidgeTop;
uniform vec3 uRidgeLow;

varying vec3 vDir;

void main() {
  vec3 d = normalize(vDir);
  float k = max(-d.z, 0.05);
  float px = d.x / k;
  float py = d.y / k;

  float g = clamp((py - 0.07) / 0.35, 0.0, 1.0);
  vec3 skyCol = mix(uSkyHorizon, uSkyMid, smoothstep(0.0, 0.55, g));
  skyCol = mix(skyCol, uSkyZenith, smoothstep(0.45, 1.0, g));

  vec2 p = vec2(px, py);
  float nA = texture2D(uNoise, p * 0.55 + vec2(0.13, 0.37)).r;
  float nB = texture2D(uNoise, p * 1.9).g;
  float nC = texture2D(uNoise, p * 6.0).b;
  float su = dot(p, vec2(0.93, 0.36));
  float sv = dot(p, vec2(-0.36, 0.93));
  vec3 nS = texture2D(uNoise, vec2(su * 1.3, sv * 6.5) + vec2(0.41, 0.07)).rgb;

  float edgeLine = 0.19 + 0.38 * px;
  float bankD = edgeLine - py;
  bankD += 0.16 * (nA - 0.5) + 0.09 * (nS.r - 0.5) + 0.05 * (nB - 0.5) + 0.025 * (nC - 0.5);
  float leftEnd = smoothstep(0.0, 0.12, px + 0.10 * (nB - 0.5));
  float alpha = smoothstep(0.0, 0.07, bankD) * leftEnd;
  alpha *= mix(0.5 + 0.5 * smoothstep(0.3, 0.7, nS.g), 1.0, smoothstep(0.05, 0.18, bankD));

  float depth = smoothstep(0.0, 0.30, bankD);
  vec3 body = mix(uCoreLight, uCoreDark, clamp(0.55 * depth + 0.45 * smoothstep(0.1, 0.8, px), 0.0, 1.0));
  body *= 0.86 + 0.28 * nB;
  body = mix(body, uCorePale, 0.5 * smoothstep(0.45, 0.75, nA));
  body = mix(body, uCorePale, 0.35 * (1.0 - smoothstep(0.08, 0.20, py)));
  float rim = (1.0 - smoothstep(0.0, 0.05, bankD)) * smoothstep(0.35, 0.65, nS.b);
  float lobe = (1.0 - smoothstep(0.04, 0.30, px)) * (1.0 - smoothstep(0.10, 0.24, py)) * smoothstep(0.35, 0.60, nB);
  float billow = smoothstep(0.58, 0.82, nB) * (1.0 - smoothstep(0.09, 0.20, py)) * smoothstep(0.25, 0.45, px);
  float lightAmt = clamp(0.8 * rim + 0.7 * lobe + 0.6 * billow, 0.0, 0.9);
  vec3 cloudCol = mix(body, uCloudWhite, lightAmt);
  vec3 col = mix(skyCol, cloudCol, alpha);

  vec3 nStreakTex = texture2D(uNoise, vec2(px * 1.5, py * 12.0) + vec2(0.21, 0.43)).rgb;
  float streakNoise = 0.6 * nStreakTex.r + 0.4 * nStreakTex.g;
  float streakCenterY = 0.375 + 0.03 * px + 0.008 * (nStreakTex.b - 0.5);
  float streakDy = (py - streakCenterY) / 0.018;
  float streakBand = exp(-streakDy * streakDy);
  float streakX = smoothstep(-0.46, -0.36, px) * (1.0 - smoothstep(-0.16, -0.06, px));
  float streakAlpha = streakBand * streakX * smoothstep(0.30, 0.78, streakNoise) * 0.45;
  col = mix(col, uStreakWhite, streakAlpha);

  vec3 nPuffTex = texture2D(uNoise, vec2(px * 4.5, py * 9.0) + vec2(0.67, 0.19)).rgb;
  float puffNoise1 = 0.65 * nPuffTex.r + 0.35 * nPuffTex.b;
  vec2 p1 = (vec2(px, py) - vec2(-0.30, 0.15)) / vec2(0.05, 0.016);
  float d1 = length(p1) + 0.45 * (puffNoise1 - 0.5);
  float puffsAlpha = (1.0 - smoothstep(0.35, 1.0, d1)) * 0.55;
  col = mix(col, uCloudWhite, puffsAlpha);

  float ridgeTop = mix(-0.04, 0.05, smoothstep(0.50, 0.80, px)) + 0.010 * (nB - 0.5);
  float ridge = 1.0 - smoothstep(ridgeTop - 0.003, ridgeTop + 0.003, py);
  vec3 ridgeCol = mix(uRidgeTop, uRidgeLow, smoothstep(0.0, 0.25, ridgeTop - py));
  col = mix(col, ridgeCol, ridge);

  gl_FragColor = vec4(col, 1.0);
  #include <colorspace_fragment>
}
`;

export async function build(ctx) {
  const noiseTexture = createNoiseTexture();
  const geometry = new THREE.SphereGeometry(1000, 48, 24);
  const material = new THREE.ShaderMaterial({
    vertexShader: VERTEX_SHADER,
    fragmentShader: FRAGMENT_SHADER,
    uniforms: {
      uNoise: { value: noiseTexture },
      uSkyHorizon: { value: new THREE.Color('#8cc0ee') },
      uSkyMid: { value: new THREE.Color('#3d86dc') },
      uSkyZenith: { value: new THREE.Color('#1d60c8') },
      uCoreLight: { value: new THREE.Color('#8497b8') },
      uCoreDark: { value: new THREE.Color('#566a8e') },
      uCorePale: { value: new THREE.Color('#a9b6cc') },
      uCloudWhite: { value: new THREE.Color('#eef1f6') },
      uStreakWhite: { value: new THREE.Color('#eef2f8') },
      uRidgeTop: { value: new THREE.Color('#3f5271') },
      uRidgeLow: { value: new THREE.Color('#5f7392') },
    },
    side: THREE.BackSide,
    depthWrite: false,
    depthTest: false,
    fog: false,
    toneMapped: false,
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'sky';
  mesh.renderOrder = -1000;
  mesh.frustumCulled = false;
  mesh.castShadow = false;
  mesh.receiveShadow = false;

  ctx.scene.add(mesh);
}
