import * as THREE from 'three';
import { heightAt } from './rocks.js';

const WATER_VERTEX_SHADER = /* glsl */ `
varying vec3 vWorldPos;

void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const WATER_FRAGMENT_SHADER = /* glsl */ `
uniform float uTime;
uniform sampler2D uShore;

varying vec3 vWorldPos;

const float STEEP = 1.0;
const float DIFF_STEP = 0.08;

const mat2 ROT1 = mat2(0.93937, 0.34290, -0.34290, 0.93937);
const mat2 ROT2 = mat2(0.82534, -0.56464, 0.56464, 0.82534);
const mat2 ROT3 = mat2(0.45360, 0.89121, -0.89121, 0.45360);

float rampT(float a, float b, float x) {
  return clamp((x - a) / (b - a), 0.0, 1.0);
}

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  float a = hash12(i);
  float b = hash12(i + vec2(1.0, 0.0));
  float c = hash12(i + vec2(0.0, 1.0));
  float d = hash12(i + vec2(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y) * 2.0 - 1.0;
}

float rippleHeight(vec2 q, float t, vec4 w) {
  float h = 0.0;
  if (w.x > 0.001) {
    h += (0.045 * w.x) * noise(ROT1 * ((q - vec2(0.30, 0.02) * t) / vec2(3.0, 2.2)) + vec2(13.7, 29.3));
  }
  if (w.y > 0.001) {
    h += (0.028 * w.y) * noise(ROT2 * ((q - vec2(0.30, 0.02) * t) / vec2(1.5, 1.1)) + vec2(-41.2, 17.8));
  }
  if (w.z > 0.001) {
    h += (0.016 * w.z) * noise(ROT3 * ((q - vec2(0.30, 0.02) * t) / vec2(1.2, 0.8)) + vec2(73.1, -52.4));
  }
  return h;
}

void main() {
  vec3 p = vWorldPos;

  vec2 shoreUv = vec2((p.x + 120.0) / 220.0, (p.z + 80.0) / 220.0);
  float depth = 1.5;
  if (shoreUv.x >= 0.0 && shoreUv.x <= 1.0 && shoreUv.y >= 0.0 && shoreUv.y <= 1.0) {
    float hShore = texture2D(uShore, shoreUv).r * 3.0 - 1.5;
    depth = -hShore;
  }

  vec2 drift = vec2(0.30, 0.02) * uTime;   // the ONE drift of the whole water pattern, to the right
  vec2 q = p.xz + 1.3 * vec2(
    noise((p.xz - drift) * 0.21 + 7.1),
    noise((p.xz - drift) * 0.21 - 3.7)
  );

  float footprint = max(fwidth(p.x), fwidth(p.z));
  vec4 w = vec4(
    1.0 - smoothstep(0.50, 1.60, footprint),
    1.0 - smoothstep(0.25, 0.80, footprint),
    1.0 - smoothstep(0.10, 0.35, footprint),
    0.0
  );

  float h0 = rippleHeight(q, uTime, w);
  float dHdx = (rippleHeight(q + vec2(DIFF_STEP, 0.0), uTime, w) - h0) / DIFF_STEP;
  float dHdz = (rippleHeight(q + vec2(0.0, DIFF_STEP), uTime, w) - h0) / DIFF_STEP;
  vec3 n = normalize(vec3(-dHdx * STEEP, 1.0, -dHdz * STEEP));

  vec3 v = normalize(p - cameraPosition);
  vec3 r = reflect(v, n);
  float cosT = clamp(dot(-v, n), 0.0, 1.0);

  float far = smoothstep(90.0, 260.0, distance(p.xz, vec2(0.0, 30.0)));
  vec3 lowCol = mix(
    vec3(106.0, 112.0, 125.0) / 255.0,
    vec3(227.0, 189.0, 158.0) / 255.0,
    far
  );

  vec3 reflected = lowCol;
  reflected = mix(reflected, vec3(163.0, 166.0, 179.0) / 255.0, rampT(-0.12, 0.0, r.y));
  reflected = mix(reflected, vec3(207.0, 203.0, 208.0) / 255.0, rampT(0.0, 0.10, r.y));
  reflected = mix(reflected, vec3(169.0, 172.0, 186.0) / 255.0, rampT(0.10, 0.30, r.y));
  reflected = mix(reflected, vec3(131.0, 136.0, 152.0) / 255.0, rampT(0.30, 1.0, r.y));

  float F = clamp(0.25 + 0.75 * pow(1.0 - cosT, 2.0), 0.0, 1.0);
  vec3 col = mix(vec3(93.0, 104.0, 116.0) / 255.0, reflected, F);
  col = mix(col, vec3(96.0, 102.0, 120.0) / 255.0, 0.70);   // mid-tone slate base

  // ONE advected coordinate: every pattern below rides on it, so all features travel rigidly to the right (+x) at 0.7 m/s
  vec2 adv = p.xz - drift;
  adv += 0.45 * vec2(noise(adv * 0.23 + 7.1), noise(adv * 0.23 - 3.7));     // the warp travels with the pattern
  float nearFade = 1.0 - 0.75 * smoothstep(90.0, 220.0, distance(p.xz, cameraPosition.xz));   // calmer far sea
  float wA = 1.0 - smoothstep(1.2, 3.5, footprint);
  float wB = 1.0 - smoothstep(0.5, 1.5, footprint);

  // swell patches: light crests and dark troughs
  float s = 0.85 * wA * noise(adv / vec2(2.6, 2.2) + vec2(31.4, -12.9))
          + 0.20 * wB * noise(ROT2 * (adv / vec2(1.5, 2.0)) + vec2(-57.3, 44.1));
  col = mix(col, vec3(170.0, 174.0, 188.0) / 255.0, 0.36 * nearFade * smoothstep(0.22, 0.58, s));   // soft light crests
  col = mix(col, vec3(60.0, 66.0, 84.0) / 255.0, 0.80 * nearFade * smoothstep(0.00, 0.35, -s));    // dark slate troughs

  // dark slate water against the rocks
  col = mix(col, vec3(56.0, 60.0, 78.0) / 255.0, 0.70 * (1.0 - smoothstep(0.05, 0.60, depth)));

  // short crisp white foam dashes on open water, travelling with the swell
  float fl = noise(adv / vec2(1.7, 2.6) + vec2(91.0, 3.0));
  float flecks = smoothstep(0.48, 0.70, fl) * wB * nearFade;

  // broken lace that travels along the shore
  float lace = smoothstep(0.00, 0.40, noise(adv / vec2(1.3, 1.6) + vec2(5.0, -9.0)));

  // shoreline wash: the foam fringe at the rock edge breathes in and out every 4.5 s
  float breath = sin(6.2832 * (uTime / 4.5 + 0.20 * noise(p.xz * 0.12 + 20.0)));   // -1 to 1
  float run = 0.42 + 0.27 * breath;                                         // foam reaches 0.15 to 0.69 m depth
  float band = 1.0 - smoothstep(0.6 * run, run, depth);
  // foam ring around the dark rock in the water at (x -8.5, z 71)
  float eRock = length((p.xz - vec2(-8.5, 71.0)) / vec2(2.3, 2.0));
  float ring = 1.0 - smoothstep(0.80, 1.20 + 0.12 * breath, eRock);
  float foam = clamp(max(max(band, ring) * (0.30 + 0.70 * lace), 0.72 * flecks), 0.0, 1.0);
  col = mix(col, vec3(222.0, 223.0, 230.0) / 255.0, 0.85 * foam);           // soft pale foam #dedfe6

  col = mix(
    col,
    vec3(230.0, 188.0, 156.0) / 255.0,
    smoothstep(350.0, 1500.0, distance(p, cameraPosition))
  );

  col = clamp(col, 0.0, 1.0);
  gl_FragColor = vec4(pow(col, vec3(2.2)), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

let waterMaterial = null;
let startMs = 0;

function buildShoreTexture() {
  const size = 512;
  const data = new Uint8Array(size * size);

  for (let j = 0; j < size; j++) {
    const z = -80 + ((j + 0.5) / size) * 220;
    const rowOffset = j * size;
    for (let i = 0; i < size; i++) {
      const x = -120 + ((i + 0.5) / size) * 220;
      let h = heightAt(x, z);
      const e = Math.hypot((x + 8.5) / 1.6, (z - 71) / 0.9);
      h = Math.max(h, 0.25 - 1.5 * (e - 0.9));
      const norm = Math.min(1, Math.max(0, (h + 1.5) / 3));
      data[rowOffset + i] = Math.round(norm * 255);
    }
  }

  const tex = new THREE.DataTexture(data, size, size, THREE.RedFormat, THREE.UnsignedByteType);
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.flipY = false;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

export async function build(ctx) {
  const shoreTex = buildShoreTexture();

  const geo = new THREE.PlaneGeometry(4000, 4000, 1, 1);
  geo.rotateX(-Math.PI / 2);

  waterMaterial = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uShore: { value: shoreTex },
    },
    vertexShader: WATER_VERTEX_SHADER,
    fragmentShader: WATER_FRAGMENT_SHADER,
    transparent: false,
    fog: false,
    toneMapped: false,
  });

  const mesh = new THREE.Mesh(geo, waterMaterial);
  mesh.name = 'water';
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  ctx.scene.add(mesh);

  startMs = performance.now();
}

export function update(ctx, timeSeconds, deltaSeconds) {
  if (waterMaterial) {
    waterMaterial.uniforms.uTime.value = (performance.now() - startMs) / 1000;
  }
}
