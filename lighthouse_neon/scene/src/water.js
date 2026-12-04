import * as THREE from 'three';
import { heightAt } from './rocks.js';
import { INVERSE_ACES_GLSL } from './sky.js';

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
uniform float uExposure;

varying vec3 vWorldPos;
${INVERSE_ACES_GLSL}

const float STEEP = 2.15;
const float DIFF_STEP = 0.04;

const mat2 ROT1 = mat2(0.93937, 0.34290, -0.34290, 0.93937);
const mat2 ROT2 = mat2(0.82534, -0.56464, 0.56464, 0.82534);
const mat2 ROT3 = mat2(0.45360, 0.89121, -0.89121, 0.45360);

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

float rippleHeight(vec2 q1, vec2 q2, vec2 q3, vec3 w) {
  float h = 0.0;
  if (w.x > 0.001) {
    h += (0.024 * w.x) * noise(ROT1 * (q1 / vec2(1.1, 2.4)) + vec2(13.7, 29.3));
  }
  if (w.y > 0.001) {
    h += (0.024 * w.y) * noise(ROT2 * (q2 / vec2(0.6, 1.4)) + vec2(-41.2, 17.8));
  }
  if (w.z > 0.001) {
    h += (0.013 * w.z) * noise(ROT3 * (q3 / vec2(0.28, 0.8)) + vec2(73.1, -52.4));
  }
  return h;
}

void main() {
  vec3 wp = vWorldPos;

  // Single rigid drift for the entire water body
  vec2 flow = vec2(0.60, 0.0);
  vec2 p = vWorldPos.xz - flow * uTime;

  vec2 shoreUv = vec2((wp.x + 120.0) / 220.0, (wp.z + 80.0) / 220.0);
  float s = 1.5;
  if (shoreUv.x >= 0.0 && shoreUv.x <= 1.0 && shoreUv.y >= 0.0 && shoreUv.y <= 1.0) {
    float hShore = texture2D(uShore, shoreUv).r * 3.0 - 1.5;
    s = -hShore;
  }

  float fx = fwidth(wp.x);
  float fz = fwidth(wp.z);
  float footprint = max(fx, fz);
  float nearW = 1.0 - smoothstep(1.2, 3.5, footprint);

  // Anisotropic per-octave anti-aliasing weights
  vec3 w = vec3(
    1.0 - smoothstep(0.45, 0.95, max(fx / 1.1, fz / 2.4)),
    1.0 - smoothstep(0.45, 0.95, max(fx / 0.6, fz / 1.4)),
    1.0 - smoothstep(0.45, 0.95, max(fx / 0.28, fz / 0.8))
  );

  // Broad patches sliding rigidly with p
  float pN = noise(p / vec2(1.7, 3.0) + vec2(5.3, 8.1)) + 0.35 * noise(p / vec2(0.8, 1.2) + vec2(-17.4, 3.9));
  float patchVal = smoothstep(-0.05, 0.55, pN);
  float ampScale = 1.0;

  // All three ripple octaves and domain warps derived solely from p
  vec2 q1 = p + 0.45 * vec2(
    noise(p * 0.27 + vec2(7.1, -2.3)),
    noise(p * 0.27 + vec2(-3.7, 8.4))
  );
  vec2 q2 = p + 0.22 * vec2(
    noise(p * 0.42 + vec2(11.3, 4.1)),
    noise(p * 0.42 + vec2(-5.9, -6.2))
  );
  vec2 q3 = p;

  float h0 = rippleHeight(q1, q2, q3, w);
  float dHdx = (rippleHeight(q1 + vec2(DIFF_STEP, 0.0), q2 + vec2(DIFF_STEP, 0.0), q3 + vec2(DIFF_STEP, 0.0), w) - h0) / DIFF_STEP;
  float dHdz = (rippleHeight(q1 + vec2(0.0, DIFF_STEP), q2 + vec2(0.0, DIFF_STEP), q3 + vec2(0.0, DIFF_STEP), w) - h0) / DIFF_STEP;
  float steepness = STEEP * ampScale;
  vec3 n = normalize(vec3(-dHdx * steepness, 1.0, -dHdz * steepness));

  vec3 v = normalize(wp - cameraPosition);
  vec3 r = reflect(v, n);
  float slopeSignal = r.y + v.y;

  // Display colours (neutral steel-grey palette)
  vec3 cDark    = vec3(0.204, 0.212, 0.231);         // #34363b dark patches and troughs
  vec3 cPale    = vec3(0.478, 0.486, 0.510);         // #7a7c82 pale patches
  vec3 cSkyTint = vec3(0.560, 0.565, 0.585);         // #8f9095 neutral steel reflection tint
  vec3 cGlint   = vec3(0.690, 0.690, 0.700);         // #b0b0b3 soft diffuse grey-silver highlights
  vec3 cWetRock = vec3(44.0, 38.0, 35.0) / 255.0;    // #2c2623 irregular dark wet rock edge
  vec3 cFoam    = vec3(203.0, 191.0, 182.0) / 255.0; // #cbbfb6 broken shoreline foam

  // Base body from broad patches
  vec3 col = mix(cDark, cPale, patchVal);

  // Fine mottled texture painted into the colour, weaker than the broad patches
  float m1 = noise(ROT2 * (p / vec2(0.55, 1.6)) + vec2(21.4, -7.9));
  float m2 = noise(ROT1 * (p / vec2(0.26, 0.8)) + vec2(-33.1, 12.6));
  float mott = 0.6 * m1 * w.y + 0.4 * m2 * w.z;
  col *= 1.0 + 0.30 * mott;
  float sheen = smoothstep(0.15, 0.65, mott + 0.35 * (patchVal - 0.5));
  col = mix(col, cGlint, 0.08 * sheen * nearW);

  // Subtle trough shading and soft crest reflection
  float trough = smoothstep(0.0, -0.18, slopeSignal);
  col = mix(col, cDark, 0.20 * trough * nearW);
  float softLift = smoothstep(-0.02, 0.25, slopeSignal);
  col = mix(col, cSkyTint, 0.10 * softLift * nearW);

  // Soft diffuse highlights
  float glint = smoothstep(0.08, 0.38, slopeSignal);
  col = mix(col, cGlint, 0.20 * glint * nearW);

  // Darken water toward rocks as a multiplier so texture is preserved
  float rockDark = 1.0 - smoothstep(0.05, 0.50, s);
  col *= mix(1.0, 0.55, rockDark);

  // Static irregular waterline between rocks
  float waterline = 0.02 + 0.05 * (0.5 + 0.5 * noise(vec2(vWorldPos.x * 0.7, vWorldPos.z * 0.3) + vec2(31.0)));

  // Fixed-width screen-pixel foam band along the waterline (shallow only)
  float gradS = max(fwidth(s), 0.0005);
  float pxToShore = (s - waterline) / gradS;
  float foamBand = (1.0 - smoothstep(1.0, 3.0, pxToShore)) * (1.0 - smoothstep(0.06, 0.12, s));

  // Traveling shoreline wash gates foam segment strength without changing band width
  float wash = 0.5 + 0.5 * noise(vec2(vWorldPos.x * 0.35 - uTime * 0.28, vWorldPos.z * 0.2));
  float washGate = mix(0.2, 1.0, smoothstep(0.35, 0.70, wash));

  // Broken foam flecks drifting rigidly with p
  float laceCoarse = noise(p / vec2(0.90, 1.50) + vec2(5.0, -9.0));
  float laceFine = noise(p / vec2(0.32, 0.55) + vec2(-14.2, 8.7));
  float lace = smoothstep(0.10, 0.40, laceCoarse + 0.25 * laceFine);
  float foam = clamp(foamBand * lace * washGate, 0.0, 1.0);
  col = mix(col, cFoam, 0.55 * foam);

  // water close under the shoreline rocks reflects them: darkest at the far side of the cove
  col *= mix(0.50, 1.0, smoothstep(61.5, 66.5, wp.z));

  // Output dark wet rock inside the irregular waterline
  float wetRock = 1.0 - smoothstep(waterline - 0.008, waterline + 0.008, s);
  col = mix(col, cWetRock, wetRock);

  // Far out the sea takes the horizon glow
  float far = smoothstep(90.0, 260.0, distance(wp.xz, vec2(0.0, 30.0)));
  col = mix(col, vec3(217.0, 184.0, 158.0) / 255.0, 0.80 * far);
  col = mix(col, vec3(230.0, 188.0, 156.0) / 255.0, smoothstep(350.0, 1500.0, distance(wp, cameraPosition)));

  col = clamp(col, 0.0, 1.0);
  gl_FragColor = vec4(inverseACES(pow(col, vec3(2.2)), uExposure), 1.0);
}
`;

const SHORE_ROCKS = [
  [-8.5, 71.0, 1.6, 0.9],   // the rock in the water
  [-11.5, 59.5, 2.0, 1.1],
  [-7.5, 60.6, 2.4, 1.0],
  [-2.5, 59.8, 2.3, 1.1],
  [1.5, 61.0, 2.6, 1.0],
  [6.5, 59.5, 2.4, 1.2],
  [11.5, 60.8, 2.7, 1.1],
];

let waterMaterial = null;

function buildShoreTexture() {
  const size = 512;
  const data = new Uint8Array(size * size);

  for (let j = 0; j < size; j++) {
    const z = -80 + ((j + 0.5) / size) * 220;
    const rowOffset = j * size;
    for (let i = 0; i < size; i++) {
      const x = -120 + ((i + 0.5) / size) * 220;
      let h = heightAt(x, z);
      for (let k = 0; k < SHORE_ROCKS.length; k++) {
        const [cx, cz, a, b] = SHORE_ROCKS[k];
        const e = Math.hypot((x - cx) / a, (z - cz) / b);
        h = Math.max(h, 1.8 * (1.04 - e));
      }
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
      uExposure: { value: ctx.renderer.toneMappingExposure },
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
}

export function update(ctx, timeSeconds, deltaSeconds) {
  if (waterMaterial) {
    waterMaterial.uniforms.uTime.value = timeSeconds;
    waterMaterial.uniforms.uExposure.value = ctx.renderer.toneMappingExposure;
  }
}
