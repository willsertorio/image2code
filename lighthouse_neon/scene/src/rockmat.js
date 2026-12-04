import * as THREE from 'three';

function computeLinearAverage(tex, fallbackHex) {
  const color = new THREE.Color();
  try {
    const canvas = document.createElement('canvas');
    canvas.width = 16;
    canvas.height = 16;
    const c2d = canvas.getContext('2d');
    c2d.drawImage(tex.image, 0, 0, 16, 16);
    const { data } = c2d.getImageData(0, 0, 16, 16);
    let r = 0;
    let g = 0;
    let b = 0;
    const count = 16 * 16;
    for (let i = 0; i < data.length; i += 4) {
      r += data[i];
      g += data[i + 1];
      b += data[i + 2];
    }
    const scale = 1 / (count * 255);
    color.setRGB(r * scale, g * scale, b * scale, THREE.SRGBColorSpace);
  } catch {
    color.set(fallbackHex);
  }
  return new THREE.Vector3(
    Math.max(0.02, color.r),
    Math.max(0.02, color.g),
    Math.max(0.02, color.b)
  );
}

const VERT_COMMON = /* glsl */ `#include <common>
varying vec3 vRockPos;
varying vec3 vRockNrm;`;

const VERT_BEGIN = /* glsl */ `#include <begin_vertex>
vRockPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
vRockNrm = normalize(mat3(modelMatrix) * objectNormal);`;

const FRAG_COMMON = /* glsl */ `#include <common>
varying vec3 vRockPos;
varying vec3 vRockNrm;
uniform sampler2D uDryD;
uniform sampler2D uDryN;
uniform sampler2D uCrkD;
uniform sampler2D uCrkN;
uniform sampler2D uDrkD;
uniform sampler2D uDrkN;
uniform vec3 uDryAvg;
uniform vec3 uCrkAvg;
uniform vec3 uDrkAvg;
vec3 gZone;
vec3 gTw;
float gWet;
float rockHash(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
float rockNoise(vec2 p) {            // value noise, -1..1
  vec2 i = floor(p); vec2 f = fract(p); vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(rockHash(i), rockHash(i + vec2(1.0, 0.0)), u.x), mix(rockHash(i + vec2(0.0, 1.0)), rockHash(i + vec2(1.0, 1.0)), u.x), u.y) * 2.0 - 1.0;
}
vec3 triDiff(sampler2D t, vec3 p, vec3 w, float s) {
  return texture2D(t, p.zy * s).rgb * w.x + texture2D(t, p.xz * s).rgb * w.y + texture2D(t, p.xy * s).rgb * w.z;
}
vec3 triNormal(sampler2D t, vec3 p, vec3 n, vec3 w, float s, float strength) {   // whiteout blend, returns a WORLD normal
  vec3 tx = texture2D(t, p.zy * s).xyz * 2.0 - 1.0;
  vec3 ty = texture2D(t, p.xz * s).xyz * 2.0 - 1.0;
  vec3 tz = texture2D(t, p.xy * s).xyz * 2.0 - 1.0;
  tx.xy *= strength; ty.xy *= strength; tz.xy *= strength;
  tx = vec3(tx.xy + n.zy, abs(tx.z) * n.x);
  ty = vec3(ty.xy + n.xz, abs(ty.z) * n.y);
  tz = vec3(tz.xy + n.xy, abs(tz.z) * n.z);
  return normalize(tx.zyx * w.x + ty.xzy * w.y + tz.xyz * w.z);
}
vec2 rockHash2(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}
float rockCells(vec2 p) {            // jittered Voronoi, returns F2 - F1 (0 on cell borders)
  vec2 ci = floor(p); vec2 cf = fract(p);
  float d1 = 8.0; float d2 = 8.0;
  for (int yy = -1; yy <= 1; yy++) {
    for (int xx = -1; xx <= 1; xx++) {
      vec2 g = vec2(float(xx), float(yy));
      vec2 r = g + 0.15 + 0.7 * rockHash2(ci + g) - cf;
      float d = dot(r, r);
      if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) { d2 = d; }
    }
  }
  return sqrt(d2) - sqrt(d1);
}
float rockJoint(vec2 p, float w, float aa) {   // 1 on a joint line, 0 elsewhere
  return 1.0 - smoothstep(w, w + aa, rockCells(p));
}`;

const FRAG_COLOR = /* glsl */ `#include <color_fragment>
vec3 rp = vRockPos;
vec3 rn = normalize(vRockNrm);
vec3 tw = pow(abs(rn), vec3(4.0)); tw /= (tw.x + tw.y + tw.z);
vec3 rp2 = vec3(0.80 * rp.x - 0.60 * rp.z, rp.y, 0.60 * rp.x + 0.80 * rp.z) + vec3(13.7, 5.3, -8.1);
vec3 rn2 = vec3(0.80 * rn.x - 0.60 * rn.z, rn.y, 0.60 * rn.x + 0.80 * rn.z);
vec3 tw2 = pow(abs(rn2), vec3(4.0)); tw2 /= (tw2.x + tw2.y + tw2.z);

vec3 vc = diffuseColor.rgb;
float lum = dot(vc, vec3(0.2126, 0.7152, 0.0722));
float mx = max(vc.r, max(vc.g, vc.b));
float mn = min(vc.r, min(vc.g, vc.b));
float sat = (mx - mn) / max(mx, 0.001);
float nWet = 0.6 * rockNoise(rp.xz * 0.9) + 0.4 * rockNoise(rp.xz * 0.23 + 17.0);
float wet = 1.0 - smoothstep(0.55, 1.50, rp.y + 0.50 * nWet);        // wider ragged wet band above the sea
float wDark = max(wet, 1.0 - smoothstep(0.03, 0.09, lum));
float wDome = (1.0 - wDark) * (1.0 - smoothstep(0.30, 0.50, sat));
float wSlope = max(0.0, 1.0 - wDark - wDome);
gZone = vec3(wDome, wSlope, wDark); gTw = tw; gWet = wet;

// texture detail: finer and weaker than before, grey only on the slopes
vec3 dDry = triDiff(uDryD, rp, tw, 1.0 / 4.0) / uDryAvg;
dDry *= mix(vec3(1.0), triDiff(uDryD, rp2, tw2, 1.0 / 15.0) / uDryAvg, 0.6);
dDry = mix(vec3(1.0), dDry, 0.75);
vec3 dCrk = triDiff(uCrkD, rp, tw, 1.0 / 3.5) / uCrkAvg;
dCrk *= mix(vec3(1.0), triDiff(uCrkD, rp2, tw2, 1.0 / 13.0) / uCrkAvg, 0.6);
dCrk = mix(vec3(1.0), vec3(dot(dCrk, vec3(0.3333))), 0.55);
vec3 dDrk = mix(vec3(1.0), triDiff(uDrkD, rp2, tw2, 1.0 / 5.0) / uDrkAvg, 0.6);
vec3 detail = clamp(dDry * wDome + dCrk * wSlope + dDrk * wDark, 0.3, 1.8);
float macro = 1.0 + 0.16 * rockNoise(rp.xz * 0.07 + 3.0) + 0.10 * rockNoise(rp.xz * 0.31 - 11.0);

// zone colours (linear): muted tan slopes, warmer foreground boulders, pale warm grey dome with tan stains low down
float rkFg = smoothstep(64.0, 70.0, rp.z);                           // 1 on the foreground boulders near the camera
float hiPale = smoothstep(3.0, 9.0, rp.y);
vec3 slopeCol = mix(vec3(lum), vc, mix(mix(0.78, 0.58, hiPale), 0.96, rkFg)) * mix(mix(1.00, 1.20, hiPale), 1.12, rkFg);
float rkStain = smoothstep(0.05, 0.55, rockNoise(rp.xz * 0.21 + 41.0)) * (1.0 - smoothstep(4.5, 8.5, rp.y));
vec3 domeCol = mix(vc * vec3(1.58, 1.50, 1.40), vec3(0.47, 0.33, 0.23), 0.40 * rkStain);
vec3 albedo = (domeCol * wDome + slopeCol * wSlope + vc * wDark) * detail * macro;

// procedural joints: sparse hairlines of constant PIXEL width (distance to the cell border divided by its screen derivative)
float rkFoot = max(length(fwidth(rp)), 0.001);                       // metres per pixel
vec2 rkWarp = 0.9 * vec2(rockNoise(rp.xz * 0.11 + 3.3), rockNoise(rp.xz * 0.11 + 27.1));
vec2 rkU1 = vec2(0.27 * rp.x + 0.96 * rp.z - 0.90 * rp.y, 0.96 * rp.x - 0.27 * rp.z + 0.50 * rp.y) + rkWarp;
vec2 rkU2 = vec2(0.80 * rp.x - 0.60 * rp.z + 0.45 * rp.y, 0.60 * rp.x + 0.80 * rp.z + 0.70 * rp.y) + 0.5 * rkWarp.yx;
float rkD1 = rockCells(rkU1 / vec2(12.0, 2.6));                      // long cells: 12 m along, 2.6 m across
float rkW1 = max(fwidth(rkD1), 0.0005);
float rkJ1 = (1.0 - smoothstep(0.5, 1.4, rkD1 / rkW1)) * (1.0 - smoothstep(0.06, 0.16, rkW1));
rkJ1 *= smoothstep(-0.25, 0.20, rockNoise(rp.xz * 0.12 + 5.0));     // joints only in some areas, bare faces elsewhere
float rkD2 = rockCells(rkU2 / 1.7 + 17.3);                           // finer web, 1.7 m cells
float rkW2 = max(fwidth(rkD2), 0.0005);
float rkJ2 = (1.0 - smoothstep(0.4, 1.1, rkD2 / rkW2)) * (1.0 - smoothstep(0.05, 0.11, rkW2));
rkJ2 *= smoothstep(0.05, 0.45, rockNoise(rp.xz * 0.33 + 9.0));
albedo *= 1.0 - mix(1.0, 0.55, rkFg) * max(0.62 * rkJ1, 0.30 * rkJ2);
// fine speckle, only when close
albedo *= 1.0 + 0.09 * rockNoise(rkU2 * 11.0) * (1.0 - smoothstep(0.02, 0.08, rkFoot));

// far shore (lower right): broad wet band next to the water, rust-brown zone behind it
float rkFar = smoothstep(-14.0, -11.0, rp.x) * (1.0 - smoothstep(64.0, 68.0, rp.z)) * (1.0 - smoothstep(2.4, 3.4, rp.y));
float rkWetZ = smoothstep(52.0, 57.5, rp.z + 1.6 * nWet) * rkFar;
float rkRust = smoothstep(30.0, 46.0, rp.z + 4.0 * nWet) * rkFar * (1.0 - wDome);
albedo *= mix(vec3(1.0), vec3(0.60, 0.44, 0.34), 0.85 * rkRust);
// near-black ground and boulder feet between the foreground boulders
float rkPit = (1.0 - smoothstep(1.7, 2.8, rp.y + 0.25 * nWet)) * rkFg;
albedo *= mix(1.0, 0.18, rkPit);

// wider tonal range: darker faces turned away from the sun, paler up-facing tops, stronger on the foreground boulders
float rkSun = dot(rn, vec3(-0.449, 0.280, 0.849));
albedo *= mix(0.55, 1.0, smoothstep(-0.25, 0.35, rkSun));
albedo *= mix(0.92, 1.18, smoothstep(0.35, 0.95, rn.y));
albedo *= mix(1.0, mix(0.72, 1.12, smoothstep(-0.2, 0.6, rn.y)), rkFg);

// wet rock: matte charcoal-brown with its own mottling
vec3 rkWetCol = vec3(0.030, 0.024, 0.020) * dDrk * (0.7 + 0.6 * (0.5 + 0.5 * rockNoise(rkU2 * 2.3)));
float rkWetAll = max(wet, rkWetZ);
albedo = mix(albedo, min(albedo, rkWetCol), 0.93 * rkWetAll);
gWet = rkWetAll;
diffuseColor.rgb = clamp(albedo, 0.0, 0.85);`;

const FRAG_ROUGHNESS = /* glsl */ `#include <roughnessmap_fragment>
roughnessFactor = mix(roughnessFactor, 0.80, gWet);`;

const FRAG_NORMAL = /* glsl */ `#include <normal_fragment_maps>
vec3 rnW = normalize(vRockNrm);
vec3 nW = triNormal(uDryN, vRockPos, rnW, gTw, 1.0 / 4.0, 0.7) * gZone.x
        + triNormal(uCrkN, vRockPos, rnW, gTw, 1.0 / 3.5, 0.45) * gZone.y
        + triNormal(uDrkN, vRockPos, rnW, gTw, 1.0 / 5.0, 0.9) * gZone.z;
normal = normalize((viewMatrix * vec4(normalize(nW), 0.0)).xyz);`;

export async function build(ctx) {
  const loader = new THREE.TextureLoader();
  const [dryDiff, dryNor, crkDiff, crkNor, drkDiff, drkNor] = await Promise.all([
    loader.loadAsync('assets/rock_boulder_dry_diff_1k.jpg'),
    loader.loadAsync('assets/rock_boulder_dry_nor_1k.jpg'),
    loader.loadAsync('assets/rock_boulder_cracked_diff_1k.jpg'),
    loader.loadAsync('assets/rock_boulder_cracked_nor_1k.jpg'),
    loader.loadAsync('assets/dark_rock_diff_1k.jpg'),
    loader.loadAsync('assets/dark_rock_nor_1k.jpg'),
  ]);

  const maxAniso = Math.min(8, ctx.renderer.capabilities.getMaxAnisotropy());
  for (const tex of [dryDiff, dryNor, crkDiff, crkNor, drkDiff, drkNor]) {
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.anisotropy = maxAniso;
  }
  dryDiff.colorSpace = THREE.SRGBColorSpace;
  crkDiff.colorSpace = THREE.SRGBColorSpace;
  drkDiff.colorSpace = THREE.SRGBColorSpace;

  const dryAvg = computeLinearAverage(dryDiff, '#9a968e');
  const crkAvg = computeLinearAverage(crkDiff, '#b08a62');
  const drkAvg = computeLinearAverage(drkDiff, '#2a2826');

  const material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.92,
    metalness: 0,
  });

  material.customProgramCacheKey = () => 'rockmat-v4';
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uDryD = { value: dryDiff };
    shader.uniforms.uDryN = { value: dryNor };
    shader.uniforms.uCrkD = { value: crkDiff };
    shader.uniforms.uCrkN = { value: crkNor };
    shader.uniforms.uDrkD = { value: drkDiff };
    shader.uniforms.uDrkN = { value: drkNor };
    shader.uniforms.uDryAvg = { value: dryAvg };
    shader.uniforms.uCrkAvg = { value: crkAvg };
    shader.uniforms.uDrkAvg = { value: drkAvg };

    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', VERT_COMMON)
      .replace('#include <begin_vertex>', VERT_BEGIN);

    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', FRAG_COMMON)
      .replace('#include <color_fragment>', FRAG_COLOR)
      .replace('#include <roughnessmap_fragment>', FRAG_ROUGHNESS)
      .replace('#include <normal_fragment_maps>', FRAG_NORMAL);
  };

  ctx.scene.traverse((obj) => {
    if (obj.isMesh && (obj.name === 'terrain' || obj.name === 'boulder')) {
      obj.material = material;
    }
  });
}
