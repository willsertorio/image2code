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
uniform vec3 uDryAvg;
uniform float uCrkAvg;
uniform vec3 uColDome;
uniform vec3 uColHigh;
uniform vec3 uColLow;
uniform vec3 uColWet;
vec3 gRp;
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
}`;

const FRAG_COLOR = /* glsl */ `#include <color_fragment>
vec3 rkN = normalize(vRockNrm);
vec3 rkTw = pow(abs(rkN), vec3(4.0)); rkTw /= (rkTw.x + rkTw.y + rkTw.z);
float rkNa = rockNoise(vRockPos.xz * 0.11 + 3.3);
float rkNb = rockNoise(vRockPos.xz * 0.11 + 27.1);
vec3 rkP = vRockPos; rkP.xz += 0.9 * vec2(rkNa, rkNb);          // bend the tiling so no straight grid shows
gRp = rkP; gTw = rkTw;
vec3 rkDry = triDiff(uDryD, rkP, rkTw, 1.0 / 4.5) / uDryAvg;     // grain and mottling, 4.5 m tile
rkDry = mix(vec3(1.0), vec3(dot(rkDry, vec3(0.3333))), 0.55);    // brightness only, softened
float rkCrk = dot(triDiff(uCrkD, rkP + vec3(-31.0, 2.1, 17.0), rkTw, 1.0 / 8.0), vec3(0.3333)) / uCrkAvg;   // real crack lines, 8 m tile
vec3 rkDetail = clamp(rkDry * mix(1.0, clamp(rkCrk, 0.45, 1.10), 0.5), 0.35, 1.5);
// zones by world position: dome (warm pale grey) around and right of the lighthouse, tan slopes elsewhere, browner low down
float rkFootZ = 15.0 + 9.0 * smoothstep(-9.0, 5.0, vRockPos.x);
float rkDome = smoothstep(-19.0, -15.0, vRockPos.x + 2.0 * rkNa) * (1.0 - smoothstep(-2.5, 2.5, vRockPos.z + 3.0 * rkNb - rkFootZ));
vec3 rkSlope = mix(uColLow, uColHigh, smoothstep(0.8, 7.5, vRockPos.y));
vec3 rkAlbedo = mix(rkSlope, uColDome, rkDome) * rkDetail;
rkAlbedo *= 1.0 + 0.10 * rockNoise(vRockPos.xz * 0.07 + 5.0);    // broad patches
rkAlbedo *= mix(0.72, 1.0, smoothstep(0.35, 0.80, rkN.y));       // steep crevice walls a little darker
float rkNw = rockNoise(vRockPos.xz * 0.9);
// near-black ground between the foreground boulders near the camera
float rkPit = (1.0 - smoothstep(1.7, 2.8, vRockPos.y + 0.25 * rkNw)) * smoothstep(64.0, 70.0, vRockPos.z);
rkAlbedo *= mix(1.0, 0.22, rkPit);
// wet rock at the waterline: matte charcoal brown
float rkWet = 1.0 - smoothstep(0.45, 1.30, vRockPos.y + 0.35 * rkNw);
rkAlbedo = mix(rkAlbedo, uColWet * (0.8 + 0.4 * rkDetail.r), 0.92 * rkWet);
gWet = rkWet;
diffuseColor.rgb = min(rkAlbedo, vec3(0.55));                    // never chalk white`;

const FRAG_ROUGHNESS = /* glsl */ `#include <roughnessmap_fragment>
roughnessFactor = mix(roughnessFactor, 0.75, gWet);`;

const FRAG_NORMAL = /* glsl */ `#include <normal_fragment_maps>
vec3 rkNW = normalize(vRockNrm);
vec3 rkNA = triNormal(uDryN, gRp, rkNW, gTw, 1.0 / 4.5, 0.35);
vec3 rkNB = triNormal(uCrkN, gRp + vec3(-31.0, 2.1, 17.0), rkNW, gTw, 1.0 / 8.0, 0.45);
normal = normalize(normal + mat3(viewMatrix) * ((rkNA - rkNW) + (rkNB - rkNW)));`;

export async function build(ctx) {
  const loader = new THREE.TextureLoader();
  const [dryDiff, dryNor, crkDiff, crkNor] = await Promise.all([
    loader.loadAsync('assets/rock_boulder_dry_diff_1k.jpg'),
    loader.loadAsync('assets/rock_boulder_dry_nor_1k.jpg'),
    loader.loadAsync('assets/rock_boulder_cracked_diff_1k.jpg'),
    loader.loadAsync('assets/rock_boulder_cracked_nor_1k.jpg'),
  ]);

  const maxAniso = Math.min(8, ctx.renderer.capabilities.getMaxAnisotropy());
  for (const tex of [dryDiff, dryNor, crkDiff, crkNor]) {
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.anisotropy = maxAniso;
  }
  dryDiff.colorSpace = THREE.SRGBColorSpace;
  crkDiff.colorSpace = THREE.SRGBColorSpace;

  const dryAvg = computeLinearAverage(dryDiff, '#9a968e');
  const crkAvgVec = computeLinearAverage(crkDiff, '#b08a62');
  const crkAvg = (crkAvgVec.x + crkAvgVec.y + crkAvgVec.z) / 3;

  const colDome = new THREE.Color('#a99889');
  const colHigh = new THREE.Color('#a69384');
  const colLow = new THREE.Color('#705849');
  const colWet = new THREE.Color('#2a2420');

  const material = new THREE.MeshStandardMaterial({
    vertexColors: false,
    roughness: 0.92,
    metalness: 0,
  });

  material.customProgramCacheKey = () => 'rockmat-v5';
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uDryD = { value: dryDiff };
    shader.uniforms.uDryN = { value: dryNor };
    shader.uniforms.uCrkD = { value: crkDiff };
    shader.uniforms.uCrkN = { value: crkNor };
    shader.uniforms.uDryAvg = { value: dryAvg };
    shader.uniforms.uCrkAvg = { value: crkAvg };
    shader.uniforms.uColDome = { value: colDome };
    shader.uniforms.uColHigh = { value: colHigh };
    shader.uniforms.uColLow = { value: colLow };
    shader.uniforms.uColWet = { value: colWet };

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
