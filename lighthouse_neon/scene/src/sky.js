import * as THREE from 'three';
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';

export const sunDirection = new THREE.Vector3(-0.80, 0.27, 0.54).normalize();

export const INVERSE_ACES_GLSL = /* glsl */ `
mat3 _invMat3(mat3 m) {
  vec3 c0 = cross(m[1], m[2]);
  vec3 c1 = cross(m[2], m[0]);
  vec3 c2 = cross(m[0], m[1]);
  float invDet = 1.0 / dot(m[0], c0);
  return mat3(
    vec3(c0.x, c1.x, c2.x),
    vec3(c0.y, c1.y, c2.y),
    vec3(c0.z, c1.z, c2.z)
  ) * invDet;
}

vec3 inverseACES(vec3 y, float exposure) {
  const mat3 ACES_IN = mat3(vec3(0.59719, 0.07600, 0.02840), vec3(0.35458, 0.90834, 0.13383), vec3(0.04823, 0.01566, 0.83777));
  const mat3 ACES_OUT = mat3(vec3(1.60475, -0.10208, -0.00327), vec3(-0.53108, 1.10813, -0.07276), vec3(-0.07367, -0.00605, 1.07602));
  y = clamp(_invMat3(ACES_OUT) * y, 0.0, 0.97);
  vec3 A = 0.983729 * y - 1.0;
  vec3 B = 0.4329510 * y - 0.0245786;
  vec3 C = 0.238081 * y + 0.000090537;
  vec3 v = (-B - sqrt(max(B * B - 4.0 * A * C, 0.0))) / (2.0 * A);
  return max(_invMat3(ACES_IN) * v, 0.0) * 0.6 / exposure;
}
`;

const SKY_VERTEX_SHADER = /* glsl */ `
varying vec3 vDir;

void main() {
  vDir = normalize(position);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const SKY_FRAGMENT_SHADER = /* glsl */ `
uniform float uExposure;
varying vec3 vDir;
${INVERSE_ACES_GLSL}

float rampT(float a, float b, float x) {
  return clamp((x - a) / (b - a), 0.0, 1.0);
}

float hash(vec2 p) {
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

void main() {
  vec3 d = normalize(vDir);
  float e = degrees(asin(clamp(d.y, -1.0, 1.0)));
  float az = degrees(atan(d.x, -d.z));

  float w = pow(0.5 + 0.5 * cos(radians(az - 45.0)), 2.0);
  float h = max(e, 0.0) * mix(1.45, 0.85, w);
  float ww = smoothstep(0.50, 0.92, w);

  vec3 c0 = mix(
    vec3(242.0, 189.0, 150.0) / 255.0, // #f2bd96
    vec3(249.0, 198.0, 130.0) / 255.0, // #f9c682
    ww
  );
  vec3 c1 = mix(
    vec3(240.0, 187.0, 152.0) / 255.0, // #f0bb98
    vec3(246.0, 194.0, 138.0) / 255.0, // #f6c28a
    ww
  );
  vec3 c2 = mix(
    vec3(230.0, 185.0, 160.0) / 255.0, // #e6b9a0
    vec3(238.0, 191.0, 152.0) / 255.0, // #eebf98
    ww
  );
  vec3 c3 = vec3(215.0, 184.0, 166.0) / 255.0; // #d7b8a6 (h = 8)
  vec3 c4 = vec3(193.0, 175.0, 170.0) / 255.0; // #c1afaa (h = 11)
  vec3 c5 = vec3(172.0, 164.0, 168.0) / 255.0; // #aca4a8 (h = 14)
  vec3 c6 = vec3(153.0, 148.0, 153.0) / 255.0; // #999499 (h = 18)
  vec3 c7 = vec3(134.0, 132.0, 142.0) / 255.0; // #86848e (h = 30)
  vec3 c8 = vec3(112.0, 113.0, 132.0) / 255.0; // #707184 (h = 90)
  vec3 cBelow = vec3(201.0, 161.0, 132.0) / 255.0; // #c9a184 (e <= -10)

  vec3 c;
  if (e < 0.0) {
    c = mix(c0, cBelow, rampT(0.0, 10.0, -e));
  } else {
    c = c0;
    c = mix(c, c1, rampT(0.0, 2.5, h));
    c = mix(c, c2, rampT(2.5, 5.0, h));
    c = mix(c, c3, rampT(5.0, 8.0, h));
    c = mix(c, c4, rampT(8.0, 11.0, h));
    c = mix(c, c5, rampT(11.0, 14.0, h));
    c = mix(c, c6, rampT(14.0, 18.0, h));
    c = mix(c, c7, rampT(18.0, 30.0, h));
    c = mix(c, c8, rampT(30.0, 90.0, h));
  }

  vec3 coolTint = mix(vec3(0.95, 0.95, 0.98), vec3(1.0), w);
  c *= mix(vec3(1.0), coolTint, smoothstep(4.0, 14.0, e));

  c += (hash(gl_FragCoord.xy) - 0.5) / 255.0;
  c = clamp(c, 0.0, 1.0);

  vec3 lin = pow(c, vec3(2.2));
  gl_FragColor = vec4(inverseACES(lin, uExposure), 1.0);
}
`;

let skyDome = null;
let skyMat = null;
let shadowUpdateCount = 0;

export async function build(ctx) {
  const { scene, camera, renderer } = ctx;

  scene.background = null;

  const skyGeo = new THREE.SphereGeometry(1000, 48, 32);
  skyMat = new THREE.ShaderMaterial({
    uniforms: {
      uExposure: { value: renderer.toneMappingExposure },
    },
    vertexShader: SKY_VERTEX_SHADER,
    fragmentShader: SKY_FRAGMENT_SHADER,
    side: THREE.BackSide,
    depthWrite: false,
    depthTest: false,
    fog: false,
    toneMapped: false,
  });

  skyDome = new THREE.Mesh(skyGeo, skyMat);
  skyDome.frustumCulled = false;
  skyDome.renderOrder = -1000;
  skyDome.position.copy(camera.position);
  scene.add(skyDome);

  const loader = new RGBELoader();
  loader.setDataType(THREE.FloatType);
  const envTex = await loader.loadAsync('assets/hdri/qwantani_dusk_2_puresky_1k.hdr');
  envTex.mapping = THREE.EquirectangularReflectionMapping;
  scene.environment = envTex;

  const { width, height, data } = envTex.image;
  const channels = data.length / (width * height);
  const totalPixels = width * height;
  let lumSum = 0;
  let lumCount = 0;
  for (let p = 0; p < totalPixels; p += 4) {
    const idx = p * channels;
    const lum = 0.2126 * data[idx] + 0.7152 * data[idx + 1] + 0.0722 * data[idx + 2];
    if (Number.isFinite(lum)) {
      lumSum += lum;
      lumCount++;
    }
  }
  const mean = lumCount > 0 ? lumSum / lumCount : 1;
  scene.environmentIntensity = THREE.MathUtils.clamp(0.15 / Math.max(mean, 1e-6), 0.1, 8.0);

  const rowStart = Math.floor(0.30 * height);
  const rowEnd = Math.floor(0.50 * height);
  const rowCount = Math.max(1, rowEnd - rowStart);
  const colLum = new Float32Array(width);
  for (let y = rowStart; y < rowEnd; y++) {
    const rowOffset = y * width;
    for (let x = 0; x < width; x++) {
      const idx = (rowOffset + x) * channels;
      colLum[x] += 0.2126 * data[idx] + 0.7152 * data[idx + 1] + 0.0722 * data[idx + 2];
    }
  }
  for (let x = 0; x < width; x++) {
    colLum[x] /= rowCount;
  }

  const halfWin = Math.max(1, Math.round(0.025 * width));
  let bestCol = 0;
  let bestVal = -Infinity;
  for (let x = 0; x < width; x++) {
    let acc = 0;
    for (let k = -halfWin; k <= halfWin; k++) {
      acc += colLum[(x + k + width) % width];
    }
    if (acc > bestVal) {
      bestVal = acc;
      bestCol = x;
    }
  }
  const u = (bestCol + 0.5) / width;
  scene.environmentRotation.set(0, (u - 0.5) * 2 * Math.PI + Math.PI / 4, 0);

  const dirLight = new THREE.DirectionalLight(0xffcf9e, 4.0);
  dirLight.target.position.set(-10, 4, 40);
  dirLight.position.copy(dirLight.target.position).addScaledVector(sunDirection, 250);
  dirLight.castShadow = true;
  dirLight.shadow.mapSize.set(4096, 4096);
  dirLight.shadow.camera.left = -95;
  dirLight.shadow.camera.right = 95;
  dirLight.shadow.camera.top = 95;
  dirLight.shadow.camera.bottom = -95;
  dirLight.shadow.camera.near = 10;
  dirLight.shadow.camera.far = 520;
  dirLight.shadow.camera.updateProjectionMatrix();
  dirLight.shadow.bias = -0.0005;
  dirLight.shadow.normalBias = 0.25;

  scene.add(dirLight.target);
  scene.add(dirLight);

  const warmFill = new THREE.HemisphereLight(0xdcb898, 0x7a563e, 0.75);
  warmFill.name = 'warmFill';
  scene.add(warmFill);

  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.needsUpdate = true;
  shadowUpdateCount = 0;
}

export function update(ctx, timeSeconds, deltaSeconds) {
  if (skyDome) {
    skyDome.position.copy(ctx.camera.position);
  }
  if (skyMat) {
    skyMat.uniforms.uExposure.value = ctx.renderer.toneMappingExposure;
  }
  if (shadowUpdateCount < 10) {
    ctx.renderer.shadowMap.needsUpdate = true;
    shadowUpdateCount++;
  }
}
