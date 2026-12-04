import * as THREE from 'three';

export const sunDirection = new THREE.Vector3(-0.45, 0.28, 0.85).normalize();

const SKY_VERTEX_SHADER = /* glsl */ `
varying vec3 vDir;

void main() {
  vDir = normalize(position);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const SKY_FRAGMENT_SHADER = /* glsl */ `
varying vec3 vDir;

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

  gl_FragColor = vec4(pow(c, vec3(2.2)), 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

let skyDome = null;
let shadowUpdateCount = 0;

export async function build(ctx) {
  const { scene, camera, renderer } = ctx;

  scene.background = null;

  const skyGeo = new THREE.SphereGeometry(1000, 48, 32);
  const skyMat = new THREE.ShaderMaterial({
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

  const hemiLight = new THREE.HemisphereLight(0xcdc8d4, 0xa08c7a, 0.85);
  scene.add(hemiLight);

  const dirLight = new THREE.DirectionalLight(0xfff0e0, 3.4);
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
  dirLight.shadow.bias = -0.0008;
  dirLight.shadow.normalBias = 0.15;

  scene.add(dirLight.target);
  scene.add(dirLight);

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
  if (shadowUpdateCount < 10) {
    ctx.renderer.shadowMap.needsUpdate = true;
    shadowUpdateCount++;
  }
}
