#!/usr/bin/env python3
"""Build one self-contained three.js viewer page from a layout.json.

    python make_viewer.py --layout layout.json --out viewer.html

Axes: Y up, metres, sea at y = 0, the photographer looks along -z.
Every GLB, the photo and the layout are embedded; only three.js comes from a CDN.
"""
import argparse, base64, io, json, os
from PIL import Image


def b64(data):
    return base64.b64encode(data).decode("ascii")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(a.layout))
    layout = json.load(open(a.layout))

    glbs = {}
    files = [p["file"] for p in layout.get("pieces", [])]
    if layout.get("assets"):
        files.append(layout["assets"]["file"])
    for f in files:
        if f not in glbs:
            raw = open(os.path.join(root, f), "rb").read()
            glbs[f] = b64(raw)
            print(f"  glb   {f:28s} {len(raw) / 1e6:6.2f} MB")

    photo = {"data": "", "w": 3, "h": 2}
    if layout.get("photo"):
        im = Image.open(os.path.join(root, layout["photo"])).convert("RGB")
        if im.width > 1280:
            im = im.resize((1280, round(im.height * 1280 / im.width)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
        photo = {"data": b64(buf.getvalue()), "w": im.width, "h": im.height}
        print(f"  photo {layout['photo']:28s} {len(buf.getvalue()) / 1e6:6.2f} MB ({im.width}x{im.height})")

    data = json.dumps({"layout": layout, "glbs": glbs, "photo": photo}).replace("</", "<\\/")
    html = TEMPLATE.replace("/*__DATA__*/null", data)
    with open(a.out, "w") as f:
        f.write(html)
    print(f"  wrote {a.out}  {os.path.getsize(a.out) / 1e6:.2f} MB")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scene viewer</title>
<style>
html,body{margin:0;height:100%;overflow:hidden;background:#222;font:13px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
canvas{display:block}
#panel{position:fixed;left:10px;top:10px;background:rgba(20,22,28,.72);color:#eee;padding:8px 10px;border-radius:8px;z-index:5}
#panel button{font:inherit;margin:0 4px 4px 0;padding:4px 9px;border:0;border-radius:5px;background:#3a3f4b;color:#eee;cursor:pointer}
#panel button.on{background:#d98a4a;color:#111}
#panel label{display:block;margin:2px 0 4px}
#stat{opacity:.75;font-size:11px}
#cmp{position:fixed;top:0;left:50%;height:100%;transform:translateX(-50%);opacity:.5;pointer-events:none;display:none;z-index:2}
#load{position:fixed;inset:0;display:flex;align-items:center;justify-content:center;color:#ddd;z-index:4;pointer-events:none}
</style>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"}}</script>
</head><body>
<div id="panel"><div id="btns"></div>
<label><input type="checkbox" id="cmpBox"> Compare</label><div id="stat">loading</div></div>
<img id="cmp" alt=""><div id="load">Loading scene…</div>
<script>window.__DATA = /*__DATA__*/null;</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const D = window.__DATA, L = D.layout, rad = THREE.MathUtils.degToRad;
const az = rad(L.sun.azimuth_deg), el = rad(L.sun.elevation_deg);
const SUN = new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el)).normalize();

// ---------- sky + sea GLSL (colours authored in sRGB, written straight to the canvas) ----------
const GLSL = /* glsl */`
uniform float uTime; uniform vec3 uSunDir;
float hash(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
float noise(vec2 p){ vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y); }
vec3 toLin(vec3 c){ c = clamp(c, 0.0, 1.0); return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c)); }
vec3 toSrgb(vec3 c){ c = clamp(c, 0.0, 1.0); return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c)); }

vec3 skyBase(vec3 d){
  float y = clamp(d.y, 0.0, 1.0);
  float w = pow(0.5 + 0.5 * dot(normalize(d.xz + 1e-5), normalize(uSunDir.xz + 1e-5)), 3.0);
  float t1 = smoothstep(0.0, 0.20, y), t2 = smoothstep(0.04, 0.36, y);
  vec3 warm = mix(vec3(0.96, 0.78, 0.53), vec3(0.85, 0.78, 0.70), t1);
  vec3 cool = mix(vec3(0.97, 0.76, 0.56), vec3(0.87, 0.76, 0.67), t1);
  vec3 c = mix(mix(cool, warm, w), vec3(0.71, 0.68, 0.71), t2);
  c += vec3(0.30, 0.16, 0.04) * pow(max(dot(d, uSunDir), 0.0), 12.0);
  return c;
}
vec3 sky(vec3 d){
  float s = max(dot(d, uSunDir), 0.0);
  return skyBase(d) + vec3(1.0, 0.85, 0.60) * (0.25 * pow(s, 200.0) + smoothstep(0.99985, 0.99995, s));
}
// slope of one wave train; amplitude fades once the pixel footprint nears the wavelength (no moire)
vec2 gw(vec2 q, float ang, float wl, float amp, float ph, float fp){
  float k = 6.2832 / wl; vec2 dr = vec2(cos(ang), sin(ang));
  float along = dot(dr, q), across = dot(vec2(-dr.y, dr.x), q);
  float warp = 3.0 * noise(q / (2.4 * wl) + ph * 3.1);
  float grp = 0.35 + 1.3 * smoothstep(0.25, 0.80, noise(vec2(across / (1.6 * wl), along / (3.5 * wl)) + ph * 7.0));
  return dr * k * amp * grp * cos(k * along - sqrt(9.81 * k) * uTime + ph + warp) * (1.0 - smoothstep(0.12, 0.40, fp / wl));
}
vec3 sea(vec3 ro, vec3 dIn){
  float e = min(dIn.y, -0.0015);
  vec3 d = normalize(vec3(dIn.x, e, dIn.z));
  float dist = max(ro.y, 0.5) / (-d.y);
  vec2 q = ro.xz + d.xz * dist;
  float fp = dist * 0.0014 / (-d.y);
  float a0 = 1.15;
  vec2 sl = gw(q, a0 - 0.50, 41.0, 0.20, 0.0, fp) + gw(q, a0 + 0.42, 27.0, 0.14, 1.7, fp)
          + gw(q, a0 - 0.25, 17.0, 0.10, 3.9, fp) + gw(q, a0 + 0.55, 11.0, 0.065, 5.2, fp)
          + gw(q, a0 - 0.38, 7.0, 0.045, 2.4, fp) + gw(q, a0 + 0.18, 4.3, 0.030, 0.8, fp)
          + gw(q, a0 + 0.05, 2.6, 0.020, 4.6, fp) + gw(q, a0 - 0.70, 1.3, 0.011, 2.9, fp);
  sl *= exp(-dist / 1800.0);
  vec3 n = normalize(vec3(-sl.x, 1.0, -sl.y));
  float cn = max(dot(n, -d), 0.0);
  float fr = (0.03 + 0.97 * pow(1.0 - min(cn + 0.05, 1.0), 5.0)) * 0.72;
  vec3 r = reflect(d, n); r.y = max(r.y, 0.02); r = normalize(r);
  vec3 refl = toLin(mix(skyBase(normalize(r + vec3(0.0, 0.06, 0.0))), vec3(0.60, 0.60, 0.68), 0.12));
  vec2 sunH = normalize(uSunDir.xz + 1e-5);
  float shade = smoothstep(-0.16, 0.16, -0.6 * dot(sl, sunH) - 0.8 * dot(sl, d.xz));
  vec3 body = toLin(mix(vec3(0.070, 0.086, 0.112), vec3(0.195, 0.220, 0.255), shade));
  vec3 col = mix(body, refl, fr);
  col *= 0.92 + 0.16 * noise(q / 45.0 + uTime * 0.010);
  col *= mix(vec3(0.62, 0.68, 0.80), vec3(1.0), smoothstep(40.0, 300.0, dist));
  float rs = max(dot(r, uSunDir), 0.0);
  col += toLin(vec3(1.0, 0.86, 0.70)) * (0.16 * pow(rs, 24.0) + 0.9 * pow(rs, 260.0));
  vec3 hz = toLin(skyBase(normalize(vec3(d.x, 0.004, d.z))));
  col = mix(col, hz, 0.55 * exp(e / 0.004) + 0.35 * smoothstep(600.0, 6000.0, dist));
  return toSrgb(col);
}`;

// ---------- renderer / scene ----------
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = L.exposure ?? 1.0;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(L.camera.vfov_deg, innerWidth / innerHeight, 0.5, 20000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.maxDistance = 900;

const U = { uTime: { value: 0 }, uSunDir: { value: SUN.clone() } };
const rayVS = `varying vec3 vRay; void main(){ vec4 wp = modelMatrix * vec4(position, 1.0); vRay = wp.xyz - cameraPosition; gl_Position = projectionMatrix * viewMatrix * wp; }`;
const dome = new THREE.Mesh(new THREE.SphereGeometry(5000, 48, 24), new THREE.ShaderMaterial({
  uniforms: U, side: THREE.BackSide, depthTest: false, depthWrite: false, toneMapped: false, vertexShader: rayVS,
  fragmentShader: `varying vec3 vRay; ${GLSL}
    void main(){ vec3 d = normalize(vRay); vec3 c = d.y >= 0.0 ? sky(d) : sea(cameraPosition, d);
      c += (hash(gl_FragCoord.xy) - 0.5) / 255.0; gl_FragColor = vec4(c, 1.0); }` }));
dome.renderOrder = -10; dome.frustumCulled = false; scene.add(dome);
const seaGeo = new THREE.CircleGeometry(3000, 64); seaGeo.rotateX(-Math.PI / 2);
const seaMesh = new THREE.Mesh(seaGeo, new THREE.ShaderMaterial({
  uniforms: U, toneMapped: false, vertexShader: rayVS,
  fragmentShader: `varying vec3 vRay; ${GLSL}
    void main(){ vec3 c = sea(cameraPosition, normalize(vRay)); c += (hash(gl_FragCoord.xy) - 0.5) / 255.0; gl_FragColor = vec4(c, 1.0); }` }));
seaMesh.frustumCulled = false; scene.add(seaMesh);

// environment light from the sky (linear, lower half = dark sea)
{
  const es = new THREE.Scene();
  es.add(new THREE.Mesh(new THREE.SphereGeometry(100, 32, 16), new THREE.ShaderMaterial({
    uniforms: U, side: THREE.BackSide, vertexShader: `varying vec3 vDir; void main(){ vDir = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `varying vec3 vDir; ${GLSL}
      void main(){ vec3 d = normalize(vDir); gl_FragColor = vec4(d.y >= 0.0 ? toLin(skyBase(d)) : vec3(0.03, 0.035, 0.045), 1.0); }` })));
  const pm = new THREE.PMREMGenerator(renderer);
  scene.environment = pm.fromScene(es, 0, 1, 500).texture; pm.dispose(); scene.environmentIntensity = 0.6;
}
const sunLight = new THREE.DirectionalLight('#FFBE8A', 4.2);
sunLight.castShadow = true; sunLight.shadow.mapSize.set(4096, 4096);
sunLight.shadow.bias = -0.0004; sunLight.shadow.normalBias = 0.10; sunLight.shadow.radius = 2.5;
scene.add(sunLight, sunLight.target);
scene.add(new THREE.HemisphereLight('#BFC6DD', '#5A5048', 0.7));

// ---------- models ----------
const loader = new GLTFLoader();
const loadGLB = async (file) => {
  const buf = await (await fetch('data:application/octet-stream;base64,' + D.glbs[file])).arrayBuffer();
  return (await loader.parseAsync(buf, '')).scene;
};
function wetRock(mat) {
  mat.metalness = 0; mat.envMapIntensity = 0.5; if (L.rock_tint) mat.color.set(L.rock_tint);
  mat.onBeforeCompile = (sh) => {
    sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying float vWetY;')
      .replace('#include <project_vertex>', '#include <project_vertex>\nvWetY = (modelMatrix * vec4(transformed, 1.0)).y;');
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vWetY;')
      .replace('#include <color_fragment>', '#include <color_fragment>\nfloat wetK = 1.0 - smoothstep(0.15, 0.9, vWetY);\ndiffuseColor.rgb *= mix(1.0, 0.6, wetK);')
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = mix(max(roughnessFactor, 0.8), 0.4, wetK);');
  };
  mat.needsUpdate = true;
}
const rocks = [], pieces = {}, sceneBox = new THREE.Box3();
// edit a piece's vertices in world space: fn(v, n) mutates v (n = world normal)
function editWorld(holder, fn) {
  holder.traverse((o) => {
    if (!o.isMesh) return;
    const pos = o.geometry.attributes.position, nor = o.geometry.attributes.normal;
    const m = o.matrixWorld, inv = m.clone().invert(), nm = new THREE.Matrix3().getNormalMatrix(m);
    const v = new THREE.Vector3(), n = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i).applyMatrix4(m);
      n.fromBufferAttribute(nor, i).applyMatrix3(nm).normalize();
      fn(v, n); v.applyMatrix4(inv); pos.setXYZ(i, v.x, v.y, v.z);
    }
    pos.needsUpdate = true; o.geometry.computeVertexNormals(); o.geometry.computeBoundingBox(); o.geometry.computeBoundingSphere();
  });
}
// no piece may hover: stretch its lower third down below the sea and drop its underside
function groundPiece(holder, depth) {
  const bb = new THREE.Box3().setFromObject(holder), H = bb.max.y - bb.min.y, y0 = bb.min.y + 0.35 * H;
  if (bb.min.y <= -depth) return;
  const k = (y0 + depth) / (y0 - bb.min.y);
  editWorld(holder, (v, n) => {
    if (v.y < y0) { v.y = y0 - (y0 - v.y) * k; if (n.y < -0.25) v.y = Math.min(v.y, -depth); }
  });
  holder.updateMatrixWorld(true);
}
async function addPiece(p) {
  const g = await loadGLB(p.file);
  g.updateMatrixWorld(true);
  const bb = new THREE.Box3().setFromObject(g), c = bb.getCenter(new THREE.Vector3());
  g.position.sub(new THREE.Vector3(c.x, bb.min.y, c.z));           // base centre to the origin
  const holder = new THREE.Group(); holder.name = p.name; holder.add(g);
  const s = p.scale ?? 1; Array.isArray(s) ? holder.scale.fromArray(s) : holder.scale.setScalar(s);
  holder.rotation.y = rad(p.yaw_deg || 0);
  holder.position.fromArray(p.pos || [0, 0, 0]);
  holder.traverse((o) => {
    if (!o.isMesh) return;
    o.castShadow = o.receiveShadow = true;
    if (!o.geometry.attributes.normal) o.geometry.computeVertexNormals();
    if ((p.kind || 'rock') === 'rock') { (Array.isArray(o.material) ? o.material : [o.material]).forEach(wetRock); rocks.push(o); }
  });
  scene.add(holder); holder.updateMatrixWorld(true);
  if (p.to_sea !== false && (p.kind || 'rock') === 'rock') groundPiece(holder, p.sea_depth ?? 2.5);
  pieces[p.name] = holder; sceneBox.expandByObject(holder);
}
const ray = new THREE.Raycaster(), DOWN = new THREE.Vector3(0, -1, 0);
function groundAt(x, z, objs = rocks) {
  ray.set(new THREE.Vector3(x, 500, z), DOWN);
  const h = ray.intersectObjects(objs, true);
  return h.length ? h[0].point.y : null;
}
function byName(root, name) {
  let hit = null;
  root.traverse((o) => { if (!hit && o.name && o.name.toLowerCase().startsWith(name)) hit = o; });
  return hit;
}
const LH = { base: new THREE.Vector3(0, 10, -100), h: 16 };
async function addAssets(A) {
  const g = await loadGLB(A.file); scene.add(g); g.updateMatrixWorld(true);
  g.traverse((o) => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; } });
  const lh = byName(g, 'lighthouse') || g;
  const bb = new THREE.Box3().setFromObject(lh), c = bb.getCenter(new THREE.Vector3());
  const base = new THREE.Vector3(c.x, bb.min.y, c.z);
  let target = A.lighthouse_pos ? new THREE.Vector3().fromArray(A.lighthouse_pos) : null;
  if (!target) {                                                   // highest point in the middle of the piece
    const piece = pieces[A.on_piece] || Object.values(pieces)[0];
    const pb = new THREE.Box3().setFromObject(piece), pc = pb.getCenter(new THREE.Vector3()), ps = pb.getSize(new THREE.Vector3());
    target = new THREE.Vector3(pc.x, pb.max.y, pc.z); let best = -Infinity;
    for (let x = pc.x - 0.3 * ps.x; x <= pc.x + 0.3 * ps.x; x += 1)
      for (let z = pc.z - 0.3 * ps.z; z <= pc.z + 0.3 * ps.z; z += 1) {
        const y = groundAt(x, z, [piece]); if (y !== null && y > best) { best = y; target.set(x, y, z); }
      }
  }
  target.y -= A.sink_m || 0;
  g.position.add(target.clone().sub(base)); g.updateMatrixWorld(true);
  LH.base.copy(target); LH.h = bb.max.y - bb.min.y;
  const lb = new THREE.Box3().setFromObject(lh), lc = lb.getCenter(new THREE.Vector3());
  const R = 0.5 * Math.max(lb.max.x - lb.min.x, lb.max.z - lb.min.z) + 2.5;   // level rock under the tower
  const host = pieces[A.on_piece];
  if (host && A.seat_piece !== false) {                             // slide the piece so its flattest high spot is under the tower
    const pb = new THREE.Box3().setFromObject(host), pc = pb.getCenter(new THREE.Vector3()), ps = pb.getSize(new THREE.Vector3());
    const nx = Math.floor(0.7 * ps.x), nz = Math.floor(0.7 * ps.z), x0 = pc.x - nx / 2, z0 = pc.z - nz / 2, G = [];
    for (let i = 0; i <= nx; i++) { G.push([]); for (let j = 0; j <= nz; j++) G[i].push(groundAt(x0 + i, z0 + j, [host]) ?? -99); }
    const r = Math.ceil(R - 2.5); let best = -Infinity, bi = 0, bj = 0;
    for (let i = r; i <= nx - r; i++) for (let j = r; j <= nz - r; j++) {
      let mn = Infinity; for (let a = -r; a <= r; a++) for (let c = -r; c <= r; c++) mn = Math.min(mn, G[i + a][j + c]);
      const sc = mn - 0.15 * Math.hypot(x0 + i - lc.x, z0 + j - lc.z);     // prefer a spot that needs a small slide
      if (sc > best) { best = sc; bi = i; bj = j; }
    }
    host.position.x += lc.x - (x0 + bi); host.position.z += lc.z - (z0 + bj); host.updateMatrixWorld(true);
  }
  if (host) {
    const hs = [];                                                 // rock heights under the tower footprint
    for (let x = lc.x - R + 2.5; x <= lc.x + R - 2.5; x += 0.75) for (let z = lc.z - R + 2.5; z <= lc.z + R - 2.5; z += 0.75) {
      const y = groundAt(x, z, [host]); if (y !== null) hs.push(y);
    }
    if (hs.length) {
      hs.sort((a, b) => a - b);
      host.position.y += target.y - hs[Math.floor(hs.length * 0.8)]; host.updateMatrixWorld(true);
      groundPiece(host, 2.5);
      editWorld(host, (v, n) => {                                  // close small gaps under the base (max 1.2 m)
        const d = Math.hypot(v.x - lc.x, v.z - lc.z); if (d > R || n.y < 0.2 || v.y > target.y) return;
        const w = 1 - Math.min(1, Math.max(0, (d - R + 3) / 3));
        v.y += Math.min(1.2, target.y + 0.1 - v.y) * w * w * (3 - 2 * w);
      });
      host.updateMatrixWorld(true);
    }
  }
  for (const n of ['person', 'handrail']) {                        // stand them on the rock below
    const o = byName(g, n); if (!o) continue;
    const ob = new THREE.Box3().setFromObject(o), oc = ob.getCenter(new THREE.Vector3());
    const y = groundAt(oc.x, oc.z, host ? [host] : rocks);
    if (y === null) { o.visible = false; continue; }
    const wp = o.getWorldPosition(new THREE.Vector3()); wp.y += y - ob.min.y;
    o.position.copy(o.parent.worldToLocal(wp)); o.updateMatrixWorld(true);
  }
  sceneBox.expandByObject(g);
}

// ---------- views ----------
const views = ['Photo', 'Orbit', 'Back', 'Drone', 'Standing', 'Top'];
function setView(name) {
  const mid = LH.base.clone().add(new THREE.Vector3(0, LH.h / 2, 0));
  const P = new THREE.Vector3().fromArray(L.camera.pos), p = rad(L.camera.pitch_up_deg || 0);
  let pos, tgt = mid, fov = 40;
  const polar = (dist, azDeg, elDeg) => mid.clone().add(new THREE.Vector3(
    Math.sin(rad(azDeg)) * Math.cos(rad(elDeg)), Math.sin(rad(elDeg)), Math.cos(rad(azDeg)) * Math.cos(rad(elDeg))).multiplyScalar(dist));
  if (name === 'Orbit') pos = polar(120, 45, 25);
  else if (name === 'Back') pos = polar(110, 200, 6);
  else if (name === 'Drone') pos = polar(70, -12, 48);
  else if (name === 'Standing') {
    const dir = new THREE.Vector3(P.x - LH.base.x, 0, P.z - LH.base.z).normalize();
    pos = LH.base.clone().addScaledVector(dir, 22); pos.y = LH.base.y + 7; fov = 40;
    tgt = LH.base.clone().add(new THREE.Vector3(0, 2, 0));
  } else if (name === 'Top') {
    const c = sceneBox.getCenter(new THREE.Vector3()), s = sceneBox.getSize(new THREE.Vector3());
    tgt = new THREE.Vector3(c.x, 0, c.z);
    pos = new THREE.Vector3(c.x, Math.max(s.x, s.z) * 0.75 / Math.tan(rad(20)) , c.z + 0.5);
  } else {
    name = 'Photo'; pos = P; fov = L.camera.vfov_deg;
    tgt = P.clone().add(new THREE.Vector3(0, Math.sin(p), -Math.cos(p)).multiplyScalar(60));
  }
  camera.fov = fov; camera.updateProjectionMatrix();
  camera.position.copy(pos); controls.target.copy(tgt); controls.update();
  document.querySelectorAll('#btns button').forEach((b) => b.classList.toggle('on', b.textContent === name));
}
for (const v of views) {
  const b = document.createElement('button'); b.textContent = v; b.onclick = () => setView(v);
  document.getElementById('btns').appendChild(b);
}
const cmp = document.getElementById('cmp');
if (D.photo.data) cmp.src = 'data:image/jpeg;base64,' + D.photo.data;
document.getElementById('cmpBox').onchange = (e) => { cmp.style.display = e.target.checked ? 'block' : 'none'; };
addEventListener('resize', () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });

const V = window.__viewer = { scene, camera, renderer, controls, ready: false, setView };
let loaded = false, frames = 0, t0 = performance.now(), fps = 0;
const clock = new THREE.Clock(), stat = document.getElementById('stat');
const showStat = () => { stat.textContent = renderer.info.render.triangles.toLocaleString() + ' triangles · ' + fps.toFixed(0) + ' fps'; };
function tick() {
  requestAnimationFrame(tick);
  U.uTime.value = clock.getElapsedTime();
  controls.update();
  if (camera.position.y < 0.5) camera.position.y = 0.5;
  dome.position.copy(camera.position);
  seaMesh.position.set(camera.position.x, 0, camera.position.z);
  renderer.render(scene, camera);
  if (loaded && !V.ready) { V.ready = true; document.getElementById('load').style.display = 'none'; showStat(); }
  if (++frames >= 20) {
    const t = performance.now(); fps = frames * 1000 / (t - t0); frames = 0; t0 = t;
    if (loaded) showStat();
  }
}
(async () => {
  setView('Photo'); tick();
  await Promise.all((L.pieces || []).map(addPiece));
  if (L.assets) await addAssets(L.assets);
  if (sceneBox.isEmpty()) sceneBox.set(new THREE.Vector3(-50, 0, -150), new THREE.Vector3(50, 30, 0));
  const sph = sceneBox.getBoundingSphere(new THREE.Sphere()), R = sph.radius * 1.05, sc = sunLight.shadow.camera;
  sunLight.target.position.copy(sph.center);
  sunLight.position.copy(sph.center).addScaledVector(SUN, R * 2);
  sc.left = -R; sc.right = R; sc.top = R; sc.bottom = -R; sc.near = 0.5; sc.far = R * 4; sc.updateProjectionMatrix();
  const want = new URLSearchParams(location.search).get('view');
  setView(views.find((v) => v.toLowerCase() === (want || '').toLowerCase()) || 'Photo');
  loaded = true;
})().catch((e) => { console.error(e); stat.textContent = 'load error: ' + e.message; });
</script></body></html>
"""

if __name__ == "__main__":
    main()
