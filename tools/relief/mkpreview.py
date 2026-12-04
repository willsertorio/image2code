#!/usr/bin/env python3
"""Standalone preview player for a folder of keyframe reliefs: mkpreview.py <relief dir> <out.html> <title>"""
import base64, json, pathlib, sys
rel, out, title = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
cams = json.loads((rel / 'cameras.json').read_text())
files = {p.name: 'data:' + ('image/jpeg' if p.suffix == '.jpg' else 'model/gltf-binary') + ';base64,' + base64.b64encode(p.read_bytes()).decode() for p in rel.iterdir() if p.suffix in ('.jpg', '.glb')}
html = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>__TITLE__ · preview</title>
<style>html,body{margin:0;height:100%;background:#000;color:#eee;font:14px system-ui,sans-serif;overflow:hidden}
#wrap{position:fixed;inset:0;display:flex;align-items:center;justify-content:center}canvas{display:block}
#bar{position:fixed;left:0;right:0;bottom:0;display:flex;gap:10px;align-items:center;padding:8px 12px;background:rgba(0,0,0,.55)}
button{background:#2a2a2a;color:#eee;border:1px solid #555;border-radius:6px;padding:6px 12px;cursor:pointer;font:inherit}input[type=range]{flex:1}#msg{position:fixed;top:10px;left:12px;opacity:.8}</style>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"}}</script></head><body>
<div id="wrap"></div><div id="msg">Loading…</div>
<div id="bar"><button id="pp">Pause</button><input id="sl" type="range" min="0" max="1" step="0.001" value="0"><span id="tt">0.0 s</span><label><input id="look" type="checkbox"> look around (drag)</label></div>
<script id="cams" type="application/json">__CAMS__</script><script id="files" type="application/json">__FILES__</script>
<script type="module">
import * as THREE from 'three'; import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
const cams = JSON.parse(document.getElementById('cams').textContent), files = JSON.parse(document.getElementById('files').textContent), $ = (s) => document.querySelector(s);
const renderer = new THREE.WebGLRenderer({ antialias: true }); renderer.toneMapping = THREE.NoToneMapping; $('#wrap').appendChild(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x2f62b0); const camera = new THREE.PerspectiveCamera(cams.fov, cams.aspect, 0.3, 3000);
function fit() { const w = Math.min(innerWidth, innerHeight * cams.aspect); renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.setSize(w, w / cams.aspect); } fit(); addEventListener('resize', fit);
const L = new GLTFLoader(), TL = new THREE.TextureLoader(), kf = [];
for (const k of cams.keyframes) { const g = await L.loadAsync(files[k.mesh]); const t = await TL.loadAsync(files[k.image]); t.colorSpace = THREE.SRGBColorSpace; t.flipY = false; t.anisotropy = 4;
  const m = g.scene.children[0]; m.material = new THREE.MeshBasicMaterial({ map: t }); m.visible = false; m.frustumCulled = false; scene.add(m);
  const m2 = new THREE.Mesh(m.geometry, new THREE.MeshBasicMaterial({ map: t, transparent: true, opacity: 0 })); m2.position.copy(m.position); m2.scale.copy(m.scale); m2.visible = false; m2.frustumCulled = false; m2.renderOrder = 2; m2.onBeforeRender = (rr) => rr.clearDepth(); scene.add(m2);
  kf.push({ t: k.t, m, m2 }); $('#msg').textContent = 'Loading ' + kf.length + ' / ' + cams.keyframes.length; }
$('#msg').textContent = ''; const F = cams.frames, DUR = F[F.length - 1].t, V = (a) => new THREE.Vector3().fromArray(a); let yaw = 0, pitch = 0;
function setTime(t) { t = Math.min(DUR, Math.max(0, t)); let i = 0; while (i < F.length - 2 && F[i + 1].t <= t) i++; const a = F[i], b = F[i + 1], u = Math.min(1, Math.max(0, (t - a.t) / (b.t - a.t)));
  camera.position.copy(V(a.position).lerp(V(b.position), u)); const up = V(a.up).lerp(V(b.up), u).normalize(), fw = V(a.forward).lerp(V(b.forward), u).normalize();
  if (yaw || pitch) { const right = new THREE.Vector3().crossVectors(fw, up).normalize(); fw.applyAxisAngle(up, yaw).applyAxisAngle(right, pitch); }
  camera.up.copy(up); camera.lookAt(camera.position.clone().add(fw));
  // the two keyframes around t: the nearer one is drawn solid over the other, and the other is dissolved in on top around the midpoint
  let j = 0; while (j < kf.length - 2 && kf[j + 1].t <= t) j++; const A = kf[j], B = kf[j + 1], v = Math.min(1, Math.max(0, (t - A.t) / (B.t - A.t)));
  const sm = (x) => { x = Math.min(1, Math.max(0, (x - 0.35) / 0.3)); return x * x * (3 - 2 * x); }, wB = sm(v), near = v < 0.5 ? A : B, far = v < 0.5 ? B : A, wFar = v < 0.5 ? wB : 1 - wB;
  kf.forEach((k) => { k.m.visible = false; k.m2.visible = false; });
  far.m.visible = true; far.m.renderOrder = 0; far.m.onBeforeRender = () => {}; near.m.visible = true; near.m.renderOrder = 1; near.m.onBeforeRender = (rr) => rr.clearDepth();
  if (wFar > 0.002) { far.m2.visible = true; far.m2.material.opacity = wFar; }
  renderer.render(scene, camera); $('#sl').value = t / DUR; $('#tt').textContent = t.toFixed(1) + ' s'; }
let playing = true, t = 0, last = performance.now();
$('#pp').onclick = () => { playing = !playing; $('#pp').textContent = playing ? 'Pause' : 'Play'; last = performance.now(); };
$('#sl').oninput = (e) => { playing = false; $('#pp').textContent = 'Play'; t = e.target.value * DUR; };
let drag = null; renderer.domElement.addEventListener('pointerdown', (e) => { if ($('#look').checked) drag = [e.clientX, e.clientY, yaw, pitch]; });
addEventListener('pointermove', (e) => { if (drag) { yaw = drag[2] + (e.clientX - drag[0]) * 0.002; pitch = Math.max(-0.5, Math.min(0.5, drag[3] + (e.clientY - drag[1]) * 0.002)); } }); addEventListener('pointerup', () => { drag = null; });
$('#look').onchange = (e) => { if (!e.target.checked) yaw = pitch = 0; };
window.__preview = { setTime, DUR, ready: true };
renderer.setAnimationLoop(() => { const now = performance.now(); if (playing) { t += (now - last) / 1000; if (t > DUR + 0.6) t = 0; } last = now; setTime(t); });
</script></body></html>'''
open(out, 'w').write(html.replace('__TITLE__', title).replace('__CAMS__', json.dumps(cams)).replace('__FILES__', json.dumps(files)))
print(out, round(len(html) / 1e6 + sum(len(v) for v in files.values()) / 1e6, 1), 'MB')
