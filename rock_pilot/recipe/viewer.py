#!/usr/bin/env python3
"""Build one self-contained three.js viewer page from a scene folder.

    python viewer.py <scene_folder> --out <viewer.html>

Axes: Y up, metres, sea/zero at y = 0, the photographer looks along -z.
Every GLB, tree card PNG, the photo and scene.json are embedded; only three.js comes from a CDN.
"""
import argparse, base64, glob, io, json, os, struct
from PIL import Image, ImageChops

try:
    import numpy as np
except ImportError:
    np = None

_SRGB_TO_LIN = [
    (i / 255.0) / 12.92 if (i / 255.0) <= 0.04045 else (((i / 255.0) + 0.055) / 1.055) ** 2.4
    for i in range(256)
]


def b64(data):
    return base64.b64encode(data).decode("ascii")


def far_sibling(f):
    if "_near.glb" in f:
        return f.replace("_near.glb", "_far.glb")
    if f.lower().endswith(".glb") and not f.lower().endswith("_far.glb"):
        return f[:-4] + "_far.glb"
    return None


def _linear_mean_opaque_from_image(im):
    """Return (sum_r, sum_g, sum_b, count) in linear space for pixels with alpha > 128."""
    rgba = im.convert("RGBA")
    if np is not None:
        arr = np.asarray(rgba, dtype=np.uint8)
        mask = arr[:, :, 3] > 128
        cnt = int(mask.sum())
        if cnt == 0:
            return 0.0, 0.0, 0.0, 0
        lut = np.asarray(_SRGB_TO_LIN, dtype=np.float64)
        rgb = lut[arr[mask, :3]]
        return float(rgb[:, 0].sum()), float(rgb[:, 1].sum()), float(rgb[:, 2].sum()), cnt
    raw = rgba.tobytes()
    lut = _SRGB_TO_LIN
    sr = sg = sb = 0.0
    cnt = 0
    for i in range(0, len(raw), 4):
        if raw[i + 3] > 128:
            sr += lut[raw[i]]
            sg += lut[raw[i + 1]]
            sb += lut[raw[i + 2]]
            cnt += 1
    return sr, sg, sb, cnt


def measure_glb_foliage_mean(glb_bytes):
    """Measure mean linear RGB of opaque pixels (alpha > 128) across alpha-masked GLB textures."""
    if len(glb_bytes) < 20 or glb_bytes[:4] != b"glTF":
        return None
    pos = 12
    gltf = None
    bin_chunk = b""
    n = len(glb_bytes)
    while pos + 8 <= n:
        clen, ctype = struct.unpack_from("<I4s", glb_bytes, pos)
        pos += 8
        chunk = glb_bytes[pos : pos + clen]
        pos += clen
        if ctype == b"JSON":
            gltf = json.loads(chunk.decode("utf-8"))
        elif ctype == b"BIN\x00":
            bin_chunk = chunk
    if not gltf:
        return None
    mats = gltf.get("materials") or []
    textures = gltf.get("textures") or []
    images = gltf.get("images") or []
    views = gltf.get("bufferViews") or []
    img_indices = set()
    for m in mats:
        if m.get("alphaMode") not in ("MASK", "BLEND"):
            continue
        pbr = m.get("pbrMetallicRoughness") or {}
        tex_info = pbr.get("baseColorTexture")
        if not tex_info or "index" not in tex_info:
            continue
        ti = tex_info["index"]
        if 0 <= ti < len(textures):
            si = textures[ti].get("source")
            if si is not None and 0 <= si < len(images):
                img_indices.add(si)
    if not img_indices:
        return None
    sr = sg = sb = 0.0
    cnt = 0
    for si in sorted(img_indices):
        img_def = images[si]
        img_bytes = None
        if "bufferView" in img_def:
            bv = views[img_def["bufferView"]]
            off = bv.get("byteOffset", 0)
            blen = bv["byteLength"]
            img_bytes = bin_chunk[off : off + blen]
        elif isinstance(img_def.get("uri"), str) and img_def["uri"].startswith("data:"):
            _, b64part = img_def["uri"].split(",", 1)
            img_bytes = base64.b64decode(b64part)
        if not img_bytes:
            continue
        with Image.open(io.BytesIO(img_bytes)) as im:
            r, g, b, c = _linear_mean_opaque_from_image(im)
            sr += r
            sg += g
            sb += b
            cnt += c
    if cnt == 0:
        return None
    return [sr / cnt, sg / cnt, sb / cnt]


def dilate_card_png(path):
    """Dilate foliage RGB into transparent pixels while preserving original alpha."""
    im = Image.open(path).convert("RGBA")
    orig_alpha = im.getchannel("A")
    cur = im
    for step in (1, 1, 2, 2, 4, 4, 8, 8):
        for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
            shifted = ImageChops.offset(cur, dx, dy)
            cur = Image.alpha_composite(shifted, cur)
    cur.putalpha(orig_alpha)
    buf = io.BytesIO()
    cur.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def expand_scatter_globs(layout, root):
    for g in layout.get("scatter", []) or []:
        raw_files = g.get("files", [])
        raw_weights = g.get("weights")
        has_weights = isinstance(raw_weights, list) and len(raw_weights) == len(raw_files)
        new_files, new_weights = [], []
        for idx, entry in enumerate(raw_files):
            w = raw_weights[idx] if has_weights else 1
            if glob.has_magic(entry):
                matches = sorted(glob.glob(os.path.join(root, entry)))
                if not matches:
                    raise FileNotFoundError(f"scatter glob matched no files: {entry}")
                for m in matches:
                    rel = os.path.relpath(m, root).replace(os.sep, "/")
                    new_files.append(rel)
                    if has_weights:
                        new_weights.append(w)
            else:
                new_files.append(entry)
                if has_weights:
                    new_weights.append(w)
        g["files"] = new_files
        if has_weights:
            g["weights"] = new_weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = os.path.abspath(a.scene_dir)
    scene_path = os.path.join(root, "scene.json")
    layout = json.load(open(scene_path))
    expand_scatter_globs(layout, root)

    files = []
    lod_far = {}
    scatter_files = set()
    for p in layout.get("pieces", []) or []:
        f = p["file"]
        far_f = far_sibling(f)
        has_far = bool(far_f and os.path.isfile(os.path.join(root, far_f)))
        lod = p.get("lod")
        if lod == "far" and has_far:
            lod_far[f] = far_f
            files.append(far_f)
        elif lod == "near":
            files.append(f)
        else:
            files.append(f)
            if has_far:
                lod_far[f] = far_f
                files.append(far_f)
    for g in layout.get("scatter", []) or []:
        for f in g.get("files", []):
            files.append(f)
            scatter_files.add(f)
            if "_near.glb" in f:
                far_f = f.replace("_near.glb", "_far.glb")
                if os.path.isfile(os.path.join(root, far_f)):
                    lod_far[f] = far_f
                    files.append(far_f)
                    scatter_files.add(far_f)
    if layout.get("assets") and layout["assets"].get("file"):
        files.append(layout["assets"]["file"])

    glbs = {}
    cards = {}
    foliage_mean = {}
    total_raw = 0
    for f in files:
        if f.lower().endswith(".png"):
            if f not in cards:
                fpath = os.path.join(root, f)
                raw = dilate_card_png(fpath)
                cards[f] = b64(raw)
                total_raw += len(raw)
                if f in scatter_files:
                    with Image.open(fpath) as im:
                        sr, sg, sb, cnt = _linear_mean_opaque_from_image(im)
                        if cnt > 0:
                            foliage_mean[f] = [sr / cnt, sg / cnt, sb / cnt]
                print(f"  card  {f:28s} {len(raw) / 1e6:6.2f} MB")
        else:
            if f not in glbs:
                raw = open(os.path.join(root, f), "rb").read()
                glbs[f] = b64(raw)
                total_raw += len(raw)
                if f in scatter_files:
                    fm = measure_glb_foliage_mean(raw)
                    if fm is not None:
                        foliage_mean[f] = fm
                print(f"  glb   {f:28s} {len(raw) / 1e6:6.2f} MB")

    sky_jpg = ""
    sky_cfg = layout.get("sky")
    if isinstance(sky_cfg, dict) and sky_cfg.get("mode") == "hdri" and not layout.get("room"):
        sky_file = sky_cfg.get("file", "")
        sky_path = os.path.join(root, sky_file) if sky_file else ""
        if sky_file and os.path.isfile(sky_path):
            raw_sky = open(sky_path, "rb").read()
            sky_jpg = b64(raw_sky)
            total_raw += len(raw_sky)
            print(f"  sky   {sky_file:28s} {len(raw_sky) / 1e6:6.2f} MB")
        else:
            print(f"  WARNING: sky file missing ({sky_file!r}); falling back to fog mode")
            sky_cfg["mode"] = "fog"

    photo = {"data": "", "w": 3, "h": 2}
    if layout.get("photo"):
        im = Image.open(os.path.join(root, layout["photo"])).convert("RGB")
        if im.width > 1280:
            im = im.resize((1280, round(im.height * 1280 / im.width)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
        raw_p = buf.getvalue()
        total_raw += len(raw_p)
        photo = {"data": b64(raw_p), "w": im.width, "h": im.height}
        print(f"  photo {layout['photo']:28s} {len(raw_p) / 1e6:6.2f} MB ({im.width}x{im.height})")

    print(f"  total embedded                     {total_raw / 1e6:6.2f} MB ({len(glbs)} meshes, {len(cards)} cards)")
    data = json.dumps({
        "layout": layout,
        "glbs": glbs,
        "cards": cards,
        "photo": photo,
        "lod_far": lod_far,
        "sky_jpg": sky_jpg,
        "foliage_mean": foliage_mean,
    }).replace("</", "<\\/")
    html = TEMPLATE.replace("/*__DATA__*/null", data)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        f.write(html)
    print(f"  wrote {a.out}  {os.path.getsize(a.out) / 1e6:.2f} MB")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scene viewer</title>
<style>
html,body{margin:0;height:100%;overflow:hidden;background:#222;font:13px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
canvas{display:block;position:relative;z-index:0}
#panel{display:none;position:fixed;left:10px;top:10px;background:rgba(20,22,28,.72);color:#eee;padding:8px 10px;border-radius:8px;z-index:20}
#panel button{font:inherit;margin:0 4px 4px 0;padding:4px 9px;border:0;border-radius:5px;background:#3a3f4b;color:#eee;cursor:pointer}
#panel button.on{background:#d98a4a;color:#111}
#panel label{display:block;margin:2px 0 4px;cursor:pointer}
#stat{opacity:.75;font-size:11px}
#cmp{position:fixed;top:0;left:50%;height:100%;transform:translateX(-50%);opacity:.5;pointer-events:none;display:none;z-index:10}
#load{position:fixed;inset:0;display:flex;align-items:center;justify-content:center;color:#ddd;z-index:15;pointer-events:none}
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
const ROOM = L.room || null;
const SKY = L.sky || { mode: 'sunset' };
const HDRI_MODE = !ROOM && SKY.mode === 'hdri' && !!D.sky_jpg;
const FOG_MODE = !ROOM && SKY.mode === 'fog';
const HAS_SEA = !ROOM && L.sea !== false;
const SEA_Y = L.sea_level_m ?? 0;
const SUN_CFG = L.sun || { azimuth_deg: -125, elevation_deg: 10 };
const az = rad(SUN_CFG.azimuth_deg), el = rad(SUN_CFG.elevation_deg);
const SUN = new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el)).normalize();

// ---------- sky + sea GLSL (colours authored in sRGB, written straight to the canvas) ----------
const GLSL = /* glsl */`
uniform float uTime; uniform vec3 uSunDir; uniform vec3 uFogCol; uniform float uFogMode; uniform float uHasSea; uniform float uSeaLevel;
float hash(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
float noise(vec2 p){ vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y); }
vec3 toLin(vec3 c){ c = clamp(c, 0.0, 1.0); return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c)); }
vec3 toSrgb(vec3 c){ c = clamp(c, 0.0, 1.0); return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c)); }

vec3 skyBase(vec3 d){
  float y = clamp(d.y, 0.0, 1.0);
  if (uFogMode > 0.5) return mix(uFogCol, min(vec3(1.0), uFogCol * 1.08 + 0.03), smoothstep(0.0, 0.85, y));
  float w = pow(0.5 + 0.5 * dot(normalize(d.xz + 1e-5), normalize(uSunDir.xz + 1e-5)), 3.0);
  float t1 = smoothstep(0.0, 0.20, y), t2 = smoothstep(0.04, 0.36, y);
  vec3 warm = mix(vec3(0.96, 0.78, 0.53), vec3(0.85, 0.78, 0.70), t1);
  vec3 cool = mix(vec3(0.97, 0.76, 0.56), vec3(0.87, 0.76, 0.67), t1);
  vec3 c = mix(mix(cool, warm, w), vec3(0.71, 0.68, 0.71), t2);
  c += vec3(0.30, 0.16, 0.04) * pow(max(dot(d, uSunDir), 0.0), 12.0);
  return c;
}
vec3 sky(vec3 d){
  if (uFogMode > 0.5) return skyBase(d);
  float s = max(dot(d, uSunDir), 0.0);
  return skyBase(d) + vec3(1.0, 0.85, 0.60) * (0.25 * pow(s, 200.0) + smoothstep(0.99985, 0.99995, s));
}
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
  float dist = max(ro.y - uSeaLevel, 0.5) / (-d.y);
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
const fogColor = new THREE.Color(SKY.color || '#eef0ea');
if (FOG_MODE) scene.fog = new THREE.FogExp2(fogColor, SKY.density ?? 0.01);
else if (HDRI_MODE && (SKY.density ?? 0) > 0) scene.fog = new THREE.FogExp2(fogColor, SKY.density);

const camera = new THREE.PerspectiveCamera(L.camera.vfov_deg, innerWidth / innerHeight, 0.1, 20000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.maxDistance = 1200;

const fogSrgb = new THREE.Vector3();
{ const c = new THREE.Color(SKY.color || '#eef0ea').convertLinearToSRGB(); fogSrgb.set(c.r, c.g, c.b); }
const U = {
  uTime: { value: 0 }, uSunDir: { value: SUN.clone() },
  uFogCol: { value: fogSrgb }, uFogMode: { value: FOG_MODE ? 1 : 0 }, uHasSea: { value: HAS_SEA ? 1 : 0 },
  uSeaLevel: { value: SEA_Y },
};
let dome = null, seaMesh = null, sunLight = null;
let hemiIntensity = 0.7;
const sceneBox = new THREE.Box3();
const piecesBox = new THREE.Box3();
const scatterBox = new THREE.Box3();
const terrainBox = new THREE.Box3();
let outdoorBounds = null;
let forestView = null;
const scatterInstances = [];

// ---------- room (indoors) vs sky/sun/sea (outdoors) ----------
let roomBounds = null;
function floorY(x, z) {
  if (!ROOM) return 0;
  const z0 = ROOM.z[0], z1 = ROOM.z[1];
  const zDir = Math.sign(z1 - z0) || -1;
  return (z - z0) * zDir * (ROOM.floor_rise_per_m || 0);
}
if (ROOM) {
  const ceilCol = ROOM.ceiling || '#101114';
  scene.background = new THREE.Color(ceilCol);
  document.body.style.background = ceilCol;

  const rx0 = Math.min(ROOM.x[0], ROOM.x[1]), rx1 = Math.max(ROOM.x[0], ROOM.x[1]);
  const rz0 = Math.min(ROOM.z[0], ROOM.z[1]), rz1 = Math.max(ROOM.z[0], ROOM.z[1]);
  const rw = rx1 - rx0, rd = rz1 - rz0, rh = ROOM.height_m || 9;
  const rcx = (rx0 + rx1) * 0.5, rcz = (rz0 + rz1) * 0.5;
  const minFloorY = Math.min(0, floorY(rcx, rz0), floorY(rcx, rz1));
  const wallH = rh - minFloorY, wallMidY = minFloorY + wallH * 0.5;
  roomBounds = { x0: rx0, x1: rx1, z0: rz0, z1: rz1, w: rw, d: rd, h: rh, cx: rcx, cz: rcz };

  const floorMat = new THREE.MeshStandardMaterial({ color: ROOM.floor || '#3a3d42', roughness: 0.85, metalness: 0 });
  const wallMat = new THREE.MeshStandardMaterial({ color: ROOM.walls || '#1b1c20', roughness: 0.85, metalness: 0 });
  const ceilMat = new THREE.MeshStandardMaterial({ color: ceilCol, roughness: 0.85, metalness: 0 });

  const floorGeo = new THREE.PlaneGeometry(rw, rd, 1, 1);
  floorGeo.rotateX(-Math.PI / 2);
  floorGeo.translate(rcx, 0, rcz);
  const fpos = floorGeo.attributes.position;
  for (let i = 0; i < fpos.count; i++) fpos.setY(i, floorY(fpos.getX(i), fpos.getZ(i)));
  floorGeo.computeVertexNormals();
  const floorMesh = new THREE.Mesh(floorGeo, floorMat);
  floorMesh.receiveShadow = true;
  scene.add(floorMesh);

  const ceilGeo = new THREE.PlaneGeometry(rw, rd);
  ceilGeo.rotateX(Math.PI / 2);
  const ceilMesh = new THREE.Mesh(ceilGeo, ceilMat);
  ceilMesh.position.set(rcx, rh, rcz);
  ceilMesh.receiveShadow = true;
  scene.add(ceilMesh);

  const backWall = new THREE.Mesh(new THREE.PlaneGeometry(rw, wallH), wallMat);
  backWall.position.set(rcx, wallMidY, rz0);
  backWall.receiveShadow = true;
  scene.add(backWall);

  const frontWall = new THREE.Mesh(new THREE.PlaneGeometry(rw, wallH), wallMat);
  frontWall.rotation.y = Math.PI;
  frontWall.position.set(rcx, wallMidY, rz1);
  frontWall.receiveShadow = true;
  scene.add(frontWall);

  const leftWall = new THREE.Mesh(new THREE.PlaneGeometry(rd, wallH), wallMat);
  leftWall.rotation.y = Math.PI / 2;
  leftWall.position.set(rx0, wallMidY, rcz);
  leftWall.receiveShadow = true;
  scene.add(leftWall);

  const rightWall = new THREE.Mesh(new THREE.PlaneGeometry(rd, wallH), wallMat);
  rightWall.rotation.y = -Math.PI / 2;
  rightWall.position.set(rx1, wallMidY, rcz);
  rightWall.receiveShadow = true;
  scene.add(rightWall);

  const amb = ROOM.ambient ?? 0.5;
  hemiIntensity = 1.2 * amb;
  scene.add(new THREE.HemisphereLight('#ffffff', ROOM.floor || '#3a3d42', hemiIntensity));
  scene.add(new THREE.AmbientLight('#ffffff', 2.4 * amb));

  const lights = ROOM.lights || [];
  lights.forEach((lt, idx) => {
    const pl = new THREE.PointLight(lt.color || '#fff1dd', 2.0 * (lt.intensity ?? 1.0), 0, 0);
    pl.position.fromArray(lt.pos || [rcx, rh - 0.5, rcz]);
    if (idx < 2) {
      pl.castShadow = true;
      pl.shadow.mapSize.set(1024, 1024);
      pl.shadow.bias = -0.002;
      pl.shadow.normalBias = 0.05;
      pl.shadow.radius = 3;
    }
    scene.add(pl);
  });

  controls.maxDistance = 0.5 * Math.hypot(rw, rh, rd);
  sceneBox.expandByPoint(new THREE.Vector3(rx0, minFloorY, rz0));
  sceneBox.expandByPoint(new THREE.Vector3(rx1, rh, rz1));
} else {
  const rayVS = `varying vec3 vRay; void main(){ vec4 wp = modelMatrix * vec4(position, 1.0); vRay = wp.xyz - cameraPosition; gl_Position = projectionMatrix * viewMatrix * wp; }`;
  if (!HDRI_MODE) {
    dome = new THREE.Mesh(new THREE.SphereGeometry(5000, 48, 24), new THREE.ShaderMaterial({
      uniforms: U, side: THREE.BackSide, depthTest: false, depthWrite: false, toneMapped: false, vertexShader: rayVS,
      fragmentShader: `varying vec3 vRay; ${GLSL}
        void main(){ vec3 d = normalize(vRay);
          vec3 c = d.y >= 0.0 ? sky(d) : (uHasSea > 0.5 ? sea(cameraPosition, d) : (uFogMode > 0.5 ? uFogCol : skyBase(normalize(vec3(d.x, 0.004, d.z)))));
          c += (hash(gl_FragCoord.xy) - 0.5) / 255.0; gl_FragColor = vec4(c, 1.0); }` }));
    dome.renderOrder = -10; dome.frustumCulled = false; scene.add(dome);
  }

  if (HAS_SEA) {
    const seaGeo = new THREE.CircleGeometry(3000, 64); seaGeo.rotateX(-Math.PI / 2);
    seaMesh = new THREE.Mesh(seaGeo, new THREE.ShaderMaterial({
      uniforms: U, toneMapped: false, vertexShader: rayVS,
      fragmentShader: `varying vec3 vRay; ${GLSL}
        void main(){ vec3 c = sea(cameraPosition, normalize(vRay)); c += (hash(gl_FragCoord.xy) - 0.5) / 255.0; gl_FragColor = vec4(c, 1.0); }` }));
    seaMesh.frustumCulled = false; scene.add(seaMesh);
  }

  // environment light from the sky
  if (!HDRI_MODE) {
    const es = new THREE.Scene();
    es.add(new THREE.Mesh(new THREE.SphereGeometry(100, 32, 16), new THREE.ShaderMaterial({
      uniforms: U, side: THREE.BackSide, vertexShader: `varying vec3 vDir; void main(){ vDir = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: `varying vec3 vDir; ${GLSL}
        void main(){ vec3 d = normalize(vDir);
          vec3 low = uFogMode > 0.5 ? toLin(uFogCol) * 0.35 : vec3(0.03, 0.035, 0.045);
          gl_FragColor = vec4(d.y >= 0.0 ? toLin(skyBase(d)) : low, 1.0); }` })));
    const pm = new THREE.PMREMGenerator(renderer);
    scene.environment = pm.fromScene(es, 0, 1, 500).texture; pm.dispose();
    scene.environmentIntensity = FOG_MODE ? 0.5 : 0.6;
  }
  sunLight = new THREE.DirectionalLight(FOG_MODE ? '#F4F6F0' : '#FFBE8A', FOG_MODE ? 0.9 : 4.2);
  sunLight.castShadow = true; sunLight.shadow.mapSize.set(4096, 4096);
  sunLight.shadow.bias = -0.0004; sunLight.shadow.normalBias = 0.10; sunLight.shadow.radius = 2.5;
  if (FOG_MODE) sunLight.shadow.intensity = 0.45;
  scene.add(sunLight, sunLight.target);
  hemiIntensity = HDRI_MODE ? 0.7 * 0.35 : (FOG_MODE ? 2.6 : 0.7);
  scene.add(new THREE.HemisphereLight(FOG_MODE ? fogColor : '#BFC6DD', FOG_MODE ? '#6b7468' : '#5A5048', hemiIntensity));
  if (FOG_MODE) scene.add(new THREE.AmbientLight('#ffffff', 0.5));
}

// ---------- terrain ----------
function hash2(ix, iz, seed) {
  let h = (Math.imul(ix, 374761393) + Math.imul(iz, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}
function vnoise(x, z, seed) {
  const ix = Math.floor(x), iz = Math.floor(z), fx = x - ix, fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx), uz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz, seed), b = hash2(ix + 1, iz, seed);
  const c = hash2(ix, iz + 1, seed), d = hash2(ix + 1, iz + 1, seed);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}
const T = ROOM ? null : (L.terrain || null);
const T_ZNEAR = T ? Math.max(T.z[0], T.z[1]) : 0;
function terrainY(x, z) {
  if (!T) return 0;
  const s = T.seed || 1;
  const n = (0.7 * vnoise(x / 90, z / 90, s) + 0.3 * vnoise(x / 30, z / 30, s + 101)) * 2 - 1;
  return (T.y_at_near || 0) + (T.rise_per_m || 0) * (T_ZNEAR - z) + (T.cross_rise_per_m || 0) * x + (T.noise_m || 0) * n;
}
if (T) {
  const x0 = Math.min(T.x[0], T.x[1]), x1 = Math.max(T.x[0], T.x[1]);
  const z0 = Math.min(T.z[0], T.z[1]), z1 = Math.max(T.z[0], T.z[1]);
  const nx = Math.min(256, Math.max(2, Math.round((x1 - x0) / 3)));
  const nz = Math.min(256, Math.max(2, Math.round((z1 - z0) / 3)));
  const geo = new THREE.PlaneGeometry(x1 - x0, z1 - z0, nx, nz);
  geo.rotateX(-Math.PI / 2);
  geo.translate((x0 + x1) / 2, 0, (z0 + z1) / 2);
  const pos = geo.attributes.position, cols = new Float32Array(pos.count * 3);
  const base = new THREE.Color(T.color || '#27352a'), seed = (T.seed || 1) + 37;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), z = pos.getZ(i), y = terrainY(x, z);
    pos.setY(i, y);
    const v = 0.85 + 0.30 * vnoise(x / 18, z / 18, seed);
    cols[i * 3] = base.r * v; cols[i * 3 + 1] = base.g * v; cols[i * 3 + 2] = base.b * v;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(cols, 3));
  geo.computeVertexNormals();
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95, metalness: 0 }));
  mesh.receiveShadow = true;
  scene.add(mesh);
  sceneBox.expandByObject(mesh);
  terrainBox.expandByObject(mesh);
}

// ---------- models (load each GLB / card once) ----------
const loader = new GLTFLoader(), glbCache = new Map(), cardCache = new Map(), triCache = new Map(), taperGeoCache = new Map(), treeMetricsCache = new Map();
function getTreeMetrics(glbFile, prims, mCenter) {
  if (treeMetricsCache.has(glbFile)) return treeMetricsCache.get(glbFile);
  const v = new THREE.Vector3();
  let yMin = Infinity, yMax = -Infinity;
  let xMin = Infinity, xMax = -Infinity, zMin = Infinity, zMax = -Infinity;
  const mPrims = prims.map((prim) => mCenter.clone().multiply(prim.matrixWorld));
  for (let pi = 0; pi < prims.length; pi++) {
    const pos = prims[pi].geometry.attributes.position;
    if (!pos) continue;
    const mPrim = mPrims[pi];
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i).applyMatrix4(mPrim);
      if (v.y < yMin) yMin = v.y;
      if (v.y > yMax) yMax = v.y;
      if (v.x < xMin) xMin = v.x;
      if (v.x > xMax) xMax = v.x;
      if (v.z < zMin) zMin = v.z;
      if (v.z > zMax) zMax = v.z;
    }
  }
  const y0 = Number.isFinite(yMin) ? yMin : 0;
  const H = Number.isFinite(yMax) ? Math.max(1e-6, yMax - y0) : 1;
  const yCut = y0 + 0.06 * H;
  let bxMin = Infinity, bxMax = -Infinity, bzMin = Infinity, bzMax = -Infinity, baseCount = 0;
  for (let pi = 0; pi < prims.length; pi++) {
    const pos = prims[pi].geometry.attributes.position;
    if (!pos) continue;
    const mPrim = mPrims[pi];
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i).applyMatrix4(mPrim);
      if (v.y < yCut) {
        if (v.x < bxMin) bxMin = v.x;
        if (v.x > bxMax) bxMax = v.x;
        if (v.z < bzMin) bzMin = v.z;
        if (v.z > bzMax) bzMax = v.z;
        baseCount++;
      }
    }
  }
  const cx = baseCount >= 3 ? 0.5 * (bxMin + bxMax) : (Number.isFinite(xMin) ? 0.5 * (xMin + xMax) : 0);
  const cz = baseCount >= 3 ? 0.5 * (bzMin + bzMax) : (Number.isFinite(zMin) ? 0.5 * (zMin + zMax) : 0);
  const metrics = { y0, H, cx, cz };
  treeMetricsCache.set(glbFile, metrics);
  return metrics;
}
function getTaperedGeometry(glbFile, primIdx, srcGeo, mPrim, metrics, taper, widthScale) {
  if (taper === 0 && widthScale === 1) return srcGeo;
  const key = `${glbFile}|${primIdx}|${taper}|${widthScale}`;
  if (taperGeoCache.has(key)) return taperGeoCache.get(key);
  const geo = srcGeo.clone();
  const pos = geo.attributes.position;
  const mPrimInv = mPrim.clone().invert();
  const v = new THREE.Vector3();
  const { y0, H, cx, cz } = metrics;
  const yStart = y0 + 0.12 * H, ySpan = Math.max(1e-6, 0.88 * H);
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i).applyMatrix4(mPrim);
    const t = Math.min(1, Math.max(0, (v.y - yStart) / ySpan));
    const f = widthScale * (1 - taper * t);
    v.x = cx + (v.x - cx) * f;
    v.z = cz + (v.z - cz) * f;
    v.applyMatrix4(mPrimInv);
    pos.setXYZ(i, v.x, v.y, v.z);
  }
  pos.needsUpdate = true;
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  taperGeoCache.set(key, geo);
  return geo;
}
function loadGLB(file) {
  if (!glbCache.has(file)) {
    glbCache.set(file, (async () => {
      if (!D.glbs[file]) throw new Error('missing embedded GLB: ' + file);
      const buf = await (await fetch('data:application/octet-stream;base64,' + D.glbs[file])).arrayBuffer();
      const s = (await loader.parseAsync(buf, '')).scene;
      s.updateMatrixWorld(true);
      return s;
    })());
  }
  return glbCache.get(file);
}
async function getTriCount(file) {
  if (!triCache.has(file)) {
    const s = await loadGLB(file);
    let tris = 0;
    s.traverse((o) => {
      if (!o.isMesh || !o.geometry) return;
      const g = o.geometry;
      tris += g.index ? g.index.count / 3 : (g.attributes.position ? g.attributes.position.count / 3 : 0);
    });
    triCache.set(file, Math.round(tris));
  }
  return triCache.get(file);
}
function loadCard(file) {
  if (!cardCache.has(file)) {
    cardCache.set(file, new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const tex = new THREE.Texture(img);
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.generateMipmaps = true;
        tex.minFilter = THREE.LinearMipmapLinearFilter;
        tex.magFilter = THREE.LinearFilter;
        tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
        tex.needsUpdate = true;
        resolve({ tex, aspect: img.naturalWidth / Math.max(1, img.naturalHeight) });
      };
      img.onerror = () => reject(new Error('card load failed: ' + file));
      img.src = 'data:image/png;base64,' + D.cards[file];
    }));
  }
  return cardCache.get(file);
}
function buildCardGeometry(aspect) {
  const hw = aspect * 0.5;
  const pos = [], nor = [], uv = [], idx = [];
  for (let k = 0; k < 3; k++) {
    const a = rad(k * 60), ca = Math.cos(a), sa = Math.sin(a);
    let nx = -sa * 0.35, ny = 1.0, nz = ca * 0.35;
    const nl = Math.hypot(nx, ny, nz);
    nx /= nl; ny /= nl; nz /= nl;
    const b = k * 4;
    pos.push(
      -hw * ca, 0, -hw * sa,
       hw * ca, 0,  hw * sa,
       hw * ca, 1,  hw * sa,
      -hw * ca, 1, -hw * sa
    );
    for (let i = 0; i < 4; i++) nor.push(nx, ny, nz);
    uv.push(0, 0, 1, 0, 1, 1, 0, 1);
    idx.push(b, b + 1, b + 2, b, b + 2, b + 3);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geo.setIndex(idx);
  return geo;
}
function cloneGLB(src, privateGeometry = false) {
  const c = src.clone(true);
  if (privateGeometry) {
    c.traverse((o) => {
      if (!o.isMesh) return;
      o.geometry = o.geometry.clone();
    });
  }
  return c;
}
function isAlphaMasked(mat) {
  return !!(mat && (mat.alphaTest > 0 || mat.transparent));
}
function applyFoliageColorMultiplier(mat, file, foliageRgb) {
  const mean = D.foliage_mean && D.foliage_mean[file];
  if (!foliageRgb || !mean) return false;
  const target = new THREE.Color(foliageRgb);
  const clamp = (v) => Math.min(6, Math.max(0.2, v));
  const mr = clamp(target.r / Math.max(1e-4, mean[0]));
  const mg = clamp(target.g / Math.max(1e-4, mean[1]));
  const mb = clamp(target.b / Math.max(1e-4, mean[2]));
  mat.color.setRGB(mat.color.r * mr, mat.color.g * mg, mat.color.b * mb);
  return true;
}
function styleSlabFoliageMaterial(mat) {
  mat.alphaTest = 0.4;
  mat.transparent = false;
  mat.side = THREE.DoubleSide;
  mat.metalness = 0;
  mat.roughness = 0.9;
  const fill = (0.35 * Math.max(0.25, Math.min(1.0, hemiIntensity))).toFixed(4);
  mat.customProgramCacheKey = () => 'slab-foliage-v1';
  mat.onBeforeCompile = (sh) => {
    sh.fragmentShader = sh.fragmentShader
      .replace(
        '#include <normal_fragment_begin>',
        '#include <normal_fragment_begin>\nnormal = normalize( vNormal );\nnonPerturbedNormal = normal;'
      )
      .replace(
        '#include <emissivemap_fragment>',
        `#include <emissivemap_fragment>\ntotalEmissiveRadiance += diffuseColor.rgb * ${fill};`
      );
  };
  mat.needsUpdate = true;
  return mat;
}
function makeAlphaDepthMaterial(mat) {
  return new THREE.MeshDepthMaterial({
    depthPacking: THREE.RGBADepthPacking,
    map: mat.map || null,
    alphaMap: mat.alphaMap || null,
    alphaTest: 0.4,
  });
}
function styleRock(mat) {
  mat.metalness = 0; mat.envMapIntensity = 0.5;
  if (L.rock_tint) mat.color.set(L.rock_tint);
  if (!HAS_SEA) { mat.roughness = Math.max(mat.roughness, 0.8); mat.needsUpdate = true; return; }
  const wetLo = (SEA_Y + 0.15).toFixed(3), wetHi = (SEA_Y + 0.9).toFixed(3);
  mat.onBeforeCompile = (sh) => {
    sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying float vWetY;')
      .replace('#include <project_vertex>', '#include <project_vertex>\nvWetY = (modelMatrix * vec4(transformed, 1.0)).y;');
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vWetY;')
      .replace('#include <color_fragment>', `#include <color_fragment>\nfloat wetK = 1.0 - smoothstep(${wetLo}, ${wetHi}, vWetY);\ndiffuseColor.rgb *= mix(1.0, 0.6, wetK);`)
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = mix(max(roughnessFactor, 0.8), 0.4, wetK);');
  };
  mat.needsUpdate = true;
}
function styleMaterialForKind(mat, kind) {
  if (mat.userData._styledKind === kind) return mat;
  if (mat.userData._styledKind && mat.userData._styledKind !== kind) mat = mat.clone();
  if (kind === 'rock') {
    styleRock(mat);
  } else if (kind === 'building') {
    mat.metalness = 0;
    mat.roughness = Math.max(mat.roughness ?? 0.6, 0.6);
    mat.needsUpdate = true;
  }
  mat.userData._styledKind = kind;
  return mat;
}
const rocks = [], pieces = {}, placedPieces = [], buildings = [];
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
function groundPiece(holder, depth) {
  const targetY = SEA_Y - depth;
  const bb = new THREE.Box3().setFromObject(holder), H = bb.max.y - bb.min.y, y0 = bb.min.y + 0.35 * H;
  if (bb.min.y <= targetY) return;
  const k = (y0 - targetY) / (y0 - bb.min.y);
  editWorld(holder, (v, n) => {
    if (v.y < y0) { v.y = y0 - (y0 - v.y) * k; if (n.y < -0.25) v.y = Math.min(v.y, targetY); }
  });
  holder.updateMatrixWorld(true);
}
const ray = new THREE.Raycaster(), DOWN = new THREE.Vector3(0, -1, 0);
function groundAt(x, z, objs = rocks) {
  if (ROOM) return floorY(x, z);
  if (objs.length) {
    const rayTop = Math.max(500, (sceneBox.isEmpty() ? 0 : sceneBox.max.y) + 500);
    ray.set(new THREE.Vector3(x, rayTop, z), DOWN);
    const h = ray.intersectObjects(objs, true);
    if (h.length) return h[0].point.y;
  }
  return T ? terrainY(x, z) : null;
}
function seatHost(host, obj, targetY, seatPiece = true) {
  if (!host) return;
  const lb = new THREE.Box3().setFromObject(obj), lc = lb.getCenter(new THREE.Vector3());
  const R = 0.5 * Math.max(lb.max.x - lb.min.x, lb.max.z - lb.min.z) + 2.5;
  if (seatPiece) {
    const pb = new THREE.Box3().setFromObject(host), pc = pb.getCenter(new THREE.Vector3()), ps = pb.getSize(new THREE.Vector3());
    const nx = Math.floor(0.7 * ps.x), nz = Math.floor(0.7 * ps.z), x0 = pc.x - nx / 2, z0 = pc.z - nz / 2, G = [];
    for (let i = 0; i <= nx; i++) { G.push([]); for (let j = 0; j <= nz; j++) G[i].push(groundAt(x0 + i, z0 + j, [host]) ?? -99); }
    const r = Math.ceil(R - 2.5); let best = -Infinity, bi = 0, bj = 0;
    for (let i = r; i <= nx - r; i++) for (let j = r; j <= nz - r; j++) {
      let mn = Infinity; for (let a = -r; a <= r; a++) for (let c = -r; c <= r; c++) mn = Math.min(mn, G[i + a][j + c]);
      const sc = mn - 0.15 * Math.hypot(x0 + i - lc.x, z0 + j - lc.z);
      if (sc > best) { best = sc; bi = i; bj = j; }
    }
    host.position.x += lc.x - (x0 + bi); host.position.z += lc.z - (z0 + bj); host.updateMatrixWorld(true);
  }
  const hs = [];
  for (let x = lc.x - R + 2.5; x <= lc.x + R - 2.5; x += 0.75) for (let z = lc.z - R + 2.5; z <= lc.z + R - 2.5; z += 0.75) {
    const y = groundAt(x, z, [host]); if (y !== null) hs.push(y);
  }
  if (hs.length) {
    hs.sort((a, b) => a - b);
    host.position.y += targetY - hs[Math.floor(hs.length * 0.8)]; host.updateMatrixWorld(true);
    if (HAS_SEA) groundPiece(host, 2.5);
    editWorld(host, (v, n) => {
      const d = Math.hypot(v.x - lc.x, v.z - lc.z); if (d > R || n.y < 0.2 || v.y > targetY) return;
      const w = 1 - Math.min(1, Math.max(0, (d - R + 3) / 3));
      v.y += Math.min(1.2, targetY + 0.1 - v.y) * w * w * (3 - 2 * w);
    });
    host.updateMatrixWorld(true);
  }
}
const LH = { base: new THREE.Vector3(0, 10, -100), h: 16 };
let refBuildingSet = false;
async function addPiece(p, fileToUse, privateGeo = false) {
  const kind = p.kind || 'rock';
  const usedFile = (fileToUse || p.file || '').toLowerCase();
  const isLodMesh = usedFile.endsWith('_near.glb') || usedFile.endsWith('_far.glb');
  const g = cloneGLB(await loadGLB(fileToUse || p.file), privateGeo);
  g.updateMatrixWorld(true);
  const bb = new THREE.Box3().setFromObject(g), c = bb.getCenter(new THREE.Vector3());
  const rawH = Math.max(1e-4, bb.max.y - bb.min.y);
  g.position.sub(new THREE.Vector3(c.x, bb.min.y, c.z));
  const holder = new THREE.Group(); holder.name = p.name; holder.add(g);
  if ((kind === 'building' || kind === 'person') && p.height_m != null) {
    holder.scale.setScalar(p.height_m / rawH);
  } else {
    const s = p.scale ?? 1;
    Array.isArray(s) ? holder.scale.fromArray(s) : holder.scale.setScalar(s);
  }
  holder.rotation.y = rad(p.yaw_deg || 0);
  const pos = p.pos || [0, 0, 0];
  if (ROOM) {
    const py = floorY(pos[0], pos[2]) + (p.y != null ? p.y : (pos[1] || 0));
    holder.position.set(pos[0], py, pos[2]);
  } else if (kind === 'person') {
    let px = pos[0], pz = pos[2];
    let hitB = null;
    for (const b of buildings) {
      if (px >= b.box.min.x - 0.6 && px <= b.box.max.x + 0.6 && pz >= b.box.min.z - 0.6 && pz <= b.box.max.z + 0.6) {
        hitB = b;
        break;
      }
    }
    let gy;
    if (hitB) {
      const cx = (hitB.box.min.x + hitB.box.max.x) * 0.5, cz = (hitB.box.min.z + hitB.box.max.z) * 0.5;
      let fx = L.camera.pos[0] - cx, fz = L.camera.pos[2] - cz;
      const fl = Math.hypot(fx, fz);
      if (fl > 1e-6) { fx /= fl; fz /= fl; } else { fx = 0; fz = 1; }
      const sx = -fz, sz = fx;
      const side = (px - cx) * sx + (pz - cz) * sz;
      const p0x = cx + side * sx, p0z = cz + side * sz;
      const minX = hitB.box.min.x - 0.8, maxX = hitB.box.max.x + 0.8;
      const minZ = hitB.box.min.z - 0.8, maxZ = hitB.box.max.z + 0.8;
      const tx = fx > 1e-6 ? (maxX - p0x) / fx : fx < -1e-6 ? (minX - p0x) / fx : Infinity;
      const tz = fz > 1e-6 ? (maxZ - p0z) / fz : fz < -1e-6 ? (minZ - p0z) / fz : Infinity;
      const tExit = Math.min(tx, tz);
      px = p0x + tExit * fx;
      pz = p0z + tExit * fz;
      gy = groundAt(px, pz) ?? 0;
      if (gy < hitB.baseY - 1.5) {
        let found = false;
        for (let step = 0.5; step <= 4.0 + 1e-6 && !found; step += 0.5) {
          for (const dir of [1, -1]) {
            const nx = px + sx * step * dir, nz = pz + sz * step * dir;
            const ny = groundAt(nx, nz);
            if (ny !== null && Math.abs(ny - hitB.baseY) <= 0.6) {
              px = nx; pz = nz; gy = ny; found = true; break;
            }
          }
        }
      }
    } else {
      gy = groundAt(px, pz) ?? 0;
    }
    holder.position.set(px, gy + (p.y != null ? p.y : 0), pz);
  } else {
    holder.position.set(pos[0], p.y != null ? p.y : pos[1], pos[2]);
  }
  holder.traverse((o) => {
    if (!o.isMesh) return;
    o.castShadow = o.receiveShadow = true;
    if (!o.geometry.attributes.normal) o.geometry.computeVertexNormals();
    const mats = Array.isArray(o.material) ? o.material : (o.material ? [o.material] : []);
    if (isLodMesh && mats.some(isAlphaMasked)) {
      const styled = mats.map((m) => (isAlphaMasked(m) ? styleSlabFoliageMaterial(m.clone()) : m));
      o.material = Array.isArray(o.material) ? styled : styled[0];
      const alphaMat = styled.find(isAlphaMasked);
      if (alphaMat) o.customDepthMaterial = makeAlphaDepthMaterial(alphaMat);
    } else if (kind === 'rock' || kind === 'building') {
      if (Array.isArray(o.material)) o.material = o.material.map((m) => styleMaterialForKind(m, kind));
      else if (o.material) o.material = styleMaterialForKind(o.material, kind);
      if (kind === 'rock') rocks.push(o);
    }
  });
  scene.add(holder); holder.updateMatrixWorld(true);
  if (!ROOM && privateGeo && kind === 'rock' && (p.to_sea === true || (p.to_sea !== false && HAS_SEA))) {
    groundPiece(holder, p.sea_depth ?? 2.5);
  }
  if (!ROOM && kind === 'building') {
    if (p.on_piece) seatHost(pieces[p.on_piece], holder, holder.position.y, p.seat_piece !== false);
    const bbb = new THREE.Box3().setFromObject(holder);
    buildings.push({ box: bbb, baseY: holder.position.y });
    if (!refBuildingSet) {
      LH.base.copy(holder.position);
      LH.h = bbb.max.y - bbb.min.y;
      refBuildingSet = true;
    }
  }
  pieces[p.name] = holder;
  placedPieces.push(holder);
  sceneBox.expandByObject(holder);
  piecesBox.expandByObject(holder);
}

// ---------- scatter (instanced trees: GLB meshes or PNG cards, plus regular "rows" layout) ----------
function makeRng(seed) {
  let a = (seed >>> 0) || 1;
  return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
async function addScatter(S) {
  const files = S.files || []; if (!files.length) return;
  const tint = new THREE.Color(S.tint || '#ffffff');
  const foliageRgb = S.foliage_rgb || null;
  const taper = Math.min(0.95, Math.max(0, Number(S.taper ?? 0) || 0));
  const widthScale = S.width_scale != null ? Number(S.width_scale) : 1;
  const mInst = new THREE.Matrix4(), mFull = new THREE.Matrix4(), qY = new THREE.Quaternion(), vP = new THREE.Vector3(), vS = new THREE.Vector3(), cTmp = new THREE.Color();
  const up = new THREE.Vector3(0, 1, 0);

  if (S.layout === 'rows') {
    const glbFile = files[0];
    const rows = S.rows || 1, perRow = S.per_row || 1;
    const rowGap = S.row_gap_m ?? 1.0, seatGap = S.seat_gap_m ?? 0.6;
    const origin = S.origin || [0, 0];
    const rowDir = rad(S.row_dir_deg || 0);
    const cosA = Math.cos(rowDir), sinA = Math.sin(rowDir);
    const faceYaw = rad(S.face_deg || 0);
    const aislesAfter = Array.isArray(S.aisles_after) ? S.aisles_after : [];
    const aisleM = S.aisle_m || 0;
    const curveM = S.curve_m || 0;
    const targetH = Array.isArray(S.height_m) ? S.height_m[0] : (S.height_m || 1);

    const seatX = [];
    for (let s = 0; s < perRow; s++) {
      let extra = 0;
      for (const a of aislesAfter) { if (s >= a) extra += aisleM; }
      seatX.push(s * seatGap + extra);
    }
    const minX = seatX[0], maxX = seatX[seatX.length - 1];
    const midX = (minX + maxX) * 0.5, halfW = (maxX - minX) * 0.5;
    const curveSign = rowGap >= 0 ? 1 : -1;

    const list = [];
    for (let r = 0; r < rows; r++) {
      for (let s = 0; s < perRow; s++) {
        const lx = seatX[s] - midX;
        const u = halfW > 1e-6 ? lx / halfW : 0;
        const lz = -r * rowGap - curveM * u * u * curveSign;
        const wx = origin[0] + lx * cosA + lz * sinA;
        const wz = origin[1] - lx * sinA + lz * cosA;
        const wy = ROOM ? floorY(wx, wz) : (T ? terrainY(wx, wz) : 0);
        list.push({ x: wx, y: wy, z: wz });
        scatterInstances.push({ x: wx, y: wy, z: wz, h: targetH });
        scatterBox.expandByPoint(vP.set(wx, wy, wz));
        scatterBox.expandByPoint(vP.set(wx, wy + targetH, wz));
      }
    }
    if (!list.length) return;

    const src = await loadGLB(glbFile);
    const bb = new THREE.Box3().setFromObject(src), c = bb.getCenter(new THREE.Vector3());
    const meshH = Math.max(0.01, bb.max.y - bb.min.y);
    const scale = targetH / meshH;
    const mCenter = new THREE.Matrix4().makeTranslation(-c.x, -bb.min.y, -c.z);
    const prims = [];
    src.traverse((o) => { if (o.isMesh) prims.push(o); });
    const metrics = (taper !== 0 || widthScale !== 1) ? getTreeMetrics(glbFile, prims, mCenter) : null;
    qY.setFromAxisAngle(up, faceYaw);
    vS.set(scale, scale, scale);
    for (let pi = 0; pi < prims.length; pi++) {
      const prim = prims[pi];
      const mPrim = mCenter.clone().multiply(prim.matrixWorld);
      const geo = getTaperedGeometry(glbFile, pi, prim.geometry, mPrim, metrics, taper, widthScale);
      const baseMat = (Array.isArray(prim.material) ? prim.material[0] : prim.material).clone();
      const alphaMasked = isAlphaMasked(baseMat);
      if (alphaMasked) {
        styleSlabFoliageMaterial(baseMat);
        if (!applyFoliageColorMultiplier(baseMat, glbFile, foliageRgb)) {
          baseMat.color.multiply(tint);
        }
      } else {
        baseMat.metalness = 0;
        baseMat.color.multiply(tint);
      }
      baseMat.needsUpdate = true;
      const im = new THREE.InstancedMesh(geo, baseMat, list.length);
      im.frustumCulled = false; im.castShadow = true; im.receiveShadow = true;
      if (alphaMasked) im.customDepthMaterial = makeAlphaDepthMaterial(baseMat);
      for (let i = 0; i < list.length; i++) {
        const it = list[i];
        vP.set(it.x, it.y, it.z);
        mInst.compose(vP, qY, vS);
        mFull.multiplyMatrices(mInst, mPrim);
        im.setMatrixAt(i, mFull);
      }
      im.instanceMatrix.needsUpdate = true;
      scene.add(im);
    }
    return;
  }

  const rng = makeRng(S.seed || 1);
  const weights = S.weights && S.weights.length === files.length ? S.weights : files.map(() => 1);
  const wSum = weights.reduce((a, b) => a + b, 0);
  const pickFile = () => { let r = rng() * wSum; for (let i = 0; i < files.length; i++) { r -= weights[i]; if (r <= 0) return i; } return files.length - 1; };

  const x0 = Math.min(S.x[0], S.x[1]), x1 = Math.max(S.x[0], S.x[1]);
  const z0 = Math.min(S.z[0], S.z[1]), z1 = Math.max(S.z[0], S.z[1]);
  const gap = Math.max(0.5, S.min_gap_m || 2), gap2 = gap * gap;
  const grid = new Map(), perFile = files.map(() => []);
  const hMin = S.height_m[0], hMax = S.height_m[1];
  const maxTries = (S.count || 0) * 30;
  let placed = 0;
  for (let t = 0; t < maxTries && placed < S.count; t++) {
    const x = x0 + rng() * (x1 - x0), z = z0 + rng() * (z1 - z0);
    const cx = Math.floor(x / gap), cz = Math.floor(z / gap);
    let ok = true;
    for (let dx = -1; dx <= 1 && ok; dx++) for (let dz = -1; dz <= 1 && ok; dz++) {
      const cell = grid.get((cx + dx) + ',' + (cz + dz));
      if (!cell) continue;
      for (const q of cell) { const ex = q[0] - x, ez = q[1] - z; if (ex * ex + ez * ez < gap2) { ok = false; break; } }
    }
    if (!ok) continue;
    const key = cx + ',' + cz;
    if (!grid.has(key)) grid.set(key, []);
    grid.get(key).push([x, z]);
    const h = hMin + rng() * (hMax - hMin);
    const iy = ROOM ? floorY(x, z) : (T ? terrainY(x, z) : 0);
    scatterInstances.push({ x, y: iy, z, h });
    const br = foliageRgb ? (0.92 + rng() * 0.16) : (0.8 + rng() * 0.3);
    perFile[pickFile()].push({ x, z, h, xz: 0.85 + rng() * 0.30, yaw: rng() * Math.PI * 2, br, hue: rng() * 2 - 1 });
    placed++;
  }

  const camPos = L.camera.pos || [0, 0, 0];
  const lodFarM = S.lod_far_m != null ? Number(S.lod_far_m) : null;

  async function addGLBInstances(glbFile, list) {
    if (!list.length) return;
    const src = await loadGLB(glbFile);
    const bb = new THREE.Box3().setFromObject(src), c = bb.getCenter(new THREE.Vector3());
    const meshH = Math.max(0.01, bb.max.y - bb.min.y);
    const mCenter = new THREE.Matrix4().makeTranslation(-c.x, -bb.min.y, -c.z);
    const prims = [];
    src.traverse((o) => { if (o.isMesh) prims.push(o); });
    const metrics = (taper !== 0 || widthScale !== 1) ? getTreeMetrics(glbFile, prims, mCenter) : null;
    for (let pi = 0; pi < prims.length; pi++) {
      const prim = prims[pi];
      const mPrim = mCenter.clone().multiply(prim.matrixWorld);
      const geo = getTaperedGeometry(glbFile, pi, prim.geometry, mPrim, metrics, taper, widthScale);
      const baseMat = (Array.isArray(prim.material) ? prim.material[0] : prim.material).clone();
      const alphaMasked = isAlphaMasked(baseMat);
      if (alphaMasked) {
        styleSlabFoliageMaterial(baseMat);
        if (!applyFoliageColorMultiplier(baseMat, glbFile, foliageRgb)) {
          baseMat.color.multiply(tint);
        }
      } else {
        baseMat.metalness = 0; baseMat.roughness = 0.9; baseMat.side = THREE.DoubleSide;
        baseMat.color.multiply(tint);
      }
      baseMat.needsUpdate = true;
      const im = new THREE.InstancedMesh(geo, baseMat, list.length);
      im.frustumCulled = false; im.castShadow = true; im.receiveShadow = true;
      if (alphaMasked) im.customDepthMaterial = makeAlphaDepthMaterial(baseMat);
      for (let i = 0; i < list.length; i++) {
        const it = list[i], sy = it.h / meshH, sxz = sy * it.xz;
        const iy = ROOM ? floorY(it.x, it.z) : ((T ? terrainY(it.x, it.z) : 0) - 0.3);
        scatterBox.expandByPoint(vP.set(it.x, iy, it.z));
        scatterBox.expandByPoint(vP.set(it.x, iy + it.h, it.z));
        vP.set(it.x, iy, it.z);
        qY.setFromAxisAngle(up, it.yaw); vS.set(sxz, sy, sxz);
        mInst.compose(vP, qY, vS);
        mFull.multiplyMatrices(mInst, mPrim);
        im.setMatrixAt(i, mFull);
        im.setColorAt(i, cTmp.setScalar(it.br));
      }
      im.instanceMatrix.needsUpdate = true;
      if (im.instanceColor) im.instanceColor.needsUpdate = true;
      scene.add(im);
    }
  }

  await Promise.all(files.map(async (file, fi) => {
    const list = perFile[fi]; if (!list.length) return;
    if (file.toLowerCase().endsWith('.png')) {
      const { tex, aspect } = await loadCard(file);
      const geo = buildCardGeometry(aspect);
      const mat = new THREE.MeshStandardMaterial({
        map: tex,
        alphaTest: 0.5,
        alphaToCoverage: true,
        side: THREE.DoubleSide,
        roughness: 1,
        metalness: 0,
        color: '#ffffff',
        fog: true,
      });
      if (!applyFoliageColorMultiplier(mat, file, foliageRgb)) {
        mat.color.copy(tint);
      }
      mat.onBeforeCompile = (sh) => {
        sh.fragmentShader = sh.fragmentShader.replace(
          '#include <map_fragment>',
          `#include <map_fragment>
          #ifdef USE_MAP
            vec2 cardTexSize = vec2(textureSize(map, 0));
            vec2 cardDx = dFdx(vMapUv * cardTexSize);
            vec2 cardDy = dFdy(vMapUv * cardTexSize);
            float cardMip = max(0.0, 0.5 * log2(max(max(dot(cardDx, cardDx), dot(cardDy, cardDy)), 1e-6)));
            diffuseColor.a *= 1.0 + 0.6 * cardMip;
            float vGrad = mix(0.75, 1.0, clamp(vMapUv.y, 0.0, 1.0));
            float trunkShade = mix(0.86, 1.0, smoothstep(0.0, 0.55, abs(vMapUv.x - 0.5) * 2.0));
            diffuseColor.rgb *= vGrad * trunkShade;
          #endif`
        );
      };
      const im = new THREE.InstancedMesh(geo, mat, list.length);
      im.frustumCulled = false;
      im.castShadow = true;
      im.receiveShadow = false;
      im.customDepthMaterial = new THREE.MeshDepthMaterial({
        depthPacking: THREE.RGBADepthPacking,
        map: tex,
        alphaTest: 0.5,
      });
      for (let i = 0; i < list.length; i++) {
        const it = list[i], sy = it.h, sxz = it.h * it.xz;
        const iy = ROOM ? floorY(it.x, it.z) : ((T ? terrainY(it.x, it.z) : 0) - 0.2);
        scatterBox.expandByPoint(vP.set(it.x, iy, it.z));
        scatterBox.expandByPoint(vP.set(it.x, iy + it.h, it.z));
        vP.set(it.x, iy, it.z);
        qY.setFromAxisAngle(up, it.yaw);
        vS.set(sxz, sy, sxz);
        mInst.compose(vP, qY, vS);
        im.setMatrixAt(i, mInst);
        const r = Math.max(0.8, it.br * (1.0 + 0.06 * it.hue));
        const g = Math.max(0.8, it.br * (1.0 + 0.02 * it.hue));
        const b = Math.max(0.8, it.br * (1.0 - 0.07 * it.hue));
        im.setColorAt(i, cTmp.setRGB(r, g, b));
      }
      im.instanceMatrix.needsUpdate = true;
      if (im.instanceColor) im.instanceColor.needsUpdate = true;
      scene.add(im);
      return;
    }

    const farFile = (lodFarM != null && D.lod_far && D.lod_far[file]) ? D.lod_far[file] : null;
    if (farFile) {
      const nearList = [], farList = [];
      for (const it of list) {
        const iy = ROOM ? floorY(it.x, it.z) : (T ? terrainY(it.x, it.z) : 0);
        const dist = Math.hypot(it.x - camPos[0], iy - camPos[1], it.z - camPos[2]);
        if (dist > lodFarM) farList.push(it); else nearList.push(it);
      }
      await Promise.all([addGLBInstances(file, nearList), addGLBInstances(farFile, farList)]);
    } else {
      await addGLBInstances(file, list);
    }
  }));
}

// ---------- assets ----------
function byName(root, name) {
  let hit = null;
  root.traverse((o) => { if (!hit && o.name && o.name.toLowerCase().startsWith(name)) hit = o; });
  return hit;
}
async function addAssets(A) {
  const g = cloneGLB(await loadGLB(A.file), false); scene.add(g); g.updateMatrixWorld(true);
  g.traverse((o) => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; } });
  const lh = byName(g, 'lighthouse') || g;
  const bb = new THREE.Box3().setFromObject(lh), c = bb.getCenter(new THREE.Vector3());
  const base = new THREE.Vector3(c.x, bb.min.y, c.z);
  let target = A.lighthouse_pos ? new THREE.Vector3().fromArray(A.lighthouse_pos) : null;
  if (!target) {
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
  const host = pieces[A.on_piece];
  if (!ROOM) seatHost(host, lh, target.y, A.seat_piece !== false);
  for (const n of ['person', 'handrail']) {
    const o = byName(g, n); if (!o) continue;
    const ob = new THREE.Box3().setFromObject(o), oc = ob.getCenter(new THREE.Vector3());
    const y = groundAt(oc.x, oc.z, host ? [host] : rocks);
    if (y === null) { o.visible = false; continue; }
    const wp = o.getWorldPosition(new THREE.Vector3()); wp.y += y - ob.min.y;
    o.position.copy(o.parent.worldToLocal(wp)); o.updateMatrixWorld(true);
  }
  placedPieces.push(g);
  sceneBox.expandByObject(g);
  piecesBox.expandByObject(g);
}

// ---------- views ----------
function findClearSpot(fx, fz, minDist = 2.5) {
  const minD2 = minDist * minDist;
  const isClear = (x, z) => {
    for (let i = 0; i < scatterInstances.length; i++) {
      const dx = scatterInstances[i].x - x, dz = scatterInstances[i].z - z;
      if (dx * dx + dz * dz < minD2) return false;
    }
    return true;
  };
  if (isClear(fx, fz)) return [fx, fz];
  for (let r = 0.5; r <= 30.0; r += 0.5) {
    const steps = Math.max(8, Math.ceil((2 * Math.PI * r) / 0.5));
    for (let k = 0; k < steps; k++) {
      const a = (k / steps) * Math.PI * 2;
      const wx = fx + Math.cos(a) * r, wz = fz + Math.sin(a) * r;
      if (isClear(wx, wz)) return [wx, wz];
    }
  }
  return [fx, fz];
}

const views = ROOM ? ['Photo', 'Orbit', 'Drone', 'Walk', 'Top'] : ['Photo', 'Orbit', 'Back', 'Drone', 'Walk', 'Top'];
function setView(name) {
  const P = new THREE.Vector3().fromArray(L.camera.pos), p = rad(L.camera.pitch_up_deg || 0);
  let pos, tgt, fov = 40;
  if (ROOM && name !== 'Photo') {
    const b = roomBounds;
    const midY = floorY(b.cx, b.cz) + 1.5;
    tgt = new THREE.Vector3(b.cx, midY, b.cz);
    if (name === 'Orbit') {
      pos = new THREE.Vector3(
        b.cx + b.w * 0.35,
        Math.min(b.h - 0.6, midY + b.h * 0.35),
        b.cz + b.d * 0.35
      );
      fov = 50;
    } else if (name === 'Drone') {
      pos = new THREE.Vector3(b.cx, b.h - 0.4, b.cz + b.d * 0.32);
      tgt = new THREE.Vector3(b.cx, floorY(b.cx, b.cz - b.d * 0.15) + 1.0, b.cz - b.d * 0.15);
      fov = 55;
    } else if (name === 'Walk') {
      const wx = b.cx, wz = b.cz + b.d * 0.25, wy = floorY(wx, wz) + 1.6;
      pos = new THREE.Vector3(wx, wy, wz);
      tgt = new THREE.Vector3(b.cx, floorY(b.cx, b.cz - b.d * 0.25) + 1.6, b.cz - b.d * 0.25);
      fov = 50;
    } else if (name === 'Top') {
      pos = new THREE.Vector3(b.cx, b.h - 0.35, b.cz + 0.1);
      tgt = new THREE.Vector3(b.cx, floorY(b.cx, b.cz), b.cz);
      fov = 65;
    } else {
      name = 'Photo'; pos = P; fov = L.camera.vfov_deg;
      tgt = P.clone().add(new THREE.Vector3(0, Math.sin(p), -Math.cos(p)).multiplyScalar(10));
    }
  } else if (!ROOM && name !== 'Photo' && forestView) {
    const { F, H, viewDist, baseAng, walkPos } = forestView;
    const rotXZ = (deg) => {
      const a = baseAng + rad(deg);
      return [Math.sin(a), Math.cos(a)];
    };
    if (name === 'Orbit') {
      const [rx, rz] = rotXZ(40);
      const cx = F.x + rx * viewDist, cz = F.z + rz * viewDist;
      const cy = (T ? terrainY(cx, cz) : F.y) + H + 12;
      pos = new THREE.Vector3(cx, cy, cz);
      tgt = new THREE.Vector3(F.x, F.y + 0.5 * H, F.z);
    } else if (name === 'Back') {
      const [rx, rz] = rotXZ(180);
      const cx = F.x + rx * viewDist, cz = F.z + rz * viewDist;
      const cy = (T ? terrainY(cx, cz) : F.y) + H + 12;
      pos = new THREE.Vector3(cx, cy, cz);
      tgt = new THREE.Vector3(F.x, F.y + 0.5 * H, F.z);
    } else if (name === 'Drone') {
      const [rx, rz] = rotXZ(0);
      const cx = F.x + rx * 0.5 * viewDist, cz = F.z + rz * 0.5 * viewDist;
      const cy = Math.max(F.y, T ? terrainY(cx, cz) : F.y) + H + 0.6 * viewDist;
      pos = new THREE.Vector3(cx, cy, cz);
      tgt = F.clone();
    } else if (name === 'Walk') {
      const wy = (T ? terrainY(walkPos[0], walkPos[1]) : 0) + 1.7;
      pos = new THREE.Vector3(walkPos[0], wy, walkPos[1]);
      const pitch = rad(8);
      tgt = pos.clone().add(new THREE.Vector3(0, Math.sin(pitch), -Math.cos(pitch)).multiplyScalar(20));
      fov = 45;
    } else {
      tgt = F.clone();
      pos = new THREE.Vector3(F.x, F.y + H + 0.8 * viewDist, F.z + 0.5);
    }
  } else if (!ROOM && name !== 'Photo' && outdoorBounds) {
    const { box: B, C, R } = outdoorBounds;
    const bh = B.max.y - B.min.y;
    let dx = P.x - C.x, dz = P.z - C.z;
    if (Math.hypot(dx, dz) < 1e-4) { dx = 0; dz = 1; }
    const baseAng = Math.atan2(dx, dz);
    const rotXZ = (deg) => {
      const a = baseAng + rad(deg);
      return [Math.sin(a), Math.cos(a)];
    };
    if (name === 'Orbit') {
      const [rx, rz] = rotXZ(35);
      tgt = new THREE.Vector3(C.x, B.min.y + 0.4 * bh, C.z);
      pos = new THREE.Vector3(C.x + rx * 1.9 * R, C.y + 0.45 * R, C.z + rz * 1.9 * R);
    } else if (name === 'Back') {
      const [rx, rz] = rotXZ(215);
      tgt = new THREE.Vector3(C.x, B.min.y + 0.4 * bh, C.z);
      pos = new THREE.Vector3(C.x + rx * 1.9 * R, C.y + 0.45 * R, C.z + rz * 1.9 * R);
    } else if (name === 'Drone') {
      const [rx, rz] = rotXZ(-50);
      tgt = C.clone();
      pos = new THREE.Vector3(C.x + rx * 1.5 * R, B.max.y + 0.5 * R, C.z + rz * 1.5 * R);
    } else if (name === 'Walk') {
      const wx = P.x + 0.35 * (C.x - P.x), wz = P.z + 0.35 * (C.z - P.z);
      const gy = groundAt(wx, wz) ?? (HAS_SEA ? SEA_Y : 0);
      pos = new THREE.Vector3(wx, gy + 1.7, wz);
      tgt = new THREE.Vector3(C.x, B.min.y + 0.5 * bh, C.z);
      fov = 45;
    } else if (name === 'Standing') {
      const [rx, rz] = rotXZ(0);
      const sx = C.x + rx * 1.15 * R, sz = C.z + rz * 1.15 * R;
      const gy = groundAt(sx, sz) ?? (HAS_SEA ? SEA_Y : B.min.y);
      pos = new THREE.Vector3(sx, gy + 1.7, sz);
      tgt = new THREE.Vector3(C.x, B.min.y + 0.4 * bh, C.z);
      fov = 45;
    } else {
      tgt = C.clone();
      pos = new THREE.Vector3(C.x, B.max.y + 2.2 * R, C.z + Math.max(0.5, 0.001 * R));
    }
  } else {
    name = 'Photo'; pos = P; fov = L.camera.vfov_deg;
    tgt = P.clone().add(new THREE.Vector3(0, Math.sin(p), -Math.cos(p)).multiplyScalar(ROOM ? 10 : 60));
  }
  camera.fov = fov; camera.updateProjectionMatrix();
  camera.position.copy(pos); controls.target.copy(tgt); controls.update();
  document.querySelectorAll('#btns button').forEach((b) => b.classList.toggle('on', b.textContent === name));
}
for (const v of views) {
  const b = document.createElement('button'); b.textContent = v; b.onclick = () => setView(v);
  document.getElementById('btns').appendChild(b);
}
const panel = document.getElementById('panel');
if (new URLSearchParams(location.search).get('ui') === '1') panel.style.display = 'block';
addEventListener('keydown', (e) => {
  if (e.key === 'h' || e.key === 'H') panel.style.display = panel.style.display === 'block' ? 'none' : 'block';
});
const cmp = document.getElementById('cmp'), cmpBox = document.getElementById('cmpBox');
if (D.photo.data) cmp.src = 'data:image/jpeg;base64,' + D.photo.data;
function setCompare(on) {
  const show = !!on;
  cmp.style.display = show ? 'block' : 'none';
  cmpBox.checked = show;
}
cmpBox.onchange = (e) => setCompare(e.target.checked);
addEventListener('resize', () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });

const V = window.__viewer = { scene, camera, renderer, controls, ready: false, error: null, setView, views, setCompare };
let loaded = false, frames = 0, t0 = performance.now(), fps = 0;
const clock = new THREE.Clock(), stat = document.getElementById('stat');
const showStat = () => { stat.textContent = renderer.info.render.triangles.toLocaleString() + ' triangles · ' + fps.toFixed(0) + ' fps'; };
function renderFrame() {
  U.uTime.value = clock.getElapsedTime();
  controls.update();
  if (ROOM) {
    const b = roomBounds;
    camera.position.x = Math.min(b.x1 - 0.2, Math.max(b.x0 + 0.2, camera.position.x));
    camera.position.z = Math.min(b.z1 - 0.2, Math.max(b.z0 + 0.2, camera.position.z));
    const minY = floorY(camera.position.x, camera.position.z) + 0.3;
    const maxY = b.h - 0.2;
    camera.position.y = Math.min(maxY, Math.max(minY, camera.position.y));
  } else {
    let minY = HAS_SEA ? SEA_Y + 0.5 : -Infinity;
    if (T) minY = Math.max(minY, terrainY(camera.position.x, camera.position.z) + 0.8);
    if (camera.position.y < minY) camera.position.y = minY;
    if (dome) dome.position.copy(camera.position);
    if (seaMesh) seaMesh.position.set(camera.position.x, SEA_Y, camera.position.z);
  }
  renderer.render(scene, camera);
}
function tick() {
  requestAnimationFrame(tick);
  renderFrame();
  if (loaded && !V.ready) { V.ready = true; document.getElementById('load').style.display = 'none'; showStat(); }
  if (++frames >= 20) {
    const t = performance.now(); fps = frames * 1000 / (t - t0); frames = 0; t0 = t;
    if (loaded) showStat();
  }
}
(async () => {
  setView('Photo'); tick();
  if (HDRI_MODE) {
    const tex = await new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const t = new THREE.Texture(img);
        t.colorSpace = THREE.SRGBColorSpace;
        t.mapping = THREE.EquirectangularReflectionMapping;
        t.needsUpdate = true;
        resolve(t);
      };
      img.onerror = () => reject(new Error('sky texture load failed'));
      img.src = 'data:image/jpeg;base64,' + D.sky_jpg;
    });
    const skyIntensity = SKY.intensity ?? 1.0;
    const rotY = rad((SKY.rotation_deg || 0) - 90);
    scene.background = tex;
    scene.backgroundIntensity = skyIntensity;
    if (scene.backgroundRotation) scene.backgroundRotation.y = rotY;
    const pm = new THREE.PMREMGenerator(renderer);
    scene.environment = pm.fromEquirectangular(tex).texture;
    pm.dispose();
    scene.environmentIntensity = 0.7 * skyIntensity;
    if (scene.environmentRotation) scene.environmentRotation.y = rotY;
  }

  const allPieces = L.pieces || [];
  const TRI_BUDGET = 2500000;
  const camPos = L.camera.pos || [0, 0, 0];
  const pieceFile = new Map();
  for (const p of allPieces) {
    const farF = D.lod_far && D.lod_far[p.file];
    pieceFile.set(p, (p.lod === 'far' && farF) ? farF : p.file);
  }
  const initFiles = [...new Set(pieceFile.values())];
  await Promise.all(initFiles.map(getTriCount));
  let totalPieceTris = 0;
  for (const p of allPieces) totalPieceTris += triCache.get(pieceFile.get(p)) || 0;
  if (totalPieceTris > TRI_BUDGET) {
    const candidates = allPieces
      .filter((p) => p.lod !== 'near' && p.lod !== 'far' && D.lod_far && D.lod_far[p.file])
      .map((p) => {
        const pos = p.pos || [0, 0, 0];
        const py = p.y != null ? p.y : (pos[1] || 0);
        return { p, d: Math.hypot(pos[0] - camPos[0], py - camPos[1], pos[2] - camPos[2]) };
      })
      .sort((a, b) => b.d - a.d);
    for (const { p } of candidates) {
      if (totalPieceTris <= TRI_BUDGET) break;
      const curF = pieceFile.get(p);
      const farF = D.lod_far[p.file];
      if (!farF || curF === farF) continue;
      const nearT = await getTriCount(curF);
      const farT = await getTriCount(farF);
      pieceFile.set(p, farF);
      totalPieceTris = totalPieceTris - nearT + farT;
    }
  }

  const hostNames = new Set();
  if (!ROOM) {
    for (const bp of allPieces) {
      if (bp.kind === 'building' && bp.on_piece) hostNames.add(bp.on_piece);
    }
    if (L.assets && L.assets.on_piece) hostNames.add(L.assets.on_piece);
  }
  const needsPrivateGeo = (p) => {
    if (ROOM) return false;
    const kind = p.kind || 'rock';
    const isToSea = kind === 'rock' && (p.to_sea === true || (p.to_sea !== false && HAS_SEA));
    return isToSea || hostNames.has(p.name);
  };

  const rockPieces = allPieces.filter((p) => (p.kind || 'rock') !== 'building' && p.kind !== 'person');
  const buildingPieces = allPieces.filter((p) => p.kind === 'building');
  const personPieces = allPieces.filter((p) => p.kind === 'person');
  await Promise.all(rockPieces.map((p) => addPiece(p, pieceFile.get(p), needsPrivateGeo(p))));
  for (const p of buildingPieces) await addPiece(p, pieceFile.get(p), needsPrivateGeo(p));
  for (const p of personPieces) await addPiece(p, pieceFile.get(p), needsPrivateGeo(p));
  if (L.assets) await addAssets(L.assets);
  for (const s of L.scatter || []) await addScatter(s);
  if (sceneBox.isEmpty()) sceneBox.set(new THREE.Vector3(-50, 0, -150), new THREE.Vector3(50, 30, 0));
  if (!ROOM) {
    const pieceBoxes = [];
    for (const holder of placedPieces) {
      const b = new THREE.Box3().setFromObject(holder);
      if (!b.isEmpty()) pieceBoxes.push({ box: b, center: b.getCenter(new THREE.Vector3()) });
    }
    let B;
    if (pieceBoxes.length) {
      const centroid = new THREE.Vector3();
      for (const pb of pieceBoxes) centroid.add(pb.center);
      centroid.divideScalar(pieceBoxes.length);
      pieceBoxes.sort((a, b) => a.center.distanceToSquared(centroid) - b.center.distanceToSquared(centroid));
      const keep = Math.max(1, Math.ceil(pieceBoxes.length * 0.6));
      B = new THREE.Box3();
      for (let i = 0; i < keep; i++) B.union(pieceBoxes[i].box);
    } else {
      B = (!scatterBox.isEmpty() ? scatterBox : (!terrainBox.isEmpty() ? terrainBox : sceneBox)).clone();
    }
    const C = B.getCenter(new THREE.Vector3());
    const R = Math.max(1, 0.5 * B.getSize(new THREE.Vector3()).length());
    outdoorBounds = { box: B, C, R };
    const fullR = Math.max(R, 0.5 * sceneBox.getSize(new THREE.Vector3()).length());
    const P = new THREE.Vector3().fromArray(L.camera.pos);
    const far = Math.max(20000, 12 * fullR + P.distanceTo(C));
    camera.far = far;
    camera.near = Math.max(0.1, far / 50000);
    camera.updateProjectionMatrix();
    if (!pieceBoxes.length) {
      let fx = P.x, fz = P.z - 70;
      let sx = 0, sz = 0, nearCount = 0;
      for (let i = 0; i < scatterInstances.length; i++) {
        const it = scatterInstances[i];
        if (Math.hypot(it.x - P.x, it.z - P.z) <= 120) {
          sx += it.x; sz += it.z; nearCount++;
        }
      }
      if (nearCount > 0) {
        const cx = sx / nearCount, cz = sz / nearCount;
        if (Math.hypot(cx - P.x, cz - P.z) < 70) { fx = cx; fz = cz; }
      }
      const fy = T ? terrainY(fx, fz) : 0;
      const F = new THREE.Vector3(fx, fy, fz);
      const heights = [];
      for (let i = 0; i < scatterInstances.length; i++) {
        const it = scatterInstances[i];
        if (Math.hypot(it.x - fx, it.z - fz) <= 80) heights.push(it.h);
      }
      if (!heights.length) {
        for (let i = 0; i < scatterInstances.length; i++) heights.push(scatterInstances[i].h);
      }
      heights.sort((a, b) => a - b);
      const H = heights.length ? heights[Math.min(heights.length - 1, Math.floor(heights.length * 0.8))] : 15;
      const fogDensity = scene.fog ? scene.fog.density : 0;
      const viewDist = fogDensity > 0 ? Math.min(90, 0.9 / fogDensity) : 90;
      let dx = P.x - F.x, dz = P.z - F.z;
      if (Math.hypot(dx, dz) < 1e-4) { dx = 0; dz = 1; }
      const baseAng = Math.atan2(dx, dz);
      const walkPos = findClearSpot(F.x, F.z, 2.5);
      forestView = { F, H, viewDist, baseAng, walkPos };
      controls.target.set(F.x, F.y + 0.5 * H, F.z);
    } else {
      controls.target.copy(C);
    }
    controls.maxDistance = 8 * fullR;
    controls.update();
  }
  if (sunLight) {
    const sc = sunLight.shadow.camera;
    if (T) {
      const P = new THREE.Vector3().fromArray(L.camera.pos);
      const ctr = new THREE.Vector3(P.x, terrainY(P.x, P.z - 150) + 15, P.z - 150), R = 160;
      sunLight.target.position.copy(ctr);
      sunLight.position.copy(ctr).addScaledVector(SUN, R * 2.5);
      sc.left = -R; sc.right = R; sc.top = R; sc.bottom = -R; sc.near = 0.5; sc.far = R * 5; sc.updateProjectionMatrix();
    } else {
      const sph = sceneBox.getBoundingSphere(new THREE.Sphere()), R = sph.radius * 1.05;
      sunLight.target.position.copy(sph.center);
      sunLight.position.copy(sph.center).addScaledVector(SUN, R * 2);
      sc.left = -R; sc.right = R; sc.top = R; sc.bottom = -R; sc.near = 0.5; sc.far = R * 4; sc.updateProjectionMatrix();
    }
  }
  const want = new URLSearchParams(location.search).get('view');
  setView(views.find((v) => v.toLowerCase() === (want || '').toLowerCase()) || 'Photo');
  loaded = true;
  renderFrame();
  if (!V.ready) { V.ready = true; document.getElementById('load').style.display = 'none'; showStat(); }
})().catch((e) => {
  console.error(e);
  V.error = e && e.message ? e.message : String(e);
  stat.textContent = 'load error: ' + V.error;
  document.getElementById('load').style.display = 'none';
  V.ready = true;
});
</script></body></html>
"""

if __name__ == "__main__":
    main()
