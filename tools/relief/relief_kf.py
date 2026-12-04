import numpy as np, json, struct, sys, os
from PIL import Image
from scipy.ndimage import median_filter, minimum_filter
zdir, imgdir, out, every = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]); GW = int(sys.argv[5]) if len(sys.argv) > 5 else 240
os.makedirs(out, exist_ok=True); m = json.load(open(zdir + '/meta.json')); W, H, f, cx, cy = m['w'], m['h'], m['f'], m['cx'], m['cy']; GH = round(GW * H / W)
S = np.diag([1., -1., -1.]); FAR = 400.0; DROP = float(os.environ.get('DROP', '1e9'))
us = np.linspace(0, W, GW + 1); vs = np.linspace(0, H, GH + 1); uu, vv = np.meshgrid(us, vs)
ui = np.clip(uu.astype(int), 0, W - 1); vi = np.clip(vv.astype(int), 0, H - 1)
uv = np.stack([uu / W, vv / H], -1).reshape(-1, 2).astype(np.float32)   # glTF uv origin is top-left
idx = np.arange((GW + 1) * (GH + 1)).reshape(GH + 1, GW + 1); A, B, C, D = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
rows = []
for r_ in range(GH):
    st = np.stack([idx[r_], idx[r_ + 1]], 1).reshape(-1); rows.append(np.concatenate([[st[0]], st, [st[-1]]]))
STRIP = np.concatenate(rows)[1:-1].astype(np.uint16)   # drop the first and last duplicate so the winding stays front-facing
cams = {'fov': float(np.degrees(2 * np.arctan(H / 2 / f))), 'aspect': W / H, 'frames': [], 'keyframes': []}
for fr in m['frames']:
    R = np.array(fr['R']); Cc = np.array(fr['C']); fwd = S @ R.T @ [0, 0, 1]; up = S @ R.T @ [0, -1, 0]; P = S @ Cc
    cams['frames'].append({'t': fr['t'], 'position': P.round(4).tolist(), 'forward': fwd.round(5).tolist(), 'up': up.round(5).tolist()})
    if abs(fr['t'] / every - round(fr['t'] / every)) > 1e-6 and fr is not m['frames'][-1]: continue
    zfull = np.minimum(median_filter(np.load(f"{zdir}/{fr['name'][:-4]}.npy"), 3), FAR)
    # nearest surface within each grid cell wins, so thin foreground trunks keep their own depth
    z = minimum_filter(zfull, size=(int(np.ceil(H / GH)) | 1, int(np.ceil(W / GW)) | 1))[vi, ui].astype(np.float64)
    cam = np.stack([(uu - cx) / f * z, (vv - cy) / f * z, z], -1); Xw = (cam - np.array(fr['tr'])) @ R      # R^T (x - t)
    pos = (Xw @ S).reshape(-1, 3)
    # compact file: positions and UVs as normalised 16-bit integers (KHR_mesh_quantization), triangles as one strip
    lo, hi = pos.min(0), pos.max(0); cen = (lo + hi) / 2; half = np.maximum((hi - lo) / 2, 1e-6)
    q = np.zeros((len(pos), 4), np.int16); q[:, :3] = np.round((pos - cen) / half * 32767).astype(np.int16)
    quv = np.round(uv * 65535).astype(np.uint16)
    name = f"kf_{fr['t']:05.1f}".replace('.', '_'); bufs = [q.tobytes(), quv.tobytes(), STRIP.tobytes()]; off = np.cumsum([0] + [len(b_) + (-len(b_) % 4) for b_ in bufs]); bufs = [b_ + b'\0' * (-len(b_) % 4) for b_ in bufs]
    g = {"asset": {"version": "2.0"}, "extensionsUsed": ["KHR_mesh_quantization"], "extensionsRequired": ["KHR_mesh_quantization"], "scene": 0, "scenes": [{"nodes": [0]}],
         "nodes": [{"mesh": 0, "name": name, "translation": cen.tolist(), "scale": half.tolist()}], "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "mode": 5}]}],
         "buffers": [{"byteLength": int(off[-1])}],
         "bufferViews": [{"buffer": 0, "byteOffset": int(off[0]), "byteLength": len(bufs[0]), "byteStride": 8, "target": 34962}, {"buffer": 0, "byteOffset": int(off[1]), "byteLength": len(bufs[1]), "byteStride": 4, "target": 34962}, {"buffer": 0, "byteOffset": int(off[2]), "byteLength": len(bufs[2]), "target": 34963}],
         "accessors": [{"bufferView": 0, "componentType": 5122, "normalized": True, "count": len(pos), "type": "VEC3", "min": [-1, -1, -1], "max": [1, 1, 1]}, {"bufferView": 1, "componentType": 5123, "normalized": True, "count": len(pos), "type": "VEC2"}, {"bufferView": 2, "componentType": 5123, "count": int(STRIP.size), "type": "SCALAR"}]}
    j = json.dumps(g).encode(); j += b' ' * (-len(j) % 4); bb = b''.join(bufs)
    open(f"{out}/{name}.glb", 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(j) + len(bb)) + struct.pack('<I4s', len(j), b'JSON') + j + struct.pack('<I4s', len(bb), b'BIN\0') + bb)
    Image.open(f"{imgdir}/{fr['name']}").convert('RGB').save(f"{out}/{name}.jpg", quality=int(os.environ.get('JPGQ', '88')))
    cams['keyframes'].append({'t': fr['t'], 'mesh': name + '.glb', 'image': name + '.jpg'}); print(name, os.path.getsize(f"{out}/{name}.glb") // 1024, 'KB')
json.dump(cams, open(out + '/cameras.json', 'w')); print(cams['fov'], len(cams['frames']), len(cams['keyframes']))
