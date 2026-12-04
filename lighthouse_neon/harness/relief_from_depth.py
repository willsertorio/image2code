import numpy as np, json, struct, sys
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter, binary_erosion
d = np.load('v1l.npy').astype(np.float64); H, W = d.shape
CAM = np.array([-14., 4., 106.]); TGT = np.array([-14., 12., 0.]); T = np.tan(np.radians(11))
f = TGT - CAM; f /= np.linalg.norm(f); r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r); up = np.cross(r, f)
uu, vv = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
ny = 1 - 2 * vv / H; nx = ((uu * 720 / H + (1280 - W * 720 / H) / 2) / 1280) * 2 - 1
dirs = f[None, None] + (nx * T * 1280 / 720)[..., None] * r + (ny * T)[..., None] * up   # z-depth 1 along f
def world(a, b): z = 1 / np.maximum(a * d + b, 1e-4); return CAM + dirs * z[..., None], z
wm = np.zeros((H, W), bool); wm[590:632, 800:955] = True; wm[575:590, 880:955] = True   # open water, bottom right
lh = (slice(322, 330), slice(640, 740))                                                 # rock just under the tower
def res(p):
    P, z = world(*p); return np.concatenate([P[wm][:, 1] * 3, (z[lh].ravel() - 106.5)])
s = least_squares(res, [1 / (106 * 20), 0.0]); a, b = s.x; P, z = world(a, b)
print('a,b', a, b, 'water y', P[wm][:, 1].mean(), P[wm][:, 1].std(), 'lh z', z[lh].mean(), 'nearest', z[d > 8].min())
PL, PB = 200, 60
valid0 = d > 9.0
valid0[:323, 626:750] = False; valid0[300:328, 568:600] = False
d = np.pad(d, ((0, PB), (PL, PL)), mode='reflect'); valid = np.pad(valid0, ((0, PB), (PL, PL)), mode='reflect')
H2, W2 = d.shape
uu, vv = np.meshgrid(np.arange(W2) + .5 - PL, np.arange(H2) + .5)
ny = 1 - 2 * vv / H; nx = ((uu * 720 / H + (1280 - W * 720 / H) / 2) / 1280) * 2 - 1
dirs = f[None, None] + (nx * T * 1280 / 720)[..., None] * r + (ny * T)[..., None] * up
valid = binary_erosion(valid, iterations=1)
z = 1 / np.maximum(a * gaussian_filter(d, 0.8) + b, 1e-4); P = CAM + dirs * z[..., None]
sea = P[..., 1] < 0.12; P[sea, 1] = np.minimum(P[sea, 1], 0) - 1.2
S = 2; Ps = P[::S, ::S]; Vs = valid[::S, ::S]; h, w = Vs.shape
idx = -np.ones((h, w), np.int64); idx[Vs] = np.arange(Vs.sum()); pos = Ps[Vs].astype(np.float32)
A, B, C, D = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
ok = (A >= 0) & (B >= 0) & (C >= 0) & (D >= 0)
tris = [np.stack([A[ok], C[ok], B[ok]], 1), np.stack([B[ok], C[ok], D[ok]], 1)]
# skirts: push every outer-boundary vertex outward and down so the relief is a closed landform
extra = []; base = len(pos)
def skirt(cells, out, flip):
    global base
    prev = None
    for (i, j) in cells:
        p = Ps[i, j].copy(); q = p + out(p); q[1] = min(p[1] - 3.0, -2.0) if out is not back else p[1] - 4.0
        extra.append(q); k = base; base += 1
        if prev is not None and abs(prev[1] - i) + abs(prev[2] - j) <= 4:
            a0, b0 = idx[prev[1], prev[2]], idx[i, j]
            t = [[a0, b0, prev[0]], [b0, k, prev[0]]]
            tris.append(np.array([x[::-1] for x in t] if flip else t))
        prev = (k, i, j)
hz = lambda v: v * np.array([1, 0, 1]) / max(np.linalg.norm(v * np.array([1, 0, 1])), 1e-6)
left = lambda p: -r * 8.0; right = lambda p: r * 8.0; front = lambda p: -hz(f) * 5.0; back = lambda p: hz(f) * 10.0
skirt([(i, 0) for i in range(h) if Vs[i, 0]], left, False)
skirt([(i, w - 1) for i in range(h) if Vs[i, w - 1]], right, True)
skirt([(h - 1, j) for j in range(w) if Vs[h - 1, j]], front, False)
top = []
for j in range(w):
    col = np.nonzero(Vs[:, j])[0]
    if len(col): top.append((col[0], j))
skirt(top, back, True)
pos = np.concatenate([pos, np.array(extra, np.float32)])
tri = np.concatenate(tris).astype(np.uint32)
n = np.zeros_like(pos, dtype=np.float64); fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
for k in range(3): np.add.at(n, tri[:, k], fn)
n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); n = n.astype(np.float32)
print('verts', len(pos), 'tris', len(tri), 'bbox', pos.min(0), pos.max(0), 'mean normal', n.mean(0))
bufs = [pos.tobytes(), n.tobytes(), tri.tobytes()]; off = np.cumsum([0] + [len(x) for x in bufs])
g = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "photo_relief"}],
 "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}]}],
 "buffers": [{"byteLength": int(off[-1])}],
 "bufferViews": [{"buffer": 0, "byteOffset": int(off[i]), "byteLength": len(bufs[i]), "target": 34963 if i == 2 else 34962} for i in range(3)],
 "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3", "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
  {"bufferView": 1, "componentType": 5126, "count": len(pos), "type": "VEC3"},
  {"bufferView": 2, "componentType": 5125, "count": int(tri.size), "type": "SCALAR"}]}
j = json.dumps(g).encode(); j += b' ' * (-len(j) % 4); bin_ = b''.join(bufs)
open('photo_relief.glb', 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(j) + len(bin_)) + struct.pack('<I4s', len(j), b'JSON') + j + struct.pack('<I4s', len(bin_), b'BIN\0') + bin_)
