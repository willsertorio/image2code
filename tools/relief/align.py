import pycolmap, sys, numpy as np, os, json
rec, dd, out = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(out, exist_ok=True)
r = pycolmap.Reconstruction(rec); cam = list(r.cameras.values())[0]; f, cx, cy = cam.params[:3]
meta = {'f': f, 'cx': cx, 'cy': cy, 'w': cam.width, 'h': cam.height, 'frames': []}
for im in sorted(r.images.values(), key=lambda i: i.name):
    p = f"{dd}/{im.name[:-4]}.npy"
    if not os.path.exists(p): continue
    d = np.load(p).astype(np.float64); T = im.cam_from_world(); R = T.rotation.matrix(); t = T.translation
    uv, z = [], []
    for p2 in im.points2D:
        if p2.has_point3D():
            X = r.points3D[p2.point3D_id]
            if X.error > 1.5 or X.track.length() < 4: continue
            zc = (R @ X.xyz + t)[2]
            if zc > 0: uv.append(p2.xy); z.append(zc)
    uv = np.array(uv); z = np.array(z); ui = np.clip(uv[:, 0].astype(int), 0, d.shape[1] - 1); vi = np.clip(uv[:, 1].astype(int), 0, d.shape[0] - 1); dv = d[vi, ui]
    A = np.stack([dv, np.ones_like(dv)], 1); w = np.ones(len(z))
    for _ in range(8):
        a, b = np.linalg.lstsq(A * w[:, None], (1 / z) * w, rcond=None)[0]; res = (a * dv + b) * z - 1; s = 1.4826 * np.median(np.abs(res)) + 1e-6; w = 1 / (1 + (res / (2 * s)) ** 2)
    inv = a * d + b; zmap = np.where(inv > 1 / 2000, 1 / np.maximum(inv, 1 / 2000), 2000).astype(np.float32)
    rel = np.abs(1 / (a * dv + b) / z - 1); np.save(f"{out}/{im.name[:-4]}.npy", zmap)
    meta['frames'].append({'name': im.name, 't': float(im.name[2:-4]), 'R': R.tolist(), 'tr': t.tolist(), 'C': im.projection_center().tolist(), 'a': a, 'b': b, 'n': len(z), 'med_rel_err': float(np.median(rel))})
    print(im.name, len(z), 'a,b', round(a, 5), round(b, 5), 'median rel err', round(float(np.median(rel)), 3), 'p90', round(float(np.percentile(rel, 90)), 3), 'z range', round(float(zmap.min()), 1), round(float(np.percentile(zmap, 50)), 1))
json.dump(meta, open(out + '/meta.json', 'w'))
