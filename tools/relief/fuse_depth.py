#!/usr/bin/env python3
"""Make the per-frame depth maps agree with each other.
Each frame's depth is replaced by the median of its own depth and its neighbours' depths re-projected into its view,
so adjacent keyframes describe the same surface and the scene does not jump when it changes keyframe.
  fuse_depth.py <aligned depth dir with meta.json> <out dir> [neighbours each side=4]"""
import numpy as np, json, sys, os, shutil
zdir, out = sys.argv[1], sys.argv[2]; NB = int(sys.argv[3]) if len(sys.argv) > 3 else 4
os.makedirs(out, exist_ok=True); m = json.load(open(zdir + '/meta.json')); W, H, f, cx, cy = m['w'], m['h'], m['f'], m['cx'], m['cy']; FR = m['frames']; FAR = 380.0
Z = [np.load(f"{zdir}/{fr['name'][:-4]}.npy") for fr in FR]
uu, vv = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5); rays = np.stack([(uu - cx) / f, (vv - cy) / f, np.ones_like(uu)], -1).reshape(-1, 3)
h2, w2 = H // 2, W // 2
def world_points(j):
    z = Z[j]; gy, gx = np.gradient(z); ok = (z < FAR) & (np.hypot(gx, gy) < 0.03 * z)          # no sky, no smeared depth edges
    R = np.array(FR[j]['R']); t = np.array(FR[j]['tr']); return ((rays[ok.reshape(-1)] * z.reshape(-1, 1)[ok.reshape(-1)]) - t) @ R
PW = [world_points(j) for j in range(len(FR))]
for k, fr in enumerate(FR):
    R = np.array(fr['R']); t = np.array(fr['tr']); stack = []
    for j in range(max(0, k - NB), min(len(FR), k + NB + 1)):
        if j == k: continue
        c = PW[j] @ R.T + t; zc = c[:, 2]; ok = zc > 0.5; u = (c[ok, 0] / zc[ok] * f + cx) / 2; v = (c[ok, 1] / zc[ok] * f + cy) / 2; zc = zc[ok]
        ui = np.floor(u).astype(int); vi = np.floor(v).astype(int); ins = (ui >= 0) & (ui < w2) & (vi >= 0) & (vi < h2)
        buf = np.full(h2 * w2, np.inf); np.minimum.at(buf, vi[ins] * w2 + ui[ins], zc[ins]); buf[~np.isfinite(buf)] = np.nan; stack.append(buf.reshape(h2, w2))
    own = Z[k][::2, ::2].astype(np.float64); sky = own >= FAR
    S = np.stack(stack + [np.where(sky, np.nan, own)]); n = np.isfinite(S).sum(0); med = np.nanmedian(np.where(n[None] >= 3, S, np.nan), 0)
    fused = np.where(np.isfinite(med), med, own); fused = np.where(sky & (n < 4), own, fused)
    full = np.repeat(np.repeat(fused, 2, 0), 2, 1).astype(np.float32); np.save(f"{out}/{fr['name'][:-4]}.npy", full)
    if k % 8 == 0: print(fr['name'], 'changed by median', round(float(np.nanmedian(np.abs(fused - own)[~sky] / own[~sky])), 3), 'pixels with 3+ views', round(float((n >= 3).mean()), 2), flush=True)
shutil.copy(zdir + '/meta.json', out + '/meta.json')
