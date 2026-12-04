#!/usr/bin/env python3
"""Depth measured from motion, so neighbouring keyframes agree.
For each frame the optical flow to the next and previous frame is triangulated with the known cameras; where there is
enough parallax that measured depth replaces the single-image estimate. A relief built from it lands on the next
frame's picture when the camera gets there, so changing keyframe does not make the image jump.
  flow_depth.py <aligned depth dir with meta.json> <frames dir> <out dir>"""
import numpy as np, json, sys, os, shutil, cv2
zdir, imgdir, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True); m = json.load(open(zdir + '/meta.json')); W, H, f, cx, cy = m['w'], m['h'], m['f'], m['cx'], m['cy']; FR = m['frames']; FAR = 380.0
G = [cv2.cvtColor(cv2.imread(f"{imgdir}/{fr['name']}"), cv2.COLOR_BGR2GRAY) for fr in FR]
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); dis.setFinestScale(0)
uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
rx, ry = (uu + .5 - cx) / f, (vv + .5 - cy) / f

def tri(k, j, zm):
    """depth of frame k's pixels from the flow k->j; returns depth and a 0..1 confidence"""
    fl = dis.calc(G[k], G[j], None); bk = dis.calc(G[j], G[k], None)
    u2, v2 = uu + fl[..., 0], vv + fl[..., 1]
    back = np.stack([cv2.remap(bk[..., c], u2, v2, cv2.INTER_LINEAR) for c in (0, 1)], -1)
    fb = np.hypot(fl[..., 0] + back[..., 0], fl[..., 1] + back[..., 1])            # forward-backward check
    Ra, ta, Rb, tb = np.array(FR[k]['R']), np.array(FR[k]['tr']), np.array(FR[j]['R']), np.array(FR[j]['tr'])
    M = Rb @ Ra.T; a = tb - M @ ta
    b = np.stack([M[i, 0] * rx + M[i, 1] * ry + M[i, 2] for i in range(3)], -1)
    nx, ny = (u2 + .5 - cx) / f, (v2 + .5 - cy) / f
    px, py = b[..., 0] - nx * b[..., 2], b[..., 1] - ny * b[..., 2]; qx, qy = nx * a[2] - a[0], ny * a[2] - a[1]
    z = (px * qx + py * qy) / np.maximum(px * px + py * py, 1e-12)
    # parallax in pixels at the single-image depth: how far the pixel moves compared with a point at infinity
    def proj(zz): x = b * zz[..., None] + a; return x[..., 0] / x[..., 2] * f, x[..., 1] / x[..., 2] * f
    p1, p2 = proj(zm), proj(np.full_like(zm, 1e6)); par = np.hypot(p1[0] - p2[0], p1[1] - p2[1])
    ok = (fb < 1.0) & (z > 0.3 * zm) & (z < 3 * zm) & (u2 > 0) & (u2 < W - 1) & (v2 > 0) & (v2 < H - 1)
    return z, np.where(ok, np.clip((par - 1.5) / 4, 0, 1), 0)

for k, fr in enumerate(FR):
    zm = np.load(f"{zdir}/{fr['name'][:-4]}.npy").astype(np.float64); num = np.zeros_like(zm); den = np.zeros_like(zm)
    for j in (k - 1, k + 1):
        if 0 <= j < len(FR): z, w = tri(k, j, zm); num += w / np.maximum(z, 1e-3); den += w      # average in inverse depth
    w = np.clip(den, 0, 1); zt = np.where(den > 0, den / np.maximum(num, 1e-9), zm)
    zf = 1 / (w / zt + (1 - w) / zm); zf = np.where(zm >= FAR, zm, zf)
    np.save(f"{out}/{fr['name'][:-4]}.npy", zf.astype(np.float32))
    if k % 8 == 0: print(fr['name'], 'measured share', round(float((w > .5).mean()), 2), 'median change', round(float(np.median(np.abs(zf - zm) / zm)), 3), flush=True)
shutil.copy(zdir + '/meta.json', out + '/meta.json')
