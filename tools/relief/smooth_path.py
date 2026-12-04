#!/usr/bin/env python3
"""Smooth the camera path in cameras.json and resample it finely.
The recovered poses are one per exported frame; joined by straight lines the camera changes speed at every one of them,
which shows as a small jolt. This filters the small pose noise and writes the path as a smooth curve sampled every 0.1 s,
so even straight-line interpolation between entries moves smoothly. The meshes are in world space, so they are untouched.
  smooth_path.py <cameras.json> [step seconds=0.1]"""
import json, sys, numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import CubicSpline
p = sys.argv[1]; step = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
c = json.load(open(p)); F = c.get('frames_measured') or c['frames']; c['frames_measured'] = F
t = np.array([f['t'] for f in F]); out = {}
for k in ('position', 'forward', 'up'):
    a = np.array([f[k] for f in F]); s = savgol_filter(a, 7, 2, axis=0, mode='interp')
    if k == 'position': print('largest position correction', float(np.abs(s - a).max().round(4)), 'of a typical step', float(np.linalg.norm(np.diff(a, axis=0), axis=1).mean().round(4)))
    out[k] = CubicSpline(t, s, bc_type='natural')
ts = np.unique(np.append(np.arange(0, t[-1], step), t[-1]).round(4))
nrm = lambda v: v / np.linalg.norm(v)
c['frames'] = [{'t': float(x), 'position': out['position'](x).round(4).tolist(), 'forward': nrm(out['forward'](x)).round(5).tolist(), 'up': nrm(out['up'](x)).round(5).tolist()} for x in ts]
json.dump(c, open(p, 'w')); print(len(F), 'measured poses ->', len(c['frames']), 'path samples')
