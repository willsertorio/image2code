#!/usr/bin/env python3
"""Chair lab (generated mesh): standalone studio page for a chair GLB.
Usage: build_glb.py chair.glb out/page.html [key=value ...]  (yaw_deg, height_m, pitch_k, row, row_radius, exposure)"""
import base64, json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
cfg = {'glb': base64.b64encode(open(sys.argv[1], 'rb').read()).decode()}
for kv in sys.argv[3:]:
    k, v = kv.split('='); cfg[k] = float(v)
html = open(os.path.join(here, 'glb_template.html')).read().replace('__CFG__', json.dumps(cfg))
open(sys.argv[2], 'w').write(html); print('wrote', sys.argv[2], round(len(html) / 1e6, 2), 'MB')
