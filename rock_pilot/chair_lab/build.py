#!/usr/bin/env python3
"""Chair lab: builds a self-contained studio page showing only the auditorium chair. Usage: build.py out/chair_lab_N.html"""
import base64, os, sys
here = os.path.dirname(os.path.abspath(__file__))
tex = os.path.join(here, '..', 'recipe', 'textures', 'fabric_weave_grey')
b64 = lambda p: base64.b64encode(open(p, 'rb').read()).decode()
html = open(os.path.join(here, 'template.html')).read()
html = html.replace('/*__CHAIR_JS__*/', open(os.path.join(here, 'chair.js')).read())
html = html.replace('__FAB_NORMAL__', 'data:image/jpeg;base64,' + b64(os.path.join(tex, 'normal.jpg')))
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, 'out', 'chair_lab.html')
open(out, 'w').write(html); print('wrote', out, round(len(html) / 1e6, 2), 'MB')
