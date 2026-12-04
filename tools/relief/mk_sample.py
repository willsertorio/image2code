#!/usr/bin/env python3
"""Turn a folder of keyframe reliefs (from relief_kf.py) into a studio sample folder.
  mk_sample.py <relief dir> <sample folder> <id> <title> <video url> <rubric.md to copy>"""
import json, pathlib, shutil, sys
rel, root, sid, title, url, rubric = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), *sys.argv[3:7]
(root / 'assets' / 'relief').mkdir(parents=True, exist_ok=True); (root / 'scene' / 'src').mkdir(parents=True, exist_ok=True)
for p in rel.iterdir(): shutil.copy(p, root / 'assets' / 'relief' / p.name)
cams = json.loads((rel / 'cameras.json').read_text()); F, K = cams['frames'], cams['keyframes']; dur = F[-1]['t']
times = sorted({round(min(dur, x), 2) for x in [0] + [f['t'] for f in F if abs(f['t'] % 2 - 1) < 1e-6 or abs(f['t'] % 2 - 0.5) < 1e-6][::2] + [dur]})
json.dump({'id': sid, 'title': title, 'mode': 'video', 'video_url': url, 'duration': dur, 'times': times}, open(root / 'sample.json', 'w'), indent=1)
note = ("> Timing note: this scene follows the video file from its first frame. Where a time in this rubric does not match what the reference frames show at that time, "
        "the reference frames decide; use the rubric for what must be in the scene, not for when.\n\n")
(root / 'rubric.md').write_text(note + pathlib.Path(rubric).read_text())
(root / '.gitignore').write_text('out/\n')
a, b = F[0], F[-1]
(root / 'assets.md').write_text(f"""Everything below was computed from frames of the reference video. There are no other assets, and none are needed.

Camera path, `assets/relief/cameras.json` (load with `fetch` and `await` it before the scene is ready):
- `fov`: vertical field of view in degrees ({cams['fov']:.2f}); `aspect`: {cams['aspect']:.4f}.
- `frames`: {len(F)} entries, one every {F[1]['t'] - F[0]['t']:g} s from t = {a['t']:g} to t = {b['t']:g}, each `{{ "t": seconds, "position": [x, y, z], "forward": [x, y, z], "up": [x, y, z] }}` in three.js world coordinates (y up, units arbitrary, roughly metres). First entry: position {a['position']}, forward {a['forward']}. Last entry: position {b['position']}, forward {b['forward']}.
- `keyframes`: {len(K)} entries, one every {K[1]['t'] - K[0]['t']:g} s, each `{{ "t": seconds, "mesh": file name, "image": file name }}`; the files are in `assets/relief/`.

Keyframe reliefs, for example `assets/relief/{K[0]['mesh']}` with `assets/relief/{K[0]['image']}`:
- Each `.glb` is one mesh (about 33,000 vertices, 65,000 triangles as one triangle strip, positions and UVs stored as 16-bit integers with the `KHR_mesh_quantization` extension, which `GLTFLoader` reads without any setup; no normals, no material). The mesh node carries a translation and a scale: keep them, and copy them to any second mesh you make from the same geometry holding the surface the camera saw at that keyframe: ground, rock, trees and sky as one continuous sheet, already in world coordinates. Add the loaded node to the scene as it is. Load with `GLTFLoader` from `three/addons/loaders/GLTFLoader.js`.
- Each `.jpg` is the video frame for that keyframe (1280 x 720). Load with `TextureLoader`, set `colorSpace = THREE.SRGBColorSpace` and `flipY = false`, and use it as the `map` of a `MeshBasicMaterial` on that keyframe's mesh. The UVs already match.
- Seen from its own keyframe camera a relief reproduces its video frame exactly. Seen from a camera a short way along the path it shows the correct parallax.
""")
(root / 'approach.md').write_text(f"""# The approach for this run (it replaces the general order of pieces below)
Earlier runs built this scene from code-written and stock geometry and never came close to the video. This run uses the video itself: the camera path was recovered from the frames, and for one frame every {K[1]['t'] - K[0]['t']:g} s there is a relief mesh of what the camera saw, textured with that frame (see Assets). The scene is a player for these, and it should end up very hard to tell from the video at every sample time.
Rules for the scene:
- Do not add any procedural terrain, rocks, trees, sky, lights or fog. Every visible pixel comes from a keyframe relief.
- The frames already contain the light, so nothing is lit: `MeshBasicMaterial`, `renderer.toneMapping = THREE.NoToneMapping`, `renderer.outputColorSpace = THREE.SRGBColorSpace`, no lights, no post-processing.
- Camera: `PerspectiveCamera` with the `fov` from the file, near 0.3, far 3000. For a time t, take the two `frames` entries around t, interpolate `position` linearly, interpolate `forward` and `up` linearly and normalise, set `camera.up`, then `camera.lookAt(position + forward)`. Clamp t to the first and last entries. `DURATION` is {dur:g}.
- Which reliefs to draw at time t: the keyframe nearest in time, and the next nearest (the one on the other side of t). All others are hidden. The nearest must win everywhere it has surface; the other only fills what the nearest does not cover (frame edges). Do NOT let the two depth-test against each other: their depths differ slightly, and the second one's trunks then poke through the first as doubled trunks. Instead draw the second one first (`renderOrder` 0), then the nearest (`renderOrder` 1) with `mesh.onBeforeRender = (renderer) => renderer.clearDepth()`, so the nearest is drawn over the other with a fresh depth buffer. Reset `onBeforeRender` to an empty function on meshes that are not the nearest. Set `frustumCulled = false` on the meshes.
- A visible jump when the nearest keyframe changes (halfway between two keyframes) should be hidden with a short dissolve: over the middle 30% of each interval between keyframes, draw the other keyframe once more on top with rising opacity (a second mesh sharing the geometry, `transparent = true`, `renderOrder` 2, its own `onBeforeRender` clearDepth), so that at the halfway point the two are mixed half and half and the roles swap without a jump. Outside that window everything is opaque.
- Load every mesh and image before `ready` is set, so `setTime(t)` can show any time at once. `setTime` must give the same picture for the same t every time.
- `scene.background`: a mid sky blue taken from the frames, only as a fallback behind the reliefs.

Order for this run:
1. `camera.js`, `relief.js` and `main.js` together over the first turns: camera path from the file, all keyframes loaded, the two-keyframe rule, the `window.__scene` contract. Accept when every sample time lines up with its reference frame (landmarks within a few pixels) and nothing but relief is visible.
2. The blend at keyframe changes, checked by asking for sample times just before and after a change.
3. Any gaps: background showing at a frame edge, stretched streaks where a near trunk meets what is behind it, flicker. Fix what can be fixed within the rules above; small streaks beside thin foreground trunks are a known limit of the method and are acceptable.
4. Final review at all sample times, fps at least 30, no UI.
Expect this to take few turns. When the frames line up and the review passes, answer done; do not keep polishing.
""")
print('sample', sid, 'duration', dur, 'times', times, 'keyframes', len(K))
