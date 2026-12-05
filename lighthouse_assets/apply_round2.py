"""Round 2 of the assets-first studio: the rocks again, as grey shapes fitted to the photograph, built as a closed
island that can be orbited through 360 degrees. Keeps the lighthouse, people and handrail from round 1.
Patches the built studio page in place (same page id and build, so the browser keeps its progress).
Usage: python3 apply_round2.py <lighthouse-assets-studio.html> <lighthouse-blender-studio.html> <lighthouse.glb of run 4>   Safe to run twice.
The second page is only read (the photo and the widened picture are copied from its Blender inputs); the glb is the run-4 export, whose object "Relief" is the shape guide."""
import json, pathlib, re, sys

RUN = """# This run: round 2, the rocks as grey shapes fitted to the photograph, orbitable through 360 degrees
The user checked round 1. KEEP, unchanged: `blender/asset_lighthouse.py`, `blender/asset_people.py`, `blender/asset_handrail.py`. REJECTED: the three rock assets (`asset_boulders.py`, `asset_rock_slab.py`, `asset_rock_base.py`). They were built from drawn sheets that do not agree with each other or with the real place, and they came out as generic lumps with a texture wrapped round them. They are not used any more; do not edit or import them.
New rule from the user, for this round and later ones: SHAPE FIRST, TEXTURE LATER. This round builds the rock in plain grey clay, with no texture, no colour and no image projected on it, and is judged on form only. Colour comes in a later round, after the user has approved the grey shapes, and geometry is frozen then.
The target is now the reference photograph, not the sheets. Two requirements, both from the user:
1. Similar to the picture: from the photograph's camera the grey rock must have the photograph's forms: the same skyline, the dome under the lighthouse, the fissured mid slopes, each large foreground boulder where the photo has it, the cove at the bottom right.
2. Orbitable through 360 degrees: the rock is a closed, solid island standing in the sea. No open backs, no thin sheets, no holes, no stretched skirts. From the side and from behind it must still read as a granite headland of the same kind. The photograph shows only the front, so the far side is invented: continue the forms the front shows (rounded glaciated domes, long parallel joints, stepped ledges, loose blocks at the foot) down to the waterline all the way round. Invented parts must be as detailed as the front; a smooth blob behind a detailed front fails.

# The scene, its coordinates and its inputs
Blender units, z up. The photograph's camera `PhotoCam` is at (-14, -106, 4), looks at (-14, 0, 12), vertical field of view 22 degrees with `sensor_fit = 'VERTICAL'`; render 1280 x 720. The photograph is 3:2 and fills the full height of that frame, centred: frame x from 100 to 1180 px.
Inputs, in `os.environ['LH_INPUTS']`:
- `reference/photo.png`: the photograph, 960 x 640. The target.
- `reference/expanded.jpg`: the same view widened by an image model, 1456 x 720. A guide for what lies left and right of the photo. It is not accurate; where it disagrees with the photo, the photo wins.
- `reference/run4_scene.glb`: the export of an earlier run, already in these coordinates when imported with Blender's glTF importer. Only its object named `Relief` is wanted: the photograph's rock surface as a mesh, made from a depth estimate of the photo (about x -48 to 20, y -25 to 14, z -7 to 12). Every other object in that file is deleted right after import. The Relief is accurate as seen from PhotoCam and it is the best information there is about where each dome and boulder sits in depth. It is NOT the result: it is a thin open sheet with torn, stretched faces wherever one rock hides another. Use it only as a guide to measure from and to fit shapes to (for example: sample its heights, find its boulders, shrink-wrap the camera-facing side of a solid onto it). It must not appear in the renders and must not be part of the final rock.
Measured in the earlier run: the lighthouse stands on top of the dome with its base centre at about (0, -3, 10.2) and its finial tip at about z = 26.4, so the round-1 assets, which are in real metres (lighthouse 15 m), are placed with one uniform scale of about 1.08; the handrail is at about (-7.6, -3, 10.3), the two people at about (-0.6, -6.3, 11.0). Sea level: z = -4.6.

# How a turn works
1. You reply with one JSON object (schema at the end). In this round set `ref` to "" (empty) on every turn: the photograph is then the reference shown to Neon and the critics, and the overlay of the photo on the PhotoCam render is made for you.
2. Your instruction goes to Neon with the photograph, the widened picture, the latest renders, the file it must write and the read-only context files you pick. Neon returns the complete new content of that ONE file.
3. The bridge runs `blender/build.py` in an empty scene and renders four cameras at 1280 x 720. Their names are fixed; in this round they mean: `PhotoCam` = the photograph's view; `OrbitLeftCam` = from the LEFT side, 90 degrees round; `OrbitRightCam` = from BEHIND, 180 degrees round; `HighCam` = from the front-right, 45 degrees up, the whole island in frame. You and the critics get them with those labels, plus the Blender log.
4. Two fresh critics compare the renders with the photograph, for shape only. They never see code.
5. You are called again, decide on that turn and give the next one.
There is no three.js page in this run: "ready" means the Blender run succeeded, and console errors are Blender errors.
"""

ORDER = """# Order of work
1. `blender/build.py`, rewritten as the scene stage (keep nothing of the asset review stage): clay world and light as the system prompt describes, the four cameras of this round, the relief imported as a hidden guide, the three kept assets placed (lighthouse base centre at about (0, -3, 10.2), scaled so the finial reaches z = 26.4; the people at about (-0.6, -6.3, 11.0) in front of the lowest window; the handrail at about (-7.6, -3, 10.3) on the ridge to the left, as in the photo; adjust each until it sits on the photo in the overlay), a flat grey sea plane at z = -4.6, and `import rocks` done lazily so the file never needs editing again. Before `rocks.py` exists it shows the relief itself in grey so the cameras can be checked against the photo. First check: in the overlay the lighthouse and the relief skyline sit on the photo's.
2. `blender/rocks.py`: `build(guide)` returns the island as closed solids. Suggested order, one main change per turn: (a) the island body: one closed watertight mass whose camera-facing side follows the relief and whose top, sides and back continue it down below sea level all round, footprint roughly x -75 to 50 and y -30 to 55, highest under the lighthouse; (b) the far side and the flanks given real form: secondary domes, ledges, a few gullies, so the left-side and behind views read as the same headland; (c) the foreground boulders as SEPARATE closed solids, each fitted to its boulder in the relief and the photo (the big rounded one at the left edge, the upright block at bottom centre, the smaller ones between), sitting on the body with no gaps showing sea or sky between them; (d) joints and fissures cut as real geometry where the photo shows the main ones (the curved joints on the dome, the long parallel cracks of the mid slope), and loose blocks at the foot and waterline; (e) the cove at the bottom right, so that from PhotoCam water shows only there.
   If `rocks.py` passes about 500 lines, split helpers into `blender/rock_tools.py`.
3. Checks you make every turn, in this order: the PhotoCam overlay (skyline, dome, boulders on the photo's; nothing but sky above the rock); then the behind and left views (closed, detailed, no sheets, no holes, no spikes or smeared walls); then the high view (island outline, sea all round). A turn that improves the photo view but leaves an open or blank back is not accepted.
4. When the photo view matches in form and the three other views read as one solid headland: a final "review", then "done", with a short list of what is still weak. The user then opens the saved .blend and orbits it. Do NOT add textures, colour, export or three.js; that is the next round.
Budget: about 25 turns. If after 8 turns on one sub-step the critics' main difference has not changed, move on and say so in your notes.

"""

NEON = """

ROUND 2 (this replaces, for the rest of the run, every rule above about reference sheets, the asset review stage, textures and the meaning of the cameras)
- The target is the reference photograph. You are building the rock of the scene in plain grey clay: shape only. No image textures, no colour variation, no projection of the photo onto anything. One matte grey material (#9A9A9A, roughness 0.9) for all rock; the kept assets (lighthouse, people, handrail) keep their own materials.
- Coordinates: Blender units, z up. `PhotoCam` at (-14, -106, 4) looking at (-14, 0, 12), vertical fov 22 degrees, `sensor_fit = 'VERTICAL'`. The photo fills the full height of the 1280 x 720 frame, centred (x 100 to 1180).
- `blender/build.py` is now the scene stage and ignores `LH_REVIEW`. It creates: a clay world (background #C9CCD1, soft sky light) and one sun from the upper left front with soft shadows, so form reads clearly; a flat matte grey-blue sea plane (#6E7880) at z = -4.6, 2000 m across; the kept assets, imported from their modules with `build()` and placed with one uniform scale; the rock from `rocks.build(guide)`; and four cameras with exactly these names, all with vertical fov 22 unless stated: `PhotoCam` as above; `OrbitLeftCam` at (-134, 0, 20) looking at (-14, 0, 8) (from the left side); `OrbitRightCam` at (-14, 130, 20) looking at (-14, 0, 8) (from behind); `HighCam` at (90, -110, 130) looking at (-10, 10, 0), fov 30 (front-right, high, whole island in frame). Cycles on CPU, 24 samples, denoise, `view_transform = 'Standard'`; a full run under about three minutes.
- The guide: import `os.path.join(os.environ['LH_INPUTS'], 'reference', 'run4_scene.glb')` with `bpy.ops.import_scene.gltf`, keep the object named `Relief` and delete every other object the import created. It lands in these coordinates. It is a thin open sheet made from a depth estimate of the photo: right as seen from PhotoCam, torn and stretched wherever one rock hides another. Use it to measure and to fit to (BVH ray casts from PhotoCam, height samples, shrinkwrap targets). Hide it from the render (`hide_render = True`) and never join it into the result.
- The rock must be CLOSED SOLIDS that hold up from every direction: watertight, consistent outward normals, no zero-thickness sheets, no faces stretched along the photo's viewing direction, no holes through which sea or sky shows. Where the guide jumps in depth (the edge of a boulder in front of the slope behind), do NOT bridge the jump: end the near solid there with its own rounded back, and let the far surface continue behind it. Everything the photo cannot see (backs, tops seen from above, the far side of the island) is invented in the same granite character: broad rounded domes, long near-parallel joints, stepped ledges, loose angular blocks at the foot. Good tools: metaballs or voxel remesh of unioned primitives for the masses, shrinkwrap or ray-cast displacement toward the guide on camera-facing vertices only, boolean or displaced cuts for joints, a final voxel remesh and smooth so the solid is clean. Keep the whole rock under 600,000 triangles.
- Print measured numbers: sea level used, the island's bounding box, triangle count, the mean and largest distance (in metres along the PhotoCam ray) between the solid's camera-facing surface and the guide, and whether each mesh is manifold. The end of the log is shown to the director.
"""

CRITIC = """# Critic brief: grey rock shapes against the photograph

You compare renders of an untextured 3D model with the photograph it must match in shape. You have not seen the code and must not ask for it.

The images:
- The reference photograph of a lighthouse on a granite headland. Where given, a wider version of the same view: a rough guide only for what lies outside the photograph.
- Renders of the model in plain grey clay: one from the photograph's own viewpoint (sometimes also as an overlay on the photo), one from the LEFT side, one from BEHIND, and one from high up at the front-right showing the whole island.

The piece this round: **{PIECE}**. The model is deliberately grey: do NOT report missing colour, texture, sky, water detail or lighting. Judge form only.

Two questions:
A. From the photograph's viewpoint, does the grey model have the photograph's forms: the skyline, the dome under the lighthouse, the fissured slopes, each large foreground boulder in its place and at its size, the cove at the bottom right, the lighthouse, people and handrail in position?
B. From the left, from behind and from above, is it one solid, closed granite headland of the same character as the front, with no open backs, thin sheets, holes, spikes, smeared or stretched walls, floating pieces or blank smooth blobs?

Answer in this form, nothing else:

VERDICT: pass | fail
(pass = yes to both A and B)

DIFFERENCES (most visible first, at most 6):
1. Which view · where in the frame (x and y in percent) · what the photograph shows or what solid rock would look like · what the model shows
...

KEEP (what already matches and must not change):
- ...

Be concrete: positions in percent of the frame, sizes as ratios, counts of boulders and joints, silhouettes. Do not suggest code or techniques.
"""

BVIEWS = [["blender_photo", "Photo view", "model, from the photograph's viewpoint (PhotoCam)"], ["blender_left", "Left side", "model, from the LEFT side, 90 degrees round"],
          ["blender_right", "Behind", "model, from BEHIND, 180 degrees round"], ["blender_high", "High", "model, from high up at the front-right, whole island"]]

def load(path):
    s = pathlib.Path(path).read_text(encoding="utf-8")
    a = s.index("<script>const DATA = ") + len("<script>const DATA = "); b = s.index(";</script>", a)
    return s, a, b, json.loads(s[a:b])

import base64
page, src, glb = sys.argv[1], sys.argv[2], sys.argv[3]
s, a, b, d = load(page)
if "ROUND 2 (this replaces" in d["neonSystem"]:
    print(pathlib.Path(page).name, "already round 2"); sys.exit(0)
_, _, _, bd = load(src)
old_neon = d["neonSystem"]
d["neonSystem"] = old_neon.rstrip("\n") + NEON
dr = d["director"]
dr2 = re.sub(r"# This run[^\n]*\n.*?(?=# What Neon has been told)", lambda m: RUN + "\n", dr, count=1, flags=re.S)
assert dr2 != dr, "run section not found"
dr3 = re.sub(r"# Order of work\n.*?(?=# Writing instructions for Neon)", lambda m: ORDER, dr2, count=1, flags=re.S)
assert dr3 != dr2, "order section not found"
assert old_neon.strip() in dr3, "system prompt copy not found in the director brief"
d["director"] = dr3.replace(old_neon.strip(), d["neonSystem"].strip())
d["critic"] = CRITIC
d["bviews"] = BVIEWS
d["hidePhoto"] = False
d["blenderInputs"]["reference/run4_scene.glb"] = base64.b64encode(pathlib.Path(glb).read_bytes()).decode()
for k in ("reference/photo.png", "reference/expanded.jpg"):
    d["blenderInputs"][k] = bd["blenderInputs"][k]
if bd.get("expanded"): d["expanded"] = bd["expanded"]
out = s[:a] + json.dumps(d, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + s[b:]
pathlib.Path(page).write_text(out, encoding="utf-8")
print(pathlib.Path(page).name, "updated to round 2:", len(out) // 1024, "KB; inputs:", ", ".join(sorted(d["blenderInputs"])))
