"""Round 4 of the assets studio: the user accepted the textured model ("we're good for the model") and asked for the
three.js round with the sea approved in run 4. Bake and export in Blender, then the scene page.
Run after apply_fill_holes.py.
Usage: python3 apply_threejs.py <lighthouse-assets-studio.html> <run4_sea.glsl>   Safe to run twice."""
import json, pathlib, sys

RUN = """# This run: round 4, bake, export and the three.js scene (the model is accepted)
The user looked at the textured island and said: "I think we're good for the model... should we go to three js?" and then: "go with the run 4 sea, write the three.js round". The Blender model is ACCEPTED AS IT IS. Every earlier section of this brief about shaping, texturing, cracks and holes is history: read it to know what the model is, do not act on it. No more work on the rock's shape or material, beyond what baking strictly needs.
Two stages:
A. Blender: bake the rock's material to image textures and export everything solid as ONE file, `lighthouse.glb` (`blender/export.py`, new). Two or three turns.
B. three.js: `scene/src/main.js` (and helper modules) loads that file and builds everything that is not a solid object live, with shaders: sky, sea, mist, light. The sea and mist are the ones the user approved in an earlier run; their shader code is given to Neon verbatim in its system prompt and is to be reused, not reinvented.
What the finished scene must be:
1. The opening view is the photograph's view, and should be mistakable for the photograph: same framing, the photograph's sky gradient, the sea at the horizon and in the cove, warm low light on the rock.
2. It can be orbited through a full 360 degrees and from low to high, and holds up: the island stands in a sea that reaches the horizon in every direction, under a sky that is complete in every direction.
3. No UI, no text, no console errors, 30 fps or more.
Known and accepted weaknesses of the model (do not spend turns on them): the boulders are smoother than the photograph's; the mid slope lacks the photograph's stacked ledges.

"""

HOW = """# How a turn works
1. You reply with one JSON object (schema at the end). Set `ref` to "" on every turn.
2. Your instruction goes to Neon with the photograph, the latest views, the file it must write and the read-only context files you pick. Neon returns the complete new content of that ONE file: a Blender script `blender/<name>.py` or a three.js module `scene/src/<name>.js`.
3. The bridge runs `blender/build.py`, renders the four cameras (`PhotoCam` = the photograph's view, `OrbitLeftCam` = left side, `OrbitRightCam` = behind, `HighCam` = high front-right), then runs `blender/export.py` if it exists, in the same Blender session with the scene `build.py` made. Files that script writes into `os.environ['LH_EXPORT']` come back to the page and are served to the three.js scene as `assets/baked/<name>`. You get the list of exported files with sizes, timing and the end of the log. Unchanged scripts are not run again.
4. While `scene/src/main.js` does not exist, the default view you and the critics see is the Blender render from `PhotoCam`. Once it exists, the default view is the three.js page at 1280 x 720: default view, overlay on the photograph, motion frames, five orbit views, and a report (console errors, ready flag, fps, UI text, orbit limits). The five orbit views are taken from the scene's own OrbitControls: "left" = 90 degrees to the left of the opening view, "right" = 180 degrees round (from behind), "high" = from the highest allowed angle, "low" = the lowest, "far" = the farthest distance.
5. Two fresh critics compare the pictures with the photograph for the piece you name. They never see code. Use `critics_piece` "orbit" or "final" to give them the orbit views, "water" or "motion" for the motion frames.
6. You are called again, decide on that turn and give the next one.

"""

ORDER = """# Order of work
Stage A, Blender (keep `build.py`, the rock modules, `rock_material.py` and the asset modules unchanged; if `build.py` must change at all, only to expose what `export.py` needs):
1. `blender/export.py`: as the system prompt describes. First turn: export copy of the rock, UV unwrap, bake of base colour, export of `lighthouse.glb` with rock and kept assets, measured numbers printed. Accept when the log shows the file exported at a sane size (roughly 8 to 40 MB), triangle counts, and bake coverage near 100 percent. Second turn if needed: the normal map, and fixes (black or missing patches, seams, kept assets without colour).
   You cannot see the baked textures directly; you see them on the model as soon as `main.js` exists. So move on to stage B after one or two export turns and come back to `export.py` if the three.js view shows bake faults (black patches, blur, seams, wrong colours).
Stage B, three.js, one main change per turn:
2. `scene/src/main.js`: renderer, the photograph's camera, OrbitControls with the limits of this round, the GLB loaded and shown with lit standard materials, a first sun and sky light, a plain background, the scene contract. Accept when the default view lines up with the photograph in the overlay (lighthouse, skyline, boulders) and the rock's baked colour and cracks are there.
3. Sky: `scene/src/sky.js`, a full-sphere twilight sky matching the photograph in the opening direction (system prompt, point T4). Check all five orbit views: no seam, no black, no clamp streaks.
4. Sea and mist: `scene/src/sea.js`, from the approved shader code given in the system prompt, as a real surface at sea level so the rock below the waterline is hidden, reaching the horizon in every direction. Check: horizon straight and at the right height in the opening view (the photograph has only a short piece of sea at the right edge and water in the cove at bottom right); from behind and from high up the sea surrounds the island.
5. Light on the rock: sun direction, colour and strength, sky fill, shadows, so the opening view has the photograph's warm lit faces and cooler shadows, with about the photograph's contrast. Then the shoreline: dark wet band and a thin moving foam line where rock meets water.
6. Life, kept subtle: the sea already moves; the lamp glow in the lantern; nothing that changes the opening frame noticeably.
7. Orbit limits and performance: full circle, never below the sea or inside the rock, 30 fps or more.
8. Final "review" with critics_piece "final", fix what fails, then "done" with a short list of what is still weak. The user then downloads the scene.
Budget: about 25 turns. If after 5 turns on one step the critics' main difference has not changed, move on and say so in your notes.

"""

NEON = """
- ROUND 4: BAKE, EXPORT AND THE THREE.JS SCENE (the model is accepted; this replaces the earlier rules that say there is no export and no three.js, and it is the only work now)
  BLENDER, `blender/export.py` (new; runs after `build.py` and its renders, in the same session and scene):
  E1. Do not change the scene's look. Work on COPIES for export; leave the originals as they are.
  E2. Rock: join copies of all rock objects into one object `Rock`. If it has more than 300,000 triangles, decimate the copy (collapse) to about 250,000. Recompute the `photo_vis` attribute on the copy the same way `rock_material.py` does (import and call its function; do not duplicate the code), because the material reads it. Unwrap: `bpy.ops.uv.smart_project` with angle limit 66 degrees and island margin 0.003, then pack; print the number of UV islands. If there are more than about 3,000 islands, raise the angle limit or first split the mesh into a few large regions and project each (top from above, sides from four directions).
  E3. Bake with Cycles (CPU), from the `Granite` material, onto new images assigned through an active Image Texture node: `Rock_color` 4096 x 4096 with bake type 'DIFFUSE' and only the colour pass (`use_pass_direct = False`, `use_pass_indirect = False`), margin 8 px; `Rock_normal` 4096 x 4096, bake type 'NORMAL', tangent space, Non-Color. 4 to 16 samples are enough. Print the share of non-background pixels inside UV islands (coverage) and the bake time. Then give `Rock` a NEW simple material `RockBaked`: Principled BSDF with `Rock_color` as base colour, `Rock_normal` through a Normal Map node, roughness 0.85. The colour is albedo: no light, no shadow and no sky colour baked in.
  E4. Kept assets (lighthouse with annex, people, handrail): their materials are procedural and will not export. For each object, replace on a copy every material by a plain Principled BSDF whose base colour is the material's dominant colour (read the colour the node tree feeds, or sample it; white walls about #E9E4DA, red lantern and trim about #B3201C, dark glass #20252B, clothing dark), keeping material slots so white, red and glass stay separate. No textures needed for them.
  E5. Export ONE file with `bpy.ops.export_scene.gltf`: `filepath = os.path.join(os.environ['LH_EXPORT'], 'lighthouse.glb')`, GLB, selected objects only (Rock, lighthouse parts, people, handrail), +Y up, apply modifiers, normals and tangents on, images embedded as JPEG (quality 90) for colour and PNG or JPEG for the normal map, no cameras, no lights, no sea plane, no guide, no helper objects. Object names in the file: `Rock`, and names starting with `Lighthouse`, `Person`, `Handrail`. Print the file size, per-object triangle counts and the world bounding box of `Rock`.
  E6. Keep a full run (build, renders, export) under about ten minutes; print timings per step.
  THREE.JS, `scene/src/*.js` (three r170, imported as `three` and `three/addons/...`; no other libraries):
  T1. Coordinates: a Blender point (x, y, z) is three.js (x, z, -y). The photograph's camera: position (-14, 4, 106), looking at (-14, 12, 0), vertical fov 22 degrees, up +Y. The page is 1280 x 720; the photograph is 3:2 and fills the full height of that frame, centred, so the frame shows a little more on each side. Sea level: y = -4.6. The lighthouse stands at about (0, 10.2, 3); the island is roughly 150 m across.
  T2. `scene/src/main.js`: WebGLRenderer (antialias, sRGB output, ACES or neutral tone mapping, shadows on), scene, PerspectiveCamera as above, OrbitControls with target (-14, 12, 0), `enablePan = false`, damping on, azimuth unlimited (full circle), polar angle from about 0.45 rad to the angle at which the camera is about 2 m above the sea, distance from 60 to 220. Load `assets/baked/lighthouse.glb` with GLTFLoader and keep its MeshStandardMaterials (lit, with the normal map); set `castShadow` and `receiveShadow` on its meshes. It must set `window.__scene = { camera, controls, renderer, scene, ready: false }` and set `ready = true` after everything has loaded and the first frame has been drawn. No UI of any kind, no console errors.
  T3. Light: one DirectionalLight as the low evening sun, warm (about #FFC89A), low (8 to 12 degrees), from the photograph's left and slightly behind the camera, so left-facing rock is lit and shadows fall to the right as in the photograph; a shadow map of 4096 covering the island with a tight orthographic frustum and bias tuned so there is no acne and no peter-panning; a HemisphereLight for the sky's fill (cool lilac from above, warm dim from below), weak enough that shadowed rock is clearly darker than lit rock, about 1 to 3 as in the photograph.
  T4. Sky, `scene/src/sky.js`: a function `vec3 lhSky(vec3 d)` in GLSL, returning sRGB colour for ANY direction, used by the background and by the sea's reflections. In the opening view it must reproduce the photograph's sky: looking the photograph's way (three.js direction about (0, 0.07, -1)), the colours on a grid of horizontal position x (0 = left edge of the photograph, 1 = right) and height y (0 = top of the photograph, 0.52 = the horizon), are, as rows of sRGB hex from left to right at x = 0.10, 0.29, 0.50, 0.60, 0.80, 0.90:
      y 0.03: A7A1AB AEA8B3 B5B0B7 B7B2B8 BEB5B7 C1B7B6
      y 0.15: B0A6A9 B6ADB0 BDB4B4 C1B7B6 C6BBB4 C9BCB2
      y 0.30: BCA99E C2B1A5 C9B8A8 CEBDAC D5C0A9 D7C0A7
      y 0.42: CCA98F D2B296 DABB9C E0C0A1 E3C39E E4C39C
      y 0.52: D5A886 DBAF89 E0B88F E4BB8E EBC08B EEC38A
    So: a vertical gradient from grey-lilac high up to peach at the horizon, slightly warmer and brighter toward the right. Express it by elevation angle and azimuth (the photograph spans about 33 degrees horizontally and 22 vertically; the horizon is at elevation 0), and continue it smoothly all the way round: the warm glow strongest toward the azimuth just right of the opening direction, fading to a cooler, darker dusk on the opposite side; above about 25 degrees of elevation it settles to the grey-lilac zenith colour (#9E9AA6). No seam at any azimuth, no clamped edge, no banding (add a tiny dither). Draw it as a background that never clips (a large inverted sphere or box rendered first with depth test off), not as `scene.background` colour.
  T5. Sea and mist, `scene/src/sea.js`: reuse the approved GLSL below. `lhSea(ro, dir)` returns the sea's sRGB colour for a view ray from camera position `ro` in direction `dir` (it intersects the plane itself), and `lhMist(ro, dir)` returns a mist colour and amount to mix over sea and sky near the horizon. Uniforms it expects: `uTime` (seconds), `uUp` = (0,1,0), `uRight` = (1,0,0), `uFwd` = (0,0,-1), `uSunDir` (unit vector toward the sun), `uSeaD` = -4.6, and your new `lhSky`. It was written for a full-screen background behind an open sheet; now the rock is a closed island that continues below the water, so the sea must be a REAL surface that hides the underwater rock: a large flat mesh at y = -4.6 (for example a disc of radius 20,000 centred under the camera's x and z each frame, or a plane), with a ShaderMaterial whose fragment shader computes the view ray from `cameraPosition` to the fragment's world position and returns `lhSea(cameraPosition, dir)`, then mixes `lhMist` over it; depth write on. The background sky also mixes `lhMist` just above the horizon so sea and sky meet softly. Keep the look the code gives; change only what the new use requires (for example anything that assumed the old narrow orbit, or that reads badly from high up or from behind). The camera's far plane must reach the horizon (60,000).
  T6. Shoreline: where the rock meets the water it must not end in a hard straight cut: in the rock's material (through `onBeforeCompile`), darken and gloss the rock from sea level up to about 1 m (wet), and draw a thin, irregular, slowly moving pale foam line within about 0.3 m of y = -4.6.
  T7. Atmosphere: a very light warm haze with distance on the rock (far parts of the island slightly toward the sky's horizon colour), consistent with the mist. The lamp: a small warm glow sprite in the lantern room, steady or slowly pulsing.
  T8. Performance: 30 fps or more at 1280 x 720 on a laptop; pixel ratio capped at 2; one shadow-casting light.
  The approved sea and mist GLSL from the earlier run (verbatim; `lhSky` is yours to write):
```glsl
{SEA}
```
"""

CRITIC = """# Critic brief: the three.js scene against the photograph

You compare pictures of a real-time 3D scene with the photograph it recreates. You have not seen the code and must not ask for it.

The images:
- The reference photograph: a white lighthouse with a red lantern on pale granite rock at sunset, two people at its base, sea at the right edge and in a cove at the bottom right, a twilight sky from grey-lilac above to peach at the horizon. Where given, a wider version of the same view and three aerial pictures of the place: rough guides only.
- Pictures of the scene: the default view (sometimes also overlaid on the photograph), and depending on the round, frames a moment apart (for motion), and orbit views: from the left side, from behind, from high up, from low down, from far away.
- Sometimes renders of the Blender model the scene was exported from, for comparison.

The piece this round: **{PIECE}**.

Decisions already made by the user, NOT to be reported: the rock is an island with sea all around (the real place is a headland); the rock's shape and surface are accepted as they are, including smoother boulders and fewer ledges than the photograph; there are no houses, road or grass.

Questions:
A. Default view: could it be mistaken for the photograph? Framing and positions (lighthouse, skyline, boulders, horizon); the sky's gradient and colours; the sea's colour, texture and horizon; the light on the rock (direction, warmth, contrast between lit and shadowed faces); haze; anything that looks computer-made (hard edges, flat colour, banding, aliasing, a visible seam, texture blur or stretching, black patches).
B. Orbit views, when given: does the scene hold from every side: sea to the horizon all round, complete sky, no holes, no visible underwater rock or floating edge at the waterline, no seams, no missing or untextured surfaces, consistent light?
C. Motion frames, when given: does the water move like calm evening sea, without flicker or sliding textures?

Answer in this form, nothing else:

VERDICT: pass | fail

DIFFERENCES (most visible first, at most 6):
1. Which view · where in the frame (x and y in percent) · what the photograph shows or what would look real · what the scene shows
...

KEEP (what already matches and must not change):
- ...

Be concrete: positions in percent of the frame, colours as plain words with a hex guess, brighter or darker by how much. Do not suggest code or techniques.
"""

WRITE_ADD = """- three.js turns: name the module (`scene/src/main.js`, `scene/src/sky.js`, `scene/src/sea.js`, ...); a new module needs `main.js` to import and use it, so plan that turn. Give Neon `scene/src/main.js` as context for every other module. Repeat the numbers it needs (camera, sea level, coordinate rule, the path `assets/baked/lighthouse.glb`, the object names in the file). Never ask for UI, text, helpers, stats or debug overlays. When the page reports a console error, quote it and ask for that fix only.
"""

page = pathlib.Path(sys.argv[1]); sea = pathlib.Path(sys.argv[2]).read_text(encoding="utf-8").strip()
s = page.read_text(encoding="utf-8")
# orbit shots of an unlimited orbit: "left" = 90 degrees round, "right" = 180 degrees (was: both 180)
o = "fin(controls.minAzimuthAngle, theta - Math.PI)"
if o in s:
    assert s.count(o) == 1; s = s.replace(o, "fin(controls.minAzimuthAngle, theta - Math.PI / 2)")
a = s.index("<script>const DATA = ") + len("<script>const DATA = "); b = s.index(";</script>", a)
d = json.loads(s[a:b])
assert "FILL THE HOLES (the user's request" in d["neonSystem"], "run apply_fill_holes.py first"
if "ROUND 4: BAKE, EXPORT AND THE THREE.JS SCENE" in d["neonSystem"]:
    print(page.name, "already in round 4")
else:
    old = d["neonSystem"]; d["neonSystem"] = old.rstrip("\n") + NEON.replace("{SEA}", sea)
    D = d["director"]; assert old.strip() in D; D = D.replace(old.strip(), d["neonSystem"].strip())
    def swap(D, head, new):
        assert D.count(head) == 1, head
        i = D.index(head); j = D.index("\n# ", i + 1) + 1
        return D[:i] + new + D[j:]
    D = swap(D, "# This run: round 3", RUN)
    D = swap(D, "# How a turn works\n", HOW)
    D = swap(D, "# Order of work\n", ORDER)
    h = "# Judging a turn"; assert D.count(h) == 1; D = D.replace(h, WRITE_ADD + "\n" + h)
    o = '"file": "blender/<name>.py",'; assert D.count(o) == 1
    D = D.replace(o, '"file": "blender/<name>.py" or "scene/src/<name>.js",')
    d["director"] = D; d["critic"] = CRITIC
out = s[:a] + json.dumps(d, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + s[b:]
page.write_text(out, encoding="utf-8")
print(page.name, "round 4 (three.js) applied:", len(out) // 1024, "KB")
