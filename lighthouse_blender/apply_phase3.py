"""Phase 3: the user approved rocks and lighthouse; sky and sea are rebuilt live in three.js.
Usage: python3 apply_phase3.py <director_blender.md | lighthouse-blender-studio.html> ...   Safe to run twice."""
import json, pathlib, re, sys

NEW = """# This run: export the solid parts, build sky and sea live in three.js
The user looked at the four Blender renders. Verdict: the rocks, the lighthouse and the people are good and are approved; do not reshape or retexture them. The sky and the sea are rejected: as projected pictures they are a painted wall (from `HighCam` the sea is a flat grey sheet with a mountain-shaped top edge, and the horizon is not a line). They are to be rebuilt in three.js with maths and physics, not pictures. Where steps 6 to 9 below disagree with this section, this section wins.

The tilt you must know about (measured, do not re-derive): in the opening view the sea horizon is at y = 380 px of 720 (from the widened picture, which the user approved). With the calibrated camera (three.js position (-14, 4, 106), target (-14, 12, 0), fov 22) a level plane's horizon would be at y = 501 px, hidden behind the rock. So the scene's real "up" is not the world Y axis: it is tilted by 3.71 degrees toward the camera. In three.js coordinates: TRUE_UP = (0, 0.9979, 0.0647). Everything about sky and sea uses TRUE_UP instead of (0, 1, 0):
- The sea is ONE infinite-looking plane whose normal is TRUE_UP. Its horizon is then at y = 380 px in the opening view automatically, from every camera position a straight, level, unbroken line. Fix its height with one number: the plane passes through the point where the photo shows the waterline against the foreground rock at the bottom right of the frame (about x 86%, y 93%); have Neon expose that offset as one constant and tune it until the water meets the rock where the photo's water does.
- `camera.up` is set to TRUE_UP before `OrbitControls` is created (OrbitControls orbits around `camera.up`), and the camera then looks at the target. This leaves the opening view unchanged and keeps the horizon level while orbiting.
- The sky's gradient is a function of elevation above the TRUE_UP horizon.

Work, in order:
1. `blender/export.py`: export ONLY the solid parts: rock, ground, boulders, lighthouse with annex, railing and people. Leave out every sky, backdrop, sea and far-shore object (ask Neon to print the name of every exported and every skipped object). Bake as before (Emission colour, one 4096 atlas, 8 GB of memory: one object group at a time), GLB with embedded images to `lighthouse.glb`, which the page sees as `assets/baked/lighthouse.glb`. The mesh must not end in mid-air where the old sea was: wherever rock meets water, its lower edge has to continue below the sea plane (extend or keep skirts going down), so no gap opens under the rocks from any allowed camera.
   Also export `farshore.png`: the far shore on the left (the low dark land on the horizon between about cx = 0.00 and 0.15 in the widened picture, about 12 px tall), cut out with a transparent background, to be shown in three.js as a thin strip standing on the horizon. The user asked to keep it.
2. `scene/src/main.js`: renderer (no tone mapping, sRGB output), camera as calibrated with `camera.up = TRUE_UP`, far plane 60000, OrbitControls (no pan, distance fixed within 5%, azimuth within 12 degrees each side of the opening view, polar from the opening angle to 6 degrees higher, never lower), loads the GLB with unlit materials, calls the sky and water modules, the scene contract. Accept when the rocks and lighthouse in the default view match the Blender `PhotoCam` render.
3. `scene/src/sky.js`: a large dome or full-screen background with a shader, no texture. Colours sampled from the photo: warm golden peach at the horizon toward the lower right (around #F5C078 at the horizon right, #F2B88E at the horizon left), rising through pale peach-pink to a cooler, darker lavender grey overhead and to the upper left (around #B9B2BE at the top). A soft, wide glow around the sun direction, which is low and to the right, just outside the frame. Smooth: no banding (add a little dither), no visible dome edge, no seam. It must agree with the photo's sky in the opening view to the point that the overlay shows no difference in the sky.
4. `scene/src/water.js`: the sea plane described above, drawn to the horizon (a very large disc or a screen-space ray-plane intersection), with a physically based water shader: gently moving waves from summed directional waves or scrolling normal maps generated in code, with amplitude and detail fading with distance so the far sea is calm and the horizon stays a perfect line; Fresnel reflection of the same sky function (so the sea near the horizon takes the horizon's colour and the join of sea and sky is soft and exact); a broad dim sun glitter path toward the lower right; darker, slightly green-grey water close to the rocks at the bottom right, with soft foam and a slow wash where water meets rock. The user asked for GENTLE movement: slow, small waves, a calm evening sea; nothing choppy, no fast scrolling. Slight distance haze so the horizon is soft but straight.
   Then the far shore strip from `assets/baked/farshore.png`, far away on the left, sitting on the horizon line, slightly hazed.
5. Views that must be perfect, the user's words: "be careful on the high cam, the sea and horizon should be perfect". Check the orbit view "high" (and "left", "right") every water or sky turn: the horizon is one straight level line across the whole frame, the sea fills everything below it down to the rocks with no wall, no edge, no gap, no patch of background colour, and no part of the sky function shows below the horizon. Use critics_piece "orbit: sea and horizon" so the critics get the orbit views.
6. Final review of the rubric with all orbit views, then "done".
Known and accepted: a thin pale outline along the rock skyline, and small stepped edges on some rock ridges in the high view. Try one fix at the end only if turns are left.

"""

def patch(d):
    if "# This run: export the solid parts" in d:
        return d, False
    d2 = re.sub(r"# This run: fix the left side in Blender, then stop\n.*?\n\n(?=# Order of work\n)", lambda m: NEW, d, count=1, flags=re.S)
    assert d2 != d
    return d2, True

for arg in sys.argv[1:]:
    p = pathlib.Path(arg); s = p.read_text(encoding="utf-8")
    if p.suffix != ".html":
        out, ch = patch(s)
    else:
        a = s.index("<script>const DATA = ") + len("<script>const DATA = "); b = s.index(";</script>", a)
        data = json.loads(s[a:b]); data["director"], ch = patch(data["director"])
        out = s[:a] + json.dumps(data, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + s[b:]
    if ch:
        p.write_text(out, encoding="utf-8")
    print(p.name, "updated to phase 3" if ch else "already phase 3")
