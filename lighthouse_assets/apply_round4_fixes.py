"""Round 4, second pass: faults measured in the user's exported scene (black normal map, 8,000 UV islands using 11%
of the atlas, dark albedo), and the realism list the user asked for (sea, waterline, cracks, lighthouse).
Run after apply_threejs.py.   Usage: python3 apply_round4_fixes.py <lighthouse-assets-studio.html>   Safe to run twice."""
import json, pathlib, sys

NEON = """
- ROUND 4, SECOND PASS: MEASURED FAULTS AND REALISM (the user orbited the live scene and asked for realism first, likeness to the photograph second. The exported file was then measured outside the studio. These points override earlier ones where they disagree.)
  In `blender/export.py`:
  F1. THE NORMAL MAP IN THE EXPORTED FILE IS COMPLETELY BLACK (every pixel 0,0,0), so three.js lit the rock with broken normals: that is what made it dark, leathery and covered in pale sawtooth patches. A tangent-space normal map must average about (128, 128, 255). After baking, read the image's pixels and print its mean colour; if the mean blue is below 200 or the mean red or green is outside 110 to 146, the bake failed: print "NORMAL BAKE FAILED" and export the material WITHOUT a normal texture rather than with a wrong one. Usual causes: the image was not the active selected Image Texture node of the material on the object being baked; the image was saved or packed before the bake finished; it was created without a float or with alpha and saved empty; the object had no UVs at bake time; the bake type or `normal_space` was wrong. Create it filled with (0.5, 0.5, 1.0), bake 'NORMAL' in 'TANGENT' space with the mesh's own UV map and tangents, then `image.pack()` before export, and save it as PNG.
  F2. THE UV LAYOUT IS FAR TOO FRAGMENTED: 8,004 islands that fill only 11 percent of the 4096 atlas, about 10 pixels per metre on a rock of 17,000 square metres. Replace the unwrap: at most about 300 islands filling at least 55 percent of the atlas (print both numbers and the mean pixels per metre; expect about 25 to 30). A way that works on a closed terrain-like solid: split the faces into a few large charts by normal direction (up-facing: project from above; then front, back, left, right by the dominant horizontal axis of the normal), mark seams only between those groups, unwrap each group by projection along its axis or with `bpy.ops.uv.unwrap` (angle based), then `bpy.ops.uv.average_islands_scale()` and `bpy.ops.uv.pack_islands(margin=0.002)`. Loose boulders and blocks: one or two islands each. If Smart UV Project is kept, use an angle limit of 80 to 89 degrees. Bake margin 16 px so seams do not show.
  F3. THE BAKED COLOUR IS TOO DARK: its mean over the islands is about #54494A; the intended average is about #9A8F82, with lit dome tops near #B9AEA0. Print the mean colour of the baked pixels inside islands and, if it is darker than #8A8076, scale the image (in linear light) so the mean reaches about #9A8F82, keeping the cracks dark. Check that only the colour pass is baked (no direct, no indirect light).
  F4. Print at the end, on one line each: islands, atlas fill percent, pixels per metre, colour mean, normal mean, file size.
  In the three.js modules:
  G1. Until the log shows a correct normal mean, the scene must not use the normal map: in the loader, test the normal texture (draw it to a small canvas and read its mean) and set `material.normalMap = null` when the mean blue is below 200.
  G2. Sea, the weakest part now. Seen from above or close it is a smeared noise pattern with no wave shapes. Keep the approved colours and the distant look in the opening view, and add what close and high views need: a normal built from several directional wave trains (Gerstner-style or summed sines, wavelengths from about 1.5 m to 40 m, travelling mainly from the open sea toward the island, each moving at its own phase speed) evaluated analytically in the fragment shader from the world position; shading from that normal: Fresnel reflection of `lhSky` in the reflected direction, a dark blue-grey body colour seen when looking down, and a sun path (a broad soft glitter toward the sun's azimuth, strongest at grazing angles). Fine ripples fade with distance so the far sea does not shimmer or alias (scale detail by distance times pixel footprint). No horizontal streak blur and no visible repeating pattern from the high view.
  G3. Waterline. The foam along the rock is drawn in blocks. Make it a soft, irregular, thin line that moves in and out with the swell: compute it from the fragment's height above the animated water level at that x, z (use the same wave function as the sea), not from coarse noise cells; fade it by slope so it gathers on shelving rock and thins on steep faces. Wet band: darker and glossier rock up to about 1 m above the water, ragged upper edge. The loose rocks at the shore must not read as black cut-outs: they receive sky fill like the rest.
  G4. Light balance for realism, not only likeness: lit granite should be pale warm grey, not orange-brown. Sun about #FFD9B8 with moderate strength, hemisphere fill strong enough that shadowed rock keeps visible texture (shadow to light about 1 to 2.5), tone mapping that does not crush the darks. Soften the shadow edge (larger PCF radius or VSM) so the lighthouse's shadow is not a hard cut-out, and remove banding or rings on lit faces (shadow bias and normal bias tuned to the island's size).
  G5. Close-up surface: add a fine tiling grain to the rock in the shader (triplanar procedural noise at about 5 cm and 30 cm, affecting colour by a few percent and the normal slightly) so the rock does not turn to blur when the camera is near. Cracks: where the baked colour is much darker than its neighbourhood, treat it as a groove: darken a little more and tilt the normal across it, so a crack catches light on one edge.
  G6. Lighthouse and people: give the plain-coloured lighthouse some life in the shader: a faint vertical weathering gradient and soft grime under the gallery and at the base, slightly glossy dark windows that reflect the sky, an ambient-occlusion-like darkening where the tower meets the rock, and make sure it both casts and receives shadows. Keep the people dark and matte.
"""

DIRECTOR = """# Round 4, second pass: measured faults, then realism (from the user)
The user orbited the live scene and sent close-ups: "point out what could be corrected, focusing more on realism than just appearing like the picture". Their exported scene was then measured outside the studio. Facts, not opinions:
- The normal map inside `lighthouse.glb` is completely black. With it switched off, the rock at once became pale, evenly lit and free of the sawtooth patches. This single fault caused the dark leathery rock and the pale jagged patches.
- The rock's UV layout has 8,004 islands using 11 percent of the atlas: about 10 pixels per metre. That is why the rock is blurred up close and why seams show as dotted lines.
- The baked colour averages about #54494A, much darker than the pale granite intended.
From now on REALISM COMES FIRST: a scene that looks like a real place from every angle, in the photograph's light and mood, matters more than matching the photograph pixel for pixel. The opening view still starts at the photograph's camera.
Order (Neon's system prompt holds the details as F1 to F4 and G1 to G6):
1. `scene/src/main.js` (or the module that loads the model): stop using the normal map when it is invalid (G1). One turn; the rock should immediately look pale and clean. Accept on that.
2. `blender/export.py`: the UV layout (F2), then the normal bake with its self-check (F1), the colour level (F3), the printed numbers (F4). Read the numbers in the log: islands at most about 300, atlas fill at least 55 percent, about 25 pixels per metre or more, normal mean near (128, 128, 255), colour mean near #9A8F82. Do not accept an export turn whose log lacks these numbers or shows "NORMAL BAKE FAILED" twice running; in that case keep the colour-only export and go on.
3. Sea (G2): judge it from the "high" and "low" orbit views and the motion frames, not only the default view. It must show wave shapes, sky reflection and a sun path, and no smeared noise.
4. Waterline (G3), light balance and shadows (G4), close-up grain and cracks (G5), lighthouse (G6).
5. Final review with all orbit views, then "done".
When you judge, ask of every view: would this pass as a photograph of a real place? Name the thing that most gives it away as computer-made and make that the next turn.

"""

page = pathlib.Path(sys.argv[1]); s = page.read_text(encoding="utf-8")
a = s.index("<script>const DATA = ") + len("<script>const DATA = "); b = s.index(";</script>", a)
d = json.loads(s[a:b])
assert "ROUND 4: BAKE, EXPORT AND THE THREE.JS SCENE" in d["neonSystem"], "run apply_threejs.py first"
if "ROUND 4, SECOND PASS: MEASURED FAULTS" in d["neonSystem"]:
    print(page.name, "already has the second pass"); sys.exit(0)
old = d["neonSystem"]; d["neonSystem"] = old.rstrip("\n") + NEON
assert old.strip() in d["director"]; d["director"] = d["director"].replace(old.strip(), d["neonSystem"].strip())
assert d["director"].count("# How a turn works\n") == 1
d["director"] = d["director"].replace("# How a turn works\n", DIRECTOR + "# How a turn works\n")
o = "A. Default view: could it be mistaken for the photograph?"
assert d["critic"].count(o) == 1
d["critic"] = d["critic"].replace(o, "Realism comes first: in every view, ask whether it would pass as a photograph of a real place, and name what most gives it away as computer-made; likeness to the reference photograph comes second.\n" + o)
out = s[:a] + json.dumps(d, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + s[b:]
page.write_text(out, encoding="utf-8")
print(page.name, "round 4 second pass applied")
