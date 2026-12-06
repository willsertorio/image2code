"""Round 3 of the assets studio: the user approved the grey rock shapes; now colour and texture, geometry frozen.
Adds three CC0 rock texture sets from Poly Haven (rock_boulder_dry, rock_01, seaside_rock: colour + height) to the
inputs and rewrites the run section, the order of work and the critic brief. Run after apply_island.py.
Usage: python3 apply_textures.py <lighthouse-assets-studio.html> <folder with the six texture jpgs>   Safe to run twice."""
import base64, json, pathlib, sys

TEX = ["rock_boulder_dry_diff_2k.jpg", "rock_boulder_dry_disp_2k.jpg", "rock_01_diff_1k.jpg", "rock_01_disp_1k.jpg",
       "seaside_rock_diff_1k.jpg", "seaside_rock_disp_1k.jpg"]

RUN = """# This run: round 3, colour and texture on the approved grey rock (geometry frozen)
The user looked at the grey island and approved it: "good, now let's add the textures on blender". This round gives the rock its material. Everything in this brief about building, fitting, recipes and corrections of the rock SHAPE (the sections on round 2, the rock recipes, the correction, the island) is history: read it to know what the model is, do not act on it.
Rules of this round:
1. GEOMETRY IS FROZEN. `blender/rocks.py`, `blender/rock_tools.py`, `blender/rock_joints.py`, the kept asset files and every other existing module are not edited, not even "slightly". If a render shows a shape problem, write it in your notes for the user and go on. A turn that changes the triangle count or the bounding box of the rock is rejected.
2. Only two files are written this round: a NEW file `blender/rock_material.py` (the material, nearly all the work) and `blender/build.py` (once or twice: to call the material, and to replace the clay world and light by the photograph's light).
3. The user's choice of sources: the photograph for colours, and free scanned rock textures for the surface. Three texture sets from Poly Haven (CC0) are in the inputs folder, colour and height for each; see Neon's system prompt for the files. The photograph is NOT projected onto the rock: that was run 4's failure (smeared and stretched from every other angle). It is the colour reference only.
4. The target: from PhotoCam the textured island should be mistakable for the photograph's rock in colour, tone and surface; from the left, behind and high views it must look like the same granite, with no visible tiling, no stretching, no seams, no change of character between the front and the back.
What the photograph shows, to hold Neon to:
- Pale granite, warm grey-beige where lit, with large soft patches of lighter and darker tone, rusty and ochre staining running down some faces, and fine speckle. It is lit by a low warm sun from the left: the orange is the LIGHT, not the rock. The rock's own colour stays a pale neutral-warm grey; the light and the sky supply the sunset.
- Joints and crevices are darker than the faces around them (dirt, shadow, lichen).
- A dark band along the waterline, almost black-brown, a metre or two high, with an uneven upper edge; the loose blocks in the water are mostly dark.
- Patches of dry brownish grass and low plants in the hollows and along the left ridge near the skyline: colour only, soft-edged, small.
- The tops of the domes are smoother and lighter; steep faces carry more streaks.

"""

ORDER = """# Order of work
1. `blender/build.py` (one turn): after the rock is built, call `rock_material.apply(...)` on the rock objects through a lazy import that falls back to the grey clay if the module is missing or fails (print the error); replace the clay world and sun by the photograph's light as the system prompt describes; keep the four cameras, the sea plane, the kept assets and all placement exactly as they are. First check: the grey island under the new light already has the photograph's direction of light (lit left faces, shadows falling to the right) and the sky has the photograph's gradient.
2. `blender/rock_material.py`, one main change per turn, in this order: (a) base granite: the main texture set, box-projected in world metres at two scales and broken up so no repeat is visible from any of the four cameras, colour-corrected to the photograph's pale granite; (b) large-scale variation: soft light and dark patches tens of metres across, smoother lighter dome tops, streaks down steep faces; (c) dark joints and crevices, from the geometry itself; (d) the dark waterline band and dark loose blocks at the water; (e) rust and ochre stains, sparse; (f) the dry grass patches in hollows and on the left ridge, colour only; (g) bump from the height images, tuned so the surface reads as coarse granite at PhotoCam distance without looking like noise.
3. Checks every turn, in this order: the Photo view against the photograph (overall tone and colour of the lit rock, of the shadowed rock, of the waterline; then surface character); then Left side, Behind and High for tiling, stretching, seams, flat untextured areas and any change of character; then the log line that proves geometry is unchanged.
4. When the Photo view matches in colour and surface and the three other views hold: a final "review", then "done", with a short list of what is still weak and any shape problems you noted for the user. Do NOT bake, export or start three.js: that is the next round, after the user has looked.
Budget: about 15 turns. If after 5 turns on one sub-step the critics' main difference has not changed, move on and say so in your notes.

"""

NEON = """
- ROUND 3: COLOUR AND TEXTURE (the user approved the grey island; this replaces every earlier rule that says grey clay, no textures or no colour, and every instruction to build or change rock shape)
  1. Geometry is frozen. Do not edit `rocks.py`, `rock_tools.py`, `rock_joints.py`, the asset modules or any other existing module, and do not add modifiers, displacement, remesh, smoothing or sculpting to the rock. The only files of this round are `blender/rock_material.py` (new) and `blender/build.py`.
  2. `blender/rock_material.py` exposes `apply(objects)`: it builds ONE node material named `Granite` and assigns it to every rock object (island body, boulders, loose blocks), replacing the grey clay. The lighthouse, annex, people and handrail keep their materials. It prints the rock's total triangle count and bounding box before and after (they must be equal).
  3. Texture files, in `os.path.join(os.environ['LH_INPUTS'], 'reference', 'textures')`, all seamless square tiles from Poly Haven (CC0), colour (`_diff_`, sRGB) and height (`_disp_`, Non-Color):
     - `rock_boulder_dry_diff_2k.jpg`, `rock_boulder_dry_disp_2k.jpg`: pale weathered rock with cracks, blotches and a little ochre. The MAIN surface.
     - `rock_01_diff_1k.jpg`, `rock_01_disp_1k.jpg`: smooth even grey-brown rock. For the smooth dome tops and to calm the main texture where it is too busy.
     - `seaside_rock_diff_1k.jpg`, `seaside_rock_disp_1k.jpg`: very dark coastal rock. For the waterline band and the loose blocks in the water.
     Pack them into the .blend (`image.pack()`) so the saved file is self-contained.
  4. Mapping: the rock has no usable UVs, so use Image Texture nodes with `projection = 'BOX'` and `projection_blend` about 0.25, fed by world-space position (Texture Coordinate 'Object' on an unrotated, unscaled object, or Geometry 'Position') through a Mapping node. Tile sizes are in metres: use each texture at two sizes at once (about 5 to 8 m and about 20 to 30 m), rotate and offset the second copy, and mix the two with a low-frequency noise so no repeat can be seen from 100 m or from above. No stretching is possible with box projection; if a render shows stretching, the coordinates are wrong.
  5. Colour: this is ALBEDO. Do not paint the sunset into it. The rock's own colour is a pale neutral-warm grey (about #B9AEA0 on lit dome tops, #9A8F82 on average, #6E655C in dirty areas), fine speckle from the textures; correct the texture's hue, saturation and value toward that. Then layer, each with soft noisy masks: large light and dark patches tens of metres across; smoother, lighter dome tops (by surface normal z and height); vertical streaks on steep faces; dark joints and crevices from the geometry (Geometry node 'Pointiness' with a colour ramp, and/or an Ambient Occlusion node, `inside = False`, distance about 1.5 m); a near-black brown band (#2B2622) from sea level z = -4.6 up to about 1.5 m above it, with a ragged upper edge reaching 3 m in places, using the seaside texture; sparse rust and ochre stains (#8A5A34, low opacity); and small soft patches of dry grass colour (#7C6B45 to #5E5A3A) in hollows (low pointiness, flat normal) on the left shelf and ridge. Roughness 0.85 for dry rock, 0.35 to 0.5 in the dark wet band. No metallic, no emission, no transparency.
  6. Relief: a Bump node driven by the mixed height images (strength about 0.3 to 0.6, distance about 0.05 to 0.15 m). No material displacement output and no normal maps (they are wrong with box projection).
  7. Only Principled BSDF fed by image, noise, ramp, mix and geometry nodes, so the material can be baked to a single atlas in the next round.
  8. Light and world, in `build.py`, replacing the clay ones: the photograph's light. World: a vertical gradient by view direction, zenith #B9B4BD (grey-lilac), horizon #F2C9A2 (peach), strength about 1.0. One sun, colour #FFD2A6, strength about 3, angle about 3 degrees for soft shadows, low (about 12 degrees above the horizon), coming from the photograph's LEFT and slightly behind the camera, so left-facing rock is lit and shadows fall to the right, as in the photo. Sea plane colour #5F6B78, roughness 0.3. `view_transform = 'Standard'`. Cycles on CPU, 32 samples, denoise. Cameras, kept assets and all positions unchanged.
  9. The photograph is the colour reference only. Never project it, or any part of it, onto the rock.
"""

CRITIC = """# Critic brief: the textured rock against the photograph

You compare renders of a 3D model with the photograph it must match. You have not seen the code and must not ask for it.

The images:
- The reference photograph of a lighthouse on granite rock at sunset. Where given, a wider version of the same view: a rough guide only for what lies outside the photograph.
- Three aerial pictures of the same place, labelled "aerial reference 1" to "3": they show the rock's surface in neutral daylight and from above. Buildings, road, boardwalk and grass lawns in them are not expected in the model, and the model is an island by decision.
- Renders of the model: one from the photograph's own viewpoint (sometimes also as an overlay on the photo), one from the LEFT side, one from BEHIND, and one from high up at the front-right showing the whole island.

The piece this round: **{PIECE}**. The SHAPE of the rock is frozen and already approved: do NOT report differences of form, outline, boulder position or missing geometry. Do not report the sea's waves, clouds, or the people and lighthouse. Judge the rock's colour, tone and surface only.

Two questions:
A. From the photograph's viewpoint, could the rock's surface be mistaken for the photograph's: the colour and brightness of the lit faces, of the shadowed faces and of the waterline; the dark joints; the light and dark patches and stains; the grain of the granite at this distance; the direction and warmth of the light?
B. From the left, from behind and from above, is it the same granite everywhere, with no visible repeating pattern, no stretched or smeared texture, no seams, no flat untextured or single-colour areas, no change of character between front and back, and nothing that looks like a photograph pasted on?

Answer in this form, nothing else:

VERDICT: pass | fail
(pass = yes to both A and B)

DIFFERENCES (most visible first, at most 6):
1. Which view · where in the frame (x and y in percent) · what the photograph shows · what the model shows
...

KEEP (what already matches and must not change):
- ...

Be concrete: positions in percent of the frame, colours as plain words with a hex guess, brightness as lighter or darker by how much, sizes of patches and of grain. Do not suggest code or techniques.
"""

page = pathlib.Path(sys.argv[1]); tex = pathlib.Path(sys.argv[2]); s = page.read_text(encoding="utf-8")
a = s.index("<script>const DATA = ") + len("<script>const DATA = "); b = s.index(";</script>", a)
d = json.loads(s[a:b])
assert "ISLAND (the user's decision" in d["neonSystem"], "run apply_island.py first"
for t in TEX: d["blenderInputs"]["reference/textures/" + t] = base64.b64encode((tex / t).read_bytes()).decode()
if "ROUND 3: COLOUR AND TEXTURE" in d["neonSystem"]:
    print(page.name, "already in round 3 (textures refreshed)")
else:
    old = d["neonSystem"]; d["neonSystem"] = old.rstrip("\n") + NEON
    D = d["director"]; assert old.strip() in D; D = D.replace(old.strip(), d["neonSystem"].strip())
    def swap(D, head, new):
        assert D.count(head) == 1, head
        i = D.index(head); j = D.index("\n# ", i + 1) + 1
        return D[:i] + new + D[j:]
    D = swap(D, "# This run: round 2", RUN)
    D = swap(D, "# Order of work\n", ORDER)
    o = "4. Two fresh critics compare the renders with the photograph, for shape only. They never see code."
    assert D.count(o) == 1
    D = D.replace(o, "4. Two fresh critics compare the renders with the photograph, for colour, tone and surface only (shape is frozen). They never see code.")
    d["director"] = D; d["critic"] = CRITIC
out = s[:a] + json.dumps(d, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + s[b:]
page.write_text(out, encoding="utf-8")
print(page.name, "round 3 (textures) applied:", len(out) // 1024, "KB")
