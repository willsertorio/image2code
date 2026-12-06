"""Round 3, second pass (the user saw the first textured render: smooth painted clay). Two changes the user chose:
1. material and light: procedural crack network, larger texture scale, stronger bump, less fill light;
2. the photograph's own crack lines, as a mask only (reference/crack_mask.png, made by reference/make_crack_mask.py),
   projected from PhotoCam onto the surfaces that camera really sees. Run after apply_no_sky_sea.py.
Usage: python3 apply_cracks.py <lighthouse-assets-studio.html> <crack_mask.png>   Safe to run twice."""
import base64, json, pathlib, sys

NEON = """
- ROUND 3, SECOND PASS (the user saw the textured render: the colour is roughly right but the rock reads as smooth painted clay with a few thin black lines. The photograph's rock is densely fractured, a crack every metre or two, with strong light and shadow. Geometry stays frozen. All of this goes into `blender/rock_material.py`, except the light, which is in `build.py`.)
  A. Procedural cracks, everywhere on the rock, in world space so they never stretch. Build a crack mask from Voronoi 'Distance to Edge' (thin lines where the distance is near zero) at three sizes at once: cells about 6 to 10 m (main joints), about 2 to 3 m (secondary), about 0.6 to 1 m (fine, faint). Before the Voronoi, warp the coordinates with low-frequency noise and stretch them unequally per axis (for example scale 1 : 0.45 : 0.7, each size rotated differently) so cells become long irregular slabs, not honeycomb; break the lines up with a noise mask so many stop short and large patches of dome have none. Line width about 4 to 10 cm for main joints, thinner for the rest, soft-edged. The mask does two things: darkens the albedo toward #3A332D (main joints nearly fully, fine ones 30 to 50 percent), and lowers the height fed to the Bump node so cracks read as grooves (use a second Bump with distance about 0.3 m for the main joints). The few modelled joints already in the geometry stay; do not draw black lines along them any more than the rest: the existing hard black strokes must go.
  B. The photograph's own cracks, as a MASK ONLY. `reference/crack_mask.png` in the inputs folder (1920 x 1280, Non-Color, white = crack line, black = nothing) was traced from the photograph and is aligned with it pixel for pixel. It contains no colour and no lighting. Project it from `PhotoCam` onto the rock and use it exactly like the procedural mask (darken and groove). This is the single allowed use of the photograph on the rock; the photograph's colours are still never projected.
     - Projection in nodes: Texture Coordinate node with `object = PhotoCam`, output 'Object' gives the point in camera space (x right, y up, camera looks along -z). With t = tan(11 degrees) = 0.19438: u = 0.5 + x / (-z) / (2 * t * 1.5), v = 0.5 + y / (-z) / (2 * t). (The photo is 3:2 and fills the frame height; 1.5 is its aspect.) Feed (u, v, 0) to the Image Texture as vector, extension 'CLIP', interpolation 'Cubic'. Zero the mask where z >= 0 or u, v fall outside 0..1.
     - Use it only where PhotoCam really sees the surface. Compute once in Python a float vertex attribute `photo_vis` on every rock object (adding an attribute does not change geometry): 1 where a ray from PhotoCam's position to the vertex hits the rock first within 0.3 m of that vertex (BVH tree of all rock objects together, in world space) AND the surface faces the camera (dot of the normal with the direction to the camera above 0.25, ramped to full at 0.5); 0 elsewhere. Read it in the material with an Attribute node, and multiply the projected mask by it. Print the share of rock vertices with photo_vis > 0.5.
     - Where the photo mask is used (photo_vis near 1), fade the procedural MAIN and SECONDARY cracks down to about 30 percent so the two networks do not fight; keep the fine ones. Where photo_vis is 0, the procedural cracks carry everything, so the back looks like the front.
  C. Make the surface readable from 100 m. The stone textures are now too small to see: use the main texture at about 12 to 16 m and 45 to 60 m per tile (plus one small copy at about 3 m for close views, low weight), and raise its contrast so its light and dark blotches are visible in the Photo view. Bump from the height images: strength about 0.8 to 1.0, distance about 0.25 m at the large size. Add the large light and dark patches (20 to 40 m, value difference about 25 percent) if they are not visible yet.
  D. Light, in `build.py`: the fill is too strong and flattens the rock. Lower the world strength to about 0.25 (keep its plain neutral colour; set film or world so the background still renders as plain mid grey, for example a Light Path 'Is Camera Ray' mix that shows #9A9DA3 to the camera and lights with the dim value). Sun: strength about 5, elevation about 10 degrees, angle 2 degrees, still from the photograph's left. The lit faces should be about three times brighter than the shadowed ones, as in the photo.
  E. Print, as before, triangle count and bounding box before and after (equal), plus the photo_vis share.
"""

DIRECTOR = """# Round 3, second pass: cracks and contrast (the user's choice after seeing the first textured render)
The user compared the Photo view with the photograph: "not there yet". The colour is close; the rock looks like smooth painted clay with a few thin black strokes, while the photograph's rock is densely fractured and strongly lit. Offered three ways forward, the user chose two and declined the third (more real joints in the geometry): GEOMETRY STAYS FROZEN.
What was added to Neon's system prompt, in the order to ask for it, one per turn:
1. Light (`build.py`): much less fill, stronger lower sun, plain background kept. Check: lit faces about three times brighter than shadowed ones.
2. Texture scale and contrast (`rock_material.py`): blotches and grain visible in the Photo view.
3. Procedural crack network at three sizes, irregular, darkening and grooving the surface; the old hard black strokes removed. Check in all four views: no honeycomb, no regular grid, no cracks of even spacing, large calm areas left on the dome tops.
4. The photograph's own crack lines: a new input, `reference/crack_mask.png`, traced from the photograph (lines only, no colour, no light), projected from PhotoCam and limited by a per-vertex visibility attribute to the surfaces that camera really sees. This is the one allowed use of the photograph on the rock. Check: in the overlay the dark lines of the model lie on the photograph's cracks (the curved joints on the dome under the lighthouse, the long diagonal cracks of the mid slope, the horizontal cracks of the big left boulder); in the Left side, Behind and High views there are NO long streaks or smears from this mask. If there are, the visibility attribute or the facing fade is wrong: have it fixed, do not accept.
5. Then the remaining items of the order of work (waterline band, stains, grass) if not yet done.
Judge the Photo view by squinting at both pictures: same density of dark lines, same contrast, same grain. Critics will now mention cracks; that is wanted.

"""

page = pathlib.Path(sys.argv[1]); s = page.read_text(encoding="utf-8")
a = s.index("<script>const DATA = ") + len("<script>const DATA = "); b = s.index(";</script>", a)
d = json.loads(s[a:b])
assert "NO SKY, NO SEA in this round" in d["neonSystem"], "run apply_no_sky_sea.py first"
d["blenderInputs"]["reference/crack_mask.png"] = base64.b64encode(pathlib.Path(sys.argv[2]).read_bytes()).decode()
if "ROUND 3, SECOND PASS" in d["neonSystem"]:
    print(page.name, "already has the second pass (mask refreshed)")
else:
    old = d["neonSystem"]; d["neonSystem"] = old.rstrip("\n") + NEON
    assert old.strip() in d["director"]; d["director"] = d["director"].replace(old.strip(), d["neonSystem"].strip())
    assert d["director"].count("# How a turn works\n") == 1
    d["director"] = d["director"].replace("# How a turn works\n", DIRECTOR + "# How a turn works\n")
    o = "Judge the rock's colour, tone and surface only."
    assert d["critic"].count(o) == 1
    d["critic"] = d["critic"].replace(o, o + " Cracks count as surface: compare how many dark crack lines the rock has, how they run, and how strong the contrast between lit and shadowed faces is.")
out = s[:a] + json.dumps(d, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + s[b:]
page.write_text(out, encoding="utf-8")
print(page.name, "second pass applied")
