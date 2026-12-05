"""Phase 4: three.js adjustments after the user's review of the live scene.
Usage: python3 apply_phase4.py <director_blender.md | lighthouse-blender-studio.html> ...   Safe to run twice."""
import json, pathlib, re, sys

NEW = """# This run: three.js adjustments from the user's review
The user reviewed the three.js scene. The baked rocks, lighthouse and people stay; the work is in `scene/src`, with one allowed return to `blender/export.py` (point 4). Five things to fix, in this order. Where steps 6 to 9 below or your earlier notes disagree with this section, this section wins.

1. The opening view must be the photograph's view exactly: same position, same depth, same framing. Camera at three.js (-14, 4, 106), looking at (-14, 12, 0), fov 22, with `camera.up = (0, 1, 0)`. CORRECTION to the previous brief: the tilted TRUE_UP = (0, 0.9979, 0.0647) is withdrawn. It was derived from a sea horizon that exists only in the widened picture; the user has now ruled that the reference photograph decides, and in the photograph NO sea and NO horizon are visible behind the rocks or behind the lighthouse in the opening view: the sky comes straight down to the rock skyline everywhere. Remove TRUE_UP from every module. Accept this point when, in the overlay, the lighthouse, the skyline and the foreground boulders coincide with the photo and nothing but sky shows above the rocks.
2. Sea: one level plane, normal (0, 1, 0). From the opening camera its horizon then falls at about y = 501 px of 720, behind the rock, so the only water in the opening view is at the bottom right (rubric C-06: inside the rightmost 45% and the bottom 25% of the frame). Its height is one constant, tuned so the waterline meets the foreground rock where the photo's does. From the "high", "left" and "right" orbit views some sea may appear beyond the rocks: there the horizon must be one straight level line and the sea must fill everything below it down to the rock, as before. Keep the far-shore strip on that horizon; it is hidden in the opening view and that is correct.
   The water itself must be more realistic and darker. Measured on the photo at the bottom right, the water is dark: mostly #231D1B to #444044 with highlights up to about #696165 (cool grey with a little mauve from the sky) and near-black in the troughs. The current water is a pale milky grey with a mirrored block in it: too bright, too flat, and the mirror image is wrong. Wanted: a dark, slightly glossy evening sea with small slow ripples, sky reflection only at glancing angles, soft irregular foam and a slow wash where it meets the rock, no mirror copies of rocks. Movement stays gentle.
   The black line: along the foot of the rocks at the waterline there is a hard, straight black band (the baked underside and skirt of the rock mesh). The water must cover it: raise the water level or the foam and wash zone until the band is under water or behind foam along the whole shoreline, and let the rock just above the water go darker and wetter in a soft irregular band, as in the photo, instead of ending in a line.
3. Sky colour identical to the photo. Measured on the photo (frame x from the left, y from the top, at 1280 x 720):
   y 3%:  x 10% #A7A1AB, x 29% #AEA8B3, x 50% #B5B0B7, x 60% #B7B2B8, x 80% #BEB5B7, x 90% #C1B7B6
   y 15%: x 10% #B0A6A9, x 29% #B6ADB0, x 50% #BDB4B4, x 60% #C1B7B6, x 80% #C6BBB4, x 90% #C9BCB2
   y 30%: x 10% #BCA99E, x 29% #C2B1A5, x 50% #C9B8A8, x 60% #CEBDAC, x 80% #D5C0A9, x 90% #D7C0A7
   y 42%: x 10% #CCA98F, x 29% #D2B296, x 50% #DABB9C, x 60% #E0C0A1, x 80% #E3C39E, x 90% #E4C39C
   y 52%: x 10% #D5A886, x 29% #DBAF89, x 50% #E0B88F, x 90% #EEC38A
   Have Neon fit the sky shader to these 29 samples (a smooth function of view direction: vertical gradient plus a warm lobe toward the lower right), print the largest remaining difference per channel, and get it under 4 of 255 at every sample. The earlier colour hints (#F5C078 and so on) were wrong: drop them. These values are display sRGB; make sure the shader's output is not converted twice.
4. "Cut-out" look of the lighthouse and of some rocks. Causes to fix, in this order: (a) hard aliased silhouettes: render with antialiasing (MSAA on the renderer, or a post antialiasing pass if a composer is used), mipmaps and anisotropic filtering on the baked textures; (b) a pale or dark fringe along silhouettes where baked edge pixels carry old sky: once the sky matches the photo (point 3) most of it vanishes in the opening view; what remains is removed by a thin edge treatment, not by blurring the object; (c) the lighthouse is blurrier than the rock around it and has a different light: if its texture resolution is the cause, ONE turn on `blender/export.py` is allowed to give the lighthouse and the people their own 2048 texture at higher texel density, changing nothing else; (d) a very light common atmosphere (a faint warm haze by distance, the same on rock and lighthouse) so the parts sit in one light. No outlines, no glow around objects.
5. Final review with the orbit views, then "done".
Critics: for points 1 and 3 use critics_piece "opening view against the photo: framing, sky colour, nothing but sky above the rocks"; for 2 "water" (they get the motion frames) and "orbit: sea and horizon"; for 4 "edges of lighthouse and rocks against the sky".

"""

def patch(d):
    if "# This run: three.js adjustments from the user's review" in d:
        return d, False
    d2 = re.sub(r"# This run: export the solid parts, build sky and sea live in three\.js\n.*?\n\n(?=# Order of work\n)", lambda m: NEW, d, count=1, flags=re.S)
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
    print(p.name, "updated to phase 4" if ch else "already phase 4")
