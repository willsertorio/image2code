"""Sharpen the phase-2 instruction about the left edge, after the user confirmed the widened picture is correct there.
Usage: python3 apply_left_edge.py <apply_phase2.py | director_blender.md | lighthouse-blender-studio.html> ...   Safe to run twice."""
import json, pathlib, re, sys

NEW = ("A. Left edge, first and only Blender fix. In the `PhotoCam` render the leftmost strip of the frame (about 8% of the 1280 x 720 frame, left of where the photo ends) is a blurred smear, "
       "and the join with the photo shows as a vertical band. The user checked the source: `reference/expanded.jpg` is sharp and correct there (Image of it is among your inputs: left of the photo's footprint it shows "
       "heath and grass in the foreground, low rock ledges, then calm sea and a far low shore under the sky). So the fault is in the scene, not in the picture. Target: every part of the frame outside the photo's footprint "
       "must look exactly like `reference/expanded.jpg` at the matching place given by the projection formula, at full sharpness, with no blur filter, no downscaled copy and no smeared or mirrored texture; "
       "the cross-fade to the photo is a narrow band (about 2% of the frame) placed just inside the photo's footprint. Likely causes to have Neon check and report in the log before changing anything: "
       "(1) the relief mesh's outer border is mirrored padding, not real surface, so geometry beyond the photo's footprint is fake and may stretch the projection: there the ground should be simple, smooth geometry "
       "(continue the slope, sea plane at z = 0 behind it, far shore on the backdrop) carrying the widened picture; (2) a blur, a low-resolution image or wide blend applied to the widened picture; "
       "(3) wrong UVs outside 0..1 being clamped, which repeats the photo's edge pixels sideways. Ask for the print of which of these was found. One to three turns; accept when the left strip of the `PhotoCam` render "
       "matches the widened picture and the join cannot be found, and `OrbitLeftCam` shows no smear there either.")

def patch(d):
    if "The user checked the source" in d:
        return d, False
    d2 = re.sub(r"A\. Left edge, first and only Blender fix:.*", lambda m: NEW, d, count=1)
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
    print(p.name, "left-edge instruction updated" if ch else "already updated")
