"""Switch the director brief to phase 2 (the user approved the Blender look): fix the left edge, bake, export, three.js.
Usage: python3 apply_phase2.py <director_blender.md | lighthouse-blender-studio.html> ...   Safe to run twice."""
import json, pathlib, re, sys

PHASE2 = """# This run: phase 2, approved by the user
The user looked at the Blender scene from the first run and approved it, with one fix. Baking the projected pictures into textures is explicitly allowed. The Blender files under FILES are that approved state: do not rebuild or restyle them. Do these in order:
A. Left edge, first and only Blender fix. In the `PhotoCam` render the leftmost strip of the frame (about 8% of the 1280 x 720 frame, left of where the photo ends) is a blurred smear, and the join with the photo shows as a vertical band. The user checked the source: `reference/expanded.jpg` is sharp and correct there (Image of it is among your inputs: left of the photo's footprint it shows heath and grass in the foreground, low rock ledges, then calm sea and a far low shore under the sky). So the fault is in the scene, not in the picture. Target: every part of the frame outside the photo's footprint must look exactly like `reference/expanded.jpg` at the matching place given by the projection formula, at full sharpness, with no blur filter, no downscaled copy and no smeared or mirrored texture; the cross-fade to the photo is a narrow band (about 2% of the frame) placed just inside the photo's footprint. Likely causes to have Neon check and report in the log before changing anything: (1) the relief mesh's outer border is mirrored padding, not real surface, so geometry beyond the photo's footprint is fake and may stretch the projection: there the ground should be simple, smooth geometry (continue the slope, sea plane at z = 0 behind it, far shore on the backdrop) carrying the widened picture; (2) a blur, a low-resolution image or wide blend applied to the widened picture; (3) wrong UVs outside 0..1 being clamped, which repeats the photo's edge pixels sideways. Ask for the print of which of these was found. One to three turns; accept when the left strip of the `PhotoCam` render matches the widened picture and the join cannot be found, and `OrbitLeftCam` shows no smear there either.
B. Then steps 6 to 9 below: `blender/export.py` (bake and export), `scene/src/main.js`, subtle life, final review. Do not go back to reshaping the Blender scene unless a baked or three.js view shows a defect that can only be fixed there.
Known and accepted for now: a thin pale outline along the rock skyline against the sky. Leave it unless a turn is left over at the end; if so, one attempt.
The computer running Blender has 8 GB of memory: one 4096 atlas plus one 2048 sky texture is the ceiling, and bake one object group at a time.

"""

def patch(d):
    if "# This run: phase 2" in d:
        return d, False
    d = re.sub(r"# This run stops at Blender\n.*?\n\n(?=# Order of work\n)", lambda m: PHASE2, d, count=1, flags=re.S)
    d = re.sub(r"   End of this run: use action \"review\".*?\n--- later run, only after the user's approval ---\n", "", d, count=1, flags=re.S)
    assert "# This run: phase 2" in d and "later run, only after" not in d and "stops at Blender" not in d
    return d, True

for arg in sys.argv[1:]:
    p = pathlib.Path(arg); s = p.read_text(encoding="utf-8")
    if p.suffix == ".md":
        d, ch = patch(s); out = d
    else:
        a = s.index("<script>const DATA = ") + len("<script>const DATA = "); b = s.index(";</script>", a)
        data = json.loads(s[a:b]); data["director"], ch = patch(data["director"])
        out = s[:a] + json.dumps(data, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + s[b:]
    if ch:
        p.write_text(out, encoding="utf-8")
    print(p.name, "updated to phase 2" if ch else "already phase 2")
