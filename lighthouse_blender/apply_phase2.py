"""Switch the director brief to phase 2 (the user approved the Blender look): fix the left edge, bake, export, three.js.
Usage: python3 apply_phase2.py <director_blender.md | lighthouse-blender-studio.html> ...   Safe to run twice."""
import json, pathlib, re, sys

PHASE2 = """# This run: phase 2, approved by the user
The user looked at the Blender scene from the first run and approved it, with one fix. Baking the projected pictures into textures is explicitly allowed. The Blender files under FILES are that approved state: do not rebuild or restyle them. Do these in order:
A. Left edge, first and only Blender fix: at the left of the frame there is a visibly blurred vertical strip where the photo's footprint ends and the widened picture takes over (about the leftmost 8% of the 1280 x 720 frame, on the rock and the grass). Make that area as sharp as its surroundings and the transition invisible, in the `PhotoCam` and `OrbitLeftCam` views. One or two turns; accept when the strip no longer stands out.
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
