"""The user wants the left side fixed in Blender and checked by them before any further three.js work.
Usage: python3 apply_left_gate.py <apply_phase2.py | director_blender.md | lighthouse-blender-studio.html> ...   Safe to run twice."""
import json, pathlib, re, sys

NEW = """# This run: fix the left side in Blender, then stop
The user stopped the move to three.js: the left side is not fixed. Whatever `blender/export.py` and `scene/src` files exist stay as they are and are NOT to be worked on in this run. Work only on the Blender scene's left side, then answer "done" so the user can look at it in Blender. Baking and three.js continue in a later run after the user says yes.
What is wrong now, in the `PhotoCam` render at 1280 x 720: the strip left of x = 125 px shows the widened picture's calm sea, horizon and dark far shore between y = 365 and 425 px, and they end abruptly in a soft vertical band at x = 100 to 130 px, right of which there is only the photo's sky down to the rock. It reads as a cut. The cause is a real disagreement between the two pictures, not a bug: in `reference/expanded.jpg` the sea and the far shore continue to the right behind the rocks (in that picture up to about x = 620 of 1456, which is about x = 470 px in the frame, cx = 0.37) until the rising rock hides them, while the original photo has only sky there. The user has checked the widened picture and considers its left side right. So:
- On the far backdrop (sky, sea, far shore), use `reference/expanded.jpg` for the whole left part, from the left end of the backdrop to about cx = 0.40 of the frame, so the sea, horizon line and far shore run on continuously until the foreground rock's skyline covers them. No vertical cut may cross the sea, the horizon or the shore.
- The change from the widened picture's sky to the photo's sky happens only in plain sky, above the horizon, as a wide gradual cross-fade (about cx = 0.40 to 0.55), where both are smooth gradients; match their brightness and colour if they differ so no band shows.
- The rock and the lighthouse keep the photo's projection. The rock skyline on the left must stay sharp against the new backdrop, with no pale or dark fringe.
- Outside the photo's footprint the ground keeps the widened picture at full sharpness, as it is now.
Have Neon print which object carries the backdrop on the left and the cx range of each picture after the change. Use the Blender renders for judging (`PhotoCam`, `OrbitLeftCam`, `HighCam`). Two to four turns. Accept only when no vertical join can be found anywhere on the left third of the frame. Then action "review" with critics_piece "left third of the frame: joins, sea and shore continuity, skyline edge", and then "done".
Known and accepted: a thin pale outline along the rock skyline elsewhere. The computer running Blender has 8 GB of memory.

"""

def patch(d):
    if "# This run: fix the left side in Blender, then stop" in d:
        return d, False
    d2 = re.sub(r"# This run: phase 2, approved by the user\n.*?\n\n(?=# Order of work\n)", lambda m: NEW, d, count=1, flags=re.S)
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
    print(p.name, "updated: left side first, then stop" if ch else "already updated")
