"""Round 3, third pass: the user wants the holes in the rock closed, "even if that means fixing it on blender".
A narrow, one-off exception to the geometry freeze: fill the carved grooves, the trench and the gaps. Run after apply_cracks.py.
Usage: python3 apply_fill_holes.py <lighthouse-assets-studio.html>   Safe to run twice."""
import json, pathlib, sys

NEON = """
- FILL THE HOLES (the user's request after the second pass: "let's close those holes in the rocks, they don't look good, even if that means fixing it on blender. just fill the holes". This is a narrow exception to the geometry freeze: only filling, nothing else.)
  What the user means, in the Photo view: (1) the deep black grooves carved into the dome under the lighthouse and on its right flank (the thick black strokes, some a metre wide, that read as slots cut through the rock); (2) the dark trench and the stacked deep steps running diagonally across the mid slope below the dome, which read as a black gash; (3) black voids between and behind the foreground boulders and loose blocks, where one looks into empty darkness.
  The fix, in the geometry modules that made them (`rock_joints.py`, `rocks.py`, `rock_tools.py`; change as little code as possible, ideally depth and width constants and one fill step):
  1. Carved joints: every groove cut into the rock gets a maximum depth of 0.12 m and a maximum width of 0.25 m, with soft shoulders, or is removed entirely. No groove may show a black interior from any camera. The cracks are now drawn by the material (procedural network and the photo's crack mask); geometry only needs to hint at the largest ones.
  2. The mid-slope trench and steps: fill them so the slope is one continuous, gently stepped surface: no step higher than about 0.4 m, no overhang, no recess deeper than 0.3 m. Keep the slope's overall plane and its silhouette.
  3. Gaps between boulders and blocks: fill from behind and below with solid rock (raise the body's surface under and between the boulders, or add closed filler solids of the same material) so that between two boulders one sees lit or shadowed ROCK a short way in, never a void. Boulders keep their size, place and outline.
  4. Nothing else moves: the skyline, the dome's outline, every boulder's silhouette in the Photo view, the island's footprint, and the kept assets stay as they are. Print the bounding box before and after (equal within 0.2 m) and the largest change of the Photo-view silhouette you can measure.
  5. After the fill, the per-vertex `photo_vis` attribute must be recomputed (it runs on the final mesh anyway), and the material must NOT redraw these grooves as wide black strokes: crack lines in the material stay thin (under 10 cm) and dark brown, not black.
"""

DIRECTOR = """# Fill the holes (the user's request; a narrow exception to the geometry freeze)
The user saw the second-pass render: "it's better, but let's close those holes in the rocks? they don't look good, even if that means fixing it on blender. just fill the holes". The holes are: the deep black grooves carved into the dome and its right flank; the dark trench and deep steps across the mid slope; and black voids between the foreground boulders. Neon's system prompt now describes the fix.
Do this FIRST, before any further material work, in one or two turns: have Neon edit the geometry module that carves the joints (very likely `blender/rock_joints.py`; give it as the file to write, with `rocks.py` and `rock_tools.py` as read-only context, and use a second turn for `rocks.py` if the gaps between boulders are made there). Ask only for filling: shallower and narrower grooves or none, the trench filled to a continuous slope, solid rock behind the gaps. Everything else about the shape stays; the rule "a turn that changes the triangle count or bounding box is rejected" is suspended for these turns only, but a turn that moves the skyline, the dome outline or a boulder in the overlay is still rejected.
Check in the Photo view: no black slot, gash or void anywhere on the rock; darkest areas are shadowed rock with visible texture. Check the other three views for the same, and that nothing else changed. Then the freeze applies again and you go back to the material.

"""

page = pathlib.Path(sys.argv[1]); s = page.read_text(encoding="utf-8")
a = s.index("<script>const DATA = ") + len("<script>const DATA = "); b = s.index(";</script>", a)
d = json.loads(s[a:b])
assert "ROUND 3, SECOND PASS" in d["neonSystem"], "run apply_cracks.py first"
if "FILL THE HOLES (the user's request" in d["neonSystem"]:
    print(page.name, "already has the fill"); sys.exit(0)
old = d["neonSystem"]; d["neonSystem"] = old.rstrip("\n") + NEON
assert old.strip() in d["director"]; d["director"] = d["director"].replace(old.strip(), d["neonSystem"].strip())
assert d["director"].count("# How a turn works\n") == 1
d["director"] = d["director"].replace("# How a turn works\n", DIRECTOR + "# How a turn works\n")
o = "do NOT report differences of form, outline, boulder position or missing geometry."
assert d["critic"].count(o) == 1
d["critic"] = d["critic"].replace(o, o + " One exception: DO report any black slot, gash, deep groove or dark void in or between the rocks where one seems to look into a hole; the user wants every such hole filled.")
out = s[:a] + json.dumps(d, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + s[b:]
page.write_text(out, encoding="utf-8")
print(page.name, "fill the holes: applied")
