"""Correction after the first round-2 renders: the box recipe was applied everywhere and the headland came out as a
regular grid of separate pillows. Domes come first; joints are shallow grooves. Run after apply_rock_recipe2.py.
Usage: python3 apply_domes.py <lighthouse-assets-studio.html>   Safe to run twice."""
import json, pathlib, sys

NEON = """
- CORRECTION, overrides the rock recipe where they disagree (the user saw the renders: the headland reads as a regular grid of separate cushions, like a chocolate bar, and the face under the lighthouse as vertical organ pipes):
  1. Domes first. The headland is a FEW big, smooth, continuous whaleback domes and shelves, tens of metres across, fitted to the guide. Build that as one closed smooth solid first. It must already look like the photograph's silhouette and masses with no joints at all.
  2. Joints are grooves, not gaps between boxes. Cut them INTO the smooth dome surface as narrow, shallow creases: about 0.2 to 0.6 m wide and 0.3 to 1 m deep, with soft shoulders. Do it by displacing the surface inward near a set of joint lines (distance to polylines drawn on the surface, with a smooth falloff), not by assembling blocks. The surface between joints stays part of the continuous dome and keeps its curvature; it does not bulge up as its own cushion.
  3. Joints are irregular. Uneven spacing from about 4 m to over 15 m; lines slightly curved and not parallel; many stop short or merge; large areas of the dome have none. No rectangular grid anywhere. Take the main joint lines on the photo side from the photograph itself: under the lighthouse they run diagonally, falling toward the right, across a rounded convex face. That face is a dome with cracks, never vertical columns.
  4. The box, remesh and displacement recipe is now ONLY for separate loose rocks: the big foreground boulders and the broken blocks and skerries at the waterline. Vary their size strongly (1 m to 12 m) and their orientation.
  5. Check the top of the lighthouse dome against the guide: in the photograph the dome under the tower is a clear rounded hill standing above the shelf at its left, not a flat table.
"""

DIRECTOR = """# Correction after the first renders (from the user)
The user looked at the renders and is not convinced: from above the headland is a regular grid of separate cushions, and from the photo view the face under the lighthouse is a row of vertical columns. The cause is the box recipe used for everything. Neon's system prompt now says: smooth continuous domes first, fitted to the guide; joints as narrow shallow irregular grooves displaced into that surface along lines taken from the photograph and the aerials; boxes only for loose boulders and waterline blocks. Hold Neon to that order. Your first turn after this note asks for the smooth domes ALONE, with no joints, and you compare the Photo view with the photograph for silhouette and masses before allowing any groove. Reject any render where the joints form a grid, where blocks are of even size, or where the surface between joints bulges as separate pillows. It is acceptable to discard the current rock mesh and rebuild it; keep the lighthouse, annex, people, handrail and the land slab.

"""

page = pathlib.Path(sys.argv[1]); s = page.read_text(encoding="utf-8")
a = s.index("<script>const DATA = ") + len("<script>const DATA = "); b = s.index(";</script>", a)
d = json.loads(s[a:b])
assert "Additions to the rock recipe" in d["neonSystem"], "run apply_rock_recipe2.py first"
if "CORRECTION, overrides the rock recipe" in d["neonSystem"]:
    print(page.name, "already has the correction"); sys.exit(0)
old = d["neonSystem"]; d["neonSystem"] = old.rstrip("\n") + NEON
assert old.strip() in d["director"]; d["director"] = d["director"].replace(old.strip(), d["neonSystem"].strip())
assert d["director"].count("# How a turn works\n") == 1
d["director"] = d["director"].replace("# How a turn works\n", DIRECTOR + "# How a turn works\n")
out = s[:a] + json.dumps(d, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + s[b:]
page.write_text(out, encoding="utf-8")
print(page.name, "correction added")
