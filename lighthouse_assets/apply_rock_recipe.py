"""Adds a scripted rock recipe to the round-2 studio page, taken from a Blender tutorial the user pointed to
("How To Create Rocky Surfaces in Blender", ChuckCG, read through its captions). Run after apply_aerials.py.
Usage: python3 apply_rock_recipe.py <lighthouse-assets-studio.html>   Safe to run twice."""
import json, pathlib, sys

NEON = """
- A rock recipe that works (from a Blender tutorial the user chose; every step is a modifier, so it scripts cleanly). Use it for the jointed granite blocks, on top of masses already fitted to the guide:
  1. Blocks from boxes: build each rock mass from several overlapping boxes of different sizes (a large flat one, smaller ones stacked and offset on it), all in ONE mesh object. For this headland, lay the boxes out along the joint directions seen in the aerial pictures, a few metres to ten metres each, with small gaps or steps between neighbours: the gaps become the joints.
  2. Subdivision Surface, 2 levels, to round the boxes.
  3. Remesh modifier (mode 'VOXEL' or 'BLOCKS'/'SMOOTH' with a moderate octree depth), cell size about 0.25 to 0.5 m at this scale: it fuses the overlapping boxes into one closed, watertight solid and keeps the creases between them. This is what makes the result a solid and not a pile of intersecting shells.
  4. Displace modifier with a Clouds texture of LARGE size (noise scale several metres), moderate strength: breaks the box regularity into big rounded forms.
  5. A second Subdivision Surface, then a second Displace with a SMALL noise size and low strength, using a different noise basis than the first: surface roughness and chipped edges.
  6. Apply the modifiers (convert to mesh) at the end, so the mesh the bridge saves is final geometry.
  Texture coordinates for the displacements: 'GLOBAL', so neighbouring rocks do not repeat the same bumps. Variations come from changing the box layout and the noise offsets per rock, not from copying one rock. Keep strengths small enough that camera-facing surfaces stay on the guide; re-fit to the guide after displacing if they drift. The tutorial's material steps (stone image textures, image displacement, grass by slope) belong to the later texture round, not this one.
"""

DIRECTOR = """# A rock recipe to ask for (from a tutorial the user sent)
Neon's system prompt now holds a six-step, modifier-only recipe for rock: overlapping boxes in one mesh, subdivision, remesh to fuse them into one closed solid, a large-noise displacement, a second subdivision with a small-noise displacement, then apply. Ask for it by name ("the box, remesh and two-displacement recipe") when you want jointed blocks: it gives closed solids with real creases between blocks, which is exactly the failure of the earlier lumps. The layout of the boxes carries the likeness: have Neon place them from the guide (photo side) and from the aerial pictures (everything else), along the joint directions. The displacements only add character; if a turn gets its look mainly from noise, the layout is too coarse.

"""

page = pathlib.Path(sys.argv[1]); s = page.read_text(encoding="utf-8")
a = s.index("<script>const DATA = ") + len("<script>const DATA = "); b = s.index(";</script>", a)
d = json.loads(s[a:b])
assert "Aerial references:" in d["neonSystem"], "run apply_aerials.py first"
if "A rock recipe that works" in d["neonSystem"]:
    print(page.name, "already has the rock recipe"); sys.exit(0)
old = d["neonSystem"]; d["neonSystem"] = old.rstrip("\n") + NEON
assert old.strip() in d["director"]; d["director"] = d["director"].replace(old.strip(), d["neonSystem"].strip())
assert d["director"].count("# How a turn works\n") == 1
d["director"] = d["director"].replace("# How a turn works\n", DIRECTOR + "# How a turn works\n")
out = s[:a] + json.dumps(d, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + s[b:]
page.write_text(out, encoding="utf-8")
print(page.name, "rock recipe added")
