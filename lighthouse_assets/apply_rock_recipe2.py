"""Adds the scriptable points of a second Blender tutorial the user pointed to ("UPDATE - How to Create Realistic
Rocky Surfaces in Blender 3.6.4", Just The Basics, read through its captions). Run after apply_rock_recipe.py.
Usage: python3 apply_rock_recipe2.py <lighthouse-assets-studio.html>   Safe to run twice."""
import json, pathlib, sys

NEON = """
- Additions to the rock recipe (from a second tutorial the user chose). Its main method is hand sculpting with rock brushes, which a script cannot do; these parts of it do script:
  1. Shape first, detail second: the tutorial starts from a very plain low-polygon shape with the right silhouette and says the rock treatment works on any shape. So get the plain shape right against the guide BEFORE any subdivision or displacement, and never try to repair a wrong silhouette with noise.
  2. Apply location, rotation and scale (`bpy.ops.object.transform_apply`) before adding subdivision or displacement, so strengths and noise sizes mean metres.
  3. Edge crease before subdividing: give the edges of the plain shape a crease (mesh attribute `crease_edge`, about 0.6 to 0.9; lower it to soften) so Subdivision Surface keeps the block's planes and corners instead of melting it into a blob. Use it on blocks that must stay angular (broken shoreline blocks, steps); leave the dome blocks uncreased so they round into pillows.
  4. Soft falloff for local detail: where a bump, ledge or crack is added to only part of a surface, fade its strength smoothly to zero at the border (a vertex group with a smooth gradient used as the Displace modifier's `vertex_group`). A hard-edged local displacement reads as a pimple stuck on the rock.
  5. Shade smooth after the final subdivision.
  Not for this round: the tutorial's rock image texture, its image displacement map (material displacement set to 'Displacement and Bump', Cycles only, does not survive export) and its box-projection unwrap belong to the texture round. In that round, real mesh displacement from the height image (a Displace modifier with an image texture, applied) is the form that exports.
"""

DIRECTOR = """# Additions to the rock recipe (from a second tutorial the user sent)
The second tutorial is mostly hand sculpting with a rock brush pack, which the bridge cannot do, so only its scriptable parts went into Neon's system prompt: get the plain low-polygon shape right before any detail; apply transforms first; crease the edges before subdividing so chosen blocks stay angular; fade local displacement with a soft falloff; shade smooth. Use the crease as a dial per block: angular for the broken shoreline blocks and steps, none for the rounded dome blocks. If a render shows a blob where the photograph shows planes, ask for a higher crease, not for more noise. Its image texture and image displacement are noted for the texture round only.

"""

page = pathlib.Path(sys.argv[1]); s = page.read_text(encoding="utf-8")
a = s.index("<script>const DATA = ") + len("<script>const DATA = "); b = s.index(";</script>", a)
d = json.loads(s[a:b])
assert "A rock recipe that works" in d["neonSystem"], "run apply_rock_recipe.py first"
if "Additions to the rock recipe" in d["neonSystem"]:
    print(page.name, "already has the additions"); sys.exit(0)
old = d["neonSystem"]; d["neonSystem"] = old.rstrip("\n") + NEON
assert old.strip() in d["director"]; d["director"] = d["director"].replace(old.strip(), d["neonSystem"].strip())
assert d["director"].count("# How a turn works\n") == 1
d["director"] = d["director"].replace("# How a turn works\n", DIRECTOR + "# How a turn works\n")
out = s[:a] + json.dumps(d, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + s[b:]
page.write_text(out, encoding="utf-8")
print(page.name, "rock recipe additions added")
