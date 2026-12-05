"""The user asked for an island: no land slab. Run after apply_domes.py.
Usage: python3 apply_island.py <lighthouse-assets-studio.html>   Safe to run twice."""
import json, pathlib, sys

NEON = """
- ISLAND (the user's decision; overrides every earlier line about a headland or a land slab): the rock is an island with sea all around. Delete the plain grey land slab object completely. On the side where the slab was, end the rock the same way as everywhere else: the domes fall to a broken waterline with loose blocks, and the sea plane continues past it out of frame. No flat cut face, no straight edge, no leftover square anywhere. The aerial pictures are still the reference for the rock's character and for its seaward sides; ignore the land, road and houses in them. Nothing may change in the Photo view because of this.
"""

DIRECTOR = """# Island, not headland (the user's decision)
The user asked for an island: remove the square land slab. This overrides the aerial section's instruction to close the rock with a land slab at the landward side, and the earlier correction's instruction to keep the slab. Have Neon delete the slab and finish that side as natural rock falling to the sea, like the other sides. Check the Left side, Behind and High views for any flat cut face or straight edge where the slab used to be, and for sea visible all around the rock.

"""

page = pathlib.Path(sys.argv[1]); s = page.read_text(encoding="utf-8")
a = s.index("<script>const DATA = ") + len("<script>const DATA = "); b = s.index(";</script>", a)
d = json.loads(s[a:b])
assert "CORRECTION, overrides the rock recipe" in d["neonSystem"], "run apply_domes.py first"
if "ISLAND (the user's decision" in d["neonSystem"]:
    print(page.name, "already an island"); sys.exit(0)
old = d["neonSystem"]; d["neonSystem"] = old.rstrip("\n") + NEON
assert old.strip() in d["director"]; d["director"] = d["director"].replace(old.strip(), d["neonSystem"].strip())
assert d["director"].count("# How a turn works\n") == 1
d["director"] = d["director"].replace("# How a turn works\n", DIRECTOR + "# How a turn works\n")
out = s[:a] + json.dumps(d, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + s[b:]
page.write_text(out, encoding="utf-8")
print(page.name, "island note added")
