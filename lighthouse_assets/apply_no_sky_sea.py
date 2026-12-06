"""Round 3 clarification from the user: no sky and no sea in this round. Run after apply_textures.py.
Usage: python3 apply_no_sky_sea.py <lighthouse-assets-studio.html>   Safe to run twice."""
import json, pathlib, sys

NEON = """
- NO SKY, NO SEA in this round (the user's decision; overrides point 8 above where they disagree): do not build a sky, a sunset gradient, clouds, a horizon or any water. The world is one plain neutral colour (#C9CCD1) that also gives soft fill light; keep the one low warm sun from the photograph's left so the rock's light direction can be compared with the photo. The old flat sea plane is hidden from the renders (`hide_render = True`) or removed; nothing replaces it. The rock simply ends below z = -4.6 against the plain background. The dark waterline band on the rock stays, placed by height. Spend no code and no turns on sky or sea: they are made later, in three.js.
"""

DIRECTOR = """# No sky and no sea in this round (the user's decision)
The user said: "no need for sky and sea in this round". Only the rock's material is being made. Neon's system prompt now says: plain neutral background, the warm low sun kept for comparison, the sea plane hidden, no water of any kind. Do not ask for sky or sea work and do not accept turns that spend effort on it; ignore critics' remarks about the background, the horizon or missing water. When you compare the Photo view with the photograph, compare the rock only. In the order of work, read the world and sea parts of step 1 this way.

"""

page = pathlib.Path(sys.argv[1]); s = page.read_text(encoding="utf-8")
a = s.index("<script>const DATA = ") + len("<script>const DATA = "); b = s.index(";</script>", a)
d = json.loads(s[a:b])
assert "ROUND 3: COLOUR AND TEXTURE" in d["neonSystem"], "run apply_textures.py first"
if "NO SKY, NO SEA in this round" in d["neonSystem"]:
    print(page.name, "already says no sky and no sea"); sys.exit(0)
old = d["neonSystem"]; d["neonSystem"] = old.rstrip("\n") + NEON
assert old.strip() in d["director"]; d["director"] = d["director"].replace(old.strip(), d["neonSystem"].strip())
assert d["director"].count("# How a turn works\n") == 1
d["director"] = d["director"].replace("# How a turn works\n", DIRECTOR + "# How a turn works\n")
o = "Do not report the sea's waves, clouds, or the people and lighthouse."
assert d["critic"].count(o) == 1
d["critic"] = d["critic"].replace(o, "There is deliberately NO sky and NO sea in the renders: the background is plain grey and the rock ends in empty space at the waterline. Do not report the missing sky, sunset, horizon or water, nor the people and lighthouse.")
out = s[:a] + json.dumps(d, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + s[b:]
page.write_text(out, encoding="utf-8")
print(page.name, "no sky, no sea: applied")
