"""Adds the user's three aerial reference pictures of the headland to the round-2 studio page: shown to the builder,
the critics and the director on every turn, and described in both briefs. Run after apply_round2.py.
Usage: python3 apply_aerials.py <lighthouse-assets-studio.html> <aerial_1.jpg> <aerial_2.jpg> <aerial_3.jpg>   Safe to run twice."""
import base64, json, pathlib, sys

LABELS = [
    "aerial reference 1: the whole headland from high over the sea, lighthouse at the right, village behind",
    "aerial reference 2: from high at the seaward side, lighthouse in the middle, the outer point at the right",
    "aerial reference 3: from high on the other side, looking along the shore, lighthouse at the right",
]

DIRECTOR = """# Aerial references (from the user, for the parts the photograph cannot show)
Three aerial pictures of the same headland are shown to you, to Neon and to the critics on every turn, labelled "aerial reference 1" to "3". They are the reference for everything the photograph does not show: the far side, the flanks, the outline seen from above and the surface from above. They replace invention: where the earlier text of this brief says the far side is invented, build it from these pictures instead.
What they show, and what follows from it:
- The rock is a HEADLAND, not an island: sea on three sides, joined to the land behind (a road, a car park, houses). Model the rock as one closed solid out to where the bare granite ends, and close it at the landward side with a plain low grey land slab that runs out of frame. No houses, road, cars, boardwalk, viewing deck or grass are built in this round.
- The lighthouse stands on the highest dome near the seaward end. From it the rock falls in broad rounded domes and steps to a dark, wave-washed, broken shoreline with loose blocks and small skerries; a lower, flatter shelf lies on the landward side with a hollow between it and the dome.
- The surface everywhere is massive pale granite cut by joints into large rounded blocks, a few metres to about ten metres across, in two or three directions, the main joints running in long near-parallel lines; the blocks are convex and pillow-like with deep narrow gaps between them, bigger and smoother on the dome, smaller and more broken toward the water. This block pattern is the character to reach in grey: it must be real geometry, not a texture.
- Work out first which side the photograph was taken from, and tell Neon: use the annex (the small shed joined to the tower), the handrail, the cove with water at the photograph's bottom right and the large foreground boulders, and find the same things in the aerials. State the result as a compass-like sketch in your notes (photo camera position relative to the tower, which aerial looks from where) and keep to it.
- The aerials are perspective views from unknown cameras: use them for layout, proportions and character, not for measurement. Where an aerial and the photograph disagree about something the photograph shows, the photograph wins.
Critics: in question B they now judge the left, behind and high views against the aerials as well.

"""

NEON = """
- Aerial references: three aerial pictures of the same headland come with each request, labelled "aerial reference 1" to "3" (also in the inputs folder as `reference/aerial_1.jpg` to `aerial_3.jpg`, for looking at only: do not project them). They show what the photograph cannot: the rock is a headland with sea on three sides, joined to low land behind; the lighthouse stands on the highest dome near the seaward end; the granite is cut by long joints into large rounded pillow-like blocks, a few metres to ten metres across, with deep narrow gaps, larger and smoother on the dome, smaller and broken toward a dark shoreline with loose blocks. Build the sides, the back and the top of the rock from these pictures (layout, proportions, block pattern as real geometry) rather than inventing them; close the solid at the landward side with a plain low grey land slab. No houses, road, boardwalk or grass.
"""

CRITIC_OLD = "- Renders of the model in plain grey clay:"
CRITIC_NEW = "- Three aerial pictures of the same headland, labelled \"aerial reference 1\" to \"3\": the reference for the sides, the back and the top of the rock, which the photograph cannot show. Buildings, road, boardwalk and grass in them are not expected in the model.\n- Renders of the model in plain grey clay:"

JS = [
    ("path: 'reference/expanded.jpg', url: DATA.expanded});",
     "path: 'reference/expanded.jpg', url: DATA.expanded}); (DATA.extraRefs || []).forEach(([l, u], i) => o.push({id: 'extra' + i, label: l, path: 'reference/extra_' + (i + 1) + '.jpg', url: u}));"),
    ("a guide only for what lies outside the photo', DATA.expanded]);",
     "a guide only for what lies outside the photo', DATA.expanded]); (DATA.extraRefs || []).forEach(([l, u]) => imgs.push([l, u]));"),
    ("used for what the photo does not show', DATA.expanded);",
     "used for what the photo does not show', DATA.expanded); (DATA.extraRefs || []).forEach(([l, u]) => add(l, u));"),
]

page = pathlib.Path(sys.argv[1]); s = page.read_text(encoding="utf-8")
for old, new in JS:
    if new in s: continue
    assert s.count(old) == 1, ("page script changed", old[:50])
    s = s.replace(old, new)
a = s.index("<script>const DATA = ") + len("<script>const DATA = "); b = s.index(";</script>", a)
d = json.loads(s[a:b])
assert "ROUND 2 (this replaces" in d["neonSystem"], "run apply_round2.py first"
imgs = [base64.b64encode(pathlib.Path(p).read_bytes()).decode() for p in sys.argv[2:5]]
d["extraRefs"] = [[LABELS[i], "data:image/jpeg;base64," + imgs[i]] for i in range(3)]
for i in range(3): d["blenderInputs"][f"reference/aerial_{i + 1}.jpg"] = imgs[i]
if "Aerial references:" not in d["neonSystem"]:
    old = d["neonSystem"]; d["neonSystem"] = old.rstrip("\n") + NEON
    assert old.strip() in d["director"]; d["director"] = d["director"].replace(old.strip(), d["neonSystem"].strip())
if "# Aerial references" not in d["director"]:
    assert d["director"].count("# How a turn works\n") == 1
    d["director"] = d["director"].replace("# How a turn works\n", DIRECTOR + "# How a turn works\n")
if CRITIC_NEW not in d["critic"]:
    assert d["critic"].count(CRITIC_OLD) == 1; d["critic"] = d["critic"].replace(CRITIC_OLD, CRITIC_NEW)
out = s[:a] + json.dumps(d, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + s[b:]
page.write_text(out, encoding="utf-8")
print(page.name, "aerial references added:", len(out) // 1024, "KB")
