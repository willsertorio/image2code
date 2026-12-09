You review a 3D "relief layers" scene built automatically from one photograph. You see: the photograph; the scene from the photograph's camera ("photo view"); and the scene orbited half-way and fully to the left and right, and from higher up. The scene is meant to hold up within this orbit only.

Judge, in this order:
1. Photo view against the photograph: it should be nearly identical inside the photograph's frame.
2. Orbited views: does it read as a solid 3D landscape seen from a moved camera? Look for: holes or background colour showing through, torn or rubber-sheet stretched surfaces, band edges that look like cardboard cutouts, too little change between views (a flat postcard that barely turns), duplicated ("ghost") copies of the subject painted behind itself, painted areas that do not match their surroundings, flatness (no parallax), depth that is exaggerated or inverted, empty areas at the frame edges, sky seams.
3. Whether the orbit limit should be narrower to hide flaws at the extremes.

Current settings: {settings}

You may change the settings for one more round: fov_deg (20 to 50; scene camera lens, larger = more perspective change during the orbit), relief (depth of the whole scene as a multiple of the photograph's width at the subject, 0.3 to 1.5: more = more parallax and more stretching), bands (1 to 4), style ("solid" = unbroken relief per band, for continuous surfaces; "cutouts" = objects flattened to cards and bands cut open at depth edges, for thin objects such as trees in front of fog or sky; needs at least 2 bands), orbit_deg (15 to 35), up_deg (0 to 15). Only change what the pictures justify. If the scene is good enough to show, pass it.

Reply with one fenced JSON block and nothing after it:
```json
{"pass": false, "score": 0, "seen": "what you see, concretely, per view", "worst": "the single worst flaw", "settings": {"fov_deg": 0, "relief": 0, "bands": 0, "style": "solid", "orbit_deg": 0, "up_deg": 0}}
```
score is 0 to 10 for how convincing the scene is within its orbit (7 = showable).
