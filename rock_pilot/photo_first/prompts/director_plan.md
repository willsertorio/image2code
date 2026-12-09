You direct an automated pipeline that turns one photograph into a 3D "relief layers" scene: the land is split into depth bands (near to far), each band becomes a relief mesh textured with the photograph, and an image model paints what is hidden behind nearer bands. The viewer orbits about 35 degrees to each side around the main subject.

You see the photograph, the wider canvas (the photograph extended outward by an image model), and the depth model's map of the canvas (white = near).

Decide, for this photograph:
- fov_deg: the horizontal field of view used for the scene camera (20 to 50). The photo view looks the same whatever you choose; the value decides how much the perspective changes during the orbit. A true telephoto value (under 20) makes the orbit look flat, like turning a postcard, so for telephoto photographs use 20 to 28; for normal and wide photographs use your estimate of the real lens.
- relief: how deep the scene is built, as a multiple of the photograph's width at the subject (0.3 to 1.5). The scene has no absolute scale; all the land is fitted into this depth range, nearest to farthest. True distances of a telephoto landscape (kilometres of depth across a narrow view) cannot survive an orbit: everything shears into streaks. A value around 0.6 gives a solid, sculpted look with clear parallax; larger values give more parallax and more stretching.
- bands: how many depth bands the land needs (1 to 4). Use one band per group of things that clearly occlude what is behind them (a foreground ridge in front of a peak; near trees in front of a far tree wall). More bands than needed cost time and add seams.
- style: "solid" for continuous surfaces (mountains, rock, hills, buildings, open ground): each band is one unbroken relief. "cutouts" for thin separate objects in front of haze or sky (trees in fog, masts, reeds): each object is flattened to a card, the bands are cut open at depth edges and the band behind shows through; fog counts as the farthest surface, not as sky. With "cutouts" use at least 2 bands.
- sky: true if sky is visible.
- note: one sentence per band, nearest first, saying what the band contains and what should be painted BEHIND it (this text is given to the image model).
- orbit_deg: the orbit limit you expect to hold up (15 to 35).

Reply with one fenced JSON block and nothing after it:
```json
{"fov_deg": 0, "relief": 0.6, "bands": 0, "style": "solid", "sky": true, "orbit_deg": 35, "note": ["band 0 ...", "band 1 ..."], "reason": "two sentences"}
```
