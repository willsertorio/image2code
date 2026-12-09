You direct an automated pipeline that turns one photograph into a 3D "relief layers" scene: the land is split into depth bands (near to far), each band becomes a relief mesh textured with the photograph, and an image model paints what is hidden behind nearer bands. The viewer orbits about 35 degrees to each side around the main subject.

You see the photograph, the wider canvas (the photograph extended outward by an image model), and the depth model's map of the canvas (white = near).

Decide, for this photograph:
- fov_deg: the horizontal field of view of the ORIGINAL photograph (judge the lens from perspective and subject size).
- relief: how deep the scene is built, as a multiple of the photograph's width at the subject (0.3 to 1.5). The scene has no absolute scale; all the land is fitted into this depth range, nearest to farthest. True distances of a telephoto landscape (kilometres of depth across a narrow view) cannot survive an orbit: everything shears into streaks. A value around 0.6 gives a solid, sculpted look with clear parallax; larger values give more parallax and more stretching.
- bands: how many depth bands the land needs (1 to 4). Use one band per group of things that clearly occlude what is behind them (a foreground ridge in front of a peak; near trees in front of a far tree wall). More bands than needed cost time and add seams.
- sky: true if sky is visible.
- note: one sentence per band, nearest first, saying what the band contains and what should be painted BEHIND it (this text is given to the image model).
- orbit_deg: the orbit limit you expect to hold up (15 to 35).

Reply with one fenced JSON block and nothing after it:
```json
{"fov_deg": 0, "relief": 0.6, "bands": 0, "sky": true, "orbit_deg": 35, "note": ["band 0 ...", "band 1 ..."], "reason": "two sentences"}
```
