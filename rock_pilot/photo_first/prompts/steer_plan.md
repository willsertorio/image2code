Here is the photograph. Plan the scene.

- crop: the comparison area as fractions [x0, y0, x1, y1] of the photograph (origin top-left). Keep the main subject and a good composition, and keep in the crop what gives the scene life (some of the water, clouds, vegetation), since the motion step can only animate what the client sees, same aspect ratio as the photograph where possible, and leave real picture outside it: at least 12% of the photograph's width on the left and right and about 10% of its height above and below, more on the sides if the subject allows. A subject close to a border of the photograph limits the margin there; that is acceptable.
- subject: the point the camera orbits around, as fractions [x, y] of the photograph: the base of the main subject (where it stands on the ground).
- the settings (see the system text), a note per band for the image model (what the band contains and what should be painted BEHIND it), and the motion strengths that fit what the photograph contains.

```json
{"crop": [0.12, 0.1, 0.88, 0.9], "subject": [0.5, 0.6], "bands": 0, "style": "solid", "sky": true, "orbit_deg": 10, "up_deg": 4, "note": ["band 0 ...", "band 1 ..."], "motion": {"sky_drift": 0, "fog_drift": 0, "sway": 0, "water": 0}, "reason": "two sentences"}
```
