SECTION 5 of a rebuild of the auditorium scene: AISLE STAIRS.

(Note for the step that chooses the files: the whole text of this tweak is handed to every edit anyway, so keep each per-file brief to two or three short sentences and use no double-quote characters inside it.)

Images attached: the first two screenshots (labelled "screenshot from the person") show the approved stairs in the aisles.

WHAT THEY LOOK LIKE
Each aisle is a carpeted stair running straight up through the tiers, exactly as wide as the aisle lane. Between two tiers there is one extra half-height step, so every riser is half a tier (about 0.107 m): walking up, you step on a small intermediate tread, then on the tier level, and so on. The carpet is dark blue-grey with a visible pile texture. Every tread has a bright brushed-metal nosing: a thin strip (about 3 cm wide) along its front edge and along both side edges, so each tread reads as a dark rectangle outlined in metal on three sides. The treads follow the tiers exactly, also where the rows are warped: a step never cuts through a tier and a tier never pokes through a step.

A. NEW in recipe/viewer.py (addArcArrayPiece): `arc_array.aisle_stairs`: `{"carpet_color": "#hex", "nosing_color": "#hex", "material": {"texture", "desaturate", "tile_m", "normal_scale"}, "nosing_width_m": 0.03, "side_nosing": true, "top_landing_m": 0.6}`. Built only when row_rise > 0 and the array has aisles.

A1. Materials: carpet = standard material, colour `carpet_color` (default #3b4156), roughness 0.97, with the PBR set of `material` (colour, normal and roughness maps from recipe/textures, loaded like `step_material`, textures cloned so the repeat can differ) tiled every `tile_m` metres (default 0.6). Nosing = standard material, colour `nosing_color` (default #c9ccd0), roughness 0.38, metalness 0.85.
A2. Lane coordinates. For an aisle {angle, width}: lane origin = the warped centre for that angle (centre + s(angle)*offset, see `warp`), direction = (cos angle, sin angle), u = signed sideways distance from the lane centre line. A tier edge inside the lane is NOT a straight line: it is the row circle of radius r, warped. So define a helper point(r, u) = the point on the warped circle of radius r whose sideways distance from the lane centre line is u: start with the angle angle + u/r, compute the warped point, measure its sideways distance, correct the angle by (u - measured)/r, and repeat about 5 times.
A3. A lane strip (ang, rA, rB, u0, u1, yTop, h) is a small mesh: split u0..u1 into about 8 slices; the top face spans, per slice, point(rA, ua), point(rA, ub), point(rB, ub), point(rB, ua) at height yTop (facing up); when h > 0 add a front face from the rA edge down to yTop - h (facing the stage, i.e. toward the lane origin) and the two side faces at u0 and u1 down to yTop - h (facing sideways outward). UVs in metres divided by the carpet tile size. Make sure every face points outward (check the winding against the wanted normal).
A4. A tread (ang, w, rA, rB, yTop, h) = the carpet lane strip from u = -w/2 to +w/2, plus the nosing: a strip 0.012 m thick lying 0.004 m above the tread, from radius rA - 0.003 to rA + nosing width across the full width (front edge), and, unless `side_nosing` is false, one strip along each side from rA + nosing width to rB, nosing-width wide, at the two edges u = ±w/2.
A5. Steps, for every aisle and every row i (starting at row 0 when base_y > 0, else at row 1): r = r0 + i*row_spacing, rIn = r - row_spacing/2, rOut = r + row_spacing/2 (for the last row add `top_landing_m`, default 0.6), yT = top of tier i, yPrev = top of the tier below (for row 0: the floor, i.e. yT - base_y), half = (yT - yPrev)/2, intermediate tread depth td = min(0.36, 0.42*row_spacing).
   - tier-level tread: from rIn to rOut, top at yT + 0.008, height half + 0.008;
   - intermediate tread: from rIn - td to rIn, top at yPrev + half, height half.
A6. Python side of viewer.py: `arc_array.aisle_stairs.material` must be added to the surface PBR sets that are embedded in the page (the same request that `step_material` makes).

Put a short comment above the block naming the keys (SPEC.md cannot be edited in this workflow).

B. scene.json, piece "seat" → arc_array: add
  "aisle_stairs": {"carpet_color": "#23273a", "nosing_color": "#8a8d92", "material": {"texture": "carpet_beige", "desaturate": 1.0, "tile_m": 0.45, "normal_scale": 1.2}}
Do NOT touch `generate`. Change nothing else.

RESULT TO CHECK
Both aisles show a flight of dark carpeted steps, two treads per tier, each tread outlined by a light metal strip at its front and both sides; the steps meet the tiers flush on both sides of the lane from the floor up to the top walkway.
