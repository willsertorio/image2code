SECTION 2 of a rebuild of the auditorium scene: THE SEATING LAYOUT (where the rows, tiers and seats are; the chair itself comes in section 3).

(Note for the step that chooses the files: the whole text of this tweak is handed to every edit anyway, so keep each per-file brief to two or three short sentences and use no double-quote characters inside it.)

Images attached: the first two screenshots (labelled "screenshot from the person") show the approved hall from above the right side and from the middle looking at the stage. Look at the LAYOUT only.

WHAT THE APPROVED LAYOUT LOOKS LIKE
Twelve curved, stepped rows wrap round a circular stage. The rows are not one set of concentric circles: on the camera side (small angles, the right of the hall seen from the stage) the rows are pushed toward the stage side and outward, so that side curves about a different point than the left side, and the blend between the two is smooth. Seats keep one even gap everywhere along every row. Two straight aisles (constant width from bottom to top, like a corridor, not a pie slice) cut through the rows. Rows end cleanly where they would run into the round wall. The first row already stands on a low platform (0.276 m), each following tier is 0.213 m higher, and the tiers are dark grey carpet. One row (index 5, the one right in front of the photographer) has larger seats, and no seat stands where the photographer stood.

A. NEW options of `arc_array` in recipe/viewer.py (function addArcArrayPiece). Without these keys an arc array must come out exactly as before.

A1. `base_y` (metres, default 0): height of row 0 above the local ground. Row i stands at ground + base_y + i*row_rise. When base_y > 0, row 0 gets its own tier slab as well (today only rows 1.. get one).

A2. `warp`: `{"offset": [dx, dz], "a_full_deg": A, "a_none_deg": B}`. The centre of the rows slides with the angle round the arc. Weight s(a) = 1 for a <= A, 0 for a >= B, and in between 1 - smoothstep (t = (a - A)/(B - A); s = 1 - t*t*(3 - 2t)). A point of a row at angle a and radius r lies at centre + r*(cos a, sin a) + s(a)*offset. Apply the same shift to: every seat position, every vertex of the tier slabs (move each vertex by s(angle of that vertex about the unwarped centre)*offset, then recompute normals and bounds), and later anything else built on the rows. Seats still face the way they would without warp.

A3. Seat spacing by real length. Walk each row as it really lies (sample the warped row finely, about 480 segments from a0 to a1, and accumulate the length). The number of seats is floor(length / (spacing * k)) + 1 and they are placed at equal distances ALONG THAT LENGTH (interpolating the angle between samples), so a warped row never squeezes or stretches the gaps. k is the row's `row_scale` (A6), 1 by default. Without warp this gives the same result as today.

A4. Aisles are straight lanes. For an aisle {angle, width}: the lane starts at the (warped) centre for that angle, i.e. centre + s(angle)*offset, runs outward in direction (cos angle, sin angle), and is `width` wide. A seat is left out when it lies ahead of the lane origin (positive distance along the lane direction) and its sideways distance from the lane's centre line is less than width/2 + `aisle_clear_m` (new key, default 0.2 m). This replaces the present test by arc distance.

A5. `keep_inside`: `{"center": [x, z], "radius": m}`: a seat whose position is farther than `radius` from `center` is left out (rows stop at a round wall).
    `clear`: `[{"pos": [x, z], "radius": m, "row": i}]`: a seat closer than `radius` (default 1) to `pos` is left out; when `row` is given only in that row.

A6. `row_scale`: an object whose keys are row indices (as strings) and whose values are a factor k, e.g. row 5 → 1.22: in that row seats are k times larger (uniform scale of each copy, standing on the same tier) and k times farther apart. Store the scale and the row index with every seat instance and apply the scale when the instance matrices are composed.

Put a one-line comment naming the key and its fields above each addition (SPEC.md cannot be edited in this workflow; the comments and this text are the contract).

B. scene.json, piece "seat" → arc_array: keep what section 1 set (center [0, -2.5], r0 5.8, rows 12, row_spacing 0.66, row_rise 0.213, a0 1.1, a1 176, aisles 62 deg / 1.05 m and 112.8 deg / 1.0 m, face "center", step_color, step_material, outer_radius 14.6) and set:
  spacing 0.45
  base_y 0.276
  warp {"offset": [-2.16, 1.75], "a_full_deg": 42, "a_none_deg": 88}
  keep_inside {"center": [0, 0], "radius": 11.45}
  clear [{"pos": [7.28, 2.54], "radius": 1.3, "row": 6}, {"pos": [7.28, 2.54], "radius": 0.3}]
  row_scale {"5": 1.22}
Do NOT touch `generate`. Change nothing else.

RESULT TO CHECK
From above: 12 tiers; the right-hand (camera-side) half of the rows visibly shifted compared with the left half, with a smooth transition; both aisles are parallel-sided corridors running straight up the tiers; no seat pokes through the curved wall; seats evenly spaced in every row; the photo view is no longer blocked by a seat standing in the camera.
