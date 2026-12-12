SECTION 9 of a rebuild of the auditorium scene: CAMERA AND VIEWS.

(Note for the step that chooses the files: the whole text of this tweak is handed to every edit anyway, so keep each per-file brief to two or three short sentences and use no double-quote characters inside it.)

Image attached: the first screenshot (labelled "screenshot from the person") is the approved scene from the photo viewpoint; compare its framing with the reference photo.

WHAT IS WANTED
The photo view must line up with the reference photograph: the photographer stood in the seats on the right side of the hall, held the camera slightly tilted (rolled), and looked across the rows toward the main entrance. The other view buttons must show this hall well (a view from the upper left walkway down to the stage, a three-quarter view over the seats, a high view down onto the stage). And when someone orbits or walks the camera over the seating, it must never dive into the chairs: over the seats it glides above the seat backs; the aisles stay walkable at stair level.

A. NEW in recipe/viewer.py.
A1. `camera.roll_deg` (default 0): the photo camera was not held level. In the explicit photo view only, the camera's up vector is the world up rotated about the viewing direction (from position to target) by this angle; in every other view, and as soon as the user moves the camera, up is plain world up again. Set the up vector before the camera is aimed in setView.
A2. `views` for rooms too: `views: {"Orbit" | "Drone" | "Walk" | "Top": {"position": [x, y, z], "target": [x, y, z], "fov": deg}}`. When a room scene gives a view of that name with a position, setView uses it verbatim (target default: the room's middle, fov default 50) instead of the computed preset. Views not listed keep their presets.
A3. Camera kept out of the seats. Every arc array registers its "bowl" when it is built: centre, r0, number of rows, row_spacing, row_rise, height of row 0 (ground + base_y), a0 and a1 in radians, its aisles (angle, width), its warp (offset and the weight function) and keep_inside. Wherever the camera position is constrained each frame for rooms (where it is clamped to the room, never in the explicit photo view), also apply for every bowl, to the camera position v:
   - skip when keep_inside is set and v is farther than its radius + 0.3 from its centre;
   - undo the warp: start with shift w = 0; four times: s = warp weight at the angle of (v - w - centre), w = s*offset; then work with d = v - w - centre, rr = its horizontal length, ang = its angle;
   - skip when rr < r0 - 0.55 or rr > rLast + 0.55 (rLast = radius of the last row), or ang is outside a0 - 0.03 .. a1 + 0.03;
   - skip when v is in an aisle: |ang - aisle angle| * rr < aisle width/2 - 0.15;
   - otherwise the lowest allowed height is yMin = y0 + clamp((rr - r0)/row_spacing + 0.5, 0, rows - 1) * row_rise + 1.28 * edge, where edge = min(1, min(rr - (r0 - 0.55), rLast + 0.55 - rr) / 0.3) ramps the lift in at the bowl's inner and outer rim; if v.y < yMin set v.y = yMin.
Put a one-line comment naming the keys above each addition (SPEC.md cannot be edited in this workflow).

B. scene.json:
  camera: add "roll_deg": -1.2 (position [7.28, 2.5, 2.54], target [-1.91, 1.4, 6.32], fov 37.1 stay)
  add top-level "views": {"Walk": {"position": [-6.37, 4.31, 6.95], "target": [-1, 0.6, -1.5], "fov": 55}, "Orbit": {"position": [5.5, 4.9, 8.6], "target": [-1.5, 1.0, 0.5], "fov": 55}, "Drone": {"position": [-0.5, 5.35, 3.2], "target": [-0.8, 0.0, 1.6], "fov": 80}}
Do NOT touch `generate`. Change nothing else.

RESULT TO CHECK
Photo view: slightly rolled horizon, framing like the reference photo (entrance upper left, projector upper right, wooden seat backs across the bottom). Walk: from the upper left walkway over the seats down to the round stage. Orbit: three-quarter view over the right-hand seats. Drone: from just under the ceiling down onto the stage and front rows.
