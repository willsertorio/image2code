SECTION 7 of a rebuild of the auditorium scene: GLAZED ENTRANCES AND THE LOBBY behind them.

(Note for the step that chooses the files: the whole text of this tweak is handed to every edit anyway, so keep each per-file brief to two or three short sentences and use no double-quote characters inside it.)

Images attached: the first two screenshots (labelled "screenshot from the person") show the approved main entrance from the top walkway and from farther away.

WHAT IT LOOKS LIKE
The main entrance is a wide glazed wall section at the top of the left aisle: clear glass bays in slim grey metal frames, glass-block style small panes beside and above the door, and in the middle ONE door leaf in a wooden frame. The leaf is banded: four horizontal frosted-glass bands alternating with four oak bands (glass band at the very top under a thin wooden top rail, oak band at the bottom), between two slim oak stiles. No metal kick plate or push plate. Through the glass one sees a bright but not blown-out lobby that reads as a real place: a pale tiled floor, small ceiling spots, a red-brick pier, a dark counter with a light top, wooden doors on the side walls, a low bench, and beyond the lobby's far windows a pale street with simple buildings. A second, narrow entrance of the same kind (door only, no side bays) sits at the far right end of the wall. The left aisle leads straight to the main door.

A. NEW options of `room.glazed_entrances[]` in recipe/viewer.py. Defaults must reproduce today's look.
  - `glass_opacity` (default 0.14) and `glass_reflect` (default 1.2): opacity and environment-reflection strength of the clear glass panes.
  - `door_strip_color` (default #f2f6f8), `door_strip_opacity` (default 0.26): the frosted glass in the door leaf.
  - `door_color`: colour of the door wood (default: what it is today).
  - `door_bands: n` (default 0 = today's leaf). With n > 0 the leaf is rebuilt: two slim wooden stiles (width = min(0.075 m, 9 % of the leaf width), full leaf height); a thin wooden top rail (3.5 % of the leaf height) between them; the rest of the height is divided into 2n equal bands between the stiles, alternating from the bottom: wood, frosted glass, wood, glass … so a glass band is on top. Glass bands are thin (12 mm) panes of the frosted door glass. Today's stiles, rails and three glass strips are NOT built in this mode. Around the leaf add a wooden frame in the door wood: two jambs 5.5 cm wide just outside the door opening, as tall as the door plus the head, and a head piece across the top, slightly deeper than the metal mullions.
  - `door_plates` (default true): on both faces of the leaf a metal kick plate (94 % of the leaf width, 0.2 m high, near the bottom) and a push plate (0.09 x 0.3 m above the handle on the lock side), in the handle metal. `false` leaves them out. In both cases add an overhead door closer on the room side: a small metal body (0.26 x 0.055 x 0.05 m) near the top of the leaf on the hinge side and a thin arm (0.34 m) just above the leaf.
  - `foyer_brightness` (default 1): multiplies the emissive intensity of all the lobby's own materials (floor, ceiling, walls, light panels, far exterior window, lobby columns).
  - `foyer_detail` (default true): the lobby reads as a place. All of it is built inside the existing foyer group, in its local frame (x across from -halfW to +halfW, floor to ceiling in y, z from the glass (0) back to -foyer depth), with small generated canvas textures:
      · floor: a 4 x 4 grid of pale warm-grey tiles with slightly varying brightness and darker joints, repeated every 2.4 m, used as colour and emissive map of the foyer floor (emissive about 0.7 of a mid grey, roughness 0.35);
      · far windows: a street picture (pale blue sky fading to off-white, a row of light grey building blocks of random width and height each with a grid of small dark windows, a grey road strip along the bottom) as colour and emissive map of the exterior window plane; its emissive intensity is multiplied by `exterior_brightness` (default 0.62);
      · a red-brick pier 0.62 m square, floor to ceiling, at x = -0.72 halfW, half way back (brick canvas: staggered courses in four brick reds on dark mortar, slightly emissive so it is readable);
      · a counter on the right at x = +0.45 halfW, 70 % back: dark body about min(2.6 m, 30 % of the foyer width) wide, 1.05 m high, 0.7 m deep, with a light top slab;
      · on each side wall a wooden door slab (0.95 m wide, 2.1 m high) and a notice board;
      · a 4 x 3 grid of small bright ceiling spots (discs of 0.07 m radius just under the foyer ceiling);
      · a low bench with a light top near the far wall;
      · the foyer ceiling and walls a little less bright than today (emissive x 0.8 and x 0.85).
Put a one-line comment naming each new key where it is read (SPEC.md cannot be edited in this workflow).

B. scene.json: add to BOTH entries of room.glazed_entrances:
  "foyer_brightness": 0.48, "foyer_image_brightness": 1.7, "glass_opacity": 0.1, "glass_reflect": 0.9, "door_color": "#e8c9a0", "door_strip_color": "#9aa1a8", "door_strip_opacity": 0.8, "exterior_brightness": 0.6, "door_bands": 4, "door_plates": false
(the angles, heights, bays, frame_color, wood_texture and foyer_depth_m stay as section 1 set them: main entrance door at 117.5 deg, second at 171.3 deg).
The left aisle must face the main door: the aisle angle is the door's bearing from the SEATING centre (0, -2.5): the door stands at 11.96*(cos 117.5°, sin 117.5°) = (-5.52, 10.61), so angle = atan2(10.61 + 2.5, -5.52) = 112.8 deg. Check that the seat array's second aisle is 112.8 with width 1.0 and leave it so.
Do NOT touch `generate`. Change nothing else.

RESULT TO CHECK
From the top walkway: a banded oak-and-frosted-glass door in an oak frame, glass bays left and right, a bright lobby with tiled floor, brick pier, counter and a pale street beyond; nothing blown out to pure white over large areas; from the photo viewpoint the entrance upper left shows the banded door clearly.
