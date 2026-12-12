CORRECTIONS after comparing the rebuilt auditorium with the approved scene (sections 2, 5, 6, 8 and 10). Four small things are off; everything else is right and must stay exactly as it is.

(Note for the step that chooses the files: the whole text of this tweak is handed to every edit anyway, so keep each per-file brief to two or three short sentences and use no double-quote characters inside it.)

Images attached, in this order (each labelled "screenshot from the person"): 1 approved hall, 2 the rebuilt hall from the same spot; 3 approved main door seen from the walkway, 4 the rebuilt one from the same spot.

1. Stage carpet and aisle-stair carpet are too light and too blue (viewer.py). Compare images 1 and 2: the approved stage is a deep, dark blue-violet and the approved stair treads are near-black charcoal; the rebuilt ones are clearly lighter. Cause: for `boxes[].material` and for `arc_array.aisle_stairs.material` the surface colour is divided by the texture's mean brightness before it is used, so the texture no longer darkens it. For these two (and only these two; the tier `step_material` and the room floor stay as they are) the stated colour (`boxes[].color`, `aisle_stairs.carpet_color`) must simply be the material colour, multiplied by the texture as it is: no compensation by the texture's mean.

2. A dark raised platform appears under the loose chairs on the top walkway (viewer.py). Compare images 3 and 4: in the rebuilt scene a black riser about 0.3 m high runs across in front of the main door, under the rail. Cause: an arc array with `base_y` above 0 gets a tier slab for its row 0 even when its `row_rise` is 0. Rule: tier slabs are built only when `row_rise` > 0 (row 0 gets one when `base_y` > 0 AND `row_rise` > 0). The loose-chair row (row_rise 0, base_y 2.9) must have no slab at all; the main seating keeps its row-0 platform.

3. Depth of field (scene.json): in the photo view the middle rows, the back wall and the projector are slightly soft; in the approved scene everything from about the fifth row in front of the camera to the back wall is crisp and only the nearest seat backs are blurred. Set light_tweaks.focus_distance_m to 8 (depth_of_field stays 0.34, contrast stays 1.25).

4. Lobby brightness (scene.json): the lobby behind both glazed entrances is a little too white. Set "foyer_brightness" to 0.42 in both entries of room.glazed_entrances.

Do NOT touch `generate`. Change nothing else.

RESULT TO CHECK
Dark blue-violet stage and near-black stair treads with bright metal edges; no black step under the rail in front of the main door; in the photo view sharp seats and wall from the middle of the hall to the back, blurred seat backs only at the very front.
