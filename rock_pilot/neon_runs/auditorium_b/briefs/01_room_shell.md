SECTION 1 of a rebuild of the auditorium scene: THE ROOM SHELL (size, walls, ceiling, lights, signs, camera, projector).

Images attached: the first two screenshots (labelled "screenshot from the person") show the approved room this section must reproduce (ignore the chairs and stairs in them; those come in later sections). The reference photo is the real hall.

WHAT THE APPROVED ROOM LOOKS LIKE
A compact half-round lecture hall, much smaller than the present one: the curved back wall has a radius of 11.96 m about the point (0, 0) and the ceiling is 5.57 m high. The wall is clad in narrow vertical brushed-metal panels, mid-dark grey, softly lit from above. The ceiling is a plain warm beige-grey surface that is clearly lit (it must not be dark), with small round white downlights glowing in it in four half-rings. Under the ceiling, on the curved wall near the doors, each wall-side downlight throws a soft warm scallop of light on the wall. The carpet is very dark blue-black. Three small green exit signs hang high on the wall. A white projector hangs on a thin ceiling pole right of the main door, lens turned toward the stage.

A. NEW in the page builder (recipe/viewer.py). Other scenes that do not use these keys must look exactly as before.

A1. `room.ceiling_glow` (number, 0 = off). The ceiling gives back bounce light: its material gets an emissive colour equal to `room.ceiling` with emissive intensity = this number. Apply it to the room's ceiling material after the room is built.

A2. Top-level `downlights`: `{"y": m, "radius_m": m, "color": "#hex", "intensity": k, "center": [x, z], "rings": [{"r": m, "n": count, "a0_deg": d, "a1_deg": d}], "wall_wash": {...}}`.
Every ring puts `n` flat glowing discs at height `y`, facing down (visible from below), evenly spread on a circle of radius `r` about `center` (default [0, 0]) from angle `a0_deg` to `a1_deg` (angles measured like everywhere else: from +X toward +Z; a ring with one disc puts it in the middle). All discs are ONE instanced mesh: a circle of radius `radius_m` (default 0.07) with an unlit (basic) material whose colour is `color` (default #fff6e6) multiplied by `intensity` (default 4), drawn on both sides, no fog, never frustum-culled. They add no real light; `room.lights` does the lighting.

A3. `downlights.wall_wash`: `{"radius": m, "n": count, "a0_deg": d, "a1_deg": d, "width_m": w, "height_m": h, "strength": s, "color": "#hex"}`. `n` upright planes of size `width_m` x `height_m` stand just inside a round wall of that radius (use radius minus 0.05 m) about the downlights' `center`, evenly spread from `a0_deg` to `a1_deg`, each facing the room centre, with its top edge 0.02 m below `downlights.y`. They are drawn additively (additive blending, transparent, no depth write, no fog, both sides, one instanced mesh, drawn after the wall) with colour = `color` (default #ffe6c4) times `strength` (default 0.5) and a small generated greyscale texture (64 x 128 is enough) that is the scallop of a downlight on a wall: bright near the top, fading to nothing toward the bottom, narrow at the top and widening downward. A good formula, with u from -1 to 1 across and v from 0 at the top to 1 at the bottom: half-width = 0.12 + 0.8*sqrt(v); side = max(0, 1 - (|u|/half-width)^2); fall = (1 - v)^1.6 * min(1, v/0.05); brightness = side * fall.

Put a one-line comment above each of the three additions that names the key and its fields (SPEC.md cannot be edited in this workflow, so the comment and this text are the contract).

B. scene.json: set exactly these values (keys that already exist keep their names; do NOT touch `generate`, and do not add keys that are not listed here).

camera: position [7.28, 2.5, 2.54], target [-1.91, 1.4, 6.32], fov 37.1
exposure: 0.9
room.x [-11.96, 11.96]; room.z [-6.6, 11.96]; room.back_arc {center [0, 0], radius 11.96, segments 96}; room.height_m 5.57
room.floor "#10101c"; room.floor_material.color "#10101c" (its other fields stay)
room.walls "#6e6d69"
room.wall_panels: texture "metal_brushed", color "#555453", panel_width_m 0.36, seam_width_m 0.014, metalness 0.5, roughness 0.42, tile_m 1.2, panel_variation 0.04, normal_scale 0.65, env_map_intensity 0.5
room.ceiling "#b5a398"; room.ambient 0.07; room.ceiling_glow 0.45
room.lights (replace the list; every colour "#fbfaf8" and range_m 30 unless stated):
  [0, 5.27, 3.96] intensity 0.975; [-6.51, 5.27, 6.79] 0.895; [6.51, 5.27, 6.79] 0.803; [0, 5.27, 9.62] 0.803; [-8.49, 5.27, 2.83] 0.711; [8.49, 5.27, 2.83] 0.711;
  [7.9, 3.3, 3.3] colour "#fff1dc" intensity 0.3 range_m 4.5; [6.5, 2.3, 4.0] colour "#ffeedd" intensity 2.0 range_m 2.6; [6.2, 3.0, 1.6] colour "#fff1dc" intensity 0.9 range_m 3.0
room.exit_signs (width_m 0.3, height_m 0.15, depth_m 0.04 each): angle_deg 118.9, y 5.47, style "exit"; angle_deg 145.7, y 5.43, style "arrow_left"; angle_deg 172.0, y 5.27, style "exit"
room.glazed_entrances[0]: a0_deg 106.2, a1_deg 130.3, door_angle_deg 117.5, y_bottom 2.71, y_top 5.45, door_width_m 0.9, door_height_m 2.2, left_bays 2, right_bays 2, frame_color "#7d8083", foyer_depth_m 6.0
room.glazed_entrances[1]: a0_deg 168.0, a1_deg 174.6, door_angle_deg 171.3, y_bottom 2.71, y_top 5.45, door_width_m 0.9, door_height_m 2.2, left_bays 0, right_bays 0, frame_color "#7d8083", foyer_depth_m 3.0
(new top-level) downlights: y 5.55, radius_m 0.06, intensity 5, rings [{r 4.0, n 8, a0_deg 10, a1_deg 170}, {r 7.0, n 14, a0_deg 6, a1_deg 174}, {r 10.0, n 20, a0_deg 4, a1_deg 176}, {r 11.4, n 26, a0_deg 3, a1_deg 177}], wall_wash {radius 11.96, n 26, a0_deg 108, a1_deg 177, width_m 1.1, height_m 1.3, strength 0.4, color "#fff1dc"}
(new top-level) light_tweaks: {"contrast": 1.25}
pieces "projector": height_m 0.6, pos [-1.38, 3.55, 3.38], y 3.55, yaw_deg 175, "lod": "near" (so the detailed mesh is used), ceiling_pole unchanged
pieces "seat" (only so the seats fit the smaller room for now; the seating itself is rebuilt in the next section): height_m 0.84; arc_array.center [0, -2.5], r0 5.8, rows 12, row_spacing 0.66, row_rise 0.213, a0 1.1, a1 176, spacing 0.5, aisles [{angle 62, width 1.05}, {angle 112.8, width 1.0}], step_color "#2c2e34", step_material {texture "carpet_beige", desaturate 1.0, color "#2c2e34", tile_m 0.55, roughness 0.95, normal_scale 2.2, metalness 0.0}, outer_radius 14.6

RESULT TO CHECK
From the photo viewpoint: the grey panelled curved wall close behind the seats, the glazed main entrance upper left, the second door at the far right edge, the white projector on its pole in the upper right, a lit beige ceiling with rows of small bright white dots, warm light scallops on the wall beside the entrances, three green exit signs.
