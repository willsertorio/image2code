SECTION 8 of a rebuild of the auditorium scene: THE BACK WALKWAY: handrail and a row of loose chairs.

(Note for the step that chooses the files: the whole text of this tweak is handed to every edit anyway, so keep each per-file brief to two or three short sentences and use no double-quote characters inside it.)

Images attached: the first two screenshots (labelled "screenshot from the person") show the approved walkway at the top of the hall, seen toward the main entrance.

WHAT IT LOOKS LIKE
Behind the last fixed row, along the curved back wall, runs a slim round steel handrail on thin posts, about 0.9 m above the walkway. Behind the rail, against the wall, stands a single curved row of simple loose chairs (not the fixed tip-up seating): each has a light oak back shell with a blue pad, a flat blue seat cushion and four thin dark metal legs; no armrests, no side panels. The row is interrupted in front of both doors and beside the main entrance.

A. NEW in recipe/viewer.py.
A1. Top-level `rails`: `[{"center": [x, z], "radius": m, "a0_deg", "a1_deg", "y": m (height of the rail's centre line), "tube_m": tube radius (default 0.02), "color": "#hex", "post_every_deg": 6, "post_h": 0.9}]`: a horizontal round tube following the arc of that radius about `center` from a0 to a1 (angles as everywhere: from +X toward +Z), in brushed steel (colour default #b9bcc0, roughness 0.35, metalness 0.85), casting shadows; plus a thin vertical post (radius 0.8 x tube) every `post_every_deg` from a0 to a1 inclusive, hanging from the rail down `post_h`.
A2. `arc_array.seat_model` with `"type": "tip_up"` and `"loose": true`: a simple PARAMETRIC chair built from a few clean shapes and instanced over the array's seat positions instead of the piece's mesh (so the piece's GLB is not drawn for this array). Dimensions for scale 1, chair facing +Z, origin on the floor under its middle; the whole chair is multiplied by `seat_model.scale` (and by the row scale):
   - back shell (wood): a thin panel 0.50 m wide, 0.80 m tall, 14 mm thick, with generously rounded top corners (radius about 0.21 m) and gently bowed so its side edges come about 0.07 m forward; its bottom edge at height 0.155 m, about 0.14 m behind the origin, leaning back 9 degrees;
   - back pad (fabric): the same shape a little smaller (0.455 x 0.58 m, 55 mm thick), lying on the front of the shell, bottom at 0.36 m;
   - seat cushion (fabric): 0.45 m wide, 0.43 m deep, 0.11 m thick with rounded corners; with `folded: false` it lies nearly flat (front edge slightly higher) at about 0.43 to 0.47 m height, reaching from 0.30 m in front of the origin back to the backrest; with `folded: true` it would stand tipped up against the back (not needed here);
   - four legs (metal): square 22 mm bars 0.44 m tall at x = ±0.21 m and z = +0.22 m and -0.12 m.
   Materials: wood = standard material, colour `wood.color` times `wood.brightness`, roughness `wood.roughness`, with the PBR set `wood.texture` (tile `wood.tile_m`, normal strength `wood.normal_scale`); fabric = physical material, colour `fabric.color` times `fabric.brightness`, roughness 0.95, sheen `fabric.sheen`, with the PBR set `fabric.texture` (tile `fabric.tile_m`, normal strength `fabric.normal_scale`); metal = `metal_color`, roughness 0.5, metalness 0.55. Three instanced meshes (wood, fabric, metal), cast and receive shadows.
   Python side of viewer.py: `seat_model.wood` and `seat_model.fabric` must be added to the surface PBR sets embedded in the page.
Put a one-line comment naming the keys above each block (SPEC.md cannot be edited in this workflow).

B. scene.json.
B1. Add top-level "rails": [{"center": [0, 0], "radius": 11.5, "a0_deg": 62, "a1_deg": 176, "y": 3.6, "tube_m": 0.02, "post_every_deg": 14, "post_h": 0.9, "color": "#8a8c8e"}]
B2. Add a third entry to `pieces` (do NOT add anything to `generate`): name "loose_chairs", file "meshes/seat.glb", kind "building", height_m 0.84, pos [0, 0, 0], yaw_deg 0, with
  "arc_array": {"center": [0.0, 0.0], "r0": 11.72, "rows": 1, "row_spacing": 0.88, "row_rise": 0, "a0": 68, "a1": 176, "spacing": 0.5,
    "aisles": [{"angle": 117.5, "width": 2.2}, {"angle": 171.3, "width": 2.0}, {"angle": 130.8, "width": 1.7}], "face": "center", "base_y": 2.9, "outer_radius": 11.96, "step_color": "#0e0f11",
    "seat_model": {"type": "tip_up", "folded": false, "scale": 0.7, "loose": true, "metal_color": "#303236",
      "wood": {"texture": "wood_caramel", "color": "#ffe6c8", "tile_m": 0.35, "roughness": 0.82, "normal_scale": 0.06, "brightness": 1.75, "grain": 0.15, "desaturate": 0.1},
      "fabric": {"texture": "fabric_weave_grey", "color": "#2a50b4", "tile_m": 0.09, "normal_scale": 2.4, "brightness": 1.6, "sheen": 0.5, "thread_m": 0.005, "melange": 0.45, "weave": 0.7}}}
Change nothing else.

RESULT TO CHECK
A thin steel rail with posts along the back of the seating from the right aisle round to the far left; behind it a row of small blue-and-oak chairs on thin legs against the wall, with gaps in front of both doors.
