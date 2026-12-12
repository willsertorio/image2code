SECTION 3 of a rebuild of the auditorium scene: THE CHAIR (a generated tip-up chair mesh, instanced with shared side panels and shader-drawn cloth).

(Note for the step that chooses the files: the whole text of this tweak is handed to every edit anyway, so keep each per-file brief to two or three short sentences and use no double-quote characters inside it.)

Images attached: the first two screenshots (labelled "screenshot from the person") show the approved chairs close up and across the hall.

WHAT THE APPROVED CHAIRS LOOK LIKE
Real fixed auditorium seating: every chair has a rounded royal-blue upholstered back in a light oak shell, the seat pan tipped up, slim wooden armrests on wooden side panels that go down to small steel feet. Neighbouring chairs SHARE one side panel: between two seats there is exactly one panel with one armrest, never two panels side by side and never a gap. The blue is woven cloth: seen close it shows a fine thread pattern and a soft mottling, with a slight sheen; no baked scratches or stains. Seen from behind (the photo view looks over the backs of the nearest row) the back shells are plain light wood, never blue.

ASSET: `meshes/chair_tipup.glb` (already in the scene's meshes folder; one chair, front toward +Z, one baked colour texture: blue cloth, oak wood, grey steel). Its side panels are the outermost parts in X.

A. NEW in recipe/viewer.py: `arc_array.seat_model` with `"type": "mesh"`. When present, the seats of that arc array are drawn by this block INSTEAD of the generic instancing of the piece (the generic path stays for arrays without seat_model). Keys:
`seat_model: {"type": "mesh", "file": optional (default: the piece's `file`), "yaw_deg": 0, "panel_cut": 0.775, "panel_center": 0.915, "z_offset": 0, "wood": {"mesh_tint": "#hex", "roughness": 0.6}, "fabric": {"mesh_color": "#hex", "thread_m": 0.0032, "weave": 0.55, "melange": 0.3, "sheen": 0.5, "sheen_color": "#8fa6e8"}}`

A1. Prepare the geometry once. Load the GLB, bake each mesh's world matrix (and `yaw_deg` about Y) into a non-indexed copy of its geometry (positions, normals, uvs), keep its colour texture. Take the bounding box of all of it: centre in X and Z, half width halfW (half the X size), bottom minY.
  Scale k = spacing / (2 * panel_center * halfW): the side panels' centre lines sit at panel_center * halfW from the middle, so after scaling they are exactly one seat `spacing` apart and a neighbour's panel lands exactly on this seat's panel.
  Armrest top: the highest Y among all vertices whose |x - centreX| > 0.95 * halfW, plus 1 % of the mesh height.
  Split the triangles into three sets by triangle centroid: RIGHT panel = centroid x beyond +panel_cut*halfW AND the whole triangle at or below the armrest top; LEFT panel = the same on the -x side; BODY = everything else (so the back shell, which is wide but higher than the armrests, stays whole in the body).
  Write each set as its own geometry with positions re-based and scaled: ((x - centreX)*k, (y - minY)*k, (z - centreZ)*k + z_offset): the chair then stands on y = 0 centred on its seat position, in metres. `height_m` of the piece is not used for mesh seats.

A2. Instancing. Body and LEFT panel: one instance per seat. RIGHT panel: only for seats that are the open end of a run on their right-hand side. A "run end" is a seat that has no neighbour in the same row within 1.6 * spacing (times the seat's row scale) on one side but has one on the other; which local side is open is found by projecting the vector from the neighbour to the seat on the seat's local +X axis (for a seat with yaw y that axis is (cos y, 0, -sin y)): positive = its +X side is open. Keep this list of run ends with their open side (+1 / -1); section 4 will use it. Every instance: position of the seat, rotation about Y by the seat's yaw, uniform scale = the seat's row scale. Cast and receive shadows.

A3. One material for all three parts: a physical material with the baked texture as colour map, white base colour, sheen from `fabric.sheen` (sheen roughness 0.55, sheen colour `fabric.sheen_color`). Its shader is extended (onBeforeCompile) so the texture acts as a MASK:
  - c = the base colour right after the map is applied. Cloth mask F = smoothstep(0.015, 0.06, c.b - max(c.r, c.g)) (where the bake is blue). Steel mask M = (1 - F) * (1 - smoothstep(0.03, 0.09, max(c) - min(c))) * smoothstep(0.10, 0.22, max(c)) (grey and not dark).
  - Woven cloth, computed from the seat's own local position P (pass the object-space position from the vertex shader, so the pattern is fixed to each seat): q = (P.x + 0.71*P.z, P.y - 0.71*P.z) / thread_m. The weave is a checkerboard of over/under threads: where floor(q.x) + floor(q.y) is even use 0.5 + 0.5*sin(2*pi*q.x), where odd use 0.5 + 0.5*sin(2*pi*q.y); call it th. Fade it out before it would shimmer: fade = clamp(1 - 1.1*max(fwidth(q.x), fwidth(q.y)), 0, 1). Melange (soft mottling that still reads from across the room): mel = 0.6*valueNoise(q*0.11) + 0.4*valueNoise(q*0.031), a smooth 2-D value noise in 0..1. Cloth colour = mesh_color * (1 + fade*(th - 0.55)*weave + (mel - 0.5)*melange).
  - Rear of the back shell is always wood: in the vertex shader B = 1 - smoothstep(-0.5, -0.15, local normal.z) (1 where the surface faces backward). Where F and B are both high, replace the bake's blue by a plain oak colour (0.66, 0.40, 0.18 linear) and then multiply F by (1 - B), so cloth that the bake smeared round the edge onto the back is painted out.
  - Final base colour = mix(woodColour * mix(mesh_tint, white, M), clothColour, F), where woodColour is the baked colour (or the oak replacement just described).
  - Roughness = mix(mix(wood.roughness, 0.45, M), 0.97, F); metalness = 0.55 * M; the sheen colour is multiplied by F so only cloth has sheen.

A4. Python side of viewer.py: `seat_model.file` (when given and different from the piece's file) must be embedded in the page like any piece file.

Put a short comment above the block that names the keys (SPEC.md cannot be edited in this workflow; the comment and this text are the contract).

B. scene.json, piece "seat": file "meshes/chair_tipup.glb"; add inside arc_array:
  "seat_model": {"type": "mesh", "folded": true, "scale": 0.82,
    "wood": {"texture": "wood_caramel", "color": "#ffe6c8", "tile_m": 0.35, "roughness": 0.6, "normal_scale": 0.06, "brightness": 1.75, "grain": 0.15, "desaturate": 0.1, "mesh_tint": "#c4b6a6"},
    "fabric": {"texture": "fabric_weave_grey", "color": "#2a50b4", "tile_m": 0.09, "normal_scale": 2.4, "brightness": 1.6, "sheen": 0.3, "thread_m": 0.005, "melange": 0.18, "weave": 0.7, "mesh_color": "#1f305f"},
    "metal_color": "#303236"}
(Only type, wood.mesh_tint, wood.roughness and the fabric fields mesh_color, thread_m, weave, melange, sheen are read by the mesh seat; the others are kept for the record.) Do NOT touch `generate`. Change nothing else.

RESULT TO CHECK
Rows of chairs standing shoulder to shoulder with ONE wooden side panel and armrest between neighbours, a panel on both outer ends of every run, royal-blue woven backs and tipped-up seats, light oak shells; from the photo viewpoint the nearest row shows plain light-wood backs with a thin blue rim on top.
