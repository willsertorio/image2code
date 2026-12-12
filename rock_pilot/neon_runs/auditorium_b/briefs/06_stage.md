SECTION 6 of a rebuild of the auditorium scene: THE STAGE and small stage furniture.

(Note for the step that chooses the files: the whole text of this tweak is handed to every edit anyway, so keep each per-file brief to two or three short sentences and use no double-quote characters inside it.)

Images attached: the first screenshot (labelled "screenshot from the person") shows the approved stage from the middle of the hall.

WHAT IT LOOKS LIKE
In front of the rows lies a large, very low ROUND stage: a disc 9.2 m across and 6 cm high, covered in blue-violet carpet with a visible pile, edged by a thin light metal trim ring that peeks out 1.5 cm all round its rim. On the floor between the stage and the first row stands one small black AV stand: a round foot plate, a thin post, a thicker head.

A. NEW in recipe/viewer.py: top-level `boxes`: `[{"name", "pos": [x, y, z] (centre), "size": [sx, sy, sz], "rot_deg": [rx, ry, rz], "color": "#hex", "roughness": 0.7, "metalness": 0, "radius": m, "cast_shadow": true, "material": {"texture", "desaturate", "tile_m", "normal_scale"}}]`.
  - Each entry is one mesh with a standard material (colour, roughness, metalness), centred at `pos`, rotated by `rot_deg`, casting (unless cast_shadow is false) and receiving shadows.
  - Without `radius` it is a box of `size`. With `radius` it is an upright cylinder (disc) of that radius and height size[1], 64 segments.
  - `material`: a PBR set from recipe/textures (colour, normal and roughness maps, loaded like the floor material, textures cloned) laid on the mesh, repeating every `tile_m` metres (default 0.8) across the larger horizontal extent (the diameter for a disc); normal strength `normal_scale` (default 0.9). The box colour multiplies the texture.
  - Python side of viewer.py: every `boxes[].material` must be added to the surface PBR sets embedded in the page.
  Build the boxes where the other room extras are built, after the room exists. Put a one-line comment naming the keys above the block (SPEC.md cannot be edited in this workflow).

B. scene.json: add top-level "boxes":
  {"name": "stage", "radius": 4.6, "pos": [-0.9, 0.03, -1.8], "size": [9.2, 0.06, 9.2], "color": "#3a3c74", "roughness": 0.9, "material": {"texture": "carpet_beige", "desaturate": 1.0, "tile_m": 0.6, "normal_scale": 1.2}}
  {"name": "stage_trim", "radius": 4.615, "pos": [-0.9, 0.052, -1.8], "size": [9.23, 0.012, 9.23], "color": "#b9bcc2", "roughness": 0.35, "metalness": 0.2}
  {"name": "av_stand0", "pos": [-0.6, 0.42, 2.5], "size": [0.05, 0.7, 0.05], "color": "#060608", "roughness": 0.6}
  {"name": "av_head0", "pos": [-0.6, 0.62, 2.5], "size": [0.09, 0.3, 0.09], "color": "#060608", "roughness": 0.6}
  {"name": "av_foot0", "pos": [-0.6, 0.075, 2.5], "size": [0.24, 0.03, 0.24], "radius": 0.12, "color": "#060608", "roughness": 0.6}
Do NOT touch `generate`. Change nothing else.

RESULT TO CHECK
A big blue-violet carpeted disc with a thin bright rim in front of the first row, partly visible at the lower right of the photo view, and a small black stand on the dark floor in front of it.
