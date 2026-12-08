## scene.json (one per photo, in rock_pilot/scenes/<name>/; paths relative to that folder)
three.js axes: Y up, metres, sea/zero level y = 0, the photographer's camera looks along -z.
{
 "photo": "photo.png",
 "camera": {"pos": [0, 8.6, 0], "pitch_up_deg": 3.3, "vfov_deg": 22},
 "sun": {"azimuth_deg": -125, "elevation_deg": 10},   // dir to sun = (sin a cos e, sin e, -cos a cos e)
 "exposure": 1.0,
 "rock_tint": "#e2c8ae",                               // optional multiply colour for kind "rock"
 "sky": {"mode": "sunset"} | {"mode": "fog", "color": "#eef0ea", "density": 0.010},
 "sea": true | false,
 "terrain": null | {"color": "#27352a", "x": [-200, 200], "z": [-20, -420], "y_at_near": -30, "rise_per_m": 0.32, "cross_rise_per_m": 0.05, "noise_m": 5, "seed": 3},
 "generate": [ {"name": "dome", "kind": "rock"|"tree", "desc": "<which object in the photo, in words>", "faces": 400000, "tris": 150000, "target_rgb": [0.37, 0.33, 0.285]} ],
 "pieces":  [ {"name": "dome", "file": "meshes/dome.glb", "pos": [x, y, z], "yaw_deg": 0, "scale": 31 | [sx, sy, sz], "kind": "rock", "to_sea": true} ],
 "scatter": [ {"files": ["meshes/pine_a.glb", "meshes/fir_a.glb"], "weights": [2, 1], "count": 350, "x": [-150, 150], "z": [-40, -380], "height_m": [18, 36], "min_gap_m": 5, "seed": 1, "tint": "#ffffff"} ],
 "assets": null | {"file": "assets.glb", "lighthouse_pos": [x, y, z] | null, "on_piece": "dome", "sink_m": 0}
}
Every mesh file is recentred by the viewer (bbox centre at x = z = 0, lowest point y = 0) before scale, yaw, translate. Generated meshes are about 1 unit in their largest dimension, Y up after the GLB node rotation.

## Addition: kind "tree_card"
The 3D generator cannot make conifer foliage (it returns a trunk with a few sprigs), so trees are image cards. A `generate` entry of kind "tree_card" produces `meshes/<name>.png`: an RGBA cutout of one tree (transparent background, trimmed to the tree's bounding box, trunk base at the bottom edge, 1024 px tall). In `scatter.files` a `.png` file means: draw that tree as 3 vertical crossed planes (0, 60, 120 degrees) textured with the card.

## Addition: "library" fallback (free CC0 models from Poly Haven) and tree cards
When the 3D generator cannot make an object class (conifers: it returns a trunk with a few sprigs), the scene takes a similar asset from a library instead:
 "library": [ {"name": "fir", "source": "polyhaven", "asset": "fir_sapling_medium", "as": "card"} ]
`recipe/library.py <scene folder>` downloads the asset's glTF (1k textures) into `<scene>/library/<asset>/` and runs `recipe/card_render.py` in Blender, which renders every tree variant in the file (each mesh object is one variant; these library trees have 0.4-8 million polygons, far too heavy to instance) to an RGBA image card `meshes/<name>_<i>.png` (transparent background, trimmed to the tree, trunk base at the bottom edge, 1024 px tall).
In `scatter.files` a `.png` entry is a tree card, drawn as 3 vertical crossed planes (0, 60, 120 degrees); an entry may be a glob such as "meshes/fir_*.png", expanded by viewer.py to the files that exist (each gets the weight of its glob entry).
Poly Haven API (header `User-Agent: scene-pipeline` required; no key): GET https://api.polyhaven.com/files/<asset> returns JSON; `["gltf"]["1k"]["gltf"]` = {"url": <.gltf url>, "include": {"<relative path>": {"url": ...}, ...}} (the .bin and the textures, to be saved at those relative paths next to the .gltf).

## Addition: generated buildings and people as pieces (no separate assets file)
 pieces: {"name": "lighthouse", "file": "meshes/lighthouse.glb", "kind": "building", "height_m": 15, "pos": [x, y, z], "yaw_deg": 0, "on_piece": "dome"}
   scaled uniformly so its height is height_m; `pos` is where its base centre must be (from the photo); the host piece `on_piece` is slid and lifted so its flattest high spot sits under the base (the existing seating logic), small gaps closed.
 pieces: {"name": "couple", "file": "meshes/couple.glb", "kind": "person", "height_m": 1.75, "pos": [x, 0, z], "yaw_deg": 0}
   scaled uniformly to height_m, dropped onto the ground below (rock or terrain) after buildings are seated; y of pos is ignored.
 generate entries may have kind "building" or "person" (no target_rgb: colours are kept).
 "assets" stays supported but is null in new scenes. The first building is the reference for the Orbit/Back/Drone/Standing/Top views.

## Pixel to world (for planning positions from the photo)
u, v = pixel position as fractions of width and height (v down), A = width/height, t = tan(vfov/2), p = pitch_up. Ray in camera space: (x, y, z) = ((2u-1) t A, (1-2v) t, -1); rotate about the x axis by p: y' = y cos p + sin p, z' = -cos p + y sin p ... (i.e. y' = y cos p - z sin p with z = -1, z' = y sin p + z cos p). World point at range d (metres along -z): camera.pos + (x, y', z') * d / (-z').

## Addition: "sea_level_m" and hidden UI
 "sea_level_m": 2.0   // optional, default 0: the water surface is drawn at this height (covers low, flat skirts of the rock base). The wet band on rock, groundPiece depth and the camera floor follow it.
The viewer's control panel is hidden by default; `?ui=1` in the URL or the H key shows it.

## Addition: library trees as real meshes with two levels of detail
 "library": [ {"name": "fir", "source": "polyhaven", "asset": "fir_sapling_medium", "as": "mesh"} ]
`library.py` runs `recipe/tree_lod.py`, which writes for every variant i of the asset two GLB files: `meshes/<name>_<i>_near.glb` (about 30,000 triangles) and `meshes/<name>_<i>_far.glb` (about 7,000 triangles). Both are real 3D trees (trunk, branches, thinned and enlarged twig cards with an alpha-masked texture), Y up after export, base at the origin.
 scatter: {"files": ["meshes/fir_*_near.glb", "meshes/pine_*_near.glb"], "weights": [3, 2], "lod_far_m": 110, ...}
   an instance farther than lod_far_m from the photo camera is drawn with the sibling file whose name has `_far` in place of `_near` (if it exists). Without lod_far_m every instance uses the listed file.
"as": "card" (image cards) stays supported but is a last resort: cards look like paper when the camera moves.
Facts about the Poly Haven tree files (measured): one glTF holds 3 variants as separate mesh objects named `<asset>_a_LOD0`, `_b_LOD0`, `_c_LOD0`, Z up in Blender, 6-19 m tall, standing side by side (not at the origin); 0.4 to 4.2 million polygons each, of which about 98% belong to the twig material (name contains "twig"): thousands of small separate needle-twig cards; the rest is bark, trunk and branch materials. The twig material's base-colour image has an alpha channel on some assets (fir) and not on others (pine: twig colour image is 4-channel but opaque, the needles are geometry).

## Addition: interiors ("room") and regular layouts
 "room": {"x": [-14, 14], "z": [6, -40], "height_m": 9, "floor": "#3a3d42", "walls": "#1b1c20", "ceiling": "#101114", "ambient": 0.5, "lights": [ {"pos": [0, 8.5, -12], "color": "#fff1dd", "intensity": 1.0, "range_m": 40} ], "floor_rise_per_m": 0.0}
When `room` is present the scene is indoors: no sky dome, no sun, no sea, no terrain, no fog; the page background is the ceiling colour. The room is a closed box seen from the inside (floor at y = 0 at z = room.z[0]; with `floor_rise_per_m` the floor is a ramp that rises by that many metres per metre travelled toward z[1], used for raked seating; pieces and scatter stand on that floor). Lighting: a hemisphere/ambient light scaled by `ambient` (0..1) plus one point light per entry of `lights` (soft shadows from the first two). Every view (Photo, Orbit, Drone, Walk, Top) stays inside the box; Top and Drone look down from just under the ceiling. Pieces with `to_sea` are ignored indoors; pieces rest on the floor unless they have `y`.
 scatter entry option "layout": "rows" with {"rows": 12, "per_row": 18, "row_gap_m": 0.95, "seat_gap_m": 0.55, "origin": [x_centre, z_first_row], "row_dir_deg": 0, "face_deg": 180, "aisles_after": [6, 12], "aisle_m": 1.2, "curve_m": 0}: instead of random positions the instances form straight rows: row r lies along x (rotated by row_dir_deg about Y around origin) at z = origin z - r*row_gap_m (rows go away from the camera when row_gap_m > 0, toward it when negative), `per_row` instances spaced `seat_gap_m` centred on origin x, with an extra `aisle_m` gap after the listed seat indexes, optional `curve_m` (sagitta: the row ends bend toward -z*sign by that much); all instances share the same yaw `face_deg` (0 = the model's front toward -z, 180 = toward the camera) and the same height `height_m[0]`; no random colour variation. `count`, `x`, `z`, `min_gap_m` are ignored for rows.
A piece may also have "yaw_deg" and "y" (metres above the floor/zero level, for hung objects).

## Addition: library sky (real cloud panorama)
 library entry: {"name": "sky", "source": "polyhaven", "asset": "<id from polyhaven_skies.txt>", "as": "sky"} -> library.py downloads the asset's tonemapped JPG panorama (API `files/<asset>` key "tonemapped".url) to `library/`, resizes it to 4096x2048 JPEG quality 88 and writes `meshes/<name>.jpg` (credit added to CREDITS.txt).
 sky: {"mode": "hdri", "file": "meshes/sky.jpg", "rotation_deg": 0, "intensity": 1.0, "color": "#c9d0dc", "density": 0.0}
The viewer embeds the JPG and uses it as an equirectangular background (sRGB), rotated by rotation_deg about Y (rotation 0 puts the panorama's centre column in the -z direction, i.e. in front of the photo camera), and as the environment map (PMREM) with environment intensity 0.7 * intensity, so objects receive the sky's soft light; the directional sun still comes from `sun` (set its azimuth and rotation_deg so the panorama's sun or brightest area agrees with `sun`). `color` and `density` add optional exponential fog (haze that blends distant objects into the horizon; density 0 = none). No procedural sky dome in this mode.

## Addition: invented surroundings (the scene is orbitable)
 generate entry option "source": "invented" (default "photo"): the object does NOT appear in the photograph. pieces.py sends the photograph to the image model as a style reference only and asks it to paint a new object described by `desc`, belonging to the same place (same rock/snow/vegetation/materials, season and weather) under the usual isolation rules; from there the mesh is made as for any other entry. Same cost as a photo entry.
 Every cutout (photo or invented) must show the object whole, like a scale model on a white table: white margin on all four sides, the object's own slopes or walls descending to its base, nothing cut by the frame. pieces.py checks this (non-white pixels touching the left, right or top frame edge, or a wide flat cut along the bottom) and repeats the cutout with a stricter request up to 2 more times.

## Addition: light copies of generated meshes and the triangle budget
 Every generated mesh `meshes/<name>.glb` also gets `meshes/<name>_far.glb`: the same mesh at tris/12 (at least 3000 triangles) with a 512 px texture (prep.py optional 8th argument: maximum texture size in pixels).
 Viewer: each mesh file is embedded and parsed once; all pieces using the same file share its geometry and materials. Triangle budget for pieces: 2,500,000. When the sum over all placed pieces exceeds it, pieces switch to their `_far` file (when it exists) starting from the one farthest from the photo camera until the sum is within budget. A piece may force this with "lod": "far" (use for middle- and far-ring repeats) or forbid it with "lod": "near".
 Terrain mesh: at most 256 x 256 segments whatever its size.

## Addition: library trees as slab impostors (replaces the thinned meshes of "as": "mesh")
Thinning the twig cards made skeletal, fake-looking trees. The library trees at full detail are photorealistic, so their look is baked instead of thinned. For "as": "mesh" `library.py` now runs `recipe/tree_slabs.py <gltf> <out_dir> <name>`, which writes for every variant i:
 `meshes/<name>_<i>_near.glb`: the real trunk and branch geometry (every material whose name does not contain "twig" or "leaf"/"needle", decimated to about 5,000 triangles, own textures at 512 px) plus the foliage as SLABS: for each of 6 azimuths (0, 30, 60, 90, 120, 150 degrees) the tree is cut into 5 slabs of equal thickness along the view direction and each slab is rendered orthographically (camera clip_start/clip_end select the slab; only twig/foliage materials visible; transparent film; flat white ambient light so the image is close to albedo with soft occlusion) into one cell of a single 2048 x 2048 RGBA atlas (8 columns x 4 rows of 256 x 512 cells, 30 used); the GLB holds 30 upright quads, each at its slab's centre plane, perpendicular to its view direction, sized to the tree's extent in that view, textured with its cell, material alpha mode MASK cutoff 0.4, double sided, roughness 0.9, metallic 0. Vertex normals of the quads are not the plane normals: each vertex normal points from the tree's axis outward and upward (normalize((x, 0, z) relative to the trunk axis + (0, 0.6 * radius, 0)) in Y-up terms) so the planes shade as one soft volume.
 `meshes/<name>_<i>_far.glb`: 3 full-tree quads (azimuths 0, 60, 120; whole tree including trunk in each image, 256 x 512 cells in a 1024 x 512 atlas), same material rules and normals.
Both Y up after export, trunk base at the origin, real height in metres.

## Addition: scatter "foliage_rgb" (colour match for library trees)
 scatter entry option "foliage_rgb": "#1f4a3c": the average colour the foliage of this group should have on screen in neutral light (sample it from the photo's nearest, least fogged trees). viewer.py measures, for every tree file, the mean colour of the opaque pixels of its foliage atlas (linear), and the page sets the foliage material colour multiplier per file to foliage_rgb(linear) / mean(linear), each channel clamped to 0.2..6, so dark library textures can be brightened and shifted in hue. Per-instance variation of +-8 percent stays. Wood (non-alpha-masked) materials are not affected. When both `tint` and `foliage_rgb` are present, foliage uses foliage_rgb and wood uses tint.

## Addition: scatter "taper" and "width_scale" (conifer silhouette)
 scatter entry options "taper": 0..0.95 (default 0) and "width_scale": number (default 1). Library trees often have a broad, round crown; a spruce or fir in a photo is a narrow spire. For every tree file of the group the page clones the geometries (near and far copies, foliage and wood) once per (file, taper, width_scale) and moves the vertices in the tree's local space, around the trunk axis (local x = 0, z = 0, y up, base at y = 0, full height H = bounding box max y): t = clamp((y - 0.12 H) / (0.88 H), 0, 1); f = width_scale * (1 - taper * t); x *= f; z *= f. Then recompute bounding volumes (normals stay). Result: the crown is widest low and comes to a point at the top. Works with the foliage slabs because every slab is a vertical quad. Groups with taper 0 and width_scale 1 keep sharing the original geometry.
