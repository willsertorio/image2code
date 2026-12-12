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

## Addition: scenes laid out in Blender ("blender_layout"), photo-matched fog and colour grade
A scene.json may hold `"blender_layout": {"placements": "blender/comp/placements.json", "heights": "blender/comp/terrain_heights.npy", "terrain_x": [-900, 900], "terrain_y": [-840, 960], "lod_far_m": 90}`. Then `terrain`, `scatter`, `pieces`, `generate`, `library` and `camera` of scene.json are ignored and the scene comes from the Blender files:
- Coordinates: Blender is Z-up with the photo camera looking along +Y. Page coordinates are (x, y, z) = (blender x, blender z, -blender y); a Blender rotation about Z by yaw degrees is a page rotation about Y by the same angle (same sense seen from above).
- placements.json: {"camera": {"pos": [x, y, z], "pitch_deg": negative = looking down, "vfov_deg"}, "ground_color": "#..", "plants": [[asset, variant, x, y, z, yaw_deg, scale], ...]}. The Photo view uses that camera.
- Each plant (asset, variant) is drawn with `meshes/<asset>_<variant>_near.glb` inside `lod_far_m` of the camera and `meshes/<asset>_<variant>_far.glb` beyond, exactly like scatter tree files (instanced, same foliage handling, same re-bucketing by distance as the camera moves), with its own position, yaw and UNIFORM scale `scale` (the GLB is already in metres: scale 1 = as built). The plant's z from the file is its ground height: no terrain lookup.
- heights .npy (viewer.py reads it with numpy): float32 [ny, nx], row index = Blender y from terrain_y[0] to terrain_y[1], column index = Blender x from terrain_x[0] to terrain_x[1]. viewer.py resamples it to at most 256 x 256, embeds it (base64 Float32Array) and the page builds the ground mesh from it in page coordinates, with `ground_color`, slightly varied by a low-frequency noise so it is not flat-coloured. Views (Orbit, Back, Drone, Walk, Top) are computed as for scatter-only scenes around the focus point 70 m ahead of the camera on the ground; Walk starts on the ground at the nearest spot within 60 m of the focus point that is at least 4 m from every plant.
- `foliage_rgb` at top level of blender_layout (optional) works like the scatter option, for all plants.

`"sky": {"mode": "fog", "from_photo": true, "density": 0.0045}`: viewer.py measures the fog/sky colour as the median colour of the top 12 percent of the photo and uses it as fog colour and page background (the "color" key is then ignored).
`"sky": {..., "patches": 28}`: drifting mist. The page adds that many soft fog patches: camera-facing sprites with a radial-gradient alpha texture made in a canvas (opaque centre 0.45, transparent edge), fog colour, depthWrite off, fog disabled on the sprite material, sizes 70 to 180 m, placed deterministically (seeded) 90 to 380 m from the photo camera inside a 100 degree wedge around its view direction plus a third of them anywhere within 400 m, each at ground height + 15 to 45 m (ground height from the terrain grid). They move very slowly (0.3 m/s along +x, wrapping) so the mist is alive.

`"grade": {"match_photo": true, "strength": 0.75, "vignette": 0.12}`: colour grade as a full-screen pass over every frame (render the scene to a render target at device resolution, then draw a full-screen quad with a small shader to the screen; tone mapping and sRGB conversion happen before the grade, i.e. the grade works on display colours; UI is unaffected). viewer.py measures on the photo (resized to 256 px wide, sRGB 0..1) the per-channel mean and standard deviation and embeds them. After the scene is ready, the page renders the Photo view once at 256 px wide WITHOUT the grade, reads the pixels, measures the same statistics, and sets per channel: gain = clamp(std_photo / std_render, 0.6, 1.7), then out = (in - mean_render) * gain + mean_photo, mixed with the ungraded colour by `strength`. The grade is computed once from the Photo view and then stays fixed for every view. `vignette` darkens the corners by that fraction. `window.__viewer.grade` exposes the measured numbers. The "ready" flag is set only after the grade is measured.

## Change: grade by histogram matching; clear-air views; looking down
- `grade.match_photo` no longer uses mean and standard deviation (too weak: a foggy render stays grey). viewer.py computes for the photo (256 px wide, sRGB) the cumulative histogram of each channel (256 bins) and embeds it. The page renders the Photo view once without the grade at 256 px wide, computes the render's cumulative histograms, and builds per channel a 256-entry lookup table by histogram matching (for each input level, the photo level with the same cumulative fraction), smoothed with a 9-tap box filter and forced monotonic. The LUT goes into a 256 x 1 RGBA texture; the grade pass does out = mix(in, LUT(in), strength) per channel, then the vignette. Computed once from the Photo view, fixed for all views. `window.__viewer.grade` exposes {lut_ready: true, strength}.
- The grade must be visible in every frame shown on screen and in screenshots (the test build showed no visible difference: check that the animation loop really draws through the grade pass after it is measured, also right after `setView`).
- Fog patches (`sky.patches`) were invisible in the test build. Make them clearly visible: material toneMapped false, opacity 0.55 at the centre, colour = fog colour, renderOrder after the trees, transparent, depthTest on, depthWrite off, and place them so that at least 10 are inside the Photo view frustum between 80 and 300 m.
- Clear-air views for `blender_layout` scenes: the Orbit and Back cameras must not sit inside a tree. Put them at ground height + (tallest plant within 60 m of the camera position + 12 m), and if any plant trunk is within 8 m horizontally move the camera outward along its azimuth in 5 m steps until clear. Drone: 140 m above the focus point's ground, looking down 60 degrees (not straight down). Top stays straight down.
- Looking down: vertical slabs and far cards are edge-on from above. When the camera looks down steeply (view direction y < -0.55) plants within 300 m use the near copy (lod distance temporarily 300 m), and every tree file's top slabs (mesh nodes whose name contains "top", see tree_slabs) are visible only when view direction y < -0.35; otherwise they are hidden.

## Addition: rotating parts (piece kind "rotor")
A machine with a part that spins (wind turbine, windmill, fan, wheel) is made of TWO generated meshes so the part can rotate: the fixed body and the spinning part. Both `generate` entries use kind "building" (colours kept, no target_rgb):
 - the body: e.g. the turbine's tower with its nacelle (the housing on top), WITHOUT hub and blades;
 - the spinning part alone: e.g. the hub with its three blades, seen exactly face-on (its axis pointing at the viewer), nothing else. faces 300000, tris 20000.
 pieces: {"name": "rotor_1", "file": "meshes/rotor.glb", "kind": "rotor", "diameter_m": 70, "hub": [x, y, z], "axis_yaw_deg": 0, "spin_rpm": 0, "phase_deg": 0}
   `hub` is the absolute position of the spin centre (for a turbine: the body's base position + its height_m minus half the nacelle's height, moved 3 to 4 m along the axis direction so the rotor sits in front of the nacelle, not inside the tower). `axis_yaw_deg`: the horizontal direction the rotor faces, as a rotation about Y, 0 = facing +z (toward a camera that looks along -z); the body's own yaw_deg should agree. `diameter_m`: tip-to-tip size. `phase_deg`: starting angle, different per turbine so they do not look cloned. `spin_rpm`: turns per minute about the axis (0 = still; real large turbines 12 to 20).
 Viewer rule: the rotor mesh is recentred at its bounding-box centre on all three axes; the spin axis is the bounding box's THINNEST axis; the mesh is rotated so that axis is horizontal and points along axis_yaw_deg, scaled uniformly so its largest dimension equals diameter_m, placed with its centre at `hub`, and never moved by grounding or seating logic. Each frame it is rotated about the spin axis by spin_rpm (phase_deg at time 0). It casts and receives shadows. `window.__viewer.rotors` lists them ({name, rpm}), and `window.__viewer.setRotorRpm(rpm)` sets all of them.
 Repeats: generate ONE body and ONE rotor and reuse both files for every machine in view (each with its own pos/hub, real size from its pixel height, and phase_deg).

## Addition: rotor follows its body ("on")
 rotor piece option "on": "<name of its body piece>". The planner still gives `hub` as planned (relative to the body's planned `pos` and `height_m`). The viewer places the body first (grounding may move it up or down or sideways), then moves the rotor's hub by the same displacement: final hub = hub + (body's final base position - body's planned pos). So a rotor can never separate from its body. Always set "on" for turbines.

## Addition: textured ground (generate kind "ground_tex", terrain "texture")
Low vegetation (heath, scrub, grass, moss), sand, gravel and similar ground cover is NOT made of meshes: it is the terrain with a photo-like texture.
 generate: {"name": "heath", "kind": "ground_tex", "desc": "<the ground cover in the photo, in words: plants, colours, density>"}
   pieces.py asks the image model (photo attached as reference for colour and plant type) for a seamless, tileable, straight-down (top view, like an aerial orthophoto from 30 m) square picture of that ground cover filling the whole frame edge to edge, even flat light, no horizon, no sky, no objects, no shadows of tall objects; saves it as `meshes/<name>.jpg`, 1024 x 1024, JPEG quality 90. No 3D generator call, no white-margin check (cost: one image call).
 terrain: {..., "texture": "meshes/heath.jpg", "tile_m": 14, "bump": 0.7}
   The viewer embeds the image and draws the terrain with it: world-space UV (x, z) / tile_m; to hide repetition the shader mixes two samples (tile_m and tile_m * 3.7 rotated by 37 degrees) and multiplies by a low-frequency brightness noise (0.8..1.15, period about 60 m); beyond 400 m from the camera the texture fades to its mean colour (the fog/haze then takes over). The texture's luminance is also the bump map (strength `bump`, 0..1) so the sun gives the cover relief. `color` stays as fallback and as multiply tint when both are given only if "tint_texture": true.
 With a textured terrain, do not place mesh clumps or mounds for the same ground cover; relief comes from `noise_m` (4 to 10 for rolling heath) and the terrain's slopes. Terrain mesh may use up to 384 x 384 segments when textured.

## Addition: sun colour
 "sun": {..., "color": "#FFF6EC"} optional. Default: warm orange (#FFBE8A) when elevation_deg < 30 (low sun), near white (#FFF6EC) otherwise.

## Spinning parts: hub, axis and mounting (derived from geometry)
A spinning part (rotor, propeller, fan, wheel) always turns about ITS OWN hub centre and ITS OWN axis, both measured by the viewer from the part's mesh, never from the mesh origin, the bounding-box centre or a hand-given offset. The axis is the normal of the flat disc the blades sweep (smallest principal direction of the mesh surface). The hub is the centre of mass of the surface near the middle of that disc. The planner only gives which housing the part is mounted on and roughly which way it faces. When the housing is tower-like (a long shaft with a head at the end, such as a wind-turbine tower with its nacelle), the viewer yaws the housing about its shaft so the head's long axis coincides with the rotor axis, and seats the hub on that axis at the end of the head, touching it. The hub's world position is constant while the part spins. The planner does not need to supply pivot offsets and cannot override this.

## Ground cover with volume (terrain.cover)
When the photo shows vegetation covering the ground (heath, scrub, bushes, tussocks), the planner adds `terrain.cover = {"kind": "shrubs", "size": <typical clump diameter, metres>, "height": <typical clump height, metres>, "colors": [3 to 5 hex colours sampled from the photo's vegetation, dark to light], "coverage": 0..1}` (1 = continuous canopy). The viewer then covers the land with real 3D geometry: one InstancedMesh of lumpy dome-shaped clumps standing on the terrain, overlapping, each with its own palette colour, dark at the base and lighter on top. Clumps have the given size near the photo camera and near every piece, and grow in proportion to their distance from the photo camera farther away, so the whole terrain is covered with a bounded instance count. No clumps on water, and none inside a piece's footprint. Without `terrain.cover` nothing changes.

## Ground cover appearance (terrain.cover, kind shrubs)
Cover clumps must read as soft rounded bushes, never as faceted shingles. The clump mesh is a smooth-shaded lumpy dome (shared vertices, computed vertex normals, no flat shading, at least ~80 triangles) with vertex colours that darken towards the base and in the creases. A clump is a dome, not a pancake: its height is at least 0.45 of its diameter. Clumps overlap (spacing at most 0.55 of the diameter at coverage 1) and are sunk into the terrain, so no ground shows between them. Instance colours come from `colors` through low-frequency spatial noise (patches several clumps wide, plus a small per-clump brightness jitter), not an independent random colour per clump. Where cover exists, the terrain surface below it is tinted to the darkest palette colour so any gap reads as shadow. The planner samples `colors` from the photo's vegetation as it actually appears (usually dark and desaturated), ordered dark to light.

## Ground cover budget, extent, sea, far land (viewer)
- Budget: at most 1.5 million triangles drawn in any view (renderer.info.render.triangles, all passes); target 1.2 million. The cover gets min(600k, 1.3M minus the triangles of everything else, shadow pass included).
- Volumetric ground cover is never one mesh per clump and has no outer limit. Clumps derive from a seeded hash of a world grid cell, so they exist wherever land carries cover. They are drawn with 3 InstancedMesh pools refilled around the active camera (cells inside the view cone only): near (dome of at most 48 triangles), mid (at most 12 triangles, one clump per 2x2 cells, twice the radius), far (at most 6 triangles, one clump per 4x4 cells, four times the radius). Cover casts no shadows; its base is darkened by vertex colour.
- Under and beyond the cover, the land mesh carries a tiling procedural cover texture in the same colours, so land never shows bare where cover is declared, out to the horizon or the coast.
- Sea: an opaque blue-grey water surface (scene sea colour, default #2f5d78) reaching the horizon, fogged to the sky's horizon colour. It never takes the ground colour.
- Far land: a ring of low hazy hill silhouettes at the horizon distance all around, tinted towards the fog colour, so open water is closed by a distant headland.
- The Walk camera's eye sits above the local cover top, never inside a clump.

## Explicit photo camera pose and patterned floors

**camera.position / camera.target / camera.fov (authoritative).** `camera.position: [x, y, z]` and `camera.target: [x, y, z]` are in the SAME world frame and units (metres, y up, ground at y=0) as `pieces[].position`. `camera.fov` is the vertical field of view in degrees. When `position` and `target` are present the viewer uses them verbatim for the photo view: no auto-framing, no fitting to a bounding box, no snapping to ground or to the nearest object, no collision push, no min/max distance clamp. If the viewer applies any scene-wide scale or recentre to the pieces, it applies exactly the same transform to the camera position and target. The planner must place the camera where the photographer stood (outside every piece, at human eye height unless the photo is obviously aerial or low).

**terrain.pattern (procedural tiled floor).** Optional `terrain.pattern: {"type": "checker", "tile": <metres per tile edge>, "colors": ["#hexA", "#hexB"], "rotation_deg": <rotation of the grid about the vertical axis, 45 = diamond layout>, "roughness": 0..1}`. When present the ground is drawn with this pattern in world-space metres instead of a flat colour: crisp tiles with slight per-tile brightness variation and thin grout lines. It receives shadows. Use it for tiled, paved or chequered floors, indoors or outdoors.

## Glowing pieces and interior light levels

**pieces[].glow (optional).** `glow: {"color": [r,g,b], "intensity": number, "threshold": number}` marks a piece whose bright surfaces emit light (window glass lit from outside, lamp shades, screens, signs). Only texels whose own base colour is bright glow: emitted radiance = color * intensity * smoothstep(threshold, threshold + 0.2, luminance(base colour in linear space)). Dark parts of the same piece (frames, mullions, housings) stay unlit by the glow and are shaded normally. Defaults: color [1,1,1], intensity 2, threshold 0.35. With `threshold: 0` the whole piece glows. Glow does not cast light onto other pieces; use the sun for that. Glowing texels must be able to reach pure white on screen.

**lighting.ambient and lighting.exposure (optional).** `lighting.ambient` multiplies every non-sun fill light (ambient, hemisphere, environment/IBL intensity); default 1. `lighting.exposure` multiplies the renderer's tone-mapping exposure; default 1. Interiors lit by one window should use an ambient of about 0.3-0.5, so that sun patches and glowing pieces stand out against a dim room. Absent fields leave the look unchanged.

## Arc arrays (curved, tiered rows of one piece)
A piece entry may carry `"arc_array": {"center": [cx, cz], "r0": m, "rows": n, "row_spacing": m, "row_rise": m, "a0": deg, "a1": deg, "spacing": m, "aisles": [{"angle": deg, "width": m}], "face": "center"|"out", "step_color": "#rrggbb"}`. The viewer expands it into copies of that piece's mesh; the planner must NOT list the copies individually. Row i (0..rows-1) has radius r_i = r0 + i*row_spacing and floor height y_i = i*row_rise above the local ground. Angles are measured in the horizontal XZ plane from +X towards +Z. In row i the copies are spread evenly between a0 and a1 with arc distance `spacing` between neighbours, so the count is floor(r_i*(a1-a0 in radians)/spacing)+1. A copy is skipped when its arc distance to any aisle angle, |a - aisle.angle| in radians times r_i, is less than width/2. Position: x = cx + r_i*cos(a), z = cz + r_i*sin(a). Each copy is yawed so that its front looks at the centre (`face: center`, default) or away from it (`out`). When row_rise > 0 the viewer also draws a solid step under each row: an annular sector slab from radius r_i - row_spacing/2 to r_i + row_spacing/2, over a0..a1, from the ground up to y_i, in step_color (default dark grey). Copies stand on top of their step. All copies share one geometry and material (instanced). Use for auditoriums, stadiums, amphitheatres and any concentric rows of identical objects.

## Opening view
The page always opens in the Photo view: camera position, target and fov exactly as given by scene.json `camera`, with no automatic reframing, so the first frame lines up with the reference photograph.

## Light panel additions (hand-written, to be explained to the coder model)
`light_tweaks` also accepts: `window_outer_glow` (0-2, additive halo plane in front of each `room.openings` entry), `lamp_shadow_strength` (0-1) and `lamp_shadow_dir_deg` (-180..180; planar projected silhouettes of pieces named `*lamp*` on the top of the table piece; those lamps stop casting real shadows), `wood_grain` (0-3, 1 = unchanged; scales fine detail of the colour map on wooden pieces: table, chair, bookcase, window, door), `film_grain` (0-1, animated noise in the grading pass).

## Outdoor effects and placement additions (hand-written, to be explained to the coder model)
**pieces[].pitch_deg / roll_deg.** A piece may tilt: rotation order is yaw, then pitch (about its own side axis), then roll (about its own long axis). Use for a bridge that climbs from one island to another and whose deck should face the camera.

**Splitting a mesh that contains two objects.** When one generated mesh holds two separate things (a tree and a tower), split it by connected parts into two files and place each as its own piece; a combined mesh can only be turned as one block, which mirrors one of the two.

**views (outdoor too).** `views: {"Orbit"|"Drone"|"Walk": {"position": [x,y,z], "target": [x,y,z], "fov": deg}}` places the preset cameras. Always set them for a scene whose subject is small compared to its surroundings, so each view shows the subject.

**sun.shadow_focus / sun.shadow_softness.** `shadow_focus: {"center": [x,y,z], "radius": m}` spends the whole shadow map on that sphere (thin branches only cast shadows when the map is not spread over far scenery). `shadow_softness` is the blur radius (default 2.5).

**rim_light.** `{"azimuth_deg", "elevation_deg", "color", "intensity"}`: a second warm light without shadows, for the glow a low sun wraps round the lit side of objects.

**grass_tint.** `{"color", "strength", "rock", "rock_desaturate", "rock_gain", "env"}`: on rock pieces, green texels and upward faces take `color` (modulated by the texture's own light and dark); the rest is multiplied by `rock`, pulled toward grey-tan by `rock_desaturate` (0-1) and scaled by `rock_gain`. `env` is the reflection strength (keep low: grass has no sheen).

**sun_glow.** `{"azimuth_deg", "elevation_deg", "size_deg", "strength", "core", "rays", "ray_width", "ray_strength", "ray_blur", "color"}`: the visible sun as a bright core, a soft bloom and soft rays, infinitely far, independent of the light direction in `sun` (a painted sunset shows the sun on the horizon while the light comes from higher). Bloom and rays fade out when the sun itself is hidden from the camera.

**waterfalls.** `[{"top": [x,z], "dir_deg", "width", "drop", "fade", "out_m", "spread", "opacity", "color", "foam", "notch_m", "stream": [[x,z],...], "stream_width", "stream_color", "stream_opacity", "mist", "mist_opacity"}]`: a falling sheet of streaked water from a lip, a stream ribbon that follows the ground to the lip, and spray. The lip is found by walking from `top` along `dir_deg` to where the ground ends (`edge: false` keeps `top`); `notch_m` cuts a notch into the host piece so the lip can sit inside its outline. `fade` (0-1) is where along the drop the water starts dissolving.

**mist.** `[{"pos": [x,y,z], "size": [sx,sy,sz], "count", "puff_m", "color", "opacity"}]`: soft haze puffs in a box (under a cliff, at the foot of a fall).

**grade.** `{"match_photo": true, "strength": 0-1, "vignette": 0-1}`: the frame's colour distribution is pulled toward the photo's, with an optional darkening of the corners.

**Sky from a generated picture.** A wide sunset picture can be turned into the 360 panorama: constant angular scale around the horizon (about 20 degrees up, 18 down), the picture tiled round the horizon with the sun kept in one tile, and beyond that range the cloud ceiling and the cloud floor laid out as planes above and below the viewer, so looking up or down shows clouds without stretching. Put the horizon at the elevation where the photo shows it (for a camera pitched down it is below 0).

## Arc array additions (hand-written, to be explained to the coder model)
`arc_array` also accepts: `warp: {"offset": [dx,dz], "a_full_deg", "a_none_deg"}` (the row centre slides by `offset`: fully up to `a_full_deg`, not at all from `a_none_deg`; for seating whose near and far ends are not on one circle), `keep_inside: {"center": [x,z], "radius"}` (rows stop at a round wall), `clear: [{"pos": [x,z], "radius", "row"}]` (leave out copies near a point, optionally only in one row), `inner_a0_deg` with `inner_rows` (the first rows start later round the arc), `base_y` (height of the first row; it gets its own platform when above the floor) and `face_point: [x,z]` (copies turn toward a point).

## Seating, stage and lobby additions

- **Seat spacing**: `arc_array` seats are spaced by distance along the row as it really lies (after `warp`), so a warped row never squeezes seats together.
- **Aisles** are straight lanes in the room: a seat is left out when any part of it would stand in the lane (`aisle_clear_m`, default 0.2, is the extra clearance beside the lane). Give a loose-chair row its own `aisles` where a stair reaches it.
- **Aisle stairs** start at the floor when the rows have a `base_y`, so the lowest step is never a tall riser.
- **Camera over seats**: inside a block of seats the orbit camera rides above the seat backs instead of entering them; aisles stay walkable.
- `seat_model.fabric`: `sheen`, `sheen_color`, `thread_m` (thread pitch), `weave`, `melange` — woven cloth drawn in the shader on top of the PBR set.
- `boxes[].material {texture, desaturate, tile_m, normal_scale}`: a PBR set on a box or disc (carpet on a stage).
- Glazed entrances: `foyer_detail` (default on) fills the lobby behind the glass (tiled floor, downlights, brick pier, counter, doors, bench, a street beyond the far windows); `exterior_brightness` dims the far windows. Doors carry a kick plate, push plate and closer.

## Water, sky motion, ground materials and bridges

- `waterfalls[].carve_m`: the stream runs in a channel cut that deep into the host piece (its vertices are lowered along `stream`, through the rim at the lip). The water lies level in the channel (`freeboard`, share of the depth left dry). Its shader has depth-dependent colour (bed seen through, red absorbed first), ripples carried downstream faster mid-channel, sky reflection by viewing angle, sun glints, and foam at the banks and the lip. `water {speed, deep, bed, sky_low, sky_high, sun_color, reflect, foam, clarity}`, `bed_color` for the channel floor.
- The fall leaves from the channel's water level; its streaks stretch as the water speeds up; `bulge` rounds the sheet.
- `sky.cloud_motion {speed, amount, wisps, wisp_color, still_deg}`: the painted clouds of an `hdri` sky drift and thin wisps cross in front; the patch round the sun stays still.
- `grass_tint.material {texture, tile_m, mix, normal_scale}`: a PBR grass set over every up-facing part of rock pieces (`cover_from`/`cover_to` set the slope range); `grass_tint.rock_material {...}`: a PBR rock set projected from three sides onto the rest.
- `pieces[].span {from:[x,z], to:[x,z], lift, from_lift, to_lift, overlap, deck}`: the piece (a bridge) is laid between two spots on other pieces — turned along the line, tilted to the height difference, stretched to reach both.

## Generated-mesh seats (`seat_model.type: "mesh"`)

`arc_array.seat_model.type: "mesh"` instances the piece's own GLB (made from a clean reference picture of the chair, then image-to-3D) instead of the parametric seat.
- The mesh is cut at `panel_cut` (fraction of half width, default 0.775) into body / left panel / right panel; every seat carries body + left panel, only the seat at the open end of a run adds the right panel, so neighbours share one side panel. `panel_center` (default 0.915) scales the mesh so panel centres are exactly one `spacing` apart.
- The baked texture colours wood and steel and acts as a mask: where it is blue the shader draws the cloth (`fabric.mesh_color`, `thread_m`, `weave`, `melange`, `sheen`); `wood.mesh_tint` multiplies the baked wood. The rear of the back shell is always wood.
- `tablets: true`, `row_scale`, `yaw_deg`, `z_offset` work as before. Standalone chair pages: `chair_lab/build_glb.py`.
- Only geometry below the armrest top is treated as a side panel, so the back shell stays whole. `tablet_file`: a second generated mesh of the same chair carrying a folded writing tablet; only what lies outside the side panel is used, hung on the open side of each run-end seat (mirrored as needed). `tablet_from` (default 1.0, fraction of half width) and `tablet_z` tune the cut and position.

## Aisle stairs and doors

- Aisle stair treads are built on the tiers' real edges inside the lane (they follow a warp), so step and tier never intersect. Metal nosing runs along the front and both side edges of every tread (`aisle_stairs.side_nosing: false` turns the sides off, `nosing_width_m` sets the width).
- `glazed_entrances[].door_bands: n` makes the door leaf n frosted glass bands alternating with n wood bands inside a wooden frame (glass at the top, wood at the bottom); `door_plates: false` removes kick and push plates.
- To make an aisle face a door, give the aisle the door's bearing from the seating centre: `atan2(doorZ - centerZ, doorX - centerX)`.

## Props, bloom, soft glare, fluffy grass, one-stream water

- `props: [{file, pos:[x,z], size_m, yaw_deg, sink_m, height_scale, tilt_deg, tint:[r,g,b], y}]`: small generated meshes (boulders, stepping stones) dropped onto the ground under them, after any stream bed is carved. Make the meshes like any piece (clean reference picture in the scene's style, then image-to-3D).
- `bloom: {strength, radius, threshold}`: soft glow from the bright parts of the picture, done in the grade pass (`radius` is a fraction of the picture height).
- `sun_glow.ray_angle_blur_deg`: smears each ray round the sun (angular blur) for soft, natural glare; combine with a larger `ray_blur`.
- `grass_tint.fluff` (0..1) and `grass_tint.fluff_bump`: two extra noise layers that break the grass into soft clumps, in colour and in the bump. Texture sets `moss`, `moss_fluffy`, `grass_lush` were added for this.
- `waterfalls[].water.streaks`: white flow lines in the river that grow toward the lip, the same look as the fall. `waterfalls[].particles: {count, size, opacity, color, speed, river_s, fall_s}`: flecks of white water that ride the river, go over the lip and down the fall as one stream.

## Fall that matches its river
`waterfalls[].match_river: true | fraction` makes the falling sheet as wide as the river's last cross-section (times the fraction, for a lip that cuts the
river at an angle), centres it on the river (`fall_shift_m` nudges it sideways) and draws the top of the fall with the river's own colour and flow streaks at
the same size in metres, turning into the white broken sheet only as it drops. End the `stream` points in line with `dir_deg` so the river meets the lip square.
A generated bridge whose posts stand apart from the deck throws the span off its line (the piece is centred on its bounding box): move the loose post to the deck corner in the mesh first.
With `match_river` the sheet has many more rows near the top, so it leaves the lip level and bends over smoothly (raise `out_m` for a rounder roll-over). `water.calm` 0..1 swaps the river's swirly ripples and foam patches for long flow lines, the same pattern the fall uses.

## One ribbon of water
`waterfalls[].one_ribbon: true` (needs `stream` + `carve_m`): the river surface itself continues past the lip, bends over and falls (`drop`, `out_m`, `spread`, `fade`), drawn by the river's own shader, so river and cascade are one piece of water: same colour, same flow lines, whitening and breaking into strands as it drops. No separate fall sheet is drawn; mist and particles still apply.
With `water.calm` 1 the flow lines move at one speed across the whole stream (speed that varies across the channel shears the pattern into rings over time). `carve_discard`: fraction of the channel depth above which rock past the lip is cut away (default 0.25; raise to ~0.8 so the cut stays hidden behind the water, `false` for none).

## Interior daylight: one sun, soft shadows, glass
`room.window_light_through: {distance_m, directional: true, cover_m}` lights the room with ONE directional sun placed outside (parallel rays), let in only through the window opening by hidden blockers; fill comes from ambient only. Do not stack a second spot/point light, fake lamp shadows, floor shade patches or a floor reflection overlay on top: they read as extra lights and cross the real shadows.
`room.soft_shadows: {type: 'pcss', sun_size_deg, samples, map, bias, normal_bias, search_m}` gives contact-hardening shadows (crisp at the legs, wider with distance from the caster).
`glass_panes[].fresnel` (max opacity at a glancing angle, default 0.8), `smudge` (faint uneven film) and no direct light glint on the pane.
