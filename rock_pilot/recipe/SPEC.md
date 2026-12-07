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
