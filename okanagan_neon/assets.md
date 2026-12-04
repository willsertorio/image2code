Scanned 3D models (photogrammetry of real objects, glTF with colour, normal and ARM maps). Load each with `GLTFLoader` from `three/addons/loaders/GLTFLoader.js` by the exact path. They are authored in metres with the base at y = 0. Load each file once and place many instances that share geometry and material (`InstancedMesh` for anything used more than about 20 times). Vary rotation and non-uniform scale so repeats are not recognisable. Check the scene's own world scale before choosing scales.
- `assets/models/rock_face_01/rock_face_01_2k.gltf`: a slab of fractured, layered bedrock with sharp joints, pale tan and grey with some blue-grey, 5.0 x 3.6 x 3.8 m, 20,000 triangles. A one-sided scan: the back is open, so bed it into the terrain. Laid along the slope and repeated with overlap it gives the pale fractured bedrock of the ridge (RF-03).
- `assets/models/rock_face_02/rock_face_02_2k.gltf`: a second fractured rock face with a little moss, tan-grey, 2.7 x 2.5 x 2.1 m, 30,000 triangles, back open. Mix with rock_face_01 so the ridge does not repeat.
- `assets/models/rock_moss_set_02/rock_moss_set_02_1k.gltf`: seven separate grey angular boulders as seven meshes, 0.4 to 1.2 m each, 58,000 triangles in total. For loose boulders and the grey fractured outcrop in the bottom-left foreground (VC-02).
- `assets/models/dead_quiver_trunk/dead_quiver_trunk_2k.gltf`: a straight, pale grey-white dead trunk with weathered wood grain, 0.3 m thick x 2.0 m tall, 18,000 triangles. Stretched tall (scale y by 3 to 8) it is the standing dead snag; darken the lower third to charcoal in the material for the burnt base (RF-06).
- `assets/models/tree_stump_01/tree_stump_01_2k.gltf`: a broken stump with a jagged top and flared roots, brown, 1.4 x 0.6 x 1.6 m, 41,000 triangles. For the short foreground stump (CO-03), darkened and scaled taller.
- `assets/models/dead_tree_trunk_02/dead_tree_trunk_02_1k.gltf`: a broken length of dead trunk lying on its side, pale wood with bark remnants, 4.0 m long x 1.0 m, 83,000 triangles. For a few large fallen logs near the camera (PA-05); it is heavy, so use at most about 6.
- `assets/models/dry_branches_medium_01/dry_branches_medium_01_1k.gltf`: three separate dry grey branches as three meshes, 0.3 to 1.3 m long, 17,000 triangles in total. Cheap: scale up and scatter by the hundred for fallen branches, and attach to snags as stubs.
- `assets/models/grass_medium_02/grass_medium_02_1k.gltf`: five separate tufts of dry olive-green grass as five meshes, about 0.4 m across, 7,800 triangles in total, transparent texture (use `alphaTest` 0.5, not blending). Instance in thousands only with `InstancedMesh`, and thin them out with distance from the camera path.
- `assets/models/shrub_02/shrub_02_1k.gltf`: four separate thin twiggy shrubs with few leaves as four meshes, up to 2 m tall, 27,000 triangles in total, cut-out texture (`alphaTest` 0.5). For the low brush between the rocks.
Keep the total under about 1.5 million triangles on screen so the scene stays above 30 fps (an earlier version dropped to 11 fps twice).

Conifer cut-outs (real renders of scanned trees on a transparent background, PNG, about 1000 px tall, trunk base at the bottom centre). Use each as a texture on two or three crossed upright planes with `alphaTest` 0.4, lit by the scene but with no flat shading (`MeshStandardMaterial` with the map, or a simple lambert shader), so they never show as flat panels:
- `assets/trees/fir_a.png`, `assets/trees/fir_b.png`: dense dark-green firs with narrow spire crowns.
- `assets/trees/fir_c.png`: a tall fir with a long bare trunk and foliage only in the upper part. This is the isolated pine near the centre of the skyline (SF-04).
- `assets/trees/pine_a.png`, `assets/trees/pine_b.png`, `assets/trees/pine_c.png`: open, sparse pines with olive needles.
- `assets/trees/firs_a.png`, `assets/trees/firs_b.png`, `assets/trees/firs_c.png`: young firs, light green, conical, widest low and narrowing to a point (SF-03).

Sky (a real sky, blue on one side with a dense bank of white and blue-grey cloud covering the other side down to the horizon):
- `assets/sky/aristea_wreck_puresky_8k.jpg`: the visible sky, an 8192 x 4096 equirectangular image. Load with `TextureLoader`, set `mapping = THREE.EquirectangularReflectionMapping` and `colorSpace = THREE.SRGBColorSpace`, and use it as `scene.background`. Rotate it (`scene.backgroundRotation`) so the cloud bank covers the right third to half of the sky and reaches down to the ridge (RF-02).
- `assets/sky/aristea_wreck_puresky_1k.hdr`: the same sky as light. Load with `RGBELoader` from `three/addons/loaders/RGBELoader.js`, same mapping, and use it as `scene.environment` with the same rotation. Add one directional sun light with soft shadows, aimed so trunk shadows fall toward the right of the frame (LI-02).

Tiling textures (colour map and OpenGL normal map, 1024 px), for the ground surface under and between everything else:
- `assets/rock_boulder_dry_diff_1k.jpg`, `assets/rock_boulder_dry_nor_1k.jpg`: pale weathered grey rock with mottling.
- `assets/burned_ground_01_diff_1k.jpg`, `assets/burned_ground_01_nor_1k.jpg`: dark burnt soil with ash and pale straw.
- `assets/grass_ground_diff_1k.jpg`, `assets/grass_ground_nor_1k.jpg`: muted olive-green short grass with brown patches.
- `assets/pine_bark_diff_1k.jpg`, `assets/pine_bark_nor_1k.jpg`: plated pine bark.
Paths are relative to the page. Any tiled texture must be hidden by triplanar or noise-blended mapping at mixed scales, so no grid of repeating tiles shows.
