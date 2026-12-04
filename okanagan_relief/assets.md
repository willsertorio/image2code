Everything below was computed from frames of the reference video. There are no other assets, and none are needed.

Camera path, `assets/relief/cameras.json` (load with `fetch` and `await` it before the scene is ready):
- `fov`: vertical field of view in degrees (37.06); `aspect`: 1.7778.
- `frames`: 41 entries, one every 0.5 s from t = 0 to t = 19.98, each `{ "t": seconds, "position": [x, y, z], "forward": [x, y, z], "up": [x, y, z] }` in three.js world coordinates (y up, units arbitrary, roughly metres). First entry: position [-3.2065, 0.2365, -5.1112], forward [0.02868, 0.00295, -0.99958]. Last entry: position [3.7117, -0.1557, 5.3784], forward [-0.01014, -0.00012, -0.99995].
- `keyframes`: 41 entries, one every 0.5 s, each `{ "t": seconds, "mesh": file name, "image": file name }`; the files are in `assets/relief/`.

Keyframe reliefs, for example `assets/relief/kf_000_0.glb` with `assets/relief/kf_000_0.jpg`:
- Each `.glb` is one mesh (about 33,000 vertices, 65,000 triangles as one triangle strip, positions and UVs stored as 16-bit integers with the `KHR_mesh_quantization` extension, which `GLTFLoader` reads without any setup; no normals, no material). The mesh node carries a translation and a scale: keep them, and copy them to any second mesh you make from the same geometry holding the surface the camera saw at that keyframe: ground, rock, trees and sky as one continuous sheet, already in world coordinates. Add the loaded node to the scene as it is. Load with `GLTFLoader` from `three/addons/loaders/GLTFLoader.js`.
- Each `.jpg` is the video frame for that keyframe (1280 x 720). Load with `TextureLoader`, set `colorSpace = THREE.SRGBColorSpace` and `flipY = false`, and use it as the `map` of a `MeshBasicMaterial` on that keyframe's mesh. The UVs already match.
- Seen from its own keyframe camera a relief reproduces its video frame exactly. Seen from a camera a short way along the path it shows the correct parallax.
