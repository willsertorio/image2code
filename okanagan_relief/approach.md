# The approach for this run (it replaces the general order of pieces below)
Earlier runs built this scene from code-written and stock geometry and never came close to the video. This run uses the video itself: the camera path was recovered from the frames, and for one frame every 1 s there is a relief mesh of what the camera saw, textured with that frame (see Assets). The scene is a player for these, and it should end up very hard to tell from the video at every sample time.
Rules for the scene:
- Do not add any procedural terrain, rocks, trees, sky, lights or fog. Every visible pixel comes from a keyframe relief.
- The frames already contain the light, so nothing is lit: `MeshBasicMaterial`, `renderer.toneMapping = THREE.NoToneMapping`, `renderer.outputColorSpace = THREE.SRGBColorSpace`, no lights, no post-processing.
- Camera: `PerspectiveCamera` with the `fov` from the file, near 0.3, far 3000. For a time t, take the two `frames` entries around t, interpolate `position` linearly, interpolate `forward` and `up` linearly and normalise, set `camera.up`, then `camera.lookAt(position + forward)`. Clamp t to the first and last entries. `DURATION` is 19.98.
- Which reliefs to draw at time t: the keyframe nearest in time, and the next nearest (the one on the other side of t). All others are hidden. The nearest must win everywhere it has surface; the other only fills what the nearest does not cover (frame edges). Do NOT let the two depth-test against each other: their depths differ slightly, and the second one's trunks then poke through the first as doubled trunks. Instead draw the second one first (`renderOrder` 0), then the nearest (`renderOrder` 1) with `mesh.onBeforeRender = (renderer) => renderer.clearDepth()`, so the nearest is drawn over the other with a fresh depth buffer. Reset `onBeforeRender` to an empty function on meshes that are not the nearest. Set `frustumCulled = false` on the meshes.
- A visible jump when the nearest keyframe changes should be hidden with a short blend, about 0.15 s either side of the change. A screen-door (dithered) blend in the fragment shader, or fading the upper mesh's opacity with `transparent = true` only during the blend, both work. Outside the blend everything is opaque.
- Load every mesh and image before `ready` is set, so `setTime(t)` can show any time at once. `setTime` must give the same picture for the same t every time.
- `scene.background`: a mid sky blue taken from the frames, only as a fallback behind the reliefs.

Order for this run:
1. `camera.js`, `relief.js` and `main.js` together over the first turns: camera path from the file, all keyframes loaded, the two-keyframe rule, the `window.__scene` contract. Accept when every sample time lines up with its reference frame (landmarks within a few pixels) and nothing but relief is visible.
2. The blend at keyframe changes, checked by asking for sample times just before and after a change.
3. Any gaps: background showing at a frame edge, stretched streaks where a near trunk meets what is behind it, flicker. Fix what can be fixed within the rules above; small streaks beside thin foreground trunks are a known limit of the method and are acceptable.
4. Final review at all sample times, fps at least 30, no UI.
Expect this to take few turns. When the frames line up and the review passes, answer done; do not keep polishing.
