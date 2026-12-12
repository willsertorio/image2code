SECTION 10 of a rebuild of the auditorium scene: DEPTH OF FIELD in the photo view.

(Note for the step that chooses the files: the whole text of this tweak is handed to every edit anyway, so keep each per-file brief to two or three short sentences and use no double-quote characters inside it.)

Image attached: the first screenshot (labelled "screenshot from the person") is the approved scene from the photo viewpoint: the wooden seat backs right in front of the lens are softly out of focus, the middle and far rows and the back wall are sharp, exactly as in the reference photograph.

A. NEW in recipe/viewer.py: two more `light_tweaks` values, handled by the existing grading pass (the full-screen pass that already applies contrast, saturation and temperature).
  - `depth_of_field` (0 to 3, default 0 = off): strength of the blur. `focus_distance_m` (default 8): distance from the camera that is perfectly sharp.
  - The grading pass must run whenever depth_of_field > 0 (add it to the test that decides whether the pass is needed), and its render target needs a depth texture attached (keep the target's multisampling and stencil as they are; use a depth-stencil texture format if the target has a stencil buffer).
  - New uniforms for the grading shader: the depth texture, the blur strength, the focus distance, the camera's near and far, and the target's size in pixels. Update near/far, strength and focus every frame before the pass is drawn. The blur strength sent to the shader is the tweak value ONLY in the explicit photo view; in every other view, and once the user moves the camera, it is 0.
  - In the shader, wherever the scene colour is read, read it through a function that blurs by depth when the strength is above 0: linear depth d from the depth texture (perspective depth to view distance using near and far); circle of confusion in pixels coc(d) = min(strength * 0.012 * heightPx * |d - focus| / max(d, 0.05), 0.03 * heightPx). Gather about 40 samples on a golden-angle spiral disc of radius R = 0.03 * heightPx * min(1, strength) around the pixel (sample i at radius sqrt(i/40)*R, angle i*2.39996 rad). Each sample has its own depth and coc; a sample that is FARTHER than the centre pixel may contribute at most with twice the centre's coc (so a sharp background does not bleed over a foreground edge, while a blurred foreground still spreads over what is behind it); its weight is a smooth step that is 1 when its coc reaches its distance from the centre and 0 when not (smoothstep(radius - 1, radius + 1, coc)). Clamp very bright samples (to about 8) before adding. Result = weighted mean including the centre pixel with weight 1.
  - Add both values to the on-page light panel as sliders next to contrast ("Depth of field (blur)" 0..3 step 0.01, "Focus distance" 0.3..40 m step 0.1), read their start values from scene.json `light_tweaks`, and include them in what the panel exports.
Put a one-line comment naming the two keys where they are read (SPEC.md cannot be edited in this workflow).

B. scene.json: light_tweaks becomes {"depth_of_field": 0.34, "focus_distance_m": 13, "contrast": 1.25}. Do NOT touch `generate`. Change nothing else.

RESULT TO CHECK
In the photo view the nearest seat backs along the bottom of the frame are clearly blurred while the seats from the middle of the hall to the back wall, the door and the projector stay crisp; the other views are entirely sharp.
