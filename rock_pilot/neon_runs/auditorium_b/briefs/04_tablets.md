SECTION 4 of a rebuild of the auditorium scene: WRITING TABLETS on the aisle-side seats.

(Note for the step that chooses the files: the whole text of this tweak is handed to every edit anyway, so keep each per-file brief to two or three short sentences and use no double-quote characters inside it.)

Images attached: the first two screenshots (labelled "screenshot from the person") show the approved result: beside each aisle, the last seat of every run carries a folded wooden writing tablet hanging on the outside of its side panel.

WHAT IT LOOKS LIKE
Only the seat at the end of a run (next to an aisle, or at the end of a row) has a tablet, and only on its open side, outside the wooden side panel. The tablet is a rounded light-oak board on a small steel hinge arm; stowed, it hangs from its top edge beside the panel, swung a little away from the panel at the bottom and tipped a little forward. Seats inside a run have none. Left ends and right ends are mirror images.

ASSET: `meshes/chair_tablet.glb` (already in the meshes folder): a second generated mesh of the SAME chair that carries the folded tablet on one of its sides. Same orientation as the chair mesh (front +Z), own baked texture. Only its tablet is wanted, never its chair.

A. NEW in recipe/viewer.py, inside the mesh seat block of section 3 (`arc_array.seat_model.type "mesh"`):
`seat_model.tablets: true` with `seat_model.tablet_file: "meshes/…glb"`, `tablet_from` (default 1.0), `tablet_z` (default 0), `tablet_tilt_deg` (default 0), `tablet_pitch_deg` (default 0).

A1. Load `tablet_file` the same way as the chair (non-indexed geometry with world matrix and seat yaw baked in, its texture kept). Take its bounding box: bottom minY2, height H2, middle of Z.
  Scale kT = k * (chair mesh height / H2), with k the chair's scale from section 3 — both meshes are the same chair, so equal heights mean equal size.
  Chair middle in X: this mesh is lopsided because of the tablet, so do not use its box centre. Use xc = the mean x of all vertices higher than 0.72 * H2 above the bottom (the back shell, which is symmetric).
  Tablet side T: +1 when the box reaches farther from xc on the +X side than on the -X side, else -1.
A2. Keep only the tablet: a triangle is kept when ALL three of its vertices lie farther out than the chair's outer face on the tablet side, i.e. T * (x - xc) * kT >= tablet_from * halfW * k (halfW and k are the chair's from section 3). Re-base kept vertices like the chair: ((x - xc)*kT, (y - minY2)*kT, (z - midZ)*kT + z_offset + tablet_z).
A3. Stowed pose: pivot point = (T * tablet_from * halfW * k, the highest y of the kept geometry, the mean z of the kept geometry). Rotate the kept geometry (positions and normals) about that pivot: first about the Z axis by T * tablet_tilt_deg (the bottom swings away from the panel), then about the X axis by tablet_pitch_deg (it tips forward).
A4. Instances: use the run-end list of section 3 (seat + which local side is open). For run ends whose open side equals T use the geometry as is; for the others use a mirrored copy (negate x of positions and normals and swap two vertices of every triangle, with their normals and uvs, so the faces still point outward). One instanced mesh for each of the two groups, placed like the seats (position, yaw, row scale). Material: the same kind of masked seat material as section 3 but built with the tablet mesh's own texture, drawn double-sided. These instances must not be frustum-culled as a group.
A5. Python side of viewer.py: every `arc_array.seat_model.tablet_file` must be added to the list of mesh files embedded in the page.

Put a short comment above the block naming the keys (SPEC.md cannot be edited in this workflow).

B. scene.json, piece "seat" → arc_array.seat_model: add "tablets": true, "tablet_file": "meshes/chair_tablet.glb", "tablet_from": 0.94, "tablet_tilt_deg": 14, "tablet_pitch_deg": -16. Do NOT touch `generate`. Change nothing else.

RESULT TO CHECK
Along both aisles every row ends in a seat with a small light-wood tablet hanging outside its side panel, on the aisle side, on both sides of the aisle (mirrored); no tablets in the middle of rows; no second chair appearing beside the end seats.
