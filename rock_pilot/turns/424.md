# Turn 424: measured rotor geometry and terrain relief in recipe/viewer.py

Implement the two newest SPEC.md sections (SPEC.md is given as context): "Change: rotor geometry is measured, not assumed" and "Addition: terrain "relief"". Everything else stays as it is.

Context for the rotor change: in the current page the rotor swings around a point beside the hub (its bounding-box centre) and its axis does not line up with the nacelle; seen from the side the hub visibly orbits. After this change the hub must stay perfectly still while the blades turn, and the rotor axis must be the nacelle's axis.
- Do the measurements once per mesh file (cache by file) on the loaded geometry; sample at most 20000 vertices per mesh for the statistics.
- For the nacelle rule: choose the body's rotation so the nacelle axis is along axis_yaw_deg; of the two possible orientations (180 degrees apart) pick the one closer to the body's planned yaw_deg; front end = the nacelle's extent along +axis direction from the tower axis.
- Expose in `window.__viewer.rotors` entries: {name, rpm, hub: [x, y, z], axis: [x, y, z]} (world space) for testing.

Relief: follow the SPEC text. Build it only when terrain.texture and terrain.relief are both present. Keep triangle count report correct.

Return the whole file.
