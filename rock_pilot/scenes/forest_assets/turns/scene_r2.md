Scene script contract (this replaces the asset contract in the system prompt): `python scene.py --assets <folder with the asset GLBs> --out <folder> [--views photo,orbit0,orbit1,orbit2,orbit3,drone] [--samples N]`.
- Assets: `tall_pine.glb`; `young_fir.glb`; `understory_oak.glb`. Each GLB holds 3 variants as mesh objects `<asset>_0..2` with their base at the origin (glTF import gives Z-up). Never copy mesh data: every placed plant is a new object sharing the variant's mesh (linked duplicate) with its own location, rotation about Z and uniform scale. Keep the imported originals hidden from render.
- World: Z up, origin on the ground below the photo camera, the photo camera looks along +Y.
- Terrain: one mesh (grid, at most 400 x 400 quads), height from an analytic function h(x, y) you define (slope + low-frequency noise from numpy), so that every plant is placed at z = h(x, y) minus 0.15 m. Matte ground material.
- Placement is deterministic (seeded numpy), with a minimum spacing between plants, following the director's zones. No plant within the director's camera gap.
- Fog: do NOT use volumetrics (too slow). Render the Mist pass and mix the fog colour over the image in the compositor using the mist value (set mist start, depth and falloff so that the director's visibility distances hold); the sky/world background is the fog/sky colour. If the compositor API fails, do the mix with Pillow/numpy from the saved passes instead.
- Light: soft overcast: world colour as ambient plus a weak, large-angle sun. Cycles on CPU, all threads, samples from --samples (default 24), no denoising, max bounces 3, transparent bounces 16, Standard view transform. Foliage must render alpha-clipped (image alpha > 0.5 -> Principled alpha).
- Views (each saved as `<out>/<view>.jpg`): `photo` 1200 x 800 from the photo camera exactly as the brief gives it; `orbit0..3` 960 x 640 from a camera 160 m from a focus point 70 m ahead of the photo camera on the ground, 60 m above that point, at azimuth 0 (behind the photo camera, looking the same way), 90, 180, 270 degrees, looking at the focus point; `drone` 960 x 640 from 220 m above the focus point looking straight down with a 50 degree field of view. Render only the views listed in --views (default all).
- Also write `<out>/placements.json`: {"camera": {"pos": [x,y,z], "pitch_deg": .., "vfov_deg": ..}, "fog": {"color": "#..", "start_m": .., "depth_m": ..}, "ground_color": "#..", "terrain": {"size_m": .., "note": "formula of h in words"}, "plants": [[asset, variant, x, y, z, yaw_deg, scale], ...]} and `<out>/terrain_heights.npy` (the float32 grid) plus save `<out>/scene.blend`.
- Print the plant count per asset, total instanced triangles, and the seconds each view took.


LAYOUT BRIEF from the director:
**LAYOUT BRIEF: Foggy Mixed-Conifer Valley**

**Camera**
- Position (0, 0, 3): 3 m above the ground directly under it. The camera stands on the lip of its own valley side and looks along +Y.
- Pitch −3°, roll 0.
- 35 mm lens, 36 mm sensor width, vertical FOV 37.8°, 1440×960.
- Expected framing: the nearest crowns (Y 70–100) are cut by the bottom of the frame. Treetops at Y≈150 sit just above frame centre. The canopy line climbs from left (about 45% down) to right (about 25% down). The top 30% is fog and sky.

**Terrain**
- One displaced plane, 1200×1200 m, centred at (0, 60).
- Camera side: ground falls at 35° from Y=5 to Y=70.
- Valley floor at z=−60 runs along X, with a meandering stream line (no water) curving ±30 m.
- Opposite slope: rises at 22° from Y=80 to a broad ridge at Y≈420 (z≈+70), then rolls down gently beyond.
- Cross gradient on the opposite slope: +0.25 m per m of X, so the ground climbs from lower-left to upper-right.
- Behind the camera (Y<0): a gentle hill rising to z=+40 at Y=−300, then easing.
- Valley ends at X=±500: rise as side spurs to +50 m, so no edge is ever in view.
- Undulation: noise with 250 m wavelength ±15 m, plus 60 m wavelength ±4 m.
- Ground colour between trunks: dark duff #2a2f22, with patches of #34402c.

**Planting** (randomise yaw; scale 0.85–1.15; mix variants v0, v1, v2 evenly; tilt 0–3°; trees stand vertical, not slope-normal)

*Camera gap:* no plants within 40 m of the camera in the ±35° cone toward +Y, and none within 8 m elsewhere.

| Zone | Area | Density | Count | Mix | Heights |
|---|---|---|---|---|---|
| Near | Y 70–150, X ±130 | 250/ha | ≈520 | 35% tall_pine, 35% young_fir, 30% understory_oak | firs and oaks 9–16 m form the foreground canopy |
| Middle | Y 150–300, X ±260 | 180/ha | ≈1400 | 55% tall_pine, 35% young_fir, 10% oak | |
| Far | Y 300–470, X ±360 | 100/ha | ≈1200 | 70% tall_pine, 30% young_fir | |
| Sides | X ±260 to ±550, Y −100 to 470 | 35/ha | ≈1100 | 50% pine, 35% fir, 15% oak | |
| Behind | Y −100 to −550 | 25/ha | ≈900 | 45% pine, 30% fir, 25% oak | |

- Near zone: use understory_oak v0/v1 only, except one v2 (yellow) oak at (8, 78). This is the photo's yellow-green accent.
- Emergents: about 60 tall_pine scaled 1.15–1.25 (36–48 m) on a ridge-line band 25 m wide. The band runs from (−180, 190) to (+260, 400), giving the ragged skyline seen in the photo.
- Total: about 5,100 plants.

**Orbit features**
1. Meadow clearing, radius 35 m, centred at (−40, −190): ground #3b4430 with a few oaks on its edge.
2. Dense gully running down the opposite slope at X=−210: 400/ha, young_fir dominant, terrain cut 8 m deep.
3. The emergent pine ridge line above, plus a sparse stream corridor 15 m wide with oaks along the valley floor.

**Atmosphere**
- World volume: fog colour #e6e8dc, exponential density 0.008 /m.
  - 50 m: about 67% contrast, deep blue-green #1e3a2e to #2c4a3a.
  - 150 m: about 30%, grey-sage #7f9585.
  - 300 m: about 9%, ghost silhouettes.
  - Beyond 400 m: gone.
- Height fog: density doubles per 60 m above z=0, so the upper-right slope dissolves faster, as in the photo.
- Sky: flat cream #f6f1ea, strength 1.2, as the dominant light.
- Sun: azimuth from behind-left of the camera, elevation 40°, strength 0.6, angular size 20°, giving very soft and barely visible shadows.

**Grade**
- Filmic, low contrast.
- Saturation −20%.
- Shadows shifted teal; crush blacks toward #13261d.
- Highlights warm cream; slight lift in mids.
- Subtle vignette 10%.
- Exposure set so the sky reads #f6f1ea, not clipped white.

Rewrite your scene script (attached as current content).

The director reviewed your renders. What the director saw: The photo view is a flat, desaturated grey wall of fog with near-identical conifer silhouettes in regular, almost grid-like rows filling the frame to the top edge; there is no dark blue-green foreground canopy, no cream sky band, no left-to-right climbing canopy line and no yellow accent. The orbit views confirm the trees are planted and standing upright, but the fog is so thick that anything past about 60 m vanishes; orbit0 shows a hard ground horizon line with bare sky beyond, and orbit2 has a palm-like frond intruding at bottom right. The drone view is almost pure grey fog with faint crown blobs, so neither the forest coverage, the gully, the meadow nor the ridge line can be judged.
CORRECTIONS, most important first:
1. Cut the fog drastically. Set the world volume to 0.0035 /m. Replace the 'doubles per 60 m' height fog with a layer that is dense only between z=-60 and z=+40 and falls to 25% of that above z=+80. Target contrast: crowns at Y 70-100 read deep #1e3a2e at about 70% contrast, trees at Y≈300 read as ghosts, and the drone view clearly shows the canopy.
2. Fix the photo framing so the top 30% is fog and sky. Raise the camera to z=+35, keep pitch -3°, and lower the opposite ridge to z≈+25 at Y=420 (slope about 12° instead of 22°). Keep the +0.25 m/m cross gradient so the canopy line sits about 45% down at the left edge and about 25% down at the right.
3. Restore colour. Give the conifer foliage base colour #1f3d2c to #2c4a3a and change the grade saturation from -20% to -5%. Crush blacks to #13261d and warm the sky to #f6f1ea at strength 1.2. The render is currently neutral grey everywhere; the near canopy should be saturated dark green and the yellow v2 oak at (8, 78) must be visible.
4. Break up the regular rows. Use Poisson-disc spacing with about 3 m minimum distance plus 40% clumping noise at 25 m scale. Widen the per-instance scale to 0.75-1.25 and mix in more young_fir and oak in the Near zone so crown shapes vary.
5. Remove the palm-like frond in front of orbit2. Swap out whatever asset that is (no palms in this biome), and enforce the 8 m no-plant radius around every camera position, including orbit and drone cameras.
6. Extend the terrain and side spurs so orbit0 shows no bare ground horizon line with empty sky beyond it. Make the plane at least 1600×1600 m and plant the Sides and Behind zones out to the edge of view. Then re-render the orbits and drone at the reduced fog so the meadow at (-40, -190), the gully at X=-210 and the emergent band are visible.