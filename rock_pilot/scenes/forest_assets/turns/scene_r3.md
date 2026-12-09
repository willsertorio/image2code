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

The director reviewed your renders. What the director saw: The photo view is still a flat grey haze with no green: a few tall, sparse pines stand with trunks visible to the frame bottom, so we look through a thin stand rather than down onto a dense, crown-cut canopy, and the yellow oak is only a faint smudge at the bottom edge. The orbit views show a widely spaced forest of isolated pines and cones on bare grey ground, with white speckles (fireflies) on the foliage; the fog still erases everything beyond about 150 m, so the meadow, gully and emergent band cannot be read. The palm frond and terrain edge are gone, but the drone view is almost uniform fog with only ghostly crown blobs, which falls well short of 'clearly shows the canopy'.
CORRECTIONS, most important first:
1. Fog is still several times too dense, so the round-1 values were apparently not applied. Verify the world Volume Scatter/Absorption density actually reads 0.0035 or lower; if it is already set, drop it to 0.002. Make sure the height layer is a separate density gradient (full strength from z=-60 to +40, 25% above +80) and is not multiplied on top of a leftover 'doubles per 60 m' term. Acceptance test: near crowns at Y 70-100 must render darker than #2c4a3a, and in the drone view individual crowns must read at over 50% contrast against the ground.
2. Colour is still neutral grey. Check that the conifer foliage materials use base colour #1f3d2c to #2c4a3a (not a grey leaf texture). Set the volume colour to #e6e8dc, not white/grey. Use view transform Filmic or AgX with Look 'Medium Low Contrast' and saturation -5%. Make the world background #f6f1ea at strength 1.2. Sample the render: the near canopy pixels must be green-dominant (G > R+15), not equal RGB.
3. Density is far below the brief. The photo view and orbits show perhaps 20-40 trees/ha with bare ground between them. Print the actual instance counts per zone and bring them up to Near 250/ha (about 520), Middle 180/ha and Far 100/ha. Keep the Poisson-disc spacing (3 m minimum) so crowns touch and form a continuous canopy with no visible ground in the photo view beyond Y=100.
4. Fix the photo framing so we look down onto crowns. Trunks currently reach the frame bottom. Confirm the camera is at z=+35 with ground at z≈-35 at Y=70. Pitch down to -8°. Fill Y 60-110 with 9-16 m firs and oaks so the bottom 25% of frame is crown tops cut by the frame edge. Confirm the yellow v2 oak at (8, 78) sits about 15% from the bottom, near centre.
5. Remove the white sparkle speckles on the foliage: set Clamp Indirect to 1.0, raise samples to 256 or more with the OpenImageDenoise denoiser, and check that the leaf alpha uses Alpha Clip/Hashed correctly, not transparent-to-sky.
6. Add variety and grounding. The young_fir renders as smooth uniform cones and some small round bushes look pasted on, so replace or vary those with v0/v1/v2 meshes at scale 0.75-1.25. Snap every instance origin to the terrain surface sampled at the trunk base, sunk 0.3 m, so there is no floating. Re-render the orbits so the meadow at (-40, -190), the gully at X=-210 and the emergent band are identifiable.