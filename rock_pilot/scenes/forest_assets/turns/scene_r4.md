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

The director reviewed your renders. What the director saw: The photo view now has the right overall structure: a hazy ridge climbing from left to right, about 30% fog and sky at the top, a visible yellow oak low and centre-right, and continuous forest with no terrain edge in any orbit. The whole scene is still neutral grey rather than blue-green, and the fog is still several times too dense: trees at about 150 m are already pale grey ghosts, and the drone view is almost a uniform grey sheet with only faint crowns. The camera still looks level at trunks of isolated tall pines instead of down onto a dense, touching canopy; the mid-ground young_fir are uniform spike cones in regular stands; and white sparkle speckles remain on all foliage.
CORRECTIONS, most important first:
1. Fog is still far too dense, so the round-1 and round-2 values have not taken effect. Print the world volume node values and set Principled Volume density to 0.0015 with colour #e6e8dc and anisotropy 0.3. Delete any extra volume cube or domain, and any height-fog math multiplying density. Acceptance: in the drone view, crowns at about 35 m distance must read at over 60% contrast, and in the photo view trees at Y≈150 must still read dark green-sage #4f6b5a, not grey.
2. Colour is still grey. Sample the near-canopy pixels and require G > R+15. Set conifer leaf BSDF base colour to #1f3d2c through #2c4a3a with no grey image texture multiplied in, and oak leaves to #2e4a2a. Set view transform to AgX, Look to Medium Low Contrast, and saturation to 0.95, not 0.8. Set the world background to #f6f1ea at strength 1.2.
3. Fix the photo camera so it looks down onto crowns. Set the camera to (0, 0, 35) and pitch to -10°. Plant Y 60–110 at 300/ha with 9–16 m young_fir and oak so that the bottom 25% of the frame is crown tops cut by the frame edge and no trunk reaches the bottom. Keep the yellow v2 oak at (8, 78), about 15% up from the bottom near centre.
4. Make the Middle zone (Y 150–300) a continuous canopy of mixed pine crowns, not rows of spike cones. Replace at least 70% of the narrow young_fir cones with tall_pine v0/v1/v2 at scale 0.75–1.25. Keep Poisson-disc spacing at 3 m minimum with 40% clumping at 25 m, so crowns overlap and no ground shows beyond Y=100.
5. Remove the white sparkle speckles. Set leaf materials to Alpha Clip at threshold 0.5 (or Alpha Hashed in Cycles), Clamp Indirect to 1.0 and Clamp Direct to 4. Use 512 samples with OpenImageDenoise. Check that no leaf has an emission or transparency channel that shows the sky through it.
6. Lower the sun strength to 0.6 at 40° elevation with a 20° angle. Add a 10% vignette and lift the mids slightly, so the sky reads #f6f1ea and the near canopy reaches about #13261d in the darkest shadows.