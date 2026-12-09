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