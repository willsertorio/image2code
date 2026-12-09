LAYOUT BRIEF: Julian Alps winter telephoto

Conventions: compass azimuth 0° = +Y, clockwise (90° = +X). For ring items, x = d·sin(az) and y = d·cos(az). Yaw 0 means the asset front faces −Y. "Raycast" means drop the item onto the surface below it, then apply the stated sink.

PHOTO CAMERA
- Position (0, 0, 30); terrain at the origin is z = 0, a small knoll.
- Pitch +5° above horizontal, yaw 0 (looking along +Y), roll 0.
- Vertical FOV 16° at 3:2 aspect, which gives a horizontal FOV of about 23.7° (half-angle 11.9°).
- Sensor fit: vertical.

BASE TERRAIN
- One 20 × 20 km grid centred at (0, 3000), at least 400 × 400 subdivisions.
- An outer low-res apron disc of radius 45 km continues the same heights so the far ring sits on ground.
- Relief, as heights z:
  - Knoll at the origin, 0 m.
  - Trough at y 3000–5000, about −260 m. This is where the foreground ridges sit.
  - Ground rises to 0 m under the range at y 6500–8500, then to +200 m from y 9000 northward.
  - Village basin centred at (−5500, −3500), z −450, about 2.5 km wide.
  - Broad side valleys at az 90° and 250°, z −350.
  - Ground behind the camera undulates from −200 to +150.
  - 1.5 km-scale noise, ±60 m.
- Colours:
  - Snow #f3f5f9 lit, #b8c2d6 shaded, everywhere above z −150.
  - From −150 to −350, blend into a forest tone #3d4a3a speckled with snow.
  - Below −380, meadow #6b7355 with patches of #9aa08a.
  - Slopes steeper than 40° get rock #6e6862, shaded #4a4642.

PHOTO-VIEW PLACEMENTS

1. main_peak
   - x −320, y 7000, z −50 (5% sink), yaw 0, scale 0.90, variant 0.
   - The summit (right of the asset centre) lands at about x −60, z 970, which puts it at 49% width and 34% from the top.
   - The left ridge runs out to the left frame edge.

2. right_col_ridge
   - x 1500, y 7300, z −30, yaw 0, scale 0.95, variant 0.
   - Its left flank forms the col at 73% width; the rounded crest (about z 560) reaches the right edge.

3. foreground_snow_ridges
   - x −200, y 4500, z −275 (relative to the trough at −260), yaw 0, scale 1.2, variant 0.
   - The crests reach about z 150, which forms the lower 30% band.

4. mountain_hut, right ridge
   - x 1000, y 7300, raycast onto right_col_ridge, sink 0.5 m, yaw −10°, scale 1.0.

5. mountain_hut, lower-left shoulder
   - x −900, y 6500, raycast onto main_peak or terrain, sink 0.5 m, yaw 15°, scale 1.0.

6. Backdrop behind the phot