Asset `main_peak`, kind "rock", variants: 1 (object names `main_peak_0`...). It is one of the landforms in the photograph.

BRIEF from the director:
The hero massif, exactly as in the photo, seen from the front (the -Z side faces the camera).

Footprint and height: 3200 m wide (X) by 2400 m deep (Z), relief 1100 m above the base. The model includes the summit pyramid and the whole left ridge.

Large form:
- The summit is a sharp point at X = +250 m from centre, Z = +200 m behind the centre line, height 1100 m.
- Three ridges leave the summit.
- The front-left ridge descends to the left (-X) at about 35 degrees. It drops to a notch at X = -500 m, height 800 m. It then carries a chain of 4 jagged rocky sub-summits between X = -700 and X = -1100 m, heights 860, 830, 870 and 820 m, spaced about 120 m apart like broken teeth. Past them it drops to 600 m, then rises to a final rocky spur at X = -1550 m, height 700 m, before falling to 300 m at the left edge.
- The right ridge falls steeply (about 50 degrees) from the summit to X = +900 m, height 500 m, forming a dark rocky right face.
- The rear ridge runs backward (+Z) and fades to 400 m at the back edge.
- About 40 m below the summit on the right ridge sits a small shoulder bump, 30 m tall.

Steep rock and smooth snow:
- The upper front-left face of the pyramid is broad, smooth snow at 35 to 40 degrees, the brightest area.
- The front-centre to right of the pyramid is a steep, darker face, 45 to 55 degrees, cut by 5 vertical rock ribs.

Medium structure:
- Below the pyramid, at height 400 to 600 m, a wide rocky buttress zone of stepped cliff bands 20 to 40 m tall, with snow on every ledge.
- Two snow couloirs, 30 m wide, run down the front face at X = 0 and X = +450 m.
- In front of the main pyramid, at height 350 m and X = -200 m, a lower rocky rib projects forward with a dark gully on its right side.
- The lower slopes below 300 m are smooth, rolling snow.

Snow cover: 75%. Rock shows on slopes steeper than 45 degrees, on the ridge teeth, on the cliff bands and on the right face. Snow sits on every surface under 40 degrees, including small ledges.

Colours:
- Snow: #f3f5f9 lit, #b8c2d6 shaded.
- Rock: #6e6862 lit, #4a4642 shaded, #3a3734 in deep gullies.
- Add a slight blue tint to snow that faces away from the upper-left light.

What makes it recognisable: the clean pointed pyramid with a slightly concave left skyline, the toothy left ridge, and the dark, steep right face.

Avoid: a symmetric cone, rounded blobby tops, uniform noise, green or brown tones, and an overall snow-free look.

Rewrite your script (attached as current content).

The director reviewed the turntable render (attached). What the director saw: The model reads as a snow-covered cake: a rounded-rectangle plateau standing on a tall vertical grey wall that runs around the whole footprint, with a low, blunt summit bump and a few radial streaks of rock painted on otherwise uniform snow. The toothy left ridge is a row of tiny bumps, there is no dark steep right face, and the close view shows a blocky, low-resolution mesh with pixelated rock colour.
CORRECTIONS, most important first:
1. Remove the vertical base wall/skirt entirely. The heightfield must fall naturally to 0 m at the footprint edge over the outer 300-500 m on all sides, with an irregular, non-rectangular outline. Do not offset the whole surface upward; the base terrain should sit at 0-300 m, not on a 500 m plinth.
2. Rebuild the large form from the ridge lines instead of a plateau. Put the summit at (X +250, Z +200, 1100 m) and make the terrain between the ridges drop away steeply, so that 400 m to either side of any crest the ground is at least 300 m lower. The front-left ridge should fall at 35 deg to the 800 m notch at X -500 with a slightly concave skyline. The right ridge should fall at 50 deg to 500 m at X +900. The rear ridge should fade to 400 m at the back edge. From the front, the summit pyramid should occupy the upper 500 m of the silhouette as a clean triangle.
3. Make the left-ridge teeth real. Add 4 sharp rocky pinnacles at X -700, -820, -940 and -1060 m, at heights 860, 830, 870 and 820 m, each with 40-70 m of prominence above the cols between them and side slopes of 55-65 deg. Then drop the ridge to 600 m, add a rocky spur at X -1550 m (700 m), and fall to 300 m at the left edge. Paint all of these #6e6862 / #4a4642.
4. Create the dark right face. From the summit, the front-centre-to-right sector down to 500 m should be a 45-55 deg face painted rock (#4a4642 base), cut by 5 vertical ribs spaced about 90 m apart and standing 15-25 m proud, with gullies #3a3734 between them. Add the 30 m shoulder bump 40 m below the summit on the right ridge. Keep the front-left face smooth and bright snow #f3f5f9.
5. Increase the heightfield resolution to about 3 m grid spacing (at least 1000x750 vertices), so that rock/snow boundaries and edges are not blocky. Replace the radial streak painting with a slope-based mask: rock above 45 deg, snow below 40 deg. Add stepped cliff bands 20-40 m tall at heights 400-600 m with flat, snow-covered ledges between them. Add 30 m snow couloirs at X 0 and X +450 m, and the forward rock rib at X -200 m, 350 m height, with a dark gully on its right side.