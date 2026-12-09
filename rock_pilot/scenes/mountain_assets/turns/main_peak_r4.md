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

The director reviewed the turntable render (attached). What the director saw: The massif is still built from radial pie-slice sectors meeting at the summit, as the top view shows. It sits on a black base plate and has a grey vertical ring around the base, comb-like striation marks on the front, and four tiny rounded bumps for teeth at the far left. From the front it reads as a low, flat-topped mound with a small point at the right, not the clean triangular pyramid with a toothy left ridge and dark right face in the photo.
CORRECTIONS, most important first:
1. Delete the sector/wedge code, the black base plate and the grey base ring completely, and rebuild the heightfield from scratch on a 3 m grid. Use h(x,z) = max over ridge segments of (crest_height_along_segment - d_perp * tan(side_slope)). Crest polylines: front-left ridge (250,200,1100) -> (-500,0,800) -> teeth -> (-1300,0,600) -> (-1550,-50,700) -> (-1600,0,300). Right ridge (250,200,1100) -> (900,100,500). Rear ridge (250,200,1100) -> (300,1200,400). Side slopes are 38 deg on the front-left (snow) side and 55 deg on the right and front-right (rock) side. Then multiply by an edge falloff that brings the last 400 m to 0-80 m, with 150 m irregular outline noise. Clamp at 0 so there is no wall or plate.
2. Make the summit a true pyramid. At 300 m horizontal distance from (250,200) the ground must be at or below 850 m, and at 600 m it must be at or below 650 m. From the front, the silhouette between X -500 and +900 must be a clean triangle with a slightly concave left edge (35 deg average) and a straight 50 deg right edge. The flat plateau currently spanning X -1200 to 0 at roughly 700 m must not exist: the ground between ridges must drop at least 300 m within 400 m of any crest.
3. Remove all comb or striation patterns. On the front face from X +150 to +700, below the summit down to 500 m, add exactly 5 vertical ribs as separate narrow ridge segments. Space them 90 m apart, make each 30 m wide and standing 20 m proud, and set 50 deg gullies between them painted #3a3734.
4. Rebuild the teeth as part of the left ridge crest at X -700, -820, -940 and -1060, crest heights 860, 830, 870 and 820 m, with cols at 795 m. Each tooth gets 2-3 sub-points 15 m apart, a 60 deg side slope and a lean of up to 10 deg. Paint them all rock #6e6862 lit / #4a4642 shaded. They must be clearly visible against the sky in the front view.
5. Paint purely from the surface normal. Use rock where slope is over 45 deg, snow #f3f5f9 where it is under 40 deg, and blend between them with 30 m vertex noise. Shade by light direction from the upper-left: rock faces turned away get #4a4642, snow faces turned away get #b8c2d6. Then add stepped terraces at 400-600 m on the front: quantize height into 30 m steps with 25 m flat ledges, which will receive snow from the slope rule automatically.