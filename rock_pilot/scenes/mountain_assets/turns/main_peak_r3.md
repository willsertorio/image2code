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

The director reviewed the turntable render (attached). What the director saw: The massif is still a broad, rounded dome built from radial pie-wedge sectors: sharp seam creases run from the summit in every view, and the top view shows a pinwheel. A uniform grey rock ring wraps the mid-height and a black square plate shows under the model. The left teeth are four identical evenly spaced cones, and the right face has comb-like horizontal striations instead of vertical ribs, so from the front it does not read as the photo's clean pyramid with a dark right face.
CORRECTIONS, most important first:
1. Remove the radial sector construction and the black base plate. Build the heightfield as the max of ridge-line profiles. Each ridge is a polyline crest with a V cross-section: elevation = crest height minus distance-to-crest times tan(slope), with slope 40 deg on the snow side and 55 deg on the rock side. There must be no seams or creases except along the ridge crests. Blend the outer 400 m smoothly down to 0-100 m with an irregular outline.
2. Make the summit pyramid dominate the front silhouette as a clean triangle from 1100 m down to about 600 m. The left skyline falls at 35 deg with slight concavity to the 800 m notch at X -500. The right skyline falls at 50 deg to 500 m at X +900. The summit must be a sharp point with no dome shoulders, so that at 300 m horizontal distance from the summit the ground is no higher than 850 m.
3. Paint by slope, not by height. Remove the grey mid-height ring. Use rock #6e6862 lit / #4a4642 shaded where slope is over 45 deg, snow #f3f5f9 where slope is under 40 deg, and blend over 40-45 deg, adding vertex noise at 20-50 m scale so the boundary is broken. Aim for 75% snow, with the front-left face fully bright snow and the right face mostly dark rock.
4. Replace the comb striations on the right face with 5 vertical ribs. Space them 90 m apart, 25-40 m wide, standing 15-25 m proud, running from the summit area down to 500 m. Fill the gullies between them with #3a3734 and thin snow streaks. Add the 30 m shoulder bump 40 m below the summit on the right ridge.
5. Make the left teeth irregular. Place them at X -700, -820, -940 and -1060 m, heights 860, 830, 870 and 820 m. Give each a different asymmetric shape, with 2-3 sub-points 10-20 m apart and a lean of up to 10 deg. Set the cols between them at 790-810 m. Continue the ridge down to 600 m and then add the 700 m spur at X -1550. Add stepped cliff bands 20-40 m tall at 400-600 m on the front, with snow-covered flat ledges between them.