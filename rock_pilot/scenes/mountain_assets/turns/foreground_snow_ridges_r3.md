Asset `foreground_snow_ridges`, kind "rock", variants: 1 (object names `foreground_snow_ridges_0`...). It is one of the landforms in the photograph.

BRIEF from the director:
The lower band of rolling snow ridges in the photo's foreground, seen from the front (the -Z side faces the camera).

Footprint and height: 3500 m wide (X) by 1500 m deep (Z), relief 350 m.

Large form:
- 3 smooth, rounded snow ridges run roughly left to right, each with a soft crest. Heights from left to right: 300 m, 220 m and 340 m.
- A shallow saddle at 150 m lies between each pair of ridges.
- The left ridge has a flat shoulder, 30 m by 30 m, at X = -1300 m, height 280 m, where a small hut stands.

Medium structure:
- On the left end, at X = -1500 to -1000 m, a dark rock buttress, 150 m tall, faces forward, made of vertical slabs.
- In the centre-right, at X = +800 m, a large craggy rock face, 120 m tall, made of fractured blocks.
- Scattered rock outcrops, 10 to 30 m, sit along the crests.
- Slopes are 20 to 35 degrees, with snow drifts that soften every edge.

Snow cover: 85%. Rock shows only on the two buttresses and the small outcrops.

Colours:
- Snow: #f3f5f9 lit, #b8c2d6 shaded.
- Rock: #6a645e lit, #44403c shaded.

What makes it recognisable: smooth, pillowy snow forms with a few sharp, dark rock faces.

Avoid: peaks, and any form taller than 350 m.

Rewrite your script (attached as current content).

The director reviewed the turntable render (attached). What the director saw: The model is a flat rectangular snow plate with a low, nearly featureless front silhouette: only two soft humps at the ends, a straight row of tiny grey pebbles along the crest, and two grid-like stacks of rectangular boxes standing in for the rock buttresses. The side views show the relief concentrated at the back, and they also show a visible slab edge with black underside and void areas; the top view has a large black hole across the front-left band.
CORRECTIONS, most important first:
1. Fix the base and the holes. The black regions in the top, three-quarter and side views mean the front band is missing or below 0 m, and the plate edge shows as a slab. Make the heightfield one continuous grid covering the full 3500x1500 m with every height >= 0. Fade the heights to exactly 0 m over the outer 300 m with a smoothstep on all four sides, so there is no visible plate thickness, edge or underside.
2. Rebuild the front silhouette as three clearly separate rounded ridges, so the front view is no longer a flat line. Use crests at X=-1100 (300 m), X=0 (220 m) and X=+1100 (340 m), with dips to 150 m at X=-550 and X=+550. Place the crests at Z=0 to +100, not at the back edge. The front faces should descend at 25-35° to 0 m by Z=-650, and the back faces at about 20°. Each ridge should be 900-1100 m wide with a soft, rounded top of about 150 m radius.
3. Replace the box-grid rock blocks with rock sculpted into the heightfield surface, so nothing sticks out as a separate extruded rectangle. Left buttress: at X=-1500 to -1000 on the front slope, heights 80-250 m, carve 5-7 irregular vertical ribs 40-60 m apart that stand 8-15 m proud, with faces at 55-70°, varying widths, and edges that taper into the snow. Right crag at X=+800: heights 80-200 m, with 3-4 irregular stepped benches 20-40 m deep, 60° risers, and jagged rather than straight block outlines. Colour the risers #6a645e and the clefts #44403c.
4. Replace the evenly spaced row of pebble outcrops. Place 8-12 knobs, 10-30 m tall, at irregular spacing, set slightly below the crests on the front faces as well as on the crests. Give each knob a steep downhill face of at least 50° coloured with the rock hex values, plus a snow cap. Merge them into the slope so none look like separate stones resting on top.
5. Replace the blotchy dark noise patches in the snow shading with real form. Cut 2-3 downslope gullies per ridge on the front faces, 15-30 m deep and 150-250 m apart, and add drift lobes. Shade by slope and orientation from #f3f5f9 on sun-facing slopes to #b8c2d6 in gullies and lee sides, with no isolated dark spots.