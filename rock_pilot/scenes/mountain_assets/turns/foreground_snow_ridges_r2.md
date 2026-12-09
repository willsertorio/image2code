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

The director reviewed the turntable render (attached). What the director saw: The model is a flat rectangular slab with vertical cliff walls on all four sides. It has three low, mushy bumps on top, and its 'rock' is checkerboard pixel-noise patches pasted on the snow rather than dark sculpted faces. From the side views the ridges look like long extruded tubes running front-to-back, so the front silhouette is almost flat and nothing like the rolling ridge band in the reference.
CORRECTIONS, most important first:
1. Remove the box walls. Fade every edge of the heightfield to 0 m over the outer 300 m (smoothstep falloff) on all four sides, so the asset sits on the ground with no step or vertical skirt.
2. Rebuild the large form as three ridges whose crests run left to right (along X), each a rounded mound about 900-1100 m wide. Use crest summits at X=-1100 m (300 m), X=0 (220 m) and X=+1100 m (340 m), all at Z=+100 m. Put saddles of 150 m at X=-550 and X=+550. Slope the front (-Z) faces down at 25-35° to 0 m at Z=-750, and let the back faces fall more gently at about 20°. Add a 30x30 m flat shoulder at X=-1300, height 280 m.
3. Sculpt real rock in the heightfield instead of noise speckle. At X=-1500 to -1000 on the front face, between heights 100 and 250 m, cut a 150 m tall buttress of vertical slabs: 5-7 parallel ribs 40-60 m apart, each standing 8-15 m proud, with faces at 55-70°. At X=+800, heights 80-200 m, add a 120 m craggy face of stepped fractured blocks, 20-40 m benches with 60° risers. Paint rock only where slope exceeds 45°: #6a645e on lit faces, #44403c in clefts. Use clean, solid patches, not dithered pixels.
4. Place 8-12 small outcrops (10-30 m) along the crest lines as sharp-edged knobs, each with rock colour on its steep downhill side and a snow cap on top. Keep total rock coverage around 15%.
5. Add medium-scale snow structure: soft drift lobes and 2-3 shallow gullies per ridge on the front face, 15-30 m deep and 150-250 m apart, running downslope. Shade the snow from #f3f5f9 on sun-facing slopes to #b8c2d6 in gullies and lee sides, so the forms read as pillowy and not as a flat white blob.