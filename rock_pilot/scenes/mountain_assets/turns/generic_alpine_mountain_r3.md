Asset `generic_alpine_mountain`, kind "rock", variants: 3 (object names `generic_alpine_mountain_0`...). It is an invented asset for the surroundings; match the style of the photograph.

BRIEF from the director:
Surrounding limestone mountains that ring the scene on all sides, built in the same style as the photo. Each will be reused 6 to 10 times, scaled 0.6 to 1.5 and rotated.

Footprint and height: 3000 m by 3000 m, relief 900 m.

Variant A: a pointed pyramid.
- Summit at the centre, 900 m.
- 3 main ridges at 0, 120 and 240 degrees, each with 2 to 3 rocky teeth.
- One face is steep rock at 50 degrees; the others are 35-degree snow faces.

Variant B: a long, saw-tooth ridge.
- Runs 3000 m along X, with a crest at 700 to 850 m carrying 6 jagged towers.
- The north side is steep and rocky; the south side is a stepped snow slope with cliff bands.

Variant C: a broad, flat-topped massif.
- A plateau at 750 m with a gentle snowy top of about 10 degrees.
- The plateau is ringed by 150 m vertical cliff bands on three sides.
- One side is a long ramp down to the base.

Medium structure for all variants:
- Horizontal stepped limestone cliff bands, 20 to 40 m tall, with snow on the ledges.
- Couloirs 20 to 40 m wide.
- The lower 200 m is smooth, rolling snow.

Snow cover: 75 to 80%. Rock shows on slopes steeper than 45 degrees and on ridge crests.

Colours:
- Snow: #f3f5f9 lit, #b8c2d6 shaded.
- Rock: #6e6862 lit, #4a4642 shaded.

Avoid: perfect cones, repeated identical noise, and green vegetation.

Rewrite your script (attached as current content).

The director reviewed the turntable render (attached). What the director saw: Variant A is still a near-perfect symmetric cone: the terraces show as thin, evenly spaced contour-line ripples on every side, the ridges are faint grooves, there is no 50° rock face, and the black square plinth and noisy grey ring are still around the base. Variant B (variant 1) is a rectangular block with a vertical front wall and a flat step at the base, carrying near-identical conical towers; Variant C is not shown.
CORRECTIONS, most important first:
1. Remove the base geometry for real. Delete every object or mesh other than the heightfield: the black square border and the grey noisy disc at z=0 are still rendered. Multiply the height by a smoothstep falloff that goes from 1 at 1200 m radius to 0 at 1500 m, so the edge vertices sit at exactly z=0 with a zero slope. On Variant B, apply the same falloff in Y, and also in X over the last 300 m, so the vertical front wall and the side steps disappear.
2. Variant A shape: build it as max(cone, ridges), not as a cone. Place the summit 150 m off-centre at 900 m. Add 3 ridge crests at 0/120/240° with a sharp ridged profile (exponent about 2), standing 80 m above the faces, and drop each face between them 60-100 m as a concave hollow. Make the face between 0° and 120° 50° steep with exposed rock (#6e6862 / #4a4642) over at least 60% of its area. Add 2-3 teeth of 40-80 m per ridge at 300, 550 and 850 m from the summit.
3. The terraces read as washboard. Make them fewer and bolder: 6-10 bands of 25-40 m, applied only where the local slope is above 30°. Each band needs a riser of 70° or more, at least 6 m tall, painted rock, with a snow ledge of 8-15° and 8-20 m deep. Break each band into segments 100-400 m long so they do not form continuous rings. Warp the band heights with 400 m noise of 30 m amplitude.
4. Cut 4-6 couloirs per face 20-40 m wide and 20-30 m deep. Give them a V cross-section that runs straight downhill from 50-100 m below the crest to the 250 m level, with snow in the floor and rock on the side walls. Snow and rock: rock where slope is above 45° or on positive-curvature crests; aim for 20-25% rock visible from the front, and darken the shaded snow toward #b8c2d6.
5. Variant B: one continuous crest at 700-850 m, saddles no lower than 600 m. Use 6 towers of different heights (720, 850, 760, 800, 735, 780 m) and widths (80-250 m) at irregular X spacing. Make the north flank 55-65° rock with gullies and the south flank 30-35° with 3-4 cliff bands of 30 m, with the Y footprint tapering to about 1500 m. Also render Variant C: a 750 m plateau at 10°, 150 m cliffs on 3 sides, and a ramp on the 4th.