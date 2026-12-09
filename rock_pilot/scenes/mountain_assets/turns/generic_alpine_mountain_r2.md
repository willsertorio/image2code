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

The director reviewed the turntable render (attached). What the director saw: Variant 0 is a near-perfect cone with a few radial grooves and a uniform 'washboard' noise texture of small bumps over the whole upper slope. Snow and rock are spread evenly with no ledges or bands, there is a flat disc and a grey square skirt/plinth at the base, and variant 1 is a row of six identical, evenly spaced, rounded cones rather than a jagged saw-tooth ridge.
CORRECTIONS, most important first:
1. Remove the base plinth and disc: the grey square border and flat ring at z=0 must go. Taper the heightfield to 0 over the outer 300 m with a smooth falloff so the base blends into the terrain with no step. Make the lower 200 m smooth, rolling snow (#f3f5f9) with gentle 5-15 m undulations, not a flat apron.
2. Replace the uniform high-frequency bump noise, which reads as ripple/washboard, with horizontal stepped limestone bands. Quantize the height above 250 m into terraces 20-40 m tall, with near-vertical risers (>60°) and ledges of 8-15°. Vary the terrace spacing by ±30% and warp the band lines with low-frequency noise of 400 m wavelength, amplitude 30 m. Apply snow to the ledges and rock (#6e6862 lit, #4a4642 shaded) to the risers.
3. Variant A: break the cone. Build 3 sharp ridges at 0/120/240° as ridged-noise crests. Each crest should stand 60-100 m proud of the faces between them, with 2-3 teeth per ridge (bumps of 40-80 m at irregular distances of 300-900 m from the summit). Make the face between 0° and 120° a 50° rock wall. Give the other two faces a 35° snow slope with a concave profile, and offset the summit 150 m off-centre for asymmetry. Cut 4-6 couloirs 20-40 m wide and 15-30 m deep down each face, running downhill, rather than the current radial grooves only.
4. Variant B: do not use six identical cones. Run one continuous crest along X at 700-850 m, saddles no lower than 600 m, with 6 towers of different heights (720-850 m) and widths (80-250 m) at irregular spacing. Make the north side 55-65° rock with gullies, and the south side 30-35° with 3-4 cliff bands of 30 m. Base footprint depth in Y should be about 1500 m, tapering, not a rectangular block with a flat front.
5. Snow and rock rule: rock where slope >45° and on crests (positive curvature), snow elsewhere, targeting 75-80% snow. Shade snow toward #b8c2d6 on faces away from the sun. Add a 1-3 m-scale vertex colour jitter on rock (±8% value) so the rock is not flat grey. Also build Variant C (750 m plateau at 10°, 150 m cliffs on 3 sides, ramp on the 4th) in the same banded style.