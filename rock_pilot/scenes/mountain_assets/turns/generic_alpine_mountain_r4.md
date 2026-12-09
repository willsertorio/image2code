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

The director reviewed the turntable render (attached). What the director saw: Variant A is still a roughly symmetric cone. Its rock is painted as radial spokes and thin horizontal stripes, the crest carries hair-like spikes, and the top view shows overlapping snow lobes with ragged, folded edges. The black square border and noisy grey disc are still rendered at z=0 for the third round; Variant 1 is a row of rounded, evenly banded cones on a flat-fronted block, and Variant C is not shown.
CORRECTIONS, most important first:
1. Base, third and final request: the scene must contain exactly one mesh object per variant. Delete any ground plane, disc or plinth, including any added by the render or setup script, and assert len(bpy.data.objects of type MESH)==1 before rendering. Build the heightfield on a single square grid (not polar or radial, and no separate snow lobe meshes). Multiply z by smoothstep(1500, 1200, r) so every vertex with r>=1500 m has z=0 exactly; also clip the grid to that square so nothing sits below or outside it.
2. Kill the spikes and radial spokes. Use a regular 512x512 grid (about 5.9 m spacing) instead of radial or polar topology. Remove all noise octaves with wavelength below 30 m from the geometry, and put fine detail into vertex colour only. Clamp any vertex that rises more than 15 m above the mean of its 8 neighbours, then run 2 passes of Laplacian smoothing (factor 0.3) on the crest zone above 750 m.
3. Variant A silhouette: compute h = max(base, ridge_i). Base is a concave profile 900*(1-d/1500)^1.6, centred 150 m off-centre at (150, 0). Each ridge_i (at 0/120/240°) is 900*(1-d/1500)^1.3 * exp(-(perp_dist/120)^2), which keeps the crest about 80 m proud. Dig each face 80 m down as a hollow between the ridges. Add 2-3 teeth of +40-80 m (Gaussians of 60 m radius) on each ridge at 300, 550 and 850 m from the summit. The front-facing face (0-120°) must reach 50° and be at least 60% rock.
4. Bands: there must be only 6-10 visible bands, each 25-40 m tall and placed only where the slope exceeds 30°. Apply them as h' = h - smooth-floor offset so that each riser is at least 6 m tall at 70° or more, painted rock #6e6862/#4a4642 with ±8% jitter, and each ledge is 8-20 m deep at 8-15°, painted snow. Mask the bands with 1D noise along the contour so they break into 100-400 m segments; no continuous stripes and no washboard. Then cut 4-6 V-couloirs per face, 30 m wide and 25 m deep, running straight downhill from 80 m below the crest to the 250 m level, with snow floors and rock walls. Target 20-25% rock from the front and shade away-facing snow to #b8c2d6.
5. Variant B is still a row of rounded cones. Build it as a ridged crest line: z = crest(x) * profile(y), where crest(x) is 600 m in the saddles plus towers at 720/850/760/800/735/780 m, 80-250 m wide, at irregular X positions, each tower sharp (ridged exponent 2). The north flank (y>0) drops at 60° to 300 m and the south flank at 33° with 3-4 30 m cliff bands. Apply the Y falloff to 0 at |y|=750 m and the X falloff over the last 300 m, so there is no flat front wall. Also render Variant C (750 m plateau at 10°, 150 m vertical cliffs on 3 sides, ramp on the 4th) on the sheet next round.