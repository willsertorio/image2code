PROBLEM: In cmd_pack the sky layer texture still contains land content behind the land silhouette. The pack log prints 'sky texture: painted_frac=0.0000', so the sky inpaint result is never used. The region of the sky texture hidden behind land shows a pale copy of the shape of tall land objects (a tower appears as a whitish tower-shaped blob in the sky) and of the horizon fringe. When the camera orbits, the land moves and this pale ghost stays visible beside it. The same halo is even visible in the photo view, through gaps along the land edge.

CHANGE (general, for every photograph):
1. Find out why painted_frac is 0. Check the path and filename cmd_pack uses for the painted sky result against what the pipeline writes after inpainting inpaint/sky_in.png with mask inpaint/sky_mask.png. Accept the result under any of the names the pipeline writes (for example sky_out.png, sky.png or sky_painted.png in work/inpaint, and resized if its size differs). Print the path actually used. If a painted result exists, use it inside the dilated land region exactly as specified in the previous change.
2. If no painted sky exists, the fallback must never be derived from land pixels or from nearest-pixel/distance-transform fills that copy land colors or shapes.
   - Define H = the land mask dilated by the 29 px ellipse plus 4 px.
   - Take known pixels K = the sky mask minus H.
   - For each row, fill the pixels of H by linear interpolation between the nearest K pixels to the left and right in that row.
   - Where a row has K on only one side, use that side's value.
   - Where a row has no K at all, use the value from the nearest row above that has K, or failing that the column-wise mean of K.
   - Then smooth only the filled region with a large Gaussian (sigma about 2% of the image width) and add back nothing from the wide image.
   - Blend with a 6-8 px feather lying outside H.
3. Log painted_frac and a new 'fallback_frac' (the fraction of the texture filled by step 2).

KEEP UNCHANGED: the rim-depth refill and triangle dropping for land bands, the disparity fits, the land layer textures, the band split, the mesh grid, and the viewer and output file formats.