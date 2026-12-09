Asset `mountain_hut`, kind "building", variants: 1 (object names `mountain_hut_0`...). It is one of the landforms in the photograph.

BRIEF from the director:
The small stone alpine refuge seen on the ridges.

Main body: a box 10 m long by 6 m wide by 4 m tall, grey stone, #8a8580.

Roof:
- A gable roof with a 30-degree pitch and 0.5 m overhang.
- Dark metal, #3e3f44, with a white snow layer 0.3 m thick on top, #f3f5f9.

Details:
- 4 small windows, 0.8 m by 0.8 m, dark, #2a2a2e, set into the long front wall.
- 1 wooden door, 1 m by 2 m, #5a3d28.
- A short chimney, 0.6 m by 0.6 m by 1.2 m tall, grey stone.
- A small antenna mast, 0.1 m thick and 5 m tall, #707070, beside the hut.
- A snow drift, 1 m tall, against one end wall.

Rewrite your script (attached as current content).

The director reviewed the turntable render (attached). What the director saw: The render shows a compact stone hut with a snow-laden gable roof, board-clad brown gables, four front windows, two back windows, a door, a chimney and a tall mast with a crossbar, which matches the reference drawing's layout well. The snow at the base still reads as hard-edged slabs: in the right view the end drift is a block with a vertical outer face. The roof snow is one uniform extruded slab, and the masonry reads as a regular tiled grid with patchy blue-grey checkerboard blocks.
CORRECTIONS, most important first:
1. Rebuild the right end-wall drift and the perimeter snow banks so no face is steeper than 35 degrees. Model the drift as a sloped heightfield-style wedge: 1.0 m at the wall, falling linearly to 0 m at 2.5 m out. Taper both side ends to 0 m over 1 m, round the crest with a 0.3 m bevel, and sink the outer edge 0.05 m below the ground plane so it blends. Make the front, back and left banks 0.25 m at the wall, falling to 0 m over 0.6 m, also sunk 0.05 m at the foot. From the right and front views there must be no vertical white edge or visible step anywhere at the base.
2. Make the roof snow read as soft accumulated snow, not a flat slab. Split each slope into 5 strips with thickness randomly 0.2-0.35 m, and offset each strip's surface by 0-0.05 m. Add a rounded eave lip along both eaves, 0.25 m in diameter, drooping 0.12 m below and 0.1 m beyond the dark metal edge. Round the gable-end snow profile with a 0.15 m bevel, set back 0.08 m from the verge so the #3e3f44 metal edge shows. Add a 0.3 m mound with sloping sides around the chimney base on the uphill side.
3. Break the masonry grid. Make course heights vary 0.22-0.38 m per course, and use block lengths 0.3-1.0 m with no vertical joint aligned with the joint directly below it. Push each block outward by a random 0-0.04 m and bevel its edges 0.02 m. Narrow the colour range to #76716b-#9c978f, with at most 10% cool #7d8085 blocks, scattered singly rather than in clusters, so the walls stop looking like a blue/grey checkerboard. Use alternating quoins at all 4 corners, 0.6 x 0.35 m, protruding 0.03 m, in #9a948d.
4. Strengthen the window and door framing. Give each window and the door a #a39d96 lintel, 0.18 m tall and 0.2 m wider than the opening on each side, protruding 0.05 m, plus a matching sill. Recess the #2a2a2e glass 0.12 m, and add a 0.05 m dark wooden frame (#3e3128) around each pane. Add a 0.1 m threshold step in #a39d96 in front of the door, with the snow bank cleared 1.2 m wide there.
5. Ground the mast as an attached detail. Fix it to the left gable end, 0.4 m outside the chimney, with two #707070 brackets (0.05 m bars) at the roof ridge and at the gable tie beam. Keep the total height at 5 m above the wall top, with the crossbar 0.6 m long, 1 m below the top.