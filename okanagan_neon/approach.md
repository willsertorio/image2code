# Where this run starts, and the approach
An earlier run already built this scene; its files are the starting state you see under FILES. Its camera path and layout pass the rubric's composition and viewpoint checks, so keep `camera.js`, the world layout and the positions of the landmarks (the ridge, the tall snag, the foreground stump, the lone pine, the bottom-left outcrop). But it reads as a game render next to the video: the bedrock is smooth grey extruded terraces, the conifers are stacked cones, the snags are plain cylinders, the sky is a flat blue with painted clouds, and the light is hard and uniform. Code-written shapes will not get there, so do not ask for more procedural rocks, trees or clouds.
This run reaches realism with real captured material, listed under Assets:
- Sky and light: the real sky image as the background and its HDR version as the environment light, plus one sun light with soft shadows; filmic tone mapping (ACES or AgX) with exposure tuned to the video; screen-space ambient occlusion if the frame rate allows.
- Bedrock and boulders: the scanned rock faces and boulder set, bedded into the existing terrain, which remains only as the base surface.
- Dead wood: the scanned trunk, stump, log and branches for snags, the foreground stump and the fallen wood.
- Living conifers: the tree cut-outs on crossed planes.
- Ground cover: the scanned grass tufts and shrubs, instanced.

Order for this run (it replaces the general order below): 1. sky, light and tone mapping; 2. bedrock on the ridge and the bottom-left outcrop; 3. the tall snag, the foreground stump and the other snags; 4. living conifers along the skyline, including the lone pine; 5. fallen logs and branches; 6. grass and brush; 7. haze, colour grade, then the final review. Replace one kind of object per turn, removing the old procedural version of it in the same turn, and watch the fps figure in every report.
The models and the sky are loaded over the network, so `build` functions must await them before `ready` is set.
