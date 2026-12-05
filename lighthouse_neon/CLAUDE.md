# Lighthouse scene, built by Gemini 4 Neon and directed by Claude

Goal: recreate `reference/photo.png` as a photorealistic, orbitable three.js scene in `scene/`. It should pass every criterion in `rubric.md` and, at the default view, be mistakable for the photo.

## Roles (do not blur them)
- **Builder: Gemini 4 Neon**, through `harness/neon.py`. Neon writes EVERY file under `scene/src/`. Claude never writes or edits those files, not even a one-line fix. If something is wrong, write a better instruction.
- **Director: you (Claude).** You split the work into pieces, choose and download assets, write one instruction per turn, run the renderer, brief the critics, and decide what is accepted.
- **Critics: fresh subagents each round**, briefed with `harness/critic_prompt.md`. They see images only, never code or earlier rounds.
- Harness files (`harness/`, `scene/index.html`, `scene/vendor/`) are yours to fix if they break.

## Step zero
1. `OPENROUTER_API_KEY` must be set in the environment. Never print it, write it to a file or commit it.
2. `python3 -m venv .venv && . .venv/bin/activate && pip install playwright && playwright install chromium`
3. `git init` and commit the starting state.
4. Smoke test: ask Neon for a minimal `scene/src/main.js` (grey sky, one box, the `window.__scene` contract), with the photo attached, to confirm image input works and to see how long a reply it can return. If replies get cut off, make the files smaller.
5. Run `python3 harness/render.py --tag smoke`.

## The loop, for each piece
1. Write the instruction to `turns/NNN.md`: one piece, concrete differences to fix (from the critics), what to keep, and the asset paths allowed.
2. `python3 harness/neon.py --file scene/src/<piece>.js --instruction turns/NNN.md --images reference/photo.png out/latest/default.png --context scene/src/main.js --piece <piece>`
3. `python3 harness/render.py --tag <piece>_rN`. If there are console errors or the scene is not ready, send Neon the error text as the next instruction.
4. Spawn 2 critics for the piece. Add their notes, the screenshot path and `accepted` to that turn's `trajectory/turn_NNN.json`.
5. Accepted: `git commit`. Worse than before: `git checkout` the file and write a different instruction. Stop a piece after 6 rounds without progress and report it.

## Order of pieces
1. `main.js` + camera: match the photo's framing first, using `overlay.png`. Check C-02, C-03 and C-06 with grey blockout shapes before any detail. Everything later is judged from this view.
2. Sky and light (RF-04).
3. Rock blockout: the dome under the lighthouse, the mid slopes, the separate foreground boulders, the cove bottom right (SF-10, C-03, C-05, C-06).
4. Lighthouse and annex (RF-07, C-02), then the two people at its base (RF-08, SF-09, R-04).
5. Rock detail and colour zones: pale grey dome, tan-brown slopes, near-black wet shoreline (RF-05, R-01).
6. Water and shoreline wash (MO-01 to MO-04, R-01).
7. Grass and moss patches, haze, tone mapping, grain.
8. Orbit limits, then the final pass: every rubric criterion, all orbit views, fps, no UI.

## Assets
CC0 only (Poly Haven, ambientCG). Download to `scene/assets/`, keep files small (2K textures), and add a row per asset to `scene/assets/licenses.csv` (name, source URL, licence). Neon cannot browse: list the exact local paths in the instruction.

## Rules
- Viewport for all checks: 1280 x 720.
- The two people by the lighthouse stay in the scene.
- No UI, orbit only, no pan, 30 fps or more.
- Read the "How earlier attempts failed" section of `rubric.md` before writing instructions.

## Checkpoints: stop and show Will
1. After piece 1 and 3 (camera and blockout): `side_by_side.png`.
2. After piece 7: default view and orbit views.
3. Final: rubric table with pass or fail per criterion.
Also stop if OpenRouter reports the credits have run out.

## Running in Will's browser (when this container has no OpenRouter key)
`studio/lighthouse-studio.html` is one self-contained page that does steps 2 to 4 of the loop on Will's machine: he adds his key in Settings, it calls Neon, runs the scene, takes the same screenshots as `render.py`, and runs 2 critics (`anthropic/claude-fable-5.2`, images only, `critic_prompt.md`).
- The Director's part does not change: write `turns/NNN.md`, add a row to `studio/queue.json` (n, piece, file, context, critics), run `python3 studio/build.py`, and send Will the page.
- Will exports the run as a `.json`. Unpack it with `python3 harness/import_run.py <file>` (writes `scene/src/`, `turns/`, `trajectory/`, `out/`), look at the screenshots, then commit.
- The page loads three.js r170 from jsDelivr instead of `scene/vendor/`. Files in `scene/assets/` are embedded at build time.
- **Autopilot** (what Will asked for on 4 Dec): the page's Start autopilot button lets `anthropic/claude-fable-5.2` act as Director in the browser, briefed by `studio/director.md`. It writes each instruction, decides accept / reject / fix, and can ask for a critics-only review. Claude is then outside the loop until Will exports the run. `studio/assets.md` lists the textures the director may hand to Neon.
- Framing: the overlay fits the photo's full height and centres it (the scene shows about 8% more on each side). A strict 16:9 crop of the photo would cut off the water and the cool upper sky.
- Video samples (`../tapias_neon`, `../okanagan_neon`): `python3 studio/build.py ../tapias_neon` builds `<id>-studio.html` from that folder's `sample.json`, `rubric.md`, `assets.md` and `assets/`, with the video briefs in `studio/*_video.md`. The page loads the reference video in the browser (link or local file), keeps one frame per sample time, and renders the scene at the same times through `window.__scene.setTime(t)`.
- Second lighthouse run (4 Dec): the first autopilot run matched the framing but not the realism (procedural blob rocks, flat light). `scene/src/` now holds that run's accepted files, recovered from the exported scene page (its trajectory was not exported). `studio/lighthouse-studio-2.html` starts from them with a new brief: rocks from scanned Poly Haven models and light from a real sky HDRI, listed in `studio/assets.md`. Those large files are not in the repo: `studio/remote_assets.json` maps each `assets/...` path to its Poly Haven URL and the page loads them from there. Its turns are numbered from 101.
- Third lighthouse run (4 Dec): run 2 passed the rubric (39 turns, $69.41, imported into `scene/src/`, `turns/`, `trajectory/`) but its generic scanned rocks sit nowhere near the photo's rocks. Will ruled out using the photo as a texture. `scene/assets/terrain/photo_relief.glb` is the photo's rock surface as a mesh in scene coordinates, made from a depth estimate of the photo (`harness/relief_from_depth.py`, a record of the steps, not a polished tool). `studio/lighthouse-studio-3.html` starts from run 2 with a brief to make the relief the rock in the default view and texture it by zone. Its turns are numbered from 201.
- Second runs of the video samples (4 Dec): both first runs passed their rubrics (Okanagan 26 turns, $37.69; Tapias 37 turns, $74.24) but read as game renders. Each folder now holds its imported first run and an `approach.md`, a new `assets.md` and a `remote_assets.json`; `okanagan-v2-studio.html` and `tapias-v2-studio.html` start from the first run's scene at turn 101. Tapias rock models were simplified with gltf-transform (8k to 20k triangles) and are embedded; their textures load from Poly Haven.
- Video reliefs (4 Dec, third approach for the videos): scanned assets did not reach likeness either, so Will chose to use the video frames. He exports frames with `tools/frame-grabber.html`; `tools/relief/` then recovers the camera path (`sfm.py`, pycolmap), estimates depth per frame (`depthall.py`), scales it to the camera path (`align.py`), and writes one textured relief mesh per second of video plus `cameras.json` (`relief_kf.py`). `mk_sample.py` turns that into a sample folder (`../okanagan_relief`) whose brief has Neon write only the player; `mkpreview.py` builds a standalone preview written by Claude, not Neon. Scenes follow the video file from its first frame; rubric times are a guide to content only (the Tapias rubric is offset by about 9 s).
- Fourth lighthouse run, in Blender (4 Dec): Will lifted the rule against using the photo as a texture and asked for a Blender build with baked textures. `python3 studio/build.py --blender` writes `../lighthouse_blender/lighthouse-blender-studio.html` (briefs: `studio/neon_system_blender.md`, `studio/director_blender.md`). In this mode Neon also writes `blender/*.py`; the page sends them to `../lighthouse_blender/bridge.py`, which Will starts with Blender on his computer (`blender --background --python bridge.py`, address and token go into the page's Settings). The bridge runs `build.py`, renders `PhotoCam` and the orbit cameras, runs `export.py`, and returns renders and exported files; exports appear to the three.js scene as `assets/baked/...`. Inputs sent to Blender: the photo, `reference/expanded.jpg` (AI-widened, same viewpoint; projection formulas are in the director brief), `reference/wide.jpg` (mood only) and `photo_relief.glb`. Keys stay in the page: OpenRouter keys do not work outside it for Will. Turns are numbered from 301.

## What we learned: the pipeline to use next time (Will, 5 Dec)
After four lighthouse runs and three video approaches, this is the order that worked, and the one to start from for a new scene:
1. **Solid objects only, in Blender, one at a time.** Rock, ground, buildings, people: things with a fixed shape. Build and check each as its own asset (its own script, its own renders) before assembling. Texture them by projecting the reference picture, plus an AI-widened picture for what the reference does not show.
   **Two rounds, with Will's check between them (Will, 5 Dec, after run 5):** round 1 is shape only: every asset in plain grey clay, judged on silhouette, proportions and pose against its views, critics told to ignore colour. Will checks the grey set. Round 2 is colour and texture on the approved shapes, and geometry may not change in it. For rocks, the large forms and deep joints belong to round 1, the fine crack pattern to round 2. Reason: in run 5 the rock slab got a convincing texture on the wrong shape (upright instead of lying tilted); once textured, a render looks right and critics and director forgive the form, and any later shape change smears the projected texture. A "first turn: shape only" line inside each asset's turns was too weak; it must be a separate round.
2. **Assemble the scene in Blender** and judge it from the reference camera AND from the orbit cameras (left, right, high). The reference camera always looks right with projection; the orbit cameras show what is actually wrong.
3. **Will approves in Blender** (renders and `scene.blend`) before anything is baked.
4. **Bake and export** the solid parts as one GLB with unlit baked textures.
5. **three.js player**: load the GLB, camera, orbit limits.
6. **Everything that is not a solid object is built live in three.js**, with shaders, not pictures: sky, sea, haze, light glow, anything that moves. Projected onto geometry these become a painted wall that breaks from the high view.
Things to settle before step 1, because they cost us runs:
- Never project sky or water. Decide up front which elements are "solid" (Blender) and which are "live" (three.js).
- Check the horizon early. If the reference shows a sea horizon, find where it sits in the frame and derive the true up direction from it; the lighthouse camera fit was tilted 3.7 degrees and nobody noticed until the high view.
- Where the reference and the widened picture disagree, decide which one wins for each region before building; do not cross-fade across real content.
- Procedural or stock-scan geometry arranged by guesswork never reached likeness, whatever the rubric said. Passing the rubric is not the goal; a side-by-side that fools a person is.
- Fifth lighthouse run, assets first (5 Dec): Will's process from the section above, from scratch, while run 4 continues. `python3 studio/build.py --assets` writes `../lighthouse_assets/lighthouse-assets-studio.html` (briefs: `studio/neon_system_assets.md`, `studio/director_assets.md`, `studio/critic_prompt_asset.md`). Step 1 only: Neon builds six assets (handrail, lighthouse, people, boulders, rock_slab, rock_base), one module each (`blender/asset_<name>.py`), from Will's AI-drawn front/side/top sheets in `../lighthouse_assets/reference/sheets/`. The director names the asset in each turn's `ref`; the page shows Neon and the critics that sheet instead of the photo and passes `LH_REVIEW=<ref>` to the bridge, where the four camera names mean front, side, three-quarter and top. It uses its own bridge on port 8766 (`DATA.bridgeDefault`; address and token are stored per page). Steps 2 and 3 (assembly against the photo, then three.js) need a new brief after Will approves the assets. Turns are numbered from 401.
- Finishing run 4 (5 Dec): the last faults were found by Claude rendering Will's exported scene page here with Playwright and changing one thing at a time, not by more director turns. Lessons: never hide bad faces with `discard` unless something correct is already behind them (it opened holes); a filler surface behind the rock must carry rock texture, not procedural noise; when a line or step shows on a silhouette, hide the meshes one at a time first (the white ridge lines were one stray mesh, `SkylineFill`, not a shader fault); narrowing the orbit is a legitimate fix for faults that only show at its edge. Will asked Claude to edit the scene file directly for this, an exception to the builder rule; the approved changes then went to Neon as an exact five-point brief. When a run stalls on a visual fault, ask Will for the exported scene page and diagnose it here before writing another brief.
- Run 5, round 2 (5 Dec): Will kept the lighthouse, people and handrail and rejected the three rock assets (generic lumps from sheets that disagree with the photo). `../lighthouse_assets/apply_round2.py <assets page> <blender page> <run-4 lighthouse.glb>` patches the built Studio 5 page in place (same id and build, so browser progress is kept): the rock is rebuilt in plain grey, shape only, as a closed island that fits the photo from PhotoCam and holds up through 360 degrees; the run-4 `Relief` mesh (`reference/run4_scene.glb`) is a guide to fit to, never part of the result; the four cameras now mean photo view, left side, behind and high. `build.py --assets` still builds round 1; run the script after it.
- Learning from videos (5 Dec): Claude cannot watch video, but a tutorial's captions can be fetched on Will's Mac (`youtube-transcript-api` in a venv under `Downloads/blender-studio/video/`; YouTube pages and transcript sites return nothing from the container). Turn the steps that are modifiers or node setups into a recipe in the builder's system prompt; hand-sculpting steps do not transfer to a scripted builder. First use: `../lighthouse_assets/apply_rock_recipe.py` (boxes in one mesh, subdivision, remesh, two displacements).
