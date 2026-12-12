# Auditorium rebuilt by neon from written briefs (run b)

The approved hand-built auditorium was rebuilt by neon, starting from neon's own last page builder (commit 473dad1, about 6360 lines), by following plain-word briefs, one section per tweak, through the project's tweak harness (`harness/tweak.py`). All final assets were handed over as plain file copies (chair, tablet, projector, door, lectern meshes, cutouts). No builder code was written, pasted or hand-edited for neon; `viewer.py` here is exactly what neon's edits produced (7962 lines). The work was done in a separate work copy; nothing in the approved scene was changed.

## Files

- `briefs/` – the eleven tweak texts, as sent.
- `viewer.py`, `scene.json` – neon's final builder and scene.
- `SPEC.md` – unchanged from neon's starting state: the harness only lets neon edit `viewer.py`, `scene.json` and `pieces.py`, so the contract of every new key lives in the briefs and in one-line comments neon put in `viewer.py`.
- `tweak_log.json` – the harness log. Entries 1–15 are from before this job; this job is entries 16–28. Page paths in this copy were rewritten to be relative to `rock_pilot/` (nothing else changed).
- `auditorium_neon_b1.html` – the final built page (tweak 28).
- `comparison_approved_vs_neon.jpg` – approved scene (left) against neon's result (right): photo view, seat/aisle close-up, main door, whole room, same cameras.

## Per section

Results are judged from screenshots that were looked at after each tweak (the harness's four views, plus same-camera shots of the approved page and neon's page).

| # | Section | Brief | Tweak(s) | Result | Why | Seconds | Cost $ |
|---|---|---|---|---|---|---|---|
| 1 | Room shell, lights, signs, camera position, projector | `01_room_shell.md` | 16 | PASS | Panelled curved wall, lit ceiling with downlight rings, wall wash, exit signs, projector on pole all match | 771 | 5.04 (0.84 neon + 4.20 mesh generator, see "What went wrong") |
| 2 | Seating layout | `02_seating_layout.md` | 17, 18 (failed), 19 | PASS | Warped rows, straight aisles, rows cut at the wall, even spacing match the approved layout. 17 and 18 died in the harness's routing step (neon's reply was not valid JSON because it quoted a key from the brief); the brief was reworded and 19 went through | 30 + 19 + 381 | 0.10 + 0.04 + 0.78 |
| 3 | Chair (mesh, shared side panels, shader cloth) | `03_chair.md` | 20 | PASS | One panel between neighbours, woven blue cloth, wooden backs; close-up matches | 369 | 0.85 |
| 4 | Tablets | `04_tablets.md` | 21 | PASS | Tablets hang on the aisle side of run-end seats, mirrored, none inside rows | 332 | 0.77 |
| 5 | Aisle stairs | `05_aisle_stairs.md` | 22, 28 | PASS | Two treads per tier, nosing on three edges, flush with warped tiers. Carpet first came out too light; corrected in 28 | 369 | 0.82 |
| 6 | Stage and AV stand | `06_stage.md` | 23, 28 | PASS | Round carpeted stage with metal rim and stand. Carpet first too light; corrected in 28 | 286 | 0.68 |
| 7 | Glazed entrances and lobby | `07_entrances_lobby.md` | 24, 28 | PASS, small differences | Banded door in wooden frame, glass bays, lobby with pier, counter and street. Lobby still differs slightly (see gaps) | 432 | 0.99 |
| 8 | Walkway rail and loose chairs | `08_walkway_rail_loose_chairs.md` | 25, 28 | PASS | Rail with posts and loose chairs behind it. A wrong platform under the loose chairs (caused by an imprecise sentence in brief 02) was removed in 28 | 394 | 0.90 |
| 9 | Camera, named views, camera kept out of seats | `09_camera_views.md` | 26 | PASS | Rolled photo view lines up; Walk, Orbit, Drone as approved; a camera placed inside a seat block is lifted exactly as in the approved page | 336 | 0.80 |
| 10 | Depth of field | `10_depth_of_field.md` | 27, 28 | PASS after correction | First result blurred the whole frame slightly; with focus distance 8 m (28) the photo view matches | 345 | 0.81 |
| – | Corrections for 5, 6, 7, 8, 10 in one tweak | `11_corrections.md` | 28 | – | see rows above | 276 | 0.72 |

Totals for this job (log entries 16–28): 13 harness runs, 4339 s of harness time (about 72 minutes), **$13.27** logged, of which $9.07 is neon and $4.20 is the mesh generator's list price. Budget limit was $35. Screenshots taken outside the harness for checking are not in these figures (no cost, roughly 35 minutes of rendering).

## What went wrong (read this)

- **Unintended mesh generation in tweak 16.** The job rule was that no new meshes or images are generated. The harness always runs `recipe/pieces.py` after the edits; that script regenerates a piece when its raw mesh under `scenes/auditorium/raw/` is missing. That folder is not tracked, so the fresh work copy did not have it, and during tweak 16 the script called the mesh generator three times (seat, projector, door; logged as $4.20 list price) and rebuilt the three `_far` files. This was not noticed before the run. Afterwards the generated raw and far files were replaced by copies of the approved scene's files, so the final page uses only approved assets, and every later run was started with a guard that blocks any generator or image request; the log shows zero pieces made in tweaks 19–28. The three generated meshes are not used anywhere.
- Two harness runs (17, 18) were lost to the routing reply problem described in row 2.

## Known gaps against the approved scene

- **Lobby**: neon's lobby shows its floor tiles more clearly, the brick pier is more saturated, the street beyond the far windows is fainter, and the door leaf shows a handle more visibly. `foyer_brightness` is 0.42 here (approved 0.48) to compensate for a brighter lobby.
- **Focus distance**: `light_tweaks.focus_distance_m` is 8 here, 13 in the approved scene.json. The approved builder never applies its focus setting (the line that should set it sits behind a comment), so the approved look is in fact its built-in 8 m; neon's builder does apply the value, so 8 is what reproduces the approved picture.
- **scene.json** otherwise equals the approved one except: `generate[0].desc` (left untouched on purpose), `foyer_image_brightness` kept though unused, and a few values written as 5.27 / 5.55 / 3.55 instead of the same numbers with floating-point tails.
- **Not rebuilt because the approved auditorium does not use them**: `inner_a0_deg`, `face_point`, `back_tier`, `foyer_image`, kick and push plates were described only as far as the briefs say; the fixed (non-loose) parametric seat with side standards was not asked for.
- **Loose chairs** are a simplified parametric chair described in words; they were only checked from across the hall and from the walkway, not in close-up.
- **SPEC.md** does not document the new keys (see Files).
- Only the auditorium was built and looked at; other scenes were not rebuilt with neon's new builder, so "other scenes unchanged" rests on the briefs' instruction, not on a check.
