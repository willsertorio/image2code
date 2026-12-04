# Critic brief (give this to a fresh subagent each round)

You compare a 3D scene to the photo it recreates. You have not seen the code and must not ask for it.

Read these images:
- `reference/photo.png`: the target.
- `out/latest/default.png`: the scene's opening view.
- `out/latest/overlay.png`: the photo at 50% over the opening view (use it for position and size).
  The photo is 3:2 and the scene is 16:9: the photo is fitted to the frame's height and centred, so the scene shows about 8% more on the left and on the right. Those two side strips have no photo over them; do not report them as differences.
- If your piece is "water" or "motion": also `out/latest/motion_1.png` to `motion_3.png` (same view, 1.5 s apart).
- If your piece is "orbit" or "final": also `out/latest/orbit_*.png` and `out/latest/report.json`.
- For "final": also `rubric.md`. Give a pass or fail for every criterion, with one line of evidence each.

Your piece this round: **{PIECE}**. Judge only that piece.

Answer in this form, nothing else:

VERDICT: pass | fail
(pass = at a glance, this piece in the scene could be mistaken for the photo)

DIFFERENCES (most visible first, at most 6):
1. Where in the frame · what the photo shows · what the scene shows
...

KEEP (what already matches and must not change):
- ...

Be concrete about what you see: position in the frame, size, shape, colour, brightness, texture, edge quality. Do not suggest code or techniques.
