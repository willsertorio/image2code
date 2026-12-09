Step {step} of at most {max_steps}. Budget spent ${spent} of ${cap}.

You see the comparison area of the photograph, then the current scene: photo view, orbited half-way and fully left and right, and from higher up{extra_images}.

Current settings: {settings}
Tool output of the last build:
{tool_out}

Your journal so far (your earlier steps and what came of them):
{journal}

First judge the scene: photo view against the photograph (should be nearly identical). Then DEPTH: between the fully left and fully right views, do near things slide clearly more than far things, as the real distances listed below require, while the subject stays in place? Then solidity: holes, torn or rubber-sheet surfaces, cardboard edges, ghosts, empty frame edges, sky seams, and whether buildings stay straight and rigid.

Real geometry of this scene: {geometry}

Then choose ONE action:
- {"do": "settings", "settings": {...only the keys you change...}}: rebuild with new settings.
- {"do": "look", "crops": [{"view": "left", "box": [x0, y0, x1, y1]}]}: get up to 4 enlarged crops (fractions of the view) before deciding. Views: photo, halfleft, left, halfright, right, high. Costs one step.
- {"do": "read", "file": "relief.py" or "relief_viewer.py", "pattern": "regular expression"}: get the matching lines of the code with context (up to 150 lines), to write a precise brief. Costs one step.
- {"do": "experiment", "replace": [["exact text in the page's HTML/JS", "replacement"]], "view": "left"}: render one view of a temporary copy of the page with text replacements, to test a hypothesis about the page code. Costs one step.
- {"do": "code", "file": "relief.py" or "relief_viewer.py", "brief": "the complete brief for the coder"}: the coder rewrites that file, then the scene is rebuilt. If the new code crashes it is rolled back and you are told the error.
- {"do": "revert"}: undo the last code change (if the scene got worse), then rebuild.
- {"do": "accept"}: the scene is good enough to show (score 7 or more), or nothing affordable would improve it. The best-scoring build is kept.

```json
{"score": 0, "seen": "what you see, concretely, per view", "worst": "the single worst flaw", "why": "why this action", "action": {"do": "..."}}
```
score is 0 to 10 for how convincing the scene is as a real 3D place within its orbit (7 = showable; a flat scene cannot score above 3).
