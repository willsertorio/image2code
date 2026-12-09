#!/usr/bin/env python3
"""One extra scene round limited to composition: the director reviews the best round's renders for layout only
(fog, sky and colour are matched later in three.js), Neon rewrites the scene script once, Blender renders,
the director scores the result. Harness plumbing only.

  python3 harness/assets_scene_focus.py scenes/forest_assets
"""
import json, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import llm
from assets_flow import Run, neon, blender, jblock, ROOT, P
from assets_scene import VIEWS

FOCUS = """You are the art director of an "assets first" 3D pipeline. The scene was laid out in Blender from your layout brief; attached are the photograph and the current Blender renders (photo view, four orbit views, drone).

Decision taken: fog, sky colour, colour grade and render sparkles will NOT be fixed in Blender. They are matched to the photograph later in the three.js viewer. Ignore them completely.

{task}

Your layout brief was:
{brief}

Reply with ONE JSON object in a fenced code block, nothing else:
{"score": 1-10 for composition only, "seen": "two sentences", "corrections": ["at most 6 concrete layout instructions for the coder, most important first, with numbers: which asset and variant, how many, where (x, y in metres; the photo camera is at the origin looking along +Y), heights and scales"]}"""
TASK1 = "Review COMPOSITION ONLY: compare the photo view with the photograph for what stands where: which kind of tree dominates the foreground and how large it appears in frame, crown density, the mix and variety of tree shapes and sizes in the near and middle distance (no rows of identical trees), the size and place of the yellow accent tree, the canopy line. Also check the orbit views for layout problems (repetition, bare areas, trees on the camera)."
TASK2 = "This is the result after your composition corrections (listed below). Score the composition only and list what still differs.\nYour corrections were:\n{prev}"


def review(run, scene, shots, task, brief, piece):
    text = FOCUS.replace("{task}", task).replace("{brief}", brief)
    t0 = time.time()
    reply, _, cost, n = llm.call(llm.DIRECTOR, text, [("the scene photograph", scene / "photo.png")] + [(f"Blender render: {v}", s) for v, s in zip(VIEWS, shots)], stage="assets_flow", piece=piece)
    v = jblock(reply); run.add(piece, "director", time.time() - t0, cost, n, f"composition score {v.get('score')}")
    return v


def main():
    scene = (ROOT / sys.argv[1]).resolve(); run = Run(scene)
    state = json.loads((scene / "blender" / "state.json").read_text()); b = state["best"]["round"]
    brief = (scene / "layout_brief.md").read_text(); script = scene / "assets" / "scene.py"
    script.write_text((scene / "assets" / f"scene_r{b}.py").read_text())
    shots = [scene / "blender" / f"r{b}" / f"{v}.jpg" for v in VIEWS]
    v1 = review(run, scene, shots, TASK1, brief, "scene_composition_review")
    plan = json.loads((scene / "asset_plan.json").read_text())
    contract = (P / "neon_scene.md").read_text().replace("{asset_lines}", "; ".join(f"`{x['name']}.glb`" for x in plan["assets"]))
    text = (contract + "\n\nLAYOUT BRIEF from the director:\n" + brief + "\n\nRewrite your scene script (attached as current content). Change ONLY the layout as the director asks below. Do not touch fog, sky, colour grading, materials or render settings: those are final as they are.\n"
            "What the director saw: " + v1.get("seen", "") + "\nCOMPOSITION CORRECTIONS, most important first:\n" + "\n".join(f"{i+1}. {c}" for i, c in enumerate(v1.get("corrections", []))))
    out = scene / "blender" / "comp"; feedback = ""
    for attempt in range(3):
        if not neon(run, "scene_comp" + (f"_fix{attempt}" if attempt else ""), script, text + feedback, [scene / "photo.png", shots[0]], ["the scene photograph", "your render: photo view"], reasoning="medium"): continue
        ok, o = blender(run, "scene_comp_render", [script, "--assets", scene / "glb", "--out", out], timeout=5400)
        if ok and all((out / f"{x}.jpg").exists() for x in VIEWS): break
        feedback = f"\n\nYour script FAILED or did not write every view. Fix it. Output:\n```\n{o}\n```"
    else:
        sys.exit("composition round failed")
    (scene / "assets" / "scene_comp.py").write_text(script.read_text())
    v2 = review(run, scene, [out / f"{x}.jpg" for x in VIEWS], TASK2.replace("{prev}", "\n".join(v1.get("corrections", []))), brief, "scene_composition_check")
    (scene / "blender" / "composition.json").write_text(json.dumps({"before": v1, "after": v2}, indent=1))
    print("composition", v1.get("score"), "->", v2.get("score"))


if __name__ == "__main__":
    main()
