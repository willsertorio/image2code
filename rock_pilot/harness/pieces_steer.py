#!/usr/bin/env python3
"""Generated-pieces scene corrected by the steering model (llm.STEER) through OpenRouter. Harness plumbing only.

  python3 harness/pieces_steer.py scenes/<scene> [--cap 8] [--max-steps 6]
The scene needs photo.png, scene.json and generated meshes (python3 recipe/auto.py ...). Optional feedback.md.
"""
import argparse, json, pathlib, shutil, subprocess, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import llm
from assets_flow import jblock
from photo_steer import Run, usage_of, ROOT

R = ROOT / "recipe"; NEON = "google/gemini-4-neon"
LABELS = {"v_Photo": "the page from the photo's viewpoint", "v_Orbit": "the page, Orbit view", "v_Drone": "the page, Drone view", "v_Walk": "the page, Walk view",
          "c_rotor_front": "close-up: nearest spinning part from the front", "c_rotor_side_a": "close-up: the same from the side, moment A", "c_rotor_side_b": "close-up: the same from the side, 0.7 s later",
          "c_hub_near_a": "close-up of the hub and housing, moment A", "c_hub_near_b": "close-up of the hub and housing, 0.7 s later", "c_ground_low": "low-angle view of the ground near the nearest object"}


def sh(run, step, cmd):
    t0 = time.time(); r = subprocess.run(list(map(str, cmd)), capture_output=True, text=True, cwd=ROOT)
    run.add(step, "tool", time.time() - t0, note="" if r.returncode == 0 else "FAILED")
    if r.returncode: raise RuntimeError(f"{step} failed:\n{r.stdout[-1500:]}\n{r.stderr[-2500:]}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--cap", type=float, default=8.0); ap.add_argument("--max-steps", type=int, default=6); a = ap.parse_args()
    scene = (ROOT / a.scene).resolve(); rel = scene.relative_to(ROOT); W = scene / "steer"; W.mkdir(exist_ok=True); run = Run(scene); s0 = run.spent(); sp = lambda: run.spent() - s0; out = scene / "out"; sj = scene / "scene.json"
    stat = {"text": ""}; fb = (scene / "feedback.md").read_text() if (scene / "feedback.md").exists() else ""; best = None; journal = []
    files = {"viewer.py": R / "viewer.py", "pieces.py": R / "pieces.py", "SPEC.md": R / "SPEC.md", "scene.json": sj}
    save = lambda tag: [shutil.copy(p, W / f"{n}.{tag}") for n, p in files.items()]
    load = lambda tag: [shutil.copy(W / f"{n}.{tag}", p) for n, p in files.items()]

    def neon(step, file, text, images=(), ctx=("recipe/SPEC.md",), tokens=60000, edits=False):
        tp = ROOT / "turns"; n = max(int(p.stem) for p in tp.glob("[0-9]*.md") if p.stem.isdigit()) + 1; (tp / f"{n}.md").write_text(text); t0 = time.time()
        cmd = ["python3", "harness/neon.py", "--turn", n, "--model", NEON, "--file", file, "--instruction", f"turns/{n}.md", "--context", *ctx, "--stage", "pieces_steer", "--piece", step, "--reasoning", "medium", "--max-tokens", tokens]
        if edits: cmd += ["--edits"]
        if images: cmd += ["--images", *[i for _, i in images], "--image-labels", *[l.replace(" ", "_") for l, _ in images]]
        r = subprocess.run(list(map(str, cmd)), capture_output=True, text=True, cwd=ROOT); u = usage_of(n); run.add(step, "neon", time.time() - t0, u.get("cost", 0), n, usage=u)
        if r.returncode: raise RuntimeError(f"coder call failed: {r.stdout[-800:]} {r.stderr[-800:]}")

    def build(step):
        o = sh(run, f"pieces_s{step}", ["python3", "recipe/pieces.py", rel])
        for line in o.splitlines():
            if line.startswith("List-price cost"): run.add(f"pieces_cost_s{step}", "generator", 0, float(line.rsplit("$", 1)[1]))
        sh(run, f"page_s{step}", ["python3", "recipe/viewer.py", rel, "--out", out / "viewer.html"]); d = W / f"s{step}"
        o = sh(run, f"shots_s{step}", ["node", "harness/pieces_shots.js", out / "viewer.html", sj, d]); print(o[-300:]); stat["text"] = "Page statistics (software renderer, fps not meaningful): " + o.strip().splitlines()[-1]
        return [("the photograph", scene / "photo.png")] + [(LABELS[f.stem], f) for k in LABELS for f in [d / f"{k}.jpg"] if f.exists()]

    def steer(step, extra):
        t0 = time.time(); text = f"Step {step} of {a.max_steps}. Spent ${sp():.2f} of ${a.cap:.2f}.\n{fb}\n{stat["text"]}\n{extra}\nJournal so far:\n" + "\n".join(journal[-8:])
        for attempt in (1, 2):
            reply, _, cost, n = llm.call(llm.STEER, text, ims, system=(R / "prompts" / "steer_system.md").read_text(), max_tokens=32000, stage="pieces_steer", piece=f"steer{step}", role="steer")
            run.add(f"steer{step}", "steer", time.time() - t0, cost, n, usage=usage_of(n))
            try: return jblock(reply)
            except Exception:
                if attempt == 2: raise
                text += "\nYour previous reply was not one complete JSON block. Reply again, valid JSON only."

    save("start"); ims = build(1); extra = "This is the current build."; pending = False
    for step in range(1, a.max_steps + 1):
        v = steer(step, extra); score = float(v.get("score", 0)); act = v.get("action") or {"do": "accept"}
        journal.append(f"step {step}: score {score}; worst: {v.get('worst')}; action: {json.dumps(act)[:900]}"); print(journal[-1], flush=True)
        if pending and best and score <= best["score"]:
            load("bak"); journal.append(f"the change did not raise the score ({score} vs {best['score']}): undone"); print(journal[-1], flush=True); ims = build(f"{step}r")
        pending = False
        if best is None or score > best["score"]:
            best = {"score": score, "step": step}; save("best"); shutil.copy(out / "viewer.html", W / "viewer.best.html")
        if act.get("do") == "accept" or step == a.max_steps or sp() >= a.cap: break
        save("bak")
        try:
            if act["do"] == "code":
                f = act["file"]; assert f in ("viewer.py", "pieces.py")
                if act.get("spec"): files["SPEC.md"].write_text(files["SPEC.md"].read_text().rstrip("\n") + "\n\n" + act["spec"].strip() + "\n")
                neon(f"code_s{step}", f"recipe/{f}", f"Change `rock_pilot/recipe/{f}` (SPEC.md is given as context; its last section is new and is what you implement). Everything else must stay as it is.\n\n" + act["brief"], edits=True)
                if act.get("scene_brief"): neon(f"scene_s{step}", f"{rel}/scene.json", "Update this scene.json (valid JSON, following SPEC.md; the last SPEC section is new). Keep everything not mentioned.\n\n" + act["scene_brief"], images=ims[:2], tokens=40000)
            else:
                neon(f"scene_s{step}", f"{rel}/scene.json", "Update this scene.json (valid JSON, following SPEC.md). Keep everything not mentioned.\n\n" + act["brief"], images=ims[:2], tokens=40000)
            json.loads(sj.read_text()); ims = build(step + 1); pending = True; extra = "Your last action was applied. Judge the new result; it is undone unless the score goes up."
        except Exception as e:
            load("bak"); journal.append(f"the action failed and was undone: {str(e)[-600:]}"); print(journal[-1], flush=True); ims = build(f"{step}f"); extra = "Your last action failed and was undone (see journal)."
    load("best"); final = out / f"{scene.name}_{time.strftime('%Y%m%d_%H%M', time.gmtime())}.html"; shutil.copy(W / "viewer.best.html", final)
    (W / "state.json").write_text(json.dumps({"best": best, "journal": journal, "spent": sp(), "page": str(final)}, indent=1)); print("page", final, "best", best, "spent", round(sp(), 2))


if __name__ == "__main__":
    main()
