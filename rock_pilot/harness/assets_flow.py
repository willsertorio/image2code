#!/usr/bin/env python3
"""Assets-first run, steps 1-5: the director (Claude Opus via OpenRouter) plans and reviews,
the image model draws references and textures, Neon writes one Blender script per asset.
Harness plumbing: it only moves files between the models and Blender and records time and cost.

  python3 harness/assets_flow.py scenes/forest_assets [--max-rounds 5] [--only name]
"""
import argparse, json, pathlib, re, subprocess, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import llm

ROOT = pathlib.Path(__file__).resolve().parent.parent
BL = "/tmp/claude-0/s/987796648373/scratchpad/bl/bin/python"
P = ROOT / "assets_flow" / "prompts"
NEON = "google/gemini-4-neon"


def jblock(reply):
    m = re.search(r"```(?:json)?\s*\n(.*?)\n```", reply, re.S)
    if m:
        return json.loads(m.group(1))
    i = reply.index("{")
    return json.JSONDecoder().raw_decode(reply[i:])[0]


class Run:
    def __init__(self, scene):
        self.scene = scene; self.logp = scene / "assets_log.json"
        self.rows = json.loads(self.logp.read_text()) if self.logp.exists() else []
    def add(self, step, who, sec, cost, turn=None, note=""):
        self.rows.append({"step": step, "who": who, "seconds": round(sec, 1), "cost": round(cost or 0, 4), "turn": turn, "note": note})
        self.logp.write_text(json.dumps(self.rows, indent=1))
        print(f"[{step}] {who} {sec:.0f}s ${cost or 0:.3f} {note}", flush=True)


def neon(run, step, target, instruction_text, images, labels, reasoning="low", system="neon_system.md"):
    ins = run.scene / "turns" / f"{step}.md"; ins.parent.mkdir(exist_ok=True); ins.write_text(instruction_text)
    n = llm.next_turn(); t0 = time.time()
    cmd = ["python3", "harness/neon.py", "--turn", str(n), "--model", NEON, "--file", str(target.relative_to(ROOT)), "--instruction", str(ins),
           "--system", str(P / system), "--stage", "assets_flow", "--piece", step, "--reasoning", reasoning, "--max-tokens", "40000"]
    if images: cmd += ["--images", *map(str, images), "--image-labels", *labels]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    cost = 0
    try: cost = json.loads((ROOT / "trajectory" / f"turn_{n:03d}.json").read_text())["usage"]["cost"]
    except Exception: pass
    run.add(step, "neon", time.time() - t0, cost, n, "" if r.returncode == 0 else "NOT WRITTEN " + r.stdout[-200:])
    return r.returncode == 0


def blender(run, step, args, timeout=1500):
    t0 = time.time()
    try:
        r = subprocess.run([BL, *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        ok, out = r.returncode == 0, (r.stdout[-1500:] + "\n" + r.stderr[-2500:])
    except subprocess.TimeoutExpired:
        ok, out = False, f"timed out after {timeout} s: the script is too slow, simplify it"
    run.add(step, "blender", time.time() - t0, 0, note="" if ok else "FAILED")
    return ok, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--max-rounds", type=int, default=5); ap.add_argument("--only", default=""); ap.add_argument("--flavour", default="forest")
    a = ap.parse_args()
    scene = (ROOT / a.scene).resolve(); run = Run(scene); photo = scene / "photo.png"
    for d in ("ref", "tex", "assets", "review", "glb"): (scene / d).mkdir(exist_ok=True)

    # 1. asset list and briefs (director)
    planp = scene / "asset_plan.json"
    if not planp.exists():
        t0 = time.time()
        reply, _, cost, n = llm.call(llm.DIRECTOR, (P / ("director_plan.md" if a.flavour == "forest" else "director_plan_landscape.md")).read_text(), [("the scene photograph", photo)], stage="assets_flow", piece="plan")
        planp.write_text(json.dumps(jblock(reply), indent=1)); run.add("plan", "director", time.time() - t0, cost, n)
    plan = json.loads(planp.read_text())

    for asset in plan["assets"]:
        name = asset["name"]
        if a.only and a.only != name: continue
        # 4. reference sheet and textures (image model)
        solid = asset.get("kind", "plant") in ("rock", "building")
        for kind, key, with_photo in ((("ref", "reference_prompt", True),) if solid else (("ref", "reference_prompt", True), ("foliage", "foliage_prompt", True), ("bark", "bark_prompt", False))):
            out = scene / ("ref" if kind == "ref" else "tex") / f"{name}_{kind}.png"
            if out.exists(): continue
            t0 = time.time()
            _, img, cost, n = llm.call(llm.IMAGE, asset[key], [("the scene photograph", photo)] if with_photo else [], stage="assets_flow", piece=f"{name}_{kind}", role="image", want_image=True)
            out.write_bytes(img); run.add(f"{name}_{kind}", "image", time.time() - t0, cost, n)
        ref, fol, bark = scene / "ref" / f"{name}_ref.png", scene / "tex" / f"{name}_foliage.png", scene / "tex" / f"{name}_bark.png"
        script, glb = scene / "assets" / f"{name}.py", scene / "glb" / f"{name}.glb"
        statep = scene / "review" / f"{name}_state.json"
        state = json.loads(statep.read_text()) if statep.exists() else {"round": 0, "history": [], "passed": False, "best": None}
        sysfile = "neon_system_solid.md" if solid else "neon_system.md"
        base_solid = f"Asset `{name}`, kind \"{asset.get('kind')}\", variants: {asset.get('variants', 1)} (object names `{name}_0`...). {'It is one of the landforms in the photograph.' if asset.get('from_photo') else 'It is an invented asset for the surroundings; match the style of the photograph.'}\n\nBRIEF from the director:\n{asset['brief']}\n"
        base = (f"Asset `{name}` (object names `{name}_0`, `{name}_1`, `{name}_2`). Texture files in the --tex folder: foliage picture `{name}_foliage.png` (white background, attached), bark `{name}_bark.png`.\n\nBRIEF from the director:\n{asset['brief']}\n")
        if solid: base = base_solid
        feedback = ""; sheet = None
        # 5. build and review loop
        while not state["passed"] and state["round"] < a.max_rounds:
            state["round"] += 1; r = state["round"]
            done = scene / "review" / f"{name}_r{r}.jpg"
            if done.exists() and glb.exists(): sheet = done   # resume: this round was already built and rendered
            for attempt in range(0 if sheet == done else 3):
                text = base + ("\nWrite the script for this asset." if not script.exists() else "\nRewrite your script (attached as current content).") + feedback
                imgs, labels = ([ref], ["reference drawing of the asset (front view)"]) if solid else ([ref, fol], ["reference drawing of the asset", "foliage picture for the cards"])
                if sheet: imgs.append(sheet); labels.append("turntable render of your current model")
                if not neon(run, f"{name}_r{r}" + (f"_fix{attempt}" if attempt else ""), script, text, imgs, labels, system=sysfile): continue
                ok, out = blender(run, f"{name}_r{r}_build", [script, "--tex", scene / "tex", "--out", glb])
                if not ok:
                    feedback = f"\n\nYour script FAILED when run. Fix it. Output:\n```\n{out}\n```"; continue
                sheet_new = scene / "review" / f"{name}_r{r}.jpg"
                ok, out = blender(run, f"{name}_r{r}_turntable", [ROOT / "assets_flow" / ("turntable_solid.py" if solid else "turntable.py"), glb, sheet_new], timeout=2400)
                if not ok:
                    feedback = f"\n\nThe review renderer could not render your GLB. Probably your export is wrong. Output:\n```\n{out}\n```"; continue
                sheet = sheet_new; break
            else:
                if sheet != done:
                    run.add(f"{name}_r{r}", "harness", 0, 0, note="gave up this round after 3 failed builds"); break
            hist = "\n".join(f"Round {h['round']} (score {h['score']}): " + " | ".join(h["corrections"]) for h in state["history"]) or "none yet"
            text = (P / ("director_review_solid.md" if solid else "director_review.md")).read_text()
            for k, val in (("name", name), ("round", r), ("max_rounds", a.max_rounds), ("brief", asset["brief"]), ("history", hist)): text = text.replace("{" + k + "}", str(val))
            t0 = time.time()
            reply, _, cost, n = llm.call(llm.DIRECTOR, text, [("the scene photograph", photo), ("reference drawing of the asset", ref)] + ([] if solid else [("foliage texture given to the coder", fol)]) + [("review render, round %d" % r, sheet)], stage="assets_flow", piece=f"{name}_review{r}")
            v = jblock(reply); v["round"] = r; state["history"].append(v); state["passed"] = bool(v.get("pass"))
            run.add(f"{name}_review{r}", "director", time.time() - t0, cost, n, f"score {v.get('score')} pass {v.get('pass')}")
            (scene / "glb" / f"{name}_r{r}.glb").write_bytes(glb.read_bytes()); (scene / "assets" / f"{name}_r{r}.py").write_text(script.read_text())
            if state["best"] is None or v.get("score", 0) >= state["best"]["score"]: state["best"] = {"round": r, "score": v.get("score", 0)}
            statep.write_text(json.dumps(state, indent=1))
            feedback = "\n\nThe director reviewed the turntable render (attached). What the director saw: " + v.get("seen", "") + "\nCORRECTIONS, most important first:\n" + "\n".join(f"{i+1}. {c}" for i, c in enumerate(v.get("corrections", [])))
        if state["best"]:
            b = state["best"]["round"]; (scene / "glb" / f"{name}.glb").write_bytes((scene / "glb" / f"{name}_r{b}.glb").read_bytes())
            print(f"== {name}: passed={state['passed']} best round {b} score {state['best']['score']}", flush=True)
    tot = sum(x["cost"] for x in run.rows); print(f"TOTAL so far ${tot:.2f}, {sum(x['seconds'] for x in run.rows)/60:.0f} min")


if __name__ == "__main__":
    main()
