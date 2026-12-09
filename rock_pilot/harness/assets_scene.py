#!/usr/bin/env python3
"""Assets-first run, scene step: the director writes the layout brief, Neon writes one Blender scene script,
Blender renders the photo view and the orbit views, the director reviews. Harness plumbing only.

  python3 harness/assets_scene.py scenes/forest_assets [--max-rounds 3]
"""
import argparse, json, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import llm
from assets_flow import Run, neon, blender, jblock, ROOT, P
from PIL import Image

VIEWS = ["photo", "orbit0", "orbit1", "orbit2", "orbit3", "drone"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--max-rounds", type=int, default=3); ap.add_argument("--flavour", default="forest")
    a = ap.parse_args()
    L = "" if a.flavour == "forest" else "_landscape"; sysfile = "neon_system.md" if a.flavour == "forest" else "neon_system_solid.md"
    scene = (ROOT / a.scene).resolve(); run = Run(scene); photo = scene / "photo.png"
    plan = json.loads((scene / "asset_plan.json").read_text())
    (scene / "blender").mkdir(exist_ok=True)
    sheets = []
    for asset in plan["assets"]:
        st = json.loads((scene / "review" / f"{asset['name']}_state.json").read_text())
        sheets.append((f"review render of asset {asset['name']}", scene / "review" / f"{asset['name']}_r{st['best']['round']}.jpg"))
    briefp = scene / "layout_brief.md"
    if not briefp.exists():
        t0 = time.time()
        reply, _, cost, n = llm.call(llm.DIRECTOR, (P / f"director_map{L}.md").read_text() + "\n\nAsset names: " + ", ".join(x["name"] for x in plan["assets"]) + "\nScene notes from your first look: " + plan["scene_notes"],
                                     [("the scene photograph", photo)] + sheets, stage="assets_flow", piece="map", max_tokens=4000)
        briefp.write_text(reply); run.add("map", "director", time.time() - t0, cost, n)
    brief = briefp.read_text()
    statep = scene / "blender" / "state.json"
    state = json.loads(statep.read_text()) if statep.exists() else {"round": 0, "history": [], "passed": False, "best": None}
    script = scene / "assets" / "scene.py"
    contract = (P / f"neon_scene{L}.md").read_text().replace("{asset_lines}", "; ".join(f"`{x['name']}.glb`" for x in plan["assets"]))
    base = contract + "\n\nLAYOUT BRIEF from the director:\n" + brief + "\n"
    feedback = ""; shots = []
    if state["history"]:   # resume: carry the last review forward
        v = state["history"][-1]; out = scene / "blender" / f"r{state['round']}"; shots = [out / f"{x}.jpg" for x in VIEWS]
        feedback = "\n\nThe director reviewed your renders. What the director saw: " + v.get("seen", "") + "\nCORRECTIONS, most important first:\n" + "\n".join(f"{i+1}. {c}" for i, c in enumerate(v.get("corrections", [])))
    while not state["passed"] and state["round"] < a.max_rounds:
        state["round"] += 1; r = state["round"]; out = scene / "blender" / f"r{r}"
        for attempt in range(3):
            text = base + ("\nWrite the scene script." if not script.exists() else "\nRewrite your scene script (attached as current content).") + feedback
            imgs = [photo] + [s for s in shots[:2]]; labels = ["the scene photograph"] + ["your render: photo view", "your render: orbit0"][:len(imgs) - 1]
            if not neon(run, f"scene_r{r}" + (f"_fix{attempt}" if attempt else ""), script, text, imgs, labels, reasoning="medium", system=sysfile): continue
            ok, o = blender(run, f"scene_r{r}_render", [script, "--assets", scene / "glb", "--out", out], timeout=5400)
            if ok and all((out / f"{v}.jpg").exists() for v in VIEWS): break
            feedback = f"\n\nYour script FAILED or did not write every view. Fix it. Output:\n```\n{o}\n```"
        else:
            run.add(f"scene_r{r}", "harness", 0, 0, note="gave up after 3 failed builds"); break
        shots = [out / f"{v}.jpg" for v in VIEWS]
        hist = "\n".join(f"Round {h['round']} (score {h['score']}): " + " | ".join(h["corrections"]) for h in state["history"]) or "none yet"
        text = (P / f"director_scene_review{L}.md").read_text()
        for k, val in (("round", r), ("max_rounds", a.max_rounds), ("brief", brief), ("history", hist)): text = text.replace("{" + k + "}", str(val))
        t0 = time.time()
        reply, _, cost, n = llm.call(llm.DIRECTOR, text, [("the scene photograph", photo)] + [(f"Blender render: {v}", s) for v, s in zip(VIEWS, shots)], stage="assets_flow", piece=f"scene_review{r}")
        v = jblock(reply); v["round"] = r; state["history"].append(v); state["passed"] = bool(v.get("pass"))
        run.add(f"scene_review{r}", "director", time.time() - t0, cost, n, f"score {v.get('score')} pass {v.get('pass')}")
        (scene / "assets" / f"scene_r{r}.py").write_text(script.read_text())
        if state["best"] is None or v.get("score", 0) >= state["best"]["score"]: state["best"] = {"round": r, "score": v.get("score", 0)}
        statep.write_text(json.dumps(state, indent=1))
        feedback = "\n\nThe director reviewed your renders. What the director saw: " + v.get("seen", "") + "\nCORRECTIONS, most important first:\n" + "\n".join(f"{i+1}. {c}" for i, c in enumerate(v.get("corrections", [])))
    print("best", state["best"], "passed", state["passed"])
    tot = sum(x["cost"] for x in run.rows); print(f"TOTAL so far ${tot:.2f}, {sum(x['seconds'] for x in run.rows)/60:.0f} min")


if __name__ == "__main__":
    main()
