#!/usr/bin/env python3
"""Photo-first "relief layers" run. Harness plumbing only: it moves files between Neon's scripts
(photo_first/relief.py, photo_first/relief_viewer.py), the image model, the depth model and the
director (Claude Opus via OpenRouter), and records time and cost per step.

  python3 harness/photo_flow.py scenes/<scene> [--max-rounds 2] [--depth-model path.onnx]
"""
import argparse, concurrent.futures as cf, json, math, pathlib, subprocess, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import llm
from assets_flow import jblock

ROOT = pathlib.Path(__file__).resolve().parent.parent
PF = ROOT / "photo_first"; P = PF / "prompts"


class Run:
    def __init__(self, scene):
        self.logp = scene / "photo_log.json"; self.rows = json.loads(self.logp.read_text()) if self.logp.exists() else []
    def add(self, step, who, sec, cost=0, turn=None, note=""):
        self.rows.append({"step": step, "who": who, "seconds": round(sec, 1), "cost": round(cost or 0, 4), "turn": turn, "note": note})
        self.logp.write_text(json.dumps(self.rows, indent=1)); print(f"[{step}] {who} {sec:.0f}s ${cost or 0:.3f} {note}", flush=True)


def tool(run, step, *args):
    t0 = time.time(); r = subprocess.run(["python3", str(PF / "relief.py"), *map(str, args)], capture_output=True, text=True)
    run.add(step, "tool", time.time() - t0, note="" if r.returncode == 0 else "FAILED")
    if r.returncode: sys.exit(f"{step} failed:\n{r.stdout[-1500:]}\n{r.stderr[-3000:]}")
    return r.stdout


def paint(run, step, prompt, src, mask, out, w):
    """Image model fills the magenta area of src; Neon's merge keeps the untouched pixels."""
    t0 = time.time(); gen = out.with_name(out.stem + "_gen.png")
    _, img, cost, n = llm.call(llm.IMAGE, prompt, [("picture to complete", src)], stage="photo_first", piece=step, role="image", want_image=True,
                               extra={"image_config": {"aspect_ratio": "16:9", "image_size": "2K"}})
    gen.write_bytes(img); run.add(step, "image", time.time() - t0, cost, n)
    return tool(run, step + "_merge", "merge", gen, src, mask, out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--max-rounds", type=int, default=2)
    ap.add_argument("--depth-model", default="/home/user/depth_models/dav2_large.onnx"); a = ap.parse_args()
    scene = (ROOT / a.scene).resolve(); W = scene / "relief"; run = Run(scene); photo = scene / "photo.png"
    for d in ("", "plates", "inpaint", "masks", "pack", "shots"): (W / d).mkdir(parents=True, exist_ok=True)
    depth = lambda step, src, dst: tool(run, step, "depth", src, dst, "--model", a.depth_model)

    if not (W / "wide.png").exists():
        tool(run, "canvas", "canvas", photo, W)
        print(paint(run, "outpaint", (P / "image_outpaint.md").read_text(), W / "canvas_in.png", W / "canvas_mask.png", W / "wide.png", W))
    if not (W / "disp_wide.npy").exists(): depth("depth_wide", W / "wide.png", W / "disp_wide.npy")

    planp = W / "plan.json"
    if not planp.exists():
        t0 = time.time()
        reply, _, cost, n = llm.call(llm.DIRECTOR, (P / "director_plan.md").read_text(), [("the photograph", photo), ("the wider canvas", W / "wide.png"), ("depth map of the canvas, white = near", W / "disp_wide.png")], stage="photo_first", piece="plan")
        planp.write_text(json.dumps(jblock(reply), indent=1)); run.add("plan", "director", time.time() - t0, cost, n)
    plan = json.loads(planp.read_text()); st = {k: plan[k] for k in ("fov_deg", "relief", "bands", "orbit_deg")}; st["style"] = plan.get("style", "solid"); st["up_deg"] = plan.get("up_deg", 8)
    statep = W / "state.json"; state = json.loads(statep.read_text()) if statep.exists() else {"history": [], "best": None}
    if state["best"]: st.update(state["best"]["settings"])
    built_bands = None

    for r in range(len(state["history"]) + 1, a.max_rounds + 1):
        if st.get("style") == "cutouts": st["bands"] = max(2, st["bands"])  # something must lie behind the cut-out objects
        if built_bands != (st["bands"], st.get("style")):
            print(tool(run, f"split_r{r}", "split", W, "--bands", st["bands"], "--sky", "auto" if plan.get("sky", True) else "none"))
            sp = json.loads((W / "split.json").read_text()); nb = sp["bands"]; notes = plan.get("note", [])
            jobs = [(f"behind_band{k}_r{r}", (P / "image_behind.md").read_text().replace("{note}", " ".join(notes[:k + 1])), W / "inpaint" / f"band_{k}_in.png", W / "inpaint" / f"band_{k}_mask.png", W / "plates" / f"band_{k}.png") for k in range(1, nb)]
            # the sky needs no painting: pack builds it from the real sky pixels
            with cf.ThreadPoolExecutor(6) as ex:
                for o in ex.map(lambda j: paint(run, j[0], j[1], j[2], j[3], j[4], W), jobs): print(o.strip()[-300:])
            for k in range(1, nb): depth(f"depth_band{k}_r{r}", W / "plates" / f"band_{k}.png", W / f"disp_band_{k}.npy")
            built_bands = (st["bands"], st.get("style"))
        # the scene has no absolute scale: only the field of view and the depth range relative to the photo's width matter
        D = 1000.0; wp = 2 * D * math.tan(math.radians(st["fov_deg"]) / 2); near = max(0.3 * D, D - 0.4 * st["relief"] * wp); far = D + 0.6 * st["relief"] * wp
        print(tool(run, f"pack_r{r}", "pack", W, "--fov", st["fov_deg"], "--near", round(near, 1), "--far", round(far, 1), *(["--far-solid", "--flatten", 24, "--tear", 0.25] if st.get("style") == "cutouts" else [])))
        t0 = time.time(); html = scene / "out" / f"viewer_r{r}.html"; html.parent.mkdir(exist_ok=True); sh = W / "shots" / f"r{r}"; sh.mkdir(exist_ok=True)
        x = subprocess.run(["python3", str(PF / "relief_viewer.py"), W / "pack", html, "--orbit-deg", str(st["orbit_deg"]), "--up-deg", str(st["up_deg"])], capture_output=True, text=True)
        if x.returncode: sys.exit("viewer failed:\n" + x.stderr[-3000:])
        y = subprocess.run(["node", str(ROOT / "harness" / "pf_shots.js"), html, sh], capture_output=True, text=True)
        run.add(f"viewer_shots_r{r}", "tool", time.time() - t0, note=(y.stdout[-300:] if y.returncode or "ERROR" in y.stdout else ""))
        if y.returncode: sys.exit("shots failed:\n" + y.stdout[-2000:] + y.stderr[-2000:])
        t0 = time.time()
        ims = [("the photograph", photo)] + [(lab, sh / f"{v}.jpg") for v, lab in (("photo", "scene, photo view"), ("halfleft", "scene, orbited half-way left"), ("left", "scene, orbited fully left"), ("halfright", "scene, orbited half-way right"), ("right", "scene, orbited fully right"), ("high", "scene, from higher up"))]
        reply, _, cost, n = llm.call(llm.DIRECTOR, (P / "director_review.md").read_text().replace("{settings}", json.dumps(st)), ims, stage="photo_first", piece=f"review{r}")
        v = jblock(reply); v["round"] = r; v["used"] = dict(st); state["history"].append(v)
        run.add(f"review{r}", "director", time.time() - t0, cost, n, f"score {v.get('score')} pass {v.get('pass')}")
        if not state["best"] or v.get("score", 0) >= state["best"]["score"]: state["best"] = {"round": r, "score": v.get("score", 0), "settings": dict(st)}
        statep.write_text(json.dumps(state, indent=1))
        if v.get("pass"): break
        for k, val in (v.get("settings") or {}).items():
            if k in st and val: st[k] = val
    print("best", state["best"])


if __name__ == "__main__":
    main()
