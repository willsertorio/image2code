#!/usr/bin/env python3
"""Video-layers run steered through OpenRouter (llm.STEER). Harness plumbing only.

  python3 harness/video_steer.py scenes/<scene> [--cap 8] [--max-steps 5] [--times 1,5,9]
The scene needs video.mp4 and a finished work/pack (python3 video_layers/vlayers.py all ...).
"""
import argparse, json, pathlib, shutil, subprocess, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import llm
from assets_flow import jblock
from photo_steer import Run, usage_of, ROOT
from PIL import Image

VL = ROOT / "video_layers"; NEON = "google/gemini-4-neon"; MODEL = "/home/user/depth_models/moge2_vitl_normal.onnx"
VIEWS = ["clip", "left", "right", "high"]


def sh(run, step, cmd):
    t0 = time.time(); r = subprocess.run(list(map(str, cmd)), capture_output=True, text=True)
    run.add(step, "tool", time.time() - t0, note="" if r.returncode == 0 else "FAILED")
    if r.returncode: raise RuntimeError(f"{step} failed:\n{r.stdout[-1500:]}\n{r.stderr[-2500:]}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--cap", type=float, default=8.0); ap.add_argument("--max-steps", type=int, default=5); ap.add_argument("--times", default="1,5,9"); a = ap.parse_args()
    scene = (ROOT / a.scene).resolve(); W = scene / "work"; run = Run(scene); out = scene / "out"; page = out / "page"; times = a.times.split(",")
    st = {"orbit_deg": 5, "up_deg": 2}; best = None; journal = []; (W / "code").mkdir(parents=True, exist_ok=True)

    def build(step, repack):
        if repack: print(sh(run, f"build_s{step}", ["python3", VL / "vlayers.py", "all", scene / "video.mp4", W, "--model", MODEL])[-600:])
        sh(run, f"page_s{step}", ["python3", VL / "vl_viewer.py", W / "pack", page, "--orbit-deg", st["orbit_deg"], "--up-deg", st["up_deg"], "--title", scene.name])
        d = W / "shots" / f"s{step}"; sh(run, f"shots_s{step}", ["node", ROOT / "harness" / "vl_shots.js", page, d, a.times, ",".join(VIEWS)])
        ims = []
        for t in times:
            f = d / f"t{t}_frame.jpg"; subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", t, "-i", str(W / "pack" / "clip.mp4"), "-frames:v", "1", str(f)], check=True)
            ims.append((f"the real clip frame at {t} s", f)); ims += [(f"the page paused at {t} s, view: {v}", d / f"t{t}_{v}.jpg") for v in VIEWS]
        return ims

    def steer(step, extra):
        t0 = time.time(); text = f"Step {step} of {a.max_steps}. Spent ${run.spent():.2f} of ${a.cap:.2f}. Settings: {json.dumps(st)}.\n{extra}\nJournal so far:\n" + "\n".join(journal[-6:])
        for attempt in (1, 2):
            reply, _, cost, n = llm.call(llm.STEER, text, ims, system=(VL / "prompts" / "steer_system.md").read_text(), max_tokens=32000, stage="video_steer", piece=f"steer{step}", role="steer")
            run.add(f"steer{step}", "steer", time.time() - t0, cost, n, usage=usage_of(n))
            try: return jblock(reply)
            except Exception as e:
                if attempt == 2: raise
                text += "\nYour previous reply was not one complete JSON block. Reply again, valid JSON only."

    ims = build(1, False); extra = "First build."; pending = None
    for step in range(1, a.max_steps + 1):
        v = steer(step, extra); score = float(v.get("score", 0)); act = v.get("action") or {"do": "accept"}
        journal.append(f"step {step}: settings {json.dumps(st)}; score {score}; worst: {v.get('worst')}; action: {json.dumps(act)[:700]}"); print(journal[-1], flush=True)
        if pending:  # judge the code change just made
            if best and score <= best["score"]:
                shutil.copy(W / "code" / (pending + ".bak"), VL / pending); journal.append(f"code change to {pending} did not raise the score ({score} vs {best['score']}): undone"); print(journal[-1])
                ims = build(f"{step}r", pending == "vlayers.py")
            pending = None
        if best is None or score > best["score"]:
            best = {"score": score, "step": step, "settings": dict(st)}
            for f in ("vlayers.py", "vl_viewer.py"): shutil.copy(VL / f, W / "code" / (f + ".best"))
            if out.joinpath("best").exists(): shutil.rmtree(out / "best")
            shutil.copytree(page, out / "best")
        if act.get("do") == "accept" or step == a.max_steps or run.spent() >= a.cap: break
        if act["do"] == "settings":
            st.update({k: act["settings"][k] for k in ("orbit_deg", "up_deg") if k in act.get("settings", {})}); ims = build(step + 1, False); extra = "Settings changed."
        elif act["do"] == "code":
            f = act["file"]; shutil.copy(VL / f, W / "code" / (f + ".bak")); tp = ROOT / "turns"; n = max(int(p.stem) for p in tp.glob("[0-9]*.md")) + 1; (tp / f"{n}.md").write_text(f"Change `rock_pilot/video_layers/{f}`.\n\n" + act["brief"])
            t0 = time.time(); r = subprocess.run(["python3", ROOT / "harness" / "neon.py", "--turn", str(n), "--model", NEON, "--file", f"video_layers/{f}", "--instruction", f"turns/{n}.md", "--system", "video_layers/prompts/neon_system.md", "--stage", "video_layers", "--piece", f"steer_s{step}", "--reasoning", "medium", "--max-tokens", "60000"], capture_output=True, text=True, cwd=ROOT)
            u = usage_of(n); run.add(f"code_s{step}", "neon", time.time() - t0, u.get("cost", 0), n, usage=u)
            try: ims = build(step + 1, f == "vlayers.py"); pending = f; extra = f"The coder changed {f} as you asked. Judge the new result; the change is undone unless the score goes up."
            except RuntimeError as e:
                shutil.copy(W / "code" / (f + ".bak"), VL / f); journal.append(f"code change to {f} broke the build and was undone: {str(e)[-500:]}"); print(journal[-1]); ims = build(f"{step}r", f == "vlayers.py"); extra = "The code change failed and was undone."
    for f in ("vlayers.py", "vl_viewer.py"): shutil.copy(W / "code" / (f + ".best"), VL / f)
    final = out / f"{scene.name}_{time.strftime('%Y%m%d_%H%M', time.gmtime())}"; shutil.copytree(out / "best", final)
    (W / "state.json").write_text(json.dumps({"best": best, "journal": journal, "spent": run.spent(), "page": str(final)}, indent=1)); print("page", final, "best", best, "spent", round(run.spent(), 2))


if __name__ == "__main__":
    main()
