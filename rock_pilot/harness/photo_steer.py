#!/usr/bin/env python3
"""Photo-first "relief layers" run, steered by Claude (llm.STEER) through OpenRouter.
Harness plumbing only. Opus plans (crop, settings, motion), judges every build and chooses the next action:
new settings, a closer look, reading code, an experiment, a brief for the coder (Neon), revert, or accept.
Every paid call is logged with its cost; the run stops at the budget cap.

  python3 harness/photo_steer.py scenes/<scene> [--cap 5] [--max-steps 8]
"""
import argparse, concurrent.futures as cf, json, math, pathlib, re, shutil, subprocess, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import llm
from assets_flow import jblock
from PIL import Image, ImageChops

ROOT = pathlib.Path(__file__).resolve().parent.parent
PF = ROOT / "photo_first"; P = PF / "prompts"; NEON = "google/gemini-4-neon"
VIEWS = [("photo", "scene, photo view"), ("halfleft", "scene, orbited half-way left"), ("left", "scene, orbited fully left"),
         ("halfright", "scene, orbited half-way right"), ("right", "scene, orbited fully right"), ("high", "scene, from higher up")]
KEYS = ("bands", "style", "orbit_deg", "up_deg")


class ToolError(Exception):
    pass


class Run:
    def __init__(self, scene):
        self.logp = scene / "photo_log.json"; self.rows = json.loads(self.logp.read_text()) if self.logp.exists() else []
    def add(self, step, who, sec, cost=0, turn=None, note="", usage=None):
        row = {"step": step, "who": who, "seconds": round(sec, 1), "cost": round(cost or 0, 4), "turn": turn, "note": note}
        if usage: row["tokens_in"] = usage.get("prompt_tokens"); row["tokens_out"] = usage.get("completion_tokens")
        self.rows.append(row); self.logp.write_text(json.dumps(self.rows, indent=1)); print(f"[{step}] {who} {sec:.0f}s ${cost or 0:.3f} {note}", flush=True)
    def spent(self):
        return sum(r["cost"] for r in self.rows)


def usage_of(n):
    try: return json.loads((ROOT / "trajectory" / f"turn_{n:03d}.json").read_text()).get("usage") or {}
    except Exception: return {}


def tool(run, step, *args, script="relief.py"):
    t0 = time.time(); r = subprocess.run(["python3", str(PF / script), *map(str, args)], capture_output=True, text=True)
    run.add(step, "tool", time.time() - t0, note="" if r.returncode == 0 else "FAILED")
    if r.returncode: raise ToolError(f"{script} {args[0] if script == 'relief.py' else ''} failed:\n{r.stdout[-800:]}\n{r.stderr[-2500:]}")
    return r.stdout


def paint(run, step, prompt, src, mask, out):
    t0 = time.time(); gen = out.with_name(out.stem + "_gen.png")
    _, img, cost, n = llm.call(llm.IMAGE, prompt, [("picture to complete", src)], stage="photo_steer", piece=step, role="image", want_image=True,
                               extra={"image_config": {"aspect_ratio": "16:9", "image_size": "2K"}})
    gen.write_bytes(img); run.add(step, "image", time.time() - t0, cost, n)
    return tool(run, step + "_merge", "merge", gen, src, mask, out) if mask else gen


FB = {"text": "", "images": []}


def steer(run, step, text, images):
    if FB["text"] and step != "plan": text = text + "\n\n" + FB["text"]; images = list(images) + FB["images"]
    for attempt in (1, 2):
        t0 = time.time()
        reply, _, cost, n = llm.call(llm.STEER, text, images, system=(P / "steer_system.md").read_text(), max_tokens=32000, stage="photo_steer", piece=step, role="steer")
        run.add(step, "steer", time.time() - t0, cost, n, usage=usage_of(n))
        try: return jblock(reply)
        except Exception as e:
            if attempt == 2: raise
            text += "\n\nYour previous reply was not one complete JSON block (" + str(e)[:80] + "). Reply again, shorter, valid JSON only."


def shots(html, out, views=None, extra="", suffix=""):
    out.mkdir(parents=True, exist_ok=True)
    y = subprocess.run(["node", str(ROOT / "harness" / "pf_shots.js"), html, out, "1200", "800", views or ",".join(v for v, _ in VIEWS), extra, suffix], capture_output=True, text=True)
    if y.returncode or "PAGE ERROR" in y.stdout: raise ToolError("page failed in the browser:\n" + y.stdout[-1500:] + y.stderr[-800:])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--cap", type=float, default=5.0); ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--depth-model", default="/home/user/depth_models/moge2_vitl_normal.onnx"); a = ap.parse_args()
    scene = (ROOT / a.scene).resolve(); W = scene / "relief"; run = Run(scene); photo = scene / "photo.png"; out = scene / "out"; out.mkdir(exist_ok=True)
    for d in ("", "plates", "inpaint", "masks", "pack", "shots", "code"): (W / d).mkdir(parents=True, exist_ok=True)
    if (scene / "feedback.md").exists(): FB["text"] = (scene / "feedback.md").read_text(); FB["images"] = [(f"feedback sheet from the person who asked for the scene ({f.name})", f) for f in sorted(scene.glob("feedback*.png"))]
    depth = lambda step, src, dst: tool(run, step, "geometry", src, dst, "--model", a.depth_model)

    planp = W / "plan.json"
    if not planp.exists(): planp.write_text(json.dumps(steer(run, "plan", (P / "steer_plan.md").read_text(), [("the photograph", photo)]), indent=1))
    plan = json.loads(planp.read_text()); st = {k: plan[k] for k in KEYS if k in plan}; st.setdefault("up_deg", 4); st.setdefault("orbit_deg", 10); st.setdefault("style", "solid")
    if not (W / "wide.png").exists():
        o = tool(run, "canvas", "canvas", photo, W, "--crop", *plan["crop"]); print(o)
        if "no outpaint needed" not in o: print(paint(run, "outpaint", (P / "image_outpaint.md").read_text(), W / "canvas_in.png", W / "canvas_mask.png", W / "wide.png"))
    if not (W / "disp_wide.npy").exists(): depth("depth_wide", W / "wide.png", W / "disp_wide.npy")
    crop = W / "photo_crop.png"

    journal = []; best = None; built = None; geometry = ""
    if (W / "state.json").exists(): _s = json.loads((W / "state.json").read_text()); journal = _s.get("journal", []); best = _s.get("best")
    built = None; tool_out = ""; extra = []; last_code = None; html = out / "viewer_work.html"

    def build(step):
        nonlocal built, tool_out, geometry
        if st.get("style") == "cutouts": st["bands"] = max(2, st["bands"])
        log = []
        if built != (st["bands"], st.get("style")):
            log.append(tool(run, f"split_s{step}", "split", W, "--bands", st["bands"], "--sky", "auto" if plan.get("sky", True) else "none"))
            sp = json.loads((W / "split.json").read_text()); notes = plan.get("note", [])
            jobs = [(f"behind_band{k}_s{step}", (P / "image_behind.md").read_text().replace("{note}", " ".join(notes[:k + 1])), W / "inpaint" / f"band_{k}_in.png", W / "inpaint" / f"band_{k}_mask.png", W / "plates" / f"band_{k}.png") for k in range(1, sp["bands"])]
            with cf.ThreadPoolExecutor(6) as ex: list(ex.map(lambda j: paint(run, *j), jobs))
            for k in range(1, sp["bands"]): depth(f"depth_band{k}_s{step}", W / "plates" / f"band_{k}.png", W / f"disp_band_{k}.npy")
            built = (st["bands"], st.get("style"))
        # real geometry: lens and distances come from the geometry model, not from settings
        import numpy as np
        geo = json.loads((W / "disp_wide.json").read_text()); cj = json.loads((W / "canvas.json").read_text()); sp = json.loads((W / "split.json").read_text())
        x0, y0, x1, y1 = cj["photo_box"]; fov = 2 * math.degrees(math.atan((x1 - x0) / (2 * geo["f_px"])))
        dn = np.load(W / "disp_norm.npy"); lo, hi = sp["disp_lo"], sp["disp_hi"]; land = dn > max(sp.get("sky_threshold") or 0, 1e-4)
        zof = lambda d: 1.0 / max(1e-6, lo + float(d) * (hi - lo)); near = zof(1.0); far = zof(np.percentile(dn[land], 0.5))
        su, sv = plan.get("subject", [0.5, 0.6]); cr = plan["crop"]; px = int(x0 + (su - cr[0]) / (cr[2] - cr[0]) * (x1 - x0)); py = int(y0 + (sv - cr[1]) / (cr[3] - cr[1]) * (y1 - y0)); r = int(0.012 * dn.shape[1])
        win = dn[max(0, py - r):py + r, max(0, px - r):px + r]; win = win[win > max(sp.get("sky_threshold") or 0, 1e-4)]; subj = zof(np.median(win)) if win.size else zof(np.median(dn[land]))
        geometry = f"lens {fov:.0f} degrees across the comparison area; nearest land {near:.1f} m, subject {subj:.1f} m, farthest land {far:.1f} m; orbit pivot at the subject"
        log.append(tool(run, f"pack_s{step}", "pack", W, "--fov", round(fov, 3), "--near", round(near, 3), "--far", round(far, 3), *(["--far-solid", "--flatten", 24, "--tear", 0.25, "--pieces"] if st.get("style") == "cutouts" else [])))
        pj = json.loads((W / "pack" / "pack.json").read_text()); pj["pivot_z"] = subj; (W / "pack" / "pack.json").write_text(json.dumps(pj))
        page(step); tool_out = "\n".join(log)[-2500:]

    def page(step, motion=None):
        t0 = time.time()
        tool(run, f"viewer_s{step}", W / "pack", html, "--orbit-deg", st["orbit_deg"], "--up-deg", st["up_deg"], *(["--motion", json.dumps(motion)] if motion else []), script="relief_viewer.py")
        shots(html, W / "shots" / f"s{step}"); run.add(f"shots_s{step}", "tool", time.time() - t0)

    def rollback():
        nonlocal last_code, built
        if last_code: shutil.copy(W / "code" / (last_code + ".bak"), PF / last_code); last_code = None; built = None

    step = 0; dirty = True; pending_code = False
    while step < a.max_steps and run.spent() < a.cap:
        step += 1
        if dirty:
            try: build(step)
            except ToolError as e:
                journal.append(f"step {step}: BUILD FAILED: {str(e)[-1200:]}" + (" The code change was rolled back." if last_code else ""))
                print(journal[-1])
                if not last_code: break
                rollback(); pending_code = False; build(step)
            dirty = False
        sh = W / "shots" / f"s{step}"
        if not (sh / "photo.jpg").exists(): sh = max((p for p in (W / "shots").glob("s*") if (p / "photo.jpg").exists()), key=lambda p: p.stat().st_mtime)
        txt = (P / "steer_step.md").read_text()
        for k, v in (("{step}", step), ("{max_steps}", a.max_steps), ("{spent}", f"{run.spent():.2f}"), ("{cap}", f"{a.cap:.2f}"), ("{settings}", json.dumps(st)), ("{geometry}", geometry), ("{tool_out}", tool_out or "(none)"),
                     ("{journal}", "\n".join(journal) or "(first step)"), ("{extra_images}", ", then what you asked for in your last step" if extra else "")): txt = txt.replace(k, str(v))
        before = []
        if pending_code and best:
            before = [(f"BEFORE the code change: {lab}", pathlib.Path(best["shots"]) / f"{n}.jpg") for n, lab in VIEWS if n in ("photo", "left", "high")]
            txt += "\n\nA code change was just applied. The last three pictures show the build BEFORE it (photo view, fully left, higher up). Compare them view by view with the current build, say in `seen` what got better and what got worse, and score the current build on the same scale as before (the build before scored " + str(best["score"]) + "). Unless the score is higher, the change is undone automatically."
        v = steer(run, f"steer{step}", txt, [("comparison area of the photograph", crop)] + [(lab, sh / f"{n}.jpg") for n, lab in VIEWS] + extra + before); extra = []
        act = v.get("action") or {}; do = act.get("do"); score = v.get("score", 0)
        journal.append(f"step {step}: settings {json.dumps(st)}; score {score}; worst: {v.get('worst')}; action: {json.dumps(act)[:1500]}")
        print(journal[-1][:600], flush=True)
        if pending_code:
            if best and score <= best["score"]:
                journal.append(f"  the code change did not raise the score ({score} against {best['score']}): it was undone automatically. Do not repeat the same idea.")
                rollback(); dirty = True; pending_code = False; print(journal[-1], flush=True)
                if do != "accept": continue
            pending_code = False
        if do not in ("look", "read", "experiment") and not dirty and (best is None or score > best["score"]):
            best = {"score": score, "step": step, "settings": dict(st), "seen": v.get("seen"), "worst": v.get("worst"), "shots": str(sh)}
            shutil.copy(html, out / "viewer_best.html")
            for f in ("relief.py", "relief_viewer.py"): shutil.copy(PF / f, W / "code" / (f + ".best"))
        (W / "state.json").write_text(json.dumps({"best": best, "journal": journal, "settings": st}, indent=1))
        if do == "accept": break
        if do == "settings":
            for k, val in (act.get("settings") or {}).items():
                if k in KEYS and val not in (None, ""): st[k] = val
            dirty = True
        elif do == "look":
            for i, c in enumerate((act.get("crops") or [])[:4]):
                im = Image.open(sh / f"{c['view']}.jpg"); x0, y0, x1, y1 = c["box"]; b = im.crop((int(x0 * im.width), int(y0 * im.height), int(x1 * im.width), int(y1 * im.height)))
                s = min(4, 1400 / max(1, b.width)); b = b.resize((int(b.width * s), int(b.height * s)), Image.LANCZOS); pth = sh / f"look{i}.jpg"; b.save(pth, quality=90)
                extra.append((f"enlarged crop of view {c['view']} box {c['box']}", pth))
        elif do == "read":
            lines = (PF / act["file"]).read_text().split("\n"); hit = [i for i, l in enumerate(lines) if re.search(act["pattern"], l)]
            keep = sorted({j for i in hit for j in range(max(0, i - 6), min(len(lines), i + 14))})[:150]
            journal.append(f"  code of {act['file']} matching /{act['pattern']}/:\n" + "\n".join(f"{j + 1}: {lines[j]}" for j in keep))
        elif do == "experiment":
            h = html.read_text(); miss = [o for o, _ in act.get("replace", []) if o not in h]
            for o, n in act.get("replace", []): h = h.replace(o, n)
            tmp = out / "viewer_exp.html"; tmp.write_text(h); vw = act.get("view", "left")
            try: shots(tmp, sh, vw, "", "_exp"); extra.append((f"experiment, view {vw}", sh / f"{vw}_exp.jpg")); journal.append(f"  experiment rendered; texts not found: {miss}")
            except ToolError as e: journal.append(f"  experiment failed: {str(e)[-400:]}")
        elif do == "code" and str(act.get("file", "")).split("/")[-1] in ("relief.py", "relief_viewer.py"):
            act["file"] = act["file"].split("/")[-1]
            f = act["file"]; shutil.copy(PF / f, W / "code" / (f + ".bak")); ins = scene / "turns" / f"steer_{step}.md"; ins.parent.mkdir(exist_ok=True); ins.write_text(act["brief"])
            n = llm.next_turn(); t0 = time.time()
            r = subprocess.run(["python3", "harness/neon.py", "--turn", str(n), "--model", NEON, "--file", f"photo_first/{f}", "--instruction", str(ins), "--system", str(P / "neon_system.md"),
                                "--stage", "photo_steer", "--piece", f, "--reasoning", "medium", "--max-tokens", "60000"], cwd=ROOT, capture_output=True, text=True)
            u = usage_of(n); run.add(f"code_s{step}", "neon", time.time() - t0, u.get("cost", 0), n, "" if r.returncode == 0 else "NOT WRITTEN", usage=u)
            if r.returncode: journal.append("  the coder did not return a complete file; nothing changed")
            else: last_code = f; built = None if f == "relief.py" else built; dirty = True; pending_code = True
        elif do == "revert":
            rollback(); dirty = True

    # finish on the best build: restore its code and settings if the last build is not the best one
    if best and (best["step"] != step or dirty or any((PF / f).read_text() != (W / "code" / (f + ".best")).read_text() for f in ("relief.py", "relief_viewer.py"))):
        for f in ("relief.py", "relief_viewer.py"): shutil.copy(W / "code" / (f + ".best"), PF / f)
        st.update(best["settings"]); built = None
        try: build("final")
        except ToolError as e: print("final rebuild failed", e)
    motion = {k: float(v) for k, v in (plan.get("motion") or {}).items() if v}
    if motion and best:
        try:
            if motion.get("sway") or motion.get("water"):
                g = paint(run, "motion_mask", (P / "image_motionmask.md").read_text(), W / "wide.png", None, W / "motion.png")
                mask_out = tool(run, "motionmask", "motionmask", g, W)
            else: mask_out = "no mask needed"
            for i in (1, 2):
                tool(run, f"viewer_motion{i}", W / "pack", html, "--orbit-deg", st["orbit_deg"], "--up-deg", st["up_deg"], "--motion", json.dumps(motion), script="relief_viewer.py")
                m = W / "shots" / f"motion{i}"; shots(html, m, "photo", "t=0", "_t0"); shots(html, m, "photo", "t=2.5", "_t1")
                d = ImageChops.difference(Image.open(m / "photo_t0.jpg"), Image.open(m / "photo_t1.jpg")).point(lambda x: min(255, x * 8)); d.save(m / "diff.jpg")
                if run.spent() >= a.cap: break
                v = steer(run, f"motion{i}", (P / "steer_motion.md").read_text().replace("{motion}", json.dumps(motion)).replace("{mask}", mask_out.strip()[-300:]),
                          [("photo view at t = 0", m / "photo_t0.jpg"), ("photo view at t = 2.5 s", m / "photo_t1.jpg"), ("difference, amplified 8 times", m / "diff.jpg")])
                journal.append(f"motion {i}: {json.dumps(v)[:600]}"); print(journal[-1])
                new = {k: float(x) for k, x in (v.get("motion") or {}).items() if x}
                if v.get("ok") or new == motion: break
                motion = new
            shutil.copy(html, out / "viewer_best.html")
        except ToolError as e: journal.append(f"motion failed, scene kept without motion: {str(e)[-600:]}"); print(journal[-1])
    if best:
        final = out / f"{scene.name}_{time.strftime('%Y%m%d_%H%M', time.gmtime())}.html"; shutil.copy(out / "viewer_best.html", final); print("viewer", final)
        (W / "state.json").write_text(json.dumps({"best": best, "journal": journal, "settings": st, "motion": motion, "spent": run.spent(), "viewer": str(final)}, indent=1))
    print("best", best and {k: best[k] for k in ("score", "step", "settings")}, "spent", round(run.spent(), 2))


if __name__ == "__main__":
    main()
