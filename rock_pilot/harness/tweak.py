#!/usr/bin/env python3
"""Tweak workflow for a generated-pieces scene: a person writes the tweak, the coder model applies it. No steering model, no review.

  python3 harness/tweak.py scenes/<scene> "<tweak text>" [--images a.png b.png]
  python3 harness/tweak.py scenes/<scene> --undo        # put back the files as they were before the last tweak

Each tweak: (1) the coder model picks which files must change (scene.json, recipe/viewer.py, recipe/pieces.py),
(2) it edits each one with search-and-replace blocks, (3) the page is rebuilt and screenshotted.
Time and cost of every step go to <scene>/tweak_log.json. Harness plumbing only.
"""
import argparse, json, pathlib, shutil, subprocess, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import llm
from assets_flow import jblock
from photo_steer import usage_of, ROOT

R = ROOT / "recipe"; NEON = "google/gemini-4-neon"
ROUTE = """A person reviewed a three.js scene built by this project (the "generated pieces" recipe) and asks for one tweak.
You are given the tweak, the scene's scene.json, and SPEC.md (the contract between scene.json and the page builder recipe/viewer.py).
Decide which files must change so the tweak is done. Choose the smallest set:
- "scene.json": positions, sizes, rotations, camera, light, colours and any value SPEC.md already supports.
- "viewer.py": only when the page builder itself lacks what the tweak needs (a new behaviour, a bug in how the page draws).
- "pieces.py": only when a piece must be generated differently.
Reply with one JSON block and nothing else:
{"targets": [{"file": "scene.json" | "viewer.py" | "pieces.py", "brief": "exactly what to change in this file, concrete values where you can"}]}
List viewer.py before scene.json when both change.
Standing rule: PBR textures may ALWAYS be used. The available sets are listed in TEXTURES below; prefer them over flat colours for floors, walls and other large surfaces."""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("tweak", nargs="?"); ap.add_argument("--images", nargs="*", default=[]); ap.add_argument("--undo", action="store_true"); a = ap.parse_args()
    scene = (ROOT / a.scene).resolve(); rel = scene.relative_to(ROOT); W = scene / "tweaks"; W.mkdir(exist_ok=True); out = scene / "out"; sj = scene / "scene.json"
    files = {"viewer.py": R / "viewer.py", "pieces.py": R / "pieces.py", "SPEC.md": R / "SPEC.md", "scene.json": sj}
    logp = scene / "tweak_log.json"; log = json.loads(logp.read_text()) if logp.exists() else []
    k = len(log) + 1; d = W / f"t{k:02d}"
    if a.undo:
        last = W / f"t{len(log):02d}"
        for n, p in files.items(): shutil.copy(last / f"{n}.before", p)
        log[-1]["undone"] = True; logp.write_text(json.dumps(log, indent=1)); print("undone tweak", len(log)); return
    d.mkdir(exist_ok=True); (d / "tweak.md").write_text(a.tweak)
    for n, p in files.items(): shutil.copy(p, d / f"{n}.before")
    entry = {"n": k, "tweak": a.tweak, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": []}; T0 = time.time()
    add = lambda step, who, sec, cost=0.0, turn=None: entry["steps"].append({"step": step, "who": who, "seconds": round(sec, 1), "cost": round(cost, 4), "turn": turn})
    ims = [("screenshot from the person", pathlib.Path(i).resolve()) for i in a.images]
    ims.append(("the reference image", scene / "photo.png"))
    cur = out / "tweak_shots" / "v_Photo.jpg"
    if not cur.exists():
        old = sorted((scene / "steer").glob("s*/v_Photo.jpg"), key=lambda f: f.stat().st_mtime)
        cur = old[-1] if old else cur
    if cur.exists(): ims.append(("the page now, from the photo's viewpoint", cur))

    def fail(e):
        for n, p in files.items(): shutil.copy(d / f"{n}.before", p)
        entry["failed"] = str(e)[-800:]; finish()
        print("FAILED, files put back:", str(e)[-800:]); sys.exit(1)

    def finish():
        entry["seconds"] = round(time.time() - T0, 1); entry["cost"] = round(sum(s["cost"] for s in entry["steps"]), 4)
        log.append(entry); logp.write_text(json.dumps(log, indent=1))

    try:
        t0 = time.time()
        reply, _, cost, n = llm.call(NEON, f"TWEAK from the person:\n{a.tweak}\n\n--- scene.json ---\n{sj.read_text()}\n\n--- SPEC.md ---\n{files['SPEC.md'].read_text()}\n\n--- TEXTURES ---\n{(R / 'textures' / 'README.md').read_text()}", ims, system=ROUTE, max_tokens=48000, stage="tweak", piece=f"route{k}", role="coder")
        add("route", "neon", time.time() - t0, cost, n); targets = jblock(reply)["targets"]; print("targets:", json.dumps(targets)[:600], flush=True)
        for t in targets:
            f = t["file"].split("/")[-1]; assert f in ("scene.json", "viewer.py", "pieces.py"), f
            path = f"{rel}/scene.json" if f == "scene.json" else f"recipe/{f}"
            tp = ROOT / "turns"; n = max(int(p.stem) for p in tp.glob("[0-9]*.md") if p.stem.isdigit()) + 1
            (tp / f"{n}.md").write_text(f"A person reviewed the scene and asks for this tweak. Do exactly this and change nothing else.\n\nTWEAK (their words):\n{a.tweak}\n\nWhat to change in this file:\n{t['brief']}\n")
            ctx = ["recipe/SPEC.md", "recipe/textures/README.md"] + ([f"{rel}/scene.json"] if f != "scene.json" else [])
            cmd = ["python3", "harness/neon.py", "--turn", n, "--model", NEON, "--file", path, "--instruction", f"turns/{n}.md", "--context", *ctx, "--stage", "tweak", "--piece", f"t{k}_{f}", "--reasoning", "medium", "--max-tokens", 60000, "--edits"]
            if ims: cmd += ["--images", *[i for _, i in ims], "--image-labels", *[l.replace(" ", "_") for l, _ in ims]]
            t0 = time.time(); r = subprocess.run(list(map(str, cmd)), capture_output=True, text=True, cwd=ROOT); u = usage_of(n); add(f"edit {f}", "neon", time.time() - t0, u.get("cost", 0), n)
            if r.returncode: raise RuntimeError(f"coder call failed on {f}: {r.stdout[-600:]} {r.stderr[-600:]}")
        json.loads(sj.read_text())

        def sh(step, cmd):
            t0 = time.time(); r = subprocess.run(list(map(str, cmd)), capture_output=True, text=True, cwd=ROOT); add(step, "tool", time.time() - t0)
            if r.returncode: raise RuntimeError(f"{step} failed:\n{r.stdout[-800:]}\n{r.stderr[-1500:]}")
            return r.stdout
        gen = lambda txt: {g.get("name"): json.dumps(g, sort_keys=True) for g in json.loads(txt).get("generate", [])}
        g0, g1 = gen((d / "scene.json.before").read_text()), gen(sj.read_text()); changed = [n for n in g1 if n in g0 and g0[n] != g1[n]]
        if changed: print("regenerating changed pieces:", changed, flush=True); o0 = sh("pieces (changed)", ["python3", "recipe/pieces.py", rel, "--only", *changed, "--force"])
        else: o0 = ""
        o = o0 + sh("pieces", ["python3", "recipe/pieces.py", rel])
        for line in o.splitlines():
            if line.startswith("List-price cost"): add("pieces cost", "generator", 0, float(line.rsplit("$", 1)[1]))
        page = out / f"{scene.name}_tweak{k:02d}.html"
        sh("page", ["python3", "recipe/viewer.py", rel, "--out", page]); shutil.copy(page, out / "viewer.html")
        sh("shots", ["node", "harness/pieces_shots.js", page, sj, out / "tweak_shots"])
        for f in (out / "tweak_shots").glob("v_*.jpg"): shutil.copy(f, d / f.name)
    except SystemExit: raise
    except Exception as e: fail(e)
    entry["page"] = str(page); finish()
    print(f"tweak {k} done: {page}  {entry['seconds']:.0f} s  ${entry['cost']:.2f}")


if __name__ == "__main__":
    main()
