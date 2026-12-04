#!/usr/bin/env python3
"""Unpack a run exported from studio/lighthouse-studio.html into the repository.

  python3 harness/import_run.py path/to/lighthouse-run-*.json

Writes scene/src/*.js (the accepted state), turns/NNN.md, trajectory/turn_NNN.json and out/<tag>/*.png
(plus out/latest/). Existing trajectory files are not overwritten unless --force is given.
"""
import argparse, base64, json, pathlib, shutil, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent  # replaced by --root for another sample folder


def save_render(r):
    if not r:
        return None
    out = ROOT / "out" / r["tag"]
    out.mkdir(parents=True, exist_ok=True)
    for name, uri in (r.get("shots") or {}).items():
        ext = "jpg" if uri.startswith("data:image/jpeg") else "png"
        (out / f"{name}.{ext}").write_bytes(base64.b64decode(uri.split(",", 1)[1]))
    (out / "report.json").write_text(json.dumps(r["report"], indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--root", help="sample folder to unpack into (default: lighthouse_neon)")
    a = ap.parse_args()
    global ROOT
    if a.root:
        ROOT = pathlib.Path(a.root).resolve()
    (ROOT / "turns").mkdir(parents=True, exist_ok=True)
    (ROOT / "scene" / "src").mkdir(parents=True, exist_ok=True)
    run = json.loads(pathlib.Path(a.run).read_text())
    if run.get("kind") != "lighthouse-studio-run":
        sys.exit("Not a Lighthouse Studio run file.")
    (ROOT / "trajectory").mkdir(exist_ok=True)
    for t in run["turns"]:
        n = t["n"]
        tj = ROOT / "trajectory" / f"turn_{n:03d}.json"
        if tj.exists() and not a.force:
            print(f"turn {n}: already in trajectory/, skipped")
            continue
        if not t.get("review"):
            (ROOT / "turns" / f"{n:03d}.md").write_text(t["prompt"])
        save_render(t.get("render"))
        log = {k: t.get(k) for k in ("n", "stage", "piece", "started_at", "ended_at", "builder_model", "file", "prompt",
                                     "attachments", "context", "model_reply", "finish_reason", "usage", "file_written")}
        log.update({"screenshot": t.get("screenshot"), "critic_notes": t.get("critics") or None, "accepted": t.get("accepted"),
                    "director_note": t.get("note") or None, "render_report": (t.get("render") or {}).get("report"),
                    "error": t.get("error"), "review": t.get("review"), "critics_piece": t.get("critics_piece"),
                    "kept_for_fix": t.get("kept_for_fix"), "run_in": "studio/lighthouse-studio.html"})
        tj.write_text(json.dumps(log, indent=1, ensure_ascii=False))
        print(f"turn {n}: piece={t.get('piece')} written={t.get('file_written')} accepted={t.get('accepted')}")
    src = ROOT / "scene" / "src"
    run["files"] = run.get("accepted_files") or run["files"]
    if run.get("director_log"):
        (ROOT / "trajectory" / "director_log.json").write_text(json.dumps(run["director_log"], indent=1, ensure_ascii=False))
    for path, text in run["files"].items():
        if not path.startswith("scene/src/") or "/" in path[len("scene/src/"):]:
            sys.exit(f"Unexpected file path in the run: {path}")
        (ROOT / path).write_text(text)
    for p in src.glob("*.js"):
        if f"scene/src/{p.name}" not in run["files"]:
            p.unlink()
    latest = save_render(run.get("accepted_render") or run.get("last_render"))
    if latest:
        shutil.rmtree(ROOT / "out" / "latest", ignore_errors=True)
        shutil.copytree(latest, ROOT / "out" / "latest")
    print(f"scene/src now holds {sorted(run['files'])}; spent ${run.get('spent_usd', 0):.3f}")


if __name__ == "__main__":
    main()
