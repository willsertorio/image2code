#!/usr/bin/env python3
"""Add the soft-motion step to a scene that was already built (pack exists). Steered through OpenRouter like photo_steer.

  python3 harness/photo_motion.py scenes/<scene> [--orbit-deg 12] [--up-deg 4]
"""
import argparse, json, shutil, sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from photo_steer import ROOT, P, Run, ToolError, tool, paint, steer, shots, VIEWS
from PIL import Image, ImageChops


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--orbit-deg", default="12"); ap.add_argument("--up-deg", default="4"); a = ap.parse_args()
    scene = (ROOT / a.scene).resolve(); W = scene / "relief"; run = Run(scene); out = scene / "out"; html = out / "viewer_work.html"; start = len(run.rows)
    page = lambda step, motion: tool(run, step, W / "pack", html, "--orbit-deg", a.orbit_deg, "--up-deg", a.up_deg, "--title", scene.name, *(["--motion", json.dumps(motion)] if motion else []), script="relief_viewer.py")
    plan = steer(run, "motion_plan", (P / "steer_motion_plan.md").read_text(), [("the photograph", scene / "photo.png")]); print(plan)
    motion = {k: float(v) for k, v in (plan.get("motion") or {}).items() if v}
    try:
        if motion.get("sway") or motion.get("water"):
            g = paint(run, "motion_mask", (P / "image_motionmask.md").read_text(), W / "wide.png", None, W / "motion.png")
            mask_out = tool(run, "motionmask", "motionmask", g, W)
        else: mask_out = "no mask needed"
        for i in (1, 2):
            page(f"viewer_motion{i}", motion)
            m = W / "shots" / f"motion{i}"; shots(html, m, "photo", "t=0", "_t0"); shots(html, m, "photo", "t=2.5", "_t1")
            ImageChops.difference(Image.open(m / "photo_t0.jpg"), Image.open(m / "photo_t1.jpg")).point(lambda x: min(255, x * 8)).save(m / "diff.jpg")
            v = steer(run, f"motion{i}", (P / "steer_motion.md").read_text().replace("{motion}", json.dumps(motion)).replace("{mask}", mask_out.strip()[-300:]),
                      [("photo view at t = 0", m / "photo_t0.jpg"), ("photo view at t = 2.5 s", m / "photo_t1.jpg"), ("difference, amplified 8 times", m / "diff.jpg")])
            print(json.dumps(v)[:600])
            new = {k: float(x) for k, x in (v.get("motion") or {}).items() if x}
            if v.get("ok") or new == motion: break
            motion = new
    except ToolError as e:
        print("motion failed, scene kept still:", str(e)[-800:]); motion = {}; page("viewer_still", None)
    shots(html, W / "shots" / "final")
    final = out / f"{scene.name}_{time.strftime('%Y%m%d_%H%M', time.gmtime())}.html"; shutil.copy(html, final)
    rows = run.rows[start:]
    print("viewer", final, "motion", motion, "cost", round(sum(r["cost"] for r in rows), 3), "seconds", round(sum(r["seconds"] for r in rows)))


if __name__ == "__main__":
    main()
