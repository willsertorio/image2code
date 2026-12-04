#!/usr/bin/env python3
"""Render the scene in headless Chromium and save what the critics need.

  python3 harness/render.py            # writes out/<timestamp>/ and refreshes out/latest/
  python3 harness/render.py --tag rocks_r3

Saves: default.png (opening view), overlay.png (photo at 50% over the opening view),
side_by_side.png, motion_1..3.png (opening view, 1.5 s apart), orbit_left/right/high/low/far.png (the limits of the orbit), report.json
(console errors, fps estimate, visible UI text, orbit limits).

Needs: python3 -m pip install playwright && python3 -m playwright install chromium
"""
import argparse, os, datetime, functools, http.server, json, pathlib, shutil, socketserver, sys, threading

ROOT = pathlib.Path(__file__).resolve().parent.parent
W, H = 1280, 720  # the viewport the rubric is checked at (the photo is 3:2: the overlay fits its height and centres it, so the scene shows about 8% more on each side)

ORBIT_JS = """
async ([name]) => {
  const { camera, controls } = window.__scene;
  if (!window.__home) window.__home = { p: camera.position.clone(), t: controls.target.clone() };
  camera.position.copy(window.__home.p); controls.target.copy(window.__home.t); controls.update();
  const o = camera.position.clone().sub(controls.target);
  let r = o.length(), theta = Math.atan2(o.x, o.z), phi = Math.acos(Math.max(-1, Math.min(1, o.y / r)));
  const fin = (v, d) => Number.isFinite(v) ? v : d;
  const lim = {
    minAz: fin(controls.minAzimuthAngle, theta - Math.PI), maxAz: fin(controls.maxAzimuthAngle, theta + Math.PI),
    minPol: fin(controls.minPolarAngle, 0), maxPol: fin(controls.maxPolarAngle, Math.PI),
    minDist: fin(controls.minDistance, 0), maxDist: fin(controls.maxDistance, r * 4),
    pan: controls.enablePan !== false, home: { r, theta, phi }
  };
  if (name === 'left') theta = lim.minAz;
  if (name === 'right') theta = lim.maxAz;
  if (name === 'high') phi = Math.max(lim.minPol, 0.05);
  if (name === 'low') phi = Math.min(lim.maxPol, Math.PI - 0.05);
  if (name === 'far') r = lim.maxDist;
  camera.position.set(controls.target.x + r * Math.sin(phi) * Math.sin(theta),
                      controls.target.y + r * Math.cos(phi),
                      controls.target.z + r * Math.sin(phi) * Math.cos(theta));
  controls.update();
  await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
  return lim;
}
"""

FPS_JS = """
() => new Promise(res => { let n = 0; const t0 = performance.now();
  const f = () => { n++; (performance.now() - t0 < 3000) ? requestAnimationFrame(f) : res(Math.round(n / 3)); };
  requestAnimationFrame(f); })
"""

UI_JS = """
() => [...document.body.querySelectorAll('*')].filter(e => e.tagName !== 'CANVAS' && e.tagName !== 'SCRIPT'
   && e.offsetParent !== null && (e.innerText || '').trim() && e.children.length === 0)
   .map(e => e.innerText.trim().slice(0, 60)).slice(0, 20)
"""

COMPARE = """<!doctype html><body style="margin:0;background:#000">
<div style="position:relative;width:{w}px;height:{h}px">
<img src="{a}" style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover">
<img src="{b}" style="position:absolute;inset:0;width:100%;height:100%;object-fit:contain;opacity:{op}"></div>"""

SIDE = """<!doctype html><body style="margin:0;background:#000;display:flex">
<img src="{a}" style="width:{w}px;height:{h}px;object-fit:cover"><img src="{b}" style="width:{w}px;height:{h}px;object-fit:cover">"""


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def serve():
    handler = functools.partial(Quiet, directory=str(ROOT))
    socketserver.TCPServer.allow_reuse_address = True
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--wait", type=int, default=90, help="seconds to wait for window.__scene.ready")
    ap.add_argument("--software-gl", action="store_true", help="use SwiftShader (machines with no GPU)")
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + (("_" + a.tag) if a.tag else "")
    out = ROOT / "out" / stamp
    out.mkdir(parents=True)
    rel = f"out/{stamp}"
    srv, port = serve()
    base = f"http://127.0.0.1:{port}"
    report = {"tag": a.tag, "console_errors": [], "ready": False}
    flags = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] if a.software_gl \
        else ["--use-angle=default", "--enable-gpu", "--ignore-gpu-blocklist"]
    with sync_playwright() as p:
        exe = os.environ.get("CHROMIUM_PATH") or ("/opt/pw-browsers/chromium" if pathlib.Path("/opt/pw-browsers/chromium").exists() else None)
        b = p.chromium.launch(args=flags, executable_path=exe)
        pg = b.new_page(viewport={"width": W, "height": H})
        pg.on("pageerror", lambda e: report["console_errors"].append(str(e)[:400]))
        pg.on("console", lambda m: report["console_errors"].append(m.text[:400]) if m.type == "error" else None)
        pg.goto(f"{base}/scene/index.html")
        try:
            pg.wait_for_function("window.__scene && window.__scene.ready === true", timeout=a.wait * 1000)
            report["ready"] = True
        except Exception:
            report["console_errors"].append(f"window.__scene.ready was not true after {a.wait}s")
        pg.wait_for_timeout(1500)
        pg.screenshot(path=str(out / "default.png"))
        for i in (1, 2, 3):  # same view, 1.5 s apart, for the motion checks
            pg.wait_for_timeout(1500)
            pg.screenshot(path=str(out / f"motion_{i}.png"))
        report["ui_text"] = pg.evaluate(UI_JS)
        if report["ready"]:
            report["fps_estimate"] = pg.evaluate(FPS_JS)
            for name in ["left", "right", "high", "low", "far"]:
                report["orbit_limits"] = pg.evaluate(ORBIT_JS, [name])
                pg.wait_for_timeout(400)
                pg.screenshot(path=str(out / f"orbit_{name}.png"))
        for fname, html, vw in [("overlay.png", COMPARE.format(w=W, h=H, a=f"/{rel}/default.png", b="/reference/photo.png", op=0.5), W),
                                ("side_by_side.png", SIDE.format(w=W // 2, h=H // 2, a="/reference/photo.png", b=f"/{rel}/default.png"), W)]:
            (out / "_cmp.html").write_text(html)
            c = b.new_page(viewport={"width": vw, "height": H if fname == "overlay.png" else H // 2})
            c.goto(f"{base}/{rel}/_cmp.html"); c.wait_for_load_state("networkidle")
            c.screenshot(path=str(out / fname)); c.close()
        (out / "_cmp.html").unlink()
        b.close()
    srv.shutdown()
    (out / "report.json").write_text(json.dumps(report, indent=1))
    latest = ROOT / "out" / "latest"
    shutil.rmtree(latest, ignore_errors=True)
    shutil.copytree(out, latest)
    lim = report.get("orbit_limits") or {}
    print(f"saved {rel}/  ready={report['ready']}  errors={len(report['console_errors'])}  "
          f"fps~{report.get('fps_estimate')}  ui_text={report.get('ui_text')}  pan={lim.get('pan')}")
    sys.exit(0 if report["ready"] and not report["console_errors"] else 1)


if __name__ == "__main__":
    main()
