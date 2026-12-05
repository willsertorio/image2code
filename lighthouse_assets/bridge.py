"""Blender bridge for the studio page.

Start it once with Blender, with no window:

    blender --background --python bridge.py

(macOS: /Applications/Blender.app/Contents/MacOS/Blender --background --python bridge.py)
(Windows: "C:\\Program Files\\Blender Foundation\\Blender 4.x\\blender.exe" --background --python bridge.py)

It prints an address and a token. Paste both into the studio page's Settings. The page then sends the Blender scripts
Neon wrote; this runs them in an empty Blender scene, renders the check views and sends the pictures and any exported
files back. It listens on this computer only (127.0.0.1) and refuses requests without the token, because whoever can
reach it can run Python here. Stop it with Ctrl+C.

Work folder: ./bridge_work next to this file (inputs, scripts, renders, exports of the last run, and scene.blend:
the scene as the last run built it, which you can open in Blender).
"""
import base64, contextlib, io, json, os, pathlib, secrets, sys, time, traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

import bpy

PORT = int(os.environ.get("BRIDGE_PORT", "8765"))
WORK = pathlib.Path(__file__).resolve().parent / "bridge_work"
TOKEN_FILE = WORK / "token.txt"          # the token is kept between starts, so the page's Settings stay valid
WORK.mkdir(parents=True, exist_ok=True)
TOKEN = os.environ.get("BRIDGE_TOKEN") or (TOKEN_FILE.read_text().strip() if TOKEN_FILE.exists() else "") or secrets.token_urlsafe(9)
TOKEN_FILE.write_text(TOKEN)
CAMS = ["PhotoCam", "OrbitLeftCam", "OrbitRightCam", "HighCam"]
SAFE = lambda rel: ".." not in pathlib.PurePosixPath(rel).parts and not rel.startswith("/")


def clear(d):
    d.mkdir(parents=True, exist_ok=True)
    for p in sorted(d.rglob("*"), reverse=True):
        p.unlink() if p.is_file() else p.rmdir()


def run_job(job):
    t0 = time.time()
    res = {"ok": False, "log": "", "renders": {}, "exports": {}, "blender": bpy.app.version_string, "cameras": [], "stats": {}}
    for sub in ("scripts", "renders", "export"):
        clear(WORK / sub)
    for rel, b64 in (job.get("inputs") or {}).items():
        if SAFE(rel):
            p = WORK / "inputs" / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(base64.b64decode(b64))
    for rel, code in (job.get("files") or {}).items():
        if SAFE(rel):
            p = WORK / "scripts" / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(code, encoding="utf-8")
    for k, v in (job.get("env") or {}).items():                    # extra settings for the scripts, names starting with LH_ only
        if k.startswith("LH_"):
            os.environ[k] = str(v)
    os.environ["LH_INPUTS"] = str(WORK / "inputs"); os.environ["LH_EXPORT"] = str(WORK / "export"); os.environ["LH_WORK"] = str(WORK)
    buf = io.StringIO()
    sdir = str(WORK / "scripts" / "blender")
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            sys.path.insert(0, sdir)
            for m in [k for k, v in sys.modules.items() if getattr(v, "__file__", None) and str(getattr(v, "__file__")).startswith(sdir)]:
                del sys.modules[m]                                   # helper modules are re-imported fresh each run
            def run(name):
                f = WORK / "scripts" / "blender" / name
                if f.exists():
                    print(f"--- running blender/{name}")
                    exec(compile(f.read_text(encoding="utf-8"), str(f), "exec"), {"__name__": "__main__", "__file__": str(f)})
            names = job.get("run") or ["build.py", "export.py"]
            run(names[0])                                            # the scene is built and rendered first; later scripts (bake, export) run after the renders
            sc = bpy.context.scene
            w, h = job.get("size") or [1280, 720]
            sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
            sc.render.image_settings.file_format = "JPEG"; sc.render.image_settings.quality = 90
            if sc.render.engine == "CYCLES" and job.get("max_samples"):
                sc.cycles.samples = min(sc.cycles.samples, int(job["max_samples"]))
            for cam in CAMS:
                ob = bpy.data.objects.get(cam)
                if not ob or ob.type != "CAMERA":
                    continue
                sc.camera = ob; out = WORK / "renders" / f"{cam}.jpg"; sc.render.filepath = str(out)
                print(f"--- rendering {cam} with {sc.render.engine}")
                bpy.ops.render.render(write_still=True)
                res["renders"][cam] = "data:image/jpeg;base64," + base64.b64encode(out.read_bytes()).decode(); res["cameras"].append(cam)
            res["stats"] = {"objects": len(bpy.data.objects), "meshes": len(bpy.data.meshes), "engine": sc.render.engine,
                            "triangles": int(sum(len(o.data.loop_triangles) or sum(len(p.vertices) - 2 for p in o.data.polygons) for o in bpy.data.objects if o.type == "MESH"))}
            try:                                                     # the scene as built, to open in Blender and look around
                for im in bpy.data.images:
                    if im.filepath and not im.packed_file and im.source == "FILE":
                        im.pack()
                bpy.ops.wm.save_as_mainfile(filepath=str(WORK / "scene.blend"), check_existing=False)
            except Exception as e:
                print("could not save scene.blend:", e)
            for name in names[1:]:
                run(name)
            if not res["cameras"]:
                print("ERROR: no camera object named PhotoCam in the scene, nothing was rendered")
        res["ok"] = bool(res["cameras"])
    except BaseException as e:                                     # a script error must not stop the bridge
        if isinstance(e, KeyboardInterrupt):
            raise
        buf.write("\nERROR:\n" + traceback.format_exc())
    finally:
        if sdir in sys.path:
            sys.path.remove(sdir)
    for p in sorted((WORK / "export").rglob("*")):
        if p.is_file() and p.stat().st_size < 150e6:
            res["exports"][str(p.relative_to(WORK / "export")).replace(os.sep, "/")] = base64.b64encode(p.read_bytes()).decode()
    log = buf.getvalue()
    res["log"] = log if len(log) < 9000 else log[:2500] + "\n… (cut) …\n" + log[-6000:]
    res["seconds"] = round(time.time() - t0, 1)
    return res


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        for k, v in (("Content-Type", "application/json"), ("Content-Length", str(len(body))), ("Access-Control-Allow-Origin", "*"),
                     ("Access-Control-Allow-Headers", "content-type, x-token"), ("Access-Control-Allow-Private-Network", "true")):
            self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)

    def do_OPTIONS(self):
        self._send(204, {})

    def _auth(self):
        if secrets.compare_digest(self.headers.get("X-Token") or "", TOKEN):
            return True
        self._send(403, {"error": "wrong or missing token"}); return False

    def do_GET(self):
        if self._auth():
            self._send(200, {"ok": True, "blender": bpy.app.version_string, "work": str(WORK)})

    def do_POST(self):
        if not self._auth():
            return
        try:
            job = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            print(f"[bridge] job: {len(job.get('files') or {})} script(s), run {job.get('run')}", flush=True)
            res = run_job(job)
            print(f"[bridge] done in {res['seconds']} s, ok={res['ok']}, renders={res['cameras']}, exports={list(res['exports'])}", flush=True)
            self._send(200, res)
        except Exception:
            self._send(500, {"error": traceback.format_exc()})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    srv = HTTPServer(("127.0.0.1", PORT), H)
    print(f"\n[bridge] Blender {bpy.app.version_string} is listening.\n[bridge] Address: http://127.0.0.1:{PORT}\n[bridge] Token:   {TOKEN}\n[bridge] Paste both into the studio page's Settings. Ctrl+C stops it.\n", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("[bridge] stopped")
