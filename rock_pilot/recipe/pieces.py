#!/usr/bin/env python3
"""Turn objects in scene.json["generate"] into prepared GLB meshes."""

import argparse
import base64
import concurrent.futures
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
FAL_ENDPOINT = "https://queue.fal.run/hunyuan-3d/v3.6/image-to-3d"
DEFAULT_BLENDER_PY = "/tmp/claude-0/s/987796648373/scratchpad/bl/bin/python"

COST_CUTOUT = 0.14
COST_MESH = 1.40
MAX_WORKERS = 4
MAX_RETRIES = 3
FAL_POLL_INTERVAL = 10
FAL_TIMEOUT = 1200

TAIL_COMMON = (
    " Show it as ONE single isolated object from the exact same viewpoint as the "
    "photograph, complete with any hidden or cropped parts reconstructed naturally "
    "and resting on a natural base, centred with a white margin on every side and "
    "filling about 75 percent of a square frame. Soft neutral shadowless overcast "
    "light with no coloured light, no hard shadows, no fog or haze. Remove everything "
    "else. Pure white background, no shadow, no text."
)

TAIL_BY_KIND = {
    "rock": (
        TAIL_COMMON
        + " Keep its real colour, fine grain, weathering, cracks and joints sharp."
    ),
    "tree": (
        TAIL_COMMON
        + " Show the whole tree from the ground to the tip, full trunk and all branches, "
        "crisp needles, natural green, and no neighbouring trees."
    ),
}

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def png_data_uri(path: Path) -> str:
    if path.suffix.lower() == ".png":
        raw = path.read_bytes()
    else:
        buf = io.BytesIO()
        with Image.open(path) as im:
            im.convert("RGB").save(buf, format="PNG")
        raw = buf.getvalue()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def make_cutout(photo_uri: str, desc: str, kind: str, out_path: Path) -> None:
    tail = TAIL_BY_KIND.get(kind, TAIL_BY_KIND["rock"])
    prompt = (
        "From this photograph, make a clean reference picture for a 3D modeller of ONLY "
        + desc
        + tail
    )
    body = {
        "model": "google/gemini-3-pro-image",
        "modalities": ["image", "text"],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": photo_uri}},
                ],
            }
        ],
    }
    payload = json.dumps(body).encode("utf-8")
    headers = {
        "Authorization": "Bearer sk-or-v1-proxy",
        "Content-Type": "application/json",
    }

    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(OPENROUTER_URL, data=payload, headers=headers)
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            images = data["choices"][0]["message"].get("images") or []
            if not images:
                raise RuntimeError("No image returned in response")
            img_url = images[0]["image_url"]["url"]
            if "," not in img_url:
                raise RuntimeError("Unexpected image_url format")
            img_bytes = base64.b64decode(img_url.split(",", 1)[1])
            tmp_path = out_path.with_suffix(".tmp.png")
            with Image.open(io.BytesIO(img_bytes)) as im:
                im.convert("RGB").save(tmp_path, format="PNG")
            os.replace(tmp_path, out_path)
            return
        except Exception as exc:
            last_err = exc
            if attempt < MAX_RETRIES:
                time.sleep(2 * attempt)
    raise RuntimeError(f"cutout failed after {MAX_RETRIES} attempts: {last_err}")


def _fal_request(url: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Key dummy",
    }
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"HTTP {exc.code}: {err_body}") from exc


def make_mesh(cutout_path: Path, faces: int, out_path: Path) -> None:
    body = {
        "image_url": png_data_uri(cutout_path),
        "generate_type": "Normal",
        "enable_pbr": True,
        "face_count": int(faces),
        "texture_resolution": "4k",
        "texture_format": "jpeg",
        "bake_lighting": False,
    }

    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            q = _fal_request(FAL_ENDPOINT, body)
            if "status_url" not in q or "response_url" not in q:
                raise RuntimeError(f"Unexpected queue response: {str(q)[:200]}")

            t0 = time.time()
            status = None
            while time.time() - t0 < FAL_TIMEOUT:
                st = _fal_request(q["status_url"])
                status = st.get("status")
                if status not in ("IN_QUEUE", "IN_PROGRESS"):
                    break
                time.sleep(FAL_POLL_INTERVAL)
            else:
                raise RuntimeError(f"Timed out after {FAL_TIMEOUT}s (last status: {status})")

            res = _fal_request(q["response_url"])
            model_glb = res.get("model_glb")
            if not isinstance(model_glb, dict) or not model_glb.get("url"):
                detail = res.get("detail") or res.get("error") or str(res)[:200]
                raise RuntimeError(f"Missing model_glb ({status}): {detail}")

            tmp_path = out_path.with_suffix(".tmp.glb")
            urllib.request.urlretrieve(model_glb["url"], tmp_path)
            os.replace(tmp_path, out_path)
            return
        except Exception as exc:
            last_err = exc
            if attempt < MAX_RETRIES:
                time.sleep(5 * attempt)
    raise RuntimeError(f"mesh failed after {MAX_RETRIES} attempts: {last_err}")


def make_prepared(
    blender_py: str,
    prep_script: Path,
    raw_path: Path,
    mesh_path: Path,
    tris: int,
    target_rgb: list[float] | None,
    kind: str,
) -> None:
    if target_rgb and len(target_rgb) == 3:
        rgb_args = [str(target_rgb[0]), str(target_rgb[1]), str(target_rgb[2])]
    else:
        rgb_args = ["-", "-", "-"]

    cmd = [
        blender_py,
        str(prep_script),
        str(raw_path),
        str(mesh_path),
        str(int(tris)),
        *rgb_args,
        str(kind),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        tail = err[-1] if err else f"exit code {proc.returncode}"
        raise RuntimeError(f"prep failed: {tail}")


def process_piece(
    entry: dict,
    scene_dir: Path,
    photo_uri: str,
    blender_py: str,
    prep_script: Path,
    force: bool,
) -> dict:
    name = entry["name"]
    kind = entry.get("kind", "rock")
    desc = entry["desc"]
    faces = entry.get("faces", 400000)
    tris = entry.get("tris", 150000)
    target_rgb = entry.get("target_rgb")

    cutout_path = scene_dir / "cutouts" / f"{name}.png"
    raw_path = scene_dir / "raw" / f"{name}.glb"
    mesh_path = scene_dir / "meshes" / f"{name}.glb"

    result = {
        "name": name,
        "cutout": "skipped",
        "mesh": "skipped",
        "prepared": "skipped",
        "cutout_made": False,
        "mesh_made": False,
        "failed": False,
    }

    # Step 1: Cutout
    if force or not cutout_path.exists():
        t0 = time.time()
        try:
            make_cutout(photo_uri, desc, kind, cutout_path)
            elapsed = time.time() - t0
            result["cutout"] = "ok"
            result["cutout_made"] = True
            log(f"[{name}] cutout ok ({elapsed:.1f}s)")
        except Exception as exc:
            elapsed = time.time() - t0
            result["cutout"] = str(exc)
            result["mesh"] = "-"
            result["prepared"] = "-"
            result["failed"] = True
            log(f"[{name}] cutout FAILED ({elapsed:.1f}s): {exc}")
            return result
    else:
        result["cutout"] = "ok"
        log(f"[{name}] cutout skipped (exists, 0.0s)")

    # Step 2: Mesh
    if force or not raw_path.exists():
        t0 = time.time()
        try:
            make_mesh(cutout_path, faces, raw_path)
            elapsed = time.time() - t0
            result["mesh"] = "ok"
            result["mesh_made"] = True
            log(f"[{name}] mesh ok ({elapsed:.1f}s)")
        except Exception as exc:
            elapsed = time.time() - t0
            result["mesh"] = str(exc)
            result["prepared"] = "-"
            result["failed"] = True
            log(f"[{name}] mesh FAILED ({elapsed:.1f}s): {exc}")
            return result
    else:
        result["mesh"] = "ok"
        log(f"[{name}] mesh skipped (exists, 0.0s)")

    # Step 3: Prepare
    if force or not mesh_path.exists():
        t0 = time.time()
        try:
            make_prepared(blender_py, prep_script, raw_path, mesh_path, tris, target_rgb, kind)
            elapsed = time.time() - t0
            result["prepared"] = "ok"
            log(f"[{name}] prepared ok ({elapsed:.1f}s)")
        except Exception as exc:
            elapsed = time.time() - t0
            result["prepared"] = str(exc)
            result["failed"] = True
            log(f"[{name}] prepared FAILED ({elapsed:.1f}s): {exc}")
            return result
    else:
        result["prepared"] = "ok"
        log(f"[{name}] prepared skipped (exists, 0.0s)")

    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate cutouts, 3D meshes, and prepared GLBs for a scene."
    )
    parser.add_argument("scene_folder", type=Path, help="Path to scene folder containing scene.json")
    parser.add_argument("--only", nargs="+", default=None, help="Only process these piece names")
    parser.add_argument("--force", action="store_true", help="Regenerate even if output exists")
    args = parser.parse_args()

    scene_dir = args.scene_folder.resolve()
    scene_json = scene_dir / "scene.json"
    if not scene_json.is_file():
        print(f"Error: {scene_json} not found", file=sys.stderr)
        return 1

    scene = json.loads(scene_json.read_text(encoding="utf-8"))
    entries = scene.get("generate") or []
    if args.only:
        wanted = set(args.only)
        entries = [e for e in entries if e.get("name") in wanted]
        missing = wanted - {e.get("name") for e in entries}
        if missing:
            print(f"Error: unknown piece(s) in --only: {', '.join(sorted(missing))}", file=sys.stderr)
            return 1

    if not entries:
        print("No pieces to generate.")
        return 0

    photo_path = scene_dir / scene["photo"]
    if not photo_path.is_file():
        print(f"Error: photo not found: {photo_path}", file=sys.stderr)
        return 1

    for sub in ("cutouts", "raw", "meshes"):
        (scene_dir / sub).mkdir(parents=True, exist_ok=True)

    photo_uri = png_data_uri(photo_path)
    blender_py = os.environ.get("BLENDER_PY", DEFAULT_BLENDER_PY)
    prep_script = Path(__file__).resolve().parent / "prep.py"

    results_by_name: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        future_map = {
            pool.submit(
                process_piece,
                entry,
                scene_dir,
                photo_uri,
                blender_py,
                prep_script,
                args.force,
            ): entry["name"]
            for entry in entries
        }
        for fut in concurrent.futures.as_completed(future_map):
            res = fut.result()
            results_by_name[res["name"]] = res

    ordered = [results_by_name[e["name"]] for e in entries]

    # Print summary table
    name_w = max(4, *(len(r["name"]) for r in ordered))
    cut_w = max(6, *(len(r["cutout"]) for r in ordered))
    mesh_w = max(4, *(len(r["mesh"]) for r in ordered))
    prep_w = max(8, *(len(r["prepared"]) for r in ordered))

    print()
    header = f"{'name':<{name_w}}  {'cutout':<{cut_w}}  {'mesh':<{mesh_w}}  {'prepared':<{prep_w}}"
    print(header)
    print("-" * len(header))
    for r in ordered:
        print(
            f"{r['name']:<{name_w}}  {r['cutout']:<{cut_w}}  "
            f"{r['mesh']:<{mesh_w}}  {r['prepared']:<{prep_w}}"
        )

    n_cutouts = sum(1 for r in ordered if r["cutout_made"])
    n_meshes = sum(1 for r in ordered if r["mesh_made"])
    cost_cutouts = n_cutouts * COST_CUTOUT
    cost_meshes = n_meshes * COST_MESH
    total_cost = cost_cutouts + cost_meshes
    print(
        f"\nList-price cost: {n_cutouts} cutout(s) (${cost_cutouts:.2f}) + "
        f"{n_meshes} mesh(es) (${cost_meshes:.2f}) = ${total_cost:.2f}"
    )

    return 1 if any(r["failed"] for r in ordered) else 0


if __name__ == "__main__":
    sys.exit(main())
