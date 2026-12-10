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
MAX_CUTOUT_EDGE_RETRIES = 2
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
        " Show it WHOLE as a free-standing mass, like a scale model standing on a white "
        "table, seen from the exact same viewpoint as the photograph: its flanks continue "
        "down and outward on every side as natural slopes to a base, and any parts hidden "
        "by other objects or cut by the photograph's frame are reconstructed naturally. "
        "Zoom out so the whole object occupies about 65 percent of the frame width, "
        "centred with pure white on the left, right, top AND bottom edges; no part may "
        "touch any frame edge. Soft neutral shadowless overcast light with no coloured "
        "light, no hard shadows, no fog or haze. Remove everything else. Pure white "
        "background, no shadow, no text. Keep its real colour, fine grain, weathering, "
        "cracks and joints sharp."
    ),
    "tree": (
        TAIL_COMMON
        + " Show the whole tree from the ground to the tip, full trunk and all branches, "
        "crisp needles, natural green, and no neighbouring trees."
    ),
    "tree_card": (
        TAIL_COMMON
        + " Show the whole tree from the ground to the tip, full trunk and all branches, "
        "crisp needles, natural green, and no neighbouring trees. "
        "No ground, no soil, no grass, no base disc: the trunk simply ends at the bottom. "
        "Dense complete foliage, strictly side view at eye level, perfectly uniform pure "
        "white (#FFFFFF) background."
    ),
    "building": (
        " Show the complete building alone, standing on nothing (no rock, no ground, "
        "no base), with every wall, roof, window, door and railing kept exactly in its "
        "true colours. Same viewpoint as the photograph but with verticals straight, "
        "centred with a white margin on every side and filling about 75 percent of a "
        "square frame. Soft neutral shadowless overcast light with no coloured light, "
        "no hard shadows, no fog or haze. Remove everything else. Pure white background, "
        "no shadow, no text."
    ),
    "person": (
        " Show the people exactly as in the photograph (same clothes and pose), full "
        "body from head to feet, standing on nothing (no rock, no ground, no base), "
        "enlarged to fill 75 percent of the frame height and centred with a white margin "
        "on every side. Soft neutral shadowless overcast light with no coloured light, "
        "no hard shadows, no fog or haze. Remove everything else. Pure white background, "
        "no shadow, no text."
    ),
}

CUTOUT_ZOOM_RETRY_HINT = (
    " The previous attempt was cut off by the frame; zoom out further so the whole "
    "object fits with a wide white margin on all four sides."
)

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


def is_cutout_cropped(cutout_path: Path) -> bool:
    with Image.open(cutout_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        bw = min(6, w)
        bh = min(6, h)

        def non_white_frac(box: tuple[int, int, int, int]) -> float:
            pixels = list(rgb.crop(box).getdata())
            if not pixels:
                return 0.0
            non_white = sum(1 for r, g, b in pixels if r < 240 or g < 240 or b < 240)
            return non_white / len(pixels)

        left_frac = non_white_frac((0, 0, bw, h))
        right_frac = non_white_frac((w - bw, 0, w, h))
        top_frac = non_white_frac((0, 0, w, bh))
        bottom_frac = non_white_frac((0, h - bh, w, h))
        return left_frac > 0.02 or right_frac > 0.02 or top_frac > 0.02 or bottom_frac > 0.25


def make_cutout(
    photo_uri: str,
    desc: str,
    kind: str,
    out_path: Path,
    source: str = "photo",
    extra_prompt: str = "",
) -> None:
    tail = TAIL_BY_KIND.get(kind, TAIL_BY_KIND["rock"])
    if source == "invented":
        prompt = (
            "Use this photograph as a style reference ONLY. Paint a NEW object that is "
            "NOT in the photograph: "
            + desc
            + ", of the same place (same rock, snow, vegetation, building materials, "
            "season, weather)."
            + tail
        )
    else:
        prompt = (
            "From this photograph, make a clean reference picture for a 3D modeller of ONLY "
            + desc
            + tail
        )
    if extra_prompt:
        prompt += extra_prompt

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


def make_ground_tex(photo_uri: str, desc: str, out_path: Path) -> None:
    prompt = (
        "Using this photograph as a reference for colour, plant type, density and "
        "texture, paint a seamless, tileable, straight-down top-view picture (like an "
        "aerial orthophoto from 30 m) of this ground cover: "
        + desc
        + ". Fill the whole square frame edge to edge with the ground cover. Even flat "
        "light, no horizon, no sky, no objects, no shadows of tall objects, no borders, "
        "no text."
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
            tmp_path = out_path.with_suffix(".tmp.jpg")
            with Image.open(io.BytesIO(img_bytes)) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                side = min(w, h)
                left = (w - side) // 2
                top = (h - side) // 2
                sq = rgb.crop((left, top, left + side, top + side))
                sq = sq.resize((1024, 1024), Image.Resampling.LANCZOS)
                sq.save(tmp_path, format="JPEG", quality=90)
            os.replace(tmp_path, out_path)
            return
        except Exception as exc:
            last_err = exc
            if attempt < MAX_RETRIES:
                time.sleep(2 * attempt)
    raise RuntimeError(f"ground_tex failed after {MAX_RETRIES} attempts: {last_err}")


def make_tree_card(cutout_path: Path, out_path: Path) -> None:
    with Image.open(cutout_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        try:
            import numpy as np

            arr = np.asarray(rgb, dtype=np.float32)
            min_c = arr.min(axis=2)
            alpha = np.clip((255.0 - min_c) / 40.0, 0.0, 1.0)

            mask_unpre = alpha > 0.05
            a_safe = np.where(mask_unpre, alpha, 1.0)[..., None]
            unpre = (arr - 255.0 * (1.0 - a_safe)) / a_safe
            out_rgb = np.where(mask_unpre[..., None], np.clip(unpre, 0.0, 255.0), arr)

            alpha = np.where(alpha < 0.08, 0.0, alpha)

            ys, xs = np.where(alpha > 0.1)
            if ys.size == 0:
                raise RuntimeError("Empty tree card after alpha thresholding")
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1

            rgba = np.empty((y1 - y0, x1 - x0, 4), dtype=np.uint8)
            rgba[..., :3] = np.round(out_rgb[y0:y1, x0:x1]).astype(np.uint8)
            rgba[..., 3] = np.round(alpha[y0:y1, x0:x1] * 255.0).astype(np.uint8)
            card = Image.fromarray(rgba, mode="RGBA")
        except ImportError:
            pixels = list(rgb.getdata())
            rgba_data = []
            x0, y0, x1, y1 = w, h, -1, -1
            for idx, (r, g, b) in enumerate(pixels):
                a = (255.0 - min(r, g, b)) / 40.0
                if a < 0.0:
                    a = 0.0
                elif a > 1.0:
                    a = 1.0
                if a > 0.05:
                    r_out = int(round(max(0.0, min(255.0, (r - 255.0 * (1.0 - a)) / a))))
                    g_out = int(round(max(0.0, min(255.0, (g - 255.0 * (1.0 - a)) / a))))
                    b_out = int(round(max(0.0, min(255.0, (b - 255.0 * (1.0 - a)) / a))))
                else:
                    r_out, g_out, b_out = r, g, b
                if a < 0.08:
                    a = 0.0
                if a > 0.1:
                    y, x = divmod(idx, w)
                    if x < x0:
                        x0 = x
                    if x > x1:
                        x1 = x
                    if y < y0:
                        y0 = y
                    if y > y1:
                        y1 = y
                rgba_data.append((r_out, g_out, b_out, int(round(a * 255.0))))
            if x1 < 0:
                raise RuntimeError("Empty tree card after alpha thresholding")
            full = Image.new("RGBA", (w, h))
            full.putdata(rgba_data)
            card = full.crop((x0, y0, x1 + 1, y1 + 1))

    cw, ch = card.size
    new_h = 1024
    new_w = max(1, int(round(cw * new_h / ch)))
    card = card.resize((new_w, new_h), Image.Resampling.LANCZOS)
    tmp_path = out_path.with_suffix(".tmp.png")
    card.save(tmp_path, format="PNG")
    os.replace(tmp_path, out_path)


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
    max_tex_px: int | None = None,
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
    if max_tex_px is not None:
        cmd.append(str(int(max_tex_px)))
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
    source = entry.get("source", "photo")
    desc = entry["desc"]
    faces = entry.get("faces", 400000)
    tris = entry.get("tris", 150000)
    target_rgb = None if kind in ("building", "person") else entry.get("target_rgb")

    cutout_path = scene_dir / "cutouts" / f"{name}.png"
    raw_path = scene_dir / "raw" / f"{name}.glb"
    mesh_path = scene_dir / "meshes" / f"{name}.glb"
    far_path = scene_dir / "meshes" / f"{name}_far.glb"
    card_path = scene_dir / "meshes" / f"{name}.png"
    ground_tex_path = scene_dir / "meshes" / f"{name}.jpg"

    result = {
        "name": name,
        "kind": kind,
        "cutout": "skipped",
        "mesh": "skipped",
        "prepared": "skipped",
        "far": "skipped",
        "cutout_made": False,
        "cutout_attempts": 0,
        "cutout_cropped": False,
        "mesh_made": False,
        "prepared_made": False,
        "far_made": False,
        "cutout_s": 0.0,
        "mesh_s": 0.0,
        "prepared_s": 0.0,
        "far_s": 0.0,
        "failed": False,
    }

    if kind == "ground_tex":
        result["mesh"] = "-"
        result["prepared"] = "-"
        result["far"] = "-"
        if force or not ground_tex_path.exists():
            t0 = time.time()
            try:
                make_ground_tex(photo_uri, desc, ground_tex_path)
                elapsed = time.time() - t0
                result["cutout"] = "ok"
                result["cutout_made"] = True
                result["cutout_attempts"] = 1
                result["cutout_s"] = elapsed
                log(f"[{name}] ground_tex ok ({elapsed:.1f}s)")
            except Exception as exc:
                elapsed = time.time() - t0
                result["cutout"] = str(exc)
                result["cutout_s"] = elapsed
                result["failed"] = True
                log(f"[{name}] ground_tex FAILED ({elapsed:.1f}s): {exc}")
                return result
        else:
            result["cutout"] = "ok"
            log(f"[{name}] ground_tex skipped (exists, 0.0s)")
        return result

    # Step 1: Cutout
    if force or not cutout_path.exists():
        t0 = time.time()
        max_tries = 1 if kind == "tree_card" else (1 + MAX_CUTOUT_EDGE_RETRIES)
        try:
            cropped = False
            for attempt in range(1, max_tries + 1):
                extra = CUTOUT_ZOOM_RETRY_HINT if attempt > 1 else ""
                make_cutout(photo_uri, desc, kind, cutout_path, source=source, extra_prompt=extra)
                result["cutout_attempts"] += 1
                if kind == "tree_card":
                    cropped = False
                    break
                cropped = is_cutout_cropped(cutout_path)
                if not cropped:
                    break
                if attempt < max_tries:
                    log(f"[{name}] cutout cropped (attempt {attempt}/{max_tries}), retrying zoomed out")
            elapsed = time.time() - t0
            result["cutout"] = "ok"
            result["cutout_made"] = True
            result["cutout_cropped"] = cropped
            result["cutout_s"] = elapsed
            status_note = ", cropped" if cropped else ""
            log(f"[{name}] cutout ok ({result['cutout_attempts']} attempt(s){status_note}, {elapsed:.1f}s)")
        except Exception as exc:
            elapsed = time.time() - t0
            result["cutout"] = str(exc)
            result["cutout_s"] = elapsed
            result["mesh"] = "-"
            result["prepared"] = "-"
            result["far"] = "-"
            result["failed"] = True
            log(f"[{name}] cutout FAILED ({elapsed:.1f}s): {exc}")
            return result
    else:
        result["cutout"] = "ok"
        result["cutout_cropped"] = False if kind == "tree_card" else is_cutout_cropped(cutout_path)
        log(f"[{name}] cutout skipped (exists, 0.0s)")

    if kind == "tree_card":
        result["mesh"] = "-"
        result["far"] = "-"
        if force or not card_path.exists():
            t0 = time.time()
            try:
                make_tree_card(cutout_path, card_path)
                elapsed = time.time() - t0
                result["prepared"] = "ok"
                result["prepared_made"] = True
                result["prepared_s"] = elapsed
                log(f"[{name}] card ok ({elapsed:.1f}s)")
            except Exception as exc:
                elapsed = time.time() - t0
                result["prepared"] = str(exc)
                result["prepared_s"] = elapsed
                result["failed"] = True
                log(f"[{name}] card FAILED ({elapsed:.1f}s): {exc}")
                return result
        else:
            result["prepared"] = "ok"
            log(f"[{name}] card skipped (exists, 0.0s)")
        return result

    # Step 2: Mesh
    if force or not raw_path.exists():
        t0 = time.time()
        try:
            make_mesh(cutout_path, faces, raw_path)
            elapsed = time.time() - t0
            result["mesh"] = "ok"
            result["mesh_made"] = True
            result["mesh_s"] = elapsed
            log(f"[{name}] mesh ok ({elapsed:.1f}s)")
        except Exception as exc:
            elapsed = time.time() - t0
            result["mesh"] = str(exc)
            result["mesh_s"] = elapsed
            result["prepared"] = "-"
            result["far"] = "-"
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
            result["prepared_made"] = True
            result["prepared_s"] = elapsed
            log(f"[{name}] prepared ok ({elapsed:.1f}s)")
        except Exception as exc:
            elapsed = time.time() - t0
            result["prepared"] = str(exc)
            result["prepared_s"] = elapsed
            result["far"] = "-"
            result["failed"] = True
            log(f"[{name}] prepared FAILED ({elapsed:.1f}s): {exc}")
            return result
    else:
        result["prepared"] = "ok"
        log(f"[{name}] prepared skipped (exists, 0.0s)")

    # Step 4: Far copy
    far_up_to_date = (
        not force
        and far_path.exists()
        and raw_path.exists()
        and far_path.stat().st_mtime >= raw_path.stat().st_mtime
    )
    if not far_up_to_date:
        t0 = time.time()
        far_tris = max(3000, int(tris) // 12)
        try:
            make_prepared(
                blender_py,
                prep_script,
                raw_path,
                far_path,
                far_tris,
                target_rgb,
                kind,
                max_tex_px=512,
            )
            elapsed = time.time() - t0
            result["far"] = "ok"
            result["far_made"] = True
            result["far_s"] = elapsed
            log(f"[{name}] far ok ({elapsed:.1f}s)")
        except Exception as exc:
            elapsed = time.time() - t0
            result["far"] = str(exc)
            result["far_s"] = elapsed
            result["failed"] = True
            log(f"[{name}] far FAILED ({elapsed:.1f}s): {exc}")
            return result
    else:
        result["far"] = "ok"
        log(f"[{name}] far skipped (exists, 0.0s)")

    return result


def write_run_report(scene_dir: Path, ordered: list[dict]) -> Path:
    out_dir = scene_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "pieces_run.json"

    pieces = []
    total_seconds = 0.0
    total_cost = 0.0
    n_cutouts = 0
    n_meshes = 0
    n_prepared = 0
    n_far = 0

    for r in ordered:
        c_cost = COST_CUTOUT * r["cutout_attempts"]
        m_cost = COST_MESH if r["mesh_made"] else 0.0
        p_cost = 0.0
        f_cost = 0.0
        piece_seconds = r["cutout_s"] + r["mesh_s"] + r["prepared_s"] + r["far_s"]
        piece_cost = c_cost + m_cost + p_cost + f_cost

        total_seconds += piece_seconds
        total_cost += piece_cost
        n_cutouts += r["cutout_attempts"]
        if r["mesh_made"]:
            n_meshes += 1
        if r["prepared_made"]:
            n_prepared += 1
        if r["far_made"]:
            n_far += 1

        pieces.append(
            {
                "name": r["name"],
                "kind": r["kind"],
                "failed": r["failed"],
                "cutout_attempts": r["cutout_attempts"],
                "cutout_cropped": r["cutout_cropped"],
                "steps": {
                    "cutout": {
                        "status": r["cutout"],
                        "made": r["cutout_made"],
                        "seconds": round(r["cutout_s"], 2),
                        "cost_usd": round(c_cost, 2),
                    },
                    "mesh": {
                        "status": r["mesh"],
                        "made": r["mesh_made"],
                        "seconds": round(r["mesh_s"], 2),
                        "cost_usd": round(m_cost, 2),
                    },
                    "prepared": {
                        "status": r["prepared"],
                        "made": r["prepared_made"],
                        "seconds": round(r["prepared_s"], 2),
                        "cost_usd": round(p_cost, 2),
                    },
                    "far": {
                        "status": r["far"],
                        "made": r["far_made"],
                        "seconds": round(r["far_s"], 2),
                        "cost_usd": round(f_cost, 2),
                    },
                },
                "seconds": round(piece_seconds, 2),
                "cost_usd": round(piece_cost, 2),
            }
        )

    report = {
        "pieces": pieces,
        "totals": {
            "cutouts_made": n_cutouts,
            "meshes_made": n_meshes,
            "prepared_made": n_prepared,
            "far_made": n_far,
            "seconds": round(total_seconds, 2),
            "cost_usd": round(total_cost, 2),
        },
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report_path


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
        write_run_report(scene_dir, [])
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
    att_w = max(15, *(len(str(r["cutout_attempts"])) for r in ordered))
    crop_w = max(14, *(len(str(r["cutout_cropped"]).lower()) for r in ordered))
    mesh_w = max(4, *(len(r["mesh"]) for r in ordered))
    prep_w = max(8, *(len(r["prepared"]) for r in ordered))
    far_w = max(3, *(len(r["far"]) for r in ordered))

    print()
    header = (
        f"{'name':<{name_w}}  {'cutout':<{cut_w}}  {'cutout_attempts':<{att_w}}  "
        f"{'cutout_cropped':<{crop_w}}  {'mesh':<{mesh_w}}  {'prepared':<{prep_w}}  "
        f"{'far':<{far_w}}"
    )
    print(header)
    print("-" * len(header))
    for r in ordered:
        print(
            f"{r['name']:<{name_w}}  {r['cutout']:<{cut_w}}  "
            f"{str(r['cutout_attempts']):<{att_w}}  {str(r['cutout_cropped']).lower():<{crop_w}}  "
            f"{r['mesh']:<{mesh_w}}  {r['prepared']:<{prep_w}}  {r['far']:<{far_w}}"
        )

    n_cutouts = sum(r["cutout_attempts"] for r in ordered)
    n_meshes = sum(1 for r in ordered if r["mesh_made"])
    cost_cutouts = n_cutouts * COST_CUTOUT
    cost_meshes = n_meshes * COST_MESH
    total_cost = cost_cutouts + cost_meshes
    print(
        f"\nList-price cost: {n_cutouts} cutout(s) (${cost_cutouts:.2f}) + "
        f"{n_meshes} mesh(es) (${cost_meshes:.2f}) = ${total_cost:.2f}"
    )

    write_run_report(scene_dir, ordered)

    return 1 if any(r["failed"] for r in ordered) else 0


if __name__ == "__main__":
    sys.exit(main())
