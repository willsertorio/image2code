#!/usr/bin/env python3
"""Shared OpenRouter call for the director (Claude Opus) and the image model, logged like Neon's turns.
Harness plumbing only: no scene or asset code lives here."""
import base64, datetime, json, mimetypes, os, pathlib, threading, time, urllib.request, urllib.error
_LOCK = threading.Lock()

ROOT = pathlib.Path(__file__).resolve().parent.parent
API = "https://openrouter.ai/api/v1/chat/completions"
DIRECTOR = "anthropic/claude-opus-5.5"
STEER = "anthropic/claude-fable-5.2"
IMAGE = "google/gemini-3-pro-image"
IMAGE_LIST_PRICE = 0.14


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def data_uri(path):
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(pathlib.Path(path).read_bytes()).decode()


def next_turn():
    d = ROOT / "trajectory"
    nums = [int(p.stem.split("_")[1]) for p in d.glob("turn_*.json")]
    return (max(nums) + 1) if nums else 1


def call(model, text, images=(), system=None, max_tokens=8000, stage="", piece="", role="director", want_image=False, retries=3, extra=None):
    """Returns (reply_text, image_bytes_or_None, cost, turn_number)."""
    content = []
    for label, path in images:
        content.append({"type": "text", "text": f"Image: {label}"})
        content.append({"type": "image_url", "image_url": {"url": data_uri(path)}})
    content.append({"type": "text", "text": text})
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
    body = {"model": model, "messages": msgs, "max_tokens": max_tokens}
    if want_image:
        body["modalities"] = ["image", "text"]
        body.pop("max_tokens")
    if extra:
        body.update(extra)
    key = os.environ.get("OPENROUTER_API_KEY") or "sk-or-v1-proxy"
    started = now(); t0 = time.time(); err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(API, data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=900) as r:
                res = json.loads(r.read().decode())
            msg = (res.get("choices") or [{}])[0].get("message") or {}
            reply = msg.get("content") or ""
            if isinstance(reply, list):
                reply = "".join(p.get("text", "") for p in reply if isinstance(p, dict))
            img = None
            if want_image:
                ims = msg.get("images") or []
                if not ims:
                    raise RuntimeError("no image in reply")
                img = base64.b64decode(ims[0]["image_url"]["url"].split(",", 1)[1])
            elif not reply.strip():
                raise RuntimeError("empty reply")
            break
        except Exception as e:  # network or empty answer: retry
            err = e if not isinstance(e, urllib.error.HTTPError) else RuntimeError(f"HTTP {e.code}: {e.read().decode()[:300]}")
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"{model} failed after {retries} tries: {err}")
    usage = res.get("usage") or {}
    cost = usage.get("cost")
    if want_image and not cost:
        cost = IMAGE_LIST_PRICE
    with _LOCK:
        n = next_turn()
        log = {"n": n, "role": role, "stage": stage, "piece": piece, "started_at": started, "ended_at": now(), "seconds": round(time.time() - t0, 1),
               "model": model, "prompt": text, "attachments": [{"type": "image", "label": l, "file": str(p)} for l, p in images],
               "model_reply": reply, "usage": usage, "cost": cost}
        (ROOT / "trajectory" / f"turn_{n:03d}.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    return reply, img, cost or 0.0, n
