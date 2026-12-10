#!/usr/bin/env python3
"""Ask Gemini 4 Neon (through OpenRouter) to write or rewrite ONE scene file.

Standard library only. The key is read from the OPENROUTER_API_KEY environment variable.

  python3 harness/neon.py --file scene/src/rocks.js \
      --instruction turns/012.md \
      --images reference/photo.png out/latest/default.png \
      --context scene/src/main.js --stage html --piece rocks

Neon's reply must hold the complete new file in one fenced code block. If the reply is cut off
or has no code block, the file on disk is left untouched and the script exits with code 2.
Every call is logged to trajectory/turn_NNN.json (prompt, reply, usage, times).
"""
import argparse, base64, datetime, json, mimetypes, os, pathlib, re, sys, urllib.request, urllib.error

ROOT = pathlib.Path(__file__).resolve().parent.parent
API = "https://openrouter.ai/api/v1"
SUFFIX = "gemini-4-neon"


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def http(url, key, body=None, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None)
    req.add_header("Authorization", "Bearer " + key)
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        sys.exit(f"OpenRouter answered {e.code}: {e.read().decode()[:800]}")


def resolve_model(key, wanted):
    if wanted:
        return wanted
    ids = [m["id"] for m in http(API + "/models", key, timeout=60).get("data", [])]
    hits = [i for i in ids if i.endswith(SUFFIX)]
    if len(hits) != 1:
        sys.exit(f"Expected one model id ending in '{SUFFIX}', found {hits or 'none'}. Pass --model.")
    return hits[0]


def data_uri(path):
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(pathlib.Path(path).read_bytes()).decode()


def extract_file(reply):
    """Return the content of the single largest fenced block, or None."""
    blocks = re.findall(r"```[a-zA-Z0-9_+-]*[ \t]*\n(.*?)\n```", reply, flags=re.S)
    if not blocks:
        return None
    return max(blocks, key=len) + "\n"


def next_turn():
    d = ROOT / "trajectory"
    d.mkdir(exist_ok=True)
    nums = [int(p.stem.split("_")[1]) for p in d.glob("turn_*.json")]
    return (max(nums) + 1) if nums else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="scene file Neon writes (created if missing)")
    ap.add_argument("--instruction", required=True, help="text file with the Director's instruction")
    ap.add_argument("--images", nargs="*", default=[], help="images sent with the prompt, in order")
    ap.add_argument("--image-labels", nargs="*", default=[], help="one label per image (optional)")
    ap.add_argument("--context", nargs="*", default=[], help="other files Neon may read but not change")
    ap.add_argument("--stage", default="html")
    ap.add_argument("--piece", default="")
    ap.add_argument("--model", default=os.environ.get("NEON_MODEL", ""))
    ap.add_argument("--max-tokens", type=int, default=60000)
    ap.add_argument("--reasoning", default="", help="reasoning effort: low, medium or high (default: the model's own)")
    ap.add_argument("--turn", type=int, default=0, help="turn number (default: next free)")
    ap.add_argument("--system", default="", help="system prompt file (default harness/neon_system.md)")
    ap.add_argument("--edits", action="store_true", help="the model returns SEARCH/REPLACE blocks that are applied to the file (for files too long to rewrite whole)")
    ap.add_argument("--dry-run", action="store_true", help="build the request and print its size, send nothing")
    a = ap.parse_args()

    target = (ROOT / a.file) if not os.path.isabs(a.file) else pathlib.Path(a.file)
    instruction = pathlib.Path(a.instruction).read_text()
    system = pathlib.Path(a.system).read_text() if a.system else (ROOT / "harness" / "neon_system.md").read_text()
    if a.edits: system = (ROOT / "harness" / "neon_edits_system.md").read_text()
    current = target.read_text() if target.exists() else ""

    parts = [f"FILE TO WRITE: {a.file}\n"]
    for c in a.context:
        parts.append(f"READ-ONLY CONTEXT, {c}:\n```\n{pathlib.Path(c).read_text()}\n```\n")
    parts.append(f"CURRENT CONTENT of {a.file}:\n```\n{current}\n```\n" if current else f"{a.file} does not exist yet.\n")
    parts.append("INSTRUCTION:\n" + instruction)
    content = []
    for i, img in enumerate(a.images):
        label = a.image_labels[i] if i < len(a.image_labels) else pathlib.Path(img).name
        content.append({"type": "text", "text": f"Image {i + 1}: {label}"})
        content.append({"type": "image_url", "image_url": {"url": data_uri(img)}})
    content.append({"type": "text", "text": "\n".join(parts)})
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "max_tokens": a.max_tokens}

    if a.reasoning:
        body["reasoning"] = {"effort": a.reasoning}

    if a.dry_run:
        print(f"dry run: {len(json.dumps(body)) / 1e6:.2f} MB request, {len(a.images)} image(s), target {a.file}")
        return

    key = os.environ.get("OPENROUTER_API_KEY") or sys.exit("Set OPENROUTER_API_KEY first.")
    body["model"] = resolve_model(key, a.model)
    n = a.turn or next_turn()
    started = now()
    res = http(API + "/chat/completions", key, body)
    ended = now()
    choice = (res.get("choices") or [{}])[0]
    reply = (choice.get("message") or {}).get("content") or ""
    if isinstance(reply, list):
        reply = "".join(p.get("text", "") for p in reply if isinstance(p, dict))
    finish = choice.get("finish_reason")
    edit_error = ""
    if a.edits:
        import re
        new = current; blocks = re.findall(r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n?>>>>>>> REPLACE", reply, re.S)
        if not blocks: edit_error = "the reply has no edit blocks"
        for i, (old, rep) in enumerate(blocks):
            c = new.count(old)
            if c != 1: edit_error = f"edit block {i + 1} of {len(blocks)}: its SEARCH text occurs {c} times in the file (must be exactly once); first line: {old.splitlines()[0][:120] if old else ''}"; break
            new = new.replace(old, rep)
        if edit_error: new = ""
    else:
        new = extract_file(reply)
    ok = bool(new) and finish != "length"

    log = {"n": n, "stage": a.stage, "piece": a.piece, "started_at": started, "ended_at": ended,
           "builder_model": body["model"], "file": a.file, "prompt": instruction,
           "attachments": [{"type": "image", "file": i} for i in a.images], "context": a.context,
           "model_reply": reply, "finish_reason": finish, "usage": res.get("usage"),
           "file_written": ok, "screenshot": None, "critic_notes": None, "accepted": None}
    (ROOT / "trajectory" / f"turn_{n:03d}.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))

    if not ok:
        why = "the reply was cut off (finish_reason=length)" if finish == "length" else (edit_error or "the reply has no code block")
        print(f"turn {n}: NOT written, {why}. See trajectory/turn_{n:03d}.json")
        sys.exit(2)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(new)
    print(f"turn {n}: wrote {a.file} ({len(new)} chars), usage {res.get('usage')}")


if __name__ == "__main__":
    main()
