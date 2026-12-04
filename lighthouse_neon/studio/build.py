#!/usr/bin/env python3
"""Build studio/lighthouse-studio.html: one self-contained page that runs the Neon loop in a browser.

  python3 studio/build.py

It embeds the reference photo, the harness prompts, the rubric, the instructions in turns/, the current
scene/src files and scene/assets. No key is embedded: the user types it into the page's Settings.
"""
import base64, hashlib, json, mimetypes, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def uri(p):
    mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


def main():
    traj = [int(p.stem.split("_")[1]) for p in (ROOT / "trajectory").glob("turn_*.json")]
    turn_text = {int(p.stem): p.read_text() for p in sorted((ROOT / "turns").glob("[0-9]*.md"))}
    assets = {str(p.relative_to(ROOT / "scene" / "assets")): uri(p)
              for p in sorted((ROOT / "scene" / "assets").rglob("*")) if p.is_file() and p.name != "licenses.csv"}
    data = {
        "photo": uri(ROOT / "reference" / "photo.png"),
        "neonSystem": (ROOT / "harness" / "neon_system.md").read_text(),
        "critic": (ROOT / "harness" / "critic_prompt.md").read_text(),
        "rubric": (ROOT / "rubric.md").read_text(),
        "director": (ROOT / "studio" / "director.md").read_text()
            .replace("{NEON_SYSTEM}", (ROOT / "harness" / "neon_system.md").read_text().strip())
            .replace("{RUBRIC}", (ROOT / "rubric.md").read_text().strip())
            .replace("{ASSETS}", (ROOT / "studio" / "assets.md").read_text().strip()),
        "files": {f"scene/src/{p.name}": p.read_text() for p in sorted((ROOT / "scene" / "src").glob("*.js"))},
        "assets": assets,
        "queue": json.loads((ROOT / "studio" / "queue.json").read_text()),
        "turnText": turn_text,
        "lastTurn": max(traj) if traj else 0,
    }
    html = (ROOT / "studio" / "template.html").read_text()
    data["build"] = hashlib.sha1((json.dumps(data, sort_keys=True) + html).encode()).hexdigest()[:10]
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    assert "/*__DATA__*/null" in html
    out = ROOT / "studio" / "lighthouse-studio.html"
    out.write_text(html.replace("/*__DATA__*/null", blob))
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.1f} MB), build {data['build']}, "
          f"{len(data['files'])} scene file(s), {len(assets)} asset(s), last turn {data['lastTurn']}")


if __name__ == "__main__":
    main()
