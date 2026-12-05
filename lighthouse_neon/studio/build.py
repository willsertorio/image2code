#!/usr/bin/env python3
"""Build a studio page: one self-contained HTML file that runs the Neon loop in a browser.

  python3 studio/build.py                      # the lighthouse photo sample -> studio/lighthouse-studio.html
  python3 studio/build.py ../tapias_neon       # a video sample folder (sample.json, rubric.md, assets.md, assets/)

It embeds the prompts, the rubric, the current scene/src files and the assets (and, for the photo sample,
the reference photo). No key is embedded: the user types it into the page's Settings. A video sample does
not embed its video: the page loads it in the browser from the link in sample.json or from a local file.
"""
import base64, hashlib, json, mimetypes, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
LH = HERE.parent


def uri(p):
    mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


def assets_of(d):
    return {str(p.relative_to(d)): uri(p) for p in sorted(d.rglob("*")) if p.is_file() and p.name != "licenses.csv"} if d.exists() else {}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--blender":
        # the lighthouse built in Blender: Neon writes blender/*.py (run by ../lighthouse_blender/bridge.py on the user's computer) and scene/src/*.js
        root = LH.parent / "lighthouse_blender"
        neon = (HERE / "neon_system_blender.md").read_text()
        rubric = (LH / "rubric.md").read_text()
        judging = (HERE / "director.md").read_text()
        judging = judging[judging.index("# Judging a turn"):].replace('"file": "scene/src/<name>.js",', '"file": "blender/<name>.py" or "scene/src/<name>.js",').replace('"context": ["scene/src/main.js"],', '"context": ["blender/build.py"],')
        b64 = lambda q: base64.b64encode(q.read_bytes()).decode()
        data = {
            "id": "lighthouse-blender", "title": "Lighthouse Studio 4 (Blender)", "mode": "blender",
            "photo": uri(LH / "reference" / "photo.png"), "expanded": uri(root / "reference" / "expanded.jpg"),
            "neonSystem": neon, "critic": (LH / "harness" / "critic_prompt.md").read_text(), "rubric": rubric,
            "director": (HERE / "director_blender.md").read_text().replace("{NEON_SYSTEM}", neon.strip()).replace("{RUBRIC}", rubric.strip()).replace("{JUDGING}", "\n" + judging),
            "files": {**{f"blender/{q.name}": q.read_text() for q in sorted((root / "blender").glob("*.py"))},
                      **{f"scene/src/{q.name}": q.read_text() for q in sorted((root / "scene" / "src").glob("*.js"))}},
            "assets": {},
            "blenderInputs": {"reference/photo.png": b64(LH / "reference" / "photo.png"), "reference/expanded.jpg": b64(root / "reference" / "expanded.jpg"),
                              "reference/wide.jpg": b64(root / "reference" / "wide.jpg"), "reference/photo_relief.glb": b64(LH / "scene" / "assets" / "terrain" / "photo_relief.glb")},
            "queue": [], "turnText": {}, "lastTurn": 300,
        }
        out = root / "lighthouse-blender-studio.html"
    elif len(sys.argv) > 1 and sys.argv[1] == "--assets":
        # step 1 of the asset-first process: Neon builds each solid object in Blender from its own reference sheet (../lighthouse_assets)
        root = LH.parent / "lighthouse_assets"
        neon = (HERE / "neon_system_assets.md").read_text()
        rubric = (LH / "rubric.md").read_text()
        judging = (HERE / "director.md").read_text()
        judging = judging[judging.index("# Judging a turn"):].replace('"file": "scene/src/<name>.js",', '"ref": "handrail" | "lighthouse" | "people" | "boulders" | "rock_slab" | "rock_base" | "",   // the asset this turn or review is about; "" shows all of them\n  "file": "blender/<name>.py",').replace('"context": ["scene/src/main.js"],', '"context": ["blender/build.py"],')
        sheets = sorted((root / "reference" / "sheets").glob("*.jpg"))
        b64 = lambda q: base64.b64encode(q.read_bytes()).decode()
        data = {
            "id": "lighthouse-assets", "title": "Lighthouse Studio 5 (assets first)", "mode": "blender", "bridgeDefault": "http://127.0.0.1:8766",
            "photo": uri(LH / "reference" / "photo.png"), "hidePhoto": True,
            "refs": {q.stem: uri(q) for q in sheets},
            "bviews": [["blender_photo", "Front", "model, FRONT view"], ["blender_left", "Side", "model, SIDE view"], ["blender_right", "Three-quarter", "model, THREE-QUARTER view"], ["blender_high", "Top", "model, TOP view"]],
            "neonSystem": neon, "critic": (HERE / "critic_prompt_asset.md").read_text(), "rubric": rubric,
            "director": (HERE / "director_assets.md").read_text().replace("{NEON_SYSTEM}", neon.strip()).replace("{JUDGING}", "\n" + judging),
            "files": {**{f"blender/{q.name}": q.read_text() for q in sorted((root / "blender").glob("*.py"))},
                      **{f"scene/src/{q.name}": q.read_text() for q in sorted((root / "scene" / "src").glob("*.js"))}},
            "assets": {},
            "blenderInputs": {f"reference/sheets/{q.name}": b64(q) for q in sheets},
            "queue": [], "turnText": {}, "lastTurn": 400,
        }
        out = root / "lighthouse-assets-studio.html"
    elif len(sys.argv) > 1:
        root = pathlib.Path(sys.argv[1]).resolve()
        cfg = json.loads((root / "sample.json").read_text())
        rubric = (root / "rubric.md").read_text()
        neon = (HERE / "neon_system_video.md").read_text()
        data = {
            "id": cfg["id"], "title": cfg["title"], "mode": "video", "videoUrl": cfg["video_url"], "times": cfg["times"],
            "neonSystem": neon, "critic": (HERE / "critic_prompt_video.md").read_text(), "rubric": rubric,
            "director": (HERE / "director_video.md").read_text()
                .replace("{TITLE}", cfg["title"]).replace("{DURATION}", str(cfg["duration"]))
                .replace("{TIMES}", ", ".join(str(t) for t in cfg["times"]))
                .replace("{NEON_SYSTEM}", neon.strip()).replace("{RUBRIC}", rubric.strip())
                .replace("{ASSETS}", (root / "assets.md").read_text().strip())
                .replace("{APPROACH}", (root / "approach.md").read_text().strip() if (root / "approach.md").exists() else ""),
            "files": {f"scene/src/{p.name}": p.read_text() for p in sorted((root / "scene" / "src").glob("*.js"))},
            # small files are embedded; large models are loaded by the page from the public URLs in remote_assets.json
            "assets": {**assets_of(root / "assets"), **(json.loads((root / "remote_assets.json").read_text()) if (root / "remote_assets.json").exists() else {})},
            "queue": [], "turnText": {}, "lastTurn": cfg.get("first_turn", 0),
        }
        out = root / f"{cfg['id']}-studio.html"
    else:
        root = LH
        traj = [int(p.stem.split("_")[1]) for p in (root / "trajectory").glob("turn_*.json")]
        data = {
            "photo": uri(root / "reference" / "photo.png"),
            "neonSystem": (root / "harness" / "neon_system.md").read_text(),
            "critic": (root / "harness" / "critic_prompt.md").read_text(),
            "rubric": (root / "rubric.md").read_text(),
            "director": (HERE / "director.md").read_text()
                .replace("{NEON_SYSTEM}", (root / "harness" / "neon_system.md").read_text().strip())
                .replace("{RUBRIC}", (root / "rubric.md").read_text().strip())
                .replace("{ASSETS}", (HERE / "assets.md").read_text().strip()),
            "files": {f"scene/src/{p.name}": p.read_text() for p in sorted((root / "scene" / "src").glob("*.js"))},
            # small files are embedded; large models and the HDRI are loaded by the page from their public URLs
            "assets": {**assets_of(root / "scene" / "assets"), **json.loads((HERE / "remote_assets.json").read_text())},
            "id": "lighthouse-v3", "title": "Lighthouse Studio 3 (photo relief)",
            "queue": json.loads((HERE / "queue.json").read_text()),
            "turnText": {int(p.stem): p.read_text() for p in sorted((root / "turns").glob("[0-9]*.md"))},
            "lastTurn": max(traj + [200]),  # earlier runs used turns up to 138; this run starts at 201
        }
        out = HERE / "lighthouse-studio-3.html"
    html = (HERE / "template.html").read_text()
    data["build"] = hashlib.sha1((json.dumps(data, sort_keys=True) + html).encode()).hexdigest()[:10]
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    assert "/*__DATA__*/null" in html
    out.write_text(html.replace("/*__DATA__*/null", blob))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), build {data['build']}, "
          f"{len(data['files'])} scene file(s), {len(data['assets'])} asset(s)")


if __name__ == "__main__":
    main()
