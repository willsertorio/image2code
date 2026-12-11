"""Fetch free (CC0) PBR texture sets from ambientCG into recipe/textures/<name>/{color,normal,roughness}.jpg (512 px).
  python3 recipe/pbr_fetch.py name=AssetId [name=AssetId ...]
Plumbing only: downloads, resizes, and rewrites recipe/textures/README.md (the list the coder model is shown)."""
import io, json, pathlib, sys, urllib.request, zipfile
from PIL import Image
T = pathlib.Path(__file__).parent / "textures"; UA = {"User-Agent": "image2code-texture-fetch/1.0"}
MAPS = {"color": "_Color.", "normal": "_NormalGL.", "roughness": "_Roughness."}
for arg in sys.argv[1:]:
    name, aid = arg.split("="); d = T / name
    if (d / "color.jpg").exists(): continue
    try:
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(urllib.request.Request(f"https://ambientcg.com/get?file={aid}_1K-JPG.zip", headers=UA), timeout=120).read()))
    except Exception as e: print("skip", name, aid, e); continue
    d.mkdir(parents=True, exist_ok=True)
    for out, key in MAPS.items():
        m = [n for n in z.namelist() if key in n]
        if m: Image.open(io.BytesIO(z.read(m[0]))).convert("RGB").resize((512, 512), Image.LANCZOS).save(d / f"{out}.jpg", quality=85)
    (d / "source.txt").write_text(f"ambientCG {aid}, CC0, https://ambientcg.com/a/{aid}\n"); print("ok", name, aid, sorted(p.name for p in d.iterdir()))
rows = "\n".join(f"- `{p.name}`: {', '.join(sorted(f.stem for f in p.glob('*.jpg')))} ({(p / 'source.txt').read_text().split(',')[0]})" for p in sorted(T.iterdir()) if p.is_dir())
(T / "README.md").write_text("# PBR texture sets (free, CC0)\n\nRULE: the coder may ALWAYS use these PBR textures for any surface or piece, in any scene, without asking.\n"
 "Each set is a folder `recipe/textures/<name>/` with `color.jpg`, `normal.jpg` (OpenGL convention) and `roughness.jpg`, 512 px, seamless, about 1 m to 2 m of real surface per repeat.\n"
 "The page is a single self-contained HTML file, so the builder must embed the maps it uses (base64) and set repeat wrapping, sRGB on colour only, and a sensible repeat for the surface size.\n"
 "The colour map may be tinted (multiply by a material colour) or desaturated to match the reference; the normal and roughness maps still apply.\n"
 "If no set fits, ask for one by name in your reply (for example \"need: oak parquet\") and build a procedural material meanwhile.\n\n## Sets\n" + rows + "\n")
