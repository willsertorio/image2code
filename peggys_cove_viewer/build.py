"""Builds index.html for the Peggy's Cove viewer: one sample page in the layout of the main Image2Code site.
Data comes from ../lighthouse_neon/rubric.md, costs.json (optional) and the files in this folder."""
import json, os, pathlib, re
HERE = pathlib.Path(__file__).parent
root_index = (HERE.parent / "index.html").read_text(encoding="utf-8")
style = re.search(r"<style>\n(.*?)</style>", root_index, re.S).group(1)

rubric = []; cat = None
for line in (HERE.parent / "lighthouse_neon/rubric.md").read_text(encoding="utf-8").splitlines():
    if line.startswith("## "):
        cat = line[3:].strip()
        if cat.startswith("How earlier"): break
    m = re.match(r"- \*\*([A-Z]+-\d+)\*\* \(([^)]*(?:\([^)]*\)[^)]*)*)\) (.*)", line)
    if m: rubric.append({"n": m.group(1), "d": cat, "v": m.group(2), "c": m.group(3)})

def size(p): return os.path.getsize(HERE / p)
def mb(n): return f"{n/1048576:.1f} MB" if n >= 1048576 else f"{n/1024:.0f} KB"
files = [
    {"name": "redesign.html", "bytes": size("samples/redesign.html"), "type": "The whole scene in one file: player code, shaders and the baked model"},
    {"name": "  lighthouse.glb (inside the file)", "bytes": 7769880, "nocount": True, "type": "Baked Blender scene: 12 meshes, 267,375 triangles (rock relief, backstop, ground, lighthouse, annex, two people, handrail)"},
    {"name": "  Atlas (inside the model)", "bytes": 2208090, "nocount": True, "type": "Baked colour texture, 4096 x 4096 JPEG, unlit"},
    {"name": "  SkyTex (inside the model)", "bytes": 59377, "nocount": True, "type": "Sky picture used to clean rock edges, 1456 x 720 JPEG"},
]
for f in files: f["size"] = mb(f["bytes"])
sources = [
    {"name": "Reference photo", "source": "", "licence": "Provided with the task"},
    {"name": "Widened version of the reference photo (AI outpainting, same viewpoint)", "source": "", "licence": "Generated for this sample"},
    {"name": "Depth estimate of the reference photo (source of the rock relief)", "source": "", "licence": "Generated for this sample"},
    {"name": "three.js r170 (loaded from jsDelivr)", "source": "https://threejs.org", "licence": "MIT"},
]
grades = json.loads((HERE / "grades.json").read_text()) if (HERE / "grades.json").exists() else {}
for r in rubric:
    g = grades.get(r["n"], {}); r.update(m=g.get("m"), r=g.get("r"), mc=g.get("mc", ""), rc=g.get("rc", ""))
costs = json.loads((HERE / "costs.json").read_text()) if (HERE / "costs.json").exists() else None
sample = {"id": "photo-first", "name": "Peggy's Cove Lighthouse", "menu": "Photo-first", "sub": "Photo-first: rock relief and colour taken from the photo", "model": "samples/model.html", "redesign": "samples/redesign.html",
          "ref": "img/ref.jpg", "thumb": "img/ref_thumb.jpg", "render": "img/render.jpg", "render_label": "3D render",
          "files": files, "sources": sources, "rubric": rubric, "costs": costs}

files5 = [
    {"name": "studio5.html", "bytes": size("samples/studio5.html"), "type": "The whole scene in one file: player code, shaders and the baked model"},
    {"name": "  lighthouse.glb (inside the file)", "bytes": 21705000, "nocount": True, "type": "Baked Blender scene: rock island with baked colour and normal textures, lighthouse, annex, two people and handrail"},
]
for f in files5: f.setdefault("size", mb(f["bytes"]))
sources5 = [
    {"name": "Reference photo", "source": "", "licence": "Provided with the task"},
    {"name": "Rock textures: rock_boulder_dry, rock_01, seaside_rock", "source": "https://polyhaven.com", "licence": "CC0"},
    {"name": "Crack mask traced from the reference photo", "source": "", "licence": "Generated for this sample"},
    {"name": "three.js (loaded from jsDelivr)", "source": "https://threejs.org", "licence": "MIT"},
]
costs5 = json.loads((HERE / "costs_studio5.json").read_text())
sample5 = {"id": "assets-first", "name": "Peggy's Cove Lighthouse", "menu": "Assets-first", "sub": "Assets-first: each piece modelled on its own, then assembled and textured", "model": "samples/model.html", "redesign": "samples/studio5.html",
           "ref": "img/ref.jpg", "thumb": "img/ref_thumb.jpg", "render": "img/render_studio5.jpg", "render_label": "3D render",
           "files": files5, "sources": sources5, "rubric": [dict(r, m=None, r=None, mc="", rc="") for r in rubric], "costs": costs5}

files6 = [
    {"name": "generated.html", "bytes": size("samples/generated.html"), "type": "The whole scene in one file: player code, shaders, the generated rock, lighthouse and people meshes"},
]
for f in files6: f.setdefault("size", mb(f["bytes"]))
sources6 = [
    {"name": "Reference photo", "source": "", "licence": "Provided with the task"},
    {"name": "Rock, lighthouse and people meshes and textures: generated from cutouts of the reference photo", "source": "", "licence": "Generated for this sample"},
    {"name": "three.js r170 (loaded from jsDelivr)", "source": "https://threejs.org", "licence": "MIT"},
]
costs6 = json.loads((HERE / "costs_generated.json").read_text())
sample6 = {"id": "generated-pieces", "name": "Peggy's Cove Lighthouse", "menu": "Generated pieces", "sub": "Generated pieces: one automatic run from the photo; each piece is cut out, turned into a mesh by a 3D generator, then placed and corrected against the photo", "model": "samples/model.html", "redesign": "samples/generated.html",
           "ref": "img/ref.jpg", "thumb": "img/ref_thumb.jpg", "render": "img/render_generated.jpg", "render_label": "3D render",
           "files": files6, "sources": sources6, "rubric": [dict(r, m=None, r=None, mc="", rc="") for r in rubric], "costs": costs6}

def auto_sample(sid, menu, sub, html_name, files_type, srcs, costs, model=""):
    fl = [{"name": html_name, "bytes": size("samples/" + html_name), "type": files_type}]
    for f in fl: f["size"] = mb(f["bytes"])
    return {"id": sid, "name": "Automatic run from one photo", "menu": menu, "sub": sub, "model": model, "redesign": "samples/" + html_name,
            "ref": f"img/ref_{sid}.jpg", "thumb": f"img/ref_{sid}.jpg", "render": f"img/render_{sid}.jpg", "render_label": "3D render",
            "files": fl, "sources": srcs, "rubric": [], "costs": costs}
_none = dict(turns=0, tokens_in=None, tokens_out=None, tokens=None)
sample7 = auto_sample("mountains", "Mountains", "Mountains: one automatic run from the photo, started from nothing; the peaks come from the photo, and the surrounding ridges, village and terrain are invented so the scene holds up when orbiting",
    "mountains.html", "The whole scene in one file: player code, ten generated meshes with lighter copies for distant pieces, sky panorama",
    [{"name": "Reference photo", "source": "", "licence": "Provided with the task"},
     {"name": "Peak, ridge, rock and building meshes and textures: generated from cutouts of the photo or from invented descriptions", "source": "", "licence": "Generated for this sample"},
     {"name": "Sky panorama: snow_field_puresky", "source": "https://polyhaven.com", "licence": "CC0"},
     {"name": "three.js r170 (loaded from jsDelivr)", "source": "https://threejs.org", "licence": "MIT"}],
    {"rows": [
      {"step": "Plan: camera, pieces, surroundings and sky decided from the photo", "turns": 1, "tokens_in": 10454, "tokens_out": 21201, "tokens": 31655, "cost": 0.35, "time": "2 min 57 s"},
      dict(_none, step="Cutout images and ten generated meshes, four of them invented surroundings (list price, cutout retries included)", cost=16.80, time="20 min 08 s"),
      dict(_none, step="Six scene builds with screenshots (no paid calls)", cost=0, time="11 min 28 s"),
      {"step": "Four automatic correction rounds against the photo", "turns": 4, "tokens_in": 87882, "tokens_out": 88544, "tokens": 176426, "cost": 1.59, "time": "13 min 34 s"}],
     "total": {"step": "Total", "turns": 5, "tokens_in": 98336, "tokens_out": 109745, "tokens": 208081, "cost": 18.74, "time": "48 min"}}, model="samples/model_mountains.html")
sample8 = auto_sample("forest", "Pine forest", "Pine forest: one automatic run from the photo; about 4,000 trees from a free library, converted to light models and scattered in every direction, with fog matched to the photo",
    "forest.html", "The whole scene in one file: player code and nine tree models (three species, near and far copies)",
    [{"name": "Reference photo", "source": "", "licence": "Provided with the task"},
     {"name": "Tree models: fir_tree_01, fir_sapling_medium, pine_sapling_medium", "source": "https://polyhaven.com", "licence": "CC0"},
     {"name": "three.js r170 (loaded from jsDelivr)", "source": "https://threejs.org", "licence": "MIT"}],
    {"rows": [
      {"step": "Plan: camera, tree groups and fog decided from the photo", "turns": 1, "tokens_in": 11215, "tokens_out": 11086, "tokens": 22301, "cost": 0.20, "time": "1 min 34 s"},
      dict(_none, step="Library trees downloaded and converted to light models (no paid calls)", cost=0, time="about 2 min"),
      dict(_none, step="Scene builds with screenshots, including two attempts that were too heavy and were redone (no paid calls)", cost=0, time="about 1 h 30 min"),
      {"step": "Four automatic correction rounds against the photo", "turns": 4, "tokens_in": 73704, "tokens_out": 50643, "tokens": 124347, "cost": 0.98, "time": "about 8 min"}],
     "total": {"step": "Total", "turns": 5, "tokens_in": 84919, "tokens_out": 61729, "tokens": 146648, "cost": 1.18, "time": "about 1 h 45 min"}}, model="samples/model_forest.html")

sample9 = auto_sample("forest-assets", "Pine forest", "Pine forest: every tree is modelled from code in Blender and reviewed by an automatic director against reference drawings; the forest is laid out in Blender, then exported with fog and colour matched to the photo",
    "forest_assets.html", "The whole scene in one file: player code, nine tree models (three species, three shapes each) with near and far copies, about 8,200 placements, terrain",
    [{"name": "Reference photo", "source": "", "licence": "Provided with the task"},
     {"name": "Tree models: built from code for this sample", "source": "", "licence": "Generated for this sample"},
     {"name": "Reference drawings, foliage and bark textures: drawn by an image model from the photo", "source": "", "licence": "Generated for this sample"},
     {"name": "three.js r170 (loaded from jsDelivr)", "source": "https://threejs.org", "licence": "MIT"}],
    {"rows": [
      {"step": "Director: asset list and briefs from the photo", "turns": 1, "tokens_in": 2548, "tokens_out": 4704, "tokens": 7252, "cost": 0.10, "time": "52 s"},
      {"step": "Image model: three reference drawings, six foliage and bark textures (9 images)", "turns": 9, "tokens_in": None, "tokens_out": None, "tokens": None, "cost": 1.25, "time": "2 min 39 s"},
      {"step": "Coder: three tree scripts, five rounds each", "turns": 15, "tokens_in": 192622, "tokens_out": 197438, "tokens": 390060, "cost": 3.54, "time": "28 min 25 s"},
      {"step": "Director: fifteen reviews of the tree renders", "turns": 15, "tokens_in": 151631, "tokens_out": 19831, "tokens": 171462, "cost": 1.00, "time": "4 min 21 s"},
      {"step": "Director: layout brief and five reviews of the scene", "turns": 6, "tokens_in": 66809, "tokens_out": 11421, "tokens": 78230, "cost": 0.50, "time": "2 min 24 s"},
      {"step": "Coder: scene layout script, five rounds", "turns": 5, "tokens_in": 99051, "tokens_out": 162791, "tokens": 261842, "cost": 2.74, "time": "23 min 09 s"},
      dict(_none, step="Blender builds and review renders (no paid calls)", cost=0, time="30 min 12 s"),
      {"step": "Not used: one extra layout round for composition, discarded because it scored lower", "turns": 4, "tokens_in": 102787, "tokens_out": 117256, "tokens": 220043, "cost": 0.72, "time": "15 min 04 s"}],
     "total": {"step": "Total", "turns": 55, "tokens_in": 615448, "tokens_out": 513441, "tokens": 1128889, "cost": 9.85, "time": "1 h 47 min"}}, model="samples/model_forest.html")
sample10 = auto_sample("mountain-assets", "Mountains", "Mountains: the same assets-first process as the pine forest, with every peak, ridge and building modelled from code in Blender. The run stopped at the Blender check: the rock shapes stayed crude and the scene scored 3 out of 10, so it was not exported to an interactive viewer",
    "mountain_assets.html", "Blender renders of the best layout round and of the six assets; no interactive scene was exported",
    [{"name": "Reference photo", "source": "", "licence": "Provided with the task"},
     {"name": "Peak, ridge and building models: built from code for this sample", "source": "", "licence": "Generated for this sample"},
     {"name": "Reference drawings: drawn by an image model from the photo", "source": "", "licence": "Generated for this sample"}],
    {"rows": [
      {"step": "Director: asset list and briefs from the photo", "turns": 1, "tokens_in": 2765, "tokens_out": 5707, "tokens": 8472, "cost": 0.13, "time": "1 min 00 s"},
      {"step": "Image model: six reference drawings", "turns": 6, "tokens_in": None, "tokens_out": None, "tokens": None, "cost": 0.83, "time": "1 min 43 s"},
      {"step": "Coder: six asset scripts, four rounds each", "turns": 24, "tokens_in": 270997, "tokens_out": 327659, "tokens": 598656, "cost": 5.73, "time": "47 min 08 s"},
      {"step": "Director: twenty-four reviews of the asset renders", "turns": 24, "tokens_in": 195152, "tokens_out": 29540, "tokens": 224692, "cost": 1.37, "time": "6 min 15 s"},
      {"step": "Director: layout brief and three reviews of the scene (the third reply was unusable)", "turns": 4, "tokens_in": 48123, "tokens_out": 9797, "tokens": 57920, "cost": 0.39, "time": "about 4 min"},
      {"step": "Coder: scene layout script, three rounds", "turns": 3, "tokens_in": 44554, "tokens_out": 78176, "tokens": 122730, "cost": 1.30, "time": "11 min 26 s"},
      dict(_none, step="Blender builds and review renders (no paid calls)", cost=0, time="7 min 25 s")],
     "total": {"step": "Total", "turns": 62, "tokens_in": 561591, "tokens_out": 450879, "tokens": 1012470, "cost": 9.75, "time": "1 h 19 min"}}, model="samples/model_mountains.html")
sample10["render_label"] = "Blender render"
_src_layers = [{"name": "Reference photo", "source": "", "licence": "Provided with the task"},
     {"name": "Wider canvas and hidden areas behind each layer: painted by an image model from the photo", "source": "", "licence": "Generated for this sample"},
     {"name": "Depth map: Depth Anything V2 Large, run locally", "source": "https://github.com/DepthAnything/Depth-Anything-V2", "licence": "CC BY-NC 4.0 (non-commercial)"},
     {"name": "three.js r170 (loaded from jsDelivr)", "source": "https://threejs.org", "licence": "MIT"}]
_src_real_m = [{"name": "Reference photo", "source": "", "licence": "Provided with the task"},
     {"name": "Outer margin and hidden areas behind each layer: painted by an image model from the photo", "source": "", "licence": "Generated for this sample"},
     {"name": "Geometry (distances and lens): MoGe-2, run locally", "source": "https://github.com/microsoft/MoGe", "licence": "MIT"},
     {"name": "three.js r170 (loaded from jsDelivr)", "source": "https://threejs.org", "licence": "MIT"}]
sample11 = auto_sample("mountain-layers", "Mountains", "Mountains, rebuilt like the lighthouse: the client sees a crop of the photo and the rest of the photo is the real margin for the orbit. Distances and lens come from a geometry model, so the near ridges move against the peak as the camera turns. Orbit of 6 degrees to each side; beyond that the near snow slope at the lower left stretches into streaks, and a little of it is still visible at the limit. Visible cloud drift. The steering model scored it 6 out of 10. Press H in the scene for the view buttons",
    "mountain_layers.html", "The whole scene in one file: player code, three land layers (picture, depth grid and mask each) and the sky",
    _src_real_m,
    {"rows": [
      {"step": "Coder: the layer builder and the player, written once and reused for every photo (7 turns, including fixes after the failed attempts)", "turns": 7, "tokens_in": 59132, "tokens_out": 121239, "tokens": 180371, "cost": 2.00, "time": "17 min 27 s"},
      dict(_none, step="Image model: widened canvas and hidden areas, 15 pictures over all attempts", turns=15, cost=2.09, time="6 min 32 s"),
      dict(_none, step="Review director: plans and reviews, 12 calls over all attempts", turns=12, cost=0.70, time="2 min 25 s"),
      {"step": "Lead director: the session steering the run (briefs to the coder, diagnosis of the failed attempts, checks). Estimate from its token log at list price, most of it cached context re-read on each step", "turns": 52, "tokens_in": 8335108, "tokens_out": 49273, "tokens": 8384381, "cost": 10.05, "time": "included above"},
      dict(_none, step="Depth, layer building, page and screenshots (no paid calls)", cost=0, time="9 min 39 s"),
      dict(_none, step="Of which: one full run of the finished pipeline, three review rounds", cost=None, time="7 min, $0.85"),
      {"step": "Motion step, added later: the steering model picks what moves (cloud drift) and checks two frames (2 calls)", "turns": 2, "tokens_in": 8727, "tokens_out": 484, "tokens": 9211, "cost": 0.09, "time": "1 min"},
      dict(_none, step="Lead director: the session running the motion step and fixing a pale outline it caused. Estimate from its token log at list price", cost=2.40, time="included above"),
      {"step": "Rebuild with real depth, steering model: plan with crop, 7 reviews (8 calls)", "turns": 8, "tokens_in": None, "tokens_out": None, "tokens": None, "cost": 2.09, "time": "4 min 53 s"},
      dict(_none, step="Rebuild, image model: margin, hidden areas, 9 pictures", turns=9, cost=1.26, time="3 min 42 s"),
      dict(_none, step="Rebuild, coder: three fixes to the layer builder asked for by the steering model (far land layer was covering the sky; ragged silhouette)", turns=3, cost=2.11, time="15 min 09 s"),
      dict(_none, step="Rebuild: geometry, layer building, page and screenshots (no paid calls)", cost=0, time="6 min 50 s"),
      dict(_none, step="Lead director: the session running the rebuild and checking it. Estimate from its token log at list price", cost=3.10, time="included above")],
     "total": {"step": "Total", "turns": 108, "tokens_in": None, "tokens_out": None, "tokens": None, "cost": 25.88, "time": "1 h 8 min"}}, model="samples/model_mountains.html")
_src_real = [{"name": "Reference photo", "source": "", "licence": "Provided with the task"},
     {"name": "Outer margin and hidden areas behind each layer: painted by an image model from the photo", "source": "", "licence": "Generated for this sample"},
     {"name": "Geometry (distances and lens): MoGe-2, run locally", "source": "https://github.com/microsoft/MoGe", "licence": "MIT"},
     {"name": "three.js r170 (loaded from jsDelivr)", "source": "https://threejs.org", "licence": "MIT"}]
sample12 = auto_sample("forest-layers", "Pine forest", "Pine forest, rebuilt: the client sees a crop of the photo and the rest of the photo is the real margin for the orbit, so the scene no longer ends in a pale rectangle at the sides. Real distances from a geometry model, fog as the farthest layer, soft fog drift and tree sway. Each tree or tight clump is its own rigid piece at one distance, so trees stay upright when the camera turns, and each farther piece continues behind its nearer neighbour. Orbit of 6 degrees to each side; behind each layer lies a blurred copy of itself, so a gap between pieces shows soft foliage and not a hole. At the limits small soft dark patches still show at piece edges in the haze. The fog now drifts visibly. The steering model scored the version before the pieces 7 out of 10; the pieces version was checked by the lead director only. Press H in the scene for the view buttons",
    "forest_layers.html", "The whole scene in one file: player code and three layers (picture, depth grid and mask each)",
    _src_real,
    {"rows": [
      dict(_none, step="First version (painted margins, squeezed depth), all costs as listed before", turns=38, cost=6.40, time="17 min"),
      {"step": "Rebuild, steering model: plan, 5 reviews, motion check (7 calls)", "turns": 7, "tokens_in": None, "tokens_out": None, "tokens": None, "cost": 1.60, "time": "4 min 24 s"},
      dict(_none, step="Rebuild, image model: margin, hidden areas and motion mask, 8 pictures", turns=8, cost=1.12, time="3 min 52 s"),
      dict(_none, step="Rebuild, coder: two fixes to the layer builder asked for by the steering model (tree cards kept rigid, ghost trees removed from the fog)", turns=2, cost=1.21, time="10 min 11 s"),
      dict(_none, step="Rebuild: geometry, layer building, page and screenshots (no paid calls)", cost=0, time="5 min 51 s"),
      dict(_none, step="Coder: a first fix for the side edges that did not address the cause, not used", turns=1, cost=0.35, time="4 min"),
      dict(_none, step="Lead director: the session finding the cause of the side edges and running the rebuild. Estimate from its token log at list price", cost=4.20, time="included above"),
      {"step": "Tree pieces, coder: split into pieces in the layer builder, then two changes to the player (no stretching at piece borders; farther pieces continue behind nearer ones)", "turns": 3, "tokens_in": 62932, "tokens_out": 118454, "tokens": 181386, "cost": 1.97, "time": "about 20 min"},
      {"step": "Holes and fog, coder: backing behind each layer and visible fog drift (2 turns; the first made it worse and was discarded)", "turns": 2, "tokens_in": 40570, "tokens_out": 84309, "tokens": 124879, "cost": 1.39, "time": "about 14 min"},
      dict(_none, step="Tree pieces, lead director: briefs, tests and checks. Estimate from its token log at list price", cost=6.60, time="included above")],
     "total": {"step": "Total", "turns": 61, "tokens_in": None, "tokens_out": None, "tokens": None, "cost": 24.84, "time": "1 h 20 min"}}, model="samples/model_forest.html")
sample13 = auto_sample("lighthouse-layers", "Lighthouse", "Lighthouse: the same photo as the first sample, built in minutes instead of hours. The client sees a crop of the photo; the rest of the photo is the real margin for the orbit. Distances and lens come from a geometry model, so the near boulders slide past the tower as the camera turns. Orbit of 6 degrees to each side; the nearest rock smears a little at the right limit, and the tower is part of the rock layer, not a separate object. The steering model scored it 7 out of 10. Press H in the scene for the view buttons",
    "lighthouse_layers.html", "The whole scene in one file: player code, three land layers (picture, depth grid and mask each) and the sky",
    _src_real,
    {"rows": [
      {"step": "Final run, steering model: plan with crop, 7 reviews, motion check (9 calls)", "turns": 9, "tokens_in": None, "tokens_out": None, "tokens": None, "cost": 1.82, "time": "4 min 30 s"},
      dict(_none, step="Final run, image model: margin, hidden areas and motion mask, 9 pictures", turns=9, cost=1.26, time="3 min 44 s"),
      dict(_none, step="Final run, coder: one fix to the player asked for by the steering model (layers continue past the canvas border)", turns=1, cost=0.43, time="3 min 41 s"),
      dict(_none, step="Final run: geometry, layer building, page and screenshots (no paid calls)", cost=0, time="7 min 36 s"),
      {"step": "Coder: crop, motion, natural orbit with hidden controls and real geometry added to the pipeline (5 turns, reused for every photo)", "turns": 5, "tokens_in": 82875, "tokens_out": 137022, "tokens": 219897, "cost": 2.31, "time": "about 20 min"},
      dict(_none, step="Two earlier attempts with squeezed depth, rejected: all steering, image and coder calls", turns=41, cost=8.36, time="55 min"),
      dict(_none, step="Lead director: the session designing the changes, diagnosing the rejected attempts and running the three runs. Estimate from its token log at list price, most of it cached context re-read on each step", cost=19.82, time="included above"),
      dict(_none, step="Fix rounds after feedback on an annotated sheet, steering model: 51 reviews over 7 rounds (final score 6 out of 10; two marked gaps filled, a notch on the tower edge and smears on the near rock remain)", turns=51, cost=19.10, time="43 min"),
      dict(_none, step="Fix rounds, image model: hidden areas repainted on each rebuild, 64 pictures", turns=64, cost=8.93, time="27 min"),
      dict(_none, step="Fix rounds: layer building, pages and screenshots (no paid calls)", cost=0, time="about 55 min"),
      dict(_none, step="Lead director during the fix rounds. Estimate", cost=3.00, time="included above")],
     "total": {"step": "Total", "turns": 180, "tokens_in": None, "tokens_out": None, "tokens": None, "cost": 65.03, "time": "3 h 40 min"}})
sample14 = auto_sample("river-video", "River (video)", "River: a 10 second drone clip in, a coded scene out. The page plays the clip on a depth surface that changes with the video; drag at any time, playing or paused, to orbit 5 degrees to each side, and the camera stays where you leave it. A bar at the bottom has play and pause and a track to move through the clip; a click or tap on the scene also pauses, a double tap returns to the clip view. Distances come from a geometry model run on six frames per second and made consistent over time; at depth edges the surface is split, and what a nearer object uncovers is filled from the neighbouring background. The steering model scored it 8 out of 10; small grid-sized fragments remain at treetops against the far forest. Loads about 18 MB. Press H in the scene for the buttons",
    "molalla_video/index.html", "The page; beside it the clip (two formats, 7.5 and 8.9 MB) and three depth files (3.4 MB each)",
    [{"name": "Source clip: Molalla River in autumn, Bureau of Land Management Oregon and Washington (first 10 seconds)", "source": "https://archive.org/details/Flickr-43416061480", "licence": "CC BY 2.0"},
     {"name": "Geometry (distances and lens): MoGe-2, run locally", "source": "https://github.com/microsoft/MoGe", "licence": "MIT"},
     {"name": "three.js r170 (loaded from jsDelivr)", "source": "https://threejs.org", "licence": "MIT"}],
    {"rows": [
      {"step": "Coder: the builder and the page, first versions (2 turns)", "turns": 2, "tokens_in": 6178, "tokens_out": 53553, "tokens": 59731, "cost": 0.82, "time": "about 5 min"},
      dict(_none, step="First build: clip cutting, geometry for 60 frames, depth files (no paid calls)", cost=0, time="4 min 55 s"),
      dict(_none, step="Steering model: 5 reviews of paused frames against the clip", turns=5, cost=1.16, time="2 min 08 s"),
      dict(_none, step="Coder: 4 fixes asked for by the steering model (colour, frame edges, depth edges; two were undone because the score did not rise)", turns=4, cost=2.20, time="18 min 54 s"),
      dict(_none, step="Rebuilds, pages and screenshots during the review loop (no paid calls)", cost=0, time="6 min 58 s"),
      dict(_none, step="Coder: play and pause bar, free orbit while playing, track fix, fixed framing (4 turns, requested after the first result)", turns=4, cost=1.63, time="about 16 min"),
      dict(_none, step="Lead director: the session choosing the clip, writing the briefs and the harness, checking results. Estimate from its token log at list price", cost=11.50, time="included above")],
     "total": {"step": "Total", "turns": 15, "tokens_in": None, "tokens_out": None, "tokens": None, "cost": 17.31, "time": "55 min"}})
sample15 = auto_sample("windfarm-manual", "Wind farm (video)", "Wind farm: a video in, a coded scene out, built by hand. A 3D artist worked with Claude Fable 5.2 for 5 hours: the turbines and other assets were generated with Tripo AI, extra reference images with Nano Banana, and the scene was assembled in Blender before export to three.js",
    "windfarm_manual.html", "The whole scene in one file: player code, three.js, models and textures (no outside requests)",
    [{"name": "Source video: Albany Wind Farm, September 2026, by Aliceinthealice", "source": "https://commons.wikimedia.org/wiki/File:Albany_Wind_Farm,_September_2026.webm", "licence": "CC0 1.0"},
     {"name": "3D assets: generated with Tripo AI", "source": "https://www.tripo3d.ai", "licence": "Generated for this sample"},
     {"name": "Extra reference images: generated with Nano Banana", "source": "", "licence": "Generated for this sample"},
     {"name": "Scene assembly: Blender", "source": "https://www.blender.org", "licence": "GPL"},
     {"name": "three.js r170 (included in the file)", "source": "https://threejs.org", "licence": "MIT"}],
    {"rows": [
      dict(_none, step="Claude Fable 5.2: code and direction with the artist", cost=75.00, time="included below"),
      dict(_none, step="3D artist: assets with Tripo AI, images with Nano Banana, assembly in Blender (handling time; tool fees not reported)", cost=0, time="5 h")],
     "total": {"step": "Total", "turns": 0, "tokens_in": None, "tokens_out": None, "tokens": None, "cost": 75.00, "time": "5 h"}})
sample15["name"] = "Built by hand from one video"
sample15["ref_video"] = "samples/windfarm_original"; sample15["ref_video_page"] = "https://commons.wikimedia.org/wiki/File:Albany_Wind_Farm,_September_2026.webm"
sample13["model"] = "samples/model.html"
sample14["ref_video"] = "samples/molalla_video/clip"; sample14["ref_video_page"] = "https://archive.org/details/Flickr-43416061480"
sample16 = auto_sample("windfarm-video", "Wind farm (video)", "Wind farm: the same clip as the manual build, run through the automatic video pipeline",
    "windfarm_video/index.html", "The page; beside it the clip (two formats, 3.2 and 2.3 MB) and three depth files (6.6 MB each)",
    [{"name": "Source video: Albany Wind Farm, September 2026, by Aliceinthealice (first 10 seconds)", "source": "https://commons.wikimedia.org/wiki/File:Albany_Wind_Farm,_September_2026.webm", "licence": "CC0 1.0"},
     {"name": "Geometry (distances and lens): MoGe-2, run locally", "source": "https://github.com/microsoft/MoGe", "licence": "MIT"},
     {"name": "three.js r170 (loaded from jsDelivr)", "source": "https://threejs.org", "licence": "MIT"}],
    {"rows": [
      dict(_none, step="First build with the existing pipeline: clip cutting, geometry for 60 frames, depth files (no paid calls)", cost=0, time="4 min 06 s"),
      dict(_none, step="Steering model: 5 reviews of paused frames against the clip (final score 5.5 out of 10)", turns=5, cost=1.56, time="4 min 07 s"),
      dict(_none, step="Coder: 4 fixes asked for by the steering model (clip view framing, thin objects, far side of edges; one was undone because the score did not rise)", turns=4, cost=3.05, time="23 min 28 s"),
      dict(_none, step="Rebuilds, pages and screenshots during the review loop (no paid calls)", cost=0, time="about 15 min"),
      dict(_none, step="Lead director: the session starting the run, checking the result and publishing. Estimate from its token log at list price", cost=2.00, time="included above")],
     "total": {"step": "Total", "turns": 9, "tokens_in": None, "tokens_out": None, "tokens": None, "cost": 6.61, "time": "47 min"}})
sample16["ref_video"] = "samples/windfarm_video/clip"; sample16["ref_video_page"] = "https://commons.wikimedia.org/wiki/File:Albany_Wind_Farm,_September_2026.webm"
_src_moge = {"name": "Geometry (distances and lens): MoGe-2, run locally", "source": "https://github.com/microsoft/MoGe", "licence": "MIT"}
_src_three = {"name": "three.js r170 (loaded from jsDelivr)", "source": "https://threejs.org", "licence": "MIT"}
_src_aud = {"name": "Source photo: An empty auditorium in a university, by Blazej Zablotny", "source": "https://wordpress.org/photos/photo/570645e40a/", "licence": "CC0"}
_src_gen = {"name": "Source image: generated from the text prompt by an image model", "source": "", "licence": "Generated for this sample"}
_src_mesh = {"name": "Meshes and textures: generated from cutouts of the source image by a 3D generator", "source": "", "licence": "Generated for this sample"}
def _tot(rows, time): return {"step": "Total", "turns": sum(r["turns"] or 0 for r in rows), "tokens_in": None, "tokens_out": None, "tokens": None, "cost": round(sum(r["cost"] for r in rows), 2), "time": time}
def _layers(sid, html, files, srcs, rows, time):
    return auto_sample(sid, "", "", html, files, srcs, {"rows": rows, "total": _tot(rows, time)})
_dir = lambda c: dict(_none, step="Lead director: the session starting the run, checking the result and publishing. Estimate from its token log at list price", cost=c, time="included above")
_img = lambda n, c: dict(_none, step="Image model: the source image from the text prompt" + (" (made twice; the first had people in it)" if n > 1 else ""), turns=n, cost=c, time="about 1 min")
_img0 = dict(_none, step="Source image from the text prompt: counted on the Photo layers page of this scene", cost=0, time="")
sample17 = _layers("auditorium-layers", "auditorium_layers.html", "The whole scene in one file: player code, four layers (picture, depth grid and mask each)", [_src_aud, _src_moge, _src_three], [
    dict(_none, step="Steering model: plan with crop, 6 reviews (final score 6 out of 10)", turns=7, cost=1.75, time="4 min 41 s"),
    dict(_none, step="Image model: hidden areas behind the near seats, 6 pictures", turns=6, cost=0.84, time="2 min 48 s"),
    dict(_none, step="Coder: one fix asked for by the steering model", turns=1, cost=0.44, time="3 min 19 s"),
    dict(_none, step="Geometry, layer building, pages and screenshots (no paid calls)", cost=0, time="6 min 16 s"), _dir(1.50)], "17 min")
sample18 = auto_sample("auditorium-pieces", "", "", "auditorium_pieces.html", "The whole scene in one file: player code, one seat model repeated about 700 times, projector, doors, desk (a heavy scene: slow on phones)", [_src_aud, _src_mesh, _src_three], None)
_r = [dict(_none, step="Coder: the scene plan from the photo", turns=1, cost=0.34, time="3 min 39 s"),
    dict(_none, step="Cutouts and 3D generator: 4 pieces", turns=4, cost=6.16, time="5 min 28 s"),
    dict(_none, step="Coder: 3 correction rounds against the photo", turns=3, cost=1.13, time="10 min 31 s"),
    dict(_none, step="Pages and screenshots, 4 builds (no paid calls)", cost=0, time="38 min 11 s"),
    dict(_none, step="Correction loop, steering model: 6 reviews after feedback that the opening view must match the photo (score from 3 to 7 out of 10)", turns=6, cost=1.15, time="3 min 55 s"),
    dict(_none, step="Correction loop, coder: curved tiered rows added to the page builder, scene and camera rewritten (6 turns; 3 were cut off at the output limit and undone)", turns=6, cost=3.80, time="32 min 25 s"),
    dict(_none, step="Correction loop: pages and screenshots (no paid calls)", cost=0, time="50 min 28 s"), _dir(2.50)]
sample18["costs"] = {"rows": _r, "total": _tot(_r, "2 h 25 min")}
sample19 = _layers("library-layers", "library_layers.html", "The whole scene in one file: player code, four layers (picture, depth grid and mask each)", [_src_gen, _src_moge, _src_three], [
    _img(2, 0.28),
    dict(_none, step="Steering model: plan with crop, 8 reviews (final score 6.5 out of 10)", turns=9, cost=2.71, time="7 min 22 s"),
    dict(_none, step="Image model: margin and hidden areas, 9 pictures", turns=9, cost=1.26, time="4 min 00 s"),
    dict(_none, step="Coder: one fix asked for by the steering model", turns=1, cost=0.66, time="5 min 09 s"),
    dict(_none, step="Geometry, layer building, pages and screenshots (no paid calls)", cost=0, time="6 min 48 s"), _dir(1.50)], "24 min")
sample20 = _layers("island-layers", "island_layers.html", "The whole scene in one file: player code, three layers (picture, depth grid and mask each) and the sky", [_src_gen, _src_moge, _src_three], [
    _img(1, 0.14),
    dict(_none, step="Steering model: plan with crop, 8 reviews, motion check (final score 5 out of 10)", turns=10, cost=2.89, time="7 min 27 s"),
    dict(_none, step="Image model: margin and motion mask, 2 pictures", turns=2, cost=0.28, time="55 s"),
    dict(_none, step="Coder: 3 fixes asked for by the steering model (thin branches and ropes; two were undone because the score did not rise)", turns=3, cost=1.69, time="14 min 27 s"),
    dict(_none, step="Geometry, layer building, pages and screenshots (no paid calls)", cost=0, time="4 min 20 s"), _dir(1.50)], "28 min")
sample21 = auto_sample("island-pieces", "", "", "island_pieces.html", "The whole scene in one file: player code, meshes and textures for the islands, tower, tree, bridge and sky", [_src_gen, _src_mesh, _src_three], None)
_r = [_img0, dict(_none, step="Coder: the scene plan from the image", turns=1, cost=0.79, time="3 min 01 s"),
    dict(_none, step="Cutouts and 3D generator: 10 pieces", turns=10, cost=14.28, time="18 min 34 s"),
    dict(_none, step="Coder: 2 correction rounds against the image", turns=2, cost=1.65, time="6 min 29 s"),
    dict(_none, step="Pages and screenshots, 3 builds (no paid calls)", cost=0, time="3 min"), _dir(1.50)]
sample21["costs"] = {"rows": _r, "total": _tot(_r, "31 min")}
_P_LIB = "A library reading room in daytime with two rows of tall dark-wood bookshelves filled with coloured book spines, a long oak table between them with four green-shaded brass lamps, wooden chairs, and a tall arched window at the far end sending a beam of sunlight onto the chequered floor."
_P_ISL = "A floating island in a sunset sky with a grassy top, a small stone tower with a conical purple roof, a twisted tree, and a waterfall pouring off the edge into the clouds below; two smaller rock fragments float nearby, linked to it by a rope bridge. Warm light from the low sun on the right."
sample19["prompt"] = _P_LIB; sample20["prompt"] = sample21["prompt"] = _P_ISL
sample22 = auto_sample("library-pieces", "", "", "library_pieces.html", "The whole scene in one file: player code, meshes and textures for the bookcases, table, chairs, lamps and window", [_src_gen, _src_mesh, _src_three], None)
_r = [_img0, dict(_none, step="First build, coder: the scene plan and 2 correction rounds (result rejected: camera on the table, no bookshelves)", turns=3, cost=3.67, time="13 min 02 s"),
    dict(_none, step="First build, cutouts and 3D generator: 7 pieces", turns=7, cost=9.24, time="9 min 40 s"),
    dict(_none, step="Correction loop, steering model: 7 reviews (score from 2 to 7.5 out of 10)", turns=7, cost=1.57, time="5 min 02 s"),
    dict(_none, step="Correction loop, coder: 6 changes asked for by the steering model (camera pose, bookcases, chequered floor, light)", turns=7, cost=2.61, time="19 min 08 s"),
    dict(_none, step="Correction loop, cutouts and 3D generator: new pieces", turns=7, cost=1.68, time="included below"),
    dict(_none, step="Pages and screenshots (no paid calls)", cost=0, time="about 21 min"), _dir(1.50)]
sample22["costs"] = {"rows": _r, "total": _tot(_r, "1 h 10 min")}
sample22["prompt"] = _P_LIB
_TECH = [(sample, "Photo-first", "Lighthouse"), (sample5, "Assets-first", "Lighthouse"), (sample9, "Assets-first", "Pine forest"), (sample10, "Assets-first", "Mountains"),
         (sample13, "Photo layers", "Lighthouse"), (sample11, "Photo layers", "Mountains"), (sample12, "Photo layers", "Pine forest"), (sample17, "Photo layers", "Auditorium"), (sample14, "Video layers", "River"), (sample16, "Video layers", "Wind farm"), (sample15, "Manual build", "Wind farm"),
         (sample6, "Generated pieces", "Lighthouse"), (sample7, "Generated pieces", "Mountains"), (sample8, "Generated pieces", "Pine forest"), (sample18, "Generated pieces", "Auditorium"),
         (sample19, "Photo layers", "Library"), (sample20, "Photo layers", "Floating island"), (sample22, "Generated pieces", "Library"), (sample21, "Generated pieces", "Floating island")]
_CAT = {"Video layers": "Video2Code", "Manual build": "Video2Code"}
for _s, _t, _l in _TECH: _s["tech"] = _t; _s["label"] = _l; _s["cat"] = "Text2Code" if _s.get("prompt") else _CAT.get(_t, "Image2Code")
_ALL = [x[0] for x in _TECH]

overview = {"techs": [
  {"cat": "Image2Code", "id": "photo-first", "name": "Photo-first", "input": "One photo", "who": "A person steering each turn",
   "steps": ["Widen the photo and estimate a depth map", "Raise the terrain from the depth map in Blender; build the other objects from code", "Project the photo onto the model and bake one colour texture", "Build the three.js scene: sky, water, light, camera", "Adjust after looking at the result"],
   "software": ["Blender", "Depth model", "Image model", "three.js"], "view": "Full orbit, but the rock is a relief and breaks far from the photo's viewpoint"},
  {"cat": "Image2Code", "id": "assets-first", "name": "Assets-first", "input": "One photo and a sheet of crops per asset", "who": "A person steering each turn",
   "steps": ["Build each asset from code, one at a time, and review it alone", "Sculpt the terrain from code and judge it in grey from the photo's viewpoint", "Materials: library textures, surface detail traced from the photo", "Bake textures and export", "Build the three.js scene: sky, water, light"],
   "software": ["Blender", "Free texture library", "three.js"], "view": "Full orbit; the scene holds up from other angles"},
  {"cat": "Image2Code", "id": "lighthouse-layers", "name": "Photo layers", "input": "One photo", "who": "Automatic, with a steering model",
   "steps": ["Crop the photo to the comparison area and place it on a wide canvas", "Measure real distances and the lens with a geometry model", "Split into sky and depth layers; trees can become separate pieces", "An image model paints what each layer hides", "Pack colour, cut-out and depth per layer", "Write one three.js page; add motion (clouds, water, fog)", "Screenshots are scored against the photo and settings or code corrected"],
   "software": ["MoGe-2", "Image model", "Python (OpenCV, NumPy)", "three.js", "Playwright"], "view": "Small orbit, 6 to 12 degrees; closest match to the photo"},
  {"cat": "Image2Code", "id": "generated-pieces", "name": "Generated pieces", "input": "One photo", "who": "Automatic",
   "steps": ["Plan camera, assets and placement from the photo", "An image model cuts out each asset; a 3D generator turns each cutout into a textured model", "Reduce each model and match textures in Blender", "Build the three.js scene: place and ground the models; sky, water, light", "Compare screenshots with the photo and correct the layout over several rounds"],
   "software": ["Image model", "3D generator", "Blender", "three.js", "Playwright"], "view": "Full orbit; placement matches the photo less closely"},
  {"cat": "Video2Code", "id": "river-video", "name": "Video layers", "input": "One video clip (10 seconds)", "who": "Automatic, with a steering model",
   "steps": ["Cut the clip to 10 seconds at 1280 by 720", "Measure distances on six frames per second with a geometry model", "Make lens, scale and sky consistent over time", "Pack the clip and depth files, with fills for what nearer objects uncover", "Write a three.js page that plays the clip on a depth surface", "Paused frames are scored against the clip and the code corrected"],
   "software": ["ffmpeg", "MoGe-2", "Python (OpenCV, NumPy)", "three.js", "Playwright"], "view": "Plays the clip; orbit of 5 degrees at any moment"},
  {"cat": "Video2Code", "id": "windfarm-manual", "name": "Manual build", "input": "One video clip", "who": "A 3D artist working with Claude Fable 5.2",
   "steps": ["Generate extra reference images of the scene", "Generate the 3D assets", "Assemble terrain, assets and camera move in Blender", "Export to one three.js page"],
   "software": ["Tripo AI", "Nano Banana", "Blender", "three.js"], "view": "A full 3D scene with its own camera move"},
  {"cat": "Text2Code", "id": "library-layers", "name": "Photo layers", "input": "One text prompt", "who": "Automatic, with a steering model",
   "steps": ["An image model turns the prompt into one picture", "The picture goes through the Photo layers process unchanged"],
   "software": ["Image model", "MoGe-2", "Python (OpenCV, NumPy)", "three.js", "Playwright"], "view": "Small orbit (6 to 10 degrees each side); closest to the picture"},
  {"cat": "Text2Code", "id": "island-pieces", "name": "Generated pieces", "input": "One text prompt", "who": "Automatic",
   "steps": ["An image model turns the prompt into one picture", "The picture goes through the Generated pieces process unchanged"],
   "software": ["Image model", "3D generator", "Blender", "three.js", "Playwright"], "view": "Full orbit; works best when the scene is a few separate objects"}],
  "notes": ["Photo layers is the cheapest and fastest of all: about 7 minutes and $1 per photo once the pipeline exists, with no modelling; building it cost about $15 for the first photo and $6 for the second, steering included. It gives the closest match to the photo, at the price of a small orbit (about 15 degrees) and flaws at its limits.",
            "Photo-first is quicker and cheaper and matches the photo closely from the original viewpoint, but the rock is a relief: it falls apart when the camera moves far.",
            "Assets-first costs about twice as much, most of it on the rock, and gives a full island that holds up from other angles; the lighthouse and people are cleaner.",
            "In the first two, the rock took most of the effort. The lighthouse and people needed far fewer turns.",
            "Generated pieces is by far the cheapest and fastest, and the only one that runs without a person steering each turn: the generator gives real cracked stone that code never reached. Its limits: the automatic placement matches the photo less closely than a hand-tuned one, the result is a small island when seen from above, and the generator fails on some subjects (conifer trees came out as bare trunks)."]}

html = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Image2Code: Peggy's Cove Lighthouse</title>
<link rel="stylesheet" href="css/docs.css">
<style>
__STYLE__table.rubric td.num, table.rubric th.num { text-align: right; white-space: nowrap; font: 400 12.5px/1.6 var(--mono); }
table.rubric tr.total td { border-top: 1px solid #4A4A4A; color: var(--ink); }
.flows { display: grid; grid-template-columns: repeat(3, 1fr); gap: 28px; }
@media (max-width: 1000px) { .flows { grid-template-columns: 1fr; } }
.flow h2 { margin: 0 0 4px; } .flow h2 a { color: var(--ink); text-decoration: none; }
.flow img { display: block; width: 100%; aspect-ratio: 3 / 2; object-fit: cover; border-radius: 8px; border: 1px solid var(--line); margin: 12px 0 18px; }
.flow ol { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 22px; }
.flow li { position: relative; padding: 12px 14px; border: 1px solid var(--line); border-radius: 8px; background: var(--side); display: flex; flex-direction: column; gap: 4px; }
.flow li.paid { border-color: #4A4A4A; }
.flow li + li::before { content: ""; position: absolute; left: 50%; top: -23px; height: 22px; border-left: 1px solid #4A4A4A; }
.flow li + li::after { content: ""; position: absolute; left: 50%; top: -8px; width: 7px; height: 7px; margin-left: -4px; border-right: 1px solid #4A4A4A; border-bottom: 1px solid #4A4A4A; transform: rotate(45deg); }
.flow li span { color: var(--ink-2); font-size: 14px; } .flow li em { font-style: normal; margin-top: 4px; }
.side details > summary { list-style: none; cursor: pointer; display: flex; align-items: center; gap: 8px; user-select: none; }
.side details > summary::-webkit-details-marker { display: none; }
.side details > summary::before { content: ""; width: 6px; height: 6px; border-right: 1.5px solid currentColor; border-bottom: 1.5px solid currentColor; transform: rotate(-45deg); transition: transform .15s; flex: none; }
.side details[open] > summary::before { transform: rotate(45deg); }
.side details.cat > summary { padding: 16px 10px 8px; font: 600 12px/1.4 var(--mono); text-transform: uppercase; letter-spacing: 0.1em; color: var(--ink); }
.side details.tech > summary { padding: 7px 10px 7px 18px; font: 400 11px/1.4 var(--mono); text-transform: uppercase; letter-spacing: 0.08em; color: var(--ink-2); }
.side details > summary:hover { color: var(--ink); }
.side details.tech > a { margin-left: 16px; }
table.tech td { vertical-align: top; } table.tech td ol { margin: 0; padding-left: 18px; } table.tech td ol li { margin: 0 0 4px; }
table.tech { table-layout: fixed; min-width: 1040px; width: 100%; } table.tech td.t { } table.tech td.t a { color: var(--ink); font-weight: 600; text-decoration: none; } table.tech td.t img { display: block; width: 100%; aspect-ratio: 3 / 2; object-fit: cover; border-radius: 6px; border: 1px solid var(--line); margin-top: 8px; }
 p.prompt { margin: 0; padding: 14px 16px; border: 1px solid var(--line, #ddd); border-radius: 8px; font-size: 15px; line-height: 1.55; }
 table.tech tr.cat td { font: 600 12px/1.4 var(--mono); text-transform: uppercase; letter-spacing: 0.1em; color: var(--ink); background: var(--side); }
ul.learn { margin: 12px 0 0; padding-left: 18px; max-width: 72ch; color: var(--ink-2); } ul.learn li { margin: 6px 0; }
</style>
</head>
<body>
<nav class="side" aria-label="Pages">
  <a href="#overview" data-id="overview"><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></svg><span>Overview</span></a>
  <span id="menu" style="display:contents"></span>
</nav>
<main class="main"><article class="doc" id="page"></article></main>
<script>
// Built by build.py.
const SAMPLES = __SAMPLE__;
const OVERVIEW = __OVERVIEW__;
const ICON_BOX = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="m3.3 7 8.7 5 8.7-5"/><path d="M12 22V12"/></svg>';
const ARROWS = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m9 18-6-6 6-6"/><path d="m15 6 6 6-6 6"/></svg>';
const menu = document.getElementById('menu'), page = document.getElementById('page');
const uniq = a => [...new Set(a)];
menu.innerHTML = uniq(SAMPLES.map(s => s.cat)).map(c => `<details class="cat" data-cat="${c}"><summary>${c}</summary>` + uniq(SAMPLES.filter(s => s.cat === c).map(s => s.tech)).map(t => `<details class="tech" data-tech="${t}"><summary>${t}</summary>` + SAMPLES.filter(s => s.cat === c && s.tech === t).map(s => `<a href="#${s.id}" data-id="${s.id}" title="${t}: ${s.label}">${ICON_BOX}<span>${s.label}</span></a>`).join('') + `</details>`).join('') + `</details>`).join('');
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const host = u => u.replace(/^https?:\/\//, '').replace(/\/$/, '');
const na = '<span class="na">–</span>';
const fmt = n => n == null ? na : Number(n).toLocaleString('en-US');

function pane(label, src) {
  return `<figure class="pane"><div class="pane-head"><span class="label">${esc(label)}</span><a href="${esc(src)}" target="_blank" rel="noopener">Open full screen</a></div><div class="frame"><iframe data-src="${esc(src)}" title="${esc(label)}" allow="fullscreen" allowfullscreen></iframe><div class="loading" aria-live="polite"><span class="spin" aria-hidden="true"></span><span class="label">Loading</span></div></div></figure>`;
}
function filesTable(list) {
  const rows = list.map(f => `<tr><td class="mono" style="color:var(--ink);white-space:pre">${esc(f.name)}</td><td class="mono">${esc(f.size)}</td><td class="cm">${esc(f.type)}</td></tr>`).join('');
  return `<div class="table-wrap"><table class="rubric plain"><thead><tr><th>Asset</th><th>Size</th><th>Type</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}
function sourcesTable(list) {
  const rows = list.map(a => `<tr><td>${esc(a.name)}</td><td class="src">${a.source ? `<a href="${esc(a.source)}" target="_blank" rel="noopener">${esc(host(a.source))}</a>` : na}</td><td class="cm">${esc(a.licence)}</td></tr>`).join('');
  return `<div class="table-wrap"><table class="rubric plain"><thead><tr><th>Source asset</th><th>Source</th><th>Licence</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}
const mark = v => v === true ? '<span class="yes" aria-label="Pass">&#10003;</span>' : v === false ? '<span class="no" aria-label="Fail">&#10007;</span>' : '<span class="na" aria-label="Not scored">–</span>';
const score = (rows, k) => `${rows.filter(r => r[k] === true).length} / ${rows.length}`;
function rubricTable(rows) {
  const order = []; rows.forEach(r => { if (!order.includes(r.d)) order.push(r.d); });
  const body = order.map(d => `<tr class="grp"><th colspan="4">${esc(d)}</th></tr>` + rows.filter(r => r.d === d).map(r =>
    `<tr class="${r.d === 'Realism' ? 'real' : ''}"><td><strong>${esc(r.n)}</strong> &mdash; ${esc(r.c)} <span class="src">(${esc(r.v)})</span></td><td class="c">${mark(r.m)}</td><td class="c">${mark(r.r)}</td><td class="cm">${r.mc ? `<p class="cl"><span class="src">Model</span> ${esc(r.mc)}</p>` : ''}${r.rc ? `<p class="cl"><span class="src">Redesign</span> ${esc(r.rc)}</p>` : ''}</td></tr>`).join('')).join('');
  return `<div class="legend label"><span><i style="background:rgba(232,190,63,.5)"></i>Realism check</span></div>
    <div class="table-wrap"><table class="rubric merged"><thead><tr><th>Rubric</th><th>Model version</th><th>Redesign</th><th>Comments</th></tr></thead><tbody>${body}</tbody></table></div>`;
}
function costTable(c) {
  if (!c) return `<div class="pending" style="margin-top:12px">Cost data pending</div>`;
  const row = (r, cls) => `<tr class="${cls || ''}"><td>${esc(r.step)}</td><td class="num">${fmt(r.turns)}</td><td class="num">${r.time ? esc(r.time) : na}</td><td class="num">${fmt(r.tokens_in)}</td><td class="num">${fmt(r.tokens_out)}</td><td class="num">${fmt(r.tokens)}</td><td class="num">${r.cost == null ? na : '$' + Number(r.cost).toFixed(2)}</td></tr>`;
  return `<div class="table-wrap"><table class="rubric plain"><thead><tr><th>Step</th><th class="num">Turns</th><th class="num">Time</th><th class="num">Input tokens</th><th class="num">Output tokens</th><th class="num">Total tokens</th><th class="num">Cost</th></tr></thead><tbody>${c.rows.map(r => row(r)).join('')}${row(c.total, 'total')}</tbody></table></div>`;
}
function renderSample(s) {
  const total = s.files.filter(f => !f.nocount).reduce((a, f) => a + f.bytes, 0);
  page.className = 'doc wide';
  page.innerHTML = `
    <header class="title-row"><div><div class="label">${esc(s.tech)}</div><h1>${esc(s.label)}</h1>${s.rubric.length ? `<div class="label">${s.rubric.length} criteria</div>` : ''}</div></header>
    ${s.prompt ? `<section><h2>Prompt</h2><p class="prompt">${esc(s.prompt)}</p></section>` : ''}
    <section id="compare">${s.ref_video ? `<div class="compare"><figure class="pane"><div class="pane-head"><span class="label">Original video</span><a href="${esc(s.ref_video_page)}" target="_blank" rel="noopener">Source</a></div><div class="frame"><video controls loop muted playsinline preload="metadata" poster="${esc(s.ref)}" style="position:absolute;inset:0;width:100%;height:100%;background:#000"><source src="${esc(s.ref_video)}.mp4" type="video/mp4"><source src="${esc(s.ref_video)}.webm" type="video/webm"></video></div></figure>${pane('3D scene', s.redesign)}</div>` : s.model ? `<div class="compare">${pane('Model version', s.model)}${pane('Redesign', s.redesign)}</div>` : pane('3D scene', s.redesign)}</section>
    <section>
      <h2>Reference vs render</h2>
      <div class="slider" id="cmp" style="--pos:50%">
        <img src="${esc(s.ref)}" alt="Reference photo">
        <div class="top"><img src="${esc(s.render)}" alt="3D render"></div>
        <div class="bar"></div><div class="knob">${ARROWS}</div>
        <span class="tag l label">${s.ref_video ? "Video frame" : s.prompt ? "Generated image" : "Photo"}</span><span class="tag r label">${esc(s.render_label)}</span>
      </div>
    </section>
    <section><h2>Cost and tokens</h2>${costTable(s.costs)}</section>
    <details class="sec"><summary><h2>Assets</h2><span class="label">1 file &middot; ${(total / 1048576).toFixed(1)} MB</span></summary>
      ${filesTable(s.files)}
      <div class="label sub-h">Sources and licences</div>
      ${sourcesTable(s.sources)}
    </details>
    ${s.rubric.length ? `<details class="sec"><summary><h2>Rubrics</h2><span class="label">${s.rubric.some(r => r.m != null || r.r != null) ? `Model ${score(s.rubric, 'm')} &middot; Redesign ${score(s.rubric, 'r')} pass` : `${s.rubric.length} criteria &middot; not graded yet`}</span></summary>${rubricTable(s.rubric)}</details>` : ''}`;
  page.querySelectorAll('.frame iframe[data-src]').forEach(f => {
    let started = false;
    f.addEventListener('load', () => { if (!started) return; let href = ''; try { href = f.contentWindow.location.href; } catch (e) { href = 'cross-origin'; } if (href === 'about:blank') return; f.nextElementSibling?.classList.add('done'); });
    requestAnimationFrame(() => { started = true; f.src = f.dataset.src; });
  });
  wireSlider(document.getElementById('cmp'));
}
function wireSlider(el) {
  const set = x => { const r = el.getBoundingClientRect(); el.style.setProperty('--pos', Math.min(100, Math.max(0, (x - r.left) / r.width * 100)) + '%'); };
  let drag = false;
  el.addEventListener('pointerdown', e => { drag = true; el.setPointerCapture(e.pointerId); set(e.clientX); });
  el.addEventListener('pointermove', e => { if (drag) set(e.clientX); });
  el.addEventListener('pointerup', () => { drag = false; });
  el.tabIndex = 0;
  el.addEventListener('keydown', e => { const cur = parseFloat(el.style.getPropertyValue('--pos')) || 50; if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); el.style.setProperty('--pos', Math.min(100, Math.max(0, cur + (e.key === 'ArrowRight' ? 5 : -5))) + '%'); } });
}
function renderOverview() {
  const money = n => '$' + Number(n).toFixed(2);
  const rowT = t => { const s = SAMPLES.find(x => x.id === t.id);
    return `<tr><td class="t"><a href="#${t.id}">${esc(t.name)}</a><a href="#${t.id}"><img src="${esc(s.render)}" alt="${esc(t.name)} render"></a></td><td>${esc(t.input)}</td><td class="st"><ol>${t.steps.map(x => `<li>${esc(x)}</li>`).join('')}</ol></td><td class="sw">${t.software.map(esc).join('<br>')}</td><td>${esc(t.who)}</td><td>${esc(t.view)}</td><td class="num">${esc(s.costs.total.time)}</td><td class="num">${money(s.costs.total.cost)}</td></tr>`; };
  const cats = [...new Set(OVERVIEW.techs.map(t => t.cat))];
  page.className = 'doc wide';
  page.innerHTML = `
    <header class="title-row"><div><h1>From a photo or a video to a coded 3D scene</h1></div></header>
    <section><div class="table-wrap"><table class="rubric plain tech"><colgroup><col style="width:13%"><col style="width:9%"><col style="width:27%"><col style="width:13%"><col style="width:10%"><col style="width:13%"><col style="width:8%"><col style="width:7%"></colgroup><thead><tr><th>Technique</th><th>Input</th><th>Steps</th><th>Software</th><th>Who drives</th><th>Result</th><th class="num">Time</th><th class="num">Cost</th></tr></thead><tbody>
      ${cats.map(c => `<tr class="cat"><td colspan="8">${esc(c)}</td></tr>` + OVERVIEW.techs.filter(t => t.cat === c).map(rowT).join('')).join('')}
      </tbody></table></div>
      <p class="note">Time and cost are those of the sample shown in each row (the lighthouse for the photo techniques).</p>
    </section>
    <section><h2>What we learned</h2><ul class="learn">${OVERVIEW.notes.map(n => `<li>${esc(n)}</li>`).join('')}</ul></section>`;
}
function route() {
  const id = location.hash.slice(1) || 'overview';
  const s = SAMPLES.find(x => x.id === id);
  document.querySelectorAll('nav.side a').forEach(a => a.dataset.id === (s ? s.id : 'overview') ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'));
  if (s) document.querySelectorAll('nav.side details').forEach(d => { if (d.dataset.cat === s.cat || d.dataset.tech === s.tech) d.open = true; });
  document.title = 'Image2Code: ' + (s ? s.tech + ', ' + s.label : 'Overview');
  s ? renderSample(s) : renderOverview(); scrollTo(0, 0);
}
addEventListener('hashchange', route); route();
</script>
</body>
</html>
'''
import os
for _s in _ALL:   # version the scene files so browsers do not show a stale cached copy
    for _k in ("model", "redesign"):
        if not _s[_k]: continue
        _s[_k] = _s[_k].split("?")[0] + "?v=" + str(int(os.path.getmtime(HERE / _s[_k].split("?")[0])))
html = html.replace("__OVERVIEW__", json.dumps(overview, ensure_ascii=False)).replace("__STYLE__", style).replace("__SAMPLE__", json.dumps(_ALL, ensure_ascii=False).replace("</", "<\\/"))
(HERE / "index.html").write_text(html, encoding="utf-8")
print("wrote index.html", len(html), "criteria", len(rubric))
