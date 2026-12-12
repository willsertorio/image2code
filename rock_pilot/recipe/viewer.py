#!/usr/bin/env python3
"""Build one self-contained three.js viewer page from a scene folder.

    python viewer.py <scene_folder> --out <viewer.html>

Axes: Y up, metres, sea/zero at y = 0, the photographer looks along -z.
Every GLB, tree card PNG, the photo and scene.json are embedded; only three.js comes from a CDN.
"""
import argparse, base64, glob, io, json, math, os, struct
from PIL import Image, ImageChops

try:
    import numpy as np
except ImportError:
    np = None

_SRGB_TO_LIN = [
    (i / 255.0) / 12.92 if (i / 255.0) <= 0.04045 else (((i / 255.0) + 0.055) / 1.055) ** 2.4
    for i in range(256)
]


def b64(data):
    return base64.b64encode(data).decode("ascii")


def far_sibling(f):
    if "_near.glb" in f:
        return f.replace("_near.glb", "_far.glb")
    if f.lower().endswith(".glb") and not f.lower().endswith("_far.glb"):
        return f[:-4] + "_far.glb"
    return None


def _image_mean_lin(raw_bytes):
    with Image.open(io.BytesIO(raw_bytes)) as im_c:
        rgb_im = im_c.convert("RGB")
        if np is not None:
            arr = np.asarray(rgb_im, dtype=np.uint8)
            lut = np.asarray(_SRGB_TO_LIN, dtype=np.float64)
            lin = lut[arr]
            return [round(float(lin[:, :, c].mean()), 6) for c in range(3)]
        raw_rgb = rgb_im.tobytes()
        lut = _SRGB_TO_LIN
        n_px = max(1, len(raw_rgb) // 3)
        sr = sg = sb = 0.0
        for i in range(0, len(raw_rgb), 3):
            sr += lut[raw_rgb[i]]
            sg += lut[raw_rgb[i + 1]]
            sb += lut[raw_rgb[i + 2]]
        return [round(sr / n_px, 6), round(sg / n_px, 6), round(sb / n_px, 6)]


def _linear_mean_opaque_from_image(im):
    """Return (sum_r, sum_g, sum_b, count) in linear space for pixels with alpha > 128."""
    rgba = im.convert("RGBA")
    if np is not None:
        arr = np.asarray(rgba, dtype=np.uint8)
        mask = arr[:, :, 3] > 128
        cnt = int(mask.sum())
        if cnt == 0:
            return 0.0, 0.0, 0.0, 0
        lut = np.asarray(_SRGB_TO_LIN, dtype=np.float64)
        rgb = lut[arr[mask, :3]]
        return float(rgb[:, 0].sum()), float(rgb[:, 1].sum()), float(rgb[:, 2].sum()), cnt
    raw = rgba.tobytes()
    lut = _SRGB_TO_LIN
    sr = sg = sb = 0.0
    cnt = 0
    for i in range(0, len(raw), 4):
        if raw[i + 3] > 128:
            sr += lut[raw[i]]
            sg += lut[raw[i + 1]]
            sb += lut[raw[i + 2]]
            cnt += 1
    return sr, sg, sb, cnt


def measure_glb_foliage_mean(glb_bytes):
    """Measure mean linear RGB of opaque pixels (alpha > 128) across alpha-masked GLB textures."""
    if len(glb_bytes) < 20 or glb_bytes[:4] != b"glTF":
        return None
    pos = 12
    gltf = None
    bin_chunk = b""
    n = len(glb_bytes)
    while pos + 8 <= n:
        clen, ctype = struct.unpack_from("<I4s", glb_bytes, pos)
        pos += 8
        chunk = glb_bytes[pos : pos + clen]
        pos += clen
        if ctype == b"JSON":
            gltf = json.loads(chunk.decode("utf-8"))
        elif ctype == b"BIN\x00":
            bin_chunk = chunk
    if not gltf:
        return None
    mats = gltf.get("materials") or []
    textures = gltf.get("textures") or []
    images = gltf.get("images") or []
    views = gltf.get("bufferViews") or []
    img_indices = set()
    for m in mats:
        if m.get("alphaMode") not in ("MASK", "BLEND"):
            continue
        pbr = m.get("pbrMetallicRoughness") or {}
        tex_info = pbr.get("baseColorTexture")
        if not tex_info or "index" not in tex_info:
            continue
        ti = tex_info["index"]
        if 0 <= ti < len(textures):
            si = textures[ti].get("source")
            if si is not None and 0 <= si < len(images):
                img_indices.add(si)
    if not img_indices:
        return None
    sr = sg = sb = 0.0
    cnt = 0
    for si in sorted(img_indices):
        img_def = images[si]
        img_bytes = None
        if "bufferView" in img_def:
            bv = views[img_def["bufferView"]]
            off = bv.get("byteOffset", 0)
            blen = bv["byteLength"]
            img_bytes = bin_chunk[off : off + blen]
        elif isinstance(img_def.get("uri"), str) and img_def["uri"].startswith("data:"):
            _, b64part = img_def["uri"].split(",", 1)
            img_bytes = base64.b64decode(b64part)
        if not img_bytes:
            continue
        with Image.open(io.BytesIO(img_bytes)) as im:
            r, g, b, c = _linear_mean_opaque_from_image(im)
            sr += r
            sg += g
            sb += b
            cnt += c
    if cnt == 0:
        return None
    return [sr / cnt, sg / cnt, sb / cnt]


def dilate_card_png(path):
    """Dilate foliage RGB into transparent pixels while preserving original alpha."""
    im = Image.open(path).convert("RGBA")
    orig_alpha = im.getchannel("A")
    cur = im
    for step in (1, 1, 2, 2, 4, 4, 8, 8):
        for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
            shifted = ImageChops.offset(cur, dx, dy)
            cur = Image.alpha_composite(shifted, cur)
    cur.putalpha(orig_alpha)
    buf = io.BytesIO()
    cur.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def expand_scatter_globs(layout, root):
    for g in layout.get("scatter", []) or []:
        raw_files = g.get("files", [])
        raw_weights = g.get("weights")
        has_weights = isinstance(raw_weights, list) and len(raw_weights) == len(raw_files)
        new_files, new_weights = [], []
        for idx, entry in enumerate(raw_files):
            w = raw_weights[idx] if has_weights else 1
            if glob.has_magic(entry):
                matches = sorted(glob.glob(os.path.join(root, entry)))
                if not matches:
                    raise FileNotFoundError(f"scatter glob matched no files: {entry}")
                for m in matches:
                    rel = os.path.relpath(m, root).replace(os.sep, "/")
                    new_files.append(rel)
                    if has_weights:
                        new_weights.append(w)
            else:
                new_files.append(entry)
                if has_weights:
                    new_weights.append(w)
        g["files"] = new_files
        if has_weights:
            g["weights"] = new_weights


def resample_heights_256(arr):
    """Bilinearly resample a 2D float32 height grid to at most 256 x 256."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"terrain heights must be 2D, got shape {arr.shape}")
    ny, nx = arr.shape
    if ny <= 256 and nx <= 256:
        return arr
    new_ny = min(ny, 256)
    new_nx = min(nx, 256)
    ry = np.linspace(0.0, ny - 1, new_ny)
    rx = np.linspace(0.0, nx - 1, new_nx)
    y0 = np.floor(ry).astype(np.int32)
    x0 = np.floor(rx).astype(np.int32)
    y1 = np.minimum(y0 + 1, ny - 1)
    x1 = np.minimum(x0 + 1, nx - 1)
    fy = (ry - y0)[:, None]
    fx = (rx - x0)[None, :]
    out = (
        arr[y0[:, None], x0[None, :]] * (1.0 - fy) * (1.0 - fx)
        + arr[y0[:, None], x1[None, :]] * (1.0 - fy) * fx
        + arr[y1[:, None], x0[None, :]] * fy * (1.0 - fx)
        + arr[y1[:, None], x1[None, :]] * fy * fx
    )
    return out.astype(np.float32)


def _outside_imgs(layout, root):
    """Embed photos used as the view outside a glowing piece (glow.outside_view.image), as JPEG."""
    import io
    from PIL import Image
    out = {}
    for pc in layout.get("pieces", []):
        ov = (pc.get("glow") or {}).get("outside_view") or {}
        f = ov.get("image")
        if f and f not in out and os.path.exists(os.path.join(root, f)):
            im = Image.open(os.path.join(root, f)).convert("RGB"); im.thumbnail((1024, 1536))
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=88); out[f] = b64(buf.getvalue())
    sh = layout.get("shelving") or {}
    for f in (sh.get("images") or []) + ([sh["book_atlas"]["image"]] if sh.get("book_atlas") else []):
        if f not in out and os.path.exists(os.path.join(root, f)):
            im = Image.open(os.path.join(root, f)).convert("RGB"); im.thumbnail((4096, 4096))
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=86); out[f] = b64(buf.getvalue())
    if sh:
        wf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "textures", sh.get("wood_texture", "wood_dark"), "color.jpg")
        if os.path.exists(wf): out["__shelving_wood"] = b64(open(wf, "rb").read())
    for ge in (layout.get("room") or {}).get("glazed_entrances") or []:
        f = ge.get("foyer_image")
        if f and f not in out and os.path.exists(os.path.join(root, f)):
            im = Image.open(os.path.join(root, f)).convert("RGB"); im.thumbnail((1536, 1024))
            buf = io.BytesIO(); im.save(buf, "JPEG", quality=88); out[f] = b64(buf.getvalue())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = os.path.abspath(a.scene_dir)
    scene_path = os.path.join(root, "scene.json")
    layout = json.load(open(scene_path))

    files = []
    lod_far = {}
    scatter_files = set()
    blender_data = None
    total_raw = 0

    bl_cfg = layout.get("blender_layout")
    if isinstance(bl_cfg, dict):
        if np is None:
            raise RuntimeError("numpy is required for blender_layout")
        pl_path = os.path.join(root, bl_cfg["placements"])
        placements = json.load(open(pl_path))
        bcam = placements["camera"]
        bpos = bcam["pos"]
        layout["camera"] = {
            "pos": [float(bpos[0]), float(bpos[2]), float(-bpos[1])],
            "pitch_up_deg": float(bcam.get("pitch_deg", 0.0)),
            "vfov_deg": float(bcam.get("vfov_deg", 40.0)),
        }

        h_path = os.path.join(root, bl_cfg["heights"])
        raw_h = np.load(h_path)
        h_grid = resample_heights_256(raw_h)
        ny, nx = h_grid.shape
        h_bytes = h_grid.astype("<f4").tobytes()
        total_raw += len(h_bytes)
        print(f"  grid  {bl_cfg['heights']:28s} {len(h_bytes) / 1e6:6.2f} MB ({raw_h.shape[1]}x{raw_h.shape[0]} -> {nx}x{ny})")

        raw_plants = placements.get("plants") or []
        type_map = {}
        plant_types = []
        n_plants = len(raw_plants)
        type_idx_arr = np.empty(n_plants, dtype="<u2")
        plant_data_arr = np.empty((n_plants, 5), dtype="<f4")

        for i, pl in enumerate(raw_plants):
            asset, variant, bx, by, bz, yaw_deg, scale = pl
            key = (str(asset), str(variant))
            ti = type_map.get(key)
            if ti is None:
                ti = len(plant_types)
                type_map[key] = ti
                near_f = f"meshes/{asset}_{variant}_near.glb"
                far_f = f"meshes/{asset}_{variant}_far.glb"
                if not os.path.isfile(os.path.join(root, near_f)):
                    raise FileNotFoundError(f"missing plant mesh: {near_f}")
                has_far = os.path.isfile(os.path.join(root, far_f))
                plant_types.append({"near": near_f, "far": far_f if has_far else None})
                files.append(near_f)
                scatter_files.add(near_f)
                if has_far:
                    lod_far[near_f] = far_f
                    files.append(far_f)
                    scatter_files.add(far_f)
            type_idx_arr[i] = ti
            plant_data_arr[i, 0] = float(bx)
            plant_data_arr[i, 1] = float(bz)
            plant_data_arr[i, 2] = float(-by)
            plant_data_arr[i, 3] = math.radians(float(yaw_deg))
            plant_data_arr[i, 4] = float(scale)

        tidx_bytes = type_idx_arr.tobytes()
        pdata_bytes = plant_data_arr.tobytes()
        total_raw += len(tidx_bytes) + len(pdata_bytes)
        print(f"  plant {n_plants} instances ({len(plant_types)} types)   {(len(tidx_bytes) + len(pdata_bytes)) / 1e6:6.2f} MB")

        blender_data = {
            "ground_color": placements.get("ground_color", "#27352a"),
            "lod_far_m": float(bl_cfg.get("lod_far_m", 90.0)),
            "foliage_rgb": bl_cfg.get("foliage_rgb"),
            "terrain": {
                "nx": int(nx),
                "ny": int(ny),
                "x": [float(bl_cfg["terrain_x"][0]), float(bl_cfg["terrain_x"][1])],
                "y": [float(bl_cfg["terrain_y"][0]), float(bl_cfg["terrain_y"][1])],
                "heights": b64(h_bytes),
            },
            "plant_types": plant_types,
            "plant_count": n_plants,
            "plant_type_idx": b64(tidx_bytes),
            "plant_data": b64(pdata_bytes),
        }
    else:
        expand_scatter_globs(layout, root)
        for p in layout.get("pieces", []) or []:
            f = p["file"]
            far_f = far_sibling(f)
            has_far = bool(far_f and os.path.isfile(os.path.join(root, far_f)))
            lod = p.get("lod")
            if lod == "far" and has_far:
                lod_far[f] = far_f
                files.append(far_f)
            elif lod == "near":
                files.append(f)
            else:
                files.append(f)
                if has_far:
                    lod_far[f] = far_f
                    files.append(far_f)
            tab_f = ((p.get("arc_array") or {}).get("seat_model") or {}).get("tablet_file")
            if not tab_f:
                pass
            if tab_f:
                files.append(tab_f)
        for pr in layout.get("props", []) or []:
            if isinstance(pr, dict) and pr.get("file"):
                files.append(pr["file"])
        for g in layout.get("scatter", []) or []:
            for f in g.get("files", []):
                files.append(f)
                scatter_files.add(f)
                if "_near.glb" in f:
                    far_f = f.replace("_near.glb", "_far.glb")
                    if os.path.isfile(os.path.join(root, far_f)):
                        lod_far[f] = far_f
                        files.append(far_f)
                        scatter_files.add(far_f)
        if layout.get("assets") and layout["assets"].get("file"):
            files.append(layout["assets"]["file"])

    glbs = {}
    cards = {}
    foliage_mean = {}
    for f in files:
        if f.lower().endswith(".png"):
            if f not in cards:
                fpath = os.path.join(root, f)
                raw = dilate_card_png(fpath)
                cards[f] = b64(raw)
                total_raw += len(raw)
                if f in scatter_files:
                    with Image.open(fpath) as im:
                        sr, sg, sb, cnt = _linear_mean_opaque_from_image(im)
                        if cnt > 0:
                            foliage_mean[f] = [sr / cnt, sg / cnt, sb / cnt]
                print(f"  card  {f:28s} {len(raw) / 1e6:6.2f} MB")
        else:
            if f not in glbs:
                raw = open(os.path.join(root, f), "rb").read()
                glbs[f] = b64(raw)
                total_raw += len(raw)
                if f in scatter_files:
                    fm = measure_glb_foliage_mean(raw)
                    if fm is not None:
                        foliage_mean[f] = fm
                print(f"  glb   {f:28s} {len(raw) / 1e6:6.2f} MB")

    sky_jpg = ""
    sky_cfg = layout.get("sky")
    if isinstance(sky_cfg, dict) and sky_cfg.get("mode") == "hdri" and not layout.get("room"):
        sky_file = sky_cfg.get("file", "")
        sky_path = os.path.join(root, sky_file) if sky_file else ""
        if sky_file and os.path.isfile(sky_path):
            raw_sky = open(sky_path, "rb").read()
            sky_jpg = b64(raw_sky)
            total_raw += len(raw_sky)
            print(f"  sky   {sky_file:28s} {len(raw_sky) / 1e6:6.2f} MB")
        else:
            print(f"  WARNING: sky file missing ({sky_file!r}); falling back to fog mode")
            sky_cfg["mode"] = "fog"

    terrain_tex = ""
    terrain_tex_mean = None
    terrain_cfg = layout.get("terrain")
    if isinstance(terrain_cfg, dict) and terrain_cfg.get("texture") and not layout.get("room") and not bl_cfg:
        tex_file = terrain_cfg["texture"]
        tex_path = os.path.join(root, tex_file)
        if not os.path.isfile(tex_path):
            raise FileNotFoundError(f"terrain texture missing: {tex_file}")
        raw_tex = open(tex_path, "rb").read()
        terrain_tex = b64(raw_tex)
        total_raw += len(raw_tex)
        with Image.open(io.BytesIO(raw_tex)) as im:
            rgb_im = im.convert("RGB")
            if np is not None:
                arr = np.asarray(rgb_im, dtype=np.uint8)
                lut = np.asarray(_SRGB_TO_LIN, dtype=np.float64)
                lin = lut[arr]
                terrain_tex_mean = [round(float(lin[:, :, c].mean()), 6) for c in range(3)]
            else:
                raw_rgb = rgb_im.tobytes()
                lut = _SRGB_TO_LIN
                n_px = max(1, len(raw_rgb) // 3)
                sr = sg = sb = 0.0
                for i in range(0, len(raw_rgb), 3):
                    sr += lut[raw_rgb[i]]
                    sg += lut[raw_rgb[i + 1]]
                    sb += lut[raw_rgb[i + 2]]
                terrain_tex_mean = [round(sr / n_px, 6), round(sg / n_px, 6), round(sb / n_px, 6)]
        print(f"  gtex  {tex_file:28s} {len(raw_tex) / 1e6:6.2f} MB mean={terrain_tex_mean}")

    room_floor_tex = ""
    room_wall_tex = ""
    room_pbr = None
    room_cfg = layout.get("room")
    if isinstance(room_cfg, dict) and not bl_cfg:
        ft = room_cfg.get("floor_texture")
        if ft:
            ft_path = os.path.join(root, ft)
            if os.path.isfile(ft_path):
                raw_ft = open(ft_path, "rb").read()
                mime = "image/png" if ft.lower().endswith(".png") else "image/jpeg"
                room_floor_tex = f"data:{mime};base64,{b64(raw_ft)}"
                total_raw += len(raw_ft)
                print(f"  rflor {ft:28s} {len(raw_ft) / 1e6:6.2f} MB")
            else:
                print(f"  WARNING: room floor_texture missing ({ft!r})")
        wt = room_cfg.get("wall_texture")
        if wt:
            wt_path = os.path.join(root, wt)
            if os.path.isfile(wt_path):
                raw_wt = open(wt_path, "rb").read()
                mime = "image/png" if wt.lower().endswith(".png") else "image/jpeg"
                room_wall_tex = f"data:{mime};base64,{b64(raw_wt)}"
                total_raw += len(raw_wt)
                print(f"  rwall {wt:28s} {len(raw_wt) / 1e6:6.2f} MB")
            else:
                print(f"  WARNING: room wall_texture missing ({wt!r})")
        wp_cfg = room_cfg.get("wall_panels")
        has_wall_panels = isinstance(wp_cfg, dict) or wp_cfg is True
        wp_tex_name = (wp_cfg.get("texture") if isinstance(wp_cfg, dict) else None) or "metal_brushed"
        glazed_cfg = room_cfg.get("glazed_entrances")
        has_glazed = isinstance(glazed_cfg, list) and len(glazed_cfg) > 0
        has_floor_mat = isinstance(room_cfg.get("floor_material"), dict) and bool(room_cfg["floor_material"].get("texture"))
        if isinstance(room_cfg.get("back_arc"), dict) or has_wall_panels or has_glazed:
            tex_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "textures")
            pbr_sets = {}
            if isinstance(room_cfg.get("back_arc"), dict):
                pbr_sets["walls"] = wp_tex_name if has_wall_panels else room_cfg.get("wall_pbr", "concrete")
                if not has_floor_mat:
                    pbr_sets["floor"] = room_cfg.get("floor_pbr", "fabric_weave_grey")
                pbr_sets["ceiling"] = room_cfg.get("ceiling_pbr", "plaster")
            elif has_wall_panels:
                pbr_sets["walls"] = wp_tex_name
            if has_glazed:
                for ge in glazed_cfg:
                    if isinstance(ge, dict):
                        wt_name = ge.get("wood_texture") or "wood_caramel"
                        pbr_sets[f"wood:{wt_name}"] = wt_name
            room_pbr = {}
            for slot, set_name in pbr_sets.items():
                set_dir = os.path.join(tex_root, set_name)
                if not os.path.isdir(set_dir):
                    continue
                entry = {}
                slot_bytes = 0
                for map_key in ("color", "normal", "roughness"):
                    mp = os.path.join(set_dir, f"{map_key}.jpg")
                    if os.path.isfile(mp):
                        raw_m = open(mp, "rb").read()
                        entry[map_key] = f"data:image/jpeg;base64,{b64(raw_m)}"
                        slot_bytes += len(raw_m)
                        if map_key == "color":
                            entry["mean_lin"] = _image_mean_lin(raw_m)
                if entry:
                    room_pbr[slot] = entry
                    total_raw += slot_bytes
                    print(f"  rpbr  {slot}:{set_name:22s} {slot_bytes / 1e6:6.2f} MB")

    surface_pbr = None
    if not bl_cfg:
        surf_requests = {}

        def _req_surf_pbr(cfg):
            if not isinstance(cfg, dict):
                return
            tname = cfg.get("texture")
            if not tname:
                return
            desat = max(0.0, min(1.0, float(cfg.get("desaturate", 0.0) or 0.0)))
            surf_requests[f"{tname}|{desat:.3f}"] = (tname, desat)

        room_fm = room_cfg.get("floor_material") if isinstance(room_cfg, dict) else None
        _req_surf_pbr(room_fm)
        for p in layout.get("pieces", []) or []:
            aa = p.get("arc_array")
            if isinstance(aa, dict) and isinstance(aa.get("step_material"), dict):
                merged = dict(room_fm) if isinstance(room_fm, dict) else {}
                merged.update(aa["step_material"])
                _req_surf_pbr(merged)
            if isinstance(aa, dict):
                sm_cfg = aa.get("seat_model") if isinstance(aa.get("seat_model"), dict) else {}
                st_cfg = aa.get("aisle_stairs") if isinstance(aa.get("aisle_stairs"), dict) else {}
                for sub in (sm_cfg.get("wood"), sm_cfg.get("fabric"), st_cfg.get("material")):
                    _req_surf_pbr(sub)
        for bx in layout.get("boxes", []) or []:
            if isinstance(bx, dict):
                _req_surf_pbr(bx.get("material"))
        gt_cfg = layout.get("grass_tint") if isinstance(layout.get("grass_tint"), dict) else {}
        _req_surf_pbr(gt_cfg.get("material"))
        _req_surf_pbr(gt_cfg.get("rock_material"))

        if surf_requests:
            tex_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "textures")
            surface_pbr = {}
            for key, (set_name, desat) in sorted(surf_requests.items()):
                set_dir = os.path.join(tex_root, set_name)
                if not os.path.isdir(set_dir):
                    print(f"  WARNING: surface PBR texture set missing ({set_name!r})")
                    continue
                entry = {}
                slot_bytes = 0
                for map_key in ("color", "normal", "roughness"):
                    mp = os.path.join(set_dir, f"{map_key}.jpg")
                    if not os.path.isfile(mp):
                        continue
                    if map_key == "color" and desat > 1e-4:
                        with Image.open(mp) as im_c:
                            rgb_im = im_c.convert("RGB")
                            gray_im = rgb_im.convert("L").convert("RGB")
                            out_im = gray_im if desat >= 0.9999 else Image.blend(rgb_im, gray_im, desat)
                            buf = io.BytesIO()
                            out_im.save(buf, "JPEG", quality=90)
                            raw_m = buf.getvalue()
                    else:
                        raw_m = open(mp, "rb").read()
                    entry[map_key] = f"data:image/jpeg;base64,{b64(raw_m)}"
                    slot_bytes += len(raw_m)
                    if map_key == "color":
                        entry["mean_lin"] = _image_mean_lin(raw_m)
                if entry:
                    surface_pbr[key] = entry
                    total_raw += slot_bytes
                    print(f"  spbr  {key:28s} {slot_bytes / 1e6:6.2f} MB")

    piece_pbr = None
    if not bl_cfg:
        piece_pbr_names = set()
        for p in layout.get("pieces", []) or []:
            pz = p.get("pbr_zones")
            if isinstance(pz, dict):
                w_cfg = pz.get("wood") if isinstance(pz.get("wood"), dict) else {}
                f_cfg = pz.get("fabric") if isinstance(pz.get("fabric"), dict) else {}
                m_cfg = pz.get("metal") if isinstance(pz.get("metal"), dict) else {}
                piece_pbr_names.add(w_cfg.get("texture") or "wood_caramel")
                piece_pbr_names.add(f_cfg.get("texture") or "fabric_weave_grey")
                if m_cfg.get("texture"):
                    piece_pbr_names.add(m_cfg["texture"])
        if piece_pbr_names:
            tex_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "textures")
            piece_pbr = {}
            for set_name in sorted(piece_pbr_names):
                set_dir = os.path.join(tex_root, set_name)
                if not os.path.isdir(set_dir):
                    print(f"  WARNING: piece PBR texture set missing ({set_name!r})")
                    continue
                entry = {}
                slot_bytes = 0
                for map_key in ("color", "normal", "roughness"):
                    mp = os.path.join(set_dir, f"{map_key}.jpg")
                    if os.path.isfile(mp):
                        raw_m = open(mp, "rb").read()
                        entry[map_key] = f"data:image/jpeg;base64,{b64(raw_m)}"
                        slot_bytes += len(raw_m)
                        if map_key == "color":
                            with Image.open(io.BytesIO(raw_m)) as im_c:
                                rgb_im = im_c.convert("RGB")
                                if np is not None:
                                    arr = np.asarray(rgb_im, dtype=np.uint8)
                                    lut = np.asarray(_SRGB_TO_LIN, dtype=np.float64)
                                    lin = lut[arr]
                                    entry["mean_lin"] = [round(float(lin[:, :, c].mean()), 6) for c in range(3)]
                                else:
                                    raw_rgb = rgb_im.tobytes()
                                    lut = _SRGB_TO_LIN
                                    n_px = max(1, len(raw_rgb) // 3)
                                    sr = sg = sb = 0.0
                                    for i in range(0, len(raw_rgb), 3):
                                        sr += lut[raw_rgb[i]]
                                        sg += lut[raw_rgb[i + 1]]
                                        sb += lut[raw_rgb[i + 2]]
                                    entry["mean_lin"] = [round(sr / n_px, 6), round(sg / n_px, 6), round(sb / n_px, 6)]
                if entry:
                    piece_pbr[set_name] = entry
                    total_raw += slot_bytes
                    print(f"  ppbr  {set_name:28s} {slot_bytes / 1e6:6.2f} MB")

    photo = {"data": "", "w": 3, "h": 2}
    photo_cdf = None
    want_sky_from_photo = isinstance(sky_cfg, dict) and sky_cfg.get("mode") == "fog" and bool(sky_cfg.get("from_photo"))
    grade_cfg = layout.get("grade")
    want_grade_photo = isinstance(grade_cfg, dict) and bool(grade_cfg.get("match_photo"))

    if layout.get("photo"):
        im_full = Image.open(os.path.join(root, layout["photo"])).convert("RGB")
        if want_sky_from_photo:
            if np is None:
                raise RuntimeError("numpy is required for sky.from_photo")
            arr = np.asarray(im_full, dtype=np.uint8)
            top_h = max(1, round(arr.shape[0] * 0.12))
            med = np.median(arr[:top_h, :, :], axis=(0, 1))
            r, g, b = (int(round(float(v))) for v in med)
            fog_hex = f"#{r:02x}{g:02x}{b:02x}"
            sky_cfg["color"] = fog_hex
            print(f"  sky   from_photo median top 12%    {fog_hex} (rgb {r},{g},{b})")
        if want_grade_photo:
            if np is None:
                raise RuntimeError("numpy is required for grade.match_photo")
            w256 = 256
            h256 = max(1, round(im_full.height * w256 / im_full.width))
            im256 = im_full.resize((w256, h256), Image.LANCZOS)
            a256 = np.asarray(im256, dtype=np.uint8)
            cdfs = []
            p50 = []
            for c in range(3):
                hist = np.bincount(a256[:, :, c].ravel(), minlength=256).astype(np.float64)
                cdf = np.cumsum(hist) / float(max(1.0, hist.sum()))
                cdfs.append([round(float(v), 6) for v in cdf])
                p50.append(int(np.searchsorted(cdf, 0.5)))
            photo_cdf = cdfs
            print(f"  grade photo cdf (256x{h256})         p50={p50}")

        im = im_full
        if im.width > 1280:
            im = im.resize((1280, round(im.height * 1280 / im.width)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
        raw_p = buf.getvalue()
        total_raw += len(raw_p)
        photo = {"data": b64(raw_p), "w": im.width, "h": im.height}
        print(f"  photo {layout['photo']:28s} {len(raw_p) / 1e6:6.2f} MB ({im.width}x{im.height})")
    else:
        if want_sky_from_photo:
            raise ValueError("sky.from_photo requires layout.photo")
        if want_grade_photo:
            raise ValueError("grade.match_photo requires layout.photo")

    print(f"  total embedded                     {total_raw / 1e6:6.2f} MB ({len(glbs)} meshes, {len(cards)} cards)")
    data = json.dumps({
        "layout": layout,
        "glbs": glbs,
        "cards": cards,
        "photo": photo,
        "lod_far": lod_far,
        "sky_jpg": sky_jpg,
        "terrain_tex": terrain_tex,
        "terrain_tex_mean": terrain_tex_mean,
        "room_floor_tex": room_floor_tex,
        "room_wall_tex": room_wall_tex,
        "room_pbr": room_pbr,
        "surface_pbr": surface_pbr,
        "piece_pbr": piece_pbr,
        "foliage_mean": foliage_mean,
        "blender_layout": blender_data,
        "photo_cdf": photo_cdf,
        "outside_imgs": _outside_imgs(layout, root),
    }).replace("</", "<\\/")
    html = TEMPLATE.replace("/*__DATA__*/null", data)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        f.write(html)
    print(f"  wrote {a.out}  {os.path.getsize(a.out) / 1e6:.2f} MB")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scene viewer</title>
<style>
html,body{margin:0;height:100%;overflow:hidden;background:#222;font:13px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
canvas{display:block;position:relative;z-index:0}
#panel{display:none;position:fixed;left:10px;top:10px;background:rgba(20,22,28,.72);color:#eee;padding:8px 10px;border-radius:8px;z-index:20}
#panelRow{display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px;margin-bottom:4px}
#btns{display:flex;flex-wrap:wrap;align-items:center;gap:4px}
#panel button{font:inherit;margin:0;padding:4px 9px;border:0;border-radius:5px;background:#3a3f4b;color:#eee;cursor:pointer}
#panel button.on{background:#d98a4a;color:#111}
#refCtrl{display:inline-flex;align-items:center;gap:8px;padding-left:6px;border-left:1px solid rgba(255,255,255,.18)}
#refCtrl label{display:inline-flex;align-items:center;gap:4px;margin:0;cursor:pointer;white-space:nowrap}
#refCtrl input[type=range]{width:78px;margin:0;accent-color:#d98a4a;cursor:pointer}
#refOpacityVal{font-variant-numeric:tabular-nums;font-size:11px;opacity:.85;min-width:28px}
#stat{opacity:.75;font-size:11px}
#lightWrap{display:none;position:fixed;right:10px;top:10px;z-index:25;flex-direction:column;align-items:flex-end;color:#eee;user-select:none}
#lightToggle{font:inherit;padding:5px 10px;border:1px solid rgba(255,255,255,.16);border-radius:7px;background:rgba(20,22,28,.78);color:#eee;cursor:pointer;backdrop-filter:blur(6px)}
#lightToggle.on{background:#d98a4a;color:#111;border-color:#d98a4a}
#lightBody{display:none;margin-top:6px;width:248px;max-height:calc(100vh - 56px);overflow-y:auto;background:rgba(20,22,28,.84);border:1px solid rgba(255,255,255,.12);border-radius:8px;padding:9px 11px;backdrop-filter:blur(6px);box-sizing:border-box}
#lightWrap.open #lightBody{display:block}
.lt-row{margin-bottom:7px}
.lt-head{display:flex;justify-content:space-between;align-items:baseline;font-size:11.5px;margin-bottom:2px;gap:8px}
.lt-head span:first-child{opacity:.9}
.lt-val{font-variant-numeric:tabular-nums;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;opacity:.85}
.lt-row input[type=range]{width:100%;margin:0;accent-color:#d98a4a;cursor:pointer}
.lt-actions{display:flex;gap:6px;margin-top:8px;padding-top:7px;border-top:1px solid rgba(255,255,255,.12)}
.lt-actions button{flex:1;font:inherit;font-size:12px;padding:5px 8px;border:0;border-radius:5px;background:#3a3f4b;color:#eee;cursor:pointer}
.lt-actions button:hover{background:#4a5161}
#cmp{position:fixed;top:50%;left:50%;height:100%;width:auto;max-width:none;transform:translate(-50%,-50%);opacity:.5;pointer-events:none;user-select:none;-webkit-user-select:none;display:none;z-index:10}
#load{position:fixed;inset:0;display:flex;align-items:center;justify-content:center;color:#ddd;z-index:15;pointer-events:none}
</style>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"}}</script>
</head><body>
<div id="panel"><div id="panelRow"><div id="btns"></div><div id="refCtrl"><label><input type="checkbox" id="cmpBox"> Reference</label><label>Opacity <input type="range" id="refOpacity" min="0" max="100" value="50"><span id="refOpacityVal">50%</span></label></div></div><div id="stat">loading</div></div>
<div id="lightWrap"><button id="lightToggle" type="button" aria-expanded="false">Light</button><div id="lightBody"><div id="lightSliders"></div><div class="lt-actions"><button id="lightReset" type="button">Reset</button><button id="lightCopy" type="button">Copy values</button></div></div></div>
<img id="cmp" alt=""><div id="load">Loading scene…</div>
<script>window.__DATA = /*__DATA__*/null;</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const D = window.__DATA, L = D.layout, rad = THREE.MathUtils.degToRad;
const BL = D.blender_layout || null;
const ROOM = BL ? null : (L.room || null);
const SKY = L.sky || { mode: 'sunset' };
const HDRI_MODE = !ROOM && SKY.mode === 'hdri' && !!D.sky_jpg;
const FOG_MODE = !ROOM && SKY.mode === 'fog';
const HAS_SEA = !ROOM && L.sea !== false;
const SEA_Y = L.sea_level_m ?? 0;
const GRADE = L.grade || null;
const GRADE_ON = !!GRADE;
const BLOOM = (D.layout && D.layout.bloom && typeof D.layout.bloom === 'object') ? D.layout.bloom : null;
const LIGHTING = L.lighting || {};
const LIGHT_AMB = LIGHTING.ambient != null ? Number(LIGHTING.ambient) : 1.0;
const LIGHT_EXP = LIGHTING.exposure != null ? Number(LIGHTING.exposure) : 1.0;
const SUN_CFG = L.sun || { azimuth_deg: -125, elevation_deg: 10 };
const az = rad(SUN_CFG.azimuth_deg), el = rad(SUN_CFG.elevation_deg);
const SUN = new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el)).normalize();

function b64ToBytes(s) {
  const bin = atob(s);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return u8;
}

const GLSL = /* glsl */`
uniform float uTime; uniform vec3 uSunDir; uniform vec3 uFogCol; uniform float uFogMode; uniform float uLinearOut;
float hash(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
vec3 toLin(vec3 c){ c = clamp(c, 0.0, 1.0); return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c)); }
vec3 skyBase(vec3 d){
  float y = clamp(d.y, 0.0, 1.0);
  if (uFogMode > 0.5) return mix(uFogCol, min(vec3(1.0), uFogCol * 1.08 + 0.03), smoothstep(0.0, 0.85, y));
  float w = pow(0.5 + 0.5 * dot(normalize(d.xz + 1e-5), normalize(uSunDir.xz + 1e-5)), 3.0);
  float t1 = smoothstep(0.0, 0.20, y), t2 = smoothstep(0.04, 0.36, y);
  vec3 warm = mix(vec3(0.96, 0.78, 0.53), vec3(0.85, 0.78, 0.70), t1);
  vec3 cool = mix(vec3(0.97, 0.76, 0.56), vec3(0.87, 0.76, 0.67), t1);
  vec3 c = mix(mix(cool, warm, w), vec3(0.71, 0.68, 0.71), t2);
  c += vec3(0.30, 0.16, 0.04) * pow(max(dot(d, uSunDir), 0.0), 12.0);
  return c;
}
vec3 sky(vec3 d){
  if (uFogMode > 0.5) return skyBase(d);
  float s = max(dot(d, uSunDir), 0.0);
  return skyBase(d) + vec3(1.0, 0.85, 0.60) * (0.25 * pow(s, 200.0) + smoothstep(0.99985, 0.99995, s));
}`;

const renderer = new THREE.WebGLRenderer({ antialias: true, stencil: true });
renderer.localClippingEnabled = true;
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = (L.exposure ?? 1.0) * LIGHT_EXP;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const SOFT_SHADOWS = !!(L.room && L.room.soft_shadows);
if (SOFT_SHADOWS) renderer.shadowMap.type = L.room.soft_shadows.type === 'vsm' ? THREE.VSMShadowMap : (L.room.soft_shadows.type === 'pcss' ? THREE.BasicShadowMap : THREE.PCFShadowMap);
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const horizonColor = new THREE.Color(
  FOG_MODE ? (SKY.color || '#eef0ea') : (HDRI_MODE ? (SKY.color || '#c9d0dc') : '#e6c39a')
);
const fogColor = horizonColor.clone();
if (!ROOM) {
  if (FOG_MODE) {
    scene.fog = new THREE.FogExp2(horizonColor, SKY.density ?? 0.01);
    if (SKY.from_photo) document.body.style.background = SKY.color || '#eef0ea';
  } else if (HDRI_MODE && (SKY.density ?? 0) > 0) {
    scene.fog = new THREE.FogExp2(horizonColor, SKY.density);
  } else {
    scene.fog = new THREE.FogExp2(horizonColor, 0.00045);
  }
}

const CAM = L.camera || {};
const CAM_POS = CAM.position || CAM.pos || [0, 0, 0];
const CAM_TGT = CAM.target || CAM.look_at || CAM.lookAt || null;
const HAS_EXPLICIT_CAM = !!((CAM.position || CAM.pos) && CAM_TGT);
const _rawFov = CAM.fov ?? CAM.fov_deg ?? CAM.vfov_deg;
const CAM_FOV = (_rawFov != null && Number(_rawFov) > 0) ? Number(_rawFov) : (HAS_EXPLICIT_CAM ? 55 : 40);
const CAM_SHIFT_Y = (CAM.shift_y != null && Number.isFinite(Number(CAM.shift_y))) ? Number(CAM.shift_y) : 0;
if (L.camera && !L.camera.pos) L.camera.pos = CAM_POS;
const explicitCamDist = HAS_EXPLICIT_CAM
  ? new THREE.Vector3().fromArray(CAM_POS).distanceTo(new THREE.Vector3().fromArray(CAM_TGT))
  : 0;
let isExplicitPhotoView = false;
let isPhotoView = false;

const camera = new THREE.PerspectiveCamera(CAM_FOV, innerWidth / innerHeight, HAS_EXPLICIT_CAM ? 0.05 : 0.1, 20000);
function applyPhotoViewOffset(isPhoto) {
  if (isPhoto && Math.abs(CAM_SHIFT_Y) > 1e-6) {
    const w = Math.max(1, innerWidth), h = Math.max(1, innerHeight);
    camera.setViewOffset(w, h, 0, -CAM_SHIFT_Y * h, w, h);
  } else {
    camera.clearViewOffset();
  }
}
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxDistance = HAS_EXPLICIT_CAM ? Math.max(1200, explicitCamDist * 4) : 1200;
controls.addEventListener('start', () => { isExplicitPhotoView = false; camera.up.set(0, 1, 0); });

const fogSrgb = new THREE.Vector3();
{ const c = horizonColor.clone().convertLinearToSRGB(); fogSrgb.set(c.r, c.g, c.b); }
const U = {
  uTime: { value: 0 }, uSunDir: { value: SUN.clone() },
  uFogCol: { value: fogSrgb }, uFogMode: { value: FOG_MODE ? 1 : 0 }, uLinearOut: { value: GRADE_ON ? 1 : 0 },
};
let dome = null, seaMesh = null, seaNormTex = null, farLandMesh = null, sunLight = null;
let hemiIntensity = 0.7;
const ambientLights = [], secondaryLights = [], shadowLights = [], glowControls = [], lampEmissives = [];
const tableReflMats = [], chairReflMats = [], tableReflObjs = [];
const lampHolders = [], woodRoots = [];
const pieceTintCache = new WeakMap();
const uWoodGrain = { value: 1.0 };
const WOOD_RE = /table|chair|bookcase|shelf|shelves|window|door|desk|bench|cabinet|wood/i;
function registerWoodGrain(root, fine = false) {
  const seen = new Set(), wgBias = fine ? '2.0' : '4.5';
  root.traverse((o) => {
    if (!o.isMesh || !o.material) return;
    const list = Array.isArray(o.material) ? o.material : [o.material];
    for (const m of list) {
      if (!m || seen.has(m) || m.userData.woodGrain || !m.map || !(m.isMeshStandardMaterial || m.isMeshPhysicalMaterial)) continue;
      seen.add(m); m.userData.woodGrain = true;
      if (m.normalScale) m.userData.woodNormalBase = m.normalScale.clone();
      const prev = m.onBeforeCompile, prevKey = m.customProgramCacheKey ? m.customProgramCacheKey.bind(m) : null;
      m.onBeforeCompile = (shader, r) => {
        if (prev) prev(shader, r);
        shader.uniforms.uWoodGrain = uWoodGrain;
        shader.fragmentShader = 'uniform float uWoodGrain;\n' + shader.fragmentShader.replace('#include <map_fragment>',
          `#include <map_fragment>
          #ifdef USE_MAP
          { vec3 wgHi = texture2D(map, vMapUv).rgb; vec3 wgLo = texture2D(map, vMapUv, ${wgBias}).rgb;
            vec3 wgNew = max(wgLo + (wgHi - wgLo) * uWoodGrain, vec3(0.0));
            diffuseColor.rgb *= wgNew / max(wgHi, vec3(0.002)); }
          #endif`);
      };
      m.customProgramCacheKey = () => (prevKey ? prevKey() : '') + '|woodgrain-v1-' + wgBias;
      m.needsUpdate = true;
      woodRoots.push(m);
    }
  });
}
// under_shade: [{match, below_y, soft, factor}] darkens the part of matching pieces below a world height
// (stands in for the ambient light that a table top or seat blocks from reaching legs and aprons)
function applyUnderShade(root, name) {
  const rules = Array.isArray(L.under_shade) ? L.under_shade : [];
  const rule = rules.find((r) => r && r.match && new RegExp(r.match, 'i').test(name || ''));
  if (!rule) return;
  const y = Number(rule.below_y ?? 0.7), soft = Math.max(0.005, Number(rule.soft ?? 0.05)), f = Number(rule.factor ?? 0.5);
  const cap = Number(rule.max ?? 1000), desat = Number(rule.desaturate ?? 0);
  const seen = new Set();
  root.traverse((o) => {
    if (!o.isMesh || !o.material) return;
    const list = Array.isArray(o.material) ? o.material : [o.material];
    for (const m of list) {
      if (!m || seen.has(m) || m.userData.underShade || !(m.isMeshStandardMaterial || m.isMeshPhysicalMaterial)) continue;
      seen.add(m); m.userData.underShade = true;
      const prev = m.onBeforeCompile, prevKey = m.customProgramCacheKey ? m.customProgramCacheKey.bind(m) : null;
      m.onBeforeCompile = (shader, r) => {
        if (prev) prev(shader, r);
        shader.vertexShader = 'varying float vUsY;\n' + shader.vertexShader.replace('#include <project_vertex>', `#include <project_vertex>
          { vec4 usP = vec4(transformed, 1.0);
          #ifdef USE_INSTANCING
            usP = instanceMatrix * usP;
          #endif
            vUsY = (modelMatrix * usP).y; }`);
        shader.fragmentShader = 'varying float vUsY;\n' + shader.fragmentShader.replace('#include <opaque_fragment>',
          `{ float usK = smoothstep(${(y - soft).toFixed(3)}, ${y.toFixed(3)}, vUsY);
            vec3 usC = outgoingLight * ${f.toFixed(3)}; usC *= min(1.0, ${cap.toFixed(4)} / max(1e-4, dot(usC, vec3(0.2126, 0.7152, 0.0722))));
            usC = mix(usC, vec3(dot(usC, vec3(0.2126, 0.7152, 0.0722))), ${desat.toFixed(3)});
            outgoingLight = mix(usC, outgoingLight, usK); }
          #include <opaque_fragment>`);
      };
      m.customProgramCacheKey = () => (prevKey ? prevKey() : '') + `|undershade-${y}-${soft}-${f}-${cap}-${desat}-b`;
      m.needsUpdate = true;
    }
  });
}
let primaryLight = null, primaryLightBase = 0, baseEnvIntensity = null;
let reflCubeRT = null, reflCubeCam = null, reflPmremGen = null, reflPmremRT = null;
const sceneBox = new THREE.Box3();
const piecesBox = new THREE.Box3();
const scatterBox = new THREE.Box3();
const terrainBox = new THREE.Box3();
let outdoorBounds = null;
let forestView = null;
const scatterInstances = [];
const fogPatches = [];
const blPlantGroups = [];
const staticTopSlabMeshes = [];
const rotorEntries = [];
const lastLodCamPos = new THREE.Vector3(1e9, 1e9, 1e9);
let lastLodFarM = -1;
let lastShowTop = null;
let coverState = null;

function makeSeaNormalMap() {
  const sz = 256, c = document.createElement('canvas');
  c.width = c.height = sz;
  const ctx = c.getContext('2d'), img = ctx.createImageData(sz, sz), d = img.data;
  const tau = Math.PI * 2;
  for (let y = 0; y < sz; y++) {
    const v = (y / sz) * tau;
    for (let x = 0; x < sz; x++) {
      const u = (x / sz) * tau;
      const dx = 0.35 * Math.cos(u * 3 + v * 2) + 0.25 * Math.cos(u * 5 - v * 4 + 1.1) + 0.18 * Math.cos(u * 9 + v * 7 + 2.3);
      const dy = 0.35 * Math.cos(v * 3 - u * 1 + 0.7) + 0.25 * Math.cos(v * 6 + u * 3 + 2.0) + 0.18 * Math.cos(v * 8 - u * 6 + 0.4);
      const nx = -dx * 0.25, ny = -dy * 0.25, nz = 1;
      const inv = 1 / Math.hypot(nx, ny, nz);
      const o = (y * sz + x) * 4;
      d[o] = Math.round((nx * inv * 0.5 + 0.5) * 255);
      d[o + 1] = Math.round((ny * inv * 0.5 + 0.5) * 255);
      d[o + 2] = Math.round((nz * inv * 0.5 + 0.5) * 255);
      d[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(800, 800);
  t.needsUpdate = true;
  return t;
}

// ---------- full-screen grade & colour-adjustment pass ----------
let gradeRT = null, gradeScene = null, gradeCam = null, gradeMat = null, lutData = null, lutTex = null;
const postTweaks = { contrast: 1.0, saturation: 1.0, temperature: 0.0, grain: 0.0, dof: 0.0, focus: 8.0 };
function isPostActive() {
  return GRADE_ON || !!BLOOM || Math.abs(postTweaks.contrast - 1.0) > 1e-4 || Math.abs(postTweaks.saturation - 1.0) > 1e-4 || Math.abs(postTweaks.temperature) > 1e-4 || postTweaks.grain > 1e-4 || postTweaks.dof > 1e-4;
}
function ensurePostPass() {
  if (gradeRT) return;
  const dpr = renderer.getPixelRatio();
  const rw = Math.max(1, Math.floor(innerWidth * dpr));
  const rh = Math.max(1, Math.floor(innerHeight * dpr));
  gradeRT = new THREE.WebGLRenderTarget(rw, rh, {
    type: THREE.HalfFloatType,
    samples: renderer.capabilities.isWebGL2 ? 4 : 0,
    stencilBuffer: true,
  });
  gradeRT.depthTexture = new THREE.DepthTexture(rw, rh);
  gradeRT.depthTexture.format = THREE.DepthStencilFormat; gradeRT.depthTexture.type = THREE.UnsignedInt248Type;
  lutData = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    lutData[i * 4] = i; lutData[i * 4 + 1] = i; lutData[i * 4 + 2] = i; lutData[i * 4 + 3] = 255;
  }
  lutTex = new THREE.DataTexture(lutData, 256, 1, THREE.RGBAFormat, THREE.UnsignedByteType);
  lutTex.minFilter = THREE.LinearFilter;
  lutTex.magFilter = THREE.LinearFilter;
  lutTex.wrapS = THREE.ClampToEdgeWrapping;
  lutTex.wrapT = THREE.ClampToEdgeWrapping;
  lutTex.generateMipmaps = false;
  lutTex.colorSpace = THREE.NoColorSpace;
  lutTex.needsUpdate = true;

  gradeScene = new THREE.Scene();
  gradeCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  gradeMat = new THREE.ShaderMaterial({
    uniforms: {
      tScene: { value: gradeRT.texture },
      tLut: { value: lutTex },
      uExposure: { value: renderer.toneMappingExposure },
      uStrength: { value: 0 },
      uVignette: { value: 0 },
      uContrast: { value: postTweaks.contrast },
      uSaturation: { value: postTweaks.saturation },
      uTemperature: { value: postTweaks.temperature },
      uGrain: { value: 0 }, uGrainTime: { value: 0 },
      tDepth: { value: gradeRT.depthTexture }, uBloom: { value: new THREE.Vector3(BLOOM ? Number(BLOOM.strength ?? 0.35) : 0, BLOOM ? Number(BLOOM.radius ?? 0.06) : 0.06, BLOOM ? Number(BLOOM.threshold ?? 0.9) : 0.9) }, uDof: { value: 0 }, uFocus: { value: 8 }, uNearFar: { value: new THREE.Vector2(0.1, 1000) }, uRes: { value: new THREE.Vector2(rw, rh) },
    },
    depthTest: false, depthWrite: false, toneMapped: false,
    vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`,
    fragmentShader: `
      uniform sampler2D tScene; uniform sampler2D tLut; uniform float uExposure; uniform float uStrength; uniform float uVignette;
      uniform float uContrast; uniform float uSaturation; uniform float uTemperature; uniform float uGrain; uniform float uGrainTime;
      uniform sampler2D tDepth; uniform float uDof; uniform float uFocus; uniform vec2 uNearFar; uniform vec2 uRes; uniform vec3 uBloom;
      varying vec2 vUv;
      float linDepth(vec2 uv){ float z = texture2D(tDepth, uv).x * 2.0 - 1.0; return 2.0 * uNearFar.x * uNearFar.y / (uNearFar.y + uNearFar.x - z * (uNearFar.y - uNearFar.x)); }
      float cocAt(float d){ return min(uDof * 0.012 * uRes.y * abs(d - uFocus) / max(d, 0.05), 0.03 * uRes.y); }
      vec3 sceneCol(vec2 uv){
        vec3 c0 = max(texture2D(tScene, uv).rgb, vec3(0.0));
        if (uDof <= 0.0001) return c0;
        float d0 = linDepth(uv), c = cocAt(d0), R = 0.03 * uRes.y * min(1.0, uDof);
        vec3 acc = c0; float wsum = 1.0;
        for (int i = 1; i < 40; i++) {
          float fi = float(i); float rr = sqrt(fi / 40.0) * R; float an = fi * 2.39996323;
          vec2 o = vec2(cos(an), sin(an)) * rr / uRes;
          float di = linDepth(uv + o), ci = cocAt(di);
          if (di > d0) ci = min(ci, c * 2.0);
          float w = smoothstep(rr - 1.0, rr + 1.0, ci);
          acc += min(max(texture2D(tScene, uv + o).rgb, vec3(0.0)), vec3(8.0)) * w; wsum += w;
        }
        return acc / wsum;
      }
      float hash(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
      vec3 RRTAndODTFit(vec3 v){ return (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081); }
      vec3 ACESFilmic(vec3 color){
        const mat3 A = mat3(vec3(0.59719,0.07600,0.02840),vec3(0.35458,0.90834,0.13383),vec3(0.04823,0.01566,0.83777));
        const mat3 B = mat3(vec3(1.60475,-0.10208,-0.00327),vec3(-0.53108,1.10813,-0.07276),vec3(-0.07367,-0.00605,1.07602));
        return clamp(B * RRTAndODTFit(A * (color * (uExposure / 0.6))), 0.0, 1.0);
      }
      vec3 toSrgb(vec3 c){ c = clamp(c, 0.0, 1.0); return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c)); }
      void main(){
        vec3 hdr = sceneCol(vUv);
        // bloom: {strength, radius, threshold}: a soft glow gathered from the bright parts of the picture around each pixel
        if (uBloom.x > 0.0001) { vec3 acc = vec3(0.0); float ws = 0.0, rot = hash(gl_FragCoord.xy) * 6.2832;
          for (int i = 0; i < 44; i++) { float fi = float(i) + 0.5, rr = sqrt(fi / 44.0), an = fi * 2.39996323 + rot; vec2 o = vec2(cos(an), sin(an)) * rr * uBloom.y * vec2(uRes.y / uRes.x, 1.0);
            float w = exp(-rr * rr * 2.5); vec3 c = min(max(texture2D(tScene, vUv + o).rgb, vec3(0.0)), vec3(12.0)); float kn = clamp((dot(c, vec3(0.3, 0.6, 0.1)) - uBloom.z * 0.5) / (uBloom.z * 1.5), 0.0, 1.0); acc += c * kn * kn * w; ws += w; } // soft knee: no visible edge where the glow starts
          hdr += acc / ws * uBloom.x; }
        vec3 disp = toSrgb(ACESFilmic(hdr));
        vec3 graded = vec3(
          texture2D(tLut, vec2((disp.r * 255.0 + 0.5) / 256.0, 0.5)).r,
          texture2D(tLut, vec2((disp.g * 255.0 + 0.5) / 256.0, 0.5)).g,
          texture2D(tLut, vec2((disp.b * 255.0 + 0.5) / 256.0, 0.5)).b
        );
        vec3 col = mix(disp, graded, uStrength);
        if (abs(uTemperature) > 0.0001) {
          vec3 tMul = vec3(1.0 + 0.18 * uTemperature, 1.0 + 0.03 * uTemperature, 1.0 - 0.18 * uTemperature);
          col = clamp(col * tMul, 0.0, 1.0);
        }
        if (abs(uSaturation - 1.0) > 0.0001) {
          float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
          col = clamp(mix(vec3(luma), col, uSaturation), 0.0, 1.0);
        }
        if (abs(uContrast - 1.0) > 0.0001) {
          col = clamp((col - 0.5) * uContrast + 0.5, 0.0, 1.0);
        }
        if (uVignette > 0.0) { vec2 d = (vUv - 0.5) * 2.0; col *= 1.0 - uVignette * 0.5 * dot(d, d); }
        if (uGrain > 0.0001) {
          vec2 gp = floor(gl_FragCoord.xy / 1.5) + floor(uGrainTime * 24.0) * vec2(37.0, 17.0);
          float g = (hash(gp) + hash(gp + 19.19) + hash(gp + 71.7)) / 3.0 - 0.5;
          float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
          col += g * uGrain * 0.45 * (0.35 + 0.65 * (1.0 - abs(luma * 2.0 - 1.0)));
        }
        col += (hash(gl_FragCoord.xy) - 0.5) / 255.0;
        gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
      }`,
  });
  gradeScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), gradeMat));
}
if (GRADE_ON) ensurePostPass();

// ---------- room vs outdoors ----------
const MAX_WALL_BOXES = 32;
let roomBounds = null, roomFloorMatRef = null, roomWallMatRef = null, roomCeilMatRef = null, roomRevealMatRef = null, roomWallAoUniforms = null;
const glazedWoodMats = [];
function floorY(x, z) {
  if (!ROOM) return 0;
  const z0 = ROOM.z[0], z1 = ROOM.z[1];
  const zDir = Math.sign(z1 - z0) || -1;
  return (z - z0) * zDir * (ROOM.floor_rise_per_m || 0);
}
// Solid furniture the camera may not enter: [{x0,x1,z0,z1,h}] filled from scene.colliders and scene.shelving
const camColliders = [], camSeatRings = [], camSeatBowls = [];
function pushOutOfColliders(v, margin = 0.2) {
  for (const c of camColliders) {
    if (v.y > c.h + margin) continue;
    const x0 = c.x0 - margin, x1 = c.x1 + margin, z0 = c.z0 - margin, z1 = c.z1 + margin;
    if (v.x <= x0 || v.x >= x1 || v.z <= z0 || v.z >= z1) continue;
    const dl = v.x - x0, dr = x1 - v.x, db = v.z - z0, df = z1 - v.z, m = Math.min(dl, dr, db, df);
    if (m === dl) v.x = x0; else if (m === dr) v.x = x1; else if (m === db) v.z = z0; else v.z = z1;
  }
  // curved seat rows: keep the camera out of each ring of seats (aisles stay open)
  // seating bowls: over the seats the camera rides above the seat backs (it glides up and over instead of diving between rows); aisles stay open
  for (const g of camSeatBowls) {
    if (g.keep && Math.hypot(v.x - g.keep.center[0], v.z - g.keep.center[1]) > Number(g.keep.radius) + 0.3) continue;
    let wx = 0, wz = 0;
    if (g.warp) for (let it = 0; it < 4; it++) { const s = g.warp.s(Math.atan2(v.z - wz - g.cz, v.x - wx - g.cx)); wx = s * g.warp.ox; wz = s * g.warp.oz; }
    const dx = v.x - wx - g.cx, dz = v.z - wz - g.cz, rr = Math.hypot(dx, dz), rLast = g.r0 + (g.rows - 1) * g.sp;
    if (rr < g.r0 - 0.55 || rr > rLast + 0.55) continue;
    const ang = Math.atan2(dz, dx); if (ang < g.a0 - 0.03 || ang > g.a1 + 0.03) continue;
    if (g.aisles.some((ai) => Math.abs(ang - ai.a) * rr < ai.w * 0.5 - 0.15)) continue;
    const edge = Math.min(1, Math.min(rr - (g.r0 - 0.55), rLast + 0.55 - rr) / 0.3);
    const yMin = g.y0 + Math.max(0, Math.min(g.rows - 1, (rr - g.r0) / g.sp + 0.5)) * g.rise + 1.28 * edge;
    if (v.y < yMin) v.y = yMin;
  }
  for (const g of camSeatRings) {
    if (v.y > g.y + g.h + margin) continue;
    if (g.keep && Math.hypot(v.x - g.keep.center[0], v.z - g.keep.center[1]) > Number(g.keep.radius) + 0.3) continue;
    let wx = 0, wz = 0;
    if (g.warp) for (let it = 0; it < 4; it++) { const s = g.warp.s(Math.atan2(v.z - wz - g.cz, v.x - wx - g.cx)); wx = s * g.warp.ox; wz = s * g.warp.oz; }
    const dx = v.x - wx - g.cx, dz = v.z - wz - g.cz, rr = Math.hypot(dx, dz), half = g.half + margin;
    if (rr < 1e-4 || Math.abs(rr - g.r) >= half) continue;
    const ang = Math.atan2(dz, dx); if (ang < g.a0 - 0.02 || ang > g.a1 + 0.02) continue;
    if (g.aisles.some((ai) => Math.abs(ang - ai.a) * g.r < ai.w * 0.5 - margin)) continue;
    const nr = rr >= g.r ? g.r + half : g.r - half; v.x = g.cx + wx + dx / rr * nr; v.z = g.cz + wz + dz / rr * nr;
  }
  return v;
}
function clampToRoom(v, margin = 0.25) {
  const b = roomBounds;
  if (!b) return v;
  v.x = Math.min(b.x1 - margin, Math.max(b.x0 + margin, v.x));
  v.z = Math.min(b.z1 - margin, Math.max(b.z0 + margin, v.z));
  if (b.backArc && v.z > b.backArc.cz) {
    const dx = v.x - b.backArc.cx, dz = v.z - b.backArc.cz;
    const maxR = Math.max(0.2, b.backArc.r - margin);
    const d = Math.hypot(dx, dz);
    if (d > maxR) {
      const k = maxR / d;
      v.x = b.backArc.cx + dx * k;
      v.z = b.backArc.cz + dz * k;
    }
  }
  v.y = Math.min(b.h - margin, Math.max(floorY(v.x, v.z) + 0.3, v.y));
  return v;
}
if (ROOM) {
  const ceilCol = ROOM.ceiling || '#101114';
  scene.background = new THREE.Color(ceilCol);
  document.body.style.background = ceilCol;

  const backArc = (ROOM.back_arc && typeof ROOM.back_arc === 'object') ? ROOM.back_arc : null;
  const baCx = backArc ? Number(backArc.center?.[0] ?? 0) : 0;
  const baCz = backArc ? Number(backArc.center?.[1] ?? 0) : 0;
  const baR = backArc ? Math.max(0.5, Number(backArc.radius) || 10) : 0;
  const baSegs = backArc ? Math.max(12, Math.floor(Number(backArc.segments) || 72)) : 0;
  const zFront = backArc ? Math.min(Number(ROOM.z[0]), Number(ROOM.z[1])) : 0;

  const rx0 = backArc ? (baCx - baR) : Math.min(ROOM.x[0], ROOM.x[1]);
  const rx1 = backArc ? (baCx + baR) : Math.max(ROOM.x[0], ROOM.x[1]);
  const rz0 = backArc ? Math.min(zFront, baCz) : Math.min(ROOM.z[0], ROOM.z[1]);
  const rz1 = backArc ? (baCz + baR) : Math.max(ROOM.z[0], ROOM.z[1]);
  const rw = rx1 - rx0, rd = rz1 - rz0, rh = ROOM.height_m || 9;
  const rcx = (rx0 + rx1) * 0.5, rcz = (rz0 + rz1) * 0.5;
  const minFloorY = Math.min(0, floorY(rcx, rz0), floorY(rcx, rz1));
  const wallH = rh - minFloorY, wallMidY = minFloorY + wallH * 0.5;
  roomBounds = {
    x0: rx0, x1: rx1, z0: rz0, z1: rz1, w: rw, d: rd, h: rh, cx: rcx, cz: rcz,
    backArc: backArc ? { cx: baCx, cz: baCz, r: baR } : null,
  };

  const hasRoomFloorTex = !!D.room_floor_tex;
  const roomFloorMatCfg = (!hasRoomFloorTex && ROOM.floor_material && typeof ROOM.floor_material === 'object' && ROOM.floor_material.texture)
    ? ROOM.floor_material
    : null;
  const roomPat = (!hasRoomFloorTex && !roomFloorMatCfg && L.terrain && L.terrain.pattern && L.terrain.pattern.type === 'checker') ? L.terrain.pattern : null;
  let floorMat;
  if (hasRoomFloorTex) {
    const floorRough = ROOM.floor_roughness != null ? Math.min(1, Math.max(0.05, Number(ROOM.floor_roughness))) : 0.55;
    const floorBump = ROOM.floor_bump != null ? Number(ROOM.floor_bump) : 0.02;
    floorMat = new THREE.MeshStandardMaterial({
      color: ROOM.floor_tint || '#ffffff',
      roughness: floorRough,
      metalness: 0.0,
      bumpScale: floorBump,
      envMapIntensity: 0.85,
    });
    floorMat.customProgramCacheKey = () => 'room-stone-floor-v1';
    floorMat.onBeforeCompile = (sh) => {
      sh.vertexShader = sh.vertexShader
        .replace('#include <common>', '#include <common>\nvarying vec3 vFloorWorldPos;')
        .replace('#include <project_vertex>', '#include <project_vertex>\nvFloorWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;');
      sh.fragmentShader = sh.fragmentShader
        .replace('#include <common>', `#include <common>
          varying vec3 vFloorWorldPos;
          float flHash(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
          float flNoise(vec2 p){ vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
            return mix(mix(flHash(i), flHash(i + vec2(1.0, 0.0)), u.x), mix(flHash(i + vec2(0.0, 1.0)), flHash(i + vec2(1.0, 1.0)), u.x), u.y); }`)
        .replace('#include <map_fragment>', `#include <map_fragment>
          float flVar = 0.65 * flNoise(vFloorWorldPos.xz * 0.55) + 0.35 * flNoise(vFloorWorldPos.xz * 2.1 + 7.3);
          diffuseColor.rgb *= (0.93 + 0.14 * flVar);`)
        .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
          float flRVar = flNoise(vFloorWorldPos.xz * 0.85 + 19.1) - 0.5;
          roughnessFactor = clamp(roughnessFactor + flRVar * 0.14, 0.25, 0.98);`);
    };
    roomFloorMatRef = floorMat;
  } else if (roomFloorMatCfg) {
    const fRough = roomFloorMatCfg.roughness != null ? Math.min(1, Math.max(0.05, Number(roomFloorMatCfg.roughness))) : 0.95;
    const fMetal = roomFloorMatCfg.metalness != null ? Math.min(1, Math.max(0, Number(roomFloorMatCfg.metalness))) : 0.0;
    const fNorm = roomFloorMatCfg.normal_scale != null ? Number(roomFloorMatCfg.normal_scale) : 0.6;
    floorMat = new THREE.MeshStandardMaterial({
      color: roomFloorMatCfg.color || ROOM.floor || '#3a3d42',
      roughness: fRough,
      metalness: fMetal,
      normalScale: new THREE.Vector2(fNorm, fNorm),
    });
  } else if (roomPat) {
    floorMat = new THREE.MeshStandardMaterial({
      map: buildCheckerPatternTex(roomPat),
      color: '#ffffff',
      roughness: roomPat.roughness != null ? Math.min(1, Math.max(0, Number(roomPat.roughness))) : 0.5,
      metalness: 0,
    });
  } else {
    floorMat = new THREE.MeshStandardMaterial({ color: ROOM.floor || '#3a3d42', roughness: 0.85, metalness: 0 });
  }
  roomFloorMatRef = floorMat;

  const wallPanelsCfg = (ROOM.wall_panels && typeof ROOM.wall_panels === 'object')
    ? ROOM.wall_panels
    : (ROOM.wall_panels === true ? {} : null);
  const usePlaster = !backArc && !wallPanelsCfg && ROOM.wall_plaster !== false;
  const wallTileM = Math.max(0.05, Number(ROOM.wall_tile_m) || 2.2);
  const wallMottle = ROOM.wall_mottle != null ? Math.min(1, Math.max(0, Number(ROOM.wall_mottle))) : 0.15;
  const wallBump = ROOM.wall_bump != null ? Math.max(0, Number(ROOM.wall_bump)) : 0.05;
  const wallAo = ROOM.wall_ao != null ? Math.min(1, Math.max(0, Number(ROOM.wall_ao))) : 0.45;
  const wallRough = ROOM.wall_roughness != null ? Math.min(1, Math.max(0.1, Number(ROOM.wall_roughness))) : 0.96;
  const ceilRough = ROOM.ceiling_roughness != null ? Math.min(1, Math.max(0.1, Number(ROOM.ceiling_roughness))) : wallRough;

  let wallMat, ceilMat, plasterTex = null;
  if (usePlaster) {
    plasterTex = buildPlasterTextures(wallMottle, wallRough, ceilRough);
    wallMat = new THREE.MeshStandardMaterial({
      color: ROOM.walls || '#1b1c20',
      map: plasterTex.colorTex,
      bumpMap: plasterTex.bumpTex,
      bumpScale: wallBump,
      roughnessMap: plasterTex.roughTex,
      roughness: 1.0,
      metalness: 0.0,
      envMapIntensity: 0.35,
    });
    ceilMat = new THREE.MeshStandardMaterial({
      color: ceilCol,
      map: plasterTex.colorTex,
      bumpMap: plasterTex.bumpTex,
      bumpScale: wallBump,
      roughnessMap: plasterTex.ceilRoughTex,
      roughness: 1.0,
      metalness: 0.0,
      envMapIntensity: 0.35,
    });
    const wallBoxMins = Array.from({ length: MAX_WALL_BOXES }, () => new THREE.Vector3());
    const wallBoxMaxs = Array.from({ length: MAX_WALL_BOXES }, () => new THREE.Vector3());
    roomWallAoUniforms = {
      uRoomMin: { value: new THREE.Vector3(rx0, minFloorY, rz0) },
      uRoomMax: { value: new THREE.Vector3(rx1, rh, rz1) },
      uFloorZ0: { value: ROOM.z[0] },
      uFloorZDir: { value: Math.sign(ROOM.z[1] - ROOM.z[0]) || -1 },
      uFloorRise: { value: ROOM.floor_rise_per_m || 0 },
      uWallAO: { value: wallAo },
      uWallMottle: { value: wallMottle },
      uBoxCount: { value: 0 },
      uBoxMin: { value: wallBoxMins },
      uBoxMax: { value: wallBoxMaxs },
    };
    const attachWallAo = (mat, key) => {
      mat.customProgramCacheKey = () => 'room-plaster-ao-v1-' + key;
      mat.onBeforeCompile = (sh) => {
        Object.assign(sh.uniforms, roomWallAoUniforms);
        sh.vertexShader = sh.vertexShader
          .replace('#include <common>', '#include <common>\nvarying vec3 vWallWorldPos;\nvarying vec3 vWallWorldNormal;')
          .replace('#include <project_vertex>', '#include <project_vertex>\nvWallWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;\nvWallWorldNormal = normalize(mat3(modelMatrix) * objectNormal);');
        sh.fragmentShader = sh.fragmentShader
          .replace('#include <common>', `#include <common>
            varying vec3 vWallWorldPos;
            varying vec3 vWallWorldNormal;
            uniform vec3 uRoomMin;
            uniform vec3 uRoomMax;
            uniform float uFloorZ0;
            uniform float uFloorZDir;
            uniform float uFloorRise;
            uniform float uWallAO;
            uniform float uWallMottle;
            uniform int uBoxCount;
            uniform vec3 uBoxMin[${MAX_WALL_BOXES}];
            uniform vec3 uBoxMax[${MAX_WALL_BOXES}];
            float wHash(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
            float wNoise(vec2 p){ vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
              return mix(mix(wHash(i), wHash(i + vec2(1.0, 0.0)), u.x), mix(wHash(i + vec2(0.0, 1.0)), wHash(i + vec2(1.0, 1.0)), u.x), u.y); }`)
          .replace('#include <map_fragment>', `#include <map_fragment>
            vec3 wp = vWallWorldPos;
            vec3 wn = normalize(vWallWorldNormal);
            vec2 macroUv = abs(wn.y) > 0.5 ? wp.xz : (abs(wn.x) > 0.5 ? wp.zy : wp.xy);
            float macroN = (wNoise(macroUv * 0.35 + 3.1) - 0.5) * 0.65 + (wNoise(macroUv * 0.85 + 11.7) - 0.5) * 0.35;
            diffuseColor.rgb *= (1.0 + uWallMottle * 0.45 * macroN);
            if (uWallAO > 0.001) {
              float dx0 = max(0.0, wp.x - uRoomMin.x);
              float dx1 = max(0.0, uRoomMax.x - wp.x);
              float dz0 = max(0.0, wp.z - uRoomMin.z);
              float dz1 = max(0.0, uRoomMax.z - wp.z);
              float flY = (wp.z - uFloorZ0) * uFloorZDir * uFloorRise;
              float dyCeil = max(0.0, uRoomMax.y - wp.y);
              float dyFloor = max(0.0, wp.y - flY);
              float isCeil = step(0.5, abs(wn.y));
              float dCorner = abs(wn.x) > 0.5 ? min(dz0, dz1) : min(dx0, dx1);
              float cornerAO = (1.0 - isCeil) * pow(1.0 - smoothstep(0.0, 0.85, dCorner), 1.4);
              float dPerimX = min(dx0, dx1);
              float dPerimZ = min(dz0, dz1);
              float ceilEdge = isCeil > 0.5
                ? (pow(1.0 - smoothstep(0.0, 0.65, min(dPerimX, dPerimZ)), 1.4) + 0.35 * pow(1.0 - smoothstep(0.0, 0.65, max(dPerimX, dPerimZ)), 1.4))
                : pow(1.0 - smoothstep(0.0, 0.65, dyCeil), 1.4);
              float floorAO = (1.0 - isCeil) * pow(1.0 - smoothstep(0.0, 0.45, dyFloor), 1.4);
              float geomAO = clamp(0.85 * cornerAO + 0.72 * ceilEdge + 0.65 * floorAO, 0.0, 1.0);
              float pieceAO = 0.0;
              for (int i = 0; i < ${MAX_WALL_BOXES}; i++) {
                if (i >= uBoxCount) break;
                vec3 bMin = uBoxMin[i];
                vec3 bMax = uBoxMax[i];
                vec3 q = max(max(bMin - wp, wp - bMax), vec3(0.0));
                vec3 reach = vec3(0.28, wp.y >= bMax.y ? 0.38 : 0.28, 0.28);
                float dNorm = length(q / reach);
                float bAO = pow(1.0 - smoothstep(0.0, 1.0, dNorm), 1.5);
                pieceAO = max(pieceAO, bAO);
              }
              float totalAO = clamp(max(geomAO, 0.90 * pieceAO) + 0.25 * min(geomAO, pieceAO), 0.0, 1.0);
              diffuseColor.rgb *= (1.0 - uWallAO * totalAO);
            }`);
      };
      mat.needsUpdate = true;
    };
    attachWallAo(wallMat, 'wall');
    attachWallAo(ceilMat, 'ceil');
  } else if (wallPanelsCfg) {
    const wpColor = wallPanelsCfg.color || ROOM.walls || '#7c7a75';
    const wpMetalness = Math.min(1, Math.max(0, Number(wallPanelsCfg.metalness ?? 0.72)));
    const wpRoughness = Math.min(1, Math.max(0.05, Number(wallPanelsCfg.roughness ?? 0.36)));
    const wpPanelW = Math.max(0.05, Number(wallPanelsCfg.panel_width_m ?? 0.60));
    const wpSeamW = Math.max(0.001, Number(wallPanelsCfg.seam_width_m ?? 0.015));
    const wpVar = Math.min(0.5, Math.max(0, Number(wallPanelsCfg.panel_variation ?? 0.08)));
    const wpEnvInt = wallPanelsCfg.env_map_intensity != null
      ? Number(wallPanelsCfg.env_map_intensity)
      : (wallPanelsCfg.env_intensity != null ? Number(wallPanelsCfg.env_intensity) : 1.3);
    wallMat = new THREE.MeshStandardMaterial({
      color: wpColor,
      roughness: wpRoughness,
      metalness: wpMetalness,
      envMapIntensity: wpEnvInt,
    });
    wallMat.customProgramCacheKey = () => 'room-wall-panels-v2';
    wallMat.onBeforeCompile = (sh) => {
      sh.uniforms.uPanelW = { value: wpPanelW };
      sh.uniforms.uSeamW = { value: wpSeamW };
      sh.uniforms.uPanelVar = { value: wpVar };
      sh.uniforms.uPanelRoughness = { value: wpRoughness };
      sh.vertexShader = sh.vertexShader
        .replace('#include <common>', '#include <common>\nvarying vec2 vWallMetreUv;\nvarying vec3 vWallTanView;')
        .replace('#include <project_vertex>', `#include <project_vertex>
          vWallMetreUv = uv;
          vec3 wpWorldNor = normalize(mat3(modelMatrix) * objectNormal);
          vec3 wpCross = cross(vec3(0.0, 1.0, 0.0), wpWorldNor);
          vec3 wpWorldTan = length(wpCross) > 1e-4 ? normalize(wpCross) : vec3(1.0, 0.0, 0.0);
          vWallTanView = normalize((viewMatrix * vec4(wpWorldTan, 0.0)).xyz);`);
      sh.fragmentShader = sh.fragmentShader
        .replace('#include <common>', `#include <common>
          varying vec2 vWallMetreUv;
          varying vec3 vWallTanView;
          uniform float uPanelW;
          uniform float uSeamW;
          uniform float uPanelVar;
          uniform float uPanelRoughness;`)
        .replace('#include <map_fragment>', `#include <map_fragment>
          float wpPanelIdx = floor(vWallMetreUv.x / uPanelW);
          float wpLocalU = mod(vWallMetreUv.x, uPanelW);
          float wpDistSeam = min(wpLocalU, uPanelW - wpLocalU);
          float wpHalfSeam = 0.5 * uSeamW;
          float wpAA = max(fwidth(vWallMetreUv.x) * 0.65, 0.0012);
          float wpSeamMask = 1.0 - smoothstep(max(0.0, wpHalfSeam - wpAA), wpHalfSeam + wpAA, wpDistSeam);
          float wpBevelW = clamp(uSeamW * 2.0, 0.014, 0.038);
          float wpEdgeDist = max(0.0, wpDistSeam - wpHalfSeam);
          float wpBevelRamp = (1.0 - smoothstep(0.0, wpBevelW, wpEdgeDist)) * (1.0 - wpSeamMask);
          float wpBevel = wpBevelRamp * (wpLocalU < 0.5 * uPanelW ? -1.0 : 1.0);
          float wpEdgeAO = 1.0 - 0.30 * wpBevelRamp;
          float wpPanelHash = fract(sin(wpPanelIdx * 127.1 + 311.7) * 43758.5453123);
          float wpPanelHash2 = fract(sin(wpPanelIdx * 269.5 + 183.3) * 43758.5453123);
          float wpPanelVar = 1.0 + (wpPanelHash - 0.5) * 2.0 * uPanelVar;
          diffuseColor.rgb = mix(diffuseColor.rgb * wpPanelVar * wpEdgeAO, vec3(0.018, 0.019, 0.021), wpSeamMask);`)
        .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
          #ifdef USE_ROUGHNESSMAP
            roughnessFactor = mix(max(0.08, uPanelRoughness * 0.68), min(0.95, uPanelRoughness * 1.32), roughnessFactor);
          #endif
          roughnessFactor = clamp(roughnessFactor + (wpPanelHash2 - 0.5) * (0.04 + 0.5 * uPanelVar), 0.06, 0.96);
          roughnessFactor = mix(roughnessFactor, 0.96, wpSeamMask);`)
        .replace('#include <metalnessmap_fragment>', `#include <metalnessmap_fragment>
          metalnessFactor = mix(metalnessFactor, 0.02, wpSeamMask);`)
        .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
          float wpPanelTilt = (wpPanelHash2 - 0.5) * 0.032 * (1.0 - wpSeamMask);
          float wpTanPerturb = wpBevel * 0.32 + wpPanelTilt;
          if (abs(wpTanPerturb) > 0.0005) {
            normal = normalize(normal + normalize(vWallTanView) * wpTanPerturb);
          }`);
    };
    wallMat.needsUpdate = true;
    ceilMat = new THREE.MeshStandardMaterial({
      color: ceilCol,
      roughness: ceilRough,
      metalness: 0.0,
      envMapIntensity: 0.35,
    });
  } else {
    wallMat = new THREE.MeshStandardMaterial({
      color: ROOM.walls || '#1b1c20',
      roughness: wallRough,
      metalness: 0.0,
      envMapIntensity: 0.35,
    });
    ceilMat = new THREE.MeshStandardMaterial({
      color: ceilCol,
      roughness: ceilRough,
      metalness: 0.0,
      envMapIntensity: 0.35,
    });
  }
  roomWallMatRef = wallMat;
  roomCeilMatRef = ceilMat;
  // room.ceiling_glow: bounce light a bright ceiling gives back (emissive share of its own colour)
  if (ROOM.ceiling_glow && ceilMat) { ceilMat.emissive = new THREE.Color(ROOM.ceiling || '#ffffff'); ceilMat.emissiveIntensity = Number(ROOM.ceiling_glow); }

  if (backArc) {
    // D-shaped footprint boundary: semicircle (a = 0..PI) + straight front closure at z = zFront
    const ring = [];
    for (let i = 0; i <= baSegs; i++) {
      const a = (Math.PI * i) / baSegs;
      ring.push([baCx + baR * Math.cos(a), baCz + baR * Math.sin(a)]);
    }
    const hasSideWalls = baCz - zFront > 1e-4;
    if (hasSideWalls) {
      ring.push([baCx - baR, zFront]);
      ring.push([baCx + baR, zFront]);
    }
    const fanCx = baCx, fanCz = 0.5 * (Math.min(zFront, baCz) + baCz + baR);
    const fTile = roomFloorMatCfg
      ? Math.max(0.01, Number(roomFloorMatCfg.tile_m) || 1.5)
      : (hasRoomFloorTex ? Math.max(0.01, Number(ROOM.floor_tile_m) || 1.0) : 1.0);

    // Floor (+Y normal) and Ceiling (-Y normal)
    const buildCapGeo = (isCeil) => {
      const nRing = ring.length;
      const pos = [], nor = [], uv = [], idx = [];
      const cy = isCeil ? rh : floorY(fanCx, fanCz);
      pos.push(fanCx, cy, fanCz);
      nor.push(0, isCeil ? -1 : 1, 0);
      uv.push(fanCx / (isCeil ? 1.0 : fTile), fanCz / (isCeil ? 1.0 : fTile));
      for (let i = 0; i < nRing; i++) {
        const px = ring[i][0], pz = ring[i][1];
        pos.push(px, isCeil ? rh : floorY(px, pz), pz);
        nor.push(0, isCeil ? -1 : 1, 0);
        uv.push(px / (isCeil ? 1.0 : fTile), pz / (isCeil ? 1.0 : fTile));
      }
      for (let i = 0; i < nRing; i++) {
        const a = 1 + i, b = 1 + ((i + 1) % nRing);
        if (isCeil) idx.push(0, a, b);
        else idx.push(0, b, a);
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      geo.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
      geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
      geo.setIndex(idx);
      if (!isCeil && roomPat) applyPatternUVs(geo, roomPat);
      if (!isCeil && (ROOM.floor_rise_per_m || 0) !== 0) geo.computeVertexNormals();
      return geo;
    };

    const floorMesh = new THREE.Mesh(buildCapGeo(false), floorMat);
    floorMesh.receiveShadow = true;
    scene.add(floorMesh);

    const ceilMesh = new THREE.Mesh(buildCapGeo(true), ceilMat);
    ceilMesh.receiveShadow = true;
    scene.add(ceilMesh);

    // Curved back wall along (baCx + baR*cos(a), baCz + baR*sin(a)) for a in [0, PI]
    const rawGlazed = Array.isArray(ROOM.glazed_entrances) ? ROOM.glazed_entrances : [];
    const glazedList = rawGlazed
      .filter((ge) => ge && typeof ge === 'object' && ge.a0_deg != null && ge.a1_deg != null)
      .map((ge) => {
        const a0 = Math.max(0, Math.min(Math.PI, rad(Math.min(Number(ge.a0_deg), Number(ge.a1_deg)))));
        const a1 = Math.max(0, Math.min(Math.PI, rad(Math.max(Number(ge.a0_deg), Number(ge.a1_deg)))));
        const yBot = ge.y_bottom != null ? Number(ge.y_bottom) : minFloorY;
        const yTop = ge.y_top != null ? Math.min(rh, Number(ge.y_top)) : (rh - 0.2);
        return { raw: ge, a0, a1, yBot, yTop };
      })
      .filter((ge) => ge.a1 - ge.a0 > 1e-4 && ge.yTop - ge.yBot > 0.2);

    const rawAngles = [];
    for (let i = 0; i <= baSegs; i++) rawAngles.push((Math.PI * i) / baSegs);
    for (const ge of glazedList) rawAngles.push(ge.a0, ge.a1);
    rawAngles.sort((a, b) => a - b);
    const arcAngles = [];
    for (const a of rawAngles) {
      if (!arcAngles.length || a - arcAngles[arcAngles.length - 1] > 1e-5) arcAngles.push(a);
    }

    const arcPos = [], arcNor = [], arcUv = [], arcIdx = [];
    const pushArcQuad = (ang0, ang1, y0, y1) => {
      if (y1 - y0 < 1e-4) return;
      const c0 = Math.cos(ang0), s0 = Math.sin(ang0), c1 = Math.cos(ang1), s1 = Math.sin(ang1);
      const x0 = baCx + baR * c0, z0 = baCz + baR * s0;
      const x1 = baCx + baR * c1, z1 = baCz + baR * s1;
      const u0 = baR * ang0, u1 = baR * ang1;
      const v0 = y0 - minFloorY, v1 = y1 - minFloorY;
      const base = arcPos.length / 3;
      arcPos.push(x0, y0, z0, x0, y1, z0, x1, y0, z1, x1, y1, z1);
      arcNor.push(-c0, 0, -s0, -c0, 0, -s0, -c1, 0, -s1, -c1, 0, -s1);
      arcUv.push(u0, v0, u0, v1, u1, v0, u1, v1);
      arcIdx.push(base, base + 2, base + 1, base + 2, base + 3, base + 1);
    };
    for (let i = 0; i < arcAngles.length - 1; i++) {
      const ang0 = arcAngles[i], ang1 = arcAngles[i + 1], mid = 0.5 * (ang0 + ang1);
      const hit = glazedList.find((ge) => mid > ge.a0 && mid < ge.a1);
      if (!hit) {
        pushArcQuad(ang0, ang1, minFloorY, rh);
      } else {
        if (hit.yBot > minFloorY + 1e-4) pushArcQuad(ang0, ang1, minFloorY, hit.yBot);
        if (hit.yTop < rh - 1e-4) pushArcQuad(ang0, ang1, hit.yTop, rh);
      }
    }
    const arcGeo = new THREE.BufferGeometry();
    arcGeo.setAttribute('position', new THREE.Float32BufferAttribute(arcPos, 3));
    arcGeo.setAttribute('normal', new THREE.Float32BufferAttribute(arcNor, 3));
    arcGeo.setAttribute('uv', new THREE.Float32BufferAttribute(arcUv, 2));
    arcGeo.setIndex(arcIdx);
    const arcWall = new THREE.Mesh(arcGeo, wallMat);
    arcWall.receiveShadow = true;
    scene.add(arcWall);

    const hasExitSigns = Array.isArray(ROOM.exit_signs) && ROOM.exit_signs.length > 0;

    // Glazed entrances + bright sunlit foyer behind each opening
    if (glazedList.length) {
      const makeExitSignTex = () => {
        const c = document.createElement('canvas');
        c.width = 256; c.height = 112;
        const ctx = c.getContext('2d');
        ctx.fillStyle = '#0c8f3e';
        ctx.fillRect(0, 0, 256, 112);
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 6;
        ctx.strokeRect(7, 7, 242, 98);
        // White exit doorway + running figure + arrow
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(28, 22, 46, 68);
        ctx.fillStyle = '#0c8f3e';
        ctx.fillRect(34, 28, 34, 62);
        ctx.fillStyle = '#ffffff';
        ctx.beginPath(); ctx.arc(108, 34, 9, 0, Math.PI * 2); ctx.fill();
        ctx.lineWidth = 8; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
        ctx.beginPath();
        ctx.moveTo(108, 44); ctx.lineTo(100, 64); ctx.lineTo(86, 86);
        ctx.moveTo(100, 64); ctx.lineTo(118, 72); ctx.lineTo(126, 88);
        ctx.moveTo(92, 54); ctx.lineTo(108, 48); ctx.lineTo(126, 56);
        ctx.stroke();
        // Right-pointing arrow
        ctx.beginPath();
        ctx.moveTo(156, 56); ctx.lineTo(214, 56);
        ctx.moveTo(194, 36); ctx.lineTo(216, 56); ctx.lineTo(194, 76);
        ctx.stroke();
        const t = new THREE.CanvasTexture(c);
        t.colorSpace = THREE.SRGBColorSpace;
        t.needsUpdate = true;
        return t;
      };
      const exitSignTex = makeExitSignTex();

      const makeBoxWorldUv = (w, h, d) => {
        const g = new THREE.BoxGeometry(w, h, d);
        const uv = g.attributes.uv;
        const nor = g.attributes.normal;
        for (let i = 0; i < uv.count; i++) {
          const ax = Math.abs(nor.getX(i)), ay = Math.abs(nor.getY(i));
          if (ax > 0.5) uv.setXY(i, uv.getX(i) * d, uv.getY(i) * h);
          else if (ay > 0.5) uv.setXY(i, uv.getX(i) * w, uv.getY(i) * d);
          else uv.setXY(i, uv.getX(i) * w, uv.getY(i) * h);
        }
        uv.needsUpdate = true;
        return g;
      };

      const makeChordFrame = (angA, angB, radius) => {
        const ax = baCx + radius * Math.cos(angA), az = baCz + radius * Math.sin(angA);
        const bx = baCx + radius * Math.cos(angB), bz = baCz + radius * Math.sin(angB);
        const mx = 0.5 * (ax + bx), mz = 0.5 * (az + bz);
        const dx = bx - ax, dz = bz - az;
        const chordLen = Math.max(1e-4, Math.hypot(dx, dz));
        const tx = dx / chordLen, tz = dz / chordLen;
        // Right-handed basis: X = tangent (left->right), Y = up, Z = T x Y = inward normal
        const nx = -tz, nz = tx;
        const m = new THREE.Matrix4().makeBasis(
          new THREE.Vector3(tx, 0, tz),
          new THREE.Vector3(0, 1, 0),
          new THREE.Vector3(nx, 0, nz)
        );
        const grp = new THREE.Group();
        grp.position.set(mx, 0, mz);
        grp.quaternion.setFromRotationMatrix(m);
        return { grp, chordLen };
      };

      for (const geEntry of glazedList) {
        const ge = geEntry.raw;
        const { a0, a1, yBot, yTop } = geEntry;
        const openH = yTop - yBot;
        const rGlass = baR + 0.15;
        const frameColor = ge.frame_color || '#dad8d2';
        const woodTexName = ge.wood_texture || 'wood_caramel';
        const foyerDepth = Math.max(2.5, Number(ge.foyer_depth_m ?? 8.0));
        const leftBays = Math.max(0, Math.floor(Number(ge.left_bays ?? 2)));
        const rightBays = Math.max(0, Math.floor(Number(ge.right_bays ?? 2)));
        const doorW = Math.max(0.6, Math.min(2.0, Number(ge.door_width_m ?? 0.9)));
        const doorH = Math.max(1.5, Math.min(openH - 0.15, Number(ge.door_height_m ?? 2.1)));
        const doorAngleRaw = ge.door_angle_deg != null ? rad(Number(ge.door_angle_deg)) : 0.5 * (a0 + a1);

        const frameMat = new THREE.MeshStandardMaterial({ color: frameColor, roughness: 0.36, metalness: 0.42 });
        const glassMat = new THREE.MeshStandardMaterial({
          color: '#eef6f9', transparent: true, opacity: Number(ge.glass_opacity ?? 0.14), roughness: 0.05, metalness: 0.12,
          envMapIntensity: Number(ge.glass_reflect ?? 1.2), depthWrite: false, side: THREE.DoubleSide,
        });
        const frostedGlassMat = new THREE.MeshStandardMaterial({
          color: ge.door_strip_color || '#f2f6f8', transparent: true, opacity: Number(ge.door_strip_opacity ?? 0.26), roughness: 0.16, metalness: 0.08,
          envMapIntensity: 1.0, depthWrite: false, side: THREE.DoubleSide,
        });
        const hasWoodPbr = !!(D.room_pbr && D.room_pbr['wood:' + woodTexName]);
        const doorWoodMat = new THREE.MeshStandardMaterial({
          color: ge.door_color || (hasWoodPbr ? '#f4e8d8' : '#b9824e'), roughness: 0.52, metalness: 0.04,
        });
        glazedWoodMats.push({ mat: doorWoodMat, woodTex: woodTexName });
        const handleMat = new THREE.MeshStandardMaterial({ color: '#d4d7dc', roughness: 0.24, metalness: 0.85 });
        const exitFaceMat = new THREE.MeshStandardMaterial({
          map: exitSignTex, emissive: '#14c858', emissiveMap: exitSignTex, emissiveIntensity: 1.9, roughness: 0.3,
        });
        const exitBodyMat = new THREE.MeshStandardMaterial({ color: '#e6e6e2', roughness: 0.5, metalness: 0.1 });

        const entranceGroup = new THREE.Group();
        entranceGroup.name = 'glazed_entrance';

        // Opening reveal returns (left/right vertical jambs, sill, soffit from baR to rGlass + 0.05)
        const rRetOut = rGlass + 0.05;
        const addRevealJamb = (ang, flip) => {
          const ca = Math.cos(ang), sa = Math.sin(ang);
          const x0 = baCx + baR * ca, z0 = baCz + baR * sa;
          const x1 = baCx + rRetOut * ca, z1 = baCz + rRetOut * sa;
          const g = new THREE.BufferGeometry();
          g.setAttribute('position', new THREE.Float32BufferAttribute([
            x0, yBot, z0, x1, yBot, z1, x0, yTop, z0, x1, yTop, z1,
          ], 3));
          const tx = -sa * (flip ? -1 : 1), tz = ca * (flip ? -1 : 1);
          g.setAttribute('normal', new THREE.Float32BufferAttribute([
            tx, 0, tz, tx, 0, tz, tx, 0, tz, tx, 0, tz,
          ], 3));
          g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 0.2, 0, 0, openH, 0.2, openH], 2));
          g.setIndex(flip ? [0, 2, 1, 1, 2, 3] : [0, 1, 2, 1, 3, 2]);
          const m = new THREE.Mesh(g, frameMat);
          m.receiveShadow = true;
          entranceGroup.add(m);
        };
        addRevealJamb(a0, false);
        addRevealJamb(a1, true);

        const addRevealHoriz = (yVal, faceUp) => {
          const segs = Math.max(8, Math.ceil((a1 - a0) / rad(2)));
          const pos = [], nor = [], idx = [];
          const ny = faceUp ? 1 : -1;
          for (let i = 0; i <= segs; i++) {
            const a = a0 + ((a1 - a0) * i) / segs, ca = Math.cos(a), sa = Math.sin(a);
            pos.push(baCx + baR * ca, yVal, baCz + baR * sa, baCx + rRetOut * ca, yVal, baCz + rRetOut * sa);
            nor.push(0, ny, 0, 0, ny, 0);
            if (i < segs) {
              const b = i * 2;
              if (faceUp) idx.push(b, b + 1, b + 2, b + 1, b + 3, b + 2);
              else idx.push(b, b + 2, b + 1, b + 1, b + 2, b + 3);
            }
          }
          const g = new THREE.BufferGeometry();
          g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
          g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
          g.setIndex(idx);
          const m = new THREE.Mesh(g, frameMat);
          m.receiveShadow = true;
          entranceGroup.add(m);
        };
        addRevealHoriz(yBot, true);
        addRevealHoriz(yTop, false);

        // Compute angular intervals for left bays, door surround, and right bays
        const mW = 0.06, mD = 0.08, jambW = 0.055;
        const sidelightW = 0.27;
        const surroundW = doorW + 2 * jambW + 2 * sidelightW + 2 * mW;
        const halfSurroundAng = (surroundW * 0.5) / rGlass;
        const minLeftAng = leftBays > 0 ? 0.35 / rGlass : 0;
        const minRightAng = rightBays > 0 ? 0.35 / rGlass : 0;
        let sA0, sA1;
        if (leftBays === 0 && rightBays === 0) {
          sA0 = a0;
          sA1 = a1;
        } else if (leftBays === 0) {
          sA0 = a0;
          sA1 = Math.min(a1 - minRightAng, a0 + 2 * halfSurroundAng);
          if (sA1 <= sA0 + 1e-4) sA1 = a1;
        } else if (rightBays === 0) {
          sA1 = a1;
          sA0 = Math.max(a0 + minLeftAng, a1 - 2 * halfSurroundAng);
          if (sA0 >= sA1 - 1e-4) sA0 = a0;
        } else {
          const lo = a0 + minLeftAng + halfSurroundAng;
          const hi = a1 - minRightAng - halfSurroundAng;
          const doorAng = lo <= hi ? Math.max(lo, Math.min(hi, doorAngleRaw)) : 0.5 * (a0 + a1);
          sA0 = Math.max(a0, doorAng - halfSurroundAng);
          sA1 = Math.min(a1, doorAng + halfSurroundAng);
        }
        const yDoorTop = yBot + doorH;
        const yBayTransom = Math.min(yTop - 0.30, yDoorTop + 0.02);

        const addBox = (parent, w, h, d, x, y, z, mat, worldUv = false) => {
          if (w <= 1e-4 || h <= 1e-4 || d <= 1e-4) return null;
          const mesh = new THREE.Mesh(worldUv ? makeBoxWorldUv(w, h, d) : new THREE.BoxGeometry(w, h, d), mat);
          mesh.position.set(x, y, z);
          mesh.castShadow = true;
          mesh.receiveShadow = true;
          parent.add(mesh);
          return mesh;
        };

        const addGlassBay = (angA, angB) => {
          if (angB - angA < 1e-4) return;
          const { grp, chordLen } = makeChordFrame(angA, angB, rGlass);
          const midY = 0.5 * (yBot + yTop);
          // Outer vertical mullions, top & bottom rails, slim upper transom
          addBox(grp, mW, openH, mD, -0.5 * chordLen + 0.5 * mW, midY, 0, frameMat);
          addBox(grp, mW, openH, mD, 0.5 * chordLen - 0.5 * mW, midY, 0, frameMat);
          addBox(grp, chordLen, mW, mD, 0, yBot + 0.5 * mW, 0, frameMat);
          addBox(grp, chordLen, mW, mD, 0, yTop - 0.5 * mW, 0, frameMat);
          if (yBayTransom > yBot + 0.4 && yBayTransom < yTop - 0.15) {
            addBox(grp, chordLen - mW, 0.045, mD * 0.85, 0, yBayTransom, 0, frameMat);
          }
          const gPane = new THREE.Mesh(new THREE.PlaneGeometry(Math.max(0.05, chordLen - mW), Math.max(0.05, openH - mW)), glassMat);
          gPane.position.set(0, midY, 0);
          gPane.renderOrder = 2;
          grp.add(gPane);
          entranceGroup.add(grp);
        };

        if (leftBays > 0 && sA0 > a0 + 1e-4) {
          for (let b = 0; b < leftBays; b++) {
            addGlassBay(a0 + ((sA0 - a0) * b) / leftBays, a0 + ((sA0 - a0) * (b + 1)) / leftBays);
          }
        }
        if (rightBays > 0 && a1 > sA1 + 1e-4) {
          for (let b = 0; b < rightBays; b++) {
            addGlassBay(sA1 + ((a1 - sA1) * b) / rightBays, sA1 + ((a1 - sA1) * (b + 1)) / rightBays);
          }
        }

        // Central door surround: wooden door + gridded sidelights + gridded transom + exit sign
        {
          const { grp, chordLen } = makeChordFrame(sA0, sA1, rGlass);
          const midY = 0.5 * (yBot + yTop);
          const actualDoorW = Math.min(doorW, Math.max(0.5, chordLen - 2 * mW - 2 * jambW));
          const actualSideW = Math.max(0.0, 0.5 * (chordLen - actualDoorW) - mW - jambW);
          const muntinT = 0.025, muntinD = 0.038;

          // Outer surround mullions + top/bottom rails + door jambs + door header bar
          addBox(grp, mW, openH, mD, -0.5 * chordLen + 0.5 * mW, midY, 0, frameMat);
          addBox(grp, mW, openH, mD, 0.5 * chordLen - 0.5 * mW, midY, 0, frameMat);
          addBox(grp, chordLen, mW, mD, 0, yTop - 0.5 * mW, 0, frameMat);
          addBox(grp, chordLen, 0.035, mD, 0, yBot + 0.0175, 0, frameMat);
          addBox(grp, jambW, doorH, mD, -0.5 * actualDoorW - 0.5 * jambW, yBot + 0.5 * doorH, 0, frameMat);
          addBox(grp, jambW, doorH, mD, 0.5 * actualDoorW + 0.5 * jambW, yBot + 0.5 * doorH, 0, frameMat);
          addBox(grp, chordLen - mW, jambW, mD, 0, yDoorTop + 0.5 * jambW, 0, frameMat);

          // Wooden door leaf with 3 small horizontal glass slots + brushed-metal handle
          const leafW = actualDoorW - 0.01;
          const leafH = doorH - 0.01;
          const leafD = 0.048;
          const stileW = Math.min(0.14, leafW * 0.16);
          const innerW = Math.max(0.2, leafW - 2 * stileW);
          if (!(Number(ge.door_bands ?? 0) > 0)) { addBox(grp, stileW, leafH, leafD, -0.5 * leafW + 0.5 * stileW, yBot + 0.5 * leafH, 0, doorWoodMat, true);
          addBox(grp, stileW, leafH, leafD, 0.5 * leafW - 0.5 * stileW, yBot + 0.5 * leafH, 0, doorWoodMat, true); }

          const nBands = Math.max(0, Math.floor(Number(ge.door_bands ?? 0)));
          if (nBands) { const sW = Math.min(0.075, leafW * 0.09), iW = leafW - 2 * sW, topR = leafH * 0.035, bh = (leafH - topR) / (2 * nBands);
            addBox(grp, sW, leafH, leafD * 1.02, -0.5 * leafW + 0.5 * sW, yBot + 0.5 * leafH, 0, doorWoodMat, true); addBox(grp, sW, leafH, leafD * 1.02, 0.5 * leafW - 0.5 * sW, yBot + 0.5 * leafH, 0, doorWoodMat, true);
            addBox(grp, iW, topR, leafD, 0, yBot + leafH - 0.5 * topR, 0, doorWoodMat, true);
            for (let b2 = 0; b2 < nBands; b2++) { const yW = yBot + (2 * b2) * bh, yG = yW + bh;
              addBox(grp, iW, bh, leafD, 0, yW + 0.5 * bh, 0, doorWoodMat, true);
              const gS = new THREE.Mesh(new THREE.BoxGeometry(iW, bh, 0.012), frostedGlassMat); gS.position.set(0, yG + 0.5 * bh, 0); gS.renderOrder = 2; grp.add(gS); }
            // wooden frame around the leaf
            const fw = 0.055; addBox(grp, fw, doorH + fw, mD * 1.05, -0.5 * actualDoorW - 0.5 * fw + 0.012, yBot + 0.5 * (doorH + fw), 0, doorWoodMat, true); addBox(grp, fw, doorH + fw, mD * 1.05, 0.5 * actualDoorW + 0.5 * fw - 0.012, yBot + 0.5 * (doorH + fw), 0, doorWoodMat, true);
            addBox(grp, actualDoorW + 2 * fw - 0.024, fw, mD * 1.05, 0, yBot + doorH + 0.5 * fw - 0.005, 0, doorWoodMat, true); }
          const nStrips = nBands ? 0 : 3;
          const botRailH = leafH * 0.24;
          const topRailH = leafH * 0.14;
          const midSpan = leafH - botRailH - topRailH;
          const stripH = (midSpan * 0.30) / nStrips;
          const midRailH = (midSpan * 0.70) / (nStrips - 1);

          let curY = yBot;
          if (!nBands) addBox(grp, innerW, botRailH, leafD, 0, curY + 0.5 * botRailH, 0, doorWoodMat, true);
          curY += botRailH;
          for (let s = 0; s < nStrips; s++) {
            const gStrip = new THREE.Mesh(new THREE.PlaneGeometry(innerW, stripH), frostedGlassMat);
            gStrip.position.set(0, curY + 0.5 * stripH, 0);
            gStrip.renderOrder = 2;
            grp.add(gStrip);
            // Thin wood/frame beading around glass strip
            addBox(grp, innerW, 0.012, leafD * 0.9, 0, curY + 0.006, 0, doorWoodMat, true);
            addBox(grp, innerW, 0.012, leafD * 0.9, 0, curY + stripH - 0.006, 0, doorWoodMat, true);
            curY += stripH;
            if (s < nStrips - 1) {
              addBox(grp, innerW, midRailH, leafD, 0, curY + 0.5 * midRailH, 0, doorWoodMat, true);
              curY += midRailH;
            }
          }
          if (!nBands) addBox(grp, innerW, topRailH, leafD, 0, yBot + leafH - 0.5 * topRailH, 0, doorWoodMat, true);

          // Brushed-metal door handle (both sides)
          const hX = -0.5 * leafW + 0.5 * stileW;
          const hY = yBot + Math.min(1.02, doorH * 0.48);
          for (const side of [-1, 1]) {
            const z0 = side * (0.5 * leafD + 0.004);
            addBox(grp, 0.036, 0.14, 0.008, hX, hY, z0, handleMat);
            addBox(grp, 0.018, 0.018, 0.045, hX, hY + 0.025, z0 + side * 0.022, handleMat);
            addBox(grp, 0.115, 0.016, 0.016, hX + 0.05, hY + 0.025, z0 + side * 0.045, handleMat);
          }

          // kick plate, push plate and overhead closer
          if (ge.door_plates !== false) for (const side of [-1, 1]) { const zf = side * (0.5 * leafD + 0.003);
            addBox(grp, leafW * 0.94, 0.2, 0.004, 0, yBot + 0.13, zf, handleMat);
            addBox(grp, 0.09, 0.3, 0.004, 0.5 * leafW - 0.5 * stileW, hY + 0.2, zf, handleMat); }
          addBox(grp, 0.26, 0.055, 0.05, -0.5 * leafW + 0.22, yBot + leafH - 0.05, 0.5 * leafD + 0.028, handleMat);
          addBox(grp, 0.34, 0.012, 0.012, -0.5 * leafW + 0.5, yBot + leafH + 0.02, 0.5 * leafD + 0.05, handleMat);
          // Narrow gridded glass-block sidelights on left and right of door
          if (actualSideW > 0.04) {
            const cellH = 0.215;
            const nRows = Math.max(4, Math.round(doorH / cellH));
            for (const side of [-1, 1]) {
              const cx = side * (0.5 * actualDoorW + jambW + 0.5 * actualSideW);
              const sw = actualSideW;
              const pane = new THREE.Mesh(new THREE.PlaneGeometry(sw, doorH), glassMat);
              pane.position.set(cx, yBot + 0.5 * doorH, 0);
              pane.renderOrder = 2;
              grp.add(pane);
              for (let r = 1; r < nRows; r++) {
                addBox(grp, sw, muntinT, muntinD, cx, yBot + (doorH * r) / nRows, 0, frameMat);
              }
            }
          }

          // Multi-row gridded glass-block transom from yDoorTop to yTop
          const transY0 = yDoorTop + jambW;
          const transH = yTop - mW - transY0;
          if (transH > 0.12) {
            const transW = chordLen - 2 * mW;
            const pane = new THREE.Mesh(new THREE.PlaneGeometry(transW, transH), glassMat);
            pane.position.set(0, transY0 + 0.5 * transH, 0);
            pane.renderOrder = 2;
            grp.add(pane);
            const nCols = Math.max(3, Math.round(transW / 0.215));
            const nRows = Math.max(2, Math.round(transH / 0.215));
            for (let c = 1; c < nCols; c++) {
              addBox(grp, muntinT, transH, muntinD, -0.5 * transW + (transW * c) / nCols, transY0 + 0.5 * transH, 0, frameMat);
            }
            for (let r = 1; r < nRows; r++) {
              addBox(grp, transW, muntinT, muntinD, 0, transY0 + (transH * r) / nRows, 0, frameMat);
            }
          }

          // Small green glowing exit sign above the frame (skipped when room.exit_signs is used)
          if (!hasExitSigns) {
            const signW = 0.34, signH = 0.14, signD = 0.04;
            const signY = Math.min(yTop + 0.5 * signH + 0.03, rh - 0.5 * signH - 0.04);
            const signZ = (rGlass - baR) + 0.5 * signD;
            addBox(grp, signW, signH, signD, 0, signY, signZ, exitBodyMat);
            const signFace = new THREE.Mesh(new THREE.PlaneGeometry(signW - 0.016, signH - 0.016), exitFaceMat);
            signFace.position.set(0, signY, signZ + 0.5 * signD + 0.002);
            grp.add(signFace);
          }

          entranceGroup.add(grp);
        }

        // Bright sunlit foyer / corridor behind the opening
        {
          const aMid = 0.5 * (a0 + a1);
          const { grp: foyerGrp, chordLen: openChordW } = makeChordFrame(a0, a1, rGlass);
          const extraSide = (leftBays === 0 && rightBays === 0) ? Math.min(1.6, Math.max(0.75, openChordW * 0.55)) : 2.4;
          const foyerW = openChordW + 2 * extraSide;
          const halfW = 0.5 * foyerW;
          const yFoyerFloor = yBot;
          const yFoyerCeil = Math.min(rh + 0.12, yTop + 0.35);
          const foyerH = yFoyerCeil - yFoyerFloor;
          const sag = rGlass * (1 - Math.cos(0.5 * (a1 - a0)));

          // Build arc-matched floor and ceiling polygons (front edge along r = baR + 0.08 so it never pokes into auditorium)
          const rFoyerFront = baR + 0.08;
          const extraAng = extraSide / rFoyerFront;
          const fA0 = Math.max(0.005, a0 - extraAng);
          const fA1 = Math.min(Math.PI - 0.005, a1 + extraAng);
          const invFoyer = new THREE.Matrix4().compose(
            foyerGrp.position, foyerGrp.quaternion, new THREE.Vector3(1, 1, 1)
          ).invert();
          const tmpV = new THREE.Vector3();
          const frontPts = [];
          const fSegs = 16;
          for (let i = 0; i <= fSegs; i++) {
            const a = fA0 + ((fA1 - fA0) * i) / fSegs;
            tmpV.set(baCx + rFoyerFront * Math.cos(a), 0, baCz + rFoyerFront * Math.sin(a)).applyMatrix4(invFoyer);
            frontPts.push([tmpV.x, tmpV.z]);
          }
          // Polygon ring in local XZ: front arc left->right, then back-right, back-left
          const poly = [...frontPts, [halfW, -foyerDepth], [-halfW, -foyerDepth]];
          const buildFoyerCap = (yVal, faceUp, mat) => {
            let cx = 0, cz = 0;
            for (const p of poly) { cx += p[0]; cz += p[1]; }
            cx /= poly.length; cz /= poly.length;
            const pos = [cx, yVal, cz], nor = [0, faceUp ? 1 : -1, 0], idx = [];
            for (const p of poly) { pos.push(p[0], yVal, p[1]); nor.push(0, faceUp ? 1 : -1, 0); }
            for (let i = 0; i < poly.length; i++) {
              const a = 1 + i, b = 1 + ((i + 1) % poly.length);
              if (faceUp) idx.push(0, a, b);
              else idx.push(0, b, a);
            }
            const g = new THREE.BufferGeometry();
            g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
            g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
            g.setIndex(idx);
            const m = new THREE.Mesh(g, mat);
            m.receiveShadow = true;
            foyerGrp.add(m);
          };

          const foyerFloorMat = new THREE.MeshStandardMaterial({
            color: '#cfd2d8', roughness: 0.72, metalness: 0.04, emissive: '#383c42', emissiveIntensity: 0.35,
          });
          const foyerCeilMat = new THREE.MeshStandardMaterial({
            color: '#f7f5f0', roughness: 0.85, metalness: 0.0, emissive: '#f4f1ea', emissiveIntensity: 0.58,
          });
          const foyerWallMat = new THREE.MeshStandardMaterial({
            color: '#efede7', roughness: 0.82, metalness: 0.0, emissive: '#dddad2', emissiveIntensity: 0.42,
          });
          const foyerLightPanelMat = new THREE.MeshStandardMaterial({
            color: '#ffffff', emissive: '#fffef8', emissiveIntensity: 2.3, roughness: 0.15,
          });
          const extWinMat = new THREE.MeshStandardMaterial({
            color: '#ffffff', emissive: '#fffdf6', emissiveIntensity: 2.35, roughness: 0.1,
          });
          const pierWoodMat = new THREE.MeshStandardMaterial({
            color: '#8f5d42', roughness: 0.75, metalness: 0.04, emissive: '#331d12', emissiveIntensity: 0.25,
          });
          const lobbyColMat = new THREE.MeshStandardMaterial({
            color: '#eae8e2', roughness: 0.65, metalness: 0.04, emissive: '#c8c6be', emissiveIntensity: 0.35,
          });

          buildFoyerCap(yFoyerFloor, true, foyerFloorMat);
          buildFoyerCap(yFoyerCeil, false, foyerCeilMat);

          // Left and right foyer side walls
          const zStartL = frontPts[0][1], zStartR = frontPts[frontPts.length - 1][1];
          const addFoyerWall = (x0, z0, x1, z1, mat) => {
            const len = Math.hypot(x1 - x0, z1 - z0);
            if (len < 1e-4) return;
            const nx = -(z1 - z0) / len, nz = (x1 - x0) / len;
            const g = new THREE.BufferGeometry();
            g.setAttribute('position', new THREE.Float32BufferAttribute([
              x0, yFoyerFloor, z0, x1, yFoyerFloor, z1, x0, yFoyerCeil, z0, x1, yFoyerCeil, z1,
            ], 3));
            g.setAttribute('normal', new THREE.Float32BufferAttribute([
              nx, 0, nz, nx, 0, nz, nx, 0, nz, nx, 0, nz,
            ], 3));
            g.setIndex([0, 2, 1, 1, 2, 3]);
            const m = new THREE.Mesh(g, mat);
            foyerGrp.add(m);
          };
          // Left side wall (faces +X)
          addFoyerWall(-halfW, -foyerDepth, frontPts[0][0], zStartL, foyerWallMat);
          // Right side wall (faces -X)
          addFoyerWall(frontPts[frontPts.length - 1][0], zStartR, halfW, -foyerDepth, foyerWallMat);

          // Far back wall at z = -foyerDepth with large bright daylit exterior windows
          const sillH = Math.min(0.65, foyerH * 0.2);
          const headH = Math.min(0.30, foyerH * 0.1);
          const winH = Math.max(0.8, foyerH - sillH - headH);
          const winY = yFoyerFloor + sillH + 0.5 * winH;
          addBox(foyerGrp, foyerW, sillH, 0.12, 0, yFoyerFloor + 0.5 * sillH, -foyerDepth, foyerWallMat);
          addBox(foyerGrp, foyerW, headH, 0.12, 0, yFoyerCeil - 0.5 * headH, -foyerDepth, foyerWallMat);
          // Bright exterior glazing plane
          const extPane = new THREE.Mesh(new THREE.PlaneGeometry(foyerW, winH), extWinMat);
          extPane.position.set(0, winY, -foyerDepth + 0.04);
          foyerGrp.add(extPane);
          // Exterior window mullions & transom bar
          const nExtBays = Math.max(4, Math.round(foyerW / 1.8));
          for (let i = 0; i <= nExtBays; i++) {
            const mx = -halfW + (foyerW * i) / nExtBays;
            addBox(foyerGrp, 0.11, winH, 0.14, mx, winY, -foyerDepth + 0.08, frameMat);
          }
          addBox(foyerGrp, foyerW, 0.08, 0.14, 0, yFoyerFloor + sillH + winH * 0.74, -foyerDepth + 0.08, frameMat);

          // Optional photo of the lobby / outside on the far wall (real depth behind the glass), and overall foyer brightness
          const fBright = ge.foyer_brightness != null ? Number(ge.foyer_brightness) : 1.0;
          for (const fm of [foyerFloorMat, foyerCeilMat, foyerWallMat, foyerLightPanelMat, extWinMat, lobbyColMat]) fm.emissiveIntensity *= fBright;
          const fImg = ge.foyer_image && D.outside_imgs ? D.outside_imgs[ge.foyer_image] : null;
          if (fImg) {
            const ftex = new THREE.TextureLoader().load('data:image/jpeg;base64,' + fImg); ftex.colorSpace = THREE.SRGBColorSpace;
            const fb = Number(ge.foyer_image_brightness ?? 1.4);
            const fpl = new THREE.Mesh(new THREE.PlaneGeometry(foyerW, foyerH), new THREE.MeshBasicMaterial({ map: ftex, color: new THREE.Color(fb, fb, fb), fog: false }));
            fpl.position.set(0, yFoyerFloor + 0.5 * foyerH, -foyerDepth + 0.2); foyerGrp.add(fpl);
          }

          // Glowing recessed / linear ceiling lights
          const nLightRows = 2;
          for (let r = 0; r < nLightRows; r++) {
            const lz = -foyerDepth * (0.28 + 0.40 * r);
            const nFixtures = 3;
            for (let k = 0; k < nFixtures; k++) {
              const lx = -openChordW * 0.42 + (openChordW * 0.84 * k) / Math.max(1, nFixtures - 1);
              const strip = new THREE.Mesh(new THREE.PlaneGeometry(openChordW * 0.24, 0.22), foyerLightPanelMat);
              strip.rotation.x = Math.PI / 2;
              strip.position.set(lx, yFoyerCeil - 0.01, lz);
              foyerGrp.add(strip);
            }
          }

          // Architectural columns/piers visible through the glass in wide glazed entrances
          if (openChordW > 3.0) {
            addBox(foyerGrp, 0.52, foyerH, 0.52, -openChordW * 0.28, yFoyerFloor + 0.5 * foyerH, -foyerDepth * 0.44, pierWoodMat);
            const addCol = (cx, cz, radCol) => {
              const col = new THREE.Mesh(new THREE.CylinderGeometry(radCol, radCol, foyerH, 16), lobbyColMat);
              col.position.set(cx, yFoyerFloor + 0.5 * foyerH, cz);
              foyerGrp.add(col);
            };
            addCol(-openChordW * 0.13, -foyerDepth * 0.66, 0.21);
            addCol(openChordW * 0.24, -foyerDepth * 0.52, 0.22);
          }

          // foyer_detail (default on): the lobby reads as a place: tiled floor, ceiling downlights, a brick pier, a counter, doors and a notice board, and a street beyond the far windows
          if (ge.foyer_detail !== false) {
            const cvT = (w, h, draw) => { const cv = document.createElement('canvas'); cv.width = w; cv.height = h; draw(cv.getContext('2d'), w, h); const t = new THREE.CanvasTexture(cv); t.colorSpace = THREE.SRGBColorSpace; return t; };
            const tiles = cvT(256, 256, (g, w, h) => { g.fillStyle = '#8f8c84'; g.fillRect(0, 0, w, h); for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { const v = 150 + ((i * 7 + j * 13) % 5) * 9; g.fillStyle = `rgb(${v + 20},${v + 16},${v + 8})`; g.fillRect(i * 64 + 2, j * 64 + 2, 60, 60); } });
            tiles.wrapS = tiles.wrapT = THREE.RepeatWrapping; tiles.repeat.set(foyerW / 2.4, foyerDepth / 2.4); foyerFloorMat.map = tiles; foyerFloorMat.color.set('#ffffff'); foyerFloorMat.emissiveMap = tiles; foyerFloorMat.emissive.set('#8a8780'); foyerFloorMat.emissiveIntensity = 0.7; foyerFloorMat.roughness = 0.35; foyerFloorMat.needsUpdate = true;
            const street = cvT(1024, 256, (g, w, h) => { const sk = g.createLinearGradient(0, 0, 0, h); sk.addColorStop(0, '#cfe0ee'); sk.addColorStop(0.6, '#eef3f4'); sk.addColorStop(1, '#d9d6cf'); g.fillStyle = sk; g.fillRect(0, 0, w, h);
              let sd = 5; const rn = () => { sd = (sd * 16807) % 2147483647; return sd / 2147483647; };
              for (let x = 0; x < w;) { const bw = 60 + rn() * 130, bh = 70 + rn() * 110, v = 150 + rn() * 60; g.fillStyle = `rgb(${v},${v - 4},${v - 12})`; g.fillRect(x, h - bh, bw - 6, bh);
                g.fillStyle = 'rgba(70,84,100,0.55)'; for (let yy = h - bh + 10; yy < h - 28; yy += 22) for (let xx = x + 8; xx < x + bw - 18; xx += 20) g.fillRect(xx, yy, 11, 13); x += bw; }
              g.fillStyle = '#8f8d88'; g.fillRect(0, h - 16, w, 16); });
            extWinMat.map = street; extWinMat.emissiveMap = street; extWinMat.emissive.set('#ffffff'); extWinMat.emissiveIntensity *= Number(ge.exterior_brightness ?? 0.62); extWinMat.needsUpdate = true;
            const brick = cvT(256, 256, (g, w, h) => { g.fillStyle = '#6d5a50'; g.fillRect(0, 0, w, h); for (let j = 0; j < 16; j++) for (let i = -1; i < 4; i++) { const v = (((i * 5 + j * 3) % 4) + 4) % 4; g.fillStyle = ['#9a4f38', '#a35a40', '#8c4632', '#a8634a'][v]; g.fillRect(i * 64 + (j % 2) * 32 + 2, j * 16 + 2, 60, 12); } });
            brick.wrapS = brick.wrapT = THREE.RepeatWrapping; brick.repeat.set(1, foyerH / 1.1);
            const brickMat = new THREE.MeshStandardMaterial({ map: brick, roughness: 0.9, emissiveMap: brick, emissive: '#5a5a5a' });
            const darkMat = new THREE.MeshStandardMaterial({ color: '#34363b', roughness: 0.5, metalness: 0.2, emissive: '#101114' });
            const topMat = new THREE.MeshStandardMaterial({ color: '#d8d2c4', roughness: 0.3, emissive: '#6a665c' });
            const woodD = new THREE.MeshStandardMaterial({ color: '#8a5a38', roughness: 0.6, emissive: '#3a2414' });
            const spotMat = new THREE.MeshBasicMaterial({ color: '#fffdf2' });
            addBox(foyerGrp, 0.62, foyerH, 0.62, -halfW * 0.72, yFoyerFloor + 0.5 * foyerH, -foyerDepth * 0.5, brickMat);
            addBox(foyerGrp, Math.min(2.6, foyerW * 0.3), 1.05, 0.7, halfW * 0.45, yFoyerFloor + 0.525, -foyerDepth * 0.7, darkMat);
            addBox(foyerGrp, Math.min(2.6, foyerW * 0.3) + 0.1, 0.04, 0.8, halfW * 0.45, yFoyerFloor + 1.07, -foyerDepth * 0.7, topMat);
            for (const sgn of [-1, 1]) { addBox(foyerGrp, 0.06, 2.1, 0.95, sgn * (halfW - 0.04), yFoyerFloor + 1.05, -foyerDepth * 0.55, woodD); addBox(foyerGrp, 0.05, 0.7, 1.1, sgn * (halfW - 0.04), yFoyerFloor + 1.55, -foyerDepth * 0.25, sgn < 0 ? topMat : darkMat); }
            for (let i = 0; i < 4; i++) for (let j = 0; j < 3; j++) { const d = new THREE.Mesh(new THREE.CircleGeometry(0.07, 14), spotMat); d.rotation.x = Math.PI / 2; d.position.set(-halfW * 0.75 + halfW * 1.5 * i / 3, yFoyerCeil - 0.012, -foyerDepth * (0.18 + 0.3 * j)); foyerGrp.add(d); }
            addBox(foyerGrp, 1.5, 0.06, 0.42, -halfW * 0.2, yFoyerFloor + 0.45, -foyerDepth * 0.82, topMat); for (const bxx of [-0.65, 0.65]) addBox(foyerGrp, 0.05, 0.45, 0.4, -halfW * 0.2 + bxx, yFoyerFloor + 0.225, -foyerDepth * 0.82, darkMat);
            foyerCeilMat.emissiveIntensity *= 0.8; foyerWallMat.emissiveIntensity *= 0.85;
          }
          // Bright interior foyer light
          const foyerLight = new THREE.PointLight('#fffaf0', 4.5, foyerDepth * 2.6, 1.4);
          foyerLight.position.set(0, yFoyerCeil - 0.45, -foyerDepth * 0.45);
          foyerGrp.add(foyerLight);

          entranceGroup.add(foyerGrp);
        }

        scene.add(entranceGroup);
      }
    }

    // Wall-mounted illuminated emergency exit signs along the curved back wall
    if (hasExitSigns) {
      const signHousingMat = new THREE.MeshStandardMaterial({ color: '#e6e7e4', roughness: 0.45, metalness: 0.1 });
      const signMatCache = new Map();
      const getSignFaceMat = (style) => {
        const key = (style === 'arrow_left' || style === 'arrow_right') ? style : 'exit';
        if (signMatCache.has(key)) return signMatCache.get(key);
        const c = document.createElement('canvas');
        c.width = 256; c.height = 128;
        const ctx = c.getContext('2d');
        ctx.fillStyle = '#008f3d';
        ctx.fillRect(0, 0, 256, 128);
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 4;
        ctx.strokeRect(6, 6, 244, 116);

        const drawExitIcon = (ox, oy, sc) => {
          ctx.save();
          ctx.translate(ox, oy);
          ctx.scale(sc, sc);
          // White exit doorway
          ctx.fillStyle = '#ffffff';
          ctx.fillRect(0, 0, 48, 84);
          ctx.fillStyle = '#008f3d';
          ctx.fillRect(7, 7, 34, 77);
          // Running figure
          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.arc(64, 18, 9, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 9;
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';
          ctx.beginPath();
          ctx.moveTo(64, 29); ctx.lineTo(54, 52); ctx.lineTo(36, 76);
          ctx.moveTo(54, 52); ctx.lineTo(76, 60); ctx.lineTo(84, 78);
          ctx.moveTo(44, 42); ctx.lineTo(63, 35); ctx.lineTo(84, 44);
          ctx.stroke();
          ctx.restore();
        };

        const drawArrow = (cx, cy, dir) => {
          ctx.save();
          ctx.translate(cx, cy);
          ctx.scale(dir, 1);
          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.moveTo(-40, -10);
          ctx.lineTo(6, -10);
          ctx.lineTo(6, -28);
          ctx.lineTo(42, 0);
          ctx.lineTo(6, 28);
          ctx.lineTo(6, 10);
          ctx.lineTo(-40, 10);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        };

        if (key === 'arrow_left') {
          drawArrow(66, 64, -1);
          drawExitIcon(132, 22, 0.98);
        } else if (key === 'arrow_right') {
          drawExitIcon(26, 22, 0.98);
          drawArrow(190, 64, 1);
        } else {
          drawExitIcon(82, 20, 1.04);
        }

        const tex = new THREE.CanvasTexture(c);
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = Math.min(4, renderer.capabilities.getMaxAnisotropy());
        tex.needsUpdate = true;
        const mat = new THREE.MeshStandardMaterial({
          map: tex,
          emissive: '#1ad15e',
          emissiveMap: tex,
          emissiveIntensity: 1.35,
          roughness: 0.35,
          metalness: 0.0,
        });
        signMatCache.set(key, mat);
        return mat;
      };

      for (const es of ROOM.exit_signs) {
        if (!es || typeof es !== 'object' || es.angle_deg == null) continue;
        const ang = rad(Number(es.angle_deg));
        const signW = Math.max(0.05, Number(es.width_m ?? 0.32));
        const signH = Math.max(0.05, Number(es.height_m ?? 0.16));
        const signD = Math.max(0.01, Number(es.depth_m ?? 0.04));
        const signY = es.y != null ? Number(es.y) : Math.min(rh - 0.5 * signH - 0.2, rh * 0.8);
        const style = String(es.style || 'exit').toLowerCase();
        const rSign = baR - signD * 0.5 - 0.015;

        const grp = new THREE.Group();
        grp.name = 'exit_sign';
        grp.position.set(baCx + rSign * Math.cos(ang), signY, baCz + rSign * Math.sin(ang));
        grp.rotation.y = Math.atan2(-Math.cos(ang), -Math.sin(ang));

        const housing = new THREE.Mesh(new THREE.BoxGeometry(signW, signH, signD), signHousingMat);
        housing.castShadow = true;
        housing.receiveShadow = true;
        grp.add(housing);

        const face = new THREE.Mesh(
          new THREE.PlaneGeometry(Math.max(0.02, signW - 0.014), Math.max(0.02, signH - 0.014)),
          getSignFaceMat(style)
        );
        face.position.set(0, 0, signD * 0.5 + 0.002);
        grp.add(face);

        scene.add(grp);
      }
    }

    // Straight side walls and front wall (inward-facing, world-metre UVs)
    const addStraightWall = (x0, z0, x1, z1) => {
      const len = Math.hypot(x1 - x0, z1 - z0);
      if (len < 1e-4) return;
      const nx = -(z1 - z0) / len, nz = (x1 - x0) / len;
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute([
        x0, minFloorY, z0,
        x1, minFloorY, z1,
        x0, rh, z0,
        x1, rh, z1,
      ], 3));
      g.setAttribute('normal', new THREE.Float32BufferAttribute([
        nx, 0, nz, nx, 0, nz, nx, 0, nz, nx, 0, nz,
      ], 3));
      g.setAttribute('uv', new THREE.Float32BufferAttribute([
        0, 0, len, 0, 0, wallH, len, wallH,
      ], 2));
      g.setIndex([0, 1, 2, 1, 3, 2]);
      const m = new THREE.Mesh(g, wallMat);
      m.receiveShadow = true;
      scene.add(m);
    };
    if (hasSideWalls) {
      addStraightWall(baCx - baR, baCz, baCx - baR, zFront);
      addStraightWall(baCx - baR, zFront, baCx + baR, zFront);
      addStraightWall(baCx + baR, zFront, baCx + baR, baCz);
    } else {
      addStraightWall(baCx - baR, baCz, baCx + baR, baCz);
    }
  } else {
    const floorGeo = new THREE.PlaneGeometry(rw, rd, 1, 1);
    floorGeo.rotateX(-Math.PI / 2);
    floorGeo.translate(rcx, 0, rcz);
    const fpos = floorGeo.attributes.position;
    for (let i = 0; i < fpos.count; i++) fpos.setY(i, floorY(fpos.getX(i), fpos.getZ(i)));
    if (hasRoomFloorTex || roomFloorMatCfg) {
      const fTile = roomFloorMatCfg
        ? Math.max(0.01, Number(roomFloorMatCfg.tile_m) || 1.5)
        : Math.max(0.01, Number(ROOM.floor_tile_m) || 1.0);
      const fuv = floorGeo.attributes.uv;
      for (let i = 0; i < fpos.count; i++) fuv.setXY(i, fpos.getX(i) / fTile, fpos.getZ(i) / fTile);
      fuv.needsUpdate = true;
    } else if (roomPat) {
      applyPatternUVs(floorGeo, roomPat);
    }
    floorGeo.computeVertexNormals();
    const floorMesh = new THREE.Mesh(floorGeo, floorMat);
    floorMesh.receiveShadow = true;
    scene.add(floorMesh);

    const scalePlaneUVs = (geo, w, h, uOff = 0, vOff = 0) => {
      const uv = geo.attributes.uv;
      for (let i = 0; i < uv.count; i++) uv.setXY(i, (uv.getX(i) * w) / wallTileM + uOff, (uv.getY(i) * h) / wallTileM + vOff);
      uv.needsUpdate = true;
    };
    const scaleWallUVs = (geo, w, h, uOff = 0, vOff = 0) => {
      if (!wallPanelsCfg) return scalePlaneUVs(geo, w, h, uOff, vOff);
      const uv = geo.attributes.uv;
      for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * w, uv.getY(i) * h);
      uv.needsUpdate = true;
    };

    const ceilGeo = new THREE.PlaneGeometry(rw, rd);
    scalePlaneUVs(ceilGeo, rw, rd, 0.13, 0.27);
    ceilGeo.rotateX(Math.PI / 2);
    const ceilMesh = new THREE.Mesh(ceilGeo, ceilMat);
    ceilMesh.position.set(rcx, rh, rcz);
    ceilMesh.receiveShadow = true;
    scene.add(ceilMesh);

    const rawOpenings = Array.isArray(ROOM.openings) ? ROOM.openings : [];
    const openingsByWall = { back: [], front: [], left: [], right: [] };
    for (const op of rawOpenings) {
      if (!op || typeof op !== 'object') continue;
      const wName = String(op.wall || '').toLowerCase();
      if (!openingsByWall[wName]) continue;
      const ow = Number(op.width), oh = Number(op.height);
      if (!(ow > 1e-4) || !(oh > 1e-4)) continue;
      const isZ = (wName === 'back' || wName === 'front');
      const spanMin = isZ ? rx0 : rz0, spanMax = isZ ? rx1 : rz1;
      const cCoord = isZ ? Number(op.x ?? 0) : Number(op.z ?? op.x ?? 0);
      const oy = Number(op.y ?? 0);
      const a0 = Math.max(spanMin, cCoord - 0.5 * ow), a1 = Math.min(spanMax, cCoord + 0.5 * ow);
      const b0 = Math.max(minFloorY, oy), b1 = Math.min(rh, oy + oh);
      if (a1 - a0 <= 1e-4 || b1 - b0 <= 1e-4) continue;
      const depth = Math.max(0.05, Number(op.depth ?? 0.35));
      openingsByWall[wName].push({ a0, a1, b0, b1, depth });
    }

    const hasAnyOpening = Object.values(openingsByWall).some((arr) => arr.length > 0);
    let revealMat = null;
    if (hasAnyOpening) {
      const uRevealBounce = { value: 0.75 };
      revealMat = new THREE.MeshStandardMaterial({
        color: ROOM.walls || '#1b1c20',
        map: plasterTex ? plasterTex.colorTex : null,
        bumpMap: plasterTex ? plasterTex.bumpTex : null,
        bumpScale: plasterTex ? wallBump : 0,
        roughnessMap: plasterTex ? plasterTex.roughTex : null,
        roughness: plasterTex ? 1.0 : wallRough,
        metalness: wallMat.metalness,
        envMapIntensity: 0.45,
      });
      revealMat.customProgramCacheKey = () => 'room-opening-reveal-v1';
      revealMat.onBeforeCompile = (sh) => {
        sh.uniforms.uRevealBounce = uRevealBounce;
        sh.uniforms.uWallMottle = { value: wallMottle };
        sh.vertexShader = sh.vertexShader
          .replace('#include <common>', '#include <common>\nattribute float aRevealDepth;\nvarying float vRevealDepth;\nvarying vec3 vWallWorldPos;\nvarying vec3 vWallWorldNormal;')
          .replace('#include <project_vertex>', '#include <project_vertex>\nvRevealDepth = aRevealDepth;\nvWallWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;\nvWallWorldNormal = normalize(mat3(modelMatrix) * objectNormal);');
        sh.fragmentShader = sh.fragmentShader
          .replace('#include <common>', `#include <common>
            uniform float uRevealBounce;
            uniform float uWallMottle;
            varying float vRevealDepth;
            varying vec3 vWallWorldPos;
            varying vec3 vWallWorldNormal;
            float wHash(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
            float wNoise(vec2 p){ vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
              return mix(mix(wHash(i), wHash(i + vec2(1.0, 0.0)), u.x), mix(wHash(i + vec2(0.0, 1.0)), wHash(i + vec2(1.0, 1.0)), u.x), u.y); }`)
          .replace('#include <map_fragment>', `#include <map_fragment>
            vec3 wp = vWallWorldPos;
            vec3 wn = normalize(vWallWorldNormal);
            vec2 macroUv = abs(wn.y) > 0.5 ? wp.xz : (abs(wn.x) > 0.5 ? wp.zy : wp.xy);
            float macroN = (wNoise(macroUv * 0.35 + 3.1) - 0.5) * 0.65 + (wNoise(macroUv * 0.85 + 11.7) - 0.5) * 0.35;
            diffuseColor.rgb *= (1.0 + uWallMottle * 0.45 * macroN);`)
          .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
            float revGrad = 0.18 + 0.82 * smoothstep(0.0, 1.0, clamp(vRevealDepth, 0.0, 1.0));
            totalEmissiveRadiance += diffuseColor.rgb * uRevealBounce * revGrad;`);
      };
      revealMat.needsUpdate = true;
      roomRevealMatRef = revealMat;
      glowControls.push({ kind: 'emissive', uInt: uRevealBounce, baseInt: 0.75 });
    }

    const uvDiv = wallPanelsCfg ? 1.0 : wallTileM;
    const addRevealQuad = (p0, p1, p2, p3, nx, ny, nz, uvs, depths) => {
      const e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
      const e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
      const cx = e1y * e2z - e1z * e2y, cy = e1z * e2x - e1x * e2z, cz = e1x * e2y - e1y * e2x;
      const flip = (cx * nx + cy * ny + cz * nz) < 0;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute([
        p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2], p3[0], p3[1], p3[2],
      ], 3));
      geo.setAttribute('normal', new THREE.Float32BufferAttribute([
        nx, ny, nz, nx, ny, nz, nx, ny, nz, nx, ny, nz,
      ], 3));
      geo.setAttribute('uv', new THREE.Float32BufferAttribute([
        uvs[0][0], uvs[0][1], uvs[1][0], uvs[1][1], uvs[2][0], uvs[2][1], uvs[3][0], uvs[3][1],
      ], 2));
      geo.setAttribute('aRevealDepth', new THREE.Float32BufferAttribute(depths, 1));
      geo.setIndex(flip ? [0, 2, 1, 0, 3, 2] : [0, 1, 2, 0, 2, 3]);
      const mesh = new THREE.Mesh(geo, revealMat);
      mesh.castShadow = false;
      mesh.receiveShadow = true;
      scene.add(mesh);
    };

    const buildRectWall = (wName, spanMin, spanMax, fixedCoord, rotY, isZWall, inSign, uOff, vOff) => {
      const ops = openingsByWall[wName];
      const spanLen = spanMax - spanMin;
      const addPanel = (a0, a1, b0, b1) => {
        const pw = a1 - a0, ph = b1 - b0;
        if (pw <= 1e-4 || ph <= 1e-4) return;
        const geo = new THREE.PlaneGeometry(pw, ph);
        const uv = geo.attributes.uv;
        const uBase = wallPanelsCfg ? 0 : uOff;
        const vBase = wallPanelsCfg ? 0 : vOff;
        const flipU = (wName === 'front' || wName === 'left');
        const u0 = (flipU ? (spanMax - a1) : (a0 - spanMin)) / uvDiv + uBase;
        const u1 = (flipU ? (spanMax - a0) : (a1 - spanMin)) / uvDiv + uBase;
        const v0 = (b0 - minFloorY) / uvDiv + vBase;
        const v1 = (b1 - minFloorY) / uvDiv + vBase;
        for (let i = 0; i < uv.count; i++) {
          uv.setXY(i, u0 + uv.getX(i) * (u1 - u0), v0 + uv.getY(i) * (v1 - v0));
        }
        uv.needsUpdate = true;
        const mesh = new THREE.Mesh(geo, wallMat);
        mesh.rotation.y = rotY;
        const aMid = 0.5 * (a0 + a1), bMid = 0.5 * (b0 + b1);
        if (isZWall) mesh.position.set(aMid, bMid, fixedCoord);
        else mesh.position.set(fixedCoord, bMid, aMid);
        mesh.castShadow = false;
        mesh.receiveShadow = true;
        scene.add(mesh);
      };

      if (!ops.length) {
        const geo = new THREE.PlaneGeometry(spanLen, wallH);
        scaleWallUVs(geo, spanLen, wallH, uOff, vOff);
        const mesh = new THREE.Mesh(geo, wallMat);
        mesh.rotation.y = rotY;
        if (isZWall) mesh.position.set(0.5 * (spanMin + spanMax), wallMidY, fixedCoord);
        else mesh.position.set(fixedCoord, wallMidY, 0.5 * (spanMin + spanMax));
        mesh.receiveShadow = true;
        scene.add(mesh);
        return;
      }

      if (ops.length === 1) {
        const op = ops[0];
        addPanel(spanMin, op.a0, minFloorY, rh);
        addPanel(op.a1, spanMax, minFloorY, rh);
        addPanel(op.a0, op.a1, minFloorY, op.b0);
        addPanel(op.a0, op.a1, op.b1, rh);
      } else {
        const aCuts = [spanMin, spanMax], bCuts = [minFloorY, rh];
        for (const op of ops) { aCuts.push(op.a0, op.a1); bCuts.push(op.b0, op.b1); }
        aCuts.sort((a, b) => a - b); bCuts.sort((a, b) => a - b);
        const uniq = (arr) => arr.filter((v, i) => i === 0 || v - arr[i - 1] > 1e-4);
        const ua = uniq(aCuts), ub = uniq(bCuts);
        for (let i = 0; i < ua.length - 1; i++) {
          const a0 = ua[i], a1 = ua[i + 1], am = 0.5 * (a0 + a1);
          for (let j = 0; j < ub.length - 1; j++) {
            const b0 = ub[j], b1 = ub[j + 1], bm = 0.5 * (b0 + b1);
            if (ops.some((op) => am > op.a0 && am < op.a1 && bm > op.b0 && bm < op.b1)) continue;
            addPanel(a0, a1, b0, b1);
          }
        }
      }

      const outSign = -inSign;
      for (const op of ops) {
        const extDepth = op.depth + 0.15;
        const cIn = fixedCoord, cOut = fixedCoord + outSign * extDepth;
        const dFar = extDepth / Math.max(0.05, op.depth);
        const depths = [0, dFar, dFar, 0];
        const vB0 = (op.b0 - minFloorY) / uvDiv, vB1 = (op.b1 - minFloorY) / uvDiv;
        const uA0 = (op.a0 - spanMin) / uvDiv, uA1 = (op.a1 - spanMin) / uvDiv;
        const uExt = extDepth / uvDiv;
        const uvSide = [[0, vB0], [uExt, vB0], [uExt, vB1], [0, vB1]];
        const uvHoriz = [[uA0, 0], [uA0, uExt], [uA1, uExt], [uA1, 0]];
        if (isZWall) {
          addRevealQuad([op.a0, op.b0, cIn], [op.a0, op.b0, cOut], [op.a0, op.b1, cOut], [op.a0, op.b1, cIn], 1, 0, 0, uvSide, depths);
          addRevealQuad([op.a1, op.b0, cIn], [op.a1, op.b0, cOut], [op.a1, op.b1, cOut], [op.a1, op.b1, cIn], -1, 0, 0, uvSide, depths);
          addRevealQuad([op.a0, op.b1, cIn], [op.a0, op.b1, cOut], [op.a1, op.b1, cOut], [op.a1, op.b1, cIn], 0, -1, 0, uvHoriz, depths);
          addRevealQuad([op.a0, op.b0, cIn], [op.a0, op.b0, cOut], [op.a1, op.b0, cOut], [op.a1, op.b0, cIn], 0, 1, 0, uvHoriz, depths);
        } else {
          addRevealQuad([cIn, op.b0, op.a0], [cOut, op.b0, op.a0], [cOut, op.b1, op.a0], [cIn, op.b1, op.a0], 0, 0, 1, uvSide, depths);
          addRevealQuad([cIn, op.b0, op.a1], [cOut, op.b0, op.a1], [cOut, op.b1, op.a1], [cIn, op.b1, op.a1], 0, 0, -1, uvSide, depths);
          addRevealQuad([cIn, op.b1, op.a0], [cOut, op.b1, op.a0], [cOut, op.b1, op.a1], [cIn, op.b1, op.a1], 0, -1, 0, uvHoriz, depths);
          addRevealQuad([cIn, op.b0, op.a0], [cOut, op.b0, op.a0], [cOut, op.b0, op.a1], [cIn, op.b0, op.a1], 0, 1, 0, uvHoriz, depths);
        }
        const recRange = Math.max(2.5, Math.max(op.a1 - op.a0, op.b1 - op.b0) * 0.9);
        const recFill = new THREE.PointLight('#fff5e4', 3.0, recRange, 2);
        const aMid = 0.5 * (op.a0 + op.a1), bMid = 0.5 * (op.b0 + op.b1);
        const cLight = fixedCoord + outSign * Math.min(op.depth * 0.5, extDepth * 0.5);
        if (isZWall) recFill.position.set(aMid, bMid, cLight);
        else recFill.position.set(cLight, bMid, aMid);
        recFill.castShadow = false;
        scene.add(recFill);
        glowControls.push({ kind: 'reveal_light', light: recFill, baseInt: 3.0 });
      }
    };

    buildRectWall('back', rx0, rx1, rz0, 0, true, 1, 0.0, 0.0);
    buildRectWall('front', rx0, rx1, rz1, Math.PI, true, -1, 0.41, 0.19);
    buildRectWall('left', rz0, rz1, rx0, Math.PI / 2, false, 1, 0.29, 0.07);
    buildRectWall('right', rz0, rz1, rx1, -Math.PI / 2, false, -1, 0.63, 0.31);
  }

  const lights = ROOM.lights || [];
  const hasDirOrSpot = lights.some((lt) => {
    const t = (lt.type || 'point').toLowerCase();
    return t === 'directional' || t === 'spot';
  });
  const isStandardRoom = !hasDirOrSpot && !(L.lighting && (L.lighting.ambient != null || L.lighting.exposure != null));

  const amb = ROOM.ambient ?? 0.5;
  hemiIntensity = 0.8 * amb * LIGHT_AMB;
  const hemiSky = isStandardRoom ? (ROOM.ceiling || ROOM.walls || '#e8d8c4') : (ROOM.walls || '#e8d8c4');
  const roomHemi = new THREE.HemisphereLight(hemiSky, ROOM.floor || '#3a3d42', hemiIntensity);
  const roomAmb = new THREE.AmbientLight('#ffffff', 0.6 * amb * LIGHT_AMB);
  scene.add(roomHemi, roomAmb);
  ambientLights.push({ light: roomHemi, base: hemiIntensity }, { light: roomAmb, base: roomAmb.intensity });

  const roomLightObjs = [];
  lights.forEach((lt, idx) => {
    const ltype = (lt.type || 'point').toLowerCase();
    const col = lt.color || '#fff1dd';
    if (ltype === 'directional') {
      const dl = new THREE.DirectionalLight(col, lt.intensity ?? 1.0);
      dl.position.fromArray(lt.pos || [rcx, rh - 0.5, rz0]);
      dl.target.position.fromArray(lt.target || [rcx, floorY(rcx, rcz), rcz]);
      const wantShadow = lt.cast_shadow != null ? !!lt.cast_shadow : true;
      if (wantShadow) {
        dl.castShadow = true;
        dl.shadow.mapSize.set(2048, 2048);
        dl.shadow.bias = -0.0005;
        dl.shadow.normalBias = 0.015;
        dl.shadow.radius = 3;
        const rSpan = Math.max(rw, rd, rh) * 0.65;
        const sc = dl.shadow.camera;
        sc.left = -rSpan; sc.right = rSpan;
        sc.top = rSpan; sc.bottom = -rSpan;
        sc.near = 0.2;
        sc.far = dl.position.distanceTo(dl.target.position) + Math.hypot(rw, rh, rd) + 2;
        sc.updateProjectionMatrix();
      }
      scene.add(dl, dl.target);
      roomLightObjs.push({ light: dl, type: ltype, castShadow: wantShadow, base: dl.intensity });
    } else if (ltype === 'spot') {
      const dist = lt.range_m != null ? Number(lt.range_m) : 0;
      const angle = rad(Math.min(89, Math.max(1, Number(lt.angle_deg ?? 45))));
      const penumbra = Math.min(1, Math.max(0, Number(lt.penumbra ?? 0.5)));
      const decay = lt.decay != null ? Number(lt.decay) : 2;
      const sl = new THREE.SpotLight(col, lt.intensity ?? 1.0, dist, angle, penumbra, decay);
      sl.position.fromArray(lt.pos || [rcx, rh - 0.5, rz0]);
      sl.target.position.fromArray(lt.target || [rcx, floorY(rcx, rcz), rcz]);
      const wantShadow = lt.cast_shadow != null ? !!lt.cast_shadow : true;
      if (wantShadow) {
        sl.castShadow = true;
        sl.shadow.mapSize.set(2048, 2048);
        sl.shadow.bias = -0.0005;
        sl.shadow.normalBias = 0.015;
        sl.shadow.radius = 3;
        if (SOFT_SHADOWS) { sl.shadow.radius = Number(ROOM.soft_shadows.radius ?? 5); sl.shadow.blurSamples = 25; const sm = Number(ROOM.soft_shadows.map ?? 1024); sl.shadow.mapSize.set(sm, sm); if (ROOM.soft_shadows.bias != null) sl.shadow.bias = Number(ROOM.soft_shadows.bias); }
        sl.shadow.camera.near = 0.2;
        sl.shadow.camera.far = dist > 0 ? dist : (Math.hypot(rw, rh, rd) + 4);
        sl.shadow.camera.updateProjectionMatrix();
      }
      scene.add(sl, sl.target);
      roomLightObjs.push({ light: sl, type: ltype, castShadow: wantShadow, base: sl.intensity });
    } else {
      const dist = lt.range_m != null ? Number(lt.range_m) : 0;
      const decay = lt.decay != null ? Number(lt.decay) : (isStandardRoom ? 0 : 2);
      const plScale = (isStandardRoom && lt.decay == null) ? 1.5 : 2.0;
      const pl = new THREE.PointLight(col, plScale * (lt.intensity ?? 1.0), dist, decay);
      pl.position.fromArray(lt.pos || [rcx, rh - 0.5, rcz]);
      const wantShadow = lt.cast_shadow != null ? !!lt.cast_shadow : (idx < 2);
      if (wantShadow) {
        pl.castShadow = true;
        pl.shadow.mapSize.set(1024, 1024);
        pl.shadow.bias = -0.001;
        pl.shadow.normalBias = 0.015;
        pl.shadow.radius = 3;
      }
      scene.add(pl);
      roomLightObjs.push({ light: pl, type: ltype, castShadow: wantShadow, base: pl.intensity });
    }
  });
  const primaryEntry =
    roomLightObjs.find((o) => (o.type === 'spot' || o.type === 'directional') && o.castShadow) ||
    roomLightObjs.find((o) => o.type === 'spot' || o.type === 'directional') ||
    roomLightObjs.find((o) => o.castShadow) ||
    roomLightObjs[0] || null;
  for (const o of roomLightObjs) {
    if (o === primaryEntry) { primaryLight = o.light; primaryLightBase = o.base; }
    else { secondaryLights.push({ light: o.light, base: o.base }); }
    if (o.castShadow) shadowLights.push({ light: o.light, base: o.light.shadow.intensity ?? 1.0 });
  }

  controls.maxDistance = Math.max(0.5 * Math.hypot(rw, rh, rd), HAS_EXPLICIT_CAM ? explicitCamDist * 4 : 0);
  sceneBox.expandByPoint(new THREE.Vector3(rx0, minFloorY, rz0));
  sceneBox.expandByPoint(new THREE.Vector3(rx1, rh, rz1));
} else {
  const rayVS = `varying vec3 vRay; void main(){ vec4 wp = modelMatrix * vec4(position, 1.0); vRay = wp.xyz - cameraPosition; gl_Position = projectionMatrix * viewMatrix * wp; }`;
  if (!HDRI_MODE) {
    dome = new THREE.Mesh(new THREE.SphereGeometry(5000, 48, 24), new THREE.ShaderMaterial({
      uniforms: U, side: THREE.BackSide, depthTest: false, depthWrite: false, toneMapped: false, vertexShader: rayVS,
      fragmentShader: `varying vec3 vRay; ${GLSL}
        void main(){ vec3 d = normalize(vRay);
          vec3 c = d.y >= 0.0 ? sky(d) : (uFogMode > 0.5 ? uFogCol : skyBase(normalize(vec3(d.x, 0.004, d.z))));
          if (uLinearOut > 0.5) { gl_FragColor = vec4(toLin(c), 1.0); }
          else { c += (hash(gl_FragCoord.xy) - 0.5) / 255.0; gl_FragColor = vec4(c, 1.0); } }` }));
    dome.renderOrder = -10; dome.frustumCulled = false; scene.add(dome);
  }

  if (HAS_SEA) {
    const seaGeo = new THREE.CircleGeometry(20000, 64);
    seaGeo.rotateX(-Math.PI / 2);
    seaNormTex = makeSeaNormalMap();
    const seaMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(L.sea_color || '#2f5d78'),
      roughness: 0.35,
      metalness: 0,
      normalMap: seaNormTex,
      normalScale: new THREE.Vector2(0.18, 0.18),
    });
    seaMesh = new THREE.Mesh(seaGeo, seaMat);
    seaMesh.receiveShadow = true;
    seaMesh.frustumCulled = false;
    scene.add(seaMesh);
  }

  if (!HDRI_MODE) {
    const es = new THREE.Scene();
    es.add(new THREE.Mesh(new THREE.SphereGeometry(100, 32, 16), new THREE.ShaderMaterial({
      uniforms: U, side: THREE.BackSide, vertexShader: `varying vec3 vDir; void main(){ vDir = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: `varying vec3 vDir; ${GLSL}
        void main(){ vec3 d = normalize(vDir);
          vec3 low = uFogMode > 0.5 ? toLin(uFogCol) * 0.35 : vec3(0.03, 0.035, 0.045);
          gl_FragColor = vec4(d.y >= 0.0 ? toLin(skyBase(d)) : low, 1.0); }` })));
    const pm = new THREE.PMREMGenerator(renderer);
    scene.environment = pm.fromScene(es, 0, 1, 500).texture; pm.dispose();
    scene.environmentIntensity = (FOG_MODE ? 0.5 : 0.6) * LIGHT_AMB;
  }
  sunLight = new THREE.DirectionalLight(FOG_MODE ? '#F4F6F0' : (SUN_CFG.color || (SUN_CFG.elevation_deg >= 30 ? '#FFF6EC' : '#FFBE8A')), FOG_MODE ? 0.9 : 4.2);
  sunLight.castShadow = true; sunLight.shadow.mapSize.set(4096, 4096);
  sunLight.shadow.bias = -0.0004; sunLight.shadow.normalBias = 0.10; sunLight.shadow.radius = Number(SUN_CFG.shadow_softness ?? 2.5);
  if (FOG_MODE) sunLight.shadow.intensity = 0.45;
  scene.add(sunLight, sunLight.target);
  primaryLight = sunLight; primaryLightBase = sunLight.intensity;
  shadowLights.push({ light: sunLight, base: sunLight.shadow.intensity ?? 1.0 });
  hemiIntensity = (HDRI_MODE ? 0.7 * 0.35 : (FOG_MODE ? 2.6 : 0.7)) * LIGHT_AMB;
  const outHemi = new THREE.HemisphereLight(FOG_MODE ? fogColor : '#BFC6DD', FOG_MODE ? '#6b7468' : '#5A5048', hemiIntensity);
  scene.add(outHemi);
  ambientLights.push({ light: outHemi, base: hemiIntensity });
  if (FOG_MODE) {
    const outAmb = new THREE.AmbientLight('#ffffff', 0.5 * LIGHT_AMB);
    scene.add(outAmb);
    ambientLights.push({ light: outAmb, base: outAmb.intensity });
  }
}

// ---------- terrain ----------
function hash2(ix, iz, seed) {
  let h = (Math.imul(ix, 374761393) + Math.imul(iz, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}
function vnoise(x, z, seed) {
  const ix = Math.floor(x), iz = Math.floor(z), fx = x - ix, fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx), uz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz, seed), b = hash2(ix + 1, iz, seed);
  const c = hash2(ix, iz + 1, seed), d = hash2(ix + 1, iz + 1, seed);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}
function makeRng(seed) {
  let a = (seed >>> 0) || 1;
  return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function buildCoverCanvasTex(pal) {
  const sz = 512, c = document.createElement('canvas');
  c.width = c.height = sz;
  const ctx = c.getContext('2d');
  let dark = pal[0], darkL = Infinity;
  for (const col of pal) {
    const l = 0.2126 * col.r + 0.7152 * col.g + 0.0722 * col.b;
    if (l < darkL) { darkL = l; dark = col; }
  }
  const bg = dark.clone().multiplyScalar(0.55);
  ctx.fillStyle = '#' + bg.getHexString();
  ctx.fillRect(0, 0, sz, sz);
  const rng = makeRng(4321), cHi = new THREE.Color(), cLo = new THREE.Color();
  for (let i = 0; i < 240; i++) {
    const cx = rng() * sz, cy = rng() * sz, radPx = 28 + rng() * 34;
    const base = pal[Math.floor(rng() * pal.length)];
    const br = 0.88 + rng() * 0.24;
    cHi.copy(base).multiplyScalar(br * 1.15);
    cLo.copy(base).multiplyScalar(br * 0.55);
    const hexHi = '#' + cHi.getHexString(), hexLo = '#' + cLo.getHexString();
    for (let ox = -sz; ox <= sz; ox += sz) {
      for (let oy = -sz; oy <= sz; oy += sz) {
        const px = cx + ox, py = cy + oy;
        if (px + radPx < 0 || px - radPx > sz || py + radPx < 0 || py - radPx > sz) continue;
        const g = ctx.createRadialGradient(px - radPx * 0.15, py - radPx * 0.15, radPx * 0.08, px, py, radPx);
        g.addColorStop(0, hexHi);
        g.addColorStop(0.7, hexLo);
        g.addColorStop(1, 'rgba(0,0,0,0)');
        ctx.fillStyle = g;
        ctx.beginPath(); ctx.arc(px, py, radPx, 0, Math.PI * 2); ctx.fill();
      }
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  tex.needsUpdate = true;
  return tex;
}

const T = (ROOM || BL) ? null : (L.terrain || null);
const T_ZNEAR = T ? Math.max(T.z[0], T.z[1]) : 0;
let blTerrain = null, blHeights = null;
if (BL && BL.terrain) {
  blTerrain = BL.terrain;
  const hBytes = b64ToBytes(blTerrain.heights);
  blHeights = new Float32Array(hBytes.buffer, hBytes.byteOffset, hBytes.byteLength / 4);
}
function pnoise(x, y, per, seed) {
  const ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy);
  const x0 = ((ix % per) + per) % per, x1 = (x0 + 1) % per;
  const y0 = ((iy % per) + per) % per, y1 = (y0 + 1) % per;
  const a = hash2(x0, y0, seed), b = hash2(x1, y0, seed);
  const c = hash2(x0, y1, seed), d = hash2(x1, y1, seed);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}
function buildCheckerPatternTex(pat) {
  const sz = 512, tiles = 8, tilePx = sz / tiles;
  const c = document.createElement('canvas');
  c.width = c.height = sz;
  const ctx = c.getContext('2d'), img = ctx.createImageData(sz, sz), d = img.data;
  const rawCols = (Array.isArray(pat.colors) && pat.colors.length >= 2) ? pat.colors : ['#e8e4dc', '#222428'];
  const cA = new THREE.Color(rawCols[0]).convertLinearToSRGB();
  const cB = new THREE.Color(rawCols[1]).convertLinearToSRGB();
  const rgb = [
    [cA.r * 255, cA.g * 255, cA.b * 255],
    [cB.r * 255, cB.g * 255, cB.b * 255],
  ];
  const jitter = new Float32Array(tiles * tiles);
  for (let ty = 0; ty < tiles; ty++) {
    for (let tx = 0; tx < tiles; tx++) {
      jitter[ty * tiles + tx] = 0.94 + hash2(tx, ty, 521) * 0.12;
    }
  }
  for (let y = 0; y < sz; y++) {
    const ty = Math.floor(y / tilePx), ly = y - ty * tilePx;
    const groutY = ly === 0 || ly === tilePx - 1;
    for (let x = 0; x < sz; x++) {
      const tx = Math.floor(x / tilePx), lx = x - tx * tilePx;
      const isGrout = groutY || lx === 0 || lx === tilePx - 1;
      const col = rgb[(tx + ty) & 1];
      const jt = jitter[ty * tiles + tx];
      const mottle = 0.95 + 0.10 * (0.65 * pnoise(x / 16, y / 16, 32, 71) + 0.35 * pnoise(x / 4, y / 4, 128, 131));
      const mul = jt * mottle * (isGrout ? 0.55 : 1.0);
      const o = (y * sz + x) * 4;
      d[o] = Math.min(255, Math.max(0, Math.round(col[0] * mul)));
      d[o + 1] = Math.min(255, Math.max(0, Math.round(col[1] * mul)));
      d[o + 2] = Math.min(255, Math.max(0, Math.round(col[2] * mul)));
      d[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}
function applyPatternUVs(geo, pat) {
  const tile = Math.max(0.01, Number(pat.tile) || 1.0);
  const span = 8 * tile;
  const rot = rad(Number(pat.rotation_deg) || 0);
  const cr = Math.cos(rot), sr = Math.sin(rot);
  const pos = geo.attributes.position, uv = geo.attributes.uv;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), z = pos.getZ(i);
    const rx = x * cr - z * sr, rz = x * sr + z * cr;
    uv.setXY(i, rx / span, rz / span);
  }
  uv.needsUpdate = true;
}
function buildPlasterTextures(mottle = 0.15, baseRough = 0.96, ceilRough = baseRough) {
  const sz = 512;
  const needSeparateCeilRough = Math.abs(ceilRough - baseRough) > 0.005;
  const cCol = document.createElement('canvas'), cBmp = document.createElement('canvas'), cRgh = document.createElement('canvas');
  cCol.width = cCol.height = cBmp.width = cBmp.height = cRgh.width = cRgh.height = sz;
  const ctxC = cCol.getContext('2d'), ctxB = cBmp.getContext('2d'), ctxR = cRgh.getContext('2d');
  const imgC = ctxC.createImageData(sz, sz), imgB = ctxB.createImageData(sz, sz), imgR = ctxR.createImageData(sz, sz);
  const dC = imgC.data, dB = imgB.data, dR = imgR.data;
  let cCeilR = null, ctxCR = null, imgCR = null, dCR = null;
  if (needSeparateCeilRough) {
    cCeilR = document.createElement('canvas');
    cCeilR.width = cCeilR.height = sz;
    ctxCR = cCeilR.getContext('2d');
    imgCR = ctxCR.createImageData(sz, sz);
    dCR = imgCR.data;
  }
  for (let y = 0; y < sz; y++) {
    for (let x = 0; x < sz; x++) {
      const o0 = (pnoise(x / 256, y / 256, 2, 197) - 0.5) * 2.0;
      const o1 = (pnoise(x / 128, y / 128, 4, 311) - 0.5) * 2.0;
      const o2 = (pnoise(x / 64, y / 64, 8, 419) - 0.5) * 2.0;
      const o3 = (pnoise(x / 16, y / 16, 32, 541) - 0.5) * 2.0;
      const o4 = (pnoise(x / 4, y / 4, 128, 677) - 0.5) * 2.0;
      const grain = (hash2(x, y, 811) - 0.5) * 2.0;
      const wc = 0.6 * (pnoise(x / 128, y / 128, 4, 919) - 0.5) * 2.0 + 0.4 * (pnoise(x / 64, y / 64, 8, 1031) - 0.5) * 2.0;
      const cloud = 0.45 * o0 + 0.35 * o1 + 0.20 * o2;
      const fine = 0.60 * o3 + 0.28 * o4 + 0.12 * grain;
      const lumMul = 1.0 + mottle * (1.25 * cloud + 0.32 * fine);
      const warmShift = mottle * 0.30 * wc;
      const o = (y * sz + x) * 4;
      dC[o] = Math.min(255, Math.max(0, Math.round(238 * (lumMul + warmShift))));
      dC[o + 1] = Math.min(255, Math.max(0, Math.round(238 * (lumMul + warmShift * 0.25))));
      dC[o + 2] = Math.min(255, Math.max(0, Math.round(238 * (lumMul - warmShift * 0.90))));
      dC[o + 3] = 255;

      const bh = Math.min(1, Math.max(0, 0.5 + 0.34 * o1 + 0.28 * o2 + 0.24 * o3 + 0.16 * o4 + 0.08 * grain));
      const bByte = Math.round(bh * 255);
      dB[o] = dB[o + 1] = dB[o + 2] = bByte;
      dB[o + 3] = 255;

      const rDelta = 0.045 * cloud - 0.035 * o3 + 0.015 * o4;
      const rVal = Math.min(1.0, Math.max(0.88, baseRough + rDelta));
      const rByte = Math.round(rVal * 255);
      dR[o] = dR[o + 1] = dR[o + 2] = rByte;
      dR[o + 3] = 255;
      if (dCR) {
        const crVal = Math.min(1.0, Math.max(0.88, ceilRough + rDelta));
        const crByte = Math.round(crVal * 255);
        dCR[o] = dCR[o + 1] = dCR[o + 2] = crByte;
        dCR[o + 3] = 255;
      }
    }
  }
  ctxC.putImageData(imgC, 0, 0);
  ctxB.putImageData(imgB, 0, 0);
  ctxR.putImageData(imgR, 0, 0);
  if (ctxCR) ctxCR.putImageData(imgCR, 0, 0);
  const aniso = renderer.capabilities.getMaxAnisotropy();
  const wrapTex = (canvas, cs) => {
    const t = new THREE.CanvasTexture(canvas);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.colorSpace = cs;
    t.anisotropy = aniso;
    t.generateMipmaps = true;
    t.minFilter = THREE.LinearMipmapLinearFilter;
    t.magFilter = THREE.LinearFilter;
    t.needsUpdate = true;
    return t;
  };
  const colorTex = wrapTex(cCol, THREE.SRGBColorSpace);
  const bumpTex = wrapTex(cBmp, THREE.NoColorSpace);
  const roughTex = wrapTex(cRgh, THREE.NoColorSpace);
  const ceilRoughTex = cCeilR ? wrapTex(cCeilR, THREE.NoColorSpace) : roughTex;
  return { colorTex, bumpTex, roughTex, ceilRoughTex };
}
function updateRoomWallAoBoxes() {
  if (!ROOM || !roomWallAoUniforms || !roomBounds) return;
  const b = roomBounds, margin = 0.45;
  const rawBoxes = [];
  for (const holder of placedPieces) {
    const bb = new THREE.Box3().setFromObject(holder);
    if (bb.isEmpty()) continue;
    const bc = bb.getCenter(new THREE.Vector3());
    if (bc.x < b.x0 || bc.x > b.x1 || bc.z < b.z0 || bc.z > b.z1) continue;
    const nearWall =
      bb.min.x <= b.x0 + margin || bb.max.x >= b.x1 - margin ||
      bb.min.z <= b.z0 + margin || bb.max.z >= b.z1 - margin ||
      bb.max.y >= b.h - margin;
    if (nearWall) rawBoxes.push(bb.clone());
  }
  let changed = true;
  while (changed) {
    changed = false;
    for (let i = 0; i < rawBoxes.length && !changed; i++) {
      for (let j = i + 1; j < rawBoxes.length; j++) {
        const a = rawBoxes[i], c = rawBoxes[j];
        const sameY = Math.abs(a.min.y - c.min.y) < 0.15 && Math.abs(a.max.y - c.max.y) < 0.15;
        if (!sameY) continue;
        const sameX = Math.abs(a.min.x - c.min.x) < 0.15 && Math.abs(a.max.x - c.max.x) < 0.15;
        const sameZ = Math.abs(a.min.z - c.min.z) < 0.15 && Math.abs(a.max.z - c.max.z) < 0.15;
        const touchX = a.min.x <= c.max.x + 0.12 && a.max.x >= c.min.x - 0.12;
        const touchZ = a.min.z <= c.max.z + 0.12 && a.max.z >= c.min.z - 0.12;
        if ((sameX && touchZ) || (sameZ && touchX)) {
          a.union(c);
          rawBoxes.splice(j, 1);
          changed = true;
          break;
        }
      }
    }
  }
  const n = Math.min(MAX_WALL_BOXES, rawBoxes.length);
  roomWallAoUniforms.uBoxCount.value = n;
  for (let i = 0; i < n; i++) {
    roomWallAoUniforms.uBoxMin.value[i].copy(rawBoxes[i].min);
    roomWallAoUniforms.uBoxMax.value[i].copy(rawBoxes[i].max);
  }
}
function buildStoneFloorMaps(img, floorRough) {
  const maxDim = 1024;
  const sc = Math.min(1, maxDim / Math.max(1, img.naturalWidth, img.naturalHeight));
  const w = Math.max(16, Math.round(img.naturalWidth * sc));
  const h = Math.max(16, Math.round(img.naturalHeight * sc));
  const cAlb = document.createElement('canvas'), cBmp = document.createElement('canvas'), cRgh = document.createElement('canvas');
  cAlb.width = cBmp.width = cRgh.width = w;
  cAlb.height = cBmp.height = cRgh.height = h;
  const ctxA = cAlb.getContext('2d'), ctxB = cBmp.getContext('2d'), ctxR = cRgh.getContext('2d');
  ctxA.drawImage(img, 0, 0, w, h);
  const imgA = ctxA.getImageData(0, 0, w, h), dA = imgA.data;
  const nPx = w * h;
  const hist = new Uint32Array(256);
  for (let i = 0; i < dA.length; i += 4) {
    const y = Math.min(255, Math.max(0, Math.round(0.2126 * dA[i] + 0.7152 * dA[i + 1] + 0.0722 * dA[i + 2])));
    hist[y]++;
  }
  let p2 = 0, p98 = 255, acc = 0;
  for (let i = 0; i < 256; i++) { acc += hist[i]; if (acc >= nPx * 0.02) { p2 = i; break; } }
  acc = 0;
  for (let i = 0; i < 256; i++) { acc += hist[i]; if (acc >= nPx * 0.98) { p98 = i; break; } }
  if ((p2 < 28 || p98 > 235) && p98 > p2 + 20) {
    const tLo = Math.max(p2, 32), tHi = Math.min(p98, 228);
    const k = (tHi - tLo) / (p98 - p2);
    for (let i = 0; i < dA.length; i += 4) {
      dA[i] = Math.min(255, Math.max(0, Math.round(tLo + (dA[i] - p2) * k)));
      dA[i + 1] = Math.min(255, Math.max(0, Math.round(tLo + (dA[i + 1] - p2) * k)));
      dA[i + 2] = Math.min(255, Math.max(0, Math.round(tLo + (dA[i + 2] - p2) * k)));
    }
    ctxA.putImageData(imgA, 0, 0);
  }
  const lum = new Float32Array(nPx);
  for (let i = 0, p = 0; i < nPx; i++, p += 4) {
    lum[i] = (0.2126 * dA[p] + 0.7152 * dA[p + 1] + 0.0722 * dA[p + 2]) / 255;
  }
  const imgB = ctxB.createImageData(w, h), imgR = ctxR.createImageData(w, h);
  const dB = imgB.data, dR = imgR.data;
  const sstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  for (let y = 0; y < h; y++) {
    const ym = (y - 1 + h) % h, yp = (y + 1) % h;
    const rowM = ym * w, row0 = y * w, rowP = yp * w;
    for (let x = 0; x < w; x++) {
      const xm = (x - 1 + w) % w, xp = (x + 1) % w;
      const l00 = lum[rowM + xm], l10 = lum[rowM + x], l20 = lum[rowM + xp];
      const l01 = lum[row0 + xm], l11 = lum[row0 + x], l21 = lum[row0 + xp];
      const l02 = lum[rowP + xm], l12 = lum[rowP + x], l22 = lum[rowP + xp];
      const gx = -l00 + l20 - 2 * l01 + 2 * l21 - l02 + l22;
      const gy = -l00 - 2 * l10 - l20 + l02 + 2 * l12 + l22;
      const grad = Math.hypot(gx, gy) * 0.25;
      const avg = (l00 + l10 + l20 + l01 + l11 + l21 + l02 + l12 + l22) / 9;
      const grain = l11 - avg;
      const joint = sstep(0.08, 0.28, grad);
      const bVal = Math.min(255, Math.max(0, Math.round((0.62 + grain * 1.4 - joint * 0.55) * 255)));
      let rVal = Math.min(0.90, Math.max(0.25, floorRough + (0.5 - l11) * 0.08 - grain * 0.35));
      rVal = rVal + (0.92 - rVal) * joint;
      const rByte = Math.min(255, Math.max(0, Math.round(rVal * 255)));
      const o = (row0 + x) * 4;
      dB[o] = dB[o + 1] = dB[o + 2] = bVal; dB[o + 3] = 255;
      dR[o] = dR[o + 1] = dR[o + 2] = rByte; dR[o + 3] = 255;
    }
  }
  ctxB.putImageData(imgB, 0, 0);
  ctxR.putImageData(imgR, 0, 0);
  const aniso = renderer.capabilities.getMaxAnisotropy();
  const wrapTex = (canvas, cs) => {
    const t = new THREE.CanvasTexture(canvas);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.colorSpace = cs;
    t.anisotropy = aniso;
    t.generateMipmaps = true;
    t.minFilter = THREE.LinearMipmapLinearFilter;
    t.magFilter = THREE.LinearFilter;
    t.needsUpdate = true;
    return t;
  };
  return {
    map: wrapTex(cAlb, THREE.SRGBColorSpace),
    bumpMap: wrapTex(cBmp, THREE.NoColorSpace),
    roughnessMap: wrapTex(cRgh, THREE.NoColorSpace),
  };
}

const HAS_TERRAIN = !!(T || blTerrain);
const HAS_PATTERN = !!(T && T.pattern && T.pattern.type === 'checker');
const HAS_COVER = !!(T && T.cover && (T.cover.coverage == null || Number(T.cover.coverage) > 0));
const HAS_GROUND_TEX = !!(T && T.texture && D.terrain_tex && !HAS_COVER && !HAS_PATTERN);
let groundTexUniform = null, terrainMatRef = null, terrainMeshRef = null;

function terrainY(x, z) {
  if (blTerrain && blHeights) {
    const tx0 = blTerrain.x[0], tx1 = blTerrain.x[1];
    const ty0 = blTerrain.y[0], ty1 = blTerrain.y[1];
    const nx = blTerrain.nx, ny = blTerrain.ny;
    const fx = Math.min(nx - 1, Math.max(0, ((x - tx0) / (tx1 - tx0)) * (nx - 1)));
    const fy = Math.min(ny - 1, Math.max(0, ((-z - ty0) / (ty1 - ty0)) * (ny - 1)));
    const ix0 = Math.floor(fx), iy0 = Math.floor(fy);
    const ix1 = Math.min(nx - 1, ix0 + 1), iy1 = Math.min(ny - 1, iy0 + 1);
    const sx = fx - ix0, sy = fy - iy0;
    const h00 = blHeights[iy0 * nx + ix0], h10 = blHeights[iy0 * nx + ix1];
    const h01 = blHeights[iy1 * nx + ix0], h11 = blHeights[iy1 * nx + ix1];
    return h00 * (1 - sx) * (1 - sy) + h10 * sx * (1 - sy) + h01 * (1 - sx) * sy + h11 * sx * sy;
  }
  if (!T) return 0;
  const s = T.seed || 1;
  const n = (0.7 * vnoise(x / 90, z / 90, s) + 0.3 * vnoise(x / 30, z / 30, s + 101)) * 2 - 1;
  return (T.y_at_near || 0) + (T.rise_per_m || 0) * (T_ZNEAR - z) + (T.cross_rise_per_m || 0) * x + (T.noise_m || 0) * n;
}
if (blTerrain && blHeights) {
  const xMin = Math.min(blTerrain.x[0], blTerrain.x[1]), xMax = Math.max(blTerrain.x[0], blTerrain.x[1]);
  const zMin = Math.min(-blTerrain.y[0], -blTerrain.y[1]), zMax = Math.max(-blTerrain.y[0], -blTerrain.y[1]);
  const geo = new THREE.PlaneGeometry(xMax - xMin, zMax - zMin, blTerrain.nx - 1, blTerrain.ny - 1);
  geo.rotateX(-Math.PI / 2);
  geo.translate((xMin + xMax) / 2, 0, (zMin + zMax) / 2);
  const pos = geo.attributes.position, cols = new Float32Array(pos.count * 3);
  const base = new THREE.Color(BL.ground_color || '#27352a');
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), z = pos.getZ(i), y = terrainY(x, z);
    pos.setY(i, y);
    const v = 0.85 + 0.20 * vnoise(x / 65, z / 65, 19) + 0.10 * vnoise(x / 18, z / 18, 37);
    cols[i * 3] = base.r * v; cols[i * 3 + 1] = base.g * v; cols[i * 3 + 2] = base.b * v;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(cols, 3));
  geo.computeVertexNormals();
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95, metalness: 0 }));
  mesh.receiveShadow = true;
  scene.add(mesh);
  sceneBox.expandByObject(mesh);
  terrainBox.expandByObject(mesh);
} else if (T) {
  let x0 = Math.min(T.x[0], T.x[1]), x1 = Math.max(T.x[0], T.x[1]);
  let z0 = Math.min(T.z[0], T.z[1]), z1 = Math.max(T.z[0], T.z[1]);
  if (HAS_COVER) {
    const fDens = scene.fog ? scene.fog.density : 0.00045;
    const ext = Math.min(5000, Math.max(2500, 3.0 / Math.max(1e-4, fDens)));
    const cx = L.camera.pos[0], cz = L.camera.pos[2];
    x0 = Math.min(x0, cx - ext); x1 = Math.max(x1, cx + ext);
    z0 = Math.min(z0, cz - ext); z1 = Math.max(z1, cz + ext);
  }
  const maxSeg = HAS_GROUND_TEX ? 384 : 256;
  const nx = Math.min(maxSeg, Math.max(2, Math.round((x1 - x0) / 3)));
  const nz = Math.min(maxSeg, Math.max(2, Math.round((z1 - z0) / 3)));
  const geo = new THREE.PlaneGeometry(x1 - x0, z1 - z0, nx, nz);
  geo.rotateX(-Math.PI / 2);
  geo.translate((x0 + x1) / 2, 0, (z0 + z1) / 2);
  const pos = geo.attributes.position;
  let terrainMat;
  if (HAS_PATTERN) {
    for (let i = 0; i < pos.count; i++) pos.setY(i, terrainY(pos.getX(i), pos.getZ(i)));
    applyPatternUVs(geo, T.pattern);
    geo.computeVertexNormals();
    const patTex = buildCheckerPatternTex(T.pattern);
    const patRough = T.pattern.roughness != null ? Math.min(1, Math.max(0, Number(T.pattern.roughness))) : 0.5;
    terrainMat = new THREE.MeshStandardMaterial({
      map: patTex,
      color: '#ffffff',
      roughness: patRough,
      metalness: 0,
    });
  } else if (HAS_COVER) {
    for (let i = 0; i < pos.count; i++) pos.setY(i, terrainY(pos.getX(i), pos.getZ(i)));
    geo.computeVertexNormals();
    const cfg = T.cover, S = Math.max(0.2, Number(cfg.size) || 2);
    const pal = (Array.isArray(cfg.colors) && cfg.colors.length)
      ? cfg.colors.map((c) => new THREE.Color(c))
      : [new THREE.Color('#2f3d24'), new THREE.Color('#4f6236')];
    const cTex = buildCoverCanvasTex(pal);
    const tileM = S * 7;
    cTex.repeat.set((x1 - x0) / tileM, (z1 - z0) / tileM);
    terrainMat = new THREE.MeshStandardMaterial({ map: cTex, roughness: 0.95, metalness: 0 });
    if (HAS_SEA) {
      terrainMat.customProgramCacheKey = () => 'cover-shore-v1';
      terrainMat.onBeforeCompile = (sh) => {
        sh.uniforms.uSeaY = { value: SEA_Y };
        sh.vertexShader = sh.vertexShader
          .replace('#include <common>', '#include <common>\nvarying float vLandY;')
          .replace('#include <project_vertex>', '#include <project_vertex>\nvLandY = (modelMatrix * vec4(transformed, 1.0)).y;');
        sh.fragmentShader = sh.fragmentShader
          .replace('#include <common>', '#include <common>\nuniform float uSeaY;\nvarying float vLandY;')
          .replace('#include <map_fragment>', `#include <map_fragment>\nfloat shMix = smoothstep(uSeaY - 0.4, uSeaY + 1.8, vLandY);\ndiffuseColor.rgb = mix(vec3(0.38, 0.33, 0.25), diffuseColor.rgb, shMix);`);
      };
    }
  } else if (HAS_GROUND_TEX) {
    for (let i = 0; i < pos.count; i++) pos.setY(i, terrainY(pos.getX(i), pos.getZ(i)));
    geo.computeVertexNormals();
    const meanArr = D.terrain_tex_mean || [0.25, 0.25, 0.25];
    const tileM = Math.max(0.1, Number(T.tile_m ?? 14) || 14);
    const bumpStr = Math.min(1, Math.max(0, Number(T.bump ?? 0.7)));
    const dummyTex = new THREE.DataTexture(new Uint8Array([128, 128, 128, 255]), 1, 1, THREE.RGBAFormat);
    dummyTex.needsUpdate = true;
    groundTexUniform = { value: dummyTex };
    terrainMat = new THREE.MeshStandardMaterial({
      color: T.tint_texture ? (T.color || '#ffffff') : '#ffffff',
      roughness: 0.95, metalness: 0,
    });
    terrainMat.customProgramCacheKey = () => 'ground-tex-v1';
    terrainMat.onBeforeCompile = (sh) => {
      sh.uniforms.uGroundTex = groundTexUniform;
      sh.uniforms.uTileM = { value: tileM };
      sh.uniforms.uBump = { value: bumpStr };
      sh.uniforms.uMeanCol = { value: new THREE.Vector3(meanArr[0], meanArr[1], meanArr[2]) };
      sh.vertexShader = sh.vertexShader
        .replace('#include <common>', '#include <common>\nvarying vec3 vGroundWorldPos;')
        .replace('#include <project_vertex>', '#include <project_vertex>\nvGroundWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;');
      sh.fragmentShader = sh.fragmentShader
        .replace('#include <common>', `#include <common>
          uniform sampler2D uGroundTex; uniform float uTileM; uniform float uBump; uniform vec3 uMeanCol; varying vec3 vGroundWorldPos;
          float gHash(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
          float gNoise(vec2 p){ vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
            return mix(mix(gHash(i), gHash(i + vec2(1.0, 0.0)), u.x), mix(gHash(i + vec2(0.0, 1.0)), gHash(i + vec2(1.0, 1.0)), u.x), u.y); }`)
        .replace('#include <color_fragment>', `#include <color_fragment>
          vec2 gUv1 = vGroundWorldPos.xz / uTileM;
          vec2 gUv2 = (mat2(0.7986355, -0.6018150, 0.6018150, 0.7986355) * vGroundWorldPos.xz) / (uTileM * 3.7);
          vec3 gTex = mix(texture2D(uGroundTex, gUv1).rgb, texture2D(uGroundTex, gUv2).rgb, 0.45);
          float gDist = length(vGroundWorldPos - cameraPosition);
          float gFade = smoothstep(280.0, 420.0, gDist);
          float gBright = 0.8 + 0.35 * gNoise(vGroundWorldPos.xz / 60.0);
          diffuseColor.rgb *= mix(gTex, uMeanCol, gFade) * gBright;`)
        .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
          if (uBump > 0.001 && gFade < 0.999) {
            float gLum = dot(gTex, vec3(0.2126, 0.7152, 0.0722));
            vec3 gSurfPos = -vViewPosition, gDPosX = dFdx(gSurfPos), gDPosY = dFdy(gSurfPos);
            vec3 gR1 = cross(gDPosY, normal), gR2 = cross(normal, gDPosX);
            float gDet = dot(gDPosX, gR1);
            if (abs(gDet) > 1e-8) {
              vec3 gGrad = sign(gDet) * (dFdx(gLum) * gR1 + dFdy(gLum) * gR2);
              normal = normalize(abs(gDet) * normal - uBump * (1.0 - gFade) * 1.5 * gGrad);
            }
          }`);
    };
  } else {
    const cols = new Float32Array(pos.count * 3);
    const base = new THREE.Color(T.color || '#27352a'), seed = (T.seed || 1) + 37;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i), z = pos.getZ(i), y = terrainY(x, z);
      pos.setY(i, y);
      const v = 0.85 + 0.30 * vnoise(x / 18, z / 18, seed);
      cols[i * 3] = base.r * v; cols[i * 3 + 1] = base.g * v; cols[i * 3 + 2] = base.b * v;
    }
    geo.setAttribute('color', new THREE.BufferAttribute(cols, 3));
    geo.computeVertexNormals();
    terrainMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95, metalness: 0 });
  }
  terrainMatRef = terrainMat;
  const mesh = new THREE.Mesh(geo, terrainMat);
  mesh.receiveShadow = true;
  terrainMeshRef = mesh;
  scene.add(mesh);
  sceneBox.expandByObject(mesh);
  terrainBox.expandByObject(mesh);
}

// ---------- far land horizon ring ----------
if (!ROOM && (HAS_SEA || HAS_COVER)) {
  const segs = 128;
  const fPos = [], fIdx = [];
  const h1 = (a) => 0.5 + 0.5 * Math.sin(a * 3 + 0.7) * 0.45 + 0.35 * Math.sin(a * 7 + 2.1) + 0.20 * Math.sin(a * 15 + 4.3);
  for (let i = 0; i <= segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    const ca = Math.cos(a), sa = Math.sin(a);
    const topY = 0.01 + 0.03 * Math.min(1, Math.max(0, h1(a)));
    fPos.push(ca, -0.02, sa, ca, topY, sa);
    if (i < segs) {
      const b = i * 2;
      fIdx.push(b, b + 1, b + 2, b + 1, b + 3, b + 2);
    }
  }
  const fGeo = new THREE.BufferGeometry();
  fGeo.setAttribute('position', new THREE.Float32BufferAttribute(fPos, 3));
  fGeo.setIndex(fIdx);
  let coverCol = new THREE.Color('#3b4a3a');
  if (HAS_COVER && Array.isArray(T.cover.colors) && T.cover.colors.length) {
    coverCol = new THREE.Color(T.cover.colors[Math.floor(T.cover.colors.length / 2)]);
  } else if (T && T.color) {
    coverCol = new THREE.Color(T.color);
  }
  const farCol = coverCol.clone().lerp(horizonColor, 0.7);
  farLandMesh = new THREE.Mesh(fGeo, new THREE.MeshBasicMaterial({ color: farCol, side: THREE.DoubleSide, fog: false }));
  farLandMesh.frustumCulled = false;
  farLandMesh.scale.setScalar(16000);
  scene.add(farLandMesh);
}

// ---------- drifting mist patches ----------
if (!ROOM && SKY.patches && Number(SKY.patches) > 0) {
  const nPatches = Math.floor(Number(SKY.patches));
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0, 'rgba(255,255,255,0.55)');
  g.addColorStop(0.45, 'rgba(255,255,255,0.30)');
  g.addColorStop(1, 'rgba(255,255,255,0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const patchTex = new THREE.CanvasTexture(c);
  const patchMat = new THREE.SpriteMaterial({
    map: patchTex, color: fogColor, transparent: true, depthTest: true, depthWrite: false, fog: false, toneMapped: false,
  });
  const rng = makeRng(42);
  const P = L.camera.pos || [0, 0, 0];
  const pitch = rad(L.camera.pitch_up_deg || 0);
  const vfov = rad(L.camera.vfov_deg || 40);
  const tanHalfV = Math.tan(vfov * 0.5);
  const frustumCount = Math.min(nPatches, Math.max(12, Math.round(nPatches * 0.45)));
  const remCount = nPatches - frustumCount;
  const anyCount = Math.round(remCount / 3);
  const wedgeCount = remCount - anyCount;
  for (let i = 0; i < nPatches; i++) {
    let px, pz, py, hOff;
    if (i < frustumCount) {
      const dist = 80 + rng() * 220, hh = dist * tanHalfV;
      px = P[0] + (rng() - 0.5) * 1.4 * hh;
      pz = P[2] - dist * Math.cos(pitch);
      const gy = HAS_TERRAIN ? terrainY(px, pz) : 0;
      py = Math.max(gy + 12, P[1] + dist * Math.sin(pitch) + (rng() - 0.5) * 0.7 * hh);
      hOff = py - gy;
    } else if (i < frustumCount + wedgeCount) {
      const dist = 90 + rng() * 290, ang = (rng() - 0.5) * rad(100);
      px = P[0] + Math.sin(ang) * dist; pz = P[2] - Math.cos(ang) * dist;
      hOff = 15 + rng() * 30; py = (HAS_TERRAIN ? terrainY(px, pz) : 0) + hOff;
    } else {
      const dist = 40 + Math.sqrt(rng()) * 360, ang = rng() * Math.PI * 2;
      px = P[0] + Math.sin(ang) * dist; pz = P[2] + Math.cos(ang) * dist;
      hOff = 15 + rng() * 30; py = (HAS_TERRAIN ? terrainY(px, pz) : 0) + hOff;
    }
    const sz = 70 + rng() * 110;
    const sp = new THREE.Sprite(patchMat);
    sp.position.set(px, py, pz); sp.scale.set(sz, sz, 1); sp.renderOrder = 10;
    scene.add(sp);
    fogPatches.push({ sprite: sp, baseX: px, z: pz, hOff });
  }
}

// ---------- models ----------
const loader = new GLTFLoader(), glbCache = new Map(), cardCache = new Map(), triCache = new Map(), taperGeoCache = new Map(), treeMetricsCache = new Map();
function isTopSlabNode(o, root) {
  if (o.name && o.name.toLowerCase().includes('top')) return true;
  if (o.parent && o.parent !== root && o.parent.name && o.parent.name.toLowerCase().includes('top')) return true;
  return false;
}
function getTreeMetrics(glbFile, prims, mCenter) {
  if (treeMetricsCache.has(glbFile)) return treeMetricsCache.get(glbFile);
  const v = new THREE.Vector3();
  let yMin = Infinity, yMax = -Infinity, xMin = Infinity, xMax = -Infinity, zMin = Infinity, zMax = -Infinity;
  const mPrims = prims.map((prim) => mCenter.clone().multiply(prim.matrixWorld));
  for (let pi = 0; pi < prims.length; pi++) {
    const pos = prims[pi].geometry.attributes.position;
    if (!pos) continue;
    const mPrim = mPrims[pi];
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i).applyMatrix4(mPrim);
      if (v.y < yMin) yMin = v.y; if (v.y > yMax) yMax = v.y;
      if (v.x < xMin) xMin = v.x; if (v.x > xMax) xMax = v.x;
      if (v.z < zMin) zMin = v.z; if (v.z > zMax) zMax = v.z;
    }
  }
  const y0 = Number.isFinite(yMin) ? yMin : 0, H = Number.isFinite(yMax) ? Math.max(1e-6, yMax - y0) : 1;
  const yCut = y0 + 0.06 * H;
  let bxMin = Infinity, bxMax = -Infinity, bzMin = Infinity, bzMax = -Infinity, baseCount = 0;
  for (let pi = 0; pi < prims.length; pi++) {
    const pos = prims[pi].geometry.attributes.position;
    if (!pos) continue;
    const mPrim = mPrims[pi];
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i).applyMatrix4(mPrim);
      if (v.y < yCut) {
        if (v.x < bxMin) bxMin = v.x; if (v.x > bxMax) bxMax = v.x;
        if (v.z < bzMin) bzMin = v.z; if (v.z > bzMax) bzMax = v.z;
        baseCount++;
      }
    }
  }
  const cx = baseCount >= 3 ? 0.5 * (bxMin + bxMax) : (Number.isFinite(xMin) ? 0.5 * (xMin + xMax) : 0);
  const cz = baseCount >= 3 ? 0.5 * (bzMin + bzMax) : (Number.isFinite(zMin) ? 0.5 * (zMin + zMax) : 0);
  const metrics = { y0, H, cx, cz };
  treeMetricsCache.set(glbFile, metrics);
  return metrics;
}
function getTaperedGeometry(glbFile, primIdx, srcGeo, mPrim, metrics, taper, widthScale) {
  if (taper === 0 && widthScale === 1) return srcGeo;
  const key = `${glbFile}|${primIdx}|${taper}|${widthScale}`;
  if (taperGeoCache.has(key)) return taperGeoCache.get(key);
  const geo = srcGeo.clone(), pos = geo.attributes.position, mPrimInv = mPrim.clone().invert(), v = new THREE.Vector3();
  const { y0, H, cx, cz } = metrics, yStart = y0 + 0.12 * H, ySpan = Math.max(1e-6, 0.88 * H);
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i).applyMatrix4(mPrim);
    const t = Math.min(1, Math.max(0, (v.y - yStart) / ySpan)), f = widthScale * (1 - taper * t);
    v.x = cx + (v.x - cx) * f; v.z = cz + (v.z - cz) * f;
    v.applyMatrix4(mPrimInv); pos.setXYZ(i, v.x, v.y, v.z);
  }
  pos.needsUpdate = true; geo.computeBoundingBox(); geo.computeBoundingSphere();
  taperGeoCache.set(key, geo);
  return geo;
}
function loadGLB(file) {
  if (!glbCache.has(file)) {
    glbCache.set(file, (async () => {
      if (!D.glbs[file]) throw new Error('missing embedded GLB: ' + file);
      const buf = await (await fetch('data:application/octet-stream;base64,' + D.glbs[file])).arrayBuffer();
      const s = (await loader.parseAsync(buf, '')).scene;
      s.updateMatrixWorld(true);
      return s;
    })());
  }
  return glbCache.get(file);
}
async function getTriCount(file) {
  if (!triCache.has(file)) {
    const s = await loadGLB(file);
    let tris = 0;
    s.traverse((o) => {
      if (!o.isMesh || !o.geometry) return;
      const g = o.geometry;
      tris += g.index ? g.index.count / 3 : (g.attributes.position ? g.attributes.position.count / 3 : 0);
    });
    triCache.set(file, Math.round(tris));
  }
  return triCache.get(file);
}
function loadCard(file) {
  if (!cardCache.has(file)) {
    cardCache.set(file, new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const tex = new THREE.Texture(img);
        tex.colorSpace = THREE.SRGBColorSpace; tex.generateMipmaps = true;
        tex.minFilter = THREE.LinearMipmapLinearFilter; tex.magFilter = THREE.LinearFilter;
        tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy()); tex.needsUpdate = true;
        resolve({ tex, aspect: img.naturalWidth / Math.max(1, img.naturalHeight) });
      };
      img.onerror = () => reject(new Error('card load failed: ' + file));
      img.src = 'data:image/png;base64,' + D.cards[file];
    }));
  }
  return cardCache.get(file);
}
function buildCardGeometry(aspect) {
  const hw = aspect * 0.5, pos = [], nor = [], uv = [], idx = [];
  for (let k = 0; k < 3; k++) {
    const a = rad(k * 60), ca = Math.cos(a), sa = Math.sin(a);
    let nx = -sa * 0.35, ny = 1.0, nz = ca * 0.35, nl = Math.hypot(nx, ny, nz);
    nx /= nl; ny /= nl; nz /= nl;
    const b = k * 4;
    pos.push(-hw * ca, 0, -hw * sa, hw * ca, 0, hw * sa, hw * ca, 1, hw * sa, -hw * ca, 1, -hw * sa);
    for (let i = 0; i < 4; i++) nor.push(nx, ny, nz);
    uv.push(0, 0, 1, 0, 1, 1, 0, 1);
    idx.push(b, b + 1, b + 2, b, b + 2, b + 3);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geo.setIndex(idx);
  return geo;
}
function cloneGLB(src, privateGeometry = false) {
  const c = src.clone(true);
  if (privateGeometry) c.traverse((o) => { if (o.isMesh) o.geometry = o.geometry.clone(); });
  return c;
}
function isAlphaMasked(mat) { return !!(mat && (mat.alphaTest > 0 || mat.transparent)); }
function applyFoliageColorMultiplier(mat, file, foliageRgb) {
  const mean = D.foliage_mean && D.foliage_mean[file];
  if (!foliageRgb || !mean) return false;
  const target = new THREE.Color(foliageRgb), clamp = (v) => Math.min(6, Math.max(0.2, v));
  mat.color.setRGB(
    mat.color.r * clamp(target.r / Math.max(1e-4, mean[0])),
    mat.color.g * clamp(target.g / Math.max(1e-4, mean[1])),
    mat.color.b * clamp(target.b / Math.max(1e-4, mean[2]))
  );
  return true;
}
function styleSlabFoliageMaterial(mat) {
  mat.alphaTest = 0.4; mat.transparent = false; mat.side = THREE.DoubleSide; mat.metalness = 0; mat.roughness = 0.9;
  const fill = (0.35 * Math.max(0.25, Math.min(1.0, hemiIntensity))).toFixed(4);
  mat.customProgramCacheKey = () => 'slab-foliage-v1';
  mat.onBeforeCompile = (sh) => {
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <normal_fragment_begin>', '#include <normal_fragment_begin>\nnormal = normalize( vNormal );\nnonPerturbedNormal = normal;')
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>\ntotalEmissiveRadiance += diffuseColor.rgb * ${fill};`);
  };
  mat.needsUpdate = true;
  return mat;
}
function makeAlphaDepthMaterial(mat) {
  return new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, map: mat.map || null, alphaMap: mat.alphaMap || null, alphaTest: 0.4 });
}
function styleRock(mat) {
  mat.metalness = 0; mat.envMapIntensity = 0.5;
  if (L.rock_tint) mat.color.set(L.rock_tint);
  if (!HAS_SEA) { mat.roughness = Math.max(mat.roughness, 0.8);
    // grass_tint: {color, strength, rock}: the green parts of a rock piece's own texture take this tint (lush lit grass); `rock` tints the rest
    if (L.grass_tint) { mat.roughness = 1; mat.envMapIntensity = Number(L.grass_tint.env ?? 0.2); const gt = L.grass_tint, gc = new THREE.Color(gt.color || '#9fd23c'), rc = new THREE.Color(gt.rock || '#ffffff'), gs = Number(gt.strength ?? 1).toFixed(3);
      mat.customProgramCacheKey = () => 'grass-tint-v3';
      const RU = styleRock.RU || (styleRock.RU = (() => { const px = (r, g, b) => { const t = new THREE.DataTexture(new Uint8Array([r, g, b, 255]), 1, 1); t.needsUpdate = true; return t; };
        const u = { uGrassMap: { value: px(255, 255, 255) }, uGrassNrm: { value: px(128, 128, 255) }, uGrassMean: { value: new THREE.Vector3(1, 1, 1) }, uRockMap: { value: px(255, 255, 255) }, uRockNrm: { value: px(128, 128, 255) }, uRockMean: { value: new THREE.Vector3(1, 1, 1) }, uPbrOn: { value: new THREE.Vector2(0, 0) } };
        const mean = (m) => { const c = new THREE.Color(); if (m.meanLin) c.setRGB(m.meanLin[0], m.meanLin[1], m.meanLin[2]); else c.setRGB(0.2, 0.2, 0.2); return new THREE.Vector3(Math.max(c.r, 0.02), Math.max(c.g, 0.02), Math.max(c.b, 0.02)); };
        if (gt.material && gt.material.texture) loadSurfacePbrMaps(gt.material).then((m) => { if (!m || !m.map) return; u.uGrassMap.value = m.map; if (m.normalMap) u.uGrassNrm.value = m.normalMap; u.uGrassMean.value = mean(m); u.uPbrOn.value.x = 1; });
        if (gt.rock_material && gt.rock_material.texture) loadSurfacePbrMaps(gt.rock_material).then((m) => { if (!m || !m.map) return; u.uRockMap.value = m.map; if (m.normalMap) u.uRockNrm.value = m.normalMap; u.uRockMean.value = mean(m); u.uPbrOn.value.y = 1; });
        return u; })());
      const gTile = Number(gt.material?.tile_m ?? 2.4).toFixed(3), gMix = Number(gt.material?.mix ?? 0.85).toFixed(3), gNs = Number(gt.material?.normal_scale ?? 1.0).toFixed(3), rTile = Number(gt.rock_material?.tile_m ?? 5).toFixed(3), rMix = Number(gt.rock_material?.mix ?? 0.6).toFixed(3), rNs = Number(gt.rock_material?.normal_scale ?? 1.0).toFixed(3);
      const pbrDecl = '\nuniform sampler2D uGrassMap, uGrassNrm, uRockMap, uRockNrm; uniform vec3 uGrassMean, uRockMean; uniform vec2 uPbrOn; float gGM = 0.0; vec3 gWN = vec3(0.0, 1.0, 0.0);';
      if (mat.normalScale) mat.normalScale.multiplyScalar(Number(gt.bump ?? 1));
      mat.onBeforeCompile = (sh) => { Object.assign(sh.uniforms, RU); sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vGW;').replace('#include <project_vertex>', '#include <project_vertex>\nvGW = (modelMatrix * vec4(transformed, 1.0)).xyz;');
        sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vGW;\nfloat gH(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }\nfloat gN(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(gH(i), gH(i + vec2(1, 0)), f.x), mix(gH(i + vec2(0, 1)), gH(i + vec2(1, 1)), f.x), f.y); }\nfloat gFl(vec2 p){ float a = gN(p * 2.3), b = gN(p * 7.1 + 3.7), c = gN(p * 19.0 + 9.1); return 0.5 * a * a * 2.0 + 0.32 * b + 0.18 * c; }' + pbrDecl).replace('#include <map_fragment>', `#include <map_fragment>
        #ifdef USE_MAP
        { vec3 tx = sampledDiffuseColor.rgb; float gm = smoothstep(0.0, 0.035, tx.g - max(tx.r * 0.9, tx.b * 1.15));
          float upK = dot(normalize(vNormal), normalize((viewMatrix * vec4(0.0, 1.0, 0.0, 0.0)).xyz));
          gm = max(gm, smoothstep(0.45, 0.8, upK) * smoothstep(-0.10, -0.03, tx.g - tx.r));
          gm = max(gm, uPbrOn.x * smoothstep(${Number(gt.cover_from ?? 0.62).toFixed(3)}, ${Number(gt.cover_to ?? 0.86).toFixed(3)}, upK));
          gWN = normalize((vec4(normalize(vNormal), 0.0) * viewMatrix).xyz); gGM = gm;
          float lum = dot(tx, vec3(0.3, 0.6, 0.1));
          float blades = 0.5 * gN(vGW.xz * vec2(2.6, 7.0)) + 0.35 * gN(vGW.xz * 1.1) + 0.35 * gN(vGW.zx * vec2(9.0, 4.0));
          vec3 grass = vec3(${gc.r.toFixed(4)}, ${gc.g.toFixed(4)}, ${gc.b.toFixed(4)}) * mix(0.3 + 1.7 * lum, 0.75, ${Number(gt.flatten ?? 0).toFixed(3)}) * (0.62 + 0.62 * blades) * ${gs};
          vec3 rk = diffuseColor.rgb * vec3(${rc.r.toFixed(4)}, ${rc.g.toFixed(4)}, ${rc.b.toFixed(4)}); rk = mix(rk, vec3(dot(rk, vec3(0.3, 0.6, 0.1))) * vec3(1.12, 1.0, 0.84), ${Number(gt.rock_desaturate ?? 0).toFixed(3)}) * ${Number(gt.rock_gain ?? 1).toFixed(3)};
          if (uPbrOn.x > 0.5) { vec2 guv = vGW.xz / ${gTile}; vec3 g1 = texture2D(uGrassMap, guv).rgb / uGrassMean, g2 = texture2D(uGrassMap, guv * 0.23 + 0.37).rgb / uGrassMean;
            grass = vec3(${gc.r.toFixed(4)}, ${gc.g.toFixed(4)}, ${gc.b.toFixed(4)}) * mix(0.3 + 1.7 * lum, 0.75, ${Number(gt.flatten ?? 0).toFixed(3)}) * ${gs} * mix(vec3(1.0), g1 * mix(vec3(1.0), g2, 0.5), ${gMix}) * (0.86 + 0.28 * gN(vGW.xz * 0.35)); }
          grass *= mix(1.0, 0.5 + 1.0 * gFl(vGW.xz), ${Number(gt.fluff ?? 0).toFixed(3)});
          if (uPbrOn.y > 0.5) { vec3 bw = pow(abs(gWN), vec3(4.0)); bw /= (bw.x + bw.y + bw.z); vec3 q = vGW / ${rTile};
            vec3 rt = (texture2D(uRockMap, q.zy).rgb * bw.x + texture2D(uRockMap, q.xz).rgb * bw.y + texture2D(uRockMap, q.xy).rgb * bw.z) / uRockMean;
            vec3 rt2 = (texture2D(uRockMap, q.zy * 0.21).rgb * bw.x + texture2D(uRockMap, q.xz * 0.21).rgb * bw.y + texture2D(uRockMap, q.xy * 0.21).rgb * bw.z) / uRockMean;
            rk *= mix(vec3(1.0), rt * mix(vec3(1.0), rt2, 0.5), ${rMix}); }
          diffuseColor.rgb = mix(rk, grass, gm); }
        #endif`).replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        { vec3 dn = vec3(0.0);
          if (uPbrOn.x > 0.5) { vec3 t = texture2D(uGrassNrm, vGW.xz / ${gTile}).xyz * 2.0 - 1.0; dn += gGM * ${gNs} * vec3(t.x, 0.0, t.y); }
          { float fe = 0.05, f0 = gFl(vGW.xz); dn += gGM * ${Number(gt.fluff_bump ?? 0).toFixed(3)} * vec3(f0 - gFl(vGW.xz + vec2(fe, 0.0)), 0.0, f0 - gFl(vGW.xz + vec2(0.0, fe))) / fe * 0.12; }
          if (uPbrOn.y > 0.5) { vec3 bw = pow(abs(gWN), vec3(4.0)); bw /= (bw.x + bw.y + bw.z); vec3 q = vGW / ${rTile};
            vec3 tX = texture2D(uRockNrm, q.zy).xyz * 2.0 - 1.0, tY = texture2D(uRockNrm, q.xz).xyz * 2.0 - 1.0, tZ = texture2D(uRockNrm, q.xy).xyz * 2.0 - 1.0;
            dn += (1.0 - gGM) * ${rNs} * (vec3(0.0, tX.y, tX.x) * bw.x + vec3(tY.x, 0.0, tY.y) * bw.y + vec3(tZ.x, tZ.y, 0.0) * bw.z); }
          if (dot(dn, dn) > 0.0) { vec3 wn2 = normalize((vec4(normal, 0.0) * viewMatrix).xyz + dn); normal = normalize((viewMatrix * vec4(wn2, 0.0)).xyz); } }`); }; }
    mat.needsUpdate = true; return; }
  const wetLo = (SEA_Y + 0.15).toFixed(3), wetHi = (SEA_Y + 0.9).toFixed(3);
  mat.onBeforeCompile = (sh) => {
    sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying float vWetY;')
      .replace('#include <project_vertex>', '#include <project_vertex>\nvWetY = (modelMatrix * vec4(transformed, 1.0)).y;');
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vWetY;')
      .replace('#include <color_fragment>', `#include <color_fragment>\nfloat wetK = 1.0 - smoothstep(${wetLo}, ${wetHi}, vWetY);\ndiffuseColor.rgb *= mix(1.0, 0.6, wetK);`)
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = mix(max(roughnessFactor, 0.8), 0.4, wetK);');
  };
  mat.needsUpdate = true;
}
function styleMaterialForKind(mat, kind) {
  if (mat.userData._styledKind === kind) return mat;
  if (mat.userData._styledKind && mat.userData._styledKind !== kind) mat = mat.clone();
  if (kind === 'rock') styleRock(mat);
  else if (kind === 'building') { mat.metalness = 0; mat.roughness = Math.max(mat.roughness ?? 0.6, 0.6); mat.needsUpdate = true; }
  mat.userData._styledKind = kind;
  return mat;
}

const surfacePbrCache = new Map();
function surfacePbrKey(cfg) {
  if (!cfg || typeof cfg !== 'object' || !cfg.texture) return null;
  const desat = Math.min(1, Math.max(0, Number(cfg.desaturate ?? 0) || 0));
  return `${cfg.texture}|${desat.toFixed(3)}`;
}
function loadSurfacePbrMaps(cfg) {
  const key = surfacePbrKey(cfg);
  if (!key || !D.surface_pbr || !D.surface_pbr[key]) return Promise.resolve(null);
  if (!surfacePbrCache.has(key)) {
    surfacePbrCache.set(key, (async () => {
      const pbr = D.surface_pbr[key];
      const maxAniso = renderer.capabilities.getMaxAnisotropy();
      const loadMap = (src, srgb) => new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => {
          const t = new THREE.Texture(img);
          t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
          t.wrapS = t.wrapT = THREE.RepeatWrapping;
          t.generateMipmaps = true;
          t.minFilter = THREE.LinearMipmapLinearFilter;
          t.magFilter = THREE.LinearFilter;
          t.anisotropy = maxAniso;
          t.needsUpdate = true;
          resolve(t);
        };
        img.onerror = () => reject(new Error('surface PBR texture load failed: ' + key));
        img.src = src;
      });
      const [map, normalMap, roughnessMap] = await Promise.all([
        pbr.color ? loadMap(pbr.color, true) : Promise.resolve(null),
        pbr.normal ? loadMap(pbr.normal, false) : Promise.resolve(null),
        pbr.roughness ? loadMap(pbr.roughness, false) : Promise.resolve(null),
      ]);
      return { map, normalMap, roughnessMap, meanLin: pbr.mean_lin || null };
    })());
  }
  return surfacePbrCache.get(key);
}

const piecePbrCache = new Map();
let _pzFallbacks = null;
function getPiecePbrFallbacks() {
  if (!_pzFallbacks) {
    const mk = (r, g, b) => {
      const t = new THREE.DataTexture(new Uint8Array([r, g, b, 255]), 1, 1, THREE.RGBAFormat);
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.colorSpace = THREE.NoColorSpace;
      t.needsUpdate = true;
      return t;
    };
    _pzFallbacks = { color: mk(255, 255, 255), normal: mk(128, 128, 255), roughness: mk(128, 128, 128) };
  }
  return _pzFallbacks;
}
function loadPiecePbrSet(setName) {
  if (!setName || !D.piece_pbr || !D.piece_pbr[setName]) return Promise.resolve(null);
  if (!piecePbrCache.has(setName)) {
    piecePbrCache.set(setName, (async () => {
      const pbr = D.piece_pbr[setName];
      const loadMap = (src) => new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => {
          const t = new THREE.Texture(img);
          t.colorSpace = THREE.NoColorSpace;
          t.wrapS = t.wrapT = THREE.RepeatWrapping;
          t.generateMipmaps = true;
          t.minFilter = THREE.LinearMipmapLinearFilter;
          t.magFilter = THREE.LinearFilter;
          t.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
          t.needsUpdate = true;
          resolve(t);
        };
        img.onerror = () => reject(new Error('piece PBR texture load failed: ' + setName));
        img.src = src;
      });
      const [color, normal, roughness] = await Promise.all([
        pbr.color ? loadMap(pbr.color) : Promise.resolve(null),
        pbr.normal ? loadMap(pbr.normal) : Promise.resolve(null),
        pbr.roughness ? loadMap(pbr.roughness) : Promise.resolve(null),
      ]);
      return { color, normal, roughness, meanLin: pbr.mean_lin || null };
    })());
  }
  return piecePbrCache.get(setName);
}
async function applyPiecePbrZones(matOrArr, pzCfg, mPrim, rawH, scaleM, cacheTag) {
  if (!matOrArr || !pzCfg || typeof pzCfg !== 'object') return matOrArr;
  const wCfg = (pzCfg.wood && typeof pzCfg.wood === 'object') ? pzCfg.wood : {};
  const fCfg = (pzCfg.fabric && typeof pzCfg.fabric === 'object') ? pzCfg.fabric : {};
  const mCfg = (pzCfg.metal && typeof pzCfg.metal === 'object') ? pzCfg.metal : {};

  const [woodSet, fabSet] = await Promise.all([
    loadPiecePbrSet(wCfg.texture || 'wood_caramel'),
    loadPiecePbrSet(fCfg.texture || 'fabric_weave_grey'),
  ]);
  const fb = getPiecePbrFallbacks();
  const mFromLocal = Math.abs(mPrim.determinant()) > 1e-12 ? mPrim.clone().invert() : new THREE.Matrix4();

  const wTarget = new THREE.Color(wCfg.color || wCfg.tint || '#c6864c');
  const woodTint = new THREE.Vector3(wTarget.r, wTarget.g, wTarget.b);
  if (woodSet && woodSet.meanLin && (wCfg.color || wCfg.tint || '#c6864c').toLowerCase() !== '#ffffff') {
    const clampM = (v) => Math.min(4.0, Math.max(0.25, v));
    woodTint.set(
      clampM(wTarget.r / Math.max(1e-4, woodSet.meanLin[0])),
      clampM(wTarget.g / Math.max(1e-4, woodSet.meanLin[1])),
      clampM(wTarget.b / Math.max(1e-4, woodSet.meanLin[2]))
    );
  }
  const fTarget = new THREE.Color(fCfg.color || fCfg.tint || '#1e4294');
  const mTarget = new THREE.Color(mCfg.color || '#383b42');
  const wRRange = Array.isArray(wCfg.roughness_range) && wCfg.roughness_range.length >= 2
    ? [Number(wCfg.roughness_range[0]), Number(wCfg.roughness_range[1])]
    : [0.46, 0.68];
  const fRRange = Array.isArray(fCfg.roughness_range) && fCfg.roughness_range.length >= 2
    ? [Number(fCfg.roughness_range[0]), Number(fCfg.roughness_range[1])]
    : [0.88, 0.98];

  const uniforms = {
    uPzToLocal: { value: mPrim.clone() },
    uPzFromLocal: { value: mFromLocal },
    uPzScale: { value: Number(scaleM) || 1.0 },
    uPzRawH: { value: Math.max(1e-4, Number(rawH) || 1.0) },
    uPzWoodCol: { value: (woodSet && woodSet.color) || fb.color },
    uPzWoodNorm: { value: (woodSet && woodSet.normal) || fb.normal },
    uPzWoodRough: { value: (woodSet && woodSet.roughness) || fb.roughness },
    uPzWoodTint: { value: woodTint },
    uPzWoodTile: { value: Math.max(0.02, Number(wCfg.tile_m ?? 0.45)) },
    uPzWoodRoughRange: { value: new THREE.Vector2(wRRange[0], wRRange[1]) },
    uPzWoodMetal: { value: Math.min(1, Math.max(0, Number(wCfg.metalness ?? 0.02))) },
    uPzWoodNormScale: { value: Number(wCfg.normal_scale ?? 0.55) },
    uPzWoodGrainAmt: { value: Number(wCfg.grain ?? 1.0) },
    uPzWoodAo: { value: Math.min(1, Math.max(0, Number(wCfg.ao_strength ?? 0.45))) },
    uPzFabCol: { value: (fabSet && fabSet.color) || fb.color },
    uPzFabNorm: { value: (fabSet && fabSet.normal) || fb.normal },
    uPzFabRough: { value: (fabSet && fabSet.roughness) || fb.roughness },
    uPzFabColor: { value: new THREE.Vector3(fTarget.r, fTarget.g, fTarget.b) },
    uPzFabTile: { value: Math.max(0.01, Number(fCfg.tile_m ?? 0.14)) },
    uPzFabRoughRange: { value: new THREE.Vector2(fRRange[0], fRRange[1]) },
    uPzFabMetal: { value: Math.min(1, Math.max(0, Number(fCfg.metalness ?? 0.0))) },
    uPzFabNormScale: { value: Number(fCfg.normal_scale ?? 0.65) },
    uPzFabSheen: { value: Math.max(0, Number(fCfg.sheen ?? 0.22)) },
    uPzWeaveContrast: { value: Math.min(0.4, Math.max(0, Number(fCfg.weave_contrast ?? 0.18))) },
    uPzFabAo: { value: Math.min(1, Math.max(0, Number(fCfg.ao_strength ?? 0.35))) },
    uPzMetalColor: { value: new THREE.Vector3(mTarget.r, mTarget.g, mTarget.b) },
    uPzMetalYMax: { value: Math.min(1, Math.max(0, Number(mCfg.y_max_frac ?? 0.30))) },
    uPzMetalLumaMax: { value: Math.min(1, Math.max(0, Number(mCfg.luma_max ?? 0.38))) },
    uPzMetalRough: { value: Math.min(1, Math.max(0.05, Number(mCfg.roughness ?? 0.45))) },
    uPzMetalMetal: { value: Math.min(1, Math.max(0, Number(mCfg.metalness ?? 0.72))) },
  };

  const patchOne = (srcMat) => {
    if (!srcMat) return srcMat;
    const isPbr = !!(srcMat.isMeshStandardMaterial || srcMat.isMeshPhysicalMaterial);
    const mat = isPbr
      ? srcMat.clone()
      : new THREE.MeshStandardMaterial({
          map: srcMat.map || null,
          color: srcMat.color ? srcMat.color.clone() : new THREE.Color(1, 1, 1),
          side: srcMat.side ?? THREE.FrontSide,
        });
    const prevCompile = isPbr && srcMat.onBeforeCompile !== THREE.Material.prototype.onBeforeCompile ? srcMat.onBeforeCompile : null;
    const prevKey = isPbr && srcMat.customProgramCacheKey !== THREE.Material.prototype.customProgramCacheKey ? srcMat.customProgramCacheKey : null;
    mat.onBeforeCompile = (sh, rdr) => {
      if (prevCompile) prevCompile.call(mat, sh, rdr);
      Object.assign(sh.uniforms, uniforms);
      sh.vertexShader = sh.vertexShader
        .replace('#include <common>', `#include <common>
uniform mat4 uPzToLocal;
uniform mat4 uPzFromLocal;
uniform float uPzScale;
uniform float uPzRawH;
varying vec3 vPzLocalPos;
varying vec3 vPzLocalNor;
varying float vPzYNorm;
varying vec3 vPzAxisXView;
varying vec3 vPzAxisYView;
varying vec3 vPzAxisZView;`)
        .replace('#include <project_vertex>', `#include <project_vertex>
vec4 pzLoc = uPzToLocal * vec4(position, 1.0);
vPzLocalPos = pzLoc.xyz * uPzScale;
vPzYNorm = clamp(pzLoc.y / max(1e-4, uPzRawH), 0.0, 1.0);
vPzLocalNor = normalize(mat3(uPzToLocal) * objectNormal);
mat3 pzInstM = mat3(1.0);
#ifdef USE_INSTANCING
  pzInstM = mat3(instanceMatrix);
#endif
mat3 pzL2V = mat3(modelViewMatrix) * pzInstM * mat3(uPzFromLocal);
vPzAxisXView = normalize(pzL2V * vec3(1.0, 0.0, 0.0));
vPzAxisYView = normalize(pzL2V * vec3(0.0, 1.0, 0.0));
vPzAxisZView = normalize(pzL2V * vec3(0.0, 0.0, 1.0));`);

      sh.fragmentShader = sh.fragmentShader
        .replace('#include <common>', `#include <common>
uniform sampler2D uPzWoodCol;
uniform sampler2D uPzWoodNorm;
uniform sampler2D uPzWoodRough;
uniform vec3 uPzWoodTint;
uniform float uPzWoodTile;
uniform vec2 uPzWoodRoughRange;
uniform float uPzWoodMetal;
uniform float uPzWoodGrainAmt;
uniform float uPzWoodNormScale;
uniform float uPzWoodAo;
uniform sampler2D uPzFabCol;
uniform sampler2D uPzFabNorm;
uniform sampler2D uPzFabRough;
uniform vec3 uPzFabColor;
uniform float uPzFabTile;
uniform vec2 uPzFabRoughRange;
uniform float uPzFabMetal;
uniform float uPzFabNormScale;
uniform float uPzFabSheen;
uniform float uPzWeaveContrast;
uniform float uPzFabAo;
uniform vec3 uPzMetalColor;
uniform float uPzMetalYMax;
uniform float uPzMetalLumaMax;
uniform float uPzMetalRough;
uniform float uPzMetalMetal;
varying vec3 vPzLocalPos;
varying vec3 vPzLocalNor;
varying float vPzYNorm;
varying vec3 vPzAxisXView;
varying vec3 vPzAxisYView;
varying vec3 vPzAxisZView;
vec3 pzTriColor(sampler2D tex, vec3 p, vec3 w) {
  return texture2D(tex, p.zy).rgb * w.x + texture2D(tex, p.xz).rgb * w.y + texture2D(tex, p.xy).rgb * w.z;
}
float pzTriGray(sampler2D tex, vec3 p, vec3 w) {
  return texture2D(tex, p.zy).r * w.x + texture2D(tex, p.xz).r * w.y + texture2D(tex, p.xy).r * w.z;
}
vec3 pzTriNormalDelta(sampler2D tex, vec3 p, vec3 nL, vec3 w, vec3 axX, vec3 axY, vec3 axZ) {
  vec2 nx = texture2D(tex, p.zy).xy * 2.0 - 1.0;
  vec2 ny = texture2D(tex, p.xz).xy * 2.0 - 1.0;
  vec2 nz = texture2D(tex, p.xy).xy * 2.0 - 1.0;
  float sx = nL.x >= 0.0 ? 1.0 : -1.0;
  float sy = nL.y >= 0.0 ? 1.0 : -1.0;
  float sz = nL.z >= 0.0 ? 1.0 : -1.0;
  vec3 dx = axZ * (nx.x * sx) + axY * nx.y;
  vec3 dy = axX * ny.x + axZ * (ny.y * sy);
  vec3 dz = axX * (nz.x * sz) + axY * nz.y;
  return dx * w.x + dy * w.y + dz * w.z;
}`)
        .replace('#include <map_fragment>', `#include <map_fragment>
vec3 pzBakedLin = max(diffuseColor.rgb, vec3(0.0));
vec3 pzBakedSrgb = pow(max(pzBakedLin, vec3(1e-5)), vec3(1.0 / 2.2));
float pzBakedLuma = dot(pzBakedSrgb, vec3(0.2126, 0.7152, 0.0722));
float pzBlueDelta = pzBakedSrgb.b - max(pzBakedSrgb.r, pzBakedSrgb.g);
float pzFabricMask = smoothstep(0.02, 0.10, pzBlueDelta);
float pzYMask = 1.0 - smoothstep(uPzMetalYMax - 0.06, uPzMetalYMax + 0.02, vPzYNorm);
float pzDarkMask = 1.0 - smoothstep(uPzMetalLumaMax - 0.10, uPzMetalLumaMax + 0.06, pzBakedLuma);
float pzMetalMask = pzYMask * pzDarkMask * (1.0 - pzFabricMask);
float pzWoodMask = clamp(1.0 - pzFabricMask - pzMetalMask, 0.0, 1.0);
float pzWSum = max(1e-5, pzWoodMask + pzFabricMask + pzMetalMask);
pzWoodMask /= pzWSum;
pzFabricMask /= pzWSum;
pzMetalMask /= pzWSum;
vec3 pzLocalNor = normalize(vPzLocalNor);
vec3 pzBlend = pow(abs(pzLocalNor), vec3(4.0));
pzBlend /= max(1e-5, pzBlend.x + pzBlend.y + pzBlend.z);
vec3 pzWoodP = vPzLocalPos / uPzWoodTile;
vec3 pzFabP = vPzLocalPos / uPzFabTile;
vec3 pzWoodTexSrgb = pzTriColor(uPzWoodCol, pzWoodP, pzBlend);
pzWoodTexSrgb = mix(texture2D(uPzWoodCol, vec2(0.5), 12.0).rgb, pzWoodTexSrgb, uPzWoodGrainAmt);
vec3 pzWoodTexLin = pow(max(pzWoodTexSrgb, vec3(1e-5)), vec3(2.2));
float pzWoodAo = mix(1.0, clamp(pzBakedLuma / 0.68, 0.75, 1.08), uPzWoodAo);
vec3 pzWoodRgb = pzWoodTexLin * uPzWoodTint * pzWoodAo;
vec3 pzFabTexSrgb = pzTriColor(uPzFabCol, pzFabP, pzBlend);
float pzFabTexLuma = dot(pzFabTexSrgb, vec3(0.2126, 0.7152, 0.0722));
float pzWeave = 1.0 + clamp((pzFabTexLuma - 0.52) * 1.4, -uPzWeaveContrast, uPzWeaveContrast);
float pzFabAo = mix(1.0, clamp(pzBakedLuma / 0.28, 0.78, 1.10), uPzFabAo);
vec3 pzFabRgb = uPzFabColor * pzWeave * pzFabAo;
vec3 pzMetRgb = uPzMetalColor * clamp(pzBakedLuma / 0.30, 0.72, 1.10);
diffuseColor.rgb = pzWoodRgb * pzWoodMask + pzFabRgb * pzFabricMask + pzMetRgb * pzMetalMask;`)
        .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
float pzWoodR = mix(uPzWoodRoughRange.x, uPzWoodRoughRange.y, pzTriGray(uPzWoodRough, pzWoodP, pzBlend));
float pzFabR = mix(uPzFabRoughRange.x, uPzFabRoughRange.y, pzTriGray(uPzFabRough, pzFabP, pzBlend));
roughnessFactor = clamp(pzWoodR * pzWoodMask + pzFabR * pzFabricMask + uPzMetalRough * pzMetalMask, 0.04, 1.0);`)
        .replace('#include <metalnessmap_fragment>', `#include <metalnessmap_fragment>
metalnessFactor = clamp(uPzWoodMetal * pzWoodMask + uPzFabMetal * pzFabricMask + uPzMetalMetal * pzMetalMask, 0.0, 1.0);`)
        .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
vec3 pzAxX = normalize(vPzAxisXView);
vec3 pzAxY = normalize(vPzAxisYView);
vec3 pzAxZ = normalize(vPzAxisZView);
vec3 pzDeltaW = pzTriNormalDelta(uPzWoodNorm, pzWoodP, pzLocalNor, pzBlend, pzAxX, pzAxY, pzAxZ) * uPzWoodNormScale;
vec3 pzDeltaF = pzTriNormalDelta(uPzFabNorm, pzFabP, pzLocalNor, pzBlend, pzAxX, pzAxY, pzAxZ) * uPzFabNormScale;
vec3 pzDelta = pzDeltaW * pzWoodMask + pzDeltaF * pzFabricMask;
pzDelta -= normal * dot(normal, pzDelta);
normal = normalize(normal + pzDelta);`)
        .replace('#include <opaque_fragment>', `
if (pzFabricMask > 0.001 && uPzFabSheen > 0.001) {
  float pzNdotV = clamp(dot(normalize(normal), normalize(vViewPosition)), 0.0, 1.0);
  float pzFresnel = pow(1.0 - pzNdotV, 3.0);
  vec3 pzSheenTint = mix(uPzFabColor, vec3(0.55, 0.68, 0.95), 0.35);
  outgoingLight += pzSheenTint * (pzFresnel * uPzFabSheen * pzFabricMask);
}
#include <opaque_fragment>`);
    };
    mat.customProgramCacheKey = () => (prevKey ? prevKey.call(mat) + '|' : '') + 'piece-pbr-zones-v1-' + (cacheTag || 'p');
    mat.needsUpdate = true;
    return mat;
  };
  return Array.isArray(matOrArr) ? matOrArr.map(patchOne) : patchOne(matOrArr);
}
function buildOutsideViewTexture(cfg) {
  const W = cfg.image ? 1024 : 512, H = cfg.image ? 2048 : 1024;
  const rng = makeRng(Number(cfg.seed ?? 7) || 7);
  const toRgb = (hex, fallback) => {
    const c = new THREE.Color(hex || fallback).convertLinearToSRGB();
    return [Math.round(c.r * 255), Math.round(c.g * 255), Math.round(c.b * 255)];
  };
  const mixRgb = (a, b, t) => [
    Math.round(a[0] + (b[0] - a[0]) * t),
    Math.round(a[1] + (b[1] - a[1]) * t),
    Math.round(a[2] + (b[2] - a[2]) * t),
  ];
  const rgba = (rgb, a) => `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${a.toFixed(3)})`;

  const skyRgb = toRgb(cfg.sky_color, '#fffdf8');
  const rawCols = (Array.isArray(cfg.foliage_colors) && cfg.foliage_colors.length)
    ? cfg.foliage_colors
    : ['#7e957d', '#9fb49a', '#c8d6a8', '#ebeaa4'];
  const pal = rawCols.map((h) => toRgb(h, '#9fb49a'));
  const colDark = pal[0];
  const colMid = pal[Math.min(1, pal.length - 1)];
  const colLight = pal[Math.min(2, pal.length - 1)];
  const colGold = pal[pal.length - 1];

  const folH = Math.min(0.82, Math.max(0.18, Number(cfg.foliage_height ?? 0.56)));
  const haze = Math.min(0.95, Math.max(0.0, Number(cfg.haze ?? 0.35)));
  const blurPx = Math.max(0.0, Number(cfg.blur_px ?? 10));

  const cRaw = document.createElement('canvas');
  cRaw.width = W; cRaw.height = H;
  const ctx = cRaw.getContext('2d');

  // Luminous pale daylight sky
  const skyGrad = ctx.createLinearGradient(0, 0, 0, H);
  skyGrad.addColorStop(0.0, rgba(skyRgb, 1));
  skyGrad.addColorStop(0.55, rgba(skyRgb, 1));
  skyGrad.addColorStop(1.0, rgba(mixRgb(skyRgb, colLight, 0.25), 1));
  ctx.fillStyle = skyGrad;
  ctx.fillRect(0, 0, W, H);

  const puff = (cx, cy, rx, ry, rgb, alpha, hiRgb = null) => {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(rx, ry);
    const g = ctx.createRadialGradient(-0.12, -0.18, 0.05, 0, 0, 1);
    const topC = hiRgb || mixRgb(rgb, skyRgb, 0.18);
    g.addColorStop(0.0, rgba(topC, alpha));
    g.addColorStop(0.58, rgba(rgb, alpha * 0.85));
    g.addColorStop(1.0, rgba(rgb, 0));
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(0, 0, 1, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  };

  // Skyline profile: rises higher on the left (~folH + 0.08), dips slightly toward the right
  const ph1 = rng() * Math.PI * 2, ph2 = rng() * Math.PI * 2;
  const treeTopY = (u) => {
    const leftPeak = Math.exp(-Math.pow((u - 0.22) / 0.28, 2)) * 0.095;
    const rightDip = -Math.exp(-Math.pow((u - 0.72) / 0.26, 2)) * 0.075;
    const undul = 0.025 * Math.sin(u * 9.5 + ph1) + 0.015 * Math.sin(u * 19.0 + ph2);
    const hFrac = Math.min(0.86, Math.max(0.12, folH + leftPeak + rightDip + undul));
    return (1.0 - hFrac) * H;
  };

  // Layer 1: distant misty sage treeline across the full width
  const distantCol = mixRgb(colMid, skyRgb, 0.34);
  for (let i = 0; i < 65; i++) {
    const u = (i / 64) * 1.12 - 0.06;
    const topY = treeTopY(Math.min(1, Math.max(0, u)));
    const cx = u * W + (rng() - 0.5) * 28;
    const cy = topY + rng() * (H - topY + 60);
    const radX = 52 + rng() * 68;
    const radY = 58 + rng() * 82;
    puff(cx, cy, radX, radY, mixRgb(distantCol, colMid, rng() * 0.5), 0.55 + rng() * 0.28);
  }

  // Layer 2: main midground backlit sage/grey-green tree canopy (taller and fuller on the left)
  for (let i = 0; i < 85; i++) {
    const u = Math.pow(rng(), 1.35) * 0.72 - 0.06;
    const topY = treeTopY(Math.min(1, Math.max(0, u))) + 18;
    const tY = rng();
    const cy = topY + tY * (H - topY + 30);
    const cx = u * W;
    const radX = 42 + rng() * 64;
    const radY = 48 + rng() * 76;
    const baseC = mixRgb(colMid, colDark, 0.25 + 0.65 * Math.sin(tY * Math.PI) * (1.0 - 0.5 * u));
    const hiC = mixRgb(baseC, colLight, 0.25 * (1.0 - tY));
    puff(cx, cy, radX, radY, baseC, 0.58 + rng() * 0.32, hiC);
  }
  // Softer midground sage trees on the right behind the sunlit golden foliage
  for (let i = 0; i < 36; i++) {
    const u = 0.48 + rng() * 0.58;
    const topY = treeTopY(Math.min(1, Math.max(0, u))) + 24;
    const cy = topY + rng() * (H - topY);
    const radX = 44 + rng() * 58;
    const radY = 48 + rng() * 66;
    const baseC = mixRgb(colMid, colLight, 0.2 + rng() * 0.45);
    puff(u * W, cy, radX, radY, baseC, 0.45 + rng() * 0.30);
  }

  // Layer 3: bright sunlit pale yellow-green / golden foliage across lower-right and bottom edge
  const goldTopY = Math.min(H * 0.78, (1.0 - folH * 0.72) * H);
  for (let i = 0; i < 60; i++) {
    const u = 0.46 + Math.pow(rng(), 0.8) * 0.62;
    const archRise = Math.exp(-Math.pow((u - 0.82) / 0.28, 2)) * (H * 0.12);
    const topY = goldTopY - archRise;
    const cy = topY + rng() * (H - topY + 45);
    const radX = 38 + rng() * 62;
    const radY = 42 + rng() * 68;
    const baseC = mixRgb(colLight, colGold, 0.35 + rng() * 0.65);
    const hiC = mixRgb(colGold, skyRgb, 0.30);
    puff(u * W, cy, radX, radY, baseC, 0.62 + rng() * 0.32, hiC);
  }
  // Sunlit lower-edge bushes across the bottom
  for (let i = 0; i < 45; i++) {
    const u = -0.05 + rng() * 1.10;
    const cy = H * (0.80 + rng() * 0.24);
    const radX = 44 + rng() * 62;
    const radY = 38 + rng() * 54;
    const baseC = mixRgb(colLight, colGold, 0.25 + rng() * 0.65);
    puff(u * W, cy, radX, radY, baseC, 0.60 + rng() * 0.32, mixRgb(colGold, skyRgb, 0.35));
  }

  // Blur pass (padded to avoid dark/transparent border bleed)
  const cOut = document.createElement('canvas');
  cOut.width = W; cOut.height = H;
  const ctxOut = cOut.getContext('2d');
  if (blurPx > 0.05 && 'filter' in ctxOut) {
    const pad = Math.min(64, Math.ceil(blurPx * 2.5));
    const cPad = document.createElement('canvas');
    cPad.width = W + 2 * pad; cPad.height = H + 2 * pad;
    const ctxP = cPad.getContext('2d');
    ctxP.drawImage(cRaw, pad, pad);
    ctxP.drawImage(cRaw, 0, 0, W, 1, pad, 0, W, pad);
    ctxP.drawImage(cRaw, 0, H - 1, W, 1, pad, H + pad, W, pad);
    ctxP.drawImage(cRaw, 0, 0, 1, H, 0, pad, pad, H);
    ctxP.drawImage(cRaw, W - 1, 0, 1, H, W + pad, pad, pad, H);
    ctxP.drawImage(cRaw, 0, 0, 1, 1, 0, 0, pad, pad);
    ctxP.drawImage(cRaw, W - 1, 0, 1, 1, W + pad, 0, pad, pad);
    ctxP.drawImage(cRaw, 0, H - 1, 1, 1, 0, H + pad, pad, pad);
    ctxP.drawImage(cRaw, W - 1, H - 1, 1, 1, W + pad, H + pad, pad, pad);
    ctxOut.filter = `blur(${blurPx}px)`;
    ctxOut.drawImage(cPad, -pad, -pad);
    ctxOut.filter = 'none';
  } else {
    ctxOut.drawImage(cRaw, 0, 0);
  }

  // Bright daylight haze veil (stronger around the backlit treetop transition)
  if (haze > 0.001) {
    const hazeGrad = ctxOut.createLinearGradient(0, 0, 0, H);
    hazeGrad.addColorStop(0.0, rgba(skyRgb, 0.0));
    hazeGrad.addColorStop(0.32, rgba(skyRgb, Math.min(0.85, haze * 1.10)));
    hazeGrad.addColorStop(0.58, rgba(skyRgb, Math.min(0.80, haze * 0.72)));
    hazeGrad.addColorStop(1.0, rgba(skyRgb, Math.min(0.75, haze * 0.45)));
    ctxOut.fillStyle = hazeGrad;
    ctxOut.fillRect(0, 0, W, H);
  }

  const tex = new THREE.CanvasTexture(cOut);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  tex.needsUpdate = true;
  const outImgData = cfg.image && D.outside_imgs ? D.outside_imgs[cfg.image] : null;
  if (outImgData) {
    const im = new Image();
    im.onload = () => {
      const sc = Math.max(W / im.width, H / im.height), dw = im.width * sc, dh = im.height * sc;
      ctxOut.filter = blurPx > 0.05 ? `blur(${blurPx}px)` : 'none';
      ctxOut.drawImage(im, (W - dw) / 2, (H - dh) / 2, dw, dh);
      ctxOut.filter = 'none';
      if (haze > 0.001) { ctxOut.fillStyle = rgba(skyRgb, Math.min(0.6, haze)); ctxOut.fillRect(0, 0, W, H); }
      tex.needsUpdate = true;
    };
    im.src = 'data:image/jpeg;base64,' + outImgData;
  }
  return tex;
}

function applyPieceGlow(holder, glowCfg) {
  if (!glowCfg) return;
  const col = Array.isArray(glowCfg.color) && glowCfg.color.length >= 3 ? glowCfg.color : [1, 1, 1];
  const r = Number(col[0] ?? 1), g = Number(col[1] ?? 1), b = Number(col[2] ?? 1);
  const rawIntensity = glowCfg.intensity != null ? Number(glowCfg.intensity) : 2;
  const intensity = Math.min(Math.max(0, rawIntensity), 3.0);
  const threshold = glowCfg.threshold != null ? Number(glowCfg.threshold) : 0.35;
  const outCfg = (glowCfg.outside_view && typeof glowCfg.outside_view === 'object') ? glowCfg.outside_view : null;
  const hasBackdrop = !!glowCfg.backdrop;

  let invHolder = null;
  let localBB = null;
  if (outCfg || hasBackdrop) {
    holder.updateMatrixWorld(true);
    invHolder = holder.matrixWorld.clone().invert();
    localBB = new THREE.Box3();
    const tmpM = new THREE.Matrix4(), tmpB = new THREE.Box3();
    holder.traverse((o) => {
      if (!o.isMesh || !o.geometry) return;
      if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
      tmpM.multiplyMatrices(invHolder, o.matrixWorld);
      tmpB.copy(o.geometry.boundingBox).applyMatrix4(tmpM);
      localBB.union(tmpB);
    });
  }

  const outTex = outCfg ? buildOutsideViewTexture(outCfg) : null;
  const outBrightness = outCfg ? Math.max(0, Number(outCfg.brightness ?? 1.7)) : 1.7;
  const outSkyBrightness = outCfg ? Math.max(0, Number(outCfg.sky_brightness ?? 2.4)) : 2.4;
  const outParallax = outCfg ? Number(outCfg.parallax ?? 0.06) : 0.0;
  const outViewScale = outCfg ? Math.max(1, Number(outCfg.view_scale ?? 1)) : 1;
  const outBBMin = (localBB && !localBB.isEmpty()) ? new THREE.Vector2(localBB.min.x, localBB.min.y) : new THREE.Vector2(0, 0);
  const outBBSize = (localBB && !localBB.isEmpty())
    ? new THREE.Vector2(Math.max(1e-4, localBB.max.x - localBB.min.x), Math.max(1e-4, localBB.max.y - localBB.min.y))
    : new THREE.Vector2(1, 1);
  const outHolderScale = new THREE.Vector3(1, 1, 1);
  if (outCfg) { holder.updateMatrixWorld(true); outHolderScale.setFromMatrixScale(holder.matrixWorld); }
  const outWorldSize = new THREE.Vector2(outBBSize.x * outHolderScale.x, outBBSize.y * outHolderScale.y);
  // depth_m: how far behind the glass the outside picture sits (true parallax); legacy 'parallax' is a fraction of the width
  const outDepth = outCfg ? (outCfg.depth_m != null ? Number(outCfg.depth_m) : outParallax * outWorldSize.x) : 0;
  const uOutBrightShared = { value: outBrightness };
  const uOutSkyBrightShared = { value: outSkyBrightness };
  const uGlowIntShared = { value: intensity };
  if (outTex) glowControls.push({ kind: 'outside', uBright: uOutBrightShared, baseBright: outBrightness, uSky: uOutSkyBrightShared, baseSky: outSkyBrightness });
  else glowControls.push({ kind: 'emissive', uInt: uGlowIntShared, baseInt: intensity });

  const wrapMat = (srcMat, meshObj) => {
    if (!srcMat) return srcMat;
    const isPbr = !!(srcMat.isMeshStandardMaterial || srcMat.isMeshPhysicalMaterial);
    const mat = isPbr
      ? srcMat.clone()
      : new THREE.MeshStandardMaterial({
          map: srcMat.map || null,
          color: srcMat.color ? srcMat.color.clone() : new THREE.Color(1, 1, 1),
          side: srcMat.side ?? THREE.FrontSide,
          transparent: !!srcMat.transparent,
          opacity: srcMat.opacity ?? 1,
          alphaTest: srcMat.alphaTest ?? 0,
        });
    const prevCompile = isPbr && srcMat.onBeforeCompile !== THREE.Material.prototype.onBeforeCompile ? srcMat.onBeforeCompile : null;
    const prevKey = isPbr && srcMat.customProgramCacheKey !== THREE.Material.prototype.customProgramCacheKey ? srcMat.customProgramCacheKey : null;
    if (outTex && invHolder && meshObj) {
      const toHolder = invHolder.clone().multiply(meshObj.matrixWorld);
      const fromHolder = Math.abs(toHolder.determinant()) > 1e-12 ? toHolder.clone().invert() : new THREE.Matrix4();
      mat.onBeforeCompile = (shader, rdr) => {
        if (prevCompile) prevCompile.call(mat, shader, rdr);
        shader.uniforms.uGlowThreshold = { value: threshold };
        shader.uniforms.uOutTex = { value: outTex };
        shader.uniforms.uOutBBMin = { value: outBBMin };
        shader.uniforms.uOutBBSize = { value: outBBSize };
        shader.uniforms.uOutBrightness = uOutBrightShared;
        shader.uniforms.uOutSkyBrightness = uOutSkyBrightShared;
        shader.uniforms.uOutDepth = { value: outDepth };
        shader.uniforms.uOutWorldSize = { value: outWorldSize };
        shader.uniforms.uOutScale = { value: outViewScale };
        shader.uniforms.uOutToHolder = { value: toHolder };
        shader.uniforms.uOutFromHolder = { value: fromHolder };
        shader.vertexShader = shader.vertexShader
          .replace('#include <common>', `#include <common>
uniform mat4 uOutToHolder;
uniform mat4 uOutFromHolder;
varying vec3 vOutLocalPos;
varying vec3 vOutWorldPos;
varying vec3 vOutRightW;
varying vec3 vOutUpW;
varying vec3 vOutFwdW;`)
          .replace('#include <project_vertex>', `#include <project_vertex>
  vOutLocalPos = (uOutToHolder * vec4(transformed, 1.0)).xyz;
  vOutWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
  vOutRightW = (modelMatrix * vec4(uOutFromHolder[0].xyz, 0.0)).xyz;
  vOutUpW = (modelMatrix * vec4(uOutFromHolder[1].xyz, 0.0)).xyz;
  vOutFwdW = (modelMatrix * vec4(uOutFromHolder[2].xyz, 0.0)).xyz;`);
        shader.fragmentShader = shader.fragmentShader
          .replace('#include <common>', `#include <common>
uniform float uGlowThreshold;
uniform sampler2D uOutTex;
uniform vec2 uOutBBMin;
uniform vec2 uOutBBSize;
uniform float uOutBrightness;
uniform float uOutSkyBrightness;
uniform float uOutDepth;
uniform vec2 uOutWorldSize;
uniform float uOutScale;
varying vec3 vOutLocalPos;
varying vec3 vOutWorldPos;
varying vec3 vOutRightW;
varying vec3 vOutUpW;
varying vec3 vOutFwdW;`)
          .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
  float glowLum = dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722));
  float glowMask = uGlowThreshold <= 0.0 ? 1.0 : smoothstep(uGlowThreshold, uGlowThreshold + 0.2, glowLum);
  diffuseColor.a = max(diffuseColor.a, glowMask);`)
          .replace('#include <opaque_fragment>', `
  if (glowMask > 0.001) {
    vec3 outRay = normalize(vOutWorldPos - cameraPosition);
    float outVx = dot(outRay, normalize(vOutRightW));
    float outVy = dot(outRay, normalize(vOutUpW));
    float outVz = dot(outRay, normalize(vOutFwdW));
    vec2 outUv = (vOutLocalPos.xy - uOutBBMin) / uOutBBSize;
    outUv = 0.5 + ((outUv - 0.5) * uOutWorldSize + uOutDepth * vec2(outVx, outVy) / max(0.2, abs(outVz))) / (uOutWorldSize * uOutScale);
    float outAbove = smoothstep(1.0, 1.35, outUv.y);
    outUv = 1.0 - abs(mod(outUv, 2.0) - 1.0);
    outUv = clamp(outUv, vec2(0.002), vec2(0.998));
    vec3 outSample = mix(texture2D(uOutTex, outUv).rgb, vec3(1.0, 0.99, 0.96), outAbove);
    float outSky = smoothstep(0.72, 0.94, min(outSample.r, min(outSample.g, outSample.b)));
    vec3 outRad = outSample * mix(uOutBrightness, uOutSkyBrightness, outSky);
    outgoingLight = mix(outgoingLight, outRad, glowMask);
  }
  #include <opaque_fragment>`);
      };
      mat.customProgramCacheKey = () => (prevKey ? prevKey.call(mat) + '|' : '') + 'glow-outside-v3-' + threshold;
    } else {
      mat.onBeforeCompile = (shader, rdr) => {
        if (prevCompile) prevCompile.call(mat, shader, rdr);
        shader.uniforms.uGlowColor = { value: new THREE.Vector3(r, g, b) };
        shader.uniforms.uGlowIntensity = uGlowIntShared;
        shader.uniforms.uGlowThreshold = { value: threshold };
        shader.fragmentShader = shader.fragmentShader
          .replace('#include <common>', '#include <common>\nuniform vec3 uGlowColor;\nuniform float uGlowIntensity;\nuniform float uGlowThreshold;')
          .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
  float glowLum = dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722));
  float glowMask = uGlowThreshold <= 0.0 ? 1.0 : smoothstep(uGlowThreshold, uGlowThreshold + 0.2, glowLum);
  totalEmissiveRadiance += uGlowColor * uGlowIntensity * glowMask;
  diffuseColor.a = max(diffuseColor.a, glowMask);`);
      };
      mat.customProgramCacheKey = () => (prevKey ? prevKey.call(mat) + '|' : '') + 'glow-v3-' + threshold;
    }
    mat.needsUpdate = true;
    return mat;
  };
  const applyMeshGlow = glowCfg.mesh_glow !== false;
  holder.traverse((o) => {
    if (!o.isMesh || !o.material) return;
    if (glowCfg.cast_shadow !== true) o.castShadow = false;
    if (!applyMeshGlow) return;
    if (Array.isArray(o.material)) o.material = o.material.map((m) => wrapMat(m, o));
    else o.material = wrapMat(o.material, o);
  });
  if (hasBackdrop && localBB && !localBB.isEmpty()) {
    const bdObj = (typeof glowCfg.backdrop === 'object' && glowCfg.backdrop !== null) ? glowCfg.backdrop : {};
    let inL = 0.06, inR = 0.06, inB = 0.05, inT = 0.05;
    if (typeof bdObj.inset === 'number') {
      inL = inR = inB = inT = bdObj.inset;
    } else if (Array.isArray(bdObj.inset)) {
      if (bdObj.inset.length >= 4) {
        inL = Number(bdObj.inset[0]); inR = Number(bdObj.inset[1]);
        inB = Number(bdObj.inset[2]); inT = Number(bdObj.inset[3]);
      } else if (bdObj.inset.length >= 2) {
        inL = inR = Number(bdObj.inset[0]);
        inB = inT = Number(bdObj.inset[1]);
      } else if (bdObj.inset.length === 1) {
        inL = inR = inB = inT = Number(bdObj.inset[0]);
      }
    }
    const lx = localBB.max.x - localBB.min.x;
    const ly = localBB.max.y - localBB.min.y;
    const bw = Math.max(1e-4, lx * (1 - inL - inR));
    const bh = Math.max(1e-4, ly * (1 - inB - inT));
    const px = localBB.min.x + lx * inL + 0.5 * bw;
    const py = localBB.min.y + ly * inB + 0.5 * bh;
    const sz = Math.max(1e-6, Math.abs(holder.scale.z));
    const pz = bdObj.z_offset != null ? (localBB.min.z + Number(bdObj.z_offset) / sz) : (localBB.min.z - 0.002);
    const bdGeo = new THREE.PlaneGeometry(bw, bh);
    let bdMat;
    if (outTex) {
      const uvAttr = bdGeo.attributes.uv;
      for (let i = 0; i < uvAttr.count; i++) {
        const u = inL + uvAttr.getX(i) * (1 - inL - inR);
        const v = inB + uvAttr.getY(i) * (1 - inB - inT);
        uvAttr.setXY(i, u, v);
      }
      uvAttr.needsUpdate = true;
      bdMat = new THREE.MeshBasicMaterial({
        map: outTex,
        color: '#ffffff',
        side: THREE.FrontSide,
        fog: false,
      });
      const bdR3 = new THREE.Vector3(), bdU3 = new THREE.Vector3(), bdN3 = new THREE.Vector3();
      holder.matrixWorld.extractBasis(bdR3, bdU3, bdN3); bdR3.normalize(); bdU3.normalize(); bdN3.normalize();
      bdMat.onBeforeCompile = (shader) => {
        shader.uniforms.uOutBrightness = uOutBrightShared;
        shader.uniforms.uOutSkyBrightness = uOutSkyBrightShared;
        shader.uniforms.uOutDepth = { value: outDepth };
        shader.uniforms.uOutWorldSize = { value: outWorldSize };
        shader.uniforms.uOutScale = { value: outViewScale };
        shader.uniforms.uOutR = { value: bdR3 }; shader.uniforms.uOutU = { value: bdU3 }; shader.uniforms.uOutN = { value: bdN3 };
        shader.vertexShader = shader.vertexShader
          .replace('#include <common>', '#include <common>\nvarying vec3 vOutWorldPos;')
          .replace('#include <project_vertex>', '#include <project_vertex>\n  vOutWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;');
        shader.fragmentShader = shader.fragmentShader
          .replace('#include <map_fragment>', `{
  vec3 outRay = normalize(vOutWorldPos - cameraPosition);
  vec2 outOff = uOutDepth * vec2(dot(outRay, uOutR), dot(outRay, uOutU)) / max(0.2, abs(dot(outRay, uOutN)));
  vec2 outUv = 0.5 + ((vMapUv - 0.5) * uOutWorldSize + outOff) / (uOutWorldSize * uOutScale);
  float outAbove = smoothstep(1.0, 1.35, outUv.y);
  outUv = 1.0 - abs(mod(outUv, 2.0) - 1.0);
  diffuseColor.rgb *= mix(texture2D(map, clamp(outUv, vec2(0.002), vec2(0.998))).rgb, vec3(1.0, 0.99, 0.96), outAbove);
}`)
          .replace('#include <common>', '#include <common>\nuniform float uOutBrightness;\nuniform float uOutSkyBrightness;\nuniform float uOutDepth;\nuniform vec2 uOutWorldSize;\nuniform float uOutScale;\nuniform vec3 uOutR;\nuniform vec3 uOutU;\nuniform vec3 uOutN;\nvarying vec3 vOutWorldPos;')
          .replace('#include <opaque_fragment>', `{
  float outSky = smoothstep(0.72, 0.94, min(outgoingLight.r, min(outgoingLight.g, outgoingLight.b)));
  outgoingLight *= mix(uOutBrightness, uOutSkyBrightness, outSky);
}
#include <opaque_fragment>`);
      };
      bdMat.customProgramCacheKey = () => 'glow-outside-backdrop-v3';
      bdMat.needsUpdate = true;
    } else {
      const bdCol = Array.isArray(bdObj.color) && bdObj.color.length >= 3 ? bdObj.color : col;
      const rawBdIntensity = bdObj.intensity != null ? Number(bdObj.intensity) : rawIntensity;
      const bdIntensity = Math.min(Math.max(0, rawBdIntensity), 3.0);
      const bdR = Number(bdCol[0] ?? 1), bdG = Number(bdCol[1] ?? 1), bdB = Number(bdCol[2] ?? 1);
      bdMat = new THREE.MeshBasicMaterial({
        color: new THREE.Color().setRGB(bdR * bdIntensity, bdG * bdIntensity, bdB * bdIntensity),
        side: THREE.FrontSide,
        fog: false,
      });
      glowControls.push({ kind: 'backdrop_color', mat: bdMat, r: bdR, g: bdG, b: bdB, baseInt: bdIntensity });
    }
    const bdMesh = new THREE.Mesh(bdGeo, bdMat);
    bdMesh.name = (holder.name || 'piece') + '_glow_backdrop';
    bdMesh.position.set(px, py, pz);
    bdMesh.castShadow = false;
    bdMesh.receiveShadow = false;
    holder.add(bdMesh);
  }
}
const rocks = [], pieces = {}, piecePlannedPos = {}, placedPieces = [], buildings = [];
function editWorld(holder, fn) {
  holder.traverse((o) => {
    if (!o.isMesh) return;
    const pos = o.geometry.attributes.position, nor = o.geometry.attributes.normal;
    const m = o.matrixWorld, inv = m.clone().invert(), nm = new THREE.Matrix3().getNormalMatrix(m);
    const v = new THREE.Vector3(), n = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i).applyMatrix4(m);
      n.fromBufferAttribute(nor, i).applyMatrix3(nm).normalize();
      fn(v, n); v.applyMatrix4(inv); pos.setXYZ(i, v.x, v.y, v.z);
    }
    pos.needsUpdate = true; o.geometry.computeVertexNormals(); o.geometry.computeBoundingBox(); o.geometry.computeBoundingSphere();
  });
}
function groundPiece(holder, depth) {
  const targetY = SEA_Y - depth;
  const bb = new THREE.Box3().setFromObject(holder), H = bb.max.y - bb.min.y, y0 = bb.min.y + 0.35 * H;
  if (bb.min.y <= targetY) return;
  const k = (y0 - targetY) / (y0 - bb.min.y);
  editWorld(holder, (v, n) => {
    if (v.y < y0) { v.y = y0 - (y0 - v.y) * k; if (n.y < -0.25) v.y = Math.min(v.y, targetY); }
  });
  holder.updateMatrixWorld(true);
}
const ray = new THREE.Raycaster(), DOWN = new THREE.Vector3(0, -1, 0);
function groundAt(x, z, objs = rocks) {
  if (ROOM) return floorY(x, z);
  if (objs.length) {
    const rayTop = Math.max(500, (sceneBox.isEmpty() ? 0 : sceneBox.max.y) + 500);
    ray.set(new THREE.Vector3(x, rayTop, z), DOWN);
    const h = ray.intersectObjects(objs, true);
    if (h.length) return h[0].point.y;
  }
  return HAS_TERRAIN ? terrainY(x, z) : null;
}
function seatHost(host, obj, targetY, seatPiece = true) {
  if (!host) return;
  const lb = new THREE.Box3().setFromObject(obj), lc = lb.getCenter(new THREE.Vector3());
  const R = 0.5 * Math.max(lb.max.x - lb.min.x, lb.max.z - lb.min.z) + 2.5;
  if (seatPiece) {
    const pb = new THREE.Box3().setFromObject(host), pc = pb.getCenter(new THREE.Vector3()), ps = pb.getSize(new THREE.Vector3());
    const nx = Math.floor(0.7 * ps.x), nz = Math.floor(0.7 * ps.z), x0 = pc.x - nx / 2, z0 = pc.z - nz / 2, G = [];
    for (let i = 0; i <= nx; i++) { G.push([]); for (let j = 0; j <= nz; j++) G[i].push(groundAt(x0 + i, z0 + j, [host]) ?? -99); }
    const r = Math.ceil(R - 2.5); let best = -Infinity, bi = 0, bj = 0;
    for (let i = r; i <= nx - r; i++) for (let j = r; j <= nz - r; j++) {
      let mn = Infinity; for (let a = -r; a <= r; a++) for (let c = -r; c <= r; c++) mn = Math.min(mn, G[i + a][j + c]);
      const sc = mn - 0.15 * Math.hypot(x0 + i - lc.x, z0 + j - lc.z);
      if (sc > best) { best = sc; bi = i; bj = j; }
    }
    host.position.x += lc.x - (x0 + bi); host.position.z += lc.z - (z0 + bj); host.updateMatrixWorld(true);
  }
  const hs = [];
  for (let x = lc.x - R + 2.5; x <= lc.x + R - 2.5; x += 0.75) for (let z = lc.z - R + 2.5; z <= lc.z + R - 2.5; z += 0.75) {
    const y = groundAt(x, z, [host]); if (y !== null) hs.push(y);
  }
  if (hs.length) {
    hs.sort((a, b) => a - b);
    host.position.y += targetY - hs[Math.floor(hs.length * 0.8)]; host.updateMatrixWorld(true);
    if (HAS_SEA) groundPiece(host, 2.5);
    editWorld(host, (v, n) => {
      const d = Math.hypot(v.x - lc.x, v.z - lc.z); if (d > R || n.y < 0.2 || v.y > targetY) return;
      const w = 1 - Math.min(1, Math.max(0, (d - R + 3) / 3));
      v.y += Math.min(1.2, targetY + 0.1 - v.y) * w * w * (3 - 2 * w);
    });
    host.updateMatrixWorld(true);
  }
}

// ---------- spinning parts ----------
function jacobi3x3(c00, c01, c02, c11, c12, c22) {
  const A = [[c00, c01, c02], [c01, c11, c12], [c02, c12, c22]];
  const V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let iter = 0; iter < 50; iter++) {
    let p = 0, q = 1, maxOff = Math.abs(A[0][1]);
    if (Math.abs(A[0][2]) > maxOff) { p = 0; q = 2; maxOff = Math.abs(A[0][2]); }
    if (Math.abs(A[1][2]) > maxOff) { p = 1; q = 2; maxOff = Math.abs(A[1][2]); }
    if (maxOff < 1e-12) break;
    const app = A[p][p], aqq = A[q][q], apq = A[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t), s = t * c, r = 3 - p - q;
    const arp = A[r][p], arq = A[r][q];
    A[r][p] = A[p][r] = c * arp - s * arq; A[r][q] = A[q][r] = s * arp + c * arq;
    A[p][p] = app - t * apq; A[q][q] = aqq + t * apq; A[p][q] = A[q][p] = 0;
    for (let i = 0; i < 3; i++) {
      const vip = V[i][p], viq = V[i][q];
      V[i][p] = c * vip - s * viq; V[i][q] = s * vip + c * viq;
    }
  }
  const pairs = [0, 1, 2].map((k) => ({ val: A[k][k], vec: new THREE.Vector3(V[0][k], V[1][k], V[2][k]).normalize() }));
  pairs.sort((a, b) => a.val - b.val);
  return pairs;
}
function collectWorldVertices(root) {
  root.updateMatrixWorld(true);
  let total = 0;
  root.traverse((o) => { if (o.isMesh && o.geometry && o.geometry.attributes.position) total += o.geometry.attributes.position.count; });
  const verts = new Float64Array(total * 3), v = new THREE.Vector3();
  let off = 0;
  root.traverse((o) => {
    if (!o.isMesh || !o.geometry || !o.geometry.attributes.position) return;
    const pos = o.geometry.attributes.position, mw = o.matrixWorld;
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i).applyMatrix4(mw);
      verts[off++] = v.x; verts[off++] = v.y; verts[off++] = v.z;
    }
  });
  return verts;
}
function collectWorldTrianglesAndVertices(root) {
  root.updateMatrixWorld(true);
  let totalTris = 0, totalVerts = 0;
  root.traverse((o) => {
    if (!o.isMesh || !o.geometry || !o.geometry.attributes.position) return;
    const g = o.geometry;
    totalVerts += g.attributes.position.count;
    totalTris += g.index ? Math.floor(g.index.count / 3) : Math.floor(g.attributes.position.count / 3);
  });
  const centroids = new Float64Array(totalTris * 3), areas = new Float64Array(totalTris), verts = new Float64Array(totalVerts * 3);
  const v0 = new THREE.Vector3(), v1 = new THREE.Vector3(), v2 = new THREE.Vector3(), e1 = new THREE.Vector3(), e2 = new THREE.Vector3(), cr = new THREE.Vector3();
  let tCount = 0, vOff = 0;
  root.traverse((o) => {
    if (!o.isMesh || !o.geometry || !o.geometry.attributes.position) return;
    const g = o.geometry, pos = g.attributes.position, idx = g.index, mw = o.matrixWorld;
    for (let i = 0; i < pos.count; i++) {
      v0.fromBufferAttribute(pos, i).applyMatrix4(mw);
      verts[vOff++] = v0.x; verts[vOff++] = v0.y; verts[vOff++] = v0.z;
    }
    const nIdx = idx ? idx.count : pos.count;
    for (let k = 0; k + 2 < nIdx; k += 3) {
      const i0 = idx ? idx.getX(k) : k, i1 = idx ? idx.getX(k + 1) : k + 1, i2 = idx ? idx.getX(k + 2) : k + 2;
      v0.fromBufferAttribute(pos, i0).applyMatrix4(mw);
      v1.fromBufferAttribute(pos, i1).applyMatrix4(mw);
      v2.fromBufferAttribute(pos, i2).applyMatrix4(mw);
      e1.subVectors(v1, v0); e2.subVectors(v2, v0); cr.crossVectors(e1, e2);
      const area = 0.5 * cr.length();
      if (area <= 1e-12) continue;
      const b = tCount * 3;
      centroids[b] = (v0.x + v1.x + v2.x) / 3; centroids[b + 1] = (v0.y + v1.y + v2.y) / 3; centroids[b + 2] = (v0.z + v1.z + v2.z) / 3;
      areas[tCount++] = area;
    }
  });
  return { centroids, areas, tCount, verts, vCount: vOff / 3 };
}
function analyzeHousingShape(housing, h) {
  const verts = collectWorldVertices(housing), N = verts.length / 3;
  if (N < 10) return { isTowerLike: false, validHead: false };
  let mx = 0, my = 0, mz = 0;
  for (let i = 0; i < verts.length; i += 3) { mx += verts[i]; my += verts[i + 1]; mz += verts[i + 2]; }
  mx /= N; my /= N; mz /= N;
  let c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
  for (let i = 0; i < verts.length; i += 3) {
    const dx = verts[i] - mx, dy = verts[i + 1] - my, dz = verts[i + 2] - mz;
    c00 += dx * dx; c01 += dx * dy; c02 += dx * dz; c11 += dy * dy; c12 += dy * dz; c22 += dz * dz;
  }
  const invN = 1 / N;
  const pairs = jacobi3x3(c00 * invN, c01 * invN, c02 * invN, c11 * invN, c12 * invN, c22 * invN);
  const exts = pairs.map((pr) => {
    const u = pr.vec; let mn = Infinity, mxp = -Infinity;
    for (let i = 0; i < verts.length; i += 3) {
      const p = verts[i] * u.x + verts[i + 1] * u.y + verts[i + 2] * u.z;
      if (p < mn) mn = p; if (p > mxp) mxp = p;
    }
    return { ext: mxp - mn, min: mn, max: mxp, vec: u };
  });
  exts.sort((a, b) => a.ext - b.ext);
  const largest = exts[2], second = exts[1];
  if (second.ext <= 1e-9 || largest.ext < 3 * second.ext) return { isTowerLike: false, validHead: false };
  const Lvec = largest.vec.clone().normalize(), sMin = largest.min, sMax = largest.max, len = sMax - sMin;
  const midLo = sMin + 0.25 * len, midHi = sMin + 0.75 * len, midIdx = [];
  let sx = 0, sy = 0, sz = 0;
  for (let i = 0; i < N; i++) {
    const b = i * 3, s = verts[b] * Lvec.x + verts[b + 1] * Lvec.y + verts[b + 2] * Lvec.z;
    if (s >= midLo && s <= midHi) { midIdx.push(b); sx += verts[b]; sy += verts[b + 1]; sz += verts[b + 2]; }
  }
  if (!midIdx.length) return { isTowerLike: true, L: Lvec, shaftPt: new THREE.Vector3(mx, my, mz), validHead: false };
  const shaftPt = new THREE.Vector3(sx / midIdx.length, sy / midIdx.length, sz / midIdx.length);
  const midDists = new Float64Array(midIdx.length);
  for (let k = 0; k < midIdx.length; k++) {
    const b = midIdx[k], dx = verts[b] - shaftPt.x, dy = verts[b + 1] - shaftPt.y, dz = verts[b + 2] - shaftPt.z;
    const pr = dx * Lvec.x + dy * Lvec.y + dz * Lvec.z;
    midDists[k] = Math.hypot(dx - pr * Lvec.x, dy - pr * Lvec.y, dz - pr * Lvec.z);
  }
  midDists.sort();
  const mMid = Math.floor(midDists.length / 2);
  const rs = midDists.length % 2 === 1 ? midDists[mMid] : 0.5 * (midDists[mMid - 1] + midDists[mMid]);
  const sh = h.dot(Lvec), nearMax = Math.abs(sh - sMax) <= Math.abs(sh - sMin);
  const endCut = nearMax ? (sMax - 0.25 * len) : (sMin + 0.25 * len), rCut = 1.3 * rs, headIdx = [];
  for (let i = 0; i < N; i++) {
    const b = i * 3, s = verts[b] * Lvec.x + verts[b + 1] * Lvec.y + verts[b + 2] * Lvec.z;
    if (nearMax ? (s < endCut) : (s > endCut)) continue;
    const dx = verts[b] - shaftPt.x, dy = verts[b + 1] - shaftPt.y, dz = verts[b + 2] - shaftPt.z;
    const pr = dx * Lvec.x + dy * Lvec.y + dz * Lvec.z;
    if (Math.hypot(dx - pr * Lvec.x, dy - pr * Lvec.y, dz - pr * Lvec.z) > rCut) headIdx.push(b);
  }
  if (headIdx.length < 30) return { isTowerLike: true, L: Lvec, shaftPt, validHead: false };
  const helper = Math.abs(Lvec.x) < 0.9 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
  const b1 = new THREE.Vector3().crossVectors(helper, Lvec).normalize();
  const b2 = new THREE.Vector3().crossVectors(Lvec, b1).normalize();
  const nh = headIdx.length, pxArr = new Float64Array(nh), pyArr = new Float64Array(nh);
  let meanX = 0, meanY = 0;
  for (let k = 0; k < nh; k++) {
    const b = headIdx[k], dx = verts[b] - shaftPt.x, dy = verts[b + 1] - shaftPt.y, dz = verts[b + 2] - shaftPt.z;
    const x2 = dx * b1.x + dy * b1.y + dz * b1.z, y2 = dx * b2.x + dy * b2.y + dz * b2.z;
    pxArr[k] = x2; pyArr[k] = y2; meanX += x2; meanY += y2;
  }
  meanX /= nh; meanY /= nh;
  let cxx = 0, cxy = 0, cyy = 0;
  for (let k = 0; k < nh; k++) { const ux = pxArr[k] - meanX, uy = pyArr[k] - meanY; cxx += ux * ux; cxy += ux * uy; cyy += uy * uy; }
  const theta = 0.5 * Math.atan2(2 * cxy, cxx - cyy), ct = Math.cos(theta), st = Math.sin(theta);
  const aDir = b1.clone().multiplyScalar(ct).addScaledVector(b2, st).normalize();
  const aCross = b1.clone().multiplyScalar(-st).addScaledVector(b2, ct).normalize();
  let minA = Infinity, maxA = -Infinity, minC = Infinity, maxC = -Infinity, minL = Infinity, maxL = -Infinity;
  for (let k = 0; k < nh; k++) {
    const b = headIdx[k], vx = verts[b], vy = verts[b + 1], vz = verts[b + 2];
    const pa = vx * aDir.x + vy * aDir.y + vz * aDir.z, pc = vx * aCross.x + vy * aCross.y + vz * aCross.z, pl = vx * Lvec.x + vy * Lvec.y + vz * Lvec.z;
    if (pa < minA) minA = pa; if (pa > maxA) maxA = pa; if (pc < minC) minC = pc; if (pc > maxC) maxC = pc; if (pl < minL) minL = pl; if (pl > maxL) maxL = pl;
  }
  const extA = maxA - minA, extC = maxC - minC;
  if (extC <= 1e-9 || extA < 1.25 * extC) return { isTowerLike: true, L: Lvec, shaftPt, validHead: false };
  const cHead = new THREE.Vector3().addScaledVector(aDir, 0.5 * (minA + maxA)).addScaledVector(aCross, 0.5 * (minC + maxC)).addScaledVector(Lvec, 0.5 * (minL + maxL));
  return { isTowerLike: true, L: Lvec, shaftPt, validHead: true, a: aDir, cHead, e: 0.5 * extA };
}
function setupSpinningPart(p, holder, sceneAxis) {
  holder.updateMatrixWorld(true);
  const { centroids, areas, tCount, verts, vCount } = collectWorldTrianglesAndVertices(holder);
  let W = 0, mx = 0, my = 0, mz = 0;
  for (let i = 0; i < tCount; i++) { const w = areas[i], b = i * 3; W += w; mx += w * centroids[b]; my += w * centroids[b + 1]; mz += w * centroids[b + 2]; }
  const m = W > 1e-12 ? new THREE.Vector3(mx / W, my / W, mz / W) : holder.position.clone();
  let n = sceneAxis.clone().normalize();
  if (W > 1e-12) {
    let c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
    for (let i = 0; i < tCount; i++) {
      const w = areas[i], b = i * 3, dx = centroids[b] - m.x, dy = centroids[b + 1] - m.y, dz = centroids[b + 2] - m.z;
      c00 += w * dx * dx; c01 += w * dx * dy; c02 += w * dx * dz; c11 += w * dy * dy; c12 += w * dy * dz; c22 += w * dz * dz;
    }
    const invW = 1 / W, pairs = jacobi3x3(c00 * invW, c01 * invW, c02 * invW, c11 * invW, c12 * invW, c22 * invW);
    if (pairs[1].val > 1e-12 && pairs[0].val <= 0.6 * pairs[1].val) n = pairs[0].vec.clone().normalize();
  }
  const c = m.clone();
  let R = 0;
  for (let i = 0; i < vCount; i++) {
    const b = i * 3, dx = verts[b] - c.x, dy = verts[b + 1] - c.y, dz = verts[b + 2] - c.z;
    const pr = dx * n.x + dy * n.y + dz * n.z, r = Math.hypot(dx - pr * n.x, dy - pr * n.y, dz - pr * n.z);
    if (r > R) R = r;
  }
  R = Math.max(1e-6, R);
  for (const wf of [0.5, 0.35, 0.25, 0.18, 0.18]) {
    const win2 = (wf * R) * (wf * R); let sw = 0, sx = 0, sy = 0, sz = 0;
    for (let i = 0; i < tCount; i++) {
      const b = i * 3, dx = centroids[b] - c.x, dy = centroids[b + 1] - c.y, dz = centroids[b + 2] - c.z;
      const pr = dx * n.x + dy * n.y + dz * n.z, rx = dx - pr * n.x, ry = dy - pr * n.y, rz = dz - pr * n.z;
      if (rx * rx + ry * ry + rz * rz < win2) { const w = areas[i]; sw += w; sx += w * centroids[b]; sy += w * centroids[b + 1]; sz += w * centroids[b + 2]; }
    }
    if (sw > 1e-12) c.set(sx / sw, sy / sw, sz / sw);
  }
  const h = c.clone(), rh = 0.18 * R;
  const housing = p.on ? pieces[p.on] : null;
  const hShape = housing ? analyzeHousingShape(housing, h) : { isTowerLike: false, validHead: false };
  const d = n.clone();
  if (hShape.isTowerLike) {
    d.addScaledVector(hShape.L, -d.dot(hShape.L));
    if (d.lengthSq() > 1e-10) d.normalize();
    else d.copy(sceneAxis).addScaledVector(hShape.L, -sceneAxis.dot(hShape.L)).normalize();
  }
  const photoCamPos = new THREE.Vector3().fromArray(L.camera.pos || [0, 0, 0]);
  if (hShape.validHead) {
    const sideDot = d.dot(h.clone().sub(hShape.cHead));
    if (Math.abs(sideDot) < 0.2 * rh) { if (d.dot(photoCamPos.clone().sub(h)) < 0) d.negate(); }
    else if (sideDot < 0) d.negate();
  } else {
    const sDot = d.dot(sceneAxis);
    if (Math.abs(sDot) < 1e-4) { if (d.dot(photoCamPos.clone().sub(h)) < 0) d.negate(); }
    else if (sDot < 0) d.negate();
  }
  const nOut = n.clone();
  if (nOut.dot(d) < 0) nOut.negate();
  const rh2 = rh * rh; let bRear = Infinity;
  for (let i = 0; i < vCount; i++) {
    const bi = i * 3, dx = verts[bi] - h.x, dy = verts[bi + 1] - h.y, dz = verts[bi + 2] - h.z;
    const pr = dx * nOut.x + dy * nOut.y + dz * nOut.z, rx = dx - pr * nOut.x, ry = dy - pr * nOut.y, rz = dz - pr * nOut.z;
    if (rx * rx + ry * ry + rz * rz < rh2 && pr < bRear) bRear = pr;
  }
  if (!Number.isFinite(bRear)) bRear = 0;
  let housingYaw = 0;
  if (hShape.isTowerLike && hShape.validHead) {
    const aAlign = hShape.a.clone(); if (aAlign.dot(d) < 0) aAlign.negate();
    housingYaw = Math.atan2(hShape.L.dot(new THREE.Vector3().crossVectors(aAlign, d)), aAlign.dot(d));
    const qH = new THREE.Quaternion().setFromAxisAngle(hShape.L, housingYaw);
    housing.position.sub(hShape.shaftPt).applyQuaternion(qH).add(hShape.shaftPt);
    housing.quaternion.premultiply(qH); housing.updateMatrixWorld(true);
    const cHeadNew = hShape.cHead.clone().sub(hShape.shaftPt).applyQuaternion(qH).add(hShape.shaftPt);
    const qAlign = new THREE.Quaternion().setFromUnitVectors(nOut, d);
    holder.position.sub(h).applyQuaternion(qAlign).add(h);
    holder.quaternion.premultiply(qAlign); holder.updateMatrixWorld(true);
    const targetH = cHeadNew.clone().addScaledVector(d, hShape.e - bRear - 0.1 * rh);
    holder.position.add(targetH.clone().sub(h)); holder.updateMatrixWorld(true);
    h.copy(targetH);
    sceneBox.expandByObject(housing); piecesBox.expandByObject(housing);
  }
  const pivot = new THREE.Group();
  pivot.name = p.name + '_pivot'; pivot.position.copy(h); pivot.quaternion.identity();
  (holder.parent || scene).add(pivot); pivot.updateMatrixWorld(true); pivot.attach(holder); pivot.updateMatrixWorld(true);
  const dLocal = d.clone().applyQuaternion(pivot.getWorldQuaternion(new THREE.Quaternion()).invert()).normalize();
  const q0 = pivot.quaternion.clone().multiply(new THREE.Quaternion().setFromAxisAngle(dLocal, rad(p.phase_deg || 0)));
  pivot.quaternion.copy(q0); pivot.updateMatrixWorld(true);
  return { pivot, q0, dLocal, h, d };
}

function arcArrayCount(aa) {
  if (!aa) return 1;
  const rows = Math.max(0, Math.floor(Number(aa.rows) || 0));
  const r0 = Number(aa.r0) || 0, rowSpacing = Number(aa.row_spacing) || 0;
  const a0 = rad(Number(aa.a0) || 0), a1 = rad(Number(aa.a1) || 0);
  const spacing = Math.max(1e-3, Number(aa.spacing) || 1);
  const aisles = Array.isArray(aa.aisles) ? aa.aisles : [];
  let total = 0;
  for (let i = 0; i < rows; i++) {
    const r = r0 + i * rowSpacing;
    if (r <= 0) continue;
    const n = Math.max(1, Math.floor((r * Math.abs(a1 - a0)) / spacing) + 1);
    for (let k = 0; k < n; k++) {
      const a = n === 1 ? 0.5 * (a0 + a1) : a0 + (a1 - a0) * (k / (n - 1));
      let skip = false;
      for (const ai of aisles) {
        const aaRad = rad(Number(ai.angle) || 0), w = Number(ai.width) || 0;
        let da = Math.abs(a - aaRad);
        if (da > Math.PI) da = Math.abs(da - Math.PI * 2);
        if (da * r < w * 0.5) { skip = true; break; }
      }
      if (!skip) total++;
    }
  }
  return total;
}

function buildArcStepGeometry(cx, cz, rIn, rOut, a0, a1, yTop, groundFn, tileM = 1.0) {
  const angMin = Math.min(a0, a1), angMax = Math.max(a0, a1), span = angMax - angMin;
  const segs = Math.max(1, Math.ceil(span / rad(2)));
  const invTile = 1 / Math.max(0.01, Number(tileM) || 1.0);
  const pos = [], uvs = [];
  const pushTri = (a, b, c, ua, ub, uc) => {
    pos.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
    uvs.push(ua[0], ua[1], ub[0], ub[1], uc[0], uc[1]);
  };
  const pts = [];
  for (let j = 0; j <= segs; j++) {
    const a = angMin + (span * j) / segs, ca = Math.cos(a), sa = Math.sin(a);
    const ix = cx + rIn * ca, iz = cz + rIn * sa, ox = cx + rOut * ca, oz = cz + rOut * sa;
    pts.push({
      it: [ix, yTop, iz], ot: [ox, yTop, oz],
      ib: [ix, Math.min(yTop - 0.01, groundFn(ix, iz) - 0.02), iz],
      ob: [ox, Math.min(yTop - 0.01, groundFn(ox, oz) - 0.02), oz],
      arcIn: rIn * a * invTile,
      arcOut: rOut * a * invTile,
    });
  }
  for (let j = 0; j < segs; j++) {
    const p0 = pts[j], p1 = pts[j + 1];
    // Horizontal tread: world XZ / tile_m
    const uIt0 = [p0.it[0] * invTile, p0.it[2] * invTile];
    const uIt1 = [p1.it[0] * invTile, p1.it[2] * invTile];
    const uOt0 = [p0.ot[0] * invTile, p0.ot[2] * invTile];
    const uOt1 = [p1.ot[0] * invTile, p1.ot[2] * invTile];
    pushTri(p0.it, p1.it, p0.ot, uIt0, uIt1, uOt0);
    pushTri(p1.it, p1.ot, p0.ot, uIt1, uOt1, uOt0);
    // Outer vertical riser: arc distance & Y / tile_m
    const uRo0 = [p0.arcOut, p0.ot[1] * invTile];
    const uRo1 = [p1.arcOut, p1.ot[1] * invTile];
    const uRb0 = [p0.arcOut, p0.ob[1] * invTile];
    const uRb1 = [p1.arcOut, p1.ob[1] * invTile];
    pushTri(p0.ot, p1.ot, p0.ob, uRo0, uRo1, uRb0);
    pushTri(p1.ot, p1.ob, p0.ob, uRo1, uRb1, uRb0);
    // Inner vertical riser: arc distance & Y / tile_m
    const uRi0 = [p0.arcIn, p0.it[1] * invTile];
    const uRi1 = [p1.arcIn, p1.it[1] * invTile];
    const uRbi0 = [p0.arcIn, p0.ib[1] * invTile];
    const uRbi1 = [p1.arcIn, p1.ib[1] * invTile];
    pushTri(p0.it, p0.ib, p1.it, uRi0, uRbi0, uRi1);
    pushTri(p0.ib, p1.ib, p1.it, uRbi0, uRbi1, uRi1);
  }
  // End caps: radial distance & Y / tile_m
  const uIn = rIn * invTile, uOut = rOut * invTile;
  const pS = pts[0];
  pushTri(pS.it, pS.ot, pS.ib, [uIn, pS.it[1] * invTile], [uOut, pS.ot[1] * invTile], [uIn, pS.ib[1] * invTile]);
  pushTri(pS.ot, pS.ob, pS.ib, [uOut, pS.ot[1] * invTile], [uOut, pS.ob[1] * invTile], [uIn, pS.ib[1] * invTile]);
  const pe = pts[segs];
  pushTri(pe.it, pe.ib, pe.ot, [uIn, pe.it[1] * invTile], [uIn, pe.ib[1] * invTile], [uOut, pe.ot[1] * invTile]);
  pushTri(pe.ib, pe.ob, pe.ot, [uIn, pe.ib[1] * invTile], [uOut, pe.ob[1] * invTile], [uOut, pe.ot[1] * invTile]);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.computeVertexNormals();
  return geo;
}

function computePieceScale(p, bb, kind, heightWhenNoScale = false) {
  const rawX = Math.max(1e-4, bb.max.x - bb.min.x);
  const rawY = Math.max(1e-4, bb.max.y - bb.min.y);
  const rawZ = Math.max(1e-4, bb.max.z - bb.min.z);
  if (Array.isArray(p.size_m) && p.size_m.length >= 3) {
    const sxSpec = (p.size_m[0] != null && Number.isFinite(Number(p.size_m[0]))) ? Number(p.size_m[0]) / rawX : null;
    const sySpec = (p.size_m[1] != null && Number.isFinite(Number(p.size_m[1])))
      ? Number(p.size_m[1]) / rawY
      : ((p.height_m != null && Number.isFinite(Number(p.height_m))) ? Number(p.height_m) / rawY : null);
    const szSpec = (p.size_m[2] != null && Number.isFinite(Number(p.size_m[2]))) ? Number(p.size_m[2]) / rawZ : null;
    const fallback = sySpec ?? sxSpec ?? szSpec ?? (typeof p.scale === 'number' ? Number(p.scale) : 1);
    return [sxSpec ?? fallback, sySpec ?? fallback, szSpec ?? fallback];
  }
  if (p.height_m != null && (kind === 'building' || kind === 'person' || (heightWhenNoScale && p.scale == null))) {
    const u = Number(p.height_m) / rawY;
    return [u, u, u];
  }
  const s = p.scale ?? 1;
  return Array.isArray(s) ? [Number(s[0]), Number(s[1]), Number(s[2])] : [Number(s), Number(s), Number(s)];
}

async function addArcArrayPiece(p, fileToUse) {
  const aa = p.arc_array;
  const cx = Number(aa.center?.[0] ?? 0), cz = Number(aa.center?.[1] ?? 0);
  const r0 = Number(aa.r0) || 0, rows = Math.max(0, Math.floor(Number(aa.rows) || 0));
  const rowSpacing = Number(aa.row_spacing) || 0, rowRise = Number(aa.row_rise) || 0;
  const a0 = rad(Number(aa.a0) || 0), a1 = rad(Number(aa.a1) || 0);
  const spacing = Math.max(1e-3, Number(aa.spacing) || 1);
  const aisles = Array.isArray(aa.aisles) ? aa.aisles : [];
  const faceOut = aa.face === 'out', yawOff = rad(Number(p.yaw_deg) || 0);
  const groundFn = (x, z) => (ROOM ? floorY(x, z) : (HAS_TERRAIN ? terrainY(x, z) : 0));
  const baseGroundY = groundFn(cx, cz) + Number(aa.base_y || 0);
  // warp: {offset:[dx,dz], a_full_deg, a_none_deg}: rows are not one circle; round the arc the row centre slides by `offset`
  // (full shift up to a_full_deg, none from a_none_deg on), so one side of the hall curves about a different point than the other.
  const wp = aa.warp || null, wA = wp ? rad(Number(wp.a_full_deg ?? 0)) : 0, wB = wp ? rad(Number(wp.a_none_deg ?? 90)) : 0;
  const warpS = (a) => { if (!wp) return 0; const t = Math.min(1, Math.max(0, (a - wA) / (wB - wA))); return 1 - t * t * (3 - 2 * t); };
  const warpGeo = (g) => { if (!wp) return g; const q = g.attributes.position;
    for (let k = 0; k < q.count; k++) { const s = warpS(Math.atan2(q.getZ(k) - cz, q.getX(k) - cx)); q.setX(k, q.getX(k) + s * wp.offset[0]); q.setZ(k, q.getZ(k) + s * wp.offset[1]); }
    q.needsUpdate = true; g.computeVertexNormals(); g.computeBoundingSphere(); g.computeBoundingBox(); return g; };

  const instances = [];
  const holder = new THREE.Group();
  holder.name = p.name || 'arc_array';
  const roomFmCfg = (ROOM && ROOM.floor_material && typeof ROOM.floor_material === 'object') ? ROOM.floor_material : null;
  let stepMatCfg = null;
  if (aa.step_material && typeof aa.step_material === 'object') {
    stepMatCfg = roomFmCfg ? { ...roomFmCfg, ...aa.step_material } : aa.step_material;
  } else if (roomFmCfg && roomFmCfg.texture) {
    stepMatCfg = roomFmCfg;
  }
  const stepTileM = stepMatCfg ? Math.max(0.01, Number(stepMatCfg.tile_m) || 1.5) : 1.0;
  let stepMat = null;
  if (rowRise > 0) {
    if (stepMatCfg && stepMatCfg.texture) {
      const sRough = stepMatCfg.roughness != null ? Math.min(1, Math.max(0.05, Number(stepMatCfg.roughness))) : 0.95;
      const sMetal = stepMatCfg.metalness != null ? Math.min(1, Math.max(0, Number(stepMatCfg.metalness))) : 0.0;
      const sNorm = stepMatCfg.normal_scale != null ? Number(stepMatCfg.normal_scale) : 0.6;
      const sMaps = await loadSurfacePbrMaps(stepMatCfg);
      const sCol = new THREE.Color(stepMatCfg.color || aa.step_color || '#2b2f3a');
      if (sMaps && sMaps.map && sMaps.meanLin) {
        const clampM = (v) => Math.min(4.0, Math.max(0.5, v));
        sCol.setRGB(
          sCol.r * clampM(1.0 / Math.max(1e-4, sMaps.meanLin[0])),
          sCol.g * clampM(1.0 / Math.max(1e-4, sMaps.meanLin[1])),
          sCol.b * clampM(1.0 / Math.max(1e-4, sMaps.meanLin[2]))
        );
      }
      stepMat = new THREE.MeshStandardMaterial({
        color: sCol,
        map: (sMaps && sMaps.map) || null,
        normalMap: (sMaps && sMaps.normalMap) || null,
        normalScale: new THREE.Vector2(sNorm, sNorm),
        roughnessMap: (sMaps && sMaps.roughnessMap) || null,
        roughness: sRough,
        metalness: sMetal,
      });
    } else {
      stepMat = new THREE.MeshStandardMaterial({ color: aa.step_color || '#2b2f3a', roughness: 0.9, metalness: 0 });
    }
  }

  const backArcR = (ROOM && ROOM.back_arc && typeof ROOM.back_arc === 'object' && Number(ROOM.back_arc.radius) > 0)
    ? Number(ROOM.back_arc.radius)
    : null;
  const explicitOuterR = (aa.outer_radius != null && Number.isFinite(Number(aa.outer_radius)))
    ? Number(aa.outer_radius)
    : null;

  for (let i = 0; i < rows; i++) {
    const r = r0 + i * rowSpacing;
    if (r <= 0) continue;
    const yTop = baseGroundY + i * rowRise;
    if (rowRise > 0 && (i >= 1 || Number(aa.base_y) > 0)) {
      const rIn = Math.max(0.01, r - rowSpacing * 0.5);
      let rOut = Math.max(rIn + 0.01, r + rowSpacing * 0.5);
      if (i === rows - 1 && !aa.back_tier) {
        if (explicitOuterR != null && explicitOuterR > rOut) {
          rOut = (backArcR != null && Math.abs(explicitOuterR - backArcR) < 0.02) ? (backArcR + 0.02) : explicitOuterR;
        } else if (explicitOuterR == null && backArcR != null && backArcR > rOut) {
          rOut = backArcR + 0.02;
        }
      }
      const sMesh = new THREE.Mesh(warpGeo(buildArcStepGeometry(cx, cz, rIn, rOut, a0, a1, yTop, groundFn, stepTileM)), stepMat);
      sMesh.receiveShadow = true; sMesh.castShadow = true;
      holder.add(sMesh);
    }
    if (i === 0) camSeatBowls.push({ warp: wp ? { ox: wp.offset[0], oz: wp.offset[1], s: warpS } : null, keep: aa.keep_inside || null, cx, cz, r0, rows, sp: rowSpacing || 0.8, rise: rowRise, y0: baseGroundY, a0: Math.min(a0, a1), a1: Math.max(a0, a1), aisles: aisles.map((ai) => ({ a: rad(Number(ai.angle) || 0), w: Number(ai.width) || 0 })) });
    camSeatRings.push({ warp: wp ? { ox: wp.offset[0], oz: wp.offset[1], s: warpS } : null, keep: aa.keep_inside || null, cx, cz, r, y: baseGroundY + i * rowRise, h: 1.0, half: 0.26, a0: Math.min(a0, a1), a1: Math.max(a0, a1), aisles: aisles.map((ai) => ({ a: rad(Number(ai.angle) || 0), w: Number(ai.width) || 0 })) });
    // walk the row as it really lies (a warp stretches and squeezes it) so seats keep one spacing everywhere
    const NS = 480, rowPts = []; let rowLen = 0;
    for (let q = 0; q <= NS; q++) { const aq = a0 + (a1 - a0) * q / NS, wq = warpS(aq), xq = cx + r * Math.cos(aq) + (wp ? wq * wp.offset[0] : 0), zq = cz + r * Math.sin(aq) + (wp ? wq * wp.offset[1] : 0);
      if (q) rowLen += Math.hypot(xq - rowPts[q - 1].x, zq - rowPts[q - 1].z); rowPts.push({ a: aq, x: xq, z: zq, l: rowLen }); }
    const rowK = Number((aa.row_scale || {})[i] ?? 1), n = Math.max(1, Math.floor(rowLen / (spacing * rowK)) + 1); let seg = 1; // row_scale: {row: k}: one row of larger seats (the row right in front of the camera)
    for (let k = 0; k < n; k++) {
      const tl = n === 1 ? rowLen * 0.5 : rowLen * (k / (n - 1));
      while (seg < NS && rowPts[seg].l < tl) seg++;
      const pA = rowPts[seg - 1], pB = rowPts[seg], fq = pB.l > pA.l ? (tl - pA.l) / (pB.l - pA.l) : 0, a = pA.a + (pB.a - pA.a) * fq;
      let skip = false;
      // aisles are straight lanes in the room: a seat is left out when any part of it would stand in the lane
      { const sx0 = pA.x + (pB.x - pA.x) * fq, sz0 = pA.z + (pB.z - pA.z) * fq;
        for (const ai of aisles) {
          const aaRad = rad(Number(ai.angle) || 0), w = Number(ai.width) || 0, wa = warpS(aaRad), ox = cx + (wp ? wa * wp.offset[0] : 0), oz = cz + (wp ? wa * wp.offset[1] : 0);
          const dxA = sx0 - ox, dzA = sz0 - oz, along = dxA * Math.cos(aaRad) + dzA * Math.sin(aaRad), perp = Math.abs(-dxA * Math.sin(aaRad) + dzA * Math.cos(aaRad));
          if (along > 0 && perp < w * 0.5 + Number(aa.aisle_clear_m ?? 0.2)) { skip = true; break; }
        } }
      // inner_a0_deg: rows other than the last start later round the arc (the camera-side block has only its back row)
      if (aa.inner_a0_deg != null && i < Number(aa.inner_rows ?? rows - 1) && a < rad(Number(aa.inner_a0_deg))) skip = true;
      // clear: [{pos:[x,z], radius}] leaves out seats near a spot (where the photographer stood)
      const ca = Math.cos(a), sa = Math.sin(a), ws = warpS(a), px = cx + r * ca + (wp ? ws * wp.offset[0] : 0), pz = cz + r * sa + (wp ? ws * wp.offset[1] : 0);
      // keep_inside: {center:[x,z], radius}: rows are cut where they would run into the wall
      if (!skip && aa.keep_inside && Math.hypot(px - aa.keep_inside.center[0], pz - aa.keep_inside.center[1]) > Number(aa.keep_inside.radius)) skip = true;
      if (!skip && Array.isArray(aa.clear)) for (const cl of aa.clear) if ((cl.row == null || Number(cl.row) === i) && Math.hypot(px - cl.pos[0], pz - cl.pos[1]) < Number(cl.radius || 1)) { skip = true; break; }
      if (skip) continue;
      let fx = faceOut ? ca : -ca, fz = faceOut ? sa : -sa;
      // face_point: [x,z]: seats turn toward this spot (the lectern) instead of their row's centre; with a warp, only on the unwarped side
      if (Array.isArray(aa.face_point)) { const w = 1 - ws, tx = aa.face_point[0] - px, tz = aa.face_point[1] - pz, tl = Math.hypot(tx, tz) || 1;
        fx = fx * (1 - w) + (tx / tl) * w; fz = fz * (1 - w) + (tz / tl) * w; }
      instances.push({ x: px, y: yTop, z: pz, yaw: Math.atan2(fx, fz) + yawOff, row: i, s: rowK });
    }
  }

  // back_tier: {rise}: the walkway behind the last row is one more step up, out to the wall
  if (aa.back_tier && rowRise > 0) {
    const rIn = r0 + (rows - 1) * rowSpacing + rowSpacing * 0.5, rOut = (explicitOuterR ?? backArcR ?? (rIn + 1.5)) + 0.02;
    const bMesh = new THREE.Mesh(warpGeo(buildArcStepGeometry(cx, cz, rIn, rOut, a0, a1, baseGroundY + (rows - 1) * rowRise + Number(aa.back_tier.rise ?? 0.2), groundFn, stepTileM)), stepMat);
    bMesh.receiveShadow = true; bMesh.castShadow = true; holder.add(bMesh);
  }
  // aisle_stairs: {carpet_color, nosing_color}: carpeted aisle with one extra step between rows and metal nosing strips on every step edge
  if (aa.aisle_stairs && rowRise > 0 && aisles.length) {
    const st = aa.aisle_stairs, cTile = Number(st.material?.tile_m ?? 0.6);
    const cMaps = st.material && st.material.texture ? await loadSurfacePbrMaps(st.material) : null, cTex = {};
    if (cMaps) for (const k of ['map', 'normalMap', 'roughnessMap']) if (cMaps[k]) { cTex[k] = cMaps[k].clone(); cTex[k].needsUpdate = true; }
    const carpetMat = new THREE.MeshStandardMaterial({ color: st.carpet_color || '#3b4156', roughness: 0.97, metalness: 0, ...cTex });
    const noseMat = new THREE.MeshStandardMaterial({ color: st.nosing_color || '#c9ccd0', roughness: 0.38, metalness: 0.85 });
    const addStairBox = (mat, w, h, dpt, rc, y, ang) => { const g = new THREE.BoxGeometry(w, h, dpt), uv = g.attributes.uv;
      for (let k = 0; k < uv.count; k++) uv.setXY(k, uv.getX(k) * w / cTile, uv.getY(k) * Math.max(dpt, h) / cTile);
      const m = new THREE.Mesh(g, mat);
      m.position.set(cx + rc * Math.cos(ang) + (wp ? warpS(ang) * wp.offset[0] : 0), y, cz + rc * Math.sin(ang) + (wp ? warpS(ang) * wp.offset[1] : 0)); m.rotation.y = Math.PI / 2 - ang; m.castShadow = true; m.receiveShadow = true; holder.add(m); };
    // every step is built on the tiers' real edges inside the lane (a warp skews them), so step and tier never cut through each other;
    // metal nosing runs along the front edge and both side edges of each tread
    const laneStrip = (mat, ang, w, rA, rB, u0, u1, yTop, h) => {
      const ca = Math.cos(ang), sa = Math.sin(ang), wa = warpS(ang), ox = cx + (wp ? wa * wp.offset[0] : 0), oz = cz + (wp ? wa * wp.offset[1] : 0);
      const pt = (r, u) => { let a = ang + u / r, x = 0, z = 0; for (let it = 0; it < 5; it++) { const ws = warpS(a); x = cx + r * Math.cos(a) + (wp ? ws * wp.offset[0] : 0); z = cz + r * Math.sin(a) + (wp ? ws * wp.offset[1] : 0); const perp = -(x - ox) * sa + (z - oz) * ca; a += (u - perp) / r; } return [x, z]; };
      const P = [], U = [], nU = 8;
      const quad = (A, B, C, Dd, hint, uvs) => { const e1 = [B[0] - A[0], B[1] - A[1], B[2] - A[2]], e2 = [C[0] - A[0], C[1] - A[1], C[2] - A[2]];
        const nx = e1[1] * e2[2] - e1[2] * e2[1], ny = e1[2] * e2[0] - e1[0] * e2[2], nz = e1[0] * e2[1] - e1[1] * e2[0], ok = nx * hint[0] + ny * hint[1] + nz * hint[2] >= 0;
        const order = ok ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2], V = [A, B, C, Dd]; for (const k of order) { P.push(...V[k]); U.push(...uvs[k]); } };
      for (let k = 0; k < nU; k++) { const ua = u0 + (u1 - u0) * k / nU, ub = u0 + (u1 - u0) * (k + 1) / nU, a1 = pt(rA, ua), b1 = pt(rA, ub), a2 = pt(rB, ua), b2 = pt(rB, ub);
        quad([a1[0], yTop, a1[1]], [b1[0], yTop, b1[1]], [b2[0], yTop, b2[1]], [a2[0], yTop, a2[1]], [0, 1, 0], [[ua / cTile, rA / cTile], [ub / cTile, rA / cTile], [ub / cTile, rB / cTile], [ua / cTile, rB / cTile]]);
        if (h > 0) quad([a1[0], yTop, a1[1]], [b1[0], yTop, b1[1]], [b1[0], yTop - h, b1[1]], [a1[0], yTop - h, a1[1]], [-ca, 0, -sa], [[ua / cTile, 0], [ub / cTile, 0], [ub / cTile, h / cTile], [ua / cTile, h / cTile]]); }
      if (h > 0) for (const [u, sg] of [[u0, -1], [u1, 1]]) { const a1 = pt(rA, u), a2 = pt(rB, u);
        quad([a1[0], yTop, a1[1]], [a2[0], yTop, a2[1]], [a2[0], yTop - h, a2[1]], [a1[0], yTop - h, a1[1]], [-sa * sg, 0, ca * sg], [[rA / cTile, 0], [rB / cTile, 0], [rB / cTile, h / cTile], [rA / cTile, h / cTile]]); }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(U, 2)); g.computeVertexNormals();
      const m = new THREE.Mesh(g, mat); m.castShadow = true; m.receiveShadow = true; holder.add(m);
    };
    const tread = (ang, w, rA, rB, yTop, h) => { const nw = Number(st.nosing_width_m ?? 0.03), nt = 0.012;
      laneStrip(carpetMat, ang, w, rA, rB, -w / 2, w / 2, yTop, h);
      laneStrip(noseMat, ang, w, rA - 0.003, rA + nw, -w / 2 - 0.003, w / 2 + 0.003, yTop + 0.004, nt);
      if (st.side_nosing !== false) for (const sg of [-1, 1]) laneStrip(noseMat, ang, w, rA + nw, rB, sg > 0 ? w / 2 - nw : -w / 2 - 0.003, sg > 0 ? w / 2 + 0.003 : -w / 2 + nw, yTop + 0.004, nt); };
    for (const ai of aisles) {
      const ang = rad(Number(ai.angle) || 0), w = Number(ai.width) || 1;
      for (let i = (Number(aa.base_y) > 0 ? 0 : 1); i < rows; i++) {
        const r = r0 + i * rowSpacing, rIn = r - rowSpacing * 0.5, rOut = r + rowSpacing * 0.5 + (i === rows - 1 ? Number(st.top_landing_m ?? 0.6) : 0), yT = baseGroundY + i * rowRise, yPrev = i === 0 ? baseGroundY - Number(aa.base_y) : yT - rowRise;
        const td = Math.min(0.36, rowSpacing * 0.42), h2 = (yT - yPrev) / 2;
        tread(ang, w, rIn, rOut, yT + 0.008, h2 + 0.008);
        tread(ang, w, rIn - td, rIn, yPrev + h2, h2);
      }
    }
  }

  // seat_model: {type:'tip_up', folded, scale, wood:{texture,color,tile_m}, fabric:{texture,color,tile_m}, metal_color}
  // A parametric tip-up auditorium seat built from clean panels (wood shell, upholstered pads, steel standards, armrests), instanced over the rows.
  if (instances.length && aa.seat_model) {
    const sm = aa.seat_model, meshSeat = sm.type === 'mesh', sc = meshSeat ? spacing / 0.524 : Number(sm.scale ?? 1), folded = sm.folded !== false;
    const mergeGeos = (list) => {
      const P = [], N = [], U = [], I = []; let off = 0;
      for (const g of list) {
        const gp = g.attributes.position, gn = g.attributes.normal, gu = g.attributes.uv;
        for (let i = 0; i < gp.count; i++) { P.push(gp.getX(i), gp.getY(i), gp.getZ(i)); N.push(gn.getX(i), gn.getY(i), gn.getZ(i)); U.push(gu ? gu.getX(i) : 0, gu ? gu.getY(i) : 0); }
        if (g.index) for (let i = 0; i < g.index.count; i++) I.push(g.index.getX(i) + off); else for (let i = 0; i < gp.count; i++) I.push(i + off);
        off += gp.count;
      }
      const out = new THREE.BufferGeometry();
      out.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); out.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3));
      out.setAttribute('uv', new THREE.Float32BufferAttribute(U, 2)); out.setIndex(I); return out;
    };
    // curved panel: width w (x), height h (y from 0), thickness t (z), bowed by `curve` at the side edges, rounded top / bottom corners
    const slab = (w, h, t, curve, rTop, rBot, tile) => {
      const rowsY = [];
      for (let k = 0; k <= 4; k++) { const th = (k / 4) * Math.PI / 2; rowsY.push([rBot * (1 - Math.cos(th)), w / 2 - rBot + rBot * Math.sin(th)]); }
      for (let k = 1; k <= 3; k++) rowsY.push([rBot + (h - rBot - rTop) * k / 4, w / 2]);
      for (let k = 0; k <= 5; k++) { const th = (1 - k / 5) * Math.PI / 2; rowsY.push([h - rTop * (1 - Math.cos(th)), w / 2 - rTop + rTop * Math.sin(th)]); }
      const nx = 12, ny = rowsY.length - 1, zOf = (x) => curve * Math.pow(x / (w / 2), 2);
      const face = (sign) => {
        const P = [], U = [], I = [];
        for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) { const x = (-1 + 2 * i / nx) * rowsY[j][1], y = rowsY[j][0]; P.push(x, y, zOf(x) + sign * t / 2); U.push(y / tile, x / tile); }
        for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const a = j * (nx + 1) + i, b = a + 1, c = a + nx + 2, d = a + nx + 1; if (sign > 0) I.push(a, b, c, a, c, d); else I.push(a, c, b, a, d, c); }
        const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(U, 2)); g.setIndex(I); g.computeVertexNormals(); return g;
      };
      // rim: walk the outline counter-clockwise (seen from +z)
      const ring = [];
      for (let i = 0; i <= nx; i++) ring.push([(-1 + 2 * i / nx) * rowsY[0][1], rowsY[0][0]]);
      for (let j = 1; j <= ny; j++) ring.push([rowsY[j][1], rowsY[j][0]]);
      for (let i = nx - 1; i >= 0; i--) ring.push([(-1 + 2 * i / nx) * rowsY[ny][1], rowsY[ny][0]]);
      for (let j = ny - 1; j >= 1; j--) ring.push([-rowsY[j][1], rowsY[j][0]]);
      const RP = [], RU = [], RI = [];
      ring.forEach(([x, y], k) => { RP.push(x, y, zOf(x) + t / 2, x, y, zOf(x) - t / 2); RU.push(k * 0.02 / tile, 0, k * 0.02 / tile, t / tile); });
      for (let k = 0; k < ring.length; k++) { const a = k * 2, b = ((k + 1) % ring.length) * 2; RI.push(a, a + 1, b + 1, a, b + 1, b); }
      const rim = new THREE.BufferGeometry(); rim.setAttribute('position', new THREE.Float32BufferAttribute(RP, 3)); rim.setAttribute('uv', new THREE.Float32BufferAttribute(RU, 2)); rim.setIndex(RI); rim.computeVertexNormals();
      return mergeGeos([face(1), face(-1), rim]);
    };
    const M = (...ms) => ms.reduce((acc, m) => acc.multiply(m), new THREE.Matrix4());
    const T = (x, y, z) => new THREE.Matrix4().makeTranslation(x, y, z), RX = (deg) => new THREE.Matrix4().makeRotationX(rad(deg));
    const box = (w, h, d, x, y, z, rx = 0) => { const g = new THREE.BoxGeometry(w, h, d); g.applyMatrix4(M(T(x, y, z), RX(rx))); return g; };
    const wTile = Number(sm.wood?.tile_m ?? 0.5), fTile = Number(sm.fabric?.tile_m ?? 0.16);
    const RY = (deg) => new THREE.Matrix4().makeRotationY(rad(deg));
    const backTilt = -9, panTilt = folded ? -10 : -84, panBase = folded ? T(0, 0.27, 0.035) : T(0, 0.43, 0.30);
    const wood = [], fabric = [], metal = [];
    const RZ = (deg) => new THREE.Matrix4().makeRotationZ(rad(deg));
    // backrest: a thin bent-wood shell with an arched top; the upholstered pad sits inside it and leaves a narrow wooden rim showing
    const backM = M(T(0, 0.36, -0.17), RX(backTilt));
    wood.push(slab(0.50, 0.80, 0.014, 0.07, 0.21, 0.03, wTile).applyMatrix4(M(T(0, 0.155, -0.136), RX(backTilt))));
    fabric.push(slab(0.455, 0.58, 0.055, 0.07, 0.195, 0.04, fTile).applyMatrix4(M(backM.clone(), T(0, 0.012, 0.026))));
    // seat: a thick cushion upholstered all round, tipped up against the back when nobody sits
    fabric.push(slab(0.45, 0.43, Number(sm.pan_thick ?? 0.11), -0.012, 0.075, 0.05, fTile).applyMatrix4(M(panBase.clone(), RX(panTilt))));
    for (const sx of (sm.loose ? [] : [-1, 1])) {
      const x = sx * 0.262;
      // standard between seats: an upright wooden panel with rounded top corners, the seat's pivot bolt near its top front, a flat armrest on top and a steel foot
      wood.push(slab(Number(sm.side_w ?? 0.29), Number(sm.side_h ?? 0.44), 0.03, 0, 0.095, 0.035, wTile).applyMatrix4(M(T(x, 0.20, 0.03), RX(-5), RY(90))));
      wood.push(slab(0.062, 0.31, 0.028, 0, 0.03, 0.012, wTile).applyMatrix4(M(T(x, 0.652, -0.11), RX(87))));
      metal.push(box(0.045, 0.21, 0.075, x, 0.105, 0.01));
      metal.push(box(0.085, 0.012, 0.20, x, 0.006, 0.02));
      const piv = new THREE.CylinderGeometry(0.02, 0.02, 0.037, 18); piv.applyMatrix4(M(T(x, 0.52, 0.085), RZ(90))); metal.push(piv);
    }
    if (sm.loose) for (const sx of [-1, 1]) for (const sz of [-1, 1]) metal.push(box(0.022, 0.44, 0.022, sx * 0.21, 0.22, sz * 0.17 + 0.05));
    const texSet = async (cfg, nScale) => {
      const mp = cfg && cfg.texture ? await loadSurfacePbrMaps(cfg) : null, out = {};
      if (mp) for (const k of ['map', 'normalMap', 'roughnessMap']) if (mp[k]) { out[k] = mp[k].clone(); out[k].needsUpdate = true; }
      if (out.normalMap) out.normalScale = new THREE.Vector2(nScale, nScale);
      // grain < 1 fades the colour texture toward its own average (a calm veneer instead of bold figure)
      const gr = Number(cfg?.grain ?? 1);
      if (out.map && gr < 0.999 && out.map.image) {
        const im = out.map.image, cv = document.createElement('canvas'); cv.width = Math.min(1024, im.width); cv.height = Math.min(1024, im.height);
        const c2 = cv.getContext('2d'); c2.drawImage(im, 0, 0, 1, 1); const px = c2.getImageData(0, 0, 1, 1).data;
        c2.fillStyle = `rgb(${px[0]},${px[1]},${px[2]})`; c2.fillRect(0, 0, cv.width, cv.height); c2.globalAlpha = gr; c2.drawImage(im, 0, 0, cv.width, cv.height);
        const ct = new THREE.CanvasTexture(cv); ct.colorSpace = THREE.SRGBColorSpace; ct.wrapS = ct.wrapT = THREE.RepeatWrapping; ct.anisotropy = out.map.anisotropy; out.map = ct;
      }
      return out;
    };
    const woodMat = new THREE.MeshStandardMaterial({ color: new THREE.Color(sm.wood?.color || '#e2c08f').multiplyScalar(Number(sm.wood?.brightness ?? 1)), roughness: Number(sm.wood?.roughness ?? 0.55), metalness: 0.0, ...(await texSet(sm.wood, Number(sm.wood?.normal_scale ?? 0.15))) });
    const fabMat = new THREE.MeshPhysicalMaterial({ sheen: Number(sm.fabric?.sheen ?? 0.5), sheenRoughness: 0.55, sheenColor: new THREE.Color(sm.fabric?.sheen_color || '#8fa6e8'), color: new THREE.Color(sm.fabric?.color || '#3558c8').multiplyScalar(Number(sm.fabric?.brightness ?? 1)), roughness: Number(sm.fabric?.roughness ?? 0.95), metalness: 0.0, ...(await texSet(sm.fabric, Number(sm.fabric?.normal_scale ?? 0.7))) });
    // woven cloth: threads drawn in the shader (fading out before they would shimmer) plus a soft melange that still reads from across the room
    fabMat.onBeforeCompile = (sh) => {
      sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vFabP;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvFabP = position;');
      sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vFabP;\nfloat fabH(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }\nfloat fabN(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(fabH(i), fabH(i + vec2(1.0, 0.0)), f.x), mix(fabH(i + vec2(0.0, 1.0)), fabH(i + vec2(1.0, 1.0)), f.x), f.y); }')
        .replace('#include <map_fragment>', `#include <map_fragment>
        { vec2 q = vec2(vFabP.x + vFabP.z * 0.71, vFabP.y - vFabP.z * 0.71) / ${Number(sm.fabric?.thread_m ?? 0.0032).toFixed(5)};
          float chk = mod(floor(q.x) + floor(q.y), 2.0);
          float th = mix(0.5 + 0.5 * sin(q.x * 6.2832), 0.5 + 0.5 * sin(q.y * 6.2832), chk);
          float fade = clamp(1.0 - max(fwidth(q.x), fwidth(q.y)) * 1.1, 0.0, 1.0);
          float mel = fabN(q * 0.11) * 0.6 + fabN(q * 0.031) * 0.4;
          diffuseColor.rgb *= 1.0 + fade * (th - 0.55) * ${Number(sm.fabric?.weave ?? 0.55).toFixed(3)} + (mel - 0.5) * ${Number(sm.fabric?.melange ?? 0.3).toFixed(3)}; }`);
    };
    const metMat = new THREE.MeshStandardMaterial({ color: sm.metal_color || '#1b1c20', roughness: 0.5, metalness: 0.55 });
    const seatGroup = new THREE.Group(), m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), v = new THREE.Vector3(), vs = new THREE.Vector3(sc, sc, sc), vsI = new THREE.Vector3();
    // run ends: a seat with no neighbour on one side (beside an aisle or at the end of a row); sgn = which local side is open
    const runEnds = []; { const gapMax0 = spacing * 1.6;
      instances.forEach((it, j) => { for (const dj of [-1, 1]) { const o = instances[j + dj]; if (o && o.row === it.row && Math.hypot(o.x - it.x, o.z - it.z) < gapMax0 * (it.s || 1)) continue;
          const nb = instances[j - dj]; if (!nb || nb.row !== it.row) continue; const lx = Math.cos(it.yaw), lz = -Math.sin(it.yaw), sgn = ((it.x - nb.x) * lx + (it.z - nb.z) * lz) > 0 ? 1 : -1; runEnds.push({ it, sgn }); } }); }
    // type:'mesh': the seat is a generated mesh (the piece's file). It is cut into body / left panel / right panel so neighbours share one side panel:
    // every seat carries its body and left panel, only the seat at the open end of a run adds the right one. The baked texture stays as the colour of the wood and
    // steel and as a mask: wherever it is blue the shader draws the woven cloth instead (fabric colour, threads, melange, sheen), so baked scratches never show.
    if (meshSeat) {
      const src = await loadGLB(sm.file || p.file); src.updateMatrixWorld(true);
      const yawM = new THREE.Matrix4().makeRotationY(rad(Number(sm.yaw_deg || 0))); let tex = null; const gs = [];
      src.traverse((o) => { if (!o.isMesh) return; const g = o.geometry.index ? o.geometry.toNonIndexed() : o.geometry.clone(); if (!g.attributes.normal) g.computeVertexNormals(); g.applyMatrix4(yawM.clone().multiply(o.matrixWorld)); gs.push(g); if (o.material && o.material.map) tex = o.material.map; });
      const bb = new THREE.Box3(); for (const g of gs) { g.computeBoundingBox(); bb.union(g.boundingBox); }
      const cx = (bb.min.x + bb.max.x) / 2, cz = (bb.min.z + bb.max.z) / 2, halfW = (bb.max.x - bb.min.x) / 2;
      const cut = Number(sm.panel_cut ?? 0.775) * halfW, k = spacing / (2 * Number(sm.panel_center ?? 0.915) * halfW), zOff = Number(sm.z_offset ?? 0);
      const parts = { body: [[], [], []], L: [[], [], []], R: [[], [], []] }; let armTop = bb.min.y;
      for (const g of gs) { const gp = g.attributes.position; for (let i = 0; i < gp.count; i++) if (Math.abs(gp.getX(i) - cx) > 0.95 * halfW) armTop = Math.max(armTop, gp.getY(i)); } armTop += 0.01 * (bb.max.y - bb.min.y);
      for (const g of gs) { const gp = g.attributes.position, gn = g.attributes.normal, gu = g.attributes.uv;
        for (let i = 0; i < gp.count; i += 3) { const xc = (gp.getX(i) + gp.getX(i + 1) + gp.getX(i + 2)) / 3 - cx, low = Math.max(gp.getY(i), gp.getY(i + 1), gp.getY(i + 2)) <= armTop, t = parts[low && xc > cut ? 'R' : low && xc < -cut ? 'L' : 'body'];
          for (let q2 = i; q2 < i + 3; q2++) { t[0].push((gp.getX(q2) - cx) * k, (gp.getY(q2) - bb.min.y) * k, (gp.getZ(q2) - cz) * k + zOff); t[1].push(gn.getX(q2), gn.getY(q2), gn.getZ(q2)); t[2].push(gu ? gu.getX(q2) : 0, gu ? gu.getY(q2) : 0); } } }
      const fc = new THREE.Color(sm.fabric?.mesh_color || '#2a50b4'), wc = new THREE.Color(sm.wood?.mesh_tint || '#ffffff'); // mesh_color: cloth colour; mesh_tint: multiplies the baked wood colour
      const v3 = (c) => `vec3(${c.r.toFixed(4)}, ${c.g.toFixed(4)}, ${c.b.toFixed(4)})`;
      const mkSeatMat = (tex) => { const mm = new THREE.MeshPhysicalMaterial({ map: tex, color: '#ffffff', roughness: 1, metalness: 0, sheen: Number(sm.fabric?.sheen ?? 0.5), sheenRoughness: 0.55, sheenColor: new THREE.Color(sm.fabric?.sheen_color || '#8fa6e8') });
      mm.onBeforeCompile = (sh) => {
        sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vFabP;\nvarying float vBackK;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvFabP = position; vBackK = 1.0 - smoothstep(-0.5, -0.15, normal.z);');
        sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vFabP;\nvarying float vBackK;\nfloat seatFab = 0.0, seatMet = 0.0;\nfloat fabH(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }\nfloat fabN(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(fabH(i), fabH(i + vec2(1.0, 0.0)), f.x), mix(fabH(i + vec2(0.0, 1.0)), fabH(i + vec2(1.0, 1.0)), f.x), f.y); }')
          .replace('#include <map_fragment>', `#include <map_fragment>
          { vec3 c = diffuseColor.rgb; float mx = max(c.r, max(c.g, c.b)), mn = min(c.r, min(c.g, c.b));
            seatFab = smoothstep(0.015, 0.06, c.b - max(c.r, c.g));
            seatMet = (1.0 - seatFab) * (1.0 - smoothstep(0.03, 0.09, mx - mn)) * smoothstep(0.10, 0.22, mx);
            vec2 q = vec2(vFabP.x + vFabP.z * 0.71, vFabP.y - vFabP.z * 0.71) / ${Number(sm.fabric?.thread_m ?? 0.0032).toFixed(5)};
            float chk = mod(floor(q.x) + floor(q.y), 2.0);
            float th = mix(0.5 + 0.5 * sin(q.x * 6.2832), 0.5 + 0.5 * sin(q.y * 6.2832), chk);
            float fade = clamp(1.0 - max(fwidth(q.x), fwidth(q.y)) * 1.1, 0.0, 1.0);
            float mel = fabN(q * 0.11) * 0.6 + fabN(q * 0.031) * 0.4;
            vec3 fab = ${v3(fc)} * (1.0 + fade * (th - 0.55) * ${Number(sm.fabric?.weave ?? 0.55).toFixed(3)} + (mel - 0.5) * ${Number(sm.fabric?.melange ?? 0.3).toFixed(3)});
            // the rear of the back shell is plain wood: cloth that the bake smeared over its edge is painted out
            vec3 wd = mix(c, vec3(0.66, 0.40, 0.18), seatFab * vBackK); seatFab *= 1.0 - vBackK;
            diffuseColor.rgb = mix(wd * mix(${v3(wc)}, vec3(1.0), seatMet), fab, seatFab); }`)
          .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>\n roughnessFactor = mix(mix(${Number(sm.wood?.roughness ?? 0.6).toFixed(3)}, 0.45, seatMet), 0.97, seatFab);`)
          .replace('#include <metalnessmap_fragment>', '#include <metalnessmap_fragment>\n metalnessFactor = seatMet * 0.55;')
          .replace('#include <lights_physical_fragment>', '#include <lights_physical_fragment>\n#ifdef USE_SHEEN\n material.sheenColor *= seatFab;\n#endif');
      }; return mm; };
      const mm = mkSeatMat(tex);
      // tablet_file: a second generated mesh of the same chair carrying a folded writing tablet on one side. Only what lies outside the side panel
      // (the tablet and its arm) is taken from it and hung on the open side of every run-end seat, mirrored for the other side.
      if (sm.tablet_file) {
        const src2 = await loadGLB(sm.tablet_file); src2.updateMatrixWorld(true); let tex2 = null; const g2 = [];
        src2.traverse((o) => { if (!o.isMesh) return; const g = o.geometry.index ? o.geometry.toNonIndexed() : o.geometry.clone(); if (!g.attributes.normal) g.computeVertexNormals(); g.applyMatrix4(yawM.clone().multiply(o.matrixWorld)); g2.push(g); if (o.material && o.material.map) tex2 = o.material.map; });
        const b2 = new THREE.Box3(); for (const g of g2) { g.computeBoundingBox(); b2.union(g.boundingBox); }
        const H2 = b2.max.y - b2.min.y, kT = k * (bb.max.y - bb.min.y) / H2; let sx = 0, n = 0;
        for (const g of g2) { const gp = g.attributes.position; for (let i = 0; i < gp.count; i++) if (gp.getY(i) - b2.min.y > 0.72 * H2) { sx += gp.getX(i); n++; } }
        const xc2 = sx / Math.max(1, n), sideT = (xc2 - b2.min.x) > (b2.max.x - xc2) ? -1 : 1, lim = halfW * k * Number(sm.tablet_from ?? 1.0), cz2 = (b2.min.z + b2.max.z) / 2;
        const TP = [[], [], []];
        for (const g of g2) { const gp = g.attributes.position, gn = g.attributes.normal, gu = g.attributes.uv;
          for (let i = 0; i < gp.count; i += 3) { const xm = Math.min(...[0, 1, 2].map((d) => sideT * (gp.getX(i + d) - xc2) * kT)); if (xm < lim) continue;
            for (let q2 = i; q2 < i + 3; q2++) { TP[0].push((gp.getX(q2) - xc2) * kT, (gp.getY(q2) - b2.min.y) * kT, (gp.getZ(q2) - cz2) * kT + zOff + Number(sm.tablet_z ?? 0)); TP[1].push(gn.getX(q2), gn.getY(q2), gn.getZ(q2)); TP[2].push(gu ? gu.getX(q2) : 0, gu ? gu.getY(q2) : 0); } } }
        // tablet_tilt_deg / tablet_pitch_deg: the stowed tablet hangs from its top edge, swung out from the panel and tipped forward
        if (TP[0].length) { let yT = -1e9, zs = 0; for (let i = 0; i < TP[0].length; i += 3) { yT = Math.max(yT, TP[0][i + 1]); zs += TP[0][i + 2]; }
          const piv = new THREE.Vector3(sideT * lim, yT, zs / (TP[0].length / 3)), rm = new THREE.Matrix4().makeRotationX(rad(Number(sm.tablet_pitch_deg ?? 0))).multiply(new THREE.Matrix4().makeRotationZ(sideT * rad(Number(sm.tablet_tilt_deg ?? 0)))), tv = new THREE.Vector3();
          for (let i = 0; i < TP[0].length; i += 3) { tv.set(TP[0][i], TP[0][i + 1], TP[0][i + 2]).sub(piv).applyMatrix4(rm).add(piv); TP[0][i] = tv.x; TP[0][i + 1] = tv.y; TP[0][i + 2] = tv.z; tv.set(TP[1][i], TP[1][i + 1], TP[1][i + 2]).applyMatrix4(rm); TP[1][i] = tv.x; TP[1][i + 1] = tv.y; TP[1][i + 2] = tv.z; } }
        if (TP[0].length) { const mt = mkSeatMat(tex2); mt.side = THREE.DoubleSide;
          for (const sg of [1, -1]) { const list = runEnds.filter((e) => e.sgn === sg).map((e) => e.it); if (!list.length) continue; const flip = sg !== sideT;
            const Pp = TP[0].slice(), Nn = TP[1].slice(), Uu = TP[2].slice();
            if (flip) { for (let i = 0; i < Pp.length; i += 3) { Pp[i] = -Pp[i]; Nn[i] = -Nn[i]; }
              for (let i = 0; i < Pp.length; i += 9) for (const [A, n3] of [[Pp, 3], [Nn, 3]]) for (let d = 0; d < n3; d++) { const t = A[i + 3 + d]; A[i + 3 + d] = A[i + 6 + d]; A[i + 6 + d] = t; }
              for (let i = 0; i < Uu.length; i += 6) for (let d = 0; d < 2; d++) { const t = Uu[i + 2 + d]; Uu[i + 2 + d] = Uu[i + 4 + d]; Uu[i + 4 + d] = t; } }
            const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(Pp, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(Nn, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(Uu, 2));
            const im = new THREE.InstancedMesh(g, mt, list.length); im.castShadow = true; im.receiveShadow = true;
            list.forEach((it, j) => { v.set(it.x, it.y, it.z); q.setFromAxisAngle(_up, it.yaw); const s1 = it.s || 1; m4.compose(v, q, vsI.set(s1, s1, s1)); im.setMatrixAt(j, m4); });
            im.instanceMatrix.needsUpdate = true; im.frustumCulled = false; seatGroup.add(im); } }
      }
      const endsR = runEnds.filter((e) => e.sgn > 0).map((e) => e.it);
      for (const [key, list] of [['body', instances], ['L', instances], ['R', endsR]]) { const t = parts[key]; if (!t[0].length || !list.length) continue;
        const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(t[0], 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(t[1], 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(t[2], 2));
        const im = new THREE.InstancedMesh(g, mm, list.length); im.castShadow = true; im.receiveShadow = true;
        list.forEach((it, j) => { v.set(it.x, it.y, it.z); q.setFromAxisAngle(_up, it.yaw); const s1 = it.s || 1; m4.compose(v, q, vsI.set(s1, s1, s1)); im.setMatrixAt(j, m4); });
        im.instanceMatrix.needsUpdate = true; im.computeBoundingBox(); im.computeBoundingSphere(); seatGroup.add(im); }
    }
    for (const [geos, mat] of (meshSeat ? [] : [[wood, woodMat], [fabric, fabMat], [metal, metMat]])) {
      const im = new THREE.InstancedMesh(mergeGeos(geos), mat, instances.length); im.castShadow = true; im.receiveShadow = true;
      instances.forEach((it, j) => { v.set(it.x, it.y, it.z); q.setFromAxisAngle(_up, it.yaw); m4.compose(v, q, vsI.copy(vs).multiplyScalar(it.s || 1)); im.setMatrixAt(j, m4); });
      im.instanceMatrix.needsUpdate = true; im.computeBoundingBox(); im.computeBoundingSphere(); seatGroup.add(im);
    }
    // tablets: true: the seat at each end of a run (beside an aisle) carries a folded writing tablet hanging on its open side
    if (sm.tablets && !(meshSeat && sm.tablet_file)) { const ends = [], gapMax0 = spacing * 1.6;
      instances.forEach((it, j) => { for (const dj of [-1, 1]) { const o = instances[j + dj]; if (o && o.row === it.row && Math.hypot(o.x - it.x, o.z - it.z) < gapMax0 * (it.s || 1)) continue;
          const nb = instances[j - dj]; if (!nb || nb.row !== it.row) continue; const lx = Math.cos(it.yaw), lz = -Math.sin(it.yaw), sgn = ((it.x - nb.x) * lx + (it.z - nb.z) * lz) > 0 ? 1 : -1; ends.push({ it, sgn }); } });
      if (ends.length) { const tg = slab(0.27, 0.30, 0.018, 0, 0.045, 0.045, wTile).applyMatrix4(M(T(0.262 + 0.05, 0.31, 0.10), RX(-20), RY(90)));
        const tm = new THREE.InstancedMesh(tg, woodMat, ends.length); const tgM = tg.clone().applyMatrix4(new THREE.Matrix4().makeScale(-1, 1, 1)); { const ix = tgM.index.array; for (let i = 0; i < ix.length; i += 3) { const t = ix[i + 1]; ix[i + 1] = ix[i + 2]; ix[i + 2] = t; } tgM.index.needsUpdate = true; tgM.computeVertexNormals(); }
        const tmf = new THREE.InstancedMesh(tgM, woodMat, ends.length); let a = 0, b = 0;
        for (const e of ends) { v.set(e.it.x, e.it.y, e.it.z); q.setFromAxisAngle(_up, e.it.yaw); m4.compose(v, q, vsI.copy(vs).multiplyScalar(e.it.s || 1)); if (e.sgn > 0) tm.setMatrixAt(a++, m4); else tmf.setMatrixAt(b++, m4); }
        tm.count = a; tmf.count = b; for (const t of [tm, tmf]) { t.castShadow = true; t.receiveShadow = false; t.instanceMatrix.needsUpdate = true; t.frustumCulled = false; seatGroup.add(t); } } }
    holder.add(seatGroup);
    instances.length = 0;
  }

  if (instances.length) {
    const kind = p.kind || 'rock';
    const src = await loadGLB(fileToUse || p.file);
    src.updateMatrixWorld(true);
    const bb = new THREE.Box3().setFromObject(src), c = bb.getCenter(new THREE.Vector3());
    const rawH = Math.max(1e-4, bb.max.y - bb.min.y);
    const [sx, sy, sz] = computePieceScale(p, bb, kind, true);
    const mCenter = new THREE.Matrix4().makeTranslation(-c.x, -bb.min.y, -c.z);
    const prims = []; src.traverse((o) => { if (o.isMesh) prims.push(o); });
    const mInst = new THREE.Matrix4(), mFull = new THREE.Matrix4(), qY = new THREE.Quaternion();
    const vP = new THREE.Vector3(), vS = new THREE.Vector3(sx, sy, sz);
    const seatGroup = new THREE.Group();
    for (const prim of prims) {
      if (!prim.geometry.attributes.normal) prim.geometry.computeVertexNormals();
      const mPrim = mCenter.clone().multiply(prim.matrixWorld);
      let mat = prim.material;
      if (kind === 'rock' || kind === 'building') {
        mat = Array.isArray(mat) ? mat.map((m) => styleMaterialForKind(m, kind)) : (mat ? styleMaterialForKind(mat, kind) : mat);
      }
      if (p.pbr_zones) {
        mat = await applyPiecePbrZones(mat, p.pbr_zones, mPrim, rawH, sy, p.name || 'arc');
      }
      const im = new THREE.InstancedMesh(prim.geometry, mat, instances.length);
      im.castShadow = true; im.receiveShadow = true;
      for (let j = 0; j < instances.length; j++) {
        const it = instances[j];
        vP.set(it.x, it.y, it.z); qY.setFromAxisAngle(_up, it.yaw);
        mInst.compose(vP, qY, vS); mFull.multiplyMatrices(mInst, mPrim);
        im.setMatrixAt(j, mFull);
      }
      im.instanceMatrix.needsUpdate = true;
      im.computeBoundingBox(); im.computeBoundingSphere();
      seatGroup.add(im);
    }
    if (p.glow) applyPieceGlow(seatGroup, p.glow);
    holder.add(seatGroup);
    const isTableArc = /table/i.test(p.name || '') || /table/i.test(p.file || '');
    const isChairArc = /chair/i.test(p.name || '') || /chair/i.test(p.file || '');
    if (isTableArc) { tableReflObjs.push(seatGroup); registerReflMaterials(seatGroup, tableReflMats); }
    if (isChairArc) registerReflMaterials(seatGroup, chairReflMats);
    if (isChairArc || isTableArc) registerWoodGrain(seatGroup);
  }

  scene.add(holder); holder.updateMatrixWorld(true);
  if (p.name) pieces[p.name] = holder;
  placedPieces.push(holder);
  sceneBox.expandByObject(holder); piecesBox.expandByObject(holder);
}

const LH = { base: new THREE.Vector3(0, 10, -100), h: 16 };
let refBuildingSet = false;
async function addPiece(p, fileToUse, privateGeo = false) {
  if (p.arc_array) return addArcArrayPiece(p, fileToUse);
  const kind = p.kind || 'rock';
  if (kind === 'rotor') {
    const g = cloneGLB(await loadGLB(fileToUse || p.file), false);
    g.updateMatrixWorld(true);
    const bb = new THREE.Box3().setFromObject(g), c = bb.getCenter(new THREE.Vector3()), sz = bb.getSize(new THREE.Vector3());
    g.position.sub(c);
    const align = new THREE.Group(); align.add(g);
    if (sz.x <= sz.y && sz.x <= sz.z) align.rotation.y = -Math.PI / 2;
    else if (sz.y <= sz.x && sz.y <= sz.z) align.rotation.x = Math.PI / 2;
    const maxDim = Math.max(1e-4, sz.x, sz.y, sz.z);
    if (p.diameter_m != null) align.scale.setScalar(Number(p.diameter_m) / maxDim);
    const holder = new THREE.Group(); holder.name = p.name;
    const hubPos = new THREE.Vector3().fromArray(p.hub || p.pos || [0, 0, 0]);
    if (p.on && pieces[p.on] && piecePlannedPos[p.on]) hubPos.add(pieces[p.on].position).sub(piecePlannedPos[p.on]);
    const axisYaw = rad(p.axis_yaw_deg || 0);
    holder.position.copy(hubPos); holder.rotation.y = axisYaw; holder.add(align);
    holder.traverse((o) => {
      if (!o.isMesh) return;
      o.castShadow = o.receiveShadow = true;
      if (!o.geometry.attributes.normal) o.geometry.computeVertexNormals();
      if (Array.isArray(o.material)) o.material = o.material.map((m) => styleMaterialForKind(m, 'building'));
      else if (o.material) o.material = styleMaterialForKind(o.material, 'building');
    });
    if (p.glow) applyPieceGlow(holder, p.glow);
    scene.add(holder); holder.updateMatrixWorld(true);
    const sceneAxis = new THREE.Vector3(Math.sin(axisYaw), 0, Math.cos(axisYaw)).normalize();
    const { pivot, q0, dLocal, h, d } = setupSpinningPart(p, holder, sceneAxis);
    const info = { name: p.name, rpm: Number(p.spin_rpm ?? 0) || 0, hub: [h.x, h.y, h.z], axis: [d.x, d.y, d.z], housing: p.on || null };
    rotorEntries.push({ pivot, q0, dLocal, info });
    V.rotors.push(info);
    pieces[p.name] = pivot; placedPieces.push(pivot);
    sceneBox.expandByObject(pivot); piecesBox.expandByObject(pivot);
    return;
  }

  const usedFile = (fileToUse || p.file || '').toLowerCase();
  const isLodMesh = usedFile.endsWith('_near.glb') || usedFile.endsWith('_far.glb');
  const g = cloneGLB(await loadGLB(fileToUse || p.file), privateGeo);
  g.updateMatrixWorld(true);
  const bb = new THREE.Box3().setFromObject(g), c = bb.getCenter(new THREE.Vector3()), rawH = Math.max(1e-4, bb.max.y - bb.min.y);
  const mCenter = new THREE.Matrix4().makeTranslation(-c.x, -bb.min.y, -c.z);
  const primMatrixMap = p.pbr_zones ? new Map() : null;
  if (primMatrixMap) {
    g.traverse((o) => { if (o.isMesh) primMatrixMap.set(o, mCenter.clone().multiply(o.matrixWorld)); });
  }
  g.position.sub(new THREE.Vector3(c.x, bb.min.y, c.z));
  const holder = new THREE.Group(); holder.name = p.name; holder.add(g);
  const [sx, sy, sz] = computePieceScale(p, bb, kind, false);
  holder.scale.set(sx, sy, sz);
  holder.rotation.order = 'YXZ'; holder.rotation.y = rad(p.yaw_deg || 0); if (p.pitch_deg) holder.rotation.x = rad(p.pitch_deg); if (p.roll_deg) holder.rotation.z = rad(p.roll_deg);
  const pos = p.pos || [0, 0, 0];
  piecePlannedPos[p.name] = new THREE.Vector3(pos[0], p.y != null ? p.y : (pos[1] || 0), pos[2]);
  if (ROOM) {
    holder.position.set(pos[0], floorY(pos[0], pos[2]) + (p.y != null ? p.y : (pos[1] || 0)), pos[2]);
  } else if (kind === 'person') {
    let px = pos[0], pz = pos[2], hitB = null;
    for (const b of buildings) {
      if (px >= b.box.min.x - 0.6 && px <= b.box.max.x + 0.6 && pz >= b.box.min.z - 0.6 && pz <= b.box.max.z + 0.6) { hitB = b; break; }
    }
    let gy;
    if (hitB) {
      const cx = (hitB.box.min.x + hitB.box.max.x) * 0.5, cz = (hitB.box.min.z + hitB.box.max.z) * 0.5;
      let fx = L.camera.pos[0] - cx, fz = L.camera.pos[2] - cz, fl = Math.hypot(fx, fz);
      if (fl > 1e-6) { fx /= fl; fz /= fl; } else { fx = 0; fz = 1; }
      const sx = -fz, sz = fx, side = (px - cx) * sx + (pz - cz) * sz;
      const p0x = cx + side * sx, p0z = cz + side * sz;
      const minX = hitB.box.min.x - 0.8, maxX = hitB.box.max.x + 0.8, minZ = hitB.box.min.z - 0.8, maxZ = hitB.box.max.z + 0.8;
      const tx = fx > 1e-6 ? (maxX - p0x) / fx : fx < -1e-6 ? (minX - p0x) / fx : Infinity;
      const tz = fz > 1e-6 ? (maxZ - p0z) / fz : fz < -1e-6 ? (minZ - p0z) / fz : Infinity;
      const tExit = Math.min(tx, tz);
      px = p0x + tExit * fx; pz = p0z + tExit * fz; gy = groundAt(px, pz) ?? 0;
      if (gy < hitB.baseY - 1.5) {
        for (let step = 0.5, found = false; step <= 4.0 + 1e-6 && !found; step += 0.5) {
          for (const dir of [1, -1]) {
            const nx = px + sx * step * dir, nz = pz + sz * step * dir, ny = groundAt(nx, nz);
            if (ny !== null && Math.abs(ny - hitB.baseY) <= 0.6) { px = nx; pz = nz; gy = ny; found = true; break; }
          }
        }
      }
    } else { gy = groundAt(px, pz) ?? 0; }
    holder.position.set(px, gy + (p.y != null ? p.y : 0), pz);
  } else {
    holder.position.set(pos[0], p.y != null ? p.y : pos[1], pos[2]);
  }
  holder.traverse((o) => {
    if (!o.isMesh) return;
    o.castShadow = p.cast_shadow !== false;
    o.receiveShadow = true;
    if (!o.geometry.attributes.normal) o.geometry.computeVertexNormals();
    const mats = Array.isArray(o.material) ? o.material : (o.material ? [o.material] : []);
    if (isLodMesh && mats.some(isAlphaMasked)) {
      const styled = mats.map((m) => (isAlphaMasked(m) ? styleSlabFoliageMaterial(m.clone()) : m));
      o.material = Array.isArray(o.material) ? styled : styled[0];
      const alphaMat = styled.find(isAlphaMasked);
      if (alphaMat) o.customDepthMaterial = makeAlphaDepthMaterial(alphaMat);
      if (isTopSlabNode(o, g)) { o.visible = false; staticTopSlabMeshes.push(o); }
    } else if (kind === 'rock' || kind === 'building') {
      if (Array.isArray(o.material)) o.material = o.material.map((m) => styleMaterialForKind(m, kind));
      else if (o.material) o.material = styleMaterialForKind(o.material, kind);
      if (kind === 'rock') rocks.push(o);
    }
    if (ROOM && o.material) {
      const mList = Array.isArray(o.material) ? o.material : [o.material];
      for (const m of mList) if (m && !isAlphaMasked(m)) m.shadowSide = THREE.DoubleSide;
    }
    if (p.receive_shadow === false) o.receiveShadow = false;
    if (p.tint != null && o.material) {
      const tc = Array.isArray(p.tint) ? p.tint.map(Number) : new THREE.Color(p.tint).toArray();
      const key = tc.join(',');
      const tintOne = (m) => {
        if (!m || !m.color) return m;
        let byKey = pieceTintCache.get(m); if (!byKey) { byKey = new Map(); pieceTintCache.set(m, byKey); }
        if (!byKey.has(key)) { const c = m.clone(); c.color.setRGB(m.color.r * tc[0], m.color.g * tc[1], m.color.b * tc[2]); byKey.set(key, c); }
        return byKey.get(key);
      };
      o.material = Array.isArray(o.material) ? o.material.map(tintOne) : tintOne(o.material);
    }
    if (p.name && p.name.toLowerCase().includes('lamp') && o.material) {
      const mList = Array.isArray(o.material) ? o.material : [o.material];
      for (const m of mList) {
        if (m && m.emissive && (m.emissive.r + m.emissive.g + m.emissive.b) > 0.01) {
          lampEmissives.push({ mat: m, base: m.emissiveIntensity ?? 1.0 });
        }
      }
    }
  });
  if (p.pbr_zones && primMatrixMap) {
    const pbrMeshes = [];
    holder.traverse((o) => { if (o.isMesh && o.material && primMatrixMap.has(o)) pbrMeshes.push(o); });
    for (const o of pbrMeshes) {
      o.material = await applyPiecePbrZones(o.material, p.pbr_zones, primMatrixMap.get(o), rawH, holder.scale.y, p.name || 'piece');
    }
  }
  if (p.glow) applyPieceGlow(holder, p.glow);
  scene.add(holder); holder.updateMatrixWorld(true);
  const isTablePiece = /table/i.test(p.name || '') || /table/i.test(p.file || '');
  const isChairPiece = /chair/i.test(p.name || '') || /chair/i.test(p.file || '');
  if (isTablePiece) { tableReflObjs.push(holder); registerReflMaterials(holder, tableReflMats); }
  if (isChairPiece) registerReflMaterials(holder, chairReflMats);
  if (WOOD_RE.test(p.name || '') || WOOD_RE.test(p.file || '')) registerWoodGrain(holder, /bookcase|shelf|shelves/i.test((p.name || '') + (p.file || '')));
  if (/lamp/i.test(p.name || '')) lampHolders.push(holder);
  applyUnderShade(holder, (p.name || '') + ' ' + (p.file || ''));
  if (ROOM && p.ceiling_pole) {
    const cpCfg = (typeof p.ceiling_pole === 'object' && p.ceiling_pole !== null) ? p.ceiling_pole : {};
    const poleR = Math.max(0.002, Number(cpCfg.radius_m ?? 0.014));
    const poleColor = cpCfg.color || '#e8e8e8';
    const flangeR = Math.max(poleR, Number(cpCfg.flange_radius_m ?? 0.05));
    const ceilY = roomBounds ? roomBounds.h : (ROOM.height_m || 9);
    const pbb = new THREE.Box3().setFromObject(holder);
    if (!pbb.isEmpty() && pbb.max.y < ceilY) {
      const yCut = pbb.max.y - 0.10 * Math.max(1e-4, pbb.max.y - pbb.min.y);
      const vTmp = new THREE.Vector3();
      let sx = 0, sz = 0, cnt = 0;
      holder.traverse((o) => {
        if (!o.isMesh || !o.geometry || !o.geometry.attributes.position) return;
        const pAttr = o.geometry.attributes.position, mw = o.matrixWorld;
        for (let i = 0; i < pAttr.count; i++) {
          vTmp.fromBufferAttribute(pAttr, i).applyMatrix4(mw);
          if (vTmp.y >= yCut) { sx += vTmp.x; sz += vTmp.z; cnt++; }
        }
      });
      const poleX = cnt > 0 ? sx / cnt : holder.position.x;
      const poleZ = cnt > 0 ? sz / cnt : holder.position.z;
      const yStart = pbb.max.y - 0.04;
      const poleH = ceilY - yStart;
      if (poleH > 0.001) {
        const poleMat = new THREE.MeshStandardMaterial({ color: poleColor, roughness: 0.35, metalness: 0.25 });
        const poleMesh = new THREE.Mesh(new THREE.CylinderGeometry(poleR, poleR, poleH, 16), poleMat);
        poleMesh.position.set(poleX, yStart + poleH * 0.5, poleZ);
        poleMesh.castShadow = true;
        poleMesh.receiveShadow = true;
        const flangeMesh = new THREE.Mesh(new THREE.CylinderGeometry(flangeR, flangeR, 0.02, 24), poleMat);
        flangeMesh.position.set(poleX, ceilY - 0.01, poleZ);
        flangeMesh.castShadow = true;
        flangeMesh.receiveShadow = true;
        scene.add(poleMesh, flangeMesh);
      }
    }
  }
  if (!ROOM && privateGeo && kind === 'rock' && (p.to_sea === true || (p.to_sea !== false && HAS_SEA))) groundPiece(holder, p.sea_depth ?? 2.5);
  if (!ROOM && kind === 'building') {
    if (p.on_piece) seatHost(pieces[p.on_piece], holder, holder.position.y, p.seat_piece !== false);
    const bbb = new THREE.Box3().setFromObject(holder);
    buildings.push({ box: bbb, baseY: holder.position.y });
    if (!refBuildingSet) { LH.base.copy(holder.position); LH.h = bbb.max.y - bbb.min.y; refBuildingSet = true; }
  }
  pieces[p.name] = holder; placedPieces.push(holder);
  sceneBox.expandByObject(holder); piecesBox.expandByObject(holder);
}

// ---------- volumetric ground cover (3 InstancedMesh pools) ----------
function makeCoverGeo(wSeg, hSeg, lumpy) {
  const sstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  const pos = [0, 0.7, 0], col = [1, 1, 1], idx = [];
  for (let r = 1; r <= hSeg; r++) {
    const phi = (r / hSeg) * Math.PI * 0.62;
    const sp = Math.sin(phi), cp = Math.cos(phi);
    for (let s = 0; s < wSeg; s++) {
      const th = (s / wSeg) * Math.PI * 2;
      const dx = sp * Math.cos(th), dy = cp, dz = sp * Math.sin(th);
      const radM = lumpy ? Math.min(1.25, Math.max(0.78, 1 + 0.16 * Math.sin(3.1 * dx + 1.3) * Math.sin(2.7 * dz + 0.4) + 0.10 * Math.sin(5.3 * dy + 2.0 * dx))) : 1;
      const x = dx * radM, y = Math.max(-0.22, dy * radM * 0.7), z = dz * radM;
      pos.push(x, y, z);
      const g = (0.45 + 0.55 * sstep(-0.22, 0.65, y)) * (lumpy ? (0.90 + 0.10 * Math.sin(5 * dx) * Math.sin(5 * dz)) : 1);
      col.push(g, g, g);
    }
  }
  for (let s = 0; s < wSeg; s++) idx.push(0, 1 + (s + 1) % wSeg, 1 + s);
  for (let r = 1; r < hSeg; r++) {
    const a0 = 1 + (r - 1) * wSeg, b0 = 1 + r * wSeg;
    for (let s = 0; s < wSeg; s++) {
      const sn = (s + 1) % wSeg;
      idx.push(a0 + s, a0 + sn, b0 + s, a0 + sn, b0 + sn, b0 + s);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return geo;
}
function countNonCoverTris() {
  let total = 0;
  scene.traverse((o) => {
    if (!o.isMesh || !o.geometry || o.userData._isCover || o === dome) return;
    const g = o.geometry;
    const t = g.index ? g.index.count / 3 : (g.attributes.position ? g.attributes.position.count / 3 : 0);
    total += t * (o.isInstancedMesh ? o.count : 1) * (o.castShadow ? 2 : 1);
  });
  return Math.round(total);
}
function coverHeightAt(x, z) {
  if (!coverState) return 0;
  const y = terrainY(x, z);
  if (HAS_SEA && y <= SEA_Y) return 0;
  for (let i = 0; i < coverState.footprints.length; i++) {
    const fp = coverState.footprints[i], dx = x - fp.x, dz = z - fp.z;
    if (dx * dx + dz * dz < fp.r * fp.r) return 0;
  }
  return coverState.clumpH;
}
function initCover() {
  if (!HAS_COVER) return;
  const cfg = T.cover;
  const cov = cfg.coverage != null ? Math.min(1, Math.max(0, Number(cfg.coverage))) : 1;
  if (cov <= 0) return;
  const S = Math.max(0.2, Number(cfg.size) || 2), r = 0.5 * S;
  const H = Math.max(0.1, Number(cfg.height) || 1), clumpH = Math.max(H, 0.45 * S);
  const pal = (Array.isArray(cfg.colors) && cfg.colors.length)
    ? cfg.colors.map((c) => new THREE.Color(c))
    : [new THREE.Color('#2f3d24'), new THREE.Color('#4f6236')];
  const spFactor = 0.55 / Math.sqrt(Math.max(cov, 0.2));
  const s = spFactor * S, thinProb = cov < 0.2 ? cov / 0.2 : 1;

  const rotorSet = new Set(rotorEntries.map((rt) => rt.pivot));
  const footprints = [], tmpV = new THREE.Vector3();
  for (const holder of placedPieces) {
    if (rotorSet.has(holder)) continue;
    const bb = new THREE.Box3().setFromObject(holder);
    if (bb.isEmpty()) continue;
    const yCut = bb.min.y + Math.max(1.5, 0.12 * (bb.max.y - bb.min.y));
    let bx0 = Infinity, bx1 = -Infinity, bz0 = Infinity, bz1 = -Infinity, cnt = 0;
    holder.traverse((o) => {
      if (!o.isMesh || !o.geometry || !o.geometry.attributes.position) return;
      const pAttr = o.geometry.attributes.position, mw = o.matrixWorld;
      for (let i = 0; i < pAttr.count; i++) {
        tmpV.fromBufferAttribute(pAttr, i).applyMatrix4(mw);
        if (tmpV.y <= yCut) {
          if (tmpV.x < bx0) bx0 = tmpV.x; if (tmpV.x > bx1) bx1 = tmpV.x;
          if (tmpV.z < bz0) bz0 = tmpV.z; if (tmpV.z > bz1) bz1 = tmpV.z;
          cnt++;
        }
      }
    });
    if (cnt < 3) { bx0 = bb.min.x; bx1 = bb.max.x; bz0 = bb.min.z; bz1 = bb.max.z; }
    footprints.push({ x: 0.5 * (bx0 + bx1), z: 0.5 * (bz0 + bz1), r: 0.5 * Math.max(bx1 - bx0, bz1 - bz0) });
  }

  const gNear = makeCoverGeo(8, 3, true);   // 40 tris
  const gMid = makeCoverGeo(4, 2, false);   // 12 tris
  const gFar = makeCoverGeo(6, 1, false);   // 6 tris
  const tNear = 40, tMid = 12, tFar = 6;
  const nonCoverTris = countNonCoverTris();
  const budget = Math.min(600000, Math.max(40000, 1300000 - nonCoverTris));
  const coneFrac = 0.55;
  const est = (f) => [
    Math.ceil(coneFrac * Math.PI * (45 * f) * (45 * f) + Math.PI * 36),
    Math.ceil(coneFrac * Math.PI * ((140 * f) * (140 * f) - (45 * f) * (45 * f)) / 4),
    Math.ceil(coneFrac * Math.PI * ((400 * f) * (400 * f) - (140 * f) * (140 * f)) / 16),
  ];
  const e1 = est(1);
  const rawTris = e1[0] * tNear + e1[1] * tMid + e1[2] * tFar;
  const ringScale = rawTris > budget ? Math.max(0.2, Math.sqrt(budget / rawTris)) : 1;
  let caps = est(ringScale);
  const capTris = caps[0] * tNear + caps[1] * tMid + caps[2] * tFar;
  if (capTris > budget) {
    const k = budget / capTris;
    caps = caps.map((v) => Math.max(64, Math.floor(v * k)));
  }

  const mat = new THREE.MeshLambertMaterial({ vertexColors: true });
  const pools = [
    { geo: gNear, blk: 1, radM: 1, rMin: 0, rMax: 45 * ringScale * s, cap: caps[0] },
    { geo: gMid, blk: 2, radM: 2, rMin: 45 * ringScale * s, rMax: 140 * ringScale * s, cap: caps[1] },
    { geo: gFar, blk: 4, radM: 4, rMin: 140 * ringScale * s, rMax: 400 * ringScale * s, cap: caps[2] },
  ].map((p) => {
    const im = new THREE.InstancedMesh(p.geo, mat, p.cap);
    im.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    im.castShadow = false; im.receiveShadow = true; im.frustumCulled = false;
    im.userData._isCover = true;
    im.setColorAt(0, pal[0]);
    im.count = 0;
    scene.add(im);
    return { ...p, im };
  });

  coverState = {
    S, r, s, clumpH, pal, thinProb, footprints, pools,
    lastX: 1e9, lastZ: 1e9, lastYaw: 1e9, dirty: true,
  };
}
const _cvM = new THREE.Matrix4(), _cvQ = new THREE.Quaternion(), _cvP = new THREE.Vector3(), _cvS = new THREE.Vector3(), _cvC = new THREE.Color();
function updateCover(force = false) {
  if (!coverState) return;
  const cs = coverState;
  camera.getWorldDirection(_camDir);
  const cx = camera.position.x, cz = camera.position.z;
  const hLen = Math.hypot(_camDir.x, _camDir.z);
  const yaw = hLen > 1e-4 ? Math.atan2(_camDir.x, _camDir.z) : cs.lastYaw;
  let dYaw = Math.abs(yaw - cs.lastYaw);
  if (dYaw > Math.PI) dYaw = Math.PI * 2 - dYaw;
  if (!force && !cs.dirty && Math.hypot(cx - cs.lastX, cz - cs.lastZ) < cs.s && dYaw < rad(5)) return;
  cs.lastX = cx; cs.lastZ = cz; cs.lastYaw = yaw; cs.dirty = false;

  const skipCone = hLen < 0.25;
  const fx = skipCone ? 0 : _camDir.x / hLen, fz = skipCone ? -1 : _camDir.z / hLen;
  const hfovHalf = Math.atan(Math.tan(rad(camera.fov) * 0.5) * camera.aspect) + rad(15);
  const cosHalf = Math.cos(Math.min(Math.PI, hfovHalf));
  const nearKeep2 = (6 * cs.s) * (6 * cs.s);
  const camClear2 = (1.5 * cs.r) * (1.5 * cs.r);
  const { S, r, s, clumpH, pal, thinProb, footprints, pools } = cs;
  const syBase = clumpH / 0.7;

  for (let pi = 0; pi < pools.length; pi++) {
    const pool = pools[pi], im = pool.im, blk = pool.blk, step = s * blk, radM = pool.radM;
    const rMin2 = pool.rMin * pool.rMin, rMax2 = pool.rMax * pool.rMax;
    const i0 = Math.floor((cx - pool.rMax) / step), i1 = Math.floor((cx + pool.rMax) / step);
    const j0 = Math.floor((cz - pool.rMax) / step), j1 = Math.floor((cz + pool.rMax) / step);
    const seedB = blk * 97;
    let count = 0;
    for (let bi = i0; bi <= i1 && count < pool.cap; bi++) {
      const bx = (bi + 0.5) * step;
      for (let bj = j0; bj <= j1 && count < pool.cap; bj++) {
        if (thinProb < 1 && hash2(bi, bj, 101 + seedB) > thinProb) continue;
        const x = bx + (hash2(bi, bj, 211 + seedB) - 0.5) * 0.8 * step;
        const z = (bj + 0.5) * step + (hash2(bi, bj, 307 + seedB) - 0.5) * 0.8 * step;
        const dx = x - cx, dz = z - cz, d2 = dx * dx + dz * dz;
        if (d2 < rMin2 || d2 >= rMax2) continue;
        if (pi === 0 && d2 < camClear2) continue;
        if (!skipCone && d2 > nearKeep2) {
          const invD = 1 / Math.sqrt(d2);
          if ((dx * fx + dz * fz) * invD < cosHalf) continue;
        }
        const y = terrainY(x, z);
        if (HAS_SEA && y <= SEA_Y) continue;
        let blocked = false;
        const pad = 0.3 * S * radM;
        for (let k = 0; k < footprints.length; k++) {
          const fp = footprints[k], rEx = fp.r + pad, ex = x - fp.x, ez = z - fp.z;
          if (ex * ex + ez * ez < rEx * rEx) { blocked = true; break; }
        }
        if (blocked) continue;
        const sc = 0.75 + hash2(bi, bj, 409 + seedB) * 0.55;
        const sx = r * radM * sc * 1.15;
        const sy = syBase * radM * sc;
        _cvP.set(x, y - 0.08 * sy, z);
        _cvQ.setFromAxisAngle(_up, hash2(bi, bj, 503 + seedB) * Math.PI * 2);
        _cvS.set(sx, sy, sx);
        _cvM.compose(_cvP, _cvQ, _cvS);
        im.setMatrixAt(count, _cvM);
        let nv = 0.5 + 0.25 * Math.sin(x / (6 * S) + 1.7 * Math.sin(z / (9 * S))) + 0.25 * Math.sin(z / (5 * S) + 1.3 * Math.sin(x / (7 * S)));
        nv = Math.min(1, Math.max(0, nv + (hash2(bi, bj, 607 + seedB) - 0.5) * 0.22));
        const t = nv * (pal.length - 1), k0 = Math.min(pal.length - 1, Math.floor(t)), k1 = Math.min(pal.length - 1, k0 + 1);
        _cvC.copy(pal[k0]).lerp(pal[k1], t - k0).multiplyScalar(0.92 + hash2(bi, bj, 709 + seedB) * 0.16);
        im.setColorAt(count, _cvC);
        count++;
      }
    }
    im.count = count;
    im.instanceMatrix.needsUpdate = true;
    if (im.instanceColor) im.instanceColor.needsUpdate = true;
  }
}

// ---------- blender_layout instanced plants ----------
async function addBlenderPlants() {
  if (!BL || !BL.plant_count) return;
  const n = BL.plant_count;
  const tiBytes = b64ToBytes(BL.plant_type_idx);
  const typeIdx = new Uint16Array(tiBytes.buffer, tiBytes.byteOffset, tiBytes.byteLength / 2);
  const pdBytes = b64ToBytes(BL.plant_data);
  const pData = new Float32Array(pdBytes.buffer, pdBytes.byteOffset, pdBytes.byteLength / 4);
  const foliageRgb = BL.foliage_rgb || null;
  const rng = makeRng(1337), vP = new THREE.Vector3(), cTmp = new THREE.Color(1, 1, 1);
  const perType = BL.plant_types.map(() => []);
  for (let i = 0; i < n; i++) perType[typeIdx[i]].push(i);

  async function buildMeshesForFile(glbFile, cap) {
    const src = await loadGLB(glbFile);
    const bb = new THREE.Box3().setFromObject(src), c = bb.getCenter(new THREE.Vector3());
    const meshH = Math.max(0.01, bb.max.y - bb.min.y);
    const mCenter = new THREE.Matrix4().makeTranslation(-c.x, -bb.min.y, -c.z);
    const prims = []; src.traverse((o) => { if (o.isMesh) prims.push(o); });
    const meshes = [];
    for (let pi = 0; pi < prims.length; pi++) {
      const prim = prims[pi], isTop = isTopSlabNode(prim, src), mPrim = mCenter.clone().multiply(prim.matrixWorld);
      const baseMat = (Array.isArray(prim.material) ? prim.material[0] : prim.material).clone();
      const alphaMasked = isAlphaMasked(baseMat);
      if (alphaMasked) { styleSlabFoliageMaterial(baseMat); applyFoliageColorMultiplier(baseMat, glbFile, foliageRgb); }
      else { baseMat.metalness = 0; baseMat.roughness = 0.9; baseMat.side = THREE.DoubleSide; }
      baseMat.needsUpdate = true;
      const im = new THREE.InstancedMesh(prim.geometry, baseMat, cap);
      im.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      im.frustumCulled = false; im.castShadow = true; im.receiveShadow = true;
      if (alphaMasked) im.customDepthMaterial = makeAlphaDepthMaterial(baseMat);
      im.setColorAt(0, cTmp); im.count = 0; im.visible = false;
      scene.add(im);
      meshes.push({ im, mPrim, isTop });
    }
    return { meshes, meshH };
  }

  await Promise.all(BL.plant_types.map(async (pt, ti) => {
    const indices = perType[ti], cnt = indices.length;
    if (!cnt) return;
    const nearBuilt = await buildMeshesForFile(pt.near, cnt);
    const farBuilt = pt.far ? await buildMeshesForFile(pt.far, cnt) : null;
    const xs = new Float32Array(cnt), ys = new Float32Array(cnt), zs = new Float32Array(cnt);
    const yaws = new Float32Array(cnt), scales = new Float32Array(cnt), brs = new Float32Array(cnt);
    for (let k = 0; k < cnt; k++) {
      const base = indices[k] * 5, x = pData[base], y = pData[base + 1], z = pData[base + 2];
      const yaw = pData[base + 3], sc = pData[base + 4], br = 0.92 + rng() * 0.16;
      xs[k] = x; ys[k] = y; zs[k] = z; yaws[k] = yaw; scales[k] = sc; brs[k] = br;
      const h = sc * nearBuilt.meshH;
      scatterInstances.push({ x, y, z, h });
      scatterBox.expandByPoint(vP.set(x, y, z)); scatterBox.expandByPoint(vP.set(x, y + h, z));
    }
    blPlantGroups.push({
      cnt, xs, ys, zs, yaws, scales, brs, buckets: new Uint8Array(cnt).fill(255),
      nearMeshes: nearBuilt.meshes, farMeshes: farBuilt ? farBuilt.meshes : [], initialized: false,
    });
  }));
}

const _mInst = new THREE.Matrix4(), _mFull = new THREE.Matrix4(), _qY = new THREE.Quaternion();
const _vP = new THREE.Vector3(), _vS = new THREE.Vector3(), _cTmp = new THREE.Color(), _up = new THREE.Vector3(0, 1, 0);
const _camDir = new THREE.Vector3();
function updatePlantLOD(force = false) {
  camera.getWorldDirection(_camDir);
  const steepDown = _camDir.y < -0.55, showTop = _camDir.y < -0.35;
  if (showTop !== lastShowTop) {
    lastShowTop = showTop;
    for (let i = 0; i < staticTopSlabMeshes.length; i++) staticTopSlabMeshes[i].visible = showTop;
    for (let gi = 0; gi < blPlantGroups.length; gi++) {
      const g = blPlantGroups[gi];
      for (const entry of g.nearMeshes) if (entry.isTop) entry.im.visible = entry.im.count > 0 && showTop;
      for (const entry of g.farMeshes) if (entry.isTop) entry.im.visible = entry.im.count > 0 && showTop;
    }
  }
  if (!blPlantGroups.length) return;
  const farM = steepDown ? 300 : (BL ? BL.lod_far_m : 90);
  if (!force && farM === lastLodFarM && camera.position.distanceToSquared(lastLodCamPos) <= 64) return;
  lastLodCamPos.copy(camera.position); lastLodFarM = farM;
  const cx = camera.position.x, cy = camera.position.y, cz = camera.position.z, far2 = farM * farM;

  for (let gi = 0; gi < blPlantGroups.length; gi++) {
    const g = blPlantGroups[gi], hasFar = g.farMeshes.length > 0;
    if (!hasFar) {
      if (g.initialized) continue;
      for (let k = 0; k < g.cnt; k++) {
        _vP.set(g.xs[k], g.ys[k], g.zs[k]); _qY.setFromAxisAngle(_up, g.yaws[k]); _vS.setScalar(g.scales[k]);
        _mInst.compose(_vP, _qY, _vS); _cTmp.setScalar(g.brs[k]);
        for (const entry of g.nearMeshes) { _mFull.multiplyMatrices(_mInst, entry.mPrim); entry.im.setMatrixAt(k, _mFull); entry.im.setColorAt(k, _cTmp); }
      }
      for (const entry of g.nearMeshes) {
        entry.im.count = g.cnt; entry.im.visible = g.cnt > 0 && (!entry.isTop || showTop);
        entry.im.instanceMatrix.needsUpdate = true; if (entry.im.instanceColor) entry.im.instanceColor.needsUpdate = true;
      }
      g.initialized = true; continue;
    }
    let changed = !g.initialized;
    for (let k = 0; k < g.cnt; k++) {
      const dx = g.xs[k] - cx, dy = g.ys[k] - cy, dz = g.zs[k] - cz, b = (dx * dx + dy * dy + dz * dz > far2) ? 1 : 0;
      if (g.buckets[k] !== b) { g.buckets[k] = b; changed = true; }
    }
    if (!changed) continue;
    let nNear = 0, nFar = 0;
    for (let k = 0; k < g.cnt; k++) {
      _vP.set(g.xs[k], g.ys[k], g.zs[k]); _qY.setFromAxisAngle(_up, g.yaws[k]); _vS.setScalar(g.scales[k]);
      _mInst.compose(_vP, _qY, _vS); _cTmp.setScalar(g.brs[k]);
      if (g.buckets[k] === 0) {
        for (const entry of g.nearMeshes) { _mFull.multiplyMatrices(_mInst, entry.mPrim); entry.im.setMatrixAt(nNear, _mFull); entry.im.setColorAt(nNear, _cTmp); }
        nNear++;
      } else {
        for (const entry of g.farMeshes) { _mFull.multiplyMatrices(_mInst, entry.mPrim); entry.im.setMatrixAt(nFar, _mFull); entry.im.setColorAt(nFar, _cTmp); }
        nFar++;
      }
    }
    for (const entry of g.nearMeshes) {
      entry.im.count = nNear; entry.im.visible = nNear > 0 && (!entry.isTop || showTop);
      entry.im.instanceMatrix.needsUpdate = true; if (entry.im.instanceColor) entry.im.instanceColor.needsUpdate = true;
    }
    for (const entry of g.farMeshes) {
      entry.im.count = nFar; entry.im.visible = nFar > 0 && (!entry.isTop || showTop);
      entry.im.instanceMatrix.needsUpdate = true; if (entry.im.instanceColor) entry.im.instanceColor.needsUpdate = true;
    }
    g.initialized = true;
  }
}

// ---------- scatter ----------
async function addScatter(S) {
  const files = S.files || []; if (!files.length) return;
  const tint = new THREE.Color(S.tint || '#ffffff');
  const foliageRgb = S.foliage_rgb || null;
  const taper = Math.min(0.95, Math.max(0, Number(S.taper ?? 0) || 0));
  const widthScale = S.width_scale != null ? Number(S.width_scale) : 1;
  const mInst = new THREE.Matrix4(), mFull = new THREE.Matrix4(), qY = new THREE.Quaternion(), vP = new THREE.Vector3(), vS = new THREE.Vector3(), cTmp = new THREE.Color();
  const up = new THREE.Vector3(0, 1, 0);

  if (S.layout === 'rows') {
    const glbFile = files[0], rows = S.rows || 1, perRow = S.per_row || 1;
    const rowGap = S.row_gap_m ?? 1.0, seatGap = S.seat_gap_m ?? 0.6, origin = S.origin || [0, 0];
    const rowDir = rad(S.row_dir_deg || 0), cosA = Math.cos(rowDir), sinA = Math.sin(rowDir);
    const faceYaw = rad(S.face_deg || 0), aislesAfter = Array.isArray(S.aisles_after) ? S.aisles_after : [];
    const aisleM = S.aisle_m || 0, curveM = S.curve_m || 0;
    const targetH = Array.isArray(S.height_m) ? S.height_m[0] : (S.height_m || 1);
    const seatX = [];
    for (let s = 0; s < perRow; s++) { let extra = 0; for (const a of aislesAfter) if (s >= a) extra += aisleM; seatX.push(s * seatGap + extra); }
    const minX = seatX[0], maxX = seatX[seatX.length - 1], midX = (minX + maxX) * 0.5, halfW = (maxX - minX) * 0.5, curveSign = rowGap >= 0 ? 1 : -1;
    const list = [];
    for (let r = 0; r < rows; r++) for (let s = 0; s < perRow; s++) {
      const lx = seatX[s] - midX, u = halfW > 1e-6 ? lx / halfW : 0, lz = -r * rowGap - curveM * u * u * curveSign;
      const wx = origin[0] + lx * cosA + lz * sinA, wz = origin[1] - lx * sinA + lz * cosA;
      const wy = ROOM ? floorY(wx, wz) : (T ? terrainY(wx, wz) : 0);
      list.push({ x: wx, y: wy, z: wz }); scatterInstances.push({ x: wx, y: wy, z: wz, h: targetH });
      scatterBox.expandByPoint(vP.set(wx, wy, wz)); scatterBox.expandByPoint(vP.set(wx, wy + targetH, wz));
    }
    if (!list.length) return;
    const src = await loadGLB(glbFile), bb = new THREE.Box3().setFromObject(src), c = bb.getCenter(new THREE.Vector3());
    const scale = targetH / Math.max(0.01, bb.max.y - bb.min.y), mCenter = new THREE.Matrix4().makeTranslation(-c.x, -bb.min.y, -c.z);
    const prims = []; src.traverse((o) => { if (o.isMesh) prims.push(o); });
    const metrics = (taper !== 0 || widthScale !== 1) ? getTreeMetrics(glbFile, prims, mCenter) : null;
    qY.setFromAxisAngle(up, faceYaw); vS.set(scale, scale, scale);
    for (let pi = 0; pi < prims.length; pi++) {
      const prim = prims[pi], isTop = isTopSlabNode(prim, src), mPrim = mCenter.clone().multiply(prim.matrixWorld);
      const geo = getTaperedGeometry(glbFile, pi, prim.geometry, mPrim, metrics, taper, widthScale);
      const baseMat = (Array.isArray(prim.material) ? prim.material[0] : prim.material).clone();
      const alphaMasked = isAlphaMasked(baseMat);
      if (alphaMasked) { styleSlabFoliageMaterial(baseMat); if (!applyFoliageColorMultiplier(baseMat, glbFile, foliageRgb)) baseMat.color.multiply(tint); }
      else { baseMat.metalness = 0; baseMat.color.multiply(tint); if (ROOM) baseMat.shadowSide = THREE.DoubleSide; }
      baseMat.needsUpdate = true;
      const im = new THREE.InstancedMesh(geo, baseMat, list.length);
      im.frustumCulled = false; im.castShadow = true; im.receiveShadow = true;
      if (alphaMasked) im.customDepthMaterial = makeAlphaDepthMaterial(baseMat);
      for (let i = 0; i < list.length; i++) {
        vP.set(list[i].x, list[i].y, list[i].z); mInst.compose(vP, qY, vS); mFull.multiplyMatrices(mInst, mPrim); im.setMatrixAt(i, mFull);
      }
      im.instanceMatrix.needsUpdate = true;
      if (isTop) { im.visible = false; staticTopSlabMeshes.push(im); }
      if (/table/i.test(glbFile || '')) { tableReflObjs.push(im); registerReflMaterials(im, tableReflMats); }
      applyUnderShade(im, glbFile || '');
      if (/chair/i.test(glbFile || '')) registerReflMaterials(im, chairReflMats);
      if (WOOD_RE.test(glbFile || '')) registerWoodGrain(im);
      scene.add(im);
    }
    return;
  }

  const rng = makeRng(S.seed || 1);
  const weights = S.weights && S.weights.length === files.length ? S.weights : files.map(() => 1);
  const wSum = weights.reduce((a, b) => a + b, 0);
  const pickFile = () => { let r = rng() * wSum; for (let i = 0; i < files.length; i++) { r -= weights[i]; if (r <= 0) return i; } return files.length - 1; };
  const x0 = Math.min(S.x[0], S.x[1]), x1 = Math.max(S.x[0], S.x[1]), z0 = Math.min(S.z[0], S.z[1]), z1 = Math.max(S.z[0], S.z[1]);
  const gap = Math.max(0.5, S.min_gap_m || 2), gap2 = gap * gap, grid = new Map(), perFile = files.map(() => []);
  const hMin = S.height_m[0], hMax = S.height_m[1], maxTries = (S.count || 0) * 30;
  let placed = 0;
  for (let t = 0; t < maxTries && placed < S.count; t++) {
    const x = x0 + rng() * (x1 - x0), z = z0 + rng() * (z1 - z0), cx = Math.floor(x / gap), cz = Math.floor(z / gap);
    let ok = true;
    for (let dx = -1; dx <= 1 && ok; dx++) for (let dz = -1; dz <= 1 && ok; dz++) {
      const cell = grid.get((cx + dx) + ',' + (cz + dz));
      if (!cell) continue;
      for (const q of cell) { const ex = q[0] - x, ez = q[1] - z; if (ex * ex + ez * ez < gap2) { ok = false; break; } }
    }
    if (!ok) continue;
    const key = cx + ',' + cz; if (!grid.has(key)) grid.set(key, []); grid.get(key).push([x, z]);
    const h = hMin + rng() * (hMax - hMin), iy = ROOM ? floorY(x, z) : (T ? terrainY(x, z) : 0);
    scatterInstances.push({ x, y: iy, z, h });
    const br = foliageRgb ? (0.92 + rng() * 0.16) : (0.8 + rng() * 0.3);
    perFile[pickFile()].push({ x, z, h, xz: 0.85 + rng() * 0.30, yaw: rng() * Math.PI * 2, br, hue: rng() * 2 - 1 });
    placed++;
  }
  const camPos = L.camera.pos || [0, 0, 0], lodFarM = S.lod_far_m != null ? Number(S.lod_far_m) : null;

  async function addGLBInstances(glbFile, list) {
    if (!list.length) return;
    const src = await loadGLB(glbFile), bb = new THREE.Box3().setFromObject(src), c = bb.getCenter(new THREE.Vector3());
    const meshH = Math.max(0.01, bb.max.y - bb.min.y), mCenter = new THREE.Matrix4().makeTranslation(-c.x, -bb.min.y, -c.z);
    const prims = []; src.traverse((o) => { if (o.isMesh) prims.push(o); });
    const metrics = (taper !== 0 || widthScale !== 1) ? getTreeMetrics(glbFile, prims, mCenter) : null;
    for (let pi = 0; pi < prims.length; pi++) {
      const prim = prims[pi], isTop = isTopSlabNode(prim, src), mPrim = mCenter.clone().multiply(prim.matrixWorld);
      const geo = getTaperedGeometry(glbFile, pi, prim.geometry, mPrim, metrics, taper, widthScale);
      const baseMat = (Array.isArray(prim.material) ? prim.material[0] : prim.material).clone();
      const alphaMasked = isAlphaMasked(baseMat);
      if (alphaMasked) { styleSlabFoliageMaterial(baseMat); if (!applyFoliageColorMultiplier(baseMat, glbFile, foliageRgb)) baseMat.color.multiply(tint); }
      else { baseMat.metalness = 0; baseMat.roughness = 0.9; baseMat.side = THREE.DoubleSide; baseMat.color.multiply(tint); }
      baseMat.needsUpdate = true;
      const im = new THREE.InstancedMesh(geo, baseMat, list.length);
      im.frustumCulled = false; im.castShadow = true; im.receiveShadow = true;
      if (alphaMasked) im.customDepthMaterial = makeAlphaDepthMaterial(baseMat);
      for (let i = 0; i < list.length; i++) {
        const it = list[i], sy = it.h / meshH, sxz = sy * it.xz;
        const iy = ROOM ? floorY(it.x, it.z) : ((T ? terrainY(it.x, it.z) : 0) - 0.3);
        scatterBox.expandByPoint(vP.set(it.x, iy, it.z)); scatterBox.expandByPoint(vP.set(it.x, iy + it.h, it.z));
        vP.set(it.x, iy, it.z); qY.setFromAxisAngle(up, it.yaw); vS.set(sxz, sy, sxz);
        mInst.compose(vP, qY, vS); mFull.multiplyMatrices(mInst, mPrim);
        im.setMatrixAt(i, mFull); im.setColorAt(i, cTmp.setScalar(it.br));
      }
      im.instanceMatrix.needsUpdate = true; if (im.instanceColor) im.instanceColor.needsUpdate = true;
      if (isTop) { im.visible = false; staticTopSlabMeshes.push(im); }
      if (/table/i.test(glbFile || '')) { tableReflObjs.push(im); registerReflMaterials(im, tableReflMats); }
      applyUnderShade(im, glbFile || '');
      if (/chair/i.test(glbFile || '')) registerReflMaterials(im, chairReflMats);
      if (WOOD_RE.test(glbFile || '')) registerWoodGrain(im);
      scene.add(im);
    }
  }

  await Promise.all(files.map(async (file, fi) => {
    const list = perFile[fi]; if (!list.length) return;
    if (file.toLowerCase().endsWith('.png')) {
      const { tex, aspect } = await loadCard(file), geo = buildCardGeometry(aspect);
      const mat = new THREE.MeshStandardMaterial({ map: tex, alphaTest: 0.5, alphaToCoverage: true, side: THREE.DoubleSide, roughness: 1, metalness: 0, color: '#ffffff', fog: true });
      if (!applyFoliageColorMultiplier(mat, file, foliageRgb)) mat.color.copy(tint);
      mat.onBeforeCompile = (sh) => {
        sh.fragmentShader = sh.fragmentShader.replace('#include <map_fragment>', `#include <map_fragment>
          #ifdef USE_MAP
            vec2 cardTexSize = vec2(textureSize(map, 0)), cardDx = dFdx(vMapUv * cardTexSize), cardDy = dFdy(vMapUv * cardTexSize);
            float cardMip = max(0.0, 0.5 * log2(max(max(dot(cardDx, cardDx), dot(cardDy, cardDy)), 1e-6)));
            diffuseColor.a *= 1.0 + 0.6 * cardMip;
            diffuseColor.rgb *= mix(0.75, 1.0, clamp(vMapUv.y, 0.0, 1.0)) * mix(0.86, 1.0, smoothstep(0.0, 0.55, abs(vMapUv.x - 0.5) * 2.0));
          #endif`);
      };
      const im = new THREE.InstancedMesh(geo, mat, list.length);
      im.frustumCulled = false; im.castShadow = true; im.receiveShadow = false;
      im.customDepthMaterial = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, map: tex, alphaTest: 0.5 });
      for (let i = 0; i < list.length; i++) {
        const it = list[i], sy = it.h, sxz = it.h * it.xz, iy = ROOM ? floorY(it.x, it.z) : ((T ? terrainY(it.x, it.z) : 0) - 0.2);
        scatterBox.expandByPoint(vP.set(it.x, iy, it.z)); scatterBox.expandByPoint(vP.set(it.x, iy + it.h, it.z));
        vP.set(it.x, iy, it.z); qY.setFromAxisAngle(up, it.yaw); vS.set(sxz, sy, sxz);
        mInst.compose(vP, qY, vS); im.setMatrixAt(i, mInst);
        im.setColorAt(i, cTmp.setRGB(Math.max(0.8, it.br * (1 + 0.06 * it.hue)), Math.max(0.8, it.br * (1 + 0.02 * it.hue)), Math.max(0.8, it.br * (1 - 0.07 * it.hue))));
      }
      im.instanceMatrix.needsUpdate = true; if (im.instanceColor) im.instanceColor.needsUpdate = true;
      scene.add(im);
      return;
    }
    const farFile = (lodFarM != null && D.lod_far && D.lod_far[file]) ? D.lod_far[file] : null;
    if (farFile) {
      const nearList = [], farList = [];
      for (const it of list) {
        const iy = ROOM ? floorY(it.x, it.z) : (T ? terrainY(it.x, it.z) : 0);
        if (Math.hypot(it.x - camPos[0], iy - camPos[1], it.z - camPos[2]) > lodFarM) farList.push(it); else nearList.push(it);
      }
      await Promise.all([addGLBInstances(file, nearList), addGLBInstances(farFile, farList)]);
    } else { await addGLBInstances(file, list); }
  }));
}

// ---------- assets ----------
function byName(root, name) {
  let hit = null; root.traverse((o) => { if (!hit && o.name && o.name.toLowerCase().startsWith(name)) hit = o; }); return hit;
}
async function addAssets(A) {
  const g = cloneGLB(await loadGLB(A.file), false); scene.add(g); g.updateMatrixWorld(true);
  g.traverse((o) => { if (o.isMesh) o.castShadow = o.receiveShadow = true; });
  const lh = byName(g, 'lighthouse') || g;
  const bb = new THREE.Box3().setFromObject(lh), c = bb.getCenter(new THREE.Vector3()), base = new THREE.Vector3(c.x, bb.min.y, c.z);
  let target = A.lighthouse_pos ? new THREE.Vector3().fromArray(A.lighthouse_pos) : null;
  if (!target) {
    const piece = pieces[A.on_piece] || Object.values(pieces)[0];
    const pb = new THREE.Box3().setFromObject(piece), pc = pb.getCenter(new THREE.Vector3()), ps = pb.getSize(new THREE.Vector3());
    target = new THREE.Vector3(pc.x, pb.max.y, pc.z); let best = -Infinity;
    for (let x = pc.x - 0.3 * ps.x; x <= pc.x + 0.3 * ps.x; x += 1)
      for (let z = pc.z - 0.3 * ps.z; z <= pc.z + 0.3 * ps.z; z += 1) {
        const y = groundAt(x, z, [piece]); if (y !== null && y > best) { best = y; target.set(x, y, z); }
      }
  }
  target.y -= A.sink_m || 0;
  g.position.add(target.clone().sub(base)); g.updateMatrixWorld(true);
  LH.base.copy(target); LH.h = bb.max.y - bb.min.y;
  const host = pieces[A.on_piece];
  if (!ROOM) seatHost(host, lh, target.y, A.seat_piece !== false);
  for (const n of ['person', 'handrail']) {
    const o = byName(g, n); if (!o) continue;
    const ob = new THREE.Box3().setFromObject(o), oc = ob.getCenter(new THREE.Vector3());
    const y = groundAt(oc.x, oc.z, host ? [host] : rocks);
    if (y === null) { o.visible = false; continue; }
    const wp = o.getWorldPosition(new THREE.Vector3()); wp.y += y - ob.min.y;
    o.position.copy(o.parent.worldToLocal(wp)); o.updateMatrixWorld(true);
  }
  placedPieces.push(g); sceneBox.expandByObject(g); piecesBox.expandByObject(g);
}

// ---------- procedural cables & power strips ----------
function addCables() {
  const list = L.cables;
  if (!Array.isArray(list) || !list.length) return;
  for (const entry of list) {
    if (!entry || typeof entry !== 'object') continue;
    const group = new THREE.Group();
    group.name = entry.name || 'cable';
    const curves = [];

    for (const pItem of entry.paths || []) {
      const ptsRaw = Array.isArray(pItem) ? pItem : (pItem && Array.isArray(pItem.points) ? pItem.points : null);
      if (!ptsRaw || ptsRaw.length < 2) continue;
      const pts = ptsRaw.map((pt) => new THREE.Vector3(Number(pt[0]) || 0, Number(pt[1]) || 0, Number(pt[2]) || 0));
      const closed = !Array.isArray(pItem) && !!pItem.closed;
      const curve = new THREE.CatmullRomCurve3(pts, closed, 'catmullrom', 0.5);
      curves.push(curve);
      const radius = (!Array.isArray(pItem) && pItem.radius != null) ? Number(pItem.radius) : (entry.radius != null ? Number(entry.radius) : 0.004);
      const tubularSegs = (!Array.isArray(pItem) && pItem.segments != null)
        ? Math.max(8, Math.floor(Number(pItem.segments)))
        : Math.max(32, Math.min(256, pts.length * 14));
      const radialSegs = (!Array.isArray(pItem) && pItem.radial_segments != null)
        ? Math.max(4, Math.floor(Number(pItem.radial_segments)))
        : 8;
      const col = (!Array.isArray(pItem) && pItem.color) ? pItem.color : (entry.color || '#141414');
      const rough = (!Array.isArray(pItem) && pItem.roughness != null) ? Number(pItem.roughness) : (entry.roughness != null ? Number(entry.roughness) : 0.55);
      const mesh = new THREE.Mesh(
        new THREE.TubeGeometry(curve, tubularSegs, radius, radialSegs, closed),
        entry.matte ? new THREE.MeshLambertMaterial({ color: col }) : new THREE.MeshStandardMaterial({ color: col, roughness: rough, metalness: 0.08 })
      );
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      group.add(mesh);
    }

    for (const sw of entry.switches || []) {
      if (!sw || !Array.isArray(sw.pos) || sw.pos.length < 3) continue;
      const swPos = new THREE.Vector3(Number(sw.pos[0]) || 0, Number(sw.pos[1]) || 0, Number(sw.pos[2]) || 0);
      let sx = 0.022, sy = 0.062, sz = 0.018;
      if (Array.isArray(sw.size) && sw.size.length >= 3) {
        sx = Math.max(0.004, Number(sw.size[0]) || sx);
        sy = Math.max(0.008, Number(sw.size[1]) || sy);
        sz = Math.max(0.004, Number(sw.size[2]) || sz);
      } else if (Array.isArray(sw.size) && sw.size.length === 2) {
        sx = sz = Math.max(0.004, Number(sw.size[0]) || sx);
        sy = Math.max(0.008, Number(sw.size[1]) || sy);
      } else if (typeof sw.size === 'number' && sw.size > 0) {
        sx = sz = sw.size;
        sy = sw.size * 2.6;
      }
      const r = Math.max(0.002, 0.5 * Math.min(sx, sz));
      const len = Math.max(0.001, sy - 2 * r);
      const swMesh = new THREE.Mesh(
        new THREE.CapsuleGeometry(r, len, 8, 12),
        new THREE.MeshStandardMaterial({
          color: sw.color || '#181818',
          roughness: sw.roughness != null ? Number(sw.roughness) : 0.45,
          metalness: 0.1,
        })
      );
      swMesh.scale.set(sx / (2 * r), 1, sz / (2 * r));
      swMesh.position.copy(swPos);
      if (Array.isArray(sw.dir) && sw.dir.length >= 3) {
        const dVec = new THREE.Vector3(Number(sw.dir[0]) || 0, Number(sw.dir[1]) || 0, Number(sw.dir[2]) || 0);
        if (dVec.lengthSq() > 1e-8) swMesh.quaternion.setFromUnitVectors(_up, dVec.normalize());
      } else if (curves.length) {
        let bestD2 = 0.04 * 0.04, bestTan = null;
        for (const c of curves) {
          for (let k = 0; k <= 48; k++) {
            const t = k / 48;
            const d2 = c.getPoint(t).distanceToSquared(swPos);
            if (d2 < bestD2) { bestD2 = d2; bestTan = c.getTangent(t); }
          }
        }
        if (bestTan && bestTan.lengthSq() > 1e-8) {
          if (bestTan.y < 0) bestTan.negate();
          swMesh.quaternion.setFromUnitVectors(_up, bestTan.normalize());
        }
      }
      swMesh.castShadow = true;
      swMesh.receiveShadow = true;
      group.add(swMesh);
    }

    const strips = [];
    if (entry.power_strip) strips.push(entry.power_strip);
    if (Array.isArray(entry.power_strips)) strips.push(...entry.power_strips);
    for (const ps of strips) {
      if (!ps || typeof ps !== 'object') continue;
      const pos = Array.isArray(ps.pos) ? ps.pos : [0, 0, 0];
      const px = Number(pos[0]) || 0, pz = Number(pos[2]) || 0;
      const baseY = (ROOM ? floorY(px, pz) : (HAS_TERRAIN ? terrainY(px, pz) : 0)) + (Number(pos[1]) || 0);
      const sz = Array.isArray(ps.size) && ps.size.length >= 3 ? ps.size : [0.16, 0.022, 0.10];
      const w = Math.max(0.03, Number(sz[0]) || 0.16);
      const h = Math.max(0.008, Number(sz[1]) || 0.022);
      const d = Math.max(0.03, Number(sz[2]) || 0.10);
      const yaw = rad(Number(ps.yaw_deg) || 0);
      const sockets = Math.max(1, Math.floor(Number(ps.sockets ?? 3)));

      const psGroup = new THREE.Group();
      psGroup.position.set(px, baseY, pz);
      psGroup.rotation.y = yaw;

      const frameMesh = new THREE.Mesh(
        new THREE.BoxGeometry(w, h * 0.55, d),
        new THREE.MeshStandardMaterial({ color: ps.frame_color || '#8c8578', roughness: 0.55, metalness: 0.18 })
      );
      frameMesh.position.y = h * 0.275;
      psGroup.add(frameMesh);

      const bodyMesh = new THREE.Mesh(
        new THREE.BoxGeometry(w * 0.86, h, d * 0.80),
        new THREE.MeshStandardMaterial({ color: ps.color || '#e4e1d9', roughness: 0.42, metalness: 0.04 })
      );
      bodyMesh.position.y = h * 0.5;
      psGroup.add(bodyMesh);

      const wellMat = new THREE.MeshStandardMaterial({ color: '#3a3a3d', roughness: 0.78, metalness: 0.05 });
      const holeMat = new THREE.MeshStandardMaterial({ color: '#0d0d0f', roughness: 0.9, metalness: 0.0 });
      const innerW = w * 0.72, cellW = innerW / sockets;
      const wellW = Math.min(cellW * 0.76, d * 0.52), wellD = Math.min(d * 0.56, wellW * 1.1);
      const socketXs = [];
      for (let si = 0; si < sockets; si++) {
        const sx = -0.5 * innerW + (si + 0.5) * cellW;
        socketXs.push(sx);
        const well = new THREE.Mesh(new THREE.BoxGeometry(wellW, 0.003, wellD), wellMat);
        well.position.set(sx, h + 0.0005, 0);
        psGroup.add(well);
        for (const side of [-1, 1]) {
          const hole = new THREE.Mesh(new THREE.CylinderGeometry(0.0022, 0.0022, 0.0035, 8), holeMat);
          hole.position.set(sx + side * wellW * 0.2, h + 0.001, 0);
          psGroup.add(hole);
        }
      }

      if (ps.plug) {
        const pl = typeof ps.plug === 'object' ? ps.plug : {};
        const pSz = Array.isArray(pl.size) && pl.size.length >= 3 ? pl.size : [0.032, 0.040, 0.032];
        const pw = Math.max(0.012, Number(pSz[0]) || 0.032);
        const ph = Math.max(0.016, Number(pSz[1]) || 0.040);
        const pd = Math.max(0.012, Number(pSz[2]) || 0.032);
        const pMat = new THREE.MeshStandardMaterial({
          color: pl.color || '#141414',
          roughness: pl.roughness != null ? Number(pl.roughness) : 0.45,
          metalness: 0.08,
        });
        const plugGroup = new THREE.Group();
        const plugBody = new THREE.Mesh(new THREE.CylinderGeometry(0.5 * pw, 0.52 * pw, ph, 14), pMat);
        plugBody.scale.set(1, 1, pd / pw);
        plugBody.position.y = ph * 0.5;
        plugGroup.add(plugBody);
        const neckR = Math.min(pw, pd);
        const plugNeck = new THREE.Mesh(new THREE.CylinderGeometry(0.14 * neckR, 0.24 * neckR, ph * 0.40, 10), pMat);
        plugNeck.position.y = ph + ph * 0.20;
        plugGroup.add(plugNeck);

        if (Array.isArray(pl.pos) && pl.pos.length >= 3) {
          const wx = Number(pl.pos[0]) || 0, wz = Number(pl.pos[2]) || 0;
          if (Math.hypot(wx - px, wz - pz) <= Math.max(w, d) * 2.0) {
            const dx = wx - px, dz = wz - pz, cy = Math.cos(-yaw), sy = Math.sin(-yaw);
            plugGroup.position.set(dx * cy + dz * sy, h, -dx * sy + dz * cy);
          } else {
            plugGroup.position.set(wx, h, wz);
          }
        } else {
          const idx = pl.socket_index != null
            ? Math.min(sockets - 1, Math.max(0, Math.floor(Number(pl.socket_index))))
            : Math.floor(sockets / 2);
          plugGroup.position.set(socketXs[idx], h, 0);
        }
        psGroup.add(plugGroup);
      }

      psGroup.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
      group.add(psGroup);
    }

    scene.add(group);
  }
}

// ---------- views ----------
function findClearSpot(fx, fz, minDist = 2.5, maxRadius = 30.0) {
  const minD2 = minDist * minDist;
  const isClear = (x, z) => {
    for (let i = 0; i < scatterInstances.length; i++) {
      const dx = scatterInstances[i].x - x, dz = scatterInstances[i].z - z;
      if (dx * dx + dz * dz < minD2) return false;
    }
    return true;
  };
  if (isClear(fx, fz)) return [fx, fz];
  const stepR = maxRadius > 35 ? 1.0 : 0.5;
  for (let r = stepR; r <= maxRadius; r += stepR) {
    const steps = Math.max(8, Math.ceil((2 * Math.PI * r) / stepR));
    for (let k = 0; k < steps; k++) {
      const a = (k / steps) * Math.PI * 2, wx = fx + Math.cos(a) * r, wz = fz + Math.sin(a) * r;
      if (isClear(wx, wz)) return [wx, wz];
    }
  }
  return [fx, fz];
}
function clearAirCamPos(F, rx, rz, dist, fallbackH) {
  let cx = F.x + rx * dist, cz = F.z + rz * dist;
  const r8_2 = 64;
  const hasTrunkNear = (x, z) => {
    for (let i = 0; i < scatterInstances.length; i++) {
      const dx = scatterInstances[i].x - x, dz = scatterInstances[i].z - z;
      if (dx * dx + dz * dz < r8_2) return true;
    }
    return false;
  };
  for (let step = 0; step < 60 && hasTrunkNear(cx, cz); step++) { cx += rx * 5.0; cz += rz * 5.0; }
  let maxH = fallbackH, found = false;
  for (let i = 0; i < scatterInstances.length; i++) {
    const it = scatterInstances[i], dx = it.x - cx, dz = it.z - cz;
    if (dx * dx + dz * dz <= 3600 && (!found || it.h > maxH)) { maxH = it.h; found = true; }
  }
  return new THREE.Vector3(cx, (HAS_TERRAIN ? terrainY(cx, cz) : F.y) + maxH + 12, cz);
}

const views = ROOM ? ['Photo', 'Orbit', 'Drone', 'Walk', 'Top'] : ['Photo', 'Orbit', 'Back', 'Drone', 'Walk', 'Top'];
function setView(name) {
  const P = new THREE.Vector3().fromArray(CAM_POS), p = rad(L.camera.pitch_up_deg || 0);
  let pos, tgt, fov = 40;
  if (name === 'Photo' && HAS_EXPLICIT_CAM) {
    pos = P.clone();
    tgt = new THREE.Vector3().fromArray(CAM_TGT);
    fov = CAM_FOV;
  } else if (!ROOM && name !== 'Photo' && L.views && L.views[name] && L.views[name].position) {
    const vo = L.views[name]; pos = new THREE.Vector3().fromArray(vo.position); tgt = new THREE.Vector3().fromArray(vo.target || [0, 0, 0]); fov = Number(vo.fov || 50);
  } else if (ROOM && name !== 'Photo') {
    const b = roomBounds, midY = floorY(b.cx, b.cz) + 1.5;
    tgt = new THREE.Vector3(b.cx, midY, b.cz);
    // views: {Walk|Orbit|Drone|Top: {position, target, fov}} lets a scene place its own preset cameras
    if (L.views && L.views[name] && L.views[name].position) { const vo = L.views[name]; pos = new THREE.Vector3().fromArray(vo.position); tgt = new THREE.Vector3().fromArray(vo.target || [b.cx, midY, b.cz]); fov = Number(vo.fov || 50); }
    else if (name === 'Orbit') { pos = clampToRoom(new THREE.Vector3(b.cx + b.w * 0.35, Math.min(b.h - 0.6, midY + b.h * 0.35), b.cz + b.d * 0.35), 0.5); fov = 50; }
    else if (name === 'Drone') { pos = clampToRoom(new THREE.Vector3(b.cx, b.h - 0.4, b.cz + b.d * 0.32), 0.4); tgt = new THREE.Vector3(b.cx, floorY(b.cx, b.cz - b.d * 0.15) + 1.0, b.cz - b.d * 0.15); fov = 55; }
    else if (name === 'Walk') { const wx = b.cx, wz = b.cz + b.d * 0.25; pos = clampToRoom(new THREE.Vector3(wx, floorY(wx, wz) + 1.6, wz), 0.5); tgt = new THREE.Vector3(b.cx, floorY(b.cx, b.cz - b.d * 0.25) + 1.6, b.cz - b.d * 0.25); fov = 50; }
    else if (name === 'Top') { pos = clampToRoom(new THREE.Vector3(b.cx, b.h - 0.35, b.cz + 0.1), 0.35); tgt = new THREE.Vector3(b.cx, floorY(b.cx, b.cz), b.cz); fov = 65; }
    else {
      name = 'Photo'; pos = P.clone(); fov = CAM_FOV;
      tgt = HAS_EXPLICIT_CAM ? new THREE.Vector3().fromArray(CAM_TGT) : P.clone().add(new THREE.Vector3(0, Math.sin(p), -Math.cos(p)).multiplyScalar(10));
    }
  } else if (!ROOM && name !== 'Photo' && forestView) {
    const { F, H, viewDist, baseAng, walkPos } = forestView;
    const rotXZ = (deg) => { const a = baseAng + rad(deg); return [Math.sin(a), Math.cos(a)]; };
    if (name === 'Orbit') {
      const [rx, rz] = rotXZ(40);
      pos = BL ? clearAirCamPos(F, rx, rz, viewDist, H) : new THREE.Vector3(F.x + rx * viewDist, (HAS_TERRAIN ? terrainY(F.x + rx * viewDist, F.z + rz * viewDist) : F.y) + H + 12, F.z + rz * viewDist);
      tgt = new THREE.Vector3(F.x, F.y + 0.5 * H, F.z);
    } else if (name === 'Back') {
      const [rx, rz] = rotXZ(180);
      pos = BL ? clearAirCamPos(F, rx, rz, viewDist, H) : new THREE.Vector3(F.x + rx * viewDist, (HAS_TERRAIN ? terrainY(F.x + rx * viewDist, F.z + rz * viewDist) : F.y) + H + 12, F.z + rz * viewDist);
      tgt = new THREE.Vector3(F.x, F.y + 0.5 * H, F.z);
    } else if (name === 'Drone') {
      const [rx, rz] = rotXZ(0);
      if (BL) { const dh = 140 / Math.tan(rad(60)); pos = new THREE.Vector3(F.x + rx * dh, F.y + 140, F.z + rz * dh); tgt = F.clone(); }
      else { const cx = F.x + rx * 0.5 * viewDist, cz = F.z + rz * 0.5 * viewDist; pos = new THREE.Vector3(cx, Math.max(F.y, HAS_TERRAIN ? terrainY(cx, cz) : F.y) + H + 0.6 * viewDist, cz); tgt = F.clone(); }
    } else if (name === 'Walk') {
      const wy = (HAS_TERRAIN ? terrainY(walkPos[0], walkPos[1]) : 0) + coverHeightAt(walkPos[0], walkPos[1]) + 1.7;
      pos = new THREE.Vector3(walkPos[0], wy, walkPos[1]);
      tgt = pos.clone().add(new THREE.Vector3(0, Math.sin(rad(8)), -Math.cos(rad(8))).multiplyScalar(20));
      fov = 45;
    } else { tgt = F.clone(); pos = new THREE.Vector3(F.x, F.y + H + 0.8 * viewDist, F.z + 0.5); }
  } else if (!ROOM && name !== 'Photo' && outdoorBounds) {
    const { box: B, C, R } = outdoorBounds, bh = B.max.y - B.min.y;
    let dx = P.x - C.x, dz = P.z - C.z; if (Math.hypot(dx, dz) < 1e-4) { dx = 0; dz = 1; }
    const baseAng = Math.atan2(dx, dz);
    const rotXZ = (deg) => { const a = baseAng + rad(deg); return [Math.sin(a), Math.cos(a)]; };
    if (name === 'Orbit') { const [rx, rz] = rotXZ(35); tgt = new THREE.Vector3(C.x, B.min.y + 0.4 * bh, C.z); pos = new THREE.Vector3(C.x + rx * 1.9 * R, C.y + 0.45 * R, C.z + rz * 1.9 * R); }
    else if (name === 'Back') { const [rx, rz] = rotXZ(215); tgt = new THREE.Vector3(C.x, B.min.y + 0.4 * bh, C.z); pos = new THREE.Vector3(C.x + rx * 1.9 * R, C.y + 0.45 * R, C.z + rz * 1.9 * R); }
    else if (name === 'Drone') { const [rx, rz] = rotXZ(-50); tgt = C.clone(); pos = new THREE.Vector3(C.x + rx * 1.5 * R, B.max.y + 0.5 * R, C.z + rz * 1.5 * R); }
    else if (name === 'Walk') {
      const wx = P.x + 0.35 * (C.x - P.x), wz = P.z + 0.35 * (C.z - P.z);
      const gy = groundAt(wx, wz) ?? (HAS_SEA ? SEA_Y : 0);
      pos = new THREE.Vector3(wx, gy + coverHeightAt(wx, wz) + 1.7, wz);
      tgt = new THREE.Vector3(C.x, B.min.y + 0.5 * bh, C.z); fov = 45;
    } else if (name === 'Standing') {
      const [rx, rz] = rotXZ(0), sx = C.x + rx * 1.15 * R, sz = C.z + rz * 1.15 * R;
      const gy = groundAt(sx, sz) ?? (HAS_SEA ? SEA_Y : B.min.y);
      pos = new THREE.Vector3(sx, gy + coverHeightAt(sx, sz) + 1.7, sz);
      tgt = new THREE.Vector3(C.x, B.min.y + 0.4 * bh, C.z); fov = 45;
    } else { tgt = C.clone(); pos = new THREE.Vector3(C.x, B.max.y + 2.2 * R, C.z + Math.max(0.5, 0.001 * R)); }
  } else {
    name = 'Photo'; pos = P.clone(); fov = CAM_FOV;
    tgt = HAS_EXPLICIT_CAM
      ? new THREE.Vector3().fromArray(CAM_TGT)
      : P.clone().add(new THREE.Vector3(0, Math.sin(p), -Math.cos(p)).multiplyScalar(ROOM ? 10 : 60));
  }
  isPhotoView = (name === 'Photo');
  isExplicitPhotoView = (isPhotoView && HAS_EXPLICIT_CAM);
  camera.fov = fov;
  if (isExplicitPhotoView) {
    const dCam = pos.distanceTo(tgt);
    camera.near = 0.05;
    camera.far = Math.max(camera.far, dCam * 20, 2000);
    controls.minDistance = Math.min(controls.minDistance || 0, Math.max(0.01, dCam * 0.05));
    controls.maxDistance = Math.max(controls.maxDistance, dCam * 4, 100);
  }
  applyPhotoViewOffset(isPhotoView);
  // camera.roll_deg: the photo camera was not held level; roll applies to the photo view only
  { const rl = isExplicitPhotoView ? rad(Number(L.camera.roll_deg) || 0) : 0; camera.up.set(0, 1, 0); if (rl) camera.up.applyAxisAngle(tgt.clone().sub(pos).normalize(), rl); }
  camera.position.copy(pos); controls.target.copy(tgt);
  if (isExplicitPhotoView) {
    const prevDamp = controls.enableDamping;
    controls.enableDamping = false;
    controls.update();
    camera.position.copy(pos); controls.target.copy(tgt);
    controls.update();
    controls.enableDamping = prevDamp;
    camera.position.copy(pos);
    camera.lookAt(tgt);
  } else {
    controls.update();
  }
  if (coverState) coverState.dirty = true;
  document.querySelectorAll('#btns button').forEach((b) => b.classList.toggle('on', b.textContent === name));
  if (loaded) renderFrame();
}
for (const v of views) {
  const b = document.createElement('button'); b.textContent = v; b.onclick = () => setView(v);
  document.getElementById('btns').appendChild(b);
}
const panel = document.getElementById('panel');
const lightWrapEl = document.getElementById('lightWrap');
const lightToggleEl = document.getElementById('lightToggle');
function setUiVisible(show) {
  panel.style.display = show ? 'block' : 'none';
  if (lightWrapEl) {
    lightWrapEl.style.display = show ? 'flex' : 'none';
    if (!show) {
      lightWrapEl.classList.remove('open');
      if (lightToggleEl) {
        lightToggleEl.classList.remove('on');
        lightToggleEl.setAttribute('aria-expanded', 'false');
      }
    }
  }
}
if (new URLSearchParams(location.search).get('ui') === '1') setUiVisible(true);
addEventListener('keydown', (e) => {
  if (e.key === 'h' || e.key === 'H') setUiVisible(panel.style.display !== 'block');
});
const cmp = document.getElementById('cmp'), cmpBox = document.getElementById('cmpBox');
const refCtrl = document.getElementById('refCtrl'), refOpacity = document.getElementById('refOpacity'), refOpacityVal = document.getElementById('refOpacityVal');
const hasPhoto = !!(D.photo && D.photo.data);
if (hasPhoto) {
  cmp.src = 'data:image/jpeg;base64,' + D.photo.data;
} else if (refCtrl) {
  refCtrl.style.display = 'none';
}
function setReferenceOpacity(pct) {
  const v = Math.min(100, Math.max(0, Number(pct) || 0));
  cmp.style.opacity = String(v / 100);
  if (refOpacity) refOpacity.value = String(v);
  if (refOpacityVal) refOpacityVal.textContent = Math.round(v) + '%';
}
function setCompare(on) {
  const show = !!on && hasPhoto;
  cmp.style.display = show ? 'block' : 'none';
  if (cmpBox) cmpBox.checked = show;
  if (show) {
    setReferenceOpacity(refOpacity ? refOpacity.value : 50);
    setView('Photo');
  }
}
if (cmpBox) cmpBox.onchange = (e) => setCompare(e.target.checked);
if (refOpacity) {
  refOpacity.oninput = (e) => setReferenceOpacity(e.target.value);
  setReferenceOpacity(refOpacity.value);
}
if (refCtrl) {
  for (const ev of ['pointerdown', 'mousedown', 'touchstart', 'wheel']) {
    refCtrl.addEventListener(ev, (e) => e.stopPropagation());
  }
}
addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight; applyPhotoViewOffset(isPhotoView); renderer.setSize(innerWidth, innerHeight);
  if (coverState) coverState.dirty = true;
  if (gradeRT) { const dpr = renderer.getPixelRatio(); gradeRT.setSize(Math.max(1, Math.floor(innerWidth * dpr)), Math.max(1, Math.floor(innerHeight * dpr))); }
});

function setRotorRpm(rpm) {
  const r = Number(rpm) || 0;
  for (let i = 0; i < rotorEntries.length; i++) rotorEntries[i].info.rpm = r;
}

const V = window.__viewer = { scene, camera, renderer, controls, ready: false, error: null, setView, views, setCompare, grade: null, rotors: [], setRotorRpm, pieces, placedPieces, THREE };
let loaded = false, frames = 0, t0 = performance.now(), fps = 0, lastSceneTris = 0;
const clock = new THREE.Clock(), stat = document.getElementById('stat');
const frameHooks = [];
const showStat = () => { stat.textContent = lastSceneTris.toLocaleString() + ' triangles · ' + fps.toFixed(0) + ' fps'; };

const _qRotorSpin = new THREE.Quaternion();
function updateSceneForCamera() {
  U.uTime.value = clock.getElapsedTime();
  for (const fh of frameHooks) fh(U.uTime.value);
  controls.update();
  if (ROOM) {
    if (!isExplicitPhotoView) { clampToRoom(camera.position, 0.2); pushOutOfColliders(camera.position, 0.22); }
  } else {
    if (!isExplicitPhotoView) {
      let minY = HAS_SEA ? SEA_Y + 0.5 : -Infinity;
      if (HAS_TERRAIN) minY = Math.max(minY, terrainY(camera.position.x, camera.position.z) + coverHeightAt(camera.position.x, camera.position.z) + 0.8);
      if (camera.position.y < minY) camera.position.y = minY;
    }
    if (dome) dome.position.copy(camera.position);
    if (seaMesh) seaMesh.position.set(camera.position.x, SEA_Y, camera.position.z);
    if (seaNormTex) seaNormTex.offset.set(U.uTime.value * 0.012, U.uTime.value * 0.008);
    if (farLandMesh) farLandMesh.position.set(camera.position.x, SEA_Y, camera.position.z);
  }
  if (fogPatches.length) {
    const t = U.uTime.value, minX = (L.camera.pos ? L.camera.pos[0] : 0) - 420, spanX = 840;
    for (let i = 0; i < fogPatches.length; i++) {
      const fp = fogPatches[i];
      const nx = minX + ((((fp.baseX + 0.3 * t - minX) % spanX) + spanX) % spanX);
      fp.sprite.position.set(nx, (HAS_TERRAIN ? terrainY(nx, fp.z) : 0) + fp.hOff, fp.z);
    }
  }
  if (rotorEntries.length) {
    const t = U.uTime.value;
    for (let i = 0; i < rotorEntries.length; i++) {
      const r = rotorEntries[i];
      _qRotorSpin.setFromAxisAngle(r.dLocal, t * r.info.rpm * (Math.PI / 30));
      r.pivot.quaternion.copy(r.q0).multiply(_qRotorSpin);
    }
  }
  updatePlantLOD(false);
  updateCover(false);
}

function renderFrame() {
  updateSceneForCamera();
  const usePost = isPostActive();
  U.uLinearOut.value = usePost ? 1 : 0;
  if (usePost) {
    ensurePostPass();
    gradeMat.uniforms.uExposure.value = renderer.toneMappingExposure;
    gradeMat.uniforms.uContrast.value = postTweaks.contrast;
    gradeMat.uniforms.uSaturation.value = postTweaks.saturation;
    gradeMat.uniforms.uTemperature.value = postTweaks.temperature;
    gradeMat.uniforms.uGrain.value = postTweaks.grain; gradeMat.uniforms.uGrainTime.value = U.uTime.value;
    gradeMat.uniforms.uDof.value = isExplicitPhotoView ? postTweaks.dof : 0.0;  // depth of field belongs to the photo view only
    gradeMat.uniforms.uFocus.value = postTweaks.focus;
    gradeMat.uniforms.uNearFar.value.set(camera.near, camera.far); gradeMat.uniforms.uRes.value.set(gradeRT.width, gradeRT.height);
    renderer.setRenderTarget(gradeRT);
    renderer.render(scene, camera);
    lastSceneTris = renderer.info.render.triangles;
    gradeMat.uniforms.tScene.value = gradeRT.texture;
    renderer.setRenderTarget(null);
    renderer.render(gradeScene, gradeCam);
  } else {
    renderer.render(scene, camera);
    lastSceneTris = renderer.info.render.triangles;
  }
}

function measureGradeFromPhotoView() {
  if (!GRADE_ON) return;
  ensurePostPass();
  const vignette = Number(GRADE.vignette ?? 0) || 0, strength = Number(GRADE.strength ?? 0.75);
  if (!GRADE.match_photo || !D.photo_cdf) {
    gradeMat.uniforms.uStrength.value = 0; gradeMat.uniforms.uVignette.value = vignette;
    V.grade = { lut_ready: false, strength: 0 }; return;
  }
  setView('Photo'); updateSceneForCamera(); updatePlantLOD(true); updateCover(true);
  const w = 256, h = Math.max(1, Math.round(w / Math.max(0.1, camera.aspect)));
  const rtSceneSmall = new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType });
  const rtDisplaySmall = new THREE.WebGLRenderTarget(w, h, { type: THREE.UnsignedByteType });
  U.uLinearOut.value = 1;
  renderer.setRenderTarget(rtSceneSmall); renderer.render(scene, camera);
  gradeMat.uniforms.tScene.value = rtSceneSmall.texture; gradeMat.uniforms.uStrength.value = 0; gradeMat.uniforms.uVignette.value = 0;
  gradeMat.uniforms.uContrast.value = 1; gradeMat.uniforms.uSaturation.value = 1; gradeMat.uniforms.uTemperature.value = 0;
  gradeMat.uniforms.uExposure.value = renderer.toneMappingExposure;
  renderer.setRenderTarget(rtDisplaySmall); renderer.render(gradeScene, gradeCam);
  const buf = new Uint8Array(w * h * 4);
  renderer.readRenderTargetPixels(rtDisplaySmall, 0, 0, w, h, buf);
  renderer.setRenderTarget(null); rtSceneSmall.dispose(); rtDisplaySmall.dispose();
  const n = w * h;
  for (let c = 0; c < 3; c++) {
    const hist = new Uint32Array(256);
    for (let i = c; i < buf.length; i += 4) hist[buf[i]]++;
    const cdfR = new Float64Array(256), cdfP = D.photo_cdf[c], rawLut = new Float64Array(256), smLut = new Float64Array(256);
    for (let i = 0, acc = 0; i < 256; i++) { acc += hist[i]; cdfR[i] = acc / n; }
    for (let i = 0, j = 0; i < 256; i++) { while (j < 255 && cdfP[j] < cdfR[i]) j++; rawLut[i] = j; }
    for (let i = 0; i < 256; i++) { let s = 0; for (let k = -4; k <= 4; k++) s += rawLut[Math.min(255, Math.max(0, i + k))]; smLut[i] = s / 9; }
    for (let i = 0, prev = 0; i < 256; i++) { let v = Math.round(Math.min(255, Math.max(0, smLut[i]))); if (v < prev) v = prev; prev = v; lutData[i * 4 + c] = v; }
  }
  lutTex.needsUpdate = true;
  gradeMat.uniforms.tScene.value = gradeRT.texture; gradeMat.uniforms.uStrength.value = strength; gradeMat.uniforms.uVignette.value = vignette;
  gradeMat.uniforms.uContrast.value = postTweaks.contrast; gradeMat.uniforms.uSaturation.value = postTweaks.saturation; gradeMat.uniforms.uTemperature.value = postTweaks.temperature;
  V.grade = { lut_ready: true, strength };
}

function registerReflMaterials(root, targetList) {
  const cloned = new Map();
  const wrap = (src) => {
    if (!src || !(src.isMeshStandardMaterial || src.isMeshPhysicalMaterial)) return src;
    if (cloned.has(src)) return cloned.get(src);
    const m = src.clone();
    cloned.set(src, m);
    targetList.push({
      mat: m,
      roughness: m.roughness,
      roughnessMap: m.roughnessMap || null,
      envMap: m.envMap || null,
      envMapIntensity: m.envMapIntensity ?? 1.0,
    });
    return m;
  };
  root.traverse((o) => {
    if (!o.isMesh || !o.material) return;
    if (Array.isArray(o.material)) o.material = o.material.map(wrap);
    else o.material = wrap(o.material);
  });
}

function captureSceneReflection() {
  if (!tableReflMats.length && !chairReflMats.length) return null;
  if (!reflCubeRT) {
    reflCubeRT = new THREE.WebGLCubeRenderTarget(256, {
      type: THREE.HalfFloatType,
      generateMipmaps: true,
      minFilter: THREE.LinearMipmapLinearFilter,
    });
    const farDist = roomBounds ? Math.max(40, Math.hypot(roomBounds.w, roomBounds.h, roomBounds.d) * 2.5) : 500;
    reflCubeCam = new THREE.CubeCamera(0.05, farDist, reflCubeRT);
    reflPmremGen = new THREE.PMREMGenerator(renderer);
    reflPmremGen.compileCubemapShader();
  }
  const pos = new THREE.Vector3();
  const tBox = new THREE.Box3();
  for (const obj of tableReflObjs) tBox.expandByObject(obj);
  if (!tBox.isEmpty()) {
    tBox.getCenter(pos);
    pos.y = tBox.max.y + 0.08;
  } else if (roomBounds) {
    pos.set(roomBounds.cx, floorY(roomBounds.cx, roomBounds.cz) + 1.0, roomBounds.cz);
  } else if (!sceneBox.isEmpty()) {
    sceneBox.getCenter(pos);
  }
  reflCubeCam.position.copy(pos);

  const prevVis = tableReflObjs.map((o) => o.visible);
  for (const o of tableReflObjs) o.visible = false;
  const prevLin = U.uLinearOut.value;
  U.uLinearOut.value = 1;
  reflCubeCam.update(renderer, scene);
  U.uLinearOut.value = prevLin;
  for (let i = 0; i < tableReflObjs.length; i++) tableReflObjs[i].visible = prevVis[i];

  const oldRT = reflPmremRT;
  reflPmremRT = reflPmremGen.fromCubemap(reflCubeRT.texture);
  if (oldRT) oldRT.dispose();
  return reflPmremRT.texture;
}

function applyReflectionToList(list, val, reflTex) {
  const v = Math.min(1, Math.max(0, Number(val) || 0));
  const curSceneEnvInt = scene.environment ? (scene.environmentIntensity ?? 1.0) : 0.5;
  for (let i = 0; i < list.length; i++) {
    const rec = list[i], m = rec.mat;
    const prevEnv = m.envMap;
    const prevRMap = m.roughnessMap;
    if (v <= 0) {
      m.roughness = rec.roughness;
      m.roughnessMap = rec.roughnessMap;
      m.envMap = rec.envMap;
      m.envMapIntensity = rec.envMapIntensity;
    } else {
      const origR = Math.max(0.04, rec.roughness);
      const targetR = 0.035;
      m.roughness = origR * Math.pow(targetR / origR, v);
      m.roughnessMap = rec.roughnessMap;
      if (reflTex) m.envMap = reflTex;
      const baseEnv = Math.max(0.35, rec.envMapIntensity * curSceneEnvInt);
      m.envMapIntensity = baseEnv + (2.8 - baseEnv) * v;
    }
    if (m.envMap !== prevEnv || m.roughnessMap !== prevRMap) m.needsUpdate = true;
  }
}

function initLightTweaks() {
  const wrap = document.getElementById('lightWrap');
  const toggleBtn = document.getElementById('lightToggle');
  const slidersEl = document.getElementById('lightSliders');
  const resetBtn = document.getElementById('lightReset');
  const copyBtn = document.getElementById('lightCopy');
  if (!wrap || !toggleBtn || !slidersEl) return;

  for (const ev of ['pointerdown', 'pointermove', 'pointerup', 'mousedown', 'mouseup', 'touchstart', 'touchmove', 'wheel', 'keydown', 'keyup', 'click']) {
    wrap.addEventListener(ev, (e) => {
      if ((ev === 'keydown' || ev === 'keyup') && (e.key === 'h' || e.key === 'H')) return;
      e.stopPropagation();
    });
  }
  toggleBtn.addEventListener('click', () => {
    const open = wrap.classList.toggle('open');
    toggleBtn.classList.toggle('on', open);
    toggleBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
  });

  baseEnvIntensity = scene.environment ? (scene.environmentIntensity ?? 1.0) : 0;
  const ltCfg = (L.light_tweaks && typeof L.light_tweaks === 'object') ? L.light_tweaks : {};
  const pickNum = (k, fallback, alsoLighting = true) => {
    if (ltCfg[k] != null && Number.isFinite(Number(ltCfg[k]))) return Number(ltCfg[k]);
    if (alsoLighting && LIGHTING[k] != null && Number.isFinite(Number(LIGHTING[k]))) return Number(LIGHTING[k]);
    return fallback;
  };

  const aimLight = (ROOM && primaryLight && primaryLight.target) ? primaryLight : null;
  let aimPos = null, aimInitTarget = null, aimDist = 1, initAzDeg = 0, initElDeg = 30;
  if (aimLight) {
    aimPos = aimLight.position.clone();
    aimInitTarget = aimLight.target.position.clone();
    const d = aimInitTarget.clone().sub(aimPos);
    aimDist = Math.max(0.01, d.length());
    initAzDeg = THREE.MathUtils.radToDeg(Math.atan2(d.x, d.z));
    initElDeg = THREE.MathUtils.radToDeg(Math.atan2(-d.y, Math.hypot(d.x, d.z)));
  }
  const spotLight = (ROOM && primaryLight && primaryLight.isSpotLight) ? primaryLight : null;
  const initAngleRad = spotLight ? spotLight.angle : rad(45);
  const initAngleDeg = spotLight ? THREE.MathUtils.radToDeg(initAngleRad) : 45;
  const initPenumbra = spotLight ? spotLight.penumbra : 0.5;

  // --- window outer glow: additive halo planes in front of each wall opening ---
  const outerGlowMats = [];
  if (ROOM && Array.isArray(ROOM.openings) && ROOM.openings.length && Array.isArray(ROOM.x) && Array.isArray(ROOM.z)) {
    const cv = document.createElement('canvas'); cv.width = cv.height = 256;
    const cx2 = cv.getContext('2d'), img = cx2.createImageData(256, 256);
    const haloTexFor = (w, h, m) => {
      const W = w + 2 * m, H = h + 2 * m;
      for (let j = 0; j < 256; j++) for (let i = 0; i < 256; i++) {
        const px = (i + 0.5) / 256 * W - W / 2, py = (j + 0.5) / 256 * H - H / 2;
        const dx = Math.max(Math.abs(px) - w / 2, 0), dy = Math.max(Math.abs(py) - h / 2, 0);
        const d = Math.hypot(dx, dy) / m;
        const edge = Math.max(0, 1 - d);
        const a = d <= 0 ? 0.2 : 0.2 * edge * edge * edge + 0.5 * Math.exp(-d * 6.0) * edge;
        const k = (j * 256 + i) * 4; img.data[k] = img.data[k + 1] = img.data[k + 2] = 255; img.data[k + 3] = Math.round(255 * Math.min(1, a));
      }
      cx2.putImageData(img, 0, 0);
      const c2 = document.createElement('canvas'); c2.width = c2.height = 256; c2.getContext('2d').drawImage(cv, 0, 0);
      const t = new THREE.CanvasTexture(c2); t.colorSpace = THREE.NoColorSpace; return t;
    };
    const xMin = Math.min(ROOM.x[0], ROOM.x[1]), xMax = Math.max(ROOM.x[0], ROOM.x[1]);
    const zMin = Math.min(ROOM.z[0], ROOM.z[1]), zMax = Math.max(ROOM.z[0], ROOM.z[1]);
    for (const op of ROOM.openings) {
      const w = Number(op.width) || 1, h = Number(op.height) || 1, m = Math.max(0.6, Math.min(w, h) * 0.9);
      const along = Number(op.x ?? op.z ?? 0), yMid = (Number(op.y) || 0) + h / 2, wall = String(op.wall || 'back');
      const mat = new THREE.MeshBasicMaterial({ map: haloTexFor(w, h, m), color: new THREE.Color(1.0, 0.95, 0.84), transparent: true,
        blending: THREE.AdditiveBlending, depthWrite: false, fog: false, opacity: 0 });
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w + 2 * m, h + 2 * m), mat);
      const off = 0.06;
      if (wall === 'front') { mesh.position.set(along, yMid, zMax - off); mesh.rotation.y = Math.PI; }
      else if (wall === 'left') { mesh.position.set(xMin + off, yMid, along); mesh.rotation.y = Math.PI / 2; }
      else if (wall === 'right') { mesh.position.set(xMax - off, yMid, along); mesh.rotation.y = -Math.PI / 2; }
      else { mesh.position.set(along, yMid, zMin + off); }
      mesh.renderOrder = 50; mesh.visible = false; mesh.castShadow = false; mesh.receiveShadow = false;
      scene.add(mesh); outerGlowMats.push({ mat, mesh });
    }
  }
  // --- lamp shadows on the table: planar projected silhouettes with their own strength and direction ---
  const lampShadow = { meshes: [], mat: null, planeY: 0, defAz: 0, el: rad(40) };
  if (lampHolders.length && tableReflObjs.length) {
    const tb = new THREE.Box3(); for (const o of tableReflObjs) tb.expandByObject(o);
    lampShadow.planeY = tb.max.y + 0.004;
    const tc = tb.getCenter(new THREE.Vector3());
    if (primaryLight && primaryLight.position) {
      const d = new THREE.Vector3(tc.x, tb.max.y, tc.z).sub(primaryLight.position);
      if (d.y < -0.05) { lampShadow.defAz = THREE.MathUtils.radToDeg(Math.atan2(d.x, d.z)); lampShadow.el = Math.max(rad(15), Math.min(rad(75), Math.atan2(-d.y, Math.hypot(d.x, d.z)))); }
    }
    lampShadow.mat = new THREE.MeshBasicMaterial({ color: 0x0c0906, transparent: true, opacity: 0.5, depthWrite: false, side: THREE.DoubleSide, fog: false,
      polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
      stencilWrite: true, stencilRef: 1, stencilFunc: THREE.NotEqualStencilFunc, stencilZPass: THREE.ReplaceStencilOp,
      clippingPlanes: [ new THREE.Plane(new THREE.Vector3(1, 0, 0), -tb.min.x), new THREE.Plane(new THREE.Vector3(-1, 0, 0), tb.max.x),
                        new THREE.Plane(new THREE.Vector3(0, 0, 1), -tb.min.z), new THREE.Plane(new THREE.Vector3(0, 0, -1), tb.max.z) ] });
    for (const holder of lampHolders) {
      holder.updateMatrixWorld(true);
      holder.traverse((o) => {
        if (!o.isMesh || o.isInstancedMesh) return;
        o.castShadow = false;
        const sm = new THREE.Mesh(o.geometry, lampShadow.mat);
        sm.matrixAutoUpdate = false; sm.frustumCulled = false; sm.renderOrder = 40; sm.userData.src = o;
        scene.add(sm); lampShadow.meshes.push(sm);
      });
    }
    for (const sh of shadowLights) if (sh.light.shadow) sh.light.shadow.needsUpdate = true;
  }
  const _lsP = new THREE.Matrix4();
  function updateLampShadows(strength, azDeg) {
    if (!lampShadow.mat) return;
    const az = rad(azDeg), ce = Math.cos(lampShadow.el), dy = -Math.sin(lampShadow.el);
    const kx = Math.sin(az) * ce / dy, kz = Math.cos(az) * ce / dy, h = lampShadow.planeY;
    _lsP.set(1, -kx, 0, kx * h,  0, 0, 0, h,  0, -kz, 1, kz * h,  0, 0, 0, 1);
    for (const sm of lampShadow.meshes) { sm.matrix.multiplyMatrices(_lsP, sm.userData.src.matrixWorld); sm.matrixWorldNeedsUpdate = true; sm.visible = strength > 0.001; }
    lampShadow.mat.opacity = Math.min(0.95, Math.max(0, strength) * 0.8);
  }

  const startExp = pickNum('exposure', renderer.toneMappingExposure, false);
  const startDaylight = pickNum('window_daylight', primaryLight ? primaryLightBase : 1.0, true);
  const defaults = {
    exposure: startExp,
    contrast: pickNum('contrast', 1.0, true),
    saturation: pickNum('saturation', 1.0, true),
    temperature: pickNum('temperature', 0.0, true),
    ambient: pickNum('ambient', 1.0, false),
    window_daylight: startDaylight,
    window_glow: pickNum('window_glow', 1.0, true),
    lamp_light: pickNum('lamp_light', 1.0, true),
    shadow_strength: pickNum('shadow_strength', 1.0, true),
    table_reflection: pickNum('table_reflection', 0.0, true),
    chair_reflection: pickNum('chair_reflection', 0.0, true),
    film_grain: pickNum('film_grain', 0.0, true),
    depth_of_field: pickNum('depth_of_field', 0.0, true),
    focus_distance_m: pickNum('focus_distance_m', 8.0, true),
  };
  if (outerGlowMats.length) defaults.window_outer_glow = pickNum('window_outer_glow', 0.0, true);
  if (lampShadow.mat) {
    defaults.lamp_shadow_strength = pickNum('lamp_shadow_strength', 0.6, true);
    defaults.lamp_shadow_dir_deg = pickNum('lamp_shadow_dir_deg', Math.round(lampShadow.defAz), true);
  }
  if (woodRoots.length) defaults.wood_grain = pickNum('wood_grain', 1.0, true);
  if (aimLight) {
    defaults.window_light_dir_deg = pickNum('window_light_dir_deg', initAzDeg, true);
    defaults.window_light_angle_deg = pickNum('window_light_angle_deg', initElDeg, true);
  }
  if (spotLight) {
    defaults.window_light_width_deg = pickNum('window_light_width_deg', initAngleDeg, true);
    defaults.window_light_edge_softness = pickNum('window_light_edge_softness', initPenumbra, true);
  }

  const daylightRef = Math.max(primaryLightBase, startDaylight, 1.0);
  const daylightMax = daylightRef >= 50 ? Math.ceil(daylightRef * 3 / 10) * 10 : Math.max(10, Math.ceil(daylightRef * 3));
  const daylightStep = daylightMax >= 100 ? 1 : (daylightMax >= 20 ? 0.2 : 0.05);
  const daylightDec = daylightStep >= 1 ? 0 : (daylightStep >= 0.1 ? 1 : 2);
  const expMax = Math.max(3.0, Math.ceil(startExp * 2.5 * 2) / 2);

  const specs = [
    { key: 'exposure', label: 'Exposure', min: 0.1, max: expMax, step: 0.02, dec: 2 },
    { key: 'contrast', label: 'Contrast', min: 0.5, max: 2.0, step: 0.02, dec: 2 },
    { key: 'saturation', label: 'Saturation', min: 0.0, max: 2.0, step: 0.02, dec: 2 },
    { key: 'temperature', label: 'Temperature (cool/warm)', min: -1.0, max: 1.0, step: 0.02, dec: 2 },
    { key: 'ambient', label: 'Ambient light', min: 0.0, max: 2.5, step: 0.02, dec: 2 },
    { key: 'window_daylight', label: ROOM ? 'Window daylight' : 'Sun / daylight', min: 0.0, max: daylightMax, step: daylightStep, dec: daylightDec },
    { key: 'window_glow', label: 'Window glow', min: 0.0, max: 3.0, step: 0.05, dec: 2 },
    { key: 'lamp_light', label: 'Lamp light', min: 0.0, max: 3.0, step: 0.05, dec: 2 },
    { key: 'shadow_strength', label: 'Shadow strength', min: 0.0, max: 1.0, step: 0.02, dec: 2 },
    { key: 'table_reflection', label: 'Table reflection', min: 0.0, max: 1.0, step: 0.01, dec: 2 },
    { key: 'chair_reflection', label: 'Chair reflection', min: 0.0, max: 1.0, step: 0.01, dec: 2 },
  ];
  if (outerGlowMats.length) specs.splice(specs.findIndex((s) => s.key === 'window_glow') + 1, 0,
    { key: 'window_outer_glow', label: 'Window outer glow', min: 0.0, max: 2.0, step: 0.02, dec: 2 });
  if (lampShadow.mat) specs.splice(specs.findIndex((s) => s.key === 'shadow_strength') + 1, 0,
    { key: 'lamp_shadow_strength', label: 'Lamp shadow strength', min: 0.0, max: 1.0, step: 0.02, dec: 2 },
    { key: 'lamp_shadow_dir_deg', label: 'Lamp shadow direction', min: -180, max: 180, step: 1, dec: 0, unit: '°' });
  if (woodRoots.length) specs.push({ key: 'wood_grain', label: 'Wood grain', min: 0.0, max: 3.0, step: 0.05, dec: 2 });
  specs.push({ key: 'film_grain', label: 'Film grain', min: 0.0, max: 1.0, step: 0.01, dec: 2 });
  specs.push({ key: 'depth_of_field', label: 'Depth of field (blur)', min: 0.0, max: 3.0, step: 0.01, dec: 2 });
  specs.push({ key: 'focus_distance_m', label: 'Focus distance', min: 0.3, max: 40.0, step: 0.1, dec: 1, unit: ' m' });
  // Glossy floor: view-dependent reflection of the bright window on the tiles (additive, fades with blur)
  const floorRefl = { mat: null };
  if (ROOM && Array.isArray(ROOM.openings) && ROOM.openings.length && Array.isArray(ROOM.z) && Array.isArray(ROOM.x)) {
    const op = ROOM.openings[0], ow = Number(op.width || 1.5), oh = Number(op.height || 3), oy = Number(op.y || 0);
    const zb = Math.min(ROOM.z[0], ROOM.z[1]), zf = Math.max(ROOM.z[0], ROOM.z[1]);
    const xa = Math.min(ROOM.x[0], ROOM.x[1]), xb = Math.max(ROOM.x[0], ROOM.x[1]);
    const mat = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3,
      uniforms: { uAmt: { value: 0 }, uWin: { value: new THREE.Vector4(Number(op.x || 0), oy + oh / 2, ow / 2, oh / 2) }, uZ: { value: zb } },
      vertexShader: `varying vec3 vW; void main() { vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`,
      fragmentShader: `uniform float uAmt; uniform vec4 uWin; uniform float uZ; varying vec3 vW;
float h21(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float vn(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h21(i), h21(i + vec2(1, 0)), f.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), f.x), f.y); }
void main() {
  vec3 v = normalize(vW - cameraPosition); vec3 r = vec3(v.x, -v.y, v.z);
  if (r.z > -0.01) discard;
  float t = (uZ - vW.z) / r.z; vec3 h = vW + r * t;
  float blur = 0.10 + 0.05 * t;
  float mx = 1.0 - smoothstep(uWin.z - blur * 0.5, uWin.z + blur, abs(h.x - uWin.x));
  float my = 1.0 - smoothstep(uWin.w - blur, uWin.w + blur * 2.5, abs(h.y - uWin.y));
  float fr = 0.06 + 0.94 * pow(1.0 - clamp(-v.y, 0.0, 1.0), 4.0);
  float wear = 0.55 + 0.45 * vn(vW.xz * 7.0) * (0.6 + 0.4 * vn(vW.xz * 31.0));
  gl_FragColor = vec4(vec3(0.80, 0.90, 1.0) * mx * my * fr * wear * uAmt * 3.0, 1.0);
}`,
    });
    const m = new THREE.Mesh(new THREE.PlaneGeometry(xb - xa, zf - zb), mat);
    m.rotation.x = -Math.PI / 2; m.position.set((xa + xb) / 2, 0.003, (zb + zf) / 2); m.renderOrder = 3; m.frustumCulled = false;
    scene.add(m); floorRefl.mat = mat; floorRefl.mesh = m;
    defaults.floor_reflection = pickNum('floor_reflection', 0.0, true);
    specs.push({ key: 'floor_reflection', label: 'Window reflection on floor', min: 0.0, max: 2.0, step: 0.01, dec: 2 });
  }
  // Dust in the window light: a soft shaft (stacked additive slices) plus drifting motes, following the light direction
  const dustFx = { uni: null };
  if (ROOM && Array.isArray(ROOM.openings) && ROOM.openings.length && Array.isArray(ROOM.z) && aimLight) {
    const op = ROOM.openings[0];
    const ow = Number(op.width || 1.5), oh = Number(op.height || 3), oy = Number(op.y || 0);
    const z0 = Math.min(ROOM.z[0], ROOM.z[1]) + 0.05;
    const uni = {
      uDustOrigin: { value: new THREE.Vector3(Number(op.x || 0), oy + oh * 0.5, z0) },
      uDustDir: { value: new THREE.Vector3(0, -0.5, 0.86) },
      uDustSize: { value: new THREE.Vector2(ow * 0.86, oh * 0.9) },
      uDustLen: { value: 7.5 }, uDustAmt: { value: 0 }, uDustTime: U.uTime,
    };
    const common = `uniform vec3 uDustOrigin; uniform vec3 uDustDir; uniform vec2 uDustSize; uniform float uDustLen; uniform float uDustTime;
vec3 dustPos(vec2 uv, float t) { float sp = 1.0 + 0.22 * t; return uDustOrigin + vec3(uv.x * uDustSize.x * sp, uv.y * uDustSize.y * sp, 0.0) + uDustDir * (t * uDustLen); }`;
    const SL = 36, slicePos = [], sliceIdx = [];
    for (let i = 0; i < SL; i++) {
      const t = (i + 0.5) / SL, b = i * 4;
      slicePos.push(-0.5, -0.5, t, 0.5, -0.5, t, 0.5, 0.5, t, -0.5, 0.5, t);
      sliceIdx.push(b, b + 1, b + 2, b, b + 2, b + 3);
    }
    const sg = new THREE.BufferGeometry();
    sg.setAttribute('position', new THREE.Float32BufferAttribute(slicePos, 3)); sg.setIndex(sliceIdx);
    const shaft = new THREE.Mesh(sg, new THREE.ShaderMaterial({
      uniforms: uni, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
      vertexShader: common + `
varying vec2 vUv; varying float vT; varying vec3 vW;
void main() { vUv = position.xy; vT = position.z; vW = dustPos(position.xy, position.z); gl_Position = projectionMatrix * viewMatrix * vec4(vW, 1.0); }`,
      fragmentShader: `uniform float uDustAmt; varying vec2 vUv; varying float vT; varying vec3 vW;
void main() {
  if (vW.y < 0.0) discard;
  vec2 e = smoothstep(vec2(0.5), vec2(0.5 - 0.10 - 0.25 * vT), abs(vUv));
  float mull = 1.0 - 0.45 * (1.0 - smoothstep(0.0, 0.05 + 0.12 * vT, abs(vUv.x))) ;
  float a = e.x * e.y * mull * pow(1.0 - vT, 1.3) * smoothstep(0.0, 0.06, vT);
  gl_FragColor = vec4(vec3(1.0, 0.93, 0.78) * a * uDustAmt * 0.05, 1.0);
}`,
    }));
    shaft.frustumCulled = false; shaft.renderOrder = 6;
    const NP = 2600, pp = new Float32Array(NP * 3), ps = new Float32Array(NP);
    let sd = 1234567; const rnd = () => ((sd = (sd * 1664525 + 1013904223) >>> 0) / 4294967296);
    for (let i = 0; i < NP; i++) { pp[i * 3] = rnd() - 0.5; pp[i * 3 + 1] = rnd() - 0.5; pp[i * 3 + 2] = rnd(); ps[i] = rnd(); }
    const pg = new THREE.BufferGeometry();
    pg.setAttribute('position', new THREE.BufferAttribute(pp, 3)); pg.setAttribute('aSeed', new THREE.BufferAttribute(ps, 1));
    const motes = new THREE.Points(pg, new THREE.ShaderMaterial({
      uniforms: uni, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      vertexShader: common + `
attribute float aSeed; varying float vA;
void main() {
  float ph = aSeed * 6.2831;
  vec2 uv = position.xy + 0.02 * vec2(sin(uDustTime * 0.11 + ph), cos(uDustTime * 0.09 + ph * 1.7));
  float t = fract(position.z + uDustTime * 0.004 * (0.4 + aSeed));
  vec3 w = dustPos(uv, t) + 0.05 * vec3(sin(uDustTime * 0.23 + ph * 3.1), sin(uDustTime * 0.17 + ph * 2.3), cos(uDustTime * 0.19 + ph));
  vec2 e = smoothstep(vec2(0.5), vec2(0.38), abs(uv));
  vA = e.x * e.y * pow(1.0 - t, 0.8) * smoothstep(0.0, 0.05, t) * (0.45 + 0.55 * sin(uDustTime * (0.6 + aSeed) + ph * 5.0)) * step(0.02, w.y);
  vec4 mv = viewMatrix * vec4(w, 1.0);
  gl_PointSize = clamp((1.2 + 2.2 * aSeed) * 5.0 / max(0.3, -mv.z), 1.0, 3.5);
  gl_Position = projectionMatrix * mv;
}`,
      fragmentShader: `uniform float uDustAmt; varying float vA;
void main() { float d = length(gl_PointCoord - 0.5); float a = smoothstep(0.5, 0.1, d) * vA * uDustAmt; gl_FragColor = vec4(vec3(1.0, 0.94, 0.8) * a * 0.55, 1.0); }`,
    }));
    motes.frustumCulled = false; motes.renderOrder = 7;
    scene.add(shaft, motes);
    dustFx.uni = uni; dustFx.objs = [shaft, motes];
    defaults.dust = pickNum('dust', 0.0, true);
    specs.push({ key: 'dust', label: 'Dust in window light', min: 0.0, max: 3.0, step: 0.01, dec: 2 });
  }
  let insertIdx = 6;
  if (aimLight) {
    const dirMin = Math.min(-70, Math.floor(defaults.window_light_dir_deg - 10));
    const dirMax = Math.max(70, Math.ceil(defaults.window_light_dir_deg + 10));
    const angMin = Math.min(5, Math.floor(defaults.window_light_angle_deg - 5));
    const angMax = Math.max(80, Math.ceil(defaults.window_light_angle_deg + 5));
    specs.splice(insertIdx, 0,
      { key: 'window_light_dir_deg', label: 'Window light direction (left/right)', min: dirMin, max: dirMax, step: 0.1, dec: 1, unit: '°' },
      { key: 'window_light_angle_deg', label: 'Window light angle (up/down)', min: angMin, max: angMax, step: 0.1, dec: 1, unit: '°' }
    );
    insertIdx += 2;
  }
  if (spotLight) {
    const wMin = Math.min(8, Math.floor(defaults.window_light_width_deg));
    const wMax = Math.max(85, Math.ceil(defaults.window_light_width_deg));
    specs.splice(insertIdx, 0,
      { key: 'window_light_width_deg', label: 'Window light width', min: wMin, max: wMax, step: 1, dec: 0, unit: '°' },
      { key: 'window_light_edge_softness', label: 'Window light edge softness', min: 0.0, max: 1.0, step: 0.01, dec: 2 }
    );
  }

  // room.window_light_through: {distance_m}: the daylight comes from outside, through the window opening, as a window-shaped patch
  let winThrough = null;
  if (ROOM && ROOM.window_light_through && aimLight && aimLight.isSpotLight && Array.isArray(ROOM.openings) && ROOM.openings.length && Array.isArray(ROOM.z)) {
    const op = ROOM.openings[0], cfg = ROOM.window_light_through, ow = Number(op.width || 1.5), oh = Number(op.height || 3);
    const dist = Number(cfg.distance_m ?? 6), pivot = new THREE.Vector3(Number(op.x || 0), Number(op.y || 0) + oh / 2, Math.min(ROOM.z[0], ROOM.z[1]) - Number(cfg.z_offset ?? 0.2));
    const ext = Math.hypot(ow, oh) * 0.5 * 1.25, coneDeg = THREE.MathUtils.radToDeg(Math.atan(ext / dist));
    const cv = document.createElement('canvas'); cv.width = cv.height = 512; const cx = cv.getContext('2d');
    const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace;
    const draw = (scale, soft) => {
      cx.filter = 'none'; cx.fillStyle = '#000'; cx.fillRect(0, 0, 512, 512);
      const pxm = 256 / ext, w = ow * pxm * scale * 0.9, h = oh * pxm * 0.94, x0 = 256 - w / 2, y0 = 256 - h / 2, r = w / 2;
      cx.filter = `blur(${(1 + soft * 14).toFixed(1)}px)`; cx.fillStyle = '#fff';
      for (const flip of (cfg.arch_both ? [0, 1] : [0])) {
        cx.beginPath(); cx.moveTo(x0, y0 + h); cx.lineTo(x0, y0 + r); cx.arc(256, y0 + r, r, Math.PI, 0); cx.lineTo(x0 + w, y0 + h); cx.closePath(); cx.fill();
      }
      cx.fillStyle = '#000'; const mt = Math.max(3, 0.06 * pxm);
      cx.fillRect(256 - mt / 2, y0, mt, h); cx.fillRect(x0, y0 + r - mt / 2, w, mt); cx.fillRect(x0, y0 + r + (h - r) * 0.5 - mt / 2, w, mt);
      cx.filter = 'none'; tex.needsUpdate = true;
    };
    aimLight.map = tex; aimLight.distance = 0; aimLight.shadow.camera.far = 40;
    { // hidden shadow casters outside the wall: only the window opening lets the light in
      const bm = new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false, side: THREE.DoubleSide }), zb = cfg.directional ? pivot.z + Number(cfg.z_offset ?? 0.2) - 0.03 : pivot.z - 0.35, big = cfg.directional ? 30 : 9, pad = cfg.directional ? 0 : 0.12; // directional: the blockers stand in the wall's inner face, so light spreads no wider than the real opening
      const x0 = Number(op.x || 0) - ow / 2 - pad, x1 = Number(op.x || 0) + ow / 2 + pad, yb = Number(op.y || 0) - pad, yt = Number(op.y || 0) + oh + pad;
      const addB = (cx, cy, sx, sy) => { const m = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, 0.05), bm); m.position.set(cx, cy, zb); m.castShadow = true; m.frustumCulled = false; m.userData.lightBlocker = true; scene.add(m); };
      addB(x0 - big / 2, (yb + yt) / 2, big, (yt - yb) + 2 * big); addB(x1 + big / 2, (yb + yt) / 2, big, (yt - yb) + 2 * big);
      addB((x0 + x1) / 2, yt + big / 2, x1 - x0, big); addB((x0 + x1) / 2, yb - big / 2, x1 - x0, big);
    }
    { // the light now sits outside: the room shell (walls, ceiling) must not shadow the whole room
      const rw = Math.abs(ROOM.x[1] - ROOM.x[0]), rd = Math.abs(ROOM.z[1] - ROOM.z[0]), rhh = Number(ROOM.height_m || 3), bb = new THREE.Box3(), sz = new THREE.Vector3();
      scene.traverse((o) => { if (!o.isMesh || !o.castShadow || o.isInstancedMesh || o.userData.lightBlocker) return; bb.setFromObject(o).getSize(sz);
        if ((sz.x > 0.8 * rw && sz.z > 0.8 * rd) || (sz.y > 0.8 * rhh && (sz.x > 0.8 * rw || sz.z > 0.8 * rd))) o.castShadow = false; });
    }
    const oldD = aimDist * 0.75; winThrough = { pivot, dist, coneDeg, draw, gain: Math.pow((dist + oldD) / oldD, 2) };
    // directional: ONE sun outside (parallel rays, as real sunlight) instead of the spot: shadows of every object agree and keep their shape across the room
    if (cfg.directional) { const dl = new THREE.DirectionalLight(aimLight.color.clone(), 1), ss = ROOM.soft_shadows || {}, sm = Number(ss.map ?? 2048), half = Number(cfg.cover_m ?? 9), sc = dl.shadow.camera;
      dl.castShadow = true; dl.shadow.mapSize.set(sm, sm); dl.shadow.radius = Number(ss.radius ?? 4); dl.shadow.blurSamples = 25; dl.shadow.bias = Number(ss.bias ?? -0.0008); dl.shadow.normalBias = Number(ss.normal_bias ?? 0.02);
      sc.left = -half; sc.right = half; sc.top = half; sc.bottom = -half; sc.near = 0.5; sc.far = dist + 30; sc.updateProjectionMatrix();
      scene.add(dl, dl.target); aimLight.castShadow = false; aimLight.visible = false; winThrough.dl = dl; winThrough.lux = 1 / (oldD * oldD);
      // soft_shadows.type 'pcss': contact-hardening shadows from a sun of `sun_size_deg`: crisp where an object touches the floor, wider the farther the shadow falls
      if (ss.type === 'pcss') { const N = Math.round(Number(ss.samples ?? 32)), K = ((sc.far - sc.near) * Math.tan(rad(Number(ss.sun_size_deg ?? 2.5) / 2)) / (2 * half)).toFixed(6), SR = (Number(ss.search_m ?? 0.35) / (2 * half)).toFixed(6), MN = (Number(ss.min_m ?? 0.006) / (2 * half)).toFixed(6);
        const code = `
          vec2 pcssV(int i, float ang){ float r = sqrt((float(i) + 0.5) / float(${N})), t = float(i) * 2.39996323 + ang; return r * vec2(cos(t), sin(t)); }
          float PCSS(sampler2D sm, vec3 c){ float ang = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) * 6.2831853;
            vec3 ddx = dFdx(c), ddy = dFdy(c); float det = ddx.x * ddy.y - ddx.y * ddy.x; vec2 g = abs(det) > 1e-12 ? vec2(ddy.y * ddx.z - ddx.y * ddy.z, ddx.x * ddy.z - ddy.x * ddx.z) / det : vec2(0.0);
            g = clamp(g, vec2(-0.6), vec2(0.6)); // the receiver's own slope in the map: a wide filter must not make a tilted floor shadow itself
            float sum = 0.0, n = 0.0;
            for (int i = 0; i < ${N}; i++) { vec2 o = pcssV(i, ang) * ${SR}; float d = unpackRGBAToDepth(texture2D(sm, c.xy + o)); if (d < c.z + dot(g, o) - 0.0004) { sum += d; n += 1.0; } }
            if (n < 0.5) return 1.0;
            float r = clamp((c.z - sum / n) * ${K}, ${MN}, ${SR}), lit = 0.0;
            for (int i = 0; i < ${N}; i++) { vec2 o = pcssV(i, ang + 1.3) * r; lit += step(c.z + dot(g, o) - 0.0002, unpackRGBAToDepth(texture2D(sm, c.xy + o))); }
            return lit / float(${N}); }
        `;
        const ch = THREE.ShaderChunk.shadowmap_pars_fragment, a1 = 'float getShadow(', a2 = 'return mix( 1.0, shadow, shadowIntensity );';
        if (ch.includes(a1) && ch.includes(a2)) THREE.ShaderChunk.shadowmap_pars_fragment = ch.replace(a1, code + '\n' + a1).replace(a2, 'if ( frustumTest ) shadow = PCSS( shadowMap, shadowCoord.xyz );\n' + a2);
        else console.error('pcss: shadow chunk not as expected'); } }
  }
  const state = { ...defaults };
  const controlsMap = {};
  let lastReflLightKey = null;
  const makeLightEnvKey = () => [
    state.ambient, state.window_daylight, state.window_glow, state.lamp_light, state.shadow_strength,
    state.window_light_dir_deg ?? '', state.window_light_angle_deg ?? '',
    state.window_light_width_deg ?? '', state.window_light_edge_softness ?? '',
  ].join('|');

  function applyTweaks() {
    renderer.toneMappingExposure = state.exposure;
    postTweaks.contrast = state.contrast;
    postTweaks.saturation = state.saturation;
    postTweaks.temperature = state.temperature;
    for (const a of ambientLights) a.light.intensity = a.base * state.ambient;
    if (scene.environment) scene.environmentIntensity = baseEnvIntensity * state.ambient;
    if (primaryLight) primaryLight.intensity = state.window_daylight;
    if (aimLight && winThrough) {
      const aR = rad(state.window_light_dir_deg), eR = rad(state.window_light_angle_deg), cE = Math.cos(eR);
      const dir = new THREE.Vector3(Math.sin(aR) * cE, -Math.sin(eR), Math.cos(aR) * cE).normalize();
      aimLight.position.copy(winThrough.pivot).addScaledVector(dir, -winThrough.dist);
      aimLight.target.position.copy(winThrough.pivot).addScaledVector(dir, 6);
      aimLight.intensity = state.window_daylight * winThrough.gain;
      aimLight.target.updateMatrixWorld(true); aimLight.updateMatrixWorld(true);
      if (winThrough.dl) { const dl = winThrough.dl; dl.position.copy(aimLight.position); dl.target.position.copy(aimLight.target.position); dl.intensity = state.window_daylight * winThrough.lux; aimLight.intensity = 0; dl.target.updateMatrixWorld(true); dl.updateMatrixWorld(true); dl.shadow.needsUpdate = true; }
      if (spotLight && !winThrough.dl) {
        spotLight.angle = rad(Math.min(60, Math.max(8, winThrough.coneDeg))); spotLight.penumbra = 0.05;
        winThrough.draw((state.window_light_width_deg ?? 22) / 22, state.window_light_edge_softness ?? 0.3);
      }
      if (aimLight.shadow) { if (aimLight.shadow.updateMatrices) aimLight.shadow.updateMatrices(aimLight); aimLight.shadow.camera.near = Math.max(0.5, winThrough.dist - 2.6); aimLight.shadow.camera.far = 40; aimLight.shadow.camera.updateProjectionMatrix(); aimLight.shadow.needsUpdate = true; }
    } else if (aimLight) {
      aimLight.position.copy(aimPos);
      if (state.window_light_dir_deg === initAzDeg && state.window_light_angle_deg === initElDeg) {
        aimLight.target.position.copy(aimInitTarget);
      } else {
        const aRad = rad(state.window_light_dir_deg);
        const eRad = rad(state.window_light_angle_deg);
        const cosE = Math.cos(eRad);
        aimLight.target.position.set(
          aimPos.x + aimDist * Math.sin(aRad) * cosE,
          aimPos.y - aimDist * Math.sin(eRad),
          aimPos.z + aimDist * Math.cos(aRad) * cosE
        );
      }
      aimLight.target.updateMatrixWorld(true);
      aimLight.updateMatrixWorld(true);
      if (aimLight.shadow) {
        aimLight.shadow.camera.updateProjectionMatrix();
        aimLight.shadow.needsUpdate = true;
      }
    }
    if (spotLight && !winThrough) {
      spotLight.angle = state.window_light_width_deg === initAngleDeg
        ? initAngleRad
        : rad(Math.min(89, Math.max(1, state.window_light_width_deg)));
      spotLight.penumbra = Math.min(1, Math.max(0, state.window_light_edge_softness));
      if (spotLight.shadow) {
        if (spotLight.shadow.updateMatrices) spotLight.shadow.updateMatrices(spotLight);
        spotLight.shadow.camera.updateProjectionMatrix();
        spotLight.shadow.needsUpdate = true;
      }
    }
    for (const gc of glowControls) {
      if (gc.kind === 'outside') {
        gc.uBright.value = gc.baseBright * state.window_glow;
        gc.uSky.value = gc.baseSky * state.window_glow;
      } else if (gc.kind === 'emissive') {
        gc.uInt.value = gc.baseInt * state.window_glow;
      } else if (gc.kind === 'backdrop_color') {
        const s = gc.baseInt * state.window_glow;
        gc.mat.color.setRGB(gc.r * s, gc.g * s, gc.b * s);
      } else if (gc.kind === 'reveal_light') {
        gc.light.intensity = gc.baseInt * state.window_glow;
      }
    }
    for (const sl of secondaryLights) sl.light.intensity = sl.base * state.lamp_light;
    for (const le of lampEmissives) le.mat.emissiveIntensity = le.base * state.lamp_light;
    for (const sh of shadowLights) sh.light.shadow.intensity = Math.min(1.0, Math.max(0.0, sh.base * state.shadow_strength));
    postTweaks.grain = state.film_grain || 0;
    postTweaks.dof = state.depth_of_field || 0; postTweaks.focus = state.focus_distance_m || 8;
    if (floorRefl.mat) { const fv = state.floor_reflection || 0; floorRefl.mat.uniforms.uAmt.value = fv; floorRefl.mesh.visible = fv > 0.001; }
    if (dustFx.uni) {
      const dv = state.dust || 0;
      dustFx.uni.uDustAmt.value = dv; for (const o of dustFx.objs) o.visible = dv > 0.001;
      const aR = rad(state.window_light_dir_deg ?? initAzDeg), eR = rad(state.window_light_angle_deg ?? initElDeg), cE = Math.cos(eR);
      dustFx.uni.uDustDir.value.set(Math.sin(aR) * cE, -Math.sin(eR), Math.cos(aR) * cE).normalize();
    }
    for (const og of outerGlowMats) { const v = state.window_outer_glow || 0; og.mesh.visible = v > 0.001; og.mat.opacity = Math.min(1, v); og.mat.color.setRGB(1.0 * Math.max(1, v), 0.95 * Math.max(1, v), 0.84 * Math.max(1, v)); }
    if (lampShadow.mat) updateLampShadows(state.lamp_shadow_strength, state.lamp_shadow_dir_deg);
    if (woodRoots.length) {
      uWoodGrain.value = state.wood_grain;
      for (const m of woodRoots) if (m.userData.woodNormalBase && m.normalScale) m.normalScale.copy(m.userData.woodNormalBase).multiplyScalar(Math.max(0.0, state.wood_grain));
    }
    const curLightKey = makeLightEnvKey();
    const hasReflTargets = tableReflMats.length > 0 || chairReflMats.length > 0;
    if (hasReflTargets && curLightKey !== lastReflLightKey) {
      if (!reflPmremRT || state.table_reflection > 0 || state.chair_reflection > 0) {
        captureSceneReflection();
        lastReflLightKey = curLightKey;
      }
    }
    const reflTex = reflPmremRT ? reflPmremRT.texture : null;
    if (typeof glassMats !== 'undefined') for (const gm of glassMats) if (reflTex && gm.envMap !== reflTex) { gm.envMap = reflTex; gm.needsUpdate = true; }
    applyReflectionToList(tableReflMats, state.table_reflection, reflTex);
    applyReflectionToList(chairReflMats, state.chair_reflection, reflTex);
    if (loaded) renderFrame();
  }

  function formatVal(v, dec, unit = '') {
    return Number(v).toFixed(dec) + unit;
  }

  slidersEl.innerHTML = '';
  for (const sp of specs) {
    const row = document.createElement('div');
    row.className = 'lt-row';
    const head = document.createElement('div');
    head.className = 'lt-head';
    const lbl = document.createElement('span');
    lbl.textContent = sp.label;
    const valSpan = document.createElement('span');
    valSpan.className = 'lt-val';
    valSpan.textContent = formatVal(state[sp.key], sp.dec, sp.unit || '');
    head.append(lbl, valSpan);

    const inp = document.createElement('input');
    inp.type = 'range';
    inp.min = String(sp.min);
    inp.max = String(sp.max);
    inp.step = String(sp.step);
    inp.value = String(state[sp.key]);
    inp.addEventListener('input', () => {
      const v = Number(inp.value);
      state[sp.key] = v;
      valSpan.textContent = formatVal(v, sp.dec, sp.unit || '');
      applyTweaks();
    });
    row.append(head, inp);
    slidersEl.appendChild(row);
    controlsMap[sp.key] = { inp, valSpan, sp };
  }

  function syncUI() {
    for (const sp of specs) {
      const c = controlsMap[sp.key];
      c.inp.value = String(state[sp.key]);
      c.valSpan.textContent = formatVal(state[sp.key], sp.dec, sp.unit || '');
    }
  }

  function resetAll() {
    Object.assign(state, defaults);
    syncUI();
    applyTweaks();
  }

  function getValues() {
    const out = {};
    for (const sp of specs) out[sp.key] = Number(Number(state[sp.key]).toFixed(sp.dec));
    return out;
  }

  function setValues(obj) {
    if (!obj || typeof obj !== 'object') return;
    for (const sp of specs) {
      if (obj[sp.key] != null && Number.isFinite(Number(obj[sp.key]))) {
        state[sp.key] = Number(obj[sp.key]);
      }
    }
    syncUI();
    applyTweaks();
  }

  resetBtn.addEventListener('click', resetAll);
  let copyTimer = null;
  copyBtn.addEventListener('click', async () => {
    const payload = JSON.stringify({ light_tweaks: getValues() }, null, 2);
    let ok = false;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      try { await navigator.clipboard.writeText(payload); ok = true; } catch (_) {}
    }
    if (!ok) {
      const ta = document.createElement('textarea');
      ta.value = payload;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try { ok = document.execCommand('copy'); } catch (_) {}
      document.body.removeChild(ta);
    }
    copyBtn.textContent = ok ? 'Copied!' : 'Copy failed';
    clearTimeout(copyTimer);
    copyTimer = setTimeout(() => { copyBtn.textContent = 'Copy values'; }, 1400);
  });

  applyTweaks();
  V.lightTweaks = { getValues, setValues, reset: resetAll };
}

function tick() {
  requestAnimationFrame(tick);
  renderFrame();
  if (loaded && !V.ready) { V.ready = true; document.getElementById('load').style.display = 'none'; showStat(); }
  if (++frames >= 20) { const t = performance.now(); fps = frames * 1000 / (t - t0); frames = 0; t0 = t; if (loaded) showStat(); }
}
(async () => {
  setView('Photo'); tick();
  if (HAS_GROUND_TEX && groundTexUniform) {
    const gtex = await new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const t = new THREE.Texture(img);
        t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping;
        t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter;
        t.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy()); t.needsUpdate = true;
        resolve(t);
      };
      img.onerror = () => reject(new Error('terrain texture load failed'));
      img.src = 'data:image/jpeg;base64,' + D.terrain_tex;
    });
    groundTexUniform.value = gtex;
  }
  if (ROOM && D.room_floor_tex && roomFloorMatRef) {
    const floorRough = ROOM.floor_roughness != null ? Math.min(1, Math.max(0.05, Number(ROOM.floor_roughness))) : 0.55;
    const fMaps = await new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(buildStoneFloorMaps(img, floorRough));
      img.onerror = () => reject(new Error('room floor texture load failed'));
      img.src = D.room_floor_tex;
    });
    roomFloorMatRef.map = fMaps.map;
    roomFloorMatRef.bumpMap = fMaps.bumpMap;
    roomFloorMatRef.roughnessMap = fMaps.roughnessMap;
    roomFloorMatRef.roughness = 1.0;
    roomFloorMatRef.needsUpdate = true;
  }
  if (ROOM && D.room_wall_tex && roomWallMatRef) {
    const wTex = await new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const t = new THREE.Texture(img);
        t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping;
        t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter;
        t.anisotropy = renderer.capabilities.getMaxAnisotropy(); t.needsUpdate = true;
        resolve(t);
      };
      img.onerror = () => reject(new Error('room wall texture load failed'));
      img.src = D.room_wall_tex;
    });
    roomWallMatRef.map = wTex;
    roomWallMatRef.color.set('#ffffff');
    roomWallMatRef.needsUpdate = true;
    if (roomRevealMatRef) {
      roomRevealMatRef.map = wTex;
      roomRevealMatRef.color.set('#ffffff');
      roomRevealMatRef.needsUpdate = true;
    }
  }
  if (ROOM && !D.room_floor_tex && ROOM.floor_material && typeof ROOM.floor_material === 'object' && ROOM.floor_material.texture && roomFloorMatRef) {
    const fMaps = await loadSurfacePbrMaps(ROOM.floor_material);
    if (fMaps) {
      if (fMaps.map) {
        roomFloorMatRef.map = fMaps.map;
        if (fMaps.meanLin) {
          const clampM = (v) => Math.min(4.0, Math.max(0.5, v));
          roomFloorMatRef.color.setRGB(
            roomFloorMatRef.color.r * clampM(1.0 / Math.max(1e-4, fMaps.meanLin[0])),
            roomFloorMatRef.color.g * clampM(1.0 / Math.max(1e-4, fMaps.meanLin[1])),
            roomFloorMatRef.color.b * clampM(1.0 / Math.max(1e-4, fMaps.meanLin[2]))
          );
        }
      }
      if (fMaps.normalMap) roomFloorMatRef.normalMap = fMaps.normalMap;
      if (fMaps.roughnessMap) roomFloorMatRef.roughnessMap = fMaps.roughnessMap;
      roomFloorMatRef.needsUpdate = true;
    }
  }
  if (ROOM && D.room_pbr) {
    const loadPbrTex = (src, srgb, tileM, rotate90 = false) => new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const t = new THREE.Texture(img);
        t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
        t.wrapS = t.wrapT = THREE.RepeatWrapping;
        t.repeat.set(1 / tileM, 1 / tileM);
        if (rotate90) {
          t.center.set(0.5, 0.5);
          t.rotation = Math.PI / 2;
        }
        t.generateMipmaps = true;
        t.minFilter = THREE.LinearMipmapLinearFilter;
        t.magFilter = THREE.LinearFilter;
        t.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
        t.needsUpdate = true;
        resolve(t);
      };
      img.onerror = () => reject(new Error('room PBR texture load failed'));
      img.src = src;
    });
    const applyPbrToMat = async (mat, pbr, tileM, normStr, normalizeColor = false, rotate90 = false) => {
      if (!mat || !pbr) return;
      if (pbr.color) {
        mat.map = await loadPbrTex(pbr.color, true, tileM, rotate90);
        if (normalizeColor && pbr.mean_lin) {
          const clampM = (v) => Math.min(4.0, Math.max(0.5, v));
          mat.color.setRGB(
            mat.color.r * clampM(1.0 / Math.max(1e-4, pbr.mean_lin[0])),
            mat.color.g * clampM(1.0 / Math.max(1e-4, pbr.mean_lin[1])),
            mat.color.b * clampM(1.0 / Math.max(1e-4, pbr.mean_lin[2]))
          );
        }
      }
      if (pbr.normal) {
        mat.normalMap = await loadPbrTex(pbr.normal, false, tileM, rotate90);
        mat.normalScale = new THREE.Vector2(normStr, normStr);
      }
      if (pbr.roughness) {
        mat.roughnessMap = await loadPbrTex(pbr.roughness, false, tileM, rotate90);
        mat.roughness = 1.0;
      }
      mat.needsUpdate = true;
    };
    const hasRoomPat = !!(L.terrain && L.terrain.pattern && L.terrain.pattern.type === 'checker');
    const wpObj = (ROOM.wall_panels && typeof ROOM.wall_panels === 'object') ? ROOM.wall_panels : null;
    const wpTileM = (wpObj && wpObj.tile_m != null)
      ? Number(wpObj.tile_m)
      : (ROOM.wall_panels ? (Number(ROOM.wall_tile_m) || 1.5) : (Number(ROOM.wall_tile_m) || 2.0));
    const wpNormScale = (wpObj && wpObj.normal_scale != null)
      ? Number(wpObj.normal_scale)
      : (ROOM.wall_panels ? 0.65 : 0.45);
    const wpRotate90 = !!(ROOM.wall_panels && (!wpObj || wpObj.vertical_brush !== false));
    await Promise.all([
      (!D.room_wall_tex && D.room_pbr.walls)
        ? Promise.all([
            applyPbrToMat(roomWallMatRef, D.room_pbr.walls, Math.max(0.1, wpTileM), wpNormScale, true, wpRotate90),
            roomRevealMatRef ? applyPbrToMat(roomRevealMatRef, D.room_pbr.walls, Math.max(0.1, wpTileM), wpNormScale, true, wpRotate90) : Promise.resolve(),
          ])
        : Promise.resolve(),
      (!D.room_floor_tex && !hasRoomPat && !(ROOM.floor_material && ROOM.floor_material.texture) && D.room_pbr.floor)
        ? applyPbrToMat(roomFloorMatRef, D.room_pbr.floor, Math.max(0.2, Number(ROOM.floor_tile_m) || 1.5), 0.35, true)
        : Promise.resolve(),
      (D.room_pbr.ceiling)
        ? applyPbrToMat(roomCeilMatRef, D.room_pbr.ceiling, 2.0, 0.25, true)
        : Promise.resolve(),
      ...glazedWoodMats.map((gw) => {
        const pbr = D.room_pbr['wood:' + gw.woodTex];
        return pbr ? applyPbrToMat(gw.mat, pbr, 1.0, 0.35, false) : Promise.resolve();
      }),
    ]);
  }
  if (HDRI_MODE) {
    const tex = await new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const t = new THREE.Texture(img);
        t.colorSpace = THREE.SRGBColorSpace; t.mapping = THREE.EquirectangularReflectionMapping; t.needsUpdate = true;
        resolve(t);
      };
      img.onerror = () => reject(new Error('sky texture load failed'));
      img.src = 'data:image/jpeg;base64,' + D.sky_jpg;
    });
    const skyIntensity = SKY.intensity ?? 1.0, rotY = rad((SKY.rotation_deg || 0) - 90);
    scene.background = tex; scene.backgroundIntensity = skyIntensity;
    if (scene.backgroundRotation) scene.backgroundRotation.y = rotY;
    // sky.cloud_motion: {speed, amount, wisps, wisp_color, still_deg}: the painted clouds drift (two blended flow phases, so they never jump) and thin wisps cross in front; the sun's patch stays still
    if (SKY.cloud_motion) { const cm = SKY.cloud_motion === true ? {} : SKY.cloud_motion, sgc = L.sun_glow || {}, sa = rad(Number(sgc.azimuth_deg ?? SUN_CFG.azimuth_deg ?? 0)), se = rad(Number(sgc.elevation_deg ?? SUN_CFG.elevation_deg ?? 5));
      tex.wrapS = THREE.RepeatWrapping; tex.generateMipmaps = false; tex.minFilter = THREE.LinearFilter; tex.needsUpdate = true; // no mip levels: the wrap-around column would otherwise show as a seam
      const dome = new THREE.Mesh(new THREE.SphereGeometry(1, 64, 40), new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false, depthTest: false, fog: false,
        uniforms: { uTime: U.uTime, uSky: { value: tex }, uRot: { value: -rotY }, uInt: { value: skyIntensity }, uSpeed: { value: Number(cm.speed ?? 1) }, uAmt: { value: Number(cm.amount ?? 0.03) }, uWisp: { value: Number(cm.wisps ?? 0.5) }, uWispCol: { value: new THREE.Color(cm.wisp_color || '#ffd9b8') },
          uSunD: { value: new THREE.Vector3(Math.sin(sa) * Math.cos(se), Math.sin(se), -Math.cos(sa) * Math.cos(se)) }, uStill: { value: Math.cos(rad(Number(cm.still_deg ?? 10))) } },
        vertexShader: 'varying vec3 vD; void main(){ vD = position; vec4 p = projectionMatrix * vec4(mat3(modelViewMatrix) * position, 1.0); gl_Position = p.xyww; }',
        fragmentShader: `uniform sampler2D uSky; uniform float uTime, uRot, uInt, uSpeed, uAmt, uWisp, uStill; uniform vec3 uWispCol, uSunD; varying vec3 vD;
          float h(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
          float n(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(h(i), h(i + vec2(1, 0)), f.x), mix(h(i + vec2(0, 1)), h(i + vec2(1, 1)), f.x), f.y); }
          float fbm(vec2 p){ float a = 0.5, s = 0.0; for (int i = 0; i < 5; i++) { s += a * n(p); p = p * 2.03 + 7.1; a *= 0.5; } return s; }
          void main(){ vec3 w = normalize(vD); float c = cos(uRot), s = sin(uRot); vec3 d = vec3(c * w.x + s * w.z, w.y, -s * w.x + c * w.z);
            vec2 uv = vec2(atan(d.z, d.x) * 0.15915494 + 0.5, asin(clamp(d.y, -1.0, 1.0)) * 0.31830989 + 0.5);
            float still = smoothstep(uStill - 0.09, mix(uStill, 1.0, 0.5), dot(w, normalize(uSunD)));
            float amp = uAmt * (1.0 - still) * smoothstep(0.98, 0.8, abs(d.y)) * (0.55 + 0.9 * n(d.xz * 5.0 + d.y * 7.0 + 11.0)); // noise from the direction itself, so it has no jump where the picture wraps round
            float T = 46.0 / max(uSpeed, 0.01), p1 = fract(uTime / T), p2 = fract(uTime / T + 0.5);
            vec2 fl = vec2(1.0, 0.18 * (n(d.xz * 7.0 - d.y * 5.0 + 3.0) - 0.5));
            vec3 a = texture2D(uSky, uv - fl * amp * (p1 - 0.5)).rgb, b = texture2D(uSky, uv - fl * amp * (p2 - 0.5)).rgb;
            vec3 col = mix(a, b, abs(2.0 * p1 - 1.0));
            float ang = atan(w.z, w.x), t = uTime * 0.006 * uSpeed;
            float band = smoothstep(-0.55, -0.12, w.y) * smoothstep(0.42, 0.05, w.y);
            float wz = fbm(vec2(ang * 3.2 + t * 6.0, w.y * 9.0 + t)) * 0.65 + fbm(vec2(ang * 7.5 + t * 11.0, w.y * 21.0)) * 0.35;
            float wa = smoothstep(0.5, 0.78, wz) * band * uWisp * (1.0 - still);
            float lit = 0.75 + 0.6 * pow(max(dot(w, normalize(uSunD)), 0.0), 3.0);
            col = mix(col, mix(col * 1.15 + 0.06, uWispCol * lit, 0.55), wa);
            gl_FragColor = vec4(col * uInt, 1.0);
            #include <colorspace_fragment>
          }` }));
      dome.renderOrder = -1000; dome.frustumCulled = false; dome.scale.setScalar(10); scene.add(dome); frameHooks.push(() => dome.position.copy(camera.position)); scene.background = null; }
    const pm = new THREE.PMREMGenerator(renderer);
    scene.environment = pm.fromEquirectangular(tex).texture; pm.dispose();
    scene.environmentIntensity = 0.7 * skyIntensity * LIGHT_AMB;
    if (scene.environmentRotation) scene.environmentRotation.y = rotY;
  } else if (ROOM && (ROOM.wall_panels || !(D.photo && D.photo.data))) {
    const es = new THREE.Scene();
    es.add(new THREE.Mesh(
      new THREE.SphereGeometry(50, 48, 24),
      new THREE.ShaderMaterial({
        side: THREE.BackSide,
        vertexShader: `varying vec3 vDir; void main(){ vDir = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
        fragmentShader: `varying vec3 vDir;
          void main(){
            vec3 d = normalize(vDir);
            float y = d.y;
            vec3 floorCol = vec3(0.055, 0.065, 0.095);
            vec3 wallLo = vec3(0.19, 0.19, 0.19);
            vec3 wallHi = vec3(0.30, 0.295, 0.285);
            vec3 ceilCol = vec3(0.62, 0.60, 0.55);
            vec3 c = mix(floorCol, wallLo, smoothstep(-0.24, -0.02, y));
            c = mix(c, wallHi, smoothstep(-0.02, 0.26, y));
            c = mix(c, ceilCol, smoothstep(0.24, 0.44, y));
            float az = atan(d.z, d.x);
            float step1 = 6.2831853 / 14.0;
            float dAz1 = (fract(az / step1 + 0.5) - 0.5) * step1;
            float rY1 = (y - 0.30) / 0.10;
            float rA1 = dAz1 * 4.2;
            float spot1 = exp(-(rY1 * rY1 + rA1 * rA1) * 2.2);
            float step2 = 6.2831853 / 8.0;
            float dAz2 = (fract(az / step2 + 0.5) - 0.5) * step2;
            float rY2 = (y - 0.62) / 0.13;
            float rA2 = dAz2 * 2.5;
            float spot2 = exp(-(rY2 * rY2 + rA2 * rA2) * 2.0);
            c += vec3(3.6, 3.4, 3.0) * spot1 + vec3(2.4, 2.25, 2.0) * spot2;
            gl_FragColor = vec4(c, 1.0);
          }`,
      })
    ));
    const pm = new THREE.PMREMGenerator(renderer);
    scene.environment = pm.fromScene(es, 0.01, 0.1, 100).texture;
    pm.dispose();
    scene.environmentIntensity = LIGHTING.env_intensity != null ? Number(LIGHTING.env_intensity) : (1.0 * LIGHT_AMB);
  } else if (ROOM && D.photo && D.photo.data) {
    const envTex = await new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const w = 512, h = 256, q = w / 4;
        const c1 = document.createElement('canvas');
        c1.width = w; c1.height = h;
        const ctx1 = c1.getContext('2d');
        ctx1.drawImage(img, q, 0, w / 2, h);
        ctx1.save();
        ctx1.scale(-1, 1);
        ctx1.drawImage(img, 0, 0, img.naturalWidth * 0.5, img.naturalHeight, -q, 0, q, h);
        ctx1.drawImage(img, img.naturalWidth * 0.5, 0, img.naturalWidth * 0.5, img.naturalHeight, -w, 0, q, h);
        ctx1.restore();
        const grad = ctx1.createLinearGradient(0, 0, w, 0);
        grad.addColorStop(0.0, 'rgba(0,0,0,0.65)');
        grad.addColorStop(0.22, 'rgba(0,0,0,0.0)');
        grad.addColorStop(0.78, 'rgba(0,0,0,0.0)');
        grad.addColorStop(1.0, 'rgba(0,0,0,0.65)');
        ctx1.fillStyle = grad;
        ctx1.fillRect(0, 0, w, h);

        const bw = 64, bh = 32;
        const cSmall = document.createElement('canvas');
        cSmall.width = bw * 3; cSmall.height = bh;
        const ctxS = cSmall.getContext('2d');
        ctxS.imageSmoothingEnabled = true;
        ctxS.imageSmoothingQuality = 'high';
        ctxS.drawImage(c1, 0, 0, bw, bh);
        ctxS.drawImage(c1, bw, 0, bw, bh);
        ctxS.drawImage(c1, bw * 2, 0, bw, bh);

        const cOut = document.createElement('canvas');
        cOut.width = w; cOut.height = h;
        const ctxO = cOut.getContext('2d');
        ctxO.imageSmoothingEnabled = true;
        ctxO.imageSmoothingQuality = 'high';
        if ('filter' in ctxO) ctxO.filter = 'blur(8px)';
        ctxO.drawImage(cSmall, -w, 0, w * 3, h);

        const t = new THREE.CanvasTexture(cOut);
        t.colorSpace = THREE.SRGBColorSpace;
        t.mapping = THREE.EquirectangularReflectionMapping;
        t.needsUpdate = true;
        resolve(t);
      };
      img.onerror = () => reject(new Error('photo IBL load failed'));
      img.src = 'data:image/jpeg;base64,' + D.photo.data;
    });
    const pm = new THREE.PMREMGenerator(renderer);
    scene.environment = pm.fromEquirectangular(envTex).texture;
    pm.dispose();
    envTex.dispose();
    scene.environmentIntensity = LIGHTING.env_intensity != null ? Number(LIGHTING.env_intensity) : (0.5 * LIGHT_AMB);
    if (scene.environmentRotation) scene.environmentRotation.y = -Math.PI / 2;
  }

  if (BL) {
    await addBlenderPlants();
  } else {
    const allPieces = L.pieces || [], TRI_BUDGET = 2500000, camPos = L.camera.pos || [0, 0, 0], pieceFile = new Map();
    for (const p of allPieces) { const farF = D.lod_far && D.lod_far[p.file]; pieceFile.set(p, (p.lod === 'far' && farF) ? farF : p.file); }
    await Promise.all([...new Set(pieceFile.values())].map(getTriCount));
    for (const p of allPieces) {
      if (p.arc_array && p.lod !== 'near' && D.lod_far && D.lod_far[p.file]) {
        const curF = pieceFile.get(p);
        if (curF !== D.lod_far[p.file] && (triCache.get(curF) || 0) > 20000) {
          await getTriCount(D.lod_far[p.file]);
          pieceFile.set(p, D.lod_far[p.file]);
        }
      }
    }
    const pieceMult = new Map();
    let totalPieceTris = 0;
    for (const p of allPieces) {
      const m = p.arc_array ? arcArrayCount(p.arc_array) : 1;
      pieceMult.set(p, m);
      totalPieceTris += (triCache.get(pieceFile.get(p)) || 0) * m;
    }
    if (totalPieceTris > TRI_BUDGET) {
      const candidates = allPieces
        .filter((p) => p.lod !== 'near' && p.lod !== 'far' && D.lod_far && D.lod_far[p.file])
        .map((p) => {
          const pos = p.arc_array ? [p.arc_array.center?.[0] ?? 0, 0, p.arc_array.center?.[1] ?? 0] : (p.hub || p.pos || [0, 0, 0]);
          return { p, d: Math.hypot(pos[0] - camPos[0], (p.y != null ? p.y : (pos[1] || 0)) - camPos[1], pos[2] - camPos[2]) };
        })
        .sort((a, b) => b.d - a.d);
      for (const { p } of candidates) {
        if (totalPieceTris <= TRI_BUDGET) break;
        const curF = pieceFile.get(p), farF = D.lod_far[p.file];
        if (!farF || curF === farF) continue;
        const nearT = await getTriCount(curF), farT = await getTriCount(farF), m = pieceMult.get(p) || 1;
        pieceFile.set(p, farF); totalPieceTris += (farT - nearT) * m;
      }
    }
    const hostNames = new Set();
    if (!ROOM) {
      for (const bp of allPieces) if (bp.kind === 'building' && bp.on_piece) hostNames.add(bp.on_piece);
      if (L.assets && L.assets.on_piece) hostNames.add(L.assets.on_piece);
    }
    const needsPrivateGeo = (p) => !ROOM && !p.arc_array && (((p.kind || 'rock') === 'rock' && (p.to_sea === true || (p.to_sea !== false && HAS_SEA))) || hostNames.has(p.name));
    const rockPieces = allPieces.filter((p) => (p.kind || 'rock') !== 'building' && p.kind !== 'person' && p.kind !== 'rotor');
    const buildingPieces = allPieces.filter((p) => p.kind === 'building');
    const personPieces = allPieces.filter((p) => p.kind === 'person');
    const rotorPieces = allPieces.filter((p) => p.kind === 'rotor');
    await Promise.all(rockPieces.map((p) => addPiece(p, pieceFile.get(p), needsPrivateGeo(p))));
    for (const p of buildingPieces) await addPiece(p, pieceFile.get(p), needsPrivateGeo(p));
    for (const p of personPieces) await addPiece(p, pieceFile.get(p), needsPrivateGeo(p));
    if (L.assets) await addAssets(L.assets);
    for (const p of rotorPieces) await addPiece(p, pieceFile.get(p), false);
    for (const s of L.scatter || []) await addScatter(s);
    initCover();
    updateRoomWallAoBoxes();
    addCables();
  }

  if (sceneBox.isEmpty()) sceneBox.set(new THREE.Vector3(-50, 0, -150), new THREE.Vector3(50, 30, 0));
  if (!ROOM) {
    const pieceBoxes = [];
    for (const holder of placedPieces) {
      const b = new THREE.Box3().setFromObject(holder);
      if (!b.isEmpty()) pieceBoxes.push({ box: b, center: b.getCenter(new THREE.Vector3()) });
    }
    let B;
    if (pieceBoxes.length) {
      const centroid = new THREE.Vector3();
      for (const pb of pieceBoxes) centroid.add(pb.center);
      centroid.divideScalar(pieceBoxes.length);
      pieceBoxes.sort((a, b) => a.center.distanceToSquared(centroid) - b.center.distanceToSquared(centroid));
      const keep = Math.max(1, Math.ceil(pieceBoxes.length * 0.6));
      B = new THREE.Box3();
      for (let i = 0; i < keep; i++) B.union(pieceBoxes[i].box);
    } else {
      B = (!scatterBox.isEmpty() ? scatterBox : (!terrainBox.isEmpty() ? terrainBox : sceneBox)).clone();
    }
    const C = B.getCenter(new THREE.Vector3()), R = Math.max(1, 0.5 * B.getSize(new THREE.Vector3()).length());
    outdoorBounds = { box: B, C, R };
    const fullR = Math.max(R, 0.5 * sceneBox.getSize(new THREE.Vector3()).length());
    const P = new THREE.Vector3().fromArray(CAM_POS);
    const far = Math.max(20000, 12 * fullR + P.distanceTo(C));
    camera.far = far; camera.near = HAS_EXPLICIT_CAM ? 0.05 : Math.max(0.1, far / 50000); camera.updateProjectionMatrix();
    if (seaMesh) seaMesh.scale.setScalar(far / 20000);
    if (farLandMesh) farLandMesh.scale.setScalar(far * 0.85);
    if (!pieceBoxes.length) {
      let fx = P.x, fz = P.z - 70;
      if (!BL) {
        let sx = 0, sz = 0, nearCount = 0;
        for (const it of scatterInstances) if (Math.hypot(it.x - P.x, it.z - P.z) <= 120) { sx += it.x; sz += it.z; nearCount++; }
        if (nearCount > 0 && Math.hypot(sx / nearCount - P.x, sz / nearCount - P.z) < 70) { fx = sx / nearCount; fz = sz / nearCount; }
      }
      const F = new THREE.Vector3(fx, HAS_TERRAIN ? terrainY(fx, fz) : 0, fz), heights = [];
      for (const it of scatterInstances) if (Math.hypot(it.x - fx, it.z - fz) <= 80) heights.push(it.h);
      if (!heights.length) for (const it of scatterInstances) heights.push(it.h);
      heights.sort((a, b) => a - b);
      const H = heights.length ? heights[Math.min(heights.length - 1, Math.floor(heights.length * 0.8))] : 15;
      const fogDensity = scene.fog ? scene.fog.density : 0;
      const viewDist = fogDensity > 0 ? Math.min(90, 0.9 / fogDensity) : 90;
      let dx = P.x - F.x, dz = P.z - F.z; if (Math.hypot(dx, dz) < 1e-4) { dx = 0; dz = 1; }
      const baseAng = Math.atan2(dx, dz);
      const walkPos = BL ? findClearSpot(F.x, F.z, 4.0, 60.0) : findClearSpot(F.x, F.z, 2.5, 30.0);
      forestView = { F, H, viewDist, baseAng, walkPos };
      controls.target.set(F.x, F.y + 0.5 * H, F.z);
    } else { controls.target.copy(C); }
    controls.maxDistance = Math.max(8 * fullR, HAS_EXPLICIT_CAM ? explicitCamDist * 4 : 0); controls.update();
  }
  if (sunLight) {
    const sc = sunLight.shadow.camera;
    if (HAS_TERRAIN) {
      const P = new THREE.Vector3().fromArray(L.camera.pos);
      const ctr = new THREE.Vector3(P.x, terrainY(P.x, P.z - 150) + 15, P.z - 150), R = 160;
      sunLight.target.position.copy(ctr); sunLight.position.copy(ctr).addScaledVector(SUN, R * 2.5);
      sc.left = -R; sc.right = R; sc.top = R; sc.bottom = -R; sc.near = 0.5; sc.far = R * 5; sc.updateProjectionMatrix();
    } else if (SUN_CFG.shadow_focus) { // sun.shadow_focus: {center:[x,y,z], radius}: spend the whole shadow map on the part that matters
      const ctr = new THREE.Vector3().fromArray(SUN_CFG.shadow_focus.center), R = Number(SUN_CFG.shadow_focus.radius || 40);
      sunLight.target.position.copy(ctr); sunLight.position.copy(ctr).addScaledVector(SUN, R * 3);
      sc.left = -R; sc.right = R; sc.top = R; sc.bottom = -R; sc.near = 0.5; sc.far = R * 6; sc.updateProjectionMatrix();
    } else {
      const sph = sceneBox.getBoundingSphere(new THREE.Sphere()), R = sph.radius * 1.05;
      sunLight.target.position.copy(sph.center); sunLight.position.copy(sph.center).addScaledVector(SUN, R * 2);
      sc.left = -R; sc.right = R; sc.top = R; sc.bottom = -R; sc.near = 0.5; sc.far = R * 4; sc.updateProjectionMatrix();
    }
  }
// shelving: {rows, wood_color, images:[...], bays:[{pos:[x,z], yaw_deg, width, height, depth, variant}]}
// Bookcases built from instanced boards plus one high-resolution book texture per bay (made by recipe/bookwall.py)
if (L.shelving && Array.isArray(L.shelving.bays)) {
  const sh = L.shelving, rowsN = Math.max(1, sh.rows | 0 || 8), t = 0.035, imgs = D.outside_imgs || {};
  const loadImg = (b64s) => { const tx = new THREE.TextureLoader().load('data:image/jpeg;base64,' + b64s); tx.colorSpace = THREE.SRGBColorSpace; tx.anisotropy = Math.min(16, renderer.capabilities.getMaxAnisotropy()); return tx; };
  const woodTex = imgs['__shelving_wood'] ? loadImg(imgs['__shelving_wood']) : null;
  const woodMat = new THREE.MeshStandardMaterial({ color: sh.wood_color || '#6a4528', roughness: 0.62, metalness: 0.0, map: woodTex });
  const bookMats = (sh.images || []).filter((f) => imgs[f]).map((f) => new THREE.MeshStandardMaterial({ map: loadImg(imgs[f]), roughness: 0.82, metalness: 0.0 }));
  const parts = [], q = new THREE.Quaternion(), q0 = new THREE.Quaternion(), mB = new THREE.Matrix4(), mL = new THREE.Matrix4(), one = new THREE.Vector3(1, 1, 1);
  const refW = Number(sh.book_image_width_m ?? 1.23);
  const bookInst = (sh.book_atlas && imgs[sh.book_atlas.image]) ? [] : null;
  let bkSeed = 20261; const bkRnd = () => ((bkSeed = (bkSeed * 1664525 + 1013904223) >>> 0) / 4294967296);
  sh.bays.forEach((b, bi) => {
    const w = Number(b.width), h = Number(b.height), d = Number(b.depth ?? 0.35), yaw = rad(b.yaw_deg || 0);
    mB.compose(new THREE.Vector3(b.pos[0], Number(b.y ?? 0), b.pos[1]), q.setFromEuler(new THREE.Euler(0, yaw, 0)), one);
    const box = (sx, sy, sz, x, y, z, dark) => { mL.compose(new THREE.Vector3(x, y, z), q0, new THREE.Vector3(sx, sy, sz)); parts.push({ m: mB.clone().multiply(mL), dark: !!dark }); };
    box(t, h, d, -(w - t) / 2, h / 2, 0); box(t, h, d, (w - t) / 2, h / 2, 0);
    box(w - 2 * t, 0.04, d, 0, h - 0.02, 0); box(w - 2 * t, 0.12, d - 0.01, 0, 0.06, 0);
    box(w - 2 * t, h, 0.01, 0, h / 2, -d / 2 + 0.005, true);
    const y0 = 0.12, y1 = h - 0.04, pitch = (y1 - y0) / rowsN;
    for (let i = 1; i < rowsN; i++) box(w - 2 * t, 0.024, d - 0.015, 0, y0 + i * pitch, 0);
    if (bookInst) {
      const iw = w - 2 * t, BA = sh.book_atlas, ppm = Number(BA.px_per_m);
      for (let r = 0; r < rowsN; r++) {
        const yb = y0 + r * pitch + (r ? 0.012 : 0), maxH = pitch - 0.035;
        let x = -iw / 2 + 0.003, ri = Math.floor(bkRnd() * BA.rows.length), bi2 = Math.floor(bkRnd() * BA.rows[ri].length);
        for (let guard = 0; guard < 200; guard++) {
          const bk = BA.rows[ri][bi2], sc = 0.94 + bkRnd() * 0.12, bw = bk[4] / ppm * sc, bh = Math.min(maxH, bk[5] / ppm * (0.96 + bkRnd() * 0.06));
          if (x + bw > iw / 2 - 0.003) break;
          const bd = 0.15 + bkRnd() * 0.06, zf = d / 2 - 0.022 - bkRnd() * 0.028;
          mL.compose(new THREE.Vector3(x + bw / 2, yb + bh / 2, zf - bd / 2), q0, new THREE.Vector3(bw, bh, bd));
          bookInst.push({ m: mB.clone().multiply(mL), rect: bk, cover: bk[6] });
          x += bw + 0.0005; bi2++;
          if (bi2 >= BA.rows[ri].length || bkRnd() < 0.04) { ri = Math.floor(bkRnd() * BA.rows.length); bi2 = Math.floor(bkRnd() * BA.rows[ri].length); }
        }
      }
    } else if (bookMats.length) {
      const iw = w - 2 * t, g = new THREE.PlaneGeometry(iw, y1 - y0), uv = g.attributes.uv, u0 = ((bi * 0.37) % 1) * Math.max(0, 1 - iw / refW);
      for (let k = 0; k < uv.count; k++) uv.setX(k, u0 + uv.getX(k) * Math.min(1, iw / refW));
      const pm = new THREE.Mesh(g, bookMats[(b.variant ?? bi) % bookMats.length]);
      pm.position.set(0, (y0 + y1) / 2, d / 2 - 0.05); pm.applyMatrix4(mB); pm.receiveShadow = true; scene.add(pm);
    }
    const c = Math.abs(Math.cos(yaw)), sn = Math.abs(Math.sin(yaw)), hx = (w * c + d * sn) / 2, hz = (w * sn + d * c) / 2;
    camColliders.push({ x0: b.pos[0] - hx, x1: b.pos[0] + hx, z0: b.pos[1] - hz, z1: b.pos[1] + hz, h: h + 0.2 });
  });
  if (bookInst && bookInst.length) { // every book is its own box: spine from the atlas, cloth sides, paper top
    const bg = new THREE.BoxGeometry(1, 1, 1), nB = bookInst.length, face = new Float32Array(24);
    for (let k = 0; k < 24; k++) face[k] = k >= 16 && k < 20 ? 0 : (k >= 8 && k < 12 ? 1 : 2);
    bg.setAttribute('aFace', new THREE.BufferAttribute(face, 1));
    const rect = new Float32Array(nB * 4), cov = new Float32Array(nB * 3), cc = new THREE.Color();
    const bmat = new THREE.MeshStandardMaterial({ map: loadImg(imgs[sh.book_atlas.image]), roughness: 0.8, metalness: 0.0 });
    bmat.onBeforeCompile = (shader) => {
      shader.vertexShader = 'attribute float aFace; attribute vec4 aRect; attribute vec3 aCover; varying float vFace; varying vec3 vCover; varying float vBookU; varying vec3 vBookTan;\n' +
        shader.vertexShader.replace('#include <uv_vertex>', `#include <uv_vertex>
          vMapUv = vec2(aRect.x + uv.x * aRect.z, 1.0 - (aRect.y + (1.0 - uv.y) * aRect.w));
          vFace = aFace; vCover = aCover; vBookU = uv.x;
          vBookTan = normalize(normalMatrix * (mat3(instanceMatrix) * vec3(1.0, 0.0, 0.0)));`);
      shader.fragmentShader = 'varying float vFace; varying vec3 vCover; varying float vBookU; varying vec3 vBookTan;\n' +
        shader.fragmentShader.replace('#include <map_fragment>', `#include <map_fragment>
          if (vFace > 1.5) diffuseColor.rgb = vCover * 0.6;
          else if (vFace > 0.5) diffuseColor.rgb = vec3(0.74, 0.68, 0.55) * (0.85 + 0.15 * sin(vBookU * 90.0));
          else { float be = abs(vBookU - 0.5) * 2.0; diffuseColor.rgb *= 1.0 - 0.45 * pow(be, 5.0); }`)
        .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
          if (vFace < 0.5) normal = normalize(normal + vBookTan * (vBookU - 0.5) * 1.2);`);
    };
    bmat.customProgramCacheKey = () => 'shelf-books-v1';
    const bim = new THREE.InstancedMesh(bg, bmat, nB);
    bookInst.forEach((bk, i) => { bim.setMatrixAt(i, bk.m); rect.set([bk.rect[0], bk.rect[1], bk.rect[2], bk.rect[3]], i * 4); cc.set(bk.cover); cov.set([cc.r, cc.g, cc.b], i * 3); });
    bg.setAttribute('aRect', new THREE.InstancedBufferAttribute(rect, 4)); bg.setAttribute('aCover', new THREE.InstancedBufferAttribute(cov, 3));
    bim.instanceMatrix.needsUpdate = true; bim.castShadow = true; bim.receiveShadow = true; bim.frustumCulled = false; scene.add(bim);
  }
  const im = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), woodMat, parts.length), cA = new THREE.Color(1, 1, 1), cD = new THREE.Color(0.18, 0.15, 0.13);
  parts.forEach((pt, i) => { im.setMatrixAt(i, pt.m); im.setColorAt(i, pt.dark ? cD : cA); });
  im.instanceMatrix.needsUpdate = true; im.instanceColor.needsUpdate = true; im.castShadow = true; im.receiveShadow = true; im.frustumCulled = false; scene.add(im);
}
if (Array.isArray(L.colliders)) for (const c of L.colliders) camColliders.push({ x0: c.box[0], x1: c.box[1], z0: c.box[2], z1: c.box[3], h: Number(c.h ?? 2) });
// glass_panes: [{pos:[x,y,z], size:[w,h], yaw_deg, opacity, roughness, metalness}] clear reflective glass (reflects the captured room)
const glassMats = [];
if (Array.isArray(L.glass_panes)) for (const gp of L.glass_panes) {
  const gm = new THREE.MeshPhysicalMaterial({ color: gp.color || '#ffffff', roughness: Number(gp.roughness ?? 0.05), metalness: Number(gp.metalness ?? 0.15),
    transparent: true, opacity: Number(gp.opacity ?? 0.16), envMapIntensity: Number(gp.reflection ?? 1.6), depthWrite: false, clearcoat: 1.0, clearcoatRoughness: 0.03 });
  const gmesh = new THREE.Mesh(new THREE.PlaneGeometry(gp.size[0], gp.size[1]), gm);
  // fresnel: real glass is nearly clear face-on and turns mirror-like at a glancing angle; `smudge` adds faint uneven film so it does not read as a hole
  if (gp.fresnel !== false) { const fmax = Number(gp.fresnel ?? 0.8).toFixed(3), smu = Number(gp.smudge ?? 0).toFixed(3); gm.side = THREE.DoubleSide;
    gm.onBeforeCompile = (sh) => { sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying vec2 vGuv;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvGuv = uv;');
      sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec2 vGuv; float gh(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); } float gn(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(gh(i), gh(i + vec2(1, 0)), f.x), mix(gh(i + vec2(0, 1)), gh(i + vec2(1, 1)), f.x), f.y); }')
        .replace('#include <lights_fragment_end>', '#include <lights_fragment_end>\n// no glint of the lights themselves on the pane (it read as a lamp inside the window); the glass only mirrors the room\nreflectedLight.directSpecular = vec3(0.0);\n#ifdef USE_CLEARCOAT\nclearcoatSpecularDirect = vec3(0.0);\n#endif')
        .replace('#include <opaque_fragment>', `{ float fr = pow(1.0 - abs(dot(normalize(vNormal), normalize(vViewPosition))), 4.0); float sg = ${smu} * (0.6 * gn(vGuv * vec2(5.0, 9.0)) + 0.4 * gn(vGuv * vec2(23.0, 31.0)));
          diffuseColor.a = clamp(mix(diffuseColor.a + sg * 0.35, ${fmax}, fr), 0.0, 1.0); outgoingLight = min(outgoingLight, vec3(${Number(gp.reflect_cap ?? 0.6).toFixed(3)})) + vec3(0.9, 0.95, 1.0) * sg * 0.06; }\n#include <opaque_fragment>`); }; }
  gmesh.position.fromArray(gp.pos); gmesh.rotation.y = rad(gp.yaw_deg || 0); gmesh.renderOrder = 5; scene.add(gmesh); glassMats.push(gm);
}
// downlights: {y, radius_m, color, intensity, rings:[{r, n, a0_deg, a1_deg}], center:[x,z]} glowing recessed ceiling spots
if (L.downlights && Array.isArray(L.downlights.rings)) {
  const dl = L.downlights, pts = [], c = dl.center || [0, 0];
  for (const rg of dl.rings) { const n = Math.max(1, rg.n | 0), a0 = rad(rg.a0_deg ?? 0), a1 = rad(rg.a1_deg ?? 180);
    for (let i = 0; i < n; i++) { const a = n > 1 ? a0 + (a1 - a0) * i / (n - 1) : (a0 + a1) / 2; pts.push([c[0] + rg.r * Math.cos(a), c[1] + rg.r * Math.sin(a)]); } }
  const k = Number(dl.intensity ?? 4), col = new THREE.Color(dl.color || '#fff6e6').multiplyScalar(k);
  const im = new THREE.InstancedMesh(new THREE.CircleGeometry(Number(dl.radius_m ?? 0.07), 20), new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, fog: false }), pts.length);
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion().setFromEuler(new THREE.Euler(Math.PI / 2, 0, 0));
  pts.forEach((pt, i) => { m4.compose(new THREE.Vector3(pt[0], Number(dl.y), pt[1]), q, new THREE.Vector3(1, 1, 1)); im.setMatrixAt(i, m4); });
  im.instanceMatrix.needsUpdate = true; im.frustumCulled = false; scene.add(im);
  // wall_wash: {radius, n, a0_deg, a1_deg, width_m, height_m, strength, color}: soft scallops of light the downlights throw on a curved wall
  if (dl.wall_wash) {
    const ww = dl.wall_wash, cv = document.createElement('canvas'); cv.width = 64; cv.height = 128;
    const c2 = cv.getContext('2d'), idt = c2.createImageData(64, 128);
    for (let y = 0; y < 128; y++) for (let x = 0; x < 64; x++) {
      const u = (x + 0.5) / 64 * 2 - 1, vv = (y + 0.5) / 128, half = 0.12 + 0.8 * Math.sqrt(vv);
      const side = Math.max(0, 1 - Math.pow(Math.abs(u) / half, 2)), fall = Math.pow(1 - vv, 1.6) * Math.min(1, vv / 0.05);
      const k = (y * 64 + x) * 4, val = Math.round(255 * Math.min(1, side * fall)); idt.data[k] = idt.data[k + 1] = idt.data[k + 2] = val; idt.data[k + 3] = 255;
    }
    c2.putImageData(idt, 0, 0);
    const wt = new THREE.CanvasTexture(cv); wt.colorSpace = THREE.SRGBColorSpace;
    const wMat = new THREE.MeshBasicMaterial({ map: wt, color: new THREE.Color(ww.color || '#ffe6c4').multiplyScalar(Number(ww.strength ?? 0.5)), blending: THREE.AdditiveBlending, transparent: true, depthWrite: false, fog: false, side: THREE.DoubleSide });
    const n = Math.max(1, ww.n | 0), a0 = rad(ww.a0_deg ?? 0), a1 = rad(ww.a1_deg ?? 180), W = Number(ww.width_m ?? 1.4), H = Number(ww.height_m ?? 2.4), R = Number(ww.radius) - 0.05;
    const wim = new THREE.InstancedMesh(new THREE.PlaneGeometry(W, H), wMat, n), e = new THREE.Euler();
    for (let i = 0; i < n; i++) { const a = n > 1 ? a0 + (a1 - a0) * i / (n - 1) : (a0 + a1) / 2;
      e.set(0, -a - Math.PI / 2, 0); m4.compose(new THREE.Vector3(c[0] + R * Math.cos(a), Number(dl.y) - H / 2 - 0.02, c[1] + R * Math.sin(a)), new THREE.Quaternion().setFromEuler(e), new THREE.Vector3(1, 1, 1)); wim.setMatrixAt(i, m4); }
    wim.instanceMatrix.needsUpdate = true; wim.frustumCulled = false; wim.renderOrder = 3; scene.add(wim);
  }
}
// rails: [{center:[x,z], radius, a0_deg, a1_deg, y, tube_m, color, post_every_deg, post_h}] curved handrail with posts
if (Array.isArray(L.rails)) {
  for (const rl of L.rails) {
    const c = rl.center || [0, 0], R = Number(rl.radius), a0 = rad(rl.a0_deg ?? 0), a1 = rad(rl.a1_deg ?? 180), tube = Number(rl.tube_m ?? 0.02), y = Number(rl.y ?? 1);
    const mat = new THREE.MeshStandardMaterial({ color: rl.color || '#b9bcc0', roughness: 0.35, metalness: 0.85 });
    const g = new THREE.TorusGeometry(R, tube, 8, 120, a1 - a0); g.rotateX(Math.PI / 2); g.rotateY(-a0);
    const m = new THREE.Mesh(g, mat); m.position.set(c[0], y, c[1]); m.castShadow = true; scene.add(m);
    const step = rad(rl.post_every_deg ?? 6), ph = Number(rl.post_h ?? 0.9);
    for (let a = a0; a <= a1 + 1e-6; a += step) { const pm = new THREE.Mesh(new THREE.CylinderGeometry(tube * 0.8, tube * 0.8, ph, 8), mat); pm.position.set(c[0] + R * Math.cos(a), y - ph / 2, c[1] + R * Math.sin(a)); scene.add(pm); }
  }
}
// floor_shades: [{pos:[x,z], size:[w,d], strength, soft}] soft dark patch on the floor (occlusion under a table)
if (Array.isArray(L.floor_shades)) {
  for (const fs of L.floor_shades) {
    const cv = document.createElement('canvas'); cv.width = cv.height = 128;
    const cx = cv.getContext('2d'), id = cx.createImageData(128, 128), soft = Math.min(0.49, Math.max(0.02, Number(fs.soft ?? 0.25)));
    for (let y = 0; y < 128; y++) for (let x = 0; x < 128; x++) {
      const u = Math.abs((x + 0.5) / 128 - 0.5), v = Math.abs((y + 0.5) / 128 - 0.5);
      const a = Math.min(1, Math.max(0, (0.5 - u) / soft)) * Math.min(1, Math.max(0, (0.5 - v) / soft));
      const k = (y * 128 + x) * 4; id.data[k] = id.data[k + 1] = id.data[k + 2] = 0; id.data[k + 3] = Math.round(255 * a * a * (3 - 2 * a));
    }
    cx.putImageData(id, 0, 0);
    const m = new THREE.Mesh(new THREE.PlaneGeometry(Number(fs.size[0]), Number(fs.size[1])),
      new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(cv), color: '#000000', transparent: true, opacity: Number(fs.strength ?? 0.5), depthWrite: false, fog: false,
        polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }));
    m.rotation.x = -Math.PI / 2; m.position.set(Number(fs.pos[0]), Number(fs.y ?? 0.002), Number(fs.pos[1])); m.renderOrder = 2;
    scene.add(m);
  }
}
  if (Array.isArray(L.boxes)) {
    for (const bx of L.boxes) {
      const sz = bx.size || [1, 1, 1], ps = bx.pos || [0, 0, 0], rt = bx.rot_deg || [0, 0, 0];
      const mat = new THREE.MeshStandardMaterial({ color: bx.color || '#888888', roughness: bx.roughness ?? 0.7, metalness: bx.metalness ?? 0 });
      // material: {texture, desaturate, tile_m, normal_scale}: a PBR set from recipe/textures on the box (carpet on a stage)
      if (bx.material && bx.material.texture) { const mp = await loadSurfacePbrMaps(bx.material), tile = Number(bx.material.tile_m ?? 0.8), span = bx.radius ? 2 * Number(bx.radius) : Math.max(sz[0], sz[2]);
        if (mp) for (const k of ['map', 'normalMap', 'roughnessMap']) if (mp[k]) { const t = mp[k].clone(); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(span / tile, span / tile); t.needsUpdate = true; mat[k] = t; }
        if (mat.normalMap) mat.normalScale.setScalar(Number(bx.material.normal_scale ?? 0.9)); mat.needsUpdate = true; }
      const mesh = new THREE.Mesh(bx.radius ? new THREE.CylinderGeometry(Number(bx.radius), Number(bx.radius), sz[1], 64) : new THREE.BoxGeometry(sz[0], sz[1], sz[2]), mat);
      mesh.position.set(ps[0], ps[1], ps[2]); mesh.rotation.set(rad(rt[0]), rad(rt[1]), rad(rt[2]));
      mesh.castShadow = bx.cast_shadow !== false; mesh.receiveShadow = true; scene.add(mesh);
    }
  }
  // sun_glow: {azimuth_deg, elevation_deg, size_deg, strength, rays, color}: the visible sun as a glowing disc with rays, infinitely far
  // (it may sit below the horizon of the light direction in `sun`, as in a painted sunset); the core hides behind objects, the rays wash over them.
  if (L.sun_glow) {
    const sg = L.sun_glow, saz = rad(Number(sg.azimuth_deg ?? SUN_CFG.azimuth_deg ?? 0)), sel = rad(Number(sg.elevation_deg ?? SUN_CFG.elevation_deg ?? 5));
    const dir = new THREE.Vector3(Math.sin(saz) * Math.cos(sel), Math.sin(sel), -Math.cos(saz) * Math.cos(sel)).normalize();
    const mk = (rays) => { const S = 1024, cv = document.createElement('canvas'); cv.width = cv.height = S; const g = cv.getContext('2d');
      const rg = g.createRadialGradient(S / 2, S / 2, 0, S / 2, S / 2, S / 2);
      if (!rays) { for (let k = 0; k <= 24; k++) { const r = k / 24, a = Math.pow(1 - r, 2.0) / (1 + Math.pow(r / 0.13, 2.0)) , w = Math.exp(-r * 9); rg.addColorStop(r, `rgba(255,${Math.round(150 + 105 * w)},${Math.round(60 + 190 * w * w)},${Math.min(1, a * 1.25).toFixed(4)})`); } g.fillStyle = rg; g.fillRect(0, 0, S, S); }
      else { let seed = 7; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
        g.translate(S / 2, S / 2); g.filter = 'blur(' + Number(sg.ray_blur ?? 7) + 'px)';
        for (let k = 0; k < Number(sg.rays ?? 26); k++) { const an = rnd() * Math.PI * 2, len = S * (0.22 + 0.28 * rnd()), wd = (0.012 + 0.03 * rnd()) * Number(sg.ray_width ?? 1);
          const lg = g.createLinearGradient(0, 0, Math.cos(an) * len, Math.sin(an) * len); lg.addColorStop(0, 'rgba(255,236,190,' + (0.16 + 0.2 * rnd()).toFixed(3) + ')'); lg.addColorStop(1, 'rgba(255,200,120,0)');
          // ray_angle_blur_deg: each ray is smeared round the sun (an angular blur), which reads as soft natural glare instead of drawn spokes
          const ab = rad(Number(sg.ray_angle_blur_deg ?? 0)), nb = ab > 0 ? 9 : 1; g.globalAlpha = 1 / Math.sqrt(nb);
          for (let b = 0; b < nb; b++) { const a2 = an + (nb > 1 ? (b / (nb - 1) - 0.5) * 2 * ab : 0); g.globalAlpha = (nb > 1 ? Math.exp(-Math.pow((b / (nb - 1) - 0.5) * 3.2, 2)) : 1) / (nb > 1 ? 3.2 : 1);
            g.fillStyle = lg; g.save(); g.rotate(a2 - an); g.beginPath(); g.moveTo(0, 0); g.lineTo(Math.cos(an - wd) * len, Math.sin(an - wd) * len); g.lineTo(Math.cos(an + wd) * len, Math.sin(an + wd) * len); g.closePath(); g.fill(); g.restore(); }
          g.globalAlpha = 1; }
        g.filter = 'none'; g.setTransform(1, 0, 0, 1, 0, 0); g.globalCompositeOperation = 'destination-in'; rg.addColorStop(0, 'rgba(0,0,0,1)'); rg.addColorStop(0.7, 'rgba(0,0,0,0.6)'); rg.addColorStop(1, 'rgba(0,0,0,0)'); g.fillStyle = rg; g.fillRect(0, 0, S, S); }
      const t = new THREE.CanvasTexture(cv); t.colorSpace = THREE.SRGBColorSpace; return t; };
    const DIST = 6000, size = 2 * DIST * Math.tan(rad(Number(sg.size_deg ?? 34)) / 2), str = Number(sg.strength ?? 1);
    const core = new THREE.Sprite(new THREE.SpriteMaterial({ map: mk(false), color: new THREE.Color(sg.color || '#ffffff').multiplyScalar(1.6 * str * Number(sg.core ?? 1)), blending: THREE.AdditiveBlending, depthWrite: false, depthTest: true, fog: false, transparent: true }));
    const halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: mk(false), color: new THREE.Color(sg.color || '#ffffff').multiplyScalar(0.55 * str), blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false, fog: false, transparent: true }));
    const rays = new THREE.Sprite(new THREE.SpriteMaterial({ map: mk(true), color: new THREE.Color(sg.color || '#ffffff').multiplyScalar(0.9 * str * Number(sg.ray_strength ?? 1)), blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false, fog: false, transparent: true }));
    core.scale.setScalar(size); halo.scale.setScalar(size * 1.5); rays.scale.setScalar(size * 2.2); core.renderOrder = 50; halo.renderOrder = 51; rays.renderOrder = 52;
    for (const s of [core, halo, rays]) { s.frustumCulled = false; scene.add(s); }
    // the bloom and rays wash over things in front of the sun, but must vanish when the sun itself is hidden (behind the ground, a wall)
    const rcS = new THREE.Raycaster(), lastP = new THREE.Vector3(1e9, 0, 0), baseH = halo.material.color.clone(), baseR = rays.material.color.clone(); let vis = 1, want = 1, lastT = -1;
    frameHooks.push((t) => { for (const s of [core, halo, rays]) s.position.copy(camera.position).addScaledVector(dir, DIST);
      if (camera.position.distanceToSquared(lastP) > 0.01 && (t == null || Math.abs(t - lastT) > 0.2 || lastT < 0)) { lastP.copy(camera.position); lastT = t ?? 0; rcS.set(camera.position, dir); rcS.far = 4000; want = rcS.intersectObjects(placedPieces, true).length ? 0 : 1; }
      vis += (want - vis) * 0.2; halo.material.color.copy(baseH).multiplyScalar(vis); rays.material.color.copy(baseR).multiplyScalar(vis); });
  }
  // rim_light: {azimuth_deg, elevation_deg, color, intensity}: a second, shadowless warm light (the glow a low sun wraps round objects)
  if (L.rim_light) { const rl = L.rim_light, ra = rad(Number(rl.azimuth_deg ?? 60)), re = rad(Number(rl.elevation_deg ?? 8)), dl = new THREE.DirectionalLight(rl.color || '#ffb46a', Number(rl.intensity ?? 1.5));
    dl.position.set(Math.sin(ra) * Math.cos(re) * 100, Math.sin(re) * 100, -Math.cos(ra) * Math.cos(re) * 100); scene.add(dl, dl.target); }
  // mist: [{pos:[x,y,z], size:[sx,sy,sz], count, puff_m, color, opacity}]: soft haze puffs filling a box (cloud tops under a cliff, spray)
  if (Array.isArray(L.mist)) { const cv = document.createElement('canvas'); cv.width = cv.height = 128; const g = cv.getContext('2d'), rg = g.createRadialGradient(64, 64, 0, 64, 64, 64); rg.addColorStop(0, 'rgba(255,255,255,0.9)'); rg.addColorStop(0.5, 'rgba(255,255,255,0.32)'); rg.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = rg; g.fillRect(0, 0, 128, 128);
    const mt = new THREE.CanvasTexture(cv); let seed = 23; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    for (const m of L.mist) { const sz = m.size || [10, 4, 10]; for (let k = 0; k < Number(m.count ?? 20); k++) { const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: mt, color: m.color || '#e8b890', transparent: true, opacity: Number(m.opacity ?? 0.2) * (0.5 + rnd()), depthWrite: false, fog: false }));
      sp.position.set(m.pos[0] + (rnd() - 0.5) * sz[0], m.pos[1] + (rnd() - 0.5) * sz[1], m.pos[2] + (rnd() - 0.5) * sz[2]); sp.scale.setScalar(Number(m.puff_m ?? 8) * (0.6 + 0.8 * rnd())); sp.renderOrder = 23; scene.add(sp); } } }
  // waterfalls: [{top:[x,z], dir_deg, width, drop, out_m, y, stream:[[x,z],...], stream_width, mist, color}]: a stream running over the ground to a lip
  // and a falling sheet of water with mist; heights are read from the surface under each point unless `y` is given.
  // span: {from:[x,z], to:[x,z], lift, overlap, sink}: the piece (a bridge) is laid between two spots on other pieces: turned along the line, tilted to the height difference and stretched to reach both
  for (const p of (L.pieces || [])) { if (!p.span || !pieces[p.name]) continue; const h = pieces[p.name], sp = p.span, rc = new THREE.Raycaster(), dnv = new THREE.Vector3(0, -1, 0);
    scene.updateMatrixWorld(true); const others = placedPieces.filter((o) => o !== h);
    const gyN = (q) => { rc.set(new THREE.Vector3(q[0], 500, q[1]), dnv); const hit = rc.intersectObjects(others, true)[0]; return hit ? hit.point.y : null; }, gy = (q) => gyN(q) ?? h.position.y;
    const A = new THREE.Vector3(sp.from[0], gy(sp.from) + Number(sp.from_lift ?? sp.lift ?? 0.05), sp.from[1]), B = new THREE.Vector3(sp.to[0], gy(sp.to) + Number(sp.to_lift ?? sp.lift ?? 0.05), sp.to[1]), dv = B.clone().sub(A), len = dv.length();
    h.position.set(0, 0, 0); h.rotation.set(0, 0, 0); h.updateMatrixWorld(true); let b0 = new THREE.Box3().setFromObject(h);
    const along = (b0.max.x - b0.min.x) > (b0.max.z - b0.min.z) ? 'x' : 'z', cur = b0.max[along] - b0.min[along];
    h.scale[along] *= (len + Number(sp.overlap ?? 0.6)) / Math.max(cur, 1e-3); h.updateMatrixWorld(true); b0 = new THREE.Box3().setFromObject(h);
    const c0 = new THREE.Vector3((b0.min.x + b0.max.x) / 2, b0.min.y + (b0.max.y - b0.min.y) * Number(sp.deck ?? 0.12), (b0.min.z + b0.max.z) / 2);
    const yaw = Math.atan2(dv.x, dv.z) + (along === 'x' ? -Math.PI / 2 : 0), pit = Math.atan2(dv.y, Math.hypot(dv.x, dv.z));
    h.rotation.order = 'YXZ'; h.rotation.set(along === 'z' ? -pit : 0, yaw, along === 'x' ? pit : 0); h.updateMatrixWorld(true);
    // sag_m: the deck hangs between its ends (a rope bridge); width_scale widens it
    if (sp.width_scale) { h.rotation.set(0, 0, 0); h.scale[along === 'x' ? 'z' : 'x'] *= Number(sp.width_scale); h.updateMatrixWorld(true); b0 = new THREE.Box3().setFromObject(h); h.rotation.set(along === 'z' ? -pit : 0, yaw, along === 'x' ? pit : 0); }
    if (sp.sag_m) { const keepR = h.rotation.clone(); h.rotation.set(0, 0, 0); h.updateMatrixWorld(true); const lo = b0.min[along], ln = b0.max[along] - lo, vv = new THREE.Vector3(), seenG = new Set();
      h.traverse((o) => { if (!o.isMesh || seenG.has(o.geometry)) return; seenG.add(o.geometry); const pa = o.geometry.attributes.position, inv = o.matrixWorld.clone().invert();
        for (let i = 0; i < pa.count; i++) { vv.fromBufferAttribute(pa, i).applyMatrix4(o.matrixWorld); const t = Math.min(1, Math.max(0, (vv[along] - lo) / ln)); vv.y -= Number(sp.sag_m) * 4 * t * (1 - t); vv.applyMatrix4(inv); pa.setXYZ(i, vv.x, vv.y, vv.z); }
        pa.needsUpdate = true; o.geometry.computeVertexNormals(); o.geometry.computeBoundingBox(); o.geometry.computeBoundingSphere(); });
      h.rotation.copy(keepR); }
    const off = c0.clone().applyEuler(h.rotation); h.position.copy(A).add(B).multiplyScalar(0.5).sub(off); h.updateMatrixWorld(true);
    // posts: {height, radius, color}: a pair of posts planted in the ground at each end, with a rope to the bridge
    if (sp.posts) { const pc = sp.posts === true ? {} : sp.posts, ph = Number(pc.height ?? 1.5), pr = Number(pc.radius ?? 0.11), across = b0.max[along === 'x' ? 'z' : 'x'] - b0.min[along === 'x' ? 'z' : 'x'], hl = Math.hypot(dv.x, dv.z) || 1, nx = -dv.z / hl, nz = dv.x / hl;
      const pm = new THREE.MeshStandardMaterial({ color: pc.color || '#6b4a2e', roughness: 0.9 }), rm = new THREE.MeshStandardMaterial({ color: pc.rope_color || '#a8845a', roughness: 1 });
      for (const [E, sg] of [[A, -1], [B, 1]]) for (const sd of [-1, 1]) { const px = E.x + nx * sd * (across / 2 - 0.1) + dv.x / hl * sg * 0.3, pz = E.z + nz * sd * (across / 2 - 0.1) + dv.z / hl * sg * 0.3, py = gyN([px, pz]); if (py == null || Math.abs(py - E.y) > 1.2) continue;
        const post = new THREE.Mesh(new THREE.CylinderGeometry(pr * 0.85, pr, ph + 0.5, 10), pm); post.position.set(px, py + ph / 2 - 0.25, pz);  post.castShadow = true; post.receiveShadow = true; scene.add(post);
        for (const ry of [0.72, 0.8, 0.88]) { const ring = new THREE.Mesh(new THREE.TorusGeometry(pr * 0.95, 0.022, 6, 14), rm); ring.rotation.x = Math.PI / 2; ring.position.set(px, py + ph * ry, pz); scene.add(ring); } } } }
  if (Array.isArray(L.waterfalls) && L.waterfalls.length) {
    scene.updateMatrixWorld(true);
    const rcW = new THREE.Raycaster(), dn = new THREE.Vector3(0, -1, 0);
    const surfY = (x, z, yFrom) => { rcW.set(new THREE.Vector3(x, yFrom, z), dn); const h = rcW.intersectObjects(placedPieces, true); return h.length ? h[0].point.y : null; };
    const wfMat = (o) => new THREE.ShaderMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide,
      uniforms: { uTime: U.uTime, uSpeed: { value: o.speed }, uStreaks: { value: o.streaks }, uFade: { value: o.fade }, uOpacity: { value: o.opacity }, uColA: { value: new THREE.Color(o.colA) }, uColB: { value: new THREE.Color(o.colB) }, uRiv: { value: o.riv || 0 }, uWm: { value: o.wm || 4 }, uDropM: { value: o.dropM || 30 } },
      vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: `uniform float uTime, uSpeed, uStreaks, uFade, uOpacity, uRiv, uWm, uDropM; uniform vec3 uColA, uColB; varying vec2 vUv;
        float h(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
        float n(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(h(i), h(i + vec2(1, 0)), f.x), mix(h(i + vec2(0, 1)), h(i + vec2(1, 1)), f.x), f.y); }
        void main(){ float t = uTime * uSpeed, u = vUv.x, v = vUv.y; u += 0.05 * (n(vec2(v * 5.0 - t * 0.4, 3.0)) - 0.5) * min(1.0, v * 6.0);
          float vq = uFade >= 1.0 ? v : sqrt(v + 0.02) * 1.9; // falling water speeds up: streaks stretch with the drop
          float s = n(vec2(u * uStreaks, vq * 1.4 - t)) * 0.55 + n(vec2(u * uStreaks * 2.7, vq * 5.0 - t * 1.6)) * 0.3 + n(vec2(u * uStreaks * 6.0, vq * 14.0 - t * 2.4)) * 0.15;
          float ew = 0.08 + 0.2 * n(vec2(v * 7.0 - t * 0.6, 1.7)), ew2 = 0.08 + 0.2 * n(vec2(v * 6.0 - t * 0.5, 9.2));
          float edge = smoothstep(0.0, ew, vUv.x) * smoothstep(1.0, 1.0 - ew2, vUv.x);
          float strand = uFade >= 1.0 ? 1.0 : mix(1.0, smoothstep(0.34, 0.56, n(vec2(u * 6.5 + 2.0, vq * 0.6 - t * 0.12))), 0.88 * smoothstep(0.02, 0.12, v));
          float topK = uFade >= 1.0 ? 0.0 : 1.0 - smoothstep(0.0, 0.3, v);
          float a = edge * strand * mix(mix(0.15, 1.0, smoothstep(0.3, 0.6, s)), 1.0, topK * 0.6) * (1.0 - 0.3 * smoothstep(0.15, 0.7, v)) * (uFade >= 1.0 ? 1.0 : 1.0 - smoothstep(uFade, 1.0, v)) * uOpacity;
          float body = sin(vUv.x * 3.14159); // the sheet is a rounded body of water: lit centre, shaded flanks
          vec3 c = mix(uColA * (0.7 + 0.3 * body), uColB, clamp(s * s + topK * 0.3, 0.0, 1.0));
          if (uRiv > 0.0) { // match_river: the top of the fall is drawn like the river that feeds it (same water colour, the same crisp flow streaks at the same
            // size in metres), and turns into the white broken sheet only as it drops: river and cascade read as one stream
            float xm = (vUv.x - 0.5) * uWm, m = v * uDropM, tr = uTime * 1.6;
            float st = n(vec2(xm * 7.0, m * 0.5 - tr * 1.5)) * 0.6 + n(vec2(xm * 17.0, m * 1.3 - tr * 2.4)) * 0.4, crisp = smoothstep(0.42, 0.72, st);
            float k = (1.0 - smoothstep(0.02, 0.42, v)) * uRiv;
            c = mix(c, mix(mix(uColA * 0.85, uColB, 0.3), uColB, crisp * (0.75 + 0.25 * smoothstep(0.0, 0.3, v))), k);
            a = mix(a, smoothstep(0.0, 0.03, vUv.x) * smoothstep(1.0, 0.97, vUv.x) * uOpacity, k);
            c += uColB * 0.22 * smoothstep(0.0, 0.006, v) * (1.0 - smoothstep(0.006, 0.05, v)) * uRiv; } // sheen where the water rolls over the lip
          gl_FragColor = vec4(c, a);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }` });
    const puffCv = document.createElement('canvas'); puffCv.width = puffCv.height = 128; { const g = puffCv.getContext('2d'), rg = g.createRadialGradient(64, 64, 0, 64, 64, 64); rg.addColorStop(0, 'rgba(255,255,255,0.9)'); rg.addColorStop(0.5, 'rgba(255,255,255,0.35)'); rg.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = rg; g.fillRect(0, 0, 128, 128); }
    const puffTex = new THREE.CanvasTexture(puffCv);
    for (const wf of L.waterfalls) {
      let tx = Number(wf.top[0]), tz = Number(wf.top[1]); const d = rad(Number(wf.dir_deg ?? 0)), dx = Math.sin(d), dz = -Math.cos(d);
      const W = Number(wf.width ?? 4), drop = Number(wf.drop ?? 40), out = Number(wf.out_m ?? 2.5);
      // unless edge:false, walk from `top` along the flow direction to where the ground ends: that is the lip
      if (wf.notch_m) { // the lip sits inside the island's outline: cut a notch through the host from the lip outward
        rcW.set(new THREE.Vector3(tx, 500, tz), dn); const hit = rcW.intersectObjects(placedPieces, true)[0];
        let host = hit ? hit.object : null; while (host && host.parent && !placedPieces.includes(host)) host = host.parent;
        if (host) { const len = (Number(wf.notch_m) + 4).toFixed(2), hw = (W / 2 + 0.05).toFixed(2), seen = new Set();
          host.traverse((o) => { if (!o.isMesh) return; for (const m of (Array.isArray(o.material) ? o.material : [o.material])) { if (!m || seen.has(m)) continue; seen.add(m);
            const prev = m.onBeforeCompile, pk = m.customProgramCacheKey ? m.customProgramCacheKey() : '';
            m.side = THREE.DoubleSide; m.customProgramCacheKey = () => pk + '|notch' + [tx, tz, dx, dz, len, hw].join(',');
            m.onBeforeCompile = (sh, r) => { if (prev) prev(sh, r);
              sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vCutW;').replace('#include <project_vertex>', '#include <project_vertex>\nvCutW = (modelMatrix * vec4(transformed, 1.0)).xyz;');
              sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vCutW;')
                .replace('#include <clipping_planes_fragment>', `#include <clipping_planes_fragment>
                  { vec2 q = vCutW.xz - vec2(${tx.toFixed(3)}, ${tz.toFixed(3)}); float al = dot(q, vec2(${dx.toFixed(4)}, ${dz.toFixed(4)})), pr = dot(q, vec2(${(-dz).toFixed(4)}, ${dx.toFixed(4)}));
                    if (al > 0.0 && al < ${len} && abs(pr) < ${hw}) discard; }`)
                .replace('#include <opaque_fragment>', 'if (!gl_FrontFacing) outgoingLight = vec3(0.05, 0.034, 0.024);\n#include <opaque_fragment>'); };
            m.needsUpdate = true; } }); }
      } else if (wf.edge !== false) { const y0 = surfY(tx, tz, 500); if (y0 != null) for (let s = 0.25; s < 40; s += 0.25) { const yy = surfY(tx + dx * s, tz + dz * s, 500); if (yy == null || yy < y0 - 1.5) { tx += dx * (s - 0.25); tz += dz * (s - 0.25); break; } } }
      const lipY = wf.y != null ? Number(wf.y) : ((surfY(tx - dx * 0.8, tz - dz * 0.8, 500) ?? 0) + 0.05);
      if (wf.notch_m) { // dark wet rock behind the fall, only as deep as the island is thick there
        const bx = tx - dx * 0.6, bz = tz - dz * 0.6; rcW.set(new THREE.Vector3(bx, lipY - 300, bz), new THREE.Vector3(0, 1, 0)); const uh = rcW.intersectObjects(placedPieces, true)[0];
        const bh = Math.max(0.5, Math.min(Number(wf.wall_m ?? 30), (uh ? lipY - uh.point.y : 6) - 0.4)), wall = new THREE.Mesh(new THREE.BoxGeometry(W + 0.2, bh, 0.5), new THREE.MeshStandardMaterial({ color: wf.wall_color || '#4a3a2c', roughness: 0.95 }));
        wall.position.set(tx - dx * 0.3, lipY - 0.12 - bh / 2, tz - dz * 0.3); wall.rotation.y = Math.atan2(dx, dz); scene.add(wall); }
      if (Array.isArray(wf.stream) && wf.stream.length > 1 && wf.carve_m) {
        // carve_m: the stream runs in a channel cut into the ground (the host piece's own vertices are lowered), and the water lies in it:
        // level from bank to bank, deeper and faster mid-stream, see-through at the shallows, mirror-like at grazing angles, foam at the banks and the lip
        const D0 = Number(wf.carve_m), sw = Number(wf.stream_width ?? W * 0.8), ext = Number(wf.carve_past_lip_m ?? 2.5);
        const pts = wf.stream.map((q) => new THREE.Vector3(Number(q[0]), 0, Number(q[1]))).concat([new THREE.Vector3(tx, 0, tz), new THREE.Vector3(tx + dx * ext, 0, tz + dz * ext)]);
        const curve = new THREE.CatmullRomCurve3(pts), N = 96, CS = [];
        for (let k = 0; k <= N; k++) { const q = curve.getPoint(k / N), tg = curve.getTangent(k / N); CS.push({ x: q.x, z: q.z, tx: tg.x, tz: tg.z, hw: sw * (0.5 + 0.5 * Math.min(1, k / (N * 0.45))) / 2 }); }
        const prof = (t) => { const e = Math.min(1, Math.max(0, (t - 0.42) / 0.58)); return 1 - e * e * (3 - 2 * e); };
        const carveAt = (x, z) => { let best = 9, srcK = 1; for (let k = 0; k < N; k++) { const a = CS[k], b = CS[k + 1], ex = b.x - a.x, ez = b.z - a.z, f = Math.min(1, Math.max(0, ((x - a.x) * ex + (z - a.z) * ez) / (ex * ex + ez * ez + 1e-9)));
            const t = Math.hypot(x - a.x - ex * f, z - a.z - ez * f) / (a.hw + (b.hw - a.hw) * f); if (t < best) { best = t; const e = Math.min(1, (k + f) / (N * 0.14)); srcK = e * e * (3 - 2 * e); } } return best >= 1 ? 0 : D0 * prof(best) * srcK; };
        // bank heights before the cut (the water level follows the lower bank, and only ever runs downhill)
        const bank = CS.map((c) => { const nl = Math.hypot(c.tx, c.tz) || 1, nxv = -c.tz / nl, nzv = c.tx / nl; let m = Infinity; for (const sg of [-1, 0, 1]) { const y = surfY(c.x + sg * nxv * c.hw, c.z + sg * nzv * c.hw, 500); if (y != null && y > lipY - 3) m = Math.min(m, y); } return m; });
        for (let k = 0; k <= N; k++) if (!isFinite(bank[k])) bank[k] = k ? bank[k - 1] : lipY; for (let k = 1; k <= N; k++) bank[k] = Math.min(bank[k], bank[k - 1]);
        const free = Number(wf.freeboard ?? 0.42) * D0, wy = bank.map((b) => b - free);
        rcW.set(new THREE.Vector3(CS[N >> 1].x, 500, CS[N >> 1].z), dn); const hh = rcW.intersectObjects(placedPieces, true)[0]; let host = hh ? hh.object : null; while (host && host.parent && !placedPieces.includes(host)) host = host.parent;
        if (host) { let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity; for (const c of CS) { x0 = Math.min(x0, c.x - c.hw); x1 = Math.max(x1, c.x + c.hw); z0 = Math.min(z0, c.z - c.hw); z1 = Math.max(z1, c.z + c.hw); }
          const yRef = Math.max(...bank), v = new THREE.Vector3(), nv = new THREE.Vector3(), seen = new Set(), seenG = new Set();
          host.traverse((o) => { if (!o.isMesh || seenG.has(o.geometry)) return; if (o.geometry.attributes.position.count > 0 && o.geometry === o.geometry) seenG.add(o.geometry);
            const g = o.geometry, pa = g.attributes.position, na = g.attributes.normal, mw = o.matrixWorld, inv = mw.clone().invert(), nm3 = new THREE.Matrix3().getNormalMatrix(mw), m3t = new THREE.Matrix3().setFromMatrix4(mw).transpose();
            const ca = new Float32Array(pa.count); let touched = 0;
            for (let i = 0; i < pa.count; i++) { v.fromBufferAttribute(pa, i).applyMatrix4(mw); if (v.x < x0 || v.x > x1 || v.z < z0 || v.z > z1) continue; const past = (v.x - tx) * dx + (v.z - tz) * dz > -0.35 && v.y > yRef - 5;
              if (!past && v.y < yRef - Number(wf.carve_reach_m ?? 1.8)) continue;
              const c = carveAt(v.x, v.z); if (c <= 0) continue; if (past && wf.carve_discard !== false && c > (typeof wf.carve_discard === 'number' ? wf.carve_discard : 0.25) * D0) { ca[i] = 3; touched++; continue; } const e = 0.08, cx = (carveAt(v.x + e, v.z) - carveAt(v.x - e, v.z)) / (2 * e), cz = (carveAt(v.x, v.z + e) - carveAt(v.x, v.z - e)) / (2 * e);
              ca[i] = c / D0; touched++; v.y -= c; v.applyMatrix4(inv); pa.setXYZ(i, v.x, v.y, v.z);
              if (na) { nv.fromBufferAttribute(na, i).applyMatrix3(nm3).normalize(); if (nv.y > 0.2) { nv.set(nv.x / nv.y + cx, 1, nv.z / nv.y + cz).normalize().applyMatrix3(m3t).normalize(); na.setXYZ(i, nv.x, nv.y, nv.z); } } }
            if (!touched) return; pa.needsUpdate = true; if (na) na.needsUpdate = true; g.setAttribute('aCarve', new THREE.BufferAttribute(ca, 1)); g.computeBoundingBox(); g.computeBoundingSphere(); if (g.boundsTree && g.computeBoundsTree) g.computeBoundsTree();
            for (const m of (Array.isArray(o.material) ? o.material : [o.material])) { if (!m || seen.has(m)) continue; seen.add(m); const prev = m.onBeforeCompile, pk = m.customProgramCacheKey ? m.customProgramCacheKey() : '', bed = new THREE.Color(wf.bed_color || '#4a4034');
              m.customProgramCacheKey = () => pk + '|carve'; m.onBeforeCompile = (sh, r) => { if (prev) prev(sh, r);
                sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nattribute float aCarve; varying float vCarve;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvCarve = aCarve;');
                sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vCarve;').replace('#include <color_fragment>', `#include <color_fragment>\n{ if (vCarve > 1.3) discard; float bk = smoothstep(0.06, 0.5, vCarve); diffuseColor.rgb = mix(diffuseColor.rgb, vec3(${bed.r.toFixed(4)}, ${bed.g.toFixed(4)}, ${bed.b.toFixed(4)}) * (0.75 + 0.5 * fract(sin(dot(floor(vViewPosition.xy * 9.0), vec2(12.9898, 78.233))) * 43758.5453)), bk); }`); };
              m.needsUpdate = true; } }); }
        // the water surface
        const NC = 12, SP = [], SU = [], ST = [], SF = [], SI = [], kEnd = (() => { let bk = N, bd = 1e9; for (let k = 0; k <= N; k++) { const dd = Math.hypot(CS[k].x - tx, CS[k].z - tz); if (dd < bd) { bd = dd; bk = k; } } return bk; })();
        for (let k = 0; k <= kEnd; k++) { const c = CS[k], nl = Math.hypot(c.tx, c.tz) || 1, nxv = -c.tz / nl, nzv = c.tx / nl;
          for (let cc = 0; cc <= NC; cc++) { const sgn = cc / NC * 2 - 1; SP.push(c.x + sgn * nxv * c.hw, wy[k], c.z + sgn * nzv * c.hw); SU.push(cc / NC, k / N * curve.getLength()); ST.push(c.tx / nl, 0, c.tz / nl); SF.push(0); } }
        // one_ribbon: the SAME surface carries on past the lip: it leaves level, bends over and falls, so river and cascade are one piece of water with one shader
        let rows = kEnd + 1; if (wf.one_ribbon) { const c = CS[kEnd], nl = Math.hypot(c.tx, c.tz) || 1, fx = c.tx / nl, fz = c.tz / nl, M = 110, outR = Number(wf.out_m ?? 2.5), sprR = Number(wf.spread ?? 0.45); let arc = kEnd / N * curve.getLength(), pf = 0, pyy = 0;
          for (let j = 1; j <= M; j++) { const vv = Math.pow(j / M, 2.2), fw = outR * Math.sqrt(vv), yy = -drop * vv, hwj = c.hw * (1 + sprR * vv); arc += Math.hypot(fw - pf, yy - pyy); pf = fw; pyy = yy;
            for (let cc = 0; cc <= NC; cc++) { const sgn = cc / NC * 2 - 1, bul = 0.25 * c.hw * Math.cos(sgn * Math.PI / 2) * Math.min(1, vv * 4) * Number(wf.bulge ?? 0.3); SP.push(c.x + fx * (fw + bul) - sgn * fz * hwj, wy[kEnd] + yy, c.z + fz * (fw + bul) + sgn * fx * hwj); SU.push(cc / NC, arc); ST.push(fx, 0, fz); SF.push(Math.max(vv, 1e-4)); } }
          rows += M; wf._ribbon = true; }
        for (let k = 0; k < rows - 1; k++) for (let cc = 0; cc < NC; cc++) { const a0 = k * (NC + 1) + cc, b0 = a0 + NC + 1; SI.push(a0, a0 + 1, b0 + 1, a0, b0 + 1, b0); }
        const sg2 = new THREE.BufferGeometry(); sg2.setAttribute('position', new THREE.Float32BufferAttribute(SP, 3)); sg2.setAttribute('uv', new THREE.Float32BufferAttribute(SU, 2)); sg2.setAttribute('aTan', new THREE.Float32BufferAttribute(ST, 3)); sg2.setAttribute('aFall', new THREE.Float32BufferAttribute(SF, 1)); sg2.setIndex(SI);
        const wc = wf.water || {}, total = kEnd / N * curve.getLength();
        const rm = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide,
          uniforms: { uTime: U.uTime, uSun: { value: SUN.clone() }, uSunCol: { value: new THREE.Color(wc.sun_color || SUN_CFG.color || '#ffd9a8') }, uSkyLo: { value: new THREE.Color(wc.sky_low || '#f0b888') }, uSkyHi: { value: new THREE.Color(wc.sky_high || '#7f86c4') },
            uDeep: { value: new THREE.Color(wc.deep || '#1f4a52') }, uBed: { value: new THREE.Color(wc.bed || '#8a7a5c') }, uFoam: { value: new THREE.Color(wf.foam || '#fff6ea') }, uD: { value: D0 }, uFree: { value: free }, uLen: { value: total }, uSpeed: { value: Number(wc.speed ?? 1.6) }, uClar: { value: Number(wc.clarity ?? 1) }, uOp: { value: Number(wf.stream_opacity ?? 1) }, uWid: { value: sw }, uRefl: { value: Number(wc.reflect ?? 0.7) }, uFoamK: { value: Number(wc.foam ?? 1) }, uStreak: { value: Number(wc.streaks ?? 0) }, uCalm: { value: Number(wc.calm ?? 0) }, uRib: { value: wf.one_ribbon ? 1 : 0 }, uFadeF: { value: Number(wf.fade ?? 0.72) } },
          vertexShader: `uniform float uTime, uSpeed; attribute vec3 aTan; attribute float aFall; varying float vF; varying vec2 vUv; varying vec3 vW, vT;
            void main(){ vUv = uv; vT = aTan; vF = aFall; vec3 p = position; float e = 1.0 - abs(uv.x * 2.0 - 1.0);
              p.y += e * (0.035 * sin(uv.y * 2.1 - uTime * uSpeed * 1.7 + uv.x * 4.0) + 0.02 * sin(uv.y * 5.3 - uTime * uSpeed * 2.9 - uv.x * 7.0));
              vec4 w = modelMatrix * vec4(p, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`,
          fragmentShader: `uniform float uTime, uD, uFree, uLen, uSpeed, uClar, uOp, uWid, uRefl, uFoamK, uStreak, uCalm, uRib, uFadeF; uniform vec3 uSun, uSunCol, uSkyLo, uSkyHi, uDeep, uBed, uFoam; varying float vF; varying vec2 vUv; varying vec3 vW, vT;
            float h(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
            float n(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(h(i), h(i + vec2(1, 0)), f.x), mix(h(i + vec2(0, 1)), h(i + vec2(1, 1)), f.x), f.y); }
            float prof(float t){ float e = clamp((t - 0.42) / 0.58, 0.0, 1.0); return 1.0 - e * e * (3.0 - 2.0 * e); }
            // the moving surface: ripples carried downstream, faster in the deep middle than along the banks (as a real channel flows)
            float surf1(vec2 q, float adv){ return 0.5 * n(vec2(q.x * 1.6, (q.y - adv) * 0.9)) + 0.3 * n(vec2(q.x * 3.7 + 5.0, (q.y - adv * 1.5) * 2.3)) + 0.2 * n(vec2(q.x * 8.0, (q.y - adv * 2.1) * 5.5)) + 0.1 * sin((q.y - adv * 2.4) * 3.0 + q.x * 2.0); }
            // the whole pattern rides downstream at the mean speed; the extra speed mid-channel is added in two overlapping phases so the pattern never smears
            float surf(vec2 q, float vel){ float t = uTime * uSpeed, T = 5.0, p1 = fract(t / T), p2 = fract(t / T + 0.5), sh = vel - 0.6;
              return mix(surf1(q, t * 0.6 + sh * (p1 - 0.5) * T), surf1(q + vec2(3.1, 1.7), t * 0.6 + sh * (p2 - 0.5) * T), abs(2.0 * p1 - 1.0)); }
            void main(){ float xr = abs(vUv.x * 2.0 - 1.0), depth = uD * prof(xr) * smoothstep(0.0, uLen * 0.16, vUv.y) - uFree; if (depth < -0.02) discard;
              float vel = 0.35 + 0.65 * (1.0 - xr * xr), toLip = smoothstep(uLen - 3.0, uLen, vUv.y); vel *= 1.0 + 1.2 * toLip;
              vec3 across = normalize(cross(vec3(0.0, 1.0, 0.0), vT)); vec2 q = vec2((vUv.x - 0.5) * uWid, vUv.y); float e = 0.06;
              float h0 = surf(q, vel), hx = (surf(q + vec2(e, 0.0), vel) - h0) / e, hy = (surf(q + vec2(0.0, e), vel) - h0) / e;
              vec3 N = normalize(vec3(0.0, 1.0, 0.0) - 0.22 * (1.0 - 0.97 * uCalm) * (hx * across + hy * vT)) /* calm: fewer ripples, long flow lines instead */, V = normalize(cameraPosition - vW);
              float fres = (0.02 + 0.98 * pow(1.0 - max(dot(N, V), 0.0), 5.0)) * uRefl;
              vec3 R = reflect(-V, N); vec3 sky = mix(uSkyLo, uSkyHi, pow(clamp(R.y, 0.0, 1.0), 0.6));
              float sd = max(dot(R, normalize(uSun)), 0.0); vec3 spec = uSunCol * (pow(sd, 260.0) * 4.0 + pow(sd, 18.0) * 0.18);
              // looking in: the bed seen through moving water, shifted by the ripples and dimmed with depth (red goes first, as in real water)
              vec2 bq = q + N.xz * depth * 0.9; float peb = 0.6 * n(bq * 5.0) + 0.4 * n(bq * 13.0);
              float caus = pow(0.5 + 0.5 * sin((n(bq * 2.2 + uTime * 0.25) + n(bq * 2.2 - uTime * 0.2 + 4.0)) * 6.2832), 3.0);
              vec3 bed = uBed * (0.55 + 0.6 * peb) * (1.0 + 0.5 * caus * uClar); vec3 tr = exp(-max(depth, 0.0) * vec3(2.6, 1.1, 0.9) / max(uClar, 0.05));
              vec3 body = mix(uDeep, bed, tr);
              float shore = 1.0 - smoothstep(0.0, 0.1, depth), fn = n(vec2(q.x * 7.0, q.y * 3.0 - uTime * uSpeed * vel * 1.3)) * 0.6 + n(vec2(q.x * 15.0, q.y * 8.0 - uTime * uSpeed * vel * 2.0)) * 0.4;
              float toLipW = smoothstep(uLen * 0.15, uLen, vUv.y), sv = mix(vel, 0.7, step(0.001, uCalm)), stq = n(vec2(q.x * 7.0, q.y * mix(0.7, 0.3, uCalm) - uTime * uSpeed * sv * 1.5 * mix(0.7, 0.3, uCalm) / 0.7)) * 0.6 + n(vec2(q.x * 17.0, q.y * mix(1.9, 0.8, uCalm) - uTime * uSpeed * sv * 1.5 * mix(1.9, 0.8, uCalm) / 0.7)) * 0.4; // calm: one speed across the whole stream, so the lines never shear into rings
              float foam = clamp(shore * mix(0.3 + 0.8 * fn, 0.7, uCalm) + smoothstep(0.66, 0.84, fn) * (0.05 + 0.95 * toLip) * (1.0 - uCalm) + toLip * toLip * 0.45 * (1.0 - 0.6 * uCalm) + smoothstep(0.5 - 0.08 * uCalm, 0.78, stq) * mix(0.12 + 0.75 * toLipW, 0.5 + 0.45 * toLipW, uCalm) * max(uStreak, uCalm), 0.0, 1.0) * uFoamK;
              vec3 col = mix(body, sky, fres) + spec; col = mix(col, uFoam, foam);
              float al = smoothstep(-0.02, 0.05, depth) * mix(0.9, 1.0, max(fres, foam)) * smoothstep(0.0, 0.8, vUv.y) * mix(1.0 - smoothstep(uLen - 0.9, uLen - 0.1, vUv.y), 1.0, uRib) * uOp;
              if (vF > 0.0) { // past the lip: the same water speeds up, whitens along its own flow lines, breaks into strands and thins out
                float fk = smoothstep(0.0, 0.1, vF), ln = n(vec2(q.x * 3.2 + 2.0, vUv.y * 0.1 - uTime * 0.3));
                float white = clamp(fk * (0.35 + 0.65 * smoothstep(0.3, 0.7, stq)) + 0.35 * smoothstep(0.15, 0.8, vF), 0.0, 1.0);
                col = mix(col, uFoam, white * 0.92); col += uFoam * 0.18 * smoothstep(0.0, 0.004, vF) * (1.0 - smoothstep(0.004, 0.04, vF));
                float strand = mix(1.0, smoothstep(0.28, 0.55, ln), 0.85 * smoothstep(0.06, 0.4, vF));
                al = smoothstep(-0.02, 0.05 + 0.25 * fk, depth) * mix(1.0, 0.25 + 0.75 * smoothstep(0.25, 0.6, stq), smoothstep(0.1, 0.6, vF)) * strand * (1.0 - smoothstep(uFadeF, 1.0, vF)) * uOp; }
              gl_FragColor = vec4(col, al);
              #include <tonemapping_fragment>
              #include <colorspace_fragment>
            }` });
        const riv = new THREE.Mesh(sg2, rm); riv.renderOrder = 19; riv.frustumCulled = false; scene.add(riv);
        // the fall leaves from the water level in the channel
        wf._lipY = wy[kEnd]; wf._path = CS.slice(0, kEnd + 1).map((c, k) => ({ x: c.x, z: c.z, tx: c.tx, tz: c.tz, hw: c.hw, y: wy[k] }));
      } else if (Array.isArray(wf.stream) && wf.stream.length > 1) { const pts = wf.stream.map((q) => new THREE.Vector3(Number(q[0]), 0, Number(q[1]))).concat([new THREE.Vector3(tx, 0, tz)]);
        const curve = new THREE.CatmullRomCurve3(pts), N = 48, SP = [], SU = [], SI = [], sw = Number(wf.stream_width ?? W * 0.8);
        const NC = 6;
        for (let k = 0; k <= N; k++) { const q = curve.getPoint(k / N), tg = curve.getTangent(k / N), nxv = -tg.z, nzv = tg.x, nl = Math.hypot(nxv, nzv) || 1, ww = sw * (0.45 + 0.55 * k / N) / 2;
          for (let c = 0; c <= NC; c++) { const sgn = c / NC * 2 - 1, x = q.x + sgn * nxv / nl * ww, z = q.z + sgn * nzv / nl * ww, y = (surfY(x, z, lipY + 60) ?? lipY) + 0.3; SP.push(x, Math.max(y, lipY - 0.3), z); SU.push(c / NC, k / N * 3); } }
        for (let k = 0; k < N; k++) for (let c = 0; c < NC; c++) { const a0 = k * (NC + 1) + c, b0 = a0 + NC + 1; SI.push(a0, a0 + 1, b0 + 1, a0, b0 + 1, b0); }
        const sg2 = new THREE.BufferGeometry(); sg2.setAttribute('position', new THREE.Float32BufferAttribute(SP, 3)); sg2.setAttribute('uv', new THREE.Float32BufferAttribute(SU, 2)); sg2.setIndex(SI);
        const sm = new THREE.Mesh(sg2, wfMat({ speed: 0.5, streaks: 7, fade: 5, opacity: Number(wf.stream_opacity ?? 0.9), colA: wf.stream_color || '#8fa6ba', colB: wf.foam || '#fff6ea' })); sm.renderOrder = 19; sm.frustumCulled = false; scene.add(sm); }
      // match_river: the fall is exactly as wide as the river where it reaches the lip, and centred on it
      let Wf = W; if (wf.match_river && wf._path && wf._path.length) { const e = wf._path[wf._path.length - 1], lat = (e.x - tx) * dz - (e.z - tz) * dx; Wf = 2 * e.hw * (typeof wf.match_river === 'number' ? wf.match_river : 1); tx += dz * (lat + Number(wf.fall_shift_m ?? 0)); tz += -dx * (lat + Number(wf.fall_shift_m ?? 0)); }
      const nx = 14, ny = wf.match_river ? 90 : 40, P = [], UV = [], I = [];
      for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) { const u = i / nx - 0.5, vv = wf.match_river ? Math.pow(j / ny, 2.2) : j / ny, w = Wf * (1 + Number(wf.spread ?? 0.45) * vv);
        P.push(u * w, -drop * vv, out * Math.sqrt(vv) + 0.25 * W * Math.cos(u * Math.PI) * Math.min(1, vv * 4) * Number(wf.bulge ?? 0.3)); UV.push(i / nx, vv); }
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const a0 = j * (nx + 1) + i, b0 = a0 + 1, c0 = a0 + nx + 2, d0 = a0 + nx + 1; I.push(a0, d0, c0, a0, c0, b0); }
      const fg = new THREE.BufferGeometry(); fg.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); fg.setAttribute('uv', new THREE.Float32BufferAttribute(UV, 2)); fg.setIndex(I);
      const colA = wf.color || '#9fb4c8', colB = wf.foam || '#fff6ea';
      for (const [k, op] of (wf._ribbon ? [] : [[0, 0.95], [1, 0.6]])) { const fall = new THREE.Mesh(fg, wfMat({ speed: 0.9 + 0.3 * k, streaks: 16 + 9 * k, fade: Number(wf.fade ?? 0.72), opacity: op * Number(wf.opacity ?? 1), colA, colB, riv: wf.match_river ? 1 : 0, wm: Wf, dropM: drop }));
        fall.position.set(tx + dx * (0.12 * k - (wf._lipY != null ? 0.45 : 0)), (wf._lipY ?? lipY) + 0.03, tz + dz * (0.12 * k - (wf._lipY != null ? 0.45 : 0))); fall.rotation.y = Math.atan2(dx, dz); fall.renderOrder = 20 + k; fall.frustumCulled = false; scene.add(fall); }
      const nm = Math.round(Number(wf.mist ?? 26)); let seed = 11; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
      for (let k = 0; k < nm; k++) { const vv = Number(wf.mist_from ?? 0.25) + (1.1 - Number(wf.mist_from ?? 0.25)) * rnd(), w = W * (1 + 0.45 * vv), sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: puffTex, color: wf.mist_color || '#fff1e2', transparent: true, opacity: (0.06 + 0.16 * rnd()) * (vv > 0.8 ? 1.5 : 1) * Number(wf.mist_opacity ?? 1), depthWrite: false, fog: false }));
        const off = (rnd() - 0.5) * w * 1.3, fw = out * Math.sqrt(Math.min(1, vv)) + (rnd() - 0.3) * W * 0.5;
        sp.position.set(tx + dx * fw + dz * off, lipY - drop * vv, tz + dz * fw - dx * off); sp.scale.setScalar(W * (0.9 + 2.4 * vv * rnd() + vv)); sp.renderOrder = 22; scene.add(sp); }
      // particles: {count, size, opacity, color, speed}: flecks of white water ride the river, go over the lip and down the fall as ONE stream,
      // so river and cascade read as the same body of water
      if (wf.particles && wf._path && wf._path.length > 2) { const pc = wf.particles === true ? {} : wf.particles, NP = Math.round(Number(pc.count ?? 1600)), path = wf._path, yaw = Math.atan2(dx, dz), cy = Math.cos(yaw), sy = Math.sin(yaw);
        const fx = tx - dx * 0.45, fz = tz - dz * 0.45, fy = wf._lipY + 0.05, fade = Number(wf.fade ?? 0.72), spread = Number(wf.spread ?? 0.45), bulge = Number(wf.bulge ?? 0.3);
        const pos = new Float32Array(NP * 3), aA = new Float32Array(NP), aS = new Float32Array(NP), sd = []; for (let i = 0; i < NP; i++) sd.push([rnd(), rnd() * 2 - 1, 0.6 + 0.8 * rnd(), rnd()]);
        const pg = new THREE.BufferGeometry(); pg.setAttribute('position', new THREE.BufferAttribute(pos, 3)); pg.setAttribute('aA', new THREE.BufferAttribute(aA, 1)); pg.setAttribute('aS', new THREE.BufferAttribute(aS, 1));
        const pm = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, uniforms: { uMap: { value: puffTex }, uCol: { value: new THREE.Color(pc.color || wf.foam || '#fff6ea') }, uPx: { value: 1 } },
          vertexShader: 'attribute float aA, aS; varying float vA; uniform float uPx; void main(){ vA = aA; vec4 mv = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * mv; gl_PointSize = aS * uPx / max(0.1, -mv.z); }',
          fragmentShader: 'uniform sampler2D uMap; uniform vec3 uCol; varying float vA; void main(){ float a = texture2D(uMap, gl_PointCoord).a * vA; if (a < 0.004) discard; gl_FragColor = vec4(uCol, a);\n#include <tonemapping_fragment>\n#include <colorspace_fragment>\n}' });
        const pts = new THREE.Points(pg, pm); pts.frustumCulled = false; pts.renderOrder = 23; scene.add(pts);
        const Tr = Number(pc.river_s ?? 5.0), Tf = Number(pc.fall_s ?? 2.6), Tc = Tr + Tf, size = Number(pc.size ?? 0.34), op = Number(pc.opacity ?? 0.55), spd = Number(pc.speed ?? 1);
        frameHooks.push((t) => { const tt = (t ?? U.uTime.value) * spd; pm.uniforms.uPx.value = renderer.domElement.height / (2 * Math.tan(rad(camera.fov) / 2));
          for (let i = 0; i < NP; i++) { const s0 = sd[i], ph = ((tt / Tc + s0[0]) % 1) * Tc; let x, y, z, al;
            if (ph < Tr) { const a = Math.pow(ph / Tr, 0.8) * (path.length - 1), k = Math.min(path.length - 2, Math.floor(a)), f = a - k, A = path[k], B = path[k + 1], nl = Math.hypot(A.tx, A.tz) || 1, hw = (A.hw + (B.hw - A.hw) * f) * 0.62 * s0[1];
              x = A.x + (B.x - A.x) * f - A.tz / nl * hw; z = A.z + (B.z - A.z) * f + A.tx / nl * hw; y = A.y + (B.y - A.y) * f + 0.05; al = (0.25 + 0.75 * Math.pow(ph / Tr, 2)) * Math.min(1, ph / 0.6); }
            else { const vv = Math.pow((ph - Tr) / Tf, 1.7) * Math.min(1, fade + 0.25), u = s0[1] * 0.46, w = W * (1 + spread * vv), lx = u * w, lz = out * Math.sqrt(vv) + 0.25 * W * Math.cos(u * Math.PI) * Math.min(1, vv * 4) * bulge + 0.12;
              x = fx + lx * cy + lz * sy; z = fz - lx * sy + lz * cy; y = fy - drop * vv; al = 1 - Math.min(1, Math.max(0, (vv - fade * 0.7) / (fade * 0.5 + 0.05))); }
            pos[i * 3] = x; pos[i * 3 + 1] = y; pos[i * 3 + 2] = z; aA[i] = al * op * (0.5 + 0.5 * s0[3]); aS[i] = size * s0[2] * (ph < Tr ? 1 : 1.5); }
          pg.attributes.position.needsUpdate = true; pg.attributes.aA.needsUpdate = true; pg.attributes.aS.needsUpdate = true; }); }
    }
  }
  // props: [{file, pos:[x,z], size_m, yaw_deg, sink_m, tint:[r,g,b], tilt_deg}]: small generated objects (boulders, stepping stones) set down on whatever ground
  // lies under them (after a stream bed has been carved), `size_m` wide, sunk `sink_m` into it
  if (Array.isArray(L.props) && L.props.length) { scene.updateMatrixWorld(true); const rcP = new THREE.Raycaster(), dnP = new THREE.Vector3(0, -1, 0), hosts = placedPieces.slice();
    for (const pr of L.props) { const g = cloneGLB(await loadGLB(pr.file), false), bb = new THREE.Box3().setFromObject(g), sz = bb.getSize(new THREE.Vector3()), k = Number(pr.size_m ?? 1) / Math.max(sz.x, sz.z, 1e-4);
      const holder = new THREE.Group(); g.position.set(-(bb.min.x + bb.max.x) / 2, -bb.min.y, -(bb.min.z + bb.max.z) / 2); holder.add(g); holder.scale.set(k, k * Number(pr.height_scale ?? 1), k); holder.rotation.set(rad(Number(pr.tilt_deg ?? 0)), rad(Number(pr.yaw_deg ?? 0)), 0);
      const x = Number(pr.pos[0]), z = Number(pr.pos[1]); rcP.set(new THREE.Vector3(x, 500, z), dnP); const h = rcP.intersectObjects(hosts, true)[0]; if (!h && pr.y == null) continue;
      holder.position.set(x, (pr.y != null ? Number(pr.y) : h.point.y) - Number(pr.sink_m ?? 0.05), z);
      const tn = Array.isArray(pr.tint) ? pr.tint : [1, 1, 1];
      g.traverse((o) => { if (!o.isMesh) return; o.castShadow = true; o.receiveShadow = true; o.material = o.material.clone(); o.material.color.multiply(new THREE.Color(tn[0], tn[1], tn[2])); o.material.roughness = 1; o.material.metalness = 0; o.material.envMapIntensity = Number(pr.env ?? 0.25); });
      scene.add(holder); }
  }
  // grass_blades: {pieces:[names], count, height:[lo,hi], width, color_base, color_tip, min_up, sway}: tufts of real blades standing on the up-facing parts of those pieces
  // (spread evenly by area, none in a carved stream bed); they catch the light and move in the wind
  if (L.grass_blades) { const gb = L.grass_blades, names = gb.pieces || Object.keys(pieces), minUp = Number(gb.min_up ?? 0.82), total = Math.round(Number(gb.count ?? 8000));
    scene.updateMatrixWorld(true); const tris = []; let areaSum = 0; const va = new THREE.Vector3(), vb = new THREE.Vector3(), vc = new THREE.Vector3(), e1 = new THREE.Vector3(), e2 = new THREE.Vector3(), nn = new THREE.Vector3();
    for (const nm of names) { const h = pieces[nm]; if (!h) continue; h.traverse((o) => { if (!o.isMesh) return; const g = o.geometry, pa = g.attributes.position, ix = g.index, ca = g.attributes.aCarve, cnt = ix ? ix.count : pa.count;
      for (let i = 0; i < cnt; i += 3) { const a = ix ? ix.getX(i) : i, b = ix ? ix.getX(i + 1) : i + 1, c = ix ? ix.getX(i + 2) : i + 2; if (ca && (ca.getX(a) > 0.02 || ca.getX(b) > 0.02 || ca.getX(c) > 0.02)) continue;
        va.fromBufferAttribute(pa, a).applyMatrix4(o.matrixWorld); vb.fromBufferAttribute(pa, b).applyMatrix4(o.matrixWorld); vc.fromBufferAttribute(pa, c).applyMatrix4(o.matrixWorld);
        nn.crossVectors(e1.subVectors(vb, va), e2.subVectors(vc, va)); const ar = nn.length() / 2; if (ar < 1e-7 || Math.abs(nn.y) / (2 * ar) < minUp) continue;
        if (gb.min_y != null && va.y < Number(gb.min_y)) continue; areaSum += ar; tris.push(va.x, va.y, va.z, vb.x, vb.y, vb.z, vc.x, vc.y, vc.z, areaSum); } }); }
    if (tris.length) { let seed = 1234567; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
      const P = [], C = [], SW = [], I = [], cB = new THREE.Color(gb.color_base || '#3c5410'), cT = new THREE.Color(gb.color_tip || '#b4cf46'), h0 = (gb.height || [0.16, 0.42])[0], h1 = (gb.height || [0.16, 0.42])[1], bw = Number(gb.width ?? 0.045), nT = tris.length / 10;
      for (let k = 0; k < total; k++) { const r = rnd() * areaSum; let lo = 0, hi = nT - 1; while (lo < hi) { const m = (lo + hi) >> 1; if (tris[m * 10 + 9] < r) lo = m + 1; else hi = m; }
        const o = lo * 10; let u = rnd(), w = rnd(); if (u + w > 1) { u = 1 - u; w = 1 - w; } const x = tris[o] + (tris[o + 3] - tris[o]) * u + (tris[o + 6] - tris[o]) * w, y = tris[o + 1] + (tris[o + 4] - tris[o + 1]) * u + (tris[o + 7] - tris[o + 1]) * w, z = tris[o + 2] + (tris[o + 5] - tris[o + 2]) * u + (tris[o + 8] - tris[o + 2]) * w;
        const tint = 0.75 + 0.5 * rnd();
        for (let b = 0; b < 4; b++) { const an = rnd() * Math.PI * 2, hgt = h0 + (h1 - h0) * rnd() * rnd(), lean = 0.1 + 0.35 * rnd(), ox = (rnd() - 0.5) * 0.14, oz = (rnd() - 0.5) * 0.14, dx = Math.cos(an), dz = Math.sin(an), base = P.length / 3;
          for (const [f, wd] of [[0, 1], [0.5, 0.7], [1, 0]]) { const lx = -dz * lean * hgt * f * f, lz = dx * lean * hgt * f * f, col = cB.clone().lerp(cT, Math.pow(f, 0.7)).multiplyScalar(tint);
            for (const sd of (wd ? [-1, 1] : [0])) { P.push(x + ox + dx * sd * bw * wd / 2 + lx, y - 0.02 + hgt * f, z + oz + dz * sd * bw * wd / 2 + lz); C.push(col.r, col.g, col.b); SW.push(f); } }
          I.push(base, base + 1, base + 3, base, base + 3, base + 2, base + 2, base + 3, base + 4); } }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('color', new THREE.Float32BufferAttribute(C, 3)); g.setAttribute('aSway', new THREE.Float32BufferAttribute(SW, 1)); g.setIndex(I);
      const nrm = new Float32Array(P.length); for (let i = 1; i < nrm.length; i += 3) nrm[i] = 1; g.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
      const mat = new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.9, metalness: 0, envMapIntensity: 0.1 }), swA = Number(gb.sway ?? 0.05).toFixed(3);
      mat.onBeforeCompile = (sh) => { sh.uniforms.uTime = U.uTime; sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nuniform float uTime; attribute float aSway;')
        .replace('#include <begin_vertex>', `#include <begin_vertex>\n{ float ph = position.x * 0.7 + position.z * 0.5; transformed.x += aSway * aSway * ${swA} * (sin(uTime * 1.6 + ph) + 0.5 * sin(uTime * 3.1 + ph * 2.3)); transformed.z += aSway * aSway * ${swA} * 0.6 * sin(uTime * 1.3 + ph * 1.7); }`); };
      const mesh = new THREE.Mesh(g, mat); mesh.receiveShadow = true; mesh.castShadow = false; mesh.frustumCulled = false; scene.add(mesh); } }
  if (GRADE_ON) measureGradeFromPhotoView();
  initLightTweaks();
  const want = new URLSearchParams(location.search).get('view');
  setView(views.find((v) => v.toLowerCase() === (want || '').toLowerCase()) || 'Photo');
  updatePlantLOD(true);
  updateCover(true);
  loaded = true;
  renderFrame();
  if (!V.ready) { V.ready = true; document.getElementById('load').style.display = 'none'; showStat(); }
})().catch((e) => {
  console.error(e);
  V.error = e && e.message ? e.message : String(e);
  stat.textContent = 'load error: ' + V.error;
  document.getElementById('load').style.display = 'none';
  V.ready = true;
});
</script></body></html>
"""

if __name__ == "__main__":
    main()
