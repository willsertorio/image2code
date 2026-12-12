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
            aa = p.get("arc_array")
            sm = aa.get("seat_model") if isinstance(aa, dict) else None
            if isinstance(sm, dict):
                if sm.get("file"):
                    files.append(sm["file"])
                if sm.get("tablet_file"):
                    files.append(sm["tablet_file"])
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
            if isinstance(aa, dict):
                if isinstance(aa.get("step_material"), dict):
                    merged = dict(room_fm) if isinstance(room_fm, dict) else {}
                    merged.update(aa["step_material"])
                    _req_surf_pbr(merged)
                ast = aa.get("aisle_stairs")
                if isinstance(ast, dict) and isinstance(ast.get("material"), dict):
                    _req_surf_pbr(ast["material"])
                # arc_array.seat_model: embed wood and fabric PBR sets
                sm = aa.get("seat_model")
                if isinstance(sm, dict):
                    _req_surf_pbr(sm.get("wood"))
                    _req_surf_pbr(sm.get("fabric"))
        for bx in layout.get("boxes", []) or []:
            if isinstance(bx, dict) and isinstance(bx.get("material"), dict):
                _req_surf_pbr(bx["material"])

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

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = (L.exposure ?? 1.0) * LIGHT_EXP;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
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
// camera.roll_deg: roll angle in degrees for explicit photo view
const CAM_ROLL_DEG = (CAM.roll_deg != null && Number.isFinite(Number(CAM.roll_deg))) ? Number(CAM.roll_deg) : 0;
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
const postTweaks = { contrast: 1.0, saturation: 1.0, temperature: 0.0, depth_of_field: 0.0, focus_distance_m: 8.0 };
function isPostActive() {
  return GRADE_ON || postTweaks.depth_of_field > 1e-4 || Math.abs(postTweaks.contrast - 1.0) > 1e-4 || Math.abs(postTweaks.saturation - 1.0) > 1e-4 || Math.abs(postTweaks.temperature) > 1e-4;
}
function ensurePostPass() {
  if (gradeRT) return;
  const dpr = renderer.getPixelRatio();
  const rw = Math.max(1, Math.floor(innerWidth * dpr));
  const rh = Math.max(1, Math.floor(innerHeight * dpr));
  gradeRT = new THREE.WebGLRenderTarget(rw, rh, {
    type: THREE.HalfFloatType,
    samples: renderer.capabilities.isWebGL2 ? 4 : 0,
  });
  const depthTex = gradeRT.stencilBuffer
    ? new THREE.DepthTexture(rw, rh, THREE.UnsignedInt248Type, undefined, undefined, undefined, THREE.NearestFilter, THREE.NearestFilter, undefined, THREE.DepthStencilFormat)
    : new THREE.DepthTexture(rw, rh, THREE.UnsignedIntType);
  depthTex.minFilter = THREE.NearestFilter;
  depthTex.magFilter = THREE.NearestFilter;
  gradeRT.depthTexture = depthTex;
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
      tDepth: { value: gradeRT.depthTexture },
      tLut: { value: lutTex },
      uExposure: { value: renderer.toneMappingExposure },
      uStrength: { value: 0 },
      uVignette: { value: 0 },
      uContrast: { value: postTweaks.contrast },
      uSaturation: { value: postTweaks.saturation },
      uTemperature: { value: postTweaks.temperature },
      uDofStrength: { value: 0 },
      uFocusDist: { value: postTweaks.focus_distance_m },
      uCamNear: { value: camera.near },
      uCamFar: { value: camera.far },
      uResolution: { value: new THREE.Vector2(rw, rh) },
    },
    depthTest: false, depthWrite: false, toneMapped: false,
    vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`,
    fragmentShader: `
      uniform sampler2D tScene; uniform sampler2D tDepth; uniform sampler2D tLut; uniform float uExposure; uniform float uStrength; uniform float uVignette;
      uniform float uContrast; uniform float uSaturation; uniform float uTemperature;
      uniform float uDofStrength; uniform float uFocusDist; uniform float uCamNear; uniform float uCamFar; uniform vec2 uResolution;
      varying vec2 vUv;
      float hash(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
      vec3 RRTAndODTFit(vec3 v){ return (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081); }
      vec3 ACESFilmic(vec3 color){
        const mat3 A = mat3(vec3(0.59719,0.07600,0.02840),vec3(0.35458,0.90834,0.13383),vec3(0.04823,0.01566,0.83777));
        const mat3 B = mat3(vec3(1.60475,-0.10208,-0.00327),vec3(-0.53108,1.10813,-0.07276),vec3(-0.07367,-0.00605,1.07602));
        return clamp(B * RRTAndODTFit(A * (color * (uExposure / 0.6))), 0.0, 1.0);
      }
      vec3 toSrgb(vec3 c){ c = clamp(c, 0.0, 1.0); return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c)); }
      float linearDepth(float depth){
        return (uCamNear * uCamFar) / max(1e-6, uCamFar - depth * (uCamFar - uCamNear));
      }
      float dofCoc(float d){
        float h = uResolution.y;
        return min(uDofStrength * 0.012 * h * abs(d - uFocusDist) / max(d, 0.05), 0.03 * h);
      }
      vec3 sampleSceneDof(vec2 uv){
        vec3 centerCol = max(texture2D(tScene, uv).rgb, vec3(0.0));
        if (uDofStrength <= 0.0001) return centerCol;
        float h = uResolution.y;
        float maxR = 0.03 * h * min(1.0, uDofStrength);
        if (maxR < 0.5) return centerCol;
        float d0 = linearDepth(texture2D(tDepth, uv).r);
        float c0 = dofCoc(d0);
        vec3 acc = min(centerCol, vec3(8.0));
        float wSum = 1.0;
        vec2 invRes = 1.0 / max(uResolution, vec2(1.0));
        for (int i = 1; i <= 40; i++) {
          float fi = float(i);
          float r = sqrt(fi / 40.0) * maxR;
          float ang = fi * 2.39996;
          vec2 suv = clamp(uv + vec2(cos(ang), sin(ang)) * r * invRes, vec2(0.001), vec2(0.999));
          float ds = linearDepth(texture2D(tDepth, suv).r);
          float cs = dofCoc(ds);
          if (ds > d0) cs = min(cs, 2.0 * c0);
          float w = smoothstep(r - 1.0, r + 1.0, cs);
          if (w > 0.0) {
            vec3 scol = min(max(texture2D(tScene, suv).rgb, vec3(0.0)), vec3(8.0));
            acc += scol * w;
            wSum += w;
          }
        }
        return acc / wSum;
      }
      void main(){
        vec3 disp = toSrgb(ACESFilmic(sampleSceneDof(vUv)));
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
// arc_array seat-bowl camera clearance (center, r0, rows, row_spacing, row_rise, base_y, a0, a1, aisles, warp, keep_inside)
const seatBowls = [];
function clampAboveSeatBowls(v) {
  for (let i = 0; i < seatBowls.length; i++) {
    const bowl = seatBowls[i];
    if (bowl.keepInside) {
      const kdx = v.x - bowl.keepInside.cx, kdz = v.z - bowl.keepInside.cz;
      const maxR = bowl.keepInside.r + 0.3;
      if (kdx * kdx + kdz * kdz > maxR * maxR) continue;
    }
    let wx = 0, wz = 0;
    if (bowl.warp && bowl.warp.active) {
      for (let it = 0; it < 4; it++) {
        let wa = Math.atan2(v.z - wz - bowl.cz, v.x - wx - bowl.cx);
        while (wa - bowl.aMid > Math.PI) wa -= Math.PI * 2;
        while (wa - bowl.aMid < -Math.PI) wa += Math.PI * 2;
        const s = bowl.warp.weight(wa);
        wx = s * bowl.warp.dx;
        wz = s * bowl.warp.dz;
      }
    }
    const dx = v.x - wx - bowl.cx, dz = v.z - wz - bowl.cz;
    const rr = Math.hypot(dx, dz);
    let ang = Math.atan2(dz, dx);
    while (ang - bowl.aMid > Math.PI) ang -= Math.PI * 2;
    while (ang - bowl.aMid < -Math.PI) ang += Math.PI * 2;
    const rLast = bowl.r0 + Math.max(0, bowl.rows - 1) * bowl.rowSpacing;
    if (rr < bowl.r0 - 0.55 || rr > rLast + 0.55 || ang < bowl.aMin - 0.03 || ang > bowl.aMax + 0.03) continue;
    let inAisle = false;
    for (let k = 0; k < bowl.aisles.length; k++) {
      const ai = bowl.aisles[k];
      let da = Math.abs(ang - ai.angle);
      if (da > Math.PI) da = Math.abs(da - Math.PI * 2);
      if (da * rr < ai.width * 0.5 - 0.15) { inAisle = true; break; }
    }
    if (inAisle) continue;
    const rowPos = bowl.rowSpacing > 1e-6
      ? Math.min(Math.max(0, bowl.rows - 1), Math.max(0, (rr - bowl.r0) / bowl.rowSpacing + 0.5))
      : 0;
    const edge = Math.min(1, Math.min(rr - (bowl.r0 - 0.55), rLast + 0.55 - rr) / 0.3);
    const yMin = bowl.y0 + rowPos * bowl.rowRise + 1.28 * edge;
    if (v.y < yMin) v.y = roomBounds ? Math.min(roomBounds.h - 0.2, yMin) : yMin;
  }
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
      color: '#ffffff',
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

      const makeFoyerTileTex = () => {
        const sz = 256, cells = 4, step = sz / cells;
        const c = document.createElement('canvas');
        c.width = c.height = sz;
        const ctx = c.getContext('2d');
        ctx.fillStyle = '#9a968e';
        ctx.fillRect(0, 0, sz, sz);
        const rng = makeRng(711);
        for (let r = 0; r < cells; r++) {
          for (let col = 0; col < cells; col++) {
            const v = Math.round(218 + (rng() - 0.5) * 18);
            ctx.fillStyle = `rgb(${v},${v - 2},${v - 6})`;
            ctx.fillRect(col * step + 2, r * step + 2, step - 4, step - 4);
          }
        }
        const t = new THREE.CanvasTexture(c);
        t.colorSpace = THREE.SRGBColorSpace;
        t.wrapS = t.wrapT = THREE.RepeatWrapping;
        t.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
        t.needsUpdate = true;
        return t;
      };

      const makeFoyerStreetTex = () => {
        const w = 512, h = 256;
        const c = document.createElement('canvas');
        c.width = w; c.height = h;
        const ctx = c.getContext('2d');
        const skyGrad = ctx.createLinearGradient(0, 0, 0, h * 0.78);
        skyGrad.addColorStop(0.0, '#cfe2f5');
        skyGrad.addColorStop(0.55, '#e8f0f7');
        skyGrad.addColorStop(1.0, '#f5f6f7');
        ctx.fillStyle = skyGrad;
        ctx.fillRect(0, 0, w, h);

        const roadY = Math.round(h * 0.80);
        const rng = makeRng(733);
        let bx = 0;
        while (bx < w) {
          const bw = Math.round(32 + rng() * 44);
          const bh = Math.round(h * (0.24 + rng() * 0.34));
          const by = roadY - bh;
          const g = Math.round(206 + rng() * 24);
          ctx.fillStyle = `rgb(${g},${g + 1},${g + 3})`;
          ctx.fillRect(bx, by, bw, bh);
          ctx.strokeStyle = 'rgba(150,156,164,0.35)';
          ctx.lineWidth = 1;
          ctx.strokeRect(bx + 0.5, by + 0.5, bw - 1, bh - 1);

          const cols = Math.max(2, Math.floor((bw - 8) / 9));
          const rows = Math.max(2, Math.floor((bh - 10) / 11));
          const padX = (bw - cols * 9 + 4) * 0.5;
          ctx.fillStyle = '#aeb5be';
          for (let r = 0; r < rows; r++) {
            for (let col = 0; col < cols; col++) {
              ctx.fillRect(bx + padX + col * 9, by + 6 + r * 11, 5, 6);
            }
          }
          bx += bw + Math.round(3 + rng() * 6);
        }

        ctx.fillStyle = '#bcc0c6';
        ctx.fillRect(0, roadY, w, h - roadY);
        ctx.fillStyle = '#d2d5da';
        ctx.fillRect(0, roadY, w, 3);

        const t = new THREE.CanvasTexture(c);
        t.colorSpace = THREE.SRGBColorSpace;
        t.needsUpdate = true;
        return t;
      };

      const makeFoyerBrickTex = () => {
        const sz = 256, rows = 12, cols = 4;
        const rowH = sz / rows, colW = sz / cols;
        const c = document.createElement('canvas');
        c.width = c.height = sz;
        const ctx = c.getContext('2d');
        ctx.fillStyle = '#4c4540';
        ctx.fillRect(0, 0, sz, sz);
        const reds = ['#9e4d3c', '#8c3f30', '#ad5a46', '#7d382a'];
        const rng = makeRng(751);
        for (let r = 0; r < rows; r++) {
          const xOff = (r % 2) * (colW * 0.5);
          for (let col = -1; col <= cols; col++) {
            ctx.fillStyle = reds[Math.floor(rng() * reds.length)];
            ctx.fillRect(col * colW + xOff + 2, r * rowH + 2, colW - 4, rowH - 4);
          }
        }
        const t = new THREE.CanvasTexture(c);
        t.colorSpace = THREE.SRGBColorSpace;
        t.wrapS = t.wrapT = THREE.RepeatWrapping;
        t.repeat.set(1 / 0.85, 1 / 0.85);
        t.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
        t.needsUpdate = true;
        return t;
      };

      const makeNoticeBoardTex = () => {
        const w = 256, h = 160;
        const c = document.createElement('canvas');
        c.width = w; c.height = h;
        const ctx = c.getContext('2d');
        ctx.fillStyle = '#c4ae8c';
        ctx.fillRect(0, 0, w, h);
        const notes = [
          [16, 18, 44, 56, '#f6f5f0'], [70, 14, 52, 66, '#fbf9e6'], [134, 20, 48, 58, '#edf3f8'],
          [194, 16, 44, 52, '#f8f6f2'], [22, 86, 56, 54, '#f3f5f8'], [92, 92, 46, 50, '#f9f6ee'],
          [152, 88, 62, 52, '#faf8f2'],
        ];
        for (const [nx, ny, nw, nh, col] of notes) {
          ctx.fillStyle = col;
          ctx.fillRect(nx, ny, nw, nh);
          ctx.fillStyle = '#c84b3a';
          ctx.beginPath(); ctx.arc(nx + nw * 0.5, ny + 5, 3, 0, Math.PI * 2); ctx.fill();
        }
        const t = new THREE.CanvasTexture(c);
        t.colorSpace = THREE.SRGBColorSpace;
        t.needsUpdate = true;
        return t;
      };

      let foyerTileTex = null, foyerStreetTex = null, foyerBrickTex = null, foyerNoticeTex = null;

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
        // glass_opacity: opacity of the clear glass panes (default 0.14)
        const glassOpacity = ge.glass_opacity != null ? Math.min(1, Math.max(0, Number(ge.glass_opacity))) : 0.14;
        // glass_reflect: environment-reflection strength of the clear glass panes (default 1.2)
        const glassReflect = ge.glass_reflect != null ? Math.max(0, Number(ge.glass_reflect)) : 1.2;
        // door_strip_color: colour of the frosted glass in the door leaf (default #f2f6f8)
        const doorStripColor = ge.door_strip_color || '#f2f6f8';
        // door_strip_opacity: opacity of the frosted glass in the door leaf (default 0.26)
        const doorStripOpacity = ge.door_strip_opacity != null ? Math.min(1, Math.max(0, Number(ge.door_strip_opacity))) : 0.26;
        // door_color: colour of the door wood (default #f4e8d8 with wood PBR, #b9824e otherwise)
        const doorColor = ge.door_color || null;
        // door_bands: number of alternating wood/frosted-glass band pairs on the door leaf (default 0 = legacy leaf)
        const doorBands = Math.max(0, Math.floor(Number(ge.door_bands ?? 0)));
        // door_plates: whether to add metal kick and push plates on the door leaf (default true)
        const doorPlates = ge.door_plates !== false;
        // foyer_brightness: multiplier for emissive intensity of all lobby materials (default 1)
        const foyerBright = ge.foyer_brightness != null ? Math.max(0, Number(ge.foyer_brightness)) : 1.0;
        // foyer_detail: whether to populate the lobby with tiled floor, street view, brick pier, counter, doors, spots and bench (default true)
        const foyerDetail = ge.foyer_detail !== false;
        // exterior_brightness: multiplier for emissive intensity of the far exterior window plane (default 0.62)
        const exteriorBright = ge.exterior_brightness != null ? Math.max(0, Number(ge.exterior_brightness)) : 0.62;

        const frameMat = new THREE.MeshStandardMaterial({ color: frameColor, roughness: 0.36, metalness: 0.42 });
        const glassMat = new THREE.MeshStandardMaterial({
          color: '#eef6f9', transparent: true, opacity: glassOpacity, roughness: 0.05, metalness: 0.12,
          envMapIntensity: glassReflect, depthWrite: false, side: THREE.DoubleSide,
        });
        const frostedGlassMat = new THREE.MeshStandardMaterial({
          color: doorStripColor, transparent: true, opacity: doorStripOpacity, roughness: 0.16, metalness: 0.08,
          envMapIntensity: 1.0, depthWrite: false, side: THREE.DoubleSide,
        });
        const hasWoodPbr = !!(D.room_pbr && D.room_pbr['wood:' + woodTexName]);
        const doorWoodMat = new THREE.MeshStandardMaterial({
          color: doorColor || (hasWoodPbr ? '#f4e8d8' : '#b9824e'), roughness: 0.52, metalness: 0.04,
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
          if (doorBands === 0) {
            addBox(grp, jambW, doorH, mD, -0.5 * actualDoorW - 0.5 * jambW, yBot + 0.5 * doorH, 0, frameMat);
            addBox(grp, jambW, doorH, mD, 0.5 * actualDoorW + 0.5 * jambW, yBot + 0.5 * doorH, 0, frameMat);
          }
          addBox(grp, chordLen - mW, jambW, mD, 0, yDoorTop + 0.5 * jambW, 0, frameMat);

          // Wooden door leaf (banded mode when doorBands > 0, legacy 3-strip mode otherwise)
          const leafW = actualDoorW - 0.01;
          const leafH = doorH - 0.01;
          const leafD = 0.048;
          let stileW;
          if (doorBands > 0) {
            stileW = Math.min(0.075, leafW * 0.09);
            const innerW = Math.max(0.1, leafW - 2 * stileW);
            addBox(grp, stileW, leafH, leafD, -0.5 * leafW + 0.5 * stileW, yBot + 0.5 * leafH, 0, doorWoodMat, true);
            addBox(grp, stileW, leafH, leafD, 0.5 * leafW - 0.5 * stileW, yBot + 0.5 * leafH, 0, doorWoodMat, true);
            const topRailH = leafH * 0.035;
            addBox(grp, innerW, topRailH, leafD, 0, yBot + leafH - 0.5 * topRailH, 0, doorWoodMat, true);
            const nTotalBands = 2 * doorBands;
            const bandH = (leafH - topRailH) / nTotalBands;
            for (let b = 0; b < nTotalBands; b++) {
              const by = yBot + (b + 0.5) * bandH;
              if (b % 2 === 0) {
                addBox(grp, innerW, bandH, leafD, 0, by, 0, doorWoodMat, true);
              } else {
                const gBand = new THREE.Mesh(new THREE.BoxGeometry(innerW, bandH, 0.012), frostedGlassMat);
                gBand.position.set(0, by, 0);
                gBand.renderOrder = 2;
                grp.add(gBand);
              }
            }
            // Wooden frame around the door leaf, slightly deeper than the metal mullions
            const wFrameW = 0.055;
            const wFrameD = mD + 0.02;
            const wFrameH = doorH + wFrameW;
            addBox(grp, wFrameW, wFrameH, wFrameD, -0.5 * actualDoorW - 0.5 * wFrameW, yBot + 0.5 * wFrameH, 0, doorWoodMat, true);
            addBox(grp, wFrameW, wFrameH, wFrameD, 0.5 * actualDoorW + 0.5 * wFrameW, yBot + 0.5 * wFrameH, 0, doorWoodMat, true);
            addBox(grp, actualDoorW, wFrameW, wFrameD, 0, yDoorTop + 0.5 * wFrameW, 0, doorWoodMat, true);
          } else {
            stileW = Math.min(0.14, leafW * 0.16);
            const innerW = Math.max(0.2, leafW - 2 * stileW);
            addBox(grp, stileW, leafH, leafD, -0.5 * leafW + 0.5 * stileW, yBot + 0.5 * leafH, 0, doorWoodMat, true);
            addBox(grp, stileW, leafH, leafD, 0.5 * leafW - 0.5 * stileW, yBot + 0.5 * leafH, 0, doorWoodMat, true);

            const nStrips = 3;
            const botRailH = leafH * 0.24;
            const topRailH = leafH * 0.14;
            const midSpan = leafH - botRailH - topRailH;
            const stripH = (midSpan * 0.30) / nStrips;
            const midRailH = (midSpan * 0.70) / (nStrips - 1);

            let curY = yBot;
            addBox(grp, innerW, botRailH, leafD, 0, curY + 0.5 * botRailH, 0, doorWoodMat, true);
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
            addBox(grp, innerW, topRailH, leafD, 0, yBot + leafH - 0.5 * topRailH, 0, doorWoodMat, true);
          }

          // Brushed-metal door handle (both sides)
          const hX = -0.5 * leafW + 0.5 * stileW;
          const hY = yBot + Math.min(1.02, doorH * 0.48);
          for (const side of [-1, 1]) {
            const z0 = side * (0.5 * leafD + 0.004);
            addBox(grp, 0.036, 0.14, 0.008, hX, hY, z0, handleMat);
            addBox(grp, 0.018, 0.018, 0.045, hX, hY + 0.025, z0 + side * 0.022, handleMat);
            addBox(grp, 0.115, 0.016, 0.016, hX + 0.05, hY + 0.025, z0 + side * 0.045, handleMat);
          }

          // Optional kick plate and push plate on both faces of the leaf
          if (doorPlates) {
            const kickW = leafW * 0.94, kickH = 0.20, pushW = 0.09, pushH = 0.30, plateD = 0.004;
            const pushX = -0.5 * leafW + Math.max(0.5 * stileW, 0.5 * pushW + 0.015);
            const pushY = hY + 0.26;
            for (const side of [-1, 1]) {
              const zP = side * (0.5 * leafD + 0.5 * plateD);
              addBox(grp, kickW, kickH, plateD, 0, yBot + 0.01 + 0.5 * kickH, zP, handleMat);
              addBox(grp, pushW, pushH, plateD, pushX, pushY, zP, handleMat);
            }
          }

          // Overhead door closer on the room side (body on hinge side near top of leaf, thin arm above leaf)
          {
            const closerZ = 0.5 * leafD + 0.025;
            const closerX = 0.5 * leafW - 0.16;
            const closerY = yBot + leafH - 0.045;
            addBox(grp, 0.26, 0.055, 0.05, closerX, closerY, closerZ, handleMat);
            addBox(grp, 0.34, 0.014, 0.014, closerX - 0.14, yBot + leafH + 0.015, closerZ + 0.012, handleMat);
          }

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
          const buildFoyerCap = (yVal, faceUp, mat, tileM = 2.4) => {
            let cx = 0, cz = 0;
            for (const p of poly) { cx += p[0]; cz += p[1]; }
            cx /= poly.length; cz /= poly.length;
            const invT = 1 / tileM;
            const pos = [cx, yVal, cz], nor = [0, faceUp ? 1 : -1, 0], uv = [cx * invT, cz * invT], idx = [];
            for (const p of poly) {
              pos.push(p[0], yVal, p[1]);
              nor.push(0, faceUp ? 1 : -1, 0);
              uv.push(p[0] * invT, p[1] * invT);
            }
            for (let i = 0; i < poly.length; i++) {
              const a = 1 + i, b = 1 + ((i + 1) % poly.length);
              if (faceUp) idx.push(0, a, b);
              else idx.push(0, b, a);
            }
            const g = new THREE.BufferGeometry();
            g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
            g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
            g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
            g.setIndex(idx);
            const m = new THREE.Mesh(g, mat);
            m.receiveShadow = true;
            foyerGrp.add(m);
          };

          if (foyerDetail) {
            if (!foyerTileTex) foyerTileTex = makeFoyerTileTex();
            if (!foyerStreetTex) foyerStreetTex = makeFoyerStreetTex();
            if (!foyerBrickTex) foyerBrickTex = makeFoyerBrickTex();
            if (!foyerNoticeTex) foyerNoticeTex = makeNoticeBoardTex();
          }

          const foyerFloorMat = foyerDetail
            ? new THREE.MeshStandardMaterial({
                color: '#d8d5ce', map: foyerTileTex, roughness: 0.35, metalness: 0.04,
                emissive: '#808080', emissiveMap: foyerTileTex, emissiveIntensity: 0.7 * foyerBright,
              })
            : new THREE.MeshStandardMaterial({
                color: '#cfd2d8', roughness: 0.72, metalness: 0.04,
                emissive: '#383c42', emissiveIntensity: 0.35 * foyerBright,
              });
          const foyerCeilMat = new THREE.MeshStandardMaterial({
            color: '#f7f5f0', roughness: 0.85, metalness: 0.0,
            emissive: '#f4f1ea', emissiveIntensity: (foyerDetail ? 0.58 * 0.8 : 0.58) * foyerBright,
          });
          const foyerWallMat = new THREE.MeshStandardMaterial({
            color: '#efede7', roughness: 0.82, metalness: 0.0,
            emissive: '#dddad2', emissiveIntensity: (foyerDetail ? 0.42 * 0.85 : 0.42) * foyerBright,
          });
          const foyerLightPanelMat = new THREE.MeshStandardMaterial({
            color: '#ffffff', emissive: '#fffef8', emissiveIntensity: 2.3 * foyerBright, roughness: 0.15,
          });
          const extWinMat = foyerDetail
            ? new THREE.MeshStandardMaterial({
                color: '#ffffff', map: foyerStreetTex,
                emissive: '#ffffff', emissiveMap: foyerStreetTex,
                emissiveIntensity: 2.35 * foyerBright * exteriorBright, roughness: 0.1,
              })
            : new THREE.MeshStandardMaterial({
                color: '#ffffff', emissive: '#fffdf6',
                emissiveIntensity: 2.35 * foyerBright * exteriorBright, roughness: 0.1,
              });
          const pierWoodMat = new THREE.MeshStandardMaterial({
            color: '#8f5d42', roughness: 0.75, metalness: 0.04, emissive: '#331d12', emissiveIntensity: 0.25 * foyerBright,
          });
          const lobbyColMat = new THREE.MeshStandardMaterial({
            color: '#eae8e2', roughness: 0.65, metalness: 0.04, emissive: '#c8c6be', emissiveIntensity: 0.35 * foyerBright,
          });

          buildFoyerCap(yFoyerFloor, true, foyerFloorMat, 2.4);
          buildFoyerCap(yFoyerCeil, false, foyerCeilMat, 2.4);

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

          // Detailed lobby interior (brick pier, counter, side wall doors & notice boards, ceiling spots, bench)
          if (foyerDetail) {
            const brickMat = new THREE.MeshStandardMaterial({
              color: '#d8b4a8', map: foyerBrickTex, roughness: 0.85, metalness: 0.0,
              emissive: '#a86452', emissiveMap: foyerBrickTex, emissiveIntensity: 0.35 * foyerBright,
            });
            const darkCounterMat = new THREE.MeshStandardMaterial({
              color: '#34383f', roughness: 0.65, metalness: 0.08,
              emissive: '#181b20', emissiveIntensity: 0.25 * foyerBright,
            });
            const lightTopMat = new THREE.MeshStandardMaterial({
              color: '#e6e2d8', roughness: 0.35, metalness: 0.04,
              emissive: '#b8b4aa', emissiveIntensity: 0.30 * foyerBright,
            });
            const noticeBoardMat = new THREE.MeshStandardMaterial({
              color: '#ffffff', map: foyerNoticeTex, roughness: 0.75, metalness: 0.0,
              emissive: '#a8a094', emissiveMap: foyerNoticeTex, emissiveIntensity: 0.22 * foyerBright,
            });

            // Red-brick pier 0.62 m square, floor to ceiling, at x = -0.72 halfW, half way back
            addBox(foyerGrp, 0.62, foyerH, 0.62, -0.72 * halfW, yFoyerFloor + 0.5 * foyerH, -0.5 * foyerDepth, brickMat, true);

            // Counter on the right at x = +0.45 halfW, 70 % back
            const cntW = Math.min(2.6, 0.30 * foyerW);
            const cntH = 1.05, cntD = 0.70;
            const cntX = 0.45 * halfW, cntZ = -0.70 * foyerDepth;
            addBox(foyerGrp, cntW, cntH, cntD, cntX, yFoyerFloor + 0.5 * cntH, cntZ, darkCounterMat);
            addBox(foyerGrp, cntW + 0.06, 0.05, cntD + 0.06, cntX, yFoyerFloor + cntH + 0.025, cntZ, lightTopMat);

            // Low bench with a light top near the far wall
            const benchW = Math.min(2.0, 0.24 * foyerW);
            const benchH = 0.44, benchD = 0.48;
            const benchX = -0.18 * halfW, benchZ = -foyerDepth + 0.55;
            addBox(foyerGrp, Math.max(0.2, benchW - 0.16), benchH - 0.05, Math.max(0.2, benchD - 0.10), benchX, yFoyerFloor + 0.5 * (benchH - 0.05), benchZ, darkCounterMat);
            addBox(foyerGrp, benchW, 0.05, benchD, benchX, yFoyerFloor + benchH - 0.025, benchZ, lightTopMat);

            // Wooden door slab (0.95 x 2.1 m) and notice board on each side wall
            const addSideWallFixtures = (x0, z0, x1, z1) => {
              const len = Math.hypot(x1 - x0, z1 - z0);
              if (len < 1.2) return;
              const nx = -(z1 - z0) / len, nz = (x1 - x0) / len;
              const yaw = Math.atan2(nx, nz);
              const dH = Math.min(2.1, foyerH - 0.08);
              const dMesh = new THREE.Mesh(makeBoxWorldUv(0.95, dH, 0.04), doorWoodMat);
              dMesh.position.set(x0 + (x1 - x0) * 0.38 + nx * 0.022, yFoyerFloor + 0.5 * dH, z0 + (z1 - z0) * 0.38 + nz * 0.022);
              dMesh.rotation.y = yaw;
              foyerGrp.add(dMesh);
              if (len >= 2.2) {
                const nbW = 1.0, nbH = 0.70;
                const nbY = yFoyerFloor + Math.min(1.5, foyerH * 0.55);
                const nbX = x0 + (x1 - x0) * 0.72 + nx * 0.02, nbZ = z0 + (z1 - z0) * 0.72 + nz * 0.02;
                const nbFrame = new THREE.Mesh(new THREE.BoxGeometry(nbW + 0.06, nbH + 0.06, 0.025), darkCounterMat);
                nbFrame.position.set(nbX, nbY, nbZ);
                nbFrame.rotation.y = yaw;
                foyerGrp.add(nbFrame);
                const nbFace = new THREE.Mesh(new THREE.PlaneGeometry(nbW, nbH), noticeBoardMat);
                nbFace.position.set(nbX + nx * 0.014, nbY, nbZ + nz * 0.014);
                nbFace.rotation.y = yaw;
                foyerGrp.add(nbFace);
              }
            };
            addSideWallFixtures(-halfW, -foyerDepth, frontPts[0][0], zStartL);
            addSideWallFixtures(frontPts[frontPts.length - 1][0], zStartR, halfW, -foyerDepth);

            // 4 x 3 grid of small bright ceiling spots (radius 0.07 m) just under the foyer ceiling
            const spotGeo = new THREE.CircleGeometry(0.07, 16);
            spotGeo.rotateX(Math.PI / 2);
            for (let ix = 0; ix < 4; ix++) {
              const sx = -0.76 * halfW + (1.52 * halfW * ix) / 3;
              for (let iz = 0; iz < 3; iz++) {
                const sz = -foyerDepth * (0.20 + 0.30 * iz);
                const sp = new THREE.Mesh(spotGeo, foyerLightPanelMat);
                sp.position.set(sx, yFoyerCeil - 0.012, sz);
                foyerGrp.add(sp);
              }
            }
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

  // room.ceiling_glow: number (default 0) — sets ceiling emissive colour to room.ceiling with this emissiveIntensity
  const ceilGlow = Number(ROOM.ceiling_glow) || 0;
  if (ceilGlow > 0 && roomCeilMatRef) {
    roomCeilMatRef.emissive = new THREE.Color(ceilCol);
    roomCeilMatRef.emissiveIntensity = ceilGlow;
    roomCeilMatRef.needsUpdate = true;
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
  sunLight.shadow.bias = -0.0004; sunLight.shadow.normalBias = 0.10; sunLight.shadow.radius = 2.5;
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
  if (!HAS_SEA) { mat.roughness = Math.max(mat.roughness, 0.8); mat.needsUpdate = true; return; }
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
  const W = 512, H = 1024;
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
  const outBBMin = (localBB && !localBB.isEmpty()) ? new THREE.Vector2(localBB.min.x, localBB.min.y) : new THREE.Vector2(0, 0);
  const outBBSize = (localBB && !localBB.isEmpty())
    ? new THREE.Vector2(Math.max(1e-4, localBB.max.x - localBB.min.x), Math.max(1e-4, localBB.max.y - localBB.min.y))
    : new THREE.Vector2(1, 1);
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
        shader.uniforms.uOutParallax = { value: outParallax };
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
uniform float uOutParallax;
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
    outUv += uOutParallax * vec2(outVx, outVy) / max(0.35, abs(outVz));
    outUv = clamp(outUv, vec2(0.002), vec2(0.998));
    vec3 outSample = texture2D(uOutTex, outUv).rgb;
    float outSky = smoothstep(0.72, 0.94, min(outSample.r, min(outSample.g, outSample.b)));
    vec3 outRad = outSample * mix(uOutBrightness, uOutSkyBrightness, outSky);
    outgoingLight = mix(outgoingLight, outRad, glowMask);
  }
  #include <opaque_fragment>`);
      };
      mat.customProgramCacheKey = () => (prevKey ? prevKey.call(mat) + '|' : '') + 'glow-outside-v1-' + threshold;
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
      bdMat.onBeforeCompile = (shader) => {
        shader.uniforms.uOutBrightness = uOutBrightShared;
        shader.uniforms.uOutSkyBrightness = uOutSkyBrightShared;
        shader.fragmentShader = shader.fragmentShader
          .replace('#include <common>', '#include <common>\nuniform float uOutBrightness;\nuniform float uOutSkyBrightness;')
          .replace('#include <opaque_fragment>', `{
  float outSky = smoothstep(0.72, 0.94, min(outgoingLight.r, min(outgoingLight.g, outgoingLight.b)));
  outgoingLight *= mix(uOutBrightness, uOutSkyBrightness, outSky);
}
#include <opaque_fragment>`);
      };
      bdMat.customProgramCacheKey = () => 'glow-outside-backdrop-v1';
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
  const baseGroundY = groundFn(cx, cz);

  // base_y: metres above local ground for row 0 (default 0; when > 0, row 0 also gets a tier slab)
  const baseY = Number(aa.base_y) || 0;
  // warp: {"offset": [dx, dz], "a_full_deg": A, "a_none_deg": B} — smoothstep-blended centre shift by angle
  const warpCfg = (aa.warp && typeof aa.warp === 'object') ? aa.warp : null;
  const warpDx = warpCfg ? Number(warpCfg.offset?.[0] ?? 0) : 0;
  const warpDz = warpCfg ? Number(warpCfg.offset?.[1] ?? 0) : 0;
  const warpAFull = warpCfg ? rad(Number(warpCfg.a_full_deg ?? 0)) : 0;
  const warpANone = warpCfg ? rad(Number(warpCfg.a_none_deg ?? 0)) : 0;
  const hasWarp = !!(warpCfg && (Math.abs(warpDx) > 1e-9 || Math.abs(warpDz) > 1e-9));
  const warpWeight = (aRad) => {
    if (!hasWarp) return 0;
    if (Math.abs(warpANone - warpAFull) < 1e-9) return aRad <= warpAFull ? 1 : 0;
    const t = Math.min(1, Math.max(0, (aRad - warpAFull) / (warpANone - warpAFull)));
    return 1 - t * t * (3 - 2 * t);
  };
  // aisle_clear_m: extra clearance (metres, default 0.2) added to half-width of each straight-lane aisle
  const aisleClearM = aa.aisle_clear_m != null ? Number(aa.aisle_clear_m) : 0.2;
  const aisleLanes = aisles.map((ai) => {
    const aaRad = rad(Number(ai.angle) || 0);
    const aw = warpWeight(aaRad);
    return {
      ox: cx + aw * warpDx,
      oz: cz + aw * warpDz,
      dx: Math.cos(aaRad),
      dz: Math.sin(aaRad),
      halfW: (Number(ai.width) || 0) * 0.5 + aisleClearM,
    };
  });
  // keep_inside: {"center": [x, z], "radius": m} — omit seats farther than radius from center
  const keepInside = (aa.keep_inside && typeof aa.keep_inside === 'object') ? aa.keep_inside : null;
  const kiCx = keepInside ? Number(keepInside.center?.[0] ?? 0) : 0;
  const kiCz = keepInside ? Number(keepInside.center?.[1] ?? 0) : 0;
  const kiR = keepInside ? Number(keepInside.radius) : Infinity;
  const kiR2 = (keepInside && Number.isFinite(kiR)) ? kiR * kiR : Infinity;
  if (rows > 0) {
    const bowlAMin = Math.min(a0, a1), bowlAMax = Math.max(a0, a1);
    seatBowls.push({
      cx, cz, r0, rows, rowSpacing, rowRise,
      y0: baseGroundY + baseY,
      aMin: bowlAMin, aMax: bowlAMax, aMid: 0.5 * (bowlAMin + bowlAMax),
      aisles: aisles.map((ai) => ({ angle: rad(Number(ai.angle) || 0), width: Number(ai.width) || 0 })),
      warp: { active: hasWarp, dx: warpDx, dz: warpDz, weight: warpWeight },
      keepInside: (keepInside && Number.isFinite(kiR)) ? { cx: kiCx, cz: kiCz, r: kiR } : null,
    });
  }
  // clear: [{"pos": [x, z], "radius": m, "row": i}] — omit seats closer than radius (default 1) to pos (optionally only in row i)
  const clearZones = Array.isArray(aa.clear) ? aa.clear.filter((c) => c && typeof c === 'object' && Array.isArray(c.pos)) : [];
  // row_scale: {"<rowIndex>": k} — uniform scale factor k for seat size and spacing in that row
  const rowScaleMap = (aa.row_scale && typeof aa.row_scale === 'object') ? aa.row_scale : null;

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

  const N_SAMP = 480;
  const cumLen = hasWarp ? new Float64Array(N_SAMP + 1) : null;
  const aMid = 0.5 * (a0 + a1);

  for (let i = 0; i < rows; i++) {
    const r = r0 + i * rowSpacing;
    if (r <= 0) continue;
    const yTop = baseGroundY + baseY + i * rowRise;
    if (stepMat && (i >= 1 || baseY > 0)) {
      const rIn = Math.max(0.01, r - rowSpacing * 0.5);
      let rOut = Math.max(rIn + 0.01, r + rowSpacing * 0.5);
      if (i === rows - 1) {
        if (explicitOuterR != null && explicitOuterR > rOut) {
          rOut = (backArcR != null && Math.abs(explicitOuterR - backArcR) < 0.02) ? (backArcR + 0.02) : explicitOuterR;
        } else if (explicitOuterR == null && backArcR != null && backArcR > rOut) {
          rOut = backArcR + 0.02;
        }
      }
      const sGeo = buildArcStepGeometry(cx, cz, rIn, rOut, a0, a1, yTop, groundFn, stepTileM);
      if (hasWarp) {
        const sPos = sGeo.attributes.position;
        for (let vi = 0; vi < sPos.count; vi++) {
          const vx = sPos.getX(vi), vz = sPos.getZ(vi);
          let ang = Math.atan2(vz - cz, vx - cx);
          while (ang - aMid > Math.PI) ang -= Math.PI * 2;
          while (ang - aMid < -Math.PI) ang += Math.PI * 2;
          const w = warpWeight(ang);
          if (w !== 0) {
            sPos.setX(vi, vx + w * warpDx);
            sPos.setZ(vi, vz + w * warpDz);
          }
        }
        sPos.needsUpdate = true;
        sGeo.computeVertexNormals();
        sGeo.computeBoundingBox();
        sGeo.computeBoundingSphere();
      }
      const sMesh = new THREE.Mesh(sGeo, stepMat);
      sMesh.receiveShadow = true; sMesh.castShadow = true;
      holder.add(sMesh);
    }

    const rawK = rowScaleMap ? rowScaleMap[String(i)] : null;
    const rowK = (rawK != null && Number(rawK) > 0) ? Number(rawK) : 1.0;
    const effSpacing = spacing * rowK;
    let totalLen = r * Math.abs(a1 - a0);
    if (hasWarp) {
      let prevX = 0, prevZ = 0;
      cumLen[0] = 0;
      for (let m = 0; m <= N_SAMP; m++) {
        const a = a0 + (a1 - a0) * (m / N_SAMP);
        const w = warpWeight(a);
        const px = cx + r * Math.cos(a) + w * warpDx;
        const pz = cz + r * Math.sin(a) + w * warpDz;
        if (m > 0) cumLen[m] = cumLen[m - 1] + Math.hypot(px - prevX, pz - prevZ);
        prevX = px; prevZ = pz;
      }
      totalLen = cumLen[N_SAMP];
    }
    const n = Math.max(1, Math.floor(totalLen / effSpacing) + 1);
    let sIdx = 0;
    for (let k = 0; k < n; k++) {
      let a;
      if (hasWarp) {
        const targetD = n === 1 ? 0.5 * totalLen : (totalLen * k) / (n - 1);
        while (sIdx < N_SAMP - 1 && cumLen[sIdx + 1] < targetD) sIdx++;
        const d0 = cumLen[sIdx], d1 = cumLen[sIdx + 1];
        const frac = d1 > d0 ? Math.min(1, Math.max(0, (targetD - d0) / (d1 - d0))) : 0;
        a = a0 + (a1 - a0) * ((sIdx + frac) / N_SAMP);
      } else {
        a = n === 1 ? 0.5 * (a0 + a1) : a0 + (a1 - a0) * (k / (n - 1));
      }
      const ca = Math.cos(a), sa = Math.sin(a);
      const w = warpWeight(a);
      const px = cx + r * ca + w * warpDx;
      const pz = cz + r * sa + w * warpDz;
      let skip = false;
      for (const lane of aisleLanes) {
        const vx = px - lane.ox, vz = pz - lane.oz;
        const along = vx * lane.dx + vz * lane.dz;
        if (along > 0 && Math.abs(vx * lane.dz - vz * lane.dx) < lane.halfW) { skip = true; break; }
      }
      if (skip) continue;
      if (keepInside) {
        const kdx = px - kiCx, kdz = pz - kiCz;
        if (kdx * kdx + kdz * kdz > kiR2) continue;
      }
      if (clearZones.length) {
        let cleared = false;
        for (const czItem of clearZones) {
          if (czItem.row != null && Number(czItem.row) !== i) continue;
          const cr = czItem.radius != null ? Number(czItem.radius) : 1.0;
          const cdx = px - (Number(czItem.pos[0]) || 0), cdz = pz - (Number(czItem.pos[1]) || 0);
          if (cdx * cdx + cdz * cdz < cr * cr) { cleared = true; break; }
        }
        if (cleared) continue;
      }
      const fx = faceOut ? ca : -ca, fz = faceOut ? sa : -sa;
      instances.push({ x: px, y: yTop, z: pz, yaw: Math.atan2(fx, fz) + yawOff, scale: rowK, row: i });
    }
  }

  // arc_array.aisle_stairs: {carpet_color?, nosing_color?, material?: {texture, desaturate?, tile_m?, normal_scale?},
  //   nosing_width_m?, side_nosing?, top_landing_m?}
  const aisleStairsCfg = (aa.aisle_stairs && typeof aa.aisle_stairs === 'object')
    ? aa.aisle_stairs
    : (aa.aisle_stairs === true ? {} : null);
  if (aisleStairsCfg && rowRise > 0 && aisles.length) {
    const stMatCfg = (aisleStairsCfg.material && typeof aisleStairsCfg.material === 'object') ? aisleStairsCfg.material : null;
    const stTileM = Math.max(0.01, Number(stMatCfg && stMatCfg.tile_m != null ? stMatCfg.tile_m : 0.6));
    const stNorm = stMatCfg && stMatCfg.normal_scale != null ? Number(stMatCfg.normal_scale) : 1.0;
    const stMaps = (stMatCfg && stMatCfg.texture) ? await loadSurfacePbrMaps(stMatCfg) : null;
    const cloneTex = (t) => {
      if (!t) return null;
      const c = t.clone();
      c.needsUpdate = true;
      return c;
    };
    const cCol = new THREE.Color(aisleStairsCfg.carpet_color || '#3b4156');
    const carpetMat = new THREE.MeshStandardMaterial({
      color: cCol,
      map: stMaps ? cloneTex(stMaps.map) : null,
      normalMap: stMaps ? cloneTex(stMaps.normalMap) : null,
      normalScale: new THREE.Vector2(stNorm, stNorm),
      roughnessMap: stMaps ? cloneTex(stMaps.roughnessMap) : null,
      roughness: 0.97,
      metalness: 0.0,
    });
    const nosingMat = new THREE.MeshStandardMaterial({
      color: aisleStairsCfg.nosing_color || '#c9ccd0',
      roughness: 0.38,
      metalness: 0.85,
    });

    const nw = Math.max(0.002, Number(aisleStairsCfg.nosing_width_m ?? 0.03));
    const sideNosing = aisleStairsCfg.side_nosing !== false;
    const topLandingM = aisleStairsCfg.top_landing_m != null ? Number(aisleStairsCfg.top_landing_m) : 0.6;
    const invTile = 1 / stTileM;
    const carpetBuf = { pos: [], uv: [] };
    const nosingBuf = { pos: [], uv: [] };

    const pushQuad = (buf, a, b, c, d, ua, ub, uc, ud, nx, ny, nz) => {
      const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
      const e2x = c[0] - a[0], e2y = c[1] - a[1], e2z = c[2] - a[2];
      const crx = e1y * e2z - e1z * e2y;
      const cry = e1z * e2x - e1x * e2z;
      const crz = e1x * e2y - e1y * e2x;
      if (crx * nx + cry * ny + crz * nz >= 0) {
        buf.pos.push(
          a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2],
          a[0], a[1], a[2], c[0], c[1], c[2], d[0], d[1], d[2]
        );
        buf.uv.push(
          ua[0], ua[1], ub[0], ub[1], uc[0], uc[1],
          ua[0], ua[1], uc[0], uc[1], ud[0], ud[1]
        );
      } else {
        buf.pos.push(
          a[0], a[1], a[2], c[0], c[1], c[2], b[0], b[1], b[2],
          a[0], a[1], a[2], d[0], d[1], d[2], c[0], c[1], c[2]
        );
        buf.uv.push(
          ua[0], ua[1], uc[0], uc[1], ub[0], ub[1],
          ua[0], ua[1], ud[0], ud[1], uc[0], uc[1]
        );
      }
    };

    const iStart = baseY > 0 ? 0 : 1;
    const td = Math.min(0.36, 0.42 * rowSpacing);

    for (const ai of aisles) {
      const w = Number(ai.width) || 0;
      if (!(w > 1e-3)) continue;
      const ang = rad(Number(ai.angle) || 0);
      const aw = warpWeight(ang);
      const ox = cx + aw * warpDx, oz = cz + aw * warpDz;
      const dx = Math.cos(ang), dz = Math.sin(ang);
      const perpX = -dz, perpZ = dx;

      const lanePoint = (r, u) => {
        const evalPt = (aVal) => {
          const ww = warpWeight(aVal);
          return [cx + r * Math.cos(aVal) + ww * warpDx, cz + r * Math.sin(aVal) + ww * warpDz];
        };
        let a = ang + u / Math.max(0.1, r);
        for (let it = 0; it < 12; it++) {
          const p0 = evalPt(a);
          const measured = (p0[0] - ox) * perpX + (p0[1] - oz) * perpZ;
          const err = u - measured;
          if (Math.abs(err) < 1e-4) return p0;
          if (hasWarp) {
            const eps = 1e-3;
            const p1 = evalPt(a + eps);
            const m1 = (p1[0] - ox) * perpX + (p1[1] - oz) * perpZ;
            const df = (m1 - measured) / eps;
            const denom = Math.abs(df) > 0.25 * r ? df : (df >= 0 ? 0.25 * r : -0.25 * r);
            a += Math.max(-0.25, Math.min(0.25, err / denom));
          } else {
            a += err / Math.max(0.1, r);
          }
        }
        return evalPt(a);
      };

      const addLaneStrip = (buf, rA, rB, u0, u1, yTop, h, slices = 8) => {
        if (rB <= rA + 1e-5 || u1 <= u0 + 1e-5) return;
        const nSl = Math.max(1, slices);
        const yBot = yTop - h;
        let prevA = lanePoint(rA, u0);
        let prevB = lanePoint(rB, u0);
        const firstA = prevA, firstB = prevB;
        for (let s = 1; s <= nSl; s++) {
          const ua = u0 + ((u1 - u0) * (s - 1)) / nSl;
          const ub = u0 + ((u1 - u0) * s) / nSl;
          const curA = lanePoint(rA, ub);
          const curB = lanePoint(rB, ub);
          pushQuad(
            buf,
            [prevA[0], yTop, prevA[1]],
            [curA[0], yTop, curA[1]],
            [curB[0], yTop, curB[1]],
            [prevB[0], yTop, prevB[1]],
            [ua * invTile, rA * invTile],
            [ub * invTile, rA * invTile],
            [ub * invTile, rB * invTile],
            [ua * invTile, rB * invTile],
            0, 1, 0
          );
          if (h > 1e-5) {
            pushQuad(
              buf,
              [prevA[0], yTop, prevA[1]],
              [curA[0], yTop, curA[1]],
              [curA[0], yBot, curA[1]],
              [prevA[0], yBot, prevA[1]],
              [ua * invTile, yTop * invTile],
              [ub * invTile, yTop * invTile],
              [ub * invTile, yBot * invTile],
              [ua * invTile, yBot * invTile],
              -dx, 0, -dz
            );
          }
          prevA = curA;
          prevB = curB;
        }
        if (h > 1e-5) {
          pushQuad(
            buf,
            [firstA[0], yTop, firstA[1]],
            [firstB[0], yTop, firstB[1]],
            [firstB[0], yBot, firstB[1]],
            [firstA[0], yBot, firstA[1]],
            [rA * invTile, yTop * invTile],
            [rB * invTile, yTop * invTile],
            [rB * invTile, yBot * invTile],
            [rA * invTile, yBot * invTile],
            -perpX, 0, -perpZ
          );
          pushQuad(
            buf,
            [prevA[0], yTop, prevA[1]],
            [prevB[0], yTop, prevB[1]],
            [prevB[0], yBot, prevB[1]],
            [prevA[0], yBot, prevA[1]],
            [rA * invTile, yTop * invTile],
            [rB * invTile, yTop * invTile],
            [rB * invTile, yBot * invTile],
            [rA * invTile, yBot * invTile],
            perpX, 0, perpZ
          );
        }
      };

      const addTread = (rA, rB, yTop, h) => {
        const hw = w * 0.5;
        addLaneStrip(carpetBuf, rA, rB, -hw, hw, yTop, h, 8);
        const nosTop = yTop + 0.004;
        const nosH = 0.012;
        addLaneStrip(nosingBuf, Math.max(0.01, rA - 0.003), rA + nw, -hw, hw, nosTop, nosH, 8);
        if (sideNosing && rB > rA + nw + 1e-4) {
          addLaneStrip(nosingBuf, rA + nw, rB, -hw, -hw + nw, nosTop, nosH, 1);
          addLaneStrip(nosingBuf, rA + nw, rB, hw - nw, hw, nosTop, nosH, 1);
        }
      };

      for (let i = iStart; i < rows; i++) {
        const r = r0 + i * rowSpacing;
        if (r <= 0) continue;
        const rIn = Math.max(0.01, r - rowSpacing * 0.5);
        const rOut = Math.max(rIn + 0.01, r + rowSpacing * 0.5) + (i === rows - 1 ? topLandingM : 0);
        const yT = baseGroundY + baseY + i * rowRise;
        const yPrev = i === 0 ? (yT - baseY) : (baseGroundY + baseY + (i - 1) * rowRise);
        const half = (yT - yPrev) * 0.5;
        addTread(rIn, rOut, yT + 0.008, half + 0.008);
        addTread(Math.max(0.01, rIn - td), rIn, yPrev + half, half);
      }
    }

    const finalizeStairMesh = (buf, mat) => {
      if (!buf.pos.length) return;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(buf.pos, 3));
      geo.setAttribute('uv', new THREE.Float32BufferAttribute(buf.uv, 2));
      geo.computeVertexNormals();
      geo.computeBoundingBox();
      geo.computeBoundingSphere();
      const mesh = new THREE.Mesh(geo, mat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      holder.add(mesh);
    };
    finalizeStairMesh(carpetBuf, carpetMat);
    finalizeStairMesh(nosingBuf, nosingMat);
  }

  // arc_array.seat_model (type: "tip_up", loose: true): {type, loose, folded, scale, metal_color, wood: {texture, color, tile_m, roughness, normal_scale, brightness, desaturate}, fabric: {texture, color, tile_m, normal_scale, brightness, sheen}}
  const smTipUp = (aa.seat_model && typeof aa.seat_model === 'object' && aa.seat_model.type === 'tip_up' && aa.seat_model.loose === true) ? aa.seat_model : null;
  // arc_array.seat_model: {type: "mesh", file?, yaw_deg?, panel_cut?, panel_center?, z_offset?,
  //   wood?: {mesh_tint?, roughness?}, fabric?: {mesh_color?, thread_m?, weave?, melange?, sheen?, sheen_color?}}
  const sm = (aa.seat_model && typeof aa.seat_model === 'object' && aa.seat_model.type === 'mesh') ? aa.seat_model : null;
  if (instances.length && smTipUp) {
    const buildBowedPanel = (w, h, thick, rTop, rBot, bow, bowRefHW, bevel = 0) => {
      const nx = 20, ny = 20, halfW = w * 0.5, halfT = thick * 0.5;
      const front = [], back = [];
      for (let iv = 0; iv <= ny; iv++) {
        const v = iv / ny, y = v * h;
        let hw = halfW;
        if (rTop > 0 && y > h - rTop) {
          const dy = y - (h - rTop);
          hw = Math.max(0.002, halfW - rTop + Math.sqrt(Math.max(0, rTop * rTop - dy * dy)));
        } else if (rBot > 0 && y < rBot) {
          const dy = rBot - y;
          hw = Math.max(0.002, halfW - rBot + Math.sqrt(Math.max(0, rBot * rBot - dy * dy)));
        }
        for (let iu = 0; iu <= nx; iu++) {
          const u = (iu / nx) * 2 - 1, x = u * hw;
          const zBow = bow !== 0 ? bow * Math.pow(x / Math.max(1e-4, bowRefHW), 2) : 0;
          let tScale = 1;
          if (bevel > 0) {
            const dEdge = Math.min(hw - Math.abs(x), y, h - y);
            const prof = Math.sin(Math.min(1, Math.max(0, dEdge / bevel)) * Math.PI * 0.5);
            tScale = 0.35 + 0.65 * prof;
          }
          front.push([x, y, zBow + halfT * tScale]);
          back.push([x, y, zBow - halfT * tScale]);
        }
      }
      const pos = [], uv = [];
      const pushTri = (a, b, c) => {
        pos.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
        uv.push(a[0], a[1], b[0], b[1], c[0], c[1]);
      };
      const stride = nx + 1;
      for (let iv = 0; iv < ny; iv++) {
        for (let iu = 0; iu < nx; iu++) {
          const i00 = iv * stride + iu, i10 = i00 + 1, i01 = i00 + stride, i11 = i01 + 1;
          pushTri(front[i00], front[i10], front[i11]);
          pushTri(front[i00], front[i11], front[i01]);
          pushTri(back[i00], back[i11], back[i10]);
          pushTri(back[i00], back[i01], back[i11]);
        }
      }
      const rim = [];
      for (let iu = 0; iu <= nx; iu++) rim.push(iu);
      for (let iv = 1; iv <= ny; iv++) rim.push(iv * stride + nx);
      for (let iu = nx - 1; iu >= 0; iu--) rim.push(ny * stride + iu);
      for (let iv = ny - 1; iv >= 0; iv--) rim.push(iv * stride);
      for (let i = 0; i < rim.length - 1; i++) {
        const a = rim[i], b = rim[i + 1];
        pushTri(front[a], back[a], back[b]);
        pushTri(front[a], back[b], front[b]);
      }
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
      geo.computeVertexNormals();
      return geo;
    };
    const mergeNonIndexed = (geos) => {
      const pos = [], nor = [], uv = [];
      for (const raw of geos) {
        const g = raw.index ? raw.toNonIndexed() : raw;
        if (!g.attributes.normal) g.computeVertexNormals();
        const pA = g.attributes.position, nA = g.attributes.normal, uA = g.attributes.uv;
        for (let i = 0; i < pA.count; i++) {
          pos.push(pA.getX(i), pA.getY(i), pA.getZ(i));
          nor.push(nA.getX(i), nA.getY(i), nA.getZ(i));
          if (uA) uv.push(uA.getX(i), uA.getY(i));
          else uv.push(0, 0);
        }
        if (g !== raw) g.dispose();
        raw.dispose();
      }
      const out = new THREE.BufferGeometry();
      out.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      out.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
      out.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
      out.computeBoundingBox();
      out.computeBoundingSphere();
      return out;
    };

    const leanM = new THREE.Matrix4().makeTranslation(0, 0.155, -0.14).multiply(new THREE.Matrix4().makeRotationX(-rad(9)));
    const woodGeo = buildBowedPanel(0.50, 0.80, 0.014, 0.21, 0.03, 0.07, 0.25, 0.0);
    woodGeo.applyMatrix4(leanM);
    woodGeo.computeBoundingBox();
    woodGeo.computeBoundingSphere();

    const padGeo = buildBowedPanel(0.455, 0.58, 0.055, 0.19, 0.04, 0.07, 0.25, 0.02);
    padGeo.translate(0, 0.2075, 0.0305);
    padGeo.applyMatrix4(leanM);

    const seatGeo = buildBowedPanel(0.45, 0.43, 0.11, 0.035, 0.035, 0.0, 0.225, 0.022);
    seatGeo.translate(0, -0.215, 0);
    if (smTipUp.folded === true) {
      seatGeo.applyMatrix4(new THREE.Matrix4().makeTranslation(0, 0.48, -0.05).multiply(new THREE.Matrix4().makeRotationX(-rad(10))));
    } else {
      seatGeo.rotateX(-Math.PI / 2);
      seatGeo.rotateX(-rad(4.5));
      seatGeo.translate(0, 0.425, 0.085);
    }
    const fabricGeo = mergeNonIndexed([padGeo, seatGeo]);

    const legGeos = [];
    for (const lx of [-0.21, 0.21]) {
      for (const lz of [0.22, -0.12]) {
        const lg = new THREE.BoxGeometry(0.022, 0.44, 0.022);
        lg.translate(lx, 0.22, lz);
        legGeos.push(lg);
      }
    }
    const metalGeo = mergeNonIndexed(legGeos);

    const woodCfg = (smTipUp.wood && typeof smTipUp.wood === 'object') ? smTipUp.wood : {};
    const fabCfg = (smTipUp.fabric && typeof smTipUp.fabric === 'object') ? smTipUp.fabric : {};
    const [wMaps, fMaps] = await Promise.all([
      woodCfg.texture ? loadSurfacePbrMaps(woodCfg) : Promise.resolve(null),
      fabCfg.texture ? loadSurfacePbrMaps(fabCfg) : Promise.resolve(null),
    ]);
    const cloneScaled = (t, tileM) => {
      if (!t) return null;
      const c = t.clone();
      const inv = 1 / Math.max(0.01, Number(tileM) || 0.35);
      c.repeat.set(inv, inv);
      c.needsUpdate = true;
      return c;
    };

    const wTile = Number(woodCfg.tile_m ?? 0.35);
    const wNorm = Number(woodCfg.normal_scale ?? 0.3);
    const woodMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(woodCfg.color || '#ffe6c8').multiplyScalar(Number(woodCfg.brightness ?? 1.0)),
      roughness: woodCfg.roughness != null ? Number(woodCfg.roughness) : 0.7,
      metalness: 0.02,
      map: wMaps ? cloneScaled(wMaps.map, wTile) : null,
      normalMap: wMaps ? cloneScaled(wMaps.normalMap, wTile) : null,
      normalScale: new THREE.Vector2(wNorm, wNorm),
      roughnessMap: wMaps ? cloneScaled(wMaps.roughnessMap, wTile) : null,
    });

    const fTile = Number(fabCfg.tile_m ?? 0.12);
    const fNorm = Number(fabCfg.normal_scale ?? 1.0);
    const fColBase = new THREE.Color(fabCfg.color || '#2a50b4');
    const fabricMat = new THREE.MeshPhysicalMaterial({
      color: fColBase.clone().multiplyScalar(Number(fabCfg.brightness ?? 1.0)),
      roughness: 0.95,
      metalness: 0.0,
      sheen: fabCfg.sheen != null ? Number(fabCfg.sheen) : 0.4,
      sheenRoughness: 0.6,
      sheenColor: fColBase.clone().lerp(new THREE.Color('#ffffff'), 0.35),
      map: fMaps ? cloneScaled(fMaps.map, fTile) : null,
      normalMap: fMaps ? cloneScaled(fMaps.normalMap, fTile) : null,
      normalScale: new THREE.Vector2(fNorm, fNorm),
      roughnessMap: fMaps ? cloneScaled(fMaps.roughnessMap, fTile) : null,
    });

    const metalMat = new THREE.MeshStandardMaterial({
      color: smTipUp.metal_color || '#303236',
      roughness: 0.5,
      metalness: 0.55,
    });

    const baseScale = smTipUp.scale != null ? Number(smTipUp.scale) : 1.0;
    const mInst = new THREE.Matrix4(), qY = new THREE.Quaternion();
    const vP = new THREE.Vector3(), vS = new THREE.Vector3();
    const seatGroup = new THREE.Group();
    for (const [geo, mat] of [[woodGeo, woodMat], [fabricGeo, fabricMat], [metalGeo, metalMat]]) {
      const im = new THREE.InstancedMesh(geo, mat, instances.length);
      im.castShadow = true; im.receiveShadow = true;
      for (let j = 0; j < instances.length; j++) {
        const it = instances[j];
        vP.set(it.x, it.y, it.z);
        qY.setFromAxisAngle(_up, it.yaw);
        vS.setScalar(baseScale * (it.scale ?? 1));
        mInst.compose(vP, qY, vS);
        im.setMatrixAt(j, mInst);
      }
      im.instanceMatrix.needsUpdate = true;
      im.computeBoundingBox(); im.computeBoundingSphere();
      seatGroup.add(im);
    }
    if (p.glow) applyPieceGlow(seatGroup, p.glow);
    holder.add(seatGroup);
  } else if (instances.length && sm) {
    const src = await loadGLB(sm.file || fileToUse || p.file);
    src.updateMatrixWorld(true);
    const yawM = new THREE.Matrix4().makeRotationY(rad(Number(sm.yaw_deg ?? 0)));
    const allPos = [], allNor = [], allUv = [];
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
    let bakedMap = null;
    const vTmp = new THREE.Vector3(), nTmp = new THREE.Vector3();
    src.traverse((o) => {
      if (!o.isMesh || !o.geometry) return;
      if (!bakedMap && o.material) {
        const mats = Array.isArray(o.material) ? o.material : [o.material];
        for (const m of mats) if (m && m.map) { bakedMap = m.map; break; }
      }
      const g = o.geometry.index ? o.geometry.toNonIndexed() : o.geometry.clone();
      if (!g.attributes.normal) g.computeVertexNormals();
      const posAttr = g.attributes.position, norAttr = g.attributes.normal, uvAttr = g.attributes.uv;
      const mw = yawM.clone().multiply(o.matrixWorld);
      const nm = new THREE.Matrix3().getNormalMatrix(mw);
      const nVerts = posAttr.count - (posAttr.count % 3);
      for (let vi = 0; vi < nVerts; vi++) {
        vTmp.fromBufferAttribute(posAttr, vi).applyMatrix4(mw);
        nTmp.fromBufferAttribute(norAttr, vi).applyMatrix3(nm).normalize();
        allPos.push(vTmp.x, vTmp.y, vTmp.z);
        allNor.push(nTmp.x, nTmp.y, nTmp.z);
        if (uvAttr) allUv.push(uvAttr.getX(vi), uvAttr.getY(vi));
        else allUv.push(0, 0);
        if (vTmp.x < minX) minX = vTmp.x; if (vTmp.x > maxX) maxX = vTmp.x;
        if (vTmp.y < minY) minY = vTmp.y; if (vTmp.y > maxY) maxY = vTmp.y;
        if (vTmp.z < minZ) minZ = vTmp.z; if (vTmp.z > maxZ) maxZ = vTmp.z;
      }
      g.dispose();
    });

    const centreX = 0.5 * (minX + maxX), centreZ = 0.5 * (minZ + maxZ);
    const halfW = Math.max(1e-6, 0.5 * (maxX - minX));
    const meshH = Math.max(1e-6, maxY - minY);
    const panelCut = sm.panel_cut != null ? Number(sm.panel_cut) : 0.775;
    const panelCenter = sm.panel_center != null ? Number(sm.panel_center) : 0.915;
    const zOffset = Number(sm.z_offset ?? 0);
    const k = spacing / (2 * panelCenter * halfW);

    let armTop = -Infinity;
    const outerX = 0.95 * halfW;
    for (let i = 0; i < allPos.length; i += 3) {
      if (Math.abs(allPos[i] - centreX) > outerX && allPos[i + 1] > armTop) armTop = allPos[i + 1];
    }
    armTop = (armTop > -Infinity ? armTop : maxY) + 0.01 * meshH;

    const parts = {
      body: { pos: [], nor: [], uv: [] },
      left: { pos: [], nor: [], uv: [] },
      right: { pos: [], nor: [], uv: [] },
    };
    const cutX = panelCut * halfW;
    for (let i = 0; i + 8 < allPos.length; i += 9) {
      const x0 = allPos[i], y0 = allPos[i + 1], z0 = allPos[i + 2];
      const x1 = allPos[i + 3], y1 = allPos[i + 4], z1 = allPos[i + 5];
      const x2 = allPos[i + 6], y2 = allPos[i + 7], z2 = allPos[i + 8];
      const cxT = (x0 + x1 + x2) / 3 - centreX;
      const underArm = (y0 <= armTop && y1 <= armTop && y2 <= armTop);
      let dst;
      if (underArm && cxT > cutX) dst = parts.right;
      else if (underArm && cxT < -cutX) dst = parts.left;
      else dst = parts.body;
      dst.pos.push(
        (x0 - centreX) * k, (y0 - minY) * k, (z0 - centreZ) * k + zOffset,
        (x1 - centreX) * k, (y1 - minY) * k, (z1 - centreZ) * k + zOffset,
        (x2 - centreX) * k, (y2 - minY) * k, (z2 - centreZ) * k + zOffset
      );
      dst.nor.push(
        allNor[i], allNor[i + 1], allNor[i + 2],
        allNor[i + 3], allNor[i + 4], allNor[i + 5],
        allNor[i + 6], allNor[i + 7], allNor[i + 8]
      );
      const ui = (i / 3) * 2;
      dst.uv.push(
        allUv[ui], allUv[ui + 1],
        allUv[ui + 2], allUv[ui + 3],
        allUv[ui + 4], allUv[ui + 5]
      );
    }

    const buildPartGeo = (part) => {
      if (!part.pos.length) return null;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(part.pos, 3));
      geo.setAttribute('normal', new THREE.Float32BufferAttribute(part.nor, 3));
      geo.setAttribute('uv', new THREE.Float32BufferAttribute(part.uv, 2));
      geo.computeBoundingBox();
      geo.computeBoundingSphere();
      return geo;
    };
    const bodyGeo = buildPartGeo(parts.body);
    const leftGeo = buildPartGeo(parts.left);
    const rightGeo = buildPartGeo(parts.right);

    const byRow = new Map();
    for (let j = 0; j < instances.length; j++) {
      const r = instances[j].row;
      if (!byRow.has(r)) byRow.set(r, []);
      byRow.get(r).push(j);
    }
    const runEnds = [];
    const rightIndices = [];
    for (const rowIdxs of byRow.values()) {
      for (let a = 0; a < rowIdxs.length; a++) {
        const j = rowIdxs[a], s = instances[j];
        const thresh = 1.6 * spacing * (s.scale ?? 1);
        const thresh2 = thresh * thresh;
        const ax = Math.cos(s.yaw), az = -Math.sin(s.yaw);
        let hasPosX = false, hasNegX = false;
        for (let b = 0; b < rowIdxs.length; b++) {
          if (a === b) continue;
          const nb = instances[rowIdxs[b]];
          const dx = s.x - nb.x, dz = s.z - nb.z;
          if (dx * dx + dz * dz <= thresh2) {
            const proj = dx * ax + dz * az;
            if (proj > 0) hasNegX = true;
            else if (proj < 0) hasPosX = true;
          }
        }
        if (hasNegX !== hasPosX) {
          runEnds.push({
            index: j, row: s.row, x: s.x, y: s.y, z: s.z, yaw: s.yaw, scale: s.scale ?? 1, openSide: hasNegX ? 1 : -1,
          });
        }
        if (!hasPosX) rightIndices.push(j);
      }
    }
    holder.userData.runEnds = runEnds;

    const woodCfg = (sm.wood && typeof sm.wood === 'object') ? sm.wood : {};
    const fabCfg = (sm.fabric && typeof sm.fabric === 'object') ? sm.fabric : {};
    const woodTint = new THREE.Color(woodCfg.mesh_tint || '#ffffff');
    const woodRough = woodCfg.roughness != null ? Number(woodCfg.roughness) : 0.6;
    const fabColor = new THREE.Color(fabCfg.mesh_color || '#1f305f');
    const fabThreadM = Math.max(1e-5, Number(fabCfg.thread_m ?? 0.0032));
    const fabWeave = fabCfg.weave != null ? Number(fabCfg.weave) : 0.55;
    const fabMelange = fabCfg.melange != null ? Number(fabCfg.melange) : 0.3;
    const fabSheen = fabCfg.sheen != null ? Number(fabCfg.sheen) : 0.5;
    const fabSheenCol = new THREE.Color(fabCfg.sheen_color || '#8fa6e8');

    const makeSeatMaterial = (mapTex, doubleSided = false) => {
      const mat = new THREE.MeshPhysicalMaterial({
        map: mapTex,
        color: '#ffffff',
        roughness: woodRough,
        metalness: 0.0,
        sheen: fabSheen,
        sheenRoughness: 0.55,
        sheenColor: fabSheenCol,
        side: doubleSided ? THREE.DoubleSide : THREE.FrontSide,
      });
      mat.customProgramCacheKey = () => 'arc-seat-mesh-v1';
      mat.onBeforeCompile = (sh) => {
        sh.uniforms.uSmWoodTint = { value: new THREE.Vector3(woodTint.r, woodTint.g, woodTint.b) };
        sh.uniforms.uSmWoodRough = { value: woodRough };
        sh.uniforms.uSmFabColor = { value: new THREE.Vector3(fabColor.r, fabColor.g, fabColor.b) };
        sh.uniforms.uSmThreadM = { value: fabThreadM };
        sh.uniforms.uSmWeave = { value: fabWeave };
        sh.uniforms.uSmMelange = { value: fabMelange };
        sh.vertexShader = sh.vertexShader
          .replace('#include <common>', '#include <common>\nvarying vec3 vSmLocalPos;\nvarying float vSmBack;')
          .replace('#include <project_vertex>', `#include <project_vertex>
            vSmLocalPos = position;
            vSmBack = 1.0 - smoothstep(-0.5, -0.15, normalize(objectNormal).z);`);
        sh.fragmentShader = sh.fragmentShader
          .replace('#include <common>', `#include <common>
            uniform vec3 uSmWoodTint;
            uniform float uSmWoodRough;
            uniform vec3 uSmFabColor;
            uniform float uSmThreadM;
            uniform float uSmWeave;
            uniform float uSmMelange;
            varying vec3 vSmLocalPos;
            varying float vSmBack;
            float smHash(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
            float smValueNoise(vec2 p){
              vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
              return mix(mix(smHash(i), smHash(i + vec2(1.0, 0.0)), u.x),
                         mix(smHash(i + vec2(0.0, 1.0)), smHash(i + vec2(1.0, 1.0)), u.x), u.y);
            }`)
          .replace('#include <map_fragment>', `#include <map_fragment>
            vec3 smC = diffuseColor.rgb;
            float smF = smoothstep(0.015, 0.06, smC.b - max(smC.r, smC.g));
            float smMaxC = max(smC.r, max(smC.g, smC.b));
            float smMinC = min(smC.r, min(smC.g, smC.b));
            float smM = (1.0 - smF) * (1.0 - smoothstep(0.03, 0.09, smMaxC - smMinC)) * smoothstep(0.10, 0.22, smMaxC);
            vec2 smQ = vec2(vSmLocalPos.x + 0.71 * vSmLocalPos.z, vSmLocalPos.y - 0.71 * vSmLocalPos.z) / uSmThreadM;
            float smCell = mod(floor(smQ.x) + floor(smQ.y), 2.0);
            float smTh = mix(0.5 + 0.5 * sin(6.28318530718 * smQ.x), 0.5 + 0.5 * sin(6.28318530718 * smQ.y), step(0.5, smCell));
            float smFade = clamp(1.0 - 1.1 * max(fwidth(smQ.x), fwidth(smQ.y)), 0.0, 1.0);
            float smMel = 0.6 * smValueNoise(smQ * 0.11) + 0.4 * smValueNoise(smQ * 0.031);
            vec3 smClothCol = uSmFabColor * (1.0 + smFade * (smTh - 0.55) * uSmWeave + (smMel - 0.5) * uSmMelange);
            float smB = clamp(vSmBack, 0.0, 1.0);
            vec3 smWoodCol = mix(smC, vec3(0.66, 0.40, 0.18), smF * smB);
            smF *= (1.0 - smB);
            diffuseColor.rgb = mix(smWoodCol * mix(uSmWoodTint, vec3(1.0), smM), smClothCol, smF);`)
          .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
            roughnessFactor = mix(mix(uSmWoodRough, 0.45, smM), 0.97, smF);`)
          .replace('#include <metalnessmap_fragment>', `#include <metalnessmap_fragment>
            metalnessFactor = 0.55 * smM;`)
          .replace('#include <lights_physical_fragment>', `#include <lights_physical_fragment>
            #ifdef USE_SHEEN
              material.sheenColor *= smF;
            #endif`);
      };
      mat.needsUpdate = true;
      return mat;
    };
    const seatMat = makeSeatMaterial(bakedMap, false);

    const mInst = new THREE.Matrix4(), qY = new THREE.Quaternion();
    const vP = new THREE.Vector3(), vS = new THREE.Vector3();
    const seatGroup = new THREE.Group();
    const addInstancedPart = (geo, idxs, mat = seatMat, noCull = false) => {
      if (!geo || !idxs.length) return;
      const im = new THREE.InstancedMesh(geo, mat, idxs.length);
      im.castShadow = true; im.receiveShadow = true;
      if (noCull) im.frustumCulled = false;
      for (let t = 0; t < idxs.length; t++) {
        const it = instances[idxs[t]];
        vP.set(it.x, it.y, it.z);
        qY.setFromAxisAngle(_up, it.yaw);
        vS.setScalar(it.scale ?? 1);
        mInst.compose(vP, qY, vS);
        im.setMatrixAt(t, mInst);
      }
      im.instanceMatrix.needsUpdate = true;
      im.computeBoundingBox(); im.computeBoundingSphere();
      seatGroup.add(im);
    };
    const allIndices = Array.from({ length: instances.length }, (_, i) => i);
    addInstancedPart(bodyGeo, allIndices);
    addInstancedPart(leftGeo, allIndices);
    addInstancedPart(rightGeo, rightIndices);

    // seat_model.tablets: {tablets, tablet_file, tablet_from, tablet_z, tablet_tilt_deg, tablet_pitch_deg}
    if (sm.tablets && sm.tablet_file && runEnds.length) {
      const tSrc = await loadGLB(sm.tablet_file);
      tSrc.updateMatrixWorld(true);
      const tPos = [], tNor = [], tUv = [];
      let minX2 = Infinity, maxX2 = -Infinity, minY2 = Infinity, maxY2 = -Infinity, minZ2 = Infinity, maxZ2 = -Infinity;
      let tMap = null;
      tSrc.traverse((o) => {
        if (!o.isMesh || !o.geometry) return;
        if (!tMap && o.material) {
          const mats = Array.isArray(o.material) ? o.material : [o.material];
          for (const m of mats) if (m && m.map) { tMap = m.map; break; }
        }
        const g = o.geometry.index ? o.geometry.toNonIndexed() : o.geometry.clone();
        if (!g.attributes.normal) g.computeVertexNormals();
        const posAttr = g.attributes.position, norAttr = g.attributes.normal, uvAttr = g.attributes.uv;
        const mw = yawM.clone().multiply(o.matrixWorld);
        const nm = new THREE.Matrix3().getNormalMatrix(mw);
        const nVerts = posAttr.count - (posAttr.count % 3);
        for (let vi = 0; vi < nVerts; vi++) {
          vTmp.fromBufferAttribute(posAttr, vi).applyMatrix4(mw);
          nTmp.fromBufferAttribute(norAttr, vi).applyMatrix3(nm).normalize();
          tPos.push(vTmp.x, vTmp.y, vTmp.z);
          tNor.push(nTmp.x, nTmp.y, nTmp.z);
          if (uvAttr) tUv.push(uvAttr.getX(vi), uvAttr.getY(vi));
          else tUv.push(0, 0);
          if (vTmp.x < minX2) minX2 = vTmp.x; if (vTmp.x > maxX2) maxX2 = vTmp.x;
          if (vTmp.y < minY2) minY2 = vTmp.y; if (vTmp.y > maxY2) maxY2 = vTmp.y;
          if (vTmp.z < minZ2) minZ2 = vTmp.z; if (vTmp.z > maxZ2) maxZ2 = vTmp.z;
        }
        g.dispose();
      });

      const H2 = Math.max(1e-6, maxY2 - minY2);
      const midZ = 0.5 * (minZ2 + maxZ2);
      const kT = k * (meshH / H2);
      const yBackCut = minY2 + 0.72 * H2;
      let backSumX = 0, backCnt = 0;
      for (let i = 0; i < tPos.length; i += 3) {
        if (tPos[i + 1] > yBackCut) { backSumX += tPos[i]; backCnt++; }
      }
      const xc = backCnt > 0 ? backSumX / backCnt : 0.5 * (minX2 + maxX2);
      const tabletSide = (maxX2 - xc) > (xc - minX2) ? 1 : -1;

      const tabletFrom = sm.tablet_from != null ? Number(sm.tablet_from) : 1.0;
      const tabletZ = Number(sm.tablet_z ?? 0);
      const threshX = tabletFrom * halfW * k;
      const keptPos = [], keptNor = [], keptUv = [];
      let maxKeptY = -Infinity, sumKeptZ = 0, keptCount = 0;
      for (let i = 0; i + 8 < tPos.length; i += 9) {
        const x0 = tPos[i], y0 = tPos[i + 1], z0 = tPos[i + 2];
        const x1 = tPos[i + 3], y1 = tPos[i + 4], z1 = tPos[i + 5];
        const x2 = tPos[i + 6], y2 = tPos[i + 7], z2 = tPos[i + 8];
        if (
          tabletSide * (x0 - xc) * kT >= threshX &&
          tabletSide * (x1 - xc) * kT >= threshX &&
          tabletSide * (x2 - xc) * kT >= threshX
        ) {
          const rx0 = (x0 - xc) * kT, ry0 = (y0 - minY2) * kT, rz0 = (z0 - midZ) * kT + zOffset + tabletZ;
          const rx1 = (x1 - xc) * kT, ry1 = (y1 - minY2) * kT, rz1 = (z1 - midZ) * kT + zOffset + tabletZ;
          const rx2 = (x2 - xc) * kT, ry2 = (y2 - minY2) * kT, rz2 = (z2 - midZ) * kT + zOffset + tabletZ;
          keptPos.push(rx0, ry0, rz0, rx1, ry1, rz1, rx2, ry2, rz2);
          keptNor.push(
            tNor[i], tNor[i + 1], tNor[i + 2],
            tNor[i + 3], tNor[i + 4], tNor[i + 5],
            tNor[i + 6], tNor[i + 7], tNor[i + 8]
          );
          const ui = (i / 3) * 2;
          keptUv.push(
            tUv[ui], tUv[ui + 1],
            tUv[ui + 2], tUv[ui + 3],
            tUv[ui + 4], tUv[ui + 5]
          );
          if (ry0 > maxKeptY) maxKeptY = ry0;
          if (ry1 > maxKeptY) maxKeptY = ry1;
          if (ry2 > maxKeptY) maxKeptY = ry2;
          sumKeptZ += rz0 + rz1 + rz2;
          keptCount += 3;
        }
      }

      if (keptCount > 0) {
        const pivX = tabletSide * tabletFrom * halfW * k;
        const pivY = maxKeptY;
        const pivZ = sumKeptZ / keptCount;
        const tiltRad = rad(tabletSide * Number(sm.tablet_tilt_deg ?? 0));
        const pitchRad = rad(Number(sm.tablet_pitch_deg ?? 0));
        const rotM = new THREE.Matrix4().makeRotationX(pitchRad).multiply(new THREE.Matrix4().makeRotationZ(tiltRad));
        for (let i = 0; i < keptPos.length; i += 3) {
          vTmp.set(keptPos[i] - pivX, keptPos[i + 1] - pivY, keptPos[i + 2] - pivZ).applyMatrix4(rotM);
          keptPos[i] = vTmp.x + pivX;
          keptPos[i + 1] = vTmp.y + pivY;
          keptPos[i + 2] = vTmp.z + pivZ;
          nTmp.set(keptNor[i], keptNor[i + 1], keptNor[i + 2]).transformDirection(rotM);
          keptNor[i] = nTmp.x;
          keptNor[i + 1] = nTmp.y;
          keptNor[i + 2] = nTmp.z;
        }

        const mirPos = [], mirNor = [], mirUv = [];
        for (let i = 0; i + 8 < keptPos.length; i += 9) {
          mirPos.push(
            -keptPos[i], keptPos[i + 1], keptPos[i + 2],
            -keptPos[i + 6], keptPos[i + 7], keptPos[i + 8],
            -keptPos[i + 3], keptPos[i + 4], keptPos[i + 5]
          );
          mirNor.push(
            -keptNor[i], keptNor[i + 1], keptNor[i + 2],
            -keptNor[i + 6], keptNor[i + 7], keptNor[i + 8],
            -keptNor[i + 3], keptNor[i + 4], keptNor[i + 5]
          );
          const ui = (i / 3) * 2;
          mirUv.push(
            keptUv[ui], keptUv[ui + 1],
            keptUv[ui + 4], keptUv[ui + 5],
            keptUv[ui + 2], keptUv[ui + 3]
          );
        }

        const tabletGeo = buildPartGeo({ pos: keptPos, nor: keptNor, uv: keptUv });
        const tabletMirGeo = buildPartGeo({ pos: mirPos, nor: mirNor, uv: mirUv });
        const tabletMat = makeSeatMaterial(tMap, true);

        const sameSideIdxs = [], mirrorSideIdxs = [];
        for (const re of runEnds) {
          if (re.openSide === tabletSide) sameSideIdxs.push(re.index);
          else mirrorSideIdxs.push(re.index);
        }
        addInstancedPart(tabletGeo, sameSideIdxs, tabletMat, true);
        addInstancedPart(tabletMirGeo, mirrorSideIdxs, tabletMat, true);
      }
    }

    if (p.glow) applyPieceGlow(seatGroup, p.glow);
    holder.add(seatGroup);
  } else if (instances.length) {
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
        const sc = it.scale ?? 1;
        vP.set(it.x, it.y, it.z); qY.setFromAxisAngle(_up, it.yaw); vS.set(sx * sc, sy * sc, sz * sc);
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
  holder.rotation.y = rad(p.yaw_deg || 0);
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
      if (/chair/i.test(glbFile || '')) registerReflMaterials(im, chairReflMats);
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
      if (/chair/i.test(glbFile || '')) registerReflMaterials(im, chairReflMats);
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
        new THREE.MeshStandardMaterial({ color: col, roughness: rough, metalness: 0.08 })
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

// downlights: {y, radius_m, color, intensity, center: [x, z], rings: [{r, n, a0_deg, a1_deg}], wall_wash}
function addDownlights() {
  const dl = L.downlights;
  if (!dl || typeof dl !== 'object') return;
  const dlY = dl.y != null ? Number(dl.y) : (roomBounds ? roomBounds.h - 0.02 : 0);
  const cx = Number(dl.center?.[0] ?? 0);
  const cz = Number(dl.center?.[1] ?? 0);
  const radiusM = Math.max(1e-4, Number(dl.radius_m ?? 0.07));
  const dlIntensity = dl.intensity != null ? Number(dl.intensity) : 4.0;
  const dlColor = new THREE.Color(dl.color || '#fff6e6').multiplyScalar(dlIntensity);

  const rings = Array.isArray(dl.rings) ? dl.rings : [];
  const discPts = [];
  for (const ring of rings) {
    if (!ring || typeof ring !== 'object') continue;
    const r = Number(ring.r) || 0;
    const n = Math.max(0, Math.floor(Number(ring.n) || 0));
    if (n <= 0) continue;
    const a0 = rad(Number(ring.a0_deg ?? 0));
    const a1 = rad(Number(ring.a1_deg ?? 0));
    for (let k = 0; k < n; k++) {
      const a = n === 1 ? 0.5 * (a0 + a1) : a0 + (a1 - a0) * (k / (n - 1));
      discPts.push([cx + r * Math.cos(a), dlY, cz + r * Math.sin(a)]);
    }
  }
  if (discPts.length) {
    const discGeo = new THREE.CircleGeometry(radiusM, 24);
    discGeo.rotateX(Math.PI / 2);
    const discMat = new THREE.MeshBasicMaterial({
      color: dlColor,
      side: THREE.DoubleSide,
      fog: false,
    });
    const discIM = new THREE.InstancedMesh(discGeo, discMat, discPts.length);
    discIM.frustumCulled = false;
    const m = new THREE.Matrix4();
    for (let i = 0; i < discPts.length; i++) {
      const p = discPts[i];
      m.makeTranslation(p[0], p[1], p[2]);
      discIM.setMatrixAt(i, m);
    }
    discIM.instanceMatrix.needsUpdate = true;
    scene.add(discIM);
  }

  // downlights.wall_wash: {radius, n, a0_deg, a1_deg, width_m, height_m, strength, color}
  const ww = dl.wall_wash;
  if (ww && typeof ww === 'object') {
    const n = Math.max(0, Math.floor(Number(ww.n) || 0));
    const wRad = Math.max(0.05, Number(ww.radius) - 0.05);
    const wWidth = Math.max(1e-3, Number(ww.width_m ?? 1.0));
    const wHeight = Math.max(1e-3, Number(ww.height_m ?? 1.0));
    if (n > 0 && Number.isFinite(wRad)) {
      const a0 = rad(Number(ww.a0_deg ?? 0));
      const a1 = rad(Number(ww.a1_deg ?? 0));
      const wStr = ww.strength != null ? Number(ww.strength) : 0.5;
      const wColor = new THREE.Color(ww.color || '#ffe6c4').multiplyScalar(wStr);

      const tw = 64, th = 128;
      const c = document.createElement('canvas');
      c.width = tw; c.height = th;
      const ctx = c.getContext('2d');
      const img = ctx.createImageData(tw, th);
      const d = img.data;
      for (let py = 0; py < th; py++) {
        const v = (py + 0.5) / th;
        const halfW = 0.12 + 0.8 * Math.sqrt(v);
        const fall = Math.pow(1 - v, 1.6) * Math.min(1, v / 0.05);
        for (let px = 0; px < tw; px++) {
          const u = ((px + 0.5) / tw) * 2 - 1;
          const side = Math.max(0, 1 - Math.pow(Math.abs(u) / halfW, 2));
          const b = Math.min(255, Math.max(0, Math.round(side * fall * 255)));
          const o = (py * tw + px) * 4;
          d[o] = d[o + 1] = d[o + 2] = b;
          d[o + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
      const washTex = new THREE.CanvasTexture(c);
      washTex.colorSpace = THREE.NoColorSpace;
      washTex.wrapS = washTex.wrapT = THREE.ClampToEdgeWrapping;
      washTex.needsUpdate = true;

      const washGeo = new THREE.PlaneGeometry(wWidth, wHeight);
      const washMat = new THREE.MeshBasicMaterial({
        map: washTex,
        color: wColor,
        blending: THREE.AdditiveBlending,
        transparent: true,
        depthWrite: false,
        fog: false,
        side: THREE.DoubleSide,
      });
      const washIM = new THREE.InstancedMesh(washGeo, washMat, n);
      washIM.renderOrder = 2;
      washIM.frustumCulled = false;
      const m = new THREE.Matrix4(), q = new THREE.Quaternion(), vP = new THREE.Vector3(), vS = new THREE.Vector3(1, 1, 1);
      const midY = dlY - 0.02 - wHeight * 0.5;
      for (let k = 0; k < n; k++) {
        const a = n === 1 ? 0.5 * (a0 + a1) : a0 + (a1 - a0) * (k / (n - 1));
        const ca = Math.cos(a), sa = Math.sin(a);
        vP.set(cx + wRad * ca, midY, cz + wRad * sa);
        q.setFromAxisAngle(_up, Math.atan2(-ca, -sa));
        m.compose(vP, q, vS);
        washIM.setMatrixAt(k, m);
      }
      washIM.instanceMatrix.needsUpdate = true;
      scene.add(washIM);
    }
  }
}

// rails: [{center, radius, a0_deg, a1_deg, y, tube_m, color, post_every_deg, post_h}]
function addRails() {
  const list = L.rails;
  if (!Array.isArray(list) || !list.length) return;
  class ArcCurve3 extends THREE.Curve {
    constructor(cx, y, cz, r, a0, a1) {
      super();
      this.cx = cx; this.y = y; this.cz = cz; this.r = r; this.a0 = a0; this.a1 = a1;
    }
    getPoint(t, target = new THREE.Vector3()) {
      const a = this.a0 + (this.a1 - this.a0) * t;
      return target.set(this.cx + this.r * Math.cos(a), this.y, this.cz + this.r * Math.sin(a));
    }
  }
  for (const r of list) {
    if (!r || typeof r !== 'object') continue;
    const cx = Number(r.center?.[0] ?? 0), cz = Number(r.center?.[1] ?? 0);
    const radius = Math.max(0.05, Number(r.radius) || 1);
    const a0Deg = Number(r.a0_deg ?? 0), a1Deg = Number(r.a1_deg ?? 0);
    const aMinDeg = Math.min(a0Deg, a1Deg), aMaxDeg = Math.max(a0Deg, a1Deg);
    const a0 = rad(aMinDeg), a1 = rad(aMaxDeg);
    if (a1 - a0 < 1e-4) continue;
    const y = Number(r.y ?? 1);
    const tubeR = Math.max(0.002, Number(r.tube_m ?? 0.02));
    const postStepDeg = Math.max(0.5, Number(r.post_every_deg ?? 6));
    const postH = Math.max(0.05, Number(r.post_h ?? 0.9));
    const mat = new THREE.MeshStandardMaterial({
      color: r.color || '#b9bcc0',
      roughness: 0.35,
      metalness: 0.85,
    });
    const grp = new THREE.Group();
    grp.name = 'rail';
    const segs = Math.max(12, Math.ceil((aMaxDeg - aMinDeg) / 2));
    const tubeMesh = new THREE.Mesh(new THREE.TubeGeometry(new ArcCurve3(cx, y, cz, radius, a0, a1), segs, tubeR, 12, false), mat);
    tubeMesh.castShadow = true; tubeMesh.receiveShadow = true;
    grp.add(tubeMesh);

    const capGeo = new THREE.SphereGeometry(tubeR, 10, 8);
    for (const aEnd of [a0, a1]) {
      const cap = new THREE.Mesh(capGeo, mat);
      cap.position.set(cx + radius * Math.cos(aEnd), y, cz + radius * Math.sin(aEnd));
      cap.castShadow = true; cap.receiveShadow = true;
      grp.add(cap);
    }

    const postAngles = [];
    for (let deg = aMinDeg; deg <= aMaxDeg + 1e-4; deg += postStepDeg) postAngles.push(Math.min(aMaxDeg, deg));
    if (!postAngles.length || aMaxDeg - postAngles[postAngles.length - 1] > 1e-3) postAngles.push(aMaxDeg);
    const postR = 0.8 * tubeR;
    const postGeo = new THREE.CylinderGeometry(postR, postR, postH, 10);
    for (const deg of postAngles) {
      const a = rad(deg);
      const post = new THREE.Mesh(postGeo, mat);
      post.position.set(cx + radius * Math.cos(a), y - 0.5 * postH, cz + radius * Math.sin(a));
      post.castShadow = true; post.receiveShadow = true;
      grp.add(post);
    }
    scene.add(grp);
  }
}

// boxes: [{name, pos, size, rot_deg, color, roughness, metalness, radius, cast_shadow, material: {texture, desaturate, tile_m, normal_scale}}]
async function addBoxes() {
  const list = L.boxes;
  if (!Array.isArray(list) || !list.length) return;
  for (const b of list) {
    if (!b || typeof b !== 'object') continue;
    const pos = Array.isArray(b.pos) ? b.pos : [0, 0, 0];
    const sz = Array.isArray(b.size) && b.size.length >= 3 ? b.size : [1, 1, 1];
    const sx = Math.max(1e-4, Number(sz[0]) || 1);
    const sy = Math.max(1e-4, Number(sz[1]) || 1);
    const szM = Math.max(1e-4, Number(sz[2]) || 1);
    const hasRadius = b.radius != null && Number(b.radius) > 0;
    const r = hasRadius ? Number(b.radius) : 0;
    const geo = hasRadius
      ? new THREE.CylinderGeometry(r, r, sy, 64)
      : new THREE.BoxGeometry(sx, sy, szM);
    const col = new THREE.Color(b.color || '#ffffff');
    const rough = b.roughness != null ? Number(b.roughness) : 0.7;
    const metal = b.metalness != null ? Number(b.metalness) : 0;
    const mCfg = (b.material && typeof b.material === 'object' && b.material.texture) ? b.material : null;
    let map = null, normalMap = null, roughnessMap = null;
    const normScale = mCfg && mCfg.normal_scale != null ? Number(mCfg.normal_scale) : 0.9;
    if (mCfg) {
      const bMaps = await loadSurfacePbrMaps(mCfg);
      if (bMaps) {
        const tileM = Math.max(0.01, Number(mCfg.tile_m ?? 0.8));
        const rep = (hasRadius ? 2 * r : Math.max(sx, szM)) / tileM;
        const cloneTiled = (t) => {
          if (!t) return null;
          const c = t.clone();
          c.repeat.set(rep, rep);
          c.needsUpdate = true;
          return c;
        };
        map = cloneTiled(bMaps.map);
        normalMap = cloneTiled(bMaps.normalMap);
        roughnessMap = cloneTiled(bMaps.roughnessMap);
      }
    }
    const mat = new THREE.MeshStandardMaterial({
      color: col,
      roughness: rough,
      metalness: metal,
      map,
      normalMap,
      normalScale: new THREE.Vector2(normScale, normScale),
      roughnessMap,
    });
    const mesh = new THREE.Mesh(geo, mat);
    if (b.name) mesh.name = b.name;
    mesh.position.set(Number(pos[0]) || 0, Number(pos[1]) || 0, Number(pos[2]) || 0);
    if (Array.isArray(b.rot_deg)) {
      mesh.rotation.set(
        rad(Number(b.rot_deg[0]) || 0),
        rad(Number(b.rot_deg[1]) || 0),
        rad(Number(b.rot_deg[2]) || 0)
      );
    }
    mesh.castShadow = b.cast_shadow !== false;
    mesh.receiveShadow = true;
    scene.add(mesh);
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
  } else if (ROOM && name !== 'Photo') {
    const b = roomBounds, midY = floorY(b.cx, b.cz) + 1.5;
    tgt = new THREE.Vector3(b.cx, midY, b.cz);
    // views: {"Orbit"|"Drone"|"Walk"|"Top": {position, target, fov}}
    const customView = (L.views && typeof L.views === 'object' && L.views[name] && typeof L.views[name] === 'object') ? L.views[name] : null;
    if (customView && Array.isArray(customView.position) && customView.position.length >= 3) {
      pos = new THREE.Vector3().fromArray(customView.position);
      if (Array.isArray(customView.target) && customView.target.length >= 3) {
        tgt = new THREE.Vector3().fromArray(customView.target);
      }
      fov = (customView.fov != null && Number.isFinite(Number(customView.fov))) ? Number(customView.fov) : 50;
    } else if (name === 'Orbit') { pos = clampToRoom(new THREE.Vector3(b.cx + b.w * 0.35, Math.min(b.h - 0.6, midY + b.h * 0.35), b.cz + b.d * 0.35), 0.5); fov = 50; }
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
  if (isExplicitPhotoView && Math.abs(CAM_ROLL_DEG) > 1e-6) {
    const viewDir = tgt.clone().sub(pos);
    if (viewDir.lengthSq() > 1e-12) {
      viewDir.normalize();
      camera.up.set(0, 1, 0).applyAxisAngle(viewDir, rad(CAM_ROLL_DEG)).normalize();
    } else {
      camera.up.set(0, 1, 0);
    }
  } else {
    camera.up.set(0, 1, 0);
  }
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
  if (gradeRT) {
    const dpr = renderer.getPixelRatio();
    const rw = Math.max(1, Math.floor(innerWidth * dpr)), rh = Math.max(1, Math.floor(innerHeight * dpr));
    gradeRT.setSize(rw, rh);
    if (gradeMat) gradeMat.uniforms.uResolution.value.set(rw, rh);
  }
});

function setRotorRpm(rpm) {
  const r = Number(rpm) || 0;
  for (let i = 0; i < rotorEntries.length; i++) rotorEntries[i].info.rpm = r;
}

const V = window.__viewer = { scene, camera, renderer, controls, ready: false, error: null, setView, views, setCompare, grade: null, rotors: [], setRotorRpm };
let loaded = false, frames = 0, t0 = performance.now(), fps = 0, lastSceneTris = 0;
const clock = new THREE.Clock(), stat = document.getElementById('stat');
const showStat = () => { stat.textContent = lastSceneTris.toLocaleString() + ' triangles · ' + fps.toFixed(0) + ' fps'; };

const _qRotorSpin = new THREE.Quaternion();
function updateSceneForCamera() {
  U.uTime.value = clock.getElapsedTime();
  controls.update();
  if (ROOM) {
    if (!isExplicitPhotoView) {
      clampToRoom(camera.position, 0.2);
      clampAboveSeatBowls(camera.position);
    }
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
    gradeMat.uniforms.uDofStrength.value = isExplicitPhotoView ? postTweaks.depth_of_field : 0;
    gradeMat.uniforms.uFocusDist.value = postTweaks.focus_distance_m;
    gradeMat.uniforms.uCamNear.value = camera.near;
    gradeMat.uniforms.uCamFar.value = camera.far;
    gradeMat.uniforms.uResolution.value.set(gradeRT.width, gradeRT.height);
    renderer.setRenderTarget(gradeRT);
    renderer.render(scene, camera);
    lastSceneTris = renderer.info.render.triangles;
    gradeMat.uniforms.tScene.value = gradeRT.texture;
    gradeMat.uniforms.tDepth.value = gradeRT.depthTexture;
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
  gradeMat.uniforms.uDofStrength.value = 0;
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

  const startExp = pickNum('exposure', renderer.toneMappingExposure, false);
  const startDaylight = pickNum('window_daylight', primaryLight ? primaryLightBase : 1.0, true);
  // light_tweaks: depth_of_field (0..3, default 0) and focus_distance_m (default 8)
  const defaults = {
    exposure: startExp,
    contrast: pickNum('contrast', 1.0, true),
    depth_of_field: pickNum('depth_of_field', 0.0, true),
    focus_distance_m: pickNum('focus_distance_m', 8.0, true),
    saturation: pickNum('saturation', 1.0, true),
    temperature: pickNum('temperature', 0.0, true),
    ambient: pickNum('ambient', 1.0, false),
    window_daylight: startDaylight,
    window_glow: pickNum('window_glow', 1.0, true),
    lamp_light: pickNum('lamp_light', 1.0, true),
    shadow_strength: pickNum('shadow_strength', 1.0, true),
    table_reflection: pickNum('table_reflection', 0.0, true),
    chair_reflection: pickNum('chair_reflection', 0.0, true),
  };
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
    { key: 'depth_of_field', label: 'Depth of field (blur)', min: 0.0, max: 3.0, step: 0.01, dec: 2 },
    { key: 'focus_distance_m', label: 'Focus distance', min: 0.3, max: 40.0, step: 0.1, dec: 1, unit: ' m' },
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
  let insertIdx = 8;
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
    postTweaks.depth_of_field = state.depth_of_field;
    postTweaks.focus_distance_m = state.focus_distance_m;
    postTweaks.saturation = state.saturation;
    postTweaks.temperature = state.temperature;
    for (const a of ambientLights) a.light.intensity = a.base * state.ambient;
    if (scene.environment) scene.environmentIntensity = baseEnvIntensity * state.ambient;
    if (primaryLight) primaryLight.intensity = state.window_daylight;
    if (aimLight) {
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
    if (spotLight) {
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
    const curLightKey = makeLightEnvKey();
    const hasReflTargets = tableReflMats.length > 0 || chairReflMats.length > 0;
    if (hasReflTargets && curLightKey !== lastReflLightKey) {
      if (!reflPmremRT || state.table_reflection > 0 || state.chair_reflection > 0) {
        captureSceneReflection();
        lastReflLightKey = curLightKey;
      }
    }
    const reflTex = reflPmremRT ? reflPmremRT.texture : null;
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
    addDownlights();
    addRails();
    await addBoxes();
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
    } else {
      const sph = sceneBox.getBoundingSphere(new THREE.Sphere()), R = sph.radius * 1.05;
      sunLight.target.position.copy(sph.center); sunLight.position.copy(sph.center).addScaledVector(SUN, R * 2);
      sc.left = -R; sc.right = R; sc.top = R; sc.bottom = -R; sc.near = 0.5; sc.far = R * 4; sc.updateProjectionMatrix();
    }
  }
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
