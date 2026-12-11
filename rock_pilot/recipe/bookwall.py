#!/usr/bin/env python3
"""Compose high-res bookcase-bay book textures from single-row book photos.
usage: bookwall.py <scene_dir> [--rows 8] [--variants 3] [--bay_w 1.23] [--pitch 0.295] [--row_w 0.50]
reads raw/books/row*.png, writes meshes/books_bay_<n>.jpg (one image = all rows of one bay)."""
import sys, os, glob, random, argparse
import numpy as np
from PIL import Image, ImageEnhance

ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--rows", type=int, default=8)
ap.add_argument("--variants", type=int, default=3); ap.add_argument("--bay_w", type=float, default=1.23)
ap.add_argument("--pitch", type=float, default=0.295); ap.add_argument("--row_w", type=float, default=0.50)
a = ap.parse_args()
DARK = (16, 11, 8)

def clean(im):
    """Replace light studio backdrop above the books with dark shelf shadow."""
    x = np.asarray(im.convert("RGB")).astype(np.int16); h, w, _ = x.shape
    ref = np.median(x[:6].reshape(-1, 3), axis=0)   # backdrop colour = what the top edge mostly shows
    light = (np.abs(x - ref).max(2) < 30)
    # only keep the part of the mask connected to the top edge, column by column
    keep = np.zeros_like(light); alive = np.ones(w, bool)
    for y in range(int(h * 0.30)):
        if y < 10: keep[y] = light[y]; continue
        alive &= light[y]; keep[y] = alive
    x[keep] = DARK
    return Image.fromarray(x.astype(np.uint8))

rows = [clean(Image.open(f)) for f in sorted(glob.glob(os.path.join(a.scene, "raw/books/row*.png")))]
assert rows, "no raw/books/row*.png"
W = 2048; px_m = W / a.bay_w; ph = int(round(a.pitch * px_m)); cw = int(round(a.row_w * px_m))
rnd = random.Random(11)
for v in range(a.variants):
    out = Image.new("RGB", (W, ph * a.rows), DARK)
    for r in range(a.rows):
        x = -rnd.randint(0, cw // 2); order = rnd.sample(range(len(rows)), len(rows)); k = 0
        while x < W:
            im = rows[order[k % len(rows)]]; k += 1
            if rnd.random() < 0.5: im = im.transpose(Image.FLIP_LEFT_RIGHT) if False else im
            hh = int(ph * rnd.uniform(0.84, 0.93)); ww = int(cw * rnd.uniform(0.92, 1.08))
            im2 = ImageEnhance.Brightness(im.resize((ww, hh), Image.LANCZOS)).enhance(rnd.uniform(0.9, 1.05))
            out.paste(im2, (x, ph * (a.rows - r) - hh)); x += ww
    arr = np.asarray(out).astype(np.float32)
    yy = (np.arange(arr.shape[0]) % ph) / ph            # 0 at row top
    shade = np.clip(0.55 + 0.45 * yy / 0.35, 0.55, 1.0)  # shelf above shades the top of each row
    arr *= shade[:, None, None]
    Image.fromarray(arr.clip(0, 255).astype(np.uint8)).save(os.path.join(a.scene, f"meshes/books_bay_{v+1}.jpg"), quality=86)
    print("wrote", f"meshes/books_bay_{v+1}.jpg", out.size)

# ---- individual books: cut every row photo into single spines, write one atlas + per-book rectangles ----
def segment(im):
    """Return [(x0, x1, top_y, (r,g,b))] for each book spine in a cleaned row image."""
    x = np.asarray(im.convert("RGB")).astype(np.float32); h, w, _ = x.shape
    lum = x.mean(2); band = lum[int(h * 0.45):int(h * 0.78)]
    col = band.mean(0)
    edge = np.abs(np.gradient(np.convolve(col, np.ones(3) / 3, "same")))
    cb = x[int(h * 0.45):int(h * 0.78)].mean(0)                       # mean colour per column
    cedge = np.abs(np.gradient(cb, axis=0)).sum(1)
    dark = np.clip((np.convolve(col, np.ones(41) / 41, "same") - col) / 40.0, 0, 1)  # thin dark gaps
    score = edge / (edge.max() + 1e-6) + cedge / (cedge.max() + 1e-6) + 1.5 * dark
    minw = max(14, w // 70); cuts = [0]
    order = np.argsort(-score)
    chosen = []
    for i in order:
        if score[i] < 0.38: break
        if i < minw or i > w - minw: continue
        if all(abs(i - c) >= minw for c in chosen): chosen.append(int(i))
    cuts = [0] + sorted(chosen) + [w]
    books = []
    for a0, a1 in zip(cuts[:-1], cuts[1:]):
        if a1 - a0 < 8: continue
        seg = lum[:, a0 + (a1 - a0) // 4: a1 - (a1 - a0) // 4 + 1].mean(1)
        ys = np.where(seg > 38)[0]; top = int(ys[0]) if len(ys) else 0
        if h - top < h * 0.35: continue
        c = x[int(h * 0.5):int(h * 0.75), a0 + 2:a1 - 2].reshape(-1, 3)
        books.append((a0, a1, top, tuple(int(v) for v in np.median(c, 0))))
    return books

import json
cols = 2; nr = (len(rows) + cols - 1) // cols; iw, ih = rows[0].size
atlas = Image.new("RGB", (iw * cols, ih * nr), DARK); blist = []
for i, im in enumerate(rows):
    im = im.resize((iw, ih)); ox, oy = (i % cols) * iw, (i // cols) * ih; atlas.paste(im, (ox, oy))
    bs = segment(im); print(f"row {i}: {len(bs)} books")
    AW, AH = atlas.size
    blist.append([[round((ox + a0 + 1) / AW, 5), round((oy + top) / AH, 5), round((a1 - a0 - 2) / AW, 5), round((ih - top) / AH, 5),
                   a1 - a0, ih - top, "#%02x%02x%02x" % c] for a0, a1, top, c in bs])
atlas.save(os.path.join(a.scene, "meshes/books_atlas.jpg"), quality=88)
json.dump({"px_per_m": ih / 0.255, "rows": blist}, open(os.path.join(a.scene, "meshes/books_atlas.json"), "w"))
print("wrote meshes/books_atlas.jpg", atlas.size)
