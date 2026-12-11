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
