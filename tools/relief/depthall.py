import sys, glob, os, numpy as np, torch
from PIL import Image
from transformers import pipeline
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
p = pipeline("depth-estimation", model="LiheYoung/depth-anything-large-hf"); torch.set_num_threads(4)
for f in sorted(glob.glob(src + '/*.jpg')):
    o = out + '/' + os.path.basename(f)[:-4] + '.npy'
    if os.path.exists(o): continue
    im = Image.open(f).convert('RGB'); k = 1036 / im.height; p.image_processor.size = {"height": 1036, "width": int(round(im.width * k / 14)) * 14}
    d = p(im)["predicted_depth"].squeeze().numpy().astype(np.float32); np.save(o, d); print(o, d.shape, flush=True)
