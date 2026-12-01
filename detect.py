"""Image-only detector scores for every image in the dataset table (GPU; resumable).

    python detect.py        -> results/m0_scores.csv   (img, score, map_max, map_mean, shrunk)

The detector is TruFor (Guillaro et al., CVPR 2023), used as released and not retrained. `score` is its image-level
score between 0 and 1, high meaning manipulated; map_max and map_mean summarize its localization map; shrunk is 1 if
the image had to be halved to fit the GPU. modeling.ipynb reads `score` as the image-only model M0.

Setup, once, on a machine with internet: clone https://github.com/grip-unina/TruFor into tools/TruFor and download
its weights as its README describes (TruFor_train_test/pretrained_models/weights/trufor.pth.tar).
"""
import os
import sys
from argparse import Namespace

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from utils import DATA, RESULTS, ROOT, read_csv

TRUFOR = ROOT / "tools" / "TruFor" / "TruFor_train_test"
RESULTS.mkdir(exist_ok=True)
OUT = RESULTS / "m0_scores.csv"

imgs = sorted({r["img"] for r in read_csv(DATA / "index.csv")})
done = {r["img"] for r in read_csv(OUT)} if OUT.exists() else set()
if not OUT.exists():
    OUT.write_text("img,score,map_max,map_mean,shrunk\n")

os.chdir(TRUFOR)   # TruFor reads its configuration and weights by relative path
sys.path.insert(0, str(TRUFOR))
from lib.config import config, update_config  # noqa: E402
from lib.utils import get_model  # noqa: E402

update_config(config, Namespace(experiment="trufor_ph3", gpu=0,
                                opts=["TEST.MODEL_FILE", "pretrained_models/weights/trufor.pth.tar"]))
ckpt = torch.load(config.TEST.MODEL_FILE, map_location="cuda", weights_only=False)
model = get_model(config)
model.load_state_dict(ckpt["state_dict"])
model = model.cuda().eval()


def run(im):
    x = torch.tensor(np.array(im).transpose(2, 0, 1), dtype=torch.float)[None].cuda() / 256.0
    with torch.no_grad():
        pred, conf, det, _ = model(x)
    m = F.softmax(pred[0], dim=0)[1]
    return torch.sigmoid(det).item(), m.max().item(), m.mean().item()


for i, name in enumerate(imgs):
    if name in done:
        continue
    try:
        im = Image.open(DATA / "images" / name).convert("RGB")
    except Exception as e:
        print("unreadable", name, e)
        continue
    shrunk = 0
    while True:
        try:
            s, mx, mn = run(im)
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            im = im.resize((im.width // 2, im.height // 2), Image.LANCZOS)
            shrunk = 1
    with open(OUT, "a") as f:
        f.write(f"{name},{s:.6f},{mx:.6f},{mn:.6f},{shrunk}\n")
    if i % 250 == 0:
        print(i, len(imgs), name, round(s, 3), flush=True)
print("detector scores written to", OUT)
