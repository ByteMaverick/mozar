"""The image-only baseline: a forensic detector's score for every image in the dataset table (GPU; resumable).

    python detect.py        -> results/m0_scores.csv   (img, score, map_max, map_mean, shrunk)

The detector is TruFor (Guillaro et al., CVPR 2023), used as released and not retrained.
  score      its image-level score between 0 and 1; high means manipulated. modeling.ipynb reads this column.
  map_max    the highest value of its localization map (where in the image it thinks the edit is)
  map_mean   the mean of that map
  shrunk     1 if the image had to be halved to fit in GPU memory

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
SCORES = RESULTS / "m0_scores.csv"


def load_trufor():
    """TruFor with its released weights, on the GPU."""
    os.chdir(TRUFOR)   # TruFor reads its configuration and weights by relative path
    sys.path.insert(0, str(TRUFOR))
    from lib.config import config, update_config
    from lib.utils import get_model

    update_config(config, Namespace(experiment="trufor_ph3", gpu=0,
                                    opts=["TEST.MODEL_FILE", "pretrained_models/weights/trufor.pth.tar"]))
    checkpoint = torch.load(config.TEST.MODEL_FILE, map_location="cuda", weights_only=False)
    model = get_model(config)
    model.load_state_dict(checkpoint["state_dict"])
    return model.cuda().eval()


def score_image(model, image):
    """TruFor's image-level score, and the highest and mean values of its localization map."""
    pixels = torch.tensor(np.array(image).transpose(2, 0, 1), dtype=torch.float)[None].cuda() / 256.0
    with torch.no_grad():
        localization, confidence, detection, _ = model(pixels)
    manipulated_map = F.softmax(localization[0], dim=0)[1]   # per pixel: probability of being edited
    return torch.sigmoid(detection).item(), manipulated_map.max().item(), manipulated_map.mean().item()


def main():
    RESULTS.mkdir(exist_ok=True)
    images = sorted({row["img"] for row in read_csv(DATA / "index.csv")})
    if SCORES.exists():
        already_scored = {row["img"] for row in read_csv(SCORES)}
    else:
        already_scored = set()
        SCORES.write_text("img,score,map_max,map_mean,shrunk\n")
    model = load_trufor()

    for count, name in enumerate(images):
        if name in already_scored:
            continue
        try:
            image = Image.open(DATA / "images" / name).convert("RGB")
        except Exception as error:
            print("unreadable", name, error)
            continue
        shrunk = 0
        while True:   # a very large image is halved until it fits in GPU memory
            try:
                score, map_max, map_mean = score_image(model, image)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                image = image.resize((image.width // 2, image.height // 2), Image.LANCZOS)
                shrunk = 1
        with open(SCORES, "a") as file:
            file.write(f"{name},{score:.6f},{map_max:.6f},{map_mean:.6f},{shrunk}\n")
        if count % 250 == 0:
            print(count, len(images), name, round(score, 3), flush=True)
    print("detector scores written to", SCORES)


if __name__ == "__main__":
    main()
