"""
Resumable FLAME image manipulation detection pipeline.

Uses the official FLAME model and preprocessing.
Loads the model once and scores unique Reddit images.
"""

import argparse
import csv
import hashlib
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "cv_work"

FLAME_REPO = WORK / "FLAME"
FLAME_DIR = FLAME_REPO / "FLAME"

# Resolve FLAME's own model and utility modules.
sys.path.insert(0, str(FLAME_DIR))
os.chdir(FLAME_REPO)

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import torch
from PIL import Image

from test import (
    load_model_config,
    load_and_initialize_model,
    load_sample_from_dataset,
)

CHECKPOINT = (
    FLAME_DIR / "checkpoints/flame_g2_ladmulti_sam2.pth"
)

CONFIG = FLAME_DIR / "checkpoints/model_params.json"

SAM_CHECKPOINT = (
    FLAME_DIR / "sam2configs/sam2.1_hiera_base_plus.pt"
)

EXPECTED_SHA256 = (
    "9b6c67e3c35f647a3c9207275b1f1406c"
    "36780a2a3e0ee6b0f696d82161991bb"
)

SCORES = WORK / "results/flame_scores.csv"
MAPS = WORK / "flame_localization"
ERRORS = WORK / "results/flame_errors.csv"


def sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def validate_checkpoints():

    for path in [CHECKPOINT, CONFIG, SAM_CHECKPOINT]:
        if not path.is_file():
            raise FileNotFoundError(path)

    actual = sha256(CHECKPOINT)

    print("FLAME SHA256:", actual)

    if actual != EXPECTED_SHA256:
        raise RuntimeError("FLAME checkpoint checksum mismatch")

    print("FLAME checkpoint validation PASSED")
    print("SAM2 SHA256:", sha256(SAM_CHECKPOINT))


def score_image(model, config, image_path, device):

    data_config = config["data_config"]
    model_config = config["model_config"]
    training_config = config["training_config"]

    # Reproducible preprocessing for each image.
    seed = int(
        hashlib.sha256(image_path.name.encode()).hexdigest()[:8],
        16
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    orig, streams, _, _, _, _, _ = load_sample_from_dataset(
        image_path=str(image_path),
        mask_path=None,
        source_path=None,
        img_size=training_config.get("img_size", 512),
        perturbation_type=data_config.get(
            "perturbation_type", "none"
        ),
        perturbation_intensity=data_config.get(
            "perturbation_intensity", 0.5
        ),
        contrastive_blur=model_config.get(
            "contrastive_blur", False
        ),
    )

    orig = orig.unsqueeze(0).to(device)

    streams = [
        stream.unsqueeze(0).to(device)
        for stream in streams
    ]

    with torch.inference_mode():

        with torch.amp.autocast(
            device_type=device.type,
            enabled=device.type == "cuda"
        ):

            logits, extras = model(
                orig,
                streams,
                output_extras=True
            )

        detection_logit = extras.get("detection_logit")

        if detection_logit is None:
            raise RuntimeError(
                "FLAME detection head is unavailable"
            )

        score = torch.sigmoid(
            detection_logit.float()
        ).item()

        mask = torch.sigmoid(
            logits.float()
        )[0, 0].cpu().numpy()

    if not np.isfinite(score) or not np.isfinite(mask).all():
        raise RuntimeError("Non-finite model output")

    return score, mask


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--limit", type=int, default=0)

    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"]
    )

    args = parser.parse_args()

    SCORES.parent.mkdir(parents=True, exist_ok=True)
    MAPS.mkdir(parents=True, exist_ok=True)

    validate_checkpoints()

    device = torch.device(args.device)

    if device.type == "cuda":
        # Fail immediately if GPU access is broken.
        torch.zeros(1, device=device)
        print("GPU:", torch.cuda.get_device_name(0))

    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)

    config = load_model_config(str(CONFIG))

    print("Loading FLAME model...")

    model = load_and_initialize_model(
        config,
        str(CHECKPOINT),
        device
    )

    model.eval()

    df = pd.read_csv(ROOT / "results/scores.csv")

    # Save localization maps for the same 20 TruFor images.
    map_images = set(
        pd.read_csv(
            WORK / "localization/scores.csv"
        )["img"]
    )

    all_images = df["img"].dropna().unique().tolist()

    # Prioritize comparison images before the full dataset.
    images = (
        sorted(map_images)
        + [img for img in all_images if img not in map_images]
    )

    completed = set()

    if SCORES.exists() and SCORES.stat().st_size > 0:
        completed = set(pd.read_csv(SCORES)["img"])

    pending = [img for img in images if img not in completed]

    if args.limit > 0:
        pending = pending[:args.limit]

    print("Total unique images:", len(images))
    print("Already scored:", len(completed))
    print("Images to process:", len(pending))

    fields = [
        "img",
        "score",
        "map_max",
        "map_mean",
        "latency_sec"
    ]

    new_file = not SCORES.exists() or SCORES.stat().st_size == 0

    success = 0
    failures = 0
    start = time.perf_counter()

    with open(SCORES, "a", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=fields)

        if new_file:
            writer.writeheader()
            f.flush()

        for i, img in enumerate(pending, start=1):

            image_path = ROOT / "data/images" / img

            try:

                t0 = time.perf_counter()

                score, mask = score_image(
                    model,
                    config,
                    image_path,
                    device
                )

                elapsed = time.perf_counter() - t0

                if img in map_images:

                    np.save(
                        MAPS / f"{img}.npy",
                        mask
                    )

                    Image.fromarray(
                        (mask * 255).clip(0, 255).astype(
                            np.uint8
                        )
                    ).save(MAPS / f"{img}.png")

                writer.writerow({
                    "img": img,
                    "score": score,
                    "map_max": float(mask.max()),
                    "map_mean": float(mask.mean()),
                    "latency_sec": elapsed,
                })

                # Preserve results if the Slurm job stops.
                f.flush()

                success += 1

                if i <= 5 or i % 25 == 0:
                    print(
                        f"[{i}/{len(pending)}] "
                        f"{img} score={score:.4f} "
                        f"time={elapsed:.3f}s",
                        flush=True
                    )

            except Exception as exc:

                failures += 1

                print(f"ERROR {img}: {exc}", flush=True)

                with open(ERRORS, "a", newline="") as ef:
                    csv.writer(ef).writerow([
                        img,
                        type(exc).__name__,
                        str(exc)
                    ])

                if device.type == "cuda":
                    torch.cuda.empty_cache()

                # Stop early if the initial integration is broken.
                if success == 0 and failures >= 3:
                    raise RuntimeError(
                        "First three inference attempts failed"
                    ) from exc

    print("Successful:", success)
    print("Failed:", failures)
    print("Total elapsed:", time.perf_counter() - start)
    print("Scores saved to:", SCORES)

    if pending and success == 0:
        raise RuntimeError("No images successfully scored")


if __name__ == "__main__":
    main()
