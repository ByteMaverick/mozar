from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path("/data/nsf-jg/mozar")

MAPS = ROOT / "cv_work/localization"
OUT = ROOT / "cv_work/figures"

OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "results/scores.csv")
scores = pd.read_csv(MAPS / "scores.csv")

df = df.merge(scores[["img", "score"]], on="img")

for pair_id, group in df.groupby("pair_id"):

    original = group[group.label == "authentic_matched"]
    manipulated = group[group.label == "manipulated"]

    if original.empty or manipulated.empty:
        continue

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    for row, record in enumerate([
        original.iloc[0],
        manipulated.iloc[0]
    ]):

        image = Image.open(
            ROOT / "data/images" / record.img
        ).convert("RGB")

        mask = np.load(
            MAPS / f"{record.img}.npy"
        ).squeeze()

        image = image.resize(
            (mask.shape[1], mask.shape[0])
        )

        axes[row, 0].imshow(image)

        axes[row, 0].set_title(
            f"{record.label}\nScore: {record.score:.3f}"
        )

        axes[row, 1].imshow(
            mask, cmap="jet", vmin=0, vmax=1
        )

        axes[row, 1].set_title("TruFor localization")

        axes[row, 2].imshow(image)

        axes[row, 2].imshow(
            mask, cmap="jet",
            vmin=0, vmax=1,
            alpha=0.45
        )

        axes[row, 2].set_title("Heatmap overlay")

        for ax in axes[row]:
            ax.axis("off")

    fig.suptitle(f"Image manipulation pair: {pair_id}")
    fig.tight_layout()

    fig.savefig(
        OUT / f"{pair_id}.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved {pair_id}")

print("Visualization complete")
