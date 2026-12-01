# First run: 896 posts, 30 November 2026

An earlier, smaller run, kept for reference. The final results are in the folder above.

| | Posts |
|---|---|
| Manipulated (a person confirmed the edit) | 95 |
| Matched original of such an edit | 100 |
| Ordinary post, same communities | 701 |
| **Total** | **896**, from 883 accounts; about 1 post in 9 is manipulated |

`summary.csv` has one row per model: AUROC with its 95% bootstrap interval, and average precision where the
notebook printed it. `modeling_run.ipynb` is the filled-in notebook; the example pictures it displayed are
removed, since they are Reddit users' images. Per-post scores are not published because they carry post IDs.

How this run differs from the final one:

- **Smaller dataset**, about 1 in 9 manipulated instead of 1 in 20.
- **The graph network was not yet RIFT's**: a 2-layer GCN of 32 units trained for 150 epochs, where the thesis
  uses 3 layers of 128 for 500 epochs, and no GraphSAGE.
- **RIFT's inputs were partial**: title embedding only (no body text, no cleaning), no post age, no flair.

What it showed: social context alone (history + graph) reached 0.651, falling to chance when shuffled, and
adding it to TruFor moved the score from 0.685 to 0.705, inside the uncertainty.
