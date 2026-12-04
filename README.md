# Beyond the Pixels

**How much does social context add to image manipulation detection at posting time?**

Team Mozar: Mohammed Ansari and Lazar Cankovic. Advisor: Dr. Katerina Potika. CS176 class project, San José State
University, Fall 2026.

## The question

Image forensic detectors judge a picture by its pixels alone, and they struggle on real platform images and on
small edits. A picture posted to a social network, however, comes from an account with a history and a place in a
network of other accounts. We ask whether this social context, available when the image is posted, helps tell
manipulated images apart, on its own and together with a forensic detector.

No existing dataset joins verified image edits with the accounts that posted them, so we built one from Reddit.

## Corrected results (4 December 2026)

The same 1,986 posts, rerun with the corrected protocol from the leakage fix: nine posting-time history features
(the variant column is dropped), folds that also keep related images together, calibration and fusion fitted inside
the training folds only, and a grouped paired bootstrap. Run on the SJSU HPC with one CPU.

**Strict evaluation** (`cv_work/cv_eval.py`, nested grouped cross-validation; [summary](results/strict_cv/summary.csv),
[paired bootstrap](results/strict_cv/paired_bootstrap.csv), [ROC](results/strict_cv/roc.png),
[precision-recall](results/strict_cv/pr.png)):

| Model | AUROC | AP |
|---|---|---|
| TruFor, raw | 0.696 | 0.191 |
| FLAME, raw | 0.502 | 0.049 |
| TruFor, calibrated | 0.695 | 0.157 |
| FLAME, calibrated | 0.419 | 0.041 |
| Account history | 0.587 | 0.063 |
| TruFor + history | 0.701 | 0.150 |
| FLAME + history | 0.579 | 0.059 |
| TruFor + FLAME | 0.699 | 0.170 |
| TruFor + FLAME + history | 0.706 | 0.149 |

| Adding account history to | Change in AUROC (95% interval) | Change in AP (95% interval) |
|---|---|---|
| TruFor | +0.006 (−0.006 to 0.018) | −0.006 (−0.032 to 0.022) |
| FLAME | +0.160 (0.075 to 0.242) | +0.018 (0.005 to 0.033) |
| TruFor + FLAME | +0.007 (−0.005 to 0.018) | −0.021 (−0.064 to 0.022) |

**Modeling notebook, posting-time models** ([summary](results/notebook_corrected/summary.csv),
[executed notebook](results/modeling_corrected_history_only.ipynb)): TruFor 0.696 (0.634 to 0.758), account history
0.595 (0.539 to 0.648), TruFor + history 0.707 (0.646 to 0.767).

**What changed.** Account history alone still ranks manipulated posts above chance, but more weakly than before
(0.587 to 0.595, against 0.628). Under the stricter protocol, adding it to TruFor no longer gives a gain that the
paired interval separates from zero (+0.006). FLAME stays near or below chance. The retrospective graph, GCN,
GraphSAGE and RIFT baselines are rerun separately (`results/modeling_corrected_run.ipynb`, added when that run ends).

## Historical results (class run, 1 December 2026)

**These are archived, not corrected results.** The old fusion procedure and retrospective graph features cannot support the original posting-time conclusions without rerunning the evaluation.

1,986 posts from 1,971 accounts: 99 manipulated posts confirmed by a person, 105 posts carrying the unedited
originals, and 1,782 ordinary posts from the same communities. AUROC with 95% bootstrap intervals (0.5 is chance):

| Model | What it sees | AUROC |
|---|---|---|
| TruFor (image-only baseline) | the picture's pixels | 0.690 (0.632 to 0.750) |
| RIFT GCN (social-network baseline) | RIFT's graph and post features | 0.693 (0.639 to 0.753) |
| Account history | 10 numbers about the account's previous 180 days | 0.628 (0.576 to 0.679) |
| Graph position | 19 numbers about where the account sits in the graph | 0.606 (0.548 to 0.657) |
| History + graph position | both | 0.646 (0.592 to 0.698) |
| **TruFor + history + graph position** | pixels and social context | **0.712 (0.655 to 0.767)** |

Social context alone is above chance, and it falls to chance when it is shuffled among posts of the same community
(0.466 and 0.424), so the signal belongs to the account, not the community. Adding it to TruFor raises the score
from 0.690 to 0.712; the intervals overlap, so with 99 positives this is a direction, not a proven gain. Every
model is in [results/summary.csv](results/summary.csv), and [results/explainer.md](results/explainer.md) explains
each one.

## How it works

1. **Collect** (`collect.py`). Every post of 19 Reddit communities from July 2025 to November 2026, from the
   [Arctic Shift](https://arctic-shift.photon-reddit.com) archive: 1,255,150 posts and 490,389 images. The
   communities and every setting are listed at the top of `collect.py`.
2. **Find look-alike pairs** (`collect.py`). A perceptual hash and DINOv2 vectors find versions of the same
   picture (186,027 pairs). Pixel comparison lines each pair up and sorts it into repost, caption, unrelated, or
   edit candidate (23,863).
3. **Label** (`collect.py` and `labeling/`). A vision-language model (Qwen3-VL-32B, run locally) proposes which
   candidates are doctored, and a person decides every pair on a swipe page. 2,761 pairs reviewed, 96 distinct
   edited pictures kept.
4. **Build the dataset table** (`collect.py`). Posts with a kept edit are manipulated; ordinary posts come from the
   same communities, so a model cannot score by recognising the community.
5. **Image-only baseline** (`detect.py`). TruFor's score for every image, used as released.
6. **Social context** (`graph.py`). Each account's posts and comments in the 180 days before its post, a graph of
   users, posts, communities and images (604,938 nodes, 1,470,279 links), and the features read from it.
7. **RIFT baseline** (`rift/`). RIFT's GCN and GraphSAGE networks (Joshi, 2025), on RIFT's own graph and on ours.
8. **Models** (`modeling.ipynb`). Primary models use nested grouped evaluation. Global graph and RIFT baselines are included by default as retrospective comparisons.

## Repository

```
collect.py          the data: communities and settings (at the top), posts, images, pairs, pixel comparison,
                    model proposals, the labeling folder, and the dataset table
detect.py           the image-only baseline: TruFor's score for every image in the table
graph.py            account histories, the graph tables, the features, and RIFT's post features
modeling.ipynb      every model, the checks, and a closing write-up of what was done and why
utils.py            data folders, the archive client, image download, account codes, file helpers
rift/
  models.py         RIFT's GCN and GraphSAGE, adapted to our data (AI-assisted; see the note at the top)
  original/         RIFT's original code, unchanged (git submodule of github.com/Parth-Joshi-6669/RIFT)
labeling/           the swipe page for hand labels (index.html) and its small local server (server.py)
prompts/            judge.txt (the criteria in use) and judge_first.txt (our first prompt, for comparison)
jobs/               the cluster jobs (Slurm) and the scripts that run them one at a time
docs/               communities.md (every community and its size), rift_audit.md (our code against RIFT's thesis)
sample_data/        a small, scrubbed slice of every data file, in the same layout as data/
results/            the final scores, the executed notebook, and the first (896-post) run
```

## Running it

```bash
git clone --recurse-submodules https://github.com/ByteMaverick/mozar.git && cd mozar
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# Try the CPU steps on a copy of the sample data (a few seconds):
cp -r sample_data /tmp/mozar_sample
MOZAR_DATA=/tmp/mozar_sample .venv/bin/python collect.py pairs diff index
MOZAR_DATA=/tmp/mozar_sample .venv/bin/python graph.py graph features
```

Each step reads the previous step's files under `data/`, writes its own, and skips work already done, so any step
can be rerun as more data arrives. `MOZAR_DATA` points the code at another data folder.

**On the cluster.** All runs were done on the SJSU College of Engineering HPC (Slurm), within our allocation of one
H100 GPU and at most three CPUs: every job asks for 2 CPUs, and the scripts in `jobs/` submit one job at a time.

| Script | Where | What it runs |
|---|---|---|
| `jobs/collect.sh` | login node (needs the internet) | `collect.py posts images` for every community |
| `jobs/steps.sh` | login node | `embed` (H100), `pairs diff` (CPU), `judge` (H100), `review` (CPU) |
| `jobs/finish.sh` | login node | `fresh`, `tag` (H100), `index`, `graph.py histories`, `detect.py` (H100), `graph.py rift`, `graph.py graph features`, then the notebook |

The GPU nodes have no internet, so model weights (DINOv2, Qwen3-VL-32B, BERT, CLIP) are copied to `models/` once,
and TruFor is cloned into `tools/TruFor` as `detect.py` describes.

## Corrected evaluation (existing HPC data)

Keep the original collection, detector and Slurm scripts. Work in a separate clone or branch; do not overwrite a teammate's working files. The original `jobs/finish.sh` is a legacy full-run workflow; for the corrected evaluation use the explicit steps below. All paths are relative to the repository root unless stated otherwise.

1. Confirm `data/index.csv` is the full labeled cohort, `data/posts/image_posts.csv`, `data/histories/` and `data/pairs/diff.csv` exist, and account history caches cover the target windows. Regenerate affected features (not raw detector scores):

   ```bash
   .venv/bin/python graph.py features
   ```

   The strict history model uses nine columns: seven basic history measures, prior pool post count and exact-image prior repost share. The legacy variant column is zero and excluded. Global graph columns are retained for the original baseline comparisons. Check history archive caps, stale histories and coverage before interpreting results.

2. Reuse existing raw image scores if coverage, checkpoint and preprocessing are unchanged. TruFor scores are `results/m0_scores.csv`; FLAME scores are `cv_work/results/flame_scores.csv`. If missing, follow `detect.py` and `cv_work/README.md`, inspect the existing Slurm scripts for HPC paths and environments, and submit the appropriate detector job. FLAME requires its separately installed upstream checkout, checkpoint and Conda environment; use the saved version, patch and requirements in `cv_work/`.

3. Run the primary nine-model evaluation on CPU (or omit `--flame` for TruFor only):

   ```bash
   .venv/bin/python -u cv_work/cv_eval.py \
     --features data/features.csv \
     --pairs data/pairs/diff.csv \
     --trufor results/m0_scores.csv \
     --flame cv_work/results/flame_scores.csv \
     --out results/strict_cv --bootstrap 1000
   ```

   Missing scores fail by default. The evaluator groups account, image, matched pair and known related-image links before splitting; it fits calibration and fusion inside the training folds and resamples connected groups for paired bootstrap. If there are insufficient independent positive groups, stop rather than weaken grouping. The outputs are `summary.csv`, `predictions.csv`, `paired_bootstrap.csv`, `roc.png` and `pr.png` under `results/strict_cv/`. These are the primary results; old aggregate CSVs and `cv_work/README.md` describe the historical run. Do not use `mozar_finalize.py` unchanged for the new output directory (it targets the old run).

4. Run the modeling notebook for the original history, graph, GCN, GraphSAGE and RIFT baseline comparisons, with corrected splitting, score validation, and nested history fusion. If graph tables or RIFT features are missing, generate them first using the existing commands (RIFT extraction requires its original dependencies and images):

   ```bash
   .venv/bin/python graph.py graph features
   .venv/bin/python graph.py rift
   ```

   Then execute the notebook:

   ```bash
   .venv/bin/python -m jupyter nbconvert --to notebook --execute modeling.ipynb \
     --output modeling_corrected_run.ipynb --output-dir results --ExecutePreprocessor.timeout=-1
   ```

   It keeps the original history model comparisons and writes `results/notebook_corrected/`. These models have different tuning from `cv_eval.py`; do not mix their scores in one paired comparison. `RUN_RETROSPECTIVE = True` by default: graph position, history + graph, GCN and GraphSAGE on our graph, and GCN and GraphSAGE on RIFT inputs are retained as baseline comparisons when required artifacts and adequate groups are available. Set it to `False` for a history-only notebook run. These baselines use retrospective information and are not strict posting-time predictors. Graph/GNN late-fusion results from the original protocol remain historical; they are not regenerated by the corrected notebook because the original fusion procedure can leak labels. The primary nested fusion results use detector scores and account history. The tiny sample cannot validate nested CV.

5. Review full-data results, update the paper and aggregate tables, and keep per-post predictions and raw data private. No corrected full-cohort metrics have been established by the source-only audit.

## Data and privacy

- Posts flagged as adult are skipped and their images are never downloaded.
- Usernames exist only in the raw post files on the cluster. Everything else uses a salted code per account.
- The real data is not in this repository. `sample_data/` shows the format: usernames are removed, and in the
  histories, post identifiers and communities outside the study are replaced by placeholders.

## Use of AI

AI tools were used in this project, and we disclose how:

- **Labeling.** A vision-language model (Qwen3-VL-32B, run locally) proposes edit candidates. It never decides a
  label: a person reviewed every pair, and only pairs a person kept are positives.
- **Code.** The development of the code was AI-assisted (Claude, an AI coding assistant), including the cluster job
  scripts. The RIFT baseline in `rift/models.py` was adapted from RIFT's code and thesis with Claude's help, and
  is marked as such in the file.
- **Running the jobs.** Claude was also used to help run and monitor the jobs on the cluster.

The original project was reviewed by the team. The corrected evaluation requires full-data validation by both authors.

## References

- Guillaro et al. *TruFor: Leveraging All-Round Clues for Trustworthy Image Forgery Detection and Localization*. CVPR 2023.
- Joshi. *RIFT - Reddit Information Falsity Tagger*. Master's project 1550, San José State University, 2025.
- Kipf and Welling. *Semi-Supervised Classification with Graph Convolutional Networks*. ICLR 2017.
- Hamilton, Ying and Leskovec. *Inductive Representation Learning on Large Graphs* (GraphSAGE). NeurIPS 2017.
- Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision*. TMLR 2024.
- Zauner. *Implementation and Benchmarking of Perceptual Image Hash Functions*. Master's thesis, 2010.
- Rublee et al. *ORB: An Efficient Alternative to SIFT or SURF*. ICCV 2011.
- Fischler and Bolles. *Random Sample Consensus*. Communications of the ACM, 1981.
- Wang et al. *Order within Chaos: Capturing Intrinsic Energy Anomalies for AI-Manipulated Image Forgery
  Localization* (FLAME). ICML 2026.
