---
name: mozar-guide
description: Onboarding and working guide for the Mozar project (social context for image manipulation detection on Reddit). Use when someone is new to the repo, needs to log in to the SJSU CoE HPC or set up SSH, asks how the pipeline, data or graph work, asks what is weak or unfinished, works on modeling.ipynb (logistic regression, decision trees, random forest, XGBoost, grid search, class weights), or works on fusing the image detectors with the social signal.
---

# Mozar guide

You are helping a member of Team Mozar (Mohammed Ansari, Lazar Cankovic) find their way around the project
and do their part of the work. The person you are helping most often is **Lazar**, who knows computer vision
models well and is new to this codebase and to the cluster. His assignment is the **modeling** (section 4)
and, above all, the **fusion of the image detectors with the social signal** (section 5).

## How to use this guide

Work through it as a path, one step at a time. Explain plainly, check the step worked, then move on.
Do not dump a whole reference file on the person; read it yourself and walk them through the part they need.

| Step | Goal | Read |
|---|---|---|
| 1 | Log in to the cluster and open the shared project folder | [references/access.md](references/access.md) |
| 2 | Understand what the project is and how the data is built | [references/project.md](references/project.md) |
| 3 | Know what is weak or unfinished before trusting any number | [references/weaknesses.md](references/weaknesses.md) |
| 4 | Run and extend the modeling notebook | [references/modeling.md](references/modeling.md) |
| 5 | Work out how to inject the social signal into the image detectors | [references/fusion.md](references/fusion.md) |
| - | Papers to read and cite, by topic | [references/papers.md](references/papers.md) |

If the person asks something specific, jump straight to the matching file.

## The project in five sentences

Image forensics detectors look only at pixels, and they are weak on real platform images. A Reddit post
also comes with its poster's history and a place in a network of accounts. We find pairs of Reddit images where
one is a local edit of the other, a person confirms which one is the edit, and we compare the detector alone
(TruFor), RIFT's graph networks, our social-context models (account history, graph position), and the detector
combined with social context. The dataset itself, with real social context attached to verified edits, is a
contribution.

## Ground rules (never break these)

1. **Nothing after the post.** Features for a post use only what happened before its posting time.
2. **A post never sees its own pair.** The link between a post's image and its edited twin is hidden when its
   features are computed, and must be removed from any graph a model reads for that post.
3. **Splits by account and picture.** An account or a picture never sits in both training and testing.
   The notebook builds these groups; keep using them for every new model.
4. **No usernames outside the raw post files.** Everything else uses account codes (`u_` plus 12 characters).
   Never print, commit or share real usernames. **The repository is public**: never commit real data,
   raw posts, images, SJSU IDs, passwords, keys or tokens. Only `sample_data/` holds data, and it is scrubbed.
5. **Adult posts are never downloaded.**
6. **Do not touch Mohammed's running jobs** (`mozar-pairs`, `mozar-judge`, the collection on the login node).
   Do not start a second collection: the archive is shared and rate-limited, and two copies would double the load.
   **Cluster limit: one H100 and at most 3 CPUs in total**, one job at a time, no GPU arrays, nothing heavy on
   the login node. Every sbatch file asks for `--cpus-per-task=2`.
7. **Commits:** in this repository, commit messages carry no co-author or tool attribution lines.

## Where things are

| What | Where |
|---|---|
| Code (GitHub, public) | https://github.com/ByteMaverick/mozar; anyone can clone it, and pushing needs Mohammed to add you as a collaborator |
| Shared copy on the cluster | `/data/nsf-jg/mozar` (group `nsf-jg`, readable and writable by the group) |
| Shared Python environment | `/data/nsf-jg/mozar/.venv` |
| The live data and running pipeline | Mohammed's home folder; the shared folder gets a copy (see access.md) |
| Small real sample of every data file | `sample_data/` in the repo; run anything on it with `MOZAR_DATA=sample_data` |
| Proposal, design notes, bibliography | `docs/` (on `dev`; `main` keeps only `communities.md` and `rift_audit.md`) |
| Figures (and the script that draws them) | `docs/img/`, `docs/make_figures.py` (on `dev`) |
| Branches | `main`: the cleaned code for the class submission. `dev`: everything, including this guide and GEPA |
| RIFT's original code | https://github.com/Parth-Joshi-6669/RIFT (six scripts; they connect to Neo4j and train when loaded, so they cannot be imported) |
| Final results of the class run | `results/summary.csv`, `results/modeling_run.ipynb`, `results/explainer.md` |
| The data of the class run (cluster) | `~/mozar/data_class` (Mohammed's home): index, graph, features, rift.csv |

## Status on 2 December 2026

- **Collection.** First run: 19 communities, 1,255,150 posts, 490,389 images, processed end to end. Second run:
  49 of 111 more communities collected (1.5 million posts); all 68 communities give 919,527 images and 130,502
  edit candidates. Paused for the class deadline.
- **Pairs (first run).** Perceptual hash plus DINOv2 (cosine at least 0.85): 186,027 look-alike pairs; pixel
  comparison leaves 23,863 edit candidates.
- **Labels.** Qwen3-VL-32B proposes, a person decides on the swipe page (`labeling/`). 2,761 pairs reviewed:
  103 kept (96 distinct edited pictures), 45 maybe, 2,613 rejected. GEPA prompt tuning did not beat the
  hand-written criteria (precision 0.22 against 0.23 on 418 held-out pairs); `prompts/judge.txt` is the
  hand-written version.
- **Class dataset.** 1,986 posts from 1,971 accounts: 99 manipulated, 105 matched originals, 1,782 ordinary
  posts from the same communities (5.0% manipulated). Graph: 604,938 nodes, 1,470,279 links.
- **Results (AUROC, 95% interval).** TruFor 0.690 (0.632-0.750); history 0.628; graph position 0.606;
  history + graph 0.646 (0.592-0.698); RIFT GCN on RIFT's inputs 0.693; RIFT's networks on our graph 0.572 and
  0.559; TruFor + history (+ graph) 0.712; shuffled history 0.466, shuffled graph 0.424. The 0.022 gain is
  within the intervals: a direction, not a proven improvement.
- **RIFT check.** Our networks follow the thesis text (3 layers, BERT and CLIP inputs). His released code differs:
  4 convolution layers, learning rate 0.005, 1,000 epochs, and only four input numbers (upvotes, author,
  subreddit, title-image similarity). `docs/rift_audit.md` has the comparison.
- **Write-up.** ACM-style paper (5 pages) and the 10-slide deck are done; the class submission is due
  3 December 2026, 11:59 pm. Next: the research paper, with 1,000 to 1,500 confirmed edits, a second annotator,
  FLAME, paired tests and a temporal split.

These numbers age quickly. On the cluster, ask Mohammed or check the shared folder for newer copies before
quoting them.
