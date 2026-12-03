# How the project works

## The question

Forensic detectors such as FLAME (ICML 2026) and TruFor (CVPR 2023) judge an image by its pixels alone, and on
real platform images they are weak: FLAME averages about 0.46 pixel-F1 on editing tools it has not seen, and
recompression to the JPEG quality Reddit uses cuts both detectors sharply. A post, though, is never alone: an
account posted it, in a community, at a time, and the account has a history. We ask how much that history is
worth at the moment of posting, alone and added to the detector.

Existing social-context datasets (Fakeddit, and RIFT, which builds on it) label a post by the community it came
from, so a model can read the label from metadata. Our labels come from the image itself.

## The pipeline, step by step

Code: `collect.py` (the data), `detect.py` (the image detector), `graph.py` (histories, graph, features) and
`modeling.ipynb` (the models). Every step reads the previous step's files, writes its own under `data/`, and
skips work already done, so any step can be rerun as more data arrives. `jobs/` runs them on the cluster.

| Step | Command | What it does |
|---|---|---|
| 1 | `collect.py posts` | Every post of each community in `COMMUNITIES` for the window, from the Arctic Shift archive |
| 2 | `collect.py images` | Each distinct image once; adult posts skipped; usernames replaced by account codes |
| 3 | `collect.py embed` (GPU) | A DINOv2 vector per image and each image's closest other images |
| 4 | `collect.py pairs` | Look-alike pairs: perceptual hash (at most 10 of 64 bits differ) plus DINOv2 matches (cosine at least 0.85); meme templates dropped |
| 5 | `collect.py diff` | Lines each pair up (ORB, RANSAC) and sorts it: repost, caption, unrelated, or edit candidate (outlined in red) |
| 6 | `collect.py judge` (GPU) | Qwen3-VL-32B proposes which candidates are doctored and which side was edited |
| 7 | `collect.py review`, then `labeling/` | A person keeps, rejects or parks each pair on the swipe page |
| 8 | `collect.py fresh`, `tag` (GPU), `index` | Ordinary posts from the same communities (no memes or screenshots), then the dataset table |
| 9 | `detect.py` (GPU) | TruFor's score for every image in the table |
| 10 | `graph.py histories`, `graph`, `features`, `rift` | 180-day histories, the graph tables, the history and graph-position features, RIFT's post features |
| 11 | `modeling.ipynb` | Every model on the same grouped folds; writes `results/summary.csv` |

## The graph

The core follows RIFT (Joshi, SJSU 2025): Post, User and Subreddit nodes joined by `POSTED_BY` and `BELONGS_TO`.
We add an Image node and the links `HAS_IMAGE`, `COMMENTED_ON`, `CROSSPOSTED`, `SAME_AS` (exact repost) and
`VARIANT_OF` (one image is an edit of the other). Every link that comes from an action carries its time.

```
nodes.csv: id, type (User | Post | Subreddit | Image), subreddit, time
links.csv: src, dst, type, time
```

`VARIANT_OF` has no direction: which side is the edit is the label, and the label is never stored in the graph.
The tables load into Neo4j as they are, for looking at the graph; nothing in the pipeline needs Neo4j.

## The features (input to M1)

| Feature | Meaning |
|---|---|
| `n_posts`, `n_comments` | earlier posts and comments in the last 180 days |
| `posts_per_day`, `days_observed` | activity rate and how far back activity goes |
| `n_subreddits`, `subreddit_entropy` | how many communities, and how evenly spread |
| `share_image_posts` | share of earlier posts that were images |
| `n_prior_pool_posts` | earlier image posts inside our 15 communities |
| `prior_repost_share`, `prior_variant_share` | how often those were exact reposts, or altered versions, of pictures seen before |
| `has_history`, `history_capped` | whether there is any history, and whether it hit the 1,000-record cap |

## The 15 subreddits

| Group | Subreddits | Why |
|---|---|---|
| General photos | pics, OldSchoolCool | many reposts, so pairs are findable; old photos are often retouched |
| Viral | interestingasfuck, Damnthatsinteresting, nextfuckinglevel | high traffic, AI and altered images reported there |
| Political | PoliticalHumor, conspiracy, Conservative, PropagandaPosters | where a manipulated image matters most |
| Celebrity | Fauxmoi, popculturechat | celebrity photos are common edit targets |
| Film | shittymoviedetails, marvelstudios | posters and stills are edited and reposted constantly |
| Controls | aww, food | manipulation unlikely; a baseline |
| Added from July 2025 | mildlyinteresting, HistoryPorn, isthisAI, RealOrAI | real photos (the first two), and communities where people ask whether an image is real; chosen because the first 15 gave mostly meme edits |

The list was chosen by hand for the class run. The proposal plans 100 to 200 communities chosen by a written
rule for the paper.

## The three predictors

| Model | Sees | How |
|---|---|---|
| M0 | the image | TruFor, used as released, not retrained; score recalibrated on Reddit images (FLAME not run yet) |
| M1 | the poster's history | logistic regression (fixed in advance); trees and XGBoost as comparisons |
| M2 | both | `logit p = a * logit(p_M0) + b * logit(p_M1) + c`; stacking as an exploratory alternative |

`docs/img/fig2_models.png` draws this. `docs/proposal.md` has the full plan (sections 6 and 7), the hypotheses
H1 and H2, and every check the paper must pass.

## Where the code runs

| Step | Where | Why |
|---|---|---|
| posts, images, histories | login node | need the internet |
| pairs, diff | a CPU job (`jobs/pairs.sbatch`) | heavy, no internet needed |
| judge | an H100 job (`jobs/judge.sbatch`) | needs a GPU; the model weights are in `models/` |
| index, review, graph, features, notebook | anywhere | light |

For a long collection, `jobs/long_run.sh` downloads images while posts are still being fetched and queues the
labeling job every hour, and `jobs/pairs.sbatch` repeats pair finding as images arrive.
