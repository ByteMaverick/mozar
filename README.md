# Beyond the Pixels

**How much does social context add to image manipulation detection at posting time?**

Team Mozar: Mohammed Ansari, Lazar Cankovic. Course project (CS176), aiming at a workshop paper.
Status on 30 November 2026: the first run (19 communities) is collected and hand-labeled; a second run (111 more communities) is downloading; the judge's prompt is being tuned against the hand labels.

## Abstract

Detectors of manipulated images look only at pixels, yet the images that matter are posted by accounts with
histories. We ask how much that history is worth at the moment a post goes up. No existing dataset pairs
verified manipulation labels with real social context, so we build one from Reddit. We find pairs of images
where one is a local edit of the other, a vision-language model proposes and a person decides which of the two is
the edit, and every post carrying the edited image becomes a positive. These posts are compared with posts
carrying the unedited original and with ordinary posts of never-before-seen images. Holding out users and
pictures, we compare two published forensic detectors (FLAME, TruFor), the poster's history alone, and both
together. This repository holds the pipeline, a data sample, the plan and the first results.

## Why

- Forensic detectors are weak on real platform images. FLAME, the strongest published localizer, averages
  0.46 pixel-F1 on editing tools it has not seen.
- A post does not arrive alone. The account has posted before, and the picture has often been on the platform
  already. None of that is used by a pixel-only detector.
- Existing datasets with social context label posts by the community they came from, so a model can read the
  label from metadata. We need labels that come from the image itself.

The full argument, related work and experiment plan are in [docs/proposal.md](docs/proposal.md).

## The pipeline

![How the dataset and the graph are built](docs/img/fig1_dataset.png)

The counts in the figure are from the first month of data. Current counts are under [Progress](#progress).

### 1. Posts and images

`collect.py posts` pages through the [Arctic Shift](https://arctic-shift.photon-reddit.com) archive for each
community and saves every post. The communities, the period and every threshold are listed at the top of
`collect.py`; [docs/communities.md](docs/communities.md) has them as a table with their sizes. There are 130:
19 chosen by hand for the first run, and 111 added after the first hand labels showed where edits are found
(political communities, country by country; film and celebrity communities; communities about hoaxes and AI
images). `collect.py images` downloads each distinct image once. Posts flagged as adult are skipped and their
images are never downloaded. About 35% of image links can no longer be downloaded when we reach them.

### 2. Finding pairs

We want two posts that carry the same picture, where one version has been altered.

1. **Look-alikes, found two ways.**
   - A 64-bit perceptual hash of every image (Zauner, 2010). Two images match if their hashes differ in at most
     10 bits. This finds re-saves and resizes of the same picture.
   - A DINOv2 vector of every image (Oquab et al., 2024). Two images match if the cosine similarity of their
     vectors is 0.85 or more. This also finds crops, screenshots and versions changed over a large area.

   A pair found by either matcher is kept once. An image that matches more than ten others by hash is a meme
   template and is dropped. The 0.85 threshold was set from the hand labels: exact reposts sit above 0.94,
   unrelated pictures below 0.32, and two thirds of the pairs a person kept are at 0.85 or above.
2. **Pixel comparison.** The second image is lined up on the first (ORB key points, Rublee et al., 2011; a
   homography fitted with RANSAC, Fischler and Bolles, 1981). Only the area both images cover is compared, so a
   crop is not counted as a change. Both are blurred slightly and subtracted, and the share of pixels that
   changed decides the kind of pair:

| Kind | Rule | What happens |
|---|---|---|
| Exact repost | under 0.5% changed | kept as a "same picture" link in the graph |
| Caption only | a wide band touching the top or bottom edge | set aside |
| Different picture | over 40% changed, or the two cannot be aligned | discarded |
| **Edit candidate** | anything else | sent to the labeling model |

No AI model is involved in this step; it is arithmetic on pixels.

### 3. Labeling: the model proposes, a person decides

Pixels tell us that two versions differ, not whether the difference is a doctored picture, nor which version is
the edit. Posting order does not settle it either: in one pair the watermarked copy was posted first.

```mermaid
flowchart LR
    P["Edit candidate: two versions and the outlined difference"] --> V["Qwen3-VL-32B, run locally, with the criteria in prompts/judge.txt"]
    V --> Q{"keep?"}
    Q -->|"yes"| R["Labeling page: a person keeps, rejects or parks each pair, and picks the edited side"]
    Q -->|"no"| S["A random 300 of these are also shown, to measure what the model misses"]
    S --> R
    R --> H["Hand labels"]
    H --> I["Dataset table: only pairs a person kept are positives"]
    H --> G["gepa_tune.py: rewrites the criteria until the model agrees with the person more often"]
    G --> V
```

**The model.** It sees the two versions and the outlined difference, never dates, usernames, titles or
communities. It answers in JSON: what differs, the kind of change (content, text, drawn marks, whole-picture
treatment, framing, a different photograph), keep or not, and which version was edited. Which version it sees
first is fixed per pair by a hash, so the edited one comes first about half the time.

**The person.** `python collect.py review` writes `data/review/`. Put that folder next to `labeling/server.py`,
run `python3 labeling/server.py`, and open the page: right arrow keeps a pair, left rejects, up parks it as a
maybe; the original is on the left and the edited version on the right. The page writes `hand_labels.csv`,
which goes into `data/labels/`.

**Tuning the criteria.** The first prompt (`prompts/judge_first.txt`) asked "is this a change to the picture's
content?" in both orders. Against 2,718 hand-labeled pairs it was far too generous: on the held-out test pairs
it kept 190 that the person rejected for every 19 it got right (precision 0.09, recall 0.50), mostly posters
with changed text, drawn circles and arrows, censor boxes, colour or sharpness changes, and screenshots.
`gepa_tune.py` uses GEPA (reflective prompt evolution; Agrawal et al., 2025) to rewrite the criteria: it runs
a candidate on a few hand-labeled pairs, shows a reflection pass the ones it got wrong with what the model said
and what the person decided, and keeps the rewrite only if it scores better. No weights are trained. The
starting point is `prompts/judge_seed.txt`; the result is `prompts/judge.txt`, and the test-set scores of the
first prompt, the seed and the tuned criteria are written to `results/judge_tuning.csv`.

`collect.py index` then builds the dataset table from the hand labels:

| Label | Meaning |
|---|---|
| `manipulated` | the post carries the edited version of a pair a person kept |
| `authentic_matched` | the post carries the unedited original of such a pair |
| `authentic_fresh` | an ordinary post from the same community whose image has no look-alike at all (three per manipulated post; memes and screenshots left out) |

### 4. Building the graph

The graph follows RIFT (Joshi, 2025), a fake-news detector for Reddit that classifies posts with a graph neural
network. [docs/rift_audit.md](docs/rift_audit.md) checks, part by part, what the thesis does and what we do.

`graph.py histories` fetches what each poster in the dataset did in the 180 days before their post.
`graph.py graph` writes two plain tables, `nodes.csv` and `links.csv`, which also load into Neo4j as they are:
Post, User and Subreddit nodes joined by `POSTED_BY` and `BELONGS_TO`, as in RIFT, plus our additions, an
Image node and the links `HAS_IMAGE`, `COMMENTED_ON`, `CROSSPOSTED`, `SAME_AS` (exact repost) and `VARIANT_OF`
(one is an edit of the other). `VARIANT_OF` has no direction: which side is the edit is the label, and the label
is never stored in the graph.

`graph.py features` then describes each poster as of the moment they posted, in one flat row per post:

| Columns | Meaning |
|---|---|
| `n_posts`, `n_comments`, `posts_per_day`, `days_observed` | how active the account was |
| `n_subreddits`, `subreddit_entropy` | how widely it spread its activity |
| `share_image_posts` | how much of its posting was images |
| `n_prior_pool_posts`, `prior_repost_share`, `prior_variant_share` | earlier image posts in our communities, and how often they were reposts or altered versions of pictures seen before |
| `g_thread_neighbours`, `g_pagerank`, `g_clustering` | read off the graph: accounts sharing a comment thread, PageRank, clustering |
| `e0` to `e15` | a 16-number embedding of where the account sits among the others (SVD of the account-by-community-and-thread matrix) |

`graph.py rift` computes RIFT's own post features (text and image embeddings, counts, flair) for the RIFT rows.

Three rules keep the label from leaking into the features:

- Only events before the post's own time are used.
- Both images of the post's own pair are hidden when its features are computed, and no model sees image links.
- Cross-validation folds keep every account and every picture on one side of the split.

### 5. Models

| Model | Sees | How |
|---|---|---|
| **M0**, image only | the image | TruFor (CVPR 2023), used as released. FLAME (ICML 2026) is planned |
| **M1**, social context only | history columns, graph columns, or both | logistic regression (also compared: decision tree, random forest, XGBoost, tuned in nested grouped folds) |
| **RIFT's networks** | our graph, or RIFT's own graph and post features | GCN and GraphSAGE with the thesis's settings |
| **M2**, both | M0 and an M1 score | `logit p = a * logit(p_M0) + b * logit(p_M1) + c`, so social context shifts the detector's odds |

The question is whether M2 beats M0, and how far M1 gets alone. Every social model is also run with its columns
shuffled within each community, so extra model capacity is not mistaken for information. Results are in
`results/summary.csv`; the notebook ends with a section that explains every step and every result.

## Repository

```
collect.py          the data: communities and settings (at the top), posts, images, pairs, pixel comparison,
                    model proposals, folder for the labeling page, dataset table
gepa_tune.py        tunes the judge's criteria against the hand labels with GEPA
graph.py            poster histories, graph tables, features, RIFT's post features
detect.py           image-only detector scores (TruFor) for the images in the dataset table
modeling.ipynb      every model, the checks, and a closing write-up of what was done and why
utils.py            data paths, archive client, image download, account codes
labeling/           the labeling page (index.html) and its small local server (server.py)
prompts/            judge_first.txt (first run), judge_seed.txt (start of tuning), judge.txt (in use)
jobs/
  collect.sh        login node: posts and images for every community
  embed.sbatch      one H100: DINOv2 vectors and nearest neighbours
  pairs.sbatch      CPU: pair finding and pixel comparison
  judge.sbatch      one H100: the model on the edit candidates, most promising first
  review.sbatch     CPU: folder for the labeling page
  tune.sbatch       one H100: GEPA, then the test-set score
  tag.sbatch        one H100: picture type of the fresh posts
  detect.sbatch     one H100: the image-only detector
  rift.sbatch       CPU: RIFT's post features
  model.sbatch      CPU: runs the notebook
  steps.sh          login node: embed, pairs, judge and review, one job at a time
  finish.sh         login node: from hand labels to results, one job at a time
docs/               proposal, design notes, bibliography, communities table, RIFT audit, figures
sample_data/        a small real slice of every file below
results/            summary tables
data/               the real data (not in git)
```

Each step reads the previous step's output and writes its own:

| Step | Command | Output under `data/` |
|---|---|---|
| 1 | `collect.py posts` | `posts/<community>_<from>_<to>.jsonl`, `posts/image_posts.csv` |
| 2 | `collect.py images` | `images/`, `images/missing.txt` |
| 3 | `collect.py embed`, then `pairs` | `pairs/embed/`, `pairs/embed_pairs.csv`, `pairs/hashes.csv`, `pairs/pairs.csv` |
| 4 | `collect.py diff` | `pairs/diff.csv`, `pairs/outline/` |
| 5 | `collect.py judge` | `labels/judge/part_<i>_of_<n>.jsonl` |
| 6 | `collect.py review`, then the labeling page | `review/`, `labels/hand_labels.csv` |
| 7 | `gepa_tune.py split`, `optimize`, `test` | `tune/`; also `prompts/judge.txt`, `results/judge_tuning.csv` |
| 8 | `collect.py fresh`, `tag`, `index` | `labels/fresh_pool.csv`, `labels/fresh_tags.csv`, `index.csv` |
| 9 | `graph.py histories` | `histories/<account code>.jsonl` |
| 10 | `graph.py graph` | `graph/nodes.csv`, `graph/links.csv` |
| 11 | `graph.py features`, `rift` | `features.csv`, `rift.csv` |
| 12 | `detect.py`, then `modeling.ipynb` | `results/m0_scores.csv`, `results/summary.csv` |

Steps 5 to 7 form a loop: after tuning, step 5 is run again with the new criteria and step 6 shows the person
only pairs not labeled yet.

**Sample data.** `sample_data/` has the same layout as `data/` and was produced by the same code: 8 posts,
the Great Wave pair, one exact-repost pair, the dataset rows, 5 short histories, and the graph and features
built from them. Usernames are removed. In the histories, post identifiers and the names of communities
outside the study are replaced by placeholders, so the sample shows the format without publishing anyone's
activity. Only the two images of the example pair are included.

## Running it

Our cluster allocation is one H100 and about three CPUs, so the jobs ask for 2 CPUs each and the scripts in
`jobs/` run them one at a time.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# needs the internet (login node); runs for days on the full list
nohup jobs/collect.sh &                # python collect.py posts images, six communities at a time

# matching, pixel comparison, the judge and the labeling folder, one job at a time
nohup jobs/steps.sh > logs/steps.log 2>&1 &
# label on the page in labeling/ and copy hand_labels.csv to data/labels/

# tune the judge's criteria against the hand labels
python gepa_tune.py split && sbatch jobs/tune.sbatch

# from hand labels to results: fresh posts, dataset table, histories, detector, graph, features, notebook
nohup jobs/finish.sh > logs/finish.log 2>&1 &
```

Every step skips work that is already done, so it can be rerun as more data arrives. Set `MOZAR_DATA` to point
the code at another data folder and `MOZAR_RESULTS` for the results; `MOZAR_DATA=sample_data` runs the CPU steps
on the sample in a few seconds.

## Progress

Snapshot of 30 November 2026.

**First run, finished** (19 communities, 1 July 2025 to 8 November 2026):

| Stage | Count |
|---|---|
| Posts | 1,255,150 |
| Image posts | 759,737 |
| Images downloaded | 490,389 |
| Look-alike pairs compared | 102,317 |
| of which exact reposts | 46,737 |
| of which edit candidates | 8,564 |
| First prompt: labeled / undecided / not an edit | 777 / 4,877 / 2,910 |
| Hand-labeled (every candidate that is not a meme) | 2,718 |
| Kept by hand / maybe / rejected | 102 (95 different images) / 44 / 2,572 |
| Dataset table from the hand labels | 95 manipulated, 100 matched originals, 285 fresh |

What the hand labels showed:

- **The first prompt was too generous.** Of the 483 non-meme pairs it had labeled, the person kept 61.
- **Edits are found in political communities.** PoliticalHumor gave 12.8 kept images per 10,000 images
  collected, shittymoviedetails 4.0 and pics 3.0; aww, food and seven other communities gave none.

**Second run, started 30 November.** 111 more communities, chosen from a size-up of 236 candidates in the
archive, about 3 million posts expected. Posts and images are downloading; pair finding, the tuned judge and a
second round of hand labels follow.

**Models: final class run, 1 December.** 1,986 hand-labeled posts from 1,971 accounts: 99 manipulated, 105 matched
originals and 1,782 ordinary posts from the same communities (about 1 in 20 manipulated). AUROC with 95% intervals:

| Model | AUROC |
|---|---|
| Image only (TruFor) | 0.690 (0.632 to 0.750) |
| History | 0.628 (0.576 to 0.679) |
| Graph | 0.606 (0.548 to 0.657) |
| History + graph | 0.646 (0.592 to 0.698) |
| GCN / GraphSAGE, our graph (RIFT's settings) | 0.572 / 0.559 |
| GCN / GraphSAGE, RIFT's graph and inputs | 0.693 / 0.657 |
| Image + history + graph | 0.712 (0.655 to 0.767) |

Social context alone is above chance and falls to chance when shuffled within communities (0.466 for history,
0.424 for the graph columns). Added to TruFor it moves the score from 0.690 to 0.712, inside the uncertainty.
RIFT's inputs score higher because they include image and title embeddings. The full table is in
`results/summary.csv`; `results/explainer.md` (also the last section of the notebook) explains every step. The
first, smaller run is in `results/2026-11-30_896posts/`.

## Ground rules

- Adult-flagged posts are skipped and their images are never downloaded.
- Usernames exist only in the raw post files on the cluster. Everything else uses a code per account.
- The real data folder is not published. What we plan to release is post identifiers, labels, edit masks,
  features and code.

## References

- Wang et al. *Order within Chaos: Capturing Intrinsic Energy Anomalies for AI-Manipulated Image Forgery
  Localization* (FLAME). ICML 2026.
- Guillaro et al. *TruFor: Leveraging All-Round Clues for Trustworthy Image Forgery Detection and
  Localization*. CVPR 2023.
- Zauner. *Implementation and Benchmarking of Perceptual Image Hash Functions*. Master's thesis, 2010.
- Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision*. TMLR 2024.
- Joshi. *RIFT - Reddit Information Falsity Tagger*. Master's project 1550, San José State University, 2025.
- Agrawal et al. *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning*. arXiv:2507.19457, 2025.
- Hamilton, Ying and Leskovec. *Inductive Representation Learning on Large Graphs* (GraphSAGE). NeurIPS 2017.

The full reference list is in [docs/bibliography.md](docs/bibliography.md).
