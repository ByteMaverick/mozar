# How closely we follow RIFT

RIFT (Parth Joshi, *RIFT - Reddit Information Falsity Tagger*, master's project 1550, San José State University,
2025) is a fake-news detector for Reddit: it builds a graph of posts, users and subreddits and classifies each post
with a graph neural network. Our social-context models follow its approach. This page checks, part by part, what
the thesis does and what our code does. Chapter numbers refer to the thesis.

His code is public (https://github.com/Parth-Joshi-6669/RIFT) and is included unchanged in `rift/original/`. It
cannot be imported as a module: each script connects to a Neo4j database and starts training as soon as it is
loaded. Our version of his two networks is `rift/models.py`, adapted with AI assistance and marked as such.

## Summary

| Part | Follows RIFT? | Why it differs where it does |
|---|---|---|
| Data and labels (ch. 4) | No, on purpose | Our question needs labels that come from the image, not from the community |
| Graph (ch. 5) | Yes, for the core | We add comment links, image nodes and account histories, which RIFT lists as future work |
| Post features (ch. 4.6, 6.1) | Mostly | Author karma is not in the archive's records; embeddings are reduced in size |
| Models (ch. 6) | Yes | The thesis's GCN and GraphSAGE settings; the loss weights the classes |
| Evaluation (ch. 6.5, 7) | No, on purpose | Folds keep accounts and pictures apart, so a model cannot recognise them |

## Data and labels

| | RIFT | Ours |
|---|---|---|
| Source | Fakeddit, a public dataset of Reddit posts, enriched through the Reddit API (PRAW) | Every post of 68 communities from the Arctic Shift archive of Reddit |
| Size | About 400,000 posts, 240,000 users, 30 subreddits | The class dataset: see `results/summary.csv` |
| Positive | "Fake": satire, misleading, partly fake and similar Fakeddit categories | A post carrying a picture that a person confirmed as an edit of another picture in the collection |
| How the label is made | Given by Fakeddit's creators | A vision-language model proposes edit pairs; a person decides every one on the labeling page |
| Negatives | Fakeddit's "real" posts, from other subreddits | Ordinary posts from the same communities as the positives, whose picture has no look-alike anywhere in the collection, plus the unedited originals |

Fakeddit assigns its labels by subreddit, so in RIFT the community a post comes from goes a long way towards its
label. We draw negatives from the same communities so that the community says nothing about the label.

## Graph

| | RIFT | Ours (`graph.py graph`) |
|---|---|---|
| Nodes | Post, User, Subreddit | Post, User, Subreddit, and Image |
| Links | POSTED_BY, BELONGS_TO | POSTED_BY, BELONGS_TO, and COMMENTED_ON, HAS_IMAGE, CROSSPOSTED, SAME_AS, VARIANT_OF |
| Which posts | Only the labeled posts | The labeled posts and everything their accounts posted or commented on in the 180 days before |
| Storage | Neo4j, exported to PyTorch Geometric | Two CSV tables that load into Neo4j as they are, read straight into PyTorch |

RIFT's limitations section names comments and image nodes as next steps; those are our additions. The notebook
runs RIFT's networks on both graphs: RIFT's own (labeled posts, authors, subreddits, two link types) and ours
(without image nodes, whose links would give the label away).

## Post features

| RIFT's feature | Ours (`graph.py rift`) |
|---|---|
| BERT embedding of the cleaned title and body text | The same; cleaning is lowercase, links and punctuation removed, common words dropped. RIFT also lemmatizes, which we skip |
| CLIP embedding of the image | The same |
| Title-to-image cosine similarity (CLIP) | The same |
| Upvotes, score, comment count | The same, as the archive recorded them |
| Post age | Hours between posting and the archive's record of the post |
| Title length | The same |
| Post flair, user flair (index-encoded) | The same |
| Author karma | **Missing**: the archive does not record it |
| Encoded author and subreddit IDs | The same |

Each embedding is reduced to 16 numbers by PCA, because we have about two thousand posts where RIFT had 400,000;
768 numbers per post would swamp a model trained on so few.

## Models

| | RIFT | Ours (`rift/models.py`) |
|---|---|---|
| GCN | 3 layers of 128, ReLU, dropout 0.3, 500 epochs | The same, read as three layers in total (see the last section) |
| GraphSAGE | 3 layers of 64, mean aggregation, batch norm, dropout 0.3, 1,000 epochs, neighbour sampling | The same, read as three layers in total, over all neighbours (the graph is small enough not to need sampling) |
| Loss and optimiser | Cross-entropy, Adam, learning rate lowered when validation F1 plateaus, gradient clipping at 5 | The same, with class weights in the loss because about one post in twenty is positive |
| Learning rate | Not stated | 0.01 |
| Checkpoint | Best by validation F1 | The same |

## Evaluation

| | RIFT | Ours |
|---|---|---|
| Split | Train, validation and test sets; how they were drawn is not stated | 5 folds; posts by one account, and posts of one picture, are always on the same side |
| Score | Accuracy, precision, recall, F1, ROC-AUC | AUROC with a 95% bootstrap interval, and average precision |
| Reported | GCN 95.26% accuracy, GraphSAGE 96.39% | `results/summary.csv` |

The scores are not comparable with RIFT's: the labels, the negatives and the split all differ, by design.

## His released code against his thesis

Where the two differ, we follow the thesis, because it is the documented method. One row is a reading of the
thesis rather than a choice: the layer count, which the released code suggests means three hidden layers.

| | Thesis | Released code (`rift/original/Code/gnn_train_*.py`) | Ours |
|---|---|---|---|
| GCN layers | "3 layers of 128" | 4 convolutions (3 of 128 and an output layer) | 3 in total (2 of 128 and an output layer): we read the thesis as three layers in total |
| GraphSAGE layers | "3 layers of 64", batch norm | 4 convolutions (3 of 64 and an output layer), batch norm | 3 in total (2 of 64 and an output layer), batch norm |
| Post features | BERT text, CLIP image, title-image similarity, counts, flair, encoded IDs | four numbers: upvotes, encoded author, encoded subreddit, title-image similarity | as in the thesis |
| Epochs | GCN 500, GraphSAGE 1,000 | 1,000 for both | as in the thesis |
| Learning rate | not stated | 0.005, weight decay 0.0001 | 0.01 |
| Learning-rate schedule | lowered when validation F1 plateaus | lowered when the training loss plateaus | as in the thesis |
| Checkpoint | best by validation F1 | the last epoch | as in the thesis |
| Split | not stated | a random 80/20 split of the posts | 5 grouped folds |

