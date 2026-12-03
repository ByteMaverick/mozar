## 10. What we did, and why: a guide for presenting the modeling half

This section explains everything that happens once the dataset exists: what goes into the models, how each one
works, how they are compared, what the results say, and what they do not say. All numbers come from the run
above. Model scores are AUROC: the chance that a randomly chosen manipulated post gets a higher score than a
randomly chosen authentic one; 0.50 is chance, 1.00 is perfect. Brackets are 95% bootstrap intervals.

### The dataset the models see

| | Posts |
|---|---|
| Manipulated: the post carries a picture a person confirmed as an edit of another picture in our collection | 99 |
| Matched original: the post carries the unedited version of such a picture | 105 |
| Ordinary: a post from the same community whose picture has no look-alike anywhere in the collection | 1,782 |
| **Total** | **1,986**, from 1,971 accounts in 19 communities |

About one post in 20 is manipulated. Ordinary posts are drawn from the same communities as the
manipulated ones (18 per manipulated post) and filtered to photographs and similar pictures, no memes or
screenshots. **Why the same communities:** otherwise a model could score well just by recognising the community,
which says nothing about the picture. That is the main weakness of earlier Reddit work (see section 6c and
`docs/rift_audit.md`).

### What the social models know about a post

Everything is computed **as of the moment the post went up**: nothing that happened afterwards is used.

1. **History, 10 numbers about the account** (`graph.py features`): how many posts and comments it made in the
   180 days before, in how many communities and how evenly spread, the share of its posts that were images, how
   long it had been active, its posting rate, and how often its earlier pictures were reposts or altered
   versions of pictures seen before.
2. **The graph** (`graph.py graph`): 604,938 nodes and 1,470,279 links. Nodes are accounts, posts, communities
   and images; links say who posted what, who commented where, which community a post belongs to, and which
   pictures are copies or variants of each other. The node and link types follow RIFT; comments, images and
   histories are our additions.
3. **Graph columns, 19 numbers about the account's place in the graph**: how many other accounts in the table
   commented in the same threads, PageRank, clustering, and a 16-number embedding that summarises which
   communities and threads it shares with others.

**Leak guards.** A post's own pair of pictures is hidden when its features are computed, no model sees image
links (only edited posts and their originals have them, so they would give the label away), and the
cross-validation folds keep every account and every picture on one side of the split.

### The models, and why each is there

| Model | What it uses | Why it is in the study |
|---|---|---|
| Image only (TruFor) | TruFor's score for the picture, used as released | The baseline: what a published forensic detector gets on these pictures |
| History | The 10 history numbers, logistic regression | Does the account's past say anything on its own? The best of four model families was logistic regression |
| Graph | The 19 graph numbers, logistic regression | Does the account's place in the network say anything on its own? |
| History + graph | Both, logistic regression | The full social-context model |
| GCN and GraphSAGE, our graph | RIFT's two graph networks with the thesis's settings, on our graph | Can a network that learns from the graph directly beat hand-made graph numbers? |
| GCN and GraphSAGE, RIFT's graph and inputs | The same networks on RIFT's own graph (posts, authors, subreddits) and RIFT's post features | Reproduces RIFT's approach on our data |
| Image + history, Image + history + graph | TruFor's score and a social model's score combined by a small logistic regression | The main question: does social context improve the detector? |
| Shuffled checks | The social columns swapped between posts of the same community | If the score survives shuffling, it was the community or model capacity, not the account |

### Results

| Model | AUROC (95% interval) |
|---|---|
| Image only (TruFor) | 0.690 (0.632 to 0.750) |
| History | 0.628 (0.576 to 0.679) |
| Graph | 0.606 (0.548 to 0.657) |
| History + graph | 0.646 (0.592 to 0.698) |
| GCN, our graph | 0.572 (0.516 to 0.631) |
| GraphSAGE, our graph | 0.559 (0.504 to 0.618) |
| GCN, RIFT's graph and inputs | 0.693 (0.639 to 0.753) |
| GraphSAGE, RIFT's graph and inputs | 0.657 (0.604 to 0.712) |
| Image + history | 0.712 (0.653 to 0.768) |
| Image + history + graph | 0.712 (0.655 to 0.767) |
| History shuffled (check) | 0.466 |
| Graph shuffled (check) | 0.424 |

### How to read them

1. **Social context alone.** History + graph reaches 0.646 (0.592 to 0.698). Shuffled within each community,
   history falls to 0.466 and the graph columns to 0.424, so the signal belongs to the account, not to the
   community.
2. **Social context with the detector.** Combining it with TruFor moves the score from 0.690 to 0.712.
   The intervals overlap, so this is a direction, not yet a proven gain.
   In the combined model the weight on the history score is 0.90 (on the log-odds scale; 0 would mean
   history adds nothing).
3. **RIFT's networks on our graph** score lower than the simple logistic regression on hand-made graph numbers.
   With about one hundred positives a network with tens of thousands of weights has little to learn from.
4. **RIFT's networks on RIFT's inputs** score higher, but those inputs include an embedding of the picture and of
   the title, so that model is reading the content of the post, not only its social context. RIFT reported about
   95% accuracy on Fakeddit, where the community largely decides the label; with negatives from the same
   communities and folds that keep accounts apart, the same approach lands far lower.

### What this does not show yet

- With about one hundred manipulated posts every interval is roughly ±0.06 wide; a gain of 0.02 cannot be told
  from noise. At about 1,500 confirmed edits the intervals shrink to about ±0.015.
- The labels come from one person; a second annotator on a sample would measure their quality.
- FLAME, the second detector, has not been run.
- Counts recorded by the archive (upvotes, comments) can be from after posting; they are only in RIFT's inputs.

### One-sentence summary

On 1,986 hand-labeled posts, the account's history and its place in the network predict manipulation better
than chance, and adding them to a forensic detector moves it in the right direction; whether the gain is real
needs the larger labeled set that the second collection is building.
