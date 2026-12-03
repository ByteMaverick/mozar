"""RIFT's two graph networks (GCN and GraphSAGE), adapted to our data. Used by modeling.ipynb as the RIFT baseline.

Source. RIFT - Reddit Information Falsity Tagger, Parth Joshi, master's project 1550, San Jose State University,
2025. His code is included unchanged as a git submodule in rift/original/ (https://github.com/Parth-Joshi-6669/RIFT).

AI-ASSISTED CODE. His scripts cannot be imported as a module: each one connects to a Neo4j database and starts
training as soon as it is loaded. We therefore used Claude (an AI coding assistant) to read his code and thesis
and to adapt the two networks to our setting. This file is that adaptation. It was reviewed by Mohammed Ansari, and
its results were checked by Mohammed Ansari and Lazar Cankovic.

What follows his thesis (chapter 6), and what we changed:
  GCN         3 layers (two of 128 and an output layer), ReLU, dropout 0.3, 500 epochs
  GraphSAGE   3 layers (two of 64 and an output layer), mean of neighbours, batch norm, dropout 0.3, 1,000 epochs;
              all neighbours are used, because the graph is small enough
              (The thesis says "3 layers of 128" and "3 layers of 64". We read that as three layers in total; his
              released code has three hidden layers plus an output layer.)
  training    cross-entropy, Adam, learning rate lowered when validation F1   (as in the thesis; we add class
              stops improving, gradient clipping at 5, best checkpoint by      weights, because only about one
              validation F1                                                    post in twenty is manipulated)
  learning    0.01 (the thesis does not give one)
  rate
  splits      our 5 grouped folds, the same as every other model; validation is a grouped fifth of each training part
Where his released code differs from his thesis, we followed the thesis: the code uses 4 convolution layers, a
learning rate of 0.005, 1,000 epochs for both networks, and only four input numbers per post (upvotes, author,
subreddit, title-image similarity). docs/rift_audit.md compares the two part by part.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

LEARNING_RATE = 0.01
CHECK_EVERY = 10   # epochs between two checks of the validation F1


def normalized_adjacency(edges, node_count, kind):
    """The graph as a sparse matrix that averages over neighbours.

    GCN: symmetric normalization, with a self link on every node. GraphSAGE: plain mean over neighbours, no self link.
    `edges` is a 2 x links array of node numbers; every link is used in both directions.
    """
    both_directions = np.c_[edges, edges[::-1]]
    if kind == "gcn":
        self_links = np.tile(np.arange(node_count), (2, 1))
        both_directions = np.c_[both_directions, self_links]
        degree = np.bincount(both_directions[0], minlength=node_count).astype(float)
        weights = 1 / np.sqrt(degree[both_directions[0]] * degree[both_directions[1]])
    else:
        degree = np.bincount(both_directions[0], minlength=node_count).astype(float)
        weights = 1 / np.maximum(degree[both_directions[0]], 1)
    return torch.sparse_coo_tensor(torch.tensor(both_directions), torch.tensor(weights, dtype=torch.float32),
                                   (node_count, node_count), check_invariants=False).coalesce()


class GCN(torch.nn.Module):
    """Each layer: transform every node's numbers, then average them over the node and its neighbours."""

    def __init__(self, input_size, hidden=128, layers=3, dropout=0.3):
        super().__init__()
        sizes = [input_size] + [hidden] * (layers - 1) + [2]
        self.layers = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        self.dropout = dropout

    def forward(self, adjacency, x):
        for number, layer in enumerate(self.layers):
            x = torch.sparse.mm(adjacency, layer(x))
            if number < len(self.layers) - 1:   # no activation after the last layer
                x = torch.nn.functional.dropout(torch.relu(x), self.dropout, self.training)
        return x


class GraphSAGE(torch.nn.Module):
    """Each layer: the node's own numbers and the mean of its neighbours' numbers, each transformed, then added."""

    def __init__(self, input_size, hidden=64, layers=3, dropout=0.3):
        super().__init__()
        sizes = [input_size] + [hidden] * (layers - 1) + [2]
        self.own = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        self.neighbours = torch.nn.ModuleList(torch.nn.Linear(a, b, bias=False) for a, b in zip(sizes, sizes[1:]))
        self.batch_norms = torch.nn.ModuleList(torch.nn.BatchNorm1d(b) for b in sizes[1:-1])
        self.dropout = dropout

    def forward(self, adjacency, x):
        for number in range(len(self.own)):
            x = self.own[number](x) + self.neighbours[number](torch.sparse.mm(adjacency, x))
            if number < len(self.own) - 1:
                x = torch.nn.functional.dropout(torch.relu(self.batch_norms[number](x)), self.dropout, self.training)
        return x


SETTINGS = {"gcn": {"network": GCN, "epochs": 500}, "sage": {"network": GraphSAGE, "epochs": 1000}}


def train_and_score(kind, node_features, edges, post_nodes, y, groups, splits, seed=0):
    """Out-of-fold probabilities that each post is manipulated, from RIFT's network `kind` ('gcn' or 'sage').

    node_features   one row of numbers per node
    edges           2 x links array of node numbers
    post_nodes      the node number of each post, in the order of y
    y, groups       each post's label (1 = manipulated) and its group (account or picture), for the splits
    splits          the (train, test) folds over posts, the same ones every other model uses
    Within each training part, a grouped fifth is held out to pick the epoch with the best F1.
    """
    node_count = len(node_features)
    features = np.asarray(node_features, dtype=np.float32)
    features = (features - features.mean(0)) / (features.std(0) + 1e-6)   # each column to mean 0, spread 1
    x = torch.tensor(features)
    adjacency = normalized_adjacency(edges, node_count, kind)
    post_nodes = torch.tensor(np.asarray(post_nodes))
    scores = np.zeros(len(y))

    for train, test in splits:
        fit, validation = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(train, y[train], groups[train]))
        fit, validation = train[fit], train[validation]
        torch.manual_seed(seed)
        model = SETTINGS[kind]["network"](features.shape[1])
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
        # Class weights: an error on a manipulated post costs as much in total as all errors on authentic posts.
        class_weights = torch.tensor([1.0, float((1 - y[fit]).sum() / max(y[fit].sum(), 1))])
        fit_labels = torch.tensor(y[fit])

        best_f1, best_state = -1.0, None
        for epoch in range(1, SETTINGS[kind]["epochs"] + 1):
            model.train()
            optimizer.zero_grad()
            outputs = model(adjacency, x)[post_nodes[fit]]
            loss = torch.nn.functional.cross_entropy(outputs, fit_labels, weight=class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            if epoch % CHECK_EVERY == 0:
                model.eval()
                with torch.no_grad():
                    predicted = model(adjacency, x)[post_nodes[validation]].argmax(1).numpy()
                f1 = f1_score(y[validation], predicted, zero_division=0)
                scheduler.step(f1)
                if f1 >= best_f1:
                    best_f1 = f1
                    best_state = {name: value.clone() for name, value in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            scores[test] = torch.softmax(model(adjacency, x)[post_nodes[test]], 1)[:, 1].numpy()
    return scores


def our_graph(data_folder, posts, history_columns):
    """Our graph from graph.py, for RIFT's networks: posts, users and subreddits, with comment links.

    Image nodes and image links are left out: only edited posts and their originals have them, so they would give
    the label away. Each node carries: its type (three columns), its account's history numbers (user nodes only),
    and how many links it has.
    Returns the node features, the links, and the node number of each post in `posts`.
    """
    nodes = pd.read_csv(data_folder / "graph/nodes.csv", dtype=str).fillna("")
    links = pd.read_csv(data_folder / "graph/links.csv", dtype=str).fillna("")
    nodes = nodes[nodes.type != "Image"].reset_index(drop=True)
    node_number = {node_id: number for number, node_id in enumerate(nodes.id)}
    links = links[links.type.isin(["POSTED_BY", "BELONGS_TO", "COMMENTED_ON"])]
    edges = np.array([(node_number[source], node_number[target]) for source, target in zip(links.src, links.dst)
                      if source in node_number and target in node_number]).T

    features = np.zeros((len(nodes), 3 + len(history_columns)))
    for column, node_type in enumerate(("Post", "User", "Subreddit")):
        features[:, column] = nodes.type.values == node_type
    history = posts.drop_duplicates("author").set_index("author")[history_columns]
    for account, numbers in zip(history.index, np.log1p(history.values.astype(float))):
        if account in node_number:
            features[node_number[account], 3:] = numbers
    link_count = np.bincount(np.r_[edges[0], edges[1]], minlength=len(nodes))
    return np.c_[features, np.log1p(link_count)], edges, [node_number[post_id] for post_id in posts.post_id]


def rifts_graph(data_folder, posts):
    """RIFT's own graph and inputs: only the posts in the table, their authors and their subreddits, joined by
    posted-by and belongs-to. Each post node carries RIFT's features from `graph.py rift` and the encoded author and
    subreddit IDs. Nodes are numbered posts first, then users, then subreddits.
    """
    rift = posts[["post_id"]].merge(pd.read_csv(data_folder / "rift.csv"), on="post_id", how="left").fillna(0)
    users, subreddits = list(posts.author.unique()), list(posts.subreddit.unique())
    post_count, user_count = len(posts), len(users)
    user_of_post = posts.author.map({account: number for number, account in enumerate(users)}).values
    subreddit_of_post = posts.subreddit.map({name: number for number, name in enumerate(subreddits)}).values
    posted_by = np.array([np.arange(post_count), post_count + user_of_post])
    belongs_to = np.array([np.arange(post_count), post_count + user_count + subreddit_of_post])
    edges = np.c_[posted_by, belongs_to]

    embedding_columns = [column for column in rift.columns if column[0] in "ti" and column[1:].isdigit()]
    counts = rift[["upvotes", "comments", "age_hours", "title_len"]].clip(lower=0).values.astype(float)
    post_features = np.c_[np.log1p(counts),
                          rift[["score", "text_image_sim", "post_flair", "author_flair"]].values.astype(float),
                          rift[embedding_columns].values.astype(float),
                          subreddit_of_post, user_of_post]
    features = np.zeros((post_count + user_count + len(subreddits), 3 + post_features.shape[1]))
    features[:post_count, 0] = 1                          # node type: post
    features[post_count:post_count + user_count, 1] = 1   # node type: user
    features[post_count + user_count:, 2] = 1            # node type: subreddit
    features[:post_count, 3:] = post_features
    return features, edges, np.arange(post_count)
