"""Social context: the dataset table -> account histories -> the graph -> features for the models.

Run one step at a time:   python graph.py histories | graph | features | rift

    step        needs      what it does
    histories   internet   each account's posts and comments, everywhere on Reddit, before its post in the table
    graph       CPU        nodes.csv and links.csv around the posts in the table (they load into Neo4j as they are)
    features    CPU        one row per post for modeling.ipynb: ten history numbers about the account, and nineteen
                           numbers about where the account sits in the graph
    rift        GPU or CPU RIFT's post features (text and image embeddings, counts, flair), for the RIFT baseline

Nothing after a post's own posting time is ever used for that post, except in the `rift` step, which says so.
The input is data/index.csv from collect.py.
"""
import json
import math
import re
import sys
from collections import Counter

from collect import IMAGES, PAIRS, POSTS, image_url
from utils import DATA, MODELS, archive, iter_csv, read_csv, read_jsonl, user_code, write_csv, write_jsonl

HISTORY_DAYS = 180   # how far back an account's history goes, counted from its first post in the table
MAX_PAGES = 10       # archive pages per account and kind, 100 records each: at most 1,000 posts and 1,000 comments
GRAPH_DIM = 16       # length of each account's graph embedding
RIFT_DIM = 16        # numbers kept from each of the text embedding and the image embedding (rift step)

HISTORIES = DATA / "histories"
GRAPH = DATA / "graph"
HISTORIES.mkdir(exist_ok=True)
GRAPH.mkdir(exist_ok=True)
DAY = 86400          # seconds


def account_time_spans(index):
    """account -> (time of its first post in the table, time of its last one)."""
    spans = {}
    for row in index:
        posted = int(row["created_utc"])
        first, last = spans.get(row["author"], (posted, posted))
        spans[row["author"]] = (min(first, posted), max(last, posted))
    return spans


# ==================================================================================================================
# Step 1. Account histories (needs the internet)
# ==================================================================================================================

def all_pages(path, **params):
    """Every record the archive has for a query, up to MAX_PAGES pages.

    Returns the records and whether the cap was reached (so the history may be incomplete).
    """
    records, after = {}, params.pop("after")
    for _ in range(MAX_PAGES):
        page = archive(path, after=after, sort="asc", limit=100, **params)
        new_records = [record for record in page if record["id"] not in records]
        for record in new_records:
            records[record["id"]] = record
        if len(page) < 100 or not new_records:
            return list(records.values()), False
        after = int(page[-1]["created_utc"])
    return list(records.values()), True


def histories():
    """Each account's posts and comments from HISTORY_DAYS before its first post in the table -> histories/.

    The files are named by account code; usernames are not stored in them.
    """
    index = read_csv(DATA / "index.csv")
    username_of = {}   # account code -> username, read from the raw post files
    for file in POSTS.glob("*.jsonl"):
        for post in read_jsonl(file):
            username_of[user_code(post.get("author"))] = post.get("author")

    for code, (first_post, last_post) in account_time_spans(index).items():
        output = HISTORIES / f"{code}.jsonl"
        username = username_of.get(code)
        if output.exists() or not username or username == "[deleted]":
            continue
        start = first_post - HISTORY_DAYS * DAY
        posts, posts_capped = all_pages("/api/posts/search", author=username, after=start, before=last_post)
        comments, comments_capped = all_pages("/api/comments/search", author=username, after=start, before=last_post)
        records = []
        for post in posts:
            records.append({"kind": "post", "id": post["id"], "subreddit": post.get("subreddit"),
                            "created_utc": int(post["created_utc"]), "image_url": image_url(post) or "",
                            "crosspost_parent": (post.get("crosspost_parent") or "").replace("t3_", ""),
                            "truncated": posts_capped})
        for comment in comments:
            records.append({"kind": "comment", "id": comment["id"], "subreddit": comment.get("subreddit"),
                            "created_utc": int(comment["created_utc"]),
                            "link_id": (comment.get("link_id") or "").replace("t3_", ""),   # the thread
                            "truncated": comments_capped})
        write_jsonl(output, records)
        capped = " (capped)" if posts_capped or comments_capped else ""
        print(f"{code}: {len(posts)} posts, {len(comments)} comments{capped}")


# ==================================================================================================================
# Step 2. The graph
# ==================================================================================================================

def graph():
    """Two plain tables, graph/nodes.csv and graph/links.csv, which also load into Neo4j as they are.

    The core follows RIFT (Joshi, 2025): Post, User and Subreddit nodes, joined by POSTED_BY and BELONGS_TO.
    We add Image nodes and the links HAS_IMAGE, COMMENTED_ON, CROSSPOSTED, SAME_AS and VARIANT_OF.
    """
    nodes, links = {}, []

    def add_node(node_id, kind, subreddit="", time=""):
        nodes.setdefault(node_id, {"id": node_id, "type": kind, "subreddit": subreddit, "time": time})

    def add_link(source, target, kind, time):
        links.append({"src": source, "dst": target, "type": kind, "time": time})

    def add_post(post_id, subreddit, time):
        add_node(post_id, "Post", subreddit, time)
        if subreddit:
            add_node("r/" + subreddit, "Subreddit")
            add_link(post_id, "r/" + subreddit, "BELONGS_TO", time)

    # The graph is built around the posts in the table: their accounts, what those accounts posted in our
    # collection from HISTORY_DAYS before their first post in the table up to their last one, and their histories.
    spans = account_time_spans(read_csv(DATA / "index.csv"))
    for post in iter_csv(POSTS / "image_posts.csv"):
        account = post["author"]
        if account not in spans:
            continue
        first_post, last_post = spans[account]
        if not first_post - HISTORY_DAYS * DAY <= int(post["created_utc"]) <= last_post:
            continue
        add_node(account, "User")
        add_post(post["post_id"], post["subreddit"], post["created_utc"])
        add_link(post["post_id"], account, "POSTED_BY", post["created_utc"])
        if (IMAGES / post["img"]).exists():
            add_node(post["img"], "Image")
            add_link(post["post_id"], post["img"], "HAS_IMAGE", post["created_utc"])
        if post["crosspost_parent"]:
            add_link(post["post_id"], post["crosspost_parent"], "CROSSPOSTED", post["created_utc"])

    for history_file in HISTORIES.glob("*.jsonl"):
        account = history_file.stem
        if account not in spans:
            continue
        add_node(account, "User")
        for record in read_jsonl(history_file):
            if record["kind"] == "post":
                add_post(record["id"], record["subreddit"], record["created_utc"])
                add_link(record["id"], account, "POSTED_BY", record["created_utc"])
            elif record["link_id"]:   # a comment: link the account to the thread it commented on
                add_post(record["link_id"], record["subreddit"], "")
                add_link(account, record["link_id"], "COMMENTED_ON", record["created_utc"])

    # Image relations from the pixel comparison. They are undirected: which side is the edit is the label, and the
    # label is never stored in the graph. Ordinary posts have no such link by construction, so a model must not read
    # these links (features() and the notebook leave them out).
    for pair in read_csv(PAIRS / "diff.csv"):
        kind = {"repost": "SAME_AS", "edit": "VARIANT_OF"}.get(pair["kind"])
        if kind and pair["img_a"] in nodes and pair["img_b"] in nodes:
            add_link(pair["img_a"], pair["img_b"], kind, "")

    unique_links = {(link["src"], link["dst"], link["type"], link["time"]): link for link in links}
    links = list(unique_links.values())
    write_csv(GRAPH / "nodes.csv", nodes.values(), ["id", "type", "subreddit", "time"])
    write_csv(GRAPH / "links.csv", links, ["src", "dst", "type", "time"])
    node_counts = dict(Counter(node["type"] for node in nodes.values()))
    link_counts = dict(Counter(link["type"] for link in links))
    print("nodes:", node_counts, "links:", link_counts)


# ==================================================================================================================
# Step 3. Features
# ==================================================================================================================

def graph_position():
    """What the graph says about each account in the table: account -> column -> value.

    Every account is described by its places: the communities it posted or commented in and the threads it
    commented on. Two accounts are neighbours if they share a place. A place shared by few accounts counts for more
    (inverse document frequency), so a small thread ties two accounts more than a huge community does.
      g_thread_neighbours   other accounts in the table that commented in at least one of the same threads
      g_pagerank            PageRank of the account among the accounts in the table, links weighted by shared places
      g_clustering          how often two of its thread neighbours are also neighbours of each other
      e0 ... e15            graph embedding: truncated SVD of the weighted account-by-place matrix
    Labels and image links are never used, so nothing here can give away which post carries an edit.
    """
    import networkx as nx
    import numpy as np
    from scipy.sparse import csr_matrix
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize

    accounts = sorted({row["author"] for row in read_csv(DATA / "index.csv")})
    row_of = {account: row for row, account in enumerate(accounts)}
    links = read_csv(GRAPH / "links.csv")
    community_of_post = {link["src"]: link["dst"] for link in links if link["type"] == "BELONGS_TO"}

    # How often each account used each place. A thread is written "t:<post id>", a community "r/<name>".
    times_used = {}   # (account row, place) -> count
    for link in links:
        if link["type"] == "COMMENTED_ON" and link["src"] in row_of:
            for place in ("t:" + link["dst"], community_of_post.get(link["dst"])):
                if place:
                    key = (row_of[link["src"]], place)
                    times_used[key] = times_used.get(key, 0) + 1
        elif link["type"] == "POSTED_BY" and link["dst"] in row_of and community_of_post.get(link["src"]):
            key = (row_of[link["dst"]], community_of_post[link["src"]])
            times_used[key] = times_used.get(key, 0) + 1

    # Only places that at least two accounts share can connect anyone.
    accounts_per_place = Counter(place for _, place in times_used)
    shared_places = sorted(place for place, count in accounts_per_place.items() if count >= 2)
    column_of = {place: column for column, place in enumerate(shared_places)}

    embedding_columns = [f"e{k}" for k in range(GRAPH_DIM)]
    result = {account: {"g_thread_neighbours": 0, "g_pagerank": 0.0, "g_clustering": 0.0,
                        **dict.fromkeys(embedding_columns, 0.0)} for account in accounts}
    entries = [(row, column_of[place], count) for (row, place), count in times_used.items() if place in column_of]
    if not entries:
        return result

    # The account-by-place matrix: log-scaled counts, weighted by how rare each place is, each row scaled to length 1.
    rows, columns, counts = (np.array(values) for values in zip(*entries))
    rarity = np.log(len(accounts) / np.array([accounts_per_place[place] for place in shared_places]))
    weights = np.log1p(counts) * rarity[columns]
    matrix = normalize(csr_matrix((weights, (rows, columns)), shape=(len(accounts), len(shared_places))))

    dimensions = min(GRAPH_DIM, min(matrix.shape) - 1)
    if dimensions >= 1:
        embedding = TruncatedSVD(dimensions, random_state=0).fit_transform(matrix)
    else:
        embedding = np.zeros((len(accounts), 0))

    # Account-to-account weights: how much of their places two accounts share.
    shared_weight = (matrix @ matrix.T).toarray()
    np.fill_diagonal(shared_weight, 0)
    # Thread neighbours: accounts that commented in at least one of the same threads.
    thread_columns = np.nonzero(np.array([place.startswith("t:") for place in shared_places]))[0]
    thread_matrix = matrix[:, thread_columns]
    thread_neighbours = (thread_matrix @ thread_matrix.T).toarray() > 0
    np.fill_diagonal(thread_neighbours, False)

    pagerank = nx.pagerank(nx.from_numpy_array(shared_weight), weight="weight") if shared_weight.any() else {}
    clustering = nx.clustering(nx.from_numpy_array(thread_neighbours.astype(int)))
    for account, row in row_of.items():
        result[account].update({
            "g_thread_neighbours": int(thread_neighbours[row].sum()),
            "g_pagerank": round(pagerank.get(row, 0.0), 8),
            "g_clustering": round(clustering[row], 4),
            **{f"e{k}": round(float(embedding[row, k]), 5) for k in range(embedding.shape[1])},
        })
    return result


def entropy(counts):
    """How evenly spread a set of counts is (0 when everything is in one place)."""
    total = sum(counts.values())
    if not total:
        return 0.0
    return -sum(count / total * math.log(count / total) for count in counts.values())


def features():
    """data/features.csv: one row per post in the table, describing its account as of the posting time.

    The ten history numbers use only what happened before the post, and the post's own pair of images is hidden,
    so a post cannot see its own label. The graph-position numbers come from graph_position().
    """
    index = read_csv(DATA / "index.csv")
    pairs = {row["pair_id"]: row for row in read_csv(PAIRS / "diff.csv")}

    # image -> the images that are the same picture or an altered version of it (from the pixel comparison)
    related_images = {}
    for pair in pairs.values():
        if pair["kind"] in ("repost", "edit"):
            related_images.setdefault(pair["img_a"], set()).add((pair["img_b"], pair["kind"]))
            related_images.setdefault(pair["img_b"], set()).add((pair["img_a"], pair["kind"]))

    # One pass over all image posts: when each image file was first posted, and the image posts of our accounts.
    first_posted = {}
    image_posts_of = {}
    accounts = {row["author"] for row in index}
    for post in iter_csv(POSTS / "image_posts.csv"):
        posted = int(post["created_utc"])
        first_posted[post["img"]] = min(first_posted.get(post["img"], posted), posted)
        if post["author"] in accounts:
            image_posts_of.setdefault(post["author"], []).append(post)

    position = graph_position() if (GRAPH / "links.csv").exists() else {}
    rows = []
    for row in index:
        posted, account = int(row["created_utc"]), row["author"]
        hidden = set()   # the post's own pair: never used to describe the post
        if row["pair_id"]:
            hidden = {pairs[row["pair_id"]]["img_a"], pairs[row["pair_id"]]["img_b"]}

        history_file = HISTORIES / f"{account}.jsonl"
        history = read_jsonl(history_file) if history_file.exists() else []
        history = [record for record in history
                   if posted - HISTORY_DAYS * DAY <= record["created_utc"] < posted and record["id"] != row["post_id"]]
        earlier_posts = [record for record in history if record["kind"] == "post"]
        earlier_comments = [record for record in history if record["kind"] == "comment"]
        communities = Counter(record["subreddit"] for record in history)
        earliest = min((record["created_utc"] for record in history), default=posted)
        days_observed = (posted - earliest) / DAY

        # Earlier image posts by this account inside our collection, minus anything carrying the pair's images.
        earlier_image_posts = [post for post in image_posts_of.get(account, [])
                               if int(post["created_utc"]) < posted and post["img"] not in hidden
                               and post["post_id"] != row["post_id"]]

        def seen_before(post, kinds):
            """Whether this post's picture had appeared earlier, as the same file or as a related image."""
            post_time = int(post["created_utc"])
            if "repost" in kinds and first_posted.get(post["img"], post_time) < post_time:
                return True
            return any(kind in kinds and other not in hidden and first_posted.get(other, post_time) < post_time
                       for other, kind in related_images.get(post["img"], ()))

        def share(items, test):
            return round(sum(test(item) for item in items) / len(items), 4) if items else 0

        rows.append({
            "post_id": row["post_id"], "label": row["label"], "pair_id": row["pair_id"], "author": account,
            "img": row["img"], "subreddit": row["subreddit"], "created_utc": posted,
            "has_history": int(history_file.exists()),
            "n_posts": len(earlier_posts),
            "n_comments": len(earlier_comments),
            "n_subreddits": len(communities),
            "subreddit_entropy": round(entropy(communities), 4),
            "share_image_posts": share(earlier_posts, lambda record: bool(record.get("image_url"))),
            "days_observed": round(days_observed, 2),
            "posts_per_day": round(len(earlier_posts) / max(days_observed, 1), 4),
            "n_prior_pool_posts": len(earlier_image_posts),
            "prior_repost_share": share(earlier_image_posts, lambda post: seen_before(post, {"repost"})),
            "prior_variant_share": share(earlier_image_posts, lambda post: seen_before(post, {"edit"})),
            "history_capped": int(any(record.get("truncated") for record in history)),
            **position.get(account, {}),
        })
    write_csv(DATA / "features.csv", rows)
    print(f"features: {len(rows)} rows")


# ==================================================================================================================
# Step 4. RIFT's post features (for the RIFT baseline)
# ==================================================================================================================

STOPWORDS = set("""a an and are as at be but by for from has have i in is it its of on or that the this to was were will
with you your we they he she them his her our not no so if then than there their what which who how all just about""".split())


def clean_text(text):
    """RIFT's text cleaning: lowercase, remove links and punctuation, drop common words.
    (RIFT also lemmatizes; that needs a language package we do not install, so it is left out.)"""
    text = re.sub(r"https?://\S+|www\.\S+", " ", str(text).lower())
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(word for word in text.split() if word not in STOPWORDS)


def rift_features():
    """Post features as RIFT (Joshi, 2025, chapter 4) builds them, for every post in the table -> data/rift.csv.

      text       BERT embedding of the cleaned title and body text (mean over tokens)
      image      CLIP embedding of the image, and the cosine similarity of title and image in CLIP's space
      metadata   upvotes, score, comment count, post age when the archive recorded it, title length
      flair      post flair and author flair, as numbers
    Author karma, which RIFT also uses, is not in the archive's records. One change for size: each embedding is
    reduced to RIFT_DIM numbers by PCA, because we have about two thousand posts where RIFT had 400,000. The
    encoded author and subreddit IDs are added in rift/models.py. Counts and flair are as the archive recorded them,
    which can be after posting.
    """
    import numpy as np
    import torch
    from PIL import Image
    from sklearn.decomposition import PCA
    from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPProcessor

    index = read_csv(DATA / "index.csv")
    wanted = {row["post_id"] for row in index}
    raw_posts = {}   # titles, text, counts and flair are only in the raw post files
    for file in sorted(POSTS.glob("*.jsonl")):
        with open(file) as lines:
            for line in lines:
                if '"title"' in line:   # a quick filter before parsing the line
                    post = json.loads(line)
                    if post.get("id") in wanted:
                        raw_posts[post["id"]] = post
    posts = [raw_posts.get(row["post_id"], {}) for row in index]
    titles = [str(post.get("title") or "") for post in posts]
    texts = []
    for title, post in zip(titles, posts):
        body = str(post.get("selftext") or "").replace("[removed]", "").replace("[deleted]", "")
        texts.append(clean_text(title + " " + body))

    flair_codes = {}   # flair text -> number, in order of first appearance; -1 for no flair

    def flair_number(flair):
        return flair_codes.setdefault(flair, len(flair_codes)) if flair else -1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODELS / "bert-base-uncased")
    bert = AutoModel.from_pretrained(MODELS / "bert-base-uncased").to(device).eval()
    clip = CLIPModel.from_pretrained(MODELS / "clip-vit-base-patch32").to(device).eval()
    clip_processor = CLIPProcessor.from_pretrained(MODELS / "clip-vit-base-patch32")

    text_vectors, image_vectors, title_image_similarity = [], [], []
    with torch.no_grad():
        for start in range(0, len(index), 32):
            # Text: the mean of BERT's token vectors, ignoring padding.
            tokens = tokenizer(texts[start:start + 32], padding=True, truncation=True, max_length=128,
                               return_tensors="pt").to(device)
            hidden = bert(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            text_vectors.append(((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy())
            # Title in CLIP's space, to compare with the image.
            title_tokens = clip_processor(text=titles[start:start + 32], padding=True, truncation=True, max_length=77,
                                          return_tensors="pt").to(device)
            title_vectors = clip.text_projection(clip.text_model(**title_tokens).pooler_output)
            title_vectors = torch.nn.functional.normalize(title_vectors, dim=1)
            for k, row in enumerate(index[start:start + 32]):
                try:
                    image = Image.open(IMAGES / row["img"]).convert("RGB")
                    pixels = clip_processor(images=image, return_tensors="pt").to(device)
                    image_vector = clip.visual_projection(clip.vision_model(**pixels).pooler_output)
                    image_vector = torch.nn.functional.normalize(image_vector, dim=1)[0]
                    image_vectors.append(image_vector.cpu().numpy())
                    title_image_similarity.append(float(image_vector @ title_vectors[k]))
                except Exception:   # an unreadable image: zeros, as RIFT does for posts without an image
                    image_vectors.append(np.zeros(clip.config.projection_dim, dtype=np.float32))
                    title_image_similarity.append(0.0)

    keep = min(RIFT_DIM, len(index) - 1)
    text_vectors = PCA(keep, random_state=0).fit_transform(np.concatenate(text_vectors))
    image_vectors = PCA(keep, random_state=0).fit_transform(np.stack(image_vectors))

    rows = []
    for k, (row, post) in enumerate(zip(index, posts)):
        if post.get("retrieved_on"):
            age_hours = (int(post.get("retrieved_on") or 0) - int(post.get("created_utc") or 0)) / 3600
        else:
            age_hours = 0
        rows.append({
            "post_id": row["post_id"],
            "upvotes": max(int(post.get("ups") or 0), 0),
            "score": int(post.get("score") or 0),
            "comments": max(int(post.get("num_comments") or 0), 0),
            "age_hours": round(max(age_hours, 0), 2),
            "title_len": len(titles[k]),
            "text_image_sim": round(title_image_similarity[k], 4),
            "post_flair": flair_number(post.get("link_flair_text")),
            "author_flair": flair_number(post.get("author_flair_text")),
            **{f"t{q}": round(float(text_vectors[k, q]), 4) for q in range(keep)},
            **{f"i{q}": round(float(image_vectors[k, q]), 4) for q in range(keep)},
        })
    write_csv(DATA / "rift.csv", rows)
    print(f"rift features: {len(rows)} posts, {len(raw_posts)} found in the raw posts")


STEPS = {"histories": histories, "graph": graph, "features": features, "rift": rift_features}

if __name__ == "__main__":
    for step in sys.argv[1:] or list(STEPS):
        STEPS[step]()
