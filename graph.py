"""Dataset table -> poster histories -> graph tables -> features.

Run one step at a time:   python graph.py histories | graph | features | rift

    step        needs      what it does
    histories   internet   each indexed account's posts and comments, everywhere on Reddit, before its post
    graph       CPU        nodes.csv and links.csv around the indexed posts (they also load into Neo4j as they are)
    features    CPU        one row per indexed post for modeling.ipynb: poster-history numbers, three numbers read
                           off the graph, and an embedding of the account's position in the graph
    rift        GPU or CPU RIFT's post features (text and image embeddings, counts, flair), for the notebook's
                           RIFT models

Nothing after a post's own posting time is ever used for that post, except in the `rift` step, which says so.
The input is data/index.csv from collect.py.
"""
import json
import math
import re
import sys
from collections import Counter

from collect import IMAGES, PAIRS, POSTS, image_url
from utils import DATA, archive, iter_csv, read_csv, read_jsonl, user_code, write_csv, write_jsonl

# Settings
HISTORY_DAYS = 180   # how far back an account's history goes, counted from its first indexed post
MAX_PAGES = 10       # archive pages per account and kind, 100 records each: at most 1,000 posts and 1,000 comments
GRAPH_DIM = 16       # length of each account's graph embedding
RIFT_DIM = 16        # numbers kept from each of the title embedding and the image embedding (rift step)

HIST, GRAPH = DATA / "histories", DATA / "graph"
HIST.mkdir(exist_ok=True)
GRAPH.mkdir(exist_ok=True)
DAY = 86400


def _page(path, **params):
    rows, after, pages = {}, params.pop("after"), 0
    while pages < MAX_PAGES:
        batch = archive(path, after=after, sort="asc", limit=100, **params)
        pages += 1
        new = [x for x in batch if x["id"] not in rows]
        rows.update((x["id"], x) for x in new)
        if len(batch) < 100 or not new:
            return list(rows.values()), False
        after = int(batch[-1]["created_utc"])
    return list(rows.values()), True


def histories():
    """Each indexed author's posts and comments from HISTORY_DAYS before their first indexed post."""
    index = read_csv(DATA / "index.csv")
    names = {}
    for f in POSTS.glob("*.jsonl"):
        for p in read_jsonl(f):
            names[user_code(p.get("author"))] = p.get("author")
    span = {}
    for r in index:
        t = int(r["created_utc"])
        lo, hi = span.get(r["author"], (t, t))
        span[r["author"]] = (min(lo, t), max(hi, t))
    for code, (lo, hi) in span.items():
        out = HIST / f"{code}.jsonl"
        name = names.get(code)
        if out.exists() or not name or name == "[deleted]":
            continue
        posts, cut_p = _page("/api/posts/search", author=name, after=lo - HISTORY_DAYS * DAY, before=hi)
        comments, cut_c = _page("/api/comments/search", author=name, after=lo - HISTORY_DAYS * DAY, before=hi)
        keep = []
        for p in posts:
            keep.append({"kind": "post", "id": p["id"], "subreddit": p.get("subreddit"),
                         "created_utc": int(p["created_utc"]), "image_url": image_url(p) or "",
                         "crosspost_parent": (p.get("crosspost_parent") or "").replace("t3_", ""),
                         "truncated": cut_p})
        for c in comments:
            keep.append({"kind": "comment", "id": c["id"], "subreddit": c.get("subreddit"),
                         "created_utc": int(c["created_utc"]), "link_id": (c.get("link_id") or "").replace("t3_", ""),
                         "truncated": cut_c})
        write_jsonl(out, keep)  # usernames are not stored here; the file is named by the account's code
        print(f"{code}: {len(posts)} posts, {len(comments)} comments{' (capped)' if cut_p or cut_c else ''}")


def graph():
    """Two plain tables, nodes.csv and links.csv, that also load into Neo4j as they are.

    The core follows RIFT (Joshi, 2025): Post, User and Subreddit nodes, joined by POSTED_BY and BELONGS_TO.
    We add an Image node and the links HAS_IMAGE, COMMENTED_ON, CROSSPOSTED, SAME_AS and VARIANT_OF.
    """
    nodes, links = {}, []

    def node(i, kind, subreddit="", time=""):
        nodes.setdefault(i, {"id": i, "type": kind, "subreddit": subreddit, "time": time})

    def post(pid, subreddit, time):
        node(pid, "Post", subreddit, time)
        if subreddit:
            node("r/" + subreddit, "Subreddit")
            links.append({"src": pid, "dst": "r/" + subreddit, "type": "BELONGS_TO", "time": time})

    # The graph is built around the indexed posts: their accounts, what those accounts posted in our collection
    # from HISTORY_DAYS before their first indexed post up to their last one, and their archive histories.
    span = {}
    for r in read_csv(DATA / "index.csv"):
        t = int(r["created_utc"])
        lo, hi = span.get(r["author"], (t, t))
        span[r["author"]] = (min(lo, t), max(hi, t))
    for p in iter_csv(POSTS / "image_posts.csv"):
        if p["author"] not in span or not span[p["author"]][0] - HISTORY_DAYS * DAY <= int(p["created_utc"]) <= span[p["author"]][1]:
            continue
        node(p["author"], "User")
        post(p["post_id"], p["subreddit"], p["created_utc"])
        links.append({"src": p["post_id"], "dst": p["author"], "type": "POSTED_BY", "time": p["created_utc"]})
        if (IMAGES / p["img"]).exists():
            node(p["img"], "Image")
            links.append({"src": p["post_id"], "dst": p["img"], "type": "HAS_IMAGE", "time": p["created_utc"]})
        if p["crosspost_parent"]:
            links.append({"src": p["post_id"], "dst": p["crosspost_parent"], "type": "CROSSPOSTED", "time": p["created_utc"]})
    for f in HIST.glob("*.jsonl"):
        code = f.stem
        if code not in span:
            continue
        node(code, "User")
        for h in read_jsonl(f):
            if h["kind"] == "post":
                post(h["id"], h["subreddit"], h["created_utc"])
                links.append({"src": h["id"], "dst": code, "type": "POSTED_BY", "time": h["created_utc"]})
            elif h["link_id"]:
                post(h["link_id"], h["subreddit"], "")
                links.append({"src": code, "dst": h["link_id"], "type": "COMMENTED_ON", "time": h["created_utc"]})
    for r in read_csv(PAIRS / "diff.csv"):
        kind = {"repost": "SAME_AS", "edit": "VARIANT_OF"}.get(r["kind"])
        # Undirected; which side is the edit is the label and is never stored in the graph. Fresh posts have no
        # such link by construction, so a model must hide the links of the post it is scoring (features() does).
        if kind and r["img_a"] in nodes and r["img_b"] in nodes:
            links.append({"src": r["img_a"], "dst": r["img_b"], "type": kind, "time": ""})
    links = list({(l["src"], l["dst"], l["type"], l["time"]): l for l in links}.values())
    write_csv(GRAPH / "nodes.csv", nodes.values(), ["id", "type", "subreddit", "time"])
    write_csv(GRAPH / "links.csv", links, ["src", "dst", "type", "time"])
    print("nodes:", dict(Counter(n["type"] for n in nodes.values())), "links:", dict(Counter(l["type"] for l in links)))


def graph_view():
    """What the graph says about each indexed account, as a dict: account -> column -> value.

    Every account is described by its contexts: the communities it posted or commented in and the threads it
    commented on. Two accounts are neighbours if they share a context; a context shared by few accounts counts
    for more (inverse document frequency), so a small thread ties two accounts more than a huge community does.
      g_thread_neighbours   other indexed accounts that commented in at least one of the same threads
      g_pagerank            PageRank of the account among the indexed accounts, links weighted by shared contexts
      g_clustering          how often two of its thread neighbours are also neighbours of each other
      e0 ... e15            graph embedding: truncated SVD of the weighted account-by-context matrix
    Labels and image links are never used, so nothing here can give away which post carries an edit."""
    import networkx as nx
    import numpy as np
    from scipy.sparse import csr_matrix
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize

    accounts = sorted({r["author"] for r in read_csv(DATA / "index.csv")})
    row = {a: i for i, a in enumerate(accounts)}
    links = read_csv(GRAPH / "links.csv")
    community = {l["src"]: l["dst"] for l in links if l["type"] == "BELONGS_TO"}
    counts = {}   # (account row, context) -> times
    for l in links:
        if l["type"] == "COMMENTED_ON" and l["src"] in row:
            for c in ("t:" + l["dst"], community.get(l["dst"])):
                if c:
                    counts[(row[l["src"]], c)] = counts.get((row[l["src"]], c), 0) + 1
        elif l["type"] == "POSTED_BY" and l["dst"] in row and community.get(l["src"]):
            key = (row[l["dst"]], community[l["src"]])
            counts[key] = counts.get(key, 0) + 1
    users = Counter(c for _, c in counts)
    col = {c: j for j, c in enumerate(sorted(c for c, n in users.items() if n >= 2))}   # shared contexts only
    cols = [f"e{k}" for k in range(GRAPH_DIM)]
    out = {a: {"g_thread_neighbours": 0, "g_pagerank": 0.0, "g_clustering": 0.0, **dict.fromkeys(cols, 0.0)} for a in accounts}
    keep = [(i, col[c], n) for (i, c), n in counts.items() if c in col]
    if not keep:
        return out
    i, j, n = (np.array(x) for x in zip(*keep))
    idf = np.log(len(accounts) / np.array([users[c] for c in sorted(col, key=col.get)]))
    M = normalize(csr_matrix((np.log1p(n) * idf[j], (i, j)), shape=(len(accounts), len(col))))
    thread = np.array([c.startswith("t:") for c in sorted(col, key=col.get)])
    k = min(GRAPH_DIM, min(M.shape) - 1)
    emb = TruncatedSVD(k, random_state=0).fit_transform(M) if k >= 1 else np.zeros((len(accounts), 0))
    W = (M @ M.T).toarray()                        # weight between two accounts: how much context they share
    np.fill_diagonal(W, 0)
    T = (M[:, np.nonzero(thread)[0]] @ M[:, np.nonzero(thread)[0]].T).toarray() > 0   # share at least one thread
    np.fill_diagonal(T, False)
    rank = nx.pagerank(nx.from_numpy_array(W), weight="weight") if W.any() else {}
    clustering = nx.clustering(nx.from_numpy_array(T.astype(int)))
    for a, r in row.items():
        out[a].update({"g_thread_neighbours": int(T[r].sum()), "g_pagerank": round(rank.get(r, 0.0), 8),
                       "g_clustering": round(clustering[r], 4),
                       **{f"e{q}": round(float(emb[r, q]), 5) for q in range(emb.shape[1])}})
    return out


def _entropy(counts):
    n = sum(counts.values())
    return -sum(c / n * math.log(c / n) for c in counts.values()) if n else 0.0


def features():
    """Poster-history numbers for each indexed post, as of its posting time, with the pair hidden."""
    index = read_csv(DATA / "index.csv")
    pairs = {r["pair_id"]: r for r in read_csv(PAIRS / "diff.csv")}
    same = {}  # image -> images that are the same picture or an altered variant (from the pixel comparison)
    for r in pairs.values():
        if r["kind"] in ("repost", "edit"):
            same.setdefault(r["img_a"], set()).add((r["img_b"], r["kind"]))
            same.setdefault(r["img_b"], set()).add((r["img_a"], r["kind"]))
    first_seen = {}       # image -> earliest posting time of that exact file in the pool
    pool_by_author = {}   # only the indexed accounts' posts are kept; the table is streamed, not loaded
    authors = {r["author"] for r in index}
    for p in iter_csv(POSTS / "image_posts.csv"):
        t = int(p["created_utc"])
        first_seen[p["img"]] = min(first_seen.get(p["img"], t), t)
        if p["author"] in authors:
            pool_by_author.setdefault(p["author"], []).append(p)

    view = graph_view() if (GRAPH / "links.csv").exists() else {}
    rows = []
    for r in index:
        t, code = int(r["created_utc"]), r["author"]
        hidden = set()
        if r["pair_id"]:
            hidden = {pairs[r["pair_id"]]["img_a"], pairs[r["pair_id"]]["img_b"]}
        hist_file = HIST / f"{code}.jsonl"
        hist = read_jsonl(hist_file) if hist_file.exists() else []
        hist = [h for h in hist if t - HISTORY_DAYS * DAY <= h["created_utc"] < t and h["id"] != r["post_id"]]
        posts = [h for h in hist if h["kind"] == "post"]
        comments = [h for h in hist if h["kind"] == "comment"]
        subs = Counter(h["subreddit"] for h in hist)
        earliest = min((h["created_utc"] for h in hist), default=t)
        # Earlier image posts by this author inside our pool, minus anything carrying the pair's images.
        mine = [p for p in pool_by_author.get(code, [])
                if int(p["created_utc"]) < t and p["img"] not in hidden and p["post_id"] != r["post_id"]]

        def seen_before(p, kinds):
            tp = int(p["created_utc"])
            if first_seen.get(p["img"], tp) < tp and "repost" in kinds:
                return True
            return any(k in kinds and o not in hidden and first_seen.get(o, tp) < tp for o, k in same.get(p["img"], ()))

        rows.append({
            "post_id": r["post_id"], "label": r["label"], "pair_id": r["pair_id"], "author": code, "img": r["img"],
            "subreddit": r["subreddit"], "created_utc": t, "has_history": int(hist_file.exists()),
            "n_posts": len(posts), "n_comments": len(comments), "n_subreddits": len(subs),
            "subreddit_entropy": round(_entropy(subs), 4),
            "share_image_posts": round(sum(bool(h.get("image_url")) for h in posts) / len(posts), 4) if posts else 0,
            "days_observed": round((t - earliest) / DAY, 2),
            "posts_per_day": round(len(posts) / max((t - earliest) / DAY, 1), 4),
            "n_prior_pool_posts": len(mine),
            "prior_repost_share": round(sum(seen_before(p, {"repost"}) for p in mine) / len(mine), 4) if mine else 0,
            "prior_variant_share": round(sum(seen_before(p, {"edit"}) for p in mine) / len(mine), 4) if mine else 0,
            "history_capped": int(any(h.get("truncated") for h in hist)),
            **view.get(code, {}),
        })
    write_csv(DATA / "features.csv", rows)
    print(f"features: {len(rows)} rows")


STOPWORDS = set("""a an and are as at be but by for from has have i in is it its of on or that the this to was were will
with you your we they he she them his her our not no so if then than there their what which who how all just about""".split())


def clean_text(t):
    """RIFT's text cleaning: lowercase, strip links and punctuation, drop common words. (RIFT also lemmatizes;
    that needs a language package we do not install, so it is left out.)"""
    t = re.sub(r"https?://\S+|www\.\S+", " ", str(t).lower())
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return " ".join(w for w in t.split() if w not in STOPWORDS)


def rift_features():
    """Post features as RIFT (Joshi, 2025, chapter 4) builds them, for every indexed post -> rift.csv.

      text            BERT embedding of the cleaned title and body text (mean over tokens)
      image           CLIP embedding of the image, and the cosine similarity of title and image in CLIP's space
      metadata        upvotes, score, comment count, post age when the archive recorded it, title length
      flair           post flair and author flair, index-encoded
    Author karma, which RIFT also uses, is not in the archive's records. One change for size: each embedding is
    reduced to RIFT_DIM numbers by PCA, because we have about two thousand posts where RIFT had 400,000. The
    encoded author and subreddit IDs are added in the notebook. Counts and flair are as the archive recorded them,
    which can be after posting."""
    import numpy as np
    import torch
    from PIL import Image
    from sklearn.decomposition import PCA
    from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPProcessor
    from utils import MODELS

    index = read_csv(DATA / "index.csv")
    want, raw = {r["post_id"] for r in index}, {}
    for f in sorted(POSTS.glob("*.jsonl")):   # titles, text, counts and flair are only in the raw posts
        with open(f) as fh:
            for line in fh:
                if '"title"' in line:
                    p = json.loads(line)
                    if p.get("id") in want:
                        raw[p["id"]] = p
    post = [raw.get(r["post_id"], {}) for r in index]
    titles = [str(p.get("title") or "") for p in post]
    texts = [clean_text(t + " " + str(p.get("selftext") or "").replace("[removed]", "").replace("[deleted]", ""))
             for t, p in zip(titles, post)]
    codes = {}
    flair = lambda v: codes.setdefault(v, len(codes)) if v else -1
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(MODELS / "bert-base-uncased")
    bert = AutoModel.from_pretrained(MODELS / "bert-base-uncased").to(dev).eval()
    clip = CLIPModel.from_pretrained(MODELS / "clip-vit-base-patch32").to(dev).eval()
    proc = CLIPProcessor.from_pretrained(MODELS / "clip-vit-base-patch32")
    text, image, sim = [], [], []
    with torch.no_grad():
        for i in range(0, len(index), 32):
            x = tok(texts[i:i + 32], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
            h, m = bert(**x).last_hidden_state, x["attention_mask"].unsqueeze(-1)
            text.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy())
            x = proc(text=titles[i:i + 32], padding=True, truncation=True, max_length=77, return_tensors="pt").to(dev)
            ct = torch.nn.functional.normalize(clip.text_projection(clip.text_model(**x).pooler_output), dim=1)
            for k, r in enumerate(index[i:i + 32]):
                try:
                    im = Image.open(IMAGES / r["img"]).convert("RGB")
                    px = proc(images=im, return_tensors="pt").to(dev)
                    ci = torch.nn.functional.normalize(clip.visual_projection(clip.vision_model(**px).pooler_output), dim=1)
                    image.append(ci[0].cpu().numpy())
                    sim.append(float(ci[0] @ ct[k]))
                except Exception:   # an unreadable image: zeros, as RIFT does for posts without an image
                    image.append(np.zeros(clip.config.projection_dim, dtype=np.float32))
                    sim.append(0.0)
    text, image = np.concatenate(text), np.stack(image)
    k = min(RIFT_DIM, len(index) - 1)
    text, image = PCA(k, random_state=0).fit_transform(text), PCA(k, random_state=0).fit_transform(image)
    rows = []
    for j, (r, p) in enumerate(zip(index, post)):
        age = (int(p.get("retrieved_on") or 0) - int(p.get("created_utc") or 0)) / 3600 if p.get("retrieved_on") else 0
        rows.append({"post_id": r["post_id"], "upvotes": max(int(p.get("ups") or 0), 0), "score": int(p.get("score") or 0),
                     "comments": max(int(p.get("num_comments") or 0), 0), "age_hours": round(max(age, 0), 2),
                     "title_len": len(titles[j]), "text_image_sim": round(sim[j], 4),
                     "post_flair": flair(p.get("link_flair_text")), "author_flair": flair(p.get("author_flair_text")),
                     **{f"t{q}": round(float(text[j, q]), 4) for q in range(k)},
                     **{f"i{q}": round(float(image[j, q]), 4) for q in range(k)}})
    write_csv(DATA / "rift.csv", rows)
    print(f"rift features: {len(rows)} posts, {len(raw)} found in the raw posts")


if __name__ == "__main__":
    steps = {"histories": histories, "graph": graph, "features": features, "rift": rift_features}
    for name in sys.argv[1:] or list(steps):
        steps[name]()
