"""Reddit posts -> images -> look-alike pairs -> pixel comparison -> model proposals -> hand labels -> dataset table.

Run one step at a time:   python collect.py posts | images | embed | pairs | diff | judge | review | fresh | tag | index
Every step saves its output under data/ and skips work that is already done, so any step can be rerun.

    step     needs         what it does
    posts    internet      every post of each community in COMMUNITIES, for WINDOW
    images   internet      each distinct image, once
    embed    GPU           a DINOv2 vector for each image, and each image's closest other images
    pairs    CPU           look-alike pairs: by perceptual hash, plus the close ones the embedding found
    diff     CPU           lines each pair up, subtracts, and sorts it: repost, caption, unrelated, or edit candidate
    judge    80 GB GPU     a vision-language model proposes which edit candidates are doctored pictures
    review   CPU           folder for the labeling page (labeling/), where a person keeps or rejects each pair
    fresh    CPU           a pool of posts whose image has no look-alike: ordinary authentic posts
    tag      GPU           picture type of each pooled fresh post, so memes and screenshots can be left out
    index    CPU           the dataset table: manipulated, authentic_matched, authentic_fresh

What comes after: gepa_tune.py tunes the judge's prompt against the hand labels; graph.py builds poster histories,
the graph and the features; modeling.ipynb fits and compares the models.
"""
import hashlib
import html
import json
import os
import random
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from utils import DATA, MODELS, ROOT, archive, download, iter_csv, read_csv, read_jsonl, user_code, write_csv, write_jsonl

# ==================================================================================================
# The whole collection at a glance: what is collected, and every setting the steps below use.
# ==================================================================================================

# 1. Where the posts come from. 130 communities. The first run (19) was chosen by hand to span kinds of picture
#    sharing. The second run (111) follows what the first one showed: hand-kept edits came mostly from political
#    communities (PoliticalHumor: 12.8 kept per 10,000 images; aww and food: none), so it adds political communities
#    country by country, film and celebrity communities, and communities about hoaxes and AI images. Each one was
#    sized up in the archive first and kept only if it carries at least 3 image posts a day.
COMMUNITIES = {
    # first run
    "general and viral": ["pics", "OldSchoolCool", "interestingasfuck", "Damnthatsinteresting", "nextfuckinglevel",
                          "mildlyinteresting", "HistoryPorn"],
    "politics: United States (first run)": ["PoliticalHumor", "conspiracy", "Conservative", "PropagandaPosters"],
    "movies and celebrities (first run)": ["Fauxmoi", "popculturechat", "shittymoviedetails", "marvelstudios"],
    "calm controls": ["aww", "food"],
    "is this real?": ["isthisAI", "RealOrAI"],
    # second run
    "politics: United States": ["WhitePeopleTwitter", "PoliticalCompassMemes", "trump", "AntiTrumpAlliance",
                                "PoliticalMemes", "LateStageCapitalism", "MarchAgainstNazis", "walkaway",
                                "AdviceAnimals", "democrats", "ConservativeMemes", "DemocraticSocialism",
                                "Political_Revolution", "EnoughMuskSpam", "TheRightCantMeme", "50501"],
    "fake news, hoaxes and AI images": ["aislop", "insanepeoplefacebook", "forwardsfromgrandma", "confidentlyincorrect",
                                        "ForwardsFromKlandma", "thatHappened", "fakehistoryporn",
                                        "terriblefacebookmemes", "Instagramreality", "conspiracy_commons",
                                        "photoshopbattles", "Qult_Headquarters"],
    "politics: India": ["indiadiscussion", "indiameme", "IndianDankMemes", "unitedstatesofindia", "IndiaSpeaks",
                        "CriticalThinkingIndia", "SaimanSays", "librandu", "IndianModerate"],
    "politics: Pakistan": ["TeenPakistani", "pakistan"],
    "politics: East and Southeast Asia": ["Philippines", "indonesia", "malaysia", "China_irl", "Thailand"],
    "politics: Europe": ["2westerneurope4u", "KGBTR", "ich_iel", "hungary", "serbia", "ireland", "Polska", "Turkey",
                         "rance", "spain", "Polska_wpz", "YUROP"],
    "politics: United Kingdom": ["GreenAndPleasant"],
    "politics: Russia and Ukraine": ["Pikabu", "ukraine", "tjournal_refugees"],
    "politics: Brazil": ["ShitpostBR", "eu_nvr", "brasilivre", "brasil", "BrasildoB", "botecodoreddit",
                         "DiretoDoZapZap"],
    "politics: Latin America": ["yo_ctm", "mexico", "chile", "Colombia", "dankgentina", "RepublicadeChile",
                                "RepublicaArgentina", "MAAU", "vzla"],
    "politics: Middle East": ["Egypt", "Israel", "Iraq", "Palestine", "arabs"],
    "politics: Africa": ["Nigeria", "Kenya"],
    "politics: Canada": ["EhBuddyHoser"],
    "politics: Australia and New Zealand": ["newzealand", "australia", "australian", "friendlyjordies"],
    "politics: world": ["NonCredibleDefense"],
    "movies and celebrities: United States and general": ["okbuddycinephile", "movies", "FIlm", "DC_Cinematic",
                                                          "StarWars", "moviescirclejerk", "PrequelMemes", "CineShots"],
    "movies and celebrities: India": ["kollywood", "tollywood", "BollyBlindsNGossip", "InsideMollywood", "bollywood",
                                      "Ni_Bondha", "MalayalamMovies", "IndianCinema", "bollywoodmemes"],
    "movies and celebrities: Korea": ["kpop", "kdramas", "kpoppers"],
    "movies and celebrities: Philippines": ["ChikaPH"],
    "movies and celebrities: Brazil": ["filmes"],
}
WINDOW = ("2025-07-01", "2026-11-08")   # first day included, last day excluded, UTC
SKIP_ADULT = True                       # posts flagged adult are never downloaded
IMAGE_WORKERS = 4                       # parallel image downloads (from Reddit's image host, not the archive)

# 2. Look-alike pairs, found two ways.
#    a) Perceptual hash (pHash, 64 bits): versions that look almost the same overall.
HASH_MAX_BITS = 10      # two images are a pair if their hashes differ in at most this many bits
TEMPLATE_MAX = 10       # an image that matches more than this many others is a meme template: dropped
#    b) DINOv2 embedding: versions the hash misses (cropped, screenshotted, or changed over a large area).
EMBED_MODEL = "facebook/dinov2-base"   # one vector of 768 numbers per image; read from models/
EMBED_MIN_COSINE = 0.85 # two images are a pair if the cosine similarity of their vectors is at least this.
                        # Measured on the first run: exact reposts sit above 0.94, unrelated pictures below 0.32
                        # (99th percentile), and two thirds of the pairs kept by hand are at 0.85 or above.
EMBED_TOP_K = 5         # at most this many embedding matches per image, the closest first
EMBED_FLOOR = 0.80      # matches down to this similarity are saved, so the threshold above can be changed cheaply

# 3. Pixel comparison: line the two images up (ORB key points + homography), subtract, threshold.
COMPARE_SIDE = 1024     # longest side, in pixels, at which two images are compared
REPOST_MAX = 0.005      # under 0.5% of pixels changed: a repost
EDIT_MAX = 0.40         # over 40% changed: not the same picture

# 4. Proposals: a vision-language model sees both versions and the outlined difference.
JUDGE_MODEL = "Qwen/Qwen3-VL-32B-Instruct"       # needs an 80 GB GPU; read from models/, never downloaded here
JUDGE_CRITERIA = ROOT / "prompts" / "judge.txt"  # what counts as a doctored picture; tuned by gepa_tune.py
REVIEW_REJECTED = 300   # this many pairs the model rejected are also shown to the person, to measure what it misses

# 5. Dataset table. Only pairs a person kept become positives.
FRESH_PER_MANIPULATED = 18        # ordinary authentic posts per manipulated post, from the same community,
                                  # so about one post in twenty is manipulated
FRESH_POOL_FACTOR = 8             # candidates drawn per fresh post needed; most are dropped as memes or screenshots
FRESH_TYPES = ("photo", "other")  # picture types allowed for fresh posts (no memes, no screenshots)

# One run can be narrowed from the shell, for example
#   MOZAR_SUBREDDITS=pics,aww MOZAR_AFTER=2026-10-08 MOZAR_BEFORE=2026-11-08 python collect.py posts
SUBREDDITS = (os.environ["MOZAR_SUBREDDITS"].split(",") if os.environ.get("MOZAR_SUBREDDITS")
              else [name for group in COMMUNITIES.values() for name in group])
AFTER = os.environ.get("MOZAR_AFTER", WINDOW[0])
BEFORE = os.environ.get("MOZAR_BEFORE", WINDOW[1])

POSTS, IMAGES, PAIRS, LABELS = DATA / "posts", DATA / "images", DATA / "pairs", DATA / "labels"
for d in (POSTS, IMAGES, PAIRS / "outline", LABELS / "judge"):
    d.mkdir(parents=True, exist_ok=True)


# 1. Posts ---------------------------------------------------------------------------------

def _covered(sub):
    """True if the files on disk already cover the whole period for this community (it may have come in parts)."""
    spans = []
    for f in POSTS.glob(f"{sub}_*.jsonl"):
        m = re.fullmatch(re.escape(sub) + r"_(\d{4}-\d\d-\d\d)_(\d{4}-\d\d-\d\d)\.jsonl", f.name)
        if m:
            spans.append(m.groups())
    reach = AFTER
    for a, b in sorted(spans):
        if a <= reach:
            reach = max(reach, b)
    return reach >= BEFORE


def get_posts():
    """Every post in each community for the period, saved in full, one file per community."""
    for sub in SUBREDDITS:
        if _covered(sub):
            continue
        rows, after = {}, AFTER
        while True:
            batch = archive("/api/posts/search", subreddit=sub, after=after, before=BEFORE,
                            sort="asc", limit=100)
            new = [p for p in batch if p["id"] not in rows]
            rows.update((p["id"], p) for p in new)
            print(f"  {sub}: {len(rows)} posts so far", flush=True)
            if len(batch) < 100 or not new:
                break
            after = int(batch[-1]["created_utc"])
        write_jsonl(POSTS / f"{sub}_{AFTER}_{BEFORE}.jsonl", rows.values())
        print(f"{sub}: {len(rows)} posts")
    image_posts()


def image_url(p):
    """The post's image link, or None. Adult posts and animations are skipped."""
    if SKIP_ADULT and p.get("over_18"):
        return None
    url = html.unescape(p.get("url_overridden_by_dest") or p.get("url") or "")
    if p.get("is_gallery") and p.get("gallery_data") and p.get("media_metadata"):
        first = p["gallery_data"]["items"][0]["media_id"]
        meta = p["media_metadata"].get(first) or {}
        if meta.get("e") == "Image":
            ext = (meta.get("m") or "image/jpg").split("/")[-1].replace("jpeg", "jpg")
            return f"https://i.redd.it/{first}.{ext}"
        return None
    if re.search(r"\.(jpe?g|png|webp)$", url.split("?")[0], re.I):
        return url
    if p.get("post_hint") == "image" and p.get("preview"):
        return html.unescape(p["preview"]["images"][0]["source"]["url"])
    return None


def image_posts():
    """One row per image post. The image file is named after its link, so posts sharing a file share a row key.
    Raw post files are read once: posts/image_posts.files remembers which are already in the table, so a later
    call parses only the files that arrived since. Everything is streamed, never held in memory."""
    import csv
    out, listed, tmp = POSTS / "image_posts.csv", POSTS / "image_posts.files", POSTS / "image_posts.part"
    fields = ["post_id", "subreddit", "author", "created_utc", "url", "img", "crosspost_parent", "removed"]
    seen, have = set(), set()
    with open(tmp, "w", newline="") as g:
        w = csv.DictWriter(g, fieldnames=fields)
        w.writeheader()
        if out.exists():
            for r in iter_csv(out):
                if r["post_id"] not in seen:   # two download periods can overlap; a post counts once
                    seen.add(r["post_id"])
                    have.add(r["subreddit"].lower())
                    w.writerow(r)
        if listed.exists():
            done = set(listed.read_text().split("\n"))
        else:   # first call with this version: every file of a community already in the table counts as read
            done = {f.name for f in POSTS.glob("*.jsonl")
                    if re.sub(r"_\d{4}-\d\d-\d\d_\d{4}-\d\d-\d\d\.jsonl$", "", f.name).lower() in have}
        new = [f for f in sorted(POSTS.glob("*.jsonl")) if f.name not in done]
        for f in new:
            for p in read_jsonl(f):
                url = image_url(p)
                if not url or p["id"] in seen:
                    continue
                seen.add(p["id"])
                ext = re.search(r"\.(jpe?g|png|webp)", url.split("?")[0], re.I)
                img = re.sub(r"[^A-Za-z0-9]", "", url.split("?")[0].split("/")[-1].rsplit(".", 1)[0])[:40]
                w.writerow({
                    "post_id": p["id"], "subreddit": p["subreddit"], "author": user_code(p.get("author")),
                    "created_utc": int(p["created_utc"]), "url": url,
                    "img": img + "." + (ext.group(1).lower() if ext else "jpg"),
                    "crosspost_parent": (p.get("crosspost_parent") or "").replace("t3_", ""),
                    "removed": p.get("removed_by_category") or "",
                })
    tmp.rename(out)
    listed.write_text("\n".join(sorted(done | {f.name for f in new})))
    print(f"image posts: {len(seen)} ({len(new)} new post files read)", flush=True)


# 2. Images --------------------------------------------------------------------------------

def fetch_images():
    """Download each distinct image once. Links that are gone are listed in images/missing.txt; a link that fails
    for another reason (a timeout, a busy server) is tried again on the next two runs before it is given up."""
    gone = set((IMAGES / "missing.txt").read_text().split()) if (IMAGES / "missing.txt").exists() else set()
    tries_file = IMAGES / "tries.json"
    tries = json.loads(tries_file.read_text()) if tries_file.exists() else {}
    have = {e.name for e in os.scandir(IMAGES)}   # one listing of the folder, not one check per image
    todo = {}
    for r in iter_csv(POSTS / "image_posts.csv"):
        if r["img"] not in have and r["img"] not in gone:
            todo[r["img"]] = r["url"]
    with ThreadPoolExecutor(IMAGE_WORKERS) as ex:
        ok = list(ex.map(lambda kv: download(kv[1], IMAGES / kv[0]), todo.items()))
    missing = []
    for k, good in zip(todo, ok):
        if good is None:
            tries[k] = tries.get(k, 0) + 1
        if good is False or tries.get(k, 0) >= 3:
            missing.append(k)
            tries.pop(k, None)
    tries_file.write_text(json.dumps(tries))
    with open(IMAGES / "missing.txt", "a") as f:
        f.writelines(m + "\n" for m in missing)
    print(f"downloaded {sum(g is True for g in ok)} of {len(todo)}; gone {len(missing)}; to retry {len(tries)}", flush=True)


# 3. Look-alike pairs ----------------------------------------------------------------------

def embed_images():
    """A DINOv2 vector for every image on disk (saved in parts, so the job can resume), then each image's closest
    other images by cosine similarity -> pairs/embed_pairs.csv. One GPU does both."""
    import torch
    from PIL import Image
    from transformers import AutoModel
    store = PAIRS / "embed"
    store.mkdir(exist_ok=True)
    model = AutoModel.from_pretrained(MODELS / EMBED_MODEL.split("/")[-1], dtype=torch.float16).cuda().eval()
    mean, std = torch.tensor([0.485, 0.456, 0.406]).cuda(), torch.tensor([0.229, 0.224, 0.225]).cuda()

    def load(name):   # the whole picture squeezed to 224 x 224, so a crop and its source still share most content
        try:
            im = Image.open(IMAGES / name)
            im.draft("RGB", (448, 448))   # lets JPEGs decode at reduced size, which is most of the time saved
            return np.asarray(im.convert("RGB").resize((224, 224), Image.BICUBIC))
        except Exception:
            return None

    done = {n for f in store.glob("*.npz") for n in np.load(f)["names"]}
    todo = sorted(p.name for p in IMAGES.iterdir()
                  if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and p.name not in done)
    with ThreadPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as ex:
        for start in range(0, len(todo), 20000):
            names, vecs = [], []
            for i in range(start, min(start + 20000, len(todo)), 128):
                batch = [(n, a) for n, a in zip(todo[i:i + 128], ex.map(load, todo[i:i + 128])) if a is not None]
                if not batch:
                    continue
                x = torch.from_numpy(np.stack([a for _, a in batch])).cuda().float() / 255
                x = ((x - mean) / std).permute(0, 3, 1, 2).half()
                with torch.no_grad():
                    v = torch.nn.functional.normalize(model(pixel_values=x).pooler_output.float(), dim=1)
                names += [n for n, _ in batch]
                vecs.append(v.half().cpu().numpy())
            if names:
                np.savez(store / f"part_{len(list(store.glob('*.npz'))):04d}.npz", names=np.array(names), vectors=np.concatenate(vecs))
            print(f"embedded {min(start + 20000, len(todo))} of {len(todo)} new images", flush=True)

    parts = [np.load(f) for f in sorted(store.glob("*.npz"))]
    names = np.concatenate([p["names"] for p in parts])
    V = torch.from_numpy(np.concatenate([p["vectors"] for p in parts])).cuda()
    found = {}
    for i in range(0, len(names), 1024):   # every image against every other, a block at a time
        sims = (V[i:i + 1024] @ V.T).float()
        sims[torch.arange(sims.shape[0]), torch.arange(i, i + sims.shape[0])] = -1   # not itself
        top, idx = sims.topk(EMBED_TOP_K, dim=1)
        for r, c in (top >= EMBED_FLOOR).nonzero().tolist():
            a, b = sorted((str(names[i + r]), str(names[idx[r, c]])))
            found[(a, b)] = round(top[r, c].item(), 4)
    write_csv(PAIRS / "embed_pairs.csv", [{"img_a": a, "img_b": b, "cosine": c} for (a, b), c in found.items()],
              ["img_a", "img_b", "cosine"])
    print(f"embedding matches saved (cosine >= {EMBED_FLOOR}): {len(found)} among {len(names)} images; "
          f"{sum(c >= EMBED_MIN_COSINE for c in found.values())} at or above {EMBED_MIN_COSINE}")


def _hash_one(name):
    import imagehash
    from PIL import Image
    try:
        im = Image.open(IMAGES / name).convert("RGB")
        flat = float(np.asarray(im.convert("L").resize((64, 64))).std()) < 12  # near-blank images match everything
        return {"img": name, "phash": str(imagehash.phash(im)), "w": im.width, "h": im.height, "flat": int(flat)}
    except Exception:
        return {"img": name, "phash": "", "w": 0, "h": 0, "flat": 1}


def find_pairs():
    """Perceptual hash of every image; pairs whose hashes differ in at most HASH_MAX_BITS of 64 bits.
    Matches the embedding found (embed_pairs.csv) are added when the hash did not already have them."""
    from multiprocessing import Pool
    hashes_csv = PAIRS / "hashes.csv"
    known = {r["img"]: r for r in read_csv(hashes_csv)} if hashes_csv.exists() else {}
    new = sorted(p.name for p in IMAGES.iterdir()
                 if p.name not in known and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:   # hashing is the slow part: one image per CPU
        for row in pool.imap(_hash_one, new, chunksize=64):
            known[row["img"]] = row
    write_csv(hashes_csv, known.values(), ["img", "phash", "w", "h", "flat"])

    usable = [r for r in known.values() if r["phash"] and r["flat"] in (0, "0")]
    names = [r["img"] for r in usable]
    bits = np.array([int(r["phash"], 16) for r in usable], dtype=np.uint64)
    pairs = []
    for i in range(len(bits) - 1):
        d = np.bitwise_count(bits[i] ^ bits[i + 1:])
        for j in np.nonzero(d <= HASH_MAX_BITS)[0]:
            pairs.append((names[i], names[i + 1 + j], int(d[j])))
    # An image matching many others is usually a meme template or a screenshot style; drop it.
    count = {}
    for a, b, _ in pairs:
        count[a] = count.get(a, 0) + 1
        count[b] = count.get(b, 0) + 1
    # Pair numbers never change between runs, so labels keep pointing at the same pictures.
    old = {(r["img_a"], r["img_b"]): r["pair_id"] for r in read_csv(PAIRS / "pairs.csv")} if (PAIRS / "pairs.csv").exists() else {}
    nxt = max((int(v[1:]) for v in old.values()), default=-1) + 1
    n_hash, have, ok = len(pairs), {frozenset(p[:2]) for p in pairs}, set(names)
    if (PAIRS / "embed_pairs.csv").exists():   # the embedding's matches, unless the hash has them or the image is blank
        for r in read_csv(PAIRS / "embed_pairs.csv"):
            if (float(r["cosine"]) >= EMBED_MIN_COSINE and frozenset((r["img_a"], r["img_b"])) not in have
                    and r["img_a"] in ok and r["img_b"] in ok):
                pairs.append((r["img_a"], r["img_b"], ""))
    rows = []
    for a, b, d in pairs:   # templates are judged by the hash alone, as before; d is blank for an embedding match
        if count.get(a, 0) <= TEMPLATE_MAX and count.get(b, 0) <= TEMPLATE_MAX:
            if (a, b) not in old:
                old[(a, b)], nxt = f"p{nxt:05d}", nxt + 1
            rows.append({"pair_id": old[(a, b)], "img_a": a, "img_b": b, "bits": d})
    write_csv(PAIRS / "pairs.csv", rows, ["pair_id", "img_a", "img_b", "bits"])
    print(f"hashed {len(usable)} usable images; look-alike pairs: {len(rows)}, of which {sum(r['bits'] == '' for r in rows)} "
          f"from the embedding (dropped {n_hash - sum(r['bits'] != '' for r in rows)} template matches)")


# 4. Pixel comparison ----------------------------------------------------------------------

def _load(path, side=COMPARE_SIDE):
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    s = side / max(im.shape[:2])
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im


def compare(path_a, path_b):
    """Line B up on A, subtract, and describe what changed."""
    import cv2
    A, B = _load(path_a), _load(path_b)
    a, b = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY), cv2.cvtColor(B, cv2.COLOR_BGR2GRAY)
    ha, wa = a.shape
    H, inliers = None, 0
    orb = cv2.ORB_create(4000)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is not None and db is not None and len(ka) > 20 and len(kb) > 20:
        m = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(db, da), key=lambda x: x.distance)[:800]
        if len(m) >= 15:
            src = np.float32([kb[x.queryIdx].pt for x in m])
            dst = np.float32([ka[x.trainIdx].pt for x in m])
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
            inliers = int(mask.sum()) if mask is not None else 0
    if H is None or inliers < 15:  # fall back to plain resizing
        H = np.array([[wa / b.shape[1], 0, 0], [0, ha / b.shape[0], 0], [0, 0, 1]], dtype=np.float64)
    warped = cv2.warpPerspective(b, H, (wa, ha))
    valid = cv2.warpPerspective(np.full_like(b, 255), H, (wa, ha)) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    diff = cv2.absdiff(cv2.GaussianBlur(a, (5, 5), 0), cv2.GaussianBlur(warped, (5, 5), 0))
    changed = ((diff > 35) & valid).astype(np.uint8)
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    overlap = valid.mean()
    frac = changed.sum() / max(valid.sum(), 1)

    regions = []  # nearby changes are merged so the outline shows a few large boxes, not many small ones
    k = max(15, int(0.06 * max(ha, wa)))
    grouped = cv2.dilate(changed, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grouped)
    for i, (x, y, w, h, _) in enumerate(stats[1:], start=1):
        if changed[labels == i].sum() >= 0.001 * ha * wa:
            regions.append((int(x), int(y), int(w), int(h)))
    if overlap < 0.5 or (inliers < 15 and frac >= REPOST_MAX):  # could not line them up: different pictures
        kind = "unrelated"
    elif frac < REPOST_MAX:
        kind = "repost"
    elif frac > EDIT_MAX:
        kind = "unrelated"
    else:
        ys, xs = np.nonzero(changed)
        band = xs.max() - xs.min() > 0.6 * wa and ys.max() - ys.min() < 0.3 * ha and (
            ys.min() < 0.08 * ha or ys.max() > 0.92 * ha)
        kind = "caption" if band else "edit"
    return {"changed": round(float(frac), 4), "overlap": round(float(overlap), 3), "inliers": inliers,
            "kind": kind}, (A, B, H, regions)


def _outline(img, boxes_poly, path):
    import cv2
    out = img.copy()
    for poly in boxes_poly:
        cv2.polylines(out, [np.int32(poly)], True, (0, 0, 255), 4)
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 92])


def _diff_one(r):
    import cv2
    try:
        res, (A, B, H, regions) = compare(IMAGES / r["img_a"], IMAGES / r["img_b"])
    except Exception as e:
        res, regions = {"changed": "", "overlap": "", "inliers": "", "kind": f"error:{type(e).__name__}"}, []
    if res["kind"] == "edit":
        boxes_a = [np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]) for x, y, w, h in regions]
        Hinv = np.linalg.inv(H)
        boxes_b = [cv2.perspectiveTransform(bx.reshape(-1, 1, 2), Hinv).reshape(-1, 2) for bx in boxes_a]
        _outline(A, boxes_a, PAIRS / "outline" / f"{r['pair_id']}_a.jpg")
        _outline(B, boxes_b, PAIRS / "outline" / f"{r['pair_id']}_b.jpg")
    return {**r, **res}


def diff_pairs():
    """Classify every look-alike pair: repost, caption, unrelated, or edit (with the change outlined on both).
    Uses every CPU the job was given, and saves as it goes."""
    from multiprocessing import Pool
    out_csv = PAIRS / "diff.csv"
    fields = ["pair_id", "img_a", "img_b", "bits", "changed", "overlap", "inliers", "kind"]
    done = {r["pair_id"]: r for r in read_csv(out_csv)} if out_csv.exists() else {}
    todo = [r for r in read_csv(PAIRS / "pairs.csv") if r["pair_id"] not in done]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 1))) as pool:
        for k, row in enumerate(pool.imap_unordered(_diff_one, todo, chunksize=16), start=1):
            done[row["pair_id"]] = row
            if k % 5000 == 0:
                write_csv(out_csv, done.values(), fields)
                print(f"compared {k} of {len(todo)} new pairs", flush=True)
    write_csv(out_csv, done.values(), fields)
    kinds = {}
    for x in done.values():
        kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
    print("pair kinds:", kinds)


def edit_candidates():
    return [r for r in read_csv(PAIRS / "diff.csv") if r["kind"] == "edit"]


# 5. Proposals from the vision-language model (GPU) ----------------------------------------
#
# The model sees three images and one prompt. The prompt has a fixed opening, a fixed answer format, and between
# them the criteria: what counts as a doctored picture. Only the criteria are tuned (gepa_tune.py), so every
# version of the prompt is answered in the same format and can be scored the same way.

JUDGE_OPENING = """You will see three images.
Image 1 and Image 2 are two versions of the same picture.
Image 3 shows Image 1 with the regions that differ outlined in red. The red boxes were drawn by the researchers to show where to look. They are not part of either picture.
"""
JUDGE_FORMAT = """
Answer in JSON with exactly these keys, in this order:
"change": one sentence saying what differs inside the outlined regions.
"kind": one of "content", "text", "drawn_marks", "whole_picture", "framing", "different_photo", "none".
"keep": "yes" or "no".
"edited_image": "1", "2" or "cannot_tell".
Reply with the JSON object only."""
TAG_PROMPT = ("What kind of picture is this? Answer with exactly one word: photo, meme, screenshot, or other.\n"
              "photo = a camera photograph without added joke text; meme = an image with added caption or joke text, "
              "or a known meme template; screenshot = a capture of a screen, app, website or social media post; "
              "other = drawings, posters, paintings, maps, charts, film stills.")


def judge_prompt(criteria=None):
    return JUDGE_OPENING + "\n" + (criteria if criteria is not None else JUDGE_CRITERIA.read_text()).strip() + "\n" + JUDGE_FORMAT


def load_model():
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    local = MODELS / JUDGE_MODEL.split("/")[-1]
    model = Qwen3VLForConditionalGeneration.from_pretrained(local, dtype=torch.bfloat16, device_map="cuda")
    return model, AutoProcessor.from_pretrained(local)


def ask(model, processor, images, text, max_new_tokens=300, side=1024):
    """One question to the model about zero or more images (file paths). Returns its reply as text."""
    import torch
    from PIL import Image
    content = []
    for path in images:
        im = Image.open(path).convert("RGB")
        im.thumbnail((side, side))
        content.append({"type": "image", "image": im})
    content.append({"type": "text", "text": text})
    inputs = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                           add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt").to(model.device)
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]


def b_first(pair_id):
    """Which version the model sees first is fixed per pair by a hash, so the edited one is first about half the
    time. The first prompt showed each pair in both orders and the model said "Image 2" in both for 3,327 pairs."""
    return int(hashlib.sha1(("order|" + pair_id).encode()).hexdigest(), 16) % 2 == 1


def judge_one(model, processor, pair, criteria=None):
    """Ask about one pair (a row of diff.csv). Returns keep (bool), the edited side ('A', 'B' or ''), and the answer."""
    flip = b_first(pair["pair_id"])
    first, second = (pair["img_b"], pair["img_a"]) if flip else (pair["img_a"], pair["img_b"])
    outline = PAIRS / "outline" / f"{pair['pair_id']}_{'b' if flip else 'a'}.jpg"   # the first image, difference outlined
    raw = ask(model, processor, [IMAGES / first, IMAGES / second, outline], judge_prompt(criteria))
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        ans = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        ans = {}
    if not isinstance(ans, dict):
        ans = {}
    pick = str(ans.get("edited_image", "")).strip()
    side = {"1": "B" if flip else "A", "2": "A" if flip else "B"}.get(pick, "")
    return str(ans.get("keep", "")).strip().lower() == "yes", side, ans


def judge_pairs():
    """Every edit candidate not yet labeled by hand, once, with the current criteria. Several GPU jobs can share
    the work: MOZAR_SHARD=2/6 takes the third of six equal parts and writes its own file. The most promising
    candidates go first (the two versions line up well and 1% to 30% of the pixels changed), so a job that is
    stopped early has still covered the pairs most likely to be kept."""
    part, parts = (int(x) for x in os.environ.get("MOZAR_SHARD", "0/1").split("/"))
    version = hashlib.sha1(judge_prompt().encode()).hexdigest()[:8]
    done = {j["pair_id"] for f in (LABELS / "judge").glob("*.jsonl") for j in read_jsonl(f) if j["prompt"] == version}
    out = LABELS / "judge" / f"part_{part}_of_{parts}.jsonl"
    hand = hand_labels()
    todo = [r for r in edit_candidates() if r["pair_id"] not in done and r["pair_id"] not in hand
            and int(hashlib.sha1(r["pair_id"].encode()).hexdigest(), 16) % parts == part]
    todo.sort(key=lambda r: not (int(r["inliers"] or 0) >= 200 and 0.01 <= float(r["changed"] or 0) <= 0.30))
    print(f"part {part} of {parts}: {len(todo)} pairs to judge", flush=True)
    model, processor = load_model()
    for r in todo:
        try:
            keep, side, ans = judge_one(model, processor, r)
        except Exception as e:   # an unreadable image must not stop a long job
            keep, side, ans = False, "", {"error": type(e).__name__}
        with open(out, "a") as f:
            f.write(json.dumps({"pair_id": r["pair_id"], "prompt": version, "keep": keep, "edited_side": side,
                                "answer": ans}) + "\n")
        print(r["pair_id"], "keep" if keep else "no", side, ans.get("kind"), flush=True)


def proposals():
    """pair_id -> the model's latest answer."""
    out = {}
    for f in sorted((LABELS / "judge").glob("*.jsonl")):
        for j in read_jsonl(f):
            out[j["pair_id"]] = j
    return out


def hand_labels():
    """pair_id -> the person's decision from the labeling page: verdict (keep, reject, maybe) and edited_side."""
    path = LABELS / "hand_labels.csv"
    return {r["pair_id"]: r for r in read_csv(path)} if path.exists() else {}


# 6. Folder for the labeling page ----------------------------------------------------------

def review_folder():
    """data/review/: the pairs a person still has to look at, for the page in labeling/.
    First every pair the model proposed, then a random REVIEW_REJECTED of those it rejected."""
    import cv2
    prop, hand = proposals(), hand_labels()
    todo = [r for r in edit_candidates() if r["pair_id"] in prop and r["pair_id"] not in hand]
    yes = [r for r in todo if prop[r["pair_id"]]["keep"]]
    no = [r for r in todo if not prop[r["pair_id"]]["keep"]]
    random.Random(0).shuffle(no)
    out = DATA / "review"
    (out / "img").mkdir(parents=True, exist_ok=True)
    listed = []
    for group, part in (("proposed", yes), ("rejected sample", no[:REVIEW_REJECTED])):
        for r in part:
            j, pid = prop[r["pair_id"]], r["pair_id"]
            for side in "ab":
                boxed, clean = out / "img" / f"{pid}_{side}.jpg", out / "img" / f"{pid}_{side}_clean.jpg"
                if not boxed.exists():
                    shutil.copy(PAIRS / "outline" / f"{pid}_{side}.jpg", boxed)
                if not clean.exists():
                    cv2.imwrite(str(clean), _load(IMAGES / r["img_" + side]), [cv2.IMWRITE_JPEG_QUALITY, 85])
            listed.append({"id": pid, "folder": "img", "a": r["img_a"], "b": r["img_b"], "group": group,
                           "type": j["answer"].get("kind", ""), "changed": float(r["changed"]),
                           "model_side": j["edited_side"], "evidence": [str(j["answer"].get("change", ""))]})
    (out / "pairs.js").write_text("window.PAIRS = " + json.dumps(listed) + ";\n")   # no usernames, no posting times
    print(f"review folder: {len(yes)} proposed, {min(len(no), REVIEW_REJECTED)} of {len(no)} rejected -> {out}")


# 7. Dataset table -------------------------------------------------------------------------

def _kept():
    """Hand-kept pairs as (edited image, original image, pair_id)."""
    pairs = {r["pair_id"]: r for r in read_csv(PAIRS / "diff.csv")}
    out = []
    for pid, h in hand_labels().items():
        if h["verdict"] == "keep" and h["edited_side"] in ("A", "B") and pid in pairs:
            a, b = pairs[pid]["img_a"], pairs[pid]["img_b"]
            out.append((a, b, pid) if h["edited_side"] == "A" else (b, a, pid))
    return out


def _paired_posts():
    """One row per post that carries a kept pair's image. An image can sit in several pairs (one edit, many reposts
    of the original); a post carrying an edited image is manipulated, whatever else that image matched."""
    by_img = {}
    for p in read_csv(POSTS / "image_posts.csv"):
        by_img.setdefault(p["img"], []).append(p)
    keep = {}
    for edited, original, pid in _kept():
        for img, label in ((edited, "manipulated"), (original, "authentic_matched")):
            for p in by_img.get(img, []):
                if p["post_id"] not in keep or (label == "manipulated" and keep[p["post_id"]]["label"] != label):
                    keep[p["post_id"]] = {**p, "label": label, "pair_id": pid}
    return list(keep.values())


def fresh_pool():
    """labels/fresh_pool.csv: candidate fresh posts, from the same communities as the manipulated posts, whose
    image has no look-alike anywhere in the collection. FRESH_POOL_FACTOR times as many as needed are drawn,
    because memes and screenshots are dropped after tagging."""
    rows = _paired_posts()
    need = {}
    for r in rows:
        if r["label"] == "manipulated":
            need[r["subreddit"]] = need.get(r["subreddit"], 0) + FRESH_POOL_FACTOR * FRESH_PER_MANIPULATED
    paired = {x for r in read_csv(PAIRS / "pairs.csv") for x in (r["img_a"], r["img_b"])}
    taken = {r["author"] for r in rows}
    posts = read_csv(POSTS / "image_posts.csv")
    random.Random(0).shuffle(posts)
    pool, seen = [], set()
    for p in posts:
        if (need.get(p["subreddit"], 0) > 0 and p["img"] not in paired and p["img"] not in seen
                and str(p["author"]).startswith("u_") and p["author"] not in taken and (IMAGES / p["img"]).exists()):
            need[p["subreddit"]] -= 1
            seen.add(p["img"])
            taken.add(p["author"])   # one fresh post per account, and never an account that is in a pair
            pool.append(p)
    write_csv(LABELS / "fresh_pool.csv", pool)
    print(f"fresh pool: {len(pool)} posts; still short in {sum(v > 0 for v in need.values())} communities")


def tag_fresh():
    """Picture type (photo, meme, screenshot, other) of each pooled fresh post. Resumable."""
    out = LABELS / "fresh_tags.csv"
    done = {r["post_id"] for r in read_csv(out)} if out.exists() else set()
    if not out.exists():
        out.write_text("post_id,picture_type\n")
    model, processor = load_model()
    for p in read_csv(LABELS / "fresh_pool.csv"):
        if p["post_id"] in done:
            continue
        try:
            word = ask(model, processor, [IMAGES / p["img"]], TAG_PROMPT, max_new_tokens=4, side=768).strip().lower()
        except Exception:
            continue
        word = next((w for w in ("photo", "meme", "screenshot", "other") if w in word), "other")
        with open(out, "a") as f:
            f.write(f"{p['post_id']},{word}\n")


def build_index():
    """One row per post: manipulated, authentic_matched (carries the other version), or authentic_fresh."""
    rows = _paired_posts()
    tags = {r["post_id"]: r["picture_type"] for r in read_csv(LABELS / "fresh_tags.csv")} \
        if (LABELS / "fresh_tags.csv").exists() else None
    need = {}
    for r in rows:
        if r["label"] == "manipulated":
            need[r["subreddit"]] = need.get(r["subreddit"], 0) + FRESH_PER_MANIPULATED
    pool = read_csv(LABELS / "fresh_pool.csv") if (LABELS / "fresh_pool.csv").exists() else []
    for p in pool:
        if need.get(p["subreddit"], 0) > 0 and (tags is None or tags.get(p["post_id"]) in FRESH_TYPES):
            need[p["subreddit"]] -= 1
            rows.append({**p, "label": "authentic_fresh", "pair_id": "",
                         "picture_type": tags.get(p["post_id"], "") if tags else ""})
    if tags is None and pool:
        print("note: fresh posts were not filtered by picture type (run 'tag' first)")
    write_csv(DATA / "index.csv", rows, ["post_id", "subreddit", "author", "created_utc", "img", "label", "pair_id",
                                         "picture_type", "crosspost_parent", "removed", "url"])
    print("index:", {k: sum(r["label"] == k for r in rows) for k in ("manipulated", "authentic_matched", "authentic_fresh")})


if __name__ == "__main__":
    steps = {"posts": get_posts, "images": fetch_images, "embed": embed_images, "pairs": find_pairs, "diff": diff_pairs,
             "judge": judge_pairs, "review": review_folder, "fresh": fresh_pool, "tag": tag_fresh, "index": build_index}
    for name in sys.argv[1:] or ["posts", "images", "pairs", "diff"]:
        steps[name]()
