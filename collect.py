"""Builds the dataset: Reddit posts -> images -> look-alike pairs -> pixel comparison -> model proposals ->
hand labels -> the dataset table.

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
    fresh    CPU           a pool of ordinary posts whose image has no look-alike anywhere in the collection
    tag      GPU           picture type of each pooled ordinary post, so memes and screenshots can be left out
    index    CPU           the dataset table: manipulated, authentic_matched, authentic_fresh

What comes after: detect.py scores every image with the forensic detector, graph.py builds account histories, the
graph and the features, and modeling.ipynb fits and compares the models.
"""
import csv
import hashlib
import html
import json
import os
import random
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np

from utils import DATA, MODELS, ROOT, archive, download, iter_csv, read_csv, read_jsonl, user_code, write_csv, write_jsonl

# ==================================================================================================================
# What is collected, and every setting the steps below use.
# ==================================================================================================================

# 1. Where the posts come from: 130 communities. The first run (19) was chosen by hand to cover different kinds of
#    picture sharing. The second run (111) follows what the first one showed: the edits people kept came mostly from
#    political communities (PoliticalHumor: 12.8 kept per 10,000 images; aww and food: none). So it adds political
#    communities country by country, film and celebrity communities, and communities about hoaxes and AI images.
#    Each one was checked in the archive first and kept only if it has at least 3 image posts a day.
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
HASH_MAX_BITS = 10        # two images are a pair if their hashes differ in at most this many bits
TEMPLATE_MAX = 10         # an image that matches more than this many others is a meme template, and is dropped
#    b) DINOv2 embedding: versions the hash misses (cropped, screenshotted, or changed over a large area).
EMBED_MODEL = "facebook/dinov2-base"   # one vector of 768 numbers per image; read from models/
EMBED_MIN_COSINE = 0.85   # two images are a pair if the cosine similarity of their vectors is at least this.
                          # Measured on the first run: exact reposts sit above 0.94, unrelated pictures below 0.32
                          # (99th percentile), and two thirds of the pairs kept by hand are at 0.85 or above.
EMBED_TOP_K = 5           # at most this many embedding matches per image, the closest first
EMBED_FLOOR = 0.80        # matches down to this similarity are saved, so the threshold above can be changed cheaply
EMBED_BATCH = 128         # images per pass through the GPU
EMBED_SAVE_EVERY = 20000  # images per saved part, so a stopped job can resume

# 3. Pixel comparison: line the two images up (ORB key points and a homography), subtract, threshold.
COMPARE_SIDE = 1024       # longest side, in pixels, at which two images are compared
PIXEL_CHANGE = 35         # a pixel counts as changed if its brightness differs by more than this (out of 255)
MIN_MATCHES = 15          # fewer matched key points than this, and the two images cannot be lined up
REPOST_MAX = 0.005        # under 0.5% of the pixels changed: a repost
EDIT_MAX = 0.40           # over 40% changed: not the same picture

# 4. Proposals: a vision-language model sees both versions and the outlined difference.
JUDGE_MODEL = "Qwen/Qwen3-VL-32B-Instruct"       # needs an 80 GB GPU; read from models/, never downloaded here
JUDGE_CRITERIA = ROOT / "prompts" / "judge.txt"  # what counts as a doctored picture, written by hand
REVIEW_REJECTED = 300     # this many pairs the model rejected are also shown to the person, to see what it misses

# 5. Dataset table. Only pairs a person kept become positives.
FRESH_PER_MANIPULATED = 18        # ordinary posts per manipulated post, from the same community,
                                  # so about one post in twenty is manipulated
FRESH_POOL_FACTOR = 8             # candidates drawn per ordinary post needed; most are dropped as memes or screenshots
FRESH_TYPES = ("photo", "other")  # picture types allowed for ordinary posts (no memes, no screenshots)

# One run can be narrowed from the shell, for example
#   MOZAR_SUBREDDITS=pics,aww MOZAR_AFTER=2026-10-08 MOZAR_BEFORE=2026-11-08 python collect.py posts
if os.environ.get("MOZAR_SUBREDDITS"):
    SUBREDDITS = os.environ["MOZAR_SUBREDDITS"].split(",")
else:
    SUBREDDITS = [name for group in COMMUNITIES.values() for name in group]
AFTER = os.environ.get("MOZAR_AFTER", WINDOW[0])
BEFORE = os.environ.get("MOZAR_BEFORE", WINDOW[1])

POSTS = DATA / "posts"
IMAGES = DATA / "images"
PAIRS = DATA / "pairs"
LABELS = DATA / "labels"
for folder in (POSTS, IMAGES, PAIRS / "outline", LABELS / "judge"):
    folder.mkdir(parents=True, exist_ok=True)

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")


def cpus():
    """CPUs this job may use: what Slurm gave it, or one when run by hand."""
    return int(os.environ.get("SLURM_CPUS_PER_TASK", 1))


# ==================================================================================================================
# Step 1. Posts
# ==================================================================================================================

def already_covered(subreddit):
    """True if the post files on disk already cover the whole period for this community.

    A community can arrive in several files, one per period, named <community>_<first day>_<last day>.jsonl.
    """
    periods = []
    for file in POSTS.glob(f"{subreddit}_*.jsonl"):
        match = re.fullmatch(re.escape(subreddit) + r"_(\d{4}-\d\d-\d\d)_(\d{4}-\d\d-\d\d)\.jsonl", file.name)
        if match:
            periods.append(match.groups())
    covered_until = AFTER
    for start, end in sorted(periods):
        if start <= covered_until:
            covered_until = max(covered_until, end)
    return covered_until >= BEFORE


def get_posts():
    """Every post in each community for the period, saved in full, one file per community."""
    for subreddit in SUBREDDITS:
        if already_covered(subreddit):
            continue
        posts_by_id = {}
        after = AFTER
        while True:   # the archive returns 100 posts per page, oldest first
            page = archive("/api/posts/search", subreddit=subreddit, after=after, before=BEFORE, sort="asc", limit=100)
            new_posts = [post for post in page if post["id"] not in posts_by_id]
            for post in new_posts:
                posts_by_id[post["id"]] = post
            print(f"  {subreddit}: {len(posts_by_id)} posts so far", flush=True)
            if len(page) < 100 or not new_posts:
                break
            after = int(page[-1]["created_utc"])
        write_jsonl(POSTS / f"{subreddit}_{AFTER}_{BEFORE}.jsonl", posts_by_id.values())
        print(f"{subreddit}: {len(posts_by_id)} posts")
    image_posts()


def image_url(post):
    """The post's image link, or None. Adult posts and animations are skipped; a gallery gives its first image."""
    if SKIP_ADULT and post.get("over_18"):
        return None
    url = html.unescape(post.get("url_overridden_by_dest") or post.get("url") or "")
    if post.get("is_gallery") and post.get("gallery_data") and post.get("media_metadata"):
        first_id = post["gallery_data"]["items"][0]["media_id"]
        first = post["media_metadata"].get(first_id) or {}
        if first.get("e") != "Image":
            return None
        extension = (first.get("m") or "image/jpg").split("/")[-1].replace("jpeg", "jpg")
        return f"https://i.redd.it/{first_id}.{extension}"
    if re.search(r"\.(jpe?g|png|webp)$", url.split("?")[0], re.I):
        return url
    if post.get("post_hint") == "image" and post.get("preview"):
        return html.unescape(post["preview"]["images"][0]["source"]["url"])
    return None


def image_file_name(url):
    """The file name an image is saved under, made from its link, so two posts sharing a link share a file."""
    path = url.split("?")[0]
    stem = re.sub(r"[^A-Za-z0-9]", "", path.split("/")[-1].rsplit(".", 1)[0])[:40]
    extension = re.search(r"\.(jpe?g|png|webp)", path, re.I)
    return stem + "." + (extension.group(1).lower() if extension else "jpg")


def image_posts():
    """posts/image_posts.csv: one row per post that carries an image.

    The raw post files are read only once: posts/image_posts.files lists the files already in the table, so a later
    call reads only the files that arrived since. Everything is streamed, never held in memory whole.
    """
    table = POSTS / "image_posts.csv"
    files_read_list = POSTS / "image_posts.files"
    new_table = POSTS / "image_posts.part"
    fields = ["post_id", "subreddit", "author", "created_utc", "url", "img", "crosspost_parent", "removed"]
    seen_post_ids, communities_in_table = set(), set()
    with open(new_table, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        # Copy the rows we already have. Two download periods can overlap, so a post is kept once.
        if table.exists():
            for row in iter_csv(table):
                if row["post_id"] not in seen_post_ids:
                    seen_post_ids.add(row["post_id"])
                    communities_in_table.add(row["subreddit"].lower())
                    writer.writerow(row)

        # Work out which raw files are already in the table.
        if files_read_list.exists():
            files_read = set(files_read_list.read_text().split("\n"))
        else:   # an older table without the list: every file of a community already in the table counts as read
            files_read = set()
            for file_path in POSTS.glob("*.jsonl"):
                community = re.sub(r"_\d{4}-\d\d-\d\d_\d{4}-\d\d-\d\d\.jsonl$", "", file_path.name).lower()
                if community in communities_in_table:
                    files_read.add(file_path.name)

        # Add the image posts of the new files.
        new_files = [file_path for file_path in sorted(POSTS.glob("*.jsonl")) if file_path.name not in files_read]
        for file_path in new_files:
            for post in read_jsonl(file_path):
                url = image_url(post)
                if not url or post["id"] in seen_post_ids:
                    continue
                seen_post_ids.add(post["id"])
                writer.writerow({
                    "post_id": post["id"],
                    "subreddit": post["subreddit"],
                    "author": user_code(post.get("author")),
                    "created_utc": int(post["created_utc"]),
                    "url": url,
                    "img": image_file_name(url),
                    "crosspost_parent": (post.get("crosspost_parent") or "").replace("t3_", ""),
                    "removed": post.get("removed_by_category") or "",
                })
    new_table.rename(table)
    files_read_list.write_text("\n".join(sorted(files_read | {file_path.name for file_path in new_files})))
    print(f"image posts: {len(seen_post_ids)} ({len(new_files)} new post files read)", flush=True)


# ==================================================================================================================
# Step 2. Images
# ==================================================================================================================

def fetch_images():
    """Download each distinct image once.

    Links that are gone are listed in images/missing.txt. A link that fails for another reason (a timeout, a busy
    server) is tried again on the next two runs before it is given up.
    """
    missing_file = IMAGES / "missing.txt"
    tries_file = IMAGES / "tries.json"
    gone = set(missing_file.read_text().split()) if missing_file.exists() else set()
    tries = json.loads(tries_file.read_text()) if tries_file.exists() else {}
    on_disk = {entry.name for entry in os.scandir(IMAGES)}   # one listing of the folder, not one check per image

    to_download = {}   # file name -> link
    for row in iter_csv(POSTS / "image_posts.csv"):
        if row["img"] not in on_disk and row["img"] not in gone:
            to_download[row["img"]] = row["url"]

    def download_one(name_and_url):
        name, url = name_and_url
        return download(url, IMAGES / name)

    with ThreadPoolExecutor(IMAGE_WORKERS) as pool:
        outcomes = list(pool.map(download_one, to_download.items()))

    newly_missing = []
    for name, outcome in zip(to_download, outcomes):
        if outcome is None:   # worth another try
            tries[name] = tries.get(name, 0) + 1
        if outcome is False or tries.get(name, 0) >= 3:
            newly_missing.append(name)
            tries.pop(name, None)
    tries_file.write_text(json.dumps(tries))
    with open(missing_file, "a") as file:
        file.writelines(name + "\n" for name in newly_missing)
    saved = sum(outcome is True for outcome in outcomes)
    print(f"downloaded {saved} of {len(to_download)}; gone {len(newly_missing)}; to retry {len(tries)}", flush=True)


# ==================================================================================================================
# Step 3. Look-alike pairs
# ==================================================================================================================

def image_files_on_disk():
    return [path.name for path in IMAGES.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES]


def embed_images():
    """A DINOv2 vector for every image on disk, then each image's closest other images -> pairs/embed_pairs.csv.

    The vectors are saved in parts, so a job that stops can resume. One GPU does both halves.
    """
    import torch
    from PIL import Image
    from transformers import AutoModel

    store = PAIRS / "embed"
    store.mkdir(exist_ok=True)
    model = AutoModel.from_pretrained(MODELS / EMBED_MODEL.split("/")[-1], dtype=torch.float16).cuda().eval()
    channel_mean = torch.tensor([0.485, 0.456, 0.406]).cuda()   # the normalization DINOv2 was trained with
    channel_std = torch.tensor([0.229, 0.224, 0.225]).cuda()

    def load(name):
        """The whole picture squeezed to 224 x 224, so a crop and its source still share most of their content."""
        try:
            image = Image.open(IMAGES / name)
            image.draft("RGB", (448, 448))   # lets a JPEG decode at reduced size, which saves most of the time
            return np.asarray(image.convert("RGB").resize((224, 224), Image.BICUBIC))
        except Exception:
            return None

    # Half 1: a vector for every image not embedded yet.
    already_embedded = {name for part in store.glob("*.npz") for name in np.load(part)["names"]}
    to_embed = sorted(name for name in image_files_on_disk() if name not in already_embedded)
    with ThreadPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as loader:
        for part_start in range(0, len(to_embed), EMBED_SAVE_EVERY):
            part_end = min(part_start + EMBED_SAVE_EVERY, len(to_embed))
            names, vectors = [], []
            for batch_start in range(part_start, part_end, EMBED_BATCH):
                batch_names = to_embed[batch_start:batch_start + EMBED_BATCH]
                pictures = loader.map(load, batch_names)
                batch = [(name, picture) for name, picture in zip(batch_names, pictures) if picture is not None]
                if not batch:
                    continue
                pixels = torch.from_numpy(np.stack([picture for _, picture in batch])).cuda().float() / 255
                pixels = ((pixels - channel_mean) / channel_std).permute(0, 3, 1, 2).half()
                with torch.no_grad():
                    output = model(pixel_values=pixels).pooler_output.float()
                    batch_vectors = torch.nn.functional.normalize(output, dim=1)
                names += [name for name, _ in batch]
                vectors.append(batch_vectors.half().cpu().numpy())
            if names:
                part_number = len(list(store.glob("*.npz")))
                np.savez(store / f"part_{part_number:04d}.npz", names=np.array(names), vectors=np.concatenate(vectors))
            print(f"embedded {part_end} of {len(to_embed)} new images", flush=True)

    # Half 2: every image against every other, a block of 1,024 at a time; keep each image's closest matches.
    parts = [np.load(part) for part in sorted(store.glob("*.npz"))]
    names = np.concatenate([part["names"] for part in parts])
    all_vectors = torch.from_numpy(np.concatenate([part["vectors"] for part in parts])).cuda()
    matches = {}   # (image a, image b) -> cosine similarity
    for block_start in range(0, len(names), 1024):
        similarity = (all_vectors[block_start:block_start + 1024] @ all_vectors.T).float()
        rows = torch.arange(similarity.shape[0])
        similarity[rows, rows + block_start] = -1   # an image does not match itself
        best_scores, best_columns = similarity.topk(EMBED_TOP_K, dim=1)
        for row, rank in (best_scores >= EMBED_FLOOR).nonzero().tolist():
            image_a, image_b = sorted((str(names[block_start + row]), str(names[best_columns[row, rank]])))
            matches[(image_a, image_b)] = round(best_scores[row, rank].item(), 4)
    rows_out = [{"img_a": a, "img_b": b, "cosine": cosine} for (a, b), cosine in matches.items()]
    write_csv(PAIRS / "embed_pairs.csv", rows_out, ["img_a", "img_b", "cosine"])
    strong = sum(cosine >= EMBED_MIN_COSINE for cosine in matches.values())
    print(f"embedding matches saved (cosine >= {EMBED_FLOOR}): {len(matches)} among {len(names)} images; "
          f"{strong} at or above {EMBED_MIN_COSINE}")


def hash_one(name):
    """Perceptual hash and size of one image. Near-blank images are marked 'flat', because they match everything."""
    import imagehash
    from PIL import Image
    try:
        image = Image.open(IMAGES / name).convert("RGB")
        brightness_spread = float(np.asarray(image.convert("L").resize((64, 64))).std())
        flat = brightness_spread < 12
        return {"img": name, "phash": str(imagehash.phash(image)), "w": image.width, "h": image.height, "flat": int(flat)}
    except Exception:
        return {"img": name, "phash": "", "w": 0, "h": 0, "flat": 1}


def find_pairs():
    """Look-alike pairs -> pairs/pairs.csv.

    Pairs whose perceptual hashes differ in at most HASH_MAX_BITS of 64 bits, plus the embedding's matches
    (embed_pairs.csv) that the hash did not already find.
    """
    # Hash every image that has no hash yet. This is the slow part, so it uses one image per CPU.
    hashes_file = PAIRS / "hashes.csv"
    hashes = {row["img"]: row for row in read_csv(hashes_file)} if hashes_file.exists() else {}
    not_hashed = sorted(name for name in image_files_on_disk() if name not in hashes)
    with Pool(cpus()) as pool:
        for row in pool.imap(hash_one, not_hashed, chunksize=64):
            hashes[row["img"]] = row
    write_csv(hashes_file, hashes.values(), ["img", "phash", "w", "h", "flat"])

    # Compare every hash with every later one.
    usable = [row for row in hashes.values() if row["phash"] and row["flat"] in (0, "0")]
    names = [row["img"] for row in usable]
    bits = np.array([int(row["phash"], 16) for row in usable], dtype=np.uint64)
    pairs = []   # (image a, image b, bits that differ; blank for an embedding match)
    for i in range(len(bits) - 1):
        differing_bits = np.bitwise_count(bits[i] ^ bits[i + 1:])
        for j in np.nonzero(differing_bits <= HASH_MAX_BITS)[0]:
            pairs.append((names[i], names[i + 1 + j], int(differing_bits[j])))
    hash_pair_count = len(pairs)

    # An image that matches many others by hash is usually a meme template or a screenshot style.
    matches_per_image = {}
    for image_a, image_b, _ in pairs:
        matches_per_image[image_a] = matches_per_image.get(image_a, 0) + 1
        matches_per_image[image_b] = matches_per_image.get(image_b, 0) + 1

    # Add the embedding's matches, unless the hash already has them or an image is blank.
    found_by_hash = {frozenset(pair[:2]) for pair in pairs}
    usable_names = set(names)
    if (PAIRS / "embed_pairs.csv").exists():
        for row in read_csv(PAIRS / "embed_pairs.csv"):
            if (float(row["cosine"]) >= EMBED_MIN_COSINE
                    and frozenset((row["img_a"], row["img_b"])) not in found_by_hash
                    and row["img_a"] in usable_names and row["img_b"] in usable_names):
                pairs.append((row["img_a"], row["img_b"], ""))

    # Pair numbers never change between runs, so labels keep pointing at the same pictures.
    pair_ids = {}
    if (PAIRS / "pairs.csv").exists():
        pair_ids = {(row["img_a"], row["img_b"]): row["pair_id"] for row in read_csv(PAIRS / "pairs.csv")}
    next_number = max((int(pair_id[1:]) for pair_id in pair_ids.values()), default=-1) + 1

    rows = []
    for image_a, image_b, differing in pairs:
        is_template = (matches_per_image.get(image_a, 0) > TEMPLATE_MAX
                       or matches_per_image.get(image_b, 0) > TEMPLATE_MAX)
        if is_template:
            continue
        if (image_a, image_b) not in pair_ids:
            pair_ids[(image_a, image_b)] = f"p{next_number:05d}"
            next_number += 1
        rows.append({"pair_id": pair_ids[(image_a, image_b)], "img_a": image_a, "img_b": image_b, "bits": differing})
    write_csv(PAIRS / "pairs.csv", rows, ["pair_id", "img_a", "img_b", "bits"])

    from_embedding = sum(row["bits"] == "" for row in rows)
    templates_dropped = hash_pair_count - (len(rows) - from_embedding)
    print(f"hashed {len(usable)} usable images; look-alike pairs: {len(rows)}, of which {from_embedding} "
          f"from the embedding (dropped {templates_dropped} template matches)")


# ==================================================================================================================
# Step 4. Pixel comparison
# ==================================================================================================================

def load_for_comparison(path):
    """An image, shrunk so that its longest side is at most COMPARE_SIDE pixels."""
    import cv2
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    scale = COMPARE_SIDE / max(image.shape[:2])
    if scale < 1:
        return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def line_up(gray_a, gray_b):
    """The homography that moves image B onto image A, and how many key points agreed with it.

    Uses ORB key points matched between the two images and RANSAC. If the images cannot be lined up, B is simply
    stretched to A's size.
    """
    import cv2
    height_a, width_a = gray_a.shape
    homography, agreeing_points = None, 0
    orb = cv2.ORB_create(4000)
    points_a, descriptors_a = orb.detectAndCompute(gray_a, None)
    points_b, descriptors_b = orb.detectAndCompute(gray_b, None)
    if descriptors_a is not None and descriptors_b is not None and len(points_a) > 20 and len(points_b) > 20:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(matcher.match(descriptors_b, descriptors_a), key=lambda match: match.distance)[:800]
        if len(matches) >= MIN_MATCHES:
            source = np.float32([points_b[match.queryIdx].pt for match in matches])
            target = np.float32([points_a[match.trainIdx].pt for match in matches])
            homography, inlier_mask = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
            agreeing_points = int(inlier_mask.sum()) if inlier_mask is not None else 0
    if homography is None or agreeing_points < MIN_MATCHES:
        homography = np.array([[width_a / gray_b.shape[1], 0, 0],
                               [0, height_a / gray_b.shape[0], 0],
                               [0, 0, 1]], dtype=np.float64)
    return homography, agreeing_points


def changed_regions(changed, height, width):
    """Boxes (x, y, w, h) around the changed pixels. Nearby changes are merged, so the outline shows a few large
    boxes rather than many small ones."""
    import cv2
    merge_distance = max(15, int(0.06 * max(height, width)))
    grouped = cv2.dilate(changed, np.ones((merge_distance, merge_distance), np.uint8))
    count, component_of_pixel, boxes, _ = cv2.connectedComponentsWithStats(grouped)
    regions = []
    for component, (x, y, w, h, _) in enumerate(boxes[1:], start=1):   # component 0 is the background
        if changed[component_of_pixel == component].sum() >= 0.001 * height * width:
            regions.append((int(x), int(y), int(w), int(h)))
    return regions


def compare(path_a, path_b):
    """Line image B up on image A, subtract, and describe what changed.

    Returns a summary (share of pixels changed, share of A that B covers, agreeing key points, and the kind:
    repost, caption, edit or unrelated) and what is needed to draw the outline.
    """
    import cv2
    image_a, image_b = load_for_comparison(path_a), load_for_comparison(path_b)
    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)
    height, width = gray_a.shape
    homography, agreeing_points = line_up(gray_a, gray_b)

    # Compare only the part of A that B covers once it is lined up (a crop is not a change).
    b_on_a = cv2.warpPerspective(gray_b, homography, (width, height))
    covered = cv2.warpPerspective(np.full_like(gray_b, 255), homography, (width, height)) > 0
    covered = cv2.erode(covered.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    difference = cv2.absdiff(cv2.GaussianBlur(gray_a, (5, 5), 0), cv2.GaussianBlur(b_on_a, (5, 5), 0))
    changed = ((difference > PIXEL_CHANGE) & covered).astype(np.uint8)
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))   # remove isolated specks
    overlap = covered.mean()
    share_changed = changed.sum() / max(covered.sum(), 1)
    regions = changed_regions(changed, height, width)

    if overlap < 0.5 or (agreeing_points < MIN_MATCHES and share_changed >= REPOST_MAX):
        kind = "unrelated"   # could not line them up: different pictures
    elif share_changed < REPOST_MAX:
        kind = "repost"
    elif share_changed > EDIT_MAX:
        kind = "unrelated"
    else:
        rows_changed, columns_changed = np.nonzero(changed)
        wide = columns_changed.max() - columns_changed.min() > 0.6 * width
        short = rows_changed.max() - rows_changed.min() < 0.3 * height
        at_top_or_bottom = rows_changed.min() < 0.08 * height or rows_changed.max() > 0.92 * height
        kind = "caption" if wide and short and at_top_or_bottom else "edit"

    summary = {"changed": round(float(share_changed), 4), "overlap": round(float(overlap), 3),
               "inliers": agreeing_points, "kind": kind}
    return summary, (image_a, image_b, homography, regions)


def save_outlined(image, boxes, path):
    """Save a copy of the image with red boxes drawn around the changed regions."""
    import cv2
    outlined = image.copy()
    for box in boxes:
        cv2.polylines(outlined, [np.int32(box)], True, (0, 0, 255), 4)
    cv2.imwrite(str(path), outlined, [cv2.IMWRITE_JPEG_QUALITY, 92])


def diff_one(pair):
    """Compare one pair (a row of pairs.csv); for an edit candidate, save both images with the change outlined."""
    import cv2
    try:
        summary, (image_a, image_b, homography, regions) = compare(IMAGES / pair["img_a"], IMAGES / pair["img_b"])
    except Exception as error:
        summary = {"changed": "", "overlap": "", "inliers": "", "kind": f"error:{type(error).__name__}"}
        regions = []
    if summary["kind"] == "edit":
        boxes_on_a = [np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]) for x, y, w, h in regions]
        a_to_b = np.linalg.inv(homography)   # the same boxes, moved back onto image B
        boxes_on_b = [cv2.perspectiveTransform(box.reshape(-1, 1, 2), a_to_b).reshape(-1, 2) for box in boxes_on_a]
        save_outlined(image_a, boxes_on_a, PAIRS / "outline" / f"{pair['pair_id']}_a.jpg")
        save_outlined(image_b, boxes_on_b, PAIRS / "outline" / f"{pair['pair_id']}_b.jpg")
    return {**pair, **summary}


def diff_pairs():
    """Sort every look-alike pair into repost, caption, unrelated or edit -> pairs/diff.csv.

    Uses every CPU the job was given, and saves as it goes.
    """
    results_file = PAIRS / "diff.csv"
    fields = ["pair_id", "img_a", "img_b", "bits", "changed", "overlap", "inliers", "kind"]
    compared = {row["pair_id"]: row for row in read_csv(results_file)} if results_file.exists() else {}
    to_compare = [row for row in read_csv(PAIRS / "pairs.csv") if row["pair_id"] not in compared]
    with Pool(cpus()) as pool:
        for count, row in enumerate(pool.imap_unordered(diff_one, to_compare, chunksize=16), start=1):
            compared[row["pair_id"]] = row
            if count % 5000 == 0:
                write_csv(results_file, compared.values(), fields)
                print(f"compared {count} of {len(to_compare)} new pairs", flush=True)
    write_csv(results_file, compared.values(), fields)
    kinds = {}
    for row in compared.values():
        kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
    print("pair kinds:", kinds)


def edit_candidates():
    """The rows of diff.csv sorted as edits."""
    return [row for row in read_csv(PAIRS / "diff.csv") if row["kind"] == "edit"]


# ==================================================================================================================
# Step 5. Proposals from the vision-language model (GPU)
# ==================================================================================================================
#
# The model sees three images and one prompt. The prompt is a fixed opening, the criteria (prompts/judge.txt: what
# counts as a doctored picture), and a fixed answer format, so every answer can be read the same way.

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


def judge_prompt():
    return JUDGE_OPENING + "\n" + JUDGE_CRITERIA.read_text().strip() + "\n" + JUDGE_FORMAT


def load_model():
    """The vision-language model and its processor, from models/."""
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    local_copy = MODELS / JUDGE_MODEL.split("/")[-1]
    model = Qwen3VLForConditionalGeneration.from_pretrained(local_copy, dtype=torch.bfloat16, device_map="cuda")
    return model, AutoProcessor.from_pretrained(local_copy)


def ask(model, processor, images, question, max_new_tokens=300, side=1024):
    """One question to the model about zero or more images (file paths). Returns its reply as text."""
    import torch
    from PIL import Image
    content = []
    for path in images:
        image = Image.open(path).convert("RGB")
        image.thumbnail((side, side))
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": question})
    inputs = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                           add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt").to(model.device)
    with torch.no_grad():
        answer_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new_ids = answer_ids[:, inputs.input_ids.shape[1]:]   # drop the question, keep the answer
    return processor.batch_decode(new_ids, skip_special_tokens=True)[0]


def b_first(pair_id):
    """Whether image B is shown first. Fixed per pair by a hash, so the edited one is first about half the time.

    Our first prompt showed each pair in both orders, and the model said "Image 2" in both for 3,327 pairs.
    """
    return int(hashlib.sha1(("order|" + pair_id).encode()).hexdigest(), 16) % 2 == 1


def judge_one(model, processor, pair):
    """Ask about one pair (a row of diff.csv).

    Returns whether to keep it, which side was edited ('A', 'B' or ''), and the model's full answer.
    """
    flip = b_first(pair["pair_id"])
    first, second = (pair["img_b"], pair["img_a"]) if flip else (pair["img_a"], pair["img_b"])
    outlined_first = PAIRS / "outline" / f"{pair['pair_id']}_{'b' if flip else 'a'}.jpg"
    reply = ask(model, processor, [IMAGES / first, IMAGES / second, outlined_first], judge_prompt())
    json_part = re.search(r"\{.*\}", reply, re.S)
    try:
        answer = json.loads(json_part.group(0)) if json_part else {}
    except json.JSONDecodeError:
        answer = {}
    if not isinstance(answer, dict):
        answer = {}
    picked = str(answer.get("edited_image", "")).strip()
    if picked == "1":
        edited_side = "B" if flip else "A"
    elif picked == "2":
        edited_side = "A" if flip else "B"
    else:
        edited_side = ""
    keep = str(answer.get("keep", "")).strip().lower() == "yes"
    return keep, edited_side, answer


def judge_pairs():
    """Ask the model once about every edit candidate no person has labeled yet -> labels/judge/*.jsonl.

    Several GPU jobs can share the work: MOZAR_SHARD=2/6 takes the third of six equal parts and writes its own file.
    The most promising candidates go first (the two versions line up well and 1% to 30% of the pixels changed), so a
    job that stops early has still covered the pairs most likely to be kept.
    """
    part, parts = (int(number) for number in os.environ.get("MOZAR_SHARD", "0/1").split("/"))
    prompt_version = hashlib.sha1(judge_prompt().encode()).hexdigest()[:8]
    answered = {answer["pair_id"] for file in (LABELS / "judge").glob("*.jsonl") for answer in read_jsonl(file)
                if answer["prompt"] == prompt_version}
    output = LABELS / "judge" / f"part_{part}_of_{parts}.jsonl"
    labeled_by_hand = hand_labels()

    def in_this_part(pair_id):
        return int(hashlib.sha1(pair_id.encode()).hexdigest(), 16) % parts == part

    def promising(pair):
        return int(pair["inliers"] or 0) >= 200 and 0.01 <= float(pair["changed"] or 0) <= 0.30

    to_judge = [pair for pair in edit_candidates()
                if pair["pair_id"] not in answered and pair["pair_id"] not in labeled_by_hand
                and in_this_part(pair["pair_id"])]
    to_judge.sort(key=lambda pair: not promising(pair))
    print(f"part {part} of {parts}: {len(to_judge)} pairs to judge", flush=True)

    model, processor = load_model()
    for pair in to_judge:
        try:
            keep, edited_side, answer = judge_one(model, processor, pair)
        except Exception as error:   # an unreadable image must not stop a long job
            keep, edited_side, answer = False, "", {"error": type(error).__name__}
        with open(output, "a") as file:
            file.write(json.dumps({"pair_id": pair["pair_id"], "prompt": prompt_version, "keep": keep,
                                   "edited_side": edited_side, "answer": answer}) + "\n")
        print(pair["pair_id"], "keep" if keep else "no", edited_side, answer.get("kind"), flush=True)


def proposals():
    """pair_id -> the model's latest answer."""
    latest = {}
    for file in sorted((LABELS / "judge").glob("*.jsonl")):
        for answer in read_jsonl(file):
            latest[answer["pair_id"]] = answer
    return latest


def hand_labels():
    """pair_id -> the person's decision from the labeling page: verdict (keep, reject, maybe) and edited_side."""
    path = LABELS / "hand_labels.csv"
    return {row["pair_id"]: row for row in read_csv(path)} if path.exists() else {}


# ==================================================================================================================
# Step 6. Folder for the labeling page
# ==================================================================================================================

def review_folder():
    """data/review/: the pairs a person still has to look at, for the page in labeling/.

    First every pair the model proposed, then a random REVIEW_REJECTED of those it rejected.
    """
    import cv2
    model_answers, labeled_by_hand = proposals(), hand_labels()
    waiting = [pair for pair in edit_candidates()
               if pair["pair_id"] in model_answers and pair["pair_id"] not in labeled_by_hand]
    proposed = [pair for pair in waiting if model_answers[pair["pair_id"]]["keep"]]
    rejected = [pair for pair in waiting if not model_answers[pair["pair_id"]]["keep"]]
    random.Random(0).shuffle(rejected)

    folder = DATA / "review"
    (folder / "img").mkdir(parents=True, exist_ok=True)
    listed = []
    for group, group_pairs in (("proposed", proposed), ("rejected sample", rejected[:REVIEW_REJECTED])):
        for pair in group_pairs:
            pair_id = pair["pair_id"]
            answer = model_answers[pair_id]
            for side in "ab":
                outlined = folder / "img" / f"{pair_id}_{side}.jpg"
                clean = folder / "img" / f"{pair_id}_{side}_clean.jpg"
                if not outlined.exists():
                    shutil.copy(PAIRS / "outline" / f"{pair_id}_{side}.jpg", outlined)
                if not clean.exists():
                    picture = load_for_comparison(IMAGES / pair["img_" + side])
                    cv2.imwrite(str(clean), picture, [cv2.IMWRITE_JPEG_QUALITY, 85])
            listed.append({"id": pair_id, "folder": "img", "a": pair["img_a"], "b": pair["img_b"], "group": group,
                           "type": answer["answer"].get("kind", ""), "changed": float(pair["changed"]),
                           "model_side": answer["edited_side"], "evidence": [str(answer["answer"].get("change", ""))]})
    # The page reads this list. It holds no usernames and no posting times.
    (folder / "pairs.js").write_text("window.PAIRS = " + json.dumps(listed) + ";\n")
    shown_rejected = min(len(rejected), REVIEW_REJECTED)
    print(f"review folder: {len(proposed)} proposed, {shown_rejected} of {len(rejected)} rejected -> {folder}")


# ==================================================================================================================
# Step 7. The dataset table
# ==================================================================================================================

def kept_pairs():
    """Pairs a person kept, as (edited image, original image, pair_id)."""
    pairs = {row["pair_id"]: row for row in read_csv(PAIRS / "diff.csv")}
    kept = []
    for pair_id, label in hand_labels().items():
        if label["verdict"] == "keep" and label["edited_side"] in ("A", "B") and pair_id in pairs:
            image_a, image_b = pairs[pair_id]["img_a"], pairs[pair_id]["img_b"]
            if label["edited_side"] == "A":
                kept.append((image_a, image_b, pair_id))
            else:
                kept.append((image_b, image_a, pair_id))
    return kept


def paired_posts():
    """One row per post that carries a kept pair's image, labeled manipulated or authentic_matched.

    An image can sit in several pairs (one edit, many reposts of the original); a post that carries an edited
    image is manipulated, whatever else that image matched.
    """
    posts_by_image = {}
    for post in read_csv(POSTS / "image_posts.csv"):
        posts_by_image.setdefault(post["img"], []).append(post)
    rows_by_post = {}
    for edited, original, pair_id in kept_pairs():
        for image, label in ((edited, "manipulated"), (original, "authentic_matched")):
            for post in posts_by_image.get(image, []):
                existing = rows_by_post.get(post["post_id"])
                if existing is None or (label == "manipulated" and existing["label"] != label):
                    rows_by_post[post["post_id"]] = {**post, "label": label, "pair_id": pair_id}
    return list(rows_by_post.values())


def ordinary_posts_needed(rows, per_manipulated):
    """community -> how many ordinary posts it still needs."""
    needed = {}
    for row in rows:
        if row["label"] == "manipulated":
            needed[row["subreddit"]] = needed.get(row["subreddit"], 0) + per_manipulated
    return needed


def fresh_pool():
    """labels/fresh_pool.csv: candidate ordinary posts.

    They come from the same communities as the manipulated posts, and their image has no look-alike anywhere in
    the collection. FRESH_POOL_FACTOR times as many as needed are drawn, because memes and screenshots are dropped
    after tagging. One ordinary post per account, and never an account that is in a pair.
    """
    rows = paired_posts()
    needed = ordinary_posts_needed(rows, FRESH_POOL_FACTOR * FRESH_PER_MANIPULATED)
    images_in_a_pair = {image for row in read_csv(PAIRS / "pairs.csv") for image in (row["img_a"], row["img_b"])}
    accounts_used = {row["author"] for row in rows}
    posts = read_csv(POSTS / "image_posts.csv")
    random.Random(0).shuffle(posts)
    pool, images_used = [], set()
    for post in posts:
        if (needed.get(post["subreddit"], 0) > 0
                and post["img"] not in images_in_a_pair
                and post["img"] not in images_used
                and str(post["author"]).startswith("u_")          # not a deleted account
                and post["author"] not in accounts_used
                and (IMAGES / post["img"]).exists()):
            needed[post["subreddit"]] -= 1
            images_used.add(post["img"])
            accounts_used.add(post["author"])
            pool.append(post)
    write_csv(LABELS / "fresh_pool.csv", pool)
    short = sum(count > 0 for count in needed.values())
    print(f"fresh pool: {len(pool)} posts; still short in {short} communities")


def tag_fresh():
    """Picture type (photo, meme, screenshot, other) of each pooled ordinary post -> labels/fresh_tags.csv.
    Resumable."""
    tags_file = LABELS / "fresh_tags.csv"
    tagged = {row["post_id"] for row in read_csv(tags_file)} if tags_file.exists() else set()
    if not tags_file.exists():
        tags_file.write_text("post_id,picture_type\n")
    model, processor = load_model()
    for post in read_csv(LABELS / "fresh_pool.csv"):
        if post["post_id"] in tagged:
            continue
        try:
            reply = ask(model, processor, [IMAGES / post["img"]], TAG_PROMPT, max_new_tokens=4, side=768)
        except Exception:
            continue
        reply = reply.strip().lower()
        picture_type = next((word for word in ("photo", "meme", "screenshot", "other") if word in reply), "other")
        with open(tags_file, "a") as file:
            file.write(f"{post['post_id']},{picture_type}\n")


def build_index():
    """data/index.csv: one row per post, labeled manipulated, authentic_matched (carries the unedited version of a
    kept pair) or authentic_fresh (an ordinary post)."""
    rows = paired_posts()
    tags_file = LABELS / "fresh_tags.csv"
    tags = {row["post_id"]: row["picture_type"] for row in read_csv(tags_file)} if tags_file.exists() else None
    needed = ordinary_posts_needed(rows, FRESH_PER_MANIPULATED)
    pool = read_csv(LABELS / "fresh_pool.csv") if (LABELS / "fresh_pool.csv").exists() else []
    for post in pool:
        allowed_type = tags is None or tags.get(post["post_id"]) in FRESH_TYPES
        if needed.get(post["subreddit"], 0) > 0 and allowed_type:
            needed[post["subreddit"]] -= 1
            picture_type = tags.get(post["post_id"], "") if tags else ""
            rows.append({**post, "label": "authentic_fresh", "pair_id": "", "picture_type": picture_type})
    if tags is None and pool:
        print("note: ordinary posts were not filtered by picture type (run 'tag' first)")
    write_csv(DATA / "index.csv", rows, ["post_id", "subreddit", "author", "created_utc", "img", "label", "pair_id",
                                         "picture_type", "crosspost_parent", "removed", "url"])
    counts = {label: sum(row["label"] == label for row in rows)
              for label in ("manipulated", "authentic_matched", "authentic_fresh")}
    print("index:", counts)


STEPS = {"posts": get_posts, "images": fetch_images, "embed": embed_images, "pairs": find_pairs, "diff": diff_pairs,
         "judge": judge_pairs, "review": review_folder, "fresh": fresh_pool, "tag": tag_fresh, "index": build_index}

if __name__ == "__main__":
    for step in sys.argv[1:] or ["posts", "images", "pairs", "diff"]:
        STEPS[step]()
