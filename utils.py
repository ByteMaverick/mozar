"""Shared helpers: where the data lives, the polite archive client, the image downloader, file helpers."""
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / os.environ.get("MOZAR_DATA", "data")   # MOZAR_DATA=sample_data reads the small sample in the repository
MODELS = ROOT / "models"                             # model weights, copied here once (GPU nodes have no internet)
RESULTS = ROOT / os.environ.get("MOZAR_RESULTS", "results")   # score tables and the filled-in notebook

ARCHIVE = "https://arctic-shift.photon-reddit.com"   # public archive of Reddit; Reddit's own API is not used
ARCHIVE_GAP = 1.5                                    # seconds between archive requests
UA = "academic-research/0.1 (course project, one request per 1.5 s)"
_last = [0.0]


def archive(path, **params):
    """GET an archive endpoint, at most one request per ARCHIVE_GAP seconds. Returns the 'data' list."""
    url = ARCHIVE + path + "?" + urllib.parse.urlencode(params)
    for attempt in range(6):
        wait = ARCHIVE_GAP - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.load(r).get("data") or []
        except urllib.error.HTTPError as e:
            if e.code in (422, 429, 500, 502, 503, 504):
                print(f"  archive HTTP {e.code}, retrying ({attempt + 1}/6)", flush=True)
                time.sleep(15 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:  # ValueError: cut-off JSON
            print(f"  archive {type(e).__name__}, retrying ({attempt + 1}/6)", flush=True)
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"archive request kept failing: {url}")


def download(url, dest):
    """Download one file. True on success, False if the image is gone for good, None if it is worth another try."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r:
            body = r.read()
            if r.geturl().endswith("removed.png") or len(body) < 2000:
                return False  # Reddit serves a placeholder for deleted images
        tmp = Path(str(dest) + ".part")
        tmp.write_bytes(body)
        tmp.rename(dest)
        return True
    except urllib.error.HTTPError as e:
        return False if e.code in (403, 404, 410) else None
    except Exception:
        return None


def user_code(name):
    """Stable code for an account. Real names stay only in the raw post files on the cluster."""
    if name in (None, "[deleted]", "AutoModerator"):
        return name
    return "u_" + hashlib.sha1(("mozar|" + name).encode()).hexdigest()[:12]


def read_csv(path):
    import csv
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    import csv
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else [])
    tmp = Path(str(path) + ".part")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.rename(path)


def read_jsonl(path):
    """The records of a .jsonl file, one at a time (the post files are too large to load whole)."""
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def iter_csv(path):
    """The rows of a CSV file as dicts, one at a time."""
    import csv
    with open(path, newline="") as f:
        yield from csv.DictReader(f)


def write_jsonl(path, rows):
    tmp = Path(str(path) + ".part")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.rename(path)
