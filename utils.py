"""Shared helpers: where the data lives, the archive client, the image downloader, and small file helpers."""
import csv
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# Folders. MOZAR_DATA=sample_data points every script at the small sample that ships with the repository.
ROOT = Path(__file__).resolve().parent
DATA = ROOT / os.environ.get("MOZAR_DATA", "data")
MODELS = ROOT / "models"                                      # model weights, copied here once (GPU nodes have no internet)
RESULTS = ROOT / os.environ.get("MOZAR_RESULTS", "results")   # score tables and the filled-in notebook

# The Arctic Shift archive of Reddit. Reddit's own API is not used.
ARCHIVE = "https://arctic-shift.photon-reddit.com"
SECONDS_BETWEEN_REQUESTS = 1.5   # the archive is shared, so we ask politely
USER_AGENT = "academic-research/0.1 (course project, one request per 1.5 s)"
RETRY_CODES = (422, 429, 500, 502, 503, 504)   # HTTP errors that usually go away if we wait
ATTEMPTS = 6

last_request_time = 0.0


def archive(path, **params):
    """Ask the archive for one page of results and return its 'data' list.

    Waits so that requests are at least SECONDS_BETWEEN_REQUESTS apart, and retries when the archive is busy.
    """
    global last_request_time
    url = ARCHIVE + path + "?" + urllib.parse.urlencode(params)
    for attempt in range(1, ATTEMPTS + 1):
        wait = SECONDS_BETWEEN_REQUESTS - (time.time() - last_request_time)
        if wait > 0:
            time.sleep(wait)
        last_request_time = time.time()
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.load(response).get("data") or []
        except urllib.error.HTTPError as error:
            if error.code not in RETRY_CODES:
                raise
            print(f"  archive HTTP {error.code}, retrying ({attempt}/{ATTEMPTS})", flush=True)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:   # ValueError: JSON cut off
            print(f"  archive {type(error).__name__}, retrying ({attempt}/{ATTEMPTS})", flush=True)
        time.sleep(15 * attempt)
    raise RuntimeError(f"archive request kept failing: {url}")


def download(url, destination):
    """Download one image.

    Returns True if it was saved, False if the image is gone for good, and None if it is worth trying again later.
    """
    try:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read()
            # Reddit answers a deleted image with a small placeholder picture instead of an error.
            if response.geturl().endswith("removed.png") or len(body) < 2000:
                return False
        partial_file = Path(str(destination) + ".part")
        partial_file.write_bytes(body)
        partial_file.rename(destination)   # the file appears only once it is complete
        return True
    except urllib.error.HTTPError as error:
        gone_for_good = error.code in (403, 404, 410)
        return False if gone_for_good else None
    except Exception:
        return None


def user_code(username):
    """A stable code for an account, so real usernames never leave the raw post files on the cluster."""
    if username in (None, "[deleted]", "AutoModerator"):
        return username
    return "u_" + hashlib.sha1(("mozar|" + username).encode()).hexdigest()[:12]


def read_csv(path):
    """All rows of a CSV file, as a list of dicts."""
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def iter_csv(path):
    """The rows of a CSV file as dicts, one at a time (for tables too large to load whole)."""
    with open(path, newline="") as file:
        yield from csv.DictReader(file)


def write_csv(path, rows, fields=None):
    """Write rows (dicts) to a CSV file. The file is replaced only once it is complete."""
    rows = list(rows)
    if fields is None:
        fields = list(rows[0]) if rows else []
    partial_file = Path(str(path) + ".part")
    with open(partial_file, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    partial_file.rename(path)


def read_jsonl(path):
    """The records of a .jsonl file, one at a time (the raw post files are too large to load whole)."""
    with open(path) as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, records):
    """Write records to a .jsonl file, one per line. The file is replaced only once it is complete."""
    partial_file = Path(str(path) + ".part")
    with open(partial_file, "w") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")
    partial_file.rename(path)
