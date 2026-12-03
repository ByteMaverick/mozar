"""Labeling page for edit candidates: keep, reject or maybe, one pair at a time.

Put the folder made by `python collect.py review` (data/review: pairs.js and img/) next to this file.

Run:  python3 server.py     then open http://127.0.0.1:8765
Each decision is saved at once to hand_labels.csv in this folder:
  pair_id, verdict (keep, reject or maybe), edited_side (A or B, for kept pairs), edited_img, saved_at
The page stops when TARGET different edited images have been kept. Copy hand_labels.csv to data/labels/ afterwards.
"""
import csv
import json
import os
import re
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS_FILE = HERE / "hand_labels.csv"
FIELDS = ["pair_id", "verdict", "edited_side", "edited_img", "saved_at"]
TARGET = 500   # stop once this many different edited images have been kept
PORT = 8765


def load_pairs():
    """The pairs listed in pairs.js whose two pictures are in this folder."""
    text = (HERE / "pairs.js").read_text()
    pairs = json.loads(text[text.index("["):text.rindex("]") + 1])
    ready = []
    for pair in pairs:
        picture_a = HERE / pair["folder"] / f"{pair['id']}_a_clean.jpg"
        picture_b = HERE / pair["folder"] / f"{pair['id']}_b_clean.jpg"
        if picture_a.exists() and picture_b.exists():
            ready.append(pair)
    return ready


def load_labels():
    """pair_id -> the decision saved earlier, if any."""
    if not LABELS_FILE.exists():
        return {}
    with open(LABELS_FILE, newline="") as file:
        return {row["pair_id"]: row for row in csv.DictReader(file)}


def save_labels():
    """Write every decision to hand_labels.csv. The file is replaced only once it is complete."""
    partial_file = LABELS_FILE.with_suffix(".tmp")
    with open(partial_file, "w", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(labels.values())
    os.replace(partial_file, LABELS_FILE)


def is_valid(pair_id, verdict, side, image):
    """A decision from the page is saved only if every field has an expected value."""
    return bool(re.fullmatch(r"p\d+", str(pair_id))
                and verdict in ("keep", "reject", "maybe", "")   # "" means the decision was undone
                and side in ("A", "B", "")
                and re.fullmatch(r"[A-Za-z0-9.]{0,60}", str(image))
                and (verdict != "keep" or (side and image)))       # a kept pair must say which side was edited


labels = load_labels()


class Handler(SimpleHTTPRequestHandler):
    """Serves the page and its pictures, sends the current state, and saves each decision."""

    def log_message(self, *args):
        pass   # keep the terminal quiet

    def send_json(self, content, status=200):
        body = json.dumps(content).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0] == "/state":
            saved = {pair_id: {"verdict": row["verdict"], "side": row["edited_side"]} for pair_id, row in labels.items()}
            return self.send_json({"target": TARGET, "pairs": load_pairs(), "labels": saved})
        super().do_GET()

    def do_POST(self):
        if self.path != "/label":
            return self.send_json({"error": "unknown"}, 404)
        try:
            decision = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            pair_id, verdict = decision["id"], decision["verdict"]
            side, image = decision.get("side", ""), decision.get("img", "")
        except (ValueError, KeyError, TypeError):
            return self.send_json({"error": "bad request"}, 400)
        if not is_valid(pair_id, verdict, side, image):
            return self.send_json({"error": "bad value"}, 400)
        if verdict:
            kept = verdict == "keep"
            labels[pair_id] = {"pair_id": pair_id, "verdict": verdict, "edited_side": side if kept else "",
                               "edited_img": image if kept else "", "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        else:
            labels.pop(pair_id, None)
        save_labels()
        self.send_json({"saved": len(labels)})


if __name__ == "__main__":
    print(f"Labeling page: http://127.0.0.1:{PORT}   ({len(labels)} decisions loaded, {len(load_pairs())} pairs ready)")
    ThreadingHTTPServer(("127.0.0.1", PORT), partial(Handler, directory=str(HERE))).serve_forever()
