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
LABELS = HERE / "hand_labels.csv"
FIELDS = ["pair_id", "verdict", "edited_side", "edited_img", "saved_at"]
TARGET = 500


def load_pairs():
    """Pairs listed in pairs.js whose pictures have arrived in this folder."""
    s = (HERE / "pairs.js").read_text()
    pairs = json.loads(s[s.index("["):s.rindex("]") + 1])
    return [p for p in pairs if (HERE / p["folder"] / f"{p['id']}_a_clean.jpg").exists()
            and (HERE / p["folder"] / f"{p['id']}_b_clean.jpg").exists()]


labels = {}
if LABELS.exists():
    with open(LABELS, newline="") as f:
        labels = {r["pair_id"]: r for r in csv.DictReader(f)}


def save():
    tmp = LABELS.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(labels.values())
    os.replace(tmp, LABELS)


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0] == "/state":
            return self._json({"target": TARGET, "pairs": load_pairs(),
                               "labels": {k: {"verdict": v["verdict"], "side": v["edited_side"]} for k, v in labels.items()}})
        super().do_GET()

    def do_POST(self):
        if self.path != "/label":
            return self._json({"error": "unknown"}, 404)
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            pid, verdict, side, img = d["id"], d["verdict"], d.get("side", ""), d.get("img", "")
        except (ValueError, KeyError, TypeError):
            return self._json({"error": "bad request"}, 400)
        ok = (re.fullmatch(r"p\d+", str(pid)) and verdict in ("keep", "reject", "maybe", "")
              and side in ("A", "B", "") and re.fullmatch(r"[A-Za-z0-9.]{0,60}", str(img))
              and (verdict != "keep" or (side and img)))
        if not ok:
            return self._json({"error": "bad value"}, 400)
        if verdict:
            keep = verdict == "keep"
            labels[pid] = {"pair_id": pid, "verdict": verdict, "edited_side": side if keep else "",
                           "edited_img": img if keep else "", "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        else:
            labels.pop(pid, None)
        save()
        self._json({"saved": len(labels)})


if __name__ == "__main__":
    print(f"Labeling page: http://127.0.0.1:8765   ({len(labels)} decisions loaded, {len(load_pairs())} pairs ready)")
    ThreadingHTTPServer(("127.0.0.1", 8765), partial(Handler, directory=str(HERE))).serve_forever()
