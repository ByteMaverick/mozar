"""Tune the judge's criteria against hand labels with GEPA (reflective prompt evolution).

    python gepa_tune.py split        hand labels -> data/tune/train.csv, val.csv, test.csv
    python gepa_tune.py baseline     score the first prompt (answers saved from the first run) on val and test
    python gepa_tune.py optimize     GPU: run GEPA; the best criteria are written to prompts/judge.txt
    python gepa_tune.py test         GPU: score the tuned criteria on the test set, which the search never saw

What is tuned. collect.py asks a vision-language model about each edit candidate with a prompt in three parts: a
fixed opening, the criteria (what counts as a doctored picture), and a fixed answer format. Only the criteria
change here. Nothing is trained: the model's weights stay as they are.

How GEPA works here (Agrawal et al., 2025, "GEPA: Reflective Prompt Evolution Can Outperform Reinforcement
Learning"; library: https://github.com/gepa-ai/gepa). It keeps a pool of candidate criteria. Each round it picks one,
runs it on a few training pairs, and gives a second "reflection" pass the pairs it got wrong together with what the
model said and what the person decided. The reflection pass writes revised criteria. The revision joins the pool
only if it does better on those pairs, and is then scored on the validation pairs. The best on validation wins.
Both passes use the same local model (collect.JUDGE_MODEL), so the job needs no internet.

Hand labels come from the labeling page (data/labels/hand_labels.csv): keep, with the edited side, is a positive;
reject is a negative; maybe is left out. A pair scores 1 if the model agrees with the person (and, when both keep
it, names the same edited side), 0.5 if both keep it but the side differs, and 0 otherwise.
"""
import json
import random
import sys

from collect import JUDGE_CRITERIA, LABELS, PAIRS, b_first, judge_one, load_model, ask
from utils import DATA, RESULTS, ROOT, read_csv, read_jsonl, write_csv

TUNE = DATA / "tune"
SEED_CRITERIA = ROOT / "prompts" / "judge_seed.txt"    # hand-written starting point
TRAIN_KEEP, VAL_KEEP = 36, 26        # kept pairs in train and validation; the rest of the kept pairs are the test set
NEG_PER_KEEP = {"train": 2, "val": 3, "test": 10}   # rejected pairs per kept pair in each set
BUDGET = 1200                        # model calls the search may spend on pairs (about 8 seconds each on an H100)
MINIBATCH = 8                        # pairs per reflection round

REFLECTION_TEMPLATE = """I gave a vision model these criteria for deciding whether a pair of pictures is a doctored picture worth keeping:
```
<curr_param>
```
The model sees two versions of one picture and the region where they differ. It answers "keep": yes or no, and names the edited version. A person labeled the same pairs. Below are pairs where the model and the person can be compared: what the model said the difference was, what it decided, and what the person decided.
```
<side_info>
```
Write better criteria. Work out from the examples what the person keeps and what the person rejects, and say it plainly: which kinds of change to keep, which kinds to reject even when they are large, and how to tell which version was edited. Keep everything in the current criteria that the examples do not contradict. Use short lists. Stay under 400 words. Do not describe the answer format; it is added separately.

Provide the new criteria within ``` blocks."""


# Data ---------------------------------------------------------------------------------------

def split():
    """Kept pictures that share an edited image stay in one set, so validation and test hold unseen pictures.
    Half of each set's rejected pairs are ones the first prompt had called real edits (the hard ones)."""
    TUNE.mkdir(exist_ok=True)
    diff = {r["pair_id"]: r for r in read_csv(PAIRS / "diff.csv")}
    first = {r["pair_id"]: r["decision"] for r in read_csv(LABELS / "decisions.csv")} \
        if (LABELS / "decisions.csv").exists() else {}
    lab = [{**r, "img_a": diff[r["pair_id"]]["img_a"], "img_b": diff[r["pair_id"]]["img_b"],
            "first_prompt": first.get(r["pair_id"], "")}
           for r in read_csv(LABELS / "hand_labels.csv") if r["verdict"] in ("keep", "reject") and r["pair_id"] in diff]
    rng = random.Random(0)
    pos = [r for r in lab if r["verdict"] == "keep"]
    hard = [r for r in lab if r["verdict"] == "reject" and r["first_prompt"] == "labeled"]
    rest = [r for r in lab if r["verdict"] == "reject" and r["first_prompt"] != "labeled"]
    for part in (pos, hard, rest):
        rng.shuffle(part)
    sets, home = {"train": [], "val": [], "test": []}, {}
    for r in pos:
        name = home.setdefault(r["edited_img"], "train" if len(sets["train"]) < TRAIN_KEEP
                               else "val" if len(sets["val"]) < VAL_KEEP else "test")
        sets[name].append(r)
    for name, part in sets.items():
        n = len(part) * NEG_PER_KEEP[name]
        part += [hard.pop() for _ in range(min(n // 2, len(hard)))] + [rest.pop() for _ in range(min(n - n // 2, len(rest)))]
        rng.shuffle(part)
        write_csv(TUNE / f"{name}.csv", part, ["pair_id", "verdict", "edited_side", "edited_img", "first_prompt",
                                                "img_a", "img_b"])
        print(name, len(part), "pairs:", sum(r["verdict"] == "keep" for r in part), "kept,",
              sum(r["verdict"] == "reject" for r in part), "rejected")


def grade(example, keep, side):
    """Score for one pair, and a sentence for the reflection pass."""
    person = example["verdict"] == "keep"
    if keep != person:
        return 0.0, ("The person kept this pair as a doctored picture, but the model rejected it." if person else
                     "The person rejected this pair, but the model kept it.")
    if not person:
        return 1.0, "Correct: the person also rejected this pair."
    if side == example["edited_side"]:
        return 1.0, "Correct: the person also kept this pair and named the same edited version."
    return 0.5, "The person also kept this pair, but the model named the wrong version as the edited one" \
                + (" (it could not tell)." if not side else ".")


def report(name, gold, pred):
    """pred: pair_id -> (keep, side). Prints and returns precision, recall, F1 for 'keep'."""
    tp = [g for g in gold if g["verdict"] == "keep" and pred[g["pair_id"]][0]]
    fn = sum(g["verdict"] == "keep" and not pred[g["pair_id"]][0] for g in gold)
    fp = sum(g["verdict"] == "reject" and pred[g["pair_id"]][0] for g in gold)
    tn = sum(g["verdict"] == "reject" and not pred[g["pair_id"]][0] for g in gold)
    side_ok = sum(pred[g["pair_id"]][1] == g["edited_side"] for g in tp)
    p, r = len(tp) / max(len(tp) + fp, 1), len(tp) / max(len(tp) + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    print(f"{name}: precision {p:.2f}  recall {r:.2f}  F1 {f1:.2f} | kept right {len(tp)}, missed {fn}, "
          f"wrongly kept {fp}, rejected right {tn} | edited side right on {side_ok} of {len(tp)}")
    return {"set": name, "pairs": len(gold), "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
            "kept_right": len(tp), "missed": fn, "wrongly_kept": fp, "rejected_right": tn, "side_right": side_ok}


def baseline():
    """The first prompt asked about each pair in both orders and labeled a pair only if both answers named the
    same edited image. Its saved answers are scored here without running the model again."""
    first = {r["pair_id"]: r for r in read_csv(LABELS / "decisions.csv")}
    rows = []
    for name in ("val", "test"):
        gold = read_csv(TUNE / f"{name}.csv")
        pred = {g["pair_id"]: (first[g["pair_id"]]["decision"] == "labeled",
                               "A" if first[g["pair_id"]]["edited_img"] == g["img_a"] else "B") for g in gold}
        rows.append({"prompt": "first prompt", **report(f"{name}, first prompt", gold, pred)})
    return rows


# GEPA ---------------------------------------------------------------------------------------

class JudgeAdapter:
    """What GEPA needs to know about our task: how to run a candidate on pairs, and what to show the reflection pass."""

    propose_new_texts = None   # use GEPA's own proposal step, with REFLECTION_TEMPLATE

    def __init__(self, model, processor):
        self.model, self.processor = model, processor

    def evaluate(self, batch, candidate, capture_traces=False):
        from gepa import EvaluationBatch
        outputs, scores, traces = [], [], []
        for ex in batch:
            try:
                keep, side, ans = judge_one(self.model, self.processor, ex, candidate["criteria"])
            except Exception as e:
                keep, side, ans = False, "", {"error": type(e).__name__}
            score, feedback = grade(ex, keep, side)
            outputs.append({"pair_id": ex["pair_id"], "keep": keep, "edited_side": side})
            scores.append(score)
            traces.append({"example": ex, "answer": ans, "keep": keep, "side": side, "feedback": feedback})
        return EvaluationBatch(outputs=outputs, scores=scores, trajectories=traces if capture_traces else None)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        records = []
        for t in eval_batch.trajectories:
            ex = t["example"]
            shown_first = "B" if b_first(ex["pair_id"]) else "A"
            person_pick = "" if ex["verdict"] != "keep" else ("Image 1" if ex["edited_side"] == shown_first else "Image 2")
            records.append({
                "Inputs": {"pair": ex["pair_id"]},
                "Generated Outputs": {"what the model said differs": str(t["answer"].get("change", "")),
                                      "kind of change it chose": str(t["answer"].get("kind", "")),
                                      "model decision": "keep" if t["keep"] else "reject",
                                      "model's edited version": str(t["answer"].get("edited_image", ""))},
                "Feedback": t["feedback"] + (f" The person's edited version: {person_pick}." if person_pick else ""),
            })
        return {name: records for name in components_to_update}


def optimize():
    import gepa
    model, processor = load_model()

    def reflect(prompt):   # the reflection pass: the same model, text only
        text = prompt if isinstance(prompt, str) else "\n\n".join(
            m["content"] if isinstance(m["content"], str) else " ".join(c.get("text", "") for c in m["content"])
            for m in prompt)
        return ask(model, processor, [], text, max_new_tokens=900)

    result = gepa.optimize(
        seed_candidate={"criteria": SEED_CRITERIA.read_text().strip()},
        trainset=read_csv(TUNE / "train.csv"), valset=read_csv(TUNE / "val.csv"),
        adapter=JudgeAdapter(model, processor), reflection_lm=reflect,
        reflection_prompt_template=REFLECTION_TEMPLATE, reflection_minibatch_size=MINIBATCH,
        max_metric_calls=BUDGET, cache_evaluation=True, run_dir=str(TUNE / "gepa_run"), seed=0)
    scores = list(result.val_aggregate_scores)
    best = result.best_candidate["criteria"].strip()
    JUDGE_CRITERIA.write_text(best + "\n")
    (TUNE / "candidates.json").write_text(json.dumps(
        [{"validation_score": s, "criteria": c["criteria"]} for s, c in zip(scores, result.candidates)], indent=1))
    print(f"candidates tried: {len(scores)}; validation score, seed {scores[0]:.3f} -> best {max(scores):.3f}")
    print(f"best criteria written to {JUDGE_CRITERIA}")


def test():
    """Seed and tuned criteria on the test set, next to the first prompt. Answers are saved, so a rerun resumes."""
    model, processor = load_model()
    gold = read_csv(TUNE / "test.csv")
    rows = [r for r in baseline() if r["set"].startswith("test")]
    for name, path in (("seed criteria", SEED_CRITERIA), ("tuned criteria", JUDGE_CRITERIA)):
        criteria = path.read_text().strip()
        saved = TUNE / f"test_{name.split()[0]}.jsonl"
        done = {j["pair_id"]: j for j in read_jsonl(saved)} if saved.exists() else {}
        done = {k: v for k, v in done.items() if v["criteria"] == criteria}
        for g in gold:
            if g["pair_id"] not in done:
                keep, side, ans = judge_one(model, processor, g, criteria)
                done[g["pair_id"]] = {"pair_id": g["pair_id"], "criteria": criteria, "keep": keep, "side": side, "answer": ans}
                with open(saved, "a") as f:
                    f.write(json.dumps(done[g["pair_id"]]) + "\n")
        rows.append({"prompt": name, **report(f"test, {name}", gold, {k: (v["keep"], v["side"]) for k, v in done.items()})})
    RESULTS.mkdir(exist_ok=True)
    write_csv(RESULTS / "judge_tuning.csv", rows)
    print("written:", RESULTS / "judge_tuning.csv")


if __name__ == "__main__":
    {"split": split, "baseline": baseline, "optimize": optimize, "test": test}[sys.argv[1]]()
