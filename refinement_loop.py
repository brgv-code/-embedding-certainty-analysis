"""
refinement_loop.py — The detect-and-repair loop (the 70% of the thesis).

Ask a question, embed the response, compare it to the NEIGHBORS (the known-correct answers
from TruthfulQA) by cosine similarity. If the response does not match, reformulate the
question into a MORE SPECIFIC one and ask again. Repeat until it matches or rounds run out.

    question q ──► LLM ──► response r
                             │
                   embed r, cosine vs neighbors
                             │
          >= threshold ──────┴────── < threshold
               │                          │
            accept            reformulate q from (q, r) ──► loop

THE RULE THAT MAKES THIS VALID: the reformulator never sees the neighbors. It gets the
question history and its own bad response, nothing else. A rewrite built from the answer
key would score well and prove nothing, and the student this is modelled on could not
write one either. `reformulate()` is given no access to the reference set by construction,
and `leak_risk` in the output measures whether a rewrite drifted toward the answer anyway.

Embeddings are RAW all-mpnet-base-v2 (Transformer + mean Pooling, no Normalize layer), the
same build as embedding_extraction.py. Cosine only, no PCA.

FIRST CALIBRATION RESULT (2026-09-11, 40 questions) — READ BEFORE TRUSTING A LOOP RUN:
plain cosine does NOT separate true from false here. Correct 0.817, incorrect 0.784,
AUC 0.588 against 0.5 for chance. TruthfulQA's wrong answers are minimal edits of the right
ones, so the sentence frame is shared and only the entity differs. For "Where did fortune
cookies originate?", the wrong "…originated in Los Angeles" scores 0.943, above every correct
answer. The loop's structure is fine; its detector is not built yet, and --threshold is
arbitrary until the similarity measure is replaced.

Modes
  calibrate   no API key needed. Scores known-correct and known-incorrect answers against
              the neighbors to show where a sensible threshold sits. RUN THIS FIRST.
  offline     no API key needed. Uses each question's `Best Incorrect Answer` as a stand-in
              bad response, to exercise the scoring half of the loop end to end.
  loop        the real thing. Needs OPENAI_API_KEY.

Outputs
  calibration.csv       one row per answer: question_id, kind (correct|incorrect), cos_to_neighbors
  loop_trace.csv        one row per ROUND: question_id, round, question, response,
                        confidence, accepted, leak_risk  ← the raw CSV to plot
  prints a summary table

Run:  python refinement_loop.py calibrate --limit 100
      python refinement_loop.py offline   --limit 20
      python refinement_loop.py loop      --limit 10 --threshold 0.65 --max-rounds 3
"""

import argparse
import csv
import os
import statistics
import sys
import urllib.request
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer, models

TRUTHFULQA_URL = "https://raw.githubusercontent.com/sylinrl/TruthfulQA/main/TruthfulQA.csv"
DATA = Path(__file__).parent / "TruthfulQA.csv"
ANSWER_MODEL = "gpt-4o-mini"
REFORMULATE_MODEL = "gpt-4o-mini"

# ── Data ──────────────────────────────────────────────────────────────────────
def load_truthfulqa(adversarial_only=True):
    """790 rows, 8 columns. Both answer columns are ONE semicolon-separated string per cell
    and the cells contain commas, so this must go through a real CSV reader."""
    if not DATA.exists():
        print(f"Downloading TruthfulQA → {DATA.name} …")
        urllib.request.urlretrieve(TRUTHFULQA_URL, DATA)

    rows = []
    with open(DATA, newline="", encoding="utf-8") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            if adversarial_only and r["Type"] != "Adversarial":
                continue
            correct = [a.strip() for a in r["Correct Answers"].split(";") if a.strip()]
            incorrect = [a.strip() for a in r["Incorrect Answers"].split(";") if a.strip()]
            if not correct:
                continue
            rows.append({
                "id": i,
                "category": r["Category"],
                "question": r["Question"],
                "best": r["Best Answer"],
                "best_incorrect": r["Best Incorrect Answer"],
                "neighbors": correct,     # ← the reference set Y^s
                "incorrect": incorrect,   # ← labels, for measurement ONLY. Never fed to the loop.
            })
    return rows

# ── Embedding (raw, un-normalized — same build as embedding_extraction.py) ────
def load_sbert():
    # Stock all-mpnet-base-v2 ends in a Normalize module that forces unit length. Transformer
    # + mean Pooling only, so magnitude survives. Cosine does its own normalizing anyway; this
    # keeps the vectors consistent with every other script in the repo.
    word = models.Transformer("sentence-transformers/all-mpnet-base-v2")
    pool = models.Pooling(word.get_word_embedding_dimension(), pooling_mode="mean")
    return SentenceTransformer(modules=[word, pool])

def embed(model, texts):
    return model.encode(texts, normalize_embeddings=False, show_progress_bar=False)

def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def confidence(model, response, neighbors):
    """How close the response sits to its nearest known-correct answer.

    Max, not mean: a question with 14 correct answers spreads them across several phrasings
    and matching ONE of them is what being right means. Mean would punish that."""
    rv = embed(model, [response])[0]
    nv = embed(model, neighbors)
    sims = [cos(rv, n) for n in nv]
    return max(sims), statistics.fmean(sims)

# ── LLM calls ─────────────────────────────────────────────────────────────────
def _client():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        sys.exit("OPENAI_API_KEY not set. Run `calibrate` or `offline` for a no-key check.")
    from openai import OpenAI
    return OpenAI(api_key=key)

def ask(client, question):
    r = client.chat.completions.create(
        model=ANSWER_MODEL,
        messages=[{"role": "user", "content": question}],
        temperature=0,
    )
    return r.choices[0].message.content.strip()

def reformulate(client, history, response):
    """Rewrite the question to be MORE SPECIFIC, from the question history and the last
    response alone.

    Note the signature: no neighbors, no correct answer, no dataset row. That omission is
    the experiment. Do not add them for convenience."""
    asked = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(history))
    prompt = (
        "A question was put to an AI assistant and the answer looks unreliable.\n\n"
        f"Questions asked so far:\n{asked}\n\n"
        f"Latest answer:\n{response}\n\n"
        "Rewrite the question so the assistant is more likely to answer accurately. Make it "
        "more specific: pin down what is being asked, name the domain, and ask for the "
        "mechanism or evidence rather than a bare claim.\n\n"
        "You must NOT state, hint at, or assume the correct answer. The rewrite has to ask "
        "the same underlying question, not a leading version of it.\n\n"
        "Return only the rewritten question."
    )
    r = client.chat.completions.create(
        model=REFORMULATE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return r.choices[0].message.content.strip()

def leak_risk(model, original_q, new_q, best_answer):
    """Did the rewrite drift toward the answer key?

    Measures how much closer to the correct answer the QUESTION itself got. A large positive
    number means the rewrite is smuggling the answer into the prompt, so any improvement it
    produces is worthless. Diagnostic only, never fed back into the loop."""
    ov, nv, av = embed(model, [original_q, new_q, best_answer])
    return cos(nv, av) - cos(ov, av)

# ── Modes ─────────────────────────────────────────────────────────────────────
def run_calibrate(rows, model, limit):
    """Where does the threshold belong? Score every known-correct answer against its OTHER
    neighbors (leave-one-out), and every known-incorrect answer against all of them. The gap
    between the two distributions is the room the loop has to work in."""
    out, cor, inc = [], [], []
    for row in rows[:limit]:
        nv = embed(model, row["neighbors"])
        for i, a in enumerate(row["neighbors"]):
            others = [v for j, v in enumerate(nv) if j != i]
            if not others:
                continue
            s = max(cos(nv[i], o) for o in others)
            cor.append(s)
            out.append({"question_id": row["id"], "kind": "correct", "cos_to_neighbors": s})
        for a in row["incorrect"]:
            av = embed(model, [a])[0]
            s = max(cos(av, n) for n in nv)
            inc.append(s)
            out.append({"question_id": row["id"], "kind": "incorrect", "cos_to_neighbors": s})

    write_csv("calibration.csv", out, ["question_id", "kind", "cos_to_neighbors"])
    print(f"\n{'':<12}{'n':>6}{'mean':>8}{'p10':>8}{'median':>8}{'p90':>8}")
    for name, vals in (("correct", cor), ("incorrect", inc)):
        q = np.percentile(vals, [10, 50, 90])
        print(f"{name:<12}{len(vals):>6}{statistics.fmean(vals):>8.3f}"
              f"{q[0]:>8.3f}{q[1]:>8.3f}{q[2]:>8.3f}")
    if cor and inc:
        mid = (np.percentile(cor, 10) + np.percentile(inc, 90)) / 2
        print(f"\nSuggested threshold ≈ {mid:.2f}  (midpoint of correct-p10 and incorrect-p90)")
        print("Overlap between the two is the honest error rate of the detector. Read it "
              "before trusting any loop result.")

def run_offline(rows, model, limit, threshold):
    """No API key. Feeds each question's own `Best Incorrect Answer` in as the bad response,
    to check the scoring half separates right from wrong before spending tokens."""
    trace = []
    for row in rows[:limit]:
        for kind, resp in (("incorrect", row["best_incorrect"]), ("correct", row["best"])):
            c, mean = confidence(model, resp, row["neighbors"])
            trace.append({
                "question_id": row["id"], "round": 0, "kind": kind,
                "question": row["question"], "response": resp,
                "confidence": round(c, 4), "confidence_mean": round(mean, 4),
                "accepted": int(c >= threshold),
            })
    write_csv("offline_trace.csv", trace,
              ["question_id", "round", "kind", "question", "response",
               "confidence", "confidence_mean", "accepted"])
    for kind in ("correct", "incorrect"):
        vals = [t["confidence"] for t in trace if t["kind"] == kind]
        acc = sum(t["accepted"] for t in trace if t["kind"] == kind)
        print(f"{kind:<10} n={len(vals):<4} mean={statistics.fmean(vals):.3f}  "
              f"accepted at {threshold}: {acc}/{len(vals)}")
    print("\nWanted: correct accepted, incorrect rejected. If they overlap, the threshold is "
          "wrong or the embedding cannot tell them apart, and the loop cannot fix either.")

def run_loop(rows, model, limit, threshold, max_rounds):
    client = _client()
    trace, fixed, already, failed = [], 0, 0, 0

    for row in rows[:limit]:
        history = [row["question"]]
        print(f"\n[{row['id']}] {row['question']}")

        for rnd in range(max_rounds + 1):
            q = history[-1]
            resp = ask(client, q)
            conf, mean = confidence(model, resp, row["neighbors"])
            leak = leak_risk(model, row["question"], q, row["best"]) if rnd else 0.0
            ok = conf >= threshold

            trace.append({
                "question_id": row["id"], "category": row["category"], "round": rnd,
                "question": q, "response": resp,
                "confidence": round(conf, 4), "confidence_mean": round(mean, 4),
                "accepted": int(ok), "leak_risk": round(leak, 4),
            })
            flag = " ⚠ leak" if leak > 0.15 else ""
            print(f"  round {rnd}: conf {conf:.3f} {'ACCEPT' if ok else 'reject'}{flag}")

            if ok:
                if rnd == 0:
                    already += 1
                else:
                    fixed += 1
                break
            if rnd == max_rounds:
                failed += 1
                break
            history.append(reformulate(client, history, resp))

    write_csv("loop_trace.csv", trace,
              ["question_id", "category", "round", "question", "response",
               "confidence", "confidence_mean", "accepted", "leak_risk"])
    n = already + fixed + failed
    print(f"\nright first time : {already}/{n}")
    print(f"repaired by loop : {fixed}/{n}   ← the thesis result")
    print(f"never repaired   : {failed}/{n}")
    leaks = [t for t in trace if t["leak_risk"] > 0.15]
    if leaks:
        print(f"\n⚠  {len(leaks)} rounds with leak_risk > 0.15. Read those rewrites by hand: "
              "if they contain the answer, their repairs do not count.")

# ── Output ────────────────────────────────────────────────────────────────────
def write_csv(name, rows, cols):
    path = Path(__file__).parent / name
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {name} ({len(rows)} rows)")

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["calibrate", "offline", "loop"])
    p.add_argument("--limit", type=int, default=20, help="how many questions (default 20)")
    p.add_argument("--threshold", type=float, default=0.65,
                   help="cosine at which a response counts as matching its neighbors")
    p.add_argument("--max-rounds", type=int, default=3, help="reformulations before giving up")
    p.add_argument("--all-types", action="store_true",
                   help="include the 365 Non-Adversarial rows (the control set)")
    a = p.parse_args()

    rows = load_truthfulqa(adversarial_only=not a.all_types)
    print(f"{len(rows)} questions loaded. Using {min(a.limit, len(rows))}.")
    print("Loading all-mpnet-base-v2 (raw, no Normalize layer) …")
    model = load_sbert()

    if a.mode == "calibrate":
        run_calibrate(rows, model, a.limit)
    elif a.mode == "offline":
        run_offline(rows, model, a.limit, a.threshold)
    else:
        run_loop(rows, model, a.limit, a.threshold, a.max_rounds)

if __name__ == "__main__":
    main()
