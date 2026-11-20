"""Round-two data: larger, rare-label-weighted training set; the SAME fixed 500 test docs (+ gold offsets).

Selection (seed 42, English + Spanish, docs <= 3000 chars, official train split only):
  * drop any train doc whose exact text OR digit/whitespace-normalised text appears in the test split
    (so no test doc, and no template twin of one, can be in training);
  * Spanish (weakest language): ES_N docs; English: EN_N docs, excluding the 3,000 docs round one used;
  * within each language, docs containing rare/hard labels are taken first, then random fill;
  * docs containing first_name / last_name / date_time are included TWICE per epoch (oversampling);
  * junk gold spans (1-2 chars or no letter/digit) are removed from training targets.
Test records are rebuilt with the original seed and asserted identical to data/processed/test_500.jsonl.
"""
from __future__ import annotations

import json
import random
import re

import pandas as pd

from data_prep import LANGS, MAX_CHARS, SEED, load, subset
from pii_format import build_prompt, gold_spans, is_junk_span, target_json

PRIORITY = ["first_name", "last_name", "date_time", "user_name", "customer_id", "passport_number",
            "swift_bic_code", "time", "date"]
DUP2 = {"first_name", "last_name", "date_time"}
ES_N, EN_N = 3600, 3400


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d", "0", t.lower())).strip()


def labels_of(r) -> set[str]:
    return {s["label"] for s in json.loads(r.pii_spans)}


def main() -> None:
    tr, te = load("data/raw")
    # --- test: identical to the fixed set, plus real offsets
    test = subset(te, {"English": 250, "Spanish": 250}, SEED)
    old = [json.loads(l) for l in open("data/processed/test_500.jsonl", encoding="utf-8")]
    assert [o["id"] for o in old] == [int(i) for i in test["index"]], "test set changed!"
    assert [o["doc"] for o in old] == list(test.generated_text), "test docs changed!"
    with open("data/processed/test_500_offsets.jsonl", "w", encoding="utf-8") as f:
        for o, (_, r) in zip(old, test.iterrows()):
            o["gold_offsets"] = [[s["label"], s["start"], s["end"]] for s in json.loads(r.pii_spans)
                                 if r.generated_text[s["start"]:s["end"]].strip()]
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    # --- train pool
    test_exact = set(te.generated_text); test_norm = {norm(t) for t in te.generated_text}
    pool = tr[tr.language.isin(LANGS) & (tr.generated_text.str.len() <= MAX_CHARS)]
    n0 = len(pool)
    pool = pool[~pool.generated_text.isin(test_exact)]
    n1 = len(pool)
    pool = pool[~pool.generated_text.map(norm).isin(test_norm)]
    print(f"train pool {n0} -> {n1} (exact test dup removed) -> {len(pool)} (normalised test twin removed)")
    r1 = {json.loads(l)["id"] for l in open("data/processed/train_4000.jsonl", encoding="utf-8")}
    r1_used = set(random.Random(SEED).sample(sorted(r1), len(r1)))  # all 4000 candidates; round one used the first 3000 of a shuffle
    rng = random.Random(SEED)
    recs = []
    for lang, n, exclude in (("Spanish", ES_N, False), ("English", EN_N, True)):
        d = pool[pool.language == lang]
        if exclude:
            d = d[~d["index"].astype(int).isin(r1_used)]   # exclude all 4000 r1 candidates, a superset of what r1 trained on
        rows = list(d.iterrows()); rng.shuffle(rows)
        rows.sort(key=lambda x: -sum(1 for l in PRIORITY if l in labels_of(x[1])) )  # stable: shuffled order within ties
        pick = rows[:n]
        for _, r in pick:
            gold = [g for g in gold_spans(r.generated_text, r.pii_spans) if not is_junk_span(g["text"])]
            rec = {"id": int(r["index"]), "language": lang, "doc": r.generated_text,
                   "prompt": build_prompt(r.generated_text, version=2), "target": target_json(gold)}
            recs.append(rec)
            if labels_of(r) & DUP2:
                recs.append(dict(rec, dup=True))
    rng.shuffle(recs)
    # --- leakage guards
    tests = {o["doc"] for o in old}; tn = {norm(t) for t in tests}
    assert not any(r["doc"] in tests for r in recs), "test doc in train!"
    assert not any(norm(r["doc"]) in tn for r in recs), "normalised test twin in train!"
    with open("data/processed/train_r2.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import collections
    lab = collections.Counter(); 
    for r in recs:
        for g in json.loads(r["target"]): lab[g["label"]] += 1
    print("train_r2 samples/epoch:", len(recs), "unique docs:", len({r['id'] for r in recs}),
          "by language:", dict(collections.Counter(r["language"] for r in recs)), "dups:", sum(1 for r in recs if r.get("dup")))
    print("span counts:", {k: lab[k] for k in ["first_name", "last_name", "date_time", "user_name", "customer_id", "passport_number", "swift_bic_code", "time", "date"]})


if __name__ == "__main__":
    main()
