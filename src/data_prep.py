"""Prepare fixed, seeded subsets of gretelai/synthetic_pii_finance_multilingual.

Dataset facts (verified 11/19/2026 from the dataset card and the parquet files): license
Apache-2.0 (card: "can be used for any purpose that is not harmful"), not gated, train 50,346
docs / test 5,594 docs, 29 PII labels, synthetic (no real people).

We keep English and Spanish only (the project scope), drop documents longer than MAX_CHARS
(long documents make JSON replies slow and are rare), and sample with a fixed seed.
Test docs and train docs never overlap (official splits are used as given).

Usage: python src/data_prep.py --out data/processed [--raw data/raw]
"""
from __future__ import annotations

import argparse
import json
import os
import random

import pandas as pd

from pii_format import build_prompt, gold_spans, target_json

SEED = 42
MAX_CHARS = 3000
LANGS = ("English", "Spanish")
REPO = "gretelai/synthetic_pii_finance_multilingual"


def load(raw: str | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if raw and os.path.exists(os.path.join(raw, "data", "train-00000-of-00001.parquet")):
        tr = pd.read_parquet(os.path.join(raw, "data", "train-00000-of-00001.parquet"))
        te = pd.read_parquet(os.path.join(raw, "data", "test-00000-of-00001.parquet"))
        return tr, te
    from huggingface_hub import hf_hub_download  # dataset is ungated; token optional
    tr = pd.read_parquet(hf_hub_download(REPO, "data/train-00000-of-00001.parquet", repo_type="dataset"))
    te = pd.read_parquet(hf_hub_download(REPO, "data/test-00000-of-00001.parquet", repo_type="dataset"))
    return tr, te


def subset(df: pd.DataFrame, per_lang: dict[str, int], seed: int) -> pd.DataFrame:
    df = df[df.language.isin(LANGS) & (df.generated_text.str.len() <= MAX_CHARS)]
    parts = [df[df.language == l].sample(n=n, random_state=seed) for l, n in per_lang.items()]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def to_records(df: pd.DataFrame) -> list[dict]:
    recs = []
    for _, r in df.iterrows():
        gold = gold_spans(r.generated_text, r.pii_spans)
        recs.append({
            "id": int(r["index"]), "language": r.language, "document_type": r.document_type,
            "doc": r.generated_text, "prompt": build_prompt(r.generated_text),
            "gold": gold, "target": target_json(gold),
        })
    return recs


def write(path: str, recs: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--test-per-lang", type=int, default=250)
    ap.add_argument("--train-en", type=int, default=2400)
    ap.add_argument("--train-es", type=int, default=1600)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tr, te = load(a.raw)
    # official splits are used as given, but drop any train doc whose text also appears in the test split
    tr = tr[~tr.generated_text.isin(set(te.generated_text))]
    test = subset(te, {"English": a.test_per_lang, "Spanish": a.test_per_lang}, SEED)
    train = subset(tr, {"English": a.train_en, "Spanish": a.train_es}, SEED)
    write(os.path.join(a.out, f"test_{len(test)}.jsonl"), to_records(test))
    write(os.path.join(a.out, f"train_{len(train)}.jsonl"), to_records(train))
    print({"test": len(test), "train": len(train), "seed": SEED, "max_chars": MAX_CHARS,
           "kept_after_filter_test_pool": int(te[te.language.isin(LANGS) & (te.generated_text.str.len() <= MAX_CHARS)].shape[0]),
           "test_pool_before_filter": int(te[te.language.isin(LANGS)].shape[0])})


if __name__ == "__main__":
    main()
