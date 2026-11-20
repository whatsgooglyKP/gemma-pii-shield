"""Run Gemma (bf16: fp16 gives NaN logits with left-padded batches on T4; verified on Kaggle 11/19/2026) on the PII task and write raw replies (one shard per GPU).

python run_inference.py --model google/gemma-4-E2B-it --data test_500.jsonl --out out/shard0.jsonl \
    --shard 0 --nshards 2 [--n 16] [--adapter path] [--batch 8] [--max-new-tokens 640]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E2B-it")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="use only the first n docs (smoke test)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=900)
    ap.add_argument("--prompt-version", type=int, default=0, help="rebuild prompts from docs with this version (0 = use stored prompt)")
    ap.add_argument("--retry-penalty", type=float, default=1.15, help="repetition penalty for the retry pass; 0 = no retry")
    ap.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16"])
    a = ap.parse_args()

    recs = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    if a.n:
        recs = recs[: a.n]
    recs = recs[a.shard :: a.nshards]
    if a.prompt_version:
        from pii_format import build_prompt
        for r_ in recs:
            r_["prompt"] = build_prompt(r_["doc"], a.prompt_version)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype), device_map={"": 0})
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    prompts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                       add_generation_prompt=True) for r in recs]
    order = sorted(range(len(recs)), key=lambda i: len(prompts[i]))  # length-sorted batches = less padding
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    from pii_format import parse_prediction, repair_json

    def generate(idx, **kw):
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id, **kw)
        return [tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True) for j in range(len(idx))]

    t0, done = time.time(), 0
    raws: dict[int, str] = {}
    for b in range(0, len(order), a.batch):
        idx = order[b : b + a.batch]
        for i, raw in zip(idx, generate(idx)):
            raws[i] = raw
        done += len(idx)
        print(f"[shard {a.shard}] {done}/{len(recs)} docs, {time.time() - t0:.0f}s", flush=True)
    # --- retry + repair pass for replies that are not a strictly valid JSON list (e.g. repetition loops)
    first = dict(raws); retried = set()
    bad = [i for i in order if not parse_prediction(raws[i])[1]]
    print(f"[shard {a.shard}] {len(bad)} invalid first-pass replies", flush=True)
    if bad and a.retry_penalty:
        for b in range(0, len(bad), 4):
            idx = bad[b : b + 4]
            for i, raw in zip(idx, generate(idx, repetition_penalty=a.retry_penalty)):
                if parse_prediction(raw)[1]:
                    raws[i] = raw; retried.add(i)
    for i in bad:                      # still invalid -> deterministic repair (complete, de-duplicated objects, closed list)
        if not parse_prediction(raws[i])[1]:
            raws[i] = repair_json(raws[i])
    with open(a.out, "w", encoding="utf-8") as f:
        for i, r in enumerate(recs):
            nt = len(tok(raws[i], add_special_tokens=False)["input_ids"])
            f.write(json.dumps({"id": r["id"], "language": r["language"], "doc": r["doc"], "gold": r["gold"],
                                "raw": raws[i], "raw_first": first[i], "retried": i in retried, "new_tokens": nt},
                               ensure_ascii=False) + "\n")
    print(f"[shard {a.shard}] done in {time.time() - t0:.0f}s; retried-valid {len(retried)}, repaired {len(bad) - len(retried)}", flush=True)


if __name__ == "__main__":
    main()
