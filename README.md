# Gemma PII Shield

On-device-sized PII detection and redaction for English and Spanish financial documents, by QLoRA fine-tuning [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it). The model returns a JSON list of spans (`{"label", "text"}`). Redaction is then a deterministic string replacement from that list, so the model never rewrites the document and cannot silently alter non-PII text.

This is a solo portfolio project by **Kevin Pinard** ([kevinpinard.studio](https://kevinpinard.studio/home)), built with Grok Bot.

**It is not production-ready.** After two fine-tune rounds, 16.9% of gold PII spans still leak and 45.6% of documents have at least one leak. Treat the numbers below as a research result on a synthetic benchmark, not as a shipping quality bar.

## Results on the same 500 test documents

All three rows are scored on a fixed, seeded test subset of [`gretelai/synthetic_pii_finance_multilingual`](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual) (Apache-2.0, synthetic, no real people): 250 English and 250 Spanish documents, seed 42. Nothing in this table was computed on a different split.

| | Strict span F1 | Precision | Recall | Position-based leak rate | Docs with a leak | Invalid JSON (first pass) | English F1 | Spanish F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (zero-shot `gemma-4-E2B-it`) | **0.542** | 0.611 | 0.487 | 45.3% | 75.4% | 0.8% | 0.572 | 0.509 |
| Round 1 (QLoRA, 3,000 docs, 1 epoch) | **0.700** | 0.711 | 0.690 | 23.6% | 55.4% | 1.4% | 0.745 | 0.650 |
| Round 2 (resume + 7,000 docs, 2 epochs) | **0.764** | 0.751 | 0.776 | 16.9% | 45.6% | 0.2%* | 0.803 | 0.722 |

\*Round 2's first-pass invalid-JSON rate is 0.2%. After one retry with a repetition penalty and a deterministic repair that keeps complete, de-duplicated objects and closes the list, it is 0.0%. The other rows have no retry pass.

The leak rate in this table is **position-based**: a gold span leaks if any of its characters stay unmasked at its real offset in the document. An earlier “legacy” leak rate counted every occurrence of a gold *text* anywhere in the document, which inflated the number when noisy gold spans such as `:` (labelled `time`) appeared dozens of times. Rescored with the position-based definition, round 1 is 23.6% rather than the previously reported 30.4%. Both definitions are in `results/published/`.

![Overall comparison](results/published/figures/overall_comparison.png)

### Per-label improvement

![Per-label strict span F1](results/published/figures/per_label_f1.png)

The largest gains in round 2 are on the rare or previously weak labels that were oversampled: `first_name` (0.19 → 0.09 → **0.61**), `last_name` (0.04 → 0.00 → **0.46**), `customer_id` (0.40 → 0.40 → **0.72**), `date_time` (0.17 → 0.13 → **0.46**), `swift_bic_code` (0.44 → 0.58 → **0.76**), and the high-volume labels `date` and `time`. A few already-strong labels moved slightly down (`email`, `password`, `passport_number`, `local_latlng`); those have small support and the drops are within normal run-to-run noise except where noted.

![English vs Spanish F1](results/published/figures/language_f1.png)

A comparison notebook with the same table, charts, and six side-by-side examples (masked vs missed) is on Kaggle: [Gemma PII Shield: baseline vs two fine-tune rounds](https://www.kaggle.com/code/kevinpolymath/gemma-pii-shield-baseline-vs-two-fine-tune-rounds).

## What changed each round

**Baseline.** Instruction-tuned `google/gemma-4-E2B-it` with no task training, greedy decoding, bfloat16. (float16 produces NaN logits on left-padded batches on a T4; the inference scripts use bf16.)

**Round 1.** QLoRA (r=16, 4-bit) on 3,000 seeded English and Spanish documents, 1 epoch, learning rate 2e-4. Training uses a target-only loss (full-sequence logits OOM a 16 GB T4), no fp16 mixed precision (AMP left the LoRA B weights at zero in a smoke test), and a separate process so evaluation gets the GPU memory back. This is the jump from F1 0.542 to 0.700 and leak 45.3% to 23.6%.

**Round 2.** Resumes the round-1 adapter rather than starting fresh: round 1 had already learned the output format and its loss had settled around 0.12, so the new data goes into the weak labels. Training set is 7,000 unique English/Spanish documents (8,021 samples per epoch after oversampling documents that contain `first_name`, `last_name`, or `date_time`), rare labels taken first, noisy 1–2 character gold spans dropped from the training targets, compact prompt, learning rate 1e-4, 2 epochs. A retry-and-repair pass cuts invalid JSON. English documents exclude everything round 1 trained on. The 500 test documents are bit-for-bit identical to the baseline and round 1; the build fails if any test document or a whitespace/digit-normalized twin is in training.

## Honest limitations

- **17% of gold PII still leaks**, and almost half of documents have at least one leak. Names and dates account for most of what remains. This is a research prototype, not a compliance control.
- **The gold labels are noisy.** The synthetic set sometimes labels `:` as `time`, `annual` as `date`, or `Pago de` as `name`. That both inflates older leak metrics and puts a floor under what any model can score. A “clean gold” rescoring (dropping 1–2 character / non-alphanumeric spans) gives a position-based leak of 15.8% for round 2, not a different story.
- **A deterministic regex layer did not help.** Email, IP, IBAN, card, SSN, SWIFT, passport and customer-ID patterns, added on top of the model, moved round-2 F1 from 0.764 to 0.759 and leak from 16.9% to 16.4%. The extra spans were mostly false positives (the synthetic IBANs do not pass a mod-97 checksum, and gold labels are inconsistent). Model-only numbers are the headline; rule-layer numbers are in `results/published/metrics_*_rules.json`.
- **The Spanish gap remains.** Round 2 reaches 0.803 F1 in English and 0.722 in Spanish. Haitian Creole is not in this dataset.

## How it works

1. The model is prompted to list every PII span as JSON, using 29 labels (`name`, `email`, `ssn`, `iban`, `swift_bic_code`, …).
2. A tolerant parser accepts a strict JSON list, or salvages complete objects from a truncated one.
3. `redact()` replaces each predicted text with `[LABEL]`, longest first.
4. Evaluation is micro-averaged strict span F1 (a predicted `(label, text)` is correct only if that pair is in the document's gold set), plus the position-based leak rate above.

Core code: `src/pii_format.py`, `src/pii_eval.py`, `src/run_inference.py`, `src/score.py`, `src/data_prep.py`, `src/data_prep_r2.py`.

## Reproduce

You need a phone-verified [Kaggle](https://www.kaggle.com) account for the free **GPU T4 x2** tier (two 16 GB T4s, about 30 GPU hours a week, sessions up to 12 hours). No Google Cloud spend is required. The fine-tunes were run on that free tier.

The fixed 500-document test set is not committed here: the synthetic documents include lookalike API keys and account numbers that GitHub's secret scanning (correctly) treats as credentials. Rebuild it locally from the public dataset with the same seed (42) to reproduce the published numbers exactly. `src/data_prep_r2.py` asserts that the rebuilt test IDs and documents match the original split.

```bash
# 1. Build the fixed test set and a training split (downloads the public dataset; no secrets)
python src/data_prep.py --out data/processed          # test_500 and a 4,000-doc train pool
python src/data_prep_r2.py                            # rare-label-weighted train_r2 + offset-annotated test

# 2. Unit tests for the metrics and parser
PYTHONPATH=src pytest -q tests

# 3. Recreate the charts in this README from the published metrics
python scripts/make_figures.py --metrics-dir results/published --out results/published/figures
```

Training and evaluation notebooks (for Kaggle T4 x2) are under `notebooks/`. The copies that actually ran remain **private** on the `kevinpolymath` Kaggle account, and the fine-tuned adapters are **not published**. To rerun training you will need your own Hugging Face access to `google/gemma-4-E2B-it` (Apache-2.0, ungated) and a GPU session. Expect roughly 1.5 hours for a round-1-sized run and 5–6 hours for a round-2-sized run, plus about 40 minutes to score the 500 test documents.

## Attribution

- Model: [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it), Apache-2.0.
- Dataset: [`gretelai/synthetic_pii_finance_multilingual`](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual), Apache-2.0. All documents are synthetic; examples in this repository and in the Kaggle notebook are synthetic too.
- Fine-tuning: Hugging Face Transformers, PEFT QLoRA, bitsandbytes, on Kaggle T4 x2.

## License

This repository's code and documentation are Apache-2.0. See [LICENSE](LICENSE). The third-party model and dataset keep their own Apache-2.0 licenses.

Author: Kevin Pinard · [kevinpinard.studio](https://kevinpinard.studio/home)
