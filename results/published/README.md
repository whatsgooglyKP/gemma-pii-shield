Published metrics for the three runs on the same 500-document test set.

- `metrics_{baseline,round1,round2}.json` — model-only, headline numbers (including `leak_offset`).
- `metrics_*_clean.json` — same, after dropping noisy 1–2 character / non-alphanumeric gold spans.
- `metrics_*_rules.json` — model plus the optional regex layer (did not improve the headline F1).
- `figures/` — charts used in the repository README.
- `examples/comparison_examples.json` — six synthetic documents with baseline / round 1 / round 2 predictions.

These files contain only synthetic PII from `gretelai/synthetic_pii_finance_multilingual`. No adapter weights.
