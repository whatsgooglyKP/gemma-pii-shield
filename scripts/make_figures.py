#!/usr/bin/env python3
"""Recreate the README charts from the published metrics JSON files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

C_BASE, C_R1, C_R2 = "#6B7280", "#2563EB", "#0F766E"
RUNS = ["baseline", "round1", "round2"]
LABELS = ["Baseline\n(zero-shot)", "Round 1", "Round 2"]


def load(metrics_dir: Path):
    return {n: json.load(open(metrics_dir / f"metrics_{n}.json")) for n in RUNS}


def path(m, keys):
    cur = m
    for k in keys:
        cur = cur[k]
    return cur


def overall(sets, out: Path) -> None:
    def col(keys):
        return [path(sets[n], keys) for n in RUNS]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=160)
    fig.patch.set_facecolor("white")
    w, colors = 0.24, [C_BASE, C_R1, C_R2]

    ax = axes[0]
    metrics = [("Strict span F1", col(["overall_strict", "f1"])),
               ("Precision", col(["overall_strict", "precision"])),
               ("Recall", col(["overall_strict", "recall"]))]
    x = np.arange(len(metrics))
    for i, (lab, c) in enumerate(zip(LABELS, colors)):
        vals = [m[i] for _, m in metrics]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=lab.replace("\n", " "), color=c, zorder=3)
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.3f}",
                    ha="center", va="bottom", fontsize=7.5, color="#111")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Quality on the same 500 test documents", fontsize=11, pad=10)
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f"))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle=":", alpha=0.5, zorder=0)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[1]
    leak_m = [("Position-based\nleak rate", col(["leak_offset", "leak_rate"])),
              ("Docs with\nat least one leak", col(["leak_offset", "doc_leak_rate"])),
              ("Invalid JSON\n(first pass)", col(["invalid_json_rate"]))]
    x = np.arange(len(leak_m))
    for i, (lab, c) in enumerate(zip(LABELS, colors)):
        vals = [m[i] for _, m in leak_m]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=lab.replace("\n", " "), color=c, zorder=3)
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.1%}",
                    ha="center", va="bottom", fontsize=7.2, color="#111")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in leak_m])
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("Rate (lower is better)")
    ax.set_title("Leak rate and invalid JSON (lower is better)", fontsize=11, pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle=":", alpha=0.5, zorder=0)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "overall_comparison.png", bbox_inches="tight", facecolor="white")
    plt.close()


def per_label(sets, out: Path) -> None:
    labs = sorted(set(sets["baseline"]["per_label"]) | set(sets["round1"]["per_label"]) | set(sets["round2"]["per_label"]))
    rows = []
    for lab in labs:
        def get(run):
            return sets[run]["per_label"].get(lab)
        b, a, c = get("baseline"), get("round1"), get("round2")
        supp = c or a or b
        if not supp:
            continue
        s = supp["tp"] + supp["fn"]
        if s == 0:
            continue
        rows.append((lab, s, b["f1"] if b else 0, a["f1"] if a else 0, c["f1"] if c else 0))
    rows.sort(key=lambda r: (r[4] - r[2], r[1]), reverse=True)

    fig, ax = plt.subplots(figsize=(10.6, 9.2), dpi=160)
    fig.patch.set_facecolor("white")
    y = np.arange(len(rows))
    h = 0.26
    ax.barh(y + h, [r[2] for r in rows], h, label="Baseline (zero-shot)", color=C_BASE, zorder=3)
    ax.barh(y, [r[3] for r in rows], h, label="Round 1", color=C_R1, zorder=3)
    ax.barh(y - h, [r[4] for r in rows], h, label="Round 2", color=C_R2, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r[0]}  (n={r[1]})" for r in rows], fontsize=8)
    ax.set_xlabel("Strict span F1")
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()
    ax.set_title("Per-label strict span F1 on the same 500-document test set", fontsize=12, pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.grid(True, linestyle=":", alpha=0.5, zorder=0)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "per_label_f1.png", bbox_inches="tight", facecolor="white")
    plt.close()


def language(sets, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=160)
    fig.patch.set_facecolor("white")
    vals = [[sets[n]["per_language"][lang]["f1"] for lang in ("English", "Spanish")] for n in RUNS]
    x, w = np.arange(2), 0.24
    for i, (lab, c) in enumerate(zip(LABELS, [C_BASE, C_R1, C_R2])):
        bars = ax.bar(x + (i - 1) * w, vals[i], w, label=lab.replace("\n", " "), color=c, zorder=3)
        for b, val in zip(bars, vals[i]):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.3f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["English F1", "Spanish F1"])
    ax.set_ylim(0, 1.08)
    ax.set_title("English vs Spanish strict span F1", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle=":", alpha=0.5, zorder=0)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "language_f1.png", bbox_inches="tight", facecolor="white")
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-dir", default="results/published")
    ap.add_argument("--out", default="results/published/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sets = load(Path(a.metrics_dir))
    overall(sets, out)
    per_label(sets, out)
    language(sets, out)
    print("wrote", list(out.iterdir()))


if __name__ == "__main__":
    main()
