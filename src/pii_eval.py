"""Span-level evaluation for Gemma PII Shield.

Matching: a predicted (label, text) is correct iff the same pair is in the document's gold set
(set semantics per document; text compared after strip()).

Reported (micro-averaged over documents):
  * overall strict span P/R/F1, per-label and per-language P/R/F1
  * type-agnostic span F1 (text only)
  * LEGACY leak ("leak"): every occurrence of each gold TEXT anywhere in the document counts as a gold
    occurrence. Used for baseline and round one. It is inflated by noisy gold spans such as ':' (time)
    that occur dozens of times per document.
  * OFFSET leak ("leak_offset"): gold spans at their real character offsets (needs ``gold_offsets`` in
    the record). A span is leaked if any character stays unmasked after redacting the document with the
    predicted texts. Also the share of documents with at least one leaked span.
  * "clean" variants of all of the above: gold/pred spans of 1-2 characters or without letters/digits
    (label noise, see pii_format.is_junk_span) are dropped. Original (non-clean) numbers stay primary.
  * invalid_json_rate: replies that are not a strictly valid JSON list.
Optional ``rules=True`` adds the deterministic regex layer (rules.py) on top of the model's spans.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from pii_format import is_junk_span, parse_prediction


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def _masked_mask(doc: str, pred_texts: Iterable[str]) -> list[bool]:
    mask = [False] * len(doc)
    for t in pred_texts:
        if not t:
            continue
        i = doc.find(t)
        while i != -1:
            for k in range(i, i + len(t)):
                mask[k] = True
            i = doc.find(t, i + 1)
    return mask


def _gold_char_spans(doc: str, gold: list[dict[str, str]]) -> list[tuple[str, int, int]]:
    out = []
    for g in gold:
        t = g["text"]
        i = doc.find(t)
        while i != -1:
            out.append((g["label"], i, i + len(t)))
            i = doc.find(t, i + 1)
    return out


def evaluate(records: list[dict], clean: bool = False, rules: bool = False) -> dict:
    """records: dicts with doc, gold, raw, optional language, optional gold_offsets [[label,start,end],...]."""
    if rules:
        from rules import add_rule_spans
    tp = fp = fn = atp = afp = afn = 0
    per = defaultdict(lambda: [0, 0, 0]); lang = defaultdict(lambda: [0, 0, 0])
    invalid = invalid_after = 0
    leak_any = leak_full = n_occ = doc_leaks = 0
    o_leak = o_n = o_doc_leaks = 0
    for r in records:
        pred, valid = parse_prediction(r["raw"])
        first_valid = parse_prediction(r["raw_first"])[1] if "raw_first" in r else valid
        invalid += 0 if first_valid else 1          # the model's OWN first-pass validity
        invalid_after += 0 if valid else 1          # after retry/repair (0 by construction when repair is on)
        gold = r["gold"]
        if rules:
            pred = add_rule_spans(r["doc"], pred)
        if clean:
            gold = [g for g in gold if not is_junk_span(g["text"])]
            pred = [p for p in pred if not is_junk_span(p["text"])]
        gset = {(g["label"], g["text"]) for g in gold}; pset = {(p["label"], p["text"]) for p in pred}
        t = len(gset & pset)
        tp += t; fp += len(pset - gset); fn += len(gset - pset)
        l = r.get("language", "all")
        lang[l][0] += t; lang[l][1] += len(pset - gset); lang[l][2] += len(gset - pset)
        for lab in {x[0] for x in gset | pset}:
            g_l = {x for x in gset if x[0] == lab}; p_l = {x for x in pset if x[0] == lab}
            per[lab][0] += len(g_l & p_l); per[lab][1] += len(p_l - g_l); per[lab][2] += len(g_l - p_l)
        gt = {x[1] for x in gset}; pt = {x[1] for x in pset}
        atp += len(gt & pt); afp += len(pt - gt); afn += len(gt - pt)
        mask = _masked_mask(r["doc"], [p["text"] for p in pred])
        leaked = False
        for _, a, b in _gold_char_spans(r["doc"], gold):
            n_occ += 1
            cov = sum(mask[a:b])
            if cov < b - a:
                leak_any += 1; leaked = True
            if cov == 0:
                leak_full += 1
        doc_leaks += leaked
        if "gold_offsets" in r:
            dl = False
            for lab, a, b in r["gold_offsets"]:
                if clean and is_junk_span(r["doc"][a:b].strip()):
                    continue
                o_n += 1
                if sum(mask[a:b]) < b - a:
                    o_leak += 1; dl = True
            o_doc_leaks += dl
    n = len(records)
    res = {
        "n_docs": n, "clean": clean, "rules": rules,
        "overall_strict": _prf(tp, fp, fn), "type_agnostic": _prf(atp, afp, afn),
        "per_label": {k: _prf(*v) for k, v in sorted(per.items())},
        "per_language": {k: _prf(*v) for k, v in sorted(lang.items())},
        "leak": {
            "gold_span_occurrences": n_occ,
            "leak_any_rate": round(leak_any / n_occ, 4) if n_occ else 0.0,
            "leak_full_rate": round(leak_full / n_occ, 4) if n_occ else 0.0,
            "doc_leak_rate_any": round(doc_leaks / n, 4) if n else 0.0,
        },
        "invalid_json_rate": round(invalid / n, 4) if n else 0.0,
        "invalid_json_rate_after_repair": round(invalid_after / n, 4) if n else 0.0,
    }
    if o_n:
        res["leak_offset"] = {"gold_spans": o_n, "leak_rate": round(o_leak / o_n, 4),
                              "doc_leak_rate": round(o_doc_leaks / n, 4)}
    return res


def to_markdown(m: dict) -> str:
    o, a, lk = m["overall_strict"], m["type_agnostic"], m["leak"]
    tag = (" (clean gold)" if m.get("clean") else "") + (" + regex layer" if m.get("rules") else "")
    lines = [f"n = {m['n_docs']} documents{tag}", "", "| metric | value |", "|---|---|",
             f"| strict span F1 (label+text) | {o['f1']:.3f} (P {o['precision']:.3f}, R {o['recall']:.3f}) |",
             f"| type-agnostic span F1 | {a['f1']:.3f} (P {a['precision']:.3f}, R {a['recall']:.3f}) |",
             f"| leak rate (legacy: every occurrence of a gold text), not fully masked | {lk['leak_any_rate']:.3f} |",
             f"| leak rate (legacy), not masked at all | {lk['leak_full_rate']:.3f} |",
             f"| docs with at least one legacy leak | {lk['doc_leak_rate_any']:.3f} |"]
    if "leak_offset" in m:
        lo = m["leak_offset"]
        lines += [f"| OFFSET leak rate (gold spans at real positions, n={lo['gold_spans']}) | {lo['leak_rate']:.3f} |",
                  f"| docs with at least one offset leak | {lo['doc_leak_rate']:.3f} |"]
    lines += [f"| invalid JSON replies, first pass (strict) | {m['invalid_json_rate']:.3f} |",
              f"| invalid JSON after retry + repair | {m.get('invalid_json_rate_after_repair', m['invalid_json_rate']):.3f} |", "",
              "| language | F1 | P | R |", "|---|---|---|---|"]
    for k, v in m["per_language"].items():
        lines.append(f"| {k} | {v['f1']:.3f} | {v['precision']:.3f} | {v['recall']:.3f} |")
    lines += ["", "| label | F1 | P | R | support (tp+fn) |", "|---|---|---|---|---|"]
    for k, v in m["per_label"].items():
        lines.append(f"| {k} | {v['f1']:.3f} | {v['precision']:.3f} | {v['recall']:.3f} | {v['tp'] + v['fn']} |")
    return "\n".join(lines)
