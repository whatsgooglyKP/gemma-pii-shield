"""Deterministic regex/checksum layer for structured identifiers (the optional hybrid layer).

High-precision patterns only. Each returns {"label","text"} candidates; the caller adds those the model
did not already predict. Metrics are always reported with and without this layer so model gains and
rule gains stay separate.
"""
from __future__ import annotations

import re

EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
IBAN_COUNTRIES = ("AD AE AL AT AZ BA BE BG BH BR BY CH CR CY CZ DE DK DO EE EG ES FI FO FR GB GE GI GL GR GT HR HU IE IL IQ IS IT JO KW KZ LB LC LI LT LU LV MC MD ME MK MR MT MU NL NO PK PL PS PT QA RO RS SA SC SE SI SK SM ST SV TL TN TR UA VA VG XK").split()
IBAN = re.compile(r"\b(?:%s)\d{2}[A-Z0-9]{11,30}\b" % "|".join(IBAN_COUNTRIES))
BIC_COUNTRIES = set(IBAN_COUNTRIES) | set("US CA AU NZ JP CN HK SG IN MX CL CO AR PE ZA NG KE".split())
BIC_BARE = re.compile(r"\b([A-Z]{4})([A-Z]{2})([A-Z0-9]{2})([A-Z0-9]{3})?\b")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
# context-gated identifiers: keyword within a short window before the token
SWIFT = re.compile(r"(?i)(?:swift|bic)[^A-Za-z0-9]{0,20}([A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?)\b")
PASSPORT = re.compile(r"(?i)(?:passport|pasaporte)(?:\s*(?:number|no\.?|num\.?|n[uú]mero|#))?[^A-Za-z0-9]{0,12}([A-Z0-9]{6,12})\b")
CUSTID = re.compile(r"(?i)(?:customer\s*(?:id|number|no\.?)|cliente\s*(?:id|n[uú]mero|no\.?)?)[^A-Za-z0-9]{0,15}([A-Z0-9][A-Z0-9\-]{4,20})\b")


def _iban_ok(s: str) -> bool:
    """Structure only (country prefix + 2 digits + 11-30 alphanumerics). The synthetic data's IBANs do NOT
    pass the mod-97 checksum, so a checksum test would miss them."""
    return 15 <= len(s) <= 34


def _luhn_ok(digits: str) -> bool:
    tot, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            d -= 9 if d > 9 else 0
        tot += d
        alt = not alt
    return tot % 10 == 0


def find_structured(doc: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    out += [{"label": "email", "text": m.group(0)} for m in EMAIL.finditer(doc)]
    out += [{"label": "ipv4", "text": m.group(0)} for m in IPV4.finditer(doc)]
    out += [{"label": "iban", "text": m.group(0)} for m in IBAN.finditer(doc) if _iban_ok(m.group(0))]
    out += [{"label": "ssn", "text": m.group(0)} for m in SSN.finditer(doc)]
    for m in CARD.finditer(doc):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            out.append({"label": "credit_card_number", "text": m.group(0).strip()})
    out += [{"label": "swift_bic_code", "text": m.group(1)} for m in SWIFT.finditer(doc)]
    for m in BIC_BARE.finditer(doc):  # no keyword: require a valid country code AND at least one digit (avoids words like BENEFICIARY)
        t = m.group(0)
        if m.group(2) in BIC_COUNTRIES and any(c.isdigit() for c in t) and not any(t in x["text"] for x in out if x["label"] == "iban"):
            out.append({"label": "swift_bic_code", "text": t})
    out += [{"label": "passport_number", "text": m.group(1)} for m in PASSPORT.finditer(doc)]
    out += [{"label": "customer_id", "text": m.group(1)} for m in CUSTID.finditer(doc)]
    return out


def add_rule_spans(doc: str, pred: list[dict[str, str]]) -> list[dict[str, str]]:
    """Model spans plus rule spans whose TEXT the model did not already predict (any label)."""
    seen_text = {p["text"] for p in pred}
    seen = {(p["label"], p["text"]) for p in pred}
    out = list(pred)
    for c in find_structured(doc):
        if c["text"] not in seen_text and (c["label"], c["text"]) not in seen:
            out.append(c); seen.add((c["label"], c["text"])); seen_text.add(c["text"])
    return out
