"""Prompt format, gold-span extraction and prediction parsing for Gemma PII Shield.

Task: given a document, list every PII span as JSON ``[{"label": ..., "text": ...}]``.
Spans are given as exact substrings (not character offsets) because small LLMs are
unreliable at counting offsets. The redacted text is produced by deterministic string
replacement from the model's span list (see ``redact``), so a model never rewrites the
document itself and cannot silently alter non-PII text.
"""
from __future__ import annotations

import json
import re
from typing import Any

# The 29 labels of gretelai/synthetic_pii_finance_multilingual (checked on the test split).
LABEL_HELP: dict[str, str] = {
    "name": "full person name",
    "first_name": "person first name given on its own",
    "last_name": "person last name given on its own",
    "user_name": "account username or handle",
    "company": "company or organization name",
    "street_address": "street address",
    "email": "email address",
    "phone_number": "phone or fax number",
    "date": "calendar date",
    "date_of_birth": "date of birth",
    "date_time": "date and time together",
    "time": "time of day",
    "ssn": "social security or national ID number",
    "passport_number": "passport number",
    "driver_license_number": "driver license number",
    "customer_id": "customer id",
    "employee_id": "employee id",
    "iban": "IBAN",
    "bban": "basic bank account number (BBAN)",
    "swift_bic_code": "SWIFT/BIC code",
    "bank_routing_number": "bank routing number",
    "credit_card_number": "credit or debit card number",
    "credit_card_security_code": "card security code (CVV)",
    "account_pin": "PIN",
    "password": "password",
    "api_key": "API key or token",
    "ipv4": "IPv4 address",
    "ipv6": "IPv6 address",
    "local_latlng": "latitude/longitude coordinates",
}
LABELS = list(LABEL_HELP)

INSTRUCTION = (
    "You are a privacy tool that runs on the user's device. Find every piece of personal or "
    "sensitive information (PII) in the document below.\n"
    "Return ONLY a JSON list. Each item is {\"label\": <label>, \"text\": <the exact text copied from "
    "the document>}. List each distinct item once, in order of first appearance. "
    "If there is no PII, return [].\n"
    "Allowed labels: " + "; ".join(f"{k} ({v})" for k, v in LABEL_HELP.items()) + ".\n\n"
    "Document:\n"
)


INSTRUCTION_V2 = (
    "List every piece of PII in the document as a JSON list of {\"label\":..., \"text\":...} "
    "(text copied exactly from the document, each distinct item once, in order of appearance; [] if none). "
    "Labels: " + ", ".join(LABELS) + ".\n\nDocument:\n"
)


def build_prompt(doc: str, version: int = 1) -> str:
    """The user turn (without chat-template tokens). v1 = original long prompt (baseline, round one);
    v2 = compact prompt (label names only), used from round two on to cut training/inference tokens."""
    return (INSTRUCTION if version == 1 else INSTRUCTION_V2) + doc.strip() + "\n"


def is_junk_span(text: str) -> bool:
    """Gold spans that are label noise in the synthetic data (1-2 characters, or no letter/digit),
    e.g. ':' labelled time. They are excluded from round-two TRAINING targets and from the 'clean' metrics."""
    return len(text) <= 2 or not any(ch.isalnum() for ch in text)


def repair_json(raw: str) -> str:
    """Deterministic repair of a model reply: keep complete, de-duplicated objects, re-emit a closed list."""
    spans, _ = parse_prediction(raw)
    return target_json(spans)


def gold_spans(doc: str, spans_json: str) -> list[dict[str, str]]:
    """Gold spans as unique (label, text) in order of first appearance."""
    out, seen = [], set()
    for sp in sorted(json.loads(spans_json), key=lambda s: s["start"]):
        text = doc[sp["start"]:sp["end"]].strip()
        key = (sp["label"], text)
        if text and key not in seen:
            seen.add(key)
            out.append({"label": sp["label"], "text": text})
    return out


def target_json(spans: list[dict[str, str]]) -> str:
    """Compact JSON string used as the training target."""
    return json.dumps(spans, ensure_ascii=False, separators=(",", ":"))


_OBJ = re.compile(r"\{[^{}]*\}")


def parse_prediction(raw: str) -> tuple[list[dict[str, str]], bool]:
    """Parse a model reply into spans. Returns (spans, strictly_valid_json).

    Tolerant: strips code fences, and salvages complete objects from a truncated list.
    ``strictly_valid_json`` is True only if the whole reply (minus fences) is a valid list.
    """
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
    valid = False
    items: list[Any] = []
    try:
        data = json.loads(s)
        if isinstance(data, list):
            items, valid = data, True
    except Exception:
        for m in _OBJ.finditer(s):
            try:
                items.append(json.loads(m.group(0)))
            except Exception:
                pass
    out, seen = [], set()
    for it in items:
        if not isinstance(it, dict):
            continue
        label, text = it.get("label"), it.get("text")
        if not isinstance(label, str) or not isinstance(text, str):
            valid = False
            continue
        key = (label.strip(), text.strip())
        if key[1] and key not in seen:
            seen.add(key)
            out.append({"label": key[0], "text": key[1]})
    return out, valid


def redact(doc: str, spans: list[dict[str, str]]) -> str:
    """Replace every occurrence of each predicted text with [LABEL] (longest first)."""
    out = doc
    for sp in sorted(spans, key=lambda s: -len(s["text"])):
        out = out.replace(sp["text"], f"[{sp['label'].upper()}]")
    return out
