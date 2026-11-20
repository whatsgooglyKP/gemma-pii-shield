import json, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pii_format import parse_prediction, redact, target_json, gold_spans
from pii_eval import evaluate

DOC = "Hi, I am Ana Pérez. Email ana@example.com. Call Ana Pérez again."
GOLD = [{"label": "name", "text": "Ana Pérez"}, {"label": "email", "text": "ana@example.com"}]

def rec(raw):
    return [{"doc": DOC, "gold": GOLD, "raw": raw, "language": "Spanish"}]

def test_oracle_is_perfect():
    m = evaluate(rec(target_json(GOLD)))
    assert m["overall_strict"]["f1"] == 1.0 and m["leak"]["leak_any_rate"] == 0.0
    assert m["invalid_json_rate"] == 0.0

def test_empty_prediction_leaks_everything():
    m = evaluate(rec("[]"))
    assert m["overall_strict"]["f1"] == 0.0
    assert m["leak"]["leak_full_rate"] == 1.0 and m["leak"]["doc_leak_rate_any"] == 1.0

def test_wrong_label_type_agnostic_still_finds():
    m = evaluate(rec('[{"label":"company","text":"Ana Pérez"},{"label":"email","text":"ana@example.com"}]'))
    assert m["overall_strict"]["tp"] == 1 and m["type_agnostic"]["f1"] == 1.0 and m["leak"]["leak_any_rate"] == 0.0

def test_partial_mask_counts_as_leak_any_not_full():
    m = evaluate(rec('[{"label":"email","text":"ana@example"},{"label":"name","text":"Ana Pérez"}]'))
    assert m["leak"]["leak_any_rate"] > 0 and m["leak"]["leak_full_rate"] == 0.0

def test_parse_fences_truncation_and_garbage():
    s, v = parse_prediction('```json\n[{"label":"name","text":"A"}]\n```')
    assert v and s == [{"label": "name", "text": "A"}]
    s, v = parse_prediction('[{"label":"name","text":"A"},{"label":"em')
    assert not v and s == [{"label": "name", "text": "A"}]
    assert parse_prediction("no json")[0] == []

def test_redact_longest_first():
    out = redact("Ana Pérez and Ana", [{"label": "first_name", "text": "Ana"}, {"label": "name", "text": "Ana Pérez"}])
    assert out == "[NAME] and [FIRST_NAME]"

def test_gold_offsets():
    doc = "x Ana y"
    assert gold_spans(doc, json.dumps([{"start": 2, "end": 5, "label": "name"}])) == [{"label": "name", "text": "Ana"}]
