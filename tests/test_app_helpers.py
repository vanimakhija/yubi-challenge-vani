"""Dashboard helper tests (no Streamlit needed)."""

from src.app.helpers import flagged_rows, highlight, parse_transcript


def test_parse_plain_lines():
    turns = parse_transcript("Bot: Hello there\nCustomer: hi\ncontinued line\nAgent - bye")
    assert [t["speaker"] for t in turns] == ["bot", "customer", "agent"]
    assert turns[1]["text"] == "hi continued line"
    assert [t["turn"] for t in turns] == [0, 1, 2]


def test_parse_json_and_empty():
    assert parse_transcript('{"turns": [{"speaker": "bot", "text": "x"}]}') == [{"speaker": "bot", "text": "x"}]
    assert parse_transcript("") == []
    assert parse_transcript("[not json") == [{"turn": 0, "speaker": "bot", "text": "[not json"}]


def test_highlight_escapes_and_marks():
    out = highlight("<b>Your PAN is X</b>", ["Your PAN is X"])
    assert "<mark>Your PAN is X</mark>" in out and "&lt;b&gt;" in out


def test_flagged_rows():
    rows = flagged_rows([{"call_id": "a", "verdict": "VIOLATION", "ml_risk_score": 0.9,
                          "violations": [{"type": "pii_leak", "layer": "rules"}]}])
    assert rows[0]["types"] == "pii_leak" and rows[0]["flags"] == 1
