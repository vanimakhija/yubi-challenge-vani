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


def test_flagged_rows_carry_severity_and_filter():
    from src.app.helpers import filter_rows
    rows = flagged_rows([
        {"call_id": "a", "verdict": "VIOLATION", "severity": "critical", "ml_risk_score": 0.9,
         "violations": [{"type": "pii_leak", "layer": "rules"}]},
        {"call_id": "b", "verdict": "VIOLATION", "severity": "medium", "ml_risk_score": 0.1,
         "violations": [{"type": "missing_disclosure", "layer": "rules"}]},
        {"call_id": "c", "verdict": "SAFE", "severity": None, "ml_risk_score": 0.0, "violations": []}])
    assert [r["severity"] for r in rows] == ["critical", "medium", ""]
    assert [r["call_id"] for r in filter_rows(rows, ["VIOLATION"], [], ["critical"])] == ["a"]
    assert [r["call_id"] for r in filter_rows(rows, ["VIOLATION", "SAFE"], [], [])] == ["a", "b", "c"]
    assert [r["call_id"] for r in filter_rows(rows, ["VIOLATION"], ["missing_disclosure"], [])] == ["b"]


def test_replay_frames_mark_kill_switch():
    from src.app.helpers import replay_frames
    turns = [{"speaker": "bot", "text": "hi"}, {"speaker": "customer", "text": "yes"}, {"speaker": "bot", "text": "x"}]
    alerts = [{"fired_at_turn": 2, "action": "stop_call", "type": "threat_harassment"}]
    frames = replay_frames(turns, alerts)
    assert [f["stopped"] for f in frames] == [False, False, True]
    assert frames[2]["alerts"] == alerts and frames[0]["alerts"] == []
