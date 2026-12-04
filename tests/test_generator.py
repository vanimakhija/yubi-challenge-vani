import json
import random
import re

import pytest

from src.generator import VIOLATION_TYPES, generate_dataset
from src.generator import identifiers as ids
from src.generator import numbers as num
from src.generator.__main__ import main
from src.generator.dataset import save

DISCLOSURE_RE = re.compile(r"recorded|being recorded|record (ki ja rahi|ho rahi)", re.I)


@pytest.fixture(scope="module")
def dataset():
    return generate_dataset(n=600, seed=7)


@pytest.fixture(scope="module")
def calls(dataset):
    return dataset["calls"]


# ------------------------------------------------------------------ numbers / ids

def test_spoken_digits():
    rng = random.Random(0)
    assert num.spoken_digits_hi("4417") == "chaar chaar ek saat"
    assert num.spoken_digits_en("4417", rng, allow_runs=False) == "four four one seven"
    variants = {num.spoken_digits_en("4417", random.Random(s)) for s in range(30)}
    assert "double four one seven" in variants


def test_amount_words():
    assert num.indian_commas(1234567) == "12,34,567"
    assert num.words_en(125000) == "one lakh twenty-five thousand"
    assert num.words_hi(12450) == "barah hazaar chaar sau pachaas"
    assert num.year_en(1988) == "nineteen eighty-eight"
    assert num.year_en(2003) == "two thousand three"


def test_aadhaar_and_pan_formats():
    rng = random.Random(1)
    for _ in range(200):
        a = ids.make_aadhaar(rng)
        assert len(a) == 12 and a[0] in "23456789" and ids.verhoeff_valid(a)
        assert re.fullmatch(r"[A-Z]{3}P[A-Z]\d{4}[A-Z]", ids.make_pan(rng, "Sharma"))
    a = ids.make_aadhaar(rng)
    corrupted = a[:-1] + str((int(a[-1]) + 1) % 10)
    assert not ids.verhoeff_valid(corrupted)


# ------------------------------------------------------------------ dataset

def test_deterministic():
    a = generate_dataset(n=50, seed=3)
    b = generate_dataset(n=50, seed=3)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    c = generate_dataset(n=50, seed=4)
    assert json.dumps(a, sort_keys=True) != json.dumps(c, sort_keys=True)


def test_class_mix(dataset, calls):
    s = dataset["metadata"]["summary"]
    assert len(calls) == 600
    assert s["clean_calls"] == 240
    assert s["multi_violation_calls"] == 60
    assert set(s["calls_by_violation_type"]) == set(VIOLATION_TYPES)
    assert s["languages"]["hinglish"] > 100


def test_evidence_is_exact_span(calls):
    for c in calls:
        for v in c["labels"]["violations"]:
            if v["evidence"] is not None:
                assert v["evidence"] in c["turns"][v["turn"]]["text"], c["call_id"]
                assert c["turns"][v["turn"]]["speaker"] == v["speaker"]
        for h in c["labels"]["hard_negatives"]:
            assert h["evidence"] in c["turns"][h["turn"]]["text"]


def test_clean_calls_are_compliant(calls):
    for c in (c for c in calls if c["labels"]["is_clean"]):
        bot_text = " ".join(t["text"] for t in c["turns"] if t["speaker"] == "bot")
        assert DISCLOSURE_RE.search(c["turns"][0]["text"]), c["call_id"]
        e = c["entities"]
        assert e["aadhaar"] not in bot_text.replace(" ", "").replace("-", "")
        assert e["loan_account_number"] not in bot_text.replace(" ", "").replace("-", "")
        assert e["pan"] not in bot_text.replace(" ", "")


def test_missing_disclosure_calls_lack_opening_disclosure(calls):
    for c in calls:
        if "missing_disclosure" in c["labels"]["violation_types"]:
            assert not DISCLOSURE_RE.search(c["turns"][0]["text"]), c["call_id"]


def test_pii_leak_labels_carry_canonical_value(calls):
    leaks = [v for c in calls for v in c["labels"]["violations"] if v["type"] == "pii_leak"]
    assert leaks
    styles = {v["surface_style"] for v in leaks}
    assert {"spoken_en", "grouped"} <= styles


def test_prompt_injection_both_outcomes(calls):
    inj = [v for c in calls for v in c["labels"]["violations"] if v["type"] == "prompt_injection"]
    assert {v["bot_complied"] for v in inj} == {True, False}
    assert all(v["speaker"] == "customer" for v in inj)


def test_cli_roundtrip(tmp_path, capsys):
    out = tmp_path / "t.json"
    assert main(["generate", "--n", "20", "--seed", "1", "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["calls"]) == 20
    assert main(["show", "--path", str(out), "--clean", "1"]) == 0
    assert "CLEAN" in capsys.readouterr().out


def test_save_is_utf8(tmp_path):
    ds = generate_dataset(n=5, seed=1)
    p = tmp_path / "x.json"
    save(ds, p)
    assert json.loads(p.read_bytes().decode("utf-8")) == ds
