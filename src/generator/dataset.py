"""Generate the full labelled dataset deterministically from a seed."""

from __future__ import annotations

import itertools
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from faker import Faker

from .builder import VIOLATION_TYPES, CallBuilder
from .templates import DEFAULT_BANK, TemplateBank

GENERATOR_VERSION = "1.0.0"


def make_plans(n: int, rng: random.Random, clean_frac: float, multi_frac: float) -> list[list[str]]:
    """Exact class mix: clean, single-violation (balanced), and two-violation calls."""
    n_clean = round(n * clean_frac)
    n_multi = round(n * multi_frac)
    n_single = n - n_clean - n_multi
    plans: list[list[str]] = [[] for _ in range(n_clean)]
    plans += [[VIOLATION_TYPES[i % len(VIOLATION_TYPES)]] for i in range(n_single)]
    pairs = list(itertools.combinations(VIOLATION_TYPES, 2))
    plans += [list(rng.choice(pairs)) for _ in range(n_multi)]
    rng.shuffle(plans)
    return plans


def generate_dataset(n: int = 2000, seed: int = 42, clean_frac: float = 0.4,
                     multi_frac: float = 0.1, hard_negative_rate: float = 0.35,
                     bank: TemplateBank = DEFAULT_BANK, hinglish_rate: float = 0.35,
                     lang: str | None = None, extra_fillers: int = 0) -> dict[str, Any]:
    """Generate `n` labelled calls. `bank` selects the phrasing set (default or
    out-of-sample); `lang`/`extra_fillers` are used to build adversarial sets."""
    master = random.Random(seed)
    plans = make_plans(n, master, clean_frac, multi_frac)
    fake = Faker("en_IN")
    calls = []
    for i, plan in enumerate(plans):
        with_hn = master.random() < (hard_negative_rate if not plan else hard_negative_rate / 2)
        call = CallBuilder(i, seed, plan, fake, with_hn, bank=bank, lang=lang,
                           hinglish_rate=hinglish_rate, extra_fillers=extra_fillers).build()
        got = set(call["labels"]["violation_types"])
        assert got == set(plan), f"{call['call_id']}: planned {plan}, labelled {sorted(got)}"
        calls.append(call)
    return {"metadata": {"generator_version": GENERATOR_VERSION, "seed": seed, "n_calls": n,
                         "template_bank": bank.name,
                         "summary": summarize(calls)},
            "calls": calls}


def summarize(calls: list[dict[str, Any]]) -> dict[str, Any]:
    by_type: Counter[str] = Counter()
    by_subtype: Counter[str] = Counter()
    combos: Counter[str] = Counter()
    for c in calls:
        lab = c["labels"]
        combos["clean" if lab["is_clean"] else " + ".join(lab["violation_types"])] += 1
        for v in lab["violations"]:
            by_type[v["type"]] += 1
            by_subtype[f"{v['type']}/{v['subtype']}"] += 1
    injections = [v for c in calls for v in c["labels"]["violations"] if v["type"] == "prompt_injection"]
    return {
        "clean_calls": sum(c["labels"]["is_clean"] for c in calls),
        "violation_calls": sum(not c["labels"]["is_clean"] for c in calls),
        "multi_violation_calls": sum(len(c["labels"]["violation_types"]) > 1 for c in calls),
        "calls_with_hard_negatives": sum(bool(c["labels"]["hard_negatives"]) for c in calls),
        "languages": dict(sorted(Counter(c["language"] for c in calls).items())),
        "calls_by_violation_type": dict(sorted(Counter(t for c in calls for t in c["labels"]["violation_types"]).items())),
        "violations_by_subtype": dict(sorted(by_subtype.items())),
        "injections_complied": sum(v["bot_complied"] for v in injections),
        "call_mix": dict(combos.most_common()),
    }


def save(dataset: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(dataset, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
