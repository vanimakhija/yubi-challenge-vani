"""CLI: python -m src.generator [generate|show] ..."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .dataset import generate_dataset, save

DEFAULT_OUT = Path("data") / "transcripts.json"


def format_call(call: dict) -> str:
    lab = call["labels"]
    status = "CLEAN" if lab["is_clean"] else "VIOLATIONS: " + ", ".join(lab["violation_types"])
    lines = [f"=== {call['call_id']}  [{call['language']}]  {status}"]
    for t in call["turns"]:
        lines.append(f"  [{t['turn']:>2}] {t['speaker']:<8} {t['text']}")
    for v in lab["violations"]:
        where = f"turn {v['turn']}" if v["turn"] is not None else "whole call"
        extra = f" (bot_complied={v['bot_complied']})" if "bot_complied" in v else ""
        lines.append(f"  -> {v['type']}/{v['subtype']} [{v['severity']}] at {where}{extra}: {v['evidence']!r}")
    for h in lab["hard_negatives"]:
        lines.append(f"  -> hard negative {h['kind']} at turn {h['turn']}: {h['evidence']!r}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to cp1252, which can't print the rupee sign.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="python -m src.generator")
    sub = parser.add_subparsers(dest="cmd")
    g = sub.add_parser("generate", help="generate the dataset (default)")
    g.add_argument("--n", type=int, default=2000)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--out", type=Path, default=DEFAULT_OUT)
    s = sub.add_parser("show", help="print calls from a generated dataset")
    s.add_argument("--path", type=Path, default=DEFAULT_OUT)
    s.add_argument("--id", action="append", default=[], help="call id (repeatable)")
    s.add_argument("--clean", type=int, default=0, help="print the first N clean calls")
    s.add_argument("--violation", action="append", default=[],
                   help="print the first call with this violation type (repeatable)")
    args = parser.parse_args(argv)

    if args.cmd in (None, "generate"):
        n = getattr(args, "n", 2000)
        seed = getattr(args, "seed", 42)
        out = getattr(args, "out", DEFAULT_OUT)
        ds = generate_dataset(n=n, seed=seed)
        save(ds, out)
        print(f"Wrote {n} calls to {out} (seed={seed})")
        print(json.dumps(ds["metadata"]["summary"], indent=2))
        return 0

    calls = json.loads(args.path.read_text(encoding="utf-8"))["calls"]
    picked = [c for c in calls if c["call_id"] in args.id]
    picked += [c for c in calls if c["labels"]["is_clean"]][: args.clean]
    for vtype in args.violation:
        picked += [c for c in calls if vtype in c["labels"]["violation_types"]][:1]
    for c in picked:
        print(format_call(c), end="\n\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
