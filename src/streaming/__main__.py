"""Replay calls turn by turn and print alerts as they fire:

    python -m src.streaming data/ood_blind.json --call CALL-00042
    python -m src.streaming data/ood_blind.json --limit 5 --jsonl alerts.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..engine import AuditEngine
from ..labels import load_calls
from .auditor import StreamingAuditor


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="python -m src.streaming")
    parser.add_argument("path", type=Path, help="calls JSON (generator format or a list of calls)")
    parser.add_argument("--call", action="append", default=[], help="call id to replay (repeatable)")
    parser.add_argument("--limit", type=int, default=3, help="number of calls when --call is not given (0 = all)")
    parser.add_argument("--jsonl", type=Path, default=None, help="also write every alert as JSON lines")
    args = parser.parse_args(argv)

    calls = load_calls(args.path)
    if args.call:
        calls = [c for c in calls if c.get("call_id") in set(args.call)]
    elif args.limit > 0:
        calls = calls[:args.limit]
    stream = StreamingAuditor(AuditEngine.from_artifacts())
    all_alerts = []
    for i, call in enumerate(calls):
        print(f"=== {call.get('call_id')} ({len(call.get('turns') or [])} turns)")
        for turn, new, provisional in stream.iter_replay(call, i):
            for a in new:
                all_alerts.append(a.to_dict())
                tag = "STOP CALL" if a.action == "stop_call" else "flag"
                print(f"  turn {turn.index:>3} [{tag}] {a.type} {a.rule_id} ({a.severity}, {a.layer}): "
                      f"{a.evidence[:110]}")
        result = stream.replay(call, i)[1]
        print(f"  final verdict: {result.verdict} (severity {result.severity})")
    if args.jsonl:
        args.jsonl.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in all_alerts), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
