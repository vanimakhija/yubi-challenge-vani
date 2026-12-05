"""Audit a transcript file: python -m src.engine <calls.json> [--out verdicts.jsonl] [--stream]

--stream replays each call turn by turn through the streaming auditor instead and prints
alerts as they fire (same as python -m src.streaming <calls.json> --limit 0).

Input: a generator dataset ({"calls": [...]}), a list of calls, or one call
object ({"call_id": ..., "turns": [{"speaker": "bot", "text": ...}]}).
Output: one JSON verdict per line.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import AuditEngine


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="python -m src.engine")
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--stream", action="store_true", help="replay turn by turn and print alerts")
    args = parser.parse_args(argv)
    if args.stream:
        from ..streaming.__main__ import main as stream_main
        return stream_main([str(args.path), "--limit", "0"])

    data = json.loads(args.path.read_text(encoding="utf-8"))
    calls = data.get("calls", [data]) if isinstance(data, dict) else data
    engine = AuditEngine.from_artifacts()
    lines = [json.dumps(r.to_verdict(), ensure_ascii=False) for r in engine.audit_many(calls)]
    if args.out:
        args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
