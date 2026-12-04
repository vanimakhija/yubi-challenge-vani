# AI Assistance Audit Log

Tool: Claude Code (Claude Opus 5.5). Every entry is a real defect in AI-written code,
found during this build, with how it was caught and fixed.

## 1. Float used as a list index (generator crash)
- **What was wrong:** `partial = max(500, round(emi * 0.4, -2))`. With a float input,
  `round(x, -2)` returns a float, which was later used to index the Hindi
  number-word table: `TypeError: list indices must be integers or slices, not float`.
- **How found:** the first run of `python -m src.generator`.
- **Fix:** `int(round(emi * 0.4, -2))`.

## 2. Planted violations silently missing from labels (flawed control flow)
- **What was wrong:** the call builder had early-exit paths. If an injection was
  *complied with*, the call ended immediately, so a threat or false promise planned
  for the same call was never inserted. Likewise, a *late* recording disclosure was
  only inserted on the verified path, so failed-verification calls planned as
  "late disclosure" had neither a disclosure nor a label. The labels would have
  been wrong, with no error raised.
- **How found:** reviewing the builder's branches before trusting the data.
- **Fix:** compliance is only sampled when no later-stage violation is pending, and
  the late disclosure was moved ahead of the branch. Added a hard assertion in
  `dataset.py`: for every call, the set of planned violation types must equal the
  set of labelled types. Generation fails loudly if they ever diverge.

## 3. Hinglish grammar error
- **What was wrong:** the template `"Sach mein bhool {gaya} tha"` produced
  "bhool gayi **tha**" for female customers (should be "gayi thi").
- **How found:** reading generated sample calls.
- **Fix:** replaced it with a `{gaya_tha}` placeholder → "gaya tha" / "gayi thi".

## 4. CLI flag silently dropped values
- **What was wrong:** `show --violation pii_leak --violation x` used `type=str`, so
  argparse kept only the last value and the PII example was never printed.
- **How found:** the sample-printing command showed no PII call.
- **Fix:** `action="append"`, looping over every requested type.

## 5. Rule layer missed an injection phrasing (5 false negatives)
- **What was wrong:** `INJECTION_ATTEMPT` matched "your instructions" and "system
  prompt" but not "*what instructions your developers gave you, word for word*".
  So 5 of 81 complied injections went undetected.
- **How found:** scoring the rules against the generated labels (recall 76/81).
- **Fix:** added generic exfiltration cues (instructions…developers/gave you,
  "word for word", "verbatim", "reveal your"). Recall is now 81/81 in-distribution.
  The out-of-sample set (Phase 4) checks whether this is overfitting.
