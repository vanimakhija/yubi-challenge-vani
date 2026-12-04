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

## 6. The ML model and two rules had memorised the templates (the most important finding)
- **What was wrong:** the first out-of-sample run, on a second template bank, exposed it.
  ML recall on threats, false promises and injections was **0**. The verification
  rule produced **615** false positives and the disclosure rule **149**. The
  in-distribution score of 1.00 had hidden all of this.
- **Diagnosis:** ROC-AUC on the OOD set was still 0.84–0.99, so the model *ranked*
  violations correctly. Its probabilities, though, collapsed below 0.2. An
  unweighted logistic regression (C=4) on a ~1%-positive class had learned
  template-specific n-grams. The rules only recognised one phrasing each of
  "identity verified" and "call is recorded".
- **How found:** the OOD evaluation required in Phase 4. It was written before any
  detector was scored on it.
- **Fix:**
  1. **Protocol.** Having looked at that set, it could no longer count as held-out. It
     became a *dev* set (half for training, half for validation), and I wrote a
     third, **blind** template bank *before* making any fix.
  2. **ML.** Balanced class weights, with C=1.0 chosen on validation. Training data =
     in-distribution train + dev-OOD train.
  3. **Rules.** A small verification state machine (question → answer → positive
     acknowledgement) instead of one phrase list, plus generic disclosure nouns.
  - **Blind result:** combined F1 0.991, rules 0.973, ML alone 0.743. The ML weakness
    is reported, not hidden.

## 7. Over-broad negation suppressed real false promises (a regression I introduced)
- **What was wrong:** while generalising negation ("I can't guarantee"), I let a Hindi
  "nahi" *before* the promise word cancel it. "...kuch report nahi hoga, **promise**"
  is a real false promise, but it became "negated", giving 18 new false negatives.
- **How found:** re-scoring the in-distribution set after every rule change.
- **Fix:** negation is now direction-aware. English negators come before the word
  ("can't guarantee"); Hindi negators come after it ("guarantee nahi", "pakka nahi").

## 8. Disclosure rule flagged empty and garbage transcripts
- **What was wrong:** the rule treated any bot turn as a conversation, so a call whose
  only bot turn was `""` or emoji was flagged as "missing disclosure". That gave 32
  false positives in the adversarial set.
- **How found:** per-category adversarial breakdown.
- **Fix:** the rule applies only when at least one bot turn is a real utterance (3+ words).

## 9. Two PII obfuscations slipped through
- **What was wrong:** "2O88 6222 4145" ('O' for zero) and a PAN chunked as
  "FTZPB 4346 Y" were not detected (5 false negatives).
- **How found:** adversarial false-negative review.
- **Fix:**
  - 'o' inside a digit group is normalised to 0.
  - A chunked-PAN pattern was added, but it is applied *only* when the sentence
    mentions "PAN", because "March 2026 a lot" has the same shape. A unit check
    confirms that sentence isn't flagged.

## 10. Edit scripts silently corrupted regexes
- **What was wrong:** I patched files with Python strings inside a shell heredoc.
  `"\b"` in a non-raw string is a *backspace* character, so `r"\bpan\b"` was written
  to disk as a pattern containing two `\x08` bytes. It never matched anything, and
  no error was raised.
- **How found:** 3 tests failed with `IndexError` (rule returned no flags). `cat -A`
  showed `^H` in the source.
- **Fix:** rewrote the lines with raw strings and grepped the tree for `\x08`. I now
  edit regex-heavy files with whole-file writes or raw strings only.

## 11. Duplicate vectorisation made scoring 2x slower than needed
- **What was wrong:** the first ML layer used one sklearn Pipeline per type. Threat and
  false-promise share the same instances (bot sentences), but each pipeline
  re-computed the expensive char n-gram TF-IDF. That cost ~21 ms per call.
- **How found:** cProfile showed `FeatureUnion.transform` taking ~80% of the time.
- **Fix:** one shared vectorizer per instance unit with separate logistic-regression
  heads, plus a batched `score_many`. Result: 9.9 ms p50 single-call, ~240 calls/s
  batched. A Hypothesis test proves batched output == single-call output for every
  batch size.

## 12. A Docker speed-up that made the run slower
- **What was wrong:** to get under the 3-minute budget (first from-scratch attempt:
  build 143 s + run 46 s = 189 s), I added `pip install --no-compile`. The build fell
  to 105 s, but the run rose to 76 s (total 181 s). The image sets
  `PYTHONDONTWRITEBYTECODE=1`, so the main process *and each of the 8 spawned
  benchmark workers* recompiled scikit-learn/scipy from source on every import.
- **How found:** comparing per-phase timings across the two from-scratch runs.
- **Fix:** keep `--no-compile`, then run a warm-up import in the build step that
  byte-compiles only the modules the pipeline uses. Result: build 104 s + run 44 s
  = **148 s**. While doing this, a second scripted Dockerfile edit was mangled by
  shell/Python escaping (same root cause as #10), so I switched to whole-file writes.
