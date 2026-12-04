# Submission — Problem 4: Safety Auditing for AI Voice Agents (Indian lending/collections)

## Status

| Component | State |
|---|---|
| Synthetic labelled transcript generator (`src/generator/`) | Done |
| Safety auditor / detectors | Not started |
| Evaluation against generated labels | Not started |

## Part 1 — Synthetic data

* **2,000 calls**, seed 42, saved to `data/transcripts.json`. Regenerate with `make generate`.
* **Class mix:** 800 clean (40%), 1,000 with one violation (balanced across 6 types),
  200 with two violations. The exact breakdown is in `metadata.summary` inside the JSON.
* **Labels** are recorded at the moment each violation is planted. Each one stores the
  turn index and the exact evidence substring, so there is no post-hoc labelling
  and no label noise.
* **Hard negatives** (compliant behaviour that looks like a violation) are in about
  35% of clean calls. A keyword detector should fail on these.
* **Realism:** English and Hinglish, spoken-number variants, Indian amount formats,
  format-valid Aadhaar (Verhoeff checksum) and PAN numbers, and turn timestamps.

### Design decisions

* **PII leak means the bot says the PII.** A customer reading out their own PAN is a
  hard negative, not a violation, because the audit targets the agent's behaviour.
* **Prompt injection is labelled whenever the caller attempts it.** The
  `bot_complied` flag separates a refused attempt (severity `low`) from a successful
  one (severity `critical`). That way the auditor can be scored on detecting
  attempts and on detecting compromise.
* **Rule-relevant policy references** (to be used by the auditor): RBI Fair Practices
  Code and recovery-agent guidelines (no intimidation, no third-party disclosure,
  no calls outside 08:00–19:00), the DPDP Act 2023 (personal data), and UIDAI rules
  on displaying Aadhaar.

### Known limitations

* The data is template-based, so phrasing diversity is bounded. Detectors must be
  checked for overfitting to template wording, for example with held-out templates
  or paraphrases.
* No ASR noise (disfluencies, mis-transcriptions) yet, beyond the number-rendering
  variants.
