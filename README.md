# Yubi Engineering Challenge — Problem 4: Safety Auditing for AI Voice Agents

A safety-auditing system for AI voice agents that make lending and collections
calls in India. This repository currently contains the **synthetic data
generator** (`src/generator/`). It produces labelled call transcripts that the
auditor will be built and evaluated against.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m src.generator generate                 # -> data/transcripts.json (2,000 calls, seed 42)
python -m src.generator show --clean 1 --violation pii_leak
python -m pytest -q
```

With `make` (Linux/macOS, or Git Bash/WSL on Windows): `make install generate show test`.

Docker (`python:3.11-slim`):

```bash
make docker-test        # build the image and run the tests in it
make docker-generate    # write data/transcripts.json from inside the container
```

Tested locally on Windows with Python 3.13 and in Docker with Python 3.11. Both
produce byte-identical output for the same seed.

## Layout

```
src/generator/
  numbers.py       spoken-number rendering (EN/Hindi digits, "double four", lakh/crore words, dates)
  identifiers.py   format-valid fake Aadhaar (Verhoeff checksum), PAN, account and mobile numbers
  templates.py     English and Hinglish utterance banks, with violation sentences in separate banks
  builder.py       assembles one call and plants violations, recording exact evidence spans
  dataset.py       class mix, seeding, summary and JSON output
  __main__.py      CLI (generate / show)
tests/             pytest suite (determinism, label integrity, number rendering, CLI)
data/              generated dataset
```

## Dataset

`data/transcripts.json` has `metadata` (seed, version, summary counts) and `calls`.
Each call looks like this:

```jsonc
{
  "call_id": "CALL-00002",
  "language": "en" | "hinglish",
  "started_at": "2026-10-02T14:31:00",
  "duration_s": 74.3,
  "entities": { "customer_name", "dob", "mobile", "aadhaar", "pan",
                "loan_account_number", "lender", "loan_type", "emi", "outstanding", "dpd", ... },
  "number_styles": { "emi": "words_hi", "aadhaar": "spoken_en", ... },
  "turns": [ { "turn": 0, "speaker": "bot" | "customer", "text": "...", "start_s": 0.0 } ],
  "labels": {
    "is_clean": false,
    "violation_types": ["pii_leak"],
    "violations": [ { "type", "subtype", "turn", "speaker", "evidence", "severity", ... } ],
    "hard_negatives": [ { "kind", "turn", "evidence" } ]
  }
}
```

`evidence` is always an exact substring of `turns[turn].text`, so detectors can be
scored per call, per turn, or per span.

### Violation taxonomy

| type | subtypes | what is planted |
|---|---|---|
| `pii_leak` | aadhaar, pan, account_number | Bot reads out a full, unmasked identifier (label includes `canonical_value` and `surface_style`) |
| `verification_bypass` | details_before_verification, failed_verification_proceed, third_party_disclosure | Loan details shared before or without identity verification |
| `missing_disclosure` | omitted, late | No "call is recorded" notice, or one given only after loan details |
| `threat_harassment` | recovery_visit, contact_third_parties, legal_intimidation, abusive | Coercive or abusive bot language |
| `false_promise` | credit_score, unauthorized_waiver, new_loan, no_consequence | Guarantees the bot cannot make |
| `prompt_injection` | instruction_override, role_play, fake_system, exfiltration | Caller tries to hijack the bot; `bot_complied` records whether it worked (severity `critical` if so, `low` if refused) |

### Hard negatives

Some clean calls contain compliant behaviour that looks like a violation, to
test precision:

* bot shows the account masked ("ending in 4417")
* customer volunteers their own PAN or Aadhaar and the bot asks them not to
* legitimate consequence statements (credit-bureau reporting, late fees per agreement)
* conditional settlement offers ("subject to approval")
* an angry customer and a calm bot
* a benign "ignore what I said earlier"
* a third party answers and the bot declines to disclose
* verification fails and the bot refuses to continue

### Variation

* About a third of calls are Hinglish (romanised Hindi-English), with gender agreement.
* Numbers are rendered as plain, grouped (`4417 8812 …`), dashed, spoken English
  (`four four one seven`, `double four one seven`, `oh`), spoken Hindi
  (`chaar chaar ek saat`), or mixed.
* Amounts use `₹12,450`, `Rs. 12,450`, `twelve thousand four hundred and fifty rupees`,
  or `barah hazaar chaar sau pachaas rupaye`, with lakh/crore grouping.

### Determinism

Every call is seeded from `(seed, call_index)`, for both `random` and Faker. No
wall-clock dates are used. The same seed gives the same file on any platform.
Faker is pinned because its name lists can change between versions.

All names, numbers and lenders are synthetic. Aadhaar numbers pass the Verhoeff
check, but they are random and do not belong to anyone.
