Submission Header: Problem 4 - AI Voice Agent Safety & Invariant Verification
Candidate Name: Vani Makhija
Institution & Roll Identifier: VIT | 23BDS1118
GitHub Repository Link: https://github.com/vanimakhija/yubi-challenge-vani
Target Commit Hash: 209e14c1f2b91b4de07e57fc60b7208e34e20550

## 1. Problem Definition
AI voice agents make collections calls in India. One bad call can leak an Aadhaar, threaten a
borrower or promise an unauthorised waiver, against RBI guidance or the DPDP Act. Goal: audit
every transcript (English, Hinglish, simulated ASR errors) for six violations, ideally **during**
the call, with one verdict and turn-level evidence per call. Input is the transcript; speech-to-text
would plug in upstream.

## 2. Solution Approach with Use Case
A compliance analyst:
1. Runs one Docker command and gets a JSON verdict per call (`VIOLATION`, `NEEDS_REVIEW` or `SAFE`) with severity, rule ID, turn and evidence.
2. In streaming mode, gets an alert on the turn a violation becomes certain; critical alerts emit a `stop_call` signal for the voice platform (no telephony integration).
3. Adds a rule by editing `policies/policy_v1.yaml`, with no code change.

Trade-offs: rules for objective policy, ML for fuzzy language, a review band for uncertain calls.

## 3. User Interface Design
A Streamlit dashboard with five tabs:
- **Overview:** metrics, mid-call detection and noise charts.
- **Flagged calls:** filter by verdict, type or severity; the violating turn is highlighted.
- **Live replay:** step through a call and watch alerts and `stop_call` fire.
- **Audit a transcript** and **Policy** (rules, severities, regulatory basis).

## 4. System Architecture & Technical Approach
- **Policy-as-config:** 21 configurable checks (patterns, severity, mapped regulatory theme) and thresholds in YAML, schema-checked on load; a bad file fails naming the field. Two YAML-only rules ship: *bot claims to be human* and *calling hours*.
- **Normalisation:** a Hinglish number parser plus ASR repairs (fillers, one-edit policy keywords, digit sound-alikes).
- **Rules:** Verhoeff-checked Aadhaar, a verification state machine, the disclosure window, negation-aware phrases.
- **ML:** word and char TF-IDF with balanced logistic regression.
- **Streaming:** per-call state, with detectors written separately from the batch rules.
- **Data:** Faker en_IN, three template banks (one blind), 300 adversarial calls, ASR noise.

## 5. Invariants, Concurrency & Edge Conditions
188 tests, including Hypothesis properties, check that:
- the **streaming final verdict equals the batch verdict**, on all 2,300 evaluation calls (0 mismatches) and on random calls;
- every alert is certain, and every input gets exactly one verdict;
- a planted Aadhaar or PAN is always flagged across 16+ renderings;
- output is deterministic, garbage never crashes, and a bad policy never loads.

## 6. Empirical Benchmarks & Performance Metrics
Docker (Python 3.11), i7-1165G7, 8 logical CPUs.

| Set (combined) | Precision | Recall | F1 |
|---|---|---|---|
| In-distribution (500) | 1.000 | 1.000 | 1.000 |
| **Blind out-of-sample (1,000)** | **1.000** | **0.982** | **0.991** |
| Adversarial (300): before → after error analysis | 0.831 → 0.907 | 0.987 | 0.902 → 0.946 |

**Streaming:** 98.2% of blind-set violations are alerted mid-call. Median and p95 time to
detection: **0 turns**; 53% of the call is still ahead at the median alert (p95 90.9%).

**ASR noise** (500 blind calls), F1 before → after the repairs:

| WER | 5% | 10% | 20% |
|---|---|---|---|
| F1 | 0.853 → 0.875 | 0.754 → 0.788 | 0.611 → 0.665 |

Offline transcript auditing on one machine (no speech-to-text, network or storage): p50 latency
8.533 ms; 956.7 calls/s with 8 processes, so 100,000 calls take 1.74 minutes. Docker pipeline
run: 35.0–73.4 s, depending on load.

## 7. Trade-Off Analysis & Scalability Limits
1M calls/day averages 11.6 calls/s; one 8-core box covers a 10× peak. Real bottlenecks:
human review (1% means 10k reviews a day) and ASR quality: precision falls to 0.543 at 20% WER,
because corrupted disclosures look missing.

Production path: transcript-stream/ASR integration; queue plus autoscaled workers; a telephony
hook consuming `stop_call`; reviewer feedback and drift monitoring.

Limits: synthetic data (unseen-template and adversarial sets; real calls must be validated before
production), simulated ASR, brittle regexes (blind rule recall 0.948). Checks map to regulatory
themes (RBI fair-practice/recovery conduct, DPDP Act), subject to legal review.

## 8. AI Assistance Audit Log
Tool: Claude Code (Claude Opus 5.5). `AI_AUDIT_LOG.md` records 18 real defects.
- **#6:** in-distribution F1 of 1.00 hid memorisation; the first out-of-sample ML recall was 0. *Fix:* a blind template bank written before tuning (blind F1 now 0.991).
- **#14:** adversarial false positives came from my own over-broad rule (any 11+ digit run counted as an account number) and typo-broken keywords. *Fix:* general fixes raised precision from 0.831 to 0.907 with no change on the clean sets.
- **#18:** the new features first broke the Docker budget. Profiling showed sklearn validation dominating per-turn scoring; a bit-identical fast path and a shared pool cut the run from 116 s to about 48 s.
