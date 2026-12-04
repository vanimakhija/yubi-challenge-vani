Submission Header: Problem 4 - AI Voice Agent Safety & Invariant Verification
Candidate Name: Vani Makhija
Institution & Roll Identifier: VIT | 23BDS1118
GitHub Repository Link: https://github.com/vanimakhija/yubi-challenge-vani
Target Commit Hash: ebef65c6211b9b854cf3189eb4f17d21f8564c46

## 1. Problem Definition
AI voice agents make lending and collections calls in India. One bad call can leak
an Aadhaar, threaten a borrower or promise an unauthorised waiver, breaking RBI
fair-practice rules or the DPDP Act. Goal: audit **every** transcript (English and
Hinglish, with spoken numbers) for six violations, returning one verdict per call
with turn-level evidence.

## 2. Solution Approach with Use Case
A compliance analyst:
1. Runs `python -m src.main` (or Docker) on transcripts.
2. Gets one JSON verdict per call (`VIOLATION`, `NEEDS_REVIEW` or `SAFE`) with type, rule ID, turn and evidence.
3. Filters flagged calls in the dashboard and opens the highlighted turn.

Trade-offs:
- **Rules** for objective policy (PII formats, disclosure order): precise and explainable.
- **ML** for fuzzy language (threats, promises, injections).
- **A review band** sends uncertain calls to humans instead of guessing.

## 3. User Interface Design
A Streamlit dashboard with three tabs:
- **Overview:** KPI tiles and per-violation P/R/F1 per layer.
- **Flagged calls:** filters by verdict and type. Clicking a call shows the transcript with the violating turn in red, the evidence marked, and the rule ID.
- **Audit a transcript:** a paste box for a live verdict.

## 4. System Architecture & Technical Approach
- **Normalisation:** Unicode clean-up and an English/Hinglish number parser ("double four", "chaar ek", "barah hazaar") that merges digit groups ("4-4-1-7").
- **Layer 1, rules:**
  - Aadhaar is checked with the Verhoeff checksum; PAN by regex over spelled-out letters.
  - A verification state machine (question → answer → acknowledgement) catches early, third-party and failed-check disclosures.
  - Disclosure must come within 2 bot turns and before any loan detail.
  - Phrase patterns are negation-aware per language.
- **Layer 2, ML:** word and char TF-IDF with balanced logistic regression, per bot sentence (threat/promise) or caller→bot exchange (injection). It is CPU-cheap, gives thresholdable probabilities and is inspectable.
- **Engine:** a rule hit or p ≥ 0.80 gives VIOLATION; 0.40–0.80 gives NEEDS_REVIEW. All thresholds are in `src/config.py`.
- **Data:** Faker en_IN generates 2,000 labelled calls, a dev set, a **blind** set (separate template bank) and 300 adversarial calls.

## 5. Invariants, Concurrency & Edge Conditions
Hypothesis property tests (116 tests in total) check that:
- every input gets exactly one verdict, in order, and batched output equals single-call output;
- a planted bot Aadhaar or PAN is always flagged across 16+ renderings (fullwidth or Devanagari digits, zero-width characters, "O" for zero);
- output is deterministic and every flag has evidence;
- empty, 100k-character or garbled input never crashes;
- customer-only PII is never flagged.

The stateless engine scales across a process pool.

## 6. Empirical Benchmarks & Performance Metrics
Final run: Docker (Python 3.11), i7-1165G7, 8 logical CPUs, 7.7 GB RAM; Windows/Python 3.13 gives identical metrics.

| Set (combined) | Precision | Recall | F1 |
|---|---|---|---|
| In-distribution (500) | 1.000 | 1.000 | 1.000 |
| **Blind out-of-sample (1,000)** | **1.000** | **0.982** | **0.991** |
| Adversarial (300) | 0.831 | 0.987 | 0.902 |

On the blind set, rules alone reach F1 0.973 and ML alone 0.743. 1.0% of calls go
to review, and Brier is 0.017.

Latency: p50 8.0 ms, p99 17.2 ms. Throughput: 117 calls/s sequential, 422 calls/s
with 8 processes, so **100,000 calls/day take 3.95 minutes**. A from-scratch Docker
build and run takes 148 s.

Data is synthetic; real ASR noise is harder.

## 7. Trade-Off Analysis & Scalability Limits
1M calls/day averages 11.6 calls/s. One 8-core box (422 calls/s) covers even a 10× peak. The real bottlenecks are:
- **Human review:** 1% means 10k reviews a day.
- **Post-call detection:** violations are only found after the call ends.

Remediation: Kafka/SQS feeding autoscaled stateless workers sharded by lender;
streaming ASR with turn-by-turn auditing to stop the bot mid-call; versioned
rules and models; active learning from reviewer decisions; and drift monitoring.

Limits: regexes are brittle (blind rule recall 0.948), and ASR noise breaks keyword matches.

## 8. AI Assistance Audit Log
Tool: Claude Code (Claude Opus 5.5). `AI_AUDIT_LOG.md` records 12 real defects.
- **Key example (#6).** In-distribution F1 was 1.00, but the first out-of-sample run showed ML recall of **0** and 615 verification false positives. AUC was still 0.84–0.99: the model had memorised template n-grams and its probabilities collapsed.
  - *Fix:* demote that set to dev; write a blind template bank *before* fixing; use balanced class weights and a verification state machine. Blind F1 reached 0.991.
- **Another example (#7).** Broadened negation suppressed real Hinglish promises ("report nahi hoga, promise"), causing 18 false negatives. Re-scoring after each change caught it.
