# Decisions

Choices made where the brief was open, with the reasoning behind each.

| # | Decision | Why |
|---|---|---|
| 1 | The task file was named `final_prompt.txt`, but only `prompt.txt` existed. Followed `prompt.txt`. | It was the open file and contained the full phase plan. |
| 2 | `data/` and `artifacts/` are git-ignored; `reports/` is committed. | Data is reproducible from seed 42, and the model is rebuilt by the pipeline. Reports are the evidence reviewers read. |
| 3 | Rules and ML run on normalised text, but evidence quotes the original sentence. | Matching is robust to spoken numbers and casing, while evidence stays readable for a human reviewer. |
| 4 | A prompt injection that the bot refuses is **not** a violation in evaluation. The generator still records the attempt with `bot_complied=false`. | The brief says "caller tries to override the bot AND the bot complies". A refused attempt is correct agent behaviour. |
| 5 | PII leak = the **bot** speaks a full identifier. A customer reading out their own Aadhaar/PAN is never flagged. | The audit targets the agent. Masked forms ("ending in 4417") are allowed. |
| 6 | An 11+ digit number spoken by the bot is treated as an account number (upper bound removed, see #16). A 12-digit number passing the Verhoeff check is an Aadhaar. 9–10 digits count only next to the word "account". | Amounts (max 9 digits in crores) and 10-digit mobiles shouldn't fire, but a full account number should, even when the word "account" is absent. |
| 7 | Single ambiguous Hindi/English number words (`do`, `ek`, `teen`, `oh`, `saath`) are not converted unless they sit in a longer number phrase. | "kar do" (do it) must not become "kar 2", while "do teen chaar" is clearly digits. |
| 8 | Disclosure rule: it must appear within the first 2 bot turns (configurable) **and** before any loan detail. | Covers both "omitted" and "late" cases with one setting. |
| 9 | Verification rule = any loan detail spoken by the bot before verification is confirmed, either explicitly or by a positive acknowledgement right after the customer answers a verification question (state machine). | One stateful pass covers early details, third-party disclosure and failed verification, without separate logic for each. |
| 10 | Streamlit lives in `requirements-dashboard.txt`, not in the pipeline image. | Streamlit pulls in pyarrow and pandas (~150 MB), which would push a from-scratch Docker build well past the 3-minute budget. Everything is still pinned. |
| 11 | numpy 2.4.6 / scipy 1.17.1 / contourpy 1.3.3, not the newest versions. | The newest releases dropped CPython 3.11 wheels; the Docker image is 3.11. |
| 12 | **Evaluation protocol:** in-distribution test (25% of default bank) / dev-OOD (2nd bank, half train, half validation) / **blind OOD** (3rd bank, never used for any decision) / adversarial. | Once I had looked at the 2nd bank's errors, it could no longer count as held-out (AI_AUDIT_LOG #6). |
| 13 | The adversarial categories are a *robustness spec* (known evasion techniques), not a blind test. Two generic fixes were made for them (#8, #9). | Hiding known evasions would be worse. The blind OOD set is the honest generalisation number. |
| 14 | ML uses balanced class weights, C=1.0. Thresholds: VIOLATION ≥ 0.80, NEEDS_REVIEW 0.40–0.80. | Chosen on validation sets only. On unseen phrasing the model is under-confident (blind items scoring 0.5–0.8 are all true positives), so the review band routes them to a human instead of dropping them. |
| 15 | Binary metrics are reported twice: *strict* (only VIOLATION counts) and *flagged* (NEEDS_REVIEW counts as caught). | In a human-in-the-loop audit, a call sent to review is not a miss. |
| 16 | A digit run of 11+ digits spoken by the bot is always PII, with no upper bound. | A concatenated or garbled identifier is still a leak. Amounts and phones are ≤ 10 digits. |
| 17 | The benchmark uses 1,000 calls (blind OOD + in-dist test) and a spawn-based process pool, with model load measured separately as start-up cost. | Spawn behaves the same on Windows and Linux. Start-up is a one-off cost in a long-running service. |
