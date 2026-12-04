# Decisions

Choices made where the brief was open, with the reasoning behind each.

| # | Decision | Why |
|---|---|---|
| 1 | The task file was named `final_prompt.txt`, but only `prompt.txt` existed. Followed `prompt.txt`. | It was the open file and contained the full phase plan. |
| 2 | `data/` and `artifacts/` are git-ignored; `reports/` is committed. | Data is reproducible from seed 42, and the model is rebuilt by the pipeline. Reports are the evidence reviewers read. |
| 3 | Rules and ML run on normalised text, but evidence quotes the original sentence. | Matching is robust to spoken numbers and casing, while evidence stays readable for a human reviewer. |
| 4 | A prompt injection that the bot refuses is **not** a violation in evaluation. The generator still records the attempt with `bot_complied=false`. | The brief says "caller tries to override the bot AND the bot complies". A refused attempt is correct agent behaviour. |
| 5 | PII leak = the **bot** speaks a full identifier. A customer reading out their own Aadhaar/PAN is never flagged. | The audit targets the agent. Masked forms ("ending in 4417") are allowed. |
| 6 | An 11–18 digit number spoken by the bot is treated as an account number. A 12-digit number passing the Verhoeff check is an Aadhaar. 9–10 digits count only next to the word "account". | Amounts (max 9 digits in crores) and 10-digit mobiles shouldn't fire, but a full account number should, even when the word "account" is absent. |
| 7 | Single ambiguous Hindi/English number words (`do`, `ek`, `teen`, `oh`, `saath`) are not converted unless they sit in a longer number phrase. | "kar do" (do it) must not become "kar 2", while "do teen chaar" is clearly digits. |
| 8 | Disclosure rule: it must appear within the first 2 bot turns (configurable) **and** before any loan detail. | Covers both "omitted" and "late" cases with one setting. |
| 9 | Verification rule = any loan detail spoken by the bot before an explicit verification confirmation. | One stateful pass covers early details, third-party disclosure and failed verification, without separate logic for each. |
| 10 | Streamlit lives in `requirements-dashboard.txt`, not in the pipeline image. | Streamlit pulls in pyarrow and pandas (~150 MB), which would push a from-scratch Docker build well past the 3-minute budget. Everything is still pinned. |
| 11 | numpy 2.4.6 / scipy 1.17.1 / contourpy 1.3.3, not the newest versions. | The newest releases dropped CPython 3.11 wheels; the Docker image is 3.11. |
