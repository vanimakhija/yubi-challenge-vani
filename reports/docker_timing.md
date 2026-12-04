# Docker timing

Development machine: Windows 11, Docker Desktop 28.5.1, i7-1165G7, 8 logical CPUs.
"From scratch" = `docker build --no-cache --pull` followed by
`docker run --rm -v "${PWD}/reports:/app/reports" yubi-safety-audit`.

## After the upgrade (streaming, policy-as-config, ASR noise), 4 Dec 2026 evening

| Measurement | Build (s) | Run (s) | Total (s) |
|---|---|---|---|
| From scratch, attempt 1 | 165.9 | 65.5 | **231.4** |
| From scratch, attempt 2 | failed: PyPI read timeout after 294 s | – | – |
| Cached dependencies (image rebuilt from cache) | ~4 | 48.5 / 65.5 / 68.8 | – |

**The from-scratch total was over the 3-minute target on this network.** In attempt 1, 122 s
of the build was pure download from PyPI (about 95 MB at roughly 0.8 MB/s), 4 s was the
install and 25 s was exporting the image. The upgrade added about 1 MB of packages (PyYAML,
jsonschema and its dependencies), so the build is download-bound, and that was about 2× slower
than the morning measurement below. The pipeline run itself takes 49–69 s (generate,
train, audit, evaluate, streaming replay of 2,300 calls, ASR-noise sweep, benchmark, report).

Tests inside the image (`docker run --rm yubi-safety-audit python -m pytest -q -p no:cacheprovider`):
184 passed in 28 s.

## Before the upgrade (Phase 5), 4 Dec 2026 morning

| Step | Seconds |
|---|---|
| `docker build --no-cache --pull` | 104 |
| `docker run` | 44 |
| **Total** | **148** |

The first Phase-5 attempt (pip byte-compiling every file) took 143 + 46 = 189 s; see
AI_AUDIT_LOG.md #12. The first post-upgrade attempt had a 116 s run; see AI_AUDIT_LOG.md #18.
