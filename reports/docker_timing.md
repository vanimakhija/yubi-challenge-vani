# Docker timing

Development machine: Windows 11, Docker Desktop 28.5.1, i7-1165G7, 8 logical CPUs.

**Summary:** the pipeline run takes ~35–50 s; from-scratch build time depends mainly on network
download of Python packages.

## After dropping the `# syntax` directive, 4 Dec 2026 night

The Dockerfile no longer starts with `# syntax=docker/dockerfile:1`, so BuildKit uses its built-in
frontend and no longer pulls the ~15 MB frontend image (131 s on a slow network). Both
`pip install` lines pass `--no-cache-dir`.

| Measurement | Seconds |
|---|---|
| `docker build -t yubi-safety-audit .` (pip layer rebuilt; base image cached) | 188.6 |
| `docker run --rm yubi-safety-audit`, pipeline time, 4 runs | 55.8 / 47.6 / 48.1 / 48.2 |
| Previous image, same machine, 2 runs | 34.6 / 48.6 |

Almost all of the build was PyPI download. The run times of the old and new images match when
measured back to back, so the spread comes from machine load, not the change. Pipeline output
is identical apart from timing lines. Tests: 184 passed.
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
