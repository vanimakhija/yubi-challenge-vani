# Docker from-scratch timing

Measured on the development machine (Windows 11, Docker Desktop 28.5.1, 8 logical CPUs)
with `docker image rm` and then `docker build --no-cache --pull` followed by `docker run`:

| Step | Seconds |
|---|---|
| `docker build --no-cache --pull` (pip download + install of pinned wheels) | 104 |
| `docker run` (generate → train → evaluate → benchmark → report) | 44 |
| **Total** | **148 (2 min 28 s)** |

Tests inside the image (`docker run --rm yubi-safety-audit python -m pytest -q -p no:cacheprovider`):
116 passed in 14 s.

The build time depends mostly on network download speed. The first attempt
(pip byte-compiling every file) took 143 + 46 = 189 s. See AI_AUDIT_LOG.md #12.
