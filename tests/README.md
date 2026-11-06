# CPU tests

Use Python 3.8+ with pytest: `python -m pytest -q tests` from the repository root.
No Mirage, Torch, CUDA, model weights or GPU is needed. Tests exercise event launch/wait dependencies,
strided spans, views, partial writes, versioning, inclusive lifetime unions, reachability-based pooling,
input diagnostics, read-only raw inputs, deterministic tables and compatible summaries.

Optional shared fixture: set `LIMO_CFS_FIXTURES=/global/cfs/cdirs/m4999/team16/Limo` to enable the real
0.6B T=8 acceptance check. See `limo/README.md` for commands that analyze all nine configurations.
