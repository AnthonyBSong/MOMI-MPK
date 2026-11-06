# CPU tests

Use Python 3.10+ with pytest, numpy and Matplotlib: `python -m pytest -q tests` from the repository root.
No Mirage, Torch, CUDA, model weights or GPU is needed. Tests exercise event launch/wait dependencies,
strided spans, views, partial writes, versioning, inclusive lifetime unions, reachability-based pooling,
input diagnostics, read-only raw inputs, deterministic tables and compatible summaries.

Optional shared fixture: set `LIMO_CFS_FIXTURES=/global/cfs/cdirs/m4999/team16/Limo` to enable the real
0.6B T=8 acceptance check. See `limo/README.md` for commands that analyze all nine configurations.

Unit tests for limo/ (graph parsing, interval planning, rewrite) that run on CPU in CI or a laptop.

`pytest tests/` from the repo root. `synthetic.py` builds tiny task graphs in MPK's JSON shape for `test_tgraph.py`
and `test_lifetimes.py`; every expected number there is checkable by hand from the graph drawn in its docstring.

`test_memory_analysis.py` exercises the independent `limo.memory` APIs and `memory_graphs.py`;
`test_tgraph.py` and `test_lifetimes.py` retain coverage of the report pipeline.
