Unit tests for limo/ (graph parsing, interval planning, rewrite) that run on CPU in CI or a laptop.

`pytest tests/` from the repo root. `synthetic.py` builds tiny task graphs in MPK's JSON shape for `test_tgraph.py`
and `test_lifetimes.py`; every expected number there is checkable by hand from the graph drawn in its docstring.
