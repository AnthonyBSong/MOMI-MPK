Our Python package. Task-graph parsing, buffer lifetimes, memory plan (pool offsets), generated-CUDA rewrite, trace parsing, and verification. No GPU needed for anything except verify.

Pure Python 3.8+ with numpy; never imports torch or mirage (MPK's enums are read from `mirage/include/.../runtime_header.h`,
or `$MIRAGE_HOME`). Run from the repo root; tests in `tests/` use hand-built graphs (`pytest tests/`).

| Module | Input → output |
|---|---|
| `tgraph.py` (`python -m limo.tgraph <tgraph_dir> --out <tables_dir> [--check tgraph_summary.json]`) | `task_graph_rank0.json` + `test_rank0.cu` → `graph.json` (counts, DAG checks against MPK's event walk, byte-range check against each `cudaMalloc`, value counts and flags), `values.csv` (one row per value = tensor version: byte range, writer and reader tasks, ASAP levels). `TaskGraph` exposes tasks, events, levels and reachability bitsets for the other modules |
| `lifetimes.py` (`python -m limo.lifetimes <tgraph_dir> --out <tables_dir>`) | → `lifetimes.csv` (interval and pool offsets per value), `lifetimes_summary.json` (sum of `cudaMalloc`, peak live bytes under the ASAP order, greedy pooled size per value and per whole buffer, the per-buffer plan `{name: {pool, offset}}`, excluded tensors) |
| `trace.py` (`python -m limo.trace profile\|kv\|run ...`) | whole-run profiler buffers and KV page logs → per-task, per-step and per-request tables (see its header; week2.md 2.4) |
| `lifetimes.py --table <out.csv> <lifetimes_summary.json>...` | one row per run: the week-2 static-bound table |

Rules followed (PLANNING 3.6): plan at buffer level for the rewrite, value level as the lower bound; two items share
bytes only if every access of one reaches every access of the other in the task DAG; weights, KV views, shuffled
weight copies, rotary tables, token io and dead buffers are never pooled and are listed separately.
