Turn raw outputs (tgraphs, profiler traces, KV logs) into small tables under experiments/.../tables/. Takes input and output paths as arguments.

| File | Input → output |
|---|---|
| `analyze_experiment.sh <exp...>` | runs everything below for `experiments/<model>_<MMDDYY>` |
| `analyze_task_graph.py <tgraph_dir> <out_dir> [--run-log] [--guid-map]` | `task_graph_rank0.json` + `test_rank0.cu` → `tgraph_summary.json` (task counts, `cudaMalloc` inventory, unused buffers, split-KV scratch, operator-graph counts), `tensors.csv` (name, guid, purpose, size, writer and reader task counts), `annotated_edges.csv` (operator-graph edges with tensor names) |
| `export_profiler_trace.py <profiler_raw.pt> <stem>` | raw buffer → `.perfetto-trace` + per-task `.csv`; works around the A100 header bug in MPK's exporter (`KeyError((12, 0))`) |
| `profile_task_stats.py <trace.csv> <out_dir>` | → `profile_task_stats.csv` (time per task type), `profile_summary.json` |
| `summarize_runs.py <exp> <out_dir>` | all `tables/<run>/` → `summary.csv` |
