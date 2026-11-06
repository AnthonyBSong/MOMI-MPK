This directory is for all python, c++, html, etc. scripts for figure generation.

| Script | Output |
|---|---|
| `week1_figures.py <experiments> <raw> <out> [--png]` | `figures/week1/fig_*.pdf`, the figures of `docs/report/week1/week1_report.tex`. The memory-over-time and per-worker timeline figures need the gitignored traces, which are in the shared clone on Perlmutter. |
| `baseline_figures.py <experiments> <out> [--png]` | `figures/week1/fig_bl_*.pdf`, the figures of the serving-system baselines and MPK problems in the same report; everything they need is in git. |
| `week2_graphs.py <tgraph_dir> <week1_tables> <lifetimes_tables> <out> [--layer K] [--name N]` | `figures/week2/<model>_<run>_{operator_graph,task_graph,layer<K>_tasks}.dot` (rendered to `.pdf` when Graphviz `dot` is on PATH, else render on a laptop with `dot -Tpdf`) and `<model>_<run>_lifetimes.pdf`; inputs are a run's raw task graph, its `analyze_task_graph.py` tables and its `limo.lifetimes` tables |

`memory_graphs.py TABLE_DIR FIGURE_DIR --dot-dir EXPERIMENT_GRAPH_DIR [--task-ids ID ...] [--render-dot]`
reads graph/lifetime tables and writes lifetime/live-memory charts and paginated graph PDFs/PNG previews.
DOT and the figure manifest go into experiment outputs. Matplotlib >=3.5 is required; Graphviz is optional.
Labels distinguish analytical topological levels from measured timestamps and identify static-only A100 runs.

For batch outputs, TABLE_DIR is `tables/<run>/memory/`. `week2_graphs.py` retains its original four-directory interface.
