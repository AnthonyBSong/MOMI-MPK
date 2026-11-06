This directory is for all python, c++, html, etc. scripts for figure generation.

| Script | Output |
|---|---|
| `week1_figures.py <experiments> <raw> <out> [--png]` | `figures/week1/fig_*.pdf`, the figures of `docs/report/week1/week1_report.tex`. The memory-over-time and per-worker timeline figures need the gitignored traces, which are in the shared clone on Perlmutter. |

`week2_graphs.py TABLE_DIR FIGURE_DIR --dot-dir EXPERIMENT_GRAPH_DIR [--task-ids ID ...] [--render-dot]`
reads graph/lifetime tables and writes lifetime/live-memory charts and paginated graph PDFs/PNG previews.
DOT and the figure manifest go into experiment outputs. Matplotlib >=3.5 is required; Graphviz is optional.
Labels distinguish analytical topological levels from measured timestamps and identify static-only A100 runs.
