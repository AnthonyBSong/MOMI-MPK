This directory is for all python, c++, html, etc. scripts for figure generation.

| Script | Output |
|---|---|
| `week1_figures.py <experiments> <raw> <out> [--png]` | `figures/week1/fig_*.pdf`, the figures of `docs/report/week1/week1_report.tex`. The memory-over-time and per-worker timeline figures need the gitignored traces, which are in the shared clone on Perlmutter. |
| `baseline_figures.py <experiments> <out> [--png]` | `figures/week1/fig_bl_*.pdf`, the figures of the serving-system baselines and MPK problems in the same report; everything they need is in git. |
| `week2_graphs.py <tgraph_dir> <week1_tables> <lifetimes_tables> <out> [--layer K] [--name N]` | `figures/week2/<model>_<run>_{operator_graph,task_graph,layer<K>_tasks}.dot` (rendered to `.pdf` when Graphviz `dot` is on PATH, else render on a laptop with `dot -Tpdf`) and `<model>_<run>_lifetimes.pdf`; inputs are a run's raw task graph, its `analyze_task_graph.py` tables and its `limo.lifetimes` tables |
| `tgraph_figs.py <tgraph_dir> <lifetimes_tables> <out> [--layer K] [--name N]` | `figures/week2/<name>_{linearized,task_events,dataflow,lifetimes,live_bytes}.{pdf,png}`: one layer as MPK linearizes it (events to contiguous task ranges, paper Fig. 5f), the attention half at task level (Fig. 7 style), producers/consumers per buffer, lifetimes of two layers, live bytes over the whole model. Matplotlib only, runs on Perlmutter; replaces `week2_graphs.py`'s lifetime PDF of the same name |

`week2_figures.py <experiments> <date> <out> [--png] [--sketch]`: `--sketch` writes hand-drawn variants
(`fig_*_sketch.*`) using matplotlib's `path.sketch`; set `SKETCH_FONT=/path/to/xkcd-script.ttf` for a handwriting
font (from github.com/ipython/xkcd-font), otherwise the normal font is kept.
