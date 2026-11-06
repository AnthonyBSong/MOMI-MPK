This directory is for all python, c++, html, etc. scripts for figure generation.

| Script | Output |
|---|---|
| `week1_figures.py <experiments> <raw> <out> [--png]` | `figures/week1/fig_*.pdf`, the figures of `docs/report/week1/week1_report.tex`. The memory-over-time and per-worker timeline figures need the gitignored traces, which are in the shared clone on Perlmutter. |
| `baseline_figures.py <experiments> <out> [--png]` | `figures/week1/fig_bl_*.pdf`, the figures of the serving-system baselines and MPK problems in the same report; everything they need is in git. |
| `poster_figures.py <experiments> <out>` | `figures/poster/fig_poster_memory_gap.{pdf,png}`: the poster's motivation figure, MPK's GPU memory split into needed, idle KV pages and duplicated weights, next to allocated versus used KV cache under the busiest BurstGPT minute; everything it needs is in git. |
