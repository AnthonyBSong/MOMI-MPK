Turn raw outputs (task graphs, profiler traces, KV logs, saved output layers) into small tables under
`experiments/.../tables/`. Every script takes its input and output paths as arguments.

| File | Input → output |
|---|---|
| `analyze_experiment.sh <exp...>` | runs everything below that applies to each `experiments/<model>_<MMDDYY>` folder |
| `analyze_task_graph.py <tgraph_dir> <out_dir> [--run-log] [--guid-map]` | `task_graph_rank0.json` + `test_rank0.cu` → `tgraph_summary.json` (task counts, `cudaMalloc` inventory, unused buffers, split-KV scratch, operator-graph counts), `tensors.csv` (name, guid, purpose, size, writer and reader task counts), `annotated_edges.csv` (operator-graph edges with tensor names) |
| `export_profiler_trace.py <profiler_raw.pt> <stem>` | raw profiler buffer → `.perfetto-trace` + per-task `.csv`; works around the A100 header bug in MPK's own exporter (`KeyError((12, 0))`) |
| `profile_task_stats.py <trace.csv> <out_dir>` | → `profile_task_stats.csv` (time per task type), `profile_summary.json` |
| `summarize_runs.py <exp> <out_dir>` | all `tables/<run>/` → `summary.csv` |
| `compare_baselines.py <exp> <out_dir>` | MPK, PyTorch ladder, vLLM and SGLang under the shared protocol → `baseline_comparison.csv` (see below) |
| `compare_replays.py <exp> <out_dir>` | BurstGPT replays and simulations → `replay_comparison.csv` and `kvlog_validation*.json` (see below) |
| `mpk_step_time.py <exp...>` | MPK's protocol runs with 1 and 8 requests + `baseline_comparison.csv` → `mpk_step_time.csv` (see below) |
| `check_output_layer.py <exp>` | MPK's generated tokens → `output_layer_check/` (see below) |
| `check_output_layer_dump.py <exp> <run...> [--baseline <run>]` | saved output layers → `<run>/output_layer_dump_check.json` and more (see below) |
| `burstgpt_to_qwen.py <out_dir> <raw.csv...>` | the BurstGPT trace → Qwen request samples and statistics in `data/burstgpt/qwen/` |

## Baselines and replays

- **`baseline_comparison.csv`**: one row per system, mode and batch size, with latency, throughput, weights, KV
  pool, KV capacity and granularity, KV actually used, activations, CUDA graph memory, total GPU memory, startup
  time, memory-bandwidth use, agreement with the eager PyTorch tokens, and, for the PyTorch rows, the profile of the
  matching `prof_<mode>` run.
- **`replay_comparison.csv`**: one row per replay or simulation, with first-token and per-token latency percentiles,
  live and allocated KV memory, and pool use. For each real MPK KV page log run (`mpk_kvlog*`) that has a simulated
  twin (`sim_<run>`), `kvlog_validation<suffix>.json` compares real MPK with the simulator.
- **`mpk_step_time.csv`**: MPK's demo times one whole run, so the time per step is that time divided by the number
  of steps, which comes from the KV policy simulator in `scripts/experiments/replay_burstgpt.py` (it matches MPK's own
  KV page log within one step). Also the fewest steps possible at 8 tokens per step, and vLLM's and SGLang's time per
  output token. CPU only, no third-party packages.

## The output-layer bug

Both checks run the PyTorch model on the CPU (they need the Limo environment and the model files).
- **`check_output_layer.py`** reads the tokens MPK generated for one request (`mpk_proto_128tok`) and for each of 8
  requests (`fix_b8_128tok`), and feeds them back through the PyTorch model, so every position is judged in the
  context MPK actually had. It writes `output_layer_check/agreement.csv`, the share of positions where MPK's token is
  PyTorch's best when different groups of output-layer columns are left out, and `divergence.json`, where the second
  request first differs from the single request.
- **`check_output_layer_dump.py`** reads `traces/<run>/output_layer_dump.pt`, saved by `qwen3_driver.py
  --dump-output-layer`, and compares MPK's scores in the last step with PyTorch's product of the same input. It writes
  `<run>/output_layer_dump_check.json`: which 64-column blocks are wrong, whether the wrong values fit the output layer
  applied to some other input, whether each task's maximum matches the scores, how much of the first blocks holds
  the marker value of the sentinel probe, whether MPK's copy of the output-layer weights changed (when saved), and
  how many tokens agree with the PyTorch model. It also writes `<run>/output_layer_scores_excerpt.csv` (the scores
  plotted in the report) and, with `--baseline`, `output_layer_probe_comparison.csv` (which runs are bit-identical to
  the baseline run). It prints one `VERDICT` line per run.
