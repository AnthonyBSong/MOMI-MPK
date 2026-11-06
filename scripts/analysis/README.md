Turn raw outputs (tgraphs, profiler traces, KV logs) into small tables under experiments/.../tables/. Takes input and output paths as arguments.

| File | Input → output |
|---|---|
| `analyze_experiment.sh <exp...>` | runs everything below that applies to `experiments/<model>_<MMDDYY>` |
| `analyze_task_graph.py <tgraph_dir> <out_dir> [--run-log] [--guid-map]` | `task_graph_rank0.json` + `test_rank0.cu` → `tgraph_summary.json` (task counts, `cudaMalloc` inventory, unused buffers, split-KV scratch, operator-graph counts), `tensors.csv` (name, guid, purpose, size, writer and reader task counts), `annotated_edges.csv` (operator-graph edges with tensor names) |
| `export_profiler_trace.py <profiler_raw.pt> <stem>` | raw buffer → `.perfetto-trace` + per-task `.csv`; works around the A100 header bug in MPK's exporter (`KeyError((12, 0))`) |
| `profile_task_stats.py <trace.csv> <out_dir>` | → `profile_task_stats.csv` (time per task type), `profile_summary.json` |
| `summarize_runs.py <exp> <out_dir>` | all `tables/<run>/` → `summary.csv` |
| `compare_baselines.py <exp> <out_dir>` | MPK, PyTorch ladder, vLLM and SGLang runs under the shared protocol → `baseline_comparison.csv` (latency, throughput, weights, KV pool, capacity and granularity, KV actually used, activations, CUDA graph memory, total GPU memory, startup, memory-bandwidth use, agreement with the eager tokens; for the PyTorch rows, the profile of the matching `prof_<mode>` run) |
| `compare_replays.py <exp> <out_dir>` | BurstGPT replays and simulations → `replay_comparison.csv` (latency percentiles, live versus allocated KV, pool use); for each MPK KV page log run `mpk_kvlog*` with a simulated twin `sim_<run>`, `kvlog_validation<suffix>.json` (real MPK versus the simulator) |
| `check_output_layer.py <exp>` | feeds MPK's generated tokens (one request and each of 8) back through the PyTorch model on the CPU and finds which output-layer columns explain MPK's wrong tokens → `tables/output_layer_check/{agreement.csv, divergence.json}` |
| `check_output_layer_dump.py <exp> <run...>` | a run's `traces/<run>/output_layer_dump.pt` (qwen3_driver.py `--dump-output-layer`) → `tables/<run>/output_layer_dump_check.json`: at the last step, which 64-column blocks of MPK's output-layer scores differ from PyTorch's product of the same input, whether the wrong values fit the output layer applied to some other input, whether the per-task maxima match the scores, how much of the first blocks holds the sentinel probe's marker value, and (when saved) whether MPK's copy of the output-layer weights changed; whether all requests generated the same tokens and how many positions agree with the PyTorch model (teacher forcing). Prints one `VERDICT` line per run |
| `burstgpt_to_qwen.py <out_dir> <raw.csv...>` | BurstGPT trace → Qwen request samples and statistics in `data/burstgpt/qwen/` |

Week-2 CPU analysis: `python -m limo.memory.lifetimes RUN_DIR OUT_DIR --mirage-root SOURCE` adds a validated DAG,
versioned producer/consumer table, lifetime sweep and verified analytical pool. The existing wrapper accepts
`--memory-only --raw-root RAW_EXPERIMENTS_ROOT --mirage-root SOURCE`, with `LIMO_PYTHON` selecting the
interpreter. It reads shared inputs and writes to the passed local experiment directories.
`compare_memory.py EXPERIMENTS_ROOT OUT_DIR` writes a cross-model/config comparison CSV and input hashes.
See `limo/README.md` for outputs and exact interpretation; an ASAP peak is not an arbitrary-schedule bound.

Batch exact-range outputs are under `tables/<run>/memory/`; the original report tables stay at `tables/<run>/`.
