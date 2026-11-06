Results only. Every number in `docs/` comes from a file in here.

## Layout

`<model>_<MMDDYY>/<kind>/<run>/`, where `<MMDDYY>` is the date of the session that created the folder (later runs
can be added to it with `run_config.py --date`) and `<kind>` is one of:
- `tables/` (committed): small result files of each run, plus tables that compare runs of the folder.
- `tgraphs/` (gitignored): MPK's task graph and generated CUDA code.
- `traces/` (gitignored): run logs, GPU memory timelines, profiler buffers, saved output layers.

The raw files of the shared runs live in the Perlmutter clone at `/global/cfs/cdirs/m4999/team16/Limo/experiments/`.

For example, for the MPK run `mpk_8tok` of `Qwen3-0.6B_110226`:
- `tables/mpk_8tok/`: `run.json` (exact command, config file, MPK commit, GPU, date, exit code and, for a failed run,
  the end of its log), `metrics.json` (time and GPU memory), `output.json` (generated tokens), `tgraph_summary.json`,
  `tensors.csv` (one row per tensor: name, MPK guid, purpose, size, writer and reader task counts),
  `annotated_edges.csv` (MPK's operator graph with tensor names), `tensor_guids.json` (MPK's full guid-to-name list),
  `profile_task_stats.csv` and `profile_summary.json` (profiled runs).
- `tgraphs/mpk_8tok/`: `task_graph_rank0.json`, `test_rank0.cu` (generated CUDA), `kernel_metadata_rank0.json`,
  `annotated_graph.txt`.
- `traces/mpk_8tok/`: `run.log`, `smi_timeline.csv` (GPU memory every 100 ms), `profiler_raw.pt`,
  `*.perfetto-trace`, the per-task profile `*.csv`.

`tables/summary.csv` collects all runs of a folder.

## Folders and run names

**Week 1, `*_110226`** (configs/workloads/week1_baseline.json and configs/system/{tensor_guids, tokens_per_step_sweep,
split_kv}.json):
- `torch`: the demo's PyTorch path, no MPK.
- `mpk_8tok`, `mpk_64tok`, `mpk_512tok`: MPK with at most 8, 64 or 512 tokens per step.
- `mpk_8tok_prof`: MPK with its profiler. `mpk_8tok_guids`: MPK, recording tensor guids.
- `mpk_splitkv_*`: split-KV attention attempts.

**Serving-system baselines, `*_110426`** (configs/system/baseline_*.json, shared protocol):
- `mpk_proto_128tok`, `mpk_proto_1tok`: MPK with one request, 128 and 1 generated tokens; their difference gives the
  time per output token. `mpk_proto_b8_128tok`: the same with 8 requests, which crashed before the fix below.
- `pt_eager`, `pt_fusion`, `pt_cudagraph`, `pt_fusion_cudagraph`: the PyTorch ladder; `pt_<mode>_first` are the first
  runs of the modes whose speed varies between nodes, and `pt_cudagraph_weights_copied` the first CUDA-graph runs,
  which copied all weights on every replay.
- `prof_<mode>`: the same PyTorch modes under the profiler.
- `vllm_*`, `sglang_*`: vLLM and SGLang, each `default` (as shipped), `mpk_kv` (KV pool the size of MPK's) and
  `eager` (no CUDA graphs).
- `baseline_comparison.csv`: all of the above in one table.

**BurstGPT replays, `*_110426`** (configs/workloads/burstgpt_qwen.json):
- `replay_vllm_*`, `replay_sglang_*`: vLLM and SGLang on two slices of the trace (`typical`, `peak60`).
- `sim_mpk_*`: MPK's KV policy in the CPU simulator on the same slices.
- `mpk_kvlog`, `mpk_kvlog_r1`: real MPK runs with its KV page event log, for eight requests and for one; `sim_mpk_kvlog`
  and `sim_mpk_kvlog_r1` are the simulator on the same requests, and `kvlog_validation*.json` compare them.
- Each replay has `requests.csv` and `kv_timeline.csv`; `replay_comparison.csv` collects them.

**Batched MPK on the A100, `*_110426`** (configs/system/mpk_batch_probe.json and mpk_batch_fix.json):
- `probe_b<requests>_prompt<tokens>_seq<length>`: which batched configurations crash without the fix.
- `mpk_batch_check`: MPK's own batch test with 1, 2 and 8 requests, before the fix.
- `fix_b1_128tok`, `fix_b2_128tok`, `fix_b8_128tok`: 1, 2 and 8 requests with the driver's attention parameter fix.
- `output_layer_check`: which output-layer columns explain MPK's tokens (scripts/analysis/check_output_layer.py).
- `mpk_step_time.csv`: MPK's time per step with 1 and 8 requests against vLLM and SGLang
  (scripts/analysis/mpk_step_time.py).

**Output-layer probes, `Qwen3-0.6B_110526`** (configs/system/mpk_output_layer_probe.json):
- `probe_<probe>_b8`: 8 identical requests, each run with one MPK header patch from scripts/experiments/mpk_probes
  (`probe_stock_b8` without a patch). Each has `output_layer_dump_check.json` and `output_layer_scores_excerpt.csv`
  (scripts/analysis/check_output_layer_dump.py); the saved output layers are in `traces/`.
- `output_layer_probe_comparison.csv`: which runs are bit-identical to `probe_stock_b8`.
