Results only. Layout: `<model>_<MMDDYY>/<kind>/<run>/` with kind in tgraphs, traces, kv_logs, tables. Raw traces are gitignored; tables are committed.

`<MMDDYY>` is the date of the session that created the folder; later runs can be added to it with
`run_config.py --date`. A run's files are split by kind under the same run name. For example, for the MPK run
`mpk_8tok` of `Qwen3-0.6B_110226`:
- `tables/mpk_8tok/` (committed): `run.json` (exact command, config file, MPK commit, GPU, date, exit code and, for a
  failed run, the end of its log), `metrics.json` (time and GPU memory), `output.json` (generated tokens),
  `tgraph_summary.json`, `tensors.csv` (one row per tensor: name, MPK guid, purpose, size, writer and reader task
  counts), `annotated_edges.csv` (MPK's operator graph with tensor names), `tensor_guids.json` (MPK's full
  guid-to-name list), `profile_task_stats.csv` and `profile_summary.json` (profiled runs).
- `tgraphs/mpk_8tok/` (gitignored): `task_graph_rank0.json`, `test_rank0.cu` (generated CUDA), `kernel_metadata_rank0.json`,
  `annotated_graph.txt`.
- `traces/mpk_8tok/` (gitignored): `run.log`, `smi_timeline.csv` (GPU memory every 100 ms), `profiler_raw.pt`,
  `*.perfetto-trace`, the per-task profile `*.csv`.

Run names used so far: `torch` (PyTorch path, no MPK); `mpk_8tok`, `mpk_64tok`, `mpk_512tok` (MPK with at most 8, 64 or
512 tokens per step); `mpk_8tok_prof` (MPK with its profiler); `mpk_8tok_guids` (MPK, recording tensor guids);
`mpk_splitkv_*` (split-KV attention attempts).
Serving-system baselines (configs/system/baseline_*.json): `mpk_proto_*` (MPK under the shared protocol), `pt_*`
(PyTorch ladder), `vllm_*` and `sglang_*` (each with `default`, `mpk_kv`, `eager`); their tables also include
`baseline_comparison.csv`. BurstGPT replays (configs/workloads/burstgpt_qwen.json): `replay_vllm_*`,
`replay_sglang_*`, `sim_mpk_*` (KV policy simulator, CPU only) and `mpk_kvlog` (MPK's KV page log); each has
`requests.csv` and `kv_timeline.csv`, and the folder has `replay_comparison.csv`.

`tables/summary.csv` collects all runs of a folder. Raw files for the shared runs live in the Perlmutter clone at
`/global/cfs/cdirs/m4999/team16/Limo/experiments/`.
