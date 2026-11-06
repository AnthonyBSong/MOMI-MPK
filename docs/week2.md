# Week 2 (Nov 3 – 9): tensor producers/consumers, graph parser, lifetimes, instrumentation design

Owner: Anthony Song. Builds on `docs/week1_baseline.md` and the week-1 report (`docs/report/week1/`). Every
number below cites the result folder it came from or is labeled an estimate. Read `PLANNING.md` 3.1 and 3.3
first; this page is the concrete week-2 slice of those items plus the BurstGPT replay that feeds 3.2.

## Implementation status, 2026-11-05

The CPU parser, versioned producer/consumer analysis, lifetime sweep, verified analytical pool,
and summary integration are implemented. See `limo/README.md` for reproducible commands and formats.
Results are `experiments/Qwen3-{0.6B,1.7B,8B}_110226/tables/mpk_{8,64,512}tok/`;
`experiments/memory_analysis_110526/tables/memory_comparison.csv` combines their compact summaries.
Representative figures are under `figures/week2/Qwen3-0.6B/`, with DOT and figure manifests in the
corresponding experiment's `graphs/` directory. Detailed range/version CSVs are regenerable and ignored.

The instrumentation design is complete in `docs/instrumentation.md`; it supersedes the preliminary
instrumentation sketch below. Fork implementation, GPU validation, profiler/KV trace parsing and BurstGPT
replay remain separate work. The CPU live-byte curve is an ASAP schedule result, not an arbitrary-schedule
bound or measured timeline. T=64/512 remain static-only on the current A100 baseline.

## 1. What week 1 left undone

Everything in the proposal's week-1 column is done (report, "Completion checklist"). What the report and the
repository show as not done, blocked, or only possible with a change on the fork:

| Item | Status after week 1 | Where it blocks |
|---|---|---|
| Buffer lifetimes and peak-live-memory bound (PLANNING 3.1, last bullet) | not started; inputs ready (`tensors.csv`, `annotated_edges.csv`, raw `task_graph_rank0.json` on CFS) | this week's main deliverable |
| `limo/` package | README only, no code | parser, lifetimes, trace tools go here |
| Live-vs-allocated timelines (3.3) | not started | level 1 needs per-layer windows; level 2 needs the task-id log below |
| Profiling of decoding steps | blocked: MPK stops every request after the first step when profiling is compiled in | fork change (header only, see 4) |
| Profiler header overwrite on A100 | worked around in `scripts/analysis/export_profiler_trace.py`; 2 events lost per profile | fork change |
| Task id in profiler entries | MPK records (worker, task type, begin, end) only | fork change; without it tasks join to layers only by pattern matching |
| KV event log (`KVEventLog`) | exists in MPK, never wired into our driver; no `kv_logs/` results | one driver line plus a compile flag; no fork change |
| More than one request per run | every run so far is R=1 with the demo's 39-token prompt | BurstGPT replay below |
| BurstGPT | `data/burstgpt/README.md` describes a fetch script and samples that do not exist; `configs/workloads/` has no BurstGPT-derived config | this week |
| Workload matrix (PLANNING 4) | only T in {8, 64, 512} at R=1; 64 and 512 do not compile on the A100 | T stays at 8 until the attention task is changed on the fork |
| Split-KV scratch (3.8) | cannot run on the A100 (`Unsupported target CC: 80`) | report the static number only |
| Tied-embedding weight reuse (3.7) | not started; measured cost 0.29 GiB (0.6B), 0.59 GiB (1.7B) of padded `lm_head` copy (report, memory table) | driver change, later week |
| Graph visualizations | none; MPK ships `scripts/display_task_graph.py` (graphviz, one node per task and event) which is too large for 7,596 tasks | this week, collapsed views |
| Profiler timestamps wrap | `%globaltimer_lo` is 32-bit, wraps every 4.29 s; the Qwen3-8B run is already 3.40 s (`experiments/Qwen3-8B_110226/tables/summary.csv`) | exporter must unwrap once profiles cover whole runs |

## 2. Deliverables this week

All of these are pure Python and run on a laptop; only the inputs come from Perlmutter (section 5).

### 2.1 Task-graph parser: `limo/tgraph.py`

Input: a run's `task_graph_rank0.json`, `test_rank0.cu` and `kernel_metadata_rank0.json` from
`experiments/<model>_<date>/tgraphs/<run>/`, plus `tensor_guids.json` and `annotated_graph.txt` when present.
Reuse the regexes in `scripts/analysis/analyze_task_graph.py`; that script stays as the table generator.

What the JSON holds (from `src/kernel/runtime.cc`, the `json_task` block):
- `all_tasks[i]`: `task_type`, `variant_id`, `inputs[]`, `outputs[]`, `trigger_event`, `dependent_event`,
  `request_id`, `expert_offset`, `kv_idx`, `merge_task_offset`, `task_offset`.
- each input/output: `base_ptr` (the tensor name), `offset` (bytes from the base), `data_type` (941 = bf16,
  950 = fp32, 965 = int64; table in MPK's `scripts/parse_task_graph.py`), `dims`, `strides`.
- `all_events[i]`: `event_type`, `num_triggers`, `first_task_id`, `last_task_id`.
- `first_tasks`: the task ids launched at the start of each step.
- runtime task IDs carry iteration in the high 32 bits; event IDs carry owner/tag fields above the
  low 32-bit index. Preserve raw IDs and use the full invalid sentinels from `runtime_header.h`.

Build in this order:
1. **Decode** tasks and events into dataclasses; map type numbers to names from `runtime_header.h` the way
   MPK's `parse_task_graph.py` does, so the enum stays in sync with the fork.
2. **Dependency DAG.** A task waits on `dependent_event`; finishing a task counts one trigger on
   `trigger_event`; an event with all `num_triggers` counted launches tasks `first_task_id..last_task_id`.
   Check the DAG against MPK's own walk (the verification function next to `print_task_graph` in
   `runtime.cc`, which prints "Number of triggered events"): same task count reached, no cycle.
3. **Byte ranges.** For each task io: `start = offset`, `extent = dtype_bytes * (1 + sum((dim_i - 1) * stride_i))`
   (strides are in elements). Assert `start + extent <= cudaMalloc bytes` for every MPK-allocated buffer; this
   is the check that the formula is right.
4. **Producers and consumers per tensor and per byte range.** Keep versions: MPK reuses one buffer per role
   across all 28 layers (`rmsnorm_out`, `attn_in`, ... appear once in `tensors.csv` with hundreds of writer
   tasks), so a write by a later layer starts a new value. A value = (tensor, range, writer task set); its
   readers are the consumers reachable before the next overlapping write.
5. Output a `graph.json` summary plus a per-value CSV; add a synthetic-graph test next to
   `tests/test_analyze_task_graph.py`.

Counts to reproduce as a sanity check: 7,596 tasks, 1,838 events, 298 tensors referenced for Qwen3-0.6B at
T=8 (`experiments/Qwen3-0.6B_110226/tables/mpk_8tok/tgraph_summary.json`); 14,316 tasks for Qwen3-8B.

### 2.2 Lifetimes and the static bound: `limo/lifetimes.py`

- **Interval per value** in a topological order of the DAG: first writer level to last reader level.
- **Peak live bytes under the dependency order**: sweep the ASAP level schedule, sum live values per level.
  Report next to the allocation sum (2.76 MiB of intermediates at T=8 for 0.6B, 176.5 MiB at T=512;
  `tgraph_summary.json` of the respective runs). Expect the gap to be small at T=8 and dominated by
  `argmax_in` at T=512; that is the number the report asked for.
- **May-overlap relation** for the planner (3.6): two values may share storage only if every writer or reader
  of one reaches every writer or reader of the other in the DAG (Lamprou et al., cited in PLANNING 3.6).
  Reachability as bitsets over tasks is cheap here: 7,596² bits is 7 MB, 14,316² bits is 26 MB (estimate).
  Doing it at the operator-graph level (229 layers, 285 edges) and refining inside a layer is the fallback.
- **Greedy pooled size** (first fit by size, 256-byte alignment) as the third number, so the week-2 table is
  `sum of cudaMalloc | peak live | pooled`, per model and T, from the existing 9 task graphs. No GPU.
- Exclude weights, KV views, shuffled copies and the five dead buffers from the pool; list them separately.

### 2.3 Visualizations: `scripts/figure-gen/week2_graphs.py` writing DOT into experiment `graphs/` and PDF/PNG into `figures/week2/`

Graphviz is the right tool for the operator graph and a collapsed task graph; use matplotlib for lifetimes.
- **Operator graph** from `annotated_edges.csv` + `tensors.csv`: 229 nodes (293 for 8B), nodes colored by
  task type, edge labels = tensor name and bytes, one `subgraph cluster` per transformer layer, residual
  edges (`[STRIPPED]`) dashed. Renders in seconds.
- **Task graph, collapsed**: one node per (layer, task type) with the task count and the byte range span,
  events as small diamonds. Also a `--layer k` option that draws every task of one transformer layer at full
  detail (about 270 tasks for 0.6B: 7,596 / 28, estimate), using MPK's `display_task_graph.py` node content.
  Never draw all 7,596 tasks in one dot file; dot does not finish.
- **Lifetime chart**: values on the y axis, topological level on the x axis, bar = live interval, color = role;
  a second panel with the live-bytes curve and the peak marked.
- **Profiled step, per layer**: regroup the week-1 Gantt by inferred layer (section 2.4) to show how
  far apart producer and consumer of each buffer run in time.
Rendering needs the `dot` binary. Generate the `.dot` anywhere and render on the laptop
(`brew install graphviz`); do not depend on graphviz existing on Perlmutter.

### 2.4 Parsers for the other week-1 outputs: `limo/trace.py`

- **Profiler CSV** (`traces/<run>/*.csv` from `export_profiler_trace.py`; columns `task_type_id,
  task_type_name, block_idx, group_idx, event_no, begin_ts, end_ts, duration_ns`): per-worker task sequence,
  unwrap 32-bit timestamps per worker (monotone within a worker), step boundaries from the scheduler's
  `TASK_SCHD_PREPARE_BATCH` events (one per step). Level-1 layer windows: tasks are dispatched in dependency
  order, so the repeating `RMS_NORM → LINEAR … → SILU_MUL → LINEAR_WITH_RESIDUAL` pattern marks layer
  boundaries; count 28 repeats for 0.6B and 1.7B, 36 for 8B. Label this as inferred until the task-id log
  exists.
- **KV event log replay** (`kv_logs/<run>/kv_event_log.pt`): format in `KVEventLog` in
  `python/mirage/mpk/kv_planner.py`, 4 ints per event, types ALLOC / FREE / ITER / MOVE, no timestamps. ITER
  events number the steps; joined with the profiler's per-step `TASK_SCHD_PREPARE_BATCH` timestamps this gives
  the page-count-over-time curve without any kernel change. Output: live pages per step, live tokens per step
  (from `prompt_lengths` and steps), pool pages; the three series PLANNING 3.2 asks for.
- **Run tables** (`tables/<run>/metrics.json`, `summary.csv`): already handled by `summarize_runs.py`; add
  the new columns (peak live, pooled, pages live max) there rather than a new script.

### 2.5 Timestamp and event instrumentation: design now, implement as fork commits next week

Each is a focused, default-off commit on the fork's `limo` branch (`docs/decisions.md`, 2026-11-02 rule).
All but the last are header-only: nvcc compiles `persistent_kernel.cuh` and `profiler.h` from
`mirage/include` at every run (`get_compile_command` in `persistent_kernel.py` adds that include path), so
no 15-minute C++ rebuild, only the usual 50-second nvcc at run start.

1. **Task id next to each profiler entry.** The worker loop calls `PROFILER_EVENT_START(task_desc->task_type,
   task_counter)` and the matching END; the 9-bit event field holds the task type and the 13-bit `event_no`
   is a per-worker counter. Keep that format and add a parallel buffer `task_id_log[worker * stride +
   task_counter] = task id` behind `-DMPK_TASK_ID_LOG=<stride>`, written by the same predicate thread. The
   exporter joins on (worker, `event_no`). Watch the 13-bit `event_no` wrap at 8,192 tasks per worker: about
   79 tasks per worker per step for 0.6B (7,596 / 96), so it wraps after about 100 steps (estimate); the
   buffer order per worker is authoritative, not `event_no`.
2. **Profile all steps.** Replace the `if (true)` under `MPK_ENABLE_PROFILING` in `prepare_next_batch`
   (and the `return false` in the single-request variant) with a check of a new flag
   `MPK_PROFILE_ALL_STEPS`; without the flag behaviour stays upstream's. Size the buffer with the driver's
   existing `--profiler-entries`: 2 entries per task per step, 9,431 task events in one 0.6B step
   (`tables/mpk_8tok_prof/profile_summary.json`), so about 19k entries per step and 4M entries (30 MB) for a
   200-step run (estimate).
3. **Scheduler header.** Give the scheduler kernel its own header slot or buffer region so
   `PROFILER_INIT` from the 12-block scheduler no longer overwrites the 96-worker header; then
   `export_profiler_trace.py` loses its workaround and the 2 lost events per profile.
4. **Timestamps on KV events.** Extend `MPK_KV_LOG` to 5 ints with `%globaltimer_lo`, or keep 4 ints and
   rely on the ITER-to-PREPARE_BATCH join from 2.4. Decide after 2.4 shows whether the join is exact; if it
   is, skip this commit.
5. **64-bit timer or unwrap.** Prefer unwrapping in the exporter (no kernel change); record the decision.
6. **Per-request generation cap** (`max_lengths` meta tensor, used only when present). Needed to replay
   BurstGPT response lengths exactly; see 3. This one touches `runtime_header.h` and the init path, so it
   may need the C++ rebuild; check whether the meta-tensor list is parsed in the generated code only.
7. **A100 attention beyond 48 tokens per step**: out of scope this week; keep in the list so the matrix can
   grow later.

Host-side timestamps (request arrival, admission, completion) come for free from the KV log: the first ALLOC
for a batch slot is the admission step, the last FREE is completion, and ITER gives the step; with the
PREPARE_BATCH timestamps that is a wall-clock interval per request.

## 3. BurstGPT replay for Qwen3 (feeds PLANNING 3.2, 4)

The cheap version first. MPK's offline scheduler already queues requests: `tokens` has one row per request,
`total_num_requests = tokens.shape[0]`, and `prepare_next_batch` admits `next_request_id` rows FIFO whenever a
batch slot and token room are free (`persistent_kernel.cuh`, the "Add new prefill requests" loop). Our driver
ties the row count to `--max-num-batched-requests`; decoupling them is the whole hack. Arrival times collapse
to t=0, which is fine for the memory questions (page lifetimes, fragmentation, idle capacity) and is what
PLANNING 3.2 calls offline mode.

1. **Fetch and sample** (`scripts/setup/fetch_burstgpt.sh`, `scripts/analysis/sample_burstgpt.py`; the
   README in `data/burstgpt/` already promises both). The CSV columns to expect are a timestamp in seconds,
   model, request tokens, response tokens, total tokens, log type; confirm against the download. Sample N
   requests, keep the columns we use, scale `response tokens` so that prompt + response <= `max_seq_length`
   (512 today), and write `data/burstgpt/samples/<name>.json`: a list of `{arrival_s, prompt_tokens,
   response_tokens}`. Commit the sample (small), not the CSV.
2. **Driver option** `--requests <sample.json>` in `scripts/experiments/qwen3_driver.py`: build `tokens` with
   N rows, each row = chat template plus filler token ids up to `prompt_tokens` (BurstGPT has no text; a
   fixed or random id from the vocabulary keeps the memory behaviour, the output is garbage and that is fine),
   per-row `prompt_lengths`, `step` and `num_new_tokens` of length N, `--max-num-batched-requests R` left
   as the slot count. Keep the header's list of differences from upstream complete. Also wire `KVEventLog`
   (one line before `compile()`, a `--kv-log` flag) and save its tensor to `kv_logs/<run>/`.
3. **Response lengths**: the kernel stops a request only at EOS or `max_seq_length`. First run with natural
   EOS and record the actual lengths; if the distribution matters for the report, add fork commit 6 above.
4. **Config** `configs/workloads/burstgpt_replay.json`: 0.6B, T=8, R in {1, 2, 4}, N=16 requests, KV log on,
   tgraph saved; one entry per R so compile configs are grouped (same rule as week 1).
5. **Real arrival times** (later, optional): MPK's HTTP engine (`python -m mirage.engine.launch_server`) with
   `demo/qwen3/demo_online.py` hacked to sleep until each BurstGPT timestamp. The endpoint takes only
   `messages` and `stream`, no `max_tokens`, and the engine has not been run on the A100 yet. Treat it as a
   week-3 experiment, not a week-2 dependency.

## 4. What needs Perlmutter, in order

Login node, no GPU (do first; everything in section 2 can then proceed on the laptop):
1. `cd /global/cfs/cdirs/m4999/team16/Limo && git pull && git submodule update --init --recursive` (the
   repository now pins `mirage/` as a submodule; the built fork does not change).
2. Copy one task graph set to the laptop for parser development:
   `experiments/Qwen3-0.6B_110226/tgraphs/mpk_8tok_guids/` (`task_graph_rank0.json`, `test_rank0.cu`,
   `kernel_metadata_rank0.json`, `annotated_graph.txt`) and the same run's `traces/mpk_8tok_prof/*.csv` and
   `profiler_raw.pt`. Also the 8B and the 512-token graphs. These stay gitignored.
3. Fetch BurstGPT on the login node (internet access), run the sampler, commit the sample JSON.
4. Dry-run the driver change with `run_config.py --dry-run`; the ported `--requests` code path is mostly
   tensor shapes and can be unit-tested without a GPU.

GPU runs (one allocation, `launch.sh`, A100-40GB; about 75 s of GPU per 0.6B MPK run, from the week-1
driver note; total under 15 GPU-minutes, estimate):
5. `mpk_8tok_kvlog`: the week-1 0.6B run with the KV log on, R=1. Checks the log wiring and gives the first
   page timeline. Verify with `KVEventLog.verify()`.
6. `burstgpt_R1`, `burstgpt_R2`, `burstgpt_R4`: the replay config, 0.6B, KV log on. Save `tokens` lengths
   per request. This is the first multi-request data the project has.
7. Only if fork commits 1 and 2 land this week: `mpk_8tok_prof_all`, 0.6B, profiling every step with the
   task-id log, `--profiler-entries` sized per 2.5.2. Otherwise this is the first week-3 run.
8. After every run: `./project.sh analyze experiments/Qwen3-0.6B_<date>`, extend `analyze_experiment.sh` to
   call the new parsers so tables land in `tables/<run>/`, commit tables only.

## 5. Decisions to log in `docs/decisions.md` when made

- Version semantics for reused buffers in the lifetime analysis (value = write version, not tensor).
- Overlap safety from DAG reachability only, never from observed trace order (restates PLANNING 3.6).
- KV timestamps by join (2.4) versus by kernel log change (2.5.4).
- Offline FIFO replay first, HTTP engine for arrivals later.
