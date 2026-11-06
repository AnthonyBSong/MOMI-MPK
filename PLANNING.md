# Limo planning

Target: MPK, team fork `github.com/AnthonyBSong/mirage` (branch `limo` off upstream `mpk` commit `4d09bba`,
2026-11-02), cloned in `mirage/`. Hardware: Perlmutter A100 40 GB. Models: Qwen3-0.6B / 1.7B / 8B, bf16.
Read `mirage/.claude/skills/mpk-internals/SKILL.md` first. Notation: T = `max_num_batched_tokens`, R = concurrent
requests. Byte figures below are estimates until measured (see 6).

## 1. What MPK does today (verified in code)

- Compiler builds a per-tile producer/consumer graph (`src/kernel/annotated_graph.cc`) and a task graph
  serialized to `task_graph.json` with byte ranges per task (`src/kernel/runtime.cc`).
- Allocation ignores that graph: every `new_tensor(io_category="cuda_tensor")` becomes its own `cudaMalloc`
  in generated code. No pooling, no lifetimes. Names resolve to pointers through one map; tasks use `base + offset`.
  This map is the seam for a planner.
- The Qwen3 demo declares intermediates once and reuses them across all layers by hand.
- KV pages are allocated and freed inside the kernel at iteration boundaries (`prepare_next_batch`). A debug
  allocator log exists (`KVEventLog` in `python/mirage/mpk/kv_planner.py`). Pool size is set by hand
  (`--max-num-pages` or `--kv-budget`); there is no vLLM-style "measure activations, give the rest to KV".
- Profiler records per-worker (task type, begin, end) but not the task id (`include/mirage/persistent_kernel/profiler.h`).
- `MIRAGE_DUMP_ANNOTATED_GRAPH=1` dumps layers and edges at compile time. The demo writes `task_graph_{rank}.json`
  and `kernel_{rank}.cu` to the working directory.

## 2. Integration rule (docs/decisions.md, 2026-11-02)

Limo calls MPK; MPK never imports Limo. `mirage/` is a clone of the team fork, branch `limo` off upstream `4d09bba`.
A change goes on the fork only if upstream would accept it without knowing Limo exists (hooks, instrumentation,
task types, default-off flags); everything else goes in `limo/`. See `Repo-Usage.md`.

## 3. Work items, in order

### 3.1 Memory graph and static bound (first; everything else consumes it)
- CPU analysis implemented 2026-11-05: parser, versioned byte-range producers/consumers, ASAP-level
  lifetimes and reachability-verified greedy pool. Outputs: `experiments/Qwen3-{0.6B,1.7B,8B}_110226/tables/mpk_{8,64,512}tok/`;
  combined table: `experiments/memory_analysis_110526/tables/memory_comparison.csv`. See `limo/README.md`.
  The ASAP peak describes one analytical schedule, not a bound for arbitrary task overlap. For 3.5,
  account for an actual verified allocation plan plus excluded storage, or establish a separate safe bound.
- Dump name/guid/purpose table from the demo; collect `task_graph.json`, `kernel_{rank}.cu`, annotated-graph dump.
- Classify every allocation: weights, shuffled weight copies, KV pool, intermediates, runtime metadata, NVSHMEM.
- Per intermediate buffer, compute lifetime intervals (writer tasks, reader tasks, byte ranges) in topological order.
- Output: peak live bytes under the dependency order, sum of allocations, and greedy pooled size.
- Why: this is the required static analysis and the input to 3.4 and 3.5. Pure Python, no GPU.

### 3.2 KV interval graph (second)
- One interval per request (admission to completion) with page count over time, from `KVEventLog` replay.
- Run offline mode for the matrix, then online mode with a short BurstGPT replay for realistic arrivals.
  BurstGPT supplies arrival times and prompt/response lengths only; it does not drive any scheduling change.
- Output: live token bytes vs live page bytes (fragmentation), live page bytes vs pool bytes (over-provisioning),
  idle capacity between peaks.
- Why: this is where the allocated-vs-live gap is gigabytes; it sizes 3.5 and picks the page size. No scheduler
  work is planned; if the interval graph shows idle capacity between bursts, admission policy becomes a candidate.

### 3.3 Live-vs-allocated timelines (required deliverable)
- Level 1, no runtime change: per-layer windows from the profiler (first task start to last task end);
  buffer live window = first producer-layer start to last consumer-layer end.
- Level 2, small fork commit: log the task index alongside each profiler entry so intervals join to exact byte ranges.
- Measure profiler overhead with and without the change.
- Prefill vs decode: same graph, T rows live in prefill, R rows in decode; report touched fraction per buffer.
- Why: required figures; level 2 makes per-buffer numbers measured rather than asserted.

### 3.4 Logits last-token gather (first saving to implement)
- Gather last-token hidden states into `[R, hidden]` before final rmsnorm + lm_head; shrink `argmax_in` to `[R, vocab]`.
- Check whether an Ampere copy/gather task exists (sm100 has `copy_layer`, `softmax_gather_layer`).
- Why: 150 MiB to 2.3 MiB at T=512, plus less lm_head compute in prefill. Largest single intermediate win.

### 3.5 Static bound to KV pool sizing
- Feed peak-live bound into `resolve_pool_size`: free HBM minus weights minus bound minus runtime metadata.
- Pair with a sane page size (sweep 4096 / 256 / 64).
- Why: turns the analysis into capacity (more requests or longer context). vLLM parity for MPK.

### 3.6 Lifetime pass: pooled allocation (after the KV work)
- `lifetimes`: plan `{name: (pool, offset)}` from 3.1 intervals, greedy first fit, 256 B alignment.
- `rewrite`: replace per-name `cudaMalloc` lines in the generated CUDA text before nvcc; no C++ rebuild.
  If the text rewrite proves brittle, add an allocator hook to `compile()` on the fork instead.
- `verify`: static reachability check for every shared pair; token identity via `--save-tokens`; later, trace overlap check.
- Rules: plan at base-tensor level (views share parent storage); exclude weights, KV views, shuffled copies, meta,
  profiler buffer; skip NVSHMEM tensors in v1; safety from event reachability only, never observed order.
- Why: standard static memory planning, portable to MoE/spec-decode builders and the static megakernel path.
  Modest bytes on Qwen decode, more on prefill and MoE.
- Read first: Pisarchyk & Lee, greedy-by-size offset assignment, the simplest working planner
  (arxiv.org/abs/2001.03288); OLLA / MODeL, ILP over lifetime and placement, the optimal baseline to compare the
  greedy plan against (arxiv.org/abs/2210.12924); Lamprou et al., MLSys 2023, why overlap must be computed from the
  dependency graph when tasks run in parallel, which is exactly the `verify` rule above
  (proceedings.mlsys.org/paper_files/paper/2023/file/676d8419c61f299feb88c28b40edd3b1-Paper-mlsys2023.pdf);
  Levental, profile tensor lifetimes then plan, the trace-based cross-check (arxiv.org/abs/2203.00448);
  VDCores, the runtime alternative we chose not to build (arxiv.org/abs/2605.03190).

### 3.7 Weight reuse: tied embeddings and shuffled copies
- Qwen3-0.6B and 1.7B have `tie_word_embeddings: true` (8B does not). The demo attaches `embed_tokens.weight` and a
  separately padded copy of `lm_head.weight` (vocab padded to 153600), so the same matrix is resident twice:
  about 300 MiB on 0.6B (a quarter of its weights) and 600 MiB on 1.7B (a sixth). Estimates.
- Fix in our run driver, no MPK change: pad the embedding table once and attach the same tensor under both names.
- Also account for shuffled weight copies (cudaMalloc + copy of a torch tensor that stays live) in the 3.1 table and
  free or alias the originals if MPK keeps both.
- Why: largest static byte win on the two small models, found by classifying weights in 3.1.

### 3.8 K-slot split-KV scratch
- Size the split-KV partial buffers against context length; about 4 MiB at seq 512, 256 MiB at 32k with T=512.
- Only worth doing if the matrix includes long context; otherwise report the number and stop.
- Why: the only intermediate that grows with sequence length rather than T.

Dropped (recorded in docs/decisions.md): runtime GC / dynamic slot allocator (intermediate lifetimes are microseconds,
KV page lifetimes are whole requests; a static plan recovers the same bytes; cite VDCores), and the phase-level
elastic arena (needs pointer indirection; quantify from 3.3 only).

## 4. Workload matrix
Model {0.6B, 1.7B, 8B}; T {8, 64, 512}; requests {1, 2, 4, 8}; prompt {32, 128, 512}; decode {32, 128};
page size {4096, 256, 64}; `--kv-budget` vs `--max-num-pages`. Group runs by compile config (T, R, pages).
Take prompt/decode lengths from BurstGPT distributions where possible.

## 5. Tools
- MPK: `scripts/parse_task_graph.py`, `scripts/parse_profile.py`, Perfetto export, `KVEventLog`, `--save-tokens`,
  `mpk.compile(output_dir=...)`, test-mode skill for single-layer validation.
- BurstGPT: request/response length distributions and arrivals; drives 3.2 online replay and the matrix. High value.
- sm-profiler: same mechanism as MPK's built-in profiler; use only to instrument the torch baseline. Low priority.
- vLLM: reference for 3.5 (activation profiling then KV blocks); one-table comparison of HBM fraction given to KV.
- VDCores (arXiv 2605.03190, Hopper only): design reference and citation for the parked runtime allocator.
- FlashMoE: related work only.

## 6. Risks / verify early
- Build and run the Qwen3-0.6B demo on A100 with `--use-mirage --profiling`; confirm the Ampere task set covers it.
- Profiler buffer size (3000 x 128 entries in the demo) may overflow at matrix sizes; CSV export raises on overflow.
- Confirm the byte estimates in 3.4, 3.7 and 3.8 against `kernel_{rank}.cu` and the 3.1 table.
- Done 2026-11-04: team fork with `limo` branch off `4d09bba`; `mirage/` is a submodule of it pinned at that
  commit (`git submodule update --init --recursive` after cloning Limo).

Status on 2026-11-03 (Bobby Zhang), measured on one A100-40GB with MPK at upstream commit `4d09bba`:
- Done: Qwen3-0.6B, Qwen3-1.7B and Qwen3-8B (bfloat16) run with MPK, with and without the profiler. MPK's A100 task
  set covers the dense Qwen3 demo at 8 tokens per step. Qwen3-8B fits on one 40 GB A100: 35.57 GiB at peak with MPK.
- Profiler: when MPK is compiled with profiling it deliberately ends every request after the first step (the
  `MPK_ENABLE_PROFILING` branches in `persistent_kernel.cuh` replace the stop condition with `if (true)`), so a
  profile always covers only the first chunk of prompt tokens and the demo's 3000 x 128 entry buffer cannot overflow.
  The export crash we hit is a separate bug: on the A100 the scheduler kernel overwrites the buffer header (12 blocks
  instead of the 96 workers), so MPK's exporter fails with `KeyError((12, 0))`; `scripts/analysis/export_profiler_trace.py`
  works around it. Profiles of decoding steps, needed for the live-versus-allocated timelines, require changing that
  stop condition on the fork.
- Tokens per step: MPK's A100 attention task reserves shared memory for every token of a step and fails its
  `static_assert` at 64 tokens per step or more (the limit is about 48); lowering `MPK_MAX_TOKENS_PER_REQUEST` does
  not help. MPK still writes the task graph and CUDA code for 64 and 512 tokens per step, so their buffer sizes are
  known, but those configurations cannot run on an A100 without a fork change. This limits the workload matrix.
- Split-KV attention raises `Unsupported target CC: 80` on the A100; its two scratch buffers are allocated anyway and
  never used.
- Byte estimates confirmed against the generated CUDA code and measured GPU memory: the logits buffer `argmax_in`
  is 150 MiB at 512 tokens per step for every model; MPK's padded copy of the output layer costs 0.29 GiB (0.6B),
  0.59 GiB (1.7B) and 1.17 GiB (8B); the reordered weight copies cost 0.55, 1.75 and 8.44 GiB; and the split-KV
  scratch is about 4 MiB at 512 tokens per step with 512 tokens of context (8 MiB for Qwen3-8B, which has twice
  the attention heads).
- Every tensor now has its MPK guid, name and purpose in `tensors.csv`, and every operator-graph edge is named in
  `annotated_edges.csv` (both under `experiments/<model>_110226/tables/<run>/`).
- Insight for prioritizing: half (Qwen3-8B) to three quarters (Qwen3-0.6B) of MPK's GPU memory could be released
  without changing any computation. The KV cache pages a single 512-token request never touches are 6.6 to 8.4 GiB.
  The duplicated weights are 0.8, 2.3 and 9.6 GiB: the original query, key, value, gate and up weights are never read
  by any MPK task after MPK copies them, plus the padded output-layer copy. MPK's intermediate buffers are under
  4 MiB at 8 tokens per step.

## 7. Timeline fit
Nov 3-9: 3.1. Nov 10-16: 3.3 level 1, 3.2 offline. Nov 17-23: matrix, 3.2 online, 3.3 level 2 if time.
Nov 24-30: 3.4, 3.5, 3.7. Dec 1-7: report. 3.6 and 3.8 after.

## 8. Pointers
MPK paper arxiv.org/html/2512.22219v1 (sections 3, 4.1, 5.3, 6.1); github.com/leepoly/sm-profiler;
github.com/HPMLL/BurstGPT; arxiv.org/abs/2605.03190 and github.com/vdcores/vdcores; github.com/osayamenja/FlashMoE;
github.com/vllm-project/vllm. In `mirage/`: `src/kernel/runtime.cc`, `src/kernel/annotated_graph.cc`,
`include/mirage/persistent_kernel/persistent_kernel.cuh`, `include/mirage/persistent_kernel/profiler.h`,
`python/mirage/mpk/persistent_kernel.py`, `python/mirage/mpk/kv_planner.py`,
`python/mirage/mpk/profiler_persistent.py`, `demo/qwen3/demo.py`.

## 9. Related work on memory reuse (what each gives us)
- Static planning of tensor lifetimes: OLLA / MODeL, Steiner et al., ILP joint lifetime+placement, >30% peak
  reduction (arxiv.org/abs/2210.12924, ICML 2023); Pisarchyk & Lee, greedy-by-size offset planning in TFLite
  (arxiv.org/abs/2001.03288); Levental, profile-then-plan for inference (arxiv.org/abs/2203.00448); Lamprou et al.,
  safe static allocation under parallel execution, MLSys 2023 (overlap must come from the dependency graph, not
  sequential order). These are the design and baseline for 3.6; MPK's task graph is the parallel case Lamprou covers.
- Activations vs KV as one pool: eLLM, virtual tensors, elastic inflate/deflate between activations and KV,
  DAC 2026 (arxiv.org/abs/2506.15155); vAttention, contiguous virtual KV with demand paging (arxiv.org/abs/2405.04437);
  Jenga, fragmentation with heterogeneous KV shapes (arxiv.org/abs/2503.18292); vLLM PagedAttention
  (arxiv.org/abs/2309.06180). Reference points for 3.5 and the dropped elastic arena.
- KV reuse across requests: SGLang RadixAttention, prefix tree over KV (arxiv.org/abs/2312.07104); Hydragen,
  shared-prefix attention (arxiv.org/abs/2402.05099). Not planned: BurstGPT has no prompt text, so prefix overlap
  cannot be measured from it; note as future work.
- Megakernel-side allocation: VDCores (arxiv.org/abs/2605.03190), bitmask slot allocator with dependency-driven
  ownership; the cited alternative to the dropped runtime allocator.
