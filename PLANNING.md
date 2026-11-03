# Limo planning

Target: Mirage `mpk` branch, cloned in `mirage/` at commit `4d09bba` (2026-11-02). Hardware: Perlmutter A100 40 GB.
Models: Qwen3-0.6B / 1.7B / 8B, bf16. Read `mirage/.claude/skills/mpk-internals/SKILL.md` first.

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

## 2. Where the bytes are (estimates, verify on GPU)

T = `max_num_batched_tokens`, max sequence 512, padded vocab 153600.

| Model | T=8 | T=512 | Largest buffer | KV pool (16 pages x 4096 tok) | Weights |
|---|---|---|---|---|---|
| 0.6B | 2.8 MiB | 177 MiB | `argmax_in` (logits): 2.3 / 150 MiB | 7 GiB | 1.2 GB |
| 1.7B | 3.0 MiB | 193 MiB | same | 7 GiB | 3.4 GB |
| 8B | 3.6 MiB | 233 MiB | same | 9 GiB | 16 GB |

Consequences: intermediate savings are MiB-scale in decode; the logits buffer is most of the intermediate
bytes at any T; the gigabyte-scale gap is the KV pool (page granularity, hand-sized pool).

## 3. Work items, in order

Integration rule (docs/decisions.md, 2026-11-02): Limo calls MPK through its Python API and the generated-CUDA seam;
MPK is never edited in place. Kernel-side changes only, as patch files in `patches/`.

### 3.1 Memory graph and static bound (first; everything else consumes it)
- Dump name/guid/purpose table from the demo; collect `task_graph.json`, `kernel_{rank}.cu`, annotated-graph dump.
- Classify every allocation: weights, shuffled weight copies, KV pool, intermediates, runtime metadata, NVSHMEM.
- Per intermediate buffer, compute lifetime intervals (writer tasks, reader tasks, byte ranges) in topological order.
- Output: peak live bytes under the dependency order, sum of allocations, and greedy pooled size.
- Why: this is the required static analysis and the input to 3.4 and 3.5. Pure Python, no GPU.

### 3.2 KV interval graph (second)
- One interval per request (admission to completion) with page count over time, from `KVEventLog` replay.
- Run offline mode for the matrix, then online mode with a short BurstGPT replay for realistic arrivals.
- Output: live token bytes vs live page bytes (fragmentation), live page bytes vs pool bytes (over-provisioning),
  idle capacity between peaks.
- Why: this is where the allocated-vs-live gap is gigabytes; it sizes 3.5. Purpose is sizing, not scheduling.

### 3.3 Live-vs-allocated timelines (required deliverable)
- Level 1, no runtime change: per-layer windows from the profiler (first task start to last task end);
  buffer live window = first producer-layer start to last consumer-layer end.
- Level 2, small patch: log the task index alongside each profiler entry so intervals join to exact byte ranges.
- Measure profiler overhead with and without the patch.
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

### 3.6 Lifetime pass: pooled allocation (Anthony, after the KV work)
- `lifetimes`: plan `{name: (pool, offset)}` from 3.1 intervals, greedy first fit, 256 B alignment.
- `rewrite`: replace per-name `cudaMalloc` lines in the generated CUDA text before nvcc; no C++ rebuild.
- `verify`: static reachability check for every shared pair; token identity via `--save-tokens`; later, trace overlap check.
- Rules: plan at base-tensor level (views share parent storage); exclude weights, KV views, shuffled copies, meta,
  profiler buffer; skip NVSHMEM tensors in v1; safety from event reachability only, never observed order.
- Why: standard static memory planning, portable to MoE/spec-decode builders and the static megakernel path.
  Modest bytes on Qwen decode, more on prefill and MoE.

### 3.7 Parked
- Runtime GC / dynamic slot allocator: intermediate lifetimes are microseconds, KV page lifetimes are whole requests;
  memory lent to KV cannot be reclaimed on the next write. Static plan recovers the same bytes. Cite VDCores.
- Phase-level elastic arena (prefill-sized buffers idle in decode): needs pointer indirection; quantify
  "intermediate bytes untouched in decode-only steps / KV pool bytes" from 3.3 and implement only if large at the T we run.
- K-slot split-KV scratch: only matters at long context (4 MiB at seq 512, 256 MiB at 32k with T=512).

## 4. Decision gates
- G1: (sum of intermediate allocations minus pooled size) / total non-weight memory, per config.
- G2: share of intermediate bytes in `argmax_in`. Above ~80% at large T means 3.4 before 3.6.
- G3: KV pool utilization (live pages / pool; live tokens / live pages). Expected largest gap; motivates 3.5.
- G4: profiler overhead under ~5% latency.

## 5. Workload matrix
Model {0.6B, 1.7B, 8B}; T {8, 64, 512}; requests {1, 2, 4, 8}; prompt {32, 128, 512}; decode {32, 128};
page size {4096, 256, 64}; `--kv-budget` vs `--max-num-pages`. Group runs by compile config (T, R, pages).
Take prompt/decode lengths from BurstGPT distributions where possible.

## 6. Tools
- MPK: `scripts/parse_task_graph.py`, `scripts/parse_profile.py`, Perfetto export, `KVEventLog`, `--save-tokens`,
  `mpk.compile(output_dir=...)`, test-mode skill for single-layer validation.
- BurstGPT: request/response length distributions and arrivals; drives 3.2 online replay and the matrix. High value.
- sm-profiler: same mechanism as MPK's built-in profiler; use only to instrument the torch baseline. Low priority.
- vLLM: reference for 3.5 (activation profiling then KV blocks); one-table comparison of HBM fraction given to KV.
- VDCores (arXiv 2605.03190, Hopper only): design reference and citation for the parked runtime allocator.
- FlashMoE: related work only.

## 7. Risks / verify early
- Build and run the Qwen3-0.6B demo on A100 with `--use-mirage --profiling`; confirm the Ampere task set covers it.
- Profiler buffer size (3000 x 128 entries in the demo) may overflow at matrix sizes; CSV export raises on overflow.
- Confirm section 2 sizes against `kernel_{rank}.cu`.
- Decide how `mirage/` lives in the repo (nested clone, submodule at `4d09bba`, or gitignored). Keep patches as a
  branch or patch files.

## 8. Timeline fit
Nov 3-9: 3.1. Nov 10-16: 3.3 level 1, 3.2 offline. Nov 17-23: matrix, 3.2 online, 3.3 level 2 if time.
Nov 24-30: 3.4, 3.5. Dec 1-7: report. 3.6 after, owned by Anthony.

## 9. Pointers
MPK paper arxiv.org/html/2512.22219v1 (sections 3, 4.1, 5.3, 6.1); github.com/leepoly/sm-profiler;
github.com/HPMLL/BurstGPT; arxiv.org/abs/2605.03190 and github.com/vdcores/vdcores; github.com/osayamenja/FlashMoE;
github.com/vllm-project/vllm. In `mirage/`: `src/kernel/runtime.cc`, `src/kernel/annotated_graph.cc`,
`include/mirage/persistent_kernel/persistent_kernel.cuh`, `include/mirage/persistent_kernel/profiler.h`,
`python/mirage/mpk/persistent_kernel.py`, `python/mirage/mpk/kv_planner.py`,
`python/mirage/mpk/profiler_persistent.py`, `demo/qwen3/demo.py`.
