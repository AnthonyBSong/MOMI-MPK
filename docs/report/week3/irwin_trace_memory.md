# November 10–16 task tracing and intermediate memory

Irwin Wang and Anthony Song's [proposal assignment](../../../CS5470.pdf) covers task and step traces, live versus allocated bytes, and instrumentation overhead. This experiment uses the fork's task-ID instrumentation to complete the timeline analysis in [PLANNING.md §3.3](../../../PLANNING.md) for the reference Qwen3-0.6B workload. The team's offline BurstGPT KV analysis (§3.2) is recorded separately in [the Week 2 results](../../week2.md).

## Instrumentation overhead

On November 22, 2026, Slurm job 61820472 ran Qwen3-0.6B on one Perlmutter A100-40GB. The workload used a 39-token prompt, 64 generated tokens, one request, and a maximum of eight tokens per step. Each launcher was compiled once. After a warm-up pair, five measured pairs alternated plain-first and profiled-first order. The timed interval is the CUDA-event interval around MPK execution. It excludes model loading, compilation, and copying the trace to the host. [Run record](../../../experiments/Qwen3-0.6B_112226/tables/w2_r1_prof_all/run.json)

| Metric | Result |
|---|---:|
| Median plain MPK time | 151.49 ms |
| Median MPK time with all-step profiling and task IDs | 156.72 ms |
| Median paired overhead | 3.45% |
| Range of paired overhead | 3.17–3.47% |

All runs produced the same 64 token IDs. The overhead measures the combined all-step profiler and task-ID logging configuration. [Five-pair measurements](../../../experiments/Qwen3-0.6B_112226/tables/trace_overhead.json)

## Allocated and live intermediate storage

The final profiled run captured all expected graph tasks across five prefill and 63 decode steps, with 69 scheduler preparation passes including the terminal pass. The capture stayed below its configured profiler-buffer limit. The plain and profiled runs emitted identical task graphs. [Timeline summary and input hashes](../../../experiments/Qwen3-0.6B_112226/tables/w2_r1_prof_all/timeline_summary.json)

| Phase | Steps | Allocated (MiB) | Peak live (MiB) | Time-weighted mean live (MiB) |
|---|---:|---:|---:|---:|
| Prefill | 5 | 2.758 | 2.367 | 0.295 |
| Decode | 63 | 2.758 | 2.367 | 0.362 |

The allocation line sums the intermediate `cudaMalloc` inventory. Live bytes count graph-declared ranges from producer start through the last access, using measured task timestamps and counting an overlapping physical range once. The mean is weighted by time within the computation windows. Declared ranges can include inactive rows during decode. The analysis covers intermediate storage and excludes weights and KV pages. [Per-step estimates](../../../experiments/Qwen3-0.6B_112226/tables/w2_r1_prof_all/timeline_steps.csv), [layer windows and estimates](../../../experiments/Qwen3-0.6B_112226/tables/w2_r1_prof_all/timeline_layers.csv)

![Intermediate memory in the first prefill and decode steps, with peak and mean live bytes across all steps](../../../figures/week3/irwin_qwen3_0.6b_trace_memory.png)

The output head sets the peak in both phases. The `argmax_in` logits buffer accounts for 2,457,600 bytes, about 99% of either peak. The reachability-verified static pool plan needs 2,481,664 bytes for this graph, an estimated reduction of 0.392 MiB (14.2%) from the intermediate allocation inventory. The benchmark leaves the allocator as-is. Reducing the logits buffer would address the dominant live allocation. [Peak composition and static plan](../../../experiments/Qwen3-0.6B_112226/tables/w2_r1_prof_all/peak_breakdown.json)

The five pairs quantify timing overhead on this node and workload. The timeline comes from the final profiled run. The [Perlmutter runbook](../../trace_memory.md) reproduces the benchmark and figure from the captured task graph and profile.
