# Week 1 (Oct 27 – Nov 2): Perlmutter setup, MPK build, dense-model GPU baseline, task graphs

Owner: Bobby Zhang. This page explains what was set up, what was measured, what the numbers mean, and what does
not work yet. It is meant to be read on its own.

**Later results (November 4 to 6), in `docs/report/week1/week1_report.pdf`:** the speed-ups below are against the
demo's unoptimized PyTorch loop; against vLLM, SGLang and PyTorch with fusion and CUDA graphs, MPK is about as fast
with one request and slower with eight. Batched MPK crashed on the A100 and now runs with a fix in our driver, and
a second MPK bug makes 64 of every 1,600 output-layer scores wrong.

## Where everything is

- Result tables (small, in git): `experiments/Qwen3-0.6B_110226/tables/`, `experiments/Qwen3-1.7B_110226/tables/` and
  `experiments/Qwen3-8B_110226/tables/`. The folder name is the model plus the date of the week-1 experiment set,
  November 2, 2026; each run's `run.json` records the exact date it ran.
- Raw outputs (task graphs, generated CUDA code, logs, profiler traces; too large for git): the same folders in the
  shared clone on Perlmutter, `/global/cfs/cdirs/m4999/team16/Limo/experiments/`.
- Report with figures: `docs/report/week1/week1_report.pdf`. Its figures are produced by
  `scripts/figure-gen/week1_figures.py`.

Each run has one folder per kind of output, all with the same run name:

| Run name | What the run is |
|---|---|
| `torch` | the PyTorch path of the Qwen3 demo, no MPK |
| `mpk_8tok` | MPK, processing at most 8 tokens per step (MPK's `max_num_batched_tokens = 8`, the demo default) |
| `mpk_8tok_prof` | the same MPK run with MPK's built-in profiler switched on |
| `mpk_8tok_guids` | the same MPK run again, used to record MPK's internal id (guid) for every tensor |
| `mpk_64tok`, `mpk_512tok` | MPK with at most 64 or 512 tokens per step |
| `mpk_splitkv_*` | attempts to use MPK's split-KV attention (Qwen3-0.6B only) |

## How to reproduce

```bash
cd /global/cfs/cdirs/m4999/team16/Limo        # shared clone; mirage/ is the team fork, already built
./project.sh setup                             # first time per person: creates your own Python env on $SCRATCH (~7 min)
source scripts/setup/env.sh
./project.sh week1                             # one A100-40GB for about 25 minutes, then the CPU-only analysis
```

What the runs use:
- **Hardware:** one NVIDIA A100-SXM4-40GB. Jobs request it with `-C "gpu&hbm40g"`; without that, the shared queue
  once gave us an 80 GB A100, whose faster memory would change the latency numbers.
- **Software:** Python 3.11, torch 2.8.0 built for CUDA 12.8, transformers 4.57.1, CUDA toolkit 12.9, gcc 14. Exact
  package versions are pinned in `scripts/setup/requirements-lock.txt`.
- **MPK:** the team fork `github.com/AnthonyBSong/mirage`, branch `limo`. That branch is identical to upstream MPK's
  `mpk` branch at commit `4d09bba` (November 2, 2026). It is built without any local changes.
- **Models:** Qwen3-0.6B, Qwen3-1.7B and Qwen3-8B in bfloat16, the 16-bit floating-point format that the models
  ship in (2 bytes per number).
- **Workload:** one request, greedy decoding, the demo's default prompt "Give me a short introduction to large
  language model." (39 tokens after the chat template), at most 512 tokens in total, generation stops at the
  end-of-sequence token, and a KV cache pool of 16 pages of 4096 tokens.

Three problems came up while setting up, and the setup scripts now handle them:
- Perlmutter's default C compiler command is a Cray wrapper that silently links CUDA 13 libraries into every program.
  That breaks the small Rust libraries inside MPK, so the scripts switch to plain gcc.
- The project's shared software directory, `/global/common/software/m4999`, is full.
- A Python environment stored on the shared CFS file system takes about 40 seconds just to `import torch` on a GPU
  node. So each person keeps their own environment on their fast `$SCRATCH`; the repository, the MPK build, the
  model files and the results stay shared on CFS.

## GPU baseline (8 tokens per step)

| Model | Path | Tokens generated | Time for the whole generation | Milliseconds per generated token | GPU memory in use |
|---|---|---|---|---|---|
| Qwen3-0.6B | PyTorch | 208 | 5.55 s | 26.7 | 8.95 GiB |
| Qwen3-0.6B | MPK | 203 | 0.46 s | **2.27**, 11.7 times faster | 9.80 GiB |
| Qwen3-1.7B | PyTorch | 392 | 10.28 s | 26.2 | 11.90 GiB |
| Qwen3-1.7B | MPK | 318 | 1.23 s | **3.88**, 6.8 times faster | 14.24 GiB |
| Qwen3-8B | PyTorch | 274 | 8.86 s | 32.3 | 25.95 GiB |
| Qwen3-8B | MPK | 258 | 3.40 s | **13.17**, 2.5 times faster | 35.57 GiB |

Things to know when reading these numbers:
- The demo times the two paths slightly differently: the PyTorch timer starts after the first forward pass over the
  prompt, while the MPK timer covers the whole call. The speed-ups are therefore approximate.
- The speed-up shrinks as the model grows. Every generated token has to read all the weights once, except the input
  embedding, of which only one row is read. For Qwen3-8B that is 15.1 GB, which alone takes 9.7 ms at the A100's
  1.55 TB/s memory bandwidth. MPK's 13.17 ms is already close to that floor, so there is little overhead left to
  remove. For the small models the weights are read quickly, and most of PyTorch's time is per-layer overhead that
  MPK's single kernel avoids.
- The two paths do not produce exactly the same text, because their bfloat16 arithmetic differs. MPK is not even
  consistent with itself: across four runs of Qwen3-1.7B it generated 332, 318, 329 and 313 tokens, and across two
  runs of Qwen3-8B 258 and 267.
- One MPK run takes about 70 to 100 seconds of wall time, but almost all of it is MPK compiling its GPU kernel with nvcc
  before it starts; the generation itself takes at most 3.4 seconds.
- GPU memory sampled every 100 ms with nvidia-smi peaks at exactly the value read after the run: memory is allocated
  once at the start and does not change during generation.
- Qwen3-8B with MPK fits on the 40 GB card with about 3.9 GiB to spare (35.57 of 39.49 GiB usable).

## Where the GPU memory goes (8 tokens per step, GiB)

| | 0.6B PyTorch | 0.6B MPK | 1.7B PyTorch | 1.7B MPK | 8B PyTorch | 8B MPK |
|---|---|---|---|---|---|---|
| CUDA context | 0.42 | 0.42 | 0.42 | 0.42 | 0.42 | 0.42 |
| Model weights | 1.11 | 1.11 | 3.20 | 3.20 | 15.26 | 15.26 |
| KV cache: 16 pages × 4096 tokens × number of layers | 7.00 | 7.00 | 7.00 | 7.00 | 9.00 | 9.00 |
| Rotary position tables and small bookkeeping tensors | 0.02 | 0.02 | 0.02 | 0.02 | 0.03 | 0.03 |
| MPK: padded copy of the output layer (153,600 rows) | – | 0.29 | – | 0.59 | – | 1.17 |
| MPK: reordered copies of the attention and MLP input weights | – | 0.55 | – | 1.75 | – | 8.44 |
| MPK: intermediate buffers | – | 0.003 | – | 0.003 | – | 0.004 |
| PyTorch allocator cache and CUDA library workspace | 0.40 | 0.40 | 1.25 | 1.25 | 1.25 | 1.26 |
| **Measured total** | **8.95** | **9.80** | **11.90** | **14.24** | **25.95** | **35.57** |

How the rows were obtained:
- The PyTorch rows add up to what PyTorch reports as allocated at the end of the run (8.13, 8.43, 10.23, 10.82,
  24.28 and 25.45 GiB).
- The MPK rows are the sizes of every `cudaMalloc` call in the CUDA code that MPK generates for this model.
- The allocator-cache row is the measured total minus everything else. It matches the memory PyTorch keeps reserved
  after freeing temporary tensors while loading the model, plus about 0.11 GiB of CUDA library workspace.
- The KV cache is larger for Qwen3-8B because it has 36 layers instead of 28.

The check that ties it together: MPK's generated code predicts that MPK uses 0.84 GiB (0.6B), 2.34 GiB (1.7B) and
9.61 GiB (8B) more than PyTorch, and the measured differences are 0.85, 2.34 and 9.62 GiB.

This answers two questions PLANNING.md raised for the weight-reuse work item:
- **Output layer stored twice.**
  - Qwen3-0.6B and Qwen3-1.7B use the same matrix for the input embedding and the output layer. The demo still hands
    MPK a separate copy of it, padded to 153,600 rows, which costs 0.29 and 0.59 GiB.
  - Qwen3-8B has its own output layer, and MPK again keeps a padded copy next to the original, costing 1.17 GiB.
- **Reordered weight copies.**
  - MPK makes one reordered copy of the query, key and value projections and one of the gate and up projections in
    every layer: 56 copies for the 28-layer models and 72 for Qwen3-8B.
  - The original weights stay in memory too, so the copies cost 0.55, 1.75 and 8.44 GiB. For Qwen3-8B that is 55% of
    the size of the model's own weights.

## Task graphs at 8, 64 and 512 tokens per step

| Model, tokens per step | Tasks in one step | MPK intermediate buffers (MiB) | of which the logits buffer `argmax_in` (MiB) | Split-KV scratch, allocated but never used (MiB) | Reordered weight copies (MiB) | Runs on an A100 |
|---|---|---|---|---|---|---|
| 0.6B, 8 | 7,596 | 2.76 | 2.34 | 0.06 | 560 | yes |
| 0.6B, 64 | 10,788 | 22.1 | 18.75 | 0.51 | 560 | no |
| 0.6B, 512 | 36,324 | 176.5 | 150.0 | 4.06 | 560 | no |
| 1.7B, 8 | 8,492 | 3.01 | 2.34 | 0.06 | 1,792 | yes |
| 1.7B, 64 | 11,684 | 24.1 | 18.75 | 0.51 | 1,792 | no |
| 1.7B, 512 | 37,220 | 192.5 | 150.0 | 4.06 | 1,792 | no |
| 8B, 8 | 14,316 | 3.63 | 2.34 | 0.13 | 8,640 | yes |
| 8B, 64 | 18,404 | 29.1 | 18.75 | 1.02 | 8,640 | no |
| 8B, 512 | 51,108 | 232.6 | 150.0 | 8.12 | 8,640 | no |

What this shows:
- **The graphs' size.** MPK's own parser, `mirage/scripts/parse_task_graph.py`, reports exactly the same task and
  event counts as our analysis.
  - Qwen3-0.6B and Qwen3-1.7B have 1,838 synchronization events per graph. All but three are `EVENT_EMPTY` events,
    one per boundary between consecutive operators; the other three start the step, end it, and stop the kernel. MPK's dependency graph between operators
    (its "annotated graph", printed when `MIRAGE_DUMP_ANNOTATED_GRAPH=1`) has 229 operators and 285 edges, of which
    56 residual connections are dropped.
  - Qwen3-8B, with 36 layers, has 2,334 events, 293 operators and 365 edges, of which 72 residual connections are
    dropped.
- **The logits buffer `argmax_in` is the largest intermediate buffer** at every step size: about 65% to 85% of all
  intermediate memory. It holds one row of 153,600 vocabulary scores per token in the step: 150 MiB at 512 tokens
  per step, for every model. This matches the estimate for the last-token logits gather planned in PLANNING.md: keep
  only the last token's scores for each request.
- **The split-KV scratch is about 4 MiB at 512 tokens per step and 512 tokens of context** for the two smaller models,
  matching PLANNING.md's estimate for that work item. It is twice as large for Qwen3-8B, which has twice as many
  attention heads (32 instead of 16).
- **Five buffers are allocated but no task ever reads or writes them on a single GPU:**
  - `all_reduce_buf`, `attn_allreduce_out` and `mlp_final` are only used when a model is split across several GPUs.
  - `lse` and `attn_out_tmp` are only used by split-KV attention.
- **Every other intermediate role is one buffer reused by all layers.** Examples are the normalized input
  `rmsnorm_out`, the attention input `attn_in` and the MLP middle activation `mlp_mid`.

Tables written for the buffer-lifetime work, in each run's `tables/` folder:
- **`tensors.csv`:** one row per tensor that a task reads or writes or that MPK allocates, with its name, MPK guid,
  purpose in plain words, size, and how many tasks write and read it.
  - Qwen3-0.6B and Qwen3-1.7B have 303 rows, Qwen3-8B has 383.
  - Every row has a guid, including the reordered weight copies.
  - The complete list of every tensor MPK knows about is `tables/mpk_8tok_guids/tensor_guids.json`: 443 tensors for
    the two smaller models and 563 for Qwen3-8B. It also includes the original weights that only the reordered copies
    are made from.
- **`annotated_edges.csv`:** every edge of MPK's operator graph, with the producing and consuming operator and the
  tensor's name and guid.

How MPK's guids work, and what that means for using them:
- **How MPK numbers tensors:** one counter per Python process starts at 10000000 and counts up every time a tensor
  is created (`DTensor::next_guid` in `src/kernel/device_tensor.cc`). A guid is therefore "the Nth tensor this run
  created", not a property of the tensor itself.
- **Same for every step size, and for both smaller models:** the step size changes only the shapes of the tensors,
  never how many there are or in what order they are made. Qwen3-0.6B and Qwen3-1.7B both have 28 layers, and the
  driver creates their tensors in the same order. So their guid lists are identical.
- **Different for Qwen3-8B, as expected:** the first 441 guids are the same as for the smaller models, and they
  diverge exactly at layer 28, which only Qwen3-8B has.
- **What to watch for:** guids shift whenever the tensor creation order changes. That happens with a different
  number of layers, with any change to the driver that adds or moves a tensor, or when one process builds two
  kernels.
  - Compare tensors across different setups by name.
  - Use guids only together with the guid list recorded for that same model and driver. Each model folder has its
    own list in `mpk_8tok_guids`, and the analysis uses it for that model's runs.
  - `analyze_task_graph.py` warns when a run's operator graph contains a guid that is missing from the list it was
    given. All nine graphs pass.

## What the numbers tell us

| | Qwen3-0.6B | Qwen3-1.7B | Qwen3-8B |
|---|---|---|---|
| Share of MPK's GPU memory that could be released without changing any computation | 76% (7.4 GiB) | 62% (8.9 GiB) | 51% (18.1 GiB) |
| of which: KV cache pages this run never touches | 6.6 GiB | 6.6 GiB | 8.4 GiB |
| of which: duplicated weights | 0.8 GiB | 2.3 GiB | 9.6 GiB |
| MPK intermediate buffers, share of MPK's GPU memory | 0.03% | 0.02% | 0.01% |
| Memory bandwidth used, MPK (A100 peak 1.55 TB/s) | 34% | 57% | 74% |
| Memory bandwidth used, PyTorch | 3% | 8% | 30% |
| Time of one 8-token step / time per generated token | 1.42 | 1.26 | 1.14 |
| Workers busy during the profiled step | 30% | 46% | 66% |
| Matrix multiplications' share of task time | 84% | 92% | 96% |

- **Most of MPK's GPU memory is not needed by this workload, and almost none of it is intermediate buffers.**
  - One request of at most 512 tokens fits in 1 of the 16 KV cache pages of 4096 tokens. The other 15 pages are
    never touched: a run holds 242 to 357 tokens out of 65,536 slots.
  - The original query, key, value, gate and up weights are never read by any MPK task after MPK copies them into
    reordered form: 140 tensors for the 28-layer models, 180 for Qwen3-8B. Together with the padded copy of the
    output layer, this duplicated memory could be released once MPK has made its copies.
  - Releasing both would cut MPK's GPU memory by about half (Qwen3-8B) to three quarters (Qwen3-0.6B). Neither change
    alters any computation, only how buffers are allocated.
- **Where the waste is depends on the model size.** For the small models the idle KV pool dominates. For Qwen3-8B the
  duplicated weights (9.6 GiB) are larger than the idle KV pages (8.4 GiB). The planned weight-reuse work therefore
  matters most for the largest model.
- **Lifetime-based reuse of intermediate buffers saves little at 8 tokens per step.** MPK already shares one buffer
  per role across all layers, and all intermediates together are under 4 MiB. They only grow large with many tokens
  per step: 177 to 233 MiB at 512, of which the logits buffer is 150 MiB. That supports doing the last-token logits
  gather early, but on the A100 those step sizes do not compile yet.
- **MPK gets closer to the hardware limit as models grow.** Measured as weight bytes read per second, MPK uses 34%,
  57% and 74% of the A100's memory bandwidth, against 3%, 8% and 30% for PyTorch. The small models are limited by
  overhead and dependency waits rather than by memory: workers are busy only 30% and 46% of the profiled step.
- **Processing several tokens per step is nearly free.** The profiled first step handles 8 prompt tokens in only
  1.14 to 1.42 times the time MPK needs per generated token, because the step's cost is dominated by reading the
  weights once. Batching more tokens or requests per step would raise throughput, which makes the A100 limit of
  about 48 tokens per step more important. The profiled step includes the profiler's own overhead, so these ratios
  are upper bounds.

## What does not work on an A100 at this MPK version

- **More than about 48 tokens per step.** MPK's A100 attention task reserves on-chip shared memory for every token
  of a step: 512 bytes per token on top of about 131 KB of key and value tiles. The limit is 163 KiB minus a
  per-worker reserve (defined in `include/mirage/persistent_kernel/runtime_header.h`).
  - At 64 tokens per step it no longer fits, and nvcc stops with a failed `static_assert` in
    `tasks/ampere/multitoken_paged_attention_32_64.cuh`. This happens for all three models. Lowering the per-request
    token cap (`MPK_MAX_TOKENS_PER_REQUEST=32`) does not help; the same assertion fails.
  - MPK writes the task graph and the CUDA code before calling nvcc, so the buffer sizes above for 64 and 512 tokens
    per step are still correct, but those configurations cannot run.
  - Running them needs a change on the MPK fork. Until then the workload matrix can only analyze these step sizes
    statically.
- **Split-KV attention.** MPK raises `Unsupported target CC: 80` for the A100. The split-KV scratch work item can
  only be measured on newer GPUs.
- **Profiling more than one step.** When MPK is compiled with its profiler, it deliberately ends every request after
  the first step (`include/mirage/persistent_kernel/persistent_kernel.cuh`, the lines guarded by
  `MPK_ENABLE_PROFILING` that replace the stop condition with `if (true)` or `return false`).
  - A profile therefore always covers only the first 8 prompt tokens.
  - The demo's profiler buffer of 3000 × 128 entries can never overflow in practice, which answers PLANNING.md's
    overflow question.
  - Profiles of decoding steps, which the live-versus-allocated timelines need, require changing that condition on
    the fork.
- **Exporting the profile.** On the A100, MPK's own trace exporter crashes with `KeyError((12, 0))`. By default MPK
  launches the scheduler as a separate kernel with 12 blocks next to the 96-block worker kernel (its "split mode"). Both write the profiler buffer's header, and the
  scheduler overwrites the worker count. `scripts/analysis/export_profiler_trace.py` reads the real worker count from
  the events instead; 2 events per profile are lost because the scheduler's writes land on top of them.

## One profiled step on the GPU

The profiled first step covers 8 prompt tokens on 96 workers. In every model, the number of tasks of each type
matches the task graph exactly.

| Model | Time for the step | Complete task events |
|---|---|---|
| Qwen3-0.6B | 3.24 ms | 9,431 |
| Qwen3-1.7B | 4.88 ms | 10,327 |
| Qwen3-8B | 15.05 ms | 16,647 |

Per-task-type times are in `profile_task_stats.csv`. The raw trace can be opened at ui.perfetto.dev.

## Suggested changes on the MPK fork (for Anthony)

- **Profiler header:** give the scheduler kernel its own header or buffer region, so its writes no longer overwrite
  the worker kernel's.
- **Profiling mode:** let it keep decoding instead of stopping after the first step.
- **A100 attention task:** make it fit more than about 48 tokens per step.

## History

- A first, pre-repository run of the 0.6B and 1.7B baselines on November 2 (since deleted) gave the same numbers
  within run-to-run noise.
- An earlier version of this page said Qwen3-8B would not fit on one 40 GB A100. That estimate was wrong: Qwen3-8B
  was run on November 3 with the same settings as the other models and peaks at 35.57 GiB.
