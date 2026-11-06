# Decisions

One entry per design decision: date, decision, why. Newest at the bottom.

## 2026-11-02: Limo wraps MPK; MPK is not modified except by patches in `patches/` (superseded below)
Decision: `limo/` calls MPK through its Python API. Our own run driver (copy of the Qwen3 demo) builds the graph,
wraps `generate_task_graph` on the kernel instance to run the lifetime analysis and rewrite the generated CUDA
allocation lines, and passes a KV budget derived from the static bound to MPK's `resolve_pool_size`. MPK never
imports Limo. Only kernel-side changes (profiler task-id logging, a new Ampere gather task if needed) become
patch files applied by setup after cloning `mirage/` at the pinned commit.
Why: keeps `mirage/` upgradable and read-only, keeps our code reviewable in one place, and the generated-CUDA
seam makes pooled allocation possible without rebuilding MPK's C++ library.

## 2026-11-02: MPK changes go on a team fork branch, not patch files; placement by the upstream test
Decision: supersedes the patch-file rule above. `mirage/` is a submodule of the team fork
`git@github.com:AnthonyBSong/mirage.git`, branch `limo` off
upstream `4d09bba` (made a submodule 2026-11-04). Small MPK changes are allowed as focused, default-off commits
on that branch. Placement test: if upstream would accept the change without knowing Limo exists (hook points,
profiler task id, gather task, optional flags) it goes on the fork; otherwise it goes in `limo/`. Import direction
stays Limo calls MPK; MPK runs Limo code only through a generic callback Limo passes in. The lifetime pass is
prototyped in `limo/` and ported to the fork as a compile stage only after it works. `patches/` is removed.
Why: patch files are painful past one or two changes, and uncommitted edits in `mirage/` are not tracked by Limo and are lost on
re-clone. A fork branch keeps every change reviewable as a commit and diffable against upstream in one command.
Default-off keeps baselines equal to upstream. Having MPK import Limo would create a circular dependency on an
untracked directory and break the upstream demo when Limo is absent.

## 2026-11-02: Runtime allocator and elastic arena dropped from the plan
Decision: no runtime GC / dynamic slot allocator and no phase-level elastic arena. Intermediates are planned
statically (PLANNING.md 3.6); KV capacity comes from the static bound (3.5).
Why: intermediate lifetimes are microseconds and KV page lifetimes are whole requests, so memory lent to KV cannot be
reclaimed on the next write; a static plan recovers the same bytes without a runtime allocator (VDCores is the
citation for the alternative). The elastic arena needs pointer indirection in the kernel for a gain we have not
measured; 3.3 quantifies it and it returns to the plan only if large at the T we run.

## 2026-11-02: Shared install on CFS `team16/`, one Python env per person, A100-40GB only, MPK built unmodified (Bobby Zhang)
Decision: the team's Perlmutter install is `/global/cfs/cdirs/m4999/team16/`: the `Limo/` clone with the built
`mirage/` inside, and the model cache `hf_cache/`. `./project.sh setup` creates it. Each person's conda env lives
at `$SCRATCH/limo/envs/mpk`; the same setup command creates it and reuses the shared MPK build. Experiments request
`-C "gpu&hbm40g"`. `mirage/` is built exactly at the pinned commit, with its CMake GPU architecture list untouched.
The run driver is a copy of the demo's `demo.py` whose only change is a `--profiler-entries` option.
Why:
- `/global/common/software/m4999` is full, and a personal `$SCRATCH` cannot be read by teammates.
- A conda env on CFS works on login nodes (6 s import) but costs about 40 s per `import torch, transformers, mirage`
  on a GPU node. We measured this in a GPU session on November 2 and cancelled it after 7 min 45 s. So only the env
  moved to the fast scratch file system.
- Without `hbm40g` the shared queue once gave us an 80 GB A100, whose faster memory would change decode latency.
- Editing CMake inside `mirage/` would break the rule that MPK changes only happen as commits on the fork.

## 2026-11-02: MPK profiler export bug worked around in `scripts/analysis/`, not on the fork (Bobby Zhang)
Decision: `export_profiler_trace.py` re-exports the saved raw profiler buffer, reading the real worker count from
the events and skipping events whose begin or end was overwritten, instead of patching MPK's
`profiler_persistent.py` on the fork.
Why: on the A100, MPK starts a scheduler kernel with 12 blocks next to the 96-block worker kernel, and both write
the profiler buffer's header. The scheduler overwrites the worker count, so MPK's exporter fails with
`KeyError((12, 0))` on every run. The proper fix belongs in the GPU code: give the scheduler its own header or
buffer region. It is a good candidate for a fork commit together with the planned change that records each task's
id in the profiler.

## 2026-11-04: One measurement protocol for every serving-system baseline (Bobby Zhang)
Decision: MPK, a PyTorch ladder, vLLM and SGLang are compared under one protocol (`scripts/experiments/
baseline_common.py`): the same 39 prompt token ids, greedy decoding, end-of-sequence ignored, 128 generated
tokens, time to first token and time per output token measured separately, three repeats after a warm-up, and
the same memory breakdown. The PyTorch ladder uses one model implementation (HuggingFace Qwen3 with a static KV
cache) in four modes (eager, fusion only, CUDA graph only, both), so each step adds exactly one technique. vLLM
and SGLang each run as shipped, with a KV pool the size of MPK's, and without CUDA graphs. MPK is measured again
under the protocol rather than reusing the week-1 numbers.
Why: the week-1 PyTorch path was an unoptimized eager loop with a host synchronization in every layer, and the
week-1 runs stopped at end-of-sequence with different output lengths, so speed-ups against it overstate MPK. A
ladder that adds one technique at a time shows which technique accounts for which part of the gap, and matched
KV pools separate allocation policy from pool size.

## 2026-11-04: MPK's KV behaviour on BurstGPT traffic is simulated and checked against its KV page log (Bobby Zhang)
Decision: vLLM and SGLang replay BurstGPT requests on the GPU with each request's own prompt length, output
length and arrival time. MPK's KV policy (4096-token pages, 16 pages, 8 requests, 8 tokens per step) is replayed
in a CPU simulator instead, and one real MPK run with its KV page event log on (`mpk_kvlog`) checks the
simulator: number of steps, pages per request, when pages are freed.
Why: MPK has no per-request output length; a request stops only at end-of-sequence or at the kernel-wide maximum
length, so it cannot reproduce BurstGPT's response lengths. Adding a per-request generation limit would be a
change on the MPK fork. Simulating the policy keeps the KV analysis possible now and costs no GPU time.

## 2026-11-04: BurstGPT counts are used as Qwen counts; samples come from the first file; long requests are dropped (Bobby Zhang)
Decision: BurstGPT's token counts (OpenAI's `cl100k_base`) are used unchanged as Qwen3 token counts. Samples come
from file 1. Replays drop requests longer than 512 tokens in total (`--fit drop`); `--fit clip` is available.
Why: measured on the same English text, Qwen3 needs 1.00 to 1.05 times as many tokens as `cl100k_base`
(Chinese: about 0.63, reported as a sensitivity case because the trace's language mix is unknown). File 1 has
the longest requests of the three files, so it is the more demanding sample for the KV cache. Dropping keeps
every replayed request's real length; 512 is the maximum length our MPK runs use.

## 2026-11-04: Compile and kernel caches live on `$SCRATCH`; weights are compared as parameter bytes (Bobby Zhang)
Decision: `scripts/setup/env.sh` points every compile and kernel cache (`XDG_CACHE_HOME`, FlashInfer's
workspace, vLLM's, Triton's, TorchInductor's, SGLang's JIT kernel and tvm-ffi caches) at `$SCRATCH/limo/`;
`scripts/experiments/baseline_common.py` sets the SGLang and tvm-ffi ones too, because they ignore
`XDG_CACHE_HOME`. Comparison tables report weights
as parameter bytes with a tied input embedding and output head counted once, taken from the PyTorch or MPK run
of the same model, not as checkpoint bytes.
Why: on Perlmutter compute nodes, file locks fail with error 524 on home and on CFS and work on `$SCRATCH`
(tested 2026-11-04); FlashInfer, which vLLM and SGLang use, and SGLang's JIT kernel loader take a lock when they
build a kernel, so with caches in home every vLLM and SGLang run failed. The checkpoints of tied models (Qwen3-0.6B and 1.7B) store the head a second
time: Qwen3-0.6B's checkpoint holds 1.40 GiB for 1.11 GiB of parameters, which would overstate the weights and
the bandwidth estimate of vLLM and SGLang by about a quarter.

## 2026-11-04: Batched MPK crashes on the A100; MPK is compared at batch 1 and checked against its KV log with one request (superseded below)
Decision: MPK enters the baseline comparison at batch 1 only; the batch-8 rows of vLLM and SGLang have no MPK
counterpart. The KV policy simulator takes its extra cost per token in a step from week 1's profiled 8-token
prefill step, and is checked against MPK's KV page log on one request (`mpk_kvlog_r1`). The crash goes to the team
as an MPK problem to report upstream.
Why: every MPK run with more than one request ends in "CUDA error: an illegal memory access" on the A100-40GB at
upstream commit 4d09bba, in our driver, in the upstream `demo/qwen3/demo.py`, and in MPK's own batch test
`tests/ci-tests/run_batch_perf.py`, with 2, 8 and 16 requests, 8 or 16 tokens per step, and 1-token or 39-token
prompts, on Qwen3-0.6B (2026-11-04). Batch 1 works in all three (the batch test: 2.265 ms per token). An upstream
GitHub issue from December 2025 ("Question about attention on A100") ran 16 requests on an A100 with the code of
that time, so this is likely a regression since.
The one-request check matches: the real log has 298 steps and one page, freed at step 298; the simulator
finishes the request at step 297 with one page, and MPK frees pages one step after a request finishes.

## 2026-11-04: The PyTorch "CUDA graph only" step keeps the weights as static graph inputs (Bobby Zhang)
Decision: mode `cudagraph` of `scripts/experiments/hf_torch_baseline.py` sets
`torch._dynamo.config.inline_inbuilt_nn_modules = False`. The first runs, which copied the weights, are kept as
`pt_cudagraph_weights_copied` (Qwen3-1.7B and 8B).
Why: torch 2.8's `cudagraphs` backend treats as static only the inputs that AOT autograd lifts. With dynamo
inlining `nn.Module`s (the default) the weights are ordinary graph inputs, so every replay copies all of them
into the graph's buffers. On Qwen3-8B that measured 44.0 ms per token (eager: 39.6) with 30.8 GiB reserved; with
static weights, 19.1 ms and 15.4 GiB. Mode `fusion_cudagraph` (Inductor) already treats the weights as static.

## 2026-11-04: PyTorch modes without CUDA graphs are reported with every run made (Bobby Zhang)
Decision: eager and fusion keep every run made (the first ones as `pt_<mode>_first`), and every PyTorch mode is
also profiled (`configs/system/baseline_pytorch_profile.json`: GPU operations, launches and GPU time per token).
Why: without CUDA graphs a decode step is bound by host launch time, which varies between shared nodes:
Qwen3-0.6B fusion measured 8.5 ms per token on one node and 12.9 ms on another, eager 31.7 ms and 27.7 ms, while
the graph modes repeat to within 0.01 ms. The profile separates GPU work from waiting for the host.

## 2026-11-04: Batched MPK runs with a driver-side parameter fix; token-dependent MPK results wait for an output-layer fix (Bobby Zhang)
Decision: `scripts/experiments/qwen3_driver.py` rearranges the A100 paged attention task's parameters into the layout
MPK's A100 code generator reads (on by default; `--no-ampere-attention-fix` turns it off). MPK is now compared at
batch 8 too (`configs/system/mpk_batch_fix.json`), and the KV policy simulator is checked against the real KV page
log with eight requests. Results that depend on which tokens MPK generates are marked as affected until the output
layer bug below is fixed; time, memory and KV page results are not affected. The proper fix for the code generator
goes to the team fork and upstream.
Why: the batched crash comes from MPK's Python side sending the attention parameters in the layout of the Hopper and
Blackwell generators while the A100 generator reads the old one, so it used the bits of 1e-6 (897988541) as the KV
page stride instead of 8192; page 0 is addressed correctly, every later page out of bounds. With the fix, one
request gives the same 100 tokens at the same speed, 2 and 8 requests complete for all three models, and every one
of eight requests frees its KV page one step after the simulator's finish step. A second bug remains: the scores in
the first 64 of each output-layer task's 1,600 columns are wrong (tasks 2 to 96 for the first request, all 96 for
later ones), found by feeding MPK's outputs back through the PyTorch model; details in
`docs/report/week1/week1_report.pdf` (section "Problems found in MPK on the A100").

## 2026-11-05: The output-layer bug sits in the first 64-column block of each MPK A100 output-layer task (Bobby Zhang)
Decision: debug the second MPK bug with small header patches that each test one explanation
(`scripts/experiments/mpk_probes/`, built by `scripts/setup/make_mpk_probe.sh` into `$SCRATCH` and selected per run
through `MIRAGE_ROOT`, so the shared clone stays unchanged), and with the driver's `--dump-output-layer`, which saves
the last step's output-layer input, scores and per-task maxima (`configs/system/mpk_output_layer_probe.json`,
results in `experiments/Qwen3-0.6B_110526/tables/`, checked by `scripts/analysis/check_output_layer_dump.py`).
Why: in one GPU session (about 7 minutes, Qwen3-0.6B, 8 identical requests) the saved scores showed:
- In every row of the last step, the first 64 columns of each output-layer task are wrong (all 96 tasks, except
  in the first row, where the first task's block is right); the other 24 blocks of every task equal PyTorch's
  product of the same input exactly. Only the output-layer tasks write this buffer.
- The wrong values are not the output layer applied to any input (the best least-squares input leaves 90% of them
  unexplained), not a sum over part of the inner dimension, and not another row's or block's scores. In the
  padding task, whose weights are all zero so that any product is 0, MPK writes one nonzero value per row in all
  64 columns. The first block's result is therefore formed from data other than the matrix product.
- Four explanations are ruled out: a stale L1 copy of the input (input copied past L1), the output layer starting
  before its input is visible (a 35 us wait first), asynchronous copies left by the worker's previous task (waiting
  for them first), and a stale L1 copy in the per-task maximum (scores read past L1). Three of these runs give
  tokens and wrong values bit-identical to the unpatched run, which itself repeats the 2026-11-04 tokens exactly,
  so the error is deterministic, not a timing race between SMs.
- Not explained yet: at the last step, the per-task maxima of rows 2 to 8 do not match the scores left in the
  buffer.
A second GPU session (about 6 minutes, same setup) ran four more probes: writing the result registers straight to
global memory without the shared-memory accumulator, zeroing the accumulator again right before the result is
added, computing the first block twice, and clearing all of the task's shared memory before it starts. None of them
changed anything: all four give scores, per-task maxima and tokens bit-identical to the unpatched run. So the wrong
values do not come from the shared-memory accumulator, from shared memory left by earlier tasks, or from state left
by earlier work in the same task; the first block comes out wrong the same way however often it is computed. Two
explanations remain: the output layer's own result for that block is wrong because of what it reads (the weights at
those positions, or the code compiled for the first block), or something else writes those positions after the
output layer.
Further checks of the saved data, on the CPU:
- The wrong tokens follow from the first task's first block. In rows 2 to 8 that block is all zero, and it holds
  the punctuation tokens `,` and `.` (token ids 11 and 13). Requests 2 to 7 each have 27 wrong tokens among their
  first 100: at 24 of these positions PyTorch's token lies in that zeroed block (21 times `,` or `.`), and MPK's
  token comes from the rest of the first task's columns 20 times, never from a first block. Request 8 has 23 wrong
  tokens (20 with PyTorch's token in the zeroed block); request 1, whose first task's block is right, has 2.
- The wrong values are not the scores of other vocabulary entries: no column of a wrong block equals the true
  column of any vocabulary entry over the 8 rows (the closest one still differs by 0.26 in some row).
- The per-task maxima of rows 2 to 8 are larger than every score left in their task's columns (for row 2 and the
  first task, 25.875 against at most 11.19) and point at positions whose final score is right, so the per-task
  maximum read different scores from the ones left in the buffer.
A third set of probes is built and compile-tested: the output layer overwrites the first block with a marker value
after its own write (if the saved scores show the marker, its write is the last one there; the per-task maxima then
show whether they read it), and it recomputes the first block as plain dot products of the input and weights read
from global memory, without shared memory or tensor cores (right values point at the tensor-core path, wrong values
at the data it reads). The dump now also records whether MPK's copy of the output-layer weights changed during the
run, and keeps the weights of each task's first block.

## 2026-11-05: MPK runs are split into emit, parallel build, and run from a prebuilt launcher (Anthony Song)
Decision: `run_config.py --phase emit|build|run` with the driver's `--emit-only` / `--prebuilt-kernel`; graphs of
models that fit next to other users are emitted on the login node's A100 (same 108 SMs, compute capability 8.0) and
built there with `--jobs 3`; `scripts/experiments/week2_session.sh` runs the rest in one interactive allocation.
Why: nvcc took about 70 s of every run with the GPU idle. 22 runs used 397 s of GPU in total. Login nodes cap a user
at 30 GB, and one nvcc build peaks near 8 GB (8 parallel builds were killed).

## 2026-11-05: Fork instrumentation as five default-off commits; KV timestamps by join, not by a kernel change (Anthony Song)
Decision: on the fork's `limo` branch: `extra_compile_flags`; `MPK_PROFILE_ALL_STEPS` with `TB_PROFILER_MAX_ENTRIES`;
`MPK_PROFILER_SCHED_SLOTS`; `MPK_TASK_ID_LOG`; offline `request_max_lengths`. KV events get times from the profiler's
scheduler passes (week2.md 2.5.4 dropped).
Why: all are header plus Python changes compiled by the per-run nvcc, so no C++ rebuild; without the flags the
generated code is the upstream code. The passes in the profile and in the KV log matched one to one (806 = 806).
`request_max_lengths` replaces the simulator for MPK's BurstGPT replays: response lengths are now exact.

## 2026-11-05: Value semantics and overlap safety for the lifetime analysis (Anthony Song)
Decision: a value is one write version of a (tensor, byte range); two values may share storage only if every access
of one reaches every access of the other in the task DAG, never from observed trace order (restates PLANNING 3.6).
Why: MPK reuses one buffer per role across all layers; tasks run in parallel (Lamprou et al.).

## 2026-11-05: Versioned range analysis and reachability-only placement
Decision: identify intermediate values by base storage, exact strided regions and write version. Group
spatial regions with identical task-access sets, while preserving their exact disjoint byte spans. Attach
readers to their latest reachable writer. Exclude unresolved bases rather than using task numbering or
an observed trace to infer dependencies. Perform pooling at base-allocation granularity, with every
shared pair verified using DAG reachability. No CUDA allocations are rewritten in this change.
Why: the same role buffer is reused across transformer layers, and a tiled access's bounding extent can
include holes belonging to other tasks. Both whole-buffer lifetimes and bounding-range alias checks can
misrepresent values. A valid topological ordering alone does not prove safety under parallel execution.

## 2026-11-05: ASAP peaks are schedule results; instrumentation remains a separate fork design
Decision: label the level sweep as a peak under an ASAP level schedule, distinct from a runtime or
arbitrary-schedule bound. Classify T=64/512 on A100 as static-only analysis. Keep detailed version/lifetime
CSVs regenerable and ignored; retain compact summaries, curves and plans. DOT goes to experiment outputs,
PDF/PNG to figures. The original profiler proposal is in `docs/instrumentation.md`; this CPU analysis adds no fork changes.
Why: task overlap can differ from level scheduling. Accurate wall-clock joins need full task identity,
complete multi-step profiles and unambiguous timer epochs. The existing worker counter includes completion
bookkeeping, and scheduler instrumentation currently omits nonzero warps; runtime validation must
account for both. Large-token range inventories exceed the repository's small-table convention.


## 2026-11-06: Preserve both analysis interfaces when merging memory-analysis
Decision: retain the report's `limo.tgraph`, `limo.lifetimes` and `week2_graphs.py` interfaces. Place
the independently developed exact-range parser and planner under `limo.memory`, with `memory_graphs.py`
for their figures and `tables/<run>/memory/` for batch outputs.
Why: the graph classes, value semantics, CLI arguments and CSV/JSON schemas differ. Keeping explicit
module and output boundaries preserves both sets of callers and recorded results without mixing formats.
