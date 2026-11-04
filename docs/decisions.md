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
