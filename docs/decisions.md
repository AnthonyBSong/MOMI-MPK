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
Decision: supersedes the patch-file rule above. `mirage/` is a clone of the team fork
`git@github.com:AnthonyBSong/mirage.git`, branch `limo` off
upstream `4d09bba` (submodule once the fork exists). Small MPK changes are allowed as focused, default-off commits
on that branch. Placement test: if upstream would accept the change without knowing Limo exists (hook points,
profiler task id, gather task, optional flags) it goes on the fork; otherwise it goes in `limo/`. Import direction
stays Limo calls MPK; MPK runs Limo code only through a generic callback Limo passes in. The lifetime pass is
prototyped in `limo/` and ported to the fork as a compile stage only after it works. `patches/` is removed.
Why: patch files are painful past one or two changes, and uncommitted edits in the gitignored `mirage/` are lost on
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
