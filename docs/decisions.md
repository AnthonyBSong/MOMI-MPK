# Decisions

One entry per design decision: date, decision, why. Newest at the bottom.

## 2026-11-02: Limo wraps MPK; MPK is not modified except by patches in `patches/`
Decision: `limo/` calls MPK through its Python API. Our own run driver (copy of the Qwen3 demo) builds the graph,
wraps `generate_task_graph` on the kernel instance to run the lifetime analysis and rewrite the generated CUDA
allocation lines, and passes a KV budget derived from the static bound to MPK's `resolve_pool_size`. MPK never
imports Limo. Only kernel-side changes (profiler task-id logging, a new Ampere gather task if needed) become
patch files applied by setup after cloning `mirage/` at the pinned commit.
Why: keeps `mirage/` upgradable and read-only, keeps our code reviewable in one place, and the generated-CUDA
seam makes pooled allocation possible without rebuilding MPK's C++ library.
