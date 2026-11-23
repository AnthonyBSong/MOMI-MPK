Our Python package. Task-graph parsing, buffer lifetimes, memory plan (pool offsets), generated-CUDA rewrite, trace parsing, and verification. No GPU needed for anything except verify.

Pure Python 3.8+ with numpy; never imports torch or mirage (MPK's enums are read from `mirage/include/.../runtime_header.h`,
or `$MIRAGE_HOME`). Run from the repo root; tests in `tests/` use hand-built graphs (`pytest tests/`).

| Module | Input → output |
|---|---|
| `tgraph.py` (`python -m limo.tgraph <tgraph_dir> --out <tables_dir> [--check tgraph_summary.json]`) | `task_graph_rank0.json` + `test_rank0.cu` → `graph.json` (counts, DAG checks against MPK's event walk, byte-range check against each `cudaMalloc`, value counts and flags), `values.csv` (one row per value = tensor version: byte range, writer and reader tasks, ASAP levels). `TaskGraph` exposes tasks, events, levels and reachability bitsets for the other modules |
| `lifetimes.py` (`python -m limo.lifetimes <tgraph_dir> --out <tables_dir>`) | → `lifetimes.csv` (interval and pool offsets per value), `lifetimes_summary.json` (sum of `cudaMalloc`, peak live bytes under the ASAP order, greedy pooled size per value and per whole buffer, the per-buffer plan `{name: {pool, offset}}`, excluded tensors) |
| `trace.py` (`python -m limo.trace profile\|kv\|run ...`) | whole-run profiler buffers and KV page logs → per-task, per-step and per-request tables (see its header; week2.md 2.4) |
| `lifetimes.py --table <out.csv> <lifetimes_summary.json>...` | one row per run: the week-2 static-bound table |

Rules followed (PLANNING 3.6): plan at buffer level for the rewrite, value level as the lower bound; two items share
bytes only if every access of one reaches every access of the other in the task DAG; weights, KV views, shuffled
weight copies, rotary tables, token io and dead buffers are never pooled and are listed separately.

## Exact range memory analysis (`limo.memory`)

The existing `limo.tgraph` / `limo.lifetimes` commands and `week2_graphs.py` keep their original APIs
and table formats for the week-2 report and trace consumers. The independent exact-range analysis lives
under `limo.memory`; its figure entrypoint is `memory_graphs.py`. Batch runs write its tables into
`tables/<run>/memory/` so neither pipeline overwrites the other's `graph.json`, `values.csv`, or
`lifetimes.csv`. The normal runner executes both pipelines; `--memory-only` executes only `limo.memory`.
Previously committed exact-range tables directly under `tables/<run>/` remain readable by the comparison
and summary commands. Point `memory_graphs.py` at whichever directory contains those exact-range tables.

Static graph analysis reads MPK artifacts without importing Mirage, Torch, or CUDA. Python 3.8+ is
required. Matplotlib is needed only for figures. Graphviz's `dot` executable is optional.

For the live-versus-allocated timeline and paired instrumentation overhead experiment, see the
[Perlmutter runbook](../docs/trace_memory.md). The timeline uses Torch on the CPU to load the saved
profiler capture.

## Run one graph

From the repository root:

```bash
python -m limo.memory.tgraph RAW_RUN OUT_TABLES --mirage-root MIRAGE_SOURCE
python -m limo.memory.lifetimes RAW_RUN OUT_TABLES --mirage-root MIRAGE_SOURCE
```

The lifetime command also produces graph/value outputs; running the parser separately is optional.
`load_graph(run_dir, mirage_root, guid_map=None, annotated_graph=None)` returns a `TaskGraph`;
`analyze_lifetimes(graph)` returns a `LifetimeAnalysis`. Both commands accept explicit optional
`--guid-map` and `--annotated-graph` paths. Defaults are the matching files inside the run directory.

Inputs are `task_graph_rank0.json`, `test_rank0.cu` (fallback: `kernel_0.cu`), and optional
`kernel_metadata_rank0.json`, `tensor_guids.json`, and `annotated_graph.txt`. Mirage source supplies
TaskType/EventType enum names; no build is needed. A matching adjacent `tables/<run>/run.json` supplies
provenance. When a failed compile omitted metadata, recorded command arguments and compiler defines
recover the effective configuration; failed runs are explicitly static-only. Every consumed file has its resolved path and SHA-256 recorded in `graph.json`.

For this checkout, raw inputs and the pinned source are available under
`/global/cfs/cdirs/m4999/team16/Limo/`. Pass that Mirage directory explicitly; local `mirage/` need not be
initialized. Never write generated outputs into the shared checkout.

## Run the nine existing configurations

The root entrypoint accepts the analysis runner's options:

```bash
LIMO_PYTHON=/usr/bin/python3.11 ./project.sh analyze --memory-only \
  --raw-root /global/cfs/cdirs/m4999/team16/Limo/experiments \
  --mirage-root /global/cfs/cdirs/m4999/team16/Limo/mirage \
  experiments/Qwen3-0.6B_110226 experiments/Qwen3-1.7B_110226 experiments/Qwen3-8B_110226

python scripts/analysis/compare_memory.py experiments experiments/memory_analysis_110526/tables
```

The batch default is `mpk_8tok`, `mpk_64tok`, `mpk_512tok`. For other configurations:
`python -m limo.batch RAW_EXPERIMENT OUTPUT_EXPERIMENT --mirage-root SOURCE --runs RUN ...`.
The wrapper also regenerates each experiment's existing `summary.csv`. Existing inventory/metrics columns
remain compatible. New columns include memory status, eligible bytes, ASAP peak bytes, and pooled bytes.
A missing task graph writes `unavailable`; a validation failure writes `error` and returns failure;
ambiguous intermediate accesses yield `partial` and exclude the entire affected base from pooling.
The normal analysis path still generates the earlier inventory and profiler outputs. Use `--memory-only`
for a CPU interpreter without Mirage/Torch. `--raw-root` separates read-only inputs from local outputs.

## Meaning and safety

- The parser reconstructs launch eligibility and event waits. Event ranges are half-open. Runtime-injected
  BEGIN is a step root; TERMINATE and the next step remain outside the computational DAG. Event IDs and
  task IDs have different high-bit encodings; raw IDs remain in task/event records.
- An access has an exact union of strided byte spans. Bounding extents only validate addresses. Null
  pointers, empty dimensions and scalars are handled explicitly. Unknown or packed sub-byte dtypes,
  malformed IDs, unsupported multi-rank graphs, cycles and allocation overruns fail explicitly.
- Intermediate storage is partitioned at span boundaries. Regions with identical writer/reader task sets
  share a compact partition record even when spatially disjoint. Each overlapping write creates a new
  version. Readers attach to their unique latest reachable writer. Unordered writes, ambiguous reads,
  uninitialized intermediate reads and unordered read/overwrite hazards are diagnostics.
- Host-provided and persistent tensors are listed as external/persistent records, not given fabricated
  CPU lifetimes. Attached weights/KV bytes and kernel-internal accesses not serialized in task IO are
  outside the intermediate-byte accounting. Serialized base names and offsets identify view storage.
- Lifetimes run from writer level through the last reader level, inclusive. Overlapping versions of the
  same partition count once. `asap_peak_live_bytes` describes an **ASAP level schedule**, not measured
  execution or a bound for arbitrary parallel scheduling. Partial results cover resolved storage only.
- Static placement is at base-allocation granularity. A base has one offset across every view and version.
  Every potentially overlapping value pair must be ordered entirely in one direction by DAG reachability;
  a shared task forbids aliasing. Values with a common producer can union readers for the proof: their
  relative ordering direction against another value must agree, so this preserves the pairwise criterion.
  Placement is decreasing size, name tie-break, lowest-address first fit, 256-byte alignment. Every physical
  overlap is rechecked against the conflict relation. This is a verified analytical plan, not a CUDA rewrite.
- Exclusions include shuffled/model weights, KV/runtime/profiler storage, unused buffers and unresolved
  bases. The inventory is restricted to parsed literal cudaMalloc sizes; it is not total GPU memory.

## Outputs

| File | Contents |
|---|---|
| `graph.json` | Counts, controls, validation, diagnostic ranges, metadata, source hashes, annotations, collapsed DAG |
| `values.csv` | Base, partition, version, exact range runs, producer/consumer tasks and status |
| `lifetimes.csv` | Resolved intermediate values with inclusive start/end levels |
| `live_bytes.csv` | Union of resolved intermediate live bytes at each ASAP level |
| `pool_plan.json` | Base offsets, sizes, alignment and the reachability-derived may-overlap relation |
| `memory_summary.json` | Allocation/eligible/ASAP peak/pool bytes, exclusions and status |

A range run `[start, length, stride, count]` means `count` byte intervals
`[start + i*stride, start + i*stride + length)`. A single interval uses stride zero.
Task IDs in CSV are space-separated static indices. Value IDs are deterministic within a graph.
Detailed `values.csv` and `lifetimes.csv` inventories are gitignored because large-token configurations
produce large files; regenerate them. Commit compact summaries, live curves and placement artifacts.

## Figures

```bash
python scripts/figure-gen/memory_graphs.py \
  experiments/Qwen3-0.6B_110226/tables/mpk_8tok/memory figures/week2/Qwen3-0.6B/mpk_8tok \
  --dot-dir experiments/Qwen3-0.6B_110226/graphs/mpk_8tok \
  --task-ids 2 3 4 5 6 7 8 9 10 11 --render-dot
```

Repeat for `mpk_512tok`. PDF and PNG files go to figures; DOT and a regeneration manifest go to experiments.
The lifetime chart groups equal tensor/version/windows and samples windows evenly within each tensor;
CSV retains complete range-level detail. All live bytes are plotted. Graph PDFs are paginated over every
node; page-crossing edges and complete tensor labels remain in DOT. PNGs preview the first graph page.
Graphviz rendering is additional when `dot` is available; Matplotlib previews always work.

Collapsed groups use `(ASAP level, task type, variant)` and explicitly do not claim transformer-layer
identity. Explicit `--task-ids` selects static indices for a task/event detail view. Operator labels are
annotation operator IDs, with tensor names and known allocation sizes on DOT edges; no layer mapping is
invented. T=64/512 A100 results and plots are labeled `static_only`.

## Validation and instrumentation

Run `python -m pytest -q tests`. Set `LIMO_CFS_FIXTURES=/global/cfs/cdirs/m4999/team16/Limo` to enable the
optional real 0.6B T=8 acceptance check. Synthetic tests require no shared data, model downloads or GPU.
See `docs/instrumentation.md` for the separate, default-off profiler design and future runtime acceptance.
