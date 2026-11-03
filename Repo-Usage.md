Conventions for everyone working in this repo, humans and agents alike. Agents are pointed at both `PLANNING.md` (what we are building and why) and this file (how the repo is organized and used).

### Project Structure

Tree of the main resources (individual scripts and data files omitted). Folders marked `(ignored)` are never committed.

```
Limo/
├── README.md               what the project is, one screen
├── PLANNING.md             design and work items; agents read this before proposing changes
├── Repo-Usage.md           this file: conventions for humans and agents
├── notes.md                raw discussion notes; not a source of truth once PLANNING.md covers a topic
├── CS5470.pdf              the proposal
├── project.sh              root entry point; only calls scripts in scripts/, in dependency order
├── .gitignore
├── mirage/        (ignored) team fork of MPK, branch `limo` off upstream `4d09bba`; cloned by setup, edited only by commits on that branch
├── limo/                   our Python package: lifetimes, plan, rewrite, verify, trace parsing
├── scripts/
│   ├── setup/              env, modules, MPK build, model download (idempotent, run once per machine)
│   ├── experiments/        sbatch launchers and run drivers for the workload matrix
│   ├── analysis/           turn raw traces into tables (CSV/JSON) under experiments/
│   └── figure-gen/         turn tables into figures/
├── configs/                run parameters as YAML/JSON; scripts take a config path
│   ├── models/             proposal objective 1: model configurations
│   ├── workloads/          proposal objective 2: batch, prompt length, decode length, BurstGPT samples
│   └── system/             proposal objective 3: batched tokens/requests, KV paging, workers/schedulers
├── data/                   inputs that are not code (BurstGPT raw is ignored, derived samples committed)
├── experiments/            results only: <model>_<MMDDYY>/<kind>/ (tgraphs, traces, kv_logs, tables)
├── figures/                images only (.png .svg .pdf); regenerable from experiments/ + scripts/figure-gen
├── docs/                   report drafts, meeting notes, decisions.md
└── tests/                  unit tests for limo/ runnable without a GPU
```
### Rules
- Code, configs, results and figures live in separate top-level folders. A script never writes into its own folder.
- Everything in `experiments/` and `figures/` is regenerable from `configs/` + `scripts/`. If it is not, it is a bug.
- MPK changes are small, focused commits on the fork's `limo` branch, never uncommitted edits in `mirage/`
  (the folder is gitignored, so such edits are lost on re-clone). Setup pins the fork commit.
- One README per folder that needs explaining (`scripts/`, `limo/`, `docs/`).

### How Limo relates to MPK
Limo calls MPK; MPK never imports Limo. The only way MPK runs Limo code is through a generic callback Limo passes
in (a post-task-graph hook, an allocator hook), which is still Limo doing the import.

`mirage/` is a clone of the team fork `git@github.com:AnthonyBSong/mirage.git` (remote `origin`; upstream
`mirage-project/mirage` as remote `upstream`), branch `limo` off upstream `4d09bba`. Small MPK changes are allowed
as commits on that branch. Where a piece of code lives is decided by one test: would upstream accept this change
without knowing Limo exists?
- Yes, so it goes on the fork: hook points, instrumentation (task id in profiler entries), new task types (last-token
  gather), optional flags. Every such change is default-off so an unmodified run on the fork matches upstream and
  baselines stay valid. One focused commit per change so it can become an upstream PR later.
- No, so it goes in `limo/`: memory graph, static bound, KV interval analysis, BurstGPT replay, trace parsing,
  figures, the lifetime planner and verifier. These consume MPK outputs (task-graph JSON, generated CUDA text,
  profiler CSV, `KVEventLog`) and survive MPK changes.

Our run driver (a copy of the Qwen3 demo under `scripts/experiments/`) builds the graph through MPK's Python API,
and `limo/` hooks the task-graph JSON and generated CUDA text before nvcc, plus the KV pool sizing call. The
lifetime pass is prototyped in `limo/` (pure Python, CPU tests) and ported into the fork as a compile stage only
once it works. Cost note: changes under `mirage/include/` are picked up when nvcc compiles the megakernel; changes
under `mirage/src/` need a rebuild of the mirage extension, which setup automates. Changes that alter default
behavior get an entry in `docs/decisions.md`.

### Using agents on this repo
- Start agents by pointing them at `PLANNING.md` and `Repo-Usage.md`; do not re-explain MPK internals, point at
  `mirage/.claude/skills/mpk-internals/SKILL.md`.
- Ask for a plan before code for anything touching the mirage fork or `project.sh`. Small, reviewable diffs.
- Agents may read `mirage/` freely. An agent edits it only as a commit on the fork's `limo` branch that passes
  the upstream test above and is default-off; everything else goes in `limo/`.
- Analysis and figure scripts must take input and output paths as arguments so agents can run them on
  a sample result without touching real data.
- Every number an agent writes into `PLANNING.md` or `docs/` must cite the result folder it came from or be
  labeled an estimate.
- Prefer a short `docs/decisions.md` entry (date, decision, why) over long chat history when a design choice is made.

### Experiments
Experiment data, tgraphs, etc. go under `experiments/<model>_<MMDDYY>/<kind>/`, e.g. `Qwen3-1.7B_110226/tgraphs`,
`.../burstgpt_traces`, `.../kv_logs`, `.../tables`. Each run folder gets a `run.json` with the exact command,
config path, `mirage/` commit, GPU, and date. Keep large raw traces out of git (see .gitignore); commit the
derived tables when they are small.

### Scripts
All scripts are .sh, .cu, .py, or .html/.css/.js (interactive graphs), with a header comment stating the
system requirements that matter (CUDA, Python, CMake, Ninja versions; SLURM account/partition if any).
`project.sh` at the root is the single entry point for Perlmutter. New setup or experiment scripts are added
as a call in `project.sh` in the correct order; `project.sh` contains calls only, not script bodies. Every script
uses `set -euo pipefail`, is safe to rerun, and resolves paths from the repo root rather than the caller's cwd.

### Figures
`figures/` holds only images (.png, .jpg, .svg, .pdf). Generation code lives in `scripts/figure-gen/` and reads
from `experiments/`.

### .gitignore
Compiled and generated artifacts must never be committed. The root `.gitignore` covers:
- `mirage/` (clone of the team fork, large, has its own `.git`; re-cloned by setup at the pinned fork commit),
- build outputs: `*.so`, `*.o`, `*.cubin`, `*.ptx`, `*.fatbin`, `build/`, `__pycache__/`, `*.egg-info/`,
- MPK generated per-run files: `test.cu`, `task_graph*.json`, `kernel_*.cu`, `mpk_launcher_rank*`, `permanent_output_dir/`,
  profiler `*.perfetto-trace` and `*.csv` traces, `outputs/`,
- model weights and caches: `*.safetensors`, `*.bin`, `*.gguf`, `models/`, `.cache/`, HF cache dirs,
- environment and editor noise: `.venv/`, `conda/`, `.DS_Store`, `.vscode/`, `.idea/`, SLURM `slurm-*.out`.
Before committing, run `git status` and make sure nothing over a few MB appears. If a result file is needed in git,
it is a small CSV/JSON table in `experiments/.../tables/`, not a trace. If something large must be shared, use
Perlmutter scratch or a release asset, and link it from the run's `run.json`.
