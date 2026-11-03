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
├── mirage/        (ignored) upstream MPK, cloned by a setup script at the pinned commit; never edit in place
├── patches/                our changes to MPK as patch files or a named branch, applied by setup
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
- Upstream code is vendored read-only. Changes to MPK go in `patches/` so they are reviewable and re-appliable
  after a bump of the pinned commit.
- One README per folder that needs explaining (`scripts/`, `limo/`, `patches/`).

### How Limo relates to MPK
Limo calls MPK; MPK never calls or imports Limo. `mirage/` is a read-only vendored library cloned at the pinned
commit. Our own run driver (a copy of the Qwen3 demo under `scripts/experiments/`) builds the graph through MPK's
Python API, and `limo/` hooks the two seams MPK exposes: the task-graph JSON and the generated CUDA text returned
before nvcc runs (lifetime analysis and pooled-allocation rewrite), and the KV pool sizing call (budget from the
static bound). Only changes that must live inside the kernel (profiler task-id logging, a new task type) become
patch files in `patches/`, applied by setup. See `docs/decisions.md`.

### Using agents on this repo
- Start agents by pointing them at `PLANNING.md` and `Repo-Usage.md`; do not re-explain MPK internals, point at
  `mirage/.claude/skills/mpk-internals/SKILL.md`.
- Ask for a plan before code for anything touching `patches/` or `project.sh`. Small, reviewable diffs.
- Agents may read `mirage/` freely but must not edit it; proposed MPK changes become a patch file.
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
- `mirage/` (vendored clone, large, has its own `.git`; re-cloned by setup at the pinned commit),
- build outputs: `*.so`, `*.o`, `*.cubin`, `*.ptx`, `*.fatbin`, `build/`, `__pycache__/`, `*.egg-info/`,
- MPK generated per-run files: `test.cu`, `task_graph*.json`, `kernel_*.cu`, `mpk_launcher_rank*`, `permanent_output_dir/`,
  profiler `*.perfetto-trace` and `*.csv` traces, `outputs/`,
- model weights and caches: `*.safetensors`, `*.bin`, `*.gguf`, `models/`, `.cache/`, HF cache dirs,
- environment and editor noise: `.venv/`, `conda/`, `.DS_Store`, `.vscode/`, `.idea/`, SLURM `slurm-*.out`.
Before committing, run `git status` and make sure nothing over a few MB appears. If a result file is needed in git,
it is a small CSV/JSON table in `experiments/.../tables/`, not a trace. If something large must be shared, use
Perlmutter scratch or a release asset, and link it from the run's `run.json`.
