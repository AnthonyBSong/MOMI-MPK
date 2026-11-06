Idempotent machine setup: Perlmutter modules, conda env, clone the MPK team fork (branch limo) at the pinned commit, build it, download models. Run once per machine via `./project.sh setup`, which calls the scripts in this order.

| File | Does |
|---|---|
| `env.sh` | **source** before any work: modules, conda env, `MIRAGE_HOME`, `HF_HOME`, `umask 002` |
| `create_env.sh` | conda env (Python 3.11) at `$LIMO_ENV` from `requirements-lock.txt` (torch 2.8.0 built for CUDA 12.8) |
| `clone_mirage.sh` | check out the `mirage/` submodule (`AnthonyBSong/mirage` branch `limo`) at the commit pinned by the gitlink, with nested submodules |
| `build_mirage.sh` | `pip install -e mirage --no-deps`; reuses an existing build; fails unless both Rust libraries and the runtime library exist |
| `download_models.sh` | the models listed in `configs/models/*.json` into `$HF_HOME` |
| `create_baseline_envs.sh [vllm] [sglang]` | separate conda envs (Python 3.12) for the vLLM and SGLang baselines at `$LIMO_ENV_VLLM`, `$LIMO_ENV_SGLANG`, from `requirements-vllm-lock.txt` and `requirements-sglang-lock.txt`; each system pins its own torch build, so it cannot share the MPK env (`./project.sh setup-baselines`) |
| `make_mpk_probe.sh <probe...>` or `--all` | a patched copy of MPK's header files for each probe in `scripts/experiments/mpk_probes/` at `$SCRATCH/limo/mpk_probes/<probe>/`, used by setting `MIRAGE_ROOT` (the environment variable that tells MPK where its header files are) to that folder; the shared clone is not touched (`./project.sh mpk-bugs`) |
| `download_burstgpt.sh [--all]` | the BurstGPT trace into `data/burstgpt/raw/`: the first of its three files, `BurstGPT_without_fails_1.csv`, or all three with `--all` |

On Perlmutter the shared install is `/global/cfs/cdirs/m4999/team16/`: `Limo/` with the built `mirage/` inside, and
`hf_cache/`. The conda env is per person at `$SCRATCH/limo/envs/mpk`, because importing torch from an env on CFS
costs about 40 s per process on GPU nodes and `/global/common/software/m4999` is full. A new team member runs
`./project.sh setup` from the shared clone (about 7 minutes; the MPK build is reused).

Problems `env.sh` and the scripts handle:
- Perlmutter's `cc` is a Cray wrapper that links CUDA 13 into the build helpers of MPK's Rust libraries, so we use
  gcc and unload `craype-accel-nvidia80`.
- MPK's `setup.py` prints Rust build errors but keeps going, so `build_mirage.sh` checks the libraries exist.
- `transformers 4.57.1` needs `huggingface_hub` older than 1.0, so MPK is installed with `--no-deps`.
