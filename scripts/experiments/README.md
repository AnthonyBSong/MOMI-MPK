sbatch launchers and run drivers for the workload matrix in configs/. Each run writes to experiments/<model>_<MMDDYY>/<kind>/<run>/ and records run.json.

| File | Does |
|---|---|
| `launch.sh <walltime> <config...>` | one 1-GPU allocation (A100-40GB, `-C "gpu&hbm40g"`) running each config |
| `run_config.py <config>` | runs every model and run in a config; options `--dry-run`, `--only`, `--models`, `--date` |
| `run_measured.py` | runs a driver inside one Python process and records wall time, PyTorch allocator peaks and GPU-level memory; saves the raw profiler buffer and MPK's tensor guid list; keeps a failed trace export from killing the run |
| `qwen3_driver.py` | copy of MPK's `demo/qwen3/demo.py` at upstream commit 4d09bba; every difference is listed in its header (the only functional one is `--profiler-entries`) |

The config format is documented in `run_config.py`. MPK compiles its GPU kernel with nvcc (about 50 s) at the start
of every `--use-mirage` run, so budget about 75 s (Qwen3-0.6B, Qwen3-1.7B) to 100 s (Qwen3-8B) of GPU per MPK run.
