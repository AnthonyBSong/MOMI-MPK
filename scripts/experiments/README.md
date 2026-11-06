sbatch launchers and run drivers for the workload matrix in configs/. Each run writes to experiments/<model>_<MMDDYY>/<kind>/<run>/ and records run.json.

| File | Does |
|---|---|
| `launch.sh <walltime> <config...>` | one 1-GPU allocation (A100-40GB, `-C "gpu&hbm40g"`) running the GPU runs of each config; `LIMO_DATE=MMDDYY` files them under an existing experiment folder |
| `run_config.py <config>` | runs every model and run in a config with the right Python environment; options `--phase emit|build|run` (nvcc off the GPU: emit graphs, build launchers in parallel, run prebuilt), `--dry-run`, `--harness-dry-run` (validates without a GPU), `--only`, `--models`, `--date`, `--gpu-only`, `--cpu-only`; a per-run time limit kills a hung run with all its child processes |
| `run_measured.py` | runs the MPK driver inside one Python process and records wall time, PyTorch allocator peaks and GPU-level memory; saves the raw profiler buffer and MPK's tensor guid list |
| `week2_session.sh [walltime]` | the week-2 GPU runs in one interactive allocation: sanity run, Qwen3-8B emit + background build, then every run from its prebuilt launcher (see docs/week2.md section 0) |
| `qwen3_driver.py` | copy of MPK's `demo/qwen3/demo.py` at upstream commit 4d09bba; every difference is listed in its header (profiler buffer size, one synthetic prompt length per request, MPK's KV page event log, the A100 attention parameter fix, the output-layer dump; week 2: --num-requests, --requests/--response-lengths, --profile-all-steps/--task-id-log, --memory-log, --emit-only/--prebuilt-kernel) |
| `mpk_probes/*.patch` | small patches to MPK's A100 headers that each test one explanation of the wrong output-layer scores (configs/system/mpk_output_layer_probe.json); built with scripts/setup/make_mpk_probe.sh and selected per run through `MIRAGE_ROOT` |
| `baseline_common.py` | the measurement protocol shared by every baseline: the same 39 prompt token ids, greedy decoding, end-of-sequence ignored, 128 generated tokens, time to first token and time per output token measured separately, repeats, one metrics schema; also the synthetic Qwen prompt generator |
| `hf_torch_baseline.py` | PyTorch ladder on HuggingFace Qwen3 with a static KV cache: eager, fusion only, CUDA graph only, fusion with CUDA graph; `--profile-steps N` adds a profile of N decode steps (GPU operations, launches and GPU time per token; runs `prof_<mode>`, configs/system/baseline_pytorch_profile.json) |
| `vllm_baseline.py`, `sglang_baseline.py` | vLLM and SGLang under the protocol, batch sizes 1 and 8, in three modes: as shipped, KV pool the size of MPK's, no CUDA graphs |
| `replay_burstgpt.py` | replays BurstGPT request mixes through vLLM or SGLang, or a KV policy simulator, and records live and allocated KV memory over time |

The config format is documented in `run_config.py`. MPK compiles its GPU kernel with nvcc (about 50 s) at the start
of every `--use-mirage` run, so budget about 75 s (Qwen3-0.6B, Qwen3-1.7B) to 100 s (Qwen3-8B) of GPU per MPK run, or 10 to 40 s with
`--phase` and kernels built off the GPU.
