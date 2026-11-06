#!/bin/bash
# Limo entry point for Perlmutter. Calls only; script bodies live in scripts/.
# Usage: ./project.sh setup            one-time machine setup (login node, no GPU)
#        ./project.sh week1            week-1 GPU runs (1 A100-40GB, ~25 min) + analysis
#        ./project.sh setup-baselines  vLLM and SGLang environments (login node, no GPU)
#        ./project.sh burstgpt         BurstGPT -> Qwen samples and MPK KV policy simulations (login node, no GPU)
#        ./project.sh baselines        MPK, PyTorch ladder, vLLM, SGLang under one protocol, and the BurstGPT
#                                      replays on the GPU (1 A100-40GB)
#        ./project.sh week2            week-2 memory runs (login-node builds, then ~7 GPU-minutes)
#        ./project.sh analyze <exp...> analysis only, e.g. experiments/Qwen3-0.6B_110226
# Requires: Perlmutter, SLURM account m4999 (LIMO_ACCOUNT), see scripts/setup/env.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
  setup)
    "$ROOT/scripts/setup/create_env.sh"
    "$ROOT/scripts/setup/clone_mirage.sh"
    "$ROOT/scripts/setup/build_mirage.sh"
    "$ROOT/scripts/setup/download_models.sh" "$ROOT/configs/models/qwen3_dense.json"
    ;;
  week1)  # requests a GPU allocation
    "$ROOT/scripts/experiments/launch.sh" 00:45:00 \
      configs/workloads/week1_baseline.json configs/system/tensor_guids.json \
      configs/system/tokens_per_step_sweep.json configs/system/split_kv.json
    "$ROOT/scripts/analysis/analyze_experiment.sh" "$ROOT"/experiments/Qwen3-*_"$(date +%m%d%y)"
    ;;
  setup-baselines)
    "$ROOT/scripts/setup/create_baseline_envs.sh"
    "$ROOT/scripts/setup/download_burstgpt.sh"
    ;;
  burstgpt)
    "$ROOT/scripts/setup/download_burstgpt.sh" --all
    python "$ROOT/scripts/analysis/burstgpt_to_qwen.py" "$ROOT/data/burstgpt/qwen" \
      "$ROOT"/data/burstgpt/raw/BurstGPT_without_fails_{1,2,3}.csv > /dev/null
    python "$ROOT/scripts/experiments/run_config.py" configs/workloads/burstgpt_qwen.json --cpu-only \
      ${LIMO_DATE:+--date $LIMO_DATE}
    ;;
  baselines)  # requests a GPU allocation
    "$ROOT/scripts/experiments/launch.sh" 02:15:00 \
      configs/system/baseline_mpk_protocol.json configs/system/baseline_pytorch.json \
      configs/system/baseline_vllm.json configs/system/baseline_sglang.json configs/workloads/burstgpt_qwen.json
    "$ROOT/scripts/analysis/analyze_experiment.sh" "$ROOT"/experiments/Qwen3-*_"${LIMO_DATE:-$(date +%m%d%y)}"
    ;;
  week2)  # emit + build on the login node (no GPU charge), then one short GPU allocation, then analysis
    (source "$ROOT/scripts/setup/env.sh" && { [[ -d "$SCRATCH/limo/hf_cache/hub" ]] && export HF_HOME="$SCRATCH/limo/hf_cache" || true; } \
      && python "$ROOT/scripts/experiments/run_config.py" "$ROOT/configs/workloads/week2_memory.json" \
           --phase emit --models Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B \
      && python "$ROOT/scripts/experiments/run_config.py" "$ROOT/configs/workloads/week2_memory.json" \
           --phase build --models Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B --jobs 3)
    "$ROOT/scripts/experiments/week2_session.sh" 00:40:00
    "$ROOT/scripts/analysis/analyze_experiment.sh" "$ROOT"/experiments/Qwen3-*_"$(date +%m%d%y)"
    ;;
  analyze)
    shift
    "$ROOT/scripts/analysis/analyze_experiment.sh" "$@"
    ;;
  *)
    sed -n '3,10p' "$0"; exit 1 ;;
esac
