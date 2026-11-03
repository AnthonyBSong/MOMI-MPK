#!/bin/bash
# Limo entry point for Perlmutter. Calls only; script bodies live in scripts/.
# Usage: ./project.sh setup            one-time machine setup (login node, no GPU)
#        ./project.sh week1            week-1 GPU runs (1 A100-40GB, ~25 min) + analysis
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
  analyze)
    shift
    "$ROOT/scripts/analysis/analyze_experiment.sh" "$@"
    ;;
  *)
    sed -n '3,6p' "$0"; exit 1 ;;
esac
