#!/bin/bash
# Create the Python environments for the vLLM and SGLang baselines (idempotent).
# Usage: scripts/setup/create_baseline_envs.sh [vllm] [sglang]     (default: both)
# Requires: Perlmutter login node, module conda, internet access. ~10 min and ~10 GB each, no GPU.
# Each system pins its own torch build (CUDA 13), so it gets its own env, separate from the MPK env.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
for sys in "${@:-vllm sglang}"; do
  for s in $sys; do
    var="LIMO_ENV_${s^^}"; env_dir="${!var}"
    if [[ -x "$env_dir/bin/python" ]] && "$env_dir/bin/python" -c "import $s" 2>/dev/null; then
      echo "env exists: $env_dir"; continue
    fi
    set +u
    [[ -x "$env_dir/bin/python" ]] || conda create -y -q -p "$env_dir" python=3.12
    set -u
    "$env_dir/bin/pip" install -q -r "$LIMO_ROOT/scripts/setup/requirements-$s-lock.txt"
    "$env_dir/bin/python" -c "import $s; print('$s', $s.__version__)"
  done
done
