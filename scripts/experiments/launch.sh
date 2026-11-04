#!/bin/bash
# Run one or more experiment configs in a single 1-GPU allocation on Perlmutter.
# Usage: scripts/experiments/launch.sh <walltime HH:MM:SS> <config.json> [config.json ...]
# Requires: SLURM account with GPU hours (LIMO_ACCOUNT, default m4999), env from scripts/setup.
# Pins an A100-40GB node (hbm40g); shared_interactive without it may give an 80 GB node.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WALL="$1"; shift
CMDS=""
for c in "$@"; do CMDS+="python $ROOT/scripts/experiments/run_config.py $c; "; done
salloc -A "${LIMO_ACCOUNT:-m4999}" -C "gpu&hbm40g" -q "${LIMO_QOS:-shared_interactive}" \
  -N 1 -G 1 -c 32 -t "$WALL" --job-name=limo \
  srun bash -c "source $ROOT/scripts/setup/env.sh && cd $ROOT && $CMDS"
