#!/bin/bash
# Week-2 GPU runs (configs/workloads/week2_memory.json) in ONE interactive 1-GPU allocation, arranged so the GPU
# is never idle waiting for nvcc. Requires: Perlmutter, SLURM account m4999 (LIMO_ACCOUNT), the env from
# scripts/setup, mirage/ at the team fork's limo branch, and a login-node pass first (no GPU charge):
#     python scripts/experiments/run_config.py <config> --phase emit  --models Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B
#     python scripts/experiments/run_config.py <config> --phase build --models Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B
# (the login node's A100 has the same 108 SMs and compute capability 8.0, so the emitted graphs are identical;
# Qwen3-8B does not fit next to other users there, so it is emitted here).
# Usage: scripts/experiments/week2_session.sh [walltime HH:MM:SS, default 00:40:00]
# Inside the allocation:
#   1. sanity: Qwen3-0.6B w2_r1 from its prebuilt kernel; stop the session unless it generated exactly 64 tokens;
#   2. emit the Qwen3-8B graphs, then build them in the background (CPU) while
#   3. every Qwen3-0.6B and Qwen3-1.7B run uses the GPU from its prebuilt kernel;
#   4. the Qwen3-8B runs.
# Each run has a 300 s limit (config timeout_s); SLURM bills the elapsed time, not the walltime asked for.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WALL="${1:-00:40:00}"
CFG=configs/workloads/week2_memory.json
DATE="${LIMO_DATE:-$(date +%m%d%y)}"
BIG="Qwen/Qwen3-8B"
RC="python scripts/experiments/run_config.py $CFG --date $DATE"
REST=$(python3 -c "import json; print(' '.join(r['name'] for r in json.load(open('$ROOT/$CFG'))['runs'] if r['name'] != 'w2_r1'))")
INNER="set -euo pipefail
source scripts/setup/env.sh
[[ -d \$SCRATCH/limo/hf_cache/hub ]] && export HF_HOME=\$SCRATCH/limo/hf_cache  # optional staged copy: loads faster than CFS
t0=\$(date +%s)
$RC --phase run --only w2_r1 --models Qwen/Qwen3-0.6B
python - <<'EOF'
import json, sys
d = json.load(open('experiments/Qwen3-0.6B_$DATE/tables/w2_r1/output.json'))
ok = d.get('generate_length') == 64
print('sanity: generate_length =', d.get('generate_length'), 'OK' if ok else 'FAILED, stopping')
sys.exit(0 if ok else 1)
EOF
$RC --phase emit --models $BIG
$RC --phase build --models $BIG --jobs 3 > experiments/build_8b_$DATE.log 2>&1 &
build=\$!
$RC --phase run --models Qwen/Qwen3-0.6B --only $REST
$RC --phase run --models Qwen/Qwen3-1.7B
wait \$build; cat experiments/build_8b_$DATE.log
$RC --phase run --models $BIG
echo \"session GPU time: \$(( \$(date +%s) - t0 )) s\""
cd "$ROOT"
salloc -A "${LIMO_ACCOUNT:-m4999}" -C "gpu&hbm40g" -q "${LIMO_QOS:-shared_interactive}" \
  -N 1 -G 1 -c 32 -t "$WALL" --job-name=limo-w2 \
  srun bash -c "cd $ROOT && $INNER"
