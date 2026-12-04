#!/bin/bash
# MPK with and without --mem-opt against the PyTorch baselines, in ONE interactive 1-GPU allocation.
# Usage: scripts/experiments/mem_opt_bench_session.sh [walltime HH:MM:SS, default 02:00:00]
# Requires: Perlmutter, SLURM account m4999 (LIMO_ACCOUNT), the env from scripts/setup, mirage/ built at the
# fork's final-submission branch. Results: experiments/<model>_<MMDDYY>/tables/<run>/ and
# experiments/mem_opt_bench_<MMDDYY>.log (emit, build and run times).
# Per model: emit every MPK kernel, build them in parallel with the GPU idle (so no build shares the CPU
# with a timed run), then run each kernel REPEATS times (default 3; tables/<run>/repeats/ keeps every
# repeat) and the PyTorch ladder (eager, CUDA graph, fusion + CUDA graph). Qwen3-0.6B also runs
# configs/workloads/mem_opt.json: one optimization at a time and the BurstGPT typical window.
# MORE=1 adds repeats to a finished session instead: no emit, build or PyTorch runs, only the MPK protocol
# kernels again, numbered after the repeats already there (the short runs vary by several ms on a shared node).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WALL="${1:-02:00:00}"
DATE="${LIMO_DATE:-$(date +%m%d%y)}"
MODELS="${LIMO_MODELS:-Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-8B}"
REPEATS="${REPEATS:-3}"
MORE="${MORE:-0}"
INNER="set -uo pipefail
source scripts/setup/env.sh
[[ -d \$SCRATCH/limo/hf_cache/hub ]] && export HF_HOME=\$SCRATCH/limo/hf_cache  # staged copy: loads faster than CFS
t0=\$(date +%s)
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
mpk_runs() {  # config, model: emit, build, then REPEATS runs of every kernel
  local cfg=\$1 model=\$2 tag=\${2##*/} rc=\"python scripts/experiments/run_config.py \$1 --date $DATE --models \$2\"
  if [[ $MORE != 1 ]]; then
    \$rc --phase emit
    \$rc --phase build --jobs 12
  fi
  for name in \$(python -c \"import json; print(' '.join(r['name'] for r in json.load(open('\$cfg'))['runs']))\"); do
    t=experiments/\${tag}_$DATE/tables/\$name
    mkdir -p \$t/repeats
    n=\$(ls \$t/repeats | grep -c '^output_r')
    for i in \$(seq \$((n + 1)) \$((n + $REPEATS))); do
      \$rc --phase run --only \$name
      for f in output metrics memory_phases run; do [[ -f \$t/\$f.json ]] && cp \$t/\$f.json \$t/repeats/\${f}_r\$i.json; done
    done
  done
}
for model in $MODELS; do
  mpk_runs configs/workloads/mem_opt_bench.json \$model
  [[ $MORE == 1 ]] && continue
  python scripts/experiments/run_config.py configs/system/baseline_pytorch.json --date $DATE --models \$model \
    --only pt_eager pt_cudagraph pt_fusion_cudagraph
  [[ \$model == Qwen/Qwen3-0.6B ]] && mpk_runs configs/workloads/mem_opt.json \$model
  echo \"=== \$model done at \$(( \$(date +%s) - t0 )) s\"
done
echo \"session GPU time: \$(( \$(date +%s) - t0 )) s\""
cd "$ROOT"
salloc -A "${LIMO_ACCOUNT:-m4999}" -C "gpu&hbm40g" -q "${LIMO_QOS:-shared_interactive}" \
  -N 1 -G 1 -c 32 -t "$WALL" --job-name=limo-memopt \
  srun bash -c "cd $ROOT && $INNER" 2>&1 | tee -a "experiments/mem_opt_bench_$DATE.log"
