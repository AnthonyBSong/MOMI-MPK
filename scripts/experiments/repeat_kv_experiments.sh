#!/usr/bin/env bash
set -euo pipefail

cd "$HOME" 2>/dev/null || true
cd /pscratch/sd/s/scs338/Limo-sophie

source scripts/setup/env.sh

RESULTS="experiments/kv_optimization/repeated"
mkdir -p "$RESULTS"

# Page size, number of pages, experiment name
CONFIGS=(
  "4096 16 baseline_16x4096"
  "4096 1  pool_1x4096"
  "256  1  page_1x256"
  "128  2  page_2x128"
)

REPEATS=5

for config in "${CONFIGS[@]}"; do
  read -r PAGE_SIZE NUM_PAGES NAME <<< "$config"

  for i in $(seq 1 "$REPEATS"); do
    RUN_DIR="$RESULTS/$NAME/run_$i"
    mkdir -p "$RUN_DIR"

    echo "========================================"
    echo "Running $NAME - repetition $i/$REPEATS"
    echo "========================================"

    srun -n 1 --gpus=1 \
      python scripts/experiments/qwen3_driver.py \
        --model Qwen/Qwen3-0.6B \
        --use-mirage \
        --ignore-eos \
        --max-num-batched-tokens 8 \
        --max-seq-length 167 \
        --max-num-batched-requests 1 \
        --max-new-tokens 128 \
        --page-size "$PAGE_SIZE" \
        --max-num-pages "$NUM_PAGES" \
        --memory-log "$RUN_DIR/memory.json" \
        --save-tokens "$RUN_DIR/output.json" \
        > "$RUN_DIR/run.log" 2>&1

    echo "Completed $NAME run $i"
    grep "per-token latency" "$RUN_DIR/run.log" || true
  done
done

echo "All experiments completed."