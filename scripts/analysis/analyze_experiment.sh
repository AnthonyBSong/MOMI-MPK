#!/bin/bash
# Run all week-1 analysis for one experiment folder (CPU only; login node is fine).
# Usage: scripts/analysis/analyze_experiment.sh experiments/<model>_<MMDDYY> [...]
# Requires: env from scripts/setup/env.sh (export_profiler_trace.py imports mirage).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/setup/env.sh"
A="$ROOT/scripts/analysis"
for exp in "$@"; do
  exp="$(cd "$exp" && pwd)"
  # MPK's guid -> name map; guids are identical across runs of a model (configs/system/tensor_guids.json)
  GUIDS=()
  [[ -f "$exp/tables/mpk_8tok_guids/tensor_guids.json" ]] && GUIDS=(--guid-map "$exp/tables/mpk_8tok_guids/tensor_guids.json")
  for tg in "$exp"/tgraphs/*/; do
    run=$(basename "$tg")
    [[ -f "$tg/task_graph_rank0.json" ]] || continue
    LOG=()
    [[ -f "$exp/traces/$run/run.log" ]] && LOG=(--run-log "$exp/traces/$run/run.log")
    python "$A/analyze_task_graph.py" "$tg" "$exp/tables/$run" "${LOG[@]}" "${GUIDS[@]}" > /dev/null
    echo "tgraph   $run"
  done
  for raw in "$exp"/traces/*/profiler_raw.pt; do
    [[ -f "$raw" ]] || continue
    run=$(basename "$(dirname "$raw")")
    stem="$(dirname "$raw")/$(basename "$exp" | cut -d_ -f1)"
    [[ "$stem.csv" -nt "$raw" ]] || python "$A/export_profiler_trace.py" "$raw" "$stem"  # slow: skip if current
    python "$A/profile_task_stats.py" "$stem.csv" "$exp/tables/$run" > /dev/null
    echo "profile  $run"
  done
  python "$A/summarize_runs.py" "$exp" "$exp/tables"
  # Serving-system baselines (configs/system/baseline_*.json), if this experiment folder has any.
  if compgen -G "$exp/tables/pt_*" > /dev/null || compgen -G "$exp/tables/vllm_*" > /dev/null \
     || compgen -G "$exp/tables/mpk_proto_*" > /dev/null; then
    python "$A/compare_baselines.py" "$exp" "$exp/tables" > /dev/null && echo "compare  baseline_comparison.csv"
  fi
  # BurstGPT replays and KV policy simulations (configs/workloads/burstgpt_qwen.json), if any.
  if compgen -G "$exp/tables/sim_*" > /dev/null || compgen -G "$exp/tables/replay_*" > /dev/null; then
    python "$A/compare_replays.py" "$exp" "$exp/tables" > /dev/null && echo "compare  replay_comparison.csv"
  fi
  # Batched MPK (configs/system/mpk_batch_fix.json) next to the protocol runs: time per step with 1 and 8
  # requests, and which output-layer columns explain MPK's tokens (PyTorch on the CPU, a few minutes).
  if [[ -f "$exp/tables/fix_b8_128tok/output.json" && -f "$exp/tables/mpk_proto_128tok/output.json" ]]; then
    [[ -f "$exp/tables/baseline_comparison.csv" ]] && python "$A/mpk_step_time.py" "$exp" > /dev/null \
      && echo "steps    mpk_step_time.csv"
    [[ -f "$exp/tables/pt_eager/output.json" ]] && CUDA_VISIBLE_DEVICES= python "$A/check_output_layer.py" "$exp" \
      > /dev/null && echo "check    output_layer_check"
  fi
  # Output-layer probes (configs/system/mpk_output_layer_probe.json): every run that saved its output layer.
  DUMPS=()
  for d in "$exp"/traces/*/output_layer_dump.pt; do [[ -f "$d" ]] && DUMPS+=("$(basename "$(dirname "$d")")"); done
  if (( ${#DUMPS[@]} )); then
    BASE=()
    [[ -f "$exp/traces/probe_stock_b8/output_layer_dump.pt" ]] && BASE=(--baseline probe_stock_b8)
    CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 python "$A/check_output_layer_dump.py" "$exp" "${DUMPS[@]}" "${BASE[@]}" \
      | grep VERDICT
  fi
done
