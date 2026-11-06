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
  # Week 2: task-graph parser and static bound (limo/tgraph.py, limo/lifetimes.py); skip runs already current.
  for tg in "$exp"/tgraphs/*/; do
    run=$(basename "$tg"); t="$exp/tables/$run"
    [[ -f "$tg/task_graph_rank0.json" ]] || continue
    [[ "$t/lifetimes_summary.json" -nt "$tg/task_graph_rank0.json" ]] && continue
    CHECK=()
    [[ -f "$t/tgraph_summary.json" ]] && CHECK=(--check "$t/tgraph_summary.json")
    (cd "$ROOT" && python -m limo.tgraph "$tg" --out "$t" "${CHECK[@]}" > /dev/null \
       && python -m limo.lifetimes "$tg" --out "$t" > /dev/null) && echo "bound    $run" || echo "bound    $run FAILED"
  done
  for raw in "$exp"/traces/*/profiler_raw.pt; do
    [[ -f "$raw" ]] || continue
    run=$(basename "$(dirname "$raw")")
    stem="$(dirname "$raw")/$(basename "$exp" | cut -d_ -f1)"
    [[ "$stem.csv" -nt "$raw" ]] || python "$A/export_profiler_trace.py" "$raw" "$stem"  # slow: skip if current
    python "$A/profile_task_stats.py" "$stem.csv" "$exp/tables/$run" > /dev/null
    echo "profile  $run"
  done
  # Week 2: whole-run profiles (driver --profiler-out) and KV page logs, per run (limo/trace.py).
  for t in "$exp"/tables/*/; do
    run=$(basename "$t")
    [[ -f "$exp/traces/$run/profiler_full.pt" || -f "$t/kv_events.csv" ]] || continue
    [[ -f "$t/run.json" ]] || continue
    (cd "$ROOT" && python -m limo.trace run "$t" > /dev/null) && echo "trace    $run"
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
done
