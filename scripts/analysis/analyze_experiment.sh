#!/bin/bash
# CPU analysis; Python >=3.8, optional MPK/Torch only for raw profiler export.
# Usage: analyze_experiment.sh [--memory-only] [--raw-root DIR] [--mirage-root DIR] <exp...>
# --raw-root contains the source <model>_<date> directories; outputs go to <exp...>.
# LIMO_PYTHON may select a CPU interpreter without sourcing the Perlmutter GPU environment.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MEMORY_ONLY=0
RAW_ROOT=""
MIRAGE_SOURCE="${LIMO_MIRAGE_ROOT:-$ROOT/mirage}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --memory-only) MEMORY_ONLY=1; shift ;;
    --raw-root) RAW_ROOT="$2"; shift 2 ;;
    --mirage-root) MIRAGE_SOURCE="$2"; shift 2 ;;
    --*) echo "Unknown option: $1" >&2; exit 2 ;;
    *) break ;;
  esac
done
[[ $# -gt 0 ]] || { echo "Pass at least one output experiment directory" >&2; exit 2; }
if [[ "$MEMORY_ONLY" == 0 ]]; then
  source "$ROOT/scripts/setup/env.sh"
fi
PYTHON_BIN="${LIMO_PYTHON:-python}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
A="$ROOT/scripts/analysis"
for exp in "$@"; do
  mkdir -p "$exp"
  exp="$(cd "$exp" && pwd)"
  raw_exp="$exp"
  [[ -z "$RAW_ROOT" ]] || raw_exp="$RAW_ROOT/$(basename "$exp")"
  if [[ "$MEMORY_ONLY" == 1 ]]; then
    "$PYTHON_BIN" -m limo.batch "$raw_exp" "$exp" --mirage-root "$MIRAGE_SOURCE"
  else
    GUIDS=()
    [[ ! -f "$raw_exp/tables/mpk_8tok_guids/tensor_guids.json" ]] || GUIDS=(--guid-map "$raw_exp/tables/mpk_8tok_guids/tensor_guids.json")
    for tg in "$raw_exp"/tgraphs/*/; do
      [[ -f "$tg/task_graph_rank0.json" ]] || continue
      run=$(basename "$tg")
      # Read an existing annotation dump, or parse the run log WITHOUT copying it into raw inputs.
      LOG=()
      [[ ! -f "$raw_exp/traces/$run/run.log" ]] || LOG=(--run-log "$raw_exp/traces/$run/run.log")
      "$PYTHON_BIN" "$A/analyze_task_graph.py" "$tg" "$exp/tables/$run" "${GUIDS[@]}" "${LOG[@]}" --no-copy-annotations > /dev/null
      echo "tgraph   $run"
      CHECK=()
      [[ ! -f "$exp/tables/$run/tgraph_summary.json" ]] || CHECK=(--check "$exp/tables/$run/tgraph_summary.json")
      (cd "$ROOT" && "$PYTHON_BIN" -m limo.tgraph "$tg" --out "$exp/tables/$run" "${CHECK[@]}" > /dev/null \
         && "$PYTHON_BIN" -m limo.lifetimes "$tg" --out "$exp/tables/$run" > /dev/null) \
        && echo "bound    $run" || echo "bound    $run FAILED"
    done
    "$PYTHON_BIN" -m limo.batch "$raw_exp" "$exp" --mirage-root "$MIRAGE_SOURCE"
    for raw in "$raw_exp"/traces/*/profiler_raw.pt; do
      [[ -f "$raw" ]] || continue
      run=$(basename "$(dirname "$raw")")
      # Keep regenerated traces in the OUTPUT experiment, including when raw inputs are shared.
      mkdir -p "$exp/traces/$run"
      stem="$exp/traces/$run/$(basename "$exp" | cut -d_ -f1)"
      [[ "$stem.csv" -nt "$raw" ]] || "$PYTHON_BIN" "$A/export_profiler_trace.py" "$raw" "$stem"
      "$PYTHON_BIN" "$A/profile_task_stats.py" "$stem.csv" "$exp/tables/$run" > /dev/null
      echo "profile  $run"
    done
    # Whole-run profiles and KV logs use the original report table formats.
    for t in "$exp"/tables/*/; do
      run=$(basename "$t")
      [[ -f "$exp/traces/$run/profiler_full.pt" || -f "$t/kv_events.csv" ]] || continue
      [[ -f "$t/run.json" ]] || continue
      (cd "$ROOT" && "$PYTHON_BIN" -m limo.trace run "$t" > /dev/null) && echo "trace    $run"
    done
  fi
  "$PYTHON_BIN" "$A/summarize_runs.py" "$exp" "$exp/tables"
  if [[ "$MEMORY_ONLY" == 0 ]]; then
    # Serving-system baselines, when present.
    if compgen -G "$exp/tables/pt_*" > /dev/null || compgen -G "$exp/tables/vllm_*" > /dev/null \
       || compgen -G "$exp/tables/mpk_proto_*" > /dev/null; then
      "$PYTHON_BIN" "$A/compare_baselines.py" "$exp" "$exp/tables" > /dev/null && echo "compare  baseline_comparison.csv"
    fi
    # BurstGPT replays and KV policy simulations, when present.
    if compgen -G "$exp/tables/sim_*" > /dev/null || compgen -G "$exp/tables/replay_*" > /dev/null; then
      "$PYTHON_BIN" "$A/compare_replays.py" "$exp" "$exp/tables" > /dev/null && echo "compare  replay_comparison.csv"
    fi
  fi
done
