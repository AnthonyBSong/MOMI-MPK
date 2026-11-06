"""Collect every run of one experiment folder into a summary table.

Requires: Python 3.8+, no GPU. Usage:
    python summarize_runs.py <experiments/<model>_<MMDDYY>> <out_dir>
Reads tables/<run>/{run.json, metrics.json, output.json, tgraph_summary.json, profile_summary.json}
and memory/memory_summary.json (falling back to memory_summary.json for older outputs);
writes <out_dir>/summary.csv and prints it as a Markdown table.
"""
import argparse
import csv
import json
import os


def load(path):
    try:
        return json.load(open(path))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def flag(cmd, name):
    parts = cmd.split()
    return parts[parts.index(name) + 1] if name in parts else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    ap.add_argument("out_dir")
    args = ap.parse_args()
    tables = os.path.join(args.exp_dir, "tables")
    rows = []
    for run in sorted(os.listdir(tables)):
        d = os.path.join(tables, run)
        if not os.path.isdir(d):
            continue
        rj = load(os.path.join(d, "run.json"))
        if not rj:
            continue
        m, o = load(os.path.join(d, "metrics.json")), load(os.path.join(d, "output.json"))
        tg, pr = load(os.path.join(d, "tgraph_summary.json")), load(os.path.join(d, "profile_summary.json"))
        cmd = rj["command"]
        row = {
            "run": run, "exit": rj["exit_code"], "gpu": rj.get("gpu"),
            # mpk_demo runs: MPK or the demo's PyTorch path ("torch", week 1); other systems: system and mode.
            "mode": "mpk" if "--use-mirage" in cmd else "torch" if rj.get("system", "mpk_demo") == "mpk_demo"
            else " ".join(x for x in (rj["system"], m.get("mode") or "") if x),
            "tokens_per_step": flag(cmd, "--max-num-batched-tokens"), "max_seq_len": flag(cmd, "--max-seq-length"),
            "split_kv": "--split-kv-cache" in cmd, "profiling": "--profiling" in cmd,
        }
        if o and "latency_ms_per_token" in o:
            timed_ms = o["latency_ms_per_token"] * (o["prompt_length"] + o["generate_length"])
            row.update(prompt_len=o["prompt_length"], gen_len=o["generate_length"],
                       timed_region_ms=round(timed_ms, 1),
                       ms_per_gen_token=round(timed_ms / o["generate_length"], 3) if o["generate_length"] > 0 else "")
        if m and "device_used_after_run_gib" in m:  # MPK demo runs; baselines and replays have their own tables
            row.update(wall_s=m["wall_time_s"], device_used_gib=m["device_used_after_run_gib"],
                       torch_alloc_end_gib=m["torch_allocated_end_gib"],
                       torch_peak_alloc_gib=m["torch_max_allocated_gib"],
                       torch_reserved_gib=m["torch_max_reserved_gib"], param_gib=m.get("model_param_gib"))
        if tg:
            cat = tg["cudaMalloc_by_category_mib"]
            row.update(tasks=tg["num_tasks"], events=tg["num_events"],
                       cudamalloc_gib=tg["cudaMalloc_total_gib"],
                       intermediate_mib=cat.get("intermediate"), shuffled_mib=cat.get("shuffled_weight_copy"),
                       argmax_in_mib=tg["intermediate_buffers_mib"].get("argmax_in"),
                       split_kv_scratch_mib=tg["split_kv_scratch"]["mib"],
                       split_kv_used=tg["split_kv_scratch"]["used"],
                       dead_buffers=" ".join(tg["dead_buffers"]),
                       ag_layers=tg.get("annotated_graph", {}).get("layers", ""),
                       ag_edges=tg.get("annotated_graph", {}).get("edges", ""))
        memory = load(os.path.join(d, "memory", "memory_summary.json")) or load(os.path.join(d, "memory_summary.json"))
        row.update(memory_analysis_status=memory.get("status", "unavailable"),
                   memory_analysis_kind=memory.get("analysis_kind", ""),
                   intermediate_allocation_bytes=memory.get("total_intermediate_allocation_bytes", ""),
                   eligible_allocation_bytes=memory.get("eligible_allocation_bytes", ""),
                   asap_peak_live_bytes=memory.get("asap_peak_live_bytes", ""),
                   greedy_pool_bytes=memory.get("greedy_pool_bytes", ""),
                   memory_analysis_reason=memory.get("reason", ""))
        if pr:
            row.update(prof_steps=pr["steps"], prof_span_ms=pr["span_ms"],
                       prof_paired_events=pr["paired_events"])
        rows.append(row)

    cols = list(dict.fromkeys(k for r in rows for k in r))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")


if __name__ == "__main__":
    main()
