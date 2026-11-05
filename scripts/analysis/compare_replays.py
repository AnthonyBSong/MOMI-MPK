"""Compare BurstGPT replays and KV policy simulations, and check the simulator against MPK's KV page log.

Requires: Python 3.8+, no GPU. Usage:
    python compare_replays.py <experiments/<model>_<MMDDYY>> <out_dir>
Reads tables/<run>/{metrics.json, requests.csv, kv_timeline.csv} of every replay run (configs/workloads/
burstgpt_qwen.json) and writes <out_dir>/replay_comparison.csv, one row per run:
max_running (concurrent requests allowed), requests, dropped, completed, makespan_s, output_tokens_per_s, ttft p50/p95, tpot p50/p95, live and allocated
KV tokens (mean and peak while any request holds KV), KV granularity and pool, peak_pool_use_pct, and
unused_in_allocated_pct (share of allocated KV slots holding no token, averaged over time).
For every tables/mpk_kvlog*/kv_events.csv (real MPK) with a tables/sim_<run>/ twin (the simulator on the same
requests), also writes <out_dir>/kvlog_validation<suffix>.json (mpk_kvlog_r1 -> kvlog_validation_r1.json):
steps, pages allocated per request, the step at which each request's pages are freed, and the peak number of
pages held at once, real versus simulated.
"""
import argparse
import collections
import csv
import json
import os


def load(path):
    try:
        return json.load(open(path))
    except (OSError, json.JSONDecodeError):  # missing, or a plain file such as tables/summary.csv
        return {}


def kv_log_facts(path):
    """KV page events from MPK: type 1 alloc, 2 free, 3 step boundary, 4 request moved from batch slot
    `request_slot` to slot `page` (MPK compacts the batch when an earlier request finishes). Requests are
    numbered in the order they first get a page, which is their order in the sample."""
    steps, held, peak = 0, set(), 0
    slot_req, finished_slots, next_req = {}, set(), 0
    allocs = collections.Counter()
    freed_at = {}
    for e in csv.DictReader(open(path)):
        t, slot, page = int(e["type"]), int(e["request_slot"]), int(e["page"])
        if t == 3:
            steps += 1
        elif t == 1:
            if slot not in slot_req or slot in finished_slots:
                slot_req[slot], next_req = next_req, next_req + 1
                finished_slots.discard(slot)
            allocs[slot_req[slot]] += 1
            held.add(page)
            peak = max(peak, len(held))
        elif t == 2:
            held.discard(page)
            if slot in slot_req:
                freed_at.setdefault(slot_req[slot], steps)
                finished_slots.add(slot)
        elif t == 4:
            slot_req[page] = slot_req.pop(slot)
            finished_slots.discard(page)
    return {"steps": steps, "pages_per_request": dict(sorted(allocs.items())),
            "freed_at_step": dict(sorted(freed_at.items())), "peak_pages_held": peak}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    ap.add_argument("out_dir")
    args = ap.parse_args()
    t = os.path.join(args.exp_dir, "tables")
    rows = []
    for run in sorted(os.listdir(t)) if os.path.isdir(t) else []:
        m = load(os.path.join(t, run, "metrics.json"))
        r = m.get("replay")
        if not r or "completed" not in r:
            continue
        mem = m.get("memory", {})
        rows.append({
            "run": run, "system": m["system"], "sample": os.path.basename(r["sample"]),
            "max_running": r.get("max_running", m.get("simulator", {}).get("max_running")),
            "requests": r["requests"], "dropped": r["dropped"], "completed": r["completed"],
            "makespan_s": r["makespan_s"], "output_tokens_per_s": r["output_tokens_per_s"],
            "ttft_p50_ms": r["ttft_ms"]["p50"], "ttft_p95_ms": r["ttft_ms"]["p95"],
            "tpot_p50_ms": r.get("tpot_ms", {}).get("p50"), "tpot_p95_ms": r.get("tpot_ms", {}).get("p95"),
            "live_kv_mean": r["live_kv_tokens"]["mean"], "live_kv_peak": r["live_kv_tokens"]["peak"],
            "allocated_kv_mean": r["allocated_kv_tokens"]["mean"], "allocated_kv_peak": r["allocated_kv_tokens"]["peak"],
            "kv_granularity_tokens": mem.get("kv_granularity_tokens"), "kv_pool_tokens": r["kv_pool_tokens"],
            "kv_bytes_per_token": mem.get("kv_bytes_per_token"),
            "peak_pool_use_pct": r["peak_pool_use_pct"], "unused_in_allocated_pct": r["mean_unused_in_allocated_pct"],
            "simulated": m["system"].startswith("simulate"),
        })
    os.makedirs(args.out_dir, exist_ok=True)
    if rows:
        cols = list(rows[0])
        with open(os.path.join(args.out_dir, "replay_comparison.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
        for r in rows:
            print("| " + " | ".join("" if r[c] is None else str(r[c]) for c in cols) + " |")

    # Each real MPK run with its KV page log (mpk_kvlog, mpk_kvlog_r1, ...) against its simulated twin (sim_<run>).
    for run in sorted(os.listdir(t)) if os.path.isdir(t) else []:
        log = os.path.join(t, run, "kv_events.csv")
        sim = os.path.join(t, "sim_" + run)
        if not run.startswith("mpk_kvlog") or not os.path.exists(log) or \
                not os.path.exists(os.path.join(sim, "requests.csv")):
            continue
        real = kv_log_facts(log)
        sm = load(os.path.join(sim, "metrics.json"))
        sreq = list(csv.DictReader(open(os.path.join(sim, "requests.csv"))))
        gran = sm["memory"]["kv_granularity_tokens"]
        simulated = {"steps": sm["simulator"]["sim_steps"],
                     "pages_per_request": {i: -(-(int(q["prompt_tokens"]) + int(q["response_tokens"])) // gran)
                                           for i, q in enumerate(sreq)},
                     "finish_step": {i: int(q["finish_step"]) for i, q in enumerate(sreq)},
                     "peak_pages_held": -(-sm["replay"]["allocated_kv_tokens"]["peak"] // gran)}
        report = {"real_mpk": real, "simulated": simulated,
                  "note": "MPK frees a request's pages when it prepares the step after the request finished, so a "
                          "real free step one higher than the simulated finish step is a match"}
        with open(os.path.join(args.out_dir, "kvlog_validation" + run[len("mpk_kvlog"):] + ".json"), "w") as f:
            json.dump(report, f, indent=2)
        print(run, json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
