"""Per-task-type duration table from an exported profiler CSV (export_profiler_trace.py).

Requires: Python 3.8+, no GPU. Usage:
    python profile_task_stats.py <trace.csv> <out_dir>
Writes <out_dir>/profile_task_stats.csv (one row per task type) and profile_summary.json
(time span, number of complete task events, number of task-graph steps seen). Timestamps are %globaltimer_lo (ns, wraps at ~4.3 s).
"""
import argparse
import collections
import csv
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_csv")
    ap.add_argument("out_dir")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rows = list(csv.DictReader(open(args.trace_csv)))
    agg = collections.defaultdict(lambda: [0, 0, None, 0])  # count, total ns, min, max
    for r in rows:
        d = int(r["duration_ns"])
        a = agg[r["task_type_name"]]
        a[0] += 1
        a[1] += d
        a[2] = d if a[2] is None else min(a[2], d)
        a[3] = max(a[3], d)
    with open(os.path.join(args.out_dir, "profile_task_stats.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_type", "count", "total_us", "mean_us", "min_us", "max_us"])
        for k, (n, tot, lo, hi) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
            w.writerow([k, n, round(tot / 1e3, 1), round(tot / n / 1e3, 3), round(lo / 1e3, 3), round(hi / 1e3, 3)])

    begins = [int(r["begin_ts"]) for r in rows]
    ends = [int(r["end_ts"]) for r in rows]
    summary = {
        "paired_events": len(rows),
        "span_ms": round((max(ends) - min(begins)) / 1e6, 3),
        "steps": agg["TASK_ARGMAX_REDUCE"][0],  # one argmax reduce per task-graph step
        "tasks_by_type": {k: v[0] for k, v in agg.items()},
    }
    json.dump(summary, open(os.path.join(args.out_dir, "profile_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
