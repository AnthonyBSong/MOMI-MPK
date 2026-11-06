"""Buffer lifetimes and the static bound: sum of cudaMalloc | peak live | pooled (week2.md 2.2, PLANNING 3.1/3.6).

Requires: Python 3.8+, numpy; no GPU, no torch/mirage import. Usage:
    python -m limo.lifetimes <tgraph_dir> --out <tables_dir>            # one run -> lifetimes.csv, lifetimes_summary.json
    python -m limo.lifetimes --table <out.csv> <lifetimes_summary.json>...  # many runs -> one table

Values come from limo.tgraph (one per tensor version). Interval = ASAP level of the first writer to the last
writer or reader. Peak live = max over ASAP levels of the bytes of live values. Pooled = greedy first fit by
size (Pisarchyk & Lee), 256 B alignment, where two items may share bytes only if every access of one reaches
every access of the other in the task DAG (Lamprou et al.; reachability bitsets from limo.tgraph), never from
the level order alone. Two granularities:
  * pooled_value_bytes: each value placed separately (needs per-version addresses, the lower bound for a planner);
  * pooled_buffer_bytes: each MPK buffer placed whole, the plan a cudaMalloc rewrite can apply (PLANNING 3.6).
Only used MPK intermediates are pooled; weights, KV cache, rotary tables, token io (torch tensors), shuffled
weight copies and dead buffers are listed separately. Runtime metadata and the profiler buffer are allocated by
the runtime, not in test_rank0.cu, and never appear in the task graph.
"""
import argparse
import collections
import csv
import json
import os
import re

from limo.tgraph import TaskGraph, classify

ALIGN = 256


def align(n, a=ALIGN):
    return (n + a - 1) // a * a


class Item:
    """Something to place in the pool: a value or a whole buffer, with its accesses and level interval."""

    def __init__(self, name, size, tasks, g):
        self.name, self.size, self.tasks = name, size, sorted(set(tasks))
        self.lo = min(g.level[t] for t in self.tasks)
        self.hi = max(g.level[t] for t in self.tasks)
        self.mask = sum(1 << t for t in self.tasks)
        self.common = g.common_desc(self.tasks)  # tasks reached by every access
        self.offset = None

    def before(self, other):
        return self.hi < other.lo and other.mask & ~self.common == 0


def may_share(a, b):
    return a.before(b) or b.before(a)


def first_fit(items):
    """Greedy by size: largest first, lowest aligned offset not overlapping any conflicting placed item."""
    placed = []
    for it in sorted(items, key=lambda i: (-i.size, i.lo, i.name)):
        busy = sorted((p.offset, p.offset + p.size) for p in placed if not may_share(it, p))
        off = 0
        for a, b in busy:
            if off + it.size <= a:
                break
            off = max(off, align(b))
        it.offset = off
        placed.append(it)
    return max((i.offset + i.size for i in items), default=0)


def verify(items):
    """Static check of a plan: items whose byte ranges intersect must be ordered in the DAG."""
    bad = [(a.name, b.name) for i, a in enumerate(items) for b in items[i + 1:]
           if a.offset < b.offset + b.size and b.offset < a.offset + a.size and not may_share(a, b)]
    return bad


def analyze(g, vals, run_dir=None):
    used = {x.tensor for t in g.tasks for x in t.inputs + t.outputs}
    pooled_vals = [v for v in vals if classify(v.tensor, g.mallocs, v.tensor in used) == "intermediate"]
    nlev = max(g.level) + 2
    rows, live = [], [0] * nlev
    items = []
    for v in pooled_vals:
        it = Item(f"{v.tensor}#{v.version}", align(v.end - v.start), v.writers + v.readers, g)
        it.value, it.bytes = v, v.nbytes
        items.append(it)
        live[it.lo] += v.nbytes
        live[it.hi + 1] -= v.nbytes
    curve, acc = [], 0
    for x in live[:-1]:
        acc += x
        curve.append(acc)
    peak = max(curve, default=0)
    peak_level = curve.index(peak) if curve else 0
    pooled_value = first_fit(items)
    buffers = collections.defaultdict(list)
    for it in items:
        buffers[it.value.tensor].extend(it.tasks)
    bufs = [Item(n, align(g.mallocs[n]), ts, g) for n, ts in sorted(buffers.items())]
    pooled_buffer = first_fit(bufs)
    bad = verify(items) + verify(bufs)

    accessed = collections.Counter()  # torch tensors have no cudaMalloc size: use the highest byte touched
    for t in g.tasks:
        for x in t.inputs + t.outputs:
            accessed[x.tensor] = max(accessed[x.tensor], x.end)
    excluded = collections.defaultdict(dict)
    for n in sorted(used | set(g.mallocs)):
        c = classify(n, g.mallocs, n in used)
        if c != "intermediate":
            excluded[c][n] = g.mallocs.get(n, accessed[n])
    malloc_inter = {n: s for n, s in g.mallocs.items() if classify(n, g.mallocs, n in used) in ("intermediate", "dead")}
    emb = next((t for t in g.tasks if t.name == "EMBEDDING"), None)
    path = os.path.abspath(run_dir) if run_dir else ""
    m = re.match(r"(.+)_\d{6}$", os.path.basename(os.path.dirname(os.path.dirname(path)))) if path else None
    summary = {
        "model": m.group(1) if m else None,
        "run": os.path.basename(path) if path else None,
        "source": path,
        "T_batched_tokens": emb.outputs[0].dims[0] if emb and emb.outputs else None,
        "num_tasks": len(g.tasks),
        "num_levels": nlev - 1,
        "num_pooled_values": len(items),
        "num_pooled_buffers": len(bufs),
        "sum_cudaMalloc_intermediate_bytes": sum(malloc_inter.values()),
        "sum_cudaMalloc_used_intermediate_bytes": sum(g.mallocs[n] for n in buffers),
        "peak_live_bytes": peak,
        "peak_level": peak_level,
        "live_at_peak": sorted((it.name for it in items if it.lo <= peak_level <= it.hi)),
        "pooled_value_bytes": pooled_value,
        "pooled_buffer_bytes": pooled_buffer,
        "buffer_plan": {b.name: {"pool": 0, "offset": b.offset, "bytes": g.mallocs[b.name]} for b in bufs},
        "plan_verify_conflicts": bad,
        # torch tensors: highest byte touched from the base (no cudaMalloc size); KV views are strided windows
        # into one shared page pool, so their spans overlap and are not summed
        "excluded_bytes": {c: sum(d.values()) for c, d in excluded.items() if c != "kv_cache"},
        "excluded": {c: d for c, d in excluded.items() if c != "weight"},
        "excluded_weight_count": len(excluded.get("weight", {})),
        "live_bytes_by_level": curve,
    }
    for it in items:
        v = it.value
        rows.append([v.tensor, v.version, v.start, v.end, it.bytes, it.size, it.lo, it.hi,
                     len(v.writers), len(v.readers), it.offset, summary["buffer_plan"][v.tensor]["offset"],
                     ";".join(sorted(v.flags))])
    return summary, rows


def write(summary, rows, out):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "lifetimes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tensor", "version", "start", "end", "bytes", "aligned_span", "level_first", "level_last",
                    "num_writers", "num_readers", "value_pool_offset", "buffer_pool_offset", "flags"])
        w.writerows(rows)
    with open(os.path.join(out, "lifetimes_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


TABLE_COLS = ["model", "run", "T_batched_tokens", "sum_cudaMalloc_intermediate_bytes",
              "sum_cudaMalloc_used_intermediate_bytes", "peak_live_bytes", "pooled_value_bytes",
              "pooled_buffer_bytes", "num_tasks", "num_pooled_values", "source"]


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def table(summaries, out_csv):
    rows = [(json.load(open(p)), p) for p in summaries]
    rows.sort(key=lambda r: (r[0]["model"] or "", r[0]["T_batched_tokens"] or 0, r[0]["run"] or ""))
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(TABLE_COLS + [c.replace("_bytes", "_mib") for c in TABLE_COLS if c.endswith("_bytes")]
                   + ["summary"])
        for s, p in rows:
            w.writerow([s[c] for c in TABLE_COLS] + [round(s[c] / 2**20, 3) for c in TABLE_COLS
                                                      if c.endswith("_bytes")] + [os.path.relpath(p, ROOT_DIR)])
    return [s for s, _ in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", help="<tgraph_dir>, or lifetimes_summary.json files with --table")
    ap.add_argument("--out", help="tables dir for lifetimes.csv and lifetimes_summary.json")
    ap.add_argument("--table", help="write one CSV over many lifetimes_summary.json files")
    args = ap.parse_args()
    if args.table:
        table(args.inputs, args.table)
        print(open(args.table).read())
        return
    if not args.out or len(args.inputs) != 1:
        ap.error("give one <tgraph_dir> and --out")
    g = TaskGraph.load(args.inputs[0])
    summary, rows = analyze(g, g.values(), args.inputs[0])
    write(summary, rows, args.out)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("live_bytes_by_level", "buffer_plan",
                                                                    "excluded", "live_at_peak")}, indent=2))
    if summary["plan_verify_conflicts"]:
        raise SystemExit(f"plan verify FAILED: {summary['plan_verify_conflicts'][:5]}")


if __name__ == "__main__":
    main()
