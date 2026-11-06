"""Task-graph parser: tasks, events, dependency DAG, byte ranges and versioned values (week2.md 2.1).

Requires: Python 3.8+, numpy; no GPU, no torch/mirage import. Usage:
    python -m limo.tgraph <tgraph_dir> --out <tables_dir> [--check <tgraph_summary.json>]

<tgraph_dir> holds task_graph_rank0.json and test_rank0.cu (MPK --output-dir). Writes into <tables_dir>:
graph.json (counts, DAG and byte-range checks, value counts) and values.csv (one row per value =
(tensor, byte range, writer set) with its readers). --check compares counts against the week-1 table.

Semantics (src/kernel/runtime.cc, persistent_kernel.cuh): a task waits on `dependent_event` until all
`num_triggers` triggers are counted; finishing a task counts one trigger on `trigger_event`; an event launches
tasks first_task_id..last_task_id-1 (exclusive end, as in runtime.cc sanity_check). Ids carry the GPU in the
high 32 bits; index = id & 0xffffffff; low bits 0xfffffffe = invalid. Task names come from runtime_header.h
($MIRAGE_HOME or <repo>/mirage), read at runtime the way MPK's scripts/parse_task_graph.py does.
"""
import argparse
import bisect
import collections
import csv
import importlib.util
import json
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_spec = importlib.util.spec_from_file_location(
    "analyze_task_graph", os.path.join(ROOT, "scripts", "analysis", "analyze_task_graph.py"))
atg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(atg)  # reuse MALLOC_RE, category(), purpose(), TASK_NAMES fallback

INVALID_LOW = 0xfffffffe
# include/mirage/type.h (same table as MPK's scripts/parse_task_graph.py DATA_TYPE_SIZES)
DTYPE_BYTES = {920: 1, 925: 1, 926: 1, 930: 1, 935: 1, 936: 1, 940: 2, 941: 2, 945: 2, 946: 2,
               950: 4, 955: 4, 956: 4, 960: 8, 965: 8, 966: 8}


def parse_enum(prefix, strip=""):
    """{value: name} for `enum <prefix>` in runtime_header.h; {} if the header is missing."""
    home = os.environ.get("MIRAGE_HOME", os.path.join(ROOT, "mirage"))
    header = os.path.join(home, "include/mirage/persistent_kernel/runtime_header.h")
    out, inside = {}, False
    if not os.path.exists(header):
        return out
    for line in open(header):
        s = line.split("//")[0].strip()
        if f"enum {prefix}" in s:
            inside = True
        elif inside and "}" in s:
            break
        elif inside and "=" in s:
            name, val = (p.strip() for p in s.rstrip(",").split("="))
            out[int(val, 0)] = name[len(strip):] if name.startswith(strip) else name
    return out


TASK_NAMES = parse_enum("TaskType", "TASK_") or atg.TASK_NAMES
EVENT_NAMES = parse_enum("EventType") or atg.EVENT_NAMES


def index(eid):
    """Low 32 bits of a task/event id, or None for the invalid id."""
    low = eid & 0xffffffff
    return None if low == INVALID_LOW else low


@dataclass
class IO:
    tensor: str
    offset: int
    dtype: int
    dims: Tuple[int, ...]
    strides: Tuple[int, ...]

    @property
    def extent(self):  # bytes from the first to one past the last element touched; strides in elements
        return DTYPE_BYTES.get(self.dtype, 1) * (1 + sum((d - 1) * s for d, s in zip(self.dims, self.strides)))

    @property
    def end(self):
        return self.offset + self.extent


@dataclass
class Task:
    idx: int
    type: int
    inputs: List[IO]
    outputs: List[IO]
    trigger: Optional[int]
    depends: Optional[int]
    request_id: int = -1
    variant_id: int = 0

    @property
    def name(self):
        return TASK_NAMES.get(self.type, str(self.type))


@dataclass
class Event:
    idx: int
    type: int
    num_triggers: int
    first_task: int
    last_task: int  # exclusive

    @property
    def name(self):
        return EVENT_NAMES.get(self.type, str(self.type))


@dataclass
class Value:
    """One version of a tensor's contents: written by `writers` (mutually unordered tasks), read by `readers`."""
    tensor: str
    version: int
    writers: List[int]
    ranges: List[Tuple[int, int]]  # disjoint, sorted byte ranges covered by the writers (or readers, if v0)
    readers: List[int] = field(default_factory=list)
    flags: set = field(default_factory=set)
    wr: list = field(default_factory=list, repr=False)  # (writer task, IO) per write
    common: int = field(default=0, repr=False)  # tasks reachable from every writer
    rd: list = field(default_factory=list, repr=False)  # (reader task, IO) per read assigned here

    @property
    def start(self):
        return self.ranges[0][0]

    @property
    def end(self):
        return self.ranges[-1][1]

    @property
    def nbytes(self):
        return sum(b - a for a, b in self.ranges)


def _box(x):
    """Element box [(lo, hi) per dim] of an io, or None when its layout is not a plain nested row-major tile."""
    db = DTYPE_BYTES.get(x.dtype, 1)
    if x.offset % db or len(x.dims) != len(x.strides) or any(s <= 0 for s in x.strides):
        return None
    e, box = x.offset // db, []
    for i, (d, s) in enumerate(zip(x.dims, x.strides)):
        c, e = divmod(e, s)
        if i and c + d > x.strides[i - 1] // s:  # tile would wrap into the next row
            return None
        box.append((c, c + d))
    return None if e else box


def touches(x, y):
    """Do two ios of one tensor share a byte? Exact for same-stride tiles, else byte-range overlap."""
    if x.end <= y.offset or y.end <= x.offset:
        return False
    if x.strides == y.strides and x.dtype == y.dtype:
        bx, by = _box(x), _box(y)
        if bx and by:
            return all(a < d and c < b for (a, b), (c, d) in zip(bx, by))
    return True


def any_overlap(ios):
    """Do any two ios share a byte? Same-stride tiles are checked exactly on a compressed grid of their
    corners (numpy), anything else pairwise with `touches`."""
    if len(ios) < 2:
        return False
    boxes = [_box(x) for x in ios]
    if all(boxes) and len({(x.strides, x.dtype) for x in ios}) == 1:
        cuts = [sorted({c for b in boxes for c in b[d]}) for d in range(len(boxes[0]))]
        grid = np.zeros([len(c) - 1 for c in cuts], dtype=np.int32)
        for b in boxes:
            grid[tuple(slice(bisect.bisect_left(c, lo), bisect.bisect_left(c, hi)) for c, (lo, hi) in zip(cuts, b))] += 1
        return bool(grid.max() > 1)
    return any(touches(x, y) for i, x in enumerate(ios) for y in ios[i + 1:])


def merge(ranges):
    out = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def subtract(ranges, cut):
    """ranges minus the merged list `cut`."""
    out = []
    for a, b in ranges:
        for c, d in cut:
            if d <= a or c >= b:
                continue
            if c > a:
                out.append((a, c))
            a = max(a, d)
            if a >= b:
                break
        if a < b:
            out.append((a, b))
    return out


def overlaps(ranges, a, b):
    return any(c < b and a < d for c, d in ranges)


def _io(x):
    return IO(x["base_ptr"], int(x["offset"]), int(x["data_type"]), tuple(x["dims"]), tuple(x["strides"]))


class TaskGraph:
    def __init__(self, graph, mallocs=None):
        self.tasks = [Task(i, t["task_type"], [_io(x) for x in t["inputs"] or [] if x["base_ptr"] != "nullptr"],
                           [_io(x) for x in t["outputs"] or [] if x["base_ptr"] != "nullptr"],
                           index(t["trigger_event"]), index(t["dependent_event"]),
                           t.get("request_id", -1), t.get("variant_id", 0))
                      for i, t in enumerate(graph["all_tasks"])]
        self.events = [Event(i, e["event_type"], e["num_triggers"], e["first_task_id"], e["last_task_id"])
                       for i, e in enumerate(graph["all_events"])]
        self.first_tasks = [index(t) for t in graph["first_tasks"]]
        self.mallocs = dict(mallocs or {})
        self.triggers = collections.defaultdict(list)  # event -> tasks that count a trigger on it
        self.waiters = collections.defaultdict(list)   # event -> tasks that wait on it
        for t in self.tasks:
            if t.trigger is not None:
                self.triggers[t.trigger].append(t.idx)
            if t.depends is not None:
                self.waiters[t.depends].append(t.idx)
        self._order_and_levels()
        self._reach()

    @classmethod
    def load(cls, tgraph_dir):
        graph = json.load(open(os.path.join(tgraph_dir, "task_graph_rank0.json")))
        cu = os.path.join(tgraph_dir, "test_rank0.cu")
        mallocs = {n: int(s) for n, s in atg.MALLOC_RE.findall(open(cu).read())} if os.path.exists(cu) else {}
        return cls(graph, mallocs)

    def preds(self, t):
        d = self.tasks[t].depends
        return self.triggers.get(d, []) if d is not None else []

    def _order_and_levels(self):
        """Kahn over the bipartite task/event graph. level = ASAP level (longest path from a source task)."""
        n = len(self.tasks)
        remaining = {e: len(ts) for e, ts in self.triggers.items()}
        self.level = [0] * n
        ev_level = {}
        ready = [t.idx for t in self.tasks if t.depends is None or remaining.get(t.depends, 0) == 0]
        order = []
        while ready:
            t = ready.pop()
            order.append(t)
            e = self.tasks[t].trigger
            if e is None:
                continue
            ev_level[e] = max(ev_level.get(e, 0), self.level[t])
            remaining[e] -= 1
            if remaining[e] == 0:
                for w in self.waiters.get(e, []):
                    self.level[w] = ev_level[e] + 1
                    ready.append(w)
        self.order = order
        self.acyclic = len(order) == n

    def _reach(self):
        """desc[t]: bitset (python int) of tasks reachable from t, excluding t. Tasks triggering one event share it."""
        ev_desc = {}
        self.desc = [0] * len(self.tasks)
        for t in reversed(self.order):
            e = self.tasks[t].trigger
            if e is None:
                continue
            if e not in ev_desc:
                acc = 0
                for w in self.waiters.get(e, []):
                    acc |= (1 << w) | self.desc[w]
                ev_desc[e] = acc
            self.desc[t] = ev_desc[e]

    def reaches(self, a, b):
        return (self.desc[a] >> b) & 1 == 1

    def common_desc(self, tasks):
        """Bitset of tasks reachable from every task in `tasks`."""
        acc = -1
        for t in tasks:
            acc &= self.desc[t]
        return acc if tasks else 0

    def all_reach(self, srcs, dsts):
        """Every task in srcs reaches every task in dsts."""
        mask = 0
        for t in dsts:
            mask |= 1 << t
        return mask & ~self.common_desc(srcs) == 0 if srcs else True

    def mpk_walk(self):
        """MPK's sanity_check walk with the runtime's wait rule: a task runs once launched (first_tasks or an
        event's range) and its dependent_event is complete. Returns (executed tasks, triggered events)."""
        count = {e.idx: e.num_triggers for e in self.events}
        launched, done, fired = set(), set(), set()
        queue = collections.deque(self.first_tasks)
        blocked = collections.defaultdict(list)
        while queue:
            t = queue.popleft()
            if t in done:
                continue
            d = self.tasks[t].depends
            if d is not None and d not in fired:
                blocked[d].append(t)
                continue
            done.add(t)
            e = self.tasks[t].trigger
            if e is None or e == 0:  # event 0 is the end of the task graph (runtime.cc)
                continue
            count[e] -= 1
            if count[e] == 0:
                fired.add(e)
                ev = self.events[e]
                for tid in range(ev.first_task, ev.last_task):
                    if tid not in launched:
                        launched.add(tid)
                        queue.append(tid)
                queue.extend(t2 for t2 in blocked.pop(e, []))
        return done, fired

    def checks(self):
        """DAG and byte-range checks; every entry in `failures` is a real problem."""
        failures = []
        if not self.acyclic:
            failures.append(f"cycle or unreachable: {len(self.tasks) - len(self.order)} tasks never ready")
        trig_mismatch = [e.idx for e in self.events
                         if self.triggers.get(e.idx) and len(self.triggers[e.idx]) != e.num_triggers]
        if trig_mismatch:
            failures.append(f"{len(trig_mismatch)} events whose trigger-task count != num_triggers, "
                            f"e.g. {trig_mismatch[:5]}")
        range_mismatch = [e.idx for e in self.events if e.name == "EVENT_EMPTY" and self.waiters.get(e.idx)
                          and sorted(self.waiters[e.idx]) != list(range(e.first_task, e.last_task))]
        done, fired = self.mpk_walk()
        dag_tasks = [t.idx for t in self.tasks if t.inputs or t.outputs]
        not_run = [t for t in dag_tasks if t not in done]
        if not_run:
            failures.append(f"{len(not_run)} compute tasks not reached by the MPK walk, e.g. {not_run[:5]}")
        oob = []
        for t in self.tasks:
            for x in t.inputs + t.outputs:
                cap = self.mallocs.get(x.tensor)
                if cap is not None and (x.offset < 0 or x.end > cap):
                    oob.append((t.idx, x.tensor, x.offset, x.end, cap))
        if oob:
            failures.append(f"{len(oob)} io byte ranges outside their cudaMalloc, e.g. {oob[:3]}")
        return {
            "acyclic": self.acyclic,
            "num_edges_task_to_task": sum(len(self.triggers.get(t.depends, [])) for t in self.tasks
                                          if t.depends is not None),
            "num_levels": max(self.level) + 1 if self.level else 0,
            "mpk_walk_executed_tasks": len(done),
            "mpk_walk_triggered_events": len(fired),
            "compute_tasks": len(dag_tasks),
            "events_with_waiters_not_equal_launch_range": len(range_mismatch),
            "byte_range_checked_ios": sum(1 for t in self.tasks for x in t.inputs + t.outputs
                                          if x.tensor in self.mallocs),
            "byte_range_violations": len(oob),
            "failures": failures,
        }

    def values(self):
        """Versioned values per tensor. Writes are taken in topological (level) order; a write that some
        write of the open version reaches starts a new version (the writers of one value are mutually
        unordered). Each read is split by byte range and assigned to the latest earlier version with a
        writer that touches it (`touches`) and reaches it; bytes read with no such writer go to version 0
        (the tensor's initial contents: weights, KV cache, tokens). Flags: waw_concurrent (touching
        unordered writes in one version), war_unordered (a read not ordered before a touching write of the
        next version), read_uninit (an MPK intermediate read before any write), unread."""
        acc = collections.defaultdict(lambda: ([], []))  # tensor -> (writes, reads) as (task, IO)
        for t in self.tasks:
            for x in t.outputs:
                acc[x.tensor][0].append((t.idx, x))
            for x in t.inputs:
                acc[x.tensor][1].append((t.idx, x))
        out = []
        for tensor in sorted(acc):
            writes, reads = acc[tensor]
            writes.sort(key=lambda w: (self.level[w[0]], w[0]))
            vers, cur, cur_desc = [], None, 0
            for w, x in writes:
                if cur is None or (cur_desc >> w) & 1:
                    cur = Value(tensor, len(vers) + 1, [], [])
                    vers.append(cur)
                    cur_desc = 0
                cur.wr.append((w, x))
                if w not in cur.writers:
                    cur.writers.append(w)
                cur_desc |= self.desc[w]
            for v in vers:
                v.ranges = merge([(x.offset, x.end) for _, x in v.wr])
                v.common = self.common_desc(v.writers)
                if any_overlap([x for _, x in v.wr]):
                    v.flags.add("waw_concurrent")
            first_lvl = [min(self.level[w] for w in v.writers) for v in vers]
            v0 = Value(tensor, 0, [], [])
            for r, x in sorted(reads, key=lambda rx: (self.level[rx[0]], rx[0])):
                need = [(x.offset, x.end)]
                k = bisect.bisect_left(first_lvl, self.level[r]) - 1  # versions that start strictly earlier
                while need and k >= 0:
                    v = vers[k]
                    if (v.common >> r) & 1 and not subtract(need, v.ranges):
                        hit = v.ranges  # fast path: every writer reaches r and the version covers the read
                    else:
                        hit = [(y.offset, y.end) for w, y in v.wr
                               if overlaps(need, y.offset, y.end) and touches(x, y) and self.reaches(w, r)]
                    if hit:
                        v.rd.append((r, x))
                        need = subtract(need, merge(hit))
                    k -= 1
                if need:
                    v0.ranges.extend(need)
                    v0.rd.append((r, x))
            if v0.rd:
                v0.ranges = merge(v0.ranges)
                if classify(tensor, self.mallocs, True) == "intermediate":
                    v0.flags.add("read_uninit")
                vers.insert(0, v0)
            for i, v in enumerate(vers):
                v.readers = sorted({r for r, _ in v.rd})
                if not v.readers and v.version:
                    v.flags.add("unread")
                nxt = next((u for u in vers[i + 1:] if u.version and overlaps(u.ranges, v.start, v.end)), None)
                if nxt and not self.all_reach(v.readers, nxt.writers) and any(r != w and touches(x, y) and not self.reaches(r, w)
                               for r, x in v.rd for w, y in nxt.wr):
                    v.flags.add("war_unordered")
            out.extend(vers)
        return out


def classify(name, mallocs, used):
    """Pool membership per PLANNING 3.6: only used, MPK-allocated intermediates are pooled."""
    if name in mallocs:
        if atg.category(name) != "intermediate":
            return "shuffled_weight_copy"
        return "intermediate" if used else "dead"
    p = atg.purpose(name, None, used)
    for key, cls in (("KV cache", "kv_cache"), ("weight", "weight"), ("rotary", "rotary_table"),
                     ("token", "token_io")):
        if key in p:
            return cls
    return "torch_tensor"


def summarize(g, vals):
    by_type = collections.Counter(t.name for t in g.tasks)
    referenced = {x.tensor for t in g.tasks for x in t.inputs + t.outputs}
    flags = collections.Counter(f for v in vals for f in v.flags)
    return {
        "num_tasks": len(g.tasks),
        "tasks_by_type": dict(by_type.most_common()),
        "num_events": len(g.events),
        "events_by_type": dict(collections.Counter(e.name for e in g.events)),
        "num_first_tasks": len(g.first_tasks),
        "num_tensors_referenced": len(referenced),
        "checks": g.checks(),
        "num_values": len(vals),
        "values_by_class": dict(collections.Counter(classify(v.tensor, g.mallocs, True) for v in vals)),
        "value_flags": dict(flags),
        "flagged_values": {f: sorted({f"{v.tensor}#{v.version}" for v in vals if f in v.flags})[:20]
                           for f in flags},
    }


def compare(summary, ref):
    """Count differences against analyze_task_graph.py's tgraph_summary.json."""
    keys = ("num_tasks", "num_events", "num_first_tasks", "num_tensors_referenced", "tasks_by_type")
    return {k: {"ours": summary[k], "ref": ref[k]} for k in keys if k in ref and summary[k] != ref[k]}


def write_values(g, vals, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tensor", "version", "class", "start", "end", "bytes", "num_writers", "num_readers",
                    "writer_types", "reader_types", "first_write_level", "last_write_level",
                    "first_read_level", "last_read_level", "flags"])
        for v in vals:
            wl = [g.level[t] for t in v.writers]
            rl = [g.level[t] for t in v.readers]
            types = lambda ts: ";".join(sorted({g.tasks[t].name for t in ts}))
            w.writerow([v.tensor, v.version, classify(v.tensor, g.mallocs, True), v.start, v.end, v.nbytes,
                        len(v.writers), len(v.readers), types(v.writers), types(v.readers),
                        min(wl, default=""), max(wl, default=""), min(rl, default=""), max(rl, default=""),
                        ";".join(sorted(v.flags))])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tgraph_dir")
    ap.add_argument("--out", required=True, help="tables dir for graph.json and values.csv")
    ap.add_argument("--check", default=None, help="tgraph_summary.json from analyze_task_graph.py")
    args = ap.parse_args()
    g = TaskGraph.load(args.tgraph_dir)
    vals = g.values()
    s = summarize(g, vals)
    s["source"] = os.path.abspath(args.tgraph_dir)
    if args.check:
        s["count_check_against"] = os.path.abspath(args.check)
        s["count_check_diff"] = compare(s, json.load(open(args.check)))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "graph.json"), "w") as f:
        json.dump(s, f, indent=2)
    write_values(g, vals, os.path.join(args.out, "values.csv"))
    print(json.dumps({k: s[k] for k in ("num_tasks", "num_events", "num_tensors_referenced", "checks",
                                        "num_values", "value_flags")}, indent=2))
    if s["checks"]["failures"] or s.get("count_check_diff"):
        raise SystemExit("tgraph checks FAILED: " + "; ".join(s["checks"]["failures"])
                         + (f" count diff {s['count_check_diff']}" if s.get("count_check_diff") else ""))


if __name__ == "__main__":
    main()
