"""Parse MPK run outputs into per-task, per-step and per-request tables (docs/week2.md 2.4).

Requires: Python 3.10+, numpy; torch only to read the saved profiler buffer (.pt). No GPU.
Usage:
    python -m limo.trace profile <profiler_full.pt> --out <tables_dir> [--runtime-header PATH]
    python -m limo.trace kv <kv_events.csv> --out <tables_dir> [--requests SAMPLE.csv --slots R --step-tokens T
                                                                 --max-seq-length L --page-size P]
                                                                [--steps steps.csv] [--memory memory_phases.json]
                                                                [--kv-bytes-per-token B]

profile: decodes a buffer saved by the run driver's --profile-all-steps --profiler-out (team fork flags
  MPK_PROFILE_ALL_STEPS, MPK_PROFILER_SCHED_SLOTS, TB_PROFILER_MAX_ENTRIES, optional MPK_TASK_ID_LOG):
  buffer[0] = (num slots, 1); entry i >= 1 belongs to slot (i - 1) % num_slots, slots 0..W-1 are the
  workers and W.. the scheduler blocks; each entry is (tag, 32-bit %globaltimer_lo) with tag bits
  [1:0] begin/end/instant, [10:2] task type, [18:11] slot, [31:19] per-slot counter (wraps at 8,192, so the
  buffer order within a slot is used, not the counter). With the task-id log, the begin entry at i has its
  TaskId at i + task_id_offset: low 32 bits = task index in task_graph.json, high 32 bits = iteration.
  Timestamps are unwrapped per slot (monotone within a slot) and shifted to one start.
  Writes tasks.csv (one row per begin/end pair; `run` puts it in traces/<run>/, it is large), steps.csv (scheduler TASK_SCHD_PREPARE_BATCH = one step
  boundary each), profile_meta.json.
run: `python -m limo.trace run <experiments/<model>_<date>/tables/<run>>` does both for one run, taking the
  sample, slots, page size and pool from the driver command in its run.json (what analyze_experiment.sh calls).
kv: replays MPK's KV page event log (KVEventLog CSV from the driver's --kv-event-log: type 1 ALLOC,
  2 FREE, 3 scheduling pass, 4 slot move) into live pages per scheduling pass. A pass is one call of
  prepare_next_batch, i.e. one step. With --requests (and the same R, T, max length as the run) it also
  computes live KV tokens per step from scripts/experiments/replay_burstgpt.py's step simulator (verified
  against this log in docs/decisions.md 2026-11-04), so allocated-vs-live (fragmentation) and pool use
  per step land in one table, kv_steps.csv, plus kv_requests.csv (page interval per request slot) and
  kv_summary.json. --steps adds wall time per step from a profile of the same run.
"""
import argparse
import csv
import json
import math
import os
import re
import sys
from types import SimpleNamespace

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EVENT_BEGIN, EVENT_END, EVENT_INSTANT = 0, 1, 2
TIMER_PERIOD_NS = 1 << 32


def task_type_names(runtime_header=None):
    """{id: name} from `enum TaskType` in MPK's runtime_header.h (kept in sync with the fork)."""
    path = runtime_header or os.path.join(ROOT, "mirage", "include", "mirage", "persistent_kernel",
                                          "runtime_header.h")
    text = open(path).read()
    body = re.search(r"enum TaskType\s*\{(.*?)\};", text, re.S).group(1)
    names = {}
    for name, val in re.findall(r"(\w+)\s*=\s*(\d+)", body):
        names[int(val)] = name
    return names


# ---------------------------------------------------------------- profiler buffer
def unwrap32(ts):
    """Unwrap a monotone sequence of 32-bit timestamps (ns) into int64."""
    ts = ts.astype(np.int64)
    wraps = np.concatenate([[0], np.cumsum(np.diff(ts) < 0)])
    return ts + wraps * TIMER_PERIOD_NS


def decode_profile(saved, names=None):
    """Decode a saved full-profile dict into (tasks, steps, meta). tasks/steps are lists of dicts."""
    buf = saved["buffer"]
    buf = buf.numpy() if hasattr(buf, "numpy") else np.asarray(buf)
    buf = buf.view(np.uint64)
    names = names or {}
    max_entries = int(saved["max_entries"])
    off = saved.get("task_id_offset")
    header = int(buf[0])
    num_slots, ngroups = header & 0xFFFFFFFF, header >> 32
    W = int(saved["num_workers"])
    assert ngroups == 1 and num_slots > W, f"unexpected header: slots={num_slots} groups={ngroups} (fork flags on?)"
    ev = buf[1:max_entries]
    idx = np.nonzero(ev)[0]  # unused slots stay 0 (buffer zero-initialised; a timestamp is never all-zero)
    raw = ev[idx]
    tag = (raw & np.uint64(0xFFFFFFFF)).astype(np.int64)
    ts = (raw >> np.uint64(32)).astype(np.int64)
    kind, ttype, slot = tag & 3, (tag >> 2) & 0x1FF, (tag >> 11) & 0xFF
    pos_slot = idx % num_slots
    assert np.array_equal(slot, pos_slot), "entry tag slot disagrees with its buffer position"
    tid = None
    if off is not None:
        tid = buf[1 + idx + int(off)]
    full = len(idx) and int(idx.max()) >= max_entries - 1 - num_slots
    # Common start: the earliest first timestamp of any slot; each slot's first entry lies within one wrap of it.
    firsts = {s: ts[slot == s][0] for s in np.unique(slot)}
    if not firsts:
        raise ValueError("profiler buffer has no events")
    t0 = min(firsts.values())
    run_ms = saved.get("run_time_ms")
    half = TIMER_PERIOD_NS // 2
    if run_ms is not None and 0 < run_ms * 1e6 < half:
        # All first events are within half a period of this anchor. Compare
        # their signed distances so the origin works across a timer wrap.
        anchor = int(t0)
        t0 = anchor + min((int(t) - anchor + half) % TIMER_PERIOD_NS - half for t in firsts.values())
    tasks, steps = [], []
    for s in sorted(firsts):
        m = slot == s
        t = unwrap32(ts[m])
        t = t - t[0] + ((int(t[0]) - int(t0)) % TIMER_PERIOD_NS)
        k, ty = kind[m], ttype[m]
        ids = tid[m] if tid is not None else None
        i, n = 0, len(t)
        while i < n:
            if k[i] == EVENT_BEGIN and i + 1 < n and k[i + 1] == EVENT_END and ty[i + 1] == ty[i]:
                row = {"slot": int(s), "role": "worker" if s < W else "scheduler", "task_type_id": int(ty[i]),
                       "task_type": names.get(int(ty[i]), str(int(ty[i]))),
                       "begin_ns": int(t[i]), "end_ns": int(t[i + 1]), "duration_ns": int(t[i + 1] - t[i])}
                if ids is not None and s < W:
                    row["task_index"] = int(ids[i]) & 0xFFFFFFFF
                    row["iteration"] = int(ids[i]) >> 32
                (steps if row["task_type"] == "TASK_SCHD_PREPARE_BATCH" else tasks).append(row)
                i += 2
            else:
                i += 1  # unpaired (dropped at a full buffer, or an instant)
    steps.sort(key=lambda r: r["begin_ns"])
    for j, r in enumerate(steps):
        r["pass"] = j
    tasks.sort(key=lambda r: (r["begin_ns"], r["slot"]))
    meta = {"num_slots": int(num_slots), "num_workers": W, "entries": int(len(idx)), "buffer_full": bool(full),
            "task_ids": off is not None, "tasks": len(tasks), "scheduling_passes": len(steps),
            "span_ms": (max(r["end_ns"] for r in tasks) / 1e6) if tasks else 0.0,
            "run_time_ms": saved.get("run_time_ms")}
    return tasks, steps, meta


# ---------------------------------------------------------------- KV event log
def kv_replay(events):
    """events: rows (type, group, slot, page) in log order. Returns per-pass rows and per-slot page intervals."""
    live, passes, intervals, open_ = set(), [], [], {}
    cur = None
    for typ, group, slot, page in events:
        if typ == 3:
            if cur is not None:
                passes.append(cur)
            cur = {"pass": len(passes), "allocs": 0, "frees": 0, "moves": 0}
            continue
        if cur is None:
            cur = {"pass": 0, "allocs": 0, "frees": 0, "moves": 0}
        if typ == 1:
            live.add((group, page)); cur["allocs"] += 1
            open_.setdefault(slot, []).append([cur["pass"], None, group, page])
        elif typ == 2:
            live.discard((group, page)); cur["frees"] += 1
            for iv in open_.get(slot, []):
                if iv[3] == page and iv[2] == group and iv[1] is None:
                    iv[1] = cur["pass"]; intervals.append(iv)
            open_[slot] = [iv for iv in open_.get(slot, []) if iv[1] is None]
        elif typ == 4:  # request moved from batch slot `slot` to slot `page`
            cur["moves"] += 1
            moved = open_.pop(slot, [])
            open_.setdefault(page, []).extend(moved)
        cur["live_pages"] = len(live)
    if cur is not None:
        passes.append(cur)
    last = 0
    for p in passes:  # passes without page events keep the previous count
        p.setdefault("live_pages", last)
        last = p["live_pages"]
    intervals += [iv for ivs in open_.values() for iv in ivs]
    return passes, [{"alloc_pass": a, "free_pass": f, "group": g, "page": pg} for a, f, g, pg in intervals]


def simulate_live_tokens(sample, slots, step_tokens, max_seq_length, page_size, pool_pages, limit=None):
    """Live KV tokens per step for a BurstGPT sample under MPK's offline policy (replay_burstgpt.simulate)."""
    sys.path.insert(0, os.path.join(ROOT, "scripts", "experiments"))
    import replay_burstgpt as rb
    rows = list(csv.DictReader(open(sample)))
    rows = [(int(r["qwen_prompt_tokens"]), int(r["qwen_response_tokens"])) for r in rows]
    rows = [(p, r) for p, r in rows if p >= 1 and r >= 1 and p + r <= max_seq_length]  # same filter as the driver
    rows = rows[:limit] if limit else rows
    reqs = [{"id": i, "t": 0.0, "prompt_tokens": p, "response_tokens": r} for i, (p, r) in enumerate(rows)]
    a = SimpleNamespace(kv_granularity=page_size, kv_pool_tokens=pool_pages * page_size, max_running=slots,
                        step_tokens=step_tokens, step_ms_base=1000.0, step_ms_per_token=0.0)  # 1 s = 1 step
    rb.simulate(a, reqs)
    n = a.sim_steps
    live = np.zeros(n + 2, dtype=np.int64)
    alloc = np.zeros(n + 2, dtype=np.int64)
    active = np.zeros(n + 2, dtype=np.int64)
    for q in reqs:
        ev = [(int(round(t)), tok) for t, tok in q["kv_events"]]
        for (s, tok), nxt in zip(ev, ev[1:] + [(q["finish_step"] + 1, None)]):
            live[s:nxt[0]] += tok
            alloc[s:nxt[0]] += math.ceil(tok / page_size) * page_size
            active[s:nxt[0]] += 1
    return {"steps": n, "live_tokens": live, "allocated_tokens": alloc, "active": active, "requests": reqs}


# ---------------------------------------------------------------- CLI
def write_csv(path, rows):
    if not rows:
        open(path, "w").close()
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def cmd_profile(a):
    import torch
    saved = torch.load(a.profile, map_location="cpu", weights_only=False)
    tasks, steps, meta = decode_profile(saved, task_type_names(a.runtime_header))
    os.makedirs(a.out, exist_ok=True)
    write_csv(getattr(a, "tasks_out", None) or os.path.join(a.out, "tasks.csv"), tasks)  # large: keep in traces/
    write_csv(os.path.join(a.out, "steps.csv"), steps)
    meta["source"] = os.path.relpath(a.profile, ROOT)
    json.dump(meta, open(os.path.join(a.out, "profile_meta.json"), "w"), indent=1)
    print(json.dumps(meta))


def cmd_kv(a):
    events = [(int(r["type"]), int(r["group"]), int(r["request_slot"]), int(r["page"]))
              for r in csv.DictReader(open(a.kv_events))]
    passes, intervals = kv_replay(events)
    summary = {"source": os.path.relpath(a.kv_events, ROOT), "scheduling_passes": len(passes),
               "max_live_pages": max((p["live_pages"] for p in passes), default=0),
               "page_allocations": sum(p["allocs"] for p in passes)}
    if a.requests:
        sim = simulate_live_tokens(a.requests, a.slots, a.step_tokens, a.max_seq_length, a.page_size,
                                   a.pool_pages, a.requests_limit)
        summary["sim_steps"] = sim["steps"]
        for p in passes:  # pass k ends step k (pass 0 admits the first requests before any step)
            k = p["pass"]
            p["sim_live_tokens"] = int(sim["live_tokens"][k]) if k < len(sim["live_tokens"]) else 0
            p["sim_active"] = int(sim["active"][k]) if k < len(sim["active"]) else 0
            # Pages are freed one pass after a request's finish step (decisions.md 2026-11-04), so compare
            # live tokens with the pages held at the start of the next pass.
            p["live_page_tokens"] = p["live_pages"] * a.page_size
    if a.steps:
        st = list(csv.DictReader(open(a.steps)))
        for p in passes:
            if p["pass"] < len(st):
                p["t_ms"] = int(st[p["pass"]]["begin_ns"]) / 1e6
    B = a.kv_bytes_per_token
    if B:
        for p in passes:
            p["live_page_bytes"] = p["live_pages"] * a.page_size * B
            if "sim_live_tokens" in p:
                p["live_token_bytes"] = p["sim_live_tokens"] * B
    pool_tokens = a.pool_pages * a.page_size if a.pool_pages else None
    if pool_tokens:
        summary["pool_tokens"] = pool_tokens
        summary["max_pool_fraction_allocated"] = summary["max_live_pages"] * a.page_size / pool_tokens
    if a.requests:
        tok = np.array([p["sim_live_tokens"] for p in passes])
        pg = np.array([p["live_pages"] * a.page_size for p in passes])
        busy = pg > 0
        summary["mean_live_tokens_over_allocated"] = float(tok[busy].sum() / pg[busy].sum()) if busy.any() else None
        summary["mean_allocated_over_pool"] = float(pg.mean() / pool_tokens) if pool_tokens else None
        summary["peak_live_tokens"] = int(tok.max())
    if a.memory:
        mem = {ph["phase"]: ph for ph in json.load(open(a.memory))["phases"]}
        summary["memory_phases_gib"] = {k: round(v["used_gib"], 3) for k, v in mem.items()}
    os.makedirs(a.out, exist_ok=True)
    write_csv(os.path.join(a.out, "kv_steps.csv"), passes)
    write_csv(os.path.join(a.out, "kv_requests.csv"), intervals)
    json.dump(summary, open(os.path.join(a.out, "kv_summary.json"), "w"), indent=1)
    print(json.dumps(summary))


def cmd_run(a):
    """Analyse one run folder: profile (traces/<run>/profiler_full.pt) then kv (tables/<run>/kv_events.csv)."""
    import shlex
    tables = os.path.abspath(a.tables)
    run = os.path.basename(tables)
    exp = os.path.dirname(os.path.dirname(tables))
    info = json.load(open(os.path.join(tables, "run.json")))
    argv = shlex.split(info["command"])
    argv = argv[argv.index("--") + 1:] if "--" in argv else argv
    p = argparse.ArgumentParser(add_help=False)
    for flag, kw in (("--model", {}), ("--requests", {}), ("--requests-limit", {"type": int}),
                     ("--max-num-batched-requests", {"type": int, "default": 1}),
                     ("--max-num-batched-tokens", {"type": int, "default": 8}),
                     ("--max-seq-length", {"type": int, "default": 512}), ("--page-size", {"type": int, "default": 4096}),
                     ("--max-num-pages", {"type": int, "default": 16})):
        p.add_argument(flag, **kw)
    d, _ = p.parse_known_args(argv)
    full = os.path.join(exp, "traces", run, "profiler_full.pt")
    steps = None
    if os.path.exists(full):
        cmd_profile(SimpleNamespace(profile=full, out=tables, runtime_header=a.runtime_header,
                                    tasks_out=os.path.join(os.path.dirname(full), "tasks.csv")))
        steps = os.path.join(tables, "steps.csv")
    kv = os.path.join(tables, "kv_events.csv")
    if os.path.exists(kv):
        B = None
        try:
            sys.path.insert(0, os.path.join(ROOT, "scripts", "experiments"))
            from baseline_common import kv_bytes_per_token
            B = kv_bytes_per_token(d.model)
        except Exception as e:  # noqa: BLE001 (no HF config offline: bytes columns are left out)
            print(f"kv bytes per token unavailable: {e!r}")
        req = d.requests
        if req and not os.path.isabs(req):
            req = os.path.join(ROOT, req)
        mem = os.path.join(tables, "memory_phases.json")
        cmd_kv(SimpleNamespace(kv_events=kv, out=tables, requests=req, requests_limit=d.requests_limit,
                               slots=d.max_num_batched_requests, step_tokens=d.max_num_batched_tokens,
                               max_seq_length=d.max_seq_length, page_size=d.page_size, pool_pages=d.max_num_pages,
                               steps=steps, memory=mem if os.path.exists(mem) else None, kv_bytes_per_token=B))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="limo.trace")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile")
    p.add_argument("profile")
    p.add_argument("--out", required=True)
    p.add_argument("--runtime-header", default=None)
    p.add_argument("--tasks-out", default=None, help="tasks.csv path (default <out>/tasks.csv; it can be GBs)")
    k = sub.add_parser("kv")
    k.add_argument("kv_events")
    k.add_argument("--out", required=True)
    k.add_argument("--requests", default=None, help="BurstGPT sample CSV the run used (driver --requests)")
    k.add_argument("--requests-limit", type=int, default=None)
    k.add_argument("--slots", type=int, default=8, help="--max-num-batched-requests of the run")
    k.add_argument("--step-tokens", type=int, default=8)
    k.add_argument("--max-seq-length", type=int, default=512)
    k.add_argument("--page-size", type=int, default=4096)
    k.add_argument("--pool-pages", type=int, default=16)
    k.add_argument("--steps", default=None, help="steps.csv from `limo.trace profile` of the same run")
    k.add_argument("--memory", default=None, help="memory_phases.json of the run")
    k.add_argument("--kv-bytes-per-token", type=int, default=None)
    r = sub.add_parser("run")
    r.add_argument("tables", help="experiments/<model>_<date>/tables/<run>")
    r.add_argument("--runtime-header", default=None)
    a = ap.parse_args(argv)
    {"profile": cmd_profile, "kv": cmd_kv, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
