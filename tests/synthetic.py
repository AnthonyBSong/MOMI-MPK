"""Tiny hand-built MPK task graphs for the limo/ tests (same JSON shape as task_graph_rank0.json).

Requires: Python 3.8+. Not a test module; imported by tests/test_tgraph.py and tests/test_lifetimes.py.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

INVALID = 0x7ffffffffffffffe
GPU1 = 1 << 32  # ids carry the GPU in the high 32 bits; the parser must mask it off


def io(name, rows=1, cols=256, offset_rows=0, row_stride=None, col_offset=0, dtype=941):
    """A [rows, cols] bf16 tile at (offset_rows, col_offset) of a row-major tensor with `row_stride` elements."""
    stride = row_stride or cols
    return {"base_ptr": name, "offset": 2 * (offset_rows * stride + col_offset), "data_type": dtype,
            "dims": [rows, cols], "strides": [stride, 1]}


def task(ins, outs, dep=None, trig=None, ttype=120):
    return {"task_type": ttype, "variant_id": 0, "inputs": ins, "outputs": outs,
            "dependent_event": INVALID if dep is None else dep, "trigger_event": INVALID if trig is None else trig,
            "request_id": -1, "expert_offset": -1, "kv_idx": -1, "merge_task_offset": -1, "task_offset": -1}


def graph(tasks, events):
    """tasks[0], tasks[1] become TERMINATE and BEGIN_TASK_GRAPH as in MPK; `tasks` are appended from index 2.
    `events` are (num_triggers, first_task, last_task) for events 2.. ; event 0 = termination, 1 = launch all."""
    head = [task(None, None, ttype=0), task(None, None, trig=1, ttype=10)]
    evs = [{"event_type": 911, "num_triggers": 1, "first_task_id": 0, "last_task_id": 0},
           {"event_type": 903, "num_triggers": 1, "first_task_id": 2, "last_task_id": 2 + len(tasks)}]
    evs += [{"event_type": 900, "num_triggers": n, "first_task_id": a, "last_task_id": b} for n, a, b in events]
    return {"all_tasks": head + tasks, "all_events": evs, "first_tasks": [2]}


def chain():
    """2: embed writes A (2 rows)          -> e2
       3, 4: each read one row of A, write that row of B -> e3 (2 triggers)
       5: reads B, writes A again (version 2) -> e4
       6: reads A, writes out (torch tensor), ends the graph (event 0)."""
    tasks = [
        task([io("input_token", 2, 1, dtype=965)], [io("A", 2)], trig=2, ttype=101),
        task([io("A", 1, offset_rows=0)], [io("B", 1, offset_rows=0)], dep=2, trig=3, ttype=119),
        task([io("A", 1, offset_rows=1)], [io("B", 1, offset_rows=1)], dep=GPU1 | 2, trig=GPU1 | 3, ttype=119),
        task([io("B", 2)], [io("A", 2)], dep=3, trig=4),
        task([io("A", 2)], [io("out", 2)], dep=4, trig=0, ttype=111),
    ]
    return graph(tasks, [(1, 3, 5), (2, 5, 6), (1, 6, 7)]), {"A": 1024, "B": 1024}
