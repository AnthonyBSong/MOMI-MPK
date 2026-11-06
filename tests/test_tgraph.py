"""CPU tests for limo/tgraph.py on hand-checkable synthetic task graphs (tests/synthetic.py).

Requires: Python 3.8+, numpy, pytest. Run: pytest tests/
"""
import csv
import json
import subprocess
import sys

from synthetic import ROOT, chain, graph, io, task
from limo import tgraph
from limo.tgraph import IO, TaskGraph, index, touches


def test_ids_extent_and_enum():
    assert index(0x7ffffffffffffffe) is None and index((3 << 32) | 17) == 17
    assert IO("x", 0, 941, (2, 3), (8, 1)).extent == 2 * (1 + 1 * 8 + 2 * 1)  # 22 bytes, strides in elements
    assert IO("x", 16, 965, (4,), (1,)).end == 16 + 32
    assert tgraph.TASK_NAMES[120] == "LINEAR" and tgraph.EVENT_NAMES[900] == "EVENT_EMPTY"


def test_touches_is_exact_for_column_tiles():
    left, right = io("t", 4, 64, row_stride=128), io("t", 4, 64, row_stride=128, col_offset=64)
    a, b = (IO(x["base_ptr"], x["offset"], x["data_type"], tuple(x["dims"]), tuple(x["strides"])) for x in (left, right))
    assert a.offset < b.end and b.offset < a.end  # byte ranges interleave ...
    assert not touches(a, b)                      # ... but the tiles share no element
    assert touches(a, a) and tgraph.any_overlap([a, a]) and not tgraph.any_overlap([a, b])


def test_chain_dag_levels_and_reachability():
    g = TaskGraph(*chain())
    assert [g.tasks[i].name for i in range(2, 7)] == ["EMBEDDING", "RMS_NORM", "RMS_NORM", "LINEAR", "ARGMAX_REDUCE"]
    assert g.acyclic and g.level[2:] == [0, 1, 1, 2, 3]
    assert sorted(g.preds(5)) == [3, 4] and g.preds(4) == [2]  # gpu bits in task 4's ids are masked off
    assert g.reaches(2, 6) and g.reaches(3, 5) and not g.reaches(3, 4) and not g.reaches(6, 2)
    c = g.checks()
    assert c["failures"] == [] and c["mpk_walk_executed_tasks"] == 5 and c["num_edges_task_to_task"] == 5
    assert c["events_with_waiters_not_equal_launch_range"] == 0


def test_chain_values_versions_and_readers():
    g = TaskGraph(*chain())
    vals = {(v.tensor, v.version): v for v in g.values()}
    assert sorted(vals) == [("A", 1), ("A", 2), ("B", 1), ("input_token", 0), ("out", 1)]
    a1, b1, a2 = vals["A", 1], vals["B", 1], vals["A", 2]
    assert (a1.writers, a1.readers, a1.ranges) == ([2], [3, 4], [(0, 1024)])
    assert (sorted(b1.writers), b1.readers, b1.nbytes) == ([3, 4], [5], 1024)
    assert (a2.writers, a2.readers) == ([5], [6])  # the reader of A after the rewrite sees version 2 only
    assert vals["input_token", 0].readers == [2] and vals["out", 1].flags == {"unread"}
    assert not any(v.flags - {"unread"} for v in vals.values())


def test_checks_catch_oob_cycle_and_trigger_count():
    gj, mallocs = chain()
    assert "outside their cudaMalloc" in TaskGraph(gj, {"A": 1000, "B": 1024}).checks()["failures"][0]
    gj["all_events"][3]["num_triggers"] = 3  # e3 has two trigger tasks
    assert any("num_triggers" in f for f in TaskGraph(gj, mallocs).checks()["failures"])
    loop = graph([task([], [io("A")], trig=2), task([io("A")], [io("A")], dep=3, trig=3)], [(1, 3, 3), (1, 3, 4)])
    g = TaskGraph(loop, {"A": 512})
    assert not g.acyclic and any("cycle" in f for f in g.checks()["failures"])


def test_flags_race_and_uninitialized_read():
    # 2 writes A; 3 reads A; 4 rewrites A without waiting for 3 (both wait on 2) -> war_unordered on A#1.
    # 5 reads C before anything writes it -> read_uninit on the MPK buffer C.
    gj = graph([task([], [io("A")], trig=2), task([io("A")], [io("B")], dep=2, trig=3),
                task([], [io("A")], dep=2, trig=3), task([io("C")], [io("D")], dep=3, trig=0)],
               [(1, 3, 5), (2, 5, 6)])
    vals = {(v.tensor, v.version): v for v in TaskGraph(gj, {"A": 512, "B": 512, "C": 512, "D": 512}).values()}
    assert "war_unordered" in vals["A", 1].flags and "read_uninit" in vals["C", 0].flags
    # two unordered writers of the same row of one version -> waw_concurrent
    gj = graph([task([], [io("A")], trig=2), task([], [io("A")], trig=2)], [(2, 4, 4)])
    gj["first_tasks"] = [2, 3]
    assert "waw_concurrent" in TaskGraph(gj, {"A": 512}).values()[0].flags


def test_cli_writes_tables_and_checks_counts(tmp_path):
    gj, mallocs = chain()
    tg = tmp_path / "tgraphs"
    tg.mkdir()
    (tg / "task_graph_rank0.json").write_text(json.dumps(gj))
    (tg / "test_rank0.cu").write_text("".join(f"CUDA_CHECK(cudaMalloc(&{n}, {s}));\n" for n, s in mallocs.items()))
    ref = tmp_path / "tgraph_summary.json"
    ref.write_text(json.dumps({"num_tasks": 7, "num_events": 5, "num_first_tasks": 1, "num_tensors_referenced": 4}))
    out = tmp_path / "tables"
    subprocess.check_call([sys.executable, "-m", "limo.tgraph", str(tg), "--out", str(out), "--check", str(ref)],
                          cwd=ROOT, stdout=subprocess.DEVNULL)
    s = json.loads((out / "graph.json").read_text())
    assert s["count_check_diff"] == {} and s["checks"]["byte_range_violations"] == 0 and s["num_values"] == 5
    rows = list(csv.DictReader(open(out / "values.csv")))
    assert [(r["tensor"], r["version"], r["num_readers"]) for r in rows if r["tensor"] == "A"] == [("A", "1", "2"),
                                                                                              ("A", "2", "1")]
    ref.write_text(json.dumps({"num_tasks": 8}))
    assert subprocess.call([sys.executable, "-m", "limo.tgraph", str(tg), "--out", str(out), "--check", str(ref)],
                           cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0
