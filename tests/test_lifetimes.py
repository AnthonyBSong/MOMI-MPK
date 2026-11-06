"""CPU tests for limo/lifetimes.py: peak live, may-share from reachability, greedy pooled size.

Requires: Python 3.8+, numpy, pytest. Run: pytest tests/
"""
import csv
import json
import subprocess
import sys

from synthetic import ROOT, chain, graph, io, task
from limo.lifetimes import Item, align, analyze, first_fit, may_share, table, verify
from limo.tgraph import TaskGraph


def _run(gj, mallocs):
    g = TaskGraph(gj, mallocs)
    return g, analyze(g, g.values())[0]


def test_chain_of_three_buffers():
    # X (1000 B) -> Y (500 B) -> Z (1000 B) -> out; levels X [0,1], Y [1,2], Z [2,3]
    gj = graph([task([], [io("X", 1, 500)], trig=2), task([io("X", 1, 500)], [io("Y", 1, 250)], dep=2, trig=3),
                task([io("Y", 1, 250)], [io("Z", 1, 500)], dep=3, trig=4), task([io("Z", 1, 500)], [io("out")], dep=4)],
               [(1, 3, 4), (1, 4, 5), (1, 5, 6)])
    g, s = _run(gj, {"X": 1000, "Y": 500, "Z": 1000, "dead_buf": 64, "layer_0_qkv_proj": 4096})
    assert s["sum_cudaMalloc_intermediate_bytes"] == 2564 and s["sum_cudaMalloc_used_intermediate_bytes"] == 2500
    assert s["peak_live_bytes"] == 1500 and s["live_bytes_by_level"] == [1000, 1500, 1500, 1000]
    # X and Z are ordered (every access of X reaches every access of Z) and share offset 0; Y sits above them
    assert s["pooled_value_bytes"] == align(1000) + align(500) == 1536 and s["pooled_buffer_bytes"] == 1536
    assert s["buffer_plan"]["Z"]["offset"] == s["buffer_plan"]["X"]["offset"] == 0
    assert s["plan_verify_conflicts"] == []
    assert s["excluded"]["dead"] == {"dead_buf": 64} and s["excluded"]["shuffled_weight_copy"] == {"layer_0_qkv_proj": 4096}


def test_disjoint_levels_but_unordered_cannot_share():
    # branch 1: 2 writes P (level 0), 3 reads P (level 1).  branch 2: 4 -> 5 -> 6 writes Q (level 2) -> 7 reads Q.
    # P's and Q's level intervals are disjoint, but 3 does not reach 6, so they must not share bytes.
    gj = graph([task([], [io("P")], trig=2), task([io("P")], [], dep=2),
                task([], [], trig=3), task([], [], dep=3, trig=4), task([], [io("Q")], dep=4, trig=5),
                task([io("Q")], [], dep=5)],
               [(1, 3, 4), (1, 5, 6), (1, 6, 7), (1, 7, 8)])
    gj["first_tasks"] = [2, 4]
    g, s = _run(gj, {"P": 512, "Q": 512})
    p, q = (Item(n, 512, ts, g) for n, ts in (("P", [2, 3]), ("Q", [6, 7])))
    assert p.hi < q.lo and not may_share(p, q)
    assert s["peak_live_bytes"] == 512 and s["pooled_value_bytes"] == 1024


def test_first_fit_and_verify():
    g = TaskGraph(*chain())
    a, b, c = Item("a", 1024, [2, 3, 4], g), Item("b", 512, [3, 4, 5], g), Item("c", 512, [5, 6], g)
    assert may_share(a, c) and not may_share(a, b) and first_fit([a, b, c]) == 1536
    assert (a.offset, b.offset, c.offset) == (0, 1024, 0) and verify([a, b, c]) == []
    b.offset = 0
    assert verify([a, b, c]) == [("a", "b"), ("b", "c")]


def test_cli_and_table(tmp_path):
    gj, mallocs = chain()
    tg = tmp_path / "Qwen3-test_010126" / "tgraphs" / "mpk_2tok"
    tg.mkdir(parents=True)
    (tg / "task_graph_rank0.json").write_text(json.dumps(gj))
    (tg / "test_rank0.cu").write_text("".join(f"CUDA_CHECK(cudaMalloc(&{n}, {s}));\n" for n, s in mallocs.items()))
    out = tmp_path / "tables"
    subprocess.check_call([sys.executable, "-m", "limo.lifetimes", str(tg), "--out", str(out)], cwd=ROOT,
                          stdout=subprocess.DEVNULL)
    s = json.loads((out / "lifetimes_summary.json").read_text())
    assert (s["model"], s["run"], s["T_batched_tokens"]) == ("Qwen3-test", "mpk_2tok", 2)
    # A#1 [0,1], B#1 [1,2], A#2 [2,3]: peak 2048 B; A#1 and A#2 are ordered and share, B sits above
    assert s["peak_live_bytes"] == 2048 and s["pooled_value_bytes"] == 2048 and s["pooled_buffer_bytes"] == 2048
    rows = list(csv.DictReader(open(out / "lifetimes.csv")))
    assert [(r["tensor"], r["version"], r["level_first"], r["level_last"]) for r in rows] == [
        ("A", "1", "0", "1"), ("A", "2", "2", "3"), ("B", "1", "1", "2")]
    rows = table([str(out / "lifetimes_summary.json")], str(tmp_path / "all.csv"))
    t = list(csv.DictReader(open(tmp_path / "all.csv")))
    assert t[0]["peak_live_mib"] == str(round(2048 / 2**20, 3)) and t[0]["model"] == "Qwen3-test"
