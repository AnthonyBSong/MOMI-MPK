"""CPU test for scripts/analysis/analyze_task_graph.py on a tiny synthetic task graph.

Requires: Python 3.8+, pytest. Run: pytest tests/
"""
import csv
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPT = os.path.join(ROOT, "scripts", "analysis", "analyze_task_graph.py")


def _io(name):
    return {"base_ptr": name, "offset": 0, "data_type": 0, "dims": [8, 1024], "strides": [1024, 1]}


def test_counts_mallocs_and_dead_buffers(tmp_path):
    tg = tmp_path / "tgraphs"
    tg.mkdir()
    graph = {
        "all_tasks": [
            {"task_type": 0, "inputs": None, "outputs": None},  # TERMINATE has null io in MPK's JSON
            {"task_type": 119, "inputs": [_io("embed_out")], "outputs": [_io("rmsnorm_out")]},
            {"task_type": 120, "inputs": [_io("rmsnorm_out"), _io("layer_0_qkv_proj")], "outputs": [_io("attn_in")]},
        ],
        "all_events": [{"event_type": 900}],
        "first_tasks": [1],
    }
    (tg / "task_graph_rank0.json").write_text(json.dumps(graph))
    (tg / "test_rank0.cu").write_text(
        "CUDA_CHECK(cudaMalloc(&rmsnorm_out, 16384));\n"
        "CUDA_CHECK(cudaMalloc(&attn_in, 65536));\n"
        "CUDA_CHECK(cudaMalloc(&all_reduce_buf, 16384));\n"
        "CUDA_CHECK(cudaMalloc(&layer_0_qkv_proj, 1048576));\n")
    log = tmp_path / "run.log"
    log.write_text("noise\nAnnotatedGraph: 3 layers, 2 edges (0 residuals stripped), 0 fork groups, 0 join groups\n"
                   "  layer 0 in=0 out=1\n  edges:\n    [0] 0:0 -> 1:0 guid=1\nPrompt length 39\n")
    guids = tmp_path / "tensor_guids.json"
    guids.write_text(json.dumps({"1": "rmsnorm_out", "2": "attn_in", "7": "layer_0_qkv_proj"}))
    out = tmp_path / "tables"

    subprocess.check_call([sys.executable, SCRIPT, str(tg), str(out), "--run-log", str(log),
                           "--guid-map", str(guids)], stdout=subprocess.DEVNULL)

    s = json.loads((out / "tgraph_summary.json").read_text())
    assert s["num_tasks"] == 3
    assert s["cudaMalloc_by_category_mib"] == {"intermediate": 0.094, "shuffled_weight_copy": 1.0}
    assert s["dead_buffers"] == ["all_reduce_buf"]
    assert s["annotated_graph"]["layers"] == 3 and s["annotated_graph"]["edges"] == 2
    assert (tg / "annotated_graph.txt").read_text().startswith("AnnotatedGraph:")
    rows = {r["tensor"]: r for r in csv.DictReader(open(out / "tensors.csv"))}
    assert rows["rmsnorm_out"]["producer_tasks"] == "1" and rows["rmsnorm_out"]["consumer_tasks"] == "1"
    assert rows["embed_out"]["category"] == "torch_tensor"
    assert rows["rmsnorm_out"]["guid"] == "1" and rows["embed_out"]["guid"] == ""
    assert rows["all_reduce_buf"]["purpose"].startswith("intermediate buffer allocated but unused")
    assert rows["layer_0_qkv_proj"]["purpose"].startswith("shuffled weight copy")
    edges = list(csv.DictReader(open(out / "annotated_edges.csv")))
    assert edges == [{"edge": "0", "producer_layer": "0", "producer_out_slot": "0", "consumer_layer": "1",
                      "consumer_in_slot": "0", "guid": "1", "tensor": "rmsnorm_out", "flags": ""}]
