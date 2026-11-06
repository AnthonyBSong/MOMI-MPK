"""Summarize an MPK task graph (task_graph_rank0.json) + generated kernel (.cu).

Requires: Python 3.8+, no GPU. Usage:
    python analyze_task_graph.py <tgraph_dir> <out_dir> [--run-log run.log] [--guid-map tensor_guids.json]

<tgraph_dir> is experiments/<model>_<date>/tgraphs/<run>/ (from --output-dir). Writes into <out_dir>
(normally .../tables/<run>/): tgraph_summary.json, tensors.csv. With --run-log, the annotated-graph
dump that MIRAGE_DUMP_ANNOTATED_GRAPH=1 prints to stderr is copied to <tgraph_dir>/annotated_graph.txt
and its layer/edge counts are added to the summary. With --guid-map (MPK's guid -> name map saved by
scripts/experiments/run_measured.py), tensors.csv gets a guid column and the annotated-graph edges are
written with tensor names to annotated_edges.csv.

Outputs:
  * task counts by type, event counts, first tasks
  * per-tensor producer/consumer task counts (by base_ptr name in the JSON)
  * static allocation inventory: every cudaMalloc(&name, bytes) in the generated .cu
    (MPK intermediates + shuffled weight copies), grouped by category
  * tensors.csv  (one row per tensor: name, guid, purpose, bytes, #producer tasks, #consumer tasks)
  * annotated_edges.csv (producer layer -> consumer layer, guid, tensor name)
  * split-KV scratch (lse + attn_out_tmp) when present
"""
import argparse
import collections
import csv
import glob
import json
import os
import re

# include/mirage/persistent_kernel/runtime_header.h (A100-relevant subset)
TASK_NAMES = {
    0: "TERMINATE", 10: "BEGIN_TASK_GRAPH", 101: "EMBEDDING", 102: "RMS_NORM_LINEAR",
    103: "ATTENTION_1", 104: "ATTENTION_2", 105: "SILU_MUL_LINEAR_WITH_RESIDUAL",
    106: "ALLREDUCE", 107: "REDUCE", 108: "LINEAR_WITH_RESIDUAL", 109: "ARGMAX",
    110: "ARGMAX_PARTIAL", 111: "ARGMAX_REDUCE", 115: "SINGLE_BATCH_EXTEND_ATTENTION",
    116: "PAGED_ATTENTION_1", 117: "PAGED_ATTENTION_2", 118: "SILU_MUL", 119: "RMS_NORM",
    120: "LINEAR", 121: "IDENTITY",
}


# include/mirage/persistent_kernel/runtime_header.h, enum EventType
EVENT_NAMES = {900: "EVENT_EMPTY", 901: "EVENT_LAUNCH_TASKS", 902: "EVENT_LAUNCH_MASSIVE_TASKS",
               903: "EVENT_LAUNCH_DEPENDENT_TASKS", 910: "EVENT_END_OF_TASK_GRAPH", 911: "EVENT_TERMINATION"}


def gib(x):
    return round(x / 2**30, 4)


def mib(x):
    return round(x / 2**20, 3)


def category(name):
    if re.search(r"_(qkv|gatedup)_proj$", name):
        return "shuffled_weight_copy"
    return "intermediate"


PURPOSE_RULES = [
    (r"_(qkv|gatedup)_proj$", "shuffled weight copy (MPK cudaMalloc + copy; original stays resident)"),
    (r"^layer_\d+_(q|k|v|o|gate|up|down)_proj$", "model weight (attached torch tensor)"),
    (r"^layer_\d+_(input_layernorm|post_attn_layernorm|q_norm|k_norm)$", "model weight (attached torch tensor)"),
    (r"^(embed_tokens|model_norm_weight)$", "model weight (attached torch tensor)"),
    (r"^lm_head$", "LM head weight padded to 153600 rows (separate torch copy of the tied embedding)"),
    (r"^layer_\d+_(k|v)_cache$", "KV cache page pool for one layer (torch tensor)"),
    (r"^(cos|sin)_position_embedding$", "rotary position table (torch tensor)"),
    (r"^(input_token|output_token)$", "token input/output buffer (torch tensor)"),
]


def purpose(name, malloc_bytes, used):
    for pattern, text in PURPOSE_RULES:
        if re.search(pattern, name):
            return text
    if malloc_bytes is not None:
        return "intermediate activation buffer (MPK cudaMalloc)" if used else \
            "intermediate buffer allocated but unused at world size 1 (MPK cudaMalloc)"
    return "other runtime tensor"


MALLOC_RE = re.compile(r"cudaMalloc\(&(\w+),\s*(\d+)\)")
EDGE_RE = re.compile(r"\[(\d+)\] (\d+):(\d+) -> (\d+):(\d+) guid=(\d+)(.*)")


def write_edges(dump, guid_names, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["edge", "producer_layer", "producer_out_slot", "consumer_layer", "consumer_in_slot",
                    "guid", "tensor", "flags"])
        for line in dump.splitlines():
            m = EDGE_RE.search(line)
            if m:
                e, pl, ps, cl, cs, g, flags = m.groups()
                w.writerow([e, pl, ps, cl, cs, g, guid_names.get(g, ""), flags.strip()])


def extract_annotated_graph(log_path):
    """Return the AnnotatedGraph block printed to stderr, or '' if absent."""
    lines, keep = [], False
    for line in open(log_path, errors="replace"):
        if line.startswith("AnnotatedGraph:"):
            keep = True
        elif keep and not line.startswith(" "):
            break
        if keep:
            lines.append(line)
    return "".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tgraph_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--run-log", default=None)
    ap.add_argument("--guid-map", default=None)
    ap.add_argument("--no-copy-annotations", action="store_true",
                    help="read annotations from run log without writing to raw inputs")
    args = ap.parse_args()
    guid_names = json.load(open(args.guid_map)) if args.guid_map else {}
    name_guids = collections.defaultdict(list)
    for g, n in guid_names.items():
        name_guids[n.replace(".", "_")].append(g)
    d = args.tgraph_dir
    os.makedirs(args.out_dir, exist_ok=True)
    graph = json.load(open(os.path.join(d, "task_graph_rank0.json")))
    cu_files = [os.path.join(d, "test_rank0.cu")]

    tasks = graph["all_tasks"]
    by_type = collections.Counter(TASK_NAMES.get(t["task_type"], str(t["task_type"])) for t in tasks)

    producers = collections.Counter()
    consumers = collections.Counter()
    for t in tasks:
        for x in t["inputs"] or []:
            consumers[x["base_ptr"]] += 1
        for x in t["outputs"] or []:
            producers[x["base_ptr"]] += 1

    mallocs = {}
    for cu in cu_files:
        for name, size in MALLOC_RE.findall(open(cu).read()):
            mallocs[name] = int(size)
    by_cat = collections.defaultdict(int)
    for n, s in mallocs.items():
        by_cat[category(n)] += s

    summary = {
        "num_tasks": len(tasks),
        "tasks_by_type": dict(by_type.most_common()),
        "num_events": len(graph["all_events"]),
        "events_by_type": dict(collections.Counter(EVENT_NAMES.get(e["event_type"], str(e["event_type"]))
                                                   for e in graph["all_events"])),
        "num_first_tasks": len(graph["first_tasks"]),
        "num_tensors_referenced": len(set(producers) | set(consumers)),
        "cudaMalloc_total_gib": gib(sum(mallocs.values())),
        "cudaMalloc_by_category_mib": {k: mib(v) for k, v in by_cat.items()},
        "intermediate_buffers_mib": {n: mib(s) for n, s in sorted(mallocs.items(), key=lambda kv: -kv[1])
                                     if category(n) == "intermediate"},
        "num_shuffled_weight_copies": sum(1 for n in mallocs if category(n) == "shuffled_weight_copy"),
        "dead_buffers": sorted(n for n in mallocs if category(n) == "intermediate"
                               and producers[n] == 0 and consumers[n] == 0),
    }
    split_kv = [n for n in ("lse", "attn_out_tmp") if n in mallocs]
    summary["split_kv_scratch"] = {
        "mib": mib(sum(mallocs[n] for n in split_kv)),
        "used": any(producers[n] or consumers[n] for n in split_kv),
    }
    meta_path = os.path.join(d, "kernel_metadata_rank0.json")
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        summary["kernel_config"] = {k: meta[k] for k in (
            "max_seq_length", "max_num_batched_requests", "max_num_batched_tokens",
            "max_num_pages", "page_size", "cuda_cc") if k in meta}
    dump = extract_annotated_graph(args.run_log) if args.run_log else ""
    if dump and not args.no_copy_annotations:
        with open(os.path.join(d, "annotated_graph.txt"), "w") as f:
            f.write(dump)
    elif not dump and os.path.exists(os.path.join(d, "annotated_graph.txt")):
        dump = open(os.path.join(d, "annotated_graph.txt")).read()
    if dump:
        write_edges(dump, guid_names, os.path.join(args.out_dir, "annotated_edges.csv"))
        # MPK numbers tensors with one process-wide counter in creation order, so a guid list is only valid
        # for runs that create the same tensors in the same order; check before trusting the join.
        missing = sorted({g for g in re.findall(r"guid=(\d+)", dump) if guid_names and g not in guid_names})
        if missing:
            print(f"WARNING: {len(missing)} operator-graph guids are not in the guid map, e.g. {missing[:3]}")
        summary["guid_map_check"] = "no map" if not guid_names else ("ok" if not missing else f"{len(missing)} missing")
        m = re.match(r"AnnotatedGraph: (\d+) layers, (\d+) edges \((\d+) residuals stripped\), "
                     r"(\d+) fork groups, (\d+) join groups", dump)
        if m:
            summary["annotated_graph"] = dict(zip(
                ["layers", "edges", "residuals_stripped", "fork_groups", "join_groups"],
                map(int, m.groups())))

    with open(os.path.join(args.out_dir, "tensors.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tensor", "guid", "purpose", "cudaMalloc_bytes", "category", "producer_tasks",
                    "consumer_tasks"])
        for n in sorted(set(producers) | set(consumers) | set(mallocs)):
            used = bool(producers[n] or consumers[n])
            w.writerow([n, ";".join(name_guids.get(n, [])), purpose(n, mallocs.get(n), used),
                        mallocs.get(n, ""), category(n) if n in mallocs else "torch_tensor",
                        producers[n], consumers[n]])

    with open(os.path.join(args.out_dir, "tgraph_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
