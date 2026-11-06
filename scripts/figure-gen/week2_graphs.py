"""Week-2 graph figures (docs/week2.md 2.3): operator graph, collapsed task graph, one layer in full, lifetimes.

Requires: Python 3.8+, numpy, matplotlib >= 3.5, no GPU; Graphviz `dot` only to render .dot to .pdf (skipped
with a note when `dot` is not on PATH; render later with `dot -Tpdf x.dot -o x.pdf`). Run from anywhere:
    python scripts/figure-gen/week2_graphs.py <tgraph_dir> <week1_tables_dir> <lifetimes_tables_dir> <out_dir>
                                              [--layer K ...] [--name NAME]
<tgraph_dir>          experiments/<model>_<date>/tgraphs/<run>/ (task_graph_rank0.json, test_rank0.cu)
<week1_tables_dir>    tables/<run>/ from analyze_task_graph.py (annotated_edges.csv, tensors.csv)
<lifetimes_tables_dir> tables/<run>/ from limo.lifetimes (lifetimes.csv, lifetimes_summary.json)
Writes into <out_dir> (figures/week2/): <name>_operator_graph.dot, <name>_task_graph.dot,
<name>_layer<K>_tasks.dot (one per --layer), <name>_lifetimes.pdf, and a .pdf per .dot when `dot` exists.

MPK operators ("layers" in annotated_graph.txt) are mapped to ASAP levels of the task DAG: the script asserts
that every level has one task type and that every operator-graph edge's tensor is written at the producer's
level and read at the consumer's (true for the dense Qwen3 chain graphs; no fork groups). An operator's
transformer layer is the layer_<i>_ weight it reads, or the one of its neighbours if it reads none
(SILU_MUL); operators before the first layer are "embed", after the last "head".
"""
import argparse
import collections
import csv
import json
import os
import re
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from limo.tgraph import DTYPE_BYTES, TaskGraph  # noqa: E402

# Reference categorical palette (dataviz skill, light mode), fixed order; same as week1_figures.py.
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
FAMILY = [("norm", ("RMS_NORM",)), ("linear", ("LINEAR", "LINEAR_WITH_RESIDUAL")),
          ("attention", ("PAGED_ATTENTION_1", "PAGED_ATTENTION_2", "SINGLE_BATCH_EXTEND_ATTENTION")),
          ("activation", ("SILU_MUL",)), ("embed / argmax", ("EMBEDDING", "ARGMAX_PARTIAL", "ARGMAX_REDUCE"))]
TYPE_COLOR = {t: S[i] for i, (_, ts) in enumerate(FAMILY) for t in ts}
# Buffer roles for the lifetime chart (identity -> categorical, fixed order)
ROLE = [("residual stream", ("embed_out", "attn_proj_out", "mlp_out")), ("norm", ("rmsnorm_out",)),
        ("attention", ("attn_in", "attn_out")), ("MLP", ("mlp_mid", "silu_mul_out")),
        ("output layer", ("argmax_in", "argmax_part_value", "argmax_part_index"))]
ROLE_COLOR = {n: S[i] for i, (_, ns) in enumerate(ROLE) for n in ns}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


def tint(hex_color, alpha="40"):
    return hex_color + alpha  # Graphviz #RRGGBBAA: light fill, black text stays readable


def fmt_bytes(n):
    for unit, s in (("MiB", 2**20), ("KiB", 2**10)):
        if n >= s:
            return f"{n / s:.3g} {unit}"
    return f"{n} B"


def q(s):
    return '"' + str(s).replace('"', r'\"').replace("\n", r"\n") + '"'


def operators(g):
    """[{level, type, tasks, layer}] per ASAP level, with the transformer layer of each operator."""
    by = collections.defaultdict(list)
    for t in g.tasks:
        if t.inputs or t.outputs:
            by[g.level[t.idx]].append(t)
    ops = []
    for lvl in sorted(by):
        types = {t.name for t in by[lvl]}
        assert len(types) == 1, f"level {lvl} mixes task types {types}; operator <-> level mapping does not hold"
        lays = {int(m.group(1)) for t in by[lvl] for x in t.inputs if (m := re.match(r"layer_(\d+)_", x.tensor))}
        ops.append({"level": lvl, "type": types.pop(), "tasks": by[lvl], "layer": lays.pop() if len(lays) == 1 else None})
    known = [i for i, o in enumerate(ops) if o["layer"] is not None]
    for i, o in enumerate(ops):
        if o["layer"] is None:
            prev = max((k for k in known if k < i), default=None)
            nxt = min((k for k in known if k > i), default=None)
            if prev is None:
                o["layer"] = "embed"
            elif nxt is None:
                o["layer"] = "head"
            elif ops[prev]["layer"] == ops[nxt]["layer"]:
                o["layer"] = ops[prev]["layer"]
            else:
                o["layer"] = ops[prev]["layer"]  # trailing op of a layer (no weight), e.g. a residual add
    return ops


def spans(tasks, side):
    """{tensor: (min start, max end)} over the tasks' inputs or outputs."""
    out = {}
    for t in tasks:
        for x in getattr(t, side):
            a, b = out.get(x.tensor, (x.offset, x.end))
            out[x.tensor] = (min(a, x.offset), max(b, x.end))
    return out


def clusters(lines, items, body):
    """Group `items` (op dicts) into one `subgraph cluster` per transformer layer."""
    by = collections.OrderedDict()
    for o in items:
        by.setdefault(o["layer"], []).append(o)
    for lay, os_ in by.items():
        name = f"layer {lay}" if isinstance(lay, int) else lay
        lines.append(f"  subgraph cluster_{lay} {{ label={q(name)}; color=\"#bdbdbd\"; fontcolor=\"{MUTED}\";")
        for o in os_:
            lines.extend("    " + s for s in body(o))
        lines.append("  }")


def legend(lines):
    rows = "".join(f'<tr><td bgcolor="{tint(S[i], "80")}">  </td><td align="left">{n}</td></tr>'
                   for i, (n, _) in enumerate(FAMILY))
    lines.append(f'  legend [shape=plaintext, style=solid, label=<<table border="0" cellspacing="2">{rows}</table>>];')


def operator_graph(g, ops, edges_csv, tensors_csv, path):
    sizes = {r["tensor"]: r["cudaMalloc_bytes"] for r in csv.DictReader(open(tensors_csv))}
    edges, seen = [], set()
    for r in csv.DictReader(open(edges_csv)):
        if r["edge"] in seen:  # annotated_graph.txt prints each edge twice; keep one
            continue
        seen.add(r["edge"])
        edges.append(r)
    lvl = {o["level"]: o for o in ops}
    for e in edges:  # operator k == ASAP level k
        p, c = lvl[int(e["producer_layer"])], lvl[int(e["consumer_layer"])]
        assert any(x.tensor == e["tensor"] for t in p["tasks"] for x in t.outputs), e
        assert any(x.tensor == e["tensor"] for t in c["tasks"] for x in t.inputs), e
    lines = ["digraph operators {", "  rankdir=TB; node [shape=box, style=\"rounded,filled\", fontname=Helvetica,"
             " fontsize=10]; edge [fontname=Helvetica, fontsize=8, color=\"#8a8a8a\"];"]
    legend(lines)
    clusters(lines, ops, lambda o: [f"op{o['level']} [label={q(str(o['level']) + ': ' + o['type'] + chr(10) + str(len(o['tasks'])) + ' tasks')}, "
                                    f"fillcolor={q(tint(TYPE_COLOR.get(o['type'], '#9e9e9e')))}];"])
    for e in edges:
        size = sizes.get(e["tensor"]) or ""
        label = e["tensor"] + (f"\n{fmt_bytes(int(size))}" if size else "")
        style = ", style=dashed, constraint=false" if "STRIPPED" in e["flags"] else ""
        lines.append(f"  op{e['producer_layer']} -> op{e['consumer_layer']} [label={q(label)}{style}];")
    lines.append("}")
    open(path, "w").write("\n".join(lines) + "\n")
    return len(edges)


def task_graph(g, ops, path):
    """One node per operator, i.e. per (transformer layer, task type, position in the layer): merging the two
    RMS_NORM or four LINEAR operators of a layer into one (layer, type) node would draw cycles. One diamond per
    group of events with the same producer and consumer operators, labelled with event and trigger counts."""
    op_of = {t.idx: o["level"] for o in ops for t in o["tasks"]}
    lines = ["digraph tasks_collapsed {", "  rankdir=TB; node [fontname=Helvetica, fontsize=9]; "
             "edge [color=\"#8a8a8a\", arrowsize=0.6];"]
    legend(lines)
    groups = collections.defaultdict(set)  # (producer op, consumer ops) -> events
    for e, waiters in g.waiters.items():
        prods = {op_of[t] for t in g.triggers.get(e, []) if t in op_of}
        cons = tuple(sorted({op_of[t] for t in waiters if t in op_of}))
        for p in prods:
            groups[(p, cons)].add(e)
    groups = sorted(groups.items())

    def body(o):  # the operator plus the event diamonds it triggers, so each layer stacks vertically
        w = spans(o["tasks"], "outputs")
        span = "\n".join(f"{n} [{a}, {b})" for n, (a, b) in sorted(w.items()))
        out = [f"op{o['level']} [shape=box, style=\"rounded,filled\", fillcolor={q(tint(TYPE_COLOR.get(o['type'], '#9e9e9e')))}, "
               f"label={q(o['type'] + chr(10) + str(len(o['tasks'])) + ' tasks' + chr(10) + span)}];"]
        for i, ((p, cons), evs) in enumerate(groups):
            if p == o["level"]:
                trig = sum(g.events[e].num_triggers for e in evs)
                out.append(f"ev{i} [shape=diamond, width=0.25, height=0.25, style=filled, fillcolor=\"#eeeeee\", "
                           f"fontsize=7, label={q(f'{len(evs)} ev' + chr(10) + f'{trig} trig')}];")
        return out
    clusters(lines, ops, body)
    for i, ((p, cons), evs) in enumerate(groups):
        lines.append(f"  op{p} -> ev{i};")
        lines.extend(f"  ev{i} -> op{c};" for c in cons)
    lines.append("}")
    open(path, "w").write("\n".join(lines) + "\n")


def layer_tasks(g, ops, layer, path):
    """Every task of one transformer layer plus the events between them (node content as MPK's
    scripts/display_task_graph.py: index, inputs/outputs with element offsets, type, variant)."""
    mine = [o for o in ops if o["layer"] == layer]
    assert mine, f"no operators in layer {layer}"
    tasks = [t for o in mine for t in o["tasks"]]
    ids = {t.idx for t in tasks}
    lines = ["digraph layer_tasks {", "  rankdir=LR; node [fontname=Helvetica, fontsize=7]; "
             "edge [color=\"#8a8a8a\", arrowsize=0.5];"]
    events = set()
    for t in tasks:
        def io_s(kind, xs):
            return "\n".join(f"{kind}: {x.tensor} + {x.offset // DTYPE_BYTES.get(x.dtype, 1)}" for x in xs)
        label = f"task {t.idx}\n{io_s('in', t.inputs)}\n{io_s('out', t.outputs)}\n{t.name}\nvariant {t.variant_id}"
        lines.append(f"  t{t.idx} [shape=box, style=filled, fillcolor={q(tint(TYPE_COLOR.get(t.name, '#9e9e9e')))}, "
                     f"label={q(label)}];")
        for e, edge in ((t.depends, f"  e{t.depends} -> t{t.idx};"), (t.trigger, f"  t{t.idx} -> e{t.trigger};")):
            if e is not None:
                events.add(e)
                lines.append(edge)
    for e in sorted(events):
        ev = g.events[e]
        inside = all(t in ids for t in g.triggers.get(e, [])) and all(t in ids for t in g.waiters.get(e, []))
        lines.append(f"  e{e} [shape=diamond, style=filled, fillcolor={q('#eeeeee' if inside else '#ffffff')}, "
                     f"label={q(f'event {e}' + chr(10) + f'{ev.num_triggers} trig')}];")
    lines.append("}")
    open(path, "w").write("\n".join(lines) + "\n")
    return len(tasks), len(events)


def lifetime_chart(lifetimes_csv, summary_json, title, path):
    rows = list(csv.DictReader(open(lifetimes_csv)))
    s = json.load(open(summary_json))
    curve = s["live_bytes_by_level"]
    rows.sort(key=lambda r: (int(r["level_first"]), r["tensor"]))
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(7.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for i, r in enumerate(rows):
        lo, hi = int(r["level_first"]), int(r["level_last"])
        ax.barh(i, hi - lo + 1, left=lo - 0.5, height=0.8, color=ROLE_COLOR.get(r["tensor"], "#9e9e9e"), lw=0)
    ax.set_ylim(len(rows) - 0.5 + 1, -1.5)
    ax.set_ylabel(f"value (tensor version), {len(rows)} total", color=INK)
    ax.set_yticks([])
    ax.legend(handles=[Patch(color=S[i], label=n) for i, (n, _) in enumerate(ROLE)], loc="lower left",
              fontsize=8, frameon=False, ncol=3)
    mib = [c / 2**20 for c in curve]
    bx.step(range(len(mib)), mib, where="mid", color=S[0], lw=2)
    pk, pl = s["peak_live_bytes"] / 2**20, s["peak_level"]
    bx.plot([pl], [pk], "o", ms=8, color=S[0], mec="white", mew=2, zorder=3)
    bx.annotate(f"peak {pk:.3f} MiB at level {pl}\n({', '.join(s['live_at_peak'])})", (pl, pk),
                xytext=(-12, -4), textcoords="offset points", ha="right", va="top", fontsize=8, color=INK)
    for val, lab in ((s["sum_cudaMalloc_intermediate_bytes"], "sum of cudaMalloc"),
                     (s["pooled_buffer_bytes"], "pooled")):
        bx.axhline(val / 2**20, color=MUTED, lw=1, ls=":" if lab == "pooled" else "--")
        bx.text(0, val / 2**20, f" {lab} {val / 2**20:.3f} MiB", va="bottom", fontsize=8, color=MUTED)
    head = min((int(r["level_first"]) for r in rows if r["tensor"] in dict(ROLE)["output layer"]), default=len(mib))
    if 0 < head < len(mib):
        body = max(mib[:head])
        bx.annotate(f"max before the output layer {fmt_bytes(round(body * 2**20))} (level {mib.index(body)})",
                    (mib.index(body), body), xytext=(4, 14), textcoords="offset points", fontsize=8, color=INK,
                    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    bx.set_ylim(0, s["sum_cudaMalloc_intermediate_bytes"] / 2**20 * 1.25)
    bx.set_ylabel("live MiB", color=INK)
    bx.set_xlabel("ASAP level of the task DAG (one MPK operator per level)", color=INK)
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(colors=MUTED, labelsize=8)
        a.grid(axis="x", color=GRID, lw=0.6)
        a.set_axisbelow(True)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def render(dot_path):
    if shutil.which("dot"):
        subprocess.check_call(["dot", "-Tpdf", dot_path, "-o", dot_path[:-4] + ".pdf"])
        return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tgraph_dir")
    ap.add_argument("week1_tables_dir")
    ap.add_argument("lifetimes_tables_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--layer", type=int, action="append", default=[], help="transformer layer to draw in full")
    ap.add_argument("--name", default=None, help="file prefix (default <model>_<run> from the lifetimes summary)")
    args = ap.parse_args()
    summ = json.load(open(os.path.join(args.lifetimes_tables_dir, "lifetimes_summary.json")))
    name = args.name or f"{summ['model']}_{summ['run']}"
    os.makedirs(args.out_dir, exist_ok=True)
    g = TaskGraph.load(args.tgraph_dir)
    ops = operators(g)
    out = lambda suffix: os.path.join(args.out_dir, f"{name}_{suffix}")
    dots = [out("operator_graph.dot"), out("task_graph.dot")]
    n_edges = operator_graph(g, ops, os.path.join(args.week1_tables_dir, "annotated_edges.csv"),
                             os.path.join(args.week1_tables_dir, "tensors.csv"), dots[0])
    task_graph(g, ops, dots[1])
    print(f"operators {len(ops)}, operator-graph edges {n_edges}, transformer layers "
          f"{len({o['layer'] for o in ops if isinstance(o['layer'], int)})}")
    for k in args.layer:
        dots.append(out(f"layer{k}_tasks.dot"))
        print(f"layer {k}: tasks, events = {layer_tasks(g, ops, k, dots[-1])}")
    lifetime_chart(os.path.join(args.lifetimes_tables_dir, "lifetimes.csv"),
                   os.path.join(args.lifetimes_tables_dir, "lifetimes_summary.json"),
                   f"{summ['model']} {summ['run']} (T={summ['T_batched_tokens']}): intermediate values by ASAP level",
                   out("lifetimes.pdf"))
    rendered = [render(d) for d in dots]
    print("wrote", ", ".join(os.path.basename(d) for d in dots + [out("lifetimes.pdf")]))
    if not all(rendered):
        print("`dot` not on PATH: left .dot only; render with `dot -Tpdf <f>.dot -o <f>.pdf`")


if __name__ == "__main__":
    main()
