"""Paper-style task-graph figures: linearized layout, task/event fan-in, per-layer dataflow, lifetimes, live bytes.

Requires: Python 3.8+, numpy, matplotlib (no Graphviz, no GPU). Usage:
    python scripts/figure-gen/tgraph_paper_figs.py <tgraph_dir> <lifetimes_tables_dir> <out_dir> [--layer K] [--name N]

<tgraph_dir>           experiments/<model>_<date>/tgraphs/<run>/ (task_graph_rank0.json, test_rank0.cu)
<lifetimes_tables_dir> tables/<run>/ from limo.lifetimes (lifetimes.csv, lifetimes_summary.json)
Writes <name>_{linearized,fanin,dataflow,lifetimes,live_bytes}.{pdf,png} and <name>_producers_consumers.csv.

Conventions follow the MPK paper (arXiv 2512.22219, Fig. 5f and Fig. 7): tasks are boxes, events are circles;
in the linearized layout every event launches one contiguous task range [first_task_id, last_task_id).
Layer k = the ASAP levels whose tasks read layer_<k>_ tensors (SILU_MUL, which reads none, joins the level
before). Every number is computed from limo.tgraph / limo.lifetimes; labels are short on purpose.
"""
import argparse
import collections
import csv
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from limo.tgraph import TaskGraph  # noqa: E402

# Reference categorical palette (dataviz skill, light mode), fixed order; same as week2_graphs.py.
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID, EVENT = "#1f1f1f", "#6b6b6b", "#cfcfcf", "#4a4a4a"
FAMILY = {"RMS_NORM": 0, "LINEAR": 1, "LINEAR_WITH_RESIDUAL": 1, "PAGED_ATTENTION_1": 2,
          "PAGED_ATTENTION_2": 2, "SILU_MUL": 3, "EMBEDDING": 4, "ARGMAX_PARTIAL": 4, "ARGMAX_REDUCE": 4}
# Short operator names from the weight a task reads (suffix after layer_<k>_)
OPNAME = {"input_layernorm": "RMSNorm", "qkv_proj": "QKV", "o_proj": "O-proj +res",
          "post_attn_layernorm": "RMSNorm", "gatedup_proj": "Gate/Up", "down_proj": "Down +res"}
ROLE_ORDER = ["embed_out", "rmsnorm_out", "attn_in", "attn_out", "attn_proj_out", "mlp_mid", "silu_mul_out",
              "mlp_out", "argmax_in", "argmax_part_value", "argmax_part_index"]
ROLE_COLOR = {"embed_out": S[4], "attn_proj_out": S[4], "mlp_out": S[4], "rmsnorm_out": S[0],
              "attn_in": S[2], "attn_out": S[2], "mlp_mid": S[3], "silu_mul_out": S[3],
              "argmax_in": S[6], "argmax_part_value": S[6], "argmax_part_index": S[6]}
MONO = dict(family="DejaVu Sans Mono", fontsize=8.5, color=INK)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def color(task_name):
    return S[FAMILY.get(task_name, 7)]


def kib(n):
    return f"{n / 2**20:.2f} MiB" if n >= 2**20 else f"{n / 2**10:.3g} KiB" if n >= 2**10 else f"{n} B"


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def arrow(ax, p, q, c=EVENT, lw=0.9, scale=8, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=scale, color=c, lw=lw, linestyle=ls,
                                 shrinkA=0, shrinkB=0, zorder=2))


def events_at(ax, xs, ys, size=150):
    """Events as round markers (screen-sized, so they stay circles whatever the axis aspect)."""
    ax.scatter(xs, ys, s=size, facecolor="white", edgecolor=EVENT, linewidth=1.2, zorder=4)


# ------------------------------------------------------------------ structure
class Groups:
    """One group per ASAP level (every level holds one task type in the dense Qwen3 graphs)."""

    def __init__(self, g):
        self.g = g
        by_level = collections.defaultdict(list)
        for t in g.tasks:
            if t.inputs or t.outputs:
                by_level[g.level[t.idx]].append(t.idx)
        self.levels = sorted(by_level)
        self.tasks = {lv: sorted(by_level[lv]) for lv in self.levels}
        self.layer, self.op = {}, {}
        for lv in self.levels:
            t = g.tasks[self.tasks[lv][0]]
            assert len({g.tasks[i].type for i in self.tasks[lv]}) == 1, f"level {lv} mixes task types"
            ms = [m for m in (re.match(r"layer_(\d+)_(.+)", x.tensor) for x in t.inputs) if m]
            named = [m for m in ms if m.group(2) in OPNAME]
            if named:
                self.layer[lv], self.op[lv] = int(named[0].group(1)), OPNAME[named[0].group(2)]
            else:
                if ms:  # attention reads layer_<k>_k_cache etc.
                    self.layer[lv] = int(ms[0].group(1))
                self.op[lv] = {"EMBEDDING": "Embed", "ARGMAX_PARTIAL": "Argmax part", "ARGMAX_REDUCE": "Argmax",
                               "LINEAR": "lm_head", "RMS_NORM": "RMSNorm", "SILU_MUL": "SiLU*mul",
                               "PAGED_ATTENTION_1": "Attention", "PAGED_ATTENTION_2": "Attention"}.get(t.name, t.name)
        for lv in self.levels:  # SILU_MUL: same layer as the level before
            if lv not in self.layer and self.op[lv] == "SiLU*mul" and lv - 1 in self.layer:
                self.layer[lv] = self.layer[lv - 1]

    def layer_levels(self, k):
        return [lv for lv in self.levels if self.layer.get(lv) == k]

    def name(self, lv):
        return self.g.tasks[self.tasks[lv][0]].name

    def out_tensor(self, lv):
        return self.g.tasks[self.tasks[lv][0]].outputs[0].tensor


def launching(g, tasks):
    """Events whose launch range lies inside the contiguous task list `tasks`."""
    lo, hi = tasks[0], tasks[-1] + 1
    return [e for e in g.events if e.name == "EVENT_EMPTY" and lo <= e.first_task < e.last_task <= hi]


def g_bytes(g, tensor):
    return g.mallocs.get(tensor) or max(x.end for t in g.tasks for x in t.outputs if x.tensor == tensor)


# ------------------------------------------------------------------ fig 1: linearized layout (Fig. 5f style)
def fig_linearized(G, k, out, name):
    g, lvs = G.g, G.layer_levels(k)
    n = len(lvs)
    w, gap = 1.3, 0.3
    x0 = [i * (w + gap) for i in range(n)]
    fig, ax = plt.subplots(figsize=(1.55 * n + 0.6, 4.2))
    ax.set_xlim(-0.6, x0[-1] + w + 0.2)
    ax.set_ylim(-1.15, 3.35)
    ax.axis("off")
    by, bh, ey = 0.0, 0.9, 2.3
    nev = 0
    for i, lv in enumerate(lvs):
        ts, c = G.tasks[lv], color(G.name(lv))
        ax.add_patch(FancyBboxPatch((x0[i], by), w, bh, boxstyle="round,pad=0,rounding_size=0.08",
                                    facecolor=c, alpha=0.18, edgecolor=c, lw=1.4))
        ax.text(x0[i] + w / 2, by + 0.58, G.op[lv], ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(x0[i] + w / 2, by + 0.28, f"x{len(ts)}", ha="center", va="center", fontsize=9, color=MUTED)
        ax.text(x0[i] + w / 2, by - 0.18, f"[{ts[0]}, {ts[-1] + 1})", ha="center", va="top", fontsize=8.5,
                color=MUTED, family="DejaVu Sans Mono")
        es = launching(g, ts)
        nev += len(es)
        if not es:
            continue
        shown = es if len(es) <= 8 else es[:8]
        if len(es) == 1:
            exs = [x0[i] + w / 2]
            ax.plot([x0[i] + 0.06, x0[i] + 0.06, x0[i] + w - 0.06, x0[i] + w - 0.06],
                    [by + bh + 0.06, by + bh + 0.16, by + bh + 0.16, by + bh + 0.06], color=EVENT, lw=1)
            arrow(ax, (exs[0], ey - 0.17), (exs[0], by + bh + 0.17))
        else:
            exs = [x0[i] + w * (j + 0.5) / len(shown) for j in range(len(shown))]
            for x in exs:
                arrow(ax, (x, ey - 0.12), (x, by + bh + 0.04), lw=0.7, scale=6)
        if i > 0:  # triggers: previous group's tasks -> these events
            for x in exs:
                ax.plot([x0[i - 1] + w - 0.1, x], [by + bh, ey], color=GRID, lw=0.8, zorder=1)
        events_at(ax, exs, [ey] * len(exs), size=150 if len(es) == 1 else 55)
        trig = sorted({e.num_triggers for e in es})
        lab = (f"1 event\n{trig[0]} in" if len(es) == 1 else
               f"{len(es)} events\n{'/'.join(map(str, trig))} in each")
        ax.text(sum(exs) / len(exs), ey + 0.3, lab, ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.text(-0.5, by + bh / 2, "tasks", ha="right", va="center", fontsize=10, color=MUTED)
    ax.text(-0.5, ey, "events", ha="right", va="center", fontsize=10, color=MUTED)
    ax.text(-0.5, -0.85, "box = task range in array order   [first, last) = task ids   grey = trigger   "
            "arrow = launch   'in' = triggers per event", fontsize=8, color=MUTED)
    ax.set_title(f"Layer {k} linearized: {sum(len(G.tasks[lv]) for lv in lvs)} tasks, {nev} events, "
                 "each event launches one contiguous range", loc="left", fontsize=11, color=INK)
    save(fig, out, f"{name}_linearized")


# ------------------------------------------------------------------ fig 2: task/event fan-in (Fig. 7 style)
def fig_fanin(G, k, out, name):
    g = G.g
    norm, qkv, attn, oproj = G.layer_levels(k)[:4]
    lanes = [sorted(g.triggers[g.tasks[a].depends]) for a in G.tasks[attn]]
    nl = len(lanes)
    fig, ax = plt.subplots(figsize=(12, 0.62 * nl + 1.6))
    H = nl
    ax.set_xlim(-0.3, 11.3)
    ax.set_ylim(-1.3, H + 0.9)
    ax.axis("off")
    ys = [H - 0.5 - i for i in range(nl)]

    def box(x, y, w, h, c):
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor=c, edgecolor="white", lw=0.6, alpha=0.9))

    nn = len(G.tasks[norm])
    ny = [H / 2 + (nn / 2 - 0.5 - i) * 0.55 for i in range(nn)]
    for y in ny:
        box(0, y, 0.9, 0.42, color(G.name(norm)))
    e1 = (1.6, H / 2)
    for y in ny:
        ax.plot([0.9, e1[0]], [y, e1[1]], color=GRID, lw=0.7)
    x0, cw = 2.5, 0.32
    for y, lane in zip(ys, lanes):
        arrow(ax, e1, (x0 - 0.05, y), lw=0.5, c=GRID, scale=6)
        for j, _ in enumerate(lane):
            box(x0 + j * cw, y, cw - 0.04, 0.42, color(G.name(qkv)))
        ex = x0 + len(lane) * cw + 0.45
        ax.plot([x0 + len(lane) * cw, ex], [y, y], color=GRID, lw=0.8)
        arrow(ax, (ex, y), (ex + 0.65, y))
        box(ex + 0.65, y, 1.1, 0.42, color(G.name(attn)))
        events_at(ax, [ex], [y])
    attn_end = ex + 0.65 + 1.1
    e3 = (attn_end + 0.6, H / 2)
    for y in ys:
        ax.plot([attn_end, e3[0]], [y, e3[1]], color=GRID, lw=0.7)
    no = len(G.tasks[oproj])
    oy = [H / 2 + (no / 2 - 0.5 - i) * (H / no) * 0.95 for i in range(no)]
    for y in oy:
        ax.plot([e3[0], e3[0] + 0.7], [e3[1], y], color=GRID, lw=0.5)
        box(e3[0] + 0.7, y, 0.9, (H / no) * 0.7, color(G.name(oproj)))
    events_at(ax, [e1[0], e3[0]], [e1[1], e3[1]])
    hy = H + 0.5
    for x, t, sub in ((0.45, "RMSNorm", f"x{nn}"), (x0 + 4 * cw, "QKV", f"x{len(G.tasks[qkv])}"),
                      (attn_end - 0.55, "Attention", f"x{nl}"), (e3[0] + 1.15, "O-proj +res", f"x{no}")):
        ax.text(x, hy, t, ha="center", fontsize=10, fontweight="bold", color=INK)
        ax.text(x, hy - 0.32, sub, ha="center", fontsize=8.5, color=MUTED)
    for x, t in ((1.6, "rmsnorm_out"), (x0 + 4 * cw + 0.9, "attn_in"), (e3[0], "attn_out")):
        ax.text(x, -0.75, f"{t}\n{kib(g_bytes(g, t))}", ha="center", va="top", fontsize=8.5, color=MUTED,
                family="DejaVu Sans Mono")
    events_at(ax, [9.6], [-1.0], size=90)
    ax.text(9.8, -1.0, "event", va="center", fontsize=8.5, color=MUTED)
    ax.set_title(f"Layer {k}, attention half: each attention task waits on its own event "
                 f"({len(lanes[0])} of the {len(G.tasks[qkv])} QKV tasks)", loc="left", fontsize=11, color=INK)
    save(fig, out, f"{name}_fanin")


# ------------------------------------------------------------------ fig 3: per-layer dataflow (producers/consumers)
def fig_dataflow(G, k, out, name):
    g, lvs = G.g, G.layer_levels(k)
    fig, ax = plt.subplots(figsize=(13.4, 4.6))
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    rows, yrow, xs = [lvs[:4], lvs[4:]], [3.25, 1.05], [1.75, 4.75, 7.75, 10.75]
    pos = {}
    for row, y in zip(rows, yrow):
        for x, lv in zip(xs, row):
            c = color(G.name(lv))
            ax.add_patch(FancyBboxPatch((x - 0.75, y - 0.32), 1.5, 0.64, boxstyle="round,pad=0,rounding_size=0.1",
                                        facecolor=c, alpha=0.18, edgecolor=c, lw=1.4))
            ax.text(x, y + 0.07, G.op[lv], ha="center", va="center", fontsize=10, fontweight="bold", color=INK)
            ax.text(x, y - 0.17, f"x{len(G.tasks[lv])}", ha="center", va="center", fontsize=8.5, color=MUTED)
            pos[lv] = (x, y)

    def labelled(p, q, tensor):
        arrow(ax, (p[0] + 0.77, p[1]), (q[0] - 0.77, q[1]), lw=1, scale=9)
        mx = (p[0] + q[0]) / 2
        ax.text(mx, p[1] + 0.13, tensor, ha="center", va="bottom", **MONO)
        ax.text(mx, p[1] - 0.13, kib(g_bytes(g, tensor)), ha="center", va="top", fontsize=8, color=MUTED)

    for row in rows:
        for a, b in zip(row, row[1:]):
            labelled(pos[a], pos[b], G.out_tensor(a))

    def elbow(pts, c=EVENT, dashed=False, lw=1.0):
        xs_, ys_ = zip(*pts)
        ax.plot(xs_[:-1], ys_[:-1], color=c, lw=lw, linestyle=(0, (4, 3)) if dashed else "-")
        arrow(ax, pts[-2], pts[-1], c=c, lw=lw, scale=9, ls=(0, (4, 3)) if dashed else "-")

    inp = "embed_out" if k == 0 else "mlp_out"
    pa, pb = pos[rows[0][-1]], pos[rows[1][0]]
    ymid = 2.15
    elbow([(pa[0], pa[1] - 0.32), (pa[0], ymid), (pb[0], ymid), (pb[0], pb[1] + 0.32)])
    t = G.out_tensor(rows[0][-1])
    ax.text((pa[0] + pb[0]) / 2, ymid + 0.08, t, ha="center", va="bottom", **MONO)
    ax.text((pa[0] + pb[0]) / 2, ymid - 0.08, kib(g_bytes(g, t)), ha="center", va="top", fontsize=8, color=MUTED)
    p0, o, d = pos[rows[0][0]], pos[rows[0][3]], pos[rows[1][3]]
    elbow([(0.1, p0[1]), (p0[0] - 0.77, p0[1])])
    ax.text(0.1, p0[1] - 0.1, inp, va="top", **MONO)
    ax.text(0.1, p0[1] - 0.36, f"layer {k} input", va="top", fontsize=8, color=MUTED)
    ytop = 4.1
    elbow([(0.5, p0[1]), (0.5, ytop), (o[0], ytop), (o[0], o[1] + 0.32)], c=S[4], dashed=True, lw=1.2)
    ax.text(6.0, ytop + 0.08, f"residual ({inp})", ha="center", va="bottom", fontsize=8.5, color=INK)
    elbow([(d[0] - 0.35, ymid), (d[0] - 0.35, d[1] + 0.32)], c=S[4], dashed=True, lw=1.2)
    ax.text(d[0] - 0.25, (ymid + d[1] + 0.32) / 2, "residual", va="center", fontsize=8.5, color=INK)
    elbow([(d[0] + 0.77, d[1]), (13.35, d[1])])
    ax.text(13.35, d[1] + 0.1, "mlp_out", ha="right", va="bottom", **MONO)
    ax.text(13.35, d[1] - 0.1, f"{kib(g_bytes(g, 'mlp_out'))}, to layer {k + 1}", ha="right", va="top",
            fontsize=8, color=MUTED)
    ax.set_title(f"Layer {k}: who writes and reads each buffer (box = operator, xN = tasks, arrow = buffer)",
                 loc="left", fontsize=11, color=INK)
    save(fig, out, f"{name}_dataflow")


# ------------------------------------------------------------------ fig 4: lifetimes over a few layers
def fig_lifetimes(G, lt_csv, layers, out, name):
    rows = list(csv.DictReader(open(lt_csv)))
    lv_hi = max(lv for lv in G.levels if G.layer.get(lv, -1) in layers) + 1  # first level after the window
    roles = [r for r in ROLE_ORDER if any(x["tensor"] == r and int(x["level_first"]) < lv_hi for x in rows)]
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(roles) + 1.4))
    for i, role in enumerate(roles):
        y = len(roles) - 1 - i
        for x in rows:
            a, b = int(x["level_first"]), int(x["level_last"])
            if x["tensor"] != role or a >= lv_hi:
                continue
            b = min(b, lv_hi - 1)
            ax.add_patch(FancyBboxPatch((a + 0.08, y - 0.3), b - a + 0.84, 0.6,
                                        boxstyle="round,pad=0,rounding_size=0.12",
                                        facecolor=ROLE_COLOR[role], edgecolor="white", lw=1))
        size = next(int(x["bytes"]) for x in rows if x["tensor"] == role)
        ax.text(lv_hi + 0.5, y, kib(size), va="center", fontsize=8.5, color=MUTED)
    for k in layers:
        ls = G.layer_levels(k)
        ax.axvspan(ls[0], ls[-1] + 1, color="#f2f2f2" if k % 2 == 0 else "white", zorder=0)
        ax.text((ls[0] + ls[-1] + 1) / 2, len(roles) - 0.25, f"layer {k}", ha="center", fontsize=9, color=MUTED)
    ax.set_yticks(range(len(roles)))
    ax.set_yticklabels(list(reversed(roles)), family="DejaVu Sans Mono", fontsize=9, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, lv_hi + 2.2)
    ax.set_ylim(-0.6, len(roles) + 0.1)
    ax.set_xticks(range(0, lv_hi + 1, 2))
    ax.set_xlabel("ASAP level (task-DAG depth)")
    ax.spines["left"].set_visible(False)
    ax.set_title("Lifetimes, first write to last read (one bar per version): residual buffers live 5 levels, "
                 "the rest 2", loc="left", fontsize=11, color=INK)
    save(fig, out, f"{name}_lifetimes")


# ------------------------------------------------------------------ fig 5: live bytes over the whole graph
def fig_live(summary_json, out, name):
    s = json.load(open(summary_json))
    curve = s["live_bytes_by_level"]
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.step(range(len(curve)), [max(c, 1) / 2**10 for c in curve], where="post", color=S[0], lw=1.6)
    ax.set_yscale("log")
    ax.set_yticks([16, 64, 256, 1024, 2048])
    ax.set_yticklabels(["16 KiB", "64 KiB", "256 KiB", "1 MiB", "2 MiB"])
    ax.minorticks_off()
    ax.grid(axis="y", color="#e4e4e4", lw=0.6)
    p, pl = s["peak_live_bytes"], s["peak_level"]
    ax.plot([pl], [p / 2**10], "o", color=S[0], ms=6)
    ax.annotate(f"peak {kib(p)}\nargmax_in (logits)", (pl, p / 2**10), xytext=(pl - 30, p / 2**10 * 0.4),
                fontsize=9, color=INK, ha="right", va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    inner = max(curve[1:pl - 2])
    li = max(i for i in range(1, pl - 2) if curve[i] == inner and i < 110)
    ax.annotate(f"per layer max {kib(inner)}", (li + 0.5, inner / 2**10), xytext=(li, inner / 2**10 * 2.6),
                fontsize=9, color=INK, ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    m = s["sum_cudaMalloc_intermediate_bytes"]
    ax.axhline(m / 2**10, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(2, m / 2**10 * 1.12, f"cudaMalloc of intermediates {kib(m)}", fontsize=8.5, color=MUTED)
    ax.set_xlim(0, len(curve))
    ax.set_ylim(10, m / 2**10 * 1.8)
    ax.set_xlabel("ASAP level")
    ax.set_title("Live intermediate bytes per level (log scale): the logits, not the layers, set the peak",
                 loc="left", fontsize=11, color=INK)
    save(fig, out, f"{name}_live_bytes")


# ------------------------------------------------------------------ table
def write_table(G, out, name):
    g = G.g
    seen = collections.OrderedDict()
    for v in g.values():
        if v.version == 0 or (v.tensor not in ROLE_COLOR and v.tensor != "output_token"):
            continue
        e = seen.setdefault(v.tensor, {"bytes": g_bytes(g, v.tensor), "versions": 0, "prod": collections.Counter(),
                                       "cons": collections.Counter(), "apart": set()})
        e["versions"] += 1
        for t in v.writers:
            e["prod"][G.op.get(g.level[t], g.tasks[t].name)] += 1
        for t in v.readers:
            e["cons"][G.op.get(g.level[t], g.tasks[t].name)] += 1
        if v.readers:
            e["apart"].add(max(g.level[t] for t in v.readers) - min(g.level[t] for t in v.writers))
    path = os.path.join(out, f"{name}_producers_consumers.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["buffer", "bytes", "versions", "producer_tasks_total", "consumer_tasks_total", "levels_apart"])
        for b, e in seen.items():
            w.writerow([b, e["bytes"], e["versions"], ";".join(f"{k}:{n}" for k, n in e["prod"].items()),
                        ";".join(f"{k}:{n}" for k, n in e["cons"].items()), ";".join(map(str, sorted(e["apart"])))])
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tgraph_dir")
    ap.add_argument("lifetimes_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    name = a.name or "tg_" + os.path.basename(os.path.normpath(a.tgraph_dir))
    os.makedirs(a.out_dir, exist_ok=True)
    G = Groups(TaskGraph.load(a.tgraph_dir))
    fig_linearized(G, a.layer, a.out_dir, name)
    fig_fanin(G, a.layer, a.out_dir, name)
    fig_dataflow(G, a.layer, a.out_dir, name)
    fig_lifetimes(G, os.path.join(a.lifetimes_dir, "lifetimes.csv"), [a.layer, a.layer + 1, a.layer + 2],
                  a.out_dir, name)
    fig_live(os.path.join(a.lifetimes_dir, "lifetimes_summary.json"), a.out_dir, name)
    print(write_table(G, a.out_dir, name))


if __name__ == "__main__":
    main()
