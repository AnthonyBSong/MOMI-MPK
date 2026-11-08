"""Readable task-graph figures in the style of the MPK paper (arXiv 2512.22219, Fig. 5f and Fig. 7).

Requires: Python 3.8+, numpy, matplotlib; no GPU, no Graphviz. Usage:
    python scripts/figure-gen/tgraph_figs.py <tgraph_dir> <lifetimes_tables_dir> <out_dir> [--layer K] [--name N]

<tgraph_dir>            experiments/<model>_<date>/tgraphs/<run>/ (task_graph_rank0.json, test_rank0.cu)
<lifetimes_tables_dir>  tables/<run>/ from limo.lifetimes (lifetimes.csv, lifetimes_summary.json)
Writes <out_dir>/<name>_{linearized,task_events,dataflow,lifetimes,live_bytes}.{pdf,png}:
  linearized   one layer's tasks in task-array order (MPK's linearization): every event launches one contiguous
               range [first_task_id, last_task_id); circles = events, segments = runs of one task type.
  task_events  the attention half of one layer at task granularity: rectangles = tasks, circles = events,
               lines = triggers, brackets = launch ranges (Fig. 7 style).
  dataflow     producers and consumers of one layer: op boxes, one arrow per buffer version (name, bytes).
  lifetimes    live interval of every intermediate value in layers K and K+1, one row per buffer.
  live_bytes   live intermediate bytes per ASAP level over the whole model, with the peak.
A "layer" is the set of ASAP levels whose tasks read layer_<K>_ weights (SILU_MUL, which reads none, takes the
previous level's layer). Everything is computed from limo.tgraph; nothing is typed in by hand.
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
from matplotlib.patches import FancyBboxPatch, Patch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from limo.tgraph import TaskGraph  # noqa: E402

S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID, EDGE = "#1f1f1f", "#6b6b6b", "#e4e4e4", "#8a8a8a"
TYPE_COLOR = {"RMS_NORM": S[0], "LINEAR": S[1], "LINEAR_WITH_RESIDUAL": S[1], "PAGED_ATTENTION_1": S[2],
              "PAGED_ATTENTION_2": S[2], "SILU_MUL": S[3], "EMBEDDING": S[4], "ARGMAX_PARTIAL": S[4],
              "ARGMAX_REDUCE": S[4]}
SHORT = {"RMS_NORM": "RMSNorm", "LINEAR": "Linear", "LINEAR_WITH_RESIDUAL": "Linear+res",
         "PAGED_ATTENTION_1": "Attention", "PAGED_ATTENTION_2": "Attention", "SILU_MUL": "SiLU*mul",
         "EMBEDDING": "Embed", "ARGMAX_PARTIAL": "Argmax part", "ARGMAX_REDUCE": "Argmax reduce"}
WEIGHT_ROLE = {"input_layernorm": "input norm", "qkv_proj": "qkv", "o_proj": "o_proj",
               "post_attn_layernorm": "post-attn norm", "gatedup_proj": "gate/up", "down_proj": "down",
               "k_cache": "attention"}
LAYER_RE = re.compile(r"layer_(\d+)_(.+)$")

plt.rcParams.update({"font.size": 9, "axes.edgecolor": EDGE, "text.color": INK, "font.family": "DejaVu Sans"})


def fmt_bytes(n):
    for unit, s in (("MiB", 2**20), ("KiB", 2**10)):
        if n >= s:
            v = n / s
            return f"{v:.3g} {unit}" if v < 100 else f"{v:.0f} {unit}"
    return f"{n} B"


class Model:
    """Per-level view of a TaskGraph: task type, layer and role of every ASAP level."""

    def __init__(self, g):
        self.g = g
        self.by_level = collections.defaultdict(list)
        for t in g.tasks:
            if t.inputs or t.outputs:
                self.by_level[g.level[t.idx]].append(t)
        self.levels = sorted(self.by_level)
        self.layer, self.role, self.type = {}, {}, {}
        prev = None
        for lv in self.levels:
            ts = self.by_level[lv]
            self.type[lv] = collections.Counter(t.name for t in ts).most_common(1)[0][0]
            hits = [LAYER_RE.match(x.tensor) for t in ts for x in t.inputs]
            hits = [h for h in hits if h and h.group(2) in WEIGHT_ROLE]
            if hits:
                self.layer[lv], self.role[lv] = int(hits[0].group(1)), WEIGHT_ROLE[hits[0].group(2)]
            elif self.type[lv] == "SILU_MUL" and prev is not None:
                self.layer[lv], self.role[lv] = self.layer.get(prev), "activation"
            else:
                self.layer[lv] = None
                self.role[lv] = {"EMBEDDING": "embed", "ARGMAX_PARTIAL": "argmax", "ARGMAX_REDUCE": "argmax",
                                 "LINEAR": "lm_head", "RMS_NORM": "final norm"}.get(self.type[lv], "")
            prev = lv

    def layer_levels(self, k):
        return [lv for lv in self.levels if self.layer.get(lv) == k]

    def label(self, lv):
        return f"{SHORT.get(self.type[lv], self.type[lv])} x{len(self.by_level[lv])}"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)


def save(fig, out, name, kind):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}_{kind}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 1. linearized task array (Fig. 5f style)
def fig_linearized(m, k, out, name):
    g, levels = m.g, m.layer_levels(k)
    lv_set = set(levels)
    # events triggered by this layer's tasks, plus the one that launches its first level
    first_level_tasks = {t.idx for t in m.by_level[levels[0]]}
    evs = [e for e in g.events if g.triggers.get(e.idx)
           and (g.level[g.triggers[e.idx][0]] in lv_set or set(range(e.first_task, e.last_task)) & first_level_tasks)]
    n = len(levels)
    W, gap = 1.0, 0.18
    x0 = {lv: i * (W + gap) for i, lv in enumerate(levels)}
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for lv in levels:
        ts = m.by_level[lv]
        c = TYPE_COLOR.get(m.type[lv], "#9e9e9e")
        lo, hi = min(t.idx for t in ts), max(t.idx for t in ts) + 1
        ax.add_patch(FancyBboxPatch((x0[lv], 0), W, 0.5, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=c + "33", ec=c, lw=1.2))
        ax.text(x0[lv] + W / 2, 0.32, SHORT.get(m.type[lv], m.type[lv]), ha="center", fontsize=8.5,
                fontweight="bold")
        ax.text(x0[lv] + W / 2, 0.19, f"x{len(ts)}", ha="center", fontsize=7.5, color=MUTED)
        ax.text(x0[lv] + W / 2, 0.07, m.role[lv], ha="center", fontsize=7.5, color=MUTED)
        ax.text(x0[lv] + W / 2, -0.16, f"[{lo}, {hi})", ha="center", fontsize=7.5, color=MUTED)
    # group events by (trigger level, launch level)
    groups = collections.defaultdict(list)
    for e in evs:
        src = g.level[g.triggers[e.idx][0]]
        dst = g.level[e.first_task] if e.last_task > e.first_task else None
        groups[(src, dst)].append(e)
    for (src, dst), es in sorted(groups.items(), key=lambda kv: kv[0][0]):
        if dst not in x0:
            continue
        cx = (x0[src] + W + x0[dst]) / 2 if src in x0 else x0[dst] - gap / 2
        cy = 1.15
        ax.scatter([cx], [cy], s=330, fc="white", ec=S[6], lw=1.4, zorder=3)
        ax.text(cx, cy, f"{len(es)}" if len(es) > 1 else "e", ha="center", va="center", fontsize=7.5,
                color=S[6], fontweight="bold", zorder=4)
        trig = es[0].num_triggers
        launch = es[0].last_task - es[0].first_task
        txt = f"{trig}→1" if len(es) == 1 else f"{len(es)} ev, {trig}→1 each"
        ax.text(cx, cy + 0.22, txt, ha="center", fontsize=7, color=MUTED)
        if src in x0:  # trigger line: producing segment -> event
            ax.annotate("", (cx - 0.1, cy - 0.09), (x0[src] + W * 0.75, 0.5),
                        arrowprops=dict(arrowstyle="-", color=EDGE, lw=0.9))
        # launch: event -> its contiguous range (a bracket over the consuming segment)
        lo_t = min(e.first_task for e in es)
        hi_t = max(e.last_task for e in es)
        seg = m.by_level[dst]
        s_lo, s_hi = min(t.idx for t in seg), max(t.idx for t in seg) + 1
        bx0 = x0[dst] + W * (lo_t - s_lo) / (s_hi - s_lo)
        bx1 = x0[dst] + W * (hi_t - s_lo) / (s_hi - s_lo)
        ax.plot([bx0, bx0, bx1, bx1], [0.52, 0.62, 0.62, 0.52], color=S[6], lw=1.2)
        ax.annotate("", ((bx0 + bx1) / 2, 0.63), (cx + 0.06, cy - 0.12),
                    arrowprops=dict(arrowstyle="-|>", color=S[6], lw=1.1, mutation_scale=8))
        if len(es) > 1 and launch == 1:  # sub-ranges: one tick per event
            for e in es:
                xx = x0[dst] + W * (e.first_task - s_lo + 0.5) / (s_hi - s_lo)
                ax.plot([xx, xx], [0.5, 0.56], color=S[6], lw=0.6)
    ax.set_xlim(-0.35, n * (W + gap))
    ax.set_ylim(-0.35, 1.6)
    ax.axis("off")
    ax.set_title(f"Layer {k} as MPK linearizes it: each event launches one contiguous task range",
                 loc="left", fontsize=10.5, fontweight="bold")
    ax.text(0, -0.32, "segment = tasks of one ASAP level, [first, last) task index · circle = event "
            "(number = events in the group) · grey = trigger · purple = launch range", fontsize=7.5, color=MUTED)
    save(fig, out, name, "linearized")


# ------------------------------------------------------------------ 2. task-level events (Fig. 7 style)
def fig_task_events(m, k, out, name, nlev=4):
    g = m.g
    levels = m.layer_levels(k)[:nlev]
    cols = {lv: 2 * i for i, lv in enumerate(levels)}  # event columns sit at odd x
    H = 6.4
    fig, ax = plt.subplots(figsize=(10, 6.8))
    pos = {}
    for lv in levels:
        ts = sorted(m.by_level[lv], key=lambda t: t.idx)
        n = len(ts)
        # group tasks by trigger event so each group's fan-in is visible as a block
        grp = collections.OrderedDict()
        for t in ts:
            grp.setdefault(t.trigger, []).append(t)
        ngap = len(grp) - 1
        step = H / (n + 0.6 * ngap)
        h = step * 0.75
        y = H
        for es in grp.values():
            for t in es:
                c = TYPE_COLOR.get(t.name, "#9e9e9e")
                ax.add_patch(plt.Rectangle((cols[lv] - 0.32, y - h), 0.64, h, fc=c + "40", ec=c, lw=0.6))
                pos[t.idx] = (cols[lv], y - h / 2)
                y -= step
            y -= 0.6 * step
        ax.text(cols[lv], H + 0.3, m.label(lv), ha="center", fontsize=9, fontweight="bold")
        ax.text(cols[lv], H + 0.1, m.role[lv], ha="center", fontsize=8, color=MUTED)
    for i, lv in enumerate(levels[:-1]):
        nxt = levels[i + 1]
        evs = sorted({t.trigger for t in m.by_level[lv] if t.trigger is not None})
        ex = cols[lv] + 1
        for e in evs:
            ev = g.events[e]
            ys = [pos[t][1] for t in g.triggers[e] if t in pos]
            ey = sum(ys) / len(ys)
            for t in g.triggers[e]:
                if t in pos:
                    ax.plot([pos[t][0] + 0.32, ex - 0.12], [pos[t][1], ey], color=EDGE, lw=0.4, zorder=1)
            r = 0.1
            ax.scatter([ex], [ey], s=110 if len(evs) < 16 else 40, fc="white", ec=S[6], lw=1.1, zorder=3)
            launched = [t for t in range(ev.first_task, ev.last_task) if t in pos]
            if not launched:
                continue
            ly = [pos[t][1] for t in launched]
            bx = cols[nxt] - 0.42
            if len(launched) == 1:
                ax.annotate("", (bx + 0.08, ly[0]), (ex + r, ey),
                            arrowprops=dict(arrowstyle="-|>", color=S[6], lw=0.9, mutation_scale=7))
            else:
                ax.plot([bx, bx - 0.08, bx - 0.08, bx], [max(ly) + 0.05, max(ly) + 0.05, min(ly) - 0.05,
                                                          min(ly) - 0.05], color=S[6], lw=1.1)
                ax.annotate("", (bx - 0.08, (max(ly) + min(ly)) / 2), (ex + r, ey),
                            arrowprops=dict(arrowstyle="-|>", color=S[6], lw=0.9, mutation_scale=7))
        trig = g.events[evs[0]].num_triggers
        ax.text(ex, H + 0.3, f"{len(evs)} event{'s' if len(evs) > 1 else ''}", ha="center", fontsize=8.5,
                color=S[6], fontweight="bold")
        ax.text(ex, H + 0.1, f"{trig} triggers each", ha="center", fontsize=8, color=MUTED)
    ax.set_xlim(-0.6, 2 * (len(levels) - 1) + 0.6)
    ax.set_ylim(-0.2, H + 0.75)
    ax.axis("off")
    ax.set_title(f"Layer {k}, attention half, every task: fan-in is grouped per KV head",
                 loc="left", fontsize=10.5, fontweight="bold", pad=14)
    fig.text(0.02, 0.01, "rectangle = task · circle = event · grey line = task triggers event · "
             "purple = event launches task(s)", fontsize=7.5, color=MUTED)
    save(fig, out, name, "task_events")


# ------------------------------------------------------------------ 3. producer/consumer dataflow of one layer
def fig_dataflow(m, vals, k, out, name):
    g = m.g
    levels = m.layer_levels(k)
    lv_set = set(levels)
    inter = [v for v in vals if v.version and v.writers and v.readers]
    # input value: read in this layer, written before it
    edges = []
    for v in inter:
        wl = g.level[v.writers[0]]
        rls = sorted({g.level[r] for r in v.readers})
        if wl in lv_set or any(r in lv_set for r in rls):
            for rl in rls:
                if wl in lv_set or rl in lv_set:
                    edges.append((wl, rl, v))
    order = {lv: i for i, lv in enumerate(levels)}
    n = len(levels)
    seen, uniq = set(), []
    for wl, rl, v in edges:
        key = (order.get(wl, -1), order.get(rl, n), v.tensor)
        if key not in seen:
            seen.add(key)
            uniq.append((wl, rl, v))
    edges = uniq
    fig, ax = plt.subplots(figsize=(7.2, 0.85 * (n + 2)))
    Y = lambda i: -(i + 1)  # noqa: E731
    bw = 2.6
    for lv in levels:
        y = Y(order[lv])
        c = TYPE_COLOR.get(m.type[lv], "#9e9e9e")
        ax.add_patch(FancyBboxPatch((-bw / 2, y - 0.22), bw, 0.44, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=c + "26", ec=c, lw=1.2))
        ax.text(-bw / 2 + 0.12, y, m.label(lv), va="center", fontsize=9, fontweight="bold")
        ax.text(bw / 2 - 0.12, y, m.role[lv], va="center", ha="right", fontsize=8, color=MUTED)
    ax.text(0, Y(-1), f"layer {k} input", ha="center", va="center", fontsize=9, color=S[0], fontweight="bold")
    ax.text(0, Y(n), f"to layer {k + 1}", ha="center", va="center", fontsize=9, color=S[0], fontweight="bold")
    res_x = -bw / 2 - 0.25
    for wl, rl, v in edges:
        i = order.get(wl, -1)
        j = order.get(rl, n)
        lab = f"{v.tensor} · {fmt_bytes(v.nbytes)}"
        if j == i + 1:
            ax.annotate("", (0, Y(j) + 0.24), (0, Y(i) - (0.24 if i >= 0 else 0.15)),
                        arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.1, mutation_scale=9))
            ax.text(0.1, (Y(i) + Y(j)) / 2, lab, va="center", fontsize=8)
        else:  # skip edge: residual, elbow on the left
            x = res_x
            y1, y2 = (Y(i) + Y(i + 1)) / 2 if i >= 0 else Y(i), Y(j)
            ax.plot([0 if i >= 0 else -0.6, x, x], [y1, y1, y2], color=S[0], lw=1.1, ls=(0, (4, 3)))
            if i >= 0:
                ax.plot([0], [y1], "o", color=S[0], ms=4)
            ax.annotate("", (-bw / 2, y2), (x, y2),
                        arrowprops=dict(arrowstyle="-|>", color=S[0], lw=1.1, ls=(0, (4, 3)), mutation_scale=9))
            ax.text(x - 0.08, (y1 + y2) / 2, f"{v.tensor}\n(residual)", ha="right", va="center", fontsize=7.5,
                    color=S[0])
    ax.set_xlim(-bw / 2 - 1.9, bw / 2 + 1.9)
    ax.set_ylim(Y(n) - 0.4, Y(-1) + 0.4)
    ax.axis("off")
    ax.set_title(f"Layer {k}: who writes and who reads each buffer", loc="left", fontsize=10.5,
                 fontweight="bold")
    save(fig, out, name, "dataflow")


# ------------------------------------------------------------------ 4. lifetimes of two layers
def fig_lifetimes(m, rows, summary, k, out, name):
    levels = m.layer_levels(k) + m.layer_levels(k + 1)
    lo, hi = min(levels) - 1, max(levels)
    sel = [r for r in rows if int(r["level_last"]) >= lo and int(r["level_first"]) <= hi]
    hi = max(int(r["level_last"]) for r in sel)
    names = []
    for r in sorted(sel, key=lambda r: (int(r["level_first"]), r["tensor"])):
        if r["tensor"] not in names:
            names.append(r["tensor"])
    size = {r["tensor"]: int(r["bytes"]) for r in sel}
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
    for r in sel:
        a, b = int(r["level_first"]), int(r["level_last"])
        y = names.index(r["tensor"])
        layer = m.layer.get(a)
        c = S[0] if layer == k else (S[1] if layer == k + 1 else "#9e9e9e")
        ax.barh(y, b - a + 1, left=a - 0.5, height=0.62, color=c, alpha=0.85, lw=0)
    ax.set_ylim(len(names) - 0.4, -1.1)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{n}  {fmt_bytes(size[n])}" for n in names], fontsize=8)
    ax.legend(handles=[Patch(color=S[0], label=f"written in layer {k}"),
                       Patch(color=S[1], label=f"written in layer {k + 1}"),
                       Patch(color="#9e9e9e", label="embedding")],
              loc="upper right", fontsize=8, frameon=False)
    curve = summary["live_bytes_by_level"]
    xs = list(range(lo, hi + 1))
    bx.step(xs, [curve[x] / 2**10 for x in xs], where="mid", color=INK, lw=1.6)
    bx.set_ylabel("live KiB")
    for kk in (k, k + 1):
        lv = m.layer_levels(kk)
        for a in (ax, bx):
            a.axvspan(min(lv) - 0.5, max(lv) + 0.5, color=GRID, alpha=0.35 if kk == k else 0.0, lw=0, zorder=0)
        ax.text((min(lv) + max(lv)) / 2, -0.75, f"layer {kk}", ha="center", fontsize=8.5, color=MUTED)
    bx.set_xticks(range(lo + 1, hi + 1, 2))
    bx.set_xlabel("ASAP level (8 levels per layer)")
    for a in (ax, bx):
        style(a)
        a.grid(axis="x", color=GRID, lw=0.6)
        a.set_axisbelow(True)
    ax.set_title(f"Lifetimes, layers {k}–{k + 1}: most buffers live one level; residuals live four",
                 loc="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    save(fig, out, name, "lifetimes")


# ------------------------------------------------------------------ 5. live bytes over the whole model
def fig_live_bytes(m, summary, out, name):
    curve = [c / 2**10 for c in summary["live_bytes_by_level"]]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.step(range(len(curve)), curve, where="mid", color=S[0], lw=1.4)
    ax.set_yscale("log")
    pk, pl = summary["peak_live_bytes"] / 2**10, summary["peak_level"]
    ax.plot([pl], [pk], "o", color=S[7], ms=6, zorder=3)
    ax.annotate(f"peak {fmt_bytes(summary['peak_live_bytes'])}\n(logits, level {pl})", (pl, pk),
                xytext=(-10, -6), textcoords="offset points", ha="right", va="top", fontsize=8)
    for key, lab, ls, f, va in (("sum_cudaMalloc_intermediate_bytes", "sum of cudaMalloc", "--", 1.1, "bottom"),
                                ("pooled_buffer_bytes", "pooled plan", ":", 0.9, "top")):
        ax.axhline(summary[key] / 2**10, color=MUTED, lw=0.9, ls=ls)
        ax.text(2, summary[key] / 2**10 * f, f"{lab} {fmt_bytes(summary[key])}", fontsize=7.5, color=MUTED, va=va)
    body = [c for lv, c in enumerate(curve) if m.layer.get(lv) is not None]
    if body:
        ax.text(len(curve) * 0.4, max(body) * 1.6, f"{len({v for v in m.layer.values() if v is not None})} layers repeat: {min(body):.0f}–{max(body):.0f} KiB",
                fontsize=8, ha="center")
    ax.set_ylim(min(c for c in curve if c > 0) / 2, summary["sum_cudaMalloc_intermediate_bytes"] / 2**10 * 3)
    ax.set_xlabel("ASAP level")
    ax.set_ylabel("live KiB (log)")
    style(ax)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title("Live intermediate bytes per level: the output layer, not the layers, sets the peak",
                 loc="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    save(fig, out, name, "live_bytes")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tgraph_dir")
    ap.add_argument("lifetimes_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    name = a.name or os.path.basename(os.path.normpath(a.tgraph_dir))
    g = TaskGraph.load(a.tgraph_dir)
    m = Model(g)
    vals = g.values()
    rows = list(csv.DictReader(open(os.path.join(a.lifetimes_dir, "lifetimes.csv"))))
    summary = json.load(open(os.path.join(a.lifetimes_dir, "lifetimes_summary.json")))
    fig_linearized(m, a.layer, a.out_dir, name)
    fig_task_events(m, a.layer, a.out_dir, name)
    fig_dataflow(m, vals, a.layer, a.out_dir, name)
    fig_lifetimes(m, rows, summary, a.layer, a.out_dir, name)
    fig_live_bytes(m, summary, a.out_dir, name)
    print("wrote", ", ".join(f"{name}_{k}" for k in ("linearized", "task_events", "dataflow", "lifetimes",
                                                    "live_bytes")), "into", a.out_dir)


if __name__ == "__main__":
    main()
