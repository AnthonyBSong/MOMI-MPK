"""Week-2 report figures (vector PDF) from the week2_memory runs and the static bound.

Requires: Python 3.8+, matplotlib >= 3.5, no GPU. Usage:
    python scripts/figure-gen/week2_figures.py <experiments_dir> <date MMDDYY> <out_dir> [--png]
Reads <model>_<date>/tables/ (in git: kv_steps.csv, kv_summary.json, memory_phases.json, steps.csv,
lifetimes_summary.json, static_bound_all.csv) and, for the profile figures, <model>_<date>/traces/<run>/tasks.csv
(gitignored, written by `python -m limo.trace run`); a missing tasks.csv skips those figures.
Writes fig_*.pdf into <out_dir> (figures/week2/); --png also writes preview PNGs. Same style as week1_figures.py.
"""
import collections
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_rgb
from matplotlib.ticker import MaxNLocator

EXP, DATE, OUT = sys.argv[1:4]
PNG = "--png" in sys.argv[4:]
SKETCH = "--sketch" in sys.argv[4:]  # hand-drawn look; writes fig_*_sketch.* next to the clean figures
os.makedirs(OUT, exist_ok=True)
MODELS = ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-8B"]
KV_BYTES = {"Qwen3-0.6B": 28 * 2 * 8 * 128 * 2, "Qwen3-1.7B": 28 * 2 * 8 * 128 * 2, "Qwen3-8B": 36 * 2 * 8 * 128 * 2}
POOL_TOKENS = 16 * 4096

S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


if SKETCH:
    plt.rcParams["path.sketch"] = (0.9, 90, 2)  # (scale, length, randomness): wobbly strokes on every line and fill
    for ttf in os.environ.get("SKETCH_FONT", "").split(os.pathsep):  # optional handwriting .ttf, e.g. xkcd-script
        if ttf and os.path.exists(ttf):
            font_manager.fontManager.addfont(ttf)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=ttf).get_name()
            plt.rcParams["font.size"] = 9.5


def tint_rgb(hex_color, a):
    """hex_color blended onto the surface at opacity a (an opaque fill, so overlaps stay clean in the PDF)."""
    c, b = to_rgb(hex_color), to_rgb(SURFACE)
    return tuple(a * ci + (1 - a) * bi for ci, bi in zip(c, b))


def save(fig, name):
    name += "_sketch" if SKETCH else ""
    fig.savefig(os.path.join(OUT, name + ".pdf"), metadata={"CreationDate": None})  # byte-reproducible
    if PNG:
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=130)
    plt.close(fig)


def tdir(model, run):
    return os.path.join(EXP, f"{model}_{DATE}", "tables", run)


def kv(model, run):
    rows = list(csv.DictReader(open(os.path.join(tdir(model, run), "kv_steps.csv"))))
    return rows, json.load(open(os.path.join(tdir(model, run), "kv_summary.json")))


# ---------------------------------------------------------------- static bound
rows = list(csv.DictReader(open(os.path.join(EXP, f"Qwen3-0.6B_{DATE}", "tables", "static_bound_all.csv"))))
rows = [r for r in rows if not r["run"].endswith("_guids")]
fig, ax = plt.subplots(figsize=(7.2, 2.8))
cols = [("sum_cudaMalloc_intermediate_mib", "cudaMalloc of intermediates"), ("peak_live_mib", "peak live"),
        ("pooled_buffer_mib", "pooled (whole buffers)")]
w = 0.26
labels = [f"{r['model'].replace('Qwen3-', '')}\nT={r['T_batched_tokens']}" for r in rows]
for j, (c, name) in enumerate(cols):
    xs = [i + (j - 1) * w for i in range(len(rows))]
    ax.bar(xs, [float(r[c]) for r in rows], w, color=S[j], label=name, edgecolor=SURFACE, linewidth=1.2)
for i, r in enumerate(rows):
    ax.annotate(f"{float(r['sum_cudaMalloc_intermediate_mib']):.3g}", (i - w, float(r["sum_cudaMalloc_intermediate_mib"])),
                xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6.5, color=INK2)
ax.set_yscale("log")
ax.set_xticks(range(len(rows)), labels, fontsize=7.5)
ax.set_ylabel("MiB (log scale)")
ax.legend(loc="lower left", ncol=3, bbox_to_anchor=(0.0, 1.0))
save(fig, "fig_static_bound")

# ---------------------------------------------------------------- KV: pool vs allocated vs written
runs = [("Qwen3-0.6B", "w2_kvlog8", "8 requests to 512 tokens, 8 slots"),
        ("Qwen3-0.6B", "w2_burst_typ_R1", "BurstGPT typical, 1 slot"),
        ("Qwen3-0.6B", "w2_burst_typ_R8", "BurstGPT typical, 8 slots"),
        ("Qwen3-0.6B", "w2_burst_peak_R8", "BurstGPT busiest, 256 requests, 8 slots"),
        ("Qwen3-0.6B", "w2_burst_typ_R8_page128", "BurstGPT typical, 8 slots, 128-token pages"),
        ("Qwen3-8B", "w2_burst_typ_R8", "Qwen3-8B, BurstGPT typical, 8 slots")]
fig, ax = plt.subplots(figsize=(7.2, 2.9))
bars = [("pool", "#c9c8c2"), ("peak allocated", S[0]), ("peak written", S[1]), ("mean written", S[2])]
h = 0.2
for i, (m, run, label) in enumerate(runs):
    rws, s = kv(m, run)
    page = 128 if "page128" in run else 256 if "page256" in run else 4096
    B = KV_BYTES[m] / 2**20
    live = [int(r["sim_live_tokens"]) for r in rws]
    vals = [POOL_TOKENS * B, max(int(r["live_pages"]) for r in rws) * page * B, max(live) * B, sum(live) / len(live) * B]
    for j, ((name, color), v) in enumerate(zip(bars, vals)):
        y = len(runs) - 1 - i + (1.5 - j) * h
        ax.barh(y, v, h, color=color, label=name if i == 0 else None, edgecolor=SURFACE, linewidth=0.8)
        if j:
            ax.annotate(f"{v / vals[0]:.1%}", (v, y), xytext=(3, 0), textcoords="offset points", va="center",
                        fontsize=6.5, color=INK2)
ax.set_xscale("log")
ax.set_yticks(range(len(runs)), [r[2] for r in runs][::-1], fontsize=7.5)
ax.set_xlabel("KV cache, MiB (log scale); labels: share of the pool")
ax.legend(loc="lower right", ncol=4, fontsize=7, bbox_to_anchor=(1.0, 1.0))
ax.grid(axis="y", visible=False)
save(fig, "fig_kv_used")

# ---------------------------------------------------------------- KV over time: small multiples
# One row per configuration, shared step axis. Light fill: KV tokens handed out (whole pages); dark fill: KV tokens
# written. The gap between them is the waste, and each row carries its own y scale so no zoom panel is needed.
def kv_rows(ax, rws, page, color, label, note, x_end, written_fill=True):
    x = [int(r["pass"]) for r in rws]
    alloc = [int(r["live_pages"]) * page / 1e3 for r in rws]
    written = [int(r["sim_live_tokens"]) / 1e3 for r in rws]
    ax.fill_between(x, alloc, step="post", color=tint_rgb(color, 0.22), linewidth=0)
    ax.step(x, alloc, where="post", color=color, linewidth=0.9)
    if written_fill:
        ax.fill_between(x, written, color=color, linewidth=0)
    ax.set_xlim(0, x_end)
    ax.set_ylim(0, max(alloc) * 1.18)
    ax.yaxis.set_major_locator(MaxNLocator(2, integer=False, min_n_ticks=2))
    ax.grid(axis="x", visible=False)
    ax.spines["left"].set_bounds(0, max(alloc))
    ax.text(0.0, 1.04, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=8,
            fontweight="normal" if SKETCH else "bold", color=INK)
    ax.text(1.0, 1.04, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=INK2)
    if x[-1] < x_end * 0.97:
        ax.annotate(f"done, step {x[-1]:,}", (x[-1], 0), xytext=(4, 3), textcoords="offset points", fontsize=7,
                    color=INK2, ha="left", va="bottom")


def kv_legend(ax, color, written=True):
    from matplotlib.patches import Patch
    h = [Patch(facecolor=tint_rgb(color, 0.22), edgecolor=color, linewidth=0.9, label="handed out (whole pages)")]
    if written:
        h.append(Patch(facecolor=color, label="written (live KV tokens)"))
    ax.legend(handles=h, loc="lower right", bbox_to_anchor=(1.0, 1.2), ncol=2, fontsize=7.5,
              handlelength=1.4, borderaxespad=0.2)


pr = [("w2_burst_typ_R8", 4096), ("w2_burst_typ_R8_page256", 256), ("w2_burst_typ_R8_page128", 128)]
data = [kv("Qwen3-0.6B", run) + (page,) for run, page in pr]
x_end = max(len(r) for r, _, _ in data)
fig, axes = plt.subplots(len(pr), 1, figsize=(7.2, 3.3), sharex=True, gridspec_kw={"hspace": 0.5})
for ax, (rws, s, page) in zip(axes, data):
    kv_rows(ax, rws, page, S[0], f"{page:,}-token pages",
            f"{s['mean_live_tokens_over_allocated']:.0%} of what is handed out is written", x_end)
kv_legend(axes[0], S[0])
axes[-1].set_xlabel("step")
fig.supylabel("KV tokens (thousands)", fontsize=8.5, x=0.035)
save(fig, "fig_kv_page_size")

# ---------------------------------------------------------------- KV by slots
data = [(R,) + kv("Qwen3-0.6B", f"w2_burst_typ_R{R}") for R in [1, 2, 4, 8]]
x_end = max(len(r) for _, r, _ in data)
fig, axes = plt.subplots(len(data), 1, figsize=(7.2, 3.5), sharex=True, sharey=True, gridspec_kw={"hspace": 0.55})
for ax, (R, rws, s) in zip(axes, data):
    kv_rows(ax, rws, 4096, S[0], f"{R} slot{'s' if R > 1 else ''}",
            f"{len(rws):,} steps, at most {s['max_live_pages']} page{'s' if s['max_live_pages'] > 1 else ''}",
            x_end, written_fill=False)
ax.set_ylim(0, 5 * 4.096 * 1.18)
for ax in axes:
    ax.set_yticks([0, 10, 20])
    ax.spines["left"].set_bounds(0, 20)
kv_legend(axes[0], S[0], written=False)
axes[-1].set_xlabel("step")
fig.supylabel("allocated KV tokens (thousands)", fontsize=8.5, x=0.035)
save(fig, "fig_kv_slots")

# ---------------------------------------------------------------- memory phases
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True)
for ax, model in zip(axes, MODELS):
    ph = json.load(open(os.path.join(tdir(model, "w2_r1"), "memory_phases.json")))["phases"]
    names = ["start", "model +\nKV pool", "weights\nattached", "kernel\ninitialised", "after\nrun"]
    tr = [p["torch_reserved_gib"] for p in ph]
    rest = [p["used_gib"] - p["torch_reserved_gib"] for p in ph]
    ax.bar(names, tr, 0.6, color=S[0], label="PyTorch allocator (weights, KV pool)", edgecolor=SURFACE, linewidth=1.2)
    ax.bar(names, rest, 0.6, bottom=tr, color=S[1], label="outside PyTorch: CUDA context, MPK's cudaMalloc",
           edgecolor=SURFACE, linewidth=1.2)
    ax.set_title(f"{model}: {ph[-1]['used_gib']:.1f} GiB", fontsize=8.5, loc="left")
    ax.tick_params(axis="x", labelsize=6.5)
axes[0].set_ylabel("GPU memory in use (GiB)")
axes[0].legend(loc="upper left", fontsize=6.5)
save(fig, "fig_memory_phases")


# ---------------------------------------------------------------- whole-run profiles
def per_iteration(path):
    """{iteration: (first begin, last end, {task type: summed ns})} over worker tasks with a task id."""
    span, types = {}, collections.defaultdict(collections.Counter)
    for r in csv.DictReader(open(path)):
        if r["role"] != "worker" or not r.get("iteration") or r["task_type"] == "TASK_SCHD_EVENTS":
            continue
        it = int(r["iteration"])
        b, e = int(r["begin_ns"]), int(r["end_ns"])
        lo, hi = span.get(it, (b, e))
        span[it] = (min(lo, b), max(hi, e))
        types[it][r["task_type"]] += int(r["duration_ns"])
    return span, types


prof = {m: os.path.join(EXP, f"{m}_{DATE}", "traces", "w2_r1_prof_all", "tasks.csv") for m in MODELS}
if all(os.path.exists(p) for p in prof.values()):
    data = {m: per_iteration(p) for m, p in prof.items()}
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    for color, m in zip(S, MODELS):
        span, _ = data[m]
        its = sorted(i for i in span if i >= 1)
        ax.plot(its, [(span[i][1] - span[i][0]) / 1e6 for i in its], color=color, linewidth=1.6, marker="o",
                markersize=2.5, label=m)
    ax.axvspan(0.5, 5.5, color=GRID, alpha=0.6, linewidth=0)
    ax.annotate("prompt (39 tokens,\n8 per step)", (3, ax.get_ylim()[1] * 0.92), ha="center", va="top", fontsize=7,
                color=INK2)
    ax.set_xlabel("step (task-graph iteration, from the task-id log)")
    ax.set_ylabel("step time (ms)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", ncol=3)
    save(fig, "fig_step_times")

    GROUPS = [("LINEAR", "matrix multiplications"), ("ATTENTION", "attention"), ("NORM", "normalization"),
              ("ARGMAX", "output selection"), ("", "other")]

    def group(t):
        for key, name in GROUPS:
            if key and key in t:
                return name
        return "other"

    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    y = 0
    ticks = []
    for m in MODELS:
        _, types = data[m]
        for phase, its in (("prompt step", range(1, 6)), ("decode step", range(6, max(types) + 1))):
            tot = collections.Counter()
            for i in its:
                for t, ns in types[i].items():
                    tot[group(t)] += ns / len(its)
            left = 0
            for j, (_, name) in enumerate(GROUPS):
                v = tot[name] / 1e6
                ax.barh(y, v, 0.62, left=left, color=S[j], label=name if y == 0 else None, edgecolor=SURFACE,
                        linewidth=1.2)
                left += v
            ax.annotate(f"{left:.1f} ms", (left, y), xytext=(3, 0), textcoords="offset points", va="center",
                        fontsize=7, color=INK2)
            ticks.append(f"{m}, {phase}")
            y += 1
    ax.set_yticks(range(len(ticks)), ticks, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("task time per step, summed over the 96 workers (ms)")
    ax.legend(loc="lower right", ncol=5, fontsize=7, bbox_to_anchor=(1.0, 1.0))
    ax.grid(axis="y", visible=False)
    save(fig, "fig_task_types_steps")

# step time against live KV over a BurstGPT replay
tp = os.path.join(EXP, f"Qwen3-0.6B_{DATE}", "tables", "w2_burst_typ_R8_prof", "steps.csv")
if os.path.exists(tp):
    st = list(csv.DictReader(open(tp)))
    rws, _ = kv("Qwen3-0.6B", "w2_burst_typ_R8_prof")
    b = [int(r["begin_ns"]) for r in st]
    dt = [(b2 - b1) / 1e6 for b1, b2 in zip(b, b[1:])]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 3.2), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    a1.plot(range(1, len(dt) + 1), dt, color=S[0], linewidth=0.8)
    a1.set_ylabel("step time (ms)")
    a1.set_ylim(0, sorted(dt)[int(len(dt) * 0.99)] * 1.2)
    a2.step([int(r["pass"]) for r in rws], [int(r["sim_live_tokens"]) for r in rws], where="post", color=S[1],
            linewidth=1.4, label="written KV tokens")
    a2.step([int(r["pass"]) for r in rws], [int(r["sim_active"]) * 100 for r in rws], where="post", color=S[2],
            linewidth=1.0, label="requests holding KV (x100)")
    a2.set_ylabel("tokens")
    a2.set_xlabel("step (scheduling pass; profile and KV log line up one to one)")
    a2.legend(loc="lower right", ncol=2, bbox_to_anchor=(1.0, 0.98), fontsize=7)
    save(fig, "fig_replay_timeline")
print("wrote", OUT)
