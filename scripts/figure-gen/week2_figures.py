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
# One panel per step size, each on its own linear scale (no log axis). Per model: what MPK allocates (outlined bar)
# against the most that is live at once (filled bar), with the logits buffer argmax_in (153,600 bf16 scores per token)
# shown as the darker part of the filled bar. Same allocated values as week 1's intermediates-vs-tokens chart.
LOGITS_MIB = {8: 2.34, 64: 18.75, 512: 150.0}  # week 1 task-graph table
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"wspace": 0.32})
for ax, T in zip(axes, [8, 64, 512]):
    sub = [r for r in rows if int(r["T_batched_tokens"]) == T]
    for i, r in enumerate(sub):
        alloc, peak = float(r["sum_cudaMalloc_intermediate_mib"]), float(r["peak_live_mib"])
        lg = LOGITS_MIB[T]
        ax.bar(i, alloc, 0.72, color=SURFACE, edgecolor=INK2, linewidth=0.9,
               label="allocated by MPK (cudaMalloc)" if i == 0 else None)
        ax.bar(i, lg, 0.5, color=S[1], label="peak live: logits buffer" if i == 0 else None)
        ax.bar(i, peak - lg, 0.5, bottom=lg, color=S[0], label="peak live: everything else" if i == 0 else None)
        ax.annotate(f"{alloc:.3g}", (i, alloc), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7, color=INK2)
        ax.annotate(f"{peak:.3g}", (i, peak / 2), ha="center", va="center", fontsize=6.5, color="white",
                    fontweight="bold")
    ax.set_xticks(range(len(sub)), [r["model"].replace("Qwen3-", "") for r in sub], fontsize=7.5)
    ax.set_ylim(0, max(float(r["sum_cudaMalloc_intermediate_mib"]) for r in sub) * 1.18)
    ax.set_title(f"{T} tokens per step" + ("" if T == 8 else "*"), fontsize=8, loc="left")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("intermediate buffers (MiB)")
axes[0].legend(loc="lower left", ncol=3, bbox_to_anchor=(0.0, 1.12), fontsize=7.5)
save(fig, "fig_static_bound")

# ---------------------------------------------------------------- KV: pool vs allocated vs written
# The KV pool drawn as its 16 pages, at the busiest step (the most pages handed out) of one representative run:
# BurstGPT typical window, 8 slots, Qwen3-0.6B. A page held by a request is outlined and filled from the bottom by the
# tokens that request has stored (live tokens per request from the same simulator as kv_steps.csv, which sums to the
# table's sim_live_tokens); unused pages are gray. A dashed line marks 512 tokens, the most any request can store, to
# show why a 4,096-token page cannot be filled. Other runs give the same picture (report table tab:kv).
m, run = "Qwen3-0.6B", "w2_burst_typ_R8"
rws, s = kv(m, run)
page, B, NPAGES, MAXLEN = 4096, KV_BYTES[m], 16, 512
busiest = max(rws, key=lambda r: (int(r["live_pages"]), int(r["sim_live_tokens"])))
k, held = int(busiest["pass"]), int(busiest["live_pages"])
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from limo.trace import simulate_live_tokens
cmd = json.load(open(os.path.join(tdir(m, run), "run.json")))["command"].split()
sample = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", cmd[cmd.index("--requests") + 1])
sim = simulate_live_tokens(sample, 8, 8, MAXLEN, page, NPAGES)
per_req = []
for q in sim["requests"]:
    ev = [(int(round(t)), tok) for t, tok in q["kv_events"]]
    for (s0, tok), nxt in zip(ev, ev[1:] + [(q["finish_step"] + 1, None)]):
        if s0 <= k < nxt[0] and tok:
            per_req.append(tok)
assert len(per_req) == held and sum(per_req) == int(busiest["sim_live_tokens"]), (per_req, busiest)
stored = sum(per_req)
gib = lambda tok: tok * B / 2**30
print(f"fig_kv_used: {m} {run}, step {k}: {held} of {NPAGES} pages held, tokens per request {per_req} "
      f"= {stored} ({stored / (NPAGES * page):.2%} of the pool, {gib(stored):.3f} GiB)")

fig, ax = plt.subplots(figsize=(7.2, 2.6))
W, GAPX, HT = 1.0, 0.18, 2.4                                  # page width, gap, page height (= 4,096 tokens)
y_of = lambda tok: tok / page * HT
for i in range(NPAGES):
    x = i * (W + GAPX)
    if i < held:
        ax.add_patch(plt.Rectangle((x, 0), W, HT, facecolor=tint_rgb(S[0], 0.1), edgecolor=S[0], linewidth=1.0))
        ax.add_patch(plt.Rectangle((x, 0), W, y_of(per_req[i]), facecolor=S[0], linewidth=0))
        ax.text(x + W / 2, HT * 0.62, f"{per_req[i]}", ha="center", va="center", fontsize=8, fontweight="bold",
                color=INK)
    else:
        ax.add_patch(plt.Rectangle((x, 0), W, HT, facecolor="#ecebe7", edgecolor="#c9c8c3", linewidth=0.8))
x_held = held * (W + GAPX) - GAPX
x_all = NPAGES * (W + GAPX) - GAPX
# 512-token line: the most one request can store
ax.plot([-0.1, x_all + 0.1], [y_of(MAXLEN)] * 2, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))
ax.text(x_all + 0.25, y_of(MAXLEN), "512 tokens: the most\na request can store", fontsize=7, color=INK2,
        va="center", ha="left")
ax.text(x_all + 0.25, HT, "4,096 tokens:\none page", fontsize=7, color=INK2, va="top", ha="left")
# group labels under the pages
for x0, x1, txt in [(0, x_held, f"{held} pages held by requests ({gib(held * page):.1f} GiB)\nblue, number: tokens each request stored"),
                    (held * (W + GAPX), x_all, f"{NPAGES - held} pages never used ({gib((NPAGES - held) * page):.1f} GiB)")]:
    ax.plot([x0, x0, x1, x1], [-0.08, -0.16, -0.16, -0.08], color=INK2, linewidth=0.8)
    ax.text(x0 if x0 == 0 else (x0 + x1) / 2, -0.24, txt, ha="left" if x0 == 0 else "center", va="top",
            fontsize=7.5, color=INK)
ax.text(0, HT + 0.42, f"MPK's KV cache: 16 pages of 4,096 tokens = {gib(NPAGES * page):.0f} GiB", fontsize=9,
        fontweight="bold", ha="left", va="bottom")
ax.text(0, HT + 0.12, f"At the busiest step of BurstGPT traffic, requests store {stored:,} tokens in it: "
        f"{stored / (NPAGES * page):.1%}", fontsize=8, color=INK, ha="left", va="bottom")
ax.set_xlim(-0.15, x_all + 2.6)
ax.set_ylim(-0.85, HT + 0.9)
ax.set_aspect("auto")
ax.axis("off")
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
    x = [int(r["pass"]) for r in rws]
    pages = [int(r["live_pages"]) for r in rws]
    ax.fill_between(x, pages, step="post", color=tint_rgb(S[0], 0.22), linewidth=0)
    ax.step(x, pages, where="post", color=S[0], linewidth=0.9)
    ax.axhline(R, color=INK2, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.set_xlim(0, x_end)
    ax.set_ylim(0, 6)
    ax.set_yticks([0, 2, 4, 6])
    ax.grid(axis="x", visible=False)
    ax.text(0.0, 1.04, f"{R} slot{'s' if R > 1 else ''}", transform=ax.transAxes, ha="left", va="bottom", fontsize=8,
            fontweight="bold")
    ax.text(1.0, 1.04, f"{len(rws):,} steps to finish, at most {s['max_live_pages']} of 16 pages held",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=INK2)
    if x[-1] < x_end * 0.97:
        ax.annotate("window done", (x[-1], 0), xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK2)
axes[0].annotate("dashed: slot limit", (x_end, 1), xytext=(-2, 3), textcoords="offset points", ha="right",
                 va="bottom", fontsize=7, color=INK2)
axes[-1].set_xlabel("step")
fig.supylabel("KV pages held (4,096 tokens each)", fontsize=8.5, x=0.035)
save(fig, "fig_kv_slots")

# ---------------------------------------------------------------- memory phases
# One stacked bar per model: what each phase of a run adds to GPU memory, in the order it happens. The KV pool is split
# out of the "model loaded" phase using its known size (pool tokens x layers x K,V x heads x dim x 2 bytes), the
# remainder being weights, rotary tables and PyTorch's allocator cache. Same totals as week 1's memory table.
fig, ax = plt.subplots(figsize=(7.2, 2.3))
parts = [("CUDA context", "#9c9b96"), ("KV cache pool", S[0]), ("model weights, PyTorch overhead", S[2]),
         ("padded output-layer copy (weights attached)", S[3]), ("MPK kernel init: reordered weight copies,\nintermediates", S[1]),
         ("_during the run", S[4])]
print("fig_memory_phases: model, increments GiB")
for i, model in enumerate(MODELS):
    ph = {p["phase"]: p["used_gib"] for p in json.load(open(os.path.join(tdir(model, "w2_r1"), "memory_phases.json")))["phases"]}
    kvp = POOL_TOKENS * KV_BYTES[model] / 2**30
    inc = [ph["start"], kvp, ph["model_loaded"] - ph["start"] - kvp, ph["graph_built"] - ph["model_loaded"],
           ph["kernel_initialised"] - ph["graph_built"], ph["after_run"] - ph["kernel_initialised"]]
    print(f"  {model}: " + ", ".join(f"{v:.2f}" for v in inc) + f" = {ph['after_run']:.2f}")
    y = len(MODELS) - 1 - i
    left = 0
    for (name, color), v in zip(parts, inc):
        ax.barh(y, v, 0.6, left=left, color=color, label=name if i == 0 else None, edgecolor=SURFACE, linewidth=0.8)
        if v > 1.6:
            ax.annotate(f"{v:.1f}", (left + v / 2, y), ha="center", va="center", fontsize=7, color="white",
                        fontweight="bold")
        left += v
    ax.annotate(f"{left:.1f} GiB  (KV pool {kvp / left:.0%})", (left, y), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=7.5)
ax.set_yticks(range(len(MODELS)), MODELS[::-1])
ax.set_xlim(0, 46)
ax.set_xlabel("GPU memory in use after the run (GiB), built up in the order the run allocates it")
ax.legend(loc="lower left", ncol=3, fontsize=7, bbox_to_anchor=(0.0, 1.0))
ax.grid(axis="y", visible=False)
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
    # week 1's single profiled step (first prompt step), for comparison
    for color, v in zip(S, [3.24, 4.88, 15.05]):
        ax.plot([1], [v], marker="D", markersize=6, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=0.9,
                zorder=5)
    ax.plot([], [], marker="D", markersize=6, markerfacecolor="none", markeredgecolor=INK, linestyle="none",
            label="week 1 (one profiled step)")
    ax.axvspan(0.5, 5.5, color=GRID, alpha=0.6, linewidth=0)
    ax.annotate("prompt: 39 tokens,\n8 per step", (3, 9.5), ha="center", va="center", fontsize=7,
                color=INK2)
    ax.set_xlabel("step (task-graph iteration, from the task-id log)")
    ax.set_ylabel("step time (ms)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="center right", ncol=2, bbox_to_anchor=(1.0, 0.62))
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
            mm = tot["matrix multiplications"] / 1e6
            ax.annotate(f"{left:.1f} ms ({mm / left:.0%} matrix mult.)", (left, y), xytext=(3, 0),
                        textcoords="offset points", va="center", fontsize=7, color=INK2)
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
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(7.2, 3.9), sharex=True, gridspec_kw={"hspace": 0.35})
    a1.plot(range(1, len(dt) + 1), dt, color=S[0], linewidth=0.8)
    a1.set_ylabel("step time\n(ms)")
    a1.set_ylim(0, sorted(dt)[int(len(dt) * 0.99)] * 1.2)
    xs = [int(r["pass"]) for r in rws]
    a2.step(xs, [int(r["sim_active"]) for r in rws], where="post", color=S[2], linewidth=1.2)
    a2.set_ylabel("requests\nholding KV")
    a2.set_ylim(0, 4.6)
    a2.set_yticks([0, 1, 2, 3, 4])
    a3.step(xs, [int(r["sim_live_tokens"]) for r in rws], where="post", color=S[1], linewidth=1.3)
    a3.set_ylabel("KV tokens\nwritten")
    a3.set_ylim(bottom=0)
    a3.set_xlabel("step (the profile and the KV page log line up one to one)")
    for a in (a1, a2, a3):
        a.grid(axis="x", visible=False)
    save(fig, "fig_replay_timeline")
print("wrote", OUT)
