"""Week-1 report figures (vector PDF) from experiment tables + raw traces.

Requires: Python 3.8+, matplotlib >= 3.5, no GPU. Usage:
    python scripts/figure-gen/week1_figures.py <experiments_dir> <raw_dir> <out_dir> [--png]
<experiments_dir> has <model>_110226/tables/ (in git). <raw_dir> has <model>_110226/traces/{torch,mpk_8tok,
mpk_8tok_prof}/ (gitignored; in the shared clone on Perlmutter <raw_dir> = <experiments_dir>).
Writes fig_*.pdf into <out_dir> (figures/week1/); --png also writes preview PNGs.
"""
import csv
import datetime as dt
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP, RAW, OUT = sys.argv[1:4]
PNG = "--png" in sys.argv[4:]
os.makedirs(OUT, exist_ok=True)
MODELS = ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-8B"]
# KV pool (16 pages x 4096 tokens x layers x 8 KV heads x 128 x 2 (K,V) x 2 bytes) and MPK's padded
# output-layer copy (153600 rows x hidden x 2 bytes), in GiB
KV_GIB = {"Qwen3-0.6B": 7.0, "Qwen3-1.7B": 7.0, "Qwen3-8B": 9.0}
HIDDEN = {"Qwen3-0.6B": 1024, "Qwen3-1.7B": 2048, "Qwen3-8B": 4096}
DATE = "110226"

# Reference categorical palette (dataviz skill, light mode), fixed order.
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), metadata={"CreationDate": None})  # byte-reproducible
    if PNG:
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=130)


def tables(model, run):
    d = os.path.join(EXP, f"{model}_{DATE}", "tables", run)
    out = {}
    for f in ("metrics", "output", "tgraph_summary"):
        p = os.path.join(d, f + ".json")
        if os.path.exists(p):
            out[f] = json.load(open(p))
    return out


def ms_per_gen(o):
    return o["latency_ms_per_token"] * (o["prompt_length"] + o["generate_length"]) / o["generate_length"]


def bar_label(ax, rects, fmt, horizontal=False, inside=False):
    for r in rects:
        v = r.get_width() if horizontal else r.get_height()
        if horizontal:
            ax.annotate(fmt(v), (r.get_x() + v, r.get_y() + r.get_height() / 2), xytext=(3, 0),
                        textcoords="offset points", va="center", ha="left", color=INK, fontsize=8)
        else:
            ax.annotate(fmt(v), (r.get_x() + r.get_width() / 2, v), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", color=INK, fontsize=8)


# ---- decode latency -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.4, 2.5))
y = range(len(MODELS))
torch_v = [ms_per_gen(tables(m, "torch")["output"]) for m in MODELS]
mpk_v = [ms_per_gen(tables(m, "mpk_8tok")["output"]) for m in MODELS]
h = 0.36
r1 = ax.barh([i + h / 2 + 0.01 for i in y], torch_v, h, color=S[0], label="PyTorch (HF eager)")
r2 = ax.barh([i - h / 2 - 0.01 for i in y], mpk_v, h, color=S[1], label="MPK megakernel")
bar_label(ax, r1, lambda v: f"{v:.1f}", horizontal=True)
for r, t, m in zip(r2, torch_v, mpk_v):
    ax.annotate(f"{m:.2f}  ({t / m:.1f}x faster)", (m, r.get_y() + h / 2), xytext=(3, 0),
                textcoords="offset points", va="center", fontsize=8)
ax.set_yticks(list(y), MODELS)
ax.invert_yaxis()
ax.set_xlabel("ms per generated token (batch 1, lower is better)")
ax.set_xlim(0, 42)
ax.grid(axis="y", visible=False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7.5)
save(fig, "fig_latency")
plt.close(fig)

# ---- memory breakdown -----------------------------------------------------------
GiB = 2 ** 30
rows, labels = [], []
for m in MODELS:
    for mode, run in (("PyTorch", "torch"), ("MPK", "mpk_8tok")):
        t = tables(m, run)
        me = t["metrics"]
        kv = KV_GIB[m]
        lm = 153600 * HIDDEN[m] * 2 / GiB if mode == "MPK" else 0
        tg = t.get("tgraph_summary")
        shuf = tg["cudaMalloc_by_category_mib"]["shuffled_weight_copy"] / 1024 if tg else 0
        inter = tg["cudaMalloc_by_category_mib"]["intermediate"] / 1024 if tg else 0
        w = me["model_param_gib"]
        other_torch = me["torch_allocated_end_gib"] - w - kv - lm
        ctx = me["device_used_before_gib"]
        resid = me["device_used_after_run_gib"] - ctx - me["torch_allocated_end_gib"] - shuf - inter
        rows.append([ctx, w, kv + other_torch, lm, shuf + inter, resid])
        labels.append(f"{m.split('-')[1]} {mode}")
segs = ["CUDA context", "Weights", "KV cache (+RoPE tables)", "MPK padded lm_head copy",
        "MPK shuffled weights + intermediates", "Allocator cache + CUDA libs"]
fig, ax = plt.subplots(figsize=(7.0, 3.2))
left = [0.0] * len(rows)
for j, name in enumerate(segs):
    vals = [r[j] for r in rows]
    rects = ax.barh(range(len(rows)), vals, 0.62, left=left, color=S[j], label=name,
                    edgecolor=SURFACE, linewidth=1.2)
    for i, (r, v) in enumerate(zip(rects, vals)):
        if v >= 1.5:
            ax.text(left[i] + v / 2, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if j in (0, 1, 5, 6) else INK)
    left = [a + b for a, b in zip(left, vals)]
for i, tot in enumerate(left):
    ax.text(tot + 0.12, i, f"{tot:.2f} GiB", va="center", fontsize=8, fontweight="bold")
ax.set_yticks(range(len(rows)), labels)
ax.invert_yaxis()
ax.set_xlabel("GiB of device memory in use after the run (A100 40 GB)")
ax.set_xlim(0, 41)
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=3, fontsize=7)
save(fig, "fig_memory")
plt.close(fig)

# ---- memory MPK could release without changing the computation -----------------------------
# Idle KV pages: one request of at most 512 tokens fits in 1 of the 16 pages of 4096 tokens.
# Duplicated weights: reordered weight copies (the originals are never read by a task) plus the padded
# output-layer copy (the PyTorch-side total difference between the MPK and PyTorch runs).
fig, ax = plt.subplots(figsize=(6.4, 1.8))
for i, m in enumerate(MODELS):
    t, tt = tables(m, "mpk_8tok"), tables(m, "torch")
    total = t["metrics"]["device_used_after_run_gib"]
    idle_kv = KV_GIB[m] * 15 / 16
    dup = (t["tgraph_summary"]["cudaMalloc_by_category_mib"]["shuffled_weight_copy"] / 1024
           + t["metrics"]["torch_allocated_end_gib"] - tt["metrics"]["torch_allocated_end_gib"])
    parts = [("needed by this run", total - idle_kv - dup), ("idle KV cache pages", idle_kv),
             ("duplicated weights", dup)]
    left = 0.0
    for j, (name, v) in enumerate(parts):
        ax.barh(i, v / total * 100, 0.6, left=left, color=[S[0], S[2], S[4]][j], label=name if i == 0 else None,
                edgecolor=SURFACE, linewidth=1.2)
        ax.text(left + v / total * 50, i, f"{v / total * 100:.0f}%\n{v:.1f} GiB", ha="center", va="center",
                fontsize=7, color="white" if j == 0 else INK)
        left += v / total * 100
ax.set_yticks(range(len(MODELS)), [f"{m}\nMPK, {tables(m, 'mpk_8tok')['metrics']['device_used_after_run_gib']:.1f} GiB" for m in MODELS])
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("share of MPK's GPU memory (%)")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=7)
save(fig, "fig_memory_freeable")
plt.close(fig)

# ---- nvidia-smi memory timeline ---------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=True)
for ax, m in zip(axes, MODELS):
    for k, (run, name) in enumerate((("torch", "PyTorch"), ("mpk_8tok", "MPK"))):
        p = os.path.join(RAW, f"{m}_{DATE}", "traces", run, "smi_timeline.csv")
        rows_ = [r for r in csv.reader(open(p))][1:]
        ts = [dt.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f") for r in rows_]
        mem = [int(r[1]) / 1024 for r in rows_]
        x = [(t - ts[0]).total_seconds() for t in ts]
        ax.plot(x, mem, color=S[k], linewidth=1.6, label=name)
        ax.text(0.03, 0.95 - 0.09 * k, f"{name} peak {max(mem):.2f} GiB",
                transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=INK)
        if run == "mpk_8tok":
            plateau = mem[len(mem) // 2]
            ax.text(0.72 * x[-1], plateau - 1.5, "MPK: nvcc\nJIT compile", ha="center", va="top",
                    fontsize=7, color=INK2)
    ax.set_title(m, fontsize=8.5)
    ax.set_xlabel("seconds since process start")
axes[0].set_ylabel("GiB used (nvidia-smi, 100 ms)")
axes[0].set_ylim(0, 44)
handles, labs = axes[0].get_legend_handles_labels()
fig.legend(handles, labs, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, fontsize=7.5)
save(fig, "fig_timeline")
plt.close(fig)

# ---- intermediate buffers vs tokens per step ----------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=True)
STEP_TOKENS = [8, 64, 512]
for ax, m in zip(axes, MODELS):
    am, rest = [], []
    for n_tok in STEP_TOKENS:
        tg = tables(m, f"mpk_{n_tok}tok")["tgraph_summary"]
        a = tg["intermediate_buffers_mib"]["argmax_in"]
        am.append(a)
        rest.append(tg["cudaMalloc_by_category_mib"]["intermediate"] - a)
    x = range(len(STEP_TOKENS))
    b1 = ax.bar(x, am, 0.55, color=S[0], label="argmax_in (vocabulary scores)", edgecolor=SURFACE, linewidth=1.2)
    b2 = ax.bar(x, rest, 0.55, bottom=am, color=S[1], label="all other intermediates", edgecolor=SURFACE, linewidth=1.2)
    for i in x:
        ax.text(i, am[i] + rest[i] + 3, f"{am[i] + rest[i]:.1f} MiB", ha="center", fontsize=7.5)
    ax.set_xticks(list(x), [str(n) for n in STEP_TOKENS])
    ax.set_xlabel("tokens per step")
    ax.set_title(m, fontsize=8.5)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("MiB (cudaMalloc in generated .cu)")
axes[0].set_ylim(0, 275)
axes[0].legend(loc="upper left", fontsize=7)
save(fig, "fig_intermediates_tokens")
plt.close(fig)

# ---- task time by type (one step) --------------------------------------------
stats = {}
for m in MODELS:
    p = os.path.join(EXP, f"{m}_{DATE}", "tables", "mpk_8tok_prof", "profile_task_stats.csv")
    stats[m] = {r["task_type"]: float(r["total_us"]) for r in csv.DictReader(open(p))}
types = sorted(stats["Qwen3-8B"], key=lambda k: -stats["Qwen3-8B"][k])[:6][::-1]
fig, ax = plt.subplots(figsize=(5.8, 3.0))
h = 0.27
for k, m in enumerate(MODELS):
    vals = [stats[m].get(t, 0) / 1000 for t in types]
    rects = ax.barh([i + (h + 0.01) * (1 - k) for i in range(len(types))], vals, h,
                    color=S[k], label=m)
    bar_label(ax, rects, lambda v: f"{v:.1f}", horizontal=True)
ax.set_yticks(range(len(types)), [t.replace("TASK_", "") for t in types])
ax.set_xlabel("summed task time in one step, all 96 workers (ms)")
ax.set_xlim(0, 1.18 * max(v / 1000 for st in stats.values() for v in st.values()))
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", fontsize=7.5)
save(fig, "fig_task_types")
plt.close(fig)

# ---- per-worker timeline of one step (0.6B) --------------------------------------
GROUPS = [("TASK_LINEAR", "LINEAR"), ("TASK_LINEAR_WITH_RESIDUAL", "LINEAR_WITH_RESIDUAL"),
          ("TASK_PAGED_ATTENTION_1", "PAGED_ATTENTION"), ("TASK_SILU_MUL", "SILU_MUL"),
          ("TASK_RMS_NORM", "RMS_NORM")]
gidx = {k: i for i, (k, _) in enumerate(GROUPS)}
p = os.path.join(RAW, f"Qwen3-0.6B_{DATE}", "traces", "mpk_8tok_prof", "Qwen3-0.6B.csv")
ev = [r for r in csv.DictReader(open(p)) if not r["task_type_name"].startswith("TASK_SCHD")]
t0 = min(int(r["begin_ts"]) for r in ev)
fig, ax = plt.subplots(figsize=(6.4, 2.9))
per = {i: [] for i in range(len(GROUPS) + 1)}
for r in ev:
    g = gidx.get(r["task_type_name"], len(GROUPS))
    per[g].append((int(r["block_idx"]), (int(r["begin_ts"]) - t0) / 1e3, int(r["duration_ns"]) / 1e3))
for g, items in per.items():
    for b, s, d in items:
        ax.broken_barh([(s, max(d, 0.4))], (b - 0.42, 0.84), facecolors=S[g] if g < len(GROUPS) else S[5])
handles = [plt.Rectangle((0, 0), 1, 1, color=S[i]) for i in range(len(GROUPS))] + [plt.Rectangle((0, 0), 1, 1, color=S[5])]
ax.legend(handles, [n for _, n in GROUPS] + ["embed / argmax / other"], loc="upper center",
          bbox_to_anchor=(0.5, -0.2), ncol=6, fontsize=6.8, handlelength=1.0)
ax.set_xlabel("time within the step (microseconds)")
ax.set_ylabel("worker (SM) id")
ax.set_ylim(96, -1)
ax.grid(axis="y", visible=False)
save(fig, "fig_gantt")
plt.close(fig)
print("figures written to", OUT)
