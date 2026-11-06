"""Figures for the serving-system baselines and the MPK problems in docs/report/week1/week1_report.tex.

Requires: Python 3.8+, matplotlib >= 3.5, no GPU. Usage:
    python scripts/figure-gen/baseline_figures.py <experiments_dir> <out_dir> [--png]
Reads <experiments_dir>/<model>_110426/tables/ (baseline_comparison.csv, replay timelines, output_layer_check/),
<model>_110226/tables/mpk_8tok/tgraph_summary.json (MPK's week-1 allocation inventory) and
Qwen3-0.6B_110526/tables/probe_stock_b8/output_layer_scores_excerpt.csv (MPK's saved output-layer scores); all in git.
Writes fig_bl_*.pdf into <out_dir> (figures/week1/); --png also writes preview PNGs.
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP, OUT = sys.argv[1:3]
PNG = "--png" in sys.argv[3:]
os.makedirs(OUT, exist_ok=True)
MODELS = ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-8B"]
HIDDEN = {"Qwen3-0.6B": 1024, "Qwen3-1.7B": 2048, "Qwen3-8B": 4096}
GiB = 2 ** 30

# Same palette and style as week1_figures.py (dataviz reference palette, light mode, validated).
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK2, GRID, OTHER = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#c9c7c1"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
# One color per system, the same in every figure: PyTorch blue and MPK orange as in week 1.
SYS = {"PyTorch": S[0], "MPK": S[1], "SGLang": S[2], "vLLM": S[3]}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), metadata={"CreationDate": None})  # byte-reproducible
    if PNG:
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=130)
    plt.close(fig)


def tdir(model, date="110426"):
    return os.path.join(EXP, f"{model}_{date}", "tables")


def comparison(model):
    rows = list(csv.DictReader(open(os.path.join(tdir(model), "baseline_comparison.csv"))))
    return {(r["run"], int(r["batch"])): r for r in rows}


def f(r, k):
    return float(r[k]) if r.get(k) not in (None, "") else None


C = {m: comparison(m) for m in MODELS}

# ---- 1. time per output token, one request ---------------------------------------------------
SPEED = [("MPK", "MPK", ["mpk_proto_128tok"]), ("SGLang", "SGLang", ["sglang_default"]),
         ("vLLM", "vLLM", ["vllm_default"]),
         ("PyTorch: fusion + CUDA graph", "PyTorch", ["pt_fusion_cudagraph"]),
         ("PyTorch: CUDA graph only", "PyTorch", ["pt_cudagraph"]),
         ("PyTorch: fusion only", "PyTorch", ["pt_fusion", "pt_fusion_first"]),
         ("PyTorch: eager", "PyTorch", ["pt_eager", "pt_eager_first"])]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
for ax, m in zip(axes, MODELS):
    for i, (label, sysname, runs) in enumerate(SPEED):
        vals = [f(C[m][(r, 1)], "tpot_ms") for r in runs if (r, 1) in C[m]]
        v = vals[0]
        ax.barh(i, v, 0.62, color=SYS[sysname], edgecolor=SURFACE, linewidth=1.2)
        if len(vals) > 1:   # every run made: the modes without CUDA graphs vary between shared nodes
            ax.plot([min(vals), max(vals)], [i, i], color=INK, linewidth=1.0)
            ax.plot([min(vals), max(vals)], [i, i], "|", color=INK, markersize=6)
        ax.text(max(vals) * 1.02 + 0.3, i, f"{v:.1f}" if v >= 20 else f"{v:.2f}", va="center", fontsize=7.5)
    ax.set_title(m, fontsize=9)
    ax.set_xlim(0, max(f(C[m][(r, 1)], "tpot_ms") for _, _, rs in SPEED for r in rs if (r, 1) in C[m]) * 1.28)
    ax.set_xlabel("ms per output token")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(SPEED)), [s[0] for s in SPEED])
axes[0].invert_yaxis()
save(fig, "fig_bl_speed")

# ---- 2. eight requests at once -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.4, 2.3))
h = 0.26
for j, (name, run) in enumerate([("SGLang", "sglang_default"), ("vLLM", "vllm_default"), ("MPK", None)]):
    vals = []
    for m in MODELS:
        if run:
            vals.append(f(C[m][(run, 8)], "throughput_tok_s"))
        else:  # MPK: the whole run of 8 x 128 tokens, timed by the demo (includes the kernel launch)
            o = json.load(open(os.path.join(tdir(m), "fix_b8_128tok", "output.json")))
            vals.append(8 * 128 / (o["latency_ms_per_token"] * (o["prompt_length"] + o["generate_length"]) / 1e3))
    ys = [i + (j - 1) * h for i in range(len(MODELS))]
    rects = ax.barh(ys, vals, h * 0.92, color=SYS[name], label=name if name != "MPK" else "MPK (with our fix)",
                    edgecolor=SURFACE, linewidth=1.0)
    for y, v in zip(ys, vals):
        ax.text(v + 30, y, f"{v:,.0f}", va="center", fontsize=7.5)
ax.set_yticks(range(len(MODELS)), MODELS)
ax.invert_yaxis()
ax.set_xlabel("generated tokens per second, 8 requests of 128 tokens")
ax.set_xlim(0, 3600)
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", fontsize=7.5)
save(fig, "fig_bl_batch8")

# ---- 3. GPU memory with the same KV pool -------------------------------------------------------
segs = ["Weights", "KV cache pool", "MPK: duplicated weights", "CUDA graphs", "Everything else"]
colors = [S[1], S[2], S[4], S[6], OTHER]
rows, labels = [], []
for m in MODELS:
    tg = json.load(open(os.path.join(tdir(m, "110226"), "mpk_8tok", "tgraph_summary.json")))
    dup = tg["cudaMalloc_by_category_mib"]["shuffled_weight_copy"] / 1024 + 153600 * HIDDEN[m] * 2 / GiB
    for name, run in (("MPK", "mpk_proto_128tok"), ("vLLM", "vllm_mpk_kv"), ("SGLang", "sglang_mpk_kv")):
        r = C[m][(run, 1)]
        w, kv, total = f(r, "weights_gib"), f(r, "kv_pool_gib"), f(r, "smi_peak_gib")
        d = dup if name == "MPK" else 0.0
        g = f(r, "cuda_graph_gib") or 0.0
        rows.append([w, kv, d, g, total - w - kv - d - g])
        labels.append(f"{m.split('-')[1]} {name}")
fig, ax = plt.subplots(figsize=(7.0, 3.0))
left = [0.0] * len(rows)
for j, name in enumerate(segs):
    vals = [r[j] for r in rows]
    ax.barh(range(len(rows)), vals, 0.62, left=left, color=colors[j], label=name, edgecolor=SURFACE, linewidth=1.2)
    for i, v in enumerate(vals):
        if v >= 1.5:
            ax.text(left[i] + v / 2, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                    color="white" if j in (0, 2) else INK)
    left = [a + b for a, b in zip(left, vals)]
for i, tot in enumerate(left):
    ax.text(tot + 0.25, i, f"{tot:.1f} GiB", va="center", fontsize=8, fontweight="bold")
ax.set_yticks(range(len(rows)), labels)
for i in (3, 6):
    ax.axhline(i - 0.5, color=GRID, linewidth=0.8)
ax.invert_yaxis()
ax.set_xlim(0, 41)
ax.set_xlabel("peak GPU memory (GiB), all three systems with MPK's KV pool of 65,536 tokens")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=5, fontsize=7)
save(fig, "fig_bl_memory")

# ---- 4. what fusion and CUDA graphs change in PyTorch ------------------------------------------
MODES = [("Eager", "pt_eager"), ("CUDA graph only", "pt_cudagraph"), ("Fusion only", "pt_fusion"),
         ("Fusion + CUDA graph", "pt_fusion_cudagraph")]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
for ax, m in zip(axes, MODELS):
    for i, (label, run) in enumerate(MODES):
        r = C[m][(run, 1)]
        gpu, tpot = f(r, "profile_gpu_ms_per_token"), f(r, "profile_tpot_ms")
        busy = min(gpu, tpot)
        ax.barh(i, busy, 0.62, color=S[0], label="GPU working" if i == 0 else None, edgecolor=SURFACE, linewidth=1.2)
        ax.barh(i, max(tpot - busy, 0), 0.62, left=busy, color=OTHER, label="GPU waiting for the host" if i == 0 else None,
                edgecolor=SURFACE, linewidth=1.2)
        launches = f(r, "profile_kernel_launch_calls_per_token")
        tag = "1 graph" if f(r, "profile_graph_launches_per_token") else f"{launches:,.0f} launches"
        ax.text(max(tpot, gpu) * 1.03 + 0.3, i, f"{tpot:.1f} ms\n{tag}", va="center", fontsize=6.5, linespacing=0.95)
    mpk = f(C[m][("mpk_proto_128tok", 1)], "tpot_ms")
    ax.axvline(mpk, color=SYS["MPK"], linewidth=1.4, linestyle="--", label="MPK, one kernel" if m == MODELS[0] else None)
    ax.set_title(m, fontsize=9)
    ax.set_xlim(0, max(f(C[m][(r, 1)], "profile_tpot_ms") for _, r in MODES) * 1.6)
    ax.set_xlabel("ms per output token")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(MODES)), [x[0] for x in MODES])
axes[0].invert_yaxis()
axes[0].legend(loc="upper center", bbox_to_anchor=(1.7, -0.3), ncol=3, fontsize=7.5)
save(fig, "fig_bl_ladder")

# ---- 5. busiest BurstGPT minute: allocated against live KV, and waiting requests ----------------
def timeline(run, bin_s=0.5):
    """Means over bins of bin_s seconds (the samples are 50 ms apart; requests last well under a second)."""
    rows = list(csv.DictReader(open(os.path.join(tdir("Qwen3-1.7B"), run, "kv_timeline.csv"))))
    bins = {}
    for r in rows:
        bins.setdefault(int(float(r["t_s"]) / bin_s), []).append(r)
    keys = sorted(bins)
    mean = lambda k, col: sum(int(r[col]) for r in bins[k]) / len(bins[k])
    return ([k * bin_s for k in keys], [mean(k, "allocated_kv_tokens") for k in keys],
            [mean(k, "live_kv_tokens") for k in keys], [mean(k, "queued") for k in keys])

fig, axes = plt.subplots(3, 1, figsize=(7.0, 4.6), sharex=True, gridspec_kw={"height_ratios": [1, 1, 0.8]})
for ax, (name, run) in zip(axes[:2], (("vLLM", "replay_vllm_peak60"), ("MPK, simulated", "sim_mpk_peak60"))):
    t, alloc, live, _ = timeline(run)
    ax.fill_between(t, alloc, step="post", color=OTHER, linewidth=0, label="allocated KV slots")
    ax.step(t, live, where="post", color=SYS["MPK" if "MPK" in name else "vLLM"], linewidth=1.2,
            label="KV slots holding a token")
    ax.set_ylim(0, 9000)
    ax.set_ylabel("KV tokens")
    ax.text(0.01, 0.92, name, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="top")
    ax.legend(loc="upper right", fontsize=7, ncol=2)
axes[0].text(0.5, 0.45, "allocated and held almost coincide: 16-token blocks leave 2.9% of slots empty",
             transform=axes[0].transAxes, ha="center", fontsize=7.5, color=INK2)
for name, run in (("vLLM", "replay_vllm_peak60"), ("MPK, simulated", "sim_mpk_peak60")):
    t, _, _, q = timeline(run)
    axes[2].step(t, q, where="post", color=SYS["MPK" if "MPK" in name else "vLLM"], linewidth=1.4, label=name)
axes[2].set_ylabel("requests\nwaiting")
axes[2].set_xlabel("seconds into the busiest BurstGPT minute (Qwen3-1.7B, means over half-second windows)")
axes[2].legend(loc="upper left", fontsize=7)
save(fig, "fig_bl_kv_timeline")

# ---- 6. problem 1: where the second KV page is addressed --------------------------------------------
fig, ax = plt.subplots(figsize=(6.6, 1.5))
ax.set_xscale("log")
ax.axvspan(1, 16 * 8192, color=S[2], alpha=0.18, linewidth=0)
ax.text(30, 0.62, "the KV cache pool: 16 pages of K and V, 131,072 rows", fontsize=7.5, va="center")
for x, txt, col, yy in ((8192, "page 1, correct\naddress: row 8,192", S[0], 0.12),
                        (897988541, "page 1 as the A100 kernel\ncomputed it: row 897,988,541", S[7], 0.12)):
    ax.plot([x], [0.35], "v", color=col, markersize=9)
    ax.text(x, yy, txt, ha="center", va="center", fontsize=7.5)
ax.set_xlim(1, 2e10)
ax.set_ylim(0, 0.8)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.grid(axis="y", visible=False)
ax.set_xlabel("row of the KV cache addressed (log scale)")
save(fig, "fig_bl_page_address")

# ---- 7. problem 2: which columns explain MPK's tokens ----------------------------------------------
RULES = [("agree_excluding_nothing", "nothing"), ("agree_excluding_ids_0_63", "token ids\n0-63"),
         ("agree_excluding_first_64_of_every_task", "first 64 of\nevery task"),
         ("agree_excluding_first_64_of_tasks_2_96", "first 64 of\ntasks 2-96")]
avail = [m for m in MODELS if os.path.exists(os.path.join(tdir(m), "output_layer_check", "agreement.csv"))]
if avail:
    fig, axes = plt.subplots(1, len(avail), figsize=(3.6 * len(avail), 2.5), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], avail):
        rows = list(csv.DictReader(open(os.path.join(tdir(m), "output_layer_check", "agreement.csv"))))
        first = [r for r in rows if r["run"] == "request 1 of 8"][0]
        later = [r for r in rows if r["run"].startswith("request") and r["run"] != "request 1 of 8"]
        for j, (name, vals) in enumerate((
                ("first request", [100 * float(first[k]) / float(first["positions"]) for k, _ in RULES]),
                ("requests 2-8 (mean)", [100 * sum(float(r[k]) / float(r["positions"]) for r in later) / len(later)
                                        for k, _ in RULES]))):
            xs = [i + (j - 0.5) * 0.36 for i in range(len(RULES))]
            ax.bar(xs, vals, 0.34, color=[S[1], S[0]][j], label=name, edgecolor=SURFACE, linewidth=1.0)
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.6, f"{v:.0f}", ha="center", fontsize=7)
        ax.set_xticks(range(len(RULES)), [x[1] for x in RULES], fontsize=7)
        ax.set_ylim(60, 104)
        ax.set_title(m, fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("% of positions where MPK's token\nis PyTorch's best, excluding ...")
    axes[0][-1].legend(loc="upper center", bbox_to_anchor=(-0.08, -0.25), ncol=2, fontsize=7.5)
    save(fig, "fig_bl_output_layer")
# ---- 8. problem 2: MPK's saved scores against PyTorch's product of the same input ------------------
EXC = os.path.join(tdir("Qwen3-0.6B", "110526"), "probe_stock_b8", "output_layer_scores_excerpt.csv")
if os.path.exists(EXC):
    rows = list(csv.DictReader(open(EXC)))
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 3.4), sharey=True)
    for i, r in enumerate((1, 2)):
        for j, t in enumerate((1, 2)):
            ax = axes[i][j]
            pts = [q for q in rows if int(q["row"]) == r and int(q["task"]) == t]
            xs = [int(q["column"]) for q in pts]
            ax.axvspan(xs[0] - 0.5, xs[0] + 63.5, color=OTHER, alpha=0.45, linewidth=0)
            ax.plot(xs, [float(q["pytorch"]) for q in pts], color=S[0], linewidth=2.6, alpha=0.55,
                    label="PyTorch, same input")
            ax.plot(xs, [float(q["mpk"]) for q in pts], color=S[1], linewidth=1.0, label="MPK")
            ax.set_xlim(xs[0] - 0.5, xs[-1] + 0.5)
            ax.set_xticks([xs[0], xs[0] + 64, xs[0] + 128, xs[-1] + 1])
            ax.set_title(f"row {r}, task {t} (columns {xs[0]:,}-{xs[-1]:,})", fontsize=8)
            ax.grid(axis="x", visible=False)
            ax.text(xs[0] + 32, 0.93, "first 64 columns", transform=ax.get_xaxis_transform(), ha="center",
                    fontsize=6.8, color=INK2)
        axes[i][0].set_ylabel("score (logit)")
    axes[0][0].set_ylim(-13, 19)  # headroom for the block labels
    axes[1][0].set_xlabel("vocabulary column")
    axes[1][1].set_xlabel("vocabulary column")
    axes[0][1].legend(loc="upper center", bbox_to_anchor=(-0.08, 1.42), ncol=2, fontsize=7.5)
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig_bl_output_scores")
print("figures written to", OUT)
