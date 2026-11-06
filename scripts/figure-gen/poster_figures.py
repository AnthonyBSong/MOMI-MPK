"""Poster figure: in MPK, allocated GPU memory is far larger than the memory actually used.

Requires: Python 3.8+, matplotlib >= 3.5, no GPU. Usage:
    python scripts/figure-gen/poster_figures.py <experiments_dir> <out_dir>
Reads <model>_110226/tables/{mpk_8tok,torch}/ (week-1 memory, in git) and
Qwen3-1.7B_110426/tables/sim_mpk_peak60/kv_timeline.csv and replay_comparison.csv (busiest BurstGPT minute, in git;
vLLM only for the one-line reference in the right panel).
Writes <out_dir>/fig_poster_memory_gap.pdf and .png (200 dpi).
Left: MPK's GPU memory per model, split as in the week-1 report: needed by the run, KV cache pages one request never
touches (one request of at most 512 tokens fits in 1 of the 16 pages), and duplicated weights (reordered weight
copies whose originals no task reads, plus the padded output-layer copy). Right: KV cache slots allocated and slots
holding a token during the busiest BurstGPT minute under MPK's KV policy (simulated; the simulator matches MPK's own KV
page log step for step).
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
MODELS = ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-8B"]
KV_GIB = {"Qwen3-0.6B": 7.0, "Qwen3-1.7B": 7.0, "Qwen3-8B": 9.0}  # 16 pages x 4096 tokens, all layers
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
SURFACE, INK, INK2, GRID, OTHER = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#c9c7c1"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
})


def table(model, run, name):
    return json.load(open(os.path.join(EXP, f"{model}_110226", "tables", run, name)))


def kv_timeline(run):
    """The simulator's samples, 50 ms apart, as they are: allocated KV is always a whole number of pages."""
    rows = list(csv.DictReader(open(os.path.join(EXP, "Qwen3-1.7B_110426", "tables", run, "kv_timeline.csv"))))
    return ([float(r["t_s"]) for r in rows], [int(r["allocated_kv_tokens"]) for r in rows],
            [int(r["live_kv_tokens"]) for r in rows])


# stacked for a narrow poster column: memory per model on top, real traffic below
fig = plt.figure(figsize=(7.0, 9.6))
gs = fig.add_gridspec(4, 1, height_ratios=[2.1, 0.75, 1.9, 0.85], hspace=0.12)
a = fig.add_subplot(gs[0])
b = fig.add_subplot(gs[2])
c = fig.add_subplot(gs[3], sharex=b)  # the filled slots alone, zoomed

# left: what MPK's GPU memory holds, one request
LEFT = (("needed: weights, 1 KV page, runtime", S[0]), ("reserved KV pages never used (15 of 16)", S[2]),
        ("duplicate copies of the weights", S[4]))
for i, m in enumerate(MODELS):
    met, met_t = table(m, "mpk_8tok", "metrics.json"), table(m, "torch", "metrics.json")
    tg = table(m, "mpk_8tok", "tgraph_summary.json")
    total = met["device_used_after_run_gib"]
    idle_kv = KV_GIB[m] * 15 / 16
    dup = (tg["cudaMalloc_by_category_mib"]["shuffled_weight_copy"] / 1024
           + met["torch_allocated_end_gib"] - met_t["torch_allocated_end_gib"])
    left = 0.0
    for (name, color), v in zip(LEFT, (total - idle_kv - dup, idle_kv, dup)):
        a.barh(i, v, 0.62, left=left, color=color, label=name if i == 0 else None, edgecolor=SURFACE, linewidth=1.5)
        if v > 3.0:
            a.text(left + v / 2, i, f"{v:.1f}", ha="center", va="center", fontsize=10,
                   color="white" if color == S[0] else INK)
        left += v
    a.text(total + 0.8, i, f"{total:.1f} GiB in total,\n{(idle_kv + dup) / total * 100:.0f}% never used",
           va="center", fontsize=10, fontweight="bold")
a.set_yticks(range(len(MODELS)), MODELS)
a.invert_yaxis()
a.set_xlim(0, 50)
a.set_xticks(range(0, 41, 10))
a.set_xlabel("GPU memory (GiB) of MPK serving one request")
a.grid(axis="y", visible=False)
a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=9.5)
a.set_title("One request: most of MPK's memory is never used", fontsize=12, loc="left", fontweight="bold")

# right: MPK's KV cache under real traffic, every 50 ms sample
t, alloc, live = kv_timeline("sim_mpk_peak60")
rc = {r["run"]: r for r in csv.DictReader(open(os.path.join(EXP, "Qwen3-1.7B_110426", "tables",
                                                             "replay_comparison.csv")))}
mpk, vllm = rc["sim_mpk_peak60"], rc["replay_vllm_peak60"]  # the same summary numbers as the report
alloc_mean, live_mean = float(mpk["allocated_kv_mean"]), float(mpk["live_kv_mean"])
PAGE = 4096
b.fill_between(t, alloc, step="post", color=OTHER, linewidth=0,
               label="handed out (whole 4,096-slot pages)")
b.fill_between(t, live, step="post", color=S[1], linewidth=0, label="filled (slots holding a token)")
b.set_ylim(0, 3.15 * PAGE)
b.set_yticks([0, PAGE, 2 * PAGE, 3 * PAGE], ["0", "1 page", "2 pages", "3 pages"])
b.set_ylabel("KV pages handed out")
sec = b.secondary_yaxis("right")  # the same scale in slots: 1 page = 4,096 slots
sec.set_yticks([0, PAGE, 2 * PAGE, 3 * PAGE], ["0", "4,096", "8,192", "12,288"])
sec.set_ylabel("slots")
b.annotate(f"{float(mpk['unused_in_allocated_pct']):.0f}% of handed-out slots stay empty", xy=(45, PAGE),
           xytext=(25, 2.3 * PAGE), fontsize=10, fontweight="bold", arrowprops=dict(arrowstyle="->", color=INK2))
b.tick_params(labelbottom=False)
b.set_title("Real traffic: MPK's KV pages are almost empty", fontsize=12, loc="left", fontweight="bold")

c.fill_between(t, live, step="post", color=S[1], linewidth=0)
c.set_ylim(0, 1024)
c.set_yticks([0, 512, 1024], ["0", "512", "1,024"])
c.set_ylabel("filled slots\n(zoomed)")
c.text(0.99, 0.92, f"filled: {live_mean:,.0f} on average, at most {int(mpk['live_kv_peak']):,}",
       transform=c.transAxes, ha="right", va="top", fontsize=9)
c.set_xlabel("seconds (busiest BurstGPT minute, Qwen3-1.7B; MPK's KV policy, simulated)", fontsize=9.5)
handles, labels = b.get_legend_handles_labels()
c.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.45, -0.5), ncol=2, fontsize=9.5)

fig.savefig(os.path.join(OUT, "fig_poster_memory_gap.pdf"), metadata={"CreationDate": None})
fig.savefig(os.path.join(OUT, "fig_poster_memory_gap.png"), dpi=200)
print("written", os.path.join(OUT, "fig_poster_memory_gap.pdf"))

