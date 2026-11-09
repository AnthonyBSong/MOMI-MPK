"""Poster figure: prefill vs decode on MPK, Qwen3-0.6B, one request (39-token prompt, 8 tokens per step).

Requires: Python 3.8+, matplotlib, numpy; no GPU. Usage:
    python scripts/figure-gen/prefill_decode_figure.py [out_dir]   (default figures/week2)
Writes fig_prefill_decode.pdf and .png.

Sources (all from experiments/Qwen3-0.6B_110526/):
  * time per step: MEASURED, tables/w2_r1_prof_all/steps.csv (whole-run profile, one row per scheduling pass);
    steps 1-5 carry the prompt (8+8+8+8+7 tokens), the rest one decode token each.
  * weights read per step: the union of weight bytes every task of the task graph reads (limo.tgraph), the same
    for every step; the embedding task reads only the rows of its tokens and is left out.
  * intermediates: peak live bytes from limo.lifetimes for the 8-token graph (tables/mpk_8tok). Every intermediate
    buffer has one row per token in the step (the 64-token graph's peak is exactly 8x), so a decode step with one
    token holds 1/8 of it.
  * KV cache: bytes per token = 28 layers x 2 (K, V) x 8 heads x 128 x 2 bytes; a step writes its new tokens and its
    attention reads every stored token of the request (the prompt so far in prefill, the whole context in decode).
"""
import collections
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from limo.tgraph import TaskGraph, classify, merge  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "figures", "week2")
EXP = os.path.join(ROOT, "experiments", "Qwen3-0.6B_110526")
RUN = "w2_r1_prof_all"
PROMPT, T = 39, 8
KV_TOKEN = 28 * 2 * 8 * 128 * 2  # bytes of K and V per token, all layers

# ---- measured step times
st = list(csv.DictReader(open(os.path.join(EXP, "tables", RUN, "steps.csv"))))
b = [int(r["begin_ns"]) for r in st]
dur = [(y - x) / 1e6 for x, y in zip(b, b[1:])]  # ms; dur[i] = step i+1
n_pre = -(-PROMPT // T)
pre_ms, dec_ms = dur[:n_pre], dur[n_pre:]
pre_tok = [min(T, PROMPT - i * T) for i in range(n_pre)]
ms_per_tok_pre = sum(pre_ms) / PROMPT
ms_per_tok_dec = sorted(dec_ms)[len(dec_ms) // 2]

# ---- weights read per step (from the task graph)
g = TaskGraph.load(os.path.join(EXP, "tgraphs", RUN))
used = {x.tensor for t in g.tasks for x in t.inputs + t.outputs}
rng = collections.defaultdict(list)
for t in g.tasks:
    if t.name == "EMBEDDING":
        continue
    for x in t.inputs:
        if classify(x.tensor, g.mallocs, x.tensor in used) in ("weight", "shuffled_weight_copy"):
            rng[x.tensor].append((x.offset, x.end))
w_step = sum(e - s for r in rng.values() for s, e in merge(r)) / 2**30  # GiB

# ---- intermediates
lt = json.load(open(os.path.join(EXP, "tables", "mpk_8tok", "lifetimes_summary.json")))
alloc_mib = lt["sum_cudaMalloc_intermediate_bytes"] / 2**20
live_pre = lt["peak_live_bytes"] / 2**20
live_dec = live_pre / T

# ---- KV per step, averaged over the run's steps
kv_w_pre = sum(pre_tok) / n_pre * KV_TOKEN / 2**20
kv_w_dec = KV_TOKEN / 2**20
kv_r_pre = sum(min(PROMPT, (i + 1) * T) for i in range(n_pre)) / n_pre * KV_TOKEN / 2**20
kv_r_dec = sum(PROMPT + 1 + j for j in range(len(dec_ms))) / len(dec_ms) * KV_TOKEN / 2**20

print(f"steps: {n_pre} prefill {[round(x, 2) for x in pre_ms]} ms, {len(dec_ms)} decode, median {ms_per_tok_dec:.2f} ms")
print(f"ms/token prefill {ms_per_tok_pre:.3f} decode {ms_per_tok_dec:.3f} ({ms_per_tok_dec / ms_per_tok_pre:.1f}x)")
print(f"weights/step {w_step:.3f} GiB; per token prefill {w_step / T:.3f} decode {w_step:.3f}")
print(f"intermediates alloc {alloc_mib:.2f} MiB, live prefill {live_pre:.2f} decode {live_dec:.3f}")
print(f"KV/step written {kv_w_pre:.2f} vs {kv_w_dec:.2f} MiB; read {kv_r_pre:.2f} vs {kv_r_dec:.2f} MiB")

# ---- figure
C_PRE, C_DEC = "#2a78d6", "#eb6834"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
})
fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.75), gridspec_kw={"wspace": 0.55})


def bars(ax, vals, fmt, title, unit, xt=("prefill", "decode"), colors=(C_PRE, C_DEC), x=None):
    x = x if x is not None else list(range(len(vals)))
    ax.bar(x, vals, 0.62, color=colors, linewidth=0)
    top = max(vals)
    for xi, v in zip(x, vals):
        ax.annotate(fmt(v), (xi, v), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8, fontweight="bold")
    if len(xt) == len(x):
        ax.set_xticks(x, xt)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, top * 1.28)
    ax.set_ylabel(unit, fontsize=7.5)
    ax.grid(axis="x", visible=False)
    ax.set_title(title, fontsize=8.5, loc="left", fontweight="bold", pad=8)


a1, a2, a3, a4 = axes
bars(a1, [ms_per_tok_pre, ms_per_tok_dec], lambda v: f"{v:.2f}", "Time per token", "ms (measured on GPU)")
a1.text(0.5, -0.17, f"step: {sum(pre_ms) / n_pre:.1f} ms for 8 tokens\nvs {ms_per_tok_dec:.1f} ms for 1",
        transform=a1.transAxes, ha="center", va="top", fontsize=7, color=INK2)

bars(a2, [w_step / T, w_step], lambda v: f"{v:.2f}", "Weights read per token", "GiB")
a2.text(0.5, -0.17, f"every step reads all {w_step:.2f} GiB;\nprefill shares it over 8 tokens",
        transform=a2.transAxes, ha="center", va="top", fontsize=7, color=INK2)

bars(a3, [live_pre, live_dec], lambda v: f"{v:.2f}", "Intermediates in use", "MiB")
a3.axhline(alloc_mib, color=INK2, linewidth=0.9, linestyle=(0, (3, 2)))
a3.set_ylim(0, alloc_mib * 1.22)
a3.annotate(f"allocated {alloc_mib:.2f}", (1.35, alloc_mib), xytext=(0, 2), textcoords="offset points",
            ha="right", va="bottom", fontsize=7, color=INK2)
a3.text(0.5, -0.17, "buffers hold 8 token rows;\ndecode fills 1 of 8",
        transform=a3.transAxes, ha="center", va="top", fontsize=7, color=INK2)

bars(a4, [kv_w_pre, kv_w_dec, kv_r_pre, kv_r_dec], lambda v: f"{v:.2f}", "KV cache per step", "MiB",
     xt=("written", "read"), colors=(C_PRE, C_DEC, C_PRE, C_DEC), x=[0, 0.7, 1.8, 2.5])
a4.set_xticks([0.35, 2.15], ["written", "read"])
a4.text(0.5, -0.17, "decode reads the whole context,\ngrowing 0.11 MiB every token",
        transform=a4.transAxes, ha="center", va="top", fontsize=7, color=INK2)

from matplotlib.patches import Patch  # noqa: E402
fig.legend(handles=[Patch(color=C_PRE, label=f"prefill: 8 prompt tokens per step"),
                    Patch(color=C_DEC, label="decode: 1 new token per step")],
           loc="upper left", bbox_to_anchor=(0.06, 1.1), ncol=2, fontsize=8)
fig.text(0.06, 1.13, "Prefill vs. decode on MPK (Qwen3-0.6B, one request)", fontsize=10.5, fontweight="bold",
         ha="left", va="bottom")
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "fig_prefill_decode.pdf"), metadata={"CreationDate": None})
fig.savefig(os.path.join(OUT, "fig_prefill_decode.png"), dpi=220)
print("wrote", os.path.join(OUT, "fig_prefill_decode.pdf"))
