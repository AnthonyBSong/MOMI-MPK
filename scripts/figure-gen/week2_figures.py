"""Week-2 runtime memory figures from the week2_memory runs (configs/workloads/week2_memory.json).

Requires: Python 3.10+, matplotlib, numpy. No GPU. Inputs are the tables written by `python -m limo.trace run`
(kv_steps.csv, kv_summary.json) and the driver's memory_phases.json.
Usage: python scripts/figure-gen/week2_figures.py <experiments_dir> <date MMDDYY> <out_dir>
Writes:
  fig_kv_page_size.pdf  Qwen3-0.6B, BurstGPT typical window, R=8: allocated KV (pages x page size) and live KV tokens
                        per step for 4096-, 256- and 128-token pages (same pool bytes).
  fig_kv_slots.pdf      the same window with R = 1, 2, 4, 8 batch slots: allocated KV per step (4096-token pages).
  fig_memory_phases.pdf GPU memory after each phase of a run (w2_r1), per model, split into the torch allocator
                        (weights, KV pool, driver tensors) and the rest (CUDA context + MPK's own cudaMallocs).
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # reference palette slots 1-4, fixed order
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def kv(exp, run):
    rows = list(csv.DictReader(open(os.path.join(exp, "tables", run, "kv_steps.csv"))))
    s = json.load(open(os.path.join(exp, "tables", run, "kv_summary.json")))
    return rows, s


def main(root, date, out):
    os.makedirs(out, exist_ok=True)
    e06 = os.path.join(root, f"Qwen3-0.6B_{date}")

    # page size: left panel all three, right panel zoomed to the small pages (the 4096-token curve dwarfs them)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    runs = [("w2_burst_typ_R8", 4096), ("w2_burst_typ_R8_page256", 256), ("w2_burst_typ_R8_page128", 128)]
    for k, ax in enumerate(axes):
        style(ax)
        for color, (run, page) in zip(SERIES, runs):
            if k == 1 and page == 4096:
                continue
            rows, s_ = kv(e06, run)
            x = [int(r["pass"]) for r in rows]
            ax.step(x, [int(r["live_pages"]) * page / 1e3 for r in rows], where="post", color=color, linewidth=2,
                    label=f"allocated, {page}-token pages (live/allocated {s_['mean_live_tokens_over_allocated']:.0%})")
        rows, _ = kv(e06, runs[0][0])
        ax.plot([int(r["pass"]) for r in rows], [int(r["sim_live_tokens"]) / 1e3 for r in rows], color=INK,
                linewidth=1, linestyle=":", label="live KV tokens")
        ax.set_xlabel("step (scheduling pass)", fontsize=9, color=INK)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    axes[0].set_ylabel("KV tokens (thousands)", fontsize=9, color=INK)
    axes[0].set_title("Qwen3-0.6B, BurstGPT typical window, 8 slots", fontsize=10, color=INK, loc="left")
    axes[1].set_title("zoom: 256- and 128-token pages", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_kv_page_size.pdf"))

    # slots
    fig, ax = plt.subplots(figsize=(7, 3.2))
    style(ax)
    for color, R in zip(SERIES, [1, 2, 4, 8]):
        rows, s = kv(e06, f"w2_burst_typ_R{R}")
        x = [int(r["pass"]) for r in rows]
        y = [int(r["live_pages"]) * 4096 / 1e3 for r in rows]
        ax.step(x, y, where="post", color=color, linewidth=2, label=f"R={R}: {len(rows)} steps")
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.set_xlabel("step (scheduling pass)", fontsize=9, color=INK)
    ax.set_ylabel("allocated KV tokens (thousands)", fontsize=9, color=INK)
    ax.set_title("Qwen3-0.6B, BurstGPT typical window, 4096-token pages, by batch slots", fontsize=10, color=INK,
                 loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_kv_slots.pdf"))

    # memory phases
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
    for ax, model in zip(axes, ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-8B"]):
        style(ax)
        ph = json.load(open(os.path.join(root, f"{model}_{date}", "tables", "w2_r1", "memory_phases.json")))["phases"]
        names = [p["phase"].replace("_", "\n") for p in ph]
        torch_ = [p["torch_reserved_gib"] for p in ph]
        rest = [p["used_gib"] - p["torch_reserved_gib"] for p in ph]
        ax.bar(names, torch_, color=SERIES[0], width=0.6, edgecolor="white", linewidth=2)
        ax.bar(names, rest, bottom=torch_, color=SERIES[1], width=0.6, edgecolor="white", linewidth=2)
        ax.set_title(f"{model}: {ph[-1]['used_gib']:.1f} GiB", fontsize=9, color=INK, loc="left")
        ax.tick_params(axis="x", labelsize=6)
    axes[0].set_ylabel("GPU memory used (GiB)", fontsize=9, color=INK)
    axes[0].legend(["torch allocator (weights, KV pool)", "CUDA context + MPK cudaMalloc"], fontsize=7,
                   frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_memory_phases.pdf"))
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
