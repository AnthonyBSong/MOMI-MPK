"""
Week 3: MPK Memory Optimization Figures

Experiments:
1. KV-cache page and pool sizing
2. Original projection weight release
3. PyTorch expandable-segments allocator

Generate figures:
    python scripts/analysis/plot_week3.py

Output:
    figures/week3/

No GPU required.
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# Output configuration
# ============================================================

# Resolve paths relative to the repository, not the terminal's cwd.
ROOT_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT_DIR / "figures" / "week3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.figsize": (8, 5),
    "savefig.dpi": DPI,
})


def save_figure(filename):
    """Save the current figure and close it."""
    path = OUTPUT_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# Experiment data
# ============================================================

# Experiment 1: KV-cache optimization
# Values are means from five repetitions per configuration.

kv_configs = [
    "16 x 4096",
    "1 x 4096",
    "1 x 256",
    "2 x 128",
]

kv_memory_gib = np.array([
    9.7950,
    3.2325,
    2.8223,
    2.8223,
])

kv_latency_ms = np.array([
    1.75193,
    1.74966,
    1.75279,
    1.75217,
])


# Experiment 2: Original weight release
# Both configurations release 140 original projection parameters
# (560 MiB of live PyTorch allocations).

allocator_configs = [
    "Standard allocator\n+ weight release",
    "Expandable segments\n+ weight release",
]

# GPU memory after inference
wr_memory_gib = np.array([
    2.8223,
    2.6075,
])

# PyTorch CUDA allocator statistics after inference
wr_allocated_gib = np.array([
    0.9075,
    0.9075,
])

wr_reserved_gib = np.array([
    1.7402,
    1.5254,
])

# Reserved memory that is not actively allocated
wr_inactive_gib = wr_reserved_gib - wr_allocated_gib

# Memory not included in PyTorch's reserved total
# (CUDA context, MPK allocations, etc.)
wr_other_gib = wr_memory_gib - wr_reserved_gib


# Experiment 3: Expandable allocator repeatability
# Five independent runs

runs = np.arange(1, 6)

repeat_latency_ms = np.array([
    1.7546,
    1.7540,
    1.7541,
    1.7540,
    1.7585,
])

repeat_memory_gib = np.array([
    2.6075,
    2.6075,
    2.6075,
    2.6075,
    2.6075,
])

mean_repeat_latency = repeat_latency_ms.mean()
std_repeat_latency = repeat_latency_ms.std(ddof=1)

# The five-run summary was computed using full-precision
# JSON values, giving approximately 1.7550 +/- 0.0020 ms/token.


# ============================================================
# Figure 1: KV-cache GPU memory comparison
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(kv_configs, kv_memory_gib, width=0.6)

ax.set_title("GPU Memory Across KV-Cache Configurations")
ax.set_xlabel("KV Configuration (Pages x Tokens per Page)")
ax.set_ylabel("GPU Memory After Inference (GiB)")
ax.set_ylim(0, 11)

ax.bar_label(
    bars,
    labels=[f"{v:.4f}" for v in kv_memory_gib],
    padding=4,
)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

memory_reduction = (
    (kv_memory_gib[0] - kv_memory_gib[2])
    / kv_memory_gib[0]
    * 100
)

ax.text(
    0.98,
    0.93,
    f"Maximum reduction: {memory_reduction:.1f}%",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=11,
    fontweight="bold",
)

save_figure("kv_gpu_memory_bar.png")


# ============================================================
# Figure 2: KV-cache latency comparison
# ============================================================

# Use a dot plot instead of truncated bars.
# Small latency differences are easier to see this way.

fig, ax = plt.subplots(figsize=(8, 5))

x = np.arange(len(kv_configs))

ax.plot(
    x,
    kv_latency_ms,
    marker="o",
    linestyle="None",
    markersize=9,
)

ax.axhline(
    kv_latency_ms[0],
    linestyle="--",
    alpha=0.5,
    label="Original configuration",
)

ax.set_xticks(x)
ax.set_xticklabels(kv_configs)

ax.set_title("Inference Latency Across KV Configurations")
ax.set_xlabel("KV Configuration (Pages x Tokens per Page)")
ax.set_ylabel("Mean Latency (ms/token)")

ax.set_ylim(1.745, 1.758)

for i, latency in enumerate(kv_latency_ms):
    ax.annotate(
        f"{latency:.5f}",
        (i, latency),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center",
    )

ax.grid(axis="y", alpha=0.2)
ax.legend(loc="lower right")

save_figure("kv_latency_comparison.png")


# ============================================================
# Figure 3: KV memory vs latency tradeoff
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

ax.scatter(
    kv_memory_gib,
    kv_latency_ms,
    s=100,
    zorder=3,
)

# Offset labels to avoid overlapping at x=2.8223.
offsets = [
    (-20, 12),
    (10, -18),
    (12, 12),
    (12, -18),
]

for memory, latency, label, offset in zip(
    kv_memory_gib,
    kv_latency_ms,
    kv_configs,
    offsets,
):
    ax.annotate(
        label,
        (memory, latency),
        textcoords="offset points",
        xytext=offset,
        fontsize=10,
    )

ax.set_title("KV-Cache Memory vs Latency Tradeoff")
ax.set_xlabel("GPU Memory After Inference (GiB)")
ax.set_ylabel("Mean Latency (ms/token)")

ax.set_xlim(2, 11)
ax.set_ylim(1.745, 1.758)

ax.grid(alpha=0.2)

save_figure("kv_memory_vs_latency_scatter.png")


# ============================================================
# Figure 4: Weight-release GPU memory comparison
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    allocator_configs,
    wr_memory_gib,
    width=0.55,
)

ax.set_title("GPU Memory After Original Weight Release")
ax.set_ylabel("GPU Memory After Inference (GiB)")
ax.set_ylim(0, 3.3)

ax.bar_label(
    bars,
    labels=[f"{v:.4f} GiB" for v in wr_memory_gib],
    padding=5,
)

memory_saved_mib = (
    wr_memory_gib[0] - wr_memory_gib[1]
) * 1024

reduction_percent = (
    wr_memory_gib[0] - wr_memory_gib[1]
) / wr_memory_gib[0] * 100

ax.text(
    0.5,
    0.95,
    f"{memory_saved_mib:.0f} MiB saved ({reduction_percent:.2f}%)",
    transform=ax.transAxes,
    ha="center",
    va="top",
    fontsize=12,
    fontweight="bold",
)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure("weight_release_gpu_memory_bar.png")


# ============================================================
# Figure 5: GPU memory composition
# ============================================================

# Each bar represents total GPU usage:
#
# 1. Active PyTorch allocations
# 2. Reserved but inactive PyTorch memory
# 3. Other GPU memory (MPK, CUDA context, etc.)
#
# This shows why freeing PyTorch tensors does not always
# reduce actual GPU memory consumption.

fig, ax = plt.subplots(figsize=(9, 5.5))

x = np.arange(len(allocator_configs))
width = 0.55

ax.bar(
    x,
    wr_allocated_gib,
    width,
    label="Active PyTorch allocations",
)

ax.bar(
    x,
    wr_inactive_gib,
    width,
    bottom=wr_allocated_gib,
    label="Reserved but inactive",
)

ax.bar(
    x,
    wr_other_gib,
    width,
    bottom=wr_reserved_gib,
    label="Other GPU usage (MPK / CUDA)",
)

for i, total in enumerate(wr_memory_gib):
    ax.text(
        i,
        total + 0.04,
        f"{total:.4f} GiB",
        ha="center",
        fontweight="bold",
    )

ax.set_xticks(x)
ax.set_xticklabels(allocator_configs)

ax.set_title("GPU Memory Composition After Weight Release")
ax.set_ylabel("GPU Memory (GiB)")
ax.set_ylim(0, 3.4)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.16),
    ncol=2,
    frameon=False,
)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure("weight_release_memory_composition.png")


# ============================================================
# Figure 6: Weight-release latency repeatability
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    runs,
    repeat_latency_ms,
    marker="o",
    linewidth=1.8,
)

ax.axhline(
    mean_repeat_latency,
    linestyle="--",
    alpha=0.7,
    label=f"Mean: {mean_repeat_latency:.4f} ms/token",
)

for run, latency in zip(runs, repeat_latency_ms):
    ax.annotate(
        f"{latency:.4f}",
        (run, latency),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center",
    )

ax.set_title("Inference Latency Across Five Optimized Runs")
ax.set_xlabel("Run")
ax.set_ylabel("Latency (ms/token)")

ax.set_xticks(runs)
ax.set_ylim(1.748, 1.764)

ax.legend(loc="upper left")
ax.grid(alpha=0.2)

save_figure("weight_release_repeat_latency.png")


# ============================================================
# Figure 7: Weight-release GPU memory repeatability
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    runs,
    repeat_memory_gib,
    width=0.55,
)

for run, memory in zip(runs, repeat_memory_gib):
    ax.text(
        run,
        memory + 0.03,
        f"{memory:.4f}",
        ha="center",
    )

ax.set_title("GPU Memory Across Five Optimized Runs")
ax.set_xlabel("Run")
ax.set_ylabel("GPU Memory After Inference (GiB)")

ax.set_xticks(runs)
ax.set_ylim(0, 3.1)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure("weight_release_repeat_memory.png")


# ============================================================
# Print final summary
# ============================================================

print()
print("=" * 55)
print("WEEK 3 FIGURES GENERATED")
print("=" * 55)

print(f"Output directory: {OUTPUT_DIR}")
print("Number of figures: 7")

print()
print("KV-cache optimization:")
print(f"  Original memory: {kv_memory_gib[0]:.4f} GiB")
print(f"  Optimized memory: {kv_memory_gib[2]:.4f} GiB")
print(f"  Memory reduction: {memory_reduction:.2f}%")

print()
print("Original-weight release:")
print("  Original projection storage freed: 560 MiB")
print(f"  GPU memory reduction: {memory_saved_mib:.0f} MiB")
print(f"  Percentage reduction: {reduction_percent:.2f}%")
print(f"  Mean latency: {mean_repeat_latency:.4f} ms/token")
print(f"  Rounded-data latency SD: {std_repeat_latency:.4f} ms/token")
print("  Saved-token correctness: 5/5 runs matched")

print()
print("Done!")