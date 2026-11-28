import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV_PATH = Path("experiments/summaries/burstgpt_kv_results.csv")
OUT = Path("figures/week4")
OUT.mkdir(parents=True, exist_ok=True)

with CSV_PATH.open(newline="") as f:
    data = {
        row["configuration"]: {
            "requests": int(row["requests"]),
            "memory": float(row["gpu_after_run_gib"]),
            "latency": float(row["latency_ms_per_token"]),
        }
        for row in csv.DictReader(f)
    }

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

def save(filename):
    plt.tight_layout()
    plt.savefig(OUT / filename, bbox_inches="tight")
    plt.close()
    print("Saved:", OUT / filename)

# Figure 1: Oversized versus optimized KV pool
names = ["baseline_4x4096", "optimized_2x512"]
labels = ["Oversized\n4 x 4096", "Optimized\n2 x 512"]
memory = [data[n]["memory"] for n in names]

fig, ax = plt.subplots(figsize=(7, 4.5))
bars = ax.bar(labels, memory, color=["#8795A8", "#247B91"], width=0.52)
ax.set_ylabel("GPU memory after inference (GiB)")
ax.set_title("KV Pool Optimization: 4-Request Workload")
ax.set_ylim(0, 5.2)
ax.spines[["top", "right"]].set_visible(False)
for bar, value in zip(bars, memory):
    ax.text(bar.get_x() + bar.get_width()/2,
            value + 0.08, f"{value:.3f} GiB",
            ha="center", fontweight="bold")
saving = (memory[0] - memory[1]) / memory[0] * 100
ax.text(0.5, 0.90, f"{saving:.1f}% less GPU memory",
        transform=ax.transAxes, ha="center",
        fontweight="bold", color="#247B91")
save("kv_memory_optimization.png")

# Figure 2: Memory versus concurrency
names = [
    "typical_25_2x512",
    "typical_25_4x512",
    "typical_25_8x512",
]
slots = [2, 4, 8]
memories = [data[n]["memory"] for n in names]

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(slots, memories, marker="o", markersize=9,
        linewidth=2.5, color="#247B91")
ax.set_xticks(slots)
ax.set_xlabel("Maximum concurrent request slots")
ax.set_ylabel("GPU memory after inference (GiB)")
ax.set_title("GPU Memory vs. Concurrency (25 Requests)")
ax.set_ylim(2.75, 3.45)
ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
for x, y in zip(slots, memories):
    ax.annotate(f"{y:.3f} GiB", (x, y),
                xytext=(0, 12), textcoords="offset points",
                ha="center")
save("concurrency_memory.png")

# Figure 3: Reported latency versus concurrency
latencies = [data[n]["latency"] for n in names]

fig, ax = plt.subplots(figsize=(7, 4.5))
bars = ax.bar([str(x) for x in slots], latencies,
              color=["#8795A8", "#247B91", "#4D9B92"],
              width=0.55)
ax.set_xlabel("Maximum concurrent request slots")
ax.set_ylabel("Driver-reported latency (ms/token)")
ax.set_title("Reported Latency vs. Concurrency (25 Requests)")
ax.set_ylim(0, 10)
ax.spines[["top", "right"]].set_visible(False)
for bar, value in zip(bars, latencies):
    ax.text(bar.get_x() + bar.get_width()/2,
            value + 0.12, f"{value:.3f}",
            ha="center")
save("concurrency_latency.png")

# Figure 4: Typical versus peak, automatic sizing
names = ["typical_25_auto_256", "peak_25_auto_256"]
labels = ["Typical", "Peak"]
latencies = [data[n]["latency"] for n in names]

fig, ax = plt.subplots(figsize=(7, 4.5))
bars = ax.bar(labels, latencies,
              color=["#247B91", "#D18B45"], width=0.5)
ax.set_ylabel("Driver-reported latency (ms/token)")
ax.set_title("BurstGPT Workload Comparison")
ax.set_ylim(0, 8)
ax.spines[["top", "right"]].set_visible(False)
for bar, value in zip(bars, latencies):
    ax.text(bar.get_x() + bar.get_width()/2,
            value + 0.12, f"{value:.3f}",
            ha="center")
ax.text(0.5, 0.90,
        "Both configurations: 25 requests, 224 MiB KV pool",
        transform=ax.transAxes, ha="center", fontsize=9)
save("typical_vs_peak_latency.png")
