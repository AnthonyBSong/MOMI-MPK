import csv
import json
import statistics
from pathlib import Path

ROOT = Path("experiments/kv_optimization")
REPEATED = ROOT / "repeated"

CONFIGS = [
    "baseline_16x4096",
    "pool_1x4096",
    "page_1x256",
    "page_2x128",
]

baseline_tokens = json.loads(
    (ROOT / "original_16x4096/output.json").read_text()
)["token_ids"]

all_rows = []
summary = []

for name in CONFIGS:
    rows = []

    for i in range(1, 6):
        directory = REPEATED / name / f"run_{i}"

        memory = json.loads(
            (directory / "memory.json").read_text()
        )
        output = json.loads(
            (directory / "output.json").read_text()
        )

        after_run = next(
            phase["used_gib"]
            for phase in memory["phases"]
            if phase["phase"] == "after_run"
        )

        row = {
            "configuration": name,
            "run": i,
            "memory_gib": after_run,
            "latency_ms_per_token": output["latency_ms_per_token"],
            "tokens_match": output["token_ids"] == baseline_tokens,
        }

        rows.append(row)
        all_rows.append(row)

    latencies = [r["latency_ms_per_token"] for r in rows]
    memories = [r["memory_gib"] for r in rows]

    summary.append({
        "configuration": name,
        "mean_memory_gib": statistics.mean(memories),
        "mean_latency_ms": statistics.mean(latencies),
        "median_latency_ms": statistics.median(latencies),
        "std_latency_ms": statistics.stdev(latencies),
        "all_tokens_match": all(r["tokens_match"] for r in rows),
    })

def save_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

save_csv(ROOT / "repeated_runs.csv", all_rows)
save_csv(ROOT / "repeated_summary.csv", summary)

print("\nRepeated experiment summary")
print("-" * 90)

for row in summary:
    print(
        f"{row['configuration']:<20} "
        f"Memory: {row['mean_memory_gib']:.4f} GiB  "
        f"Latency: {row['mean_latency_ms']:.4f} "
        f"± {row['std_latency_ms']:.4f} ms/token  "
        f"Correct: {row['all_tokens_match']}"
    )