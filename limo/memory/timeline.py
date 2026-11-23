"""Join a short single-request MPK profile to its graph and measure intermediate lifetimes."""
import argparse
import hashlib
import math
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from ..trace import TIMER_PERIOD_NS, decode_profile, write_csv
from .tgraph import CONTROL_TYPES, GraphError, load_graph, write_json


def step_timings(graph, tasks, passes):
    expected = {i: graph.tasks[i].task_type for i in graph.active_tasks
                if graph.tasks[i].task_type not in CONTROL_TYPES}
    by_iteration = defaultdict(dict)
    for row in tasks:
        if row["role"] != "worker" or row["task_type_id"] in CONTROL_TYPES:
            continue
        if row["task_type"] == "TASK_SCHD_EVENTS":
            continue  # Worker bookkeeping has no task identity sidecar.
        task, iteration = row["task_index"], row["iteration"]
        if expected.get(task) != row["task_type_id"]:
            raise GraphError(f"Iteration {iteration}: unexpected task {task} ({row['task_type']})")
        if task in by_iteration[iteration]:
            raise GraphError(f"Iteration {iteration}: duplicate task {task}")
        by_iteration[iteration][task] = (row["begin_ns"], row["end_ns"])

    iterations = sorted(by_iteration)
    if not iterations or len(passes) != len(iterations) + 1:
        raise GraphError("Expected one preparation pass per iteration plus a terminal pass")
    if iterations != list(range(iterations[0], iterations[0] + len(iterations))):
        raise GraphError("Profile has missing iteration numbers")

    for i, iteration in enumerate(iterations):
        timing = by_iteration[iteration]
        missing = expected.keys() - timing.keys()
        if missing:
            raise GraphError(f"Iteration {iteration}: {len(missing)} missing tasks (first {min(missing)})")
        begin = min(start for start, _ in timing.values())
        end = max(stop for _, stop in timing.values())
        if not passes[i]["end_ns"] <= begin < end <= passes[i + 1]["begin_ns"]:
            raise GraphError(f"Iteration {iteration}: task timings disagree with preparation passes")
        yield iteration, begin, end, timing


def live_curve(values, timings, begin, end):
    """Conservatively include the producer execution and union overlapping versions of a range."""
    changes = defaultdict(Counter)
    sizes = {}
    for partition, size, producers, accesses in values:
        start = min(timings[t][0] for t in producers)
        stop = max(timings[t][1] for t in accesses)
        if start == stop:
            continue  # At the profiler's resolution this interval has no measurable duration.
        sizes[partition] = size
        changes[start][partition] += 1
        changes[stop][partition] -= 1
    for boundary in (begin, end):
        changes.setdefault(boundary, Counter())

    refs = Counter()
    live = 0
    for timestamp, deltas in sorted(changes.items()):
        previous = live
        for partition, delta in deltas.items():
            was_live = refs[partition] > 0
            refs[partition] += delta
            live += (int(refs[partition] > 0) - int(was_live)) * sizes[partition]
        if live != previous or timestamp in (begin, end):
            yield timestamp, live


def qwen3_layer_tasks(graph):
    """Infer layer labels from weights/cache names and the ASAP operator order of dense Qwen3."""
    by_level = defaultdict(list)
    for task_id in graph.active_tasks:
        task = graph.tasks[task_id]
        if task.task_type not in CONTROL_TYPES:
            by_level[graph.levels[task_id]].append(task)
    anchors = {}
    for level, tasks in by_level.items():
        layers = {int(m[1]) for task in tasks for access in task.inputs + task.outputs
                  if (m := re.match(r"layer_(\d+)_", access.base))}
        if len(layers) > 1:
            raise GraphError(f"Cannot infer one Qwen3 layer at graph level {level}")
        if layers:
            anchors[level] = layers.pop()
    ordered = [anchors[k] for k in sorted(anchors)]
    if not ordered or ordered != sorted(ordered) or set(ordered) != set(range(ordered[-1] + 1)):
        raise GraphError("Cannot infer the Qwen3 layers from graph tensor names")
    last_anchor = max(anchors)
    layer = "embedding"
    by_layer = defaultdict(list)
    for level in sorted(by_level):
        if level > last_anchor:
            layer = "output"
        elif level in anchors:
            layer = str(anchors[level])
        by_layer[layer].extend(task.index for task in by_level[level])
    return by_layer


def window_stats(curve, times, begin, end):
    if begin == end:
        return None, None
    area = peak = 0
    first = bisect_right(times, begin) - 1
    past_last = bisect_left(times, end)
    for i in range(first, past_last):
        timestamp, live = curve[i]
        overlap = min(end, times[i + 1]) - max(begin, timestamp)
        area += overlap * live
        peak = max(peak, live)
    return peak, area / (end - begin)


def reconstruct(graph, tasks, passes, prefill_steps, total_steps, layers=None):
    values = [(v.partition, v.nbytes, v.producers, v.accesses) for v in graph.values
              if v.classification == "intermediate" and v.status == "ok"]
    if not values:
        raise GraphError("Graph has no resolved intermediate storage")
    allocated = sum(size for name, size in graph.allocations.items() if graph.category(name) == "intermediate")
    samples, steps, windows = [], [], []
    for i, (iteration, begin, end, timings) in enumerate(step_timings(graph, tasks, passes)):
        phase = "prefill" if i < prefill_steps else "decode"
        curve = list(live_curve(values, timings, begin, end))
        times = [t for t, _ in curve]
        peak, mean = window_stats(curve, times, begin, end)
        if peak > allocated:
            raise GraphError(f"Iteration {iteration}: live bytes exceed intermediate allocations")
        steps.append({
            "iteration": iteration, "phase": phase, "begin_ns": begin, "end_ns": end,
            "duration_ns": end - begin, "prepare_begin_ns": passes[i]["begin_ns"],
            "prepare_end_ns": passes[i]["end_ns"], "allocated_bytes": allocated,
            "peak_live_bytes": peak, "mean_live_bytes": mean,
        })
        samples.extend({"iteration": iteration, "phase": phase, "time_ns": t, "live_bytes": n,
                        "allocated_bytes": allocated, "idle_bytes": allocated - n}
                       for t, n in curve)
        for layer, indices in (layers or {}).items():
            layer_begin = min(timings[t][0] for t in indices)
            layer_end = max(timings[t][1] for t in indices)
            layer_peak, layer_mean = window_stats(curve, times, layer_begin, layer_end)
            windows.append({"iteration": iteration, "phase": phase, "layer": layer,
                            "begin_ns": layer_begin, "end_ns": layer_end, "allocated_bytes": allocated,
                            "peak_live_bytes": layer_peak, "mean_live_bytes": layer_mean})
    if len(steps) != total_steps:
        raise GraphError(f"Expected {total_steps} computation steps for the saved tokens, found {len(steps)}")
    return samples, steps, windows


def plot_timeline(samples, steps, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    mib = 2**20
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    capacity = steps[0]["allocated_bytes"] / mib
    for ax in axes:
        ax.axhline(capacity, color="#545861", linestyle="--", linewidth=1.2, label="Allocated")
        ax.set_ylim(0, capacity * 1.15)
        ax.grid(axis="y", alpha=0.2)
    for ax, phase in zip(axes, ("prefill", "decode")):
        step = next((s for s in steps if s["phase"] == phase), None)
        if step:
            rows = [r for r in samples if r["iteration"] == step["iteration"]]
            ax.fill_between([(r["time_ns"] - step["begin_ns"]) / 1e6 for r in rows],
                            [r["live_bytes"] / mib for r in rows], step="post", color="#23759e", alpha=0.85)
        ax.set(title=f"First {phase} step", xlabel="Time within step (ms)")
    axes[0].set_ylabel("Intermediate storage (MiB)")
    ax = axes[2]
    order = [s["iteration"] for s in steps]
    ax.plot(order, [s["peak_live_bytes"] / mib for s in steps], color="#23759e", label="Peak live")
    ax.plot(order, [s["mean_live_bytes"] / mib for s in steps], color="#b75420", label="Mean live")
    ax.set(title="All steps", xlabel="Iteration")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=3)
    fig.suptitle("MPK intermediate memory from task timings and graph-declared ranges")
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(filename, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="profiler_full.pt from an all-step trace with task IDs")
    parser.add_argument("graph", type=Path, help="tgraphs directory of the same MPK run")
    parser.add_argument("out", type=Path)
    parser.add_argument("--mirage-root", type=Path, default=Path("mirage"))
    parser.add_argument("--step-tokens", type=int, help="required only when missing from graph/run metadata")
    parser.add_argument("--qwen3-layers", action="store_true", help="emit inferred Qwen3 layer windows")
    parser.add_argument("--plot", action="store_true", help="write a PNG using Matplotlib")
    args = parser.parse_args()

    import torch

    try:
        graph = load_graph(args.graph, args.mirage_root)
        if graph.metadata.get("run_exit_code") not in (None, 0):
            raise GraphError("The graph's run record reports a failed execution")
        saved = torch.load(args.profile, map_location="cpu", weights_only=True)
        elapsed = saved["run_time_ms"]
        if not 0 < elapsed * 1e6 < TIMER_PERIOD_NS // 2 or saved.get("task_id_offset") is None:
            raise GraphError("Need a task-ID profile shorter than half the 32-bit timer period (~2.147 s)")
        recorded_tokens = graph.metadata.get("max_num_batched_tokens")
        step_tokens = args.step_tokens if args.step_tokens is not None else recorded_tokens
        if not step_tokens or step_tokens < 1 or recorded_tokens not in (None, step_tokens):
            raise GraphError("Pass --step-tokens matching the MPK configuration")
        prompts, final_positions = saved["prompt_lengths"].tolist(), saved["step"].tolist()
        if len(prompts) != 1 or len(final_positions) != 1 or not 0 < prompts[0] <= final_positions[0]:
            raise GraphError("Expected one dense offline request with generated tokens")
        prefill_steps = math.ceil(prompts[0] / step_tokens)
        total_steps = prefill_steps + final_positions[0] - prompts[0]
        tasks, passes, meta = decode_profile(saved, graph.task_names)
        if meta["buffer_full"] or meta["span_ms"] * 1e6 >= TIMER_PERIOD_NS // 2:
            raise GraphError("Profiler buffer filled or timestamps span more than half the timer period")
        layers = qwen3_layer_tasks(graph) if args.qwen3_layers else None
        samples, steps, windows = reconstruct(graph, tasks, passes, prefill_steps, total_steps, layers)
    except (AssertionError, KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Timeline analysis failed: {exc}\n")

    args.out.mkdir(parents=True, exist_ok=True)
    for i, step in enumerate(steps):
        step["input_tokens"] = min(step_tokens, prompts[0] - i * step_tokens) if i < prefill_steps else 1
    write_csv(args.out / "timeline_samples.csv", samples)
    write_csv(args.out / "timeline_steps.csv", steps)
    if layers is not None:
        write_csv(args.out / "timeline_layers.csv", windows)
    phases = {}
    for phase in ("prefill", "decode"):
        rows = [s for s in steps if s["phase"] == phase]
        if rows:
            phases[phase] = {
                "steps": len(rows),
                "peak_live_bytes": max(s["peak_live_bytes"] for s in rows),
                "mean_live_bytes": (sum(s["mean_live_bytes"] * s["duration_ns"] for s in rows)
                                    / sum(s["duration_ns"] for s in rows)),
            }
    with args.profile.open("rb") as f:
        profile_sha = hashlib.file_digest(f, "sha256").hexdigest()
    write_json(args.out / "timeline_summary.json", {
        "status": "partial" if graph.unresolved else "ok",
        "allocated_intermediate_bytes": steps[0]["allocated_bytes"],
        "unresolved_intermediates": sorted(graph.unresolved),
        "graph_declared_ranges": True,
        "prompt_tokens": prompts[0],
        "generated_tokens": final_positions[0] + 1 - prompts[0],
        "max_tokens_per_step": step_tokens,
        "phases": phases, "profile": meta, "profile_path": str(args.profile.resolve()),
        "profile_sha256": profile_sha, "graph_sources": graph.sources,
    })
    if args.plot:
        plot_timeline(samples, steps, args.out / "timeline.png")
    print(f"Wrote {len(steps)} steps to {args.out}")


if __name__ == "__main__":
    main()
