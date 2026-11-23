"""Repeat the Week 2 plain/task-ID profile pair in one Perlmutter GPU allocation."""
import argparse
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
MODEL = "Qwen/Qwen3-0.6B"
CONFIG = ROOT / "configs/workloads/week2_memory.json"
BASELINE, PROFILED = "w2_r1", "w2_r1_prof_all"


def read_result(experiment, run):
    directory = experiment / "tables" / run
    record = json.loads((directory / "run.json").read_text())
    if record["exit_code"] != 0:
        raise ValueError(f"{run} failed with exit code {record['exit_code']}; see {experiment / 'traces' / run}")
    output = json.loads((directory / "output.json").read_text())
    tokens = output["token_ids"]
    if output["prompt_length"] != 39 or output["generate_length"] != 64 or len(tokens) != 64:
        raise ValueError(f"{run}: expected the 39-token prompt and all 64 generated tokens")
    timing = output["latency_ms_per_token"] * (output["prompt_length"] + output["generate_length"])
    if not math.isfinite(timing) or timing <= 0:
        raise ValueError(f"{run}: invalid kernel time")
    return record, tokens, timing


def workload(args):
    artifact_flags = {"--memory-log", "--save-tokens", "--output-dir", "--prebuilt-kernel",
                      "--profiler-entries", "--profiler-out"}
    trace_flags = {"--profiling", "--profile-all-steps", "--task-id-log"}
    result = []
    raw = iter(args[args.index("--") + 1:])
    for flag in raw:
        if flag in artifact_flags:
            next(raw)
        elif flag not in trace_flags:
            result.append(flag)
    return result


def compare_pair(experiment):
    plain, plain_ids, baseline_ms = read_result(experiment, BASELINE)
    profiled, profiled_ids, profiled_ms = read_result(experiment, PROFILED)
    for key in ("model", "mirage_commit", "limo_commit", "gpu", "slurm_job_id", "host"):
        if plain[key] != profiled[key]:
            raise ValueError(f"Run pair differs in {key}")
    if plain["model"] != MODEL:
        raise ValueError(f"Expected {MODEL}")
    plain_flags, profile_flags = (shlex.split(r["command"]) for r in (plain, profiled))
    if "--profiling" in plain_flags or not {"--profiling", "--profile-all-steps", "--task-id-log"} <= set(profile_flags):
        raise ValueError("Expected an unprofiled baseline and a full task-ID profile")
    if workload(plain_flags) != workload(profile_flags):
        raise ValueError("Run pair uses different driver settings")
    if plain_ids != profiled_ids:
        raise ValueError("Generated token IDs differ between baseline and instrumented runs")
    return plain_ids, {
        "baseline_kernel_ms": baseline_ms, "task_id_profile_kernel_ms": profiled_ms,
        "overhead_pct": 100 * (profiled_ms / baseline_ms - 1),
        "baseline_run": plain, "profiled_run": profiled,
    }


def summarize(pairs):
    overhead = [p["overhead_pct"] for p in pairs]
    return {
        "pairs": len(pairs), "generated_token_ids_match": True,
        "median_baseline_kernel_ms": median(p["baseline_kernel_ms"] for p in pairs),
        "median_task_id_profile_kernel_ms": median(p["task_id_profile_kernel_ms"] for p in pairs),
        "median_paired_overhead_pct": median(overhead),
        "min_paired_overhead_pct": min(overhead), "max_paired_overhead_pct": max(overhead),
        "measurements": pairs,
    }


def repeat(job, count):
    suffix = f"trace_{job}"
    experiment = ROOT / "experiments" / f"Qwen3-0.6B_{suffix}"
    experiment.mkdir(exist_ok=False)
    cmd = [sys.executable, str(ROOT / "scripts/experiments/run_config.py"),
           str(CONFIG), "--models", MODEL, "--date", suffix]
    both = [BASELINE, PROFILED]
    subprocess.run(cmd + ["--phase", "emit", "--only", *both], cwd=ROOT, check=True)
    for run in both:
        if not (experiment / "tgraphs" / run / "nvcc_cmd.json").is_file():
            raise ValueError(f"Missing nvcc input for {run}; see {experiment / 'traces' / run / 'emit.log'}")
    subprocess.run(cmd + ["--phase", "build", "--jobs", "2", "--only", *both], cwd=ROOT, check=True)

    results = []
    reference = None
    # First pair primes the runtime and caches. Reverse order in alternate measured pairs.
    for i in range(count + 1):
        order = both if i % 2 else both[::-1]
        for run in order:
            (experiment / "tables" / run / "output.json").unlink(missing_ok=True)
            if run == PROFILED:
                (experiment / "traces" / run / "profiler_full.pt").unlink(missing_ok=True)
            subprocess.run(cmd + ["--phase", "run", "--only", run], cwd=ROOT, check=True)
            read_result(experiment, run)
        capture = experiment / "traces" / PROFILED / "profiler_full.pt"
        if not capture.is_file():
            raise ValueError(f"Missing full profiler capture at {capture}")
        tokens, row = compare_pair(experiment)
        if reference is None:
            reference = tokens
        elif tokens != reference:
            raise ValueError(f"Generated token IDs changed in pair {i}")
        if i:
            results.append(dict(row, pair=i, order=order))
            summary = summarize(results)
            destination = experiment / "tables" / "trace_overhead.json"
            temporary = destination.with_suffix(".tmp")
            temporary.write_text(json.dumps(summary, indent=2) + "\n")
            temporary.replace(destination)
    print(f"Outputs: {experiment}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5, help="measured pairs after one warm-up pair")
    parser.add_argument("--existing", type=Path, help="summarize one existing Week 2 pair without a GPU")
    args = parser.parse_args()
    try:
        if args.existing:
            _, pair = compare_pair(args.existing)
            summary = summarize([pair])
        else:
            job = os.environ.get("SLURM_JOB_ID")
            if not job or args.repeats < 1:
                parser.error("GPU repeats require a Slurm allocation and --repeats >= 1")
            summary = repeat(job, args.repeats)
    except (KeyError, OSError, StopIteration, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Overhead measurement failed: {exc}\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "measurements"}, indent=2))


if __name__ == "__main__":
    main()
