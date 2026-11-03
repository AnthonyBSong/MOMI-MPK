"""Run every (model x run) in an experiment config on the current GPU.

Requires: env from scripts/setup/env.sh, 1 A100 (run inside an allocation, see launch.sh),
Python 3.11. Usage:
    python scripts/experiments/run_config.py configs/workloads/week1_baseline.json [--dry-run]
        [--only RUN [RUN ...]] [--models M [M ...]] [--date MMDDYY]
--date files the runs under an existing experiment folder (default: today).

Config format (JSON):
    {"name": ..., "description": ...,
     "models": "configs/models/qwen3_dense.json" | ["Qwen/Qwen3-0.6B", ...],
     "common_args": [driver args for every run],
     "runs": [{"name": "mpk_8tok", "args": [...], "env": {...},
               "tgraph": true,      # save task graph + generated CUDA (--output-dir)
               "profile": true,     # save raw profiler buffer + Perfetto/CSV trace
               "script": "upstream" # optional: run mirage's demo.py instead of qwen3_driver.py
              }, ...]}

Layout, per model (Repo-Usage.md "Experiments"):
    experiments/<model>_<MMDDYY>/tables/<run>/   run.json, metrics.json, output.json, tensor_guids.json (committed)
    experiments/<model>_<MMDDYY>/tgraphs/<run>/  task_graph_rank0.json, test_rank0.cu, ... (gitignored)
    experiments/<model>_<MMDDYY>/traces/<run>/   run.log, smi_timeline.csv, profiler files (gitignored)
A failing run is recorded in its run.json (exit code + log tail) and the next run starts.
"""
import argparse
import datetime
import filecmp
import json
import os
import shlex
import socket
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))


def git_rev(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def gpu_name():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def load_models(spec):
    if isinstance(spec, list):
        return spec
    return json.load(open(os.path.join(ROOT, spec)))["models"]


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("config")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--date", help="MMDDYY of the experiment folder to add runs to (default: today)")
    args = ap.parse_args()

    config_path = os.path.relpath(os.path.abspath(args.config), ROOT)
    cfg = json.load(open(os.path.join(ROOT, config_path)))
    models = args.models or load_models(cfg["models"])
    date = args.date or datetime.date.today().strftime("%m%d%y")
    mirage_home = os.environ.get("MIRAGE_HOME", os.path.join(ROOT, "mirage"))

    for model in models:
        tag = model.split("/")[-1]
        base = os.path.join(ROOT, "experiments", f"{tag}_{date}")
        for run in cfg["runs"]:
            if args.only and run["name"] not in args.only:
                continue
            name = run["name"]
            dirs = {k: os.path.join(base, k, name) for k in ("tables", "tgraphs", "traces")}
            script = (os.path.join(mirage_home, "demo", "qwen3", "demo.py")
                      if run.get("script") == "upstream" else os.path.join(HERE, "qwen3_driver.py"))
            driver_args = (["--model", model] + cfg.get("common_args", []) + run.get("args", [])
                           + ["--save-tokens", os.path.join(dirs["tables"], "output.json")])
            wrapper = [sys.executable, os.path.join(HERE, "run_measured.py"), "--script", script,
                       "--metrics", os.path.join(dirs["tables"], "metrics.json"), "--label", f"{tag} {name}"]
            if run.get("tgraph"):
                driver_args += ["--output-dir", dirs["tgraphs"]]
                wrapper += ["--tensor-guids", os.path.join(dirs["tables"], "tensor_guids.json")]
            if run.get("profile"):
                driver_args += ["--trace-name", os.path.join(dirs["traces"], tag)]
                wrapper += ["--profiler-raw", os.path.join(dirs["traces"], "profiler_raw.pt")]
            cmd = wrapper + ["--"] + driver_args
            env = dict(os.environ, HF_HUB_OFFLINE="1", **run.get("env", {}))
            print(f"=== {tag} {name}: {shlex.join(cmd)}", flush=True)
            if args.dry_run:
                continue

            for d in dirs.values():
                os.makedirs(d, exist_ok=True)
            cwd = dirs["tgraphs"] if run.get("tgraph") else dirs["traces"]
            smi_log = open(os.path.join(dirs["traces"], "smi_timeline.csv"), "w")
            smi = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                 "--format=csv,nounits", "-lms", "100", "-i", "0"], stdout=smi_log)
            t0 = time.time()
            with open(os.path.join(dirs["traces"], "run.log"), "w") as log:
                rc = subprocess.call(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
            wall = time.time() - t0
            smi.terminate()
            smi.wait()
            smi_log.close()

            # The driver also writes task_graph_0.json / kernel_0.cu into the cwd; drop exact duplicates.
            for dup, keep in (("task_graph_0.json", "task_graph_rank0.json"), ("kernel_0.cu", None)):
                p = os.path.join(cwd, dup)
                k = os.path.join(cwd, keep) if keep else None
                if os.path.exists(p) and k and os.path.exists(k) and filecmp.cmp(p, k, shallow=False):
                    os.remove(p)

            log_tail = open(os.path.join(dirs["traces"], "run.log")).read().splitlines()[-30:]
            run_json = {
                "config": config_path, "run": name, "model": model,
                "command": shlex.join(cmd), "env_overrides": run.get("env", {}),
                "exit_code": rc, "wall_time_s": round(wall, 1),
                "date": datetime.datetime.now().isoformat(timespec="seconds"),
                "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "gpu": gpu_name(), "mirage_commit": git_rev(mirage_home), "limo_commit": git_rev(ROOT),
                "raw_outputs": {k: os.path.relpath(v, ROOT) for k, v in dirs.items() if k != "tables"},
            }
            if rc != 0:
                run_json["log_tail"] = log_tail
            json.dump(run_json, open(os.path.join(dirs["tables"], "run.json"), "w"), indent=2)
            latency = next((l for l in reversed(log_tail) if "per-token latency" in l), "")
            print(f"    exit={rc} wall={wall:.0f}s {latency}", flush=True)


if __name__ == "__main__":
    main()
