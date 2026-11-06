"""Run every (model x run) in an experiment config on the current GPU.

Requires: env from scripts/setup/env.sh, 1 A100 (run inside an allocation, see launch.sh),
Python 3.11. Usage:
    python scripts/experiments/run_config.py configs/workloads/week1_baseline.json [--dry-run]
        [--harness-dry-run] [--only RUN [RUN ...]] [--models M [M ...]] [--date MMDDYY] [--gpu-only | --cpu-only]
--date files the runs under an existing experiment folder (default: today).
--phase splits MPK runs so nvcc does not run on an idle GPU once per run (default "all": unchanged behaviour):
    emit   runs the driver with --emit-only: task graph, CUDA code and nvcc command into tgraphs/<run>/, no nvcc;
    build  runs every emitted nvcc command not yet built, in parallel (--jobs, default: all CPUs; on a login
           node use --jobs 3: one build peaks near 8 GB and login nodes cap a user at 30 GB);
    run    runs the driver with --prebuilt-kernel tgraphs/<run>/ (MPK's load_mpk_kernel) instead of compiling.
Non-MPK runs are skipped by emit and build and run normally in run.
--dry-run prints the commands; --harness-dry-run also runs each baseline harness with --dry-run
(no GPU: it validates options, imports and the prompt) instead of running it.

Config format (JSON):
    {"name": ..., "description": ...,
     "models": "configs/models/qwen3_dense.json" | ["Qwen/Qwen3-0.6B", ...],
     "common_args": [driver args for every run],
     "system": "mpk_demo" | "pytorch" | "vllm" | "sglang" | "replay_vllm" | "replay_sglang" | "replay_sim",
     "gpu": true,                  # false: no nvidia-smi sampling (CPU-only runs such as replay_sim)
     # per run, optional: "models": [...] (run only for these), "model_args": {model: [...]} (extra args),
     # and "{tables}" / "{traces}" inside args expand to that run's folders
     "runs": [{"name": "mpk_8tok", "args": [...], "env": {...},   # env values expand $VARS
               "tgraph": true,      # save task graph + generated CUDA (--output-dir)
               "profile": true,     # save raw profiler buffer + Perfetto/CSV trace
               "script": "upstream" # optional: run mirage's demo.py instead of qwen3_driver.py
              }, ...]}

Layout, per model (Repo-Usage.md "Experiments"):
    experiments/<model>_<MMDDYY>/tables/<run>/   run.json, metrics.json, output.json, tensor_guids.json (committed)
    experiments/<model>_<MMDDYY>/tgraphs/<run>/  task_graph_rank0.json, test_rank0.cu, ... (gitignored)
    experiments/<model>_<MMDDYY>/traces/<run>/   run.log, smi_timeline.csv, profiler files (gitignored)
A failing run is recorded in its run.json (exit code + log tail) and the next run starts. A run that
exceeds "timeout_s" (per run or per config, default 1200 s) is killed with all its child processes.
"""
import argparse
import datetime
import filecmp
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
# Baseline harnesses and the Python environment each runs in (see scripts/setup/create_baseline_envs.sh).
HARNESS = {"pytorch": "hf_torch_baseline.py", "vllm": "vllm_baseline.py", "sglang": "sglang_baseline.py"}
# BurstGPT replay (replay_burstgpt.py): backend and the Python environment it runs in.
REPLAY = {"replay_vllm": ("vllm", "vllm"), "replay_sglang": ("sglang", "sglang"), "replay_sim": ("simulate", "pytorch")}


def baseline_python(system):
    if system == "pytorch":
        return sys.executable
    env = os.environ.get(f"LIMO_ENV_{system.upper()}",
                         os.path.join(os.environ.get("SCRATCH", ""), "limo", "envs", system))
    return os.path.join(env, "bin", "python")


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
    ap.add_argument("--harness-dry-run", action="store_true")
    ap.add_argument("--gpu-only", action="store_true", help="skip runs marked \"gpu\": false")
    ap.add_argument("--cpu-only", action="store_true", help="run only runs marked \"gpu\": false")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--date", help="MMDDYY of the experiment folder to add runs to (default: today)")
    ap.add_argument("--phase", choices=["all", "emit", "build", "run"], default="all")
    ap.add_argument("--jobs", type=int, default=None, help="parallel nvcc builds for --phase build")
    args = ap.parse_args()
    builds = []  # --phase build: (label, nvcc command, log path)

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
            if run.get("models") and model not in run["models"]:
                continue
            on_gpu = run.get("gpu", cfg.get("gpu", True))
            if (args.gpu_only and not on_gpu) or (args.cpu_only and on_gpu):
                continue
            name = run["name"]
            dirs = {k: os.path.join(base, k, name) for k in ("tables", "tgraphs", "traces")}
            system = run.get("system", cfg.get("system", "mpk_demo"))
            run_args = [a.replace("{tables}", dirs["tables"]).replace("{traces}", dirs["traces"])
                        for a in cfg.get("common_args", []) + run.get("args", [])
                        + run.get("model_args", {}).get(model, [])]
            if system == "mpk_demo":
                script = (os.path.join(mirage_home, "demo", "qwen3", "demo.py")
                          if run.get("script") == "upstream" else os.path.join(HERE, "qwen3_driver.py"))
                driver_args = (["--model", model] + run_args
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
            elif system in REPLAY:
                backend, env_name = REPLAY[system]
                cmd = ([baseline_python(env_name), os.path.join(HERE, "replay_burstgpt.py"), "--backend", backend,
                        "--model", model] + run_args
                       + ["--metrics", os.path.join(dirs["tables"], "metrics.json"),
                          "--requests-out", os.path.join(dirs["tables"], "requests.csv"),
                          "--timeline-out", os.path.join(dirs["tables"], "kv_timeline.csv")])
            else:
                cmd = ([baseline_python(system), os.path.join(HERE, HARNESS[system]), "--model", model] + run_args
                       + ["--metrics", os.path.join(dirs["tables"], "metrics.json"),
                          "--output", os.path.join(dirs["tables"], "output.json")])
            env = dict(os.environ, HF_HUB_OFFLINE="1",
                       **{k: os.path.expandvars(v) for k, v in run.get("env", {}).items()})
            if system == "mpk_demo" and args.phase != "all":
                if args.phase == "emit":
                    cmd = [sys.executable, script] + driver_args + ["--emit-only", "--output-dir", dirs["tgraphs"]]
                elif args.phase == "build":
                    nvcc = os.path.join(dirs["tgraphs"], "nvcc_cmd.json")
                    if not os.path.exists(nvcc):
                        print(f"    no {nvcc}; run --phase emit first", flush=True)
                        continue
                    cmd = json.load(open(nvcc))
                    so = cmd[cmd.index("-o") + 1]
                    if os.path.exists(so) and os.path.getmtime(so) > os.path.getmtime(nvcc):
                        print(f"    {tag} {name}: already built", flush=True)
                        continue
                    builds.append((f"{tag} {name}", cmd, os.path.join(dirs["traces"], "nvcc.log")))
                    continue
                else:
                    cmd = cmd + ["--prebuilt-kernel", dirs["tgraphs"]]
            elif args.phase in ("emit", "build"):
                continue
            print(f"=== {tag} {name}: {shlex.join(cmd)}", flush=True)
            if args.dry_run:
                continue
            if args.harness_dry_run:
                if system != "mpk_demo":  # the MPK driver has no dry-run mode
                    # Same working directory as a real run (its traces folder), so path mistakes show up here.
                    os.makedirs(dirs["traces"], exist_ok=True)
                    res = subprocess.run(cmd + ["--dry-run"], env=dict(env, CUDA_VISIBLE_DEVICES=""),
                                         cwd=dirs["traces"], capture_output=True, text=True)
                    ok = [l for l in res.stdout.splitlines() if l.startswith("DRY RUN")]
                    print(f"    harness dry run exit={res.returncode} {ok[-1][:160] if ok else res.stderr[-400:]}")
                continue

            for d in dirs.values():
                os.makedirs(d, exist_ok=True)
            cwd = dirs["tgraphs"] if run.get("tgraph") else dirs["traces"]
            uses_gpu = run.get("gpu", cfg.get("gpu", True))
            if uses_gpu:
                smi_log = open(os.path.join(dirs["traces"], "smi_timeline.csv"), "w")
                smi = subprocess.Popen(
                    ["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                     "--format=csv,nounits", "-lms", "100", "-i", "0"], stdout=smi_log)
            t0 = time.time()
            limit = run.get("timeout_s", cfg.get("timeout_s", 1200))
            log_name = "emit.log" if args.phase == "emit" else "run.log"
            with open(os.path.join(dirs["traces"], log_name), "w") as log:
                # Own process group, so a hung run and every child it started (vLLM, SGLang) can be killed.
                proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
                try:
                    rc = proc.wait(timeout=limit)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    rc = f"timeout after {limit} s"
            wall = time.time() - t0
            if uses_gpu:
                smi.terminate()
                smi.wait()
                smi_log.close()

            # The driver also writes task_graph_0.json / kernel_0.cu into the cwd; drop exact duplicates.
            for dup, keep in (("task_graph_0.json", "task_graph_rank0.json"), ("kernel_0.cu", None)):
                p = os.path.join(cwd, dup)
                k = os.path.join(cwd, keep) if keep else None
                if os.path.exists(p) and k and os.path.exists(k) and filecmp.cmp(p, k, shallow=False):
                    os.remove(p)

            log_tail = open(os.path.join(dirs["traces"], log_name)).read().splitlines()[-30:]
            if args.phase == "emit":
                print(f"    emit exit={rc} wall={wall:.0f}s", flush=True)
                continue
            run_json = {
                "config": config_path, "run": name, "model": model, "system": system,
                "command": shlex.join(cmd), "env_overrides": run.get("env", {}),
                "exit_code": rc, "wall_time_s": round(wall, 1),
                "date": datetime.datetime.now().isoformat(timespec="seconds"),
                "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "gpu": gpu_name() if uses_gpu else None, "mirage_commit": git_rev(mirage_home), "limo_commit": git_rev(ROOT),
                "raw_outputs": {k: os.path.relpath(v, ROOT) for k, v in dirs.items() if k != "tables"},
            }
            if rc != 0:
                run_json["log_tail"] = log_tail
            json.dump(run_json, open(os.path.join(dirs["tables"], "run.json"), "w"), indent=2)
            latency = next((l for l in reversed(log_tail) if "per-token latency" in l), "")
            print(f"    exit={rc} wall={wall:.0f}s {latency}", flush=True)

    if builds and not args.dry_run:
        run_builds(builds, args.jobs)


def run_builds(builds, jobs):
    """Run the emitted nvcc commands in parallel; each one is single-threaded and takes about a minute."""
    from concurrent.futures import ThreadPoolExecutor

    def one(b):
        label, cmd, log_path = b
        t0 = time.time()
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        print(f"    build {label}: exit={rc} {time.time() - t0:.0f}s", flush=True)
        return rc

    jobs = jobs or int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count() or 1))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        rcs = list(ex.map(one, builds))
    print(f"=== built {len(builds)} kernels ({sum(r != 0 for r in rcs)} failed) in {time.time() - t0:.0f}s "
          f"with {jobs} jobs", flush=True)
    if any(rcs):
        sys.exit(1)


if __name__ == "__main__":
    main()
