"""Memory each MPK optimization (--mem-opt pool, weights, head) saves.
Usage: python scripts/analysis/mem_opt_savings.py   -> experiments/mem_opt/tables/savings.csv
Requires: the mirage submodule checked out (its kv_planner.py runs without a build or a GPU).

source column:
  measured  both ends ran on an A100 in weeks 2-4 (evidence names the file). The pools and the weight
            release were set by hand in those runs; --mem-opt now makes the same choices inside MPK.
  planner   pool sizes from the fork's kv_planner on the BurstGPT request lengths; not run on a GPU
  computed  tensor sizes; not run on a GPU
KV MiB = pages x block x KV bytes per token (week 1 baseline table). extra_sched_steps_pct replays the
scheduler: 0 means the same schedule as an unlimited pool.
"""
import csv
import importlib.util
import json
import os
import re
import sys
import types

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
OUT = "experiments/mem_opt/tables/savings.csv"
HIDDEN = {"Qwen3-0.6B": 1024, "Qwen3-1.7B": 2048, "Qwen3-8B": 4096}  # config.hidden_size
VOCAB, KV_TILE, TOKENS_PER_STEP = 151936, 128, 8  # KV tile of the A100 attention kernel
COLS = ["optimization", "flag", "model", "workload", "before", "after", "kv_before_mib", "kv_after_mib",
        "kv_saved_mib", "weights_freed_mib", "gpu_before_gib", "gpu_after_gib", "gpu_saved_mib",
        "ms_per_token_before", "ms_per_token_after", "extra_sched_steps_pct", "source", "evidence"]


def rows_of(path):
    with open(os.path.join(ROOT, path)) as f:
        return list(csv.DictReader(f))


def load_planner():
    try:
        import torch  # noqa: F401
    except ImportError:  # the sizing code is plain Python
        sys.modules["torch"] = types.SimpleNamespace(int32=None, Tensor=object)
    spec = importlib.util.spec_from_file_location(
        "kv_planner", os.path.join(ROOT, "mirage", "python", "mirage", "mpk", "kv_planner.py"))
    sys.modules["kv_planner"] = mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def baseline(model):
    """KV bytes per token and bytes of weights MPK keeps both plain and shuffled (week 1, measured)."""
    mpk = next(r for r in rows_of(f"experiments/{model}_110426/tables/baseline_comparison.csv")
               if r["system"] == "mpk")
    run = next(r for r in rows_of(f"experiments/{model}_110226/tables/summary.csv") if r["run"] == "mpk_8tok")
    return float(mpk["kv_pool_gib"]) * 2**30 / int(mpk["kv_capacity_tokens"]), float(run["shuffled_mib"])


def measured(path, mem, ms=None):
    """{'1x256': (GiB, ms per token)} from a results table whose configuration names end in PAGESxBLOCK.
    Device memory follows the pool alone; ms is left out where the rows ran different requests."""
    return {re.search(r"(\d+x\d+)$", r["configuration"]).group(1): (float(r[mem]), ms and float(r[ms]))
            for r in rows_of(path) if re.search(r"\d+x\d+$", r["configuration"])}


def requests(name, seq, limit=None):
    """Prompt and stop lengths of the requests the driver would run (same filter as qwen3_driver.py)."""
    rows = [(int(r["qwen_prompt_tokens"]), int(r["qwen_response_tokens"]))
            for r in rows_of(f"data/burstgpt/qwen/{name}")]
    rows = [(p, r) for p, r in rows if p >= 1 and r >= 1 and p + r <= seq][:limit]
    return [p for p, _ in rows], [p + r for p, r in rows]


def row(opt, flag, model, workload, before="", after="", weights="", steps="", source="computed",
        evidence="", kv=None, gpu=None, ms=None):
    out = dict.fromkeys(COLS, "")
    out.update(optimization=opt, flag=flag, model=model, workload=workload, before=before, after=after,
               weights_freed_mib=weights, extra_sched_steps_pct=steps, source=source, evidence=evidence)
    if kv:
        out.update(kv_before_mib=round(kv[0], 1), kv_after_mib=round(kv[1], 1),
                   kv_saved_mib=round(kv[0] - kv[1], 1))
    if gpu:
        out.update(gpu_before_gib=round(gpu[0], 4), gpu_after_gib=round(gpu[1], 4),
                   gpu_saved_mib=round((gpu[0] - gpu[1]) * 1024, 1))
    if ms:
        out.update(ms_per_token_before=round(ms[0], 4), ms_per_token_after=round(ms[1], 4))
    return out


def pool_rows(kp, model, workload, seq, slots, known, evidence, trace=None, limit=None):
    """Default pool -> pages for this run -> the planner's block size -> pool from the request lengths."""
    per_token = baseline(model)[0]

    def plan(block):
        return kp.plan_kv_groups([kp.KVSpec("attention", per_entry_bytes=4096, layer_ids=(0,),
                                            preferred_block_size=block, block_size_multiple_of=KV_TILE)])

    def pick(**lengths):
        chosen, pages = kp.plan_smallest_pool(plan, seq, slots, TOKENS_PER_STEP, verbose=False, **lengths)
        return pages, chosen.groups[0].block_size, chosen

    steps = [("pool sized to the run", (16, 4096), (slots * -(-seq // 4096), 4096)),
             ("block size picked by the planner", None, pick()[:2])]
    if trace:
        prompts, stops = requests(trace, seq, limit)
        pages, block, chosen = pick(prompt_lengths=prompts, request_lengths=stops)
        steps.append(("pool from the request lengths, requests wait for pages", None, (pages, block)))
    out = []
    for name, before, after in steps:
        before = before or prev
        prev = after
        if before == after:
            continue
        ends = [known.get(f"{n}x{b}") for n, b in (before, after)]
        extra = {"gpu": [e[0] for e in ends]} if all(ends) else {}
        if all(ends) and all(e[1] for e in ends):
            extra["ms"] = [e[1] for e in ends]
        out.append(row(name, "--mem-opt pool", model, workload, "%d x %d" % before, "%d x %d" % after,
                       kv=[n * b * per_token / 2**20 for n, b in (before, after)],
                       steps=0.0, source="measured" if all(ends) else "planner", evidence=evidence, **extra))
    if trace:
        floor = -(-seq // block)
        run = [chosen.replay_offline(prompts, stops, slots, seq, TOKENS_PER_STEP, pool=p).steps
               for p in (pages, floor)]
        out.append(row("smallest pool admission accepts (one sequence)", "--mem-opt pool --kv-budget", model,
                       workload, f"{pages} x {block}", f"{floor} x {block}", source="planner",
                       kv=[n * block * per_token / 2**20 for n in (pages, floor)],
                       steps=round((run[1] / run[0] - 1) * 100, 1), evidence=evidence))
    return out


def main():
    kp = load_planner()
    week3 = "experiments/kv_optimization/repeated_summary.csv"
    week4 = "experiments/summaries/burstgpt_kv_results.csv"
    small = "Qwen3-0.6B"
    demo = "demo prompt, 1 request, 167 tokens"
    known = measured(week3, "mean_memory_gib", "mean_latency_ms")
    rows = pool_rows(kp, small, demo, 167, 1, known, week3)
    burst = measured(week4, "gpu_after_run_gib")
    with open(os.path.join(ROOT, f"experiments/{small}_110526/tables/w2_burst_typ_R4/metrics.json")) as f:
        burst["16x4096"] = (json.load(f)["device_used_after_run_gib"], None)  # this workload, default pool
    rows += pool_rows(kp, small, "BurstGPT typical window, 25 requests up to 512 tokens, 4 slots", 512, 4,
                      burst, week4, "window_typical_10min.csv")
    rows += pool_rows(kp, small, "BurstGPT typical window, 45 requests up to 4096 tokens, 8 slots", 4096, 8,
                      {}, "data/burstgpt/qwen/window_typical_10min.csv", "window_typical_10min.csv")
    rows += pool_rows(kp, small, "BurstGPT peak window, 256 requests up to 512 tokens, 8 slots", 512, 8,
                      {}, "data/burstgpt/qwen/window_peak_10min.csv", "window_peak_10min.csv", 256)

    release = "experiments/weight_release_results.md"
    with open(os.path.join(ROOT, release)) as f:  # five runs: | run | ms/token | GiB | match |
        runs = re.findall(r"^\| \d \| ([\d.]+) \| ([\d.]+) \| Yes \|$", f.read(), re.M)
    after = [sum(float(r[i]) for r in runs) / len(runs) for i in (1, 0)]
    for model in HIDDEN:
        shuffled = baseline(model)[1]
        extra = dict(source="measured", evidence=release, gpu=(known["1x256"][0], after[0]),
                     ms=(known["1x256"][1], after[1])) if model == small else dict(
            evidence=f"experiments/{model}_110226/tables/summary.csv")
        rows.append(row("unshuffled weights freed", "--mem-opt weights", model, demo if model == small else "any",
                        "plain and shuffled copies", "shuffled copies", weights=shuffled, **extra))
    for model, hidden in HIDDEN.items():
        rows.append(row("one copy of the vocab table", "--mem-opt head", model, "any",
                        "unpadded and padded tables", "padded table",
                        weights=round(VOCAB * hidden * 2 / 2**20, 1), evidence="vocab x hidden x 2 bytes"))

    os.makedirs(os.path.dirname(os.path.join(ROOT, OUT)), exist_ok=True)
    with open(os.path.join(ROOT, OUT), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
