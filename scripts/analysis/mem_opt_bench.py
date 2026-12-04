# Summary tables of the --mem-opt benchmark (configs/workloads/mem_opt_bench.json, mem_opt.json and the
# PyTorch ladder, run by scripts/experiments/mem_opt_bench_session.sh). No GPU.
# Usage: python mem_opt_bench.py <MMDDYY> [out_dir, default experiments/mem_opt_bench/tables]
# Reads experiments/<model>_<MMDDYY>/{tables,traces}/<run>/ and experiments/mem_opt_bench_<MMDDYY>.log. Writes
#   summary.csv        one row per model and system: TTFT, TPOT, GPU memory, KV pool, start-up time
#   by_optimization.csv  Qwen3-0.6B, one optimization at a time (mo_demo_*)
#   burstgpt.csv       Qwen3-0.6B, BurstGPT typical window (mo_typ_*): pool, steps, run time
#   block_search.csv   the pool of every block size the planner tried for that window
# MPK times are the median of the repeats in tables/<run>/repeats/. TTFT is the whole *_1tok run (it includes
# the kernel launch); TPOT is (*_128tok - *_1tok) / 127. GPU memory is cudaMemGetInfo used, whole device:
# gpu_gib after the run, gpu_peak_gib the largest of the logged phases (the weights are freed after the
# kernel is initialised, so the peak is above the steady state).
import csv
import glob
import json
import os
import re
import statistics
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS = ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-8B"]
PYTORCH = [("pt_eager", "PyTorch eager"), ("pt_cudagraph", "PyTorch CUDA graph"),
           ("pt_fusion_cudagraph", "PyTorch fusion + CUDA graph")]
MPK = [("base", "MPK"), ("opt", "MPK --mem-opt")]


def load(path):
    try:
        return json.load(open(path))
    except (OSError, json.JSONDecodeError):
        return None


def repeats(run_dir, name):
    files = sorted(glob.glob(os.path.join(run_dir, "repeats", f"{name}_r*.json"))) or [os.path.join(run_dir, f"{name}.json")]
    return [d for d in map(load, files) if d]


def total_ms(out):
    return out["latency_ms_per_token"] * (out["prompt_length"] + out["generate_length"])


def log_text(base, run):
    try:
        return open(os.path.join(base, "traces", run, "run.log"), errors="replace").read()
    except OSError:
        return ""


MIB = {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024}


def mem_opt_of(args):
    if "--mem-opt" not in args:
        return set()
    i = args.index("--mem-opt") + 1
    return set(args[i].split(",")) if i < len(args) and not args[i].startswith("--") else {"pool", "weights", "head"}


# "KV pool: 16 pages x 448.00 MiB = 7.00 GiB": the pool MPK allocated. Its block size in tokens is 4096 unless
# the planner chose it; then it is the "KV block N: P pages = S" candidate whose page has the pool's page size.
def kv_pool(text, args):
    m = re.search(r"KV pool: (\d+) pages x ([\d.]+) (\w+) = ([\d.]+) (\w+)", text)
    if not m:
        return {}
    page, block = float(m.group(2)) * MIB[m.group(3)], 4096
    if "pool" in mem_opt_of(args):
        cands = [(int(b), float(sz) * MIB[u] / int(p)) for b, p, sz, u in
                 re.findall(r"KV block (\d+): (\d+) pages = ([\d.]+) (\w+)", text)]
        block = min(cands, key=lambda c: abs(c[1] - page))[0] if cands else None
    return {"kv_pages": int(m.group(1)), "kv_block_tokens": block, "kv_pool_mib": round(float(m.group(4)) * MIB[m.group(5)], 1)}


def phases(run_dir):
    out = []
    for d in repeats(run_dir, "memory_phases"):
        ph = {p["phase"]: p for p in d["phases"]}
        if "after_run" in ph:
            out.append(ph)
    return out


def mpk_memory(run_dir):
    ph = phases(run_dir)
    if not ph:
        return {}
    last = ph[-1]
    return {"gpu_gib": round(last["after_run"]["used_gib"], 3),
            "gpu_peak_gib": round(max(p["used_gib"] for p in last.values()), 3),
            "torch_reserved_gib": round(last["after_run"]["torch_reserved_gib"], 3),
            "torch_allocated_gib": round(last["after_run"]["torch_allocated_gib"], 3)}


def build_seconds(date):
    out = {}
    try:
        for m in re.finditer(r"build (\S+) (\S+): exit=0 (\d+)s", open(os.path.join(ROOT, "experiments", f"mem_opt_bench_{date}.log")).read()):
            out[m.group(1), m.group(2)] = int(m.group(3))
    except OSError:
        pass
    return out


def med(xs):
    return round(statistics.median(xs), 3) if xs else None


def mpk_row(base, tag, variant, slots, builds):
    r1, r128 = (os.path.join(base, "tables", f"mpk_{variant}_{n}") for n in ("1tok", "b8_128tok" if slots == 8 else "128tok"))
    full = [total_ms(o) for o in repeats(r128, "output")]
    if not full:
        return None
    name = os.path.basename(r128)
    row = {"batch": slots, "run": name, "repeats": len(full), "e2e_ms": med(full),
           "e2e_ms_min": round(min(full), 3), "e2e_ms_max": round(max(full), 3)}
    if slots == 1:
        first = [total_ms(o) for o in repeats(r1, "output")]
        row.update(ttft_ms=med(first), ttft_ms_min=round(min(first), 3), ttft_ms_max=round(max(first), 3),
                   tpot_ms=round((med(full) - med(first)) / 127, 3))
    row["throughput_tok_s"] = round(slots * 128 / (med(full) / 1e3), 1)
    args = (load(os.path.join(r128, "metrics.json")) or {}).get("demo_args", [])
    row.update(kv_pool(log_text(base, name), args))
    row.update(mpk_memory(r128))
    walls = [d["wall_time_s"] for d in repeats(r128, "run") if d.get("exit_code") == 0]
    if (tag, name) in builds and walls:  # load + graph + kernel init (run phase) + nvcc
        row.update(load_s=med(walls), compile_s=builds[tag, name], startup_s=round(med(walls) + builds[tag, name], 1))
    row["tokens"] = repeats(r128, "output")[-1]["token_ids"]
    return row


def pytorch_row(base, run):
    m, out = load(os.path.join(base, "tables", run, "metrics.json")), load(os.path.join(base, "tables", run, "output.json"))
    if not m or "1" not in m.get("latency", {}):
        return None
    lat, mem, st = m["latency"]["1"], m["memory"], m["startup"]
    return {"batch": 1, "run": run, "repeats": len(lat["e2e_ms"]["values"]), "ttft_ms": lat["ttft_ms"]["median"],
            "ttft_ms_min": lat["ttft_ms"]["min"], "ttft_ms_max": lat["ttft_ms"]["max"],
            "tpot_ms": lat["tpot_ms"]["median"], "e2e_ms": lat["e2e_ms"]["median"], "e2e_ms_min": lat["e2e_ms"]["min"],
            "e2e_ms_max": lat["e2e_ms"]["max"], "throughput_tok_s": lat["throughput_tok_s"],
            "kv_pages": 1, "kv_block_tokens": mem["kv_capacity_tokens"], "kv_pool_mib": round(mem["kv_pool_gib"] * 1024, 1),
            "gpu_gib": mem["device_used_gib"], "gpu_peak_gib": mem["device_used_gib"],
            "torch_reserved_gib": mem["torch_reserved_gib"], "torch_allocated_gib": mem["torch_allocated_gib"],
            "load_s": st["load_s"], "compile_s": st["compile_and_warmup_s"],
            "startup_s": round(st["load_s"] + st["compile_and_warmup_s"], 1), "tokens": (out or {}).get("token_ids")}


def same_prefix(a, b):
    if not a or not b:
        return None
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def write(path, rows):
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {os.path.relpath(path, ROOT)} ({len(rows)} rows)")


def summary(date, builds):
    rows = []
    for tag in MODELS:
        base = os.path.join(ROOT, "experiments", f"{tag}_{date}")
        group = [(label, pytorch_row(base, run)) for run, label in PYTORCH]
        group += [(label, mpk_row(base, tag, v, 1, builds)) for v, label in MPK]
        group += [(label, mpk_row(base, tag, v, 8, builds)) for v, label in MPK]
        eager = next((r["tokens"] for l, r in group if r and l == "PyTorch eager"), None)
        mpk0 = next((r["tokens"] for l, r in group if r and l == "MPK" and r["batch"] == 1), None)
        for label, r in group:
            if not r:
                continue
            tokens = r.pop("tokens")
            rows.append({"model": tag, "system": label, **r, "tokens_match_eager": same_prefix(tokens, eager),
                         "tokens_match_mpk": same_prefix(tokens, mpk0) if label.startswith("MPK") else None})
    return rows


def demo_rows(date):
    base, rows = os.path.join(ROOT, "experiments", f"Qwen3-0.6B_{date}"), []
    ref = None
    for run, label in (("mo_demo_base", "none"), ("mo_demo_pool", "pool"), ("mo_demo_weights", "weights"),
                       ("mo_demo_head", "head"), ("mo_demo_all", "pool,weights,head")):
        d = os.path.join(base, "tables", run)
        outs = repeats(d, "output")
        if not outs:
            continue
        ref = ref or outs[-1]["token_ids"]
        args = (load(os.path.join(d, "metrics.json")) or {}).get("demo_args", [])
        rows.append({"model": "Qwen3-0.6B", "mem_opt": label, "run": run, "repeats": len(outs),
                     "ms_per_token": med([o["latency_ms_per_token"] for o in outs]),
                     **kv_pool(log_text(base, run), args), **mpk_memory(d),
                     "tokens_match_base": same_prefix(outs[-1]["token_ids"], ref)})
    return rows


def burst_rows(date):
    base, rows = os.path.join(ROOT, "experiments", f"Qwen3-0.6B_{date}"), []
    for run, label in (("mo_typ_base", "none"), ("mo_typ_pool", "pool"), ("mo_typ_floor", "pool, 448 MiB budget"),
                       ("mo_typ_all", "pool,weights,head")):
        d = os.path.join(base, "tables", run)
        outs, ev = repeats(d, "output"), load(os.path.join(d, "kv_events_summary.json")) or {}
        if not outs:
            continue
        text = log_text(base, run)
        # The driver divides the run time by the first request's prompt plus the longest generation.
        m = re.search(r"Prompt length (\d+), generate length (\d+), per-token latency", text)
        tokens = int(m.group(1)) + int(m.group(2)) if m else float("nan")
        args = (load(os.path.join(d, "metrics.json")) or {}).get("demo_args", [])
        rows.append({"model": "Qwen3-0.6B", "mem_opt": label, "run": run, "repeats": len(outs),
                     **kv_pool(text, args), **mpk_memory(d), "scheduler_steps": ev.get("iterations"),
                     "kv_log_verified": "verify_failed" not in ev,
                     "requests": len(outs[-1].get("token_ids_per_request", [])) or None,
                     "run_time_s": round(med([o["latency_ms_per_token"] for o in outs]) * tokens / 1e3, 3)})
    return rows


# The pools the planner compared for the BurstGPT window, one per block size ("KV block N: P pages = S").
def block_rows(date):
    text = log_text(os.path.join(ROOT, "experiments", f"Qwen3-0.6B_{date}"), "mo_typ_pool")
    cands = [(int(b), int(p), round(float(sz) * MIB[u], 1)) for b, p, sz, u in
             re.findall(r"KV block (\d+): (\d+) pages = ([\d.]+) (\w+)", text)]
    best = min(c[2] for c in cands) if cands else None
    return [{"model": "Qwen3-0.6B", "run": "mo_typ_pool", "block_tokens": b, "pages": p, "pool_mib": m,
             "chosen": m == best} for b, p, m in cands]


def main():
    date = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "experiments", "mem_opt_bench", "tables")
    write(os.path.join(out, "summary.csv"), summary(date, build_seconds(date)))
    write(os.path.join(out, "by_optimization.csv"), demo_rows(date))
    write(os.path.join(out, "burstgpt.csv"), burst_rows(date))
    write(os.path.join(out, "block_search.csv"), block_rows(date))


if __name__ == "__main__":
    main()
