"""One comparison table per model across MPK, the PyTorch ladder, vLLM and SGLang.

Requires: Python 3.8+, no GPU. Usage:
    python compare_baselines.py <experiments/<model>_<MMDDYY>> <out_dir>
Reads tables/<run>/{run.json, metrics.json, output.json}, traces/<run>/{smi_timeline.csv, run.log};
writes <out_dir>/baseline_comparison.csv (one row per system, mode and batch size) and prints it.

Columns, all under the shared protocol (39-token prompt, 128 generated tokens, greedy, end-of-sequence
ignored): ttft_ms, tpot_ms, throughput_tok_s; weights_gib (parameter or checkpoint bytes, the same quantity
for every system); load_memory_gib (memory the system itself reports after loading, which can include
more than the weights); kv_pool_gib, kv_capacity_tokens,
kv_granularity_tokens (tokens per KV block or page), kv_used_tokens (prompt + generated per request x
batch), kv_used_pct; kv_waste_in_last_block_tokens (slots reserved but unused in each request's last
block); activation_gib; cuda_graph_gib; smi_peak_gib (device-level, every process); startup_s;
bandwidth_pct (weight bytes read per token / TPOT / A100 peak, batch 1); tokens_match_eager (how many
leading generated tokens equal the PyTorch eager run's).
MPK runs come from configs/system/baseline_mpk_protocol.json: TTFT from mpk_proto_1tok, TPOT from the
difference to mpk_proto_128tok. MPK's TTFT includes its kernel launch and first scheduling pass
(column ttft_includes_kernel_launch); its TPOT, from the difference of two runs, does not.
"""
import argparse
import csv
import json
import math
import os
import re

A100_BW = 1.555e12  # bytes/s, A100-SXM4-40GB HBM2
MPK_PAGE, MPK_PAGES = 4096, 16


def load(path):
    try:
        return json.load(open(path))
    except (OSError, json.JSONDecodeError):  # missing, or a plain file such as tables/summary.csv
        return {}


def smi_peak(path):
    try:
        rows = list(csv.reader(open(path)))[1:]
        return round(max(int(r[1]) for r in rows if len(r) > 1) / 1024, 3)
    except (FileNotFoundError, ValueError):
        return None


def log_values(path):
    """Memory lines that SGLang prints from its scheduler process."""
    try:
        text = open(path, errors="replace").read()
    except FileNotFoundError:
        return {}
    out = {}
    m = re.findall(r"Load weight end\..*?mem usage=([\d.]+) GB", text)
    if m:
        out["log_weight_load_gib"] = float(m[-1])
    m = re.findall(r"KV Cache is allocated\..*?#tokens: (\d+), K size: ([\d.]+) GB, V size: ([\d.]+) GB", text)
    if m:
        out["kv_capacity_tokens"] = int(m[-1][0])
        out["kv_pool_gib"] = float(m[-1][1]) + float(m[-1][2])
    m = re.findall(r"[Cc]apture cuda graph end\..*?mem usage=([\d.]+) GB", text)
    if m:
        out["cuda_graph_gib"] = float(m[-1])
    return out


def timed_ms(o):
    return o["latency_ms_per_token"] * (o["prompt_length"] + o["generate_length"])


def bytes_read_per_token(model, weights_gib):
    """All weights except the input embedding, of which one row per token is read (untied models)."""
    if weights_gib is None:
        return None
    emb = 151936 * 4096 * 2 if "8B" in model else 0
    return weights_gib * 2**30 - emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir")
    ap.add_argument("out_dir")
    args = ap.parse_args()
    t, tr = os.path.join(args.exp_dir, "tables"), os.path.join(args.exp_dir, "traces")
    model = os.path.basename(os.path.normpath(args.exp_dir)).split("_")[0]
    eager = load(os.path.join(t, "pt_eager", "output.json")).get("token_ids") or []
    rows = []

    def match(tokens):
        if not tokens or not eager:
            return ""
        n = 0
        for a, b in zip(tokens, eager):
            if a != b:
                break
            n += 1
        return n

    for run in sorted(os.listdir(t)) if os.path.isdir(t) else []:
        rj = load(os.path.join(t, run, "run.json"))
        m = load(os.path.join(t, run, "metrics.json"))
        o = load(os.path.join(t, run, "output.json"))
        if not rj or not m or "latency" not in m:
            continue
        mem = dict(m.get("memory", {}))
        mem.update({k: v for k, v in log_values(os.path.join(tr, run, "run.log")).items() if mem.get(k) is None})
        # weights_gib: parameter bytes (PyTorch) or checkpoint bytes (vLLM, SGLang), the same quantity for all.
        weights = mem.get("weights_gib") or (
            mem["weights_bytes_checkpoint"] / 2**30 if mem.get("weights_bytes_checkpoint") else None)
        gran = mem.get("kv_granularity_tokens")
        prompt = m["protocol"]["prompt_tokens"]
        gen = m["protocol"]["gen_tokens"]
        for b, lat in m["latency"].items():
            b = int(b)
            used = (prompt + gen) * b
            cap = mem.get("kv_capacity_tokens") or mem.get("log_kv_cache_size_tokens")
            tpot = lat["tpot_ms"]["median"]
            rows.append({
                "system": m["system"], "mode": m["mode"], "run": run, "batch": b,
                "ttft_ms": lat["ttft_ms"]["median"], "tpot_ms": tpot, "throughput_tok_s": lat["throughput_tok_s"],
                "weights_gib": round(weights, 3) if weights else None,
                "load_memory_gib": mem.get("log_model_loading_gib") or mem.get("log_weight_load_gib"),
                "kv_pool_gib": mem.get("kv_pool_gib") or mem.get("log_available_kv_cache_gib"),
                "kv_capacity_tokens": cap, "kv_granularity_tokens": gran, "kv_used_tokens": used,
                "kv_used_pct": round(100 * used / cap, 3) if cap else None,
                "kv_waste_in_last_block_tokens": (math.ceil((prompt + gen) / gran) * gran - (prompt + gen)) * b
                if gran else None,
                "activation_gib": mem.get("activation_peak_gib") or mem.get("log_peak_activation_gib"),
                "cuda_graph_gib": mem.get("cuda_graph_gib") or mem.get("log_graph_capture_gib")
                or mem.get("log_cudagraph_memory_gib") or mem.get("warmup_reserved_growth_gib"),
                "smi_peak_gib": smi_peak(os.path.join(tr, run, "smi_timeline.csv")),
                "startup_s": round(sum(v for v in m.get("startup", {}).values() if isinstance(v, (int, float))), 1),
                "bandwidth_pct": round(100 * bytes_read_per_token(model, weights) / (tpot / 1e3) / A100_BW, 1)
                if b == 1 and weights else None,
                "tokens_match_eager": match(o.get("token_ids")) if b == 1 else "",
                "ttft_includes_kernel_launch": False,
            })

    # MPK under the same protocol: two runs give TTFT and TPOT; one batch-8 run.
    one, full, b8 = (load(os.path.join(t, r, "output.json")) for r in
                     ("mpk_proto_1tok", "mpk_proto_128tok", "mpk_proto_b8_128tok"))
    fm = load(os.path.join(t, "mpk_proto_128tok", "metrics.json"))
    if one and full and fm:
        kv_tok = MPK_PAGE * MPK_PAGES
        ttft = timed_ms(one)
        tpot = (timed_ms(full) - ttft) / max(full["generate_length"] - one["generate_length"], 1)
        weights = fm.get("model_param_gib")
        for b, o, run in ((1, full, "mpk_proto_128tok"), (8, b8, "mpk_proto_b8_128tok")):
            if not o:
                continue
            gen = o["generate_length"]
            used = (o["prompt_length"] + gen) * b
            rows.append({
                "system": "mpk", "mode": "megakernel", "run": run, "batch": b,
                "ttft_ms": round(ttft, 3) if b == 1 else None, "tpot_ms": round(tpot, 3) if b == 1 else None,
                "throughput_tok_s": round(b * gen / (timed_ms(o) / 1e3), 2),
                "weights_gib": weights, "load_memory_gib": None, "kv_pool_gib": round(kv_tok * load_kv_bytes(t) / 2**30, 3) if load_kv_bytes(t) else None,
                "kv_capacity_tokens": kv_tok, "kv_granularity_tokens": MPK_PAGE, "kv_used_tokens": used,
                "kv_used_pct": round(100 * used / kv_tok, 3),
                "kv_waste_in_last_block_tokens": (MPK_PAGE - (o["prompt_length"] + gen)) * b,
                "activation_gib": None, "cuda_graph_gib": 0,
                "smi_peak_gib": smi_peak(os.path.join(tr, run, "smi_timeline.csv")),
                "startup_s": load(os.path.join(t, run, "metrics.json")).get("wall_time_s"),
                "bandwidth_pct": round(100 * bytes_read_per_token(model, weights) / (tpot / 1e3) / A100_BW, 1)
                if b == 1 and weights else None,
                "tokens_match_eager": match(o.get("token_ids")) if b == 1 else "",
                # The demo times one whole mpk() call: kernel launch, first scheduling pass, prefill in steps of
                # 8 tokens and the first token. The engines above are timed warm, from generate() to output.
                "ttft_includes_kernel_launch": True,
            })

    cols = list(dict.fromkeys(k for r in rows for k in r))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "baseline_comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")


def load_kv_bytes(tables):
    """KV bytes per token, from any baseline run of this model that recorded it."""
    for run in os.listdir(tables):
        v = load(os.path.join(tables, run, "metrics.json")).get("memory", {}).get("kv_bytes_per_token")
        if v:
            return v
    return None


if __name__ == "__main__":
    main()
