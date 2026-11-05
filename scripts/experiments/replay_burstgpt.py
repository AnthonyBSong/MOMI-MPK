"""Replay a BurstGPT request mix (Qwen-ready, see data/burstgpt/README.md) and record allocated vs live KV memory.

Requires: the vLLM or SGLang env and 1 GPU for --backend vllm / sglang; Python 3.9+ only for --backend simulate.
Usage (normally via run_config.py):
    python replay_burstgpt.py --model Qwen/Qwen3-1.7B --sample data/burstgpt/qwen/window_typical_10min.csv \
        --backend vllm --time-scale 10 --metrics m.json --requests-out requests.csv --timeline-out timeline.csv

Workload (the same for every backend): rows of the sample inside [--start-s, --start-s + --duration-s), at most
--max-requests, fitted to --max-total-tokens (prompt + response) with --fit drop (skip longer requests) or
--fit clip (keep the end of the prompt, then shorten the response), arrival times divided by --time-scale.
Each prompt is synthetic_prompt_ids(length, seed=request index); greedy decoding, end-of-sequence ignored, so
every request generates exactly its BurstGPT response length.

Backends:
  vllm, sglang  real engines; every generated token is timestamped from the stream.
  simulate      a step-by-step simulator of a KV allocation policy (--policy mpk / vllm / sglang, or explicit
                --kv-granularity / --kv-pool-tokens / --max-running / --step-tokens) with a step-time model
                (--step-ms-base + --step-ms-per-token x tokens in the step). MPK cannot replay BurstGPT exactly
                (it has no per-request output length), so its KV behaviour is simulated and checked against a
                real KVEventLog run (configs/workloads/burstgpt_qwen.json, mpk_kvlog).

Outputs: --requests-out (one row per request: arrival, first token, finish, ttft, tpot, lengths),
--timeline-out (every --sample-ms: queued requests (no KV yet), active requests (holding KV), live KV tokens =
tokens in the KV of active requests, allocated KV tokens = the same rounded up to the KV granularity per
request, pool size), --metrics (summary in the baseline_common schema plus a "replay" section).
KV is allocated on demand at the system's granularity, as the paged allocators of vLLM, SGLang and MPK do.
The simulator tracks KV through every prefill chunk; for vLLM and SGLang, whose prefill takes milliseconds, a
request's KV is counted from its first output token.
"""
import argparse
import asyncio
import bisect
import csv
import math
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_common as bc  # noqa: E402

# Simulator presets. Step times are placeholders until calibrated from the baseline runs (see docs).
POLICIES = {
    "mpk": dict(kv_granularity=4096, kv_pool_tokens=16 * 4096, max_running=8, step_tokens=8),
    "vllm": dict(kv_granularity=16, kv_pool_tokens=None, max_running=256, step_tokens=8192),
    "sglang": dict(kv_granularity=1, kv_pool_tokens=None, max_running=256, step_tokens=8192),
}


# ---------------------------------------------------------------- workload
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load_workload(args):
    # Relative sample paths are relative to the repository root (runs execute inside their output folder).
    path = args.sample if os.path.isabs(args.sample) else os.path.join(ROOT, args.sample)
    rows = list(csv.DictReader(open(path)))
    rows = [r for r in rows if args.start_s <= float(r["arrival_s"]) < args.start_s + args.duration_s]
    reqs, dropped, clipped = [], 0, 0
    for r in rows:
        p, n = int(r["qwen_prompt_tokens"]), max(1, int(r["qwen_response_tokens"]))
        if p + n > args.max_total_tokens:
            if args.fit == "drop":
                dropped += 1
                continue
            clipped += 1
            p = min(p, args.max_total_tokens - 1)
            n = max(1, min(n, args.max_total_tokens - p))
        reqs.append({"arrival_s": float(r["arrival_s"]), "prompt_tokens": p, "response_tokens": n})
        if len(reqs) == args.max_requests:
            break
    t0 = reqs[0]["arrival_s"] if reqs else 0.0
    for i, q in enumerate(reqs):
        q.update(id=i, t=(q["arrival_s"] - t0) / args.time_scale)
    return reqs, {"sample": args.sample, "rows_in_slice": len(rows), "requests": len(reqs), "dropped": dropped,
                  "clipped": clipped, "fit": args.fit, "max_total_tokens": args.max_total_tokens,
                  "time_scale": args.time_scale, "replay_span_s": round(reqs[-1]["t"], 3) if reqs else 0}


# ---------------------------------------------------------------- real engines
async def replay_engine(reqs, submit):
    """submit(req) is an async generator yielding the cumulative number of generated tokens."""
    t0 = time.perf_counter()

    async def one(q):
        await asyncio.sleep(max(0.0, q["t"] - (time.perf_counter() - t0)))
        q["arrive"] = time.perf_counter() - t0
        times = []
        async for n in submit(q):
            now = time.perf_counter() - t0
            times.extend([now] * (n - len(times)))
        q["token_times"] = times
        # Prefill takes milliseconds in these engines, so the prompt's KV is counted from the first token.
        q["kv_events"] = [(x, q["prompt_tokens"] + i + 1) for i, x in enumerate(times)]
        q["finish"] = time.perf_counter() - t0

    await asyncio.gather(*(one(q) for q in reqs))


def run_vllm(args, reqs, m):
    from vllm import AsyncLLMEngine, SamplingParams
    from vllm.inputs import TokensPrompt
    import vllm

    m["versions"]["vllm"] = vllm.__version__

    async def main_async():
        engine = AsyncLLMEngine.from_engine_args(vllm_engine_args(args))
        cc = engine.vllm_config.cache_config
        m["memory"].update(kv_granularity_tokens=cc.block_size,
                           kv_capacity_tokens=getattr(cc, "kv_cache_size_tokens", None),
                           num_gpu_blocks=getattr(cc, "num_gpu_blocks", None))

        async def submit(q):
            sp = SamplingParams(temperature=0.0, max_tokens=q["response_tokens"], ignore_eos=True)
            prompt = TokensPrompt(prompt_token_ids=bc.synthetic_prompt_ids(q["prompt_tokens"], seed=q["id"]))
            async for out in engine.generate(prompt, sp, request_id=str(q["id"])):
                yield len(out.outputs[0].token_ids)

        await replay_engine(reqs, submit)
        engine.shutdown()

    asyncio.run(main_async())
    return m["memory"]["kv_granularity_tokens"], m["memory"]["kv_capacity_tokens"]


def vllm_engine_args(args):
    from vllm import AsyncEngineArgs
    return AsyncEngineArgs(model=args.model, dtype="bfloat16", seed=0, max_model_len=args.max_total_tokens,
                           enable_prefix_caching=False, max_num_seqs=args.max_running or 256)


def sglang_kwargs(args):
    kw = dict(model_path=args.model, dtype="bfloat16", random_seed=0, context_length=args.max_total_tokens,
              disable_radix_cache=True, log_level="info")
    if args.max_running:
        kw["max_running_requests"] = args.max_running
    return kw


def run_sglang(args, reqs, m):
    import sglang as sgl

    m["versions"]["sglang"] = sgl.__version__
    engine = sgl.Engine(**sglang_kwargs(args))
    info = engine.get_server_info()
    internal = (info.get("internal_states") or [{}])[0]
    gran = info.get("page_size") or internal.get("page_size")
    cap = internal.get("max_total_num_tokens") or info.get("max_total_num_tokens")
    if gran is None:
        gran = 1
        m["notes"].append("page_size missing from get_server_info(); assumed 1 (SGLang's default)")
    if cap is None:
        m["notes"].append("max_total_num_tokens missing from get_server_info(); read it from the run log")
    m["memory"].update(kv_granularity_tokens=gran, kv_capacity_tokens=cap)

    async def submit(q):
        sp = {"temperature": 0.0, "max_new_tokens": q["response_tokens"], "ignore_eos": True}
        gen = await engine.async_generate(input_ids=bc.synthetic_prompt_ids(q["prompt_tokens"], seed=q["id"]),
                                          sampling_params=sp, stream=True)
        async for chunk in gen:
            yield chunk["meta_info"]["completion_tokens"]

    # The engine owns an event loop, and get_server_info() above already started its result handler on it; under
    # asyncio.run (a new loop) no result ever reaches the requests, which wait forever (seen 2026-11-04).
    engine.loop.run_until_complete(replay_engine(reqs, submit))
    engine.shutdown()
    return gran, cap


# ---------------------------------------------------------------- simulator
def simulate(args, reqs):
    """Step-based continuous batching: each step serves one decode token per running request that finished its
    prefill, then spends the remaining token budget on prompt chunks, first come first served. A request is
    admitted when a running slot is free and the pool can hold its whole prompt + response (no preemption).
    Admission reserves all of a request's pages at once; MPK allocates pages step by step as a sequence grows.
    The two agree whenever every request fits in one page (any request up to 4096 tokens with MPK's pages),
    which holds for every replay here (at most 512 tokens per request). Live and allocated KV in the timeline
    are always computed on demand, page by page."""
    g, pool, R, T = args.kv_granularity, args.kv_pool_tokens, args.max_running, args.step_tokens
    pending = sorted(reqs, key=lambda q: q["t"])
    waiting, running, now, reserved, step = [], [], 0.0, 0, 0
    pages = lambda tokens: math.ceil(tokens / g) * g
    too_big = [q["id"] for q in reqs if pages(q["prompt_tokens"] + q["response_tokens"]) > pool]
    if too_big:
        raise SystemExit(f"requests {too_big[:5]} can never fit a KV pool of {pool} tokens")
    while pending or waiting or running:
        while pending and pending[0]["t"] <= now:
            q = pending.pop(0)
            q.update(arrive=q["t"], prefilled=0, token_times=[], kv_events=[])
            waiting.append(q)
        while waiting and len(running) < R and reserved + pages(waiting[0]["prompt_tokens"] +
                                                                waiting[0]["response_tokens"]) <= pool:
            q = waiting.pop(0)
            reserved += pages(q["prompt_tokens"] + q["response_tokens"])
            running.append(q)
        if not running:
            if not pending:
                raise SystemExit("simulator stalled: waiting requests cannot be admitted")
            now = pending[0]["t"]
            continue
        budget, work = T, []
        for q in running:
            if q["prefilled"] == q["prompt_tokens"] and budget > 0:
                work.append((q, 0)); budget -= 1
        for q in running:
            if q["prefilled"] < q["prompt_tokens"] and budget > 0:
                c = min(budget, q["prompt_tokens"] - q["prefilled"])
                work.append((q, c)); budget -= c
        now += (args.step_ms_base + args.step_ms_per_token * (T - budget)) / 1e3
        step += 1
        for q, chunk in work:
            if chunk:
                q["prefilled"] += chunk
                if q["prefilled"] < q["prompt_tokens"]:
                    q["kv_events"].append((now, q["prefilled"]))
                    continue
            q["token_times"].append(now)  # a finished prefill emits the first token
            q["kv_events"].append((now, q["prompt_tokens"] + len(q["token_times"])))
            if len(q["token_times"]) == q["response_tokens"]:
                q["finish"] = now
                q["finish_step"] = step
                running.remove(q)
                reserved -= pages(q["prompt_tokens"] + q["response_tokens"])
    args.sim_steps = step
    return g, pool


# ---------------------------------------------------------------- outputs
def timeline(reqs, g, pool, sample_ms):
    """queued: arrived, no KV yet; active: holds KV (prefill or decode) until it finishes."""
    end = max(q["finish"] for q in reqs)
    for q in reqs:
        q["_ev_t"] = [e[0] for e in q["kv_events"]]
    rows, t = [], 0.0
    while t <= end + 1e-9:
        live = alloc = active = queued = 0
        for q in reqs:
            if q["arrive"] > t or t >= q["finish"]:
                continue
            k = bisect.bisect_right(q["_ev_t"], t)
            if k == 0:
                queued += 1
                continue
            n = q["kv_events"][k - 1][1]
            active += 1
            live += n
            alloc += math.ceil(n / g) * g if g else n
        rows.append({"t_s": round(t, 3), "active": active, "queued": queued, "live_kv_tokens": live,
                     "allocated_kv_tokens": alloc, "kv_pool_tokens": pool})
        t += sample_ms / 1e3
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--backend", choices=["vllm", "sglang", "simulate"], required=True)
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--duration-s", type=float, default=float("inf"))
    ap.add_argument("--max-requests", type=int, default=None)
    ap.add_argument("--max-total-tokens", type=int, default=512)
    ap.add_argument("--fit", choices=["drop", "clip"], default="drop")
    ap.add_argument("--time-scale", type=float, default=1.0, help="divide arrival times by this")
    ap.add_argument("--max-running", type=int, default=None)
    ap.add_argument("--sample-ms", type=float, default=50.0)
    ap.add_argument("--policy", choices=list(POLICIES), default="mpk")
    ap.add_argument("--kv-granularity", type=int, default=None)
    ap.add_argument("--kv-pool-tokens", type=int, default=None)
    ap.add_argument("--step-tokens", type=int, default=None)
    ap.add_argument("--step-ms-base", type=float, default=2.3)
    ap.add_argument("--step-ms-per-token", type=float, default=0.14)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--requests-out", required=True)
    ap.add_argument("--timeline-out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.backend == "simulate":
        preset = POLICIES[args.policy]
        for k, v in preset.items():
            if getattr(args, k) is None:
                setattr(args, k, v)
        if args.kv_pool_tokens is None:
            ap.error(f"--kv-pool-tokens is required for --policy {args.policy} (take it from that system's run)")

    reqs, workload = load_workload(args)
    if args.dry_run:  # validates the workload and the engine options without a GPU
        if args.backend == "vllm":
            vllm_engine_args(args)
        elif args.backend == "sglang":
            from sglang.srt.server_args import ServerArgs
            ServerArgs(**sglang_kwargs(args))
        print("DRY RUN ok:", workload, "| backend", args.backend)
        return
    m = {"system": args.backend if args.backend != "simulate" else f"simulate_{args.policy}", "mode": "replay",
         "model": args.model, "replay": workload,
         "memory": {"kv_bytes_per_token": int(os.environ.get("LIMO_KV_BYTES_PER_TOKEN", 0))
                    or bc.kv_bytes_per_token(args.model)},
         "versions": {}, "notes": []}
    t = time.time()
    if args.backend == "vllm":
        g, pool = run_vllm(args, reqs, m)
    elif args.backend == "sglang":
        g, pool = run_sglang(args, reqs, m)
    else:
        g, pool = simulate(args, reqs)
        m["simulator"] = {k: getattr(args, k) for k in ("policy", "kv_granularity", "kv_pool_tokens", "max_running",
                                                        "step_tokens", "step_ms_base", "step_ms_per_token",
                                                        "sim_steps")}
        m["memory"].update(kv_granularity_tokens=g, kv_capacity_tokens=pool)
    m["wall_time_s"] = round(time.time() - t, 2)

    out_rows = []
    for q in reqs:
        tt = q["token_times"]
        out_rows.append({"id": q["id"], "arrival_s": round(q["arrive"], 4), "first_token_s": round(tt[0], 4),
                         "finish_s": round(q["finish"], 4), "prompt_tokens": q["prompt_tokens"],
                         "response_tokens": q["response_tokens"], "generated_tokens": len(tt),
                         "ttft_ms": round((tt[0] - q["arrive"]) * 1e3, 3),
                         "tpot_ms": round((tt[-1] - tt[0]) / (len(tt) - 1) * 1e3, 3) if len(tt) > 1 else "",
                         "finish_step": q.get("finish_step", "")})
    tl = timeline(reqs, g, pool, args.sample_ms)
    os.makedirs(os.path.dirname(os.path.abspath(args.requests_out)), exist_ok=True)
    for path, rows in ((args.requests_out, out_rows), (args.timeline_out, tl)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    busy = [r for r in tl if r["active"]]
    pct = lambda v, p: sorted(v)[min(len(v) - 1, int(p / 100 * len(v)))]
    ttft = [r["ttft_ms"] for r in out_rows]
    tpot = [r["tpot_ms"] for r in out_rows if r["tpot_ms"] != ""]
    live = [r["live_kv_tokens"] for r in busy] or [0]
    alloc = [r["allocated_kv_tokens"] for r in busy] or [0]
    m["replay"].update(
        max_running=args.max_running or ({"vllm": 256}.get(args.backend, "engine default")),
        completed=sum(r["generated_tokens"] == r["response_tokens"] for r in out_rows),
        makespan_s=round(max(q["finish"] for q in reqs), 3),
        output_tokens_per_s=round(sum(r["generated_tokens"] for r in out_rows) / max(q["finish"] for q in reqs), 2),
        ttft_ms={"p50": pct(ttft, 50), "p95": pct(ttft, 95)},
        tpot_ms={"p50": pct(tpot, 50), "p95": pct(tpot, 95)} if tpot else {},
        live_kv_tokens={"mean": round(statistics.fmean(live), 1), "peak": max(live)},
        allocated_kv_tokens={"mean": round(statistics.fmean(alloc), 1), "peak": max(alloc)},
        kv_pool_tokens=pool,
        peak_pool_use_pct=round(100 * max(alloc) / pool, 3) if pool else None,
        mean_unused_in_allocated_pct=round(100 * (1 - statistics.fmean(live) / statistics.fmean(alloc)), 2)
        if statistics.fmean(alloc) else None)
    bc.write_json(args.metrics, m)
    print("REPLAY", {k: m["replay"][k] for k in ("requests", "completed", "makespan_s", "peak_pool_use_pct",
                                                 "mean_unused_in_allocated_pct")})


if __name__ == "__main__":
    main()
