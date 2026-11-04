"""SGLang baseline under the shared protocol (baseline_common.py).

Requires: the SGLang env ($LIMO_ENV_SGLANG, made by scripts/setup/create_baseline_envs.sh), 1 GPU.
Usage (normally via run_config.py):
    python sglang_baseline.py --model Qwen/Qwen3-0.6B --mode default --batch-sizes 1 8 --metrics m.json --output o.json

Modes:
  default  SGLang as shipped: CUDA graphs, KV pool sized from mem_fraction_static (chosen automatically)
  mpk_kv   same, but the KV pool is capped at MPK's 65,536 tokens (max_total_tokens)
  eager    default settings without CUDA graphs (disable_cuda_graph)
The radix (prefix) cache is off in every mode so the batch of identical prompts does not share KV.
SGLang runs its scheduler in a child process, so memory comes from the engine's own report
(get_server_info), nvidia-smi, and the "Load weight end" / "KV Cache is allocated" log lines that
scripts/analysis/compare_baselines.py reads from the run log.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_common as bc  # noqa: E402

MPK_KV_TOKENS = 16 * 4096


def main():
    ap = argparse.ArgumentParser()
    bc.add_argparse_protocol(ap)
    ap.add_argument("--mode", choices=["default", "mpk_kv", "eager"], required=True)
    ap.add_argument("--context-length", type=int, default=512)
    args = ap.parse_args()

    ids = bc.prompt_token_ids(args.model)
    engine_kw = dict(model_path=args.model, dtype="bfloat16", random_seed=0, context_length=args.context_length,
                     disable_radix_cache=True, max_running_requests=max(args.batch_sizes),
                     cuda_graph_max_bs_decode=max(args.batch_sizes), log_level="info",
                     disable_cuda_graph=(args.mode == "eager"))
    if args.mode == "mpk_kv":
        engine_kw["max_total_tokens"] = MPK_KV_TOKENS
    if args.dry_run:
        from sglang.srt.server_args import ServerArgs
        ServerArgs(**engine_kw)  # validates every option name and value without a GPU
        print("DRY RUN ok:", engine_kw, "prompt tokens", len(ids))
        return

    import sglang as sgl
    import torch

    m = bc.empty_metrics("sglang", args.mode, args.model, args)
    m["protocol"]["prompt_tokens"] = len(ids)
    m["versions"] = {"sglang": sgl.__version__, "torch": torch.__version__}
    t = time.time()
    engine = sgl.Engine(**engine_kw)
    m["startup"]["engine_init_s"] = round(time.time() - t, 2)
    info = engine.get_server_info()
    m["server_info"] = json.loads(json.dumps(info, default=str))
    kv_per_tok = bc.kv_bytes_per_token(args.model)
    internal = (info.get("internal_states") or [{}])[0] if isinstance(info, dict) else {}
    cap = internal.get("max_total_num_tokens") or info.get("max_total_num_tokens")
    if not (info.get("page_size") or internal.get("page_size")):
        m["notes"].append("page_size missing from get_server_info(); assumed 1 (SGLang's default)")
    if cap is None:
        m["notes"].append("max_total_num_tokens missing from get_server_info(); compare_baselines.py reads it "
                          "from the run log")
    m["memory"].update(
        kv_bytes_per_token=kv_per_tok, kv_capacity_tokens=cap,
        kv_pool_gib=bc.gib(cap * kv_per_tok) if cap else None,
        kv_granularity_tokens=info.get("page_size") or internal.get("page_size") or 1,
        mem_fraction_static=info.get("mem_fraction_static"),
        engine_memory_usage=internal.get("memory_usage"),
        weights_bytes_checkpoint=bc.weight_bytes(args.model))

    def run(batch, n_new):
        sp = {"temperature": 0.0, "max_new_tokens": n_new, "ignore_eos": True}
        t0 = time.perf_counter()
        outs = engine.generate(input_ids=[list(ids) for _ in range(batch)], sampling_params=sp)
        out0 = outs[0] if isinstance(outs, list) else outs
        return (time.perf_counter() - t0) * 1e3, out0.get("output_ids")

    tokens = None
    for b in args.batch_sizes:
        run(b, args.gen_tokens)                      # warm-up for this batch size
        ttft = [run(b, 1)[0] for _ in range(args.repeats)]
        e2e = []
        for _ in range(args.repeats):
            ms, toks = run(b, args.gen_tokens)
            e2e.append(ms)
            tokens = toks if b == 1 else tokens
        tt, ee = bc.summarize(ttft)["median"], bc.summarize(e2e)["median"]
        m["latency"][str(b)] = {"ttft_ms": bc.summarize(ttft), "e2e_ms": bc.summarize(e2e),
                                "tpot_ms": {"median": round((ee - tt) / (args.gen_tokens - 1), 3)},
                                "throughput_tok_s": round(b * args.gen_tokens / (ee / 1e3), 2)}
    m["notes"].append("TTFT is the time of a 1-token request; TPOT = (e2e - TTFT) / (gen_tokens - 1), medians")
    m["memory"]["nvidia_smi_used_gib"] = bc.gpu_used_gib()
    engine.shutdown()
    bc.write_json(args.metrics, m)
    bc.write_json(args.output, {"prompt_token_ids": ids, "token_ids": tokens})
    print("METRICS", {b: v["tpot_ms"]["median"] for b, v in m["latency"].items()}, "ms/token")


if __name__ == "__main__":
    main()
