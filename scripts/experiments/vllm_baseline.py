"""vLLM baseline under the shared protocol (baseline_common.py).

Requires: the vLLM env ($LIMO_ENV_VLLM, made by scripts/setup/create_baseline_envs.sh), 1 GPU.
Usage (normally via run_config.py):
    python vllm_baseline.py --model Qwen/Qwen3-0.6B --mode default --batch-sizes 1 8 --metrics m.json --output o.json

Modes:
  default  vLLM as shipped: CUDA graphs, KV pool = gpu_memory_utilization of the GPU minus everything else
  mpk_kv   same, but the KV pool is set to MPK's pool size (16 pages x 4096 tokens), so memory is comparable
  eager    default settings without CUDA graphs (enforce_eager), to isolate what graphs do inside vLLM
Prefix caching is off in every mode so the batch of identical prompts does not share KV.
The engine runs in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0) so torch's memory counters see it.
"""
import argparse
import logging
import os
import re
import sys
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_common as bc  # noqa: E402

MPK_KV_TOKENS = 16 * 4096
LOG_PATTERNS = {
    "model_loading_gib": r"Model loading took ([\d.]+) GiB memory",
    "available_kv_cache_gib": r"Available KV cache memory: ([\d.]+) GiB",
    "kv_cache_size_tokens": r"KV cache size: ([\d,]+) tokens",
    "max_concurrency_x": r"Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x",
    "graph_capture_s": r"Graph capturing finished in ([\d.]+) secs",
    "graph_capture_gib": r"Graph capturing finished in [\d.]+ secs, took ([\d.]+) GiB",
    "peak_activation_gib": r"([\d.]+) GiB for peak activation",
    "cudagraph_memory_gib": r"([\d.]+) GiB for CUDAGraph memory",
    "init_engine_s": r"init engine \(profile, create kv cache, warmup model\) took ([\d.]+) s",
}


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def main():
    ap = argparse.ArgumentParser()
    bc.add_argparse_protocol(ap)
    ap.add_argument("--mode", choices=["default", "mpk_kv", "eager"], required=True)
    ap.add_argument("--max-model-len", type=int, default=512)
    args = ap.parse_args()

    ids = bc.prompt_token_ids(args.model)
    kv_per_tok = bc.kv_bytes_per_token(args.model)
    engine_kw = dict(model=args.model, dtype="bfloat16", seed=0, max_model_len=args.max_model_len,
                     enable_prefix_caching=False, max_num_seqs=max(args.batch_sizes),
                     enforce_eager=(args.mode == "eager"))
    if args.mode == "mpk_kv":
        engine_kw["kv_cache_memory_bytes"] = kv_per_tok * MPK_KV_TOKENS
    if args.dry_run:
        from vllm.engine.arg_utils import EngineArgs
        EngineArgs(**engine_kw)  # validates every option name and value without a GPU
        print("DRY RUN ok:", engine_kw, "prompt tokens", len(ids))
        return

    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    cap = Capture()
    logging.getLogger("vllm").addHandler(cap)
    m = bc.empty_metrics("vllm", args.mode, args.model, args)
    m["protocol"]["prompt_tokens"] = len(ids)
    m["versions"] = {"vllm": vllm.__version__, "torch": torch.__version__}

    t = time.time()
    llm = LLM(**engine_kw)
    m["startup"]["engine_init_s"] = round(time.time() - t, 2)
    cc = llm.llm_engine.vllm_config.cache_config
    m["memory"].update(
        kv_bytes_per_token=kv_per_tok, kv_granularity_tokens=cc.block_size,
        gpu_memory_utilization=cc.gpu_memory_utilization, num_gpu_blocks=getattr(cc, "num_gpu_blocks", None),
        kv_capacity_tokens=getattr(cc, "kv_cache_size_tokens", None),
        max_concurrency_x=getattr(cc, "kv_cache_max_concurrency", None),
        weights_bytes_checkpoint=bc.weight_bytes(args.model))
    if m["memory"]["kv_capacity_tokens"]:
        m["memory"]["kv_pool_gib"] = bc.gib(m["memory"]["kv_capacity_tokens"] * kv_per_tok)

    prompt = TokensPrompt(prompt_token_ids=ids)

    def run(batch, n_new):
        sp = SamplingParams(temperature=0.0, max_tokens=n_new, ignore_eos=True)
        t0 = time.perf_counter()
        outs = llm.generate([prompt] * batch, sp, use_tqdm=False)
        return (time.perf_counter() - t0) * 1e3, list(outs[0].outputs[0].token_ids)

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

    free, total = torch.cuda.mem_get_info()
    m["memory"].update(torch_allocated_gib=bc.gib(torch.cuda.memory_allocated()),
                       torch_peak_allocated_gib=bc.gib(torch.cuda.max_memory_allocated()),
                       torch_reserved_gib=bc.gib(torch.cuda.memory_reserved()),
                       device_used_gib=bc.gib(total - free), nvidia_smi_used_gib=bc.gpu_used_gib(),
                       device_total_gib=bc.gib(total))
    text = "\n".join(cap.lines)
    for key, pat in LOG_PATTERNS.items():
        hit = re.findall(pat, text)
        if hit:
            m["memory" if "gib" in key or "tokens" in key or key.endswith("_x") else "startup"][f"log_{key}"] = \
                float(hit[-1].replace(",", ""))
    bc.write_json(args.metrics, m)
    bc.write_json(args.output, {"prompt_token_ids": ids, "token_ids": tokens})
    print("METRICS", {b: v["tpot_ms"]["median"] for b, v in m["latency"].items()}, "ms/token")


if __name__ == "__main__":
    main()
