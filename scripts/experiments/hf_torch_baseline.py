"""PyTorch ladder baseline: HuggingFace Qwen3 with a fixed-size (static) KV cache, in one of four modes.

Requires: env from scripts/setup/env.sh (torch 2.8, transformers 4.57), 1 GPU (or --device cpu --dry-run).
Usage (normally via run_config.py):
    python hf_torch_baseline.py --model Qwen/Qwen3-0.6B --mode eager --metrics m.json --output o.json

Modes, each adding one technique, so their differences isolate it:
  eager             plain PyTorch, one kernel launch per operation
  fusion            torch.compile, default Inductor mode: fused kernels, no CUDA graph
  cudagraph         torch.compile(backend="cudagraphs"): CUDA graph replay of unfused kernels (weights as
                    static inputs: dynamo does not inline nn.Modules in this mode, see main())
  fusion_cudagraph  torch.compile(mode="reduce-overhead"): fused kernels replayed as CUDA graphs
All modes use the same model code, the same static cache of --max-cache-len tokens, and logits for the
last position only. Batch size 1 only: batching is compared between MPK, vLLM and SGLang.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_common as bc  # noqa: E402

COMPILE = {
    "eager": None,
    "fusion": dict(fullgraph=True, dynamic=False),
    "cudagraph": dict(backend="cudagraphs", fullgraph=True, dynamic=False),
    "fusion_cudagraph": dict(mode="reduce-overhead", fullgraph=True, dynamic=False),
}


LAUNCH_CALLS = ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx")


def profile_decode(call, prompt, prompt_pos, dec_pos, cache, steps, sync, tpot_ms):
    """Profiles `steps` decode steps after a fresh prefill. Per generated token: GPU operations (kernels, copies,
    memsets), host kernel-launch calls, CUDA graph launches, GPU time, and GPU time as a share of the measured
    time per output token (gpu_busy_pct; the rest is the GPU waiting for the host)."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    cache.reset()
    tok = call(prompt, prompt_pos)
    sync()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for i in range(1, steps + 1):
            tok = call(tok, dec_pos[i - 1:i])
        sync()
    ops = gpu_us = launches = graphs = 0
    for a in prof.key_averages():
        if a.device_type == DeviceType.CUDA:
            ops += a.count
            gpu_us += a.self_device_time_total
        elif a.key == "cudaGraphLaunch":
            graphs += a.count
        elif a.key in LAUNCH_CALLS:
            launches += a.count
    gpu_ms = gpu_us / 1e3 / steps
    return {"decode_steps": steps, "gpu_ops_per_token": round(ops / steps, 1),
            "kernel_launch_calls_per_token": round(launches / steps, 1),
            "graph_launches_per_token": round(graphs / steps, 2), "gpu_ms_per_token": round(gpu_ms, 3),
            "tpot_ms": tpot_ms, "gpu_busy_pct": round(100 * gpu_ms / tpot_ms, 1)}


def main():
    ap = argparse.ArgumentParser()
    bc.add_argparse_protocol(ap)
    ap.add_argument("--mode", choices=list(COMPILE), required=True)
    ap.add_argument("--max-cache-len", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--profile-steps", type=int, default=0,
                    help="after the timed repeats, profile this many decode steps (GPU work and launches per token)")
    args = ap.parse_args()
    if args.batch_sizes != [1]:
        ap.error("the PyTorch ladder measures batch size 1 only")
    cuda = args.device == "cuda"
    # Inference only: with gradients on, the static KV cache (written in place by tensors that require grad)
    # would keep every step's autograd history alive and fill the GPU within a few hundred tokens.
    torch.set_grad_enabled(False)
    from transformers import AutoModelForCausalLM, StaticCache
    import transformers

    if args.dry_run:  # validates imports, options and the prompt without loading the model on a GPU
        ids = bc.prompt_token_ids(args.model)
        print("DRY RUN ok:", {"mode": args.mode, "compile": COMPILE[args.mode], "max_cache_len": args.max_cache_len,
                              "torch": torch.__version__, "transformers": transformers.__version__},
              "prompt tokens", len(ids), "kv bytes/token", bc.kv_bytes_per_token(args.model))
        return

    m = bc.empty_metrics("pytorch", args.mode, args.model, args)
    m["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__}
    ids = bc.prompt_token_ids(args.model)
    m["protocol"]["prompt_tokens"] = len(ids)
    sync = torch.cuda.synchronize if cuda else (lambda: None)

    t = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=args.device).eval()
    m["startup"]["load_s"] = round(time.time() - t, 2)
    if cuda:
        m["memory"]["after_load_allocated_gib"] = bc.gib(torch.cuda.memory_allocated())
    m["memory"]["weights_gib"] = bc.gib(sum(p.numel() * p.element_size() for p in model.parameters()))

    cache = StaticCache(config=model.config, max_cache_len=args.max_cache_len)
    # Allocate the cache now, outside torch.compile: created lazily inside the first compiled call, it would be a
    # CUDA graph output that the next replay overwrites (transformers 4.57 notes reduce-overhead fails that way).
    cache.early_initialization(batch_size=1, num_heads=model.config.num_key_value_heads,
                               head_dim=model.config.head_dim, dtype=torch.bfloat16, device=args.device)
    kv_per_tok = bc.kv_bytes_per_token(args.model)
    m["memory"].update(kv_bytes_per_token=kv_per_tok, kv_capacity_tokens=args.max_cache_len,
                       kv_granularity_tokens=args.max_cache_len,  # one contiguous block per request
                       kv_pool_gib=bc.gib(kv_per_tok * args.max_cache_len))

    def forward(input_ids, cache_position):
        out = model(input_ids=input_ids, past_key_values=cache, cache_position=cache_position,
                    use_cache=True, logits_to_keep=1)
        return out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    if args.mode == "cudagraph":
        # The cudagraphs backend treats only the inputs that AOT autograd lifts as static. With dynamo inlining
        # nn.Modules (the default), the weights are ordinary graph inputs, so every replay would copy all of them
        # into the graph's buffers: twice the weight memory and a weight copy per token (measured 2026-11-04).
        # Not inlining makes them lifted, static inputs, as in mode fusion_cudagraph.
        torch._dynamo.config.inline_inbuilt_nn_modules = False
        m["notes"].append("cudagraph: torch._dynamo.config.inline_inbuilt_nn_modules = False, so the weights are "
                          "static graph inputs rather than copied in on every replay")
    step = forward if COMPILE[args.mode] is None else torch.compile(forward, **COMPILE[args.mode])
    graphs = args.mode in ("cudagraph", "fusion_cudagraph")
    prompt = torch.tensor([ids], device=args.device)
    prompt_pos = torch.arange(len(ids), device=args.device)
    dec_pos = torch.arange(len(ids), len(ids) + args.gen_tokens, device=args.device)

    def call(*a):
        if graphs:
            torch.compiler.cudagraph_mark_step_begin()
        return step(*a).clone()  # graph outputs are overwritten by the next replay

    def generate(n_new):
        cache.reset()
        sync(); t0 = time.perf_counter()
        tok = call(prompt, prompt_pos)
        sync(); t1 = time.perf_counter()
        out = [tok]
        for i in range(1, n_new):
            tok = call(tok, dec_pos[i - 1:i])
            out.append(tok)
        sync(); t2 = time.perf_counter()
        return (t1 - t0) * 1e3, (t2 - t0) * 1e3, torch.cat(out, dim=1)[0].tolist()

    if cuda:
        torch.cuda.synchronize()
        reserved0 = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
    t = time.time()
    generate(min(args.gen_tokens, 3))       # warm-up: compiles / captures both shapes
    generate(args.gen_tokens)
    m["startup"]["compile_and_warmup_s"] = round(time.time() - t, 2)
    if cuda:
        m["memory"]["warmup_reserved_growth_gib"] = bc.gib(torch.cuda.memory_reserved() - reserved0)
        # Peak reserve while compiling and capturing; the growth above can be negative when the allocator
        # releases cached blocks during compilation.
        m["memory"]["warmup_peak_reserved_growth_gib"] = bc.gib(torch.cuda.max_memory_reserved() - reserved0)
        torch.cuda.reset_peak_memory_stats()

    ttft, e2e, tokens = [], [], None
    for _ in range(args.repeats):
        a, b, tokens = generate(args.gen_tokens)
        ttft.append(a); e2e.append(b)
    tpot = [(b - a) / (args.gen_tokens - 1) for a, b in zip(ttft, e2e)]
    m["latency"]["1"] = {"ttft_ms": bc.summarize(ttft), "e2e_ms": bc.summarize(e2e), "tpot_ms": bc.summarize(tpot),
                         "throughput_tok_s": round(args.gen_tokens / (bc.summarize(e2e)["median"] / 1e3), 2)}
    if cuda:
        free, total = torch.cuda.mem_get_info()
        alloc_peak = torch.cuda.max_memory_allocated()
        m["memory"].update(
            torch_allocated_gib=bc.gib(torch.cuda.memory_allocated()), torch_peak_allocated_gib=bc.gib(alloc_peak),
            torch_reserved_gib=bc.gib(torch.cuda.memory_reserved()),
            activation_peak_gib=bc.gib(alloc_peak - torch.cuda.memory_allocated()),
            device_used_gib=bc.gib(total - free), nvidia_smi_used_gib=bc.gpu_used_gib(), device_total_gib=bc.gib(total))
        if graphs:
            m["notes"].append("CUDA graph private pools are inside torch_reserved; warmup_reserved_growth_gib "
                              "is the reserve added while compiling and capturing")
    if args.profile_steps and cuda:
        m["profile"] = profile_decode(call, prompt, prompt_pos, dec_pos, cache, args.profile_steps, sync,
                                      m["latency"]["1"]["tpot_ms"]["median"])
    bc.write_json(args.metrics, m)
    bc.write_json(args.output, {"prompt_token_ids": ids, "token_ids": tokens})
    print("METRICS", m["latency"]["1"]["tpot_ms"]["median"], "ms/token")


if __name__ == "__main__":
    main()
