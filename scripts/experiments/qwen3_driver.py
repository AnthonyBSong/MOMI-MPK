# Limo run driver: copy of mirage demo/qwen3/demo.py at upstream mpk 4d09bba (2026-11-02).
# Requires: env from scripts/setup/env.sh (MIRAGE_HOME set), 1 GPU. Run via scripts/experiments/run_config.py.
# Differences from upstream (keep this list complete; everything else is byte-identical):
#   - sys.path gets $MIRAGE_HOME/demo/qwen3 so `from models...` resolves from any working directory.
#   - --profiler-entries N sizes the profiler buffer. Upstream hard-codes 3000 * 128 entries, which holds about
#     20 steps; the GPU-side profiler has no bounds check. MPK's profiling mode currently stops after the first
#     step, so the default is enough today; the option matters once profiling covers decoding.
#   - --prompt-lengths L1,L2,... gives each request its own synthetic prompt of that many tokens
#     (baseline_common.synthetic_prompt_ids, seed = request index) instead of the demo prompt for all.
#   - --kv-event-log PATH attaches MPK's KVEventLog (mirage/mpk/kv_planner.py) before compilation and, after
#     the run, writes every KV page event (alloc, free, step boundary, move) to PATH as CSV plus a summary.
#   - On the A100 (compute capability 8.0) the paged attention task's parameters are rearranged into the fixed
#     10-entry form that MPK's A100 code generator reads (src/kernel/task_register.cc,
#     register_paged_attention_task: group_id at index 8, page_stride_rows at 9). persistent_kernel.py emits the
#     variable-length form of the Hopper and Blackwell generators (rotary_dim at 8, qk-norm eps bits at 9,
#     group_id at 12, page_stride_rows at 13). K and V pages alternate in one pool, so page_stride_rows is
#     8192 rows (two 4096-row pages) and the full 14-entry list is sent; the A100 generator took the rotary
#     dimension (0) as group_id and the bits of 1e-6 (897988541) as the page stride. Page 0 was still addressed
#     correctly, every later page out of bounds, so any batch of more than one request crashed with an illegal
#     memory access (2026-11-04). --no-ampere-attention-fix turns this off.
#   - With more than one request, --save-tokens also writes token_ids_per_request (each request's first
#     generated tokens) so batched outputs can be compared with batch 1.
#   - --dump-output-layer PATH allocates the output layer's input (rmsnorm_out), its scores (argmax_in) and the
#     per-task maxima (argmax_part_value, argmax_part_index) as torch tensors attached to MPK instead of MPK's own
#     buffers, and after the run saves them with torch.save, so the last step's output layer can be checked
#     (scripts/analysis/check_output_layer_dump.py). It also saves which rows of MPK's padded copy of the
#     output-layer weights differ from the model's after the run, and the first 64 rows of each task's weights.
#     Off by default.
#   Week 2 (Anthony Song), all off by default; the fork flags need mirage at the team fork's `limo` branch:
#   - --num-requests N decouples the number of requests (rows of `tokens`) from the batch slots
#     (--max-num-batched-requests); MPK's offline scheduler admits the extra rows FIFO as slots free up.
#   - --requests CSV takes per-request prompt and response lengths from a BurstGPT sample
#     (data/burstgpt/qwen/*.csv: qwen_prompt_tokens, qwen_response_tokens; requests that do not fit in
#     --max-seq-length are dropped, --requests-limit keeps the first K) and --response-lengths L1,... gives them
#     by hand. Response lengths become the fork's `request_max_lengths` meta tensor (prompt + response), so each
#     request stops at its own length; combine with --ignore-eos. Arrival times are not replayed (offline mode).
#   - --profile-all-steps profiles every step instead of only the first (-DMPK_PROFILE_ALL_STEPS), with the
#     scheduler on its own profiler tracks (-DMPK_PROFILER_SCHED_SLOTS) and a bounded buffer
#     (-DTB_PROFILER_MAX_ENTRIES=--profiler-entries); --task-id-log also stores each worker entry's task id
#     (-DMPK_TASK_ID_LOG), doubling the buffer. MPK's own CSV/Perfetto export is skipped in this mode (it does
#     not know the layout and is slow at this size); --profiler-out saves the buffer plus its layout for
#     limo/trace.py.
#   - --memory-log PATH writes GPU memory (cudaMemGetInfo and the torch allocator) at each phase: start, model
#     loaded, graph built (weights attached and reordered), kernel initialised (MPK's own cudaMallocs), after run.
#   - --emit-only writes the task graph, generated CUDA and the nvcc command (with -arch=sm_80, so it also builds
#     on a login node) to --output-dir and exits before nvcc; --prebuilt-kernel DIR then loads the launcher built
#     from that command with MPK's load_mpk_kernel instead of compiling. Used by scripts/experiments/session.sh to
#     run all nvcc builds in parallel instead of one per run on an idle GPU.
#   - --release-original-weights releases original QKV and gate/up projection (Sophie)
#     parameters after MPK initialization, once shuffled copies are ready.
#     Intended for one-time MPK initialization followed by inference.
#     The original PyTorch model cannot run forward passes afterward.
#     PyTorch expandable_segments:True can reduce allocator fragmentation.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.environ["MIRAGE_HOME"], "demo", "qwen3"))
from models.modeling_qwen3 import Qwen3ForCausalLM, plan_qwen3_kv_cache
from transformers import AutoTokenizer, AutoConfig
from safetensors.torch import load_model
import torch
import torch.distributed as dist
import argparse
import os, json
import gc

from models.qwen3_shard_loader import Qwen3ShardLoader
from mirage.mpk.base_dynamic_shard_loader import ShardType
from mirage.mpk.models.utils import grid_for_splitk_linear_layer
from mirage.mpk.kv_planner import resolve_pool_size


mapping = {
    "embed_tokens": {"name": "embed", "shard_type": [(ShardType.NONE,)]},
    "input_layernorm": {"name": "attn_norm", "shard_type": [(ShardType.NONE,)]},
    "q_proj" : {"name": "wq", "shard_type": [(ShardType.COL_PARALLEL,)]},
	"q_norm" : {"name": "wq", "shard_type": [(ShardType.NONE,)]}, 
    "k_proj": {"name": "wk", "shard_type": [(ShardType.COL_PARALLEL,)]},
    "k_norm": {"name": "wk", "shard_type": [(ShardType.NONE,)]},
    "v_proj": {"name": "wv", "shard_type": [(ShardType.COL_PARALLEL,)]},
	"o_proj" : {"name": "wo", "shard_type": [(ShardType.ROW_PARALLEL)]},
    "post_attention_layernorm": {"name": "post_norm", "shard_type": [(ShardType.NONE)]}, 
	"gate": {"name": "gate", "shard_type": [(ShardType.NONE)]}, # router gate
	"gate_proj": {"name": "w1", "shard_type": [(ShardType.COL_PARALLEL)]}, 
	"down_proj": {"name": "w2", "shard_type": [(ShardType.ROW_PARALLEL)]}, 
	"up_proj": {"name": "w3", "shard_type": [(ShardType.COL_PARALLEL)]}, 
    "norm": {"name": "norm", "shard_type": [(ShardType.NONE)]},
    "lm_head": {"name": "head", "shard_type": [(ShardType.NONE)]}
}

DEFAULT_SAVE_DIR = os.path.join("outputs", "qwen3")
MAX_SAVE_TOKENS = 100

# print limitation
# torch.set_printoptions(threshold=2000)

def grid_for_rmsnorm_linear_layer(size: int, use_cutlass_kernel: bool = True):
    # 96 and 64 are enough to cover all Qwen3 model? Please update the method
    # if you meet any incompatibility.
    if size % 64 == 0 and not use_cutlass_kernel:
        # TODO(Wenqin): If we set OUTPUT_SIZE too much for PTX linear kernel,
        # there is some regression.
        return size // 64
    if size / 96 > 400:
        # TODO: An add-hoc workaround for linear kernel, both MPK ptx and
        # cutlass version will output unexpected result (not same output for
        # same prompt) if the OUTPUT_SIZE is too big, try to figure it out.
        assert size % 256 == 0, "FATAL: Linear layer size not supported, it's {size}."
        return size // 256
    if size % 96 == 0:
        return 96
    elif size % 64 == 0:
        return 64

def release_original_projection_weights(mpk, model):
    """Release QKV and gate/up originals after MPK initialization.

    Intended only for a single MPK initialization followed by inference.
    The original Hugging Face model cannot be used for forward passes
    or weight-based validation afterward.
    """
    candidates = []

    for i, layer in enumerate(model.model.layers):
        modules = {
            f"layer_{i}_q_proj": layer.self_attn.q_proj,
            f"layer_{i}_k_proj": layer.self_attn.k_proj,
            f"layer_{i}_v_proj": layer.self_attn.v_proj,
            f"layer_{i}_gate_proj": layer.mlp.gate_proj,
            f"layer_{i}_up_proj": layer.mlp.up_proj,
        }

        for name, module in modules.items():
            if name not in mpk._model_tensors:
                raise RuntimeError(f"Missing MPK weight: {name}")

            if mpk._model_tensors[name] is not module.weight:
                raise RuntimeError(f"Unexpected weight reference: {name}")

            candidates.append((name, module))

    target_ids = {id(module.weight) for _, module in candidates}
    target_names = {name for name, _ in candidates}

    # Ensure no unrelated MPK input shares one of these tensor objects.
    for name, tensor in mpk._model_tensors.items():
        if name not in target_names and id(tensor) in target_ids:
            raise RuntimeError(f"Shared weight must be retained: {name}")

    total_bytes = sum(
        module.weight.numel() * module.weight.element_size()
        for _, module in candidates
    )

    # Remove model references to the original CUDA allocations.
    for name, module in candidates:
        old_weight = module.weight

        module.weight = torch.nn.Parameter(
            torch.empty(0, device="meta", dtype=old_weight.dtype),
            requires_grad=False,
        )

        del mpk._model_tensors[name]

    # Remove MPK's references to the original tensors.
    mpk._torch_tensor_refs[:] = [
        tensor
        for tensor in mpk._torch_tensor_refs
        if id(tensor) not in target_ids
    ]

    del old_weight
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    print(
        f"[weight_release] Released {len(candidates)} original "
        f"projection parameters, representing "
        f"{total_bytes / 2**20:.2f} MiB of tensor storage"
    )
    
# Return the largest factor of m that is less than or equal to n
# This is used to determine the grid size
def max_factor_leq_n(m: int, n: int) -> int:
    max_factor = 1
    i = 1
    while i * i <= m:
        if m % i == 0:
            if i <= n:
                max_factor = max(max_factor, i)
            if m // i <= n:
                max_factor = max(max_factor, m // i)
        i += 1
    return max_factor

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-mirage", action="store_true", help="Use Mirage kernels")
    parser.add_argument("--max-num-batched-tokens", default=8, type=int, help="Max number of tokens in a batch")
    parser.add_argument("--max-num-batched-requests", default=1, type=int, help="Max number of requests in a batch")
    parser.add_argument("--page-size", default=4096, type=int, help="Tokens per page")
    parser.add_argument("--kv-budget", type=str, default=None,
                        help="Memory budget for KV cache as a size('24GiB'). Exclusive with --max-num-pages")
    parser.add_argument("--max-num-pages", default=16, type=int, help="Max num pages. Exclusive with --kv-budget")
    parser.add_argument(
        "--auto-size-kv-pool",
        action="store_true",
        help="Automatically size the KV pool from request lengths and concurrency",
    )
    parser.add_argument(
        "--kv-headroom-pages",
        type=int,
        default=0,
        help="Additional KV pages to allocate in auto-size mode",
    )
    parser.add_argument("--output-dir", help="Output files directory")
    parser.add_argument("--trace-name", default="", help="Perfetto trace output name")
    parser.add_argument(
        "--profiling", action="store_true", help="Use Profiler to generate trace"
    )
    # lookahead or promptlookup
    parser.add_argument(
        "--spec-decode",
        default=None,
        choices=["promptlookup", "lookahead"],
        help="Enable speculative decoding with 'lookahead' or 'promptlookup' mode.",
    )
    parser.add_argument(
        "--ngram-size",
        default=3,
        type=int,
        help="Ngram size for lookahead spec decode",
    )
    parser.add_argument(
        "--max-seq-length",
        default=512,
        type=int,
        help="Max sequence length for lookahead spec decode",
    )
    parser.add_argument(
        "--spec-length",
        default=3,
        type=int,
        help="Spec length for lookahead spec decode",
    )

    parser.add_argument("--model-path", type=str, default=None, help="Path to a local model (necessary for multi-GPU demo)")
    parser.add_argument(
        "--model", type=str, default='Qwen/Qwen3-8B', help="Model path on hugging face"
    )
    parser.add_argument(
        "--no-use-cutlass-kernel",
        action="store_false",
        dest="use_cutlass_kernel",
        default=True,
        help="Not use the cutlass version kernel.",
    )
    parser.add_argument("--ignore-eos", action="store_true", help="Ignore eos token during generation")

    # -------- Args for CI tests ----------
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Decode cap for CI determinism")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--do-sample", dest="do_sample", action="store_true", help="Enable sampling (default off)")
    parser.add_argument("--top_k", type=int, default=0, help="Keep only the top_k logits when sampling (0 disables)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for sampling")
    parser.add_argument(
        "--sampling-topk-max",
        type=int,
        default=32,
        help=(
            "Candidates kept per vocabulary chunk when sampling. Upper bound "
            "on --top_k and on the nucleus size that can be served exactly."
        ),
    )
    parser.add_argument(
        "--save-tokens",
        nargs="?",
        const="auto",
        default=None,
        help=(
            "Optionally dump first N generated token_ids, text, and latency to JSON. "
            "If path omitted, saves to outputs/qwen3/{torch_output.json|mpk_output.json}."
        ),
    )
    parser.add_argument("--prompt",
        type=str,
        default="Give me a short introduction to large language model.",
        help="Custom prompt text to generate from.",
    )

    parser.add_argument("--split-kv-cache", action="store_true", help="Use split-kv cache")
    parser.add_argument("--prompt-lengths", default=None,
                        help="Limo: comma-separated synthetic prompt length per request")
    parser.add_argument("--kv-event-log", default=None, help="Limo: write MPK's KV page events to this CSV")
    parser.add_argument("--no-ampere-attention-fix", action="store_true",
                        help="Limo: keep MPK's A100 attention parameter layout as is (crashes above batch 1)")
    parser.add_argument("--dump-output-layer", default=None,
                        help="Limo: save the last step's output-layer input, scores and per-task maxima to this file")
    parser.add_argument("--profiler-entries", type=int, default=3000 * 128,
                        help="Limo: profiler buffer entries (uint64); upstream default 3000*128")
    parser.add_argument("--num-requests", type=int, default=None,
                        help="Limo: number of requests (default: --max-num-batched-requests)")
    parser.add_argument("--requests", default=None, help="Limo: BurstGPT sample CSV with per-request lengths")
    parser.add_argument("--requests-limit", type=int, default=None, help="Limo: keep the first K requests")
    parser.add_argument("--response-lengths", default=None,
                        help="Limo: comma-separated output tokens per request (fork: request_max_lengths)")
    parser.add_argument("--profile-all-steps", action="store_true", help="Limo: profile every step (fork)")
    parser.add_argument("--task-id-log", action="store_true", help="Limo: log task ids with profiler entries (fork)")
    parser.add_argument("--profiler-out", default=None, help="Limo: torch.save the profiler buffer and layout here")
    parser.add_argument("--memory-log", default=None, help="Limo: write GPU memory per phase (JSON) here")
    parser.add_argument("--emit-only", action="store_true",
                        help="Limo: write task graph, CUDA code and nvcc command to --output-dir, then exit")
    parser.add_argument("--prebuilt-kernel", default=None,
                        help="Limo: load the launcher built from --emit-only output in this directory")
    parser.add_argument(
        "--release-original-weights",
        action="store_true",
        help="Release original QKV and gate/up weights after MPK initialization",
    )
    args = parser.parse_args()
    if args.do_sample and args.temperature <= 0.0:
        parser.error("--do-sample needs --temperature > 0 "
                     "(temperature 0 is greedy decoding, i.e. no --do-sample)")
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        world_size = comm.Get_size()
        rank = comm.Get_rank()
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "12355"
    except ImportError:
        world_size = 1
        rank = 0

    if args.save_tokens:
        if args.save_tokens == "auto":
            filename = "mpk_output.json" if args.use_mirage else "torch_output.json"
            save_path = os.path.join(DEFAULT_SAVE_DIR, filename)
        else:
            save_path = args.save_tokens
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
    else:
        save_path = None

    if world_size > 1:
        dist.init_process_group(backend="nccl", init_method="env://")
    global print
    if rank != 0:
        print = lambda *_, **__: None

    print("Input arguments:", args)
    print(f"world_size({world_size}) rank({rank})")

    # Limo: per-phase GPU memory (see the header).
    _mem_phases = []

    def _mem_phase(name):
        if not args.memory_log:
            return
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        _mem_phases.append({"phase": name, "used_gib": (total - free) / 2**30, "total_gib": total / 2**30,
                            "torch_allocated_gib": torch.cuda.memory_allocated() / 2**30,
                            "torch_reserved_gib": torch.cuda.memory_reserved() / 2**30,
                            "torch_max_allocated_gib": torch.cuda.max_memory_allocated() / 2**30})
        with open(args.memory_log, "w") as f:
            json.dump({"phases": _mem_phases, "note": "used = cudaMemGetInfo total - free (whole GPU); "
                       "used - torch_reserved = CUDA context + MPK's own cudaMalloc buffers + other processes"},
                      f, indent=1)

    # Limo: per-request lengths (see the header).
    _req_prompt, _req_resp = None, None
    if args.requests:
        import csv as _csv
        if not _os.path.isabs(args.requests):  # relative to the Limo root (runs start in their own folder)
            args.requests = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", args.requests)
        with open(args.requests) as f:
            _rows = [(int(r["qwen_prompt_tokens"]), int(r["qwen_response_tokens"])) for r in _csv.DictReader(f)]
        _n_all = len(_rows)
        _rows = [(p_, r_) for p_, r_ in _rows if p_ >= 1 and r_ >= 1 and p_ + r_ <= args.max_seq_length]
        if args.requests_limit:
            _rows = _rows[:args.requests_limit]
        assert _rows, "no request of --requests fits in --max-seq-length"
        _req_prompt, _req_resp = [p_ for p_, _ in _rows], [r_ for _, r_ in _rows]
        print(f"Limo: {len(_rows)} of {_n_all} requests from {args.requests} "
              f"(fit in {args.max_seq_length} tokens; limit {args.requests_limit})")
    else:
        if args.prompt_lengths:
            _req_prompt = [int(x) for x in args.prompt_lengths.split(",")]
        if args.response_lengths:
            _req_resp = [int(x) for x in args.response_lengths.split(",")]
    if _req_prompt is not None and args.num_requests is None:
        args.num_requests = len(_req_prompt)
    _mem_phase("start")
    model_name = args.model
    torch.set_default_dtype(torch.bfloat16)

    torch.cuda.set_device(rank)

    kv_plan = plan_qwen3_kv_cache(
        AutoConfig.from_pretrained(args.model_path or model_name),
        world_size, args.page_size)
    
    # Workload-aware KV-pool sizing (pre-inference).
    auto_kv_pages = None

    if args.auto_size_kv_pool:
        if not args.requests:
            raise SystemExit(
                "--auto-size-kv-pool currently requires --requests"
            )

        if args.kv_budget is not None:
            raise SystemExit(
                "--auto-size-kv-pool cannot be combined with --kv-budget"
            )

        if args.kv_headroom_pages < 0:
            raise SystemExit(
                "--kv-headroom-pages must be nonnegative"
            )

        # Maximum KV length needed by each selected request.
        request_lengths = [
            p + r for p, r in zip(_req_prompt, _req_resp)
        ]

        # Qwen3's attention KV page capacity is args.page_size tokens.
        pages_per_request = [
            (length + args.page_size - 1) // args.page_size
            for length in request_lengths
        ]

        # Conservative upper bound: assume the largest C requests
        # could be active simultaneously.
        concurrency = min(
            args.max_num_batched_requests,
            len(pages_per_request),
        )

        demand_pages = sum(
            sorted(pages_per_request, reverse=True)[:concurrency]
        )

        # Preserve MPK's existing minimum-capacity requirement.
        mpk_floor = kv_plan.pages_needed(
            args.max_num_batched_requests,
            args.max_seq_length,
            args.max_num_batched_tokens,
        )

        auto_kv_pages = max(
            mpk_floor,
            demand_pages + args.kv_headroom_pages,
        )

        print(
            f"Auto KV sizing: "
            f"requests={len(request_lengths)}, "
            f"concurrency_limit={args.max_num_batched_requests}, "
            f"page_size={args.page_size}, "
            f"demand={demand_pages} pages, "
            f"MPK_floor={mpk_floor} pages, "
            f"headroom={args.kv_headroom_pages} pages, "
            f"selected={auto_kv_pages} pages"
        )
    try:
        selected_pages = (
            auto_kv_pages
            if args.auto_size_kv_pool
            else args.max_num_pages
        )

        max_num_pages = resolve_pool_size(
            kv_plan,
            kv_budget=args.kv_budget,
            max_num_pages=(
                None if args.kv_budget else selected_pages
            ),
            max_seq_length=args.max_seq_length,
            max_num_batched_requests=args.max_num_batched_requests,
            max_num_batched_tokens=args.max_num_batched_tokens,
            device=rank,
            verbose=args.use_mirage,
        )
    except ValueError as e:
        raise SystemExit(str(e))

    if args.model_path is not None or world_size == 1:
      with torch.device("cuda"):
          if args.model_path is not None:
              # load model locally (necessary for multi-GPU case)
              print(f"Load model from model path: {args.model_path}")
              config = AutoConfig.from_pretrained(args.model_path)
              model = Qwen3ForCausalLM(config, world_size, max_num_pages, args.page_size, kv_plan=kv_plan)
              load_model(
                  model, f"{args.model_path}/model{rank}-mp{world_size}.safetensors"
              )
              # model = Qwen3ForCausalLM.from_pretrained(args.model_path, world_size, max_num_pages=args.max_num_pages, page_size=args.page_size).to("cuda")
              tokenizer = AutoTokenizer.from_pretrained(args.model_path)
          else:
              # No kv_plan here: from_pretrained serialises unknown kwargs
              # through GenerationConfig, which a plan does not survive. The
              # constructor rebuilds one from the same config.
              model = Qwen3ForCausalLM.from_pretrained(
                  model_name, world_size, max_num_pages=max_num_pages,
                  page_size=args.page_size).to("cuda")
              tokenizer = AutoTokenizer.from_pretrained(model_name)
    else: # Use dynamic shard loader to load directly from HF and shard.
        print("Detected multi-GPU run without a local path specified. Will use the DynamicShardLoader class.")
        with torch.device("meta"):
            config = AutoConfig.from_pretrained(model_name)
            model = Qwen3ForCausalLM(config, world_size, max_num_pages, args.page_size, kv_plan=kv_plan)

        device = torch.device(f"cuda:{rank}")
        loader = Qwen3ShardLoader(model, model_name, mapping, rank, world_size, device)
        loader.load()

        with torch.device("cuda"):
            tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Adopt whichever plan the model ended up holding, so exactly one is live.
    kv_plan = model.model.kv_plan
    kv_plan.max_num_pages = max_num_pages

    total_num_requests = 1 if not args.use_mirage else (args.num_requests or args.max_num_batched_requests)
    # get all model weight tensors
    tokens = torch.full((total_num_requests, args.max_seq_length), 0, dtype=torch.long, device="cuda")

    prompt = args.prompt
    # This prompt is copied from https://github.com/apoorvumang/prompt-lookup-decoding/blob/main/demo-pld.ipynb
    code_text = """import numpy as np
                import matplotlib.pyplot as plt

                # Calculate the average
                average_throughput = np.mean(tokens_per_sec_arr)
                print(f"Average Throughput: {average_throughput} tokens/sec")

                # Plotting the histogram
                plt.hist(tokens_per_sec_arr, bins=20, color='blue', edgecolor='black', alpha=0.7)
                plt.title('Histogram of Throughput Values')
                plt.xlabel('Tokens per Second')
                plt.ylabel('Frequency')
                plt.axvline(average_throughput, color='red', linestyle='dashed', linewidth=1)
                plt.text(average_throughput*0.9, max(plt.ylim())*0.9, f'Average: {average_throughput:.2f}', color = 'red')
                plt.show()
                """
    #question = "Can you please change x axis to start from 0"
    #prompt = code_text + "\n" + question
    messages = [
        {
            "role": "system",
            "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
        },
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    for r in range(total_num_requests):
        for i in range(model_inputs.input_ids.shape[-1]):
            tokens[r, i] = model_inputs.input_ids[0, i]
    prompt_lengths = torch.full((total_num_requests,), model_inputs.input_ids.shape[-1], dtype=torch.int, device="cuda")
    if _req_prompt is not None:  # Limo: one synthetic prompt length per request
        _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
        from baseline_common import synthetic_prompt_ids
        _lens = _req_prompt
        assert len(_lens) == total_num_requests, "--prompt-lengths needs one length per request"
        assert max(_lens) < args.max_seq_length, "every prompt must be shorter than --max-seq-length"
        tokens.zero_()
        for r, n in enumerate(_lens):
            tokens[r, :n] = torch.tensor(synthetic_prompt_ids(n, seed=r), device="cuda")
        prompt_lengths = torch.tensor(_lens, dtype=torch.int, device="cuda")
    request_max_lengths = None
    if _req_resp is not None:  # Limo: per-request stop (fork's request_max_lengths)
        assert len(_req_resp) == total_num_requests, "--response-lengths needs one length per request"
        request_max_lengths = torch.clamp(
            prompt_lengths + torch.tensor(_req_resp, dtype=torch.int, device="cuda"),
            max=args.max_seq_length).to(torch.int32)
    _mem_phase("model_loaded")
    positions = torch.arange(32768).unsqueeze(0).to(model.device)
    position_embeddings = model.model.rotary_emb(positions)

    # get all model weight tensors
    input_tokens = torch.full((args.max_num_batched_tokens, 1), 0, dtype=torch.long, device="cuda")
    output_tokens = torch.full((args.max_num_batched_tokens, 1), 0, dtype=torch.long, device="cuda")
    prev_pos = 0

    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    step = torch.full((total_num_requests, ), 0, dtype=torch.int32, device="cuda")
    num_new_tokens = torch.full((total_num_requests, ), 1, dtype=torch.int32, device="cuda")

    if args.use_mirage:
        import mirage as mi

        hidden_size = model.config.hidden_size
        intermediate_size = model.config.intermediate_size

        # pad vocab_size to facilitate task graph creation
        lm_head_weight = torch.cat(
            (
                model.lm_head.weight,
                torch.full(
                    (153600 - model.config.vocab_size, hidden_size), 0, device="cuda"
                ),
            ),
            0,
        )

        print(
            "Padded LM head storage MiB:",
            lm_head_weight.untyped_storage().nbytes() / 2**20
        )
        
        assert lm_head_weight.stride()[0] == hidden_size
        vocab_size = 153600
        num_q_heads = model.config.num_attention_heads
        num_kv_heads = model.config.num_key_value_heads
        num_local_q_heads = num_q_heads // world_size
        num_local_kv_heads = num_kv_heads // world_size
        head_dim = model.config.head_dim
        fused_outdim_1 = (num_q_heads + 2 * num_kv_heads) * head_dim
        fused_outdim_2 = 2 * intermediate_size
        num_kv_cache_chunks = max(1, args.max_seq_length // 256)

        if args.profiling:
            profiler_tensor = torch.zeros(
                args.profiler_entries * (2 if args.task_id_log else 1), dtype=torch.uint64, device="cuda"
            ).contiguous()
        else:
            profiler_tensor = None
            
        spec_decode_config = mi.mpk.spec_decode_class(
            args.spec_decode,
            ngram_size=args.ngram_size,
            spec_length=args.spec_length,
        )
            
        num_workers, num_schedulers = mi.get_configurations_from_gpu(rank)
        # Create auxiliary buffers for paged (with kv_plan builder) KV and QO
        qo_indptr_buffer = torch.empty(
            args.max_num_batched_requests + 1, dtype=torch.int32, device="cuda")
        kv_meta_tensors = kv_plan.build_meta_tensors(
            max_num_batched_requests=args.max_num_batched_requests,
            max_seq_length=args.max_seq_length)
        mpk = mi.PersistentKernel(
            mode="offline",
            world_size=world_size,
            mpi_rank=rank,
            num_workers=num_workers,
            num_local_schedulers=num_schedulers,
            num_remote_schedulers=0,
            max_seq_length=args.max_seq_length,
            max_num_batched_requests=args.max_num_batched_requests,
            max_num_batched_tokens=args.max_num_batched_tokens,
            max_num_pages=max_num_pages,
            kv_groups=kv_plan.group_specs(),
            eos_token_id=model.config.eos_token_id if not args.ignore_eos else -1,
            meta_tensors={
                "step": step,
                "tokens": tokens,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "num_new_tokens": num_new_tokens,
                "prompt_lengths": prompt_lengths,
                "qo_indptr_buffer": qo_indptr_buffer,
                **kv_meta_tensors,
                **({"request_max_lengths": request_max_lengths} if request_max_lengths is not None else {}),
            },
            profiler_tensor=profiler_tensor,
            trace_name=args.trace_name,
            spec_decode_config=spec_decode_config,
            use_cutlass_kernel=args.use_cutlass_kernel
        )
        if mpk.target_cc == 80 and not args.no_ampere_attention_fix:  # Limo: see the header
            _register_task = mpk.kn_graph.register_task

            def _ampere_register_task(bgraph, task_type, params=None, _register=_register_task):
                if task_type == "paged_attention" and params is not None and len(params) != 10:
                    p = list(params) + [0] * (14 - len(params))
                    params = p[:6] + [p[6], p[7], p[12], p[13]]
                return _register(bgraph, task_type, params)

            mpk.kn_graph.register_task = _ampere_register_task
            print("Limo: A100 paged attention parameters rearranged for MPK's A100 code generator")
        
        if spec_decode_config and spec_decode_config.method == "promptlookup":
            all_tokens = mpk.attach_input(torch_tensor=tokens, name="all_tokens")
            num_tokens_extend = spec_decode_config.spec_length + 1
        else:
            num_tokens_extend = 1
        
        # TODO: Make the code run well even if 96 % max_num_batched_tokens != 0
        # assert(96 % args.max_num_batched_tokens == 0)
        
        x = mpk.attach_input(torch_tensor=input_tokens, name="input_token")
        cos_pos_embed = mpk.attach_input(
            torch_tensor=position_embeddings[0][0, :4096, :],
            name="cos_position_embedding",
        )
        sin_pos_embed = mpk.attach_input(
            torch_tensor=position_embeddings[1][0, :4096, :],
            name="sin_position_embedding",
        )

        y = mpk.new_tensor(
            dims=(args.max_num_batched_tokens, hidden_size),
            dtype=mi.bfloat16,
            name="embed_out",
            io_category="cuda_tensor",
        )
        dump_tensors = {}

        def _buffer(name, dims, dtype, torch_dtype):  # Limo: see --dump-output-layer in the header
            if args.dump_output_layer is None:
                return mpk.new_tensor(dims=dims, dtype=dtype, name=name, io_category="cuda_tensor")
            dump_tensors[name] = torch.zeros(dims, dtype=torch_dtype, device="cuda")
            return mpk.attach_input(torch_tensor=dump_tensors[name], name=name)

        rmsnorm_out = _buffer("rmsnorm_out", (args.max_num_batched_tokens, hidden_size), mi.bfloat16, torch.bfloat16)
        attn_in = mpk.new_tensor(
            dims=(args.max_num_batched_tokens, fused_outdim_1 // world_size), # [6, 6144]
            dtype=mi.bfloat16,
            name="attn_in",
            io_category="cuda_tensor",
        )
        lse = mpk.new_tensor(
            dims=(args.max_num_batched_tokens, num_kv_cache_chunks * num_local_q_heads // num_local_kv_heads, num_local_kv_heads),
            strides=(num_kv_cache_chunks * num_local_q_heads, 1, num_kv_cache_chunks * num_local_q_heads // num_local_kv_heads),
            dtype=mi.float32,
            name="lse",
            io_category="cuda_tensor",
        )
        attn_out_tmp = mpk.new_tensor(
            dims=(args.max_num_batched_tokens, num_kv_cache_chunks * num_local_q_heads // num_local_kv_heads * head_dim, num_local_kv_heads),
            strides=(num_kv_cache_chunks * num_local_q_heads, 1, num_kv_cache_chunks * num_local_q_heads // num_local_kv_heads * head_dim),
            dtype=mi.bfloat16,
            name="attn_out_tmp",
            io_category="cuda_tensor",
        )
        attn_out = mpk.new_tensor(
            dims=(args.max_num_batched_tokens, num_local_q_heads * head_dim),
            dtype=mi.bfloat16,
            name="attn_out",
            io_category="cuda_tensor",
        )
        attn_proj_out = mpk.new_tensor(
            dims=(args.max_num_batched_tokens, hidden_size),
            dtype=mi.bfloat16,
            name="attn_proj_out",
            io_category="nvshmem_tensor" if world_size > 1 else "cuda_tensor",
        )
        allreduce_buf = mpk.new_tensor(
            dims=(world_size, args.max_num_batched_tokens, hidden_size),
            dtype=mi.bfloat16,
            name="all_reduce_buf",
            io_category="nvshmem_tensor" if world_size > 1 else "cuda_tensor",
        )
        attn_allreduce_out = mpk.new_tensor(
            dims=(args.max_num_batched_tokens, hidden_size),
            dtype=mi.bfloat16,
            name="attn_allreduce_out",
            io_category="nvshmem_tensor" if world_size > 1 else "cuda_tensor",
        )
        mlp_mid = mpk.new_tensor(
            dims=(args.max_num_batched_tokens, fused_outdim_2 // world_size),
            dtype=mi.bfloat16,
            name="mlp_mid",
            io_category="cuda_tensor",
        )
        silu_mul_out = mpk.new_tensor(
            dims=(args.max_num_batched_tokens, intermediate_size // world_size),
            dtype=mi.bfloat16,
            name="silu_mul_out",
            io_category="cuda_tensor",
        )
        mlp_out = mpk.new_tensor(
            dims=(args.max_num_batched_tokens, hidden_size),
            dtype=mi.bfloat16,
            name="mlp_out",
            io_category="nvshmem_tensor" if world_size > 1 else "cuda_tensor",
        )
        mlp_final = mpk.new_tensor(
            dims=(args.max_num_batched_tokens, hidden_size),
            dtype=mi.bfloat16,
            name="mlp_final",
            io_category="nvshmem_tensor" if world_size > 1 else "cuda_tensor",
        )
        argmax_in = _buffer("argmax_in", (args.max_num_batched_tokens, vocab_size), mi.bfloat16, torch.bfloat16)
        argmax_part_value = _buffer("argmax_part_value", (args.max_num_batched_tokens, mpk.num_workers),
                                    mi.bfloat16, torch.bfloat16)
        argmax_part_index = _buffer("argmax_part_index", (args.max_num_batched_tokens, mpk.num_workers),
                                    mi.int64, torch.int64)
        # Temperature/top-k/top-p sampling keeps its candidates in fp32 and
        # needs topk_max + 2 slots per worker (candidates, chunk max, chunk
        # exp-sum); greedy decoding keeps using the argmax buffers above.
        if args.do_sample:
            sampling_part_value = mpk.new_tensor(
                dims=(args.max_num_batched_tokens,
                      mpk.num_workers * (args.sampling_topk_max + 2)),
                dtype=mi.float32,
                name="sampling_part_value",
                io_category="cuda_tensor",
            )
            sampling_part_index = mpk.new_tensor(
                dims=(args.max_num_batched_tokens,
                      mpk.num_workers * args.sampling_topk_max),
                dtype=mi.int64,
                name="sampling_part_index",
                io_category="cuda_tensor",
            )
        argmax_out = mpk.attach_input(torch_tensor=output_tokens, name="output_token")
        #argmax_out = mpk.new_tensor(
        #    dims=(args.max_num_batched_tokens, 1),
        #    dtype=mi.int64,
        #    name="argmax_out",
        #    io_category="cuda_tensor",
        #)

        # add spec tokens layer
        if spec_decode_config:
            spec_tokens = mpk.draft_forward_layer_dispatcher(
                spec_decode_config = spec_decode_config, 
                tokens = all_tokens,
                grid_dim=(96, 1, 1),
                block_dim=(128, 1, 1),
            )
            x = spec_tokens
        # Add Embed
        w = mpk.attach_input(
            torch_tensor=model.model.embed_tokens.weight, name="embed_tokens"
        )
        
        mpk.embed_layer(
            input=x, 
            weight=w, 
            output=y, 
            # grid_dim=(max_factor_leq_n(hidden_size, 96 // args.max_num_batched_tokens), total_tokens_per_iter, 1), 
            grid_dim=(1, 1, 1), 
            block_dim=(128, 1, 1),
            input_source=1,
        )
        x = y
        target_cc = torch.cuda.get_device_properties(0).major * 10 + torch.cuda.get_device_properties(0).minor
        # A current workaround to use splitk for only B200 GPUs
        use_splitk = (target_cc == 100)
        for i, layer in enumerate(model.model.layers):
            # if i > 0:
            #     break
            # add rmsnorm + linear
            w_norm = mpk.attach_input(
                torch_tensor=layer.input_layernorm.weight,
                name=f"layer_{i}_input_layernorm",
            )
            w_q = mpk.attach_input(
                torch_tensor=layer.self_attn.q_proj.weight, name=f"layer_{i}_q_proj"
            )
            w_k = mpk.attach_input(
                torch_tensor=layer.self_attn.k_proj.weight, name=f"layer_{i}_k_proj"
            )
            w_v = mpk.attach_input(
                torch_tensor=layer.self_attn.v_proj.weight, name=f"layer_{i}_v_proj"
            )
            w_qkv = mpk.shuffle_tensors(
                inputs=[w_q, w_k, w_v],
                shuffled_dim=0,
                num_groups=model.config.num_key_value_heads // world_size,
                name=f"layer_{i}_qkv_proj",
            )
            mpk.rmsnorm_layer(
                input=x,
                weight=w_norm,
                output=rmsnorm_out,
                grid_dim=(mpk.max_num_batched_tokens, 1, 1),
                block_dim=(128, 1, 1),
            )
            mpk.linear_layer(
                input=rmsnorm_out,
                weight=w_qkv,
                output=attn_in,
                grid_dim=(grid_for_rmsnorm_linear_layer(w_qkv.dim(0), args.use_cutlass_kernel), 1, 1),
                block_dim=(128, 1, 1),
            )
            #mpk.rmsnorm_linear_layer(
            #    input=x,
            #    weight_norm=w_norm,
            #    weight_linear=w_qkv,
            #    output=attn_in,
            #    grid_dim=(grid_for_rmsnorm_linear_layer(w_qkv.dim(0)), 1, 1),
            #    block_dim=(128, 1, 1),
            #)
            # add attention
            w_q_norm = mpk.attach_input(
                torch_tensor=layer.self_attn.q_norm.weight, name=f"layer_{i}_q_norm"
            )
            w_k_norm = mpk.attach_input(
                torch_tensor=layer.self_attn.k_norm.weight, name=f"layer_{i}_k_norm"
            )
            # kv_plan.layer_info() resolves (group_id, slot_id) for this layer.
            # For single spec, slot_id == layer_idx.
            group_id, slot_id = kv_plan.layer_info(i)
            k_cache = mpk.attach_input(
                torch_tensor=model.model.kv_cache[0][slot_id], name=f"layer_{i}_k_cache"
            ) 
            v_cache = mpk.attach_input(
                torch_tensor=model.model.kv_cache[1][slot_id], name=f"layer_{i}_v_cache"
            )
            # TODO: Later attention kernels should be merged as one
            if spec_decode_config:
                mpk.single_batch_extend_attention_layer(
                    input=attn_in,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    q_norm=w_q_norm,
                    k_norm=w_k_norm,
                    cos_pos_embed=cos_pos_embed,
                    sin_pos_embed=sin_pos_embed,
                    output=attn_out,
                    grid_dim=(1, num_local_kv_heads, 1), #TODO: further divide across batch dim
                    block_dim=(128, 1, 1),
                )
            elif args.split_kv_cache:
                mpk.paged_attention_split_kv_layer(
                    input=attn_in,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    q_norm=w_q_norm,
                    k_norm=w_k_norm,
                    cos_pos_embed=cos_pos_embed,
                    sin_pos_embed=sin_pos_embed,
                    lse=lse,
                    output=attn_out_tmp,
                    attention_params=(num_local_q_heads, num_kv_cache_chunks),
                    grid_dim=(mpk.max_num_batched_requests, num_local_kv_heads, num_kv_cache_chunks),
                    block_dim=(128, 1, 1),
                    group_id=group_id,
                )

                mpk.paged_attention_split_kv_merge_layer(
                    lse=lse,
                    output_tmp=attn_out_tmp,
                    output=attn_out,
                    attention_params=(num_local_q_heads, head_dim),
                    grid_dim=(mpk.max_num_batched_requests, num_local_kv_heads, 1),
                    block_dim=(128, 1, 1),
                    group_id=group_id,
                )
            else:
                mpk.paged_attention_layer(
                    input=attn_in,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    q_norm=w_q_norm,
                    k_norm=w_k_norm,
                    cos_pos_embed=cos_pos_embed,
                    sin_pos_embed=sin_pos_embed,
                    output=attn_out,
                    grid_dim=(mpk.max_num_batched_requests, num_local_kv_heads, 1),
                    block_dim=(128, 1, 1),
                    group_id=group_id,
                )
            
            
            # add linear w/ residual
            w = mpk.attach_input(
                torch_tensor=layer.self_attn.o_proj.weight, name=f"layer_{i}_o_proj"
            )
            if use_splitk:
                attn_proj_out = x
                mpk.splitk_linear_layer(
                    input=attn_out,
                    weight=w,
                    output=attn_proj_out,
                    grid_dim=grid_for_splitk_linear_layer(hidden_size, w.dim(1)),
                    block_dim=(256, 1, 1),
                )
            else:
                mpk.linear_with_residual_layer(
                    input=attn_out,
                    weight=w,
                    residual=x,
                    output=attn_proj_out,
                    grid_dim=(hidden_size // 64, 1, 1),
                    block_dim=(128, 1, 1),
                )
            # reset residual input as x
            x = attn_proj_out
            # add allreduce if needed
            if world_size > 1:
                mpk.allreduce_layer(
                    input=attn_proj_out,
                    buffer=allreduce_buf,
                    output=attn_allreduce_out,
                    grid_dim=(hidden_size // 64, 1, 1),
                    block_dim=(128, 1, 1),
                )
                x = attn_allreduce_out
            # add rmsnorm_linear layer
            w_norm = mpk.attach_input(
                torch_tensor=layer.post_attention_layernorm.weight,
                name=f"layer_{i}_post_attn_layernorm",
            )
            w_gate_proj = mpk.attach_input(
                torch_tensor=layer.mlp.gate_proj.weight, name=f"layer_{i}_gate_proj"
            )
            w_up_proj = mpk.attach_input(
                torch_tensor=layer.mlp.up_proj.weight, name=f"layer_{i}_up_proj"
            )
            rmsnorm_num_tasks = grid_for_rmsnorm_linear_layer(w_gate_proj.dim(0) + w_up_proj.dim(0), args.use_cutlass_kernel)
            w_gatedup = mpk.shuffle_tensors(
                inputs=[w_gate_proj, w_up_proj],
                shuffled_dim=0,
                num_groups=rmsnorm_num_tasks//2,
                name=f"layer_{i}_gatedup_proj",
            )
            mpk.rmsnorm_layer(
                input=x,
                weight=w_norm,
                output=rmsnorm_out,
                grid_dim=(mpk.max_num_batched_tokens, 1, 1),
                block_dim=(128, 1, 1),
            )
            mpk.linear_layer(
                input=rmsnorm_out,
                weight=w_gatedup,
                output=mlp_mid,
                grid_dim=(rmsnorm_num_tasks, 1, 1),
                block_dim=(128, 1, 1),
            )
            #mpk.rmsnorm_linear_layer(
            #    input=x,
            #    weight_norm=w_norm,
            #    weight_linear=w_gatedup,
            #    output=mlp_mid,
            #    grid_dim=(rmsnorm_num_tasks, 1, 1),
            #    block_dim=(128, 1, 1),
            #)
            mpk.silu_mul_layer(
                input=mlp_mid,
                output=silu_mul_out,
                grid_dim=(rmsnorm_num_tasks//2, 1, 1),
                block_dim=(128, 1, 1),
            )
            # add silu_mul_linear layer
            w = mpk.attach_input(
                torch_tensor=layer.mlp.down_proj.weight, name=f"layer_{i}_down_proj"
            )
            if use_splitk:
                mlp_out = x
                mpk.splitk_linear_layer(
                    input=silu_mul_out,
                    weight=w,
                    output=mlp_out,
                    grid_dim=grid_for_splitk_linear_layer(hidden_size, w.dim(1)),
                    block_dim=(256, 1, 1),
                )
            else:
                mpk.linear_with_residual_layer(
                    input=silu_mul_out,
                    weight=w,
                    residual=x,
                    output=mlp_out,
                    grid_dim=(hidden_size // 64, 1, 1),
                    block_dim=(128, 1, 1),
                )
            # reset residual input as x
            x = mlp_out
            if world_size > 1:
                mpk.allreduce_layer(
                    input=mlp_out,
                    buffer=allreduce_buf,
                    output=mlp_final,
                    grid_dim=(hidden_size // 64, 1, 1),
                    block_dim=(128, 1, 1),
                )
                x = mlp_final

        # add rmsnorm_linear layer
        w_norm = mpk.attach_input(
            torch_tensor=model.model.norm.weight, name="model_norm_weight"
        )
        w_proj = mpk.attach_input(torch_tensor=lm_head_weight, name="lm_head")
        mpk.rmsnorm_layer(
            input=x,
            weight=w_norm,
            output=rmsnorm_out,
            grid_dim=(mpk.max_num_batched_tokens, 1, 1),
            block_dim=(128, 1, 1),
        )
        mpk.linear_layer(
            input=rmsnorm_out,
            weight=w_proj,
            output=argmax_in,
            grid_dim=(mpk.num_workers, 1, 1),
            block_dim=(128, 1, 1),
        )
        #mpk.rmsnorm_linear_layer(
        #    input=x,
        #    weight_norm=w_norm,
        #    weight_linear=w_proj,
        #    output=argmax_in,
        #    grid_dim=(grid_for_rmsnorm_linear_layer(w_proj.dim(0)), 1, 1),
        #    block_dim=(128, 1, 1),
        #)
        # add argmax layer
        if args.do_sample:
            mpk.sampling_partial_layer(
                input=argmax_in,
                output=(sampling_part_value, sampling_part_index),
                grid_dim=(mpk.num_workers, 1, 1),
                block_dim=(128, 1, 1),
                vocab_size=model.config.vocab_size,
                topk_max=args.sampling_topk_max,
                temperature=args.temperature,
            )
            mpk.sampling_reduce_layer(
                input=(sampling_part_value, sampling_part_index),
                output=argmax_out,
                grid_dim=(1, 1, 1),
                block_dim=(128, 1, 1),
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                seed=args.seed,
            )
        else:
            if spec_decode_config and spec_decode_config.method == "promptlookup":
                argmax_partial_grid_dim = (max_factor_leq_n(153600, 96 // (spec_decode_config.spec_length + 1)), 
                                           spec_decode_config.spec_length + 1, 
                                           1)
                argmax_reduce_grid_dim = (1, spec_decode_config.spec_length + 1, 1)
            else:
                argmax_partial_grid_dim = (mpk.num_workers, 1, 1)
                argmax_reduce_grid_dim = (1, 1, 1)
            mpk.argmax_partial_layer(
                input=argmax_in,
                output=(argmax_part_value, argmax_part_index),
                grid_dim=argmax_partial_grid_dim,
                block_dim=(128, 1, 1),
                vocab_size=model.config.vocab_size,
            )
            mpk.argmax_reduce_layer(
                input=(argmax_part_value, argmax_part_index),
                output=argmax_out,
                grid_dim=argmax_reduce_grid_dim,
                block_dim=(128, 1, 1),
            )
        if spec_decode_config:
            verify_out = mpk.verify_layer_dispatcher(
                spec_decode_config = spec_decode_config,
                spec_tokens = spec_tokens,
                target_output = argmax_out,
                grid_dim = (1, 1, 1),
                block_dim = (128, 1, 1),
            )

        results = mpk.kn_graph.generate_task_graph(num_gpus=world_size, my_gpu_id=rank)
        with open(f"task_graph_{rank}.json", "w") as f:
            f.write(results["json_file"])
        with open(f"kernel_{rank}.cu", "w") as f:
            f.write(results["cuda_code"])

        kv_log = None
        if args.kv_event_log:  # Limo: record KV page events; must be attached before compilation
            from mirage.mpk.kv_planner import KVEventLog
            kv_log = KVEventLog(mpk, kv_plan)
        if args.profiling and args.profile_all_steps:  # Limo: fork instrumentation flags (see the header)
            mpk.extra_compile_flags += ["-DMPK_PROFILE_ALL_STEPS", "-DMPK_PROFILER_SCHED_SLOTS",
                                        f"-DTB_PROFILER_MAX_ENTRIES={args.profiler_entries}"]
            if args.task_id_log:
                mpk.extra_compile_flags += [f"-DMPK_TASK_ID_LOG={args.profiler_entries}"]
        _mem_phase("graph_built")
        if args.emit_only:  # Limo: stop before nvcc, keep the command (see the header)
            import mirage.mpk.persistent_kernel as _pk

            class _EmitOnly(Exception):
                pass

            def _record_nvcc(cmd, *a, **kw):
                out = args.output_dir
                cu = _os.path.join(out, f"test_rank{rank}.cu")
                so = _os.path.join(out, f"mpk_launcher_rank{rank}.cpython-{_sys.version_info.major}"
                                   f"{_sys.version_info.minor}-x86_64-linux-gnu.so")
                cmd = [cu if c.endswith("test.cu") else so if c.endswith(".so") else
                       "-arch=sm_80" if c == "-arch=native" else c for c in cmd]
                with open(_os.path.join(out, "nvcc_cmd.json"), "w") as f:
                    json.dump(cmd, f, indent=1)
                mpk._save_kernel_metadata(_os.path.join(out, f"kernel_metadata_rank{rank}.json"))
                raise _EmitOnly()

            assert args.output_dir, "--emit-only needs --output-dir"
            _pk.subprocess.check_call = _record_nvcc
            try:
                mpk.compile(output_dir=args.output_dir)
            except _EmitOnly:
                print(f"Limo: emitted task graph, CUDA code and nvcc command to {args.output_dir}")
                raise SystemExit(0)
        elif args.prebuilt_kernel:
            mpk.load_mpk_kernel(args.prebuilt_kernel)
        else:
            mpk.compile(output_dir=args.output_dir)

        _mem_phase("kernel_initialised")

        if args.release_original_weights:
            if args.prebuilt_kernel:
                raise ValueError(
                    "Weight release experiment requires fresh compilation"
                )

            release_original_projection_weights(mpk, model)
            _mem_phase("after_weight_release")

        if args.profiling and args.profile_all_steps:
            _profiler_full = mpk.profiler_tensor
            mpk.profiler_tensor = None  # Limo: the kernel keeps the pointer; skip MPK's export after the run

    # g = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    warmup = 0
    # Decode up to user cap or buffer size
    output_len = args.max_new_tokens if args.max_new_tokens is not None else (tokens.size(1) - prompt_lengths[0].item())
    output_len = max(0, min(output_len, tokens.size(1) - prompt_lengths[0].item()))
    if not args.use_mirage:
        prompt_len = prompt_lengths[0].item()
        decode_limit = prompt_len + output_len
        for cur_pos in range(prompt_len, decode_limit):
            step.fill_(cur_pos - 1)
            input_ids = tokens[:, prev_pos:cur_pos]
            cos_embeddings = position_embeddings[0][:, prev_pos:cur_pos]
            sin_embeddings = position_embeddings[1][:, prev_pos:cur_pos]
            logits = model.forward(
                input_ids=input_ids,
                position_embeddings=(cos_embeddings, sin_embeddings),
                step=step,
                stream=stream,
            )
            next_token = logits.argmax(dim=-1)
            if args.do_sample:
                # Match the megakernel path: temperature → top-k → top-p → draw.
                row = logits[0, -1, : model.config.vocab_size].float()
                row = row / args.temperature
                if args.top_k > 0:
                    kth = torch.topk(row, min(args.top_k, row.numel())).values[-1]
                    row = row.masked_fill(row < kth, float("-inf"))
                if args.top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(row, descending=True)
                    probs = torch.softmax(sorted_logits, dim=-1)
                    cum = torch.cumsum(probs, dim=-1)
                    keep = cum <= args.top_p
                    keep[..., 0] = True
                    row = row.clone()
                    row[sorted_idx[~keep]] = float("-inf")
                probs = torch.softmax(row, dim=-1)
                g = torch.Generator(device=probs.device)
                g.manual_seed(args.seed + cur_pos)
                next_token = torch.multinomial(probs, 1, generator=g)
                next_token = next_token.view(1, 1)
            next_token = next_token[0, -1]
            tokens[0, cur_pos] = next_token
            prev_pos = cur_pos
            if next_token == model.config.eos_token_id:
                break
            if cur_pos == prompt_len + warmup:
                torch.cuda.synchronize()
                starter.record()

        ender.record()
        torch.cuda.synchronize()
        run_time = starter.elapsed_time(ender)

        end_idx = prev_pos + 1
        generated_ids = tokens[:, :end_idx]
        tokens_generated = max(0, end_idx - prompt_len)
        per_tok_ms = run_time / max(prompt_len + tokens_generated, 1)

        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        print(response)
        print(
            "Prompt length {}, generate length {}, per-token latency {:.3f} ms".format(
                prompt_len, tokens_generated, per_tok_ms
            )
        )

        # -------- CI dumps outputs to json files ----------
        if save_path and rank == 0:
            slice_end = min(end_idx, prompt_len + MAX_SAVE_TOKENS)
            token_ids = tokens[0, prompt_len:slice_end].tolist()
            out = {
                "token_ids": token_ids,
                "text": tokenizer.decode(tokens[0, :end_idx], skip_special_tokens=True),
                "latency_ms_per_token": per_tok_ms,
                "prompt_length": prompt_len,
                "generate_length": tokens_generated,
                "mode": "torch",
            }
            with open(save_path, "w") as f:
                json.dump(out, f, indent=2)
            print(f"Saved tokens to {save_path}")

    else:
        starter.record()
        mpk()
        ender.record()
        torch.cuda.synchronize()
        run_time = starter.elapsed_time(ender)
        _mem_phase("after_run")
        if args.profiling and args.profile_all_steps and args.profiler_out:  # Limo: buffer + layout for limo/trace.py
            torch.save({"buffer": _profiler_full.cpu(), "max_entries": args.profiler_entries,
                        "task_id_offset": args.profiler_entries if args.task_id_log else None,
                        "num_workers": mpk.num_workers, "num_local_schedulers": mpk.num_local_schedulers,
                        "run_time_ms": run_time, "step": step.cpu(), "prompt_lengths": prompt_lengths.cpu(),
                        "request_max_lengths": None if request_max_lengths is None else request_max_lengths.cpu()},
                       args.profiler_out)
            print(f"Limo: saved profiler buffer to {args.profiler_out}")
        if kv_log is not None:  # Limo: dump KV page events (type 1 alloc, 2 free, 3 step boundary, 4 move)
            import csv as _csv, json as _json
            _ev = kv_log.log.cpu().tolist()
            with open(args.kv_event_log, "w", newline="") as _f:
                _w = _csv.writer(_f)
                _w.writerow(["index", "type", "group", "request_slot", "page"])
                for _i in range(_ev[0]):
                    _w.writerow([_i] + _ev[4 * _i + 1: 4 * _i + 5])
            try:
                _summary = kv_log.verify()
            except AssertionError as _e:
                _summary = {"verify_failed": str(_e)}
            _summary["events"] = _ev[0]
            _summary["log_capacity_events"] = (len(_ev) - 1) // 4
            with open(_os.path.splitext(args.kv_event_log)[0] + "_summary.json", "w") as _f:
                _json.dump(_summary, _f, indent=2)

        if args.dump_output_layer is not None:  # Limo: the last step's output layer, see the header
            vocab = model.config.vocab_size
            lm_head_check = {  # MPK's padded copy of the output-layer weights, after the run
                "rows_changed": (lm_head_weight[:vocab] != model.lm_head.weight).any(1).nonzero().flatten().cpu(),
                "padding_rows_nonzero": (lm_head_weight[vocab:] != 0).any(1).nonzero().flatten().cpu() + vocab,
                "first_block_rows": lm_head_weight.view(mpk.num_workers, -1, hidden_size)[:, :64].cpu()}
            torch.save({"tensors": {k: v.cpu() for k, v in dump_tensors.items()}, "lm_head_check": lm_head_check,
                        "num_workers": mpk.num_workers, "step": step.cpu(),
                        "prompt_lengths": prompt_lengths.cpu(), "tokens": tokens.cpu()}, args.dump_output_layer)
            print(f"Saved the output layer's last step to {args.dump_output_layer}")
        print("tokens.shape = ", tokens.shape)
        for r in range(min(total_num_requests, 8)):  # Limo: at most 8 (BurstGPT replays have hundreds)
            generated_ids = tokens[r, : step[r] + 1]
            response = tokenizer.decode(generated_ids, skip_special_tokens=True)
            print(response)
        
        if total_num_requests > 1:
            print(f"Output length of each batch is same: {(step.max() == step.min()).item()}")

        tokens_generated = step.max().item() + 1 - prompt_lengths[0].item()
        per_tok_ms = run_time / max(prompt_lengths[0].item() + tokens_generated, 1)

        print("Prompt length {}, generate length {}, per-token latency: {:.3f} ms".format(
              prompt_lengths[0], tokens_generated, per_tok_ms
            )
        )

        # -------- CI dumps outputs to json files ----------
        if save_path and rank == 0:
            end_idx = step[0].item() + 1
            prompt_len = prompt_lengths[0].item()
            tokens_generated = max(0, end_idx - prompt_len)
            per_tok_ms = per_tok_ms
            slice_end = min(end_idx, prompt_len + MAX_SAVE_TOKENS)
            token_ids = tokens[0, prompt_len:slice_end].tolist()
            response_text = tokenizer.decode(tokens[0, :end_idx], skip_special_tokens=True)
            out = {
                "token_ids": token_ids,
                "text": response_text,
                "latency_ms_per_token": per_tok_ms,
                "prompt_length": prompt_len,
                "generate_length": tokens_generated,
                "mode": "mpk",
            }
            if total_num_requests > 1:  # Limo: every request's first generated tokens
                out["token_ids_per_request"] = [
                    tokens[r, prompt_lengths[r].item():min(step[r].item() + 1,
                                                           prompt_lengths[r].item() + MAX_SAVE_TOKENS)].tolist()
                    for r in range(total_num_requests)]
            with open(save_path, "w") as f:
                json.dump(out, f, indent=2)
            print(f"Saved tokens to {save_path}")

    if world_size > 1:
        dist.destroy_process_group()
