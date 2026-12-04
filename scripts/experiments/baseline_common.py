"""Shared measurement protocol for the serving-system baselines (PyTorch ladder, vLLM, SGLang).

Every baseline driver uses these helpers so the numbers are comparable:
  * the same prompt token ids: the Qwen3 demo prompt with the chat template (39 tokens)
  * greedy decoding, end-of-sequence ignored, a fixed number of generated tokens (default 128)
  * time to first token (TTFT) and time per output token (TPOT) measured separately,
    one warm-up run, then several measured repeats (median reported)
  * one metrics.json schema (see empty_metrics) and output.json with the generated token ids
Requires: Python 3.9+, transformers (tokenizer only). No GPU needed for anything in this file.
"""
import json
import os
import statistics
import subprocess

# On Perlmutter compute nodes file locks fail (error 524) on home and CFS. SGLang's JIT kernels and tvm-ffi
# cache under ~/.cache whatever XDG_CACHE_HOME says, so they are moved under it here (scripts/setup/env.sh
# sets XDG_CACHE_HOME on $SCRATCH and exports the same variables).
if os.environ.get("XDG_CACHE_HOME"):
    for _var, _sub in (("SGLANG_JIT_CACHE_DIR", "sglang/jit"), ("SGLANG_CACHE_DIR", "sglang"),
                       ("TVM_FFI_CACHE_DIR", "tvm-ffi")):
        os.environ.setdefault(_var, os.path.join(os.environ["XDG_CACHE_HOME"], _sub))

PROMPT = "Give me a short introduction to large language model."
SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def prompt_token_ids(model):
    """Token ids of the demo prompt, built exactly as mirage demo/qwen3/demo.py builds them."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    text = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT}],
        tokenize=False, add_generation_prompt=True)
    return tok(text)["input_ids"]


def synthetic_prompt_ids(n, seed=0, vocab=151643):
    """n deterministic Qwen token ids (regular tokens only; Qwen's special tokens start at 151643).
    Used for BurstGPT-length prompts: memory and time of a dense model depend on length, not content."""
    import random
    rng = random.Random(seed)
    return [rng.randrange(vocab) for _ in range(n)]


def kv_bytes_per_token(model):
    """K and V for every layer, bfloat16: layers x 2 x kv_heads x head_dim x 2 bytes."""
    from transformers import AutoConfig

    c = AutoConfig.from_pretrained(model)
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return c.num_hidden_layers * 2 * c.num_key_value_heads * head_dim * 2


def weight_bytes(model):
    """Bytes of all parameters in bfloat16, from the safetensors index or file header."""
    from huggingface_hub import hf_hub_download

    try:
        idx = json.load(open(hf_hub_download(model, "model.safetensors.index.json")))
        return idx["metadata"]["total_size"]
    except Exception:  # single-file checkpoints have no index
        import struct
        path = hf_hub_download(model, "model.safetensors")
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        return sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in header.items() if k != "__metadata__")


def gib(x):
    return None if x is None else round(x / 2**30, 4)


def summarize(values):
    return {"values": [round(v, 3) for v in values], "median": round(statistics.median(values), 3),
            "min": round(min(values), 3), "max": round(max(values), 3)}


def empty_metrics(system, mode, model, args):
    return {
        "system": system, "mode": mode, "model": model,
        "protocol": {"prompt_tokens": None, "gen_tokens": args.gen_tokens, "repeats": args.repeats,
                     "batch_sizes": args.batch_sizes, "greedy": True, "ignore_eos": True},
        "latency": {},      # per batch size: ttft_ms, e2e_ms, tpot_ms, throughput_tok_s
        "memory": {},       # weights, kv pool, activations / graph pool, totals; GiB unless named *_tokens
        "startup": {},      # seconds: load, compile / capture, profiling
        "versions": {},
        "notes": [],
    }


def gpu_used_gib():
    """Device-level used memory from nvidia-smi (sees every process, unlike torch's counters)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i",
             os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"], text=True)
        return round(int(out.strip().splitlines()[0]) / 1024, 4)
    except Exception:
        return None


def add_argparse_protocol(ap):
    ap.add_argument("--model", required=True)
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    ap.add_argument("--metrics", required=True, help="metrics.json path")
    ap.add_argument("--output", required=True, help="output.json path (generated token ids)")
    ap.add_argument("--dry-run", action="store_true", help="validate setup without a GPU")


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
