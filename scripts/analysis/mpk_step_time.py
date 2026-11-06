"""MPK's time per step with 1 and 8 requests, against vLLM's and SGLang's time per output token.

Requires: Python 3.8+, no GPU, no third-party packages. Usage:
    python scripts/analysis/mpk_step_time.py <experiments_dir>
For each model, reads <model>_110426/tables/: the MPK runs mpk_proto_128tok (1 request) and fix_b8_128tok
(8 requests), each 128 tokens after the shared 39-token prompt, and baseline_comparison.csv. Writes
<model>_110426/tables/mpk_step_time.csv.

MPK's demo times one whole run. The number of steps that run takes comes from the KV policy simulator of
scripts/experiments/replay_burstgpt.py (MPK's policy: at most 8 tokens per step, one decode token for every request
whose prompt is filled, the rest of the budget for prompt chunks, first come first served), which matches MPK's own
KV page log within one step for one and for eight requests. The time per step is the whole run divided by that
number of steps; it includes the kernel launch, a few milliseconds.
"""
import csv
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import replay_burstgpt as rb  # noqa: E402

MODELS = ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-8B"]
PROMPT, GEN = 39, 128


def steps(n_requests):
    reqs = [dict(id=i, t=0.0, prompt_tokens=PROMPT, response_tokens=GEN) for i in range(n_requests)]
    args = types.SimpleNamespace(step_ms_base=1.0, step_ms_per_token=0.0, **rb.POLICIES["mpk"])
    rb.simulate(args, reqs)
    return args.sim_steps, sorted(q["finish_step"] for q in reqs)


def main():
    exp = sys.argv[1]
    for m in MODELS:
        t = os.path.join(exp, f"{m}_110426", "tables")
        base = {(r["run"], r["batch"]): r for r in csv.DictReader(open(os.path.join(t, "baseline_comparison.csv")))}
        rows = []
        for n, run in ((1, "mpk_proto_128tok"), (8, "fix_b8_128tok")):
            o = json.load(open(os.path.join(t, run, "output.json")))
            whole_ms = o["latency_ms_per_token"] * (o["prompt_length"] + o["generate_length"])
            s, finish = steps(n)
            rows.append({"requests": n, "mpk_run": run, "mpk_whole_run_ms": round(whole_ms, 1), "mpk_steps": s,
                         "mpk_finish_steps": " ".join(map(str, finish)), "mpk_ms_per_step": round(whole_ms / s, 3),
                         # every input token once (the last generated token is never fed back), and at least
                         # one request's own prompt chunks plus one step per further token
                         "fewest_steps_at_8_tokens_per_step": max(-(-n * (PROMPT + GEN - 1) // 8),
                                                                  -(-PROMPT // 8) + GEN - 1),
                         "vllm_ms_per_output_token": base[("vllm_default", str(n))]["tpot_ms"],
                         "sglang_ms_per_output_token": base[("sglang_default", str(n))]["tpot_ms"]})
        with open(os.path.join(t, "mpk_step_time.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(m, [(r["requests"], r["mpk_steps"], r["mpk_ms_per_step"], r["vllm_ms_per_output_token"],
                   r["sglang_ms_per_output_token"]) for r in rows])


if __name__ == "__main__":
    main()
