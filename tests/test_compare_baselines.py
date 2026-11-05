"""CPU test for scripts/analysis/compare_baselines.py on synthetic runs of every system.

Requires: Python 3.8+, pytest. Run: pytest tests/
"""
import csv
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPT = os.path.join(ROOT, "scripts", "analysis", "compare_baselines.py")


def put(base, run, **files):
    for kind, name, obj in (("tables", "run.json", {"run": run}),) + tuple(files.values()):
        d = base / kind / run
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(obj if isinstance(obj, str) else json.dumps(obj))


def baseline(system, mode, tpot, ttft, tokens, memory):
    return {"system": system, "mode": mode, "protocol": {"prompt_tokens": 39, "gen_tokens": 128},
            "latency": {"1": {"ttft_ms": {"median": ttft}, "tpot_ms": {"median": tpot},
                              "throughput_tok_s": 128 / ((ttft + 127 * tpot) / 1e3)}},
            "memory": memory, "startup": {"load_s": 1.0}}


def test_rows_for_every_system(tmp_path):
    exp = tmp_path / "Qwen3-0.6B_110426"
    smi = "timestamp, memory.used [MiB], utilization.gpu [%]\n2026/11/04 10:00:00.000, 4096, 0\n"
    put(exp, "pt_eager",
        m=("tables", "metrics.json", baseline("pytorch", "eager", 20.0, 30.0, None,
                                              {"weights_gib": 1.11, "kv_capacity_tokens": 512, "kv_granularity_tokens": 512,
                                               "kv_pool_gib": 0.05, "kv_bytes_per_token": 114688})),
        o=("tables", "output.json", {"token_ids": [1, 2, 3, 4]}),
        s=("traces", "smi_timeline.csv", smi))
    put(exp, "prof_eager", m=("tables", "metrics.json", dict(baseline("pytorch", "eager", 21.0, 30.0, None, {}),
                                                            profile={"gpu_ops_per_token": 900.0, "gpu_busy_pct": 9.5})))
    put(exp, "sglang_default",
        m=("tables", "metrics.json", baseline("sglang", "default", 2.0, 10.0, None,
                                              {"kv_granularity_tokens": 1, "weights_bytes_checkpoint": 1.11 * 2**30,
                                               "engine_memory_usage": {"graph": {"prefill": 0.8, "decode": 0.05,
                                                                                 "draft_decode": 0.0}}})),
        o=("tables", "output.json", {"token_ids": [1, 2, 9, 4]}),
        l=("traces", "run.log", "Load weight end. elapsed=1 s, avail mem=30 GB, mem usage=1.20 GB.\n"
                                "KV Cache is allocated. dtype: torch.bfloat16, #tokens: 100000, K size: 5.00 GB, V size: 5.00 GB\n"))
    # The checkpoint of a tied model stores the output head twice (1.4 GiB); weights_gib must still be 1.11.
    put(exp, "vllm_default",
        m=("tables", "metrics.json", baseline("vllm", "default", 2.2, 13.0, None,
                                              {"kv_granularity_tokens": 16, "weights_bytes_checkpoint": 1.4 * 2**30,
                                               "kv_capacity_tokens": 325392})),
        l=("traces", "run.log",
           "INFO [model_runner.py:428] Model loading took 1.12 GiB memory and 6.1 seconds\n"
           "INFO [model_runner.py:1163] Graph capturing finished in 1 secs, took 0.05 GiB\n"
           "INFO [gpu_worker.py:1066] Actual usage is 1.21 GiB for consumed memory (weights + non-torch), "
           "0.37 GiB for peak activation, and 0.03 GiB for CUDAGraph memory.\n"
           "INFO [model_runner.py:1163] Graph capturing finished in 1 secs, took 0.03 GiB\n"))
    for run, gen, lat in (("mpk_proto_1tok", 1, 10.0), ("mpk_proto_128tok", 128, 2.0)):
        put(exp, run, o=("tables", "output.json", {"prompt_length": 39, "generate_length": gen,
                                                   "latency_ms_per_token": lat, "token_ids": [1, 2, 3, 4]}),
            m=("tables", "metrics.json", {"model_param_gib": 1.11}))

    (exp / "tables" / "summary.csv").write_text("run\n")   # a plain file next to the run folders
    subprocess.check_call([sys.executable, SCRIPT, str(exp), str(tmp_path / "out")], stdout=subprocess.DEVNULL)
    rows = {r["run"]: r for r in csv.DictReader(open(tmp_path / "out" / "baseline_comparison.csv"))}
    assert rows["pt_eager"]["smi_peak_gib"] == "4.0" and rows["pt_eager"]["tokens_match_eager"] == "4"
    assert rows["pt_eager"]["profile_gpu_ops_per_token"] == "900.0" and "prof_eager" not in rows
    assert rows["sglang_default"]["kv_capacity_tokens"] == "100000"      # from the log line
    assert rows["sglang_default"]["kv_pool_gib"] == "10.0" and rows["sglang_default"]["weights_gib"] == "1.11"
    assert rows["sglang_default"]["load_memory_gib"] == "1.2"
    assert rows["sglang_default"]["tokens_match_eager"] == "2"
    assert rows["sglang_default"]["cuda_graph_gib"] == "0.85"            # prefill + decode graphs
    v = rows["vllm_default"]
    assert v["weights_gib"] == "1.11" and v["load_memory_gib"] == "1.12"
    assert v["activation_gib"] == "0.37" and v["cuda_graph_gib"] == "0.03"   # the last graph capture
    mpk = rows["mpk_proto_128tok"]
    assert mpk["ttft_ms"] == "400.0"                                      # 10 ms x (39 + 1)
    assert mpk["tpot_ms"] == str(round((2.0 * 167 - 400.0) / 127, 3))
    assert mpk["kv_granularity_tokens"] == "4096" and mpk["kv_waste_in_last_block_tokens"] == str(4096 - 167)
