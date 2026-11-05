"""CPU tests for the BurstGPT conversion (scripts/analysis/burstgpt_to_qwen.py) and the replay driver's
workload fitting and KV policy simulator (scripts/experiments/replay_burstgpt.py --backend simulate).

Requires: Python 3.8+, pytest. Run: pytest tests/
"""
import csv
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONVERT = os.path.join(ROOT, "scripts", "analysis", "burstgpt_to_qwen.py")
REPLAY = os.path.join(ROOT, "scripts", "experiments", "replay_burstgpt.py")


def write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def test_convert(tmp_path):
    raw = tmp_path / "raw.csv"
    # 1200 requests over 1200 s: prompts 10..1209 tokens, responses 5; one burst of 30 at t=600.
    rows = [[i, "ChatGPT" if i % 4 else "GPT-4", 10 + i, 5, 15 + i, "API log"] for i in range(1200)]
    rows += [[600, "ChatGPT", 100, 50, 150, "Conversation log"]] * 30
    write(raw, ["Timestamp", "Model", "Request tokens", "Response tokens", "Total tokens", "Log Type"], rows)
    out = tmp_path / "qwen"
    subprocess.check_call([sys.executable, CONVERT, str(out), str(raw)], stdout=subprocess.DEVNULL)
    s = json.loads((out / "stats.json").read_text())
    assert s["requests"] == 1230 and s["by_log_type"]["Conversation log"] == 30
    assert s["fits_in_total_tokens"]["512"] == round(100 * (498 + 30) / 1230, 2)   # 10 + i + 5 <= 512
    assert s["window_peak_10min"]["requests"] >= 30
    assert len(list(csv.DictReader(open(out / "random_1000.csv")))) == 1000
    kv = list(csv.DictReader(open(out / "kvlog_8.csv")))
    assert len(kv) == 8 and all(int(r["qwen_prompt_tokens"]) + int(r["qwen_response_tokens"]) == 512 for r in kv)
    assert list(csv.DictReader(open(out / "kvlog_1.csv"))) == kv[:1]
    assert s["if_chinese_ratio"]["prompt_tokens"]["max"] < s["prompt_tokens"]["max"]


def replay(tmp_path, sample_rows, *extra):
    sample = tmp_path / "sample.csv"
    write(sample, ["arrival_s", "qwen_prompt_tokens", "qwen_response_tokens"], sample_rows)
    out = tmp_path / "out"
    subprocess.check_call([sys.executable, REPLAY, "--model", "none", "--sample", str(sample), "--backend", "simulate",
                           "--metrics", str(out / "m.json"), "--requests-out", str(out / "r.csv"),
                           "--timeline-out", str(out / "t.csv"), "--sample-ms", "0.5", *extra],
                          stdout=subprocess.DEVNULL, env=dict(os.environ, LIMO_KV_BYTES_PER_TOKEN="1"))
    return (json.loads((out / "m.json").read_text()), list(csv.DictReader(open(out / "r.csv"))),
            list(csv.DictReader(open(out / "t.csv"))))


def test_simulator_hand_case(tmp_path):
    # One request, 16-token prompt, 3 output tokens, 8 tokens per step, 1 ms per step:
    # steps 1-2 prefill (first token at 2 ms), steps 3-4 decode (finish at 4 ms).
    m, reqs, tl = replay(tmp_path, [[0, 16, 3]], "--policy", "mpk", "--kv-granularity", "16",
                         "--kv-pool-tokens", "64", "--max-running", "2", "--step-tokens", "8",
                         "--step-ms-base", "1", "--step-ms-per-token", "0")
    r = reqs[0]
    assert float(r["first_token_s"]) == 0.002 and float(r["finish_s"]) == 0.004
    assert r["finish_step"] == "4" and m["simulator"]["sim_steps"] == 4 and r["generated_tokens"] == "3"
    assert max(int(t["allocated_kv_tokens"]) for t in tl) == 32          # 18 live tokens -> two 16-token blocks
    assert max(int(t["live_kv_tokens"]) for t in tl) == 18


def test_fit_and_pool_limits(tmp_path):
    rows = [[0, 300, 300], [0.001, 100, 20], [0.002, 50, 10]]       # the first is 600 tokens in total
    m, reqs, tl = replay(tmp_path, rows, "--policy", "mpk", "--kv-granularity", "64", "--kv-pool-tokens", "128",
                         "--max-running", "8", "--max-total-tokens", "512")
    assert m["replay"]["dropped"] == 1 and m["replay"]["requests"] == 2 and m["replay"]["completed"] == 2
    assert all(int(t["allocated_kv_tokens"]) <= 128 for t in tl)
    assert all(int(t["allocated_kv_tokens"]) >= int(t["live_kv_tokens"]) for t in tl)
    m2, reqs2, _ = replay(tmp_path, rows, "--policy", "mpk", "--kv-granularity", "64", "--kv-pool-tokens", "1024",
                          "--fit", "clip", "--max-total-tokens", "512")
    assert m2["replay"]["clipped"] == 1 and int(reqs2[0]["prompt_tokens"]) + int(reqs2[0]["response_tokens"]) <= 512


def test_kvlog_validation(tmp_path):
    exp = tmp_path / "Qwen3-1.7B_110426"
    sim = exp / "tables" / "sim_mpk_kvlog"
    sim.mkdir(parents=True)
    (sim / "metrics.json").write_text(json.dumps({
        "system": "simulate_mpk", "memory": {"kv_granularity_tokens": 4096}, "simulator": {"sim_steps": 3},
        "replay": {"sample": "kvlog_8.csv", "requests": 2, "dropped": 0, "completed": 2, "makespan_s": 1,
                   "output_tokens_per_s": 1, "ttft_ms": {"p50": 1, "p95": 1}, "tpot_ms": {},
                   "live_kv_tokens": {"mean": 1, "peak": 2}, "allocated_kv_tokens": {"mean": 4096, "peak": 8192},
                   "kv_pool_tokens": 65536, "peak_pool_use_pct": 12.5, "mean_unused_in_allocated_pct": 99}}))
    write(sim / "requests.csv", ["prompt_tokens", "response_tokens", "finish_step"], [[100, 412, 2], [60, 452, 3]])
    log = exp / "tables" / "mpk_kvlog"
    log.mkdir(parents=True)
    write(log / "kv_events.csv", ["index", "type", "group", "request_slot", "page"],
          [[0, 3, -1, -1, -1], [1, 1, 0, 0, 5], [2, 1, 0, 1, 6], [3, 3, -1, -1, -1], [4, 3, -1, -1, -1],
           [5, 2, 0, 0, 5], [6, 3, -1, -1, -1], [7, 2, 0, 1, 6]])
    (exp / "tables" / "summary.csv").write_text("run\n")   # a plain file next to the run folders
    import shutil
    shutil.copytree(log, exp / "tables" / "mpk_kvlog_r1")      # every mpk_kvlog* run pairs with sim_<run>
    shutil.copytree(sim, exp / "tables" / "sim_mpk_kvlog_r1")
    subprocess.check_call([sys.executable, os.path.join(ROOT, "scripts", "analysis", "compare_replays.py"),
                           str(exp), str(tmp_path / "out")], stdout=subprocess.DEVNULL)
    assert json.loads((tmp_path / "out" / "kvlog_validation_r1.json").read_text())["real_mpk"]["steps"] == 4
    v = json.loads((tmp_path / "out" / "kvlog_validation.json").read_text())
    assert v["real_mpk"]["steps"] == 4 and v["real_mpk"]["peak_pages_held"] == 2
    assert v["real_mpk"]["freed_at_step"] == {"0": 3, "1": 4} and v["simulated"]["finish_step"] == {"0": 2, "1": 3}
    assert v["simulated"]["pages_per_request"] == {"0": 1, "1": 1}
    rows = list(csv.DictReader(open(tmp_path / "out" / "replay_comparison.csv")))
    assert rows[0]["run"] == "sim_mpk_kvlog" and rows[0]["simulated"] == "True"


def test_kvlog_follows_moved_requests(tmp_path):
    # Three requests in slots 0, 1, 2; request 0 finishes, requests 1 and 2 move down to slots 0 and 1.
    log = tmp_path / "kv_events.csv"
    write(log, ["index", "type", "group", "request_slot", "page"],
          [[0, 3, -1, -1, -1], [1, 1, 0, 0, 7], [2, 1, 0, 1, 8], [3, 1, 0, 2, 9], [4, 3, -1, -1, -1],
           [5, 2, 0, 0, 7], [6, 4, -1, 1, 0], [7, 4, -1, 2, 1], [8, 3, -1, -1, -1], [9, 2, 0, 1, 9],
           [10, 3, -1, -1, -1], [11, 2, 0, 0, 8]])
    sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))
    import compare_replays
    f = compare_replays.kv_log_facts(str(log))
    assert f["freed_at_step"] == {0: 2, 2: 3, 1: 4} and f["pages_per_request"] == {0: 1, 1: 1, 2: 1}
    assert f["peak_pages_held"] == 3 and f["steps"] == 4
