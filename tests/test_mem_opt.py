# MPK's KV planner against the measured runs (week 2, and --mem-opt on 2026-12-04), and the savings table
# against its script.
# Run: pytest tests/test_mem_opt.py   (needs the mirage submodule checked out; no GPU, no MPK build)
import csv
import glob
import json
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis"))
import mem_opt_bench as bench  # noqa: E402
import mem_opt_savings as mo  # noqa: E402

RUNS = sorted(glob.glob(os.path.join(ROOT, "experiments", "*", "tables", "*", "kv_events.csv")))


@pytest.fixture(scope="module")
def kp():
    if not os.path.exists(os.path.join(ROOT, "mirage", "python", "mirage", "mpk", "kv_planner.py")):
        pytest.skip("mirage submodule not checked out")
    return mo.load_planner()


def one_stream(kp, block):
    return kp.plan_kv_groups([kp.KVSpec("attention", per_entry_bytes=4096, layer_ids=(0,),
                                        preferred_block_size=block, block_size_multiple_of=mo.KV_TILE)])


# Peak pages held and scheduler passes of each logged run on the A100.
@pytest.mark.parametrize("events", RUNS, ids=lambda p: "/".join(p.split(os.sep)[-4::2]))
def test_replay_matches_the_measured_kv_log(kp, events):
    with open(os.path.join(os.path.dirname(events), "metrics.json")) as f:
        args = json.load(f)["demo_args"]

    def arg(key, default=None):
        return args[args.index(key) + 1] if key in args else default

    seq, slots, rows, block = (int(arg(k, d)) for k, d in (
        ("--max-seq-length", 512), ("--max-num-batched-requests", 1), ("--max-num-batched-tokens", 8),
        ("--page-size", 4096)))
    limit = arg("--requests-limit")
    prompts, stops = mo.requests(os.path.basename(arg("--requests")), seq, limit and int(limit))
    pool = None
    if "pool" in bench.mem_opt_of(args):  # MPK chose the block and the pool, and admission is on
        run = os.path.basename(os.path.dirname(events))
        with open(os.path.join(ROOT, "experiments", "mem_opt_bench", "tables", "burstgpt.csv")) as f:
            row = next(r for r in csv.DictReader(f) if r["run"] == run)
        block, pool = int(float(row["kv_block_tokens"])), int(float(row["kv_pages"]))
    got = one_stream(kp, block).replay_offline(prompts, stops, slots, seq, rows, pool=pool)
    held = peak = passes = 0
    with open(events) as f:
        for e in csv.DictReader(f):  # 1 = page taken, 2 = page freed, 3 = scheduler pass
            held += {"1": 1, "2": -1}.get(e["type"], 0)
            peak = max(peak, held)
            passes += e["type"] == "3"
    assert (got.held, got.steps) == (peak, passes - 1)


def test_admission_keeps_the_schedule_at_the_reserved_pool(kp):
    prompts, stops = mo.requests("window_typical_10min.csv", 4096)
    plan = one_stream(kp, 128)
    free = plan.replay_offline(prompts, stops, 8, 4096, 8)
    assert plan.replay_offline(prompts, stops, 8, 4096, 8, pool=free.reserved) == free
    tight = plan.replay_offline(prompts, stops, 8, 4096, 8, pool=32)  # one whole sequence
    assert tight.held <= 32 and tight.steps > free.steps


def test_savings_table_is_what_the_script_writes(kp, tmp_path, monkeypatch):
    with open(os.path.join(ROOT, mo.OUT)) as f:
        committed = f.read()
    monkeypatch.setattr(mo, "OUT", os.path.relpath(tmp_path / "savings.csv", ROOT))
    mo.main()
    assert (tmp_path / "savings.csv").read_text() == committed
