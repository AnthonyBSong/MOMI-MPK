"""MPK's generated offline scheduler, compiled for the host, with and without -DMPK_KV_ADMISSION.
Run: pytest tests/test_kv_admission.py   (needs the mirage submodule and a C++ compiler; no GPU)"""
import csv
import os
import shutil
import subprocess

import pytest

import test_mem_opt as tm
from test_mem_opt import kp, mo  # noqa: F401  (kp is a fixture)

ROOT = tm.ROOT
CUH = os.path.join(ROOT, "mirage", "include", "mirage", "persistent_kernel", "persistent_kernel.cuh")


def schedule(tmp_path, prompts, stops, slots, seq, block, pages, admission=False):
    """Run prepare_next_batch to the end. None if it trapped, else its KV events and what they add up to."""
    cxx = shutil.which("c++") or shutil.which("g++")
    if not cxx or not os.path.exists(CUH):
        pytest.skip("needs a C++ compiler and the mirage submodule")
    with open(CUH) as f:
        lines = f.read().split("\n")
    first = next(i for i, line in enumerate(lines) if line.startswith("#ifdef MPK_KV_EVENT_LOG"))
    last = next(i for i, line in enumerate(lines) if line.startswith("#ifdef MODE_ONLINE"))
    (tmp_path / "sched.inc").write_text("\n".join(lines[first:last]) + "\n")
    exe = str(tmp_path / f"sched_{pages}_{int(admission)}")
    subprocess.check_call(
        [cxx, "-std=c++17", "-O1", "-w", f"-I{tmp_path}", os.path.join(ROOT, "tests", "host_sched.cpp"),
         "-o", exe, f"-DMPK_MAX_NUM_BATCHED_REQUESTS={slots}", "-DMPK_MAX_NUM_BATCHED_TOKENS=8",
         f"-DMPK_MAX_SEQ_LENGTH={seq}", f"-DMPK_MAX_NUM_PAGES={pages}"]
        + ["-DMPK_KV_ADMISSION"] * admission)
    out = subprocess.run([exe, str(block), str(len(prompts))], capture_output=True, text=True, check=True,
                         input="".join(f"{p} {s}\n" for p, s in zip(prompts, stops))).stdout.split()
    if "TRAP" in out:
        return None
    events = [tuple(map(int, line.split(","))) for line in out[2:]]
    held = peak = 0
    for kind, *_ in events:
        held += {1: 1, 2: -1}.get(kind, 0)
        peak = max(peak, held)
    return {"unfinished": int(out[1]), "events": events, "held": peak,
            "steps": sum(e[0] == 3 for e in events) - 1}


def test_host_scheduler_reproduces_the_gpu_log(tmp_path):
    """Same events, page ids included, as the A100 run with 512 pages of 128 tokens."""
    run = "experiments/Qwen3-0.6B_110526/tables/w2_burst_typ_R8_page128/kv_events.csv"
    with open(os.path.join(ROOT, run)) as f:
        gpu = [tuple(int(e[k]) for k in ("type", "group", "request_slot", "page")) for e in csv.DictReader(f)]
    prompts, stops = mo.requests("window_typical_10min.csv", 512)
    assert schedule(tmp_path, prompts, stops, 8, 512, 128, 512)["events"] == gpu


@pytest.mark.parametrize("trace,seq,limit", [("window_typical_10min.csv", 4096, None),
                                             ("window_peak_10min.csv", 512, 256)])
def test_admission_waits_instead_of_trapping(kp, tmp_path, trace, seq, limit):  # noqa: F811
    prompts, stops = mo.requests(trace, seq, limit)
    plan = tm.one_stream(kp, 128)
    free = plan.replay_offline(prompts, stops, 8, seq, 8)
    unlimited = schedule(tmp_path, prompts, stops, 8, seq, 128, 8 * seq // 128)

    def no_page_ids(events):
        return [e[:3] if e[0] in (1, 2) else e for e in events]

    for pool in (free.reserved, seq // 128):  # never waits; one whole sequence
        want = plan.replay_offline(prompts, stops, 8, seq, 8, pool=pool)
        got = schedule(tmp_path, prompts, stops, 8, seq, 128, pool, admission=True)
        assert got["unfinished"] == 0 and got["held"] <= pool
        assert (got["held"], got["steps"]) == (want.held, want.steps)
        if pool == free.reserved:  # the schedule an unlimited pool gives
            assert no_page_ids(got["events"]) == no_page_ids(unlimited["events"])
    assert schedule(tmp_path, prompts, stops, 8, seq, 128, seq // 128) is None  # traps without admission
