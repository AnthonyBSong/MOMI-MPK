"""Tests for limo/trace.py on hand-built inputs. Requires: Python 3.10+, numpy, pytest. No GPU."""
import numpy as np

from limo.trace import decode_profile, kv_replay, unwrap32


def entry(slot, ttype, kind, ts, no=0):
    tag = (no << 19) | (slot << 11) | (ttype << 2) | kind
    return np.uint64((ts << 32) | tag)


def build(entries_by_slot, num_slots, max_entries, ids=None):
    """Lay entries out like the kernel: entry k of slot s at 1 + s + k * num_slots."""
    buf = np.zeros(2 * max_entries, dtype=np.uint64)
    buf[0] = np.uint64((1 << 32) | num_slots)
    for s, es in entries_by_slot.items():
        for k, e in enumerate(es):
            buf[1 + s + k * num_slots] = e
            if ids and (s, k) in ids:
                buf[1 + s + k * num_slots + max_entries] = np.uint64(ids[(s, k)])
    return buf


def test_unwrap32():
    assert unwrap32(np.array([4294967290, 5, 10])).tolist() == [4294967290, 4294967301, 4294967306]


def test_decode_profile_pairs_slots_wrap_and_ids():
    W, S, N = 2, 1, 64
    wrap = (1 << 32) - 100
    entries = {
        0: [entry(0, 101, 0, wrap), entry(0, 101, 1, wrap + 50), entry(0, 102, 0, 20), entry(0, 102, 1, 70)],
        1: [entry(1, 103, 0, wrap + 10), entry(1, 103, 1, wrap + 90)],
        2: [entry(2, 204, 0, wrap + 5), entry(2, 204, 1, wrap + 8)],  # scheduler slot
    }
    ids = {(0, 0): (3 << 32) | 7, (0, 2): (3 << 32) | 8, (1, 0): (4 << 32) | 9}
    buf = build(entries, W + S, N, ids)
    names = {101: "A", 102: "B", 103: "C", 204: "TASK_SCHD_PREPARE_BATCH"}
    tasks, steps, meta = decode_profile({"buffer": buf, "max_entries": N, "task_id_offset": N,
                                         "num_workers": W}, names)
    assert meta["tasks"] == 3 and meta["scheduling_passes"] == 1 and not meta["buffer_full"]
    b = next(t for t in tasks if t["task_type"] == "B")
    assert b["begin_ns"] == 120 and b["end_ns"] == 170  # after the 32-bit wrap
    assert (b["task_index"], b["iteration"]) == (8, 3)
    c = next(t for t in tasks if t["task_type"] == "C")
    assert c["begin_ns"] == 10 and c["task_index"] == 9
    assert steps[0]["role"] == "scheduler" and steps[0]["begin_ns"] == 5 and "task_index" not in steps[0]


def test_kv_replay_live_pages_and_moves():
    # pass 0: alloc page 3 (slot 0) and page 4 (slot 1); pass 1: slot 1 moves to slot 0... after slot 0 frees.
    ev = [(3, -1, -1, -1), (1, 0, 0, 3), (1, 0, 1, 4),
          (3, -1, -1, -1), (2, 0, 0, 3), (4, -1, 1, 0),
          (3, -1, -1, -1), (2, 0, 0, 4),
          (3, -1, -1, -1)]
    passes, ivs = kv_replay(ev)
    assert [p["live_pages"] for p in passes] == [2, 1, 0, 0]
    assert sorted((i["page"], i["alloc_pass"], i["free_pass"]) for i in ivs) == [(3, 0, 1), (4, 0, 2)]


def test_short_profile_starts_on_both_sides_of_timer_wrap():
    slots, capacity = 3, 32
    wrap = (1 << 32) - 80
    entries = {
        0: [entry(0, 101, 0, wrap + 40), entry(0, 101, 1, 12)],
        1: [entry(1, 102, 0, 16), entry(1, 102, 1, 32)],
        2: [entry(2, 204, 0, wrap), entry(2, 204, 1, wrap + 20)],
    }
    tasks, steps, _ = decode_profile({"buffer": build(entries, slots, capacity), "max_entries": capacity,
                                      "num_workers": 2, "run_time_ms": 0.001},
                                     {204: "TASK_SCHD_PREPARE_BATCH"})
    assert steps[0]["begin_ns"] == 0
    assert [(t["begin_ns"], t["end_ns"]) for t in tasks] == [(40, 92), (96, 112)]
