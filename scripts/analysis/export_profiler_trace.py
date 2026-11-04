"""Re-export a saved MPK profiler buffer (profiler_raw.pt) to Perfetto + per-task CSV.

Requires: env from scripts/setup/env.sh (imports mirage + torch), no GPU. Usage:
    python export_profiler_trace.py <profiler_raw.pt> <out_stem>
Writes <out_stem>.perfetto-trace and <out_stem>.csv (both gitignored; keep them in traces/).

Works around an MPK profiler bug on A100: the worker kernel (96 blocks) and the
scheduler kernel both run PROFILER_INIT, and the scheduler's launch overwrites
the buffer header's num_blocks (12), so MPK's exporter builds tracks for only
12 blocks and dies with KeyError((12, 0)). Here num_blocks is inferred from the
block ids actually present in the event tags.
"""
import csv
import sys

import torch
from mirage.mpk import profiler_persistent as pp

_orig_decode = pp._decode_events


def _fixed_decode(buf):
    events = _orig_decode(buf)
    _, num_blocks, num_groups = next(events)
    rest = list(events)
    inferred = max(e[0] for e in rest) + 1
    if inferred != num_blocks:
        print(f"header num_blocks={num_blocks}, inferred from tags={inferred}")
    yield ("__header__", max(num_blocks, inferred), num_groups)
    yield from rest


pp._decode_events = _fixed_decode


def export_csv_tolerant(buf, file_name):
    """Like pp.export_to_csv, but skips unpaired events instead of raising.
    The scheduler kernel shares the buffer with a different stride, so a few
    worker entries get overwritten; those show up as unpaired BEGIN/END."""
    events = pp._decode_events(buf)
    next(events)
    pending, rows = {}, []
    dropped_begin = dropped_end = 0
    for block_idx, group_idx, event_idx, event_no, event_type, ts in events:
        key = (block_idx, group_idx, event_idx)
        name = pp.event_name_list.get(event_idx, f"UNKNOWN_{event_idx}")
        if event_type == pp.EventType.kBegin.value:
            if key in pending:
                dropped_begin += 1
            pending[key] = (event_no, ts)
        elif event_type == pp.EventType.kEnd.value:
            if key not in pending:
                dropped_end += 1
                continue
            begin_no, begin_ts = pending.pop(key)
            rows.append((event_idx, name, block_idx, group_idx, begin_no,
                         begin_ts, ts, (ts - begin_ts) & 0xFFFFFFFF))
        elif event_type == pp.EventType.kInstant.value:
            rows.append((event_idx, name, block_idx, group_idx, event_no, ts, ts, 0))
    dropped_begin += len(pending)
    with open(file_name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_type_id", "task_type_name", "block_idx", "group_idx",
                    "event_no", "begin_ts", "end_ts", "duration_ns"])
        w.writerows(rows)
    print(f"paired rows={len(rows)}  unpaired BEGIN={dropped_begin}  unpaired END={dropped_end}")


def main():
    raw, stem = sys.argv[1], sys.argv[2]
    buf = torch.load(raw)
    pp.export_to_perfetto_trace(buf, stem + ".perfetto-trace")
    print("wrote", stem + ".perfetto-trace")
    export_csv_tolerant(buf, stem + ".csv")
    print("wrote", stem + ".csv")


if __name__ == "__main__":
    main()
