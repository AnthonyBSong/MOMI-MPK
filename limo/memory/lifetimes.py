"""Versioned lifetimes and verified analytical pools. Python >= 3.8, CPU only.

python -m limo.memory.lifetimes RUN_DIR OUT_DIR --mirage-root MIRAGE_DIR
"""
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .tgraph import (GraphError, analysis_kind, compact_spans, load_graph,
                     parser, write_graph, write_json)

ALIGNMENT = 256


def align(n):
    return (n + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


@dataclass
class LifetimeAnalysis:
    graph: object
    intervals: list
    live_bytes: list
    offsets: dict
    conflicts: dict
    summary: dict


def _access_masks(g, values):
    # Values sharing a producer must have the SAME ordering direction relative
    # to any other value. Union their readers to prove the identical condition
    # without materializing a large bitset for every tiled row.
    by_producers = defaultdict(set)
    for value in values:
        by_producers[value.producers].update(value.accesses)
    signatures = sorted(tuple(sorted(tasks)) for tasks in by_producers.values())
    result = []
    all_tasks = (1 << len(g.tasks)) - 1
    for tasks in signatures:
        mask = 0
        after = all_tasks
        for t in tasks:
            mask |= 1 << t
            after &= g.descendants[t]
        result.append((mask, after))
    return result


def may_overlap(a_masks, b_masks):
    """A proof must order every access, in one direction, for EACH value pair."""
    return any(not ((a & after_b) == a or (b & after_a) == b)
               for a, after_a in a_masks for b, after_b in b_masks)


def verify_pool(g, offsets, conflicts):
    for name, offset in offsets.items():
        if offset < 0 or offset % ALIGNMENT:
            raise GraphError('Unaligned pool offset for %s' % name)
    names = sorted(offsets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlaps = (offsets[a] < offsets[b] + g.allocations[b]
                        and offsets[b] < offsets[a] + g.allocations[a])
            if overlaps and b in conflicts[a]:
                raise GraphError('Unsafe pool overlap: %s / %s' % (a, b))
    return True


def analyze_lifetimes(graph):
    g = graph
    intervals, by_tensor = [], defaultdict(list)
    for v in g.values:
        if v.classification != 'intermediate' or v.status != 'ok':
            continue
        start = min(g.levels[t] for t in v.producers)
        end = max(g.levels[t] for t in v.accesses)
        intervals.append({'value': v, 'start_level': start, 'end_level': end})
        by_tensor[v.tensor].append(v)
    # Disjoint partitions can overlap their OWN versions at an in-place task.
    # Count that storage once via a per-partition reference count.
    changes = defaultdict(list)
    sizes = {}
    for interval in intervals:
        v = interval['value']
        sizes[v.partition] = v.nbytes
        changes[interval['start_level']].append((v.partition, 1))
        changes[interval['end_level'] + 1].append((v.partition, -1))
    refs, total = defaultdict(int), 0
    live = []
    for level in range(max(g.levels, default=0) + 1):
        for part, delta in changes[level]:
            old = refs[part]
            refs[part] += delta
            if old == 0 and refs[part] > 0:
                total += sizes[part]
            elif old > 0 and refs[part] == 0:
                total -= sizes[part]
        live.append(total)
    eligible = sorted(by_tensor)
    masks = {name: _access_masks(g, by_tensor[name]) for name in eligible}
    # If one task accesses both bases they may never alias in v1.
    base_masks = {name: 0 for name in eligible}
    for name in eligible:
        for mask, _ in masks[name]:
            base_masks[name] |= mask
    conflicts = {name: set() for name in eligible}
    for i, a in enumerate(eligible):
        for b in eligible[i + 1:]:
            if base_masks[a] & base_masks[b] or may_overlap(masks[a], masks[b]):
                conflicts[a].add(b)
                conflicts[b].add(a)
    offsets = {}
    for name in sorted(eligible, key=lambda name: (-g.allocations[name], name)):
        forbidden = sorted((offsets[other], offsets[other] + g.allocations[other])
                           for other in offsets if other in conflicts[name])
        offset = 0
        for start, end in forbidden:
            if offset + g.allocations[name] <= start:
                break
            if offset < end:
                offset = align(end)
        offsets[name] = offset
    verify_pool(g, offsets, conflicts)
    excluded = []
    for name, size in sorted(g.allocations.items()):
        if name in offsets:
            continue
        category = g.category(name)
        reason = ('unresolved_accesses' if name in g.unresolved else
                  'unused' if category == 'intermediate' else category)
        excluded.append({'tensor': name, 'bytes': size, 'reason': reason})
    peak = max(live, default=0)
    summary = {
        'schema_version': 1,
        'status': 'partial' if g.unresolved else 'ok',
        'analysis_kind': analysis_kind(g),
        'total_intermediate_allocation_bytes': sum(s for n, s in g.allocations.items() if g.category(n) == 'intermediate'),
        'eligible_allocation_bytes': sum(g.allocations[n] for n in eligible),
        'asap_peak_live_bytes': peak,
        'asap_peak_level': live.index(peak) if live else None,
        'asap_peak_label': 'peak live bytes under an ASAP level schedule (resolved intermediate storage only)',
        'asap_peak_is_runtime_bound': False,
        'greedy_pool_bytes': align(max((offsets[n] + g.allocations[n] for n in offsets), default=0)),
        'alignment_bytes': ALIGNMENT,
        'pool_verified': True,
        'num_intermediate_values': len(intervals),
        'num_pool_allocations': len(offsets),
        'excluded_allocations': excluded,
        'unresolved_tensors': sorted(g.unresolved),
        'diagnostic_count': len(g.diagnostics),
        'sources': g.sources,
    }
    return LifetimeAnalysis(g, intervals, live, offsets, conflicts, summary)


def write_analysis(result, out_dir):
    out_dir = Path(out_dir)
    write_graph(result.graph, out_dir)
    write_json(out_dir / 'memory_summary.json', result.summary)
    write_json(out_dir / 'pool_plan.json', {
        'schema_version': 1, 'analysis_only': True, 'alignment_bytes': ALIGNMENT,
        'pool_bytes': result.summary['greedy_pool_bytes'], 'verified': True,
        'allocations': {name: {'offset': offset, 'bytes': result.graph.allocations[name]}
                        for name, offset in sorted(result.offsets.items())},
        'may_overlap': {name: sorted(others) for name, others in sorted(result.conflicts.items())}})
    with (out_dir / 'lifetimes.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['value_id', 'tensor', 'partition', 'version', 'range_runs', 'bytes',
                    'writer_tasks', 'reader_tasks', 'start_level', 'end_level'])
        for row in result.intervals:
            v = row['value']
            w.writerow([v.value_id, v.tensor, v.partition, v.version,
                        json.dumps(compact_spans(v.spans), separators=(',', ':')), v.nbytes,
                        ' '.join(map(str, v.producers)), ' '.join(map(str, v.consumers)),
                        row['start_level'], row['end_level']])
    with (out_dir / 'live_bytes.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['topological_level', 'resolved_intermediate_live_bytes'])
        w.writerows(enumerate(result.live_bytes))


def main():
    args = parser(__doc__).parse_args()
    try:
        g = load_graph(args.run_dir, args.mirage_root, args.guid_map, args.annotated_graph)
        result = analyze_lifetimes(g)
        write_analysis(result, args.out_dir)
    except (GraphError, OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise SystemExit('Lifetime analysis failed: %s' % exc)
    print(json.dumps({k: result.summary[k] for k in ('status', 'total_intermediate_allocation_bytes',
                     'eligible_allocation_bytes', 'asap_peak_live_bytes', 'greedy_pool_bytes')}))


if __name__ == '__main__':
    main()
