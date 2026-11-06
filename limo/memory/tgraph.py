"""Parse and validate one MPK inference step. Python >= 3.8; no GPU packages.

python -m limo.memory.tgraph RUN_DIR OUT_DIR --mirage-root MIRAGE_DIR
"""
import argparse
import csv
import hashlib
import heapq
import json
import os
import re
import shlex
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

EVENT_INVALID_ID = 0x7ffffffffffffffe
TASK_INVALID_ID = 0x7fffffffffffffff
LOW_MASK = 0xffffffff
DTYPE_BYTES = {930: 1, 935: 1, 936: 1, 940: 2, 941: 2, 945: 2, 946: 2,
               950: 4, 955: 4, 956: 4, 960: 8, 965: 8, 966: 8}
CONTROL_TYPES = {0, 10}
LAUNCH_TYPES = {901, 902, 903}
END_TYPES = {910, 911}


class GraphError(ValueError):
    """An input graph cannot be interpreted safely."""


def task_id_parts(raw):
    return raw >> 32, raw & LOW_MASK


def event_id_parts(raw):
    return (raw >> 48) & 0xffff, (raw >> 32) & 0xffff, raw & LOW_MASK


def enum_names(header, enum):
    text = Path(header).read_text()
    match = re.search(r'enum\s+' + enum + r'\s*(?::[^\{]+)?\{(.*?)\}', text, re.S)
    if not match:
        raise GraphError('Missing enum %s in %s' % (enum, header))
    result = {}
    for name, value in re.findall(r'(\w+)\s*=\s*(0x[0-9a-fA-F]+|\d+)', match.group(1)):
        result[int(value, 0)] = name
    return result


def coalesce(spans):
    result = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return tuple(result)


@lru_cache(maxsize=8192)
def strided_spans(offset, dims, strides, itemsize):
    """Exact byte union; collapse dense axes before expanding sparse axes."""
    axes = sorted((s * itemsize, d) for d, s in zip(dims, strides) if d > 1)
    width = itemsize
    sparse = []
    for stride, dim in axes:
        if not sparse and stride <= width:
            width += (dim - 1) * stride
        else:
            sparse.append((stride, dim))
    spans = ((offset, offset + width),)
    for stride, dim in sparse:
        spans = coalesce((a + i * stride, b + i * stride)
                         for a, b in spans for i in range(dim))
    return spans


def compact_spans(spans):
    """Lossless [start, length, stride, count] runs, suitable for compact CSV."""
    runs = []
    i = 0
    while i < len(spans):
        start, end = spans[i]
        length = end - start
        stride = spans[i + 1][0] - start if i + 1 < len(spans) else 0
        j = i + 1
        while (j < len(spans) and spans[j][1] - spans[j][0] == length
               and spans[j][0] == start + (j - i) * stride):
            j += 1
        runs.append([start, length, stride if j - i > 1 else 0, j - i])
        i = j
    return runs


@dataclass(frozen=True)
class Access:
    base: str
    offset: int
    dtype: int
    dims: Tuple[int, ...]
    strides: Tuple[int, ...]

    @property
    def extent(self):
        if any(d == 0 for d in self.dims):
            return 0
        return DTYPE_BYTES[self.dtype] * (1 + sum((d - 1) * s
                                                for d, s in zip(self.dims, self.strides)))

    @property
    def spans(self):
        if not self.extent:
            return ()
        return strided_spans(self.offset, self.dims, self.strides, DTYPE_BYTES[self.dtype])


@dataclass
class Task:
    index: int
    task_type: int
    variant_id: int
    trigger_event: int
    dependent_event: int
    inputs: Tuple[Access, ...]
    outputs: Tuple[Access, ...]
    metadata: dict = field(default_factory=dict)


@dataclass
class Event:
    index: int
    event_type: int
    num_triggers: int
    first_task_id: int
    last_task_id: int


@dataclass
class Value:
    value_id: int
    tensor: str
    partition: int
    spans: Tuple[Tuple[int, int], ...]
    version: int
    producers: Tuple[int, ...]
    consumers: Tuple[int, ...]
    classification: str
    status: str = 'ok'

    @property
    def nbytes(self):
        return sum(b - a for a, b in self.spans)

    @property
    def accesses(self):
        return tuple(sorted(set(self.producers) | set(self.consumers)))


@dataclass
class TaskGraph:
    tasks: List[Task]
    events: List[Event]
    first_tasks: Tuple[int, ...]
    allocations: Dict[str, int]
    metadata: dict
    task_names: dict
    event_names: dict
    sources: dict
    guids: dict
    operator_edges: list
    predecessors: List[set]
    successors: List[set]
    topological_order: List[int]
    levels: List[int]
    ancestors: List[int]
    descendants: List[int]
    active_tasks: Tuple[int, ...]
    values: List[Value] = field(default_factory=list)
    diagnostics: List[dict] = field(default_factory=list)
    unresolved: set = field(default_factory=set)
    validation: dict = field(default_factory=dict)

    def reaches(self, a, b):
        return bool(self.descendants[a] & (1 << b))

    def category(self, name):
        if name not in self.allocations:
            return 'external'
        if re.search(r'_(qkv|gatedup)_proj$', name):
            return 'shuffled_weight_copy'
        if (re.search(r'^layer_\d+_.*(proj|norm|cache)$', name)
                or name in {'embed_tokens', 'lm_head', 'model_norm_weight'}):
            return 'persistent'
        if re.search(r'(profiler|metadata|nvshmem|runtime)', name, re.I):
            return 'runtime'
        return 'intermediate'


def _source(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def _access(raw, allocations):
    if raw['base_ptr'] == 'nullptr':
        return None
    a = Access(str(raw['base_ptr']), int(raw['offset']), int(raw['data_type']),
               tuple(raw['dims']), tuple(raw['strides']))
    if a.dtype not in DTYPE_BYTES:
        raise GraphError('Unsupported dtype %s for %s (packed types require explicit semantics)' % (a.dtype, a.base))
    if (len(a.dims) != len(a.strides) or a.offset < 0
            or any(not isinstance(d, int) or d < 0 for d in a.dims)
            or any(not isinstance(s, int) or s < 0 for s in a.strides)):
        raise GraphError('Invalid dimensions, strides, or offset for %s' % a.base)
    if a.base in allocations and a.offset + a.extent > allocations[a.base]:
        raise GraphError('Out-of-bounds access to %s: %s > %s' %
                         (a.base, a.offset + a.extent, allocations[a.base]))
    return a


def load_metadata(run_dir):
    """Successful compiles have metadata; failed compiles retain run/flag provenance."""
    run_dir = Path(run_dir)
    metadata_path = run_dir / 'kernel_metadata_rank0.json'
    record_path = run_dir.parent.parent / 'tables' / run_dir.name / 'run.json'
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    sources = {}
    if metadata_path.exists():
        sources['metadata'] = _source(metadata_path)
    if record_path.exists():
        sources['run_record'] = _source(record_path)
        record = json.loads(record_path.read_text())
        command = shlex.split(record.get('command', ''))
        for flag, key in [('--max-num-batched-tokens', 'max_num_batched_tokens'),
                          ('--max-num-batched-requests', 'max_num_batched_requests'),
                          ('--max-seq-length', 'max_seq_length'), ('--max-num-pages', 'max_num_pages'),
                          ('--page-size', 'page_size')]:
            if flag in command:
                index = command.index(flag)
                if index + 1 >= len(command):
                    raise GraphError('Missing recorded argument for %s' % flag)
                metadata.setdefault(key, int(command[index + 1]))
        text = '\n'.join(record.get('log_tail', []))
        for flag, key in [('MPK_TARGET_CC', 'cuda_cc'), ('MPK_MAX_NUM_BATCHED_TOKENS', 'max_num_batched_tokens'),
                          ('MPK_MAX_NUM_BATCHED_REQUESTS', 'max_num_batched_requests'),
                          ('MPK_MAX_SEQ_LENGTH', 'max_seq_length'), ('MPK_MAX_NUM_PAGES', 'max_num_pages')]:
            match = re.search(r'-D' + flag + r'=(\d+)', text)
            if match:
                metadata.setdefault(key, int(match.group(1)))
        topology = re.search(r'world_size\((\d+)\) rank\((\d+)\)', text)
        if topology:
            metadata.setdefault('world_size', int(topology.group(1)))
            metadata.setdefault('rank', int(topology.group(2)))
        for key in ('gpu', 'model', 'mirage_commit'):
            if key in record:
                metadata.setdefault(key, record[key])
        metadata['run_exit_code'] = record.get('exit_code')
    return metadata, sources


def load_graph(run_dir, mirage_root, guid_map=None, annotated_graph=None):
    """Read, validate, and derive range-level values for a single-rank graph."""
    run_dir, mirage_root = Path(run_dir), Path(mirage_root)
    graph_path = run_dir / 'task_graph_rank0.json'
    cuda_path = run_dir / 'test_rank0.cu'
    if not cuda_path.exists():
        cuda_path = run_dir / 'kernel_0.cu'
    header = mirage_root / 'include/mirage/persistent_kernel/runtime_header.h'
    sources = {k: _source(p) for k, p in [('task_graph', graph_path), ('cuda', cuda_path), ('header', header)]}
    raw = json.loads(graph_path.read_text())
    metadata, metadata_sources = load_metadata(run_dir)
    sources.update(metadata_sources)
    if metadata.get('world_size', 1) != 1 or metadata.get('rank', 0) != 0:
        raise GraphError('v1 supports rank 0 on one GPU only')
    allocations = {}
    for name, size in re.findall(r'cudaMalloc\(\s*&\s*(\w+)\s*,\s*(\d+)\s*\)', cuda_path.read_text()):
        if name in allocations and allocations[name] != int(size):
            raise GraphError('Conflicting allocation sizes for %s' % name)
        allocations[name] = int(size)
    tasks = []
    for i, t in enumerate(raw['all_tasks']):
        io = []
        for key in ('inputs', 'outputs'):
            io.append(tuple(a for x in t.get(key) or [] if (a := _access(x, allocations)) is not None))
        tasks.append(Task(i, t['task_type'], t.get('variant_id', 0),
                          t.get('trigger_event', EVENT_INVALID_ID),
                          t.get('dependent_event', EVENT_INVALID_ID), io[0], io[1],
                          {k: v for k, v in t.items() if k not in
                           {'task_type', 'variant_id', 'inputs', 'outputs', 'trigger_event', 'dependent_event'}}))
    events = [Event(i, e['event_type'], e['num_triggers'], e['first_task_id'], e['last_task_id'])
              for i, e in enumerate(raw['all_events'])]
    guids = {}
    guid_path = Path(guid_map) if guid_map else run_dir / 'tensor_guids.json'
    if guid_path.exists():
        guids = json.loads(guid_path.read_text())
        sources['guids'] = _source(guid_path)
    edges = []
    annotated_path = Path(annotated_graph) if annotated_graph else run_dir / 'annotated_graph.txt'
    if annotated_path.exists():
        sources['annotated_graph'] = _source(annotated_path)
        for line in annotated_path.read_text().splitlines():
            m = re.search(r'\[(\d+)\] (\d+):(\d+) -> (\d+):(\d+) guid=(\d+)(.*)', line)
            if m:
                eid, p, ps, c, cs, guid, flags = m.groups()
                edges.append({'edge': int(eid), 'producer_layer': int(p), 'producer_out_slot': int(ps),
                              'consumer_layer': int(c), 'consumer_in_slot': int(cs), 'guid': guid,
                              'tensor': guids.get(guid, ''), 'flags': flags.strip()})
    g = TaskGraph(tasks, events, tuple(raw.get('first_tasks', [])), allocations, metadata,
                  enum_names(header, 'TaskType'), enum_names(header, 'EventType'), sources,
                  guids, edges, [set() for _ in tasks], [set() for _ in tasks], [],
                  [-1] * len(tasks), [0] * len(tasks), [0] * len(tasks), ())
    _dependencies(g)
    _values(g)
    return g


def _dependencies(g):
    n = len(g.tasks)
    triggers, launches, waits = defaultdict(set), defaultdict(set), defaultdict(set)
    root_tasks = set()
    for raw in g.first_tasks:
        iteration, index = task_id_parts(raw)
        if raw == TASK_INVALID_ID or iteration != 0 or index >= n:
            raise GraphError('Invalid static first task ID %s' % raw)
        root_tasks.add(index)
    # BEGIN is a runtime-injected step root; first_tasks may list only embedding.
    root_tasks.update(t.index for t in g.tasks if t.task_type == 10)
    for t in g.tasks:
        for raw, target in [(t.trigger_event, triggers), (t.dependent_event, waits)]:
            if raw == EVENT_INVALID_ID:
                continue
            tag, owner, index = event_id_parts(raw)
            if tag or owner or index >= len(g.events):
                raise GraphError('Unsupported or invalid event ID %s in task %s' % (raw, t.index))
            target[index].add(t.index)
    for e in g.events:
        if e.num_triggers < 0:
            raise GraphError('Negative trigger count for event %s' % e.index)
        if e.event_type not in {900, 901, 902, 903, 910, 911}:
            raise GraphError('Unsupported event type %s' % e.event_type)
        if e.event_type == 911:  # termination is injected by the runtime
            if waits[e.index] or triggers[e.index]:
                raise GraphError('Termination event used inside one-step graph')
            continue
        if len(triggers[e.index]) != e.num_triggers:
            raise GraphError('Event %s trigger count mismatch: expected %s, found %s' %
                             (e.index, e.num_triggers, len(triggers[e.index])))
        if e.event_type in LAUNCH_TYPES:
            if (e.first_task_id < 0 or e.first_task_id > e.last_task_id or e.last_task_id > n):
                raise GraphError('Invalid task range for event %s' % e.index)
            launches[e.index].update(range(e.first_task_id, e.last_task_id))
        # EMPTY events retain stale launch ranges but only act as wait barriers.
        for consumer in launches[e.index] | waits[e.index]:
            for producer in triggers[e.index]:
                g.predecessors[consumer].add(producer)
                g.successors[producer].add(consumer)
    active = {t.index for t in g.tasks if t.task_type != 0}
    if any(g.predecessors[t.index] or g.successors[t.index] for t in g.tasks if t.task_type == 0):
        raise GraphError('Termination task participates in the one-step DAG')
    for t in active:
        if not g.predecessors[t] and t not in root_tasks:
            raise GraphError('Unreachable task %s has no launch or first-task path' % t)
    indegree = {i: len(g.predecessors[i]) for i in active}
    ready = [i for i in active if indegree[i] == 0]
    heapq.heapify(ready)
    while ready:
        t = heapq.heappop(ready)
        g.topological_order.append(t)
        g.levels[t] = max((g.levels[p] + 1 for p in g.predecessors[t]), default=0)
        for p in g.predecessors[t]:
            g.ancestors[t] |= g.ancestors[p] | (1 << p)
        for child in sorted(g.successors[t]):
            indegree[child] -= 1
            if indegree[child] == 0:
                heapq.heappush(ready, child)
    if len(g.topological_order) != len(active):
        raise GraphError('Cycle or unreachable tasks in one-step DAG')
    for t in reversed(g.topological_order):
        for child in g.successors[t]:
            g.descendants[t] |= g.descendants[child] | (1 << child)
    # Replay readiness using launch eligibility AND dependency satisfaction.
    enqueued = set(root_tasks)
    executed, fired = set(), set()
    for t in g.topological_order:
        if t not in enqueued:
            raise GraphError('Task %s has dependencies but is never enqueued' % t)
        executed.add(t)
        event = g.tasks[t].trigger_event
        if event == EVENT_INVALID_ID:
            continue
        event &= LOW_MASK
        if triggers[event] <= executed:
            fired.add(event)
            enqueued.update(launches[event])
    g.active_tasks = tuple(sorted(active))
    g.validation = {'status': 'ok', 'acyclic': True,
                    'reachable_computational_tasks': sum(g.tasks[t].task_type not in CONTROL_TYPES for t in executed),
                    'reachable_control_tasks': sum(g.tasks[t].task_type in CONTROL_TYPES for t in executed),
                    'triggered_events': len(fired), 'dependency_edges': sum(map(len, g.successors)),
                    'step_boundary_events': [e.index for e in g.events if e.event_type in END_TYPES]}


def _values(g):
    by_base = defaultdict(lambda: defaultdict(lambda: [set(), set()]))
    for t in g.tasks:
        if t.task_type in CONTROL_TYPES:
            continue
        for direction, accesses in enumerate((t.outputs, t.inputs)):
            for a in accesses:
                by_base[a.base][a][direction].add(t.index)
    partition = 0
    for base, patterns in sorted(by_base.items()):
        category = g.category(base)
        if category != 'intermediate':
            writers = tuple(sorted({t for sets in patterns.values() for t in sets[0]}))
            readers = tuple(sorted({t for sets in patterns.values() for t in sets[1]}))
            g.values.append(Value(len(g.values), base, partition, (), 0, writers, readers, category,
                                  'external_source' if not writers else 'persistent_storage'))
            partition += 1
            continue
        # Sweep unique access descriptors, not one descriptor per layer/occurrence.
        changes = defaultdict(list)
        entries = list(patterns.items())
        for pattern, (a, _) in enumerate(entries):
            for start, end in a.spans:
                changes[start].append((pattern, 1))
                changes[end].append((pattern, -1))
        signatures = defaultdict(list)
        active = set()
        points = sorted(changes)
        for i, point in enumerate(points):
            for pattern, delta in changes[point]:
                if delta > 0:
                    active.add(pattern)
                else:
                    active.discard(pattern)
            if not active or i + 1 == len(points):
                continue
            writers, readers = set(), set()
            for pattern in active:
                writers.update(entries[pattern][1][0])
                readers.update(entries[pattern][1][1])
            signatures[(tuple(sorted(writers)), tuple(sorted(readers)))].append((point, points[i + 1]))
        for (writers, readers), pieces in sorted(signatures.items()):
            spans = coalesce(pieces)
            ordered = sorted(writers, key=lambda t: (g.levels[t], t))
            bad = False

            def diagnose(kind, tasks):
                nonlocal bad
                bad = True
                g.unresolved.add(base)
                g.diagnostics.append({'kind': kind, 'tensor': base, 'partition': partition,
                                      'tasks': list(tasks), 'range_runs': compact_spans(spans)})

            is_chain = all(g.reaches(a, b) for a, b in zip(ordered, ordered[1:]))
            if not is_chain:
                diagnose('unordered_overlapping_writes', ordered)
            consumers = defaultdict(list)
            for reader in readers:
                if is_chain:
                    latest = next((w for w in reversed(ordered) if g.reaches(w, reader)), None)
                    maximal = [] if latest is None else [latest]
                else:
                    preceding = [w for w in ordered if g.reaches(w, reader)]
                    maximal = [w for w in preceding if not any(g.reaches(w, other) for other in preceding)]
                if len(maximal) != 1:
                    diagnose('uninitialized_read' if not maximal else 'ambiguous_read', [reader] + maximal)
                    continue
                writer = maximal[0]
                consumers[writer].append(reader)
                # Reusing the original storage must itself be ordered safely.
                following = ordered[ordered.index(writer) + 1:ordered.index(writer) + 2] if is_chain else ordered
                for other in following:
                    if other != writer and g.reaches(writer, other) and other != reader and not g.reaches(reader, other):
                        diagnose('unordered_read_overwrite', [writer, reader, other])
                        break
            for version, writer in enumerate(ordered, 1):
                g.values.append(Value(len(g.values), base, partition, spans, version, (writer,),
                                      tuple(consumers[writer]), category, 'unresolved' if bad else 'ok'))
            if not ordered:
                g.values.append(Value(len(g.values), base, partition, spans, 0, (), tuple(readers),
                                      category, 'unresolved'))
            partition += 1
    # Any unresolved partition disqualifies the entire base allocation.
    for value in g.values:
        if value.tensor in g.unresolved:
            value.status = 'unresolved'


def collapsed_graph(g):
    groups = defaultdict(list)
    for task in g.tasks:
        if task.task_type not in CONTROL_TYPES:
            groups[(g.levels[task.index], task.task_type, task.variant_id)].append(task.index)
    nodes, membership = [], {}
    for key, tasks in sorted(groups.items()):
        level, task_type, variant = key
        node_id = len(nodes)
        bounds = {}
        for tid in tasks:
            membership[tid] = node_id
            for a in g.tasks[tid].inputs + g.tasks[tid].outputs:
                current = bounds.setdefault(a.base, [a.offset, a.offset + a.extent])
                current[0] = min(current[0], a.offset)
                current[1] = max(current[1], a.offset + a.extent)
        nodes.append({'id': node_id, 'level': level,
                      'task_type': g.task_names.get(task_type, str(task_type)),
                      'variant_id': variant, 'task_ids': tasks, 'task_count': len(tasks),
                      'storage_bounds': bounds})
    edges = sorted({(membership[a], membership[b])
                    for a in membership for b in g.successors[a] if b in membership})
    return {'grouping': 'ASAP level, task type, variant (not transformer layer)',
            'storage_bounds_are_bounding_extents': True, 'nodes': nodes, 'edges': edges}


def analysis_kind(g):
    failed = g.metadata.get('run_exit_code') not in (None, 0)
    unsupported = (g.metadata.get('max_num_batched_tokens', 0) in (64, 512)
                   and g.metadata.get('cuda_cc') == 80)
    return 'static_only' if failed or unsupported else 'static_analysis'


def graph_summary(g):
    tensors = {a.base for t in g.tasks for a in t.inputs + t.outputs}
    return {'schema_version': 1, 'num_tasks': len(g.tasks), 'num_events': len(g.events),
            'num_tensors_referenced': len(tensors),
            'num_computational_tasks': sum(t.task_type not in CONTROL_TYPES for t in g.tasks),
            'control_tasks': [{'task_id': t.index, 'task_type': g.task_names.get(t.task_type, str(t.task_type))}
                              for t in g.tasks if t.task_type in CONTROL_TYPES],
            'tasks_by_type': dict(sorted(Counter(g.task_names.get(t.task_type, str(t.task_type)) for t in g.tasks).items())),
            'first_tasks': list(g.first_tasks), 'validation': g.validation,
            'num_values': len(g.values), 'unresolved_tensors': sorted(g.unresolved),
            'diagnostics': g.diagnostics, 'metadata': g.metadata, 'sources': g.sources,
            'allocations': dict(sorted(g.allocations.items())),
            'operator_edges': g.operator_edges, 'collapsed_graph': collapsed_graph(g),
            'analysis_kind': analysis_kind(g)}


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def write_graph(g, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / 'graph.json', graph_summary(g))
    with (out_dir / 'values.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['value_id', 'tensor', 'partition', 'version', 'range_runs', 'bytes',
                         'producer_tasks', 'consumer_tasks', 'classification', 'status'])
        for v in g.values:
            writer.writerow([v.value_id, v.tensor, v.partition, v.version,
                             json.dumps(compact_spans(v.spans), separators=(',', ':')), v.nbytes,
                             ' '.join(map(str, v.producers)), ' '.join(map(str, v.consumers)),
                             v.classification, v.status])


def parser(description=None):
    p = argparse.ArgumentParser(description=description or __doc__)
    p.add_argument('run_dir')
    p.add_argument('out_dir')
    p.add_argument('--mirage-root', default=os.environ.get('MIRAGE_HOME', 'mirage'))
    p.add_argument('--guid-map')
    p.add_argument('--annotated-graph')
    return p


def main():
    args = parser().parse_args()
    try:
        graph = load_graph(args.run_dir, args.mirage_root, args.guid_map, args.annotated_graph)
        write_graph(graph, args.out_dir)
    except (GraphError, OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise SystemExit('Graph analysis failed: %s' % exc)
    print(json.dumps({'tasks': len(graph.tasks), 'events': len(graph.events),
                      'values': len(graph.values), 'diagnostics': len(graph.diagnostics)}))


if __name__ == '__main__':
    main()
