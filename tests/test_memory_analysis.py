"""CPU-only dependency, versioning, lifetime and pooling acceptance tests."""
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from limo.memory.tgraph import (EVENT_INVALID_ID, GraphError, compact_spans, event_id_parts,
                         load_graph, strided_spans, task_id_parts, write_graph)
from limo.memory.lifetimes import analyze_lifetimes, verify_pool, write_analysis
from limo.memory.timeline import qwen3_layer_tasks, reconstruct


def io(name, offset=0, dims=(4,), strides=(1,), dtype=941):
    return {'base_ptr': name, 'offset': offset, 'data_type': dtype,
            'dims': list(dims), 'strides': list(strides)}


@pytest.fixture
def make_graph(tmp_path):
    def make(specs, sizes=None, deps=None, shared_triggers=None):
        # All computations are launched by BEGIN and wait on independent barriers.
        specs = [dict(s) for s in specs]
        n = len(specs) + 2
        events = [{'event_type': 911, 'num_triggers': 1, 'first_task_id': 0, 'last_task_id': 0},
                  {'event_type': 903, 'num_triggers': 1, 'first_task_id': 2, 'last_task_id': n}]
        events.extend({'event_type': 900, 'num_triggers': 1, 'first_task_id': 0, 'last_task_id': 0}
                      for _ in specs)
        tasks = [{'task_type': 0, 'inputs': None, 'outputs': None,
                  'trigger_event': EVENT_INVALID_ID, 'dependent_event': EVENT_INVALID_ID},
                 {'task_type': 10, 'inputs': None, 'outputs': None,
                  'trigger_event': 1, 'dependent_event': EVENT_INVALID_ID}]
        for i, spec in enumerate(specs, 2):
            tasks.append({'task_type': 119, 'variant_id': 0, 'inputs': [], 'outputs': [],
                          'trigger_event': (shared_triggers or {}).get(i, i),
                          'dependent_event': (deps or {}).get(i, EVENT_INVALID_ID), **spec})
        counts = {}
        for t in tasks[2:]:
            e = t['trigger_event']
            if e != EVENT_INVALID_ID:
                counts[e] = counts.get(e, 0) + 1
        for e in range(2, n):
            events[e]['num_triggers'] = counts.get(e, 0)
        run = tmp_path / 'run'
        run.mkdir(exist_ok=True)
        (run / 'task_graph_rank0.json').write_text(json.dumps({'all_tasks': tasks, 'all_events': events,
                                                            'first_tasks': []}))
        (run / 'test_rank0.cu').write_text('\n'.join('cudaMalloc(&%s, %s);' % x for x in (sizes or {}).items()))
        (run / 'kernel_metadata_rank0.json').write_text(json.dumps({'world_size': 1, 'rank': 0}))
        mirage = tmp_path / 'mirage'
        header = mirage / 'include/mirage/persistent_kernel/runtime_header.h'
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text('enum TaskType {\n TASK_TERMINATE = 0,\n TASK_BEGIN_TASK_GRAPH = 10,\n TASK_RMS_NORM = 119,\n};\n'
                          'enum EventType {\n EVENT_EMPTY = 900,\n EVENT_LAUNCH_TASKS = 901,\n'
                          ' EVENT_LAUNCH_MASSIVE_TASKS = 902,\n EVENT_LAUNCH_DEPENDENT_TASKS = 903,\n'
                          ' EVENT_END_OF_TASK_GRAPH = 910,\n EVENT_TERMINATION = 911,\n};\n')
        return run, mirage
    return make


def load(case):
    return load_graph(*case)


def test_ids_and_exact_strides():
    assert task_id_parts((7 << 32) | 23) == (7, 23)
    assert event_id_parts((0x1e00 << 48) | (3 << 32) | 9) == (0x1e00, 3, 9)
    spans = strided_spans(2, (3, 2), (4, 1), 2)
    assert spans == ((2, 6), (10, 14), (18, 22))
    assert compact_spans(spans) == [[2, 4, 8, 3]]
    assert strided_spans(0, (2, 3), (3, 1), 2) == ((0, 12),)
    assert strided_spans(0, (2, 2), (0, 1), 2) == ((0, 4),)


def test_fanout_fanin_waits_and_half_open_launch(make_graph):
    case = make_graph([
        {'outputs': [io('x'), io('y')]},
        {'inputs': [io('x')], 'outputs': [io('z')]},
        {'inputs': [io('y')], 'outputs': [io('w')]},
        {'inputs': [io('z'), io('w')], 'outputs': [io('q')]},
    ], {n: 8 for n in 'xyzwq'}, deps={3: 2, 4: 2, 5: 3}, shared_triggers={4: 3})
    g = load(case)
    assert g.predecessors[5] == {1, 3, 4}
    assert g.reaches(2, 5) and not g.reaches(3, 4)
    assert g.validation['reachable_computational_tasks'] == 4
    assert g.events[1].last_task_id == len(g.tasks)
    assert g.diagnostics == []
    assert g.levels[3] == g.levels[4]


def test_launch_event_and_empty_stale_range(make_graph):
    run, mirage = make_graph([{}, {}], deps={3: 2})
    raw = json.loads((run / 'task_graph_rank0.json').read_text())
    raw['all_events'][1]['last_task_id'] = 3
    raw['all_events'][2].update(event_type=901, first_task_id=3, last_task_id=4)
    (run / 'task_graph_rank0.json').write_text(json.dumps(raw))
    assert load_graph(run, mirage).reaches(2, 3)
    raw['all_events'][2]['event_type'] = 900
    (run / 'task_graph_rank0.json').write_text(json.dumps(raw))
    with pytest.raises(GraphError, match='never enqueued'):
        load_graph(run, mirage)


def test_versions_and_in_place_union(make_graph):
    g = load(make_graph([
        {'outputs': [io('x')]},
        {'inputs': [io('x')]},
        {'inputs': [io('x')], 'outputs': [io('x')]},
        {'inputs': [io('x')]},
    ], {'x': 8}, deps={3: 2, 4: 3, 5: 4}))
    values = [v for v in g.values if v.tensor == 'x']
    assert [(v.producers, v.consumers) for v in values] == [((2,), (3, 4)), ((4,), (5,))]
    a = analyze_lifetimes(g)
    assert max(a.live_bytes) == 8  # inclusive old/new at task 4 count the base once
    assert a.summary['greedy_pool_bytes'] == 256


def test_timed_ranges_count_in_place_versions_once(make_graph):
    graph = load(make_graph([
        {'inputs': [io('layer_0_weight')], 'outputs': [io('x')]},
        {'inputs': [io('x')], 'outputs': [io('x')]},
        {'inputs': [io('x'), io('layer_1_weight')]},
    ], {'x': 16}, deps={3: 2, 4: 3}))
    tasks = []
    for iteration in (1, 2):
        for tid, start, stop in [(2, 10, 15), (3, 17, 25), (4, 27, 30)]:
            offset = (iteration - 1) * 40
            tasks.append({'role': 'worker', 'task_type_id': 119, 'task_type': 'TASK_RMS_NORM',
                          'task_index': tid, 'iteration': iteration, 'begin_ns': start + offset,
                          'end_ns': stop + offset})
    tasks.append({'role': 'worker', 'task_type_id': 201, 'task_type': 'TASK_SCHD_EVENTS'})
    passes = [{'begin_ns': t, 'end_ns': t + 2} for t in (0, 40, 80)]
    samples, steps, layers = reconstruct(graph, tasks, passes, 1, 2, qwen3_layer_tasks(graph))
    assert [s['phase'] for s in steps] == ['prefill', 'decode']
    assert [(s['time_ns'], s['live_bytes']) for s in samples] == [(10, 8), (30, 0), (50, 8), (70, 0)]
    assert steps[0]['mean_live_bytes'] == steps[0]['peak_live_bytes'] == 8
    assert steps[0]['allocated_bytes'] == 16
    assert [(w['layer'], w['begin_ns'], w['end_ns']) for w in layers[:2]] == [('0', 10, 25), ('1', 27, 30)]
    assert [w['mean_live_bytes'] for w in layers] == [8, 8, 8, 8]
    with pytest.raises(GraphError, match='missing tasks'):
        reconstruct(graph, tasks[1:], passes, 1, 2)


def test_partial_rewrite_and_view_offsets(make_graph):
    g = load(make_graph([
        {'outputs': [io('x')]},
        {'outputs': [io('x', offset=4, dims=(2,))]},
        {'inputs': [io('x')]},
    ], {'x': 8}, deps={3: 2, 4: 3}))
    assert not g.diagnostics
    assert {(v.spans, v.producers, v.consumers) for v in g.values} == {
        (((0, 4),), (2,), (4,)), (((4, 8),), (2,), ()), (((4, 8),), (3,), (4,))}
    assert analyze_lifetimes(g).summary['asap_peak_live_bytes'] == 8


def test_strided_tiles_do_not_invent_overlap(make_graph):
    g = load(make_graph([
        {'outputs': [io('x', dims=(2, 2), strides=(4, 1))]},
        {'outputs': [io('x', offset=4, dims=(2, 2), strides=(4, 1))]},
        {'inputs': [io('x', dims=(2, 4), strides=(4, 1))]},
    ], {'x': 16}, deps={4: 2}, shared_triggers={3: 2}))
    assert not g.diagnostics
    assert sum(v.nbytes for v in g.values) == 16


def test_unordered_writes_and_ambiguous_read_excluded(make_graph):
    g = load(make_graph([
        {'outputs': [io('x')]}, {'outputs': [io('x')]}, {'inputs': [io('x')]},
    ], {'x': 8}, deps={4: 2}, shared_triggers={3: 2}))
    kinds = {d['kind'] for d in g.diagnostics}
    assert {'unordered_overlapping_writes', 'ambiguous_read'} <= kinds
    a = analyze_lifetimes(g)
    assert a.summary['status'] == 'partial' and not a.offsets


def test_uninitialized_and_unordered_overwrite(make_graph):
    g = load(make_graph([{'inputs': [io('x')]}], {'x': 8}))
    assert g.diagnostics[0]['kind'] == 'uninitialized_read'
    g = load(make_graph([
        {'outputs': [io('x')]}, {'inputs': [io('x')]}, {'outputs': [io('x')]},
    ], {'x': 8}, deps={3: 2, 4: 2}))
    assert 'unordered_read_overwrite' in {d['kind'] for d in g.diagnostics}


def test_pool_peak_alignment_and_same_task_overlap(make_graph):
    g = load(make_graph([
        {'outputs': [io('a')]},
        {'inputs': [io('a')], 'outputs': [io('b')]},
        {'inputs': [io('b')]},
        {'outputs': [io('c')]},
    ], {'a': 8, 'b': 8, 'c': 8, 'unused': 8, 'layer_0_qkv_proj': 32}, deps={3: 2, 4: 3, 5: 4}))
    a = analyze_lifetimes(g)
    assert a.summary['asap_peak_live_bytes'] == 16
    assert a.offsets == {'a': 0, 'b': 256, 'c': 0}
    assert a.summary['greedy_pool_bytes'] == 512
    assert a.summary['eligible_allocation_bytes'] == 24
    assert verify_pool(g, a.offsets, a.conflicts)
    with pytest.raises(GraphError, match='Unsafe'):
        verify_pool(g, {'a': 0, 'b': 0}, a.conflicts)
    with pytest.raises(GraphError, match='Unaligned'):
        verify_pool(g, {'a': 1}, a.conflicts)


def test_parallel_branches_never_alias_even_if_toposort_separates(make_graph):
    g = load(make_graph([
        {'outputs': [io('a')]}, {'inputs': [io('a')]},
        {'outputs': [io('b')]}, {'inputs': [io('b')]},
    ], {'a': 8, 'b': 8}, deps={3: 2, 5: 4}))
    assert g.topological_order.index(3) < g.topological_order.index(4)
    assert not g.reaches(3, 4)
    a = analyze_lifetimes(g)
    assert a.offsets['a'] != a.offsets['b']


def test_topological_order_not_task_number(make_graph):
    g = load(make_graph([{'inputs': [io('x')]}, {'outputs': [io('x')]}], {'x': 8}, deps={2: 3}))
    assert g.topological_order == [1, 3, 2]
    assert not g.diagnostics


@pytest.mark.parametrize('change,match', [
    ('cycle', 'Cycle'), ('trigger', 'trigger count mismatch'), ('event_id', 'event ID'),
    ('task_id', 'first task ID'), ('bounds', 'Out-of-bounds'), ('dtype', 'Unsupported dtype'),
])
def test_invalid_graphs_fail_clearly(make_graph, change, match):
    run, mirage = make_graph([{'outputs': [io('x')]}, {'inputs': [io('x')]}], {'x': 8}, deps={3: 2})
    p = run / 'task_graph_rank0.json'
    raw = json.loads(p.read_text())
    if change == 'cycle':
        raw['all_tasks'][2]['dependent_event'] = 3
    elif change == 'trigger':
        raw['all_events'][2]['num_triggers'] = 2
    elif change == 'event_id':
        raw['all_tasks'][2]['dependent_event'] = (1 << 32) | 2
    elif change == 'task_id':
        raw['first_tasks'] = [0x7fffffffffffffff]
    elif change == 'bounds':
        raw['all_tasks'][2]['outputs'][0]['offset'] = 1
    elif change == 'dtype':
        raw['all_tasks'][2]['outputs'][0]['data_type'] = 925
    p.write_text(json.dumps(raw))
    with pytest.raises(GraphError, match=match):
        load_graph(run, mirage)


def test_external_source_and_deterministic_outputs(make_graph, tmp_path):
    case = make_graph([{'inputs': [io('weight')], 'outputs': [io('x')]}], {'x': 8})
    g = load(case)
    assert next(v for v in g.values if v.tensor == 'weight').status == 'external_source'
    out = tmp_path / 'out'
    write_analysis(analyze_lifetimes(g), out)
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    write_analysis(analyze_lifetimes(load(case)), out)
    assert first == {p.name: p.read_bytes() for p in out.iterdir()}
    assert len(list(csv.DictReader((out / 'values.csv').open()))) == 2
    subprocess.check_call([sys.executable, '-m', 'limo.memory.tgraph', str(case[0]), str(out),
                           '--mirage-root', str(case[1])])


def test_optional_cfs_fixture():
    root = os.environ.get('LIMO_CFS_FIXTURES')
    if not root:
        pytest.skip('set LIMO_CFS_FIXTURES to the shared Limo checkout')
    root = Path(root)
    g = load_graph(root / 'experiments/Qwen3-0.6B_110226/tgraphs/mpk_8tok_guids', root / 'mirage')
    assert (len(g.tasks), len(g.events)) == (7596, 1838)
    assert len({a.base for t in g.tasks for a in t.inputs + t.outputs}) == 298
    assert not g.diagnostics
    a = analyze_lifetimes(g)
    assert a.summary['pool_verified']
    assert a.summary['total_intermediate_allocation_bytes'] == 2892288


def test_scalar_zero_extent_and_null_input(make_graph):
    g = load(make_graph([{'inputs': [{'base_ptr': 'nullptr'}],
                          'outputs': [io('scalar', dims=(), strides=()), io('empty', dims=(0,))]}],
                        {'scalar': 2, 'empty': 0}))
    assert g.tasks[2].outputs[0].spans == ((0, 2),)
    assert g.tasks[2].outputs[1].spans == ()
    assert analyze_lifetimes(g).summary['asap_peak_live_bytes'] == 2


def test_batch_missing_inputs_and_invalid_graph(make_graph, tmp_path):
    from limo.batch import analyze_experiment
    run, mirage = make_graph([{'inputs': [io('x')]}], {'x': 8})
    raw, out = tmp_path / 'raw', tmp_path / 'output'
    target = raw / 'tgraphs/mpk_8tok'
    target.mkdir(parents=True)
    for p in run.iterdir():
        (target / p.name).write_bytes(p.read_bytes())
    outcomes = analyze_experiment(raw, out, mirage)
    assert outcomes == {'mpk_8tok': 'partial', 'mpk_64tok': 'unavailable', 'mpk_512tok': 'unavailable'}
    data = json.loads((target / 'task_graph_rank0.json').read_text())
    data['all_tasks'][2]['inputs'][0]['offset'] = 99
    (target / 'task_graph_rank0.json').write_text(json.dumps(data))
    assert analyze_experiment(raw, out, mirage, runs=['mpk_8tok']) == {'mpk_8tok': 'error'}
    summary = json.loads((out / 'tables/mpk_8tok/memory/memory_summary.json').read_text())
    assert 'Out-of-bounds' in summary['reason']


@pytest.mark.parametrize('summary_path', ['memory_summary.json', 'memory/memory_summary.json'])
def test_summary_columns_are_backward_compatible(tmp_path, summary_path):
    exp = tmp_path / 'Qwen3-test'
    table = exp / 'tables/old'
    table.mkdir(parents=True)
    (table / 'run.json').write_text(json.dumps({'command': 'python demo --use-mirage --max-num-batched-tokens 8',
                                               'exit_code': 0}))
    script = Path(__file__).resolve().parents[1] / 'scripts/analysis/summarize_runs.py'
    subprocess.check_call([sys.executable, str(script), str(exp), str(exp / 'tables')])
    row = list(csv.DictReader((exp / 'tables/summary.csv').open()))[0]
    assert row['tokens_per_step'] == '8' and row['mode'] == 'mpk'
    assert row['memory_analysis_status'] == 'unavailable'
    summary = table / summary_path
    summary.parent.mkdir(exist_ok=True)
    summary.write_text(json.dumps({'status': 'ok', 'asap_peak_live_bytes': 16, 'greedy_pool_bytes': 256}))
    if summary_path.startswith('memory/'):
        (table / 'memory_summary.json').write_text(json.dumps({'status': 'error', 'asap_peak_live_bytes': 99}))
    subprocess.check_call([sys.executable, str(script), str(exp), str(exp / 'tables')])
    row = list(csv.DictReader((exp / 'tables/summary.csv').open()))[0]
    assert row['memory_analysis_status'] == 'ok' and row['asap_peak_live_bytes'] == '16'


@pytest.mark.parametrize('summary_path', ['memory_summary.json', 'memory/memory_summary.json'])
def test_comparison_reads_both_summary_locations(tmp_path, summary_path):
    summary = tmp_path / 'Qwen3-test/tables/mpk_8tok' / summary_path
    summary.parent.mkdir(parents=True)
    summary.write_text(json.dumps({'status': 'ok', 'asap_peak_live_bytes': 16, 'greedy_pool_bytes': 256}))
    if summary_path.startswith('memory/'):
        (summary.parent.parent / 'memory_summary.json').write_text(json.dumps({'status': 'error'}))
    output = tmp_path / 'comparison'
    script = Path(__file__).resolve().parents[1] / 'scripts/analysis/compare_memory.py'
    subprocess.check_call([sys.executable, str(script), str(tmp_path), str(output)])
    row = list(csv.DictReader((output / 'memory_comparison.csv').open()))[0]
    assert row['status'] == 'ok' and row['asap_peak_live_bytes'] == '16'
    sources = json.loads((output / 'comparison_sources.json').read_text())['inputs']
    assert sources[0]['path'] == str(summary.resolve())


def test_read_only_raw_annotation_option(make_graph, tmp_path):
    run, _ = make_graph([{'outputs': [io('x')]}], {'x': 8})
    log = tmp_path / 'run.log'
    log.write_text('AnnotatedGraph: 2 layers, 1 edges (0 residuals stripped), 0 fork groups, 0 join groups\n'
                   '  edges:\n    [0] 0:0 -> 1:0 guid=1\n')
    script = Path(__file__).resolve().parents[1] / 'scripts/analysis/analyze_task_graph.py'
    subprocess.check_call([sys.executable, str(script), str(run), str(tmp_path / 'tables'),
                           '--run-log', str(log), '--no-copy-annotations'])
    assert not (run / 'annotated_graph.txt').exists()
    assert (tmp_path / 'tables/annotated_edges.csv').exists()


@pytest.mark.parametrize('memory_only', [True, False])
def test_shell_analysis_writes_locally(make_graph, tmp_path, memory_only):
    run, mirage = make_graph([{'outputs': [io('x')]}], {'x': 8})
    graph_file = run / 'task_graph_rank0.json'
    raw = json.loads(graph_file.read_text())
    raw['first_tasks'] = [2]
    graph_file.write_text(json.dumps(raw))
    raw_root = tmp_path / 'raw'
    source = raw_root / 'Qwen3-test/tgraphs/mpk_8tok'
    source.mkdir(parents=True)
    for p in run.iterdir():
        (source / p.name).write_bytes(p.read_bytes())
    before = {str(p.relative_to(raw_root)): p.read_bytes() for p in raw_root.rglob('*') if p.is_file()}
    output = tmp_path / 'local/Qwen3-test'
    table = output / 'tables/mpk_8tok'
    table.mkdir(parents=True)
    (table / 'run.json').write_text(json.dumps({'command': 'python demo --use-mirage', 'exit_code': 0}))
    original = {name: b'report tables\n' for name in ('graph.json', 'values.csv', 'lifetimes.csv')}
    for name, data in original.items():
        (table / name).write_bytes(data)
    env = {**os.environ, 'LIMO_PYTHON': Path(sys.executable).as_posix()}
    if not memory_only:
        # Stub only Perlmutter's module loader; run both real CPU analysis pipelines.
        startup = tmp_path / 'bash_env.sh'
        startup.write_text('module() { :; }\n')
        env.update(BASH_ENV=startup.as_posix(), SCRATCH=tmp_path.as_posix(),
                   CRAY_CUDATOOLKIT_DIR=tmp_path.as_posix(), LIMO_ENV=(tmp_path / 'no-conda').as_posix())
    script = Path(__file__).resolve().parents[1] / 'scripts/analysis/analyze_experiment.sh'
    subprocess.check_call([shutil.which('bash'), script.as_posix(), *(['--memory-only'] if memory_only else []),
                           '--raw-root', raw_root.as_posix(),
                           '--mirage-root', mirage.as_posix(), output.as_posix()], env=env, cwd=tmp_path)
    after = {str(p.relative_to(raw_root)): p.read_bytes() for p in raw_root.rglob('*') if p.is_file()}
    assert before == after
    assert json.loads((table / 'memory/memory_summary.json').read_text())['status'] == 'ok'
    assert (output / 'tables/summary.csv').exists()
    if memory_only:
        assert original == {name: (table / name).read_bytes() for name in original}
    else:
        assert json.loads((table / 'graph.json').read_text())['checks']['failures'] == []
        assert json.loads((table / 'lifetimes_summary.json').read_text())['plan_verify_conflicts'] == []
        assert 'level_first' in next(csv.reader((table / 'lifetimes.csv').open()))
        assert 'start_level' in next(csv.reader((table / 'memory/lifetimes.csv').open()))


def test_shared_producer_pool_proof_matches_individual_values(make_graph):
    from limo.memory.lifetimes import _access_masks, may_overlap
    g = load(make_graph([
        {'outputs': [io('a', dims=(2, 2), strides=(2, 1))]},
        {'inputs': [io('a', dims=(2,))]},
        {'inputs': [io('a', offset=4, dims=(2,))]},
        {'outputs': [io('b')]},
    ], {'a': 8, 'b': 8}, deps={3: 2, 4: 2, 5: 3}))
    a = [v for v in g.values if v.tensor == 'a']
    b = [v for v in g.values if v.tensor == 'b']
    def naive_masks(values):
        result = []
        for v in values:
            mask = sum(1 << t for t in v.accesses)
            after = (1 << len(g.tasks)) - 1
            for t in v.accesses:
                after &= g.descendants[t]
            result.append((mask, after))
        return result
    assert len(a) == 2 and len(_access_masks(g, a)) == 1
    assert may_overlap(_access_masks(g, a), _access_masks(g, b))
    assert may_overlap(_access_masks(g, a), _access_masks(g, b)) == may_overlap(naive_masks(a), naive_masks(b))


def test_failed_compile_metadata_uses_recorded_command_and_flags(make_graph, tmp_path):
    from limo.memory.tgraph import load_metadata
    case = make_graph([{'outputs': [io('x')]}], {'x': 8})
    run, mirage = case
    (run / 'kernel_metadata_rank0.json').unlink()
    # Keep this synthetic provenance within pytest's tmp directory.
    run = tmp_path / 'exp/tgraphs/mpk_512tok'
    run.mkdir(parents=True)
    for p in case[0].iterdir():
        (run / p.name).write_bytes(p.read_bytes())
    record = tmp_path / 'exp/tables/mpk_512tok/run.json'
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({'command': 'python demo --max-num-batched-tokens 512 --max-seq-length 512',
                                 'exit_code': 1, 'log_tail': ['nvcc -DMPK_TARGET_CC=80', 'world_size(1) rank(0)']}))
    metadata, sources = load_metadata(run)
    assert metadata['max_num_batched_tokens'] == 512 and metadata['cuda_cc'] == 80
    assert 'run_record' in sources and 'metadata' not in sources
    g = load_graph(run, mirage)
    assert analyze_lifetimes(g).summary['analysis_kind'] == 'static_only'


def test_figure_generation_from_cpu_tables(make_graph, tmp_path):
    pytest.importorskip('matplotlib')
    run, mirage = make_graph([{'outputs': [io('x')]}, {'inputs': [io('x')]}], {'x': 8}, deps={3: 2})
    tables, figures, dot = tmp_path / 'tables', tmp_path / 'figures', tmp_path / 'graphs'
    write_analysis(analyze_lifetimes(load_graph(run, mirage)), tables)
    script = Path(__file__).resolve().parents[1] / 'scripts/figure-gen/memory_graphs.py'
    env = {**os.environ, 'MPLCONFIGDIR': str(tmp_path / 'mpl')}
    subprocess.check_call([sys.executable, str(script), str(tables), str(figures), '--dot-dir', str(dot),
                           '--task-ids', '2', '3', '--render-dot'], env=env)
    assert (figures / 'lifetimes.pdf').read_bytes().startswith(b'%PDF')
    assert (figures / 'selected_tasks.png').exists()
    assert all(p.suffix in {'.pdf', '.png'} for p in figures.iterdir())
    assert 'Event 2' in (dot / 'selected_tasks.dot').read_text()
    manifest = json.loads((dot / 'figures.json').read_text())
    assert manifest['task_ids'] == [2, 3] and 'source_hashes' in manifest
