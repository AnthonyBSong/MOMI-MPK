"""Analyze existing graphs without writing to the raw experiment directory.

Python >= 3.8, CPU only. python -m limo.batch RAW_EXPERIMENT OUTPUT_EXPERIMENT
    --mirage-root MIRAGE_DIR [--runs mpk_8tok mpk_64tok mpk_512tok]
"""
import argparse
import gc
import json
from pathlib import Path

from .memory.lifetimes import analyze_lifetimes, write_analysis
from .memory.tgraph import GraphError, load_graph, strided_spans, write_json

DEFAULT_RUNS = ('mpk_8tok', 'mpk_64tok', 'mpk_512tok')


def analyze_experiment(raw_exp, out_exp, mirage_root, runs=DEFAULT_RUNS):
    raw_exp, out_exp = Path(raw_exp), Path(out_exp)
    outcomes = {}
    for run in runs:
        source = raw_exp / 'tgraphs' / run
        output = out_exp / 'tables' / run / 'memory'
        output.mkdir(parents=True, exist_ok=True)
        if not (source / 'task_graph_rank0.json').exists():
            summary = {'schema_version': 1, 'status': 'unavailable',
                       'reason': 'Missing raw task graph', 'source_run_dir': str(source.resolve())}
            write_json(output / 'memory_summary.json', summary)
        else:
            guid_map = raw_exp / 'tables/mpk_8tok_guids/tensor_guids.json'
            try:
                graph = load_graph(source, mirage_root, guid_map=guid_map if guid_map.exists() else None)
                analysis = analyze_lifetimes(graph)
                write_analysis(analysis, output)
                summary = analysis.summary
                del analysis, graph
            except (GraphError, OSError, KeyError, TypeError, ValueError) as exc:
                summary = {'schema_version': 1, 'status': 'error', 'reason': str(exc),
                           'source_run_dir': str(source.resolve())}
                write_json(output / 'memory_summary.json', summary)
            finally:
                strided_spans.cache_clear()
                gc.collect()
        outcomes[run] = summary['status']
        print(json.dumps({'experiment': out_exp.name, 'run': run, **{k: summary[k] for k in
                          ('status', 'reason', 'total_intermediate_allocation_bytes', 'eligible_allocation_bytes',
                           'asap_peak_live_bytes', 'greedy_pool_bytes') if k in summary}}), flush=True)
    return outcomes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw_exp')
    p.add_argument('out_exp')
    p.add_argument('--mirage-root', required=True)
    p.add_argument('--runs', nargs='+', default=DEFAULT_RUNS)
    args = p.parse_args()
    if any(Path(r).name != r or r in ('.', '..') for r in args.runs):
        p.error('run names must be single directory names')
    outcomes = analyze_experiment(args.raw_exp, args.out_exp, args.mirage_root, args.runs)
    if any(status == 'error' for status in outcomes.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
