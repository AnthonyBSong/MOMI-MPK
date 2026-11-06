"""CPU figures from memory-analysis tables; Python >=3.8, Matplotlib >=3.5.

python scripts/figure-gen/memory_graphs.py TABLE_DIR FIGURE_DIR --dot-dir DOT_DIR
    [--task-ids 2 3 4] [--render-dot] [--max-values 64]
DOT sources go to experiment outputs, never figures/. Graphviz is optional.
"""
import argparse
import csv
import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PALETTE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#6250d6', '#e87ba4']
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight'})


def save(fig, stem):
    fig.savefig(str(stem) + '.pdf', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(str(stem) + '.png', dpi=140)
    plt.close(fig)


def dot_text(nodes, edges, title):
    lines = ['digraph G {', 'rankdir=LR;', 'graph [label=%s, labelloc=t];' % json.dumps(title),
             'node [shape=box, style=rounded, fontsize=10];']
    for node in nodes:
        attrs = ['label=%s' % json.dumps(node['label'])]
        if 'tooltip' in node:
            attrs.append('tooltip=%s' % json.dumps(node['tooltip']))
        if node.get('event'):
            attrs.append('shape=diamond')
        lines.append('n%s [%s];' % (node['id'], ', '.join(attrs)))
    for a, b, label, dashed in edges:
        attrs = ['label=%s' % json.dumps(label)] if label else []
        if dashed:
            attrs.append('style=dashed')
        lines.append('n%s -> n%s [%s];' % (a, b, ', '.join(attrs)))
    return '\n'.join(lines + ['}']) + '\n'


def graph_preview(nodes, edges, stem, title):
    """Paginated vector overview. DOT retains all cross-page edges and details."""
    per_page = 36
    with PdfPages(str(stem) + '.pdf', metadata={'CreationDate': None, 'ModDate': None}) as pdf:
        for page_start in range(0, max(1, len(nodes)), per_page):
            page = nodes[page_start:page_start + per_page]
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.set_xlim(-0.65, 5.65)
            ax.set_ylim(-5.8, 0.8)
            ax.axis('off')
            positions = {n['id']: ((i % 6) if (i // 6) % 2 == 0 else 5 - i % 6, -(i // 6))
                         for i, n in enumerate(page)}
            internal = 0
            boundary = 0
            for a, b, label, dashed in edges:
                if a in positions and b in positions:
                    xa, ya = positions[a]
                    xb, yb = positions[b]
                    ax.add_patch(FancyArrowPatch((xa, ya), (xb, yb), arrowstyle='-|>',
                                                mutation_scale=7, color='#687585', alpha=.4,
                                                linewidth=.55, shrinkA=28, shrinkB=28,
                                                linestyle='--' if dashed else '-'))
                    internal += 1
                elif a in positions or b in positions:
                    boundary += 1
            for i, node in enumerate(page):
                x, y = positions[node['id']]
                ax.add_patch(FancyBboxPatch((x - .43, y - .25), .86, .5,
                                           boxstyle='round,pad=0.02', facecolor='#f2f6fb',
                                           edgecolor=PALETTE[i % len(PALETTE)], linewidth=.7))
                ax.text(x, y, node['label'], ha='center', va='center', fontsize=5)
            fig.suptitle('%s — nodes %s–%s of %s' %
                         (title, page_start + 1 if nodes else 0, page_start + len(page), len(nodes)), fontsize=11)
            fig.text(.05, .035, '%s edges on page; %s cross-page connections. Complete edges and tensor labels are in DOT.' %
                     (internal, boundary), fontsize=8)
            pdf.savefig(fig)
            if page_start == 0:
                fig.savefig(str(stem) + '.png', dpi=140)
            plt.close(fig)


def lifetime_figures(table_dir, figure_dir, limit):
    total = 0
    grouped = {}
    with (table_dir / 'lifetimes.csv').open() as f:
        for row in csv.DictReader(f):
            total += 1
            key = (row['tensor'], int(row['version']), int(row['start_level']), int(row['end_level']))
            if key not in grouped:
                grouped[key] = {'tensor': key[0], 'version': key[1], 'start_level': key[2],
                                'end_level': key[3], 'bytes': 0, 'count': 0}
            grouped[key]['bytes'] += int(row['bytes'])
            grouped[key]['count'] += 1
    by_role = defaultdict(list)
    for row in grouped.values():
        by_role[row['tensor']].append(row)
    for entries in by_role.values():
        entries.sort(key=lambda r: (r['start_level'], r['end_level'], r['version']))
    counts = {name: 0 for name in sorted(by_role)}
    while sum(counts.values()) < min(limit, len(grouped)):
        for name in counts:
            if sum(counts.values()) == min(limit, len(grouped)):
                break
            if counts[name] < len(by_role[name]):
                counts[name] += 1
    rows = []
    for name, count in counts.items():
        entries = by_role[name]
        indices = ([len(entries) // 2] if count == 1 else
                   [round(i * (len(entries) - 1) / (count - 1)) for i in range(count)])
        rows.extend(entries[i] for i in indices)
    names = sorted({r['tensor'] for r in rows})
    colors = {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(names)}
    with (table_dir / 'live_bytes.csv').open() as f:
        curve = list(csv.DictReader(f))
    summary = json.loads((table_dir / 'memory_summary.json').read_text())
    fig, (ax, memory) = plt.subplots(2, 1, figsize=(12, max(6, len(rows) * .13 + 3)),
                                   gridspec_kw={'height_ratios': [max(2, len(rows) / 12), 2]}, sharex=True)
    for y, row in enumerate(rows):
        start, end = int(row['start_level']), int(row['end_level'])
        ax.broken_barh([(start, end - start + 1)], (y - .35, .7), facecolors=colors[row['tensor']])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(['%s / v%s (%s ranges)' % (r['tensor'], r['version'], r['count']) for r in rows], fontsize=6)
    ax.invert_yaxis()
    ax.set_title('%s: %s of %s role/version windows, from %s range-values' %
                 (table_dir.name, len(rows), len(grouped), total))
    xs = [int(r['topological_level']) for r in curve]
    ys = [int(r['resolved_intermediate_live_bytes']) / 2**20 for r in curve]
    memory.step(xs, ys, where='post', color=PALETTE[0])
    memory.axhline(summary['total_intermediate_allocation_bytes'] / 2**20,
                   color=PALETTE[1], linestyle='--', label='Allocated intermediates')
    if ys:
        peak = ys.index(max(ys))
        memory.plot(xs[peak], ys[peak], 'o', color=PALETTE[1])
        memory.annotate('ASAP peak %.3f MiB' % ys[peak], (xs[peak], ys[peak]), xytext=(-8, 10), textcoords='offset points', ha='right')
    memory.set_ylabel('MiB')
    memory.set_xlabel('ASAP topological level (not elapsed time)')
    memory.legend(loc='upper left')
    memory.grid(alpha=.2)
    label = 'STATIC ONLY: this configuration does not run on the current A100 task set.' if summary['analysis_kind'] == 'static_only' else 'Static schedule analysis; no measured runtime timestamps.'
    fig.text(.02, .01, label + '\nBars combine identical role/version/windows; evenly sampled within each role. Full ranges remain in CSV.', fontsize=7)
    fig.tight_layout(rect=(0, .025, 1, 1))
    save(fig, figure_dir / 'lifetimes')


def operator_graph(graph):
    ids = sorted({e[key] for e in graph['operator_edges'] for key in ('producer_layer', 'consumer_layer')})
    nodes = [{'id': i, 'label': 'Operator %s' % i} for i in ids]
    edges = []
    for e in graph['operator_edges']:
        name = e['tensor'] or ('guid ' + e['guid'])
        size = graph['allocations'].get(name.replace('.', '_'))
        label = name + (' (%s B)' % size if size is not None else ' (external size unknown)')
        edges.append((e['producer_layer'], e['consumer_layer'], label, 'STRIPPED' in e['flags']))
    return nodes, edges


def detailed_graph(graph, selected):
    raw = json.loads(Path(graph['sources']['task_graph']['path']).read_text())
    tasks, events = raw['all_tasks'], raw['all_events']
    if len(selected) > 1000 or any(t < 0 or t >= len(tasks) for t in selected):
        raise ValueError('Select at most 1000 valid static task indices')
    nodes = []
    edges = []
    relevant_events = set()
    invalid = 0x7ffffffffffffffe
    for tid in sorted(set(selected)):
        t = tasks[tid]
        nodes.append({'id': 't%s' % tid, 'label': 'Task %s\ntype %s / variant %s' %
                      (tid, t['task_type'], t['variant_id']), 'tooltip': json.dumps(t, sort_keys=True)})
        for key in ('dependent_event', 'trigger_event'):
            raw_id = t[key]
            if raw_id == invalid:
                continue
            eid = raw_id & 0xffffffff
            relevant_events.add(eid)
            pair = ('e%s' % eid, 't%s' % tid) if key == 'dependent_event' else ('t%s' % tid, 'e%s' % eid)
            edges.append((*pair, key.replace('_event', ''), False))
    for eid in sorted(relevant_events):
        e = events[eid]
        nodes.append({'id': 'e%s' % eid, 'label': 'Event %s\ntype %s / %s triggers' %
                      (eid, e['event_type'], e['num_triggers']), 'event': True,
                      'tooltip': 'Unselected producers/consumers may exist; ' + json.dumps(e, sort_keys=True)})
        if e['event_type'] in (901, 902, 903):
            edges.extend(('e%s' % eid, 't%s' % tid, 'launch', False) for tid in selected
                         if e['first_task_id'] <= tid < e['last_task_id'])
    return nodes, edges


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('table_dir', type=Path)
    p.add_argument('figure_dir', type=Path)
    p.add_argument('--dot-dir', type=Path, required=True)
    p.add_argument('--task-ids', nargs='+', type=int, default=[])
    p.add_argument('--max-values', type=int, default=64)
    p.add_argument('--render-dot', action='store_true')
    args = p.parse_args()
    if args.max_values < 1:
        p.error('--max-values must be positive')
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    args.dot_dir.mkdir(parents=True, exist_ok=True)
    graph = json.loads((args.table_dir / 'graph.json').read_text())
    summary = json.loads((args.table_dir / 'memory_summary.json').read_text())
    if summary.get('status') not in ('ok', 'partial'):
        p.error('Run memory analysis successfully before generating figures')
    lifetime_figures(args.table_dir, args.figure_dir, args.max_values)
    collapsed = graph['collapsed_graph']
    groups = [{'id': n['id'], 'label': 'Level %s\n%s\n%s tasks / variant %s' %
               (n['level'], n['task_type'].replace('TASK_', ''), n['task_count'], n['variant_id']),
               'tooltip': json.dumps(n, sort_keys=True)} for n in collapsed['nodes']]
    views = {'operator_graph': (*operator_graph(graph), 'Operator graph (IDs from annotation)'),
             'collapsed_tasks': (groups, [(a, b, '', False) for a, b in collapsed['edges']],
                                 'Tasks grouped by ASAP level, type and variant')}
    if args.task_ids:
        views['selected_tasks'] = (*detailed_graph(graph, args.task_ids), 'Selected task/event view (partial)')
    rendering = {}
    for name, (nodes, edges, title) in views.items():
        source = args.dot_dir / (name + '.dot')
        source.write_text(dot_text(nodes, edges, title))
        graph_preview(nodes, edges, args.figure_dir / name, title)
        rendering[name] = 'matplotlib_paginated'
        if args.render_dot:
            if shutil.which('dot'):
                subprocess.run(['dot', '-Tpdf', str(source), '-o', str(args.figure_dir / (name + '_graphviz.pdf'))],
                               check=True, timeout=60)
                rendering[name] += '+graphviz'
            else:
                rendering[name] += '; graphviz_unavailable'
    manifest = {'schema_version': 1, 'analysis_kind': summary['analysis_kind'],
                'source_tables': str(args.table_dir.resolve()), 'source_hashes': graph['sources'],
                'max_values': args.max_values, 'lifetime_selection': 'aggregate equal tensor/version/windows; sample evenly per tensor',
                'task_ids': args.task_ids, 'rendering': rendering,
                'command': ['python', 'scripts/figure-gen/memory_graphs.py', str(args.table_dir),
                            str(args.figure_dir), '--dot-dir', str(args.dot_dir),
                            '--max-values', str(args.max_values)] +
                           (['--task-ids'] + list(map(str, args.task_ids)) if args.task_ids else []) +
                           (['--render-dot'] if args.render_dot else [])}
    (args.dot_dir / 'figures.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
