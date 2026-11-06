"""Cross-model memory comparison. Python >=3.8; no GPU or third-party packages.

python scripts/analysis/compare_memory.py EXPERIMENTS_ROOT OUTPUT_DIR
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiments_root', type=Path)
    p.add_argument('out_dir', type=Path)
    args = p.parse_args()
    rows, sources = [], []
    for exp in sorted(args.experiments_root.glob('Qwen3-*')):
        for tokens in (8, 64, 512):
            path = exp / 'tables' / ('mpk_%stok' % tokens) / 'memory' / 'memory_summary.json'
            if not path.exists():
                path = path.parent.parent / 'memory_summary.json'
            data = json.loads(path.read_text()) if path.exists() else {'status': 'unavailable'}
            rows.append({'experiment': exp.name, 'tokens_per_step': tokens,
                         'status': data['status'], 'analysis_kind': data.get('analysis_kind', ''),
                         **{key: data.get(key, '') for key in
                            ('total_intermediate_allocation_bytes', 'eligible_allocation_bytes',
                             'asap_peak_live_bytes', 'greedy_pool_bytes')},
                         'reason': data.get('reason', '')})
            if path.exists():
                sources.append({'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    if not rows:
        p.error('No Qwen3 experiment directories found')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / 'memory_comparison.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (args.out_dir / 'comparison_sources.json').write_text(json.dumps({'inputs': sources,
        'command': ['python', 'scripts/analysis/compare_memory.py', str(args.experiments_root), str(args.out_dir)]},
        indent=2, sort_keys=True) + '\n')
    print('Wrote %s comparison rows' % len(rows))


if __name__ == '__main__':
    main()
