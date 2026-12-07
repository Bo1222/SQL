#!/usr/bin/env python3
"""Build the training-only RL pool, failing closed on every leakage check."""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def row_ids(rows):
    ids = [str(r.get('id') or '') for r in rows]
    if any(not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('missing or duplicate IDs')
    return set(ids)

def construct(rl, sft, trained, quarantine, evaluations, *, expected=3617):
    rl_ids, sft_ids = row_ids(rl), row_ids(sft)
    solved = {str(r.get('question_id') or '').split('-')[0] for r in trained}
    if '' in solved:
        raise ValueError('missing trained question_id')
    quarantine_ids = row_ids(quarantine)
    merged = [{**r, 'origin_split': 'rl_reviewed', 'split': 'rl'} for r in rl]
    merged += [{**r, 'origin_split': 'sft_rft_unresolved', 'split': 'rl'}
               for r in sft if r['id'] not in solved | quarantine_ids | rl_ids]
    merged.sort(key=lambda r: r['id'])
    mids = row_ids(merged)
    dbs = {r.get('db_id') for r in merged}
    if None in dbs or '' in dbs:
        raise ValueError('missing db_id')
    checks = {'sft_trained_ids': len(mids & solved),
              'quarantine_ids': len(mids & quarantine_ids)}
    for name, records in evaluations.items():
        eval_ids = row_ids(records)
        eval_dbs = {r.get('db_id') for r in records}
        if None in eval_dbs or '' in eval_dbs:
            raise ValueError(f'{name} has missing db_id')
        checks[f'{name}_ids'] = len(mids & eval_ids)
        checks[f'{name}_dbs'] = len(dbs & eval_dbs)
    if any(checks.values()) or len(merged) != expected:
        raise ValueError(f'G1 failed: rows={len(merged)} expected={expected}, overlaps={checks}')
    return merged, {'ok': True, 'rows': len(merged), 'dbs': len(dbs),
                    'origins': dict(Counter(r['origin_split'] for r in merged)),
                    'sft_rows': len(sft_ids), 'sft_trained_unique': len(solved),
                    'sft_trained_in_sft': len(sft_ids & solved), 'overlaps': checks}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rl', default=str(ROOT / 'data/processed/bird_agent/rl_reviewed_20261118.jsonl'))
    p.add_argument('--sft', default=str(ROOT / 'data/processed/bird_agent/sft.jsonl'))
    p.add_argument('--trained', default=str(ROOT / 'artifacts/m6/e1_student_only/sft_student_full_prefer.jsonl'))
    p.add_argument('--quarantine', default=str(ROOT / 'reports/m6/rl_preflight_20261118/annotation_quarantine.jsonl'))
    p.add_argument('--val', default=str(ROOT / 'data/processed/bird_agent/val.jsonl'))
    p.add_argument('--val300', default=str(ROOT / 'artifacts/datasets/val300.jsonl'))
    p.add_argument('--dev200', default=str(ROOT / 'artifacts/datasets/dev200.jsonl'))
    p.add_argument('--test', default=str(ROOT / 'data/processed/bird_agent/test.jsonl'))
    p.add_argument('--out-jsonl', required=True)
    p.add_argument('--expected-rows', type=int, default=3617, help='Override only for isolated synthetic smoke tests')
    a = p.parse_args()
    paths = {k: Path(getattr(a,k)) for k in ('rl','sft','trained','quarantine','val','val300','dev200','test')}
    try:
        inputs = {k: read_jsonl(path) for k, path in paths.items()}
        if any(not rows for rows in inputs.values()):
            raise ValueError('input dataset is empty')
        merged, manifest = construct(inputs['rl'],inputs['sft'],inputs['trained'],inputs['quarantine'],
                                     {k: inputs[k] for k in ('val','val300','dev200','test')}, expected=a.expected_rows)
    except (OSError, ValueError, KeyError) as exc:
        p.exit(2, f'G1 failed: {exc}\n')
    output = Path(a.out_jsonl)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in merged), encoding='utf-8')
    manifest['input_sha256'] = {k: hashlib.sha256(path.read_bytes()).hexdigest() for k,path in paths.items()}
    manifest['output_sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix('.manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

if __name__ == '__main__':
    main()
