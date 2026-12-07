#!/usr/bin/env python3
"""Select training-only questions with complete all-wrong rollout evidence."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import glob
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reward.bird_ex_reward import score_sql  # noqa: E402


def as_dict(value):
    return json.loads(value) if isinstance(value, str) else dict(value or {})


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def load_training(path):
    frame = pd.read_parquet(path)
    rows = {}
    for _, row in frame.iterrows():
        extra, reward = as_dict(row['extra_info']), as_dict(row['reward_model'])
        qid = extra.get('question_id')
        if not qid or qid in rows or not extra.get('db_id') or not reward.get('ground_truth'):
            raise ValueError('training record missing ID, DB or gold SQL, or duplicate ID')
        rows[qid] = {'id': qid, 'question_id': qid, 'db_id': extra['db_id'],
                     'db_path': extra.get('db_path'), 'metadata_path': extra.get('metadata_path'),
                     'question': extra.get('question'), 'evidence': extra.get('evidence'),
                     'gold_sql': reward['ground_truth']}
    return rows


def check_leakage(train, val, test, quarantine):
    ids = set(train)
    dbs = {row['db_id'] for row in train.values()}
    for name, records in [('val', val), ('test', test), ('quarantine', quarantine)]:
        protected_ids = {r.get('question_id') or r.get('id') for r in records}
        overlap = ids & protected_ids
        if overlap:
            raise SystemExit(2) from None
        if name != 'quarantine':
            protected_dbs = {r.get('db_id') for r in records}
            overlap_dbs = dbs & protected_dbs
            if overlap_dbs:
                raise SystemExit(2) from None


def latest_groups(trace_paths, probe_paths, training, min_step):
    groups = defaultdict(dict)
    for path in sorted(trace_paths):
        for r in read_jsonl(path):
            step = int(r.get('step') or 0)
            qid = r.get('question_id') or r.get('sample_index')
            if step < min_step or qid not in training:
                continue
            uid = str(r.get('uid') or qid)
            number = r.get('rollout_n')
            if number is None:
                raise ValueError('rollout_n missing in trace')
            key = (qid, step, uid)
            if number in groups[key] and groups[key][number] != r:
                raise ValueError(f'conflicting duplicate rollout in {key}')
            groups[key][number] = r
    latest = {}
    for (qid, step, uid), group in groups.items():
        if len(group) < 4:
            continue
        rank = (step, uid)
        if qid not in latest or rank > latest[qid][0]:
            latest[qid] = (rank, list(group.values()))
    # Probe records are independent step200 groups. A later trace takes priority.
    for path in sorted(probe_paths):
        for r in read_jsonl(path):
            qid = r.get('question_id') or r.get('id')
            rollouts = r.get('rollouts') or []
            if qid not in training or len(rollouts) < 4 or 200 < min_step:
                continue
            if len(rollouts) != int(r.get('n', len(rollouts))):
                continue
            if qid not in latest or (200, '') > latest[qid][0]:
                latest[qid] = ((200, ''), rollouts)
    return {qid: group for qid, (_, group) in latest.items()}


def select_hard(training, groups, max_pass_rate, max_questions, workers=4):
    def assess(item):
        qid, rolls = item
        info = training[qid]
        evaluated = []
        for row in rolls:
            if row.get('infrastructure_error') or row.get('reward_available') is False:
                return None
            if 'correct' in row:
                result = {'correct': bool(row['correct']), 'error_type': row.get('error_type'), 'error': row.get('error_message')}
            else:
                result = score_sql(info['db_path'], row.get('final_sql'), info['gold_sql'], timeout=30, score_mode='bird_set', typed=True)
                if not result.get('reward_available', True) or result.get('infrastructure_error'):
                    return None
            evaluated.append((row, result))
        successes = sum(bool(r.get('correct')) for _, r in evaluated)
        if successes / len(evaluated) > max_pass_rate:
            return None
        failures = []
        for row, result in evaluated:
            if not result.get('correct'):
                failures.append(f"final_sql={row.get('final_sql') or ''}; error_type={result.get('error_type') or ''}; message={result.get('error') or row.get('error_message') or ''}")
            if len(failures) == 2:
                break
        return {**info, 'observed_rollouts': len(rolls), 'observed_successes': successes,
                'student_failure_summary': ' | '.join(failures)[:400]}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        selected = [r for r in executor.map(assess, sorted(groups.items())) if r is not None]
    selected.sort(key=lambda r: (r['observed_successes'] / r['observed_rollouts'], hashlib.sha256(r['question_id'].encode()).hexdigest()))
    return selected[:max_questions]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--parquet', required=True)
    p.add_argument('--trace-glob', required=True)
    p.add_argument('--probe-glob', required=True)
    p.add_argument('--val', default=str(ROOT / 'artifacts/datasets/val300.jsonl'))
    p.add_argument('--test', default=str(ROOT / 'data/processed/bird_agent/test.jsonl'))
    p.add_argument('--quarantine', default=str(ROOT / 'reports/m6/rl_preflight_20261118/annotation_quarantine.jsonl'))
    p.add_argument('--min-step', type=int, default=150)
    p.add_argument('--max-pass-rate', type=float, default=0.125)
    p.add_argument('--max-questions', type=int, default=400)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    if not 0 <= a.max_pass_rate <= 1 or a.max_questions < 1 or a.workers < 1:
        p.error('invalid selection parameters')
    training = load_training(a.parquet)
    check_leakage(training, read_jsonl(a.val), read_jsonl(a.test), read_jsonl(a.quarantine))
    traces, probes = glob.glob(a.trace_glob), glob.glob(a.probe_glob)
    if not traces or not probes:
        raise SystemExit('trace or probe files missing')
    groups = latest_groups(traces, probes, training, a.min_step)
    if not groups:
        raise SystemExit('no complete training groups found')
    selected = select_hard(training, groups, a.max_pass_rate, a.max_questions, a.workers)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in selected), encoding='utf-8')
    out.with_suffix('.summary.json').write_text(json.dumps({'train_questions': len(training), 'groups': len(groups), 'selected': len(selected), 'leakage_overlap': 0}, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    from scripts.m1_hard_selection import main as select_m1_hard_questions
    select_m1_hard_questions()
