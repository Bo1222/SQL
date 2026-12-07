#!/usr/bin/env python3
"""Summarize greedy and grouped sampling records using the sprint metrics."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path


def mean(values):
    values = list(values)
    return sum(values) / max(len(values), 1)


def sql_executes(row):
    if row.get('sql_executes') is not None:
        return int(row['sql_executes'])
    return sum(event.get('action') == 'sql_execute' for event in row.get('tool_events', []))


def analyze(rows):
    flat = []
    groups = []
    for row in rows:
        if 'rollouts' in row:
            group = row['rollouts']
            if not group:
                raise ValueError('empty rollout group')
            flat.extend(group)
            groups.append(group)
        else:
            flat.append(row)
    first_failed = strict_failed = recovered = strict_recovered = 0
    event_records = sum(isinstance(r.get('tool_events'), list) for r in flat)
    buckets, sequences = Counter(), Counter()
    for row in flat:
        correct = bool(row.get('correct'))
        score = row.get('score') or {}
        valid = bool(score.get('ok')) or bool(row.get('valid'))
        executes = sql_executes(row)
        events = row.get('tool_events') or []
        exec_events = [e for e in events if e.get('action') == 'sql_execute']
        if exec_events:
            result = exec_events[0].get('result') or {}
            strict = result.get('status') != 'ok'
            failed = strict or result.get('rows_preview') == []
            first_failed += failed
            strict_failed += strict
            recovered += failed and correct
            strict_recovered += strict and correct
        if isinstance(row.get('tool_events'), list):
            sequences[tuple([str(e.get('action')) for e in events] + [str(row.get('finish_reason'))])] += 1
        if not correct:
            error = score.get('error_type') or row.get('error_type')
            if row.get('finish_reason') != 'answer_submitted':
                bucket = 'no_answer'
            elif error:
                bucket = error if error in {'no_such_column', 'no_such_table', 'syntax_error', 'timeout'} else 'other_sql_error'
            elif valid:
                bucket = 'wrong_result_verified' if executes else 'wrong_result_unverified'
            else:
                bucket = 'other_sql_error'
            buckets[bucket] += 1
    out = {
        'records': len(flat), 'ex_rate': mean(bool(r.get('correct')) for r in flat),
        'valid_rate': mean(bool((r.get('score') or {}).get('ok')) or bool(r.get('valid')) for r in flat),
        'exec_verify_rate': mean(sql_executes(r) >= 1 for r in flat),
        'event_records': event_records,
        'first_exec_failed_count': first_failed, 'error_recovery_rate': recovered / max(first_failed, 1) if event_records == len(flat) else None,
        'strict_first_exec_failed_count': strict_failed, 'strict_error_recovery_rate': strict_recovered / max(strict_failed, 1) if event_records == len(flat) else None,
        'failure_buckets': dict(sorted(buckets.items())),
        'top_action_sequences': [{'sequence': list(seq), 'count': count} for seq, count in sequences.most_common(10)],
    }
    if groups:
        counts = [(len(g), sum(bool(r.get('correct')) for r in g)) for g in groups]
        # pass@8 is defined only when all groups contain at least eight samples.
        out.update({'questions': len(groups), 'pass@1': mean(c/n for n,c in counts),
                    'pass@8': mean(1 - math.comb(n-c, 8)/math.comb(n, 8) if n-c >= 8 else 1.0 for n,c in counts) if all(n >= 8 for n,c in counts) else None,
                    'all_wrong_ratio': mean(c == 0 for n,c in counts),
                    'all_correct_ratio': mean(c == n for n,c in counts)})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', nargs='+', required=True, metavar='NAME=PATH')
    parser.add_argument('--out-json', required=True)
    parser.add_argument('--out-md', required=True)
    args = parser.parse_args()
    results = {}
    for item in args.inputs:
        name, path = item.split('=', 1)
        with open(path, encoding='utf-8') as f:
            results[name] = analyze([json.loads(line) for line in f if line.strip()])
    out_json, out_md = Path(args.out_json), Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = ['# SQL agent behavior audit', '', '| Model | Records | EX | Valid | Exec verified | First exec failures | Recovery | Strict recovery |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, r in results.items():
        recovery = 'N/A' if r['error_recovery_rate'] is None else f"{r['error_recovery_rate']:.4f}"
        strict_recovery = 'N/A' if r['strict_error_recovery_rate'] is None else f"{r['strict_error_recovery_rate']:.4f}"
        lines.append(f"| {name} | {r['records']} | {r['ex_rate']:.4f} | {r['valid_rate']:.4f} | {r['exec_verify_rate']:.4f} | {r['first_exec_failed_count']} | {recovery} | {strict_recovery} |")
    for name, r in results.items():
        lines.extend(['', f'### {name}', '', f"- Failure buckets: `{json.dumps(r['failure_buckets'], ensure_ascii=False)}`", f"- Top action sequences: `{json.dumps(r['top_action_sequences'], ensure_ascii=False)}`"])
        if r['event_records'] != r['records']:
            lines.append(f"- Detailed tool events available for {r['event_records']}/{r['records']} rollouts; recovery and action sequences cannot be reliably determined for the full set.")
        if 'questions' in r:
            lines.append(f"- G8: pass@1={r['pass@1']:.4f}, pass@8={r['pass@8']}, all-wrong={r['all_wrong_ratio']:.4f}, all-correct={r['all_correct_ratio']:.4f}")
    out_md.write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
