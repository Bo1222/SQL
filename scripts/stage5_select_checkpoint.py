#!/usr/bin/env python3
"""Select an eligible GRPO v2 checkpoint using paired Val300 G8 evidence."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / 'reports/m6/refplan_20261127/eval/standard_step200_val300_g8.jsonl'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    with Path(path).open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    ids = [r['id'] for r in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f'empty input or duplicate IDs: {path}')
    return rows


def parse_named(items):
    result = {}
    for item in items:
        step, path = item.split('=', 1)
        step = int(step)
        if step <= 0 or step in result:
            raise ValueError(f'invalid or duplicate step {step}')
        result[step] = Path(path)
    return result


def checked_rows(path, expected, allow_infra=False):
    rows = read_rows(path)
    if {r['id'] for r in rows} != set(expected):
        raise ValueError(f'question IDs differ from dataset: {path}')
    if any(r.get('db_id') != expected[r['id']]['db_id'] or r.get('gold_sql') != expected[r['id']]['gold_sql'] for r in rows):
        raise ValueError(f'database or gold SQL differs from dataset: {path}')
    if not allow_infra and any(r.get('infrastructure_error') for r in rows):
        raise ValueError(f'infrastructure error in {path}')
    return rows


def checked_summary(path, data_sha256, step, grouped=False):
    summary = json.loads(Path(path).with_suffix('.json').read_text(encoding='utf-8'))
    provenance = summary.get('provenance', {}) if grouped else summary
    if provenance.get('data_sha256') != data_sha256:
        raise ValueError(f'dataset hash mismatch: {path}')
    if provenance.get('contract' if grouped else 'runtime_contract') != 'A-e1.2-typed-v1':
        raise ValueError(f'runtime contract mismatch: {path}')
    if not grouped and summary.get('score_mode') != 'bird_set':
        raise ValueError(f'score mode mismatch: {path}')
    model = Path(provenance['model']).resolve()
    if model.parts[-3:] != (f'global_step_{step}', 'actor', 'huggingface'):
        raise ValueError(f'checkpoint step mismatch: {path}')
    return model


def group_stats(groups):
    flags, correct, unknown, verified = {}, 0, 0, 0
    for group in groups:
        rollouts = group.get('rollouts') or []
        if group.get('n') != 8 or len(rollouts) != 8:
            raise ValueError('expected exactly eight rollouts per question')
        if any(not {'correct', 'sql_executes', 'infrastructure_error'} <= r.keys() for r in rollouts):
            raise ValueError('incomplete G8 rollouts')
        c = sum(bool(r['correct']) and not r['infrastructure_error'] for r in rollouts)
        u = sum(bool(r['infrastructure_error']) for r in rollouts)
        correct += c; unknown += u
        verified += sum(int(r['sql_executes'] or 0) >= 1 for r in rollouts)
        flags[group['id']] = (c > 0, c > 0 or u > 0)
    n = len(groups)
    return {'flags': flags, 'pass8_bounds': [sum(v[i] for v in flags.values()) / n for i in (0, 1)],
            'pass1_bounds': [correct / (8*n), (correct+unknown) / (8*n)],
            'unknown': unknown, 'exec_rate': verified / (8*n)}


def mcnemar(a, b):
    n = a+b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b)+1)) / 2**n)


def select(data, greedy, grouped, baseline_g8=BASELINE, min_pass8=0.76, min_exec=0.95, votes=None):
    data = Path(data).resolve()
    if data.resolve() == (ROOT / 'data/processed/bird_agent/test.jsonl').resolve():
        raise ValueError('Test1534 cannot be used for checkpoint selection')
    expected = {r['id']: r for r in read_rows(data)}
    data_hash = sha(data)
    if not greedy or set(grouped) - set(greedy) or set(votes or {}) - set(greedy):
        raise ValueError('provide a nonempty greedy set; G8 and votes must match its steps')
    baseline_g8 = Path(baseline_g8).resolve()
    base_summary = json.loads(baseline_g8.with_suffix('.json').read_text(encoding='utf-8'))
    if base_summary.get('sha256') != sha(baseline_g8):
        raise ValueError('baseline G8 hash mismatch')
    base = group_stats(checked_rows(baseline_g8, expected))
    if base['pass8_bounds'][0] != base['pass8_bounds'][1] or base['unknown'] > 12:
        raise ValueError('baseline pass@8 is uncertain or has too many infrastructure errors')
    results = []
    for step, p in greedy.items():
        p = Path(p).resolve()
        model = checked_summary(p, data_hash, step)
        rows = checked_rows(p, expected, allow_infra=True)
        if any(not {'correct', 'sql_executes', 'segments'} <= r.keys() for r in rows):
            raise ValueError(f'incomplete greedy records: {p}')
        actions = [s for r in rows for s in r['segments'] if s.get('kind') == 'action']
        if not actions or any(not s.get('ids') or s['ids'][-1] != 151645 for s in actions):
            raise ValueError(f'greedy action EOS audit failed: {p}')
        greedy_infra = sum(bool(r.get('infrastructure_error')) for r in rows)
        known_correct = sum(bool(r['correct']) and not r.get('infrastructure_error') for r in rows)
        result = {'step': step, 'greedy_path': str(p), 'greedy_sha256': sha(p), 'questions': len(rows),
                  'greedy_ex': known_correct/len(rows),
                  'greedy_ex_bounds': [known_correct/len(rows), (known_correct + greedy_infra)/len(rows)],
                  'greedy_infrastructure_errors': greedy_infra,
                  'greedy_exec_verify_rate': sum(int(r['sql_executes'] or 0) >= 1 for r in rows)/len(rows),
                  'greedy_action_eos_checked': len(actions),
                  'gate_failures': ['greedy_infrastructure_errors'] if greedy_infra else [],
                  'status': 'gate_failed' if greedy_infra else 'needs_g8'}
        if step in grouped:
            gp = Path(grouped[step]).resolve()
            if checked_summary(gp, data_hash, step, True) != model:
                raise ValueError(f'greedy and G8 models differ for step {step}')
            gs = group_stats(checked_rows(gp, expected))
            lower, upper = gs['pass8_bounds']
            gain = sum(gs['flags'][i][0] and not base['flags'][i][0] for i in expected)
            loss = sum(not gs['flags'][i][0] and base['flags'][i][0] for i in expected)
            pvalue = mcnemar(gain, loss) if lower == upper else None
            reasons = ['greedy_infrastructure_errors'] if greedy_infra else []
            if result['greedy_exec_verify_rate'] < min_exec or gs['exec_rate'] < min_exec: reasons.append('execution_verification')
            if lower < min_pass8: reasons.append('pass8_lower')
            if gs['unknown'] > 12: reasons.append('infrastructure_errors')
            if lower != upper: reasons.append('pass8_uncertain')
            if lower < base['pass8_bounds'][0] and pvalue is not None and pvalue < 0.05: reasons.append('mcnemar')
            result.update({'g8_path': str(gp), 'g8_sha256': sha(gp), 'g8_pass8': lower if lower == upper else None,
                           'g8_pass8_bounds': gs['pass8_bounds'], 'g8_pass1_bounds': gs['pass1_bounds'],
                           'g8_infrastructure_errors': gs['unknown'], 'g8_exec_verify_rate': gs['exec_rate'],
                           'mcnemar_p': pvalue, 'gained': gain, 'lost': loss, 'gate_failures': reasons,
                           'status': 'gate_failed' if reasons else 'eligible'})
        if step in (votes or {}):
            vp = Path(votes[step]).resolve(); v = json.loads(vp.read_text(encoding='utf-8'))
            inputs = v.get('inputs', {})
            if step not in grouped or v.get('questions') != len(rows) or not any(Path(k).resolve() == p.resolve() and h == sha(p) for k,h in inputs.items()) or not any(Path(k).resolve() == Path(grouped[step]).resolve() and h == sha(grouped[step]) for k,h in inputs.items()):
                raise ValueError(f'vote evidence does not match step {step}')
            if v.get('exec_vote_ex') is None: raise ValueError('vote EX is uncertain')
            result.update(exec_vote_ex=v['exec_vote_ex'], vote_path=str(vp), vote_sha256=sha(vp))
        results.append(result)
    results.sort(key=lambda r: (-r['greedy_ex'], -r.get('exec_vote_ex', -1), -r.get('g8_pass8', -1) if r.get('g8_pass8') is not None else 1, r['step']))
    selected, next_g8 = None, None
    for r in results:
        if r['status'] == 'needs_g8': next_g8 = r['step']; break
        if r['status'] == 'eligible':
            tied_missing = next((other for other in results if other['greedy_ex'] == r['greedy_ex'] and other['status'] == 'needs_g8'), None)
            if tied_missing: next_g8 = tied_missing['step']
            else: selected = r['step']
            break
    by_step = {r['step']: r for r in results}
    if {150, 200, 250} <= by_step.keys():
        anchor, a, b = (by_step[i]['greedy_ex'] for i in (150, 200, 250))
        if a > anchor and b > anchor and abs(a - b) <= 0.010000000001:
            missing = next((r for r in results if r['step'] in (200, 250) and r['status'] == 'needs_g8'), None)
            if missing:
                selected, next_g8 = None, missing['step']
    if selected is not None:
        sel_ex = by_step[selected]['greedy_ex']
        if any(r['greedy_infrastructure_errors'] > 0 and r['greedy_ex_bounds'][1] >= sel_ex for r in results):
            selected = None
    status = 'selected' if selected is not None else 'needs_g8' if next_g8 is not None else 'no_eligible_checkpoint'
    return {'selection_scope': 'GRPO v2 candidates only; compare against GRPO v1 before freezing',
            'selection_rule': 'greedy EX, available exec-vote EX, pass@8, earlier step',
            'pass8_min': min_pass8, 'exec_verify_min': min_exec, 'baseline_g8': str(baseline_g8),
            'baseline_g8_sha256': sha(baseline_g8), 'baseline_pass8_bounds': base['pass8_bounds'],
            'selected_step': selected, 'next_g8_step': next_g8, 'status': status,
            'data': str(data), 'data_sha256': data_hash, 'ranked_checkpoints': results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='artifacts/datasets/val300.jsonl')
    p.add_argument('--greedy', action='append', required=True, metavar='STEP=JSONL')
    p.add_argument('--g8', action='append', default=[], metavar='STEP=JSONL')
    p.add_argument('--vote', action='append', default=[], metavar='STEP=JSON')
    p.add_argument('--baseline-g8', default=str(BASELINE)); p.add_argument('--out', required=True)
    a = p.parse_args()
    report = select(a.data, parse_named(a.greedy), parse_named(a.g8), a.baseline_g8, votes=parse_named(a.vote))
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('status', 'selected_step', 'next_g8_step')}))

if __name__ == '__main__': main()
