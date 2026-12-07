#!/usr/bin/env python3
"""Generate training-only SQL debugging hints under a durable request budget."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.stage4_extract_hard_questions import check_leakage, load_training, read_jsonl  # noqa: E402
from scripts.common_teacher_endpoint import teacher_endpoint, teacher_client  # noqa: E402

ENDPOINT = 'https://api.site/v1/chat/completions'
SYSTEM_PROMPT = '''You are an expert SQLite tutor helping a 3B SQL agent debug a failed query.
You are given the question, evidence, table catalog, the student's failed attempt, and the reference gold SQL (for your eyes only).
Write a concise 1–2 sentence diagnostic hint (max 70 words) telling the student:
(1) which exact tables/columns to inspect via schema_lookup, and
(2) the key join, filter value format, NULL/DISTINCT handling, or aggregation logic needed.
STRICT RULES:
- NEVER output SQL code, NEVER include `SELECT`, `FROM`, `WHERE`, `JOIN`, `GROUP BY`, or `ORDER BY` clauses.
- Respond ONLY with a JSON object: {"hint": "..."}.'''


def parse_hint(text):
    text = str(text or '').strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.I)
        text = re.sub(r'\s*```\s*$', '', text)
    try:
        payload = json.loads(text)
    except (ValueError, TypeError):
        return ''
    if not isinstance(payload, dict) or not isinstance(payload.get('hint'), str):
        return ''
    return payload['hint'].strip()


def validate_hint(text: str) -> tuple[bool, str]:
    hint = parse_hint(text)
    if not hint:
        return False, 'invalid_json_or_empty'
    if len(hint.split()) > 120:
        return False, 'too_long'
    if (re.search(r'\bSELECT\b|\bWITH\s+\w+\s+AS\s*\(|\b(?:INSERT\s+INTO|DELETE\s+FROM|DROP\s+TABLE|UPDATE\s+\w+\s+SET)\b', hint, re.I)
            or re.search(r'</?(?:answer|sql_execute)\b', hint, re.I) or '```' in hint):
        return False, 'sql_leak'
    return True, 'ok'


def validate_input(rows, training, val, test, quarantine):
    check_leakage(training, val, test, quarantine)
    seen = set()
    for row in rows:
        qid = row.get('question_id')
        if not qid or qid in seen or qid not in training or row.get('id') != qid:
            raise ValueError('duplicate or non-training question in input')
        seen.add(qid)
        original = training[qid]
        for field in ('db_id', 'db_path', 'metadata_path', 'question', 'evidence', 'gold_sql'):
            if row.get(field) != original.get(field):
                raise ValueError('input differs from reviewed training data')
    if not rows:
        raise ValueError('empty input')


def validate_completed(hints, rows, model):
    input_rows = {row['question_id']: row for row in rows}
    completed = set()
    for hint in hints:
        qid = hint.get('question_id')
        valid, _ = validate_hint(json.dumps({'hint': hint.get('hint')}, ensure_ascii=False))
        if (qid not in input_rows or qid in completed or hint.get('model') != model
                or hint.get('db_id') != input_rows[qid]['db_id']
                or hint.get('valid_hint') is not True or not valid):
            raise ValueError('invalid or duplicate previously generated hint')
        completed.add(qid)
    return completed


def require_gateway_probe(path, model):
    try:
        report = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError('a successful gateway probe is required before live requests') from exc
    probes = report.get('probes') if isinstance(report, dict) else None
    if (not isinstance(report, dict) or report.get('gateway_ok') is not True or report.get('model') != model
            or not isinstance(probes, list) or len(probes) != 3
            or {p.get('label') for p in probes if isinstance(p, dict)} != {'ping', 'select_star', 'substr_trigger'}
            or any(not isinstance(p, dict) or p.get('status') != 200 or p.get('chat_response') is not True for p in probes)):
        raise ValueError('gateway probe failed or used a different model')


def build_body(row, model):
    metadata = json.loads(Path(row['metadata_path']).read_text(encoding='utf-8'))
    if metadata.get('db_id') != row['db_id']:
        raise ValueError('metadata database mismatch')
    tables = [table['name'] for table in metadata['tables']]
    content = (f"Database: {row['db_id']}\nTables (catalog): {json.dumps(tables, ensure_ascii=False)}\n"
               f"Question: {row['question']}\nEvidence: {row.get('evidence') or ''}\n"
               f"Student failure: {row.get('student_failure_summary') or ''}\n"
               f"Reference Gold SQL (do NOT copy or quote): {row['gold_sql']}")
    return {'model': model, 'messages': [{'role': 'system', 'content': SYSTEM_PROMPT},
                                         {'role': 'user', 'content': content}],
            'temperature': 0.7, 'top_p': 1.0, 'max_tokens': 2048}


def reserve_attempt(path, qid, budget):
    """Hold an exclusive file lock across budget check, append and fsync."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+', encoding='utf-8') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            existing = [json.loads(line) for line in f if line.strip()]
            if len(existing) >= budget:
                return False, 'budget_exhausted'
            number = sum(r.get('question_id') == qid for r in existing)
            if number >= 2:
                return False, 'attempt_limit'
            f.seek(0, os.SEEK_END)
            f.write(json.dumps({'question_id': qid, 'attempt': number + 1,
                                'timestamp': datetime.now(timezone.utc).isoformat()}) + '\n')
            f.flush()
            os.fsync(f.fileno())
            return True, 'ok'
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def append_hint(path, row):
    with Path(path).open('a+', encoding='utf-8') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            existing = {json.loads(line)['question_id'] for line in f if line.strip()}
            if row['question_id'] not in existing:
                f.seek(0, os.SEEK_END)
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
                f.flush()
                os.fsync(f.fileno())
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def generate_one(row, *, model, endpoint, key, client, out_dir, budget, stop_event=None):
    body = build_body(row, model)
    for _ in range(2):
        if stop_event is not None and stop_event.is_set():
            return 'circuit_open'
        allowed, reason = reserve_attempt(out_dir / 'api_attempts.jsonl', row['question_id'], budget)
        if not allowed:
            return reason
        try:
            response = client.post(endpoint, json=body)
            response.raise_for_status()
            content = response.json()['choices'][0]['message']['content']
            content = str(content).replace(key, '[redacted]').replace(endpoint, '[redacted-endpoint]')
            valid, reason = validate_hint(content)
        except Exception as exc:
            # Do not persist server text or exception strings: they may contain credentials.
            response = getattr(exc, 'response', None)
            status = getattr(response, 'status_code', None)
            reason = f'http_{status}' if isinstance(status, int) else 'request_' + type(exc).__name__
            if stop_event is not None and (isinstance(status, int) and status >= 400 or status is None):
                stop_event.set()
            valid = False
        if valid:
            append_hint(out_dir / 'hints.jsonl', {'question_id': row['question_id'], 'db_id': row['db_id'],
                                                'hint': parse_hint(content), 'model': model, 'valid_hint': True})
            return 'success'
        if reason != 'sql_leak':
            return reason
    return 'dropped_sql_leak'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', default=str(ROOT / 'artifacts/m6/sprint_v2/hard_train_questions.jsonl'))
    p.add_argument('--out-dir', default=str(ROOT / 'artifacts/m6/sprint_v2/privileged_hints'))
    p.add_argument('--model', default='deepseek-v4-flash')
    p.add_argument('--gateway-report', default=str(ROOT / 'artifacts/m6/sprint_v2/gateway_probe.json'))
    p.add_argument('--budget', type=int, default=600)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--limit', type=int, default=0, help='Process at most this many pending rows (for smoke tests).')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--confirm-live', action='store_true')
    a = p.parse_args()
    if not 1 <= a.budget <= 1000 or not 1 <= a.workers <= 8 or a.model not in ('deepseek-flash', 'deepseek-v4-flash') or a.limit < 0:
        p.error('require a supported model, budget 1..1000, workers 1..8 and non-negative limit')
    if a.dry_run and a.confirm_live:
        p.error('dry-run and confirm-live cannot be combined')
    rows = read_jsonl(a.input)
    training = load_training(ROOT / 'artifacts/m6/sprint_v2/rl_expanded_A_typed_v1.parquet')
    validate_input(rows, training, read_jsonl(ROOT / 'artifacts/datasets/val300.jsonl'),
                   read_jsonl(ROOT / 'data/processed/bird_agent/test.jsonl'),
                   read_jsonl(ROOT / 'reports/m6/rl_preflight_20261118/annotation_quarantine.jsonl'))
    for name, path in [('val', ROOT / 'data/processed/bird_agent/val.jsonl'), ('dev200', ROOT / 'artifacts/datasets/dev200.jsonl')]:
        check_leakage(training, read_jsonl(path), [], [])
    trained = {str(r.get('question_id') or '').split('-')[0] for r in read_jsonl(ROOT / 'artifacts/m6/e1_student_only/sft_student_full_prefer.jsonl')}
    if not trained or '' in trained or set(training) & trained:
        raise SystemExit('SFT training overlap or missing SFT IDs')
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hint_path, ledger = out_dir / 'hints.jsonl', out_dir / 'api_attempts.jsonl'
    completed = validate_completed(read_jsonl(hint_path), rows, a.model) if hint_path.exists() else set()
    attempts = read_jsonl(ledger) if ledger.exists() else []
    pending = [r for r in rows if r['question_id'] not in completed]
    attempt_counts = Counter(r.get('question_id') for r in attempts)
    if set(attempt_counts) - {r['question_id'] for r in rows} or any(n > 2 for n in attempt_counts.values()):
        raise SystemExit('invalid attempt ledger for this input')
    retryable = [r for r in pending if attempt_counts[r['question_id']] < 2]
    work = retryable[:a.limit] if a.limit else retryable
    manifest = {'mode': 'live' if a.confirm_live else 'dry_run', 'model': a.model, 'input_questions': len(rows),
                'completed': len(completed), 'pending': len(pending), 'attempts_used': len(attempts),
                'budget': a.budget, 'budget_remaining': max(0, a.budget - len(attempts)),
                'workers': a.workers, 'budget_exhausted': len(attempts) >= a.budget,
                'input_sha256': hashlib.sha256(Path(a.input).read_bytes()).hexdigest(), 'run_limit': a.limit,
                'retryable_pending': len(retryable), 'attempt_limit_questions': len(pending) - len(retryable)}
    if not a.confirm_live:
        (out_dir / 'dry_run.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        return
    require_gateway_probe(a.gateway_report, a.model)
    from dotenv import dotenv_values
    values = dotenv_values(ROOT / '.env')
    key = values.get('GLM_API_KEY') or values.get('Ds_Key')
    if not key:
        raise SystemExit('API key missing from .env')
    endpoint = teacher_endpoint(ROOT / '.env', ENDPOINT)
    results = Counter()
    stop_event = threading.Event()
    with teacher_client(key, timeout=120) as client:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures = [pool.submit(generate_one, row, model=a.model, endpoint=endpoint, key=key,
                                   client=client, out_dir=out_dir, budget=a.budget, stop_event=stop_event) for row in work]
            for future in futures:
                try:
                    results[future.result()] += 1
                except Exception:
                    results['local_error'] += 1
    attempts = read_jsonl(ledger) if ledger.exists() else []
    completed = validate_completed(read_jsonl(hint_path), rows, a.model) if hint_path.exists() else set()
    attempt_counts = Counter(r.get('question_id') for r in attempts)
    remaining = [r for r in rows if r['question_id'] not in completed]
    manifest.update({'results': dict(results), 'attempts_used': len(attempts),
                     'budget_remaining': max(0, a.budget - len(attempts)),
                     'budget_exhausted': len(attempts) >= a.budget,
                     'completed': len(completed), 'pending': len(remaining),
                     'retryable_pending': sum(attempt_counts[r['question_id']] < 2 for r in remaining),
                     'attempt_limit_questions': sum(attempt_counts[r['question_id']] >= 2 for r in remaining),
                     'circuit_open': stop_event.is_set()})
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for path in out_dir.rglob('*'):
        if path.is_file() and key.encode() in path.read_bytes():
            raise SystemExit('credential detected in output; inspect securely')


if __name__ == '__main__':
    main()
