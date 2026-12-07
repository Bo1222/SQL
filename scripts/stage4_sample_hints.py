#!/usr/bin/env python3
"""Collect validated student trajectories with a training-only diagnostic hint."""
from __future__ import annotations

import argparse
import fcntl
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent.runtime_contract import contract_for, config as runtime_config, load_store  # noqa: E402
from agent.sql_episode import run_episode  # noqa: E402
from eval.backends import build_backend  # noqa: E402
from eval.evaluate_agent import build_eval_prompt, shard_rows  # noqa: E402
from reward.bird_ex_reward import score_sql  # noqa: E402
from scripts.stage4_extract_hard_questions import check_leakage, load_training, read_jsonl  # noqa: E402
from scripts.stage4_generate_hints import validate_hint  # noqa: E402
from scripts.stage5_probe_pass8 import SamplingVLLMEngine, stable_seed  # noqa: E402
from tools.sql_execute import SQLExecuteTool  # noqa: E402

CONTRACT = 'A-e1.2-typed-v1'
EOS = 151645
MODEL = str(ROOT / 'outputs/m6_08m/rl_grpo_refplan_standard_20261127_213810/global_step_200/actor/huggingface')


def insert_hint(clean_prompt, hint):
    marker = '### Trajectory\n'
    if clean_prompt.count(marker) != 1:
        raise ValueError('prompt trajectory marker missing or ambiguous')
    return clean_prompt.replace(marker, f'### Diagnostic Hint\n{hint}\n{marker}', 1)


def make_entry(row, state, scored, clean_prompt, clean_ids, rollout):
    if (scored.get('correct') is not True or not scored.get('reward_available', True)
            or scored.get('infrastructure_error') or state.get('finish_reason') != 'answer_submitted'
            or state.get('sql_executes', 0) < 1 or state.get('infrastructure_error')
            or state.get('invalid') != 0):
        return None
    segments = state.get('segments') or []
    if not segments or segments[0].get('kind') != 'prompt':
        return None
    response_ids, response_mask, actions = [], [], 0
    for segment in segments[1:]:
        kind, ids = segment.get('kind'), list(segment.get('ids') or [])
        if kind == 'action':
            if not ids or ids[-1] != EOS:
                return None
            actions += 1
            response_mask.extend([1] * len(ids))
        elif kind == 'observation':
            response_mask.extend([0] * len(ids))
        else:
            return None
        response_ids.extend(ids)
    if (not actions or not response_ids or len(response_ids) > 4096 or
            len(clean_ids) + len(response_ids) > 8192 or not sum(response_mask)):
        return None
    return {'question_id': row['question_id'], 'db_id': row['db_id'], 'rollout': rollout,
            'clean_prompt_sha256': hashlib.sha256(clean_prompt.encode()).hexdigest(),
            'clean_prompt_tokens': len(clean_ids), 'response_ids': response_ids,
            'response_mask': response_mask, 'response_tokens': len(response_ids),
            'action_tokens': sum(response_mask), 'tool_calls': state['tool_calls'],
            'schema_lookups': state['schema_lookups'], 'sql_executes': state['sql_executes'],
            'final_sql': state['final_sql'], 'runtime_contract': CONTRACT,
            'provenance': 'hint_guided_student_self_sample'}


def valid_cached_entry(row):
    ids, mask = row.get('response_ids') or [], row.get('response_mask') or []
    tool_calls = row.get('tool_calls', -1)
    lookups = row.get('schema_lookups', -1)
    executes = row.get('sql_executes', -1)
    prompt_tokens = row.get('clean_prompt_tokens', -1)
    if (row.get('runtime_contract') != CONTRACT or row.get('provenance') != 'hint_guided_student_self_sample'
            or not all(type(x) is int for x in (tool_calls, lookups, executes, prompt_tokens))
            or not (0 <= lookups <= 2 and 1 <= executes <= 2 and tool_calls == lookups + executes <= 4)
            or not isinstance(row.get('rollout'), int) or not 0 <= row['rollout'] < 8
            or not isinstance(row.get('final_sql'), str) or not row['final_sql'].strip()
            or not isinstance(row.get('clean_prompt_sha256'), str)
            or not re.fullmatch(r'[0-9a-f]{64}', row['clean_prompt_sha256'])
            or not ids or len(ids) != len(mask) or len(ids) > 4096
            or any(type(i) is not int for i in ids) or any(m not in (0, 1) for m in mask)
            or row.get('response_tokens') != len(ids) or row.get('action_tokens') != sum(mask)
            or prompt_tokens <= 0 or prompt_tokens + len(ids) > 8192
            or mask[0] != 1 or mask[-1] != 1):
        return False
    # An action ends at each 1 -> 0 boundary and at the end of the response.
    ends = [i for i, bit in enumerate(mask) if bit == 1 and (i == len(mask)-1 or mask[i+1] == 0)]
    return bool(ends) and all(ids[i] == EOS for i in ends)


def best_entries(entries, maximum=2):
    return sorted(entries, key=lambda e: (e['tool_calls'] > 4, len(e['response_ids']), e['rollout']))[:maximum]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def model_identity(path):
    model = Path(path).resolve()
    files = sorted(model.glob('*.safetensors'))
    if not files or not (model / 'config.json').is_file():
        raise ValueError('incomplete model checkpoint')
    metadata = [p for p in (model / 'config.json', model / 'tokenizer.json', model / 'tokenizer_config.json',
                            model / 'special_tokens_map.json', model / 'model.safetensors.index.json') if p.is_file()]
    return {'path': str(model), 'metadata_sha256': {p.name: sha256_file(p) for p in metadata},
            'weights': [{'name': f.name, 'bytes': f.stat().st_size, 'mtime_ns': f.stat().st_mtime_ns} for f in files]}


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)


def initialize_run(path, journal_path, identity):
    path, journal_path = Path(path), Path(journal_path)
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != identity:
            raise ValueError('resume parameters or input snapshot changed')
    else:
        if journal_path.exists():
            raise ValueError('rollout journal exists without run identity')
        atomic_json(path, identity)


def load_rollout_journal(path, rows_by_id, n, seed):
    path = Path(path)
    if not path.exists(): return {}
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        end = data.rfind(b'\n') + 1
        with path.open('r+b') as f:
            f.truncate(end); f.flush(); os.fsync(f.fileno())
        data = data[:end]
    records = {}
    for line in data.splitlines():
        record = json.loads(line)
        qid, rollout = record.get('question_id'), record.get('rollout')
        key = (qid, rollout)
        if (qid not in rows_by_id or type(rollout) is not int or not 0 <= rollout < n or key in records
                or record.get('seed') != stable_seed(f"{qid}|hint|{rollout}|{seed}")
                or record.get('status') not in ('accepted', 'rejected')):
            raise ValueError('invalid or duplicate rollout journal record')
        entry = record.get('entry')
        if record['status'] == 'accepted':
            if (record.get('correct') is not True or not isinstance(entry, dict) or entry.get('question_id') != qid
                    or entry.get('rollout') != rollout or entry.get('db_id') != rows_by_id[qid]['db_id']
                    or not valid_cached_entry(entry)):
                raise ValueError('invalid accepted rollout journal entry')
        elif entry is not None:
            raise ValueError('rejected rollout must not contain a cache entry')
        records[key] = record
    return records


def append_rollout(path, record):
    with Path(path).open('a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
        f.flush(); os.fsync(f.fileno())


def write_completed_shard(out, selected, records, identity):
    n = identity['rollouts_per_question']
    expected = {(row['question_id'], r) for row in selected for r in range(n)}
    if set(records) != expected:
        raise ValueError('cannot finalize an incomplete shard')
    grouped = {}
    for (qid, _), record in records.items():
        if record['status'] == 'accepted':
            grouped.setdefault(qid, []).append(record['entry'])
    results = [entry for row in selected for entry in best_entries(grouped.get(row['question_id'], []), identity['max_per_question'])]
    out = Path(out)
    temp = out.with_name(out.name + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        for entry in results: f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(temp, out)
    summary = {'questions':len(selected), 'entries':len(results), 'unique_questions':len(grouped),
               'shard_index':identity['shard_index'], 'num_shards':identity['num_shards'],
               'smoke':identity['smoke'], 'question_ids':[r['question_id'] for r in selected],
               'rollouts_completed':len(records), 'rollouts_per_question':n,
               'input_sha256':identity['input_sha256'], 'hints_sha256':identity['hints_sha256']}
    atomic_json(out.with_suffix('.summary.json'), summary)
    return summary


def protected_training():
    train = load_training(ROOT / 'artifacts/m6/sprint_v2/rl_expanded_A_typed_v1.parquet')
    val = read_jsonl(ROOT / 'artifacts/datasets/val300.jsonl')
    test = read_jsonl(ROOT / 'data/processed/bird_agent/test.jsonl')
    quarantine = read_jsonl(ROOT / 'reports/m6/rl_preflight_20261118/annotation_quarantine.jsonl')
    check_leakage(train, val, test, quarantine)
    check_leakage(train, read_jsonl(ROOT / 'data/processed/bird_agent/val.jsonl'),
                  read_jsonl(ROOT / 'artifacts/datasets/dev200.jsonl'), [])
    trained = {str(r.get('question_id') or '').split('-')[0] for r in read_jsonl(ROOT / 'artifacts/m6/e1_student_only/sft_student_full_prefer.jsonl')}
    if not trained or '' in trained or set(train) & trained:
        raise ValueError('SFT training overlap or missing SFT IDs')
    return train


def validated_hints(hints, train):
    hint_map = {}
    for hint in hints:
        qid = hint.get('question_id')
        text = hint.get('hint')
        encoded = json.dumps({'hint': text}, ensure_ascii=False)
        if (qid not in train or hint.get('db_id') != train[qid]['db_id']
                or hint.get('valid_hint') is not True or hint.get('model') not in ('deepseek-flash', 'deepseek-v4-flash')
                or not validate_hint(encoded)[0] or qid in hint_map):
            raise ValueError('invalid, duplicate or non-training hint')
        hint_map[qid] = text
    return hint_map


def merge_files(pattern, out, maximum):
    train = protected_training()
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise ValueError('no shard files found')
    grouped = {}
    batches = {}
    batch_snapshots = {}
    completed_questions = set()
    seen_rollouts = set()
    for path in paths:
        summary_path = Path(path).with_suffix('.summary.json')
        if not summary_path.is_file():
            raise ValueError('missing shard completion summary')
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        shard = summary.get('shard_index')
        if summary.get('smoke') is not False:
            raise ValueError('smoke or unmarked shard cannot be merged into a training cache')
        batch = str(Path(path).resolve().parent)
        shards = batches.setdefault(batch, set())
        if summary.get('num_shards') != 4 or shard not in range(4) or shard in shards:
            raise ValueError('missing or duplicate shard index')
        shards.add(shard)
        if batch not in batch_snapshots:
            question_path, hint_path = Path(batch) / 'questions.jsonl', Path(batch) / 'hints.jsonl'
            if not question_path.is_file() or not hint_path.is_file():
                raise ValueError('missing immutable batch snapshot')
            batch_rows, batch_hints = read_jsonl(question_path), read_jsonl(hint_path)
            hint_map = validated_hints(batch_hints, train)
            batch_ids = [r.get('question_id') for r in batch_rows]
            if (not batch_ids or len(set(batch_ids)) != len(batch_ids)
                    or set(batch_ids) != set(hint_map) or any(q not in train for q in batch_ids)):
                raise ValueError('invalid batch snapshot questions')
            batch_snapshots[batch] = (batch_rows, sha256_file(question_path), sha256_file(hint_path))
        batch_rows, input_sha, hint_sha = batch_snapshots[batch]
        expected_ids = {r['question_id'] for r in shard_rows(batch_rows, shard, 4)}
        if (summary.get('input_sha256') != input_sha or summary.get('hints_sha256') != hint_sha
                or summary.get('rollouts_per_question') != 8
                or summary.get('rollouts_completed') != len(expected_ids) * 8):
            raise ValueError('incomplete or mismatched shard snapshot')
        completed_ids = set(summary.get('question_ids') or [])
        if completed_ids != expected_ids or len(completed_ids) != summary.get('questions') or completed_ids & completed_questions:
            raise ValueError('shard completion record is inconsistent')
        completed_questions.update(completed_ids)
        entries = read_jsonl(path)
        if len(entries) != summary.get('entries'):
            raise ValueError('shard entry count mismatch')
        for entry in entries:
            qid = entry.get('question_id')
            if qid not in completed_ids or qid not in train or entry.get('db_id') != train[qid]['db_id'] or not valid_cached_entry(entry):
                raise ValueError('invalid or non-training cache entry')
            key = (qid, entry['rollout'])
            if key in seen_rollouts:
                raise ValueError('duplicate question rollout')
            seen_rollouts.add(key)
            grouped.setdefault(qid, []).append(entry)
    if any(shards != set(range(4)) for shards in batches.values()):
        raise ValueError('all four shards of every batch must complete before merge')
    rows = [entry for qid in sorted(grouped) for entry in best_entries(grouped[qid], maximum)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    summary = {'unique_questions': len(grouped), 'entries': len(rows),
               'exec_verified_ratio': 1.0 if rows else 0.0, 'eos_valid_ratio': 1.0 if rows else 0.0,
               'leakage_overlap': 0, 'gate_passed': len(grouped) >= 50,
               'batches': len(batches), 'completed_questions': len(completed_questions)}
    out.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', default=str(ROOT / 'artifacts/m6/sprint_v2/hard_train_questions.jsonl'))
    p.add_argument('--hints', default=str(ROOT / 'artifacts/m6/sprint_v2/privileged_hints/hints.jsonl'))
    p.add_argument('--model', default=MODEL)
    p.add_argument('--catalog-dir', default=str(ROOT / 'artifacts/catalog'))
    p.add_argument('--out', required=True)
    p.add_argument('--num-shards', type=int, default=4)
    p.add_argument('--shard-idx', type=int, default=0)
    p.add_argument('--max-per-question', type=int, default=2)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--smoke', action='store_true', help='run one question and two rollouts per shard')
    p.add_argument('--merge-glob', default='')
    a = p.parse_args()
    if a.max_per_question < 1 or a.max_per_question > 2:
        p.error('max-per-question must be 1 or 2')
    if a.merge_glob:
        merge_files(a.merge_glob, Path(a.out), a.max_per_question)
        return
    if a.num_shards != 4 or a.shard_idx not in range(4) or Path(a.model).resolve() != Path(MODEL).resolve():
        p.error('requires four shards and the step200 model')
    train = protected_training()
    rows = read_jsonl(a.input)
    hints = read_jsonl(a.hints)
    hint_map = validated_hints(hints, train)
    selected = []
    seen_rows = set()
    for row in rows:
        qid = row.get('question_id')
        if qid in seen_rows or qid not in train or any(row.get(k) != train[qid].get(k) for k in ('id', 'db_id', 'db_path', 'metadata_path', 'question', 'evidence', 'gold_sql')):
            raise ValueError('non-training or modified input row')
        seen_rows.add(qid)
        if qid in hint_map:
            selected.append(row)
    selected = shard_rows(selected, a.shard_idx, a.num_shards)
    if not selected:
        raise SystemExit('empty shard')
    if a.smoke:
        selected = selected[:1]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    journal = out.with_suffix('.rollouts.jsonl')
    identity_path = out.with_suffix('.run.json')
    progress = out.with_suffix('.progress.json')
    n = 2 if a.smoke else 8
    from agent.runtime_contract import FINGERPRINTS
    identity = {'input_sha256':sha256_file(a.input), 'hints_sha256':sha256_file(a.hints),
                'model':model_identity(a.model), 'runtime_contract':CONTRACT,
                'runtime_fingerprint':FINGERPRINTS[CONTRACT],
                'code_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in
                               (ROOT/'scripts/stage4_sample_hints.py', ROOT/'agent/sql_episode.py',
                                ROOT/'agent/runtime_contract.py', ROOT/'scripts/stage5_probe_pass8.py')},
                'num_shards':a.num_shards, 'shard_index':a.shard_idx, 'seed':a.seed,
                'smoke':a.smoke, 'rollouts_per_question':n, 'max_per_question':a.max_per_question,
                'question_ids':[r['question_id'] for r in selected]}
    with out.with_suffix('.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit('another process owns this shard') from exc
        initialize_run(identity_path, journal, identity)
        by_id = {r['question_id']:r for r in selected}
        records = load_rollout_journal(journal, by_id, n, a.seed)
        total = len(selected) * n
        if len(records) == total:
            write_completed_shard(out, selected, records, identity)
            return
        atomic_json(progress, {'completed_rollouts':len(records), 'total_rollouts':total,
                               'accepted_rollouts':sum(r['status']=='accepted' for r in records.values())})
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(a.model, trust_remote_code=False)
        if tokenizer.eos_token_id != EOS:
            raise SystemExit('unexpected EOS token')
        contract = contract_for(CONTRACT)
        cfg = runtime_config(CONTRACT)
        engine = SamplingVLLMEngine(a.model, max_model_len=8192, temperature=1.0, top_p=1.0)
        args = SimpleNamespace(prompt_mode='query', max_tools=4, chat_template=False)
        stores = {}
        for row in selected:
            db_id = row['db_id']; qid = row['question_id']
            if all((qid, rollout) in records for rollout in range(n)):
                continue
            metadata = json.loads(Path(row['metadata_path']).read_text(encoding='utf-8'))
            if db_id not in stores:
                stores[db_id] = load_store(a.catalog_dir, db_id, row['db_path'])
            store = stores[db_id]
            clean_prompt, _ = build_eval_prompt(row, metadata, args, tokenizer, store=store, contract_id=CONTRACT)
            clean_ids = tokenizer.encode(clean_prompt, add_special_tokens=False)
            hinted = insert_hint(clean_prompt, hint_map[qid])
            schema_tool = build_backend('unified', row, tokenizer=tokenizer, catalog_dir=a.catalog_dir,
                                        token_budget=1024, enable_value_lookup=False,
                                        retrieval_version='E1.2', resolve_implicit_fks=True)
            sql_tool = SQLExecuteTool(row['db_path'], timeout=contract['tool_timeout'],
                                      preview_rows=contract['preview_rows'], failure_policy='typed-v1')
            for rollout in range(n):
                if (qid, rollout) in records: continue
                seed = stable_seed(f"{qid}|hint|{rollout}|{a.seed}")
                engine.reset(seed)
                state = run_episode(row, tokenizer, engine, schema_tool, sql_tool, cfg, prompt=hinted)
                scored = score_sql(row['db_path'], state.get('final_sql'), row['gold_sql'], timeout=30, score_mode='bird_set', typed=True)
                if state.get('infrastructure_error') or scored.get('infrastructure_error') or not scored.get('reward_available', True):
                    raise RuntimeError('rollout infrastructure or reward unavailable; resume this shard')
                entry = make_entry(row, state, scored, clean_prompt, clean_ids, rollout)
                record = {'question_id':qid, 'rollout':rollout, 'seed':seed,
                          'status':'accepted' if entry else 'rejected', 'entry':entry,
                          'correct':bool(scored.get('correct')), 'finish_reason':state.get('finish_reason'),
                          'sql_executes':state.get('sql_executes',0), 'invalid':state.get('invalid')}
                append_rollout(journal, record)
                records[(qid,rollout)] = record
                atomic_json(progress, {'completed_rollouts':len(records), 'total_rollouts':total,
                                       'accepted_rollouts':sum(r['status']=='accepted' for r in records.values())})
        write_completed_shard(out, selected, records, identity)


if __name__ == '__main__':
    main()
