#!/usr/bin/env python3
"""Fail closed before GRPO v2 if its M3 cache and training prompts diverge."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.injection_offpolicy import load_injection_cache

def verify_artifact_hashes(cache_path, hints_path, summary):
    for key, path in (('cache_sha256', cache_path), ('canonical_hints_sha256', hints_path)):
        digest = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        if summary.get(key) != digest.hexdigest():
            raise ValueError(f'M3 summary {key} does not match its artifact')

def verify(cache, rows, summary, *, minimum=50, count_tokens=None):
    source = {}
    for row in rows:
        extra = row.get('extra_info') or {}
        qid = extra.get('question_id')
        if not qid or qid in source:
            raise ValueError('missing or duplicate training question ID')
        if extra.get('split') != 'rl' or extra.get('runtime_contract') != 'A-e1.2-typed-v1':
            raise ValueError('training runtime or split mismatch')
        source[qid] = row
    entry_count = sum(len(values) for values in cache.values())
    if (len(cache) < minimum or summary.get('gate_passed') is not True
            or summary.get('unique_questions') != len(cache) or summary.get('entries') != entry_count
            or summary.get('exec_verified_ratio') != 1.0 or summary.get('eos_valid_ratio') != 1.0
            or summary.get('leakage_overlap') != 0):
        raise ValueError('M3 gate or cache summary does not match')
    for qid, entries in cache.items():
        row = source.get(qid)
        if row is None:
            raise ValueError('cache contains a non-training question')
        raw_prompt = row.get('prompt')
        messages = list(raw_prompt) if raw_prompt is not None else []
        if len(messages) != 1 or messages[0].get('role') != 'user' or not isinstance(messages[0].get('content'), str):
            raise ValueError('training prompt must be a single raw user message')
        prompt_hash = hashlib.sha256(messages[0]['content'].encode('utf-8')).hexdigest()
        prompt_tokens = count_tokens(messages[0]['content']) if count_tokens else None
        for entry in entries:
            if (entry.get('clean_prompt_sha256') != prompt_hash or entry.get('db_id') != row['extra_info'].get('db_id')
                    or (prompt_tokens is not None and entry.get('clean_prompt_tokens') != prompt_tokens)):
                raise ValueError('cached clean prompt or database differs from training data')
    return {'ok':True, 'training_questions':len(source), 'cache_questions':len(cache), 'cache_entries':entry_count}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',required=True);p.add_argument('--cache',required=True);p.add_argument('--summary',required=True);p.add_argument('--out',required=True)
    p.add_argument('--model',default=str(ROOT/'outputs/m6_08m/rl_grpo_refplan_standard_20261127_213810/global_step_200/actor/huggingface'))
    p.add_argument('--hints',default=str(ROOT/'artifacts/m6/sprint_v2/privileged_hints/hints.jsonl'))
    a=p.parse_args()
    try:
        import pandas as pd
        from transformers import AutoTokenizer
        summary=json.loads(Path(a.summary).read_text(encoding='utf-8'))
        verify_artifact_hashes(a.cache,a.hints,summary)
        records=pd.read_parquet(a.train).to_dict('records')
        if len(records)!=3617: raise ValueError('expanded training pool must contain 3,617 rows')
        tokenizer=AutoTokenizer.from_pretrained(a.model,trust_remote_code=False)
        if tokenizer.eos_token_id != 151645: raise ValueError('student tokenizer EOS token must be 151645')
        result=verify(load_injection_cache(a.cache),records,summary,
                      count_tokens=lambda text:len(tokenizer.encode(text,add_special_tokens=False)))
    except Exception as exc:
        result={'ok':False,'error_type':type(exc).__name__,'error':str(exc)}
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return 0 if result['ok'] else 2

if __name__=='__main__': raise SystemExit(main())
