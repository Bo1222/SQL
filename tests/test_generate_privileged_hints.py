import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('hints', ROOT / 'scripts/stage4_generate_hints.py')
hints = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hints)


def test_hint_validation_and_fences():
    assert hints.validate_hint('```json\n{"hint":"Inspect students.name."}\n```') == (True, 'ok')
    assert hints.validate_hint('{"hint":"SELECT name FROM students"}') == (False, 'sql_leak')
    assert hints.validate_hint('{"hint":"SELECT 1"}') == (False, 'sql_leak')
    assert hints.validate_hint('{"hint":"<sql_execute>bad</sql_execute>"}') == (False, 'sql_leak')
    assert hints.validate_hint('{"hint":"' + 'word ' * 121 + '"}') == (False, 'too_long')
    assert hints.validate_hint('{"hint":""}')[0] is False
    assert hints.validate_hint('not json')[0] is False


def test_prompt_uses_catalog_and_reasoning_budget(tmp_path):
    metadata=tmp_path / 'meta.json'
    metadata.write_text(json.dumps({'db_id':'db','tables':[{'name':'students','columns':[{'name':'id'}]}]}))
    row={'db_id':'db','metadata_path':str(metadata),'question':'question','evidence':'',
         'gold_sql':'SELECT id FROM students','student_failure_summary':'bad'}
    body=hints.build_body(row,'deepseek-v4-flash')
    assert body['model']=='deepseek-v4-flash' and body['max_tokens'] >= 1024
    assert 'Tables (catalog): ["students"]' in body['messages'][1]['content']
    assert body['messages'][0]['content']==hints.SYSTEM_PROMPT


def test_budget_is_atomic_and_persistent(tmp_path):
    ledger = tmp_path / 'attempts.jsonl'
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda i: hints.reserve_attempt(ledger, str(i), 10), range(40)))
    assert sum(allowed for allowed, _ in results) == 10
    assert len(hints.read_jsonl(ledger)) == 10
    assert hints.reserve_attempt(ledger, 'another', 10) == (False, 'budget_exhausted')


def test_retries_sql_leak_once_and_redacts(tmp_path):
    metadata = tmp_path / 'metadata.json'
    metadata.write_text(json.dumps({'db_id': 'db', 'tables': [{'name': 'students', 'columns': ['id']}]}))
    row = {'id': 'q', 'question_id': 'q', 'db_id': 'db', 'question': 'question', 'evidence': '',
           'metadata_path': str(metadata), 'gold_sql': 'SELECT id FROM students', 'student_failure_summary': 'wrong'}
    class Response:
        def __init__(self, text): self.text = text
        def raise_for_status(self): pass
        def json(self): return {'choices': [{'message': {'content': self.text}}]}
    class Client:
        def __init__(self): self.answers = iter(['{"hint":"SELECT id FROM students"}', '{"hint":"Inspect students.id; secret-value"}'])
        def post(self, endpoint, json): return Response(next(self.answers))
    result = hints.generate_one(row, model='deepseek-flash', endpoint='https://example.invalid', key='secret-value',
                                client=Client(), out_dir=tmp_path, budget=5)
    assert result == 'success'
    assert len(hints.read_jsonl(tmp_path / 'api_attempts.jsonl')) == 2
    saved = hints.read_jsonl(tmp_path / 'hints.jsonl')
    assert saved[0]['hint'] == 'Inspect students.id; [redacted]'
    assert 'secret-value' not in (tmp_path / 'hints.jsonl').read_text()
    assert hints.reserve_attempt(tmp_path / 'api_attempts.jsonl', 'q', 5) == (False, 'attempt_limit')


def test_http_error_records_only_status_not_secrets(tmp_path):
    import httpx
    import threading
    meta=tmp_path/'meta.json';meta.write_text(json.dumps({'db_id':'db','tables':[{'name':'t'}]}))
    row={'question_id':'q','db_id':'db','metadata_path':str(meta),'question':'q','gold_sql':'SELECT 1'}
    class Client:
        def post(self, endpoint, json):
            request=httpx.Request('POST',endpoint)
            return httpx.Response(429,request=request,text='secret-value')
    stop=threading.Event()
    assert hints.generate_one(row,model='deepseek-v4-flash',endpoint='https://example.invalid',key='secret-value',client=Client(),out_dir=tmp_path,budget=2,stop_event=stop)=='http_429'
    assert stop.is_set()
    assert hints.generate_one(row,model='deepseek-v4-flash',endpoint='https://example.invalid',key='secret-value',client=Client(),out_dir=tmp_path,budget=2,stop_event=stop)=='circuit_open'
    assert len(hints.read_jsonl(tmp_path/'api_attempts.jsonl'))==1
    assert 'secret-value' not in (tmp_path/'api_attempts.jsonl').read_text()


def test_reject_non_training_and_leakage():
    original = {'id': 'q', 'question_id': 'q', 'db_id': 'train', 'question': 'question', 'evidence': '',
                'db_path': 'db', 'metadata_path': 'meta', 'gold_sql': 'SELECT 1'}
    train = {'q': original}
    hints.validate_input([dict(original)], train, [{'id': 'v', 'db_id': 'val'}], [{'id': 't', 'db_id': 'test'}], [])
    with pytest.raises(ValueError):
        hints.validate_input([{**original, 'question_id': 'other'}], train, [], [], [])
    with pytest.raises(SystemExit) as exc:
        hints.validate_input([original], train, [{'id': 'v', 'db_id': 'train'}], [], [])
    assert exc.value.code == 2


def test_live_requires_a_successful_probe_for_the_selected_model(tmp_path):
    report = tmp_path / 'gateway.json'
    with pytest.raises(ValueError, match='gateway probe'):
        hints.require_gateway_probe(report, 'deepseek-flash')
    results = [{'label': label, 'status': 200, 'chat_response': True}
               for label in ('ping', 'select_star', 'substr_trigger')]
    report.write_text(json.dumps({'gateway_ok': True, 'model': 'deepseek-flash', 'probes': results}))
    hints.require_gateway_probe(report, 'deepseek-flash')
    with pytest.raises(ValueError, match='different model'):
        hints.require_gateway_probe(report, 'another-model')
    results[0]['status'] = 404
    report.write_text(json.dumps({'gateway_ok': True, 'model': 'deepseek-flash', 'probes': results}))
    with pytest.raises(ValueError, match='gateway probe'):
        hints.require_gateway_probe(report, 'deepseek-flash')


def test_resume_revalidates_hints_and_uses_only_input_questions():
    rows = [{'question_id': 'q', 'db_id': 'db'}]
    hint = {'question_id': 'q', 'db_id': 'db', 'model': 'deepseek-flash',
            'valid_hint': True, 'hint': 'Inspect table t.'}
    assert hints.validate_completed([hint], rows, 'deepseek-flash') == {'q'}
    for invalid in ({**hint, 'hint': 'SELECT 1'}, {**hint, 'question_id': 'outside'},
                    {**hint, 'db_id': 'other'}, {**hint, 'valid_hint': False},
                    {**hint, 'model': 'other'}):
        with pytest.raises(ValueError):
            hints.validate_completed([invalid], rows, 'deepseek-flash')
    with pytest.raises(ValueError):
        hints.validate_completed([hint, hint], rows, 'deepseek-flash')
