import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('hard', Path(__file__).resolve().parents[1] / 'scripts/stage4_extract_hard_questions.py')
hard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hard)


def test_check_leakage():
    train = {'one': {'db_id': 'db1'}}
    hard.check_leakage(train, [{'id': 'two', 'db_id': 'db2'}], [{'id': 'three', 'db_id': 'db3'}], [{'id': 'four'}])
    for val, test, quarantine in [([{'id': 'one', 'db_id': 'db2'}], [], []), ([{'id': 'two', 'db_id': 'db1'}], [], []), ([], [{'id': 'two', 'db_id': 'db1'}], []), ([], [], [{'id': 'one'}])]:
        with pytest.raises(SystemExit) as exc:
            hard.check_leakage(train, val, test, quarantine)
        assert exc.value.code == 2


def test_latest_complete_group_and_difficulty(tmp_path, monkeypatch):
    trace = tmp_path / 'trace.jsonl'
    probe = tmp_path / 'probe.jsonl'
    records = []
    for step, uid, n in [(150, 'old', 8), (250, 'new', 8), (300, 'incomplete', 3)]:
        for i in range(n):
            records.append({'question_id': 'one', 'step': step, 'uid': uid, 'rollout_n': i, 'final_sql': f'{step}-{i}'})
    trace.write_text(''.join(json.dumps(r) + '\n' for r in records))
    probe.write_text(json.dumps({'id': 'two', 'n': 4, 'rollouts': [{'correct': False, 'final_sql': 'wrong'} for _ in range(4)]}) + '\n')
    train = {qid: {'id': qid, 'question_id': qid, 'db_id': 'db', 'db_path': 'db', 'gold_sql': 'gold'} for qid in ('one', 'two')}
    groups = hard.latest_groups([str(trace)], [str(probe)], train, 150)
    assert len(groups['one']) == 8 and all(r['step'] == 250 for r in groups['one'])
    monkeypatch.setattr(hard, 'score_sql', lambda *a, **k: {'correct': a[1].endswith('-0'), 'reward_available': True})
    result = hard.select_hard(train, groups, 0.125, 10, workers=1)
    assert [(r['question_id'], r['observed_rollouts'], r['observed_successes']) for r in result] == [('two', 4, 0), ('one', 8, 1)]
    assert len(result[0]['student_failure_summary']) <= 400


def test_unavailable_rollout_does_not_enter_pool(monkeypatch):
    train = {'one': {'question_id': 'one', 'db_path': 'db', 'gold_sql': 'gold'}}
    groups = {'one': [{'final_sql': 'x'} for _ in range(8)]}
    monkeypatch.setattr(hard, 'score_sql', lambda *a, **k: {'correct': False, 'reward_available': False})
    assert hard.select_hard(train, groups, 0.125, 10) == []
