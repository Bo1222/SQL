import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('behavior', Path(__file__).resolve().parents[1] / 'scripts/stage5_analyze_behavior.py')
behavior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(behavior)


def test_greedy_behavior_and_error_recovery():
    good = {'action': 'sql_execute', 'result': {'status': 'ok', 'rows_preview': [[1]]}}
    bad = {'action': 'sql_execute', 'result': {'status': 'error'}}
    lookup = {'action': 'schema_lookup', 'result': {'status': 'ok'}}
    rows = [
        {'correct': True, 'score': {'ok': True}, 'finish_reason': 'answer_submitted', 'tool_events': [good]},
        {'correct': False, 'score': {'ok': True}, 'finish_reason': 'answer_submitted', 'tool_events': []},
        {'correct': True, 'score': {'ok': True}, 'finish_reason': 'answer_submitted', 'tool_events': [bad, lookup, good]},
        {'correct': False, 'score': {'ok': False, 'error_type': 'no_such_column'}, 'finish_reason': 'answer_submitted', 'tool_events': [bad]},
        {'correct': False, 'score': {}, 'finish_reason': 'invalid_action', 'tool_events': []},
    ]
    result = behavior.analyze(rows)
    assert result['records'] == 5
    assert result['ex_rate'] == 0.4
    assert result['valid_rate'] == 0.6
    assert result['exec_verify_rate'] == 0.6
    assert result['first_exec_failed_count'] == 2
    assert result['error_recovery_rate'] == 0.5
    assert result['strict_error_recovery_rate'] == 0.5
    assert result['failure_buckets'] == {'no_answer': 1, 'no_such_column': 1, 'wrong_result_unverified': 1}
    assert result['top_action_sequences'][0] == {'sequence': ['sql_execute', 'answer_submitted'], 'count': 2}


def test_g8_and_empty_result_recovery():
    empty = {'action': 'sql_execute', 'result': {'status': 'ok', 'rows_preview': []}}
    group = [{'correct': i < 2, 'valid': True, 'sql_executes': 1, 'tool_events': [empty], 'finish_reason': 'answer_submitted'} for i in range(8)]
    r = behavior.analyze([{'rollouts': group}])
    assert (r['pass@1'], r['pass@8'], r['all_wrong_ratio'], r['all_correct_ratio']) == (0.25, 1.0, 0.0, 0.0)
    assert r['first_exec_failed_count'] == 8 and r['error_recovery_rate'] == 0.25
    assert r['strict_first_exec_failed_count'] == 0


def test_g8_without_events_is_not_misreported_as_zero_recovery():
    r = behavior.analyze([{'rollouts':[{'correct':False, 'sql_executes':1, 'valid':True} for _ in range(8)]}])
    assert r['event_records'] == 0
    assert r['error_recovery_rate'] is None and r['strict_error_recovery_rate'] is None
    assert r['top_action_sequences'] == []
