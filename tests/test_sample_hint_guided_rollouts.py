import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('hint_rollouts', Path(__file__).resolve().parents[1] / 'scripts/stage4_sample_hints.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def state():
    return {'finish_reason': 'answer_submitted', 'sql_executes': 1, 'schema_lookups': 0,
            'tool_calls': 1, 'invalid': 0, 'infrastructure_error': False, 'final_sql': 'SELECT 1',
            'segments': [{'kind': 'prompt', 'ids': [999]},
                         {'kind': 'action', 'ids': [1, m.EOS]},
                         {'kind': 'observation', 'ids': [3, 4]},
                         {'kind': 'action', 'ids': [5, m.EOS]}]}


def test_hint_insertion_and_clean_response_mask():
    prompt = 'question\n### Trajectory\n'
    assert m.insert_hint(prompt, 'look here') == 'question\n### Diagnostic Hint\nlook here\n### Trajectory\n'
    entry = m.make_entry({'question_id': 'q', 'db_id': 'db'}, state(), {'correct': True}, prompt, [1, 2], 0)
    assert entry['response_ids'] == [1, m.EOS, 3, 4, 5, m.EOS]
    assert entry['response_mask'] == [1, 1, 0, 0, 1, 1]
    assert entry['response_tokens'] == 6 and entry['action_tokens'] == 4
    assert m.valid_cached_entry(entry)


def test_reject_wrong_unverified_missing_eos_or_overflow():
    row = {'question_id': 'q', 'db_id': 'db'}
    for alteration in ('wrong', 'unverified', 'eos', 'overflow', 'invalid'):
        s = state()
        score, clean = {'correct': True}, [1]
        if alteration == 'wrong': score = {'correct': False}
        if alteration == 'unverified': s['sql_executes'] = 0
        if alteration == 'eos': s['segments'][1]['ids'] = [1]
        if alteration == 'overflow': clean = [1] * 8192
        if alteration == 'invalid': s['invalid'] = 1
        assert m.make_entry(row, s, score, 'prompt', clean, 0) is None


def test_cache_checks_all_action_boundaries():
    entry = m.make_entry({'question_id': 'q', 'db_id': 'db'}, state(), {'correct': True}, 'prompt', [1], 0)
    entry['response_ids'][1] = 3
    assert not m.valid_cached_entry(entry)


@pytest.mark.parametrize('field,value', [
    ('response_tokens', 99), ('action_tokens', 99), ('sql_executes', 3),
    ('tool_calls', 4), ('clean_prompt_sha256', 'invalid'), ('rollout', 8),
    ('final_sql', ''),
])
def test_reject_inconsistent_cached_metadata(field, value):
    entry = m.make_entry({'question_id': 'q', 'db_id': 'db'}, state(), {'correct': True}, 'prompt', [1], 0)
    entry[field] = value
    assert not m.valid_cached_entry(entry)


def test_select_shortest_two():
    entries = [{'tool_calls': 2, 'response_ids': [1] * n, 'rollout': i} for i, n in enumerate((9, 3, 5))]
    assert [len(r['response_ids']) for r in m.best_entries(entries)] == [3, 5]


def test_hint_input_revalidated_before_sampling():
    train = {'q': {'db_id': 'db'}}
    hint = {'question_id': 'q', 'db_id': 'db', 'hint': 'Inspect t.x.',
            'model': 'deepseek-flash', 'valid_hint': True}
    assert m.validated_hints([hint], train) == {'q': 'Inspect t.x.'}
    assert m.validated_hints([{**hint, 'model':'deepseek-v4-flash'}], train) == {'q': 'Inspect t.x.'}
    for invalid in ({**hint, 'hint': 'SELECT * FROM t'}, {**hint, 'question_id': 'other'},
                    {**hint, 'model': 'other'}, {**hint, 'valid_hint': False}):
        with pytest.raises(ValueError):
            m.validated_hints([invalid], train)
    with pytest.raises(ValueError):
        m.validated_hints([hint, hint], train)


def test_two_action_episode_smoke_uses_real_sqlite(tmp_path):
    db = tmp_path / 'demo.sqlite'
    con = sqlite3.connect(db)
    con.execute('CREATE TABLE t (x INTEGER)')
    con.execute('INSERT INTO t VALUES (7)')
    con.commit()
    con.close()

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]
        def decode(self, ids, skip_special_tokens=True):
            return ''.join(chr(i) for i in ids if i != m.EOS)

    tok = Tokenizer()
    actions = iter(('<sql_execute>SELECT x FROM t</sql_execute>', '<answer>SELECT x FROM t</answer>'))
    def generate(ids, limit):
        return tok.encode(next(actions)) + [m.EOS]

    prompt = 'question\n### Trajectory\n'
    row = {'id': 'q', 'question_id': 'q', 'db_id': 'db', 'question': 'q', 'db_path': str(db), 'gold_sql': 'SELECT x FROM t'}
    episode = m.run_episode(row, tok, generate, lambda arg: {'status': 'ok'},
                            m.SQLExecuteTool(str(db), failure_policy='typed-v1'), m.runtime_config(m.CONTRACT),
                            prompt=m.insert_hint(prompt, 'inspect t.x'))
    score = m.score_sql(str(db), episode['final_sql'], row['gold_sql'], score_mode='bird_set', typed=True)
    entry = m.make_entry(row, episode, score, prompt, tok.encode(prompt), 0)
    assert entry is not None and m.valid_cached_entry(entry)


def test_merge_requires_all_shards_and_enforces_training_membership(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'protected_training', lambda: {'q': {'db_id': 'db'}})
    (tmp_path/'questions.jsonl').write_text(json.dumps({'question_id':'q'})+'\n')
    (tmp_path/'hints.jsonl').write_text(json.dumps({'question_id':'q','db_id':'db','model':'deepseek-v4-flash','hint':'Inspect t.x.','valid_hint':True})+'\n')
    ih=m.sha256_file(tmp_path/'questions.jsonl');hh=m.sha256_file(tmp_path/'hints.jsonl')
    entry = m.make_entry({'question_id': 'q', 'db_id': 'db'}, state(), {'correct': True}, 'prompt', [1], 0)
    for shard in range(4):
        path = tmp_path / f'shard_{shard}.jsonl'
        path.write_text(json.dumps(entry) + '\n' if shard == 0 else '')
        path.with_suffix('.summary.json').write_text(json.dumps({
            'shard_index': shard, 'num_shards': 4,
            'questions': 1 if shard == 0 else 0, 'entries': 1 if shard == 0 else 0,
            'question_ids': ['q'] if shard == 0 else [], 'smoke': False,'rollouts_per_question':8,
            'rollouts_completed':8 if shard==0 else 0,'input_sha256':ih,'hints_sha256':hh,
        }))
    summary = m.merge_files(str(tmp_path / 'shard_*.jsonl'), tmp_path / 'merged.jsonl', 2)
    assert summary['entries'] == 1 and summary['unique_questions'] == 1 and not summary['gate_passed']
    smoke = tmp_path / 'shard_1.summary.json'
    payload = json.loads(smoke.read_text())
    payload['smoke'] = True
    smoke.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='smoke'):
        m.merge_files(str(tmp_path / 'shard_*.jsonl'), tmp_path / 'merged.jsonl', 2)
    payload['smoke'] = False
    smoke.write_text(json.dumps(payload))
    (tmp_path / 'shard_3.summary.json').unlink()
    with pytest.raises(ValueError, match='completion summary'):
        m.merge_files(str(tmp_path / 'shard_*.jsonl'), tmp_path / 'merged.jsonl', 2)


def test_rollout_journal_recovers_partial_write_and_finishes_without_replay(tmp_path):
    out=tmp_path/'shard_0.jsonl'; journal=out.with_suffix('.rollouts.jsonl'); run=out.with_suffix('.run.json')
    row={'question_id':'q','db_id':'db'}
    identity={'rollouts_per_question':2,'max_per_question':2,'shard_index':0,'num_shards':4,
              'smoke':True,'input_sha256':'input','hints_sha256':'hints'}
    m.initialize_run(run,journal,identity)
    entry=m.make_entry(row,state(),{'correct':True},'prompt',[1],0)
    first={'question_id':'q','rollout':0,'seed':m.stable_seed('q|hint|0|0'),'status':'accepted','correct':True,'entry':entry}
    m.append_rollout(journal,first)
    with journal.open('ab') as f:f.write(b'{"partial"')
    loaded=m.load_rollout_journal(journal,{'q':row},2,0)
    assert list(loaded)==[('q',0)] and journal.read_bytes().endswith(b'\n')
    with pytest.raises(ValueError,match='incomplete'):m.write_completed_shard(out,[row],loaded,identity)
    second={'question_id':'q','rollout':1,'seed':m.stable_seed('q|hint|1|0'),'status':'rejected','entry':None}
    m.append_rollout(journal,second)
    loaded=m.load_rollout_journal(journal,{'q':row},2,0)
    summary=m.write_completed_shard(out,[row],loaded,identity)
    assert summary['rollouts_completed']==2 and summary['entries']==1
    assert len(m.read_jsonl(out))==1
    m.initialize_run(run,journal,identity)
    with pytest.raises(ValueError,match='changed'):
        m.initialize_run(run,journal,{**identity,'seed':1})


def test_rollout_journal_rejects_duplicate_or_unexpected_seed(tmp_path):
    row={'question_id':'q','db_id':'db'}; journal=tmp_path/'journal'
    record={'question_id':'q','rollout':0,'seed':m.stable_seed('q|hint|0|0'),'status':'rejected','entry':None}
    m.append_rollout(journal,record);m.append_rollout(journal,record)
    with pytest.raises(ValueError,match='duplicate'):m.load_rollout_journal(journal,{'q':row},2,0)
    journal.write_text(json.dumps({**record,'seed':999})+'\n')
    with pytest.raises(ValueError,match='invalid'):m.load_rollout_journal(journal,{'q':row},2,0)


def test_merge_disjoint_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(m,'protected_training',lambda:{'q0':{'db_id':'db'},'q1':{'db_id':'db'}})
    for batch in range(2):
        directory=tmp_path/f'batch_{batch}';directory.mkdir()
        qid=f'q{batch}'
        (directory/'questions.jsonl').write_text(json.dumps({'question_id':qid})+'\n')
        (directory/'hints.jsonl').write_text(json.dumps({'question_id':qid,'db_id':'db','model':'deepseek-v4-flash','hint':'Inspect t.x.','valid_hint':True})+'\n')
        ih=m.sha256_file(directory/'questions.jsonl');hh=m.sha256_file(directory/'hints.jsonl')
        for shard in range(4):
            qid=f'q{batch}';entry=m.make_entry({'question_id':qid,'db_id':'db'},state(),{'correct':True},'prompt',[1],0)
            path=directory/f'shard_{shard}.jsonl';path.write_text(json.dumps(entry)+'\n' if shard==0 else '')
            path.with_suffix('.summary.json').write_text(json.dumps({'shard_index':shard,'num_shards':4,'questions':int(shard==0),
                'entries':int(shard==0),'question_ids':[qid] if shard==0 else [],'smoke':False,
                'rollouts_per_question':8,'rollouts_completed':8 if shard==0 else 0,'input_sha256':ih,'hints_sha256':hh}))
    result=m.merge_files(str(tmp_path/'batch_*'/'shard_*.jsonl'),tmp_path/'combined.jsonl',2)
    assert result['batches']==2 and result['unique_questions']==2
