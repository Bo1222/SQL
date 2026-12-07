import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('pool', Path(__file__).resolve().parents[1] / 'scripts/stage2_build_rl_pool.py')
pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)

def row(qid, db='train'):
    return {'id': qid, 'db_id': db, 'split': 'sft'}

def test_pool_removes_suffixed_trained_ids_and_sorts():
    result, manifest = pool.construct([row('b')], [row('a'), row('c')], [{'question_id':'c-deadbeef'}], [row('x')], {'val':[row('v','heldout')]}, expected=2)
    assert [r['id'] for r in result] == ['a','b']
    assert [r['origin_split'] for r in result] == ['sft_rft_unresolved','rl_reviewed']
    assert all(r['split'] == 'rl' for r in result)
    assert manifest['sft_trained_in_sft'] == 1 and not any(manifest['overlaps'].values())

@pytest.mark.parametrize('rl,trained,quarantine,evals', [
    ([row('a')], [{'question_id':'a-hash'}], [row('z')], {'val':[row('v','heldout')]}),
    ([row('a')], [{'question_id':'b-hash'}], [row('a')], {'val':[row('v','heldout')]}),
    ([row('a')], [{'question_id':'b-hash'}], [row('z')], {'val':[row('v','train')]}),
    ([row('a')], [{'question_id':'b-hash'}], [row('z')], {'val':[row('a','heldout')]})])
def test_fails_closed_on_leakage(rl,trained,quarantine,evals):
    with pytest.raises(ValueError):
        pool.construct(rl, [], trained, quarantine, evals, expected=1)

def test_fails_on_duplicate_and_wrong_size():
    with pytest.raises(ValueError): pool.row_ids([row('a'),row('a')])
    with pytest.raises(ValueError): pool.construct([row('a')], [], [{'question_id':'b-h'}], [row('z')], {}, expected=2)
