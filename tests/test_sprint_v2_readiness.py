import hashlib
import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('sprint_gate',Path(__file__).resolve().parents[1]/'scripts/stage4_check_readiness.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def data():
    prompt='clean prompt'
    rows=[{'extra_info':{'question_id':'q','db_id':'db','split':'rl','runtime_contract':'A-e1.2-typed-v1'},
           'prompt':[{'role':'user','content':prompt}]}]
    cache={'q':[{'db_id':'db','clean_prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'clean_prompt_tokens':2}]}
    summary={'gate_passed':True,'unique_questions':1,'entries':1,'exec_verified_ratio':1.0,'eos_valid_ratio':1.0,'leakage_overlap':0}
    return cache,rows,summary

def test_gate_checks_exact_prompt_and_counts():
    cache,rows,summary=data()
    assert m.verify(cache,rows,summary,minimum=1,count_tokens=lambda _:2)['ok']
    with pytest.raises(ValueError,match='prompt'):m.verify(cache,rows,summary,minimum=1,count_tokens=lambda _:3)
    cache['q'][0]['clean_prompt_sha256']='0'*64
    with pytest.raises(ValueError,match='prompt'):m.verify(cache,rows,summary,minimum=1)

def test_gate_rejects_leakage_wrong_runtime_and_unrelated_cache():
    cache,rows,summary=data()
    with pytest.raises(ValueError):m.verify(cache,rows,{**summary,'leakage_overlap':1},minimum=1)
    with pytest.raises(ValueError):m.verify(cache,[{**rows[0],'extra_info':{**rows[0]['extra_info'],'split':'val'}}],summary,minimum=1)
    with pytest.raises(ValueError):m.verify({'other':cache['q']},rows,summary,minimum=1)

def test_gate_rejects_cache_or_hint_changes_against_summary(tmp_path):
    cache=tmp_path/'cache.jsonl';hints=tmp_path/'hints.jsonl'
    cache.write_bytes(b'cache\n');hints.write_bytes(b'hints\n')
    summary={'cache_sha256':hashlib.sha256(cache.read_bytes()).hexdigest(),
             'canonical_hints_sha256':hashlib.sha256(hints.read_bytes()).hexdigest()}
    m.verify_artifact_hashes(cache,hints,summary)
    cache.write_bytes(b'changed\n')
    with pytest.raises(ValueError,match='cache_sha256'):m.verify_artifact_hashes(cache,hints,summary)
    cache.write_bytes(b'cache\n');hints.write_bytes(b'changed\n')
    with pytest.raises(ValueError,match='canonical_hints_sha256'):m.verify_artifact_hashes(cache,hints,summary)
