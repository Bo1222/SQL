import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import pytest

SPEC = importlib.util.spec_from_file_location('selector', Path(__file__).resolve().parents[1] / 'scripts/stage5_select_checkpoint.py')
s = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(s)


def write(path, rows):
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))


@pytest.fixture
def runs(tmp_path):
    data = tmp_path/'data.jsonl'
    rows = [{'id':str(i),'db_id':'db','gold_sql':'select 1'} for i in range(100)]
    write(data, rows); digest = hashlib.sha256(data.read_bytes()).hexdigest()
    greedy, grouped = {}, {}
    for step, correct in [(150,70),(200,71),(250,69)]:
        model = tmp_path/f'global_step_{step}/actor/huggingface'
        g = tmp_path/f'g{step}.jsonl'; h = tmp_path/f'h{step}.jsonl'
        write(g, [{**r,'correct':i<correct,'sql_executes':1,'segments':[{'kind':'action','ids':[1,151645]}]} for i,r in enumerate(rows)])
        g.with_suffix('.json').write_text(json.dumps({'model':str(model),'data_sha256':digest,'runtime_contract':'A-e1.2-typed-v1','score_mode':'bird_set'}))
        write(h, [{**r,'n':8,'rollouts':[{'correct':i<80,'sql_executes':1,'infrastructure_error':False} for _ in range(8)]} for i,r in enumerate(rows)])
        h.with_suffix('.json').write_text(json.dumps({'provenance':{'model':str(model),'data_sha256':digest,'contract':'A-e1.2-typed-v1'}}))
        greedy[step]=g; grouped[step]=h
    baseline = tmp_path/'baseline.jsonl'; baseline.write_bytes(grouped[150].read_bytes())
    baseline.with_suffix('.json').write_text(json.dumps({'sha256':s.sha(baseline)}))
    return data,greedy,grouped,baseline


def select(runs, grouped=None):
    d,g,h,b=runs
    return s.select(d,g,h if grouped is None else grouped,b)


def test_dynamic_steps_and_priority(runs):
    _,_,h,_=runs
    assert select(runs,{150:h[150]})['next_g8_step']==200
    assert select(runs,{150:h[150],200:h[200]})['selected_step']==200


def test_both_verification_gates_required(runs):
    d,g,h,b=runs
    rows=s.read_rows(h[200])
    for row in rows:
        for r in row['rollouts']: r['sql_executes']=0
    write(h[200],rows)
    result=select(runs,{150:h[150],200:h[200]})
    assert result['selected_step']==150
    assert result['ranked_checkpoints'][0]['gate_failures']==['execution_verification']


def test_infrastructure_bounds_allow_known_pass8(runs):
    d,g,h,b=runs
    rows=s.read_rows(h[200]); rows[0]['rollouts'][0]['infrastructure_error']=True; write(h[200],rows)
    result=select(runs,{200:h[200]}); r=result['ranked_checkpoints'][0]
    assert result['selected_step']==200 and r['g8_infrastructure_errors']==1
    assert r['g8_pass8_bounds']==[0.8,0.8] and r['g8_pass1_bounds'][0]<r['g8_pass1_bounds'][1]
    rows[90]['rollouts'][0]['infrastructure_error']=True; write(h[200],rows)
    assert 'pass8_uncertain' in select(runs,{200:h[200]})['ranked_checkpoints'][0]['gate_failures']


def test_mcnemar_significant_drop_rejected_and_absolute_floor(runs):
    d,g,h,b=runs
    rows=s.read_rows(h[200])
    for i,r in enumerate(rows):
        for roll in r['rollouts']: roll['correct']=i<76
    write(h[200],rows)
    assert select(runs,{200:h[200]})['selected_step']==200
    base_rows=s.read_rows(b)
    for i,r in enumerate(base_rows):
        for roll in r['rollouts']: roll['correct']=i<90
    write(b,base_rows)
    b.with_suffix('.json').write_text(json.dumps({'sha256':s.sha(b)}))
    assert 'mcnemar' in select(runs,{200:h[200]})['ranked_checkpoints'][0]['gate_failures']
    assert s.mcnemar(0,6)==0.03125


def test_provenance_eos_and_baseline_integrity(runs):
    d,g,h,b=runs
    rows=s.read_rows(g[200]); rows[0]['segments'][0]['ids']=[1]; write(g[200],rows)
    with pytest.raises(ValueError,match='EOS'): select(runs,{200:h[200]})
    rows[0]['segments'][0]['ids']=[151645]; write(g[200],rows)
    b.write_text(b.read_text()+'\n')
    with pytest.raises(ValueError,match='baseline G8 hash'): select(runs,{200:h[200]})


def test_cli(runs,tmp_path):
    d,g,h,b=runs; out=tmp_path/'out.json'
    cmd=[sys.executable,'-I',str(SPEC.origin),'--data',str(d),'--baseline-g8',str(b),'--out',str(out)]
    for step,path in g.items(): cmd+=['--greedy',f'{step}={path}']
    cmd+=['--g8',f'200={h[200]}']
    subprocess.run(cmd,check=True,capture_output=True)
    assert json.loads(out.read_text())['selected_step']==200


def test_two_close_new_candidates_require_both_g8(runs):
    d,g,h,b=runs
    rows=s.read_rows(g[250])
    for i,r in enumerate(rows): r['correct']=i<72
    write(g[250],rows)
    result=select(runs,{250:h[250]})
    assert result['status']=='needs_g8' and result['next_g8_step']==200
    assert select(runs,{250:h[250],200:h[200]})['selected_step']==250


def test_greedy_infrastructure_error_fails_only_inferior_candidate(runs):
    d, g, h, b = runs
    rows = s.read_rows(g[250])
    rows[99]['infrastructure_error'] = True
    write(g[250], rows)
    result = select(runs, {150: h[150], 200: h[200]})
    assert result['selected_step'] == 200
    r250 = next(r for r in result['ranked_checkpoints'] if r['step'] == 250)
    assert r250['status'] == 'gate_failed' and r250['greedy_infrastructure_errors'] == 1
    assert r250['gate_failures'] == ['greedy_infrastructure_errors']
