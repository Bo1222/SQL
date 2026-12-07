import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('smoke_audit',Path(__file__).resolve().parents[1]/'scripts/stage4_audit_smoke.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def line(step,entropy=0.03,kl=0.01,coef=0.001,filter_rate=0.5,inject=1,shaped=12):
    return (f'step:{step} - actor/entropy:{entropy} - actor/kl_loss:{kl} - actor/kl_coef:{coef}'
            f' - ds/filter_rate:{filter_rate} - op_inject/groups_injected:{inject} - op_inject/shaped_tokens:{shaped}')

def test_smoke_gate_requires_two_updates_and_actual_injection():
    assert m.analyze(line(1)+'\n'+line(2))['ok']
    assert not m.analyze(line(1))['ok']
    assert not m.analyze(line(1,inject=0,shaped=0)+'\n'+line(2,inject=0,shaped=0))['ok']
    assert not m.analyze(line(1,entropy=0.01)+'\n'+line(2))['ok']
    assert not m.analyze(line(1,coef=0)+'\n'+line(2))['ok']
