#!/usr/bin/env python3
"""Check actual two-update metrics and bind the gate to inputs and code."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
FILES=('train/injection_offpolicy.py','train/trainer_grpo.py','train/sampling_dynamic.py',
       'train/padding.py','train/entry_dapo.py','scripts/stage3_train_grpo_v1.sh',
       'scripts/stage4_train_grpo_v2.sh','scripts/stage4_check_readiness.py',
       'scripts/stage4_prepare_smoke.py','scripts/stage3_check_readiness.py','scripts/stage4_audit_smoke.py','agent/bird_agent_loop.py',
       'agent/runtime_contract.py','agent/protocol.py','reward/bird_ex_reward.py','reward/typed_rl_reward.py',
       'tools/sql_execute.py','configs/agent/agent_loops.yaml')
ANSI=re.compile(r'\x1b\[[0-9;]*m')
METRIC=re.compile(r'(?:^|\s-\s)([A-Za-z0-9_/.]+):([-+0-9.eE]+)')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def fingerprint(cache,train):
    model=ROOT/'outputs/m6_08m/rl_grpo_refplan_standard_20261127_213810/global_step_200/actor/huggingface'
    weights=sorted(model.glob('*.safetensors'))
    if not weights:raise ValueError('step200 checkpoint weights missing')
    settings=('ALGO','TRAINER','ENABLE_FILTER_GROUPS','RUNTIME_CONTRACT','CLIP_LOW','CLIP_HIGH','KL_COEF',
              'USE_KL_LOSS','CARDS','NPU_COUNT','PROMPTS','N','MINI_BATCH','LR','DATA_SEED','MAX_GEN_BATCHES',
              'SQLRL_POLICY_SHAPING_GAMMA')
    return {'cache_sha256':sha(cache),'train_sha256':sha(train),
            'code_sha256':{name:sha(ROOT/name) for name in FILES},
            'runtime_settings':{name:os.environ.get(name) for name in settings},
            'model_config_sha256':sha(model/'config.json'),
            'model_weights':[{'name':p.name,'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in weights]}

def analyze(text):
    steps={}
    for line in ANSI.sub('',text).splitlines():
        match=re.search(r'\bstep:(\d+)\s+-\s+',line)
        if not match:continue
        values={key:float(value) for key,value in METRIC.findall(line[match.end():])}
        steps[int(match.group(1))]=values
    errors=[]
    for step in (1,2):
        values=steps.get(step,{})
        for key in ('actor/entropy','actor/kl_loss','actor/kl_coef','ds/filter_rate',
                    'op_inject/groups_injected','op_inject/shaped_tokens'):
            if key not in values or not math.isfinite(values[key]):errors.append(f'step {step}: missing or nonfinite {key}')
        if values.get('actor/entropy',float('-inf')) <= 0.02:errors.append(f'step {step}: entropy <= 0.02')
        if abs(values.get('actor/kl_coef',-1)-0.001)>1e-9:errors.append(f'step {step}: wrong KL coefficient')
    if not any(steps.get(s,{}).get('ds/filter_rate',0)>0 for s in (1,2)):errors.append('no dynamic filtering observed')
    if not any(steps.get(s,{}).get('op_inject/groups_injected',0)>0 for s in (1,2)):errors.append('no group injected')
    if not any(steps.get(s,{}).get('op_inject/shaped_tokens',0)>0 for s in (1,2)):errors.append('no injected action tokens shaped')
    return {'ok':not errors,'errors':errors,'steps':{str(s):steps.get(s,{}) for s in (1,2)}}

def main():
    p=argparse.ArgumentParser();p.add_argument('--log',required=True);p.add_argument('--cache',required=True)
    p.add_argument('--train',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    result=analyze(Path(a.log).read_text(encoding='utf-8',errors='replace'))
    result['fingerprint']=fingerprint(a.cache,a.train);result['log_sha256']=sha(a.log)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n')
    return 0 if result['ok'] else 2

if __name__=='__main__':raise SystemExit(main())
