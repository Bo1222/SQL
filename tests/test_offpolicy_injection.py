import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from verl import DataProto

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train.injection_offpolicy import EOS, apply_luffy_policy_shaping, inject_all_wrong_groups, load_injection_cache
from train.sampling_dynamic import select_group_indices
from train.padding import compact_padding


def entry(qid='q', ids=None, mask=None, rollout=0):
    ids = ids or [11, EOS, 12, 13, EOS]
    mask = mask or [1, 1, 0, 1, 1]
    return {'question_id':qid, 'rollout':rollout, 'response_ids':ids, 'response_mask':mask,
            'runtime_contract':'A-e1.2-typed-v1', 'provenance':'hint_guided_student_self_sample',
            'clean_prompt_sha256':'a'*64, 'db_id':'db','sql_executes':1, 'schema_lookups':0,
            'tool_calls':1,'clean_prompt_tokens':3,'response_tokens':len(ids),'action_tokens':sum(mask),'final_sql':'SELECT 1'}


def batch():
    uids=np.array(['a']*4+['b']*4+['c']*4+['d']*4,dtype=object)
    infos=np.array([{'question_id':x} for x in uids],dtype=object)
    prompts=torch.tensor([[0,0,1,2,3]]*16)
    responses=torch.tensor([[7,8,0,0,0,0]]*16)
    ids=torch.cat((prompts,responses),dim=1)
    att=(ids!=0).long();mask=torch.tensor([[1,1,0,0,0,0]]*16)
    scores=torch.zeros((16,6));scores[4,1]=1;scores[12:16,1]=1
    avail=np.array([True]*8+[True,False,True,True]+[True]*4)
    fields=np.array([{'infrastructure_error':False} for _ in range(16)],dtype=object)
    return DataProto.from_dict(tensors={'input_ids':ids,'prompts':prompts,'responses':responses,
        'response_mask':mask,'attention_mask':att,'position_ids':(att.cumsum(-1)-1).clamp(min=0),
        'token_level_scores':scores,'rollout_log_probs':torch.ones((16,6))},
        non_tensors={'uid':uids,'extra_info':infos,'reward_available':avail,'tool_extra_fields':fields})


def test_injection_converts_only_available_all_wrong_group_to_mixed_and_compacts():
    b=batch();before=b.batch['input_ids'].clone()
    b,metrics=inject_all_wrong_groups(b,{'a':[entry('a')], 'b':[entry('b')], 'c':[entry('c')]},pad_token_id=0,rng=random.Random(0))
    assert metrics['op_inject/all_wrong_seen']==1 and metrics['op_inject/groups_injected']==1
    assert b.non_tensor_batch['injected_offpolicy'].tolist()==[False]*3+[True]+[False]*12
    assert b.batch['responses'][3].tolist()==[11,EOS,12,13,EOS,0]
    assert b.batch['response_mask'][3].tolist()==[1,1,0,1,1,0]
    assert b.batch['attention_mask'][3,-6:].tolist()==[1,1,1,1,1,0]
    assert b.batch['token_level_scores'][3].tolist()==[0,0,0,0,1,0]
    assert b.batch['rollout_log_probs'][3].tolist()==[0]*6
    assert torch.equal(b.batch['input_ids'][4:],before[4:])
    selected=select_group_indices(b.non_tensor_batch['uid'],b.batch['token_level_scores'].sum(-1).tolist(),
        target_groups=1,max_groups=4,reward_available=b.non_tensor_batch['reward_available'])
    assert selected.indices==[0,1,2,3]
    compact_padding(b)
    assert b.batch['responses'].shape[-1]==5 and b.batch['token_level_scores'][3,-1]==1


def test_overflow_and_empty_cache_leave_tensors_unchanged():
    b=batch();before=b.batch['responses'].clone()
    _,stats=inject_all_wrong_groups(b,{'a':[entry('a')]},pad_token_id=0,max_context=7)
    assert stats['op_inject/skipped_overflow']==1 and stats['op_inject/groups_injected']==0
    assert torch.equal(b.batch['responses'],before)
    _,stats=inject_all_wrong_groups(b,{},pad_token_id=0)
    assert stats['op_inject/groups_injected']==0 and not any(b.non_tensor_batch['injected_offpolicy'])


def test_unavailable_or_infrastructure_error_excludes_whole_group():
    b=batch();b.non_tensor_batch['tool_extra_fields'][1]['infrastructure_error']=True
    _,stats=inject_all_wrong_groups(b,{'a':[entry('a')], 'c':[entry('c')]},pad_token_id=0)
    assert stats['op_inject/all_wrong_seen']==0 and stats['op_inject/groups_injected']==0


def test_policy_shaping_is_bounded_and_other_rows_unchanged():
    a=torch.tensor([[1.,2.,3.],[4.,5.,6.]])
    logs=torch.log(torch.tensor([[0.1,1.,1e-9],[0.2,0.2,0.2]]))
    out,stats=apply_luffy_policy_shaping(a,logs,torch.ones_like(a),[True,False])
    assert out[0,0].item()==pytest.approx(1.0)
    assert out[0,1].item()==pytest.approx(2*0.4/1.1**2)
    assert 0 < out[0,2] < 0.001 and torch.equal(out[1],a[1])
    assert stats['op_inject/shaped_tokens']==3 and 0 < stats['op_inject/weight_mean'] <= 1
    with pytest.raises(ValueError):apply_luffy_policy_shaping(a,logs,torch.ones_like(a),[True,False],gamma=0)
    logs[0,0]=float('nan')
    with pytest.raises(ValueError):apply_luffy_policy_shaping(a,logs,torch.ones_like(a),[True,False])

def test_policy_shaping_ignores_masked_nonfinite_log_probabilities():
    advantages = torch.ones((1, 3))
    logs = torch.tensor([[0.0, float('nan'), 0.0]])
    mask = torch.tensor([[1, 0, 1]])
    result, stats = apply_luffy_policy_shaping(advantages, logs, mask, [True])
    assert torch.isfinite(result).all()
    assert result[0, 1].item() == 1.0
    assert stats['op_inject/shaped_tokens'] == 2


def test_load_cache_requires_valid_eos_and_rejects_duplicates(tmp_path):
    path=tmp_path/'cache.jsonl';e=entry()
    path.write_text(json.dumps(e)+'\n')
    assert len(load_injection_cache(path)['q'])==1
    path.write_text(json.dumps(e)+'\n'+json.dumps(e)+'\n')
    with pytest.raises(ValueError,match='duplicate'):load_injection_cache(path)
    path.write_text(json.dumps({**e,'response_ids':[1,2,3,4,5]})+'\n')
    with pytest.raises(ValueError,match='invalid'):load_injection_cache(path)


def test_fitting_entry_is_used_even_if_another_would_overflow():
    b=batch();short=entry('a',ids=[11,EOS],mask=[1,1],rollout=1)
    _,stats=inject_all_wrong_groups(b,{'a':[entry('a'),short]},pad_token_id=0,max_context=5,rng=random.Random(0))
    assert stats['op_inject/groups_injected']==1 and b.batch['responses'][3,:2].tolist()==[11,EOS]


def test_injection_rejects_prompt_or_database_mismatch():
    b=batch()
    with pytest.raises(ValueError,match='prompt length'):
        inject_all_wrong_groups(b,{'a':[{**entry('a'),'clean_prompt_tokens':4}]},pad_token_id=0)
    b=batch()
    for info in b.non_tensor_batch['extra_info'][:4]:info['db_id']='actual'
    with pytest.raises(ValueError,match='database mismatch'):
        inject_all_wrong_groups(b,{'a':[entry('a')]},pad_token_id=0)


def test_injected_masks_survive_concat_selection_and_compaction():
    b1=batch();b2=batch()
    b2.non_tensor_batch['uid']=np.array(['x'+str(uid) for uid in b2.non_tensor_batch['uid']],dtype=object)
    b2.non_tensor_batch['extra_info']=np.array([{'question_id':str(uid)} for uid in b2.non_tensor_batch['uid']],dtype=object)
    b1,_=inject_all_wrong_groups(b1,{'a':[entry('a')]},pad_token_id=0)
    b2,_=inject_all_wrong_groups(b2,{'xa':[entry('xa')]},pad_token_id=0)
    combined=DataProto.concat([b1,b2])
    selected=select_group_indices(combined.non_tensor_batch['uid'],combined.batch['token_level_scores'].sum(-1).tolist(),
        target_groups=2,max_groups=8,reward_available=combined.non_tensor_batch['reward_available'])
    subset=combined[selected.indices]
    compact_padding(subset)
    assert sum(subset.non_tensor_batch['injected_offpolicy']) >= 1
    assert subset.batch['responses'].shape[0]==8


def test_trainer_applies_shaping_after_grpo_advantage(monkeypatch):
    from omegaconf import OmegaConf
    from types import SimpleNamespace
    from train.trainer_grpo import RayDAPOTrainer
    b=batch();b,_=inject_all_wrong_groups(b,{'a':[entry('a')]},pad_token_id=0)
    b=b[[0,1,2,3]]
    trainer=object.__new__(RayDAPOTrainer)
    trainer.config=OmegaConf.create({'data':{'train_batch_size':1},'actor_rollout_ref':{
        'rollout':{'n':4},'actor':{'loss_agg_mode':'token-mean','loss_scale_factor':1}},
        'algorithm':{'use_kl_in_reward':False,'adv_estimator':'grpo','gamma':1,'lam':1,'norm_adv_by_std_in_grpo':True},
        'trainer':{'critic_warmup':0,'save_freq':0,'test_freq':-1}})
    trainer._injection_cache={'a':[entry('a')]};trainer._policy_shaping_gamma=0.1
    trainer.global_steps=1;trainer.total_training_steps=2;trainer.use_reference_policy=False;trainer.use_critic=False
    trainer._balance_batch=lambda batch,metrics:None
    trainer._compute_old_log_prob=lambda batch:(DataProto.from_dict(tensors={
        'old_log_probs':torch.zeros_like(batch.batch['response_mask'],dtype=torch.float),
        'entropys':torch.ones_like(batch.batch['response_mask'],dtype=torch.float)}),0.0)
    trainer._update_actor=lambda batch:SimpleNamespace(meta_info={'metrics':{}})
    trainer.checkpoint_manager=SimpleNamespace(update_weights=lambda step:None)
    output,metrics=trainer._train_on_batch(b,epoch=0,timing_raw={})
    assert metrics['op_inject/shaped_tokens']==4
    assert metrics['op_inject/weight_mean']==pytest.approx(0.4/1.1**2)
    assert output.batch['advantages'][3,0].item()==pytest.approx(1.5*0.4/1.1**2,rel=1e-4)
