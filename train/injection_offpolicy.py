"""Pure tensor helpers for bounded injection of verified student trajectories."""
from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from train.sampling_dynamic import group_indices_by_uid

EOS = 151645
RUNTIME = 'A-e1.2-typed-v1'


def _valid_entry(row):
    ids, mask = row.get('response_ids'), row.get('response_mask')
    calls, lookups, executes, prompt_tokens = (row.get(k) for k in ('tool_calls','schema_lookups','sql_executes','clean_prompt_tokens'))
    if (not isinstance(row.get('question_id'), str) or not row['question_id']
            or not isinstance(row.get('db_id'), str) or not row['db_id']
            or type(row.get('rollout')) is not int or not 0 <= row['rollout'] < 8
            or not isinstance(ids, list) or not isinstance(mask, list)
            or not ids or len(ids) != len(mask) or len(ids) > 4096
            or any(type(x) is not int or x < 0 for x in ids)
            or any(type(x) is not int or x not in (0, 1) for x in mask)
            or mask[0] != 1 or mask[-1] != 1 or not sum(mask)
            or row.get('runtime_contract') != RUNTIME
            or row.get('provenance') != 'hint_guided_student_self_sample'
            or not isinstance(row.get('clean_prompt_sha256'), str)
            or not re.fullmatch(r'[0-9a-f]{64}', row['clean_prompt_sha256'])
            or not all(type(x) is int for x in (calls, lookups, executes, prompt_tokens))
            or not (0 <= lookups <= 2 and 1 <= executes <= 2 and calls == lookups + executes <= 4)
            or prompt_tokens <= 0 or prompt_tokens + len(ids) > 8192
            or row.get('response_tokens') != len(ids) or row.get('action_tokens') != sum(mask)
            or not isinstance(row.get('final_sql'), str) or not row['final_sql'].strip()):
        return False
    ends = [i for i, bit in enumerate(mask) if bit == 1 and (i == len(mask)-1 or mask[i+1] == 0)]
    return all(ids[i] == EOS for i in ends)


def load_injection_cache(path: str | Path) -> dict[str, list[dict]]:
    grouped = defaultdict(list)
    seen = set()
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not _valid_entry(row):
                raise ValueError('invalid injection cache entry')
            key = (row['question_id'], row.get('rollout'))
            if key in seen:
                raise ValueError('duplicate question rollout in injection cache')
            seen.add(key)
            grouped[row['question_id']].append(row)
    if not grouped:
        raise ValueError('injection cache is empty')
    return dict(grouped)


def inject_all_wrong_groups(combined, cache: dict[str, list[dict]], *, pad_token_id: int,
                            max_context: int = 8192, rng: random.Random | None = None) -> tuple[object, dict[str, float]]:
    tensors, non = combined.batch, combined.non_tensor_batch
    uids = non['uid']
    infos = non['extra_info']
    n = len(uids)
    if len(infos) != n:
        raise ValueError('extra_info and uid length mismatch')
    response_width = tensors['responses'].shape[-1]
    prompt_width = tensors['input_ids'].shape[-1] - response_width
    if prompt_width <= 0 or tensors['response_mask'].shape != tensors['responses'].shape:
        raise ValueError('invalid prompt or response shape')
    previous = non.get('injected_offpolicy')
    injected = np.zeros(n, dtype=bool) if previous is None else np.asarray(previous, dtype=bool).copy()
    if len(injected) != n:
        raise ValueError('injected mask length mismatch')
    non['injected_offpolicy'] = injected
    available = non.get('reward_available')
    available = [True] * n if available is None else list(available)
    fields = non.get('tool_extra_fields')
    if len(available) != n or (fields is not None and len(fields) != n):
        raise ValueError('reward availability length mismatch')
    rewards = tensors['token_level_scores'].sum(-1)
    rng = rng or random.Random()
    seen = hits = inserted = overflow = 0
    for idxs in group_indices_by_uid(uids):
        if any(not bool(available[i]) or (fields is not None and isinstance(fields[i], dict) and fields[i].get('infrastructure_error')) for i in idxs):
            continue
        if not all(float(rewards[i].item()) == 0.0 for i in idxs):
            continue
        seen += 1
        info = infos[idxs[0]]
        qid = info.get('question_id') if isinstance(info, dict) else None
        if not qid or any(not isinstance(infos[i], dict) or infos[i].get('question_id') != qid for i in idxs):
            raise ValueError('question identity differs within a rollout group')
        choices = cache.get(qid, [])
        if not choices:
            continue
        hits += 1
        slot = idxs[-1]
        p_len = int(tensors['attention_mask'][slot, :prompt_width].sum().item())
        if any(entry.get('clean_prompt_tokens') != p_len or
               (info.get('db_id') is not None and entry.get('db_id') != info.get('db_id')) for entry in choices):
            raise ValueError('injection cache prompt length or database mismatch')
        fitting = [entry for entry in choices if 0 < len(entry['response_ids']) <= response_width
                   and p_len + len(entry['response_ids']) <= max_context]
        if not fitting:
            overflow += 1
            continue
        entry = rng.choice(fitting)
        length = len(entry['response_ids'])
        resp = torch.as_tensor(entry['response_ids'], dtype=tensors['responses'].dtype, device=tensors['responses'].device)
        mask = torch.as_tensor(entry['response_mask'], dtype=tensors['response_mask'].dtype, device=tensors['response_mask'].device)
        tensors['responses'][slot, :] = pad_token_id
        tensors['responses'][slot, :length] = resp
        tensors['response_mask'][slot, :] = 0
        tensors['response_mask'][slot, :length] = mask
        tensors['input_ids'][slot, prompt_width:] = pad_token_id
        tensors['input_ids'][slot, prompt_width:prompt_width + length] = resp
        tensors['attention_mask'][slot, prompt_width:] = 0
        tensors['attention_mask'][slot, prompt_width:prompt_width + length] = 1
        if 'position_ids' in tensors:
            att = tensors['attention_mask'][slot].long()
            tensors['position_ids'][slot] = (att.cumsum(dim=-1) - 1).clamp(min=0).to(tensors['position_ids'].dtype)
        tensors['token_level_scores'][slot, :] = 0.0
        tensors['token_level_scores'][slot, length - 1] = 1.0
        if 'rollout_log_probs' in tensors:
            tensors['rollout_log_probs'][slot, :] = 0.0
        if fields is not None and isinstance(fields[slot], dict):
            fields[slot] = {**fields[slot], 'infrastructure_error': False}
        injected[slot] = True
        inserted += 1
    return combined, {'op_inject/all_wrong_seen': seen, 'op_inject/groups_injected': inserted,
                      'op_inject/skipped_overflow': overflow,
                      'op_inject/cache_hit_rate': hits / max(seen, 1)}


def apply_luffy_policy_shaping(advantages: torch.Tensor, old_log_probs: torch.Tensor,
                               response_mask: torch.Tensor, injected_mask: Sequence[bool], *,
                               gamma: float = 0.1) -> tuple[torch.Tensor, dict[str, float]]:
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError('gamma must be finite and positive')
    if advantages.ndim != 2 or old_log_probs.shape != advantages.shape or response_mask.shape != advantages.shape:
        raise ValueError('advantage, log probability and response mask shapes must agree')
    if len(injected_mask) != advantages.shape[0]:
        raise ValueError('injected mask length mismatch')
    result = advantages.clone()
    injected = torch.as_tensor(injected_mask, dtype=torch.bool, device=advantages.device)
    active = injected[:, None] & response_mask.bool()
    if not bool(active.any()):
        return result, {'op_inject/shaped_tokens': 0, 'op_inject/weight_mean': 0.0}
    if not bool(torch.isfinite(old_log_probs[active]).all()):
        raise ValueError('non-finite injected action log probabilities')
    probability = old_log_probs.float().clamp(-20, 0).exp()
    weights = 4 * gamma * probability / (probability + gamma).square()
    result[active] = result[active] * weights[active].to(result.dtype)
    return result, {'op_inject/shaped_tokens': int(active.sum().item()),
                    'op_inject/weight_mean': float(weights[active].mean().item())}
