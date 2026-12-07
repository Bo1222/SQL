#!/usr/bin/env python3
"""Validate the two explicitly reviewed differences from the M4-A smoke."""
import copy
import json
from pathlib import Path


def verify(old, current, allowlist_path):
    allow = json.loads(Path(allowlist_path).read_text(encoding='utf-8'))
    before, after = copy.deepcopy(old), copy.deepcopy(current)
    key = 'scripts/stage4_train_grpo_v2.sh'
    original_launcher = before['code_sha256'].pop(key)
    current_launcher = after['code_sha256'].pop(key)
    original_batches = before['runtime_settings'].pop('MAX_GEN_BATCHES')
    current_batches = after['runtime_settings'].pop('MAX_GEN_BATCHES')
    if (original_launcher != allow['smoke_launcher_sha256']
            or current_launcher != allow['continuation_launcher_sha256']
            or original_batches != '4' or current_batches != '6'
            or before != after):
        raise ValueError('continuation differs from smoke beyond the approved launcher and max generation batches')
