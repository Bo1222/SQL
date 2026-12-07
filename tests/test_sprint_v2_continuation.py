import importlib.util
import json
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('continuation',Path(__file__).resolve().parents[1]/'scripts/stage4_check_continuation.py')
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)

def test_only_reviewed_differences_are_allowed(tmp_path):
    allow=tmp_path/'allow.json'; allow.write_text(json.dumps({'smoke_launcher_sha256':'old','continuation_launcher_sha256':'new'}))
    old={'code_sha256':{'scripts/stage4_train_grpo_v2.sh':'old','trainer':'same'},'runtime_settings':{'MAX_GEN_BATCHES':'4','LR':'1e-6'},'data':'unchanged'}
    current={'code_sha256':{'scripts/stage4_train_grpo_v2.sh':'new','trainer':'same'},'runtime_settings':{'MAX_GEN_BATCHES':'6','LR':'1e-6'},'data':'unchanged'}
    module.verify(old,current,allow)
    current['runtime_settings']['LR']='2e-6'
    with pytest.raises(ValueError, match='beyond'): module.verify(old,current,allow)
    current['runtime_settings']['LR']='1e-6'; current['code_sha256']['scripts/stage4_train_grpo_v2.sh']='changed'
    with pytest.raises(ValueError, match='beyond'): module.verify(old,current,allow)
