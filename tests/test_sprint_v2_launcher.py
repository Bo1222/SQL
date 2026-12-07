import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'scripts/stage4_train_grpo_v2.sh'

def test_plan_only_locks_kl_injection_and_exact_resume(tmp_path):
    subprocess.run(['bash','-n',str(SCRIPT)],check=True)
    env={**os.environ,'M4_PLAN_ONLY':'1','MODE':'train','OUT':str(tmp_path),'RUN_NAME':'fixture'}
    run=subprocess.run(['bash',str(SCRIPT)],env=env,capture_output=True,text=True,check=True)
    plan=json.loads(run.stdout)
    assert plan['ALGO']=='dapo' and plan['TRAINER']=='dapo_ds'
    assert plan['KL_COEF']=='0.001' and plan['USE_KL_LOSS']=='True'
    assert plan['CARDS']=='0,1,2,3' and plan['N']=='8' and plan['STEPS']=='250'
    assert plan['SAVE_FREQ']=='50' and plan['DETACH']=='1' and plan['RESUME_OPTIMIZER']=='1'

def test_launcher_does_not_source_dotenv():
    text=(ROOT/'scripts/stage3_train_grpo_v1.sh').read_text()
    assert 'source .env' not in text and 'source "$ROOT/.env"' not in text

def test_ray_environment_values_are_strings_after_hydra_parsing():
    from hydra.core.override_parser.overrides_parser import OverridesParser
    from ray.runtime_env import RuntimeEnv
    parser=OverridesParser.create()
    gamma=parser.parse_override("+ray_kwargs.ray_init.runtime_env.env_vars.SQLRL_POLICY_SHAPING_GAMMA='0.1'").value()
    cache=parser.parse_override("+ray_kwargs.ray_init.runtime_env.env_vars.SQLRL_INJECTION_CACHE='/tmp/cache.jsonl'").value()
    assert isinstance(gamma,str) and gamma=='0.1' and isinstance(cache,str)
    RuntimeEnv(env_vars={'SQLRL_POLICY_SHAPING_GAMMA':gamma,'SQLRL_INJECTION_CACHE':cache})

def test_smoke_audit_loads_from_project_with_shadowing_scripts_package(tmp_path):
    (tmp_path/'scripts').mkdir()
    (tmp_path/'scripts'/'__init__.py').write_text('')
    code='''
import importlib.util,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
spec=importlib.util.spec_from_file_location('sqlrl_smoke_audit',Path(sys.argv[2])/'scripts/stage4_audit_smoke.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert module.ROOT==Path(sys.argv[2]) and callable(module.fingerprint)
'''
    subprocess.run(['python','-I','-c',code,str(tmp_path),str(ROOT)],check=True)


def test_plan_resume_does_not_overwrite_original_and_allows_overrides(tmp_path):
    original=tmp_path/'sprint_plan.json'
    original.write_text('historical')
    env={**os.environ,'M4_PLAN_ONLY':'1','MODE':'train','OUT':str(tmp_path),'RUN_NAME':'fixture',
         'STEPS':'260','EPOCHS':'7','MIN_FREE_DISK_GB':'70','MAX_GEN_BATCHES':'8'}
    run=subprocess.run(['bash',str(SCRIPT)],env=env,capture_output=True,text=True,check=True)
    plan=json.loads(run.stdout)
    assert original.read_text()=='historical'
    assert json.loads((tmp_path/'sprint_plan_resume_step260.json').read_text())==plan
    assert [plan[k] for k in ('STEPS','EPOCHS','MIN_FREE_DISK_GB','MAX_GEN_BATCHES')]==['260','7','70','8']
