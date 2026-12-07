#!/usr/bin/env bash
# M4: verify M3 cache and smoke evidence, then launch the step200-anchored run.
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
MODE="${MODE:-smoke}"
if [ "$MODE" != smoke ] && [ "$MODE" != train ]; then
  echo 'MODE must be smoke or train' >&2; exit 2
fi
export MODEL="$ROOT/outputs/m6_08m/rl_grpo_refplan_standard_20261127_213810/global_step_200/actor/huggingface"
FULL_TRAIN="$ROOT/artifacts/m6/sprint_v2/rl_expanded_A_typed_v1.parquet"
export SQLRL_INJECTION_CACHE="${SQLRL_INJECTION_CACHE:-$ROOT/artifacts/m6/sprint_v2/hint_solved_cache.jsonl}"
CACHE_SUMMARY="${SQLRL_INJECTION_CACHE%.jsonl}.summary.json"
SMOKE_REPORT="${SMOKE_REPORT:-$ROOT/artifacts/m6/sprint_v2/m4_smoke_report.json}"
export ALGO=dapo TRAINER=dapo_ds ENABLE_FILTER_GROUPS=1 RUNTIME_CONTRACT=A-e1.2-typed-v1
export CLIP_LOW=0.2 CLIP_HIGH=0.28 KL_COEF=0.001 USE_KL_LOSS=True
export CARDS=0,1,2,3 NPU_COUNT=4 PROMPTS=8 TARGET_GROUPS=8 N=8 MINI_BATCH=8 LR=1e-6 DATA_SEED=42
export MAX_GEN_BATCHES="${MAX_GEN_BATCHES:-6}"
export SQLRL_POLICY_SHAPING_GAMMA=0.1 REQUIRE_SFT_GATE=0 WANDB_MODE=disabled
export RUN_NAME="${RUN_NAME:-sprint_v2_${MODE}_$(date +%Y%m%d_%H%M%S)}"
export OUT="${OUT:-$ROOT/outputs/m6_08m/$RUN_NAME}"
mkdir -p "$OUT"
if [ "$MODE" = smoke ]; then
  export STEPS=2 SAVE_FREQ=-1 DETACH=0 RESUME_MODE=disable RESUME_OPTIMIZER=0 EPOCHS=12
else
  export STEPS="${STEPS:-250}" SAVE_FREQ="${SAVE_FREQ:-50}" DETACH="${DETACH:-1}"
  export RESUME_MODE="${RESUME_MODE:-auto}" RESUME_OPTIMIZER="${RESUME_OPTIMIZER:-1}"
  export MIN_FREE_DISK_GB="${MIN_FREE_DISK_GB:-65}" EPOCHS="${EPOCHS:-6}"
fi
PLAN_PATH="$OUT/sprint_plan.json"
if [ "$MODE" = train ] && [ -e "$PLAN_PATH" ]; then
  PLAN_PATH="$OUT/sprint_plan_resume_step${STEPS}.json"
fi
python -I - "$PLAN_PATH" "$MODE" "$FULL_TRAIN" "$CACHE_SUMMARY" <<'PY'
import json,os,sys
from pathlib import Path
keys=('MODEL','SQLRL_INJECTION_CACHE','ALGO','TRAINER','ENABLE_FILTER_GROUPS','RUNTIME_CONTRACT',
      'CLIP_LOW','CLIP_HIGH','KL_COEF','USE_KL_LOSS','CARDS','NPU_COUNT','PROMPTS','N','MINI_BATCH',
      'LR','MAX_GEN_BATCHES','SQLRL_POLICY_SHAPING_GAMMA','STEPS','SAVE_FREQ','DETACH','RESUME_OPTIMIZER','RESUME_MODE','MIN_FREE_DISK_GB','EPOCHS','OUT','RUN_NAME')
plan={k:os.environ.get(k) for k in keys};plan.update(mode=sys.argv[2],full_train=sys.argv[3],cache_summary=sys.argv[4])
Path(sys.argv[1]).write_text(json.dumps(plan,indent=2)+'\n')
PY
if [ "${M4_PLAN_ONLY:-0}" = 1 ]; then
  cat "$PLAN_PATH"
  exit 0
fi
python -I scripts/stage4_check_readiness.py --train "$FULL_TRAIN" --cache "$SQLRL_INJECTION_CACHE" \
  --summary "$CACHE_SUMMARY" --out "$OUT/sprint_preflight.json"
if [ "$MODE" = smoke ]; then
  export TRAIN="$OUT/smoke_train.parquet"
  python -I scripts/stage4_prepare_smoke.py --train "$FULL_TRAIN" --cache "$SQLRL_INJECTION_CACHE" --out "$TRAIN"
else
  export TRAIN="$FULL_TRAIN"
  python -I - "$SMOKE_REPORT" "$SQLRL_INJECTION_CACHE" "$FULL_TRAIN" "$ROOT" <<'PY'
import importlib.util,json,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location('sqlrl_smoke_audit',Path(sys.argv[4])/'scripts/stage4_audit_smoke.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
report=json.load(open(sys.argv[1],encoding='utf-8'))
current=module.fingerprint(sys.argv[2],sys.argv[3])
if not report.get('ok'):
    raise SystemExit('M4 smoke report missing or failed')
if report.get('fingerprint') != current:
    spec=importlib.util.spec_from_file_location('sqlrl_continuation_audit',Path(sys.argv[4])/'scripts/stage4_check_continuation.py')
    check=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    check.verify(report['fingerprint'],current,Path(sys.argv[4])/'scripts/stage4_continuation_allowlist.json')
PY
fi
if [ "${RUN:-0}" = 1 ]; then
  source scripts/common_env.sh
  python -I - "$OUT/npu_preflight.json" <<'PY'
import json,sys,torch,torch_npu
from pathlib import Path
count=torch.npu.device_count();names=[torch.npu.get_device_name(i) for i in range(count)]
Path(sys.argv[1]).write_text(json.dumps({'device_count':count,'names':names},indent=2)+'\n')
if count!=4 or any('910B4' not in n for n in names):raise SystemExit('requires four Ascend 910B4 devices')
PY
fi
bash scripts/stage3_train_grpo_v1.sh
if [ "$MODE" = smoke ] && [ "${RUN:-0}" = 1 ]; then
  python -I scripts/stage4_audit_smoke.py --log "$ROOT/logs/m6_08m_rl/$RUN_NAME.log" \
    --cache "$SQLRL_INJECTION_CACHE" --train "$FULL_TRAIN" --out "$SMOKE_REPORT"
fi
