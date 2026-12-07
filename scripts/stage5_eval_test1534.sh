#!/usr/bin/env bash
# Evaluate the FINAL selected ref-plan checkpoints on test1534 (greedy).
#
# test1534 is the held-out BIRD dev split (1,534 questions / 11 DBs) and is run
# exactly once per arm, after the Val300 selection is final (PLAN.md §9 G5).
# It was already used on 2026-11-17 for Gold-assisted harness diagnosis, so any
# result on it must disclose that it is not an untouched confirmation set
# (see reports/m6/harness_audit_20261117/assessment.md).
#
# Usage:
#   CONFIRM=1 bash scripts/stage5_eval_test1534.sh base
#   CARDS=0,1,2,3 NUM_SHARDS=4 CONFIRM=1 \
#     bash scripts/stage5_eval_test1534.sh base standard standard_matched grpo_step200
#       # 4 shards, one per visible card; merged to
#       # reports/m6/refplan_20261127/eval/test1534_<arm>_greedy.json
#       # Shards with a complete summary are skipped on rerun, so a killed
#       # eval only redoes missing shards.
#
# Arms (fixed to the selected checkpoints; the script refuses unknown names so
# a mistyped path can never spend 1.5k questions on the wrong model):
#   base             artifacts/checkpoints/step_600_merged
#   standard         outputs/m6_08m/student_sft_full_lowlr_5e6/epoch_2/hf_model
#   standard_matched outputs/refplan/sft_standard_matched_3ep/epoch_3/hf_model
#   grpo_step200     outputs/m6_08m/rl_grpo_refplan_standard_20261127_213810/global_step_200/actor/huggingface
#   opd_step100      outputs/m6_08m/rl_grpo_opd_ds_20261203/global_step_100/actor/huggingface
#   grpo_v2          evidence-bound model from frozen_selection.json, evaluated alone
#
# CONFIRM=1 and the user's separate approval are required after Val300 selection
# is final. The script never trains, never calls a teacher,
# and never re-selects checkpoints.
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ "${CONFIRM:-0}" != "1" ]; then
  echo "refusing to run test1534 without CONFIRM=1 (PLAN.md §9: only after the" >&2
  echo "Val300 selection report is final; test1534 is evaluated once per arm)" >&2
  exit 2
fi
source "$ROOT/scripts/common_env.sh"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

declare -A MODELS=(
  [base]="artifacts/checkpoints/step_600_merged"
  [standard]="outputs/m6_08m/student_sft_full_lowlr_5e6/epoch_2/hf_model"
  [standard_matched]="outputs/refplan/sft_standard_matched_3ep/epoch_3/hf_model"
  [grpo_step200]="outputs/m6_08m/rl_grpo_refplan_standard_20261127_213810/global_step_200/actor/huggingface"
  [opd_step100]="outputs/m6_08m/rl_grpo_opd_ds_20261203/global_step_100/actor/huggingface"
  [opd_converged]="${OPD_CONVERGED_MODEL:-/cache/sqlrl_p3_convergence_grpo_20261203_ma-user/global_step_100/actor/huggingface}"
)

ARMS=("$@")
if [ "${#ARMS[@]}" -eq 0 ]; then
  echo "usage: CONFIRM=1 CARDS=0,1,2,3 NUM_SHARDS=4 $0 ARM [ARM ...]" >&2
  echo "arms: ${!MODELS[*]}" >&2
  exit 2
fi
for ARM in "${ARMS[@]}"; do
  if [ "$ARM" = "grpo_v2" ]; then
    if [ "${#ARMS[@]}" -ne 1 ]; then
      echo "grpo_v2 final evaluation must be run alone; reuse historical baseline reports" >&2
      exit 2
    fi
    MANIFEST="${GRPO_V2_MANIFEST:-reports/m6/sprint_v2/eval/frozen_selection.json}"
    MODELS[grpo_v2]="$(python -I scripts/stage5_freeze_selection.py verify --manifest "$MANIFEST")"
  fi
done
for ARM in "${ARMS[@]}"; do
  if [ -z "${MODELS[$ARM]+x}" ]; then
    echo "unknown arm: $ARM (expected one of: ${!MODELS[*]})" >&2
    exit 2
  fi
  if [ ! -f "${MODELS[$ARM]}/config.json" ]; then
    echo "model dir incomplete (no config.json): ${MODELS[$ARM]}" >&2
    exit 2
  fi
done

for ARM in "${ARMS[@]}"; do
  if [ "$ARM" = "grpo_v2" ] && [ -z "${EVAL_DIR+x}" ]; then
    EVAL_DIR="reports/m6/sprint_v2/eval"
  fi
done
EVAL_DIR="${EVAL_DIR:-reports/m6/refplan_20261127/eval}"
DATA="${DATA:-data/processed/bird_agent/test.jsonl}"
CONTRACT="${CONTRACT:-A-e1.2-typed-v1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.8}"
OVERWRITE="${OVERWRITE:-0}"
DRY_RUN="${DRY_RUN:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
export CARDS="${CARDS:-0}"
export ASCEND_RT_VISIBLE_DEVICES="$CARDS"

if [ "$OVERWRITE" = "1" ]; then
  echo "refusing to overwrite a final-test evaluation" >&2
  exit 2
fi
if [ "$CONTRACT" != "A-e1.2-typed-v1" ]; then
  echo "final test requires runtime contract A-e1.2-typed-v1" >&2
  exit 2
fi
if [ "$DRY_RUN" != "1" ]; then
  if [ "$CARDS" != "0,1,2,3" ] || [ "$NUM_SHARDS" != "4" ]; then
    echo "final test requires CARDS=0,1,2,3 and NUM_SHARDS=4" >&2
    exit 2
  fi
  python -I -c 'import pathlib,sys; assert pathlib.Path(sys.argv[1]).resolve()==pathlib.Path("data/processed/bird_agent/test.jsonl").resolve(), "unexpected final-test data"' "$DATA"
  for ARM in "${ARMS[@]}"; do
    if [ "$ARM" = "grpo_v2" ]; then
      python -I -c 'import pathlib,sys; assert pathlib.Path(sys.argv[1]).resolve()==pathlib.Path("reports/m6/sprint_v2/eval").resolve(), "unexpected final-test output directory"' "$EVAL_DIR"
    fi
  done
  python -I -c 'import torch,torch_npu; assert torch.npu.device_count()==4, "four visible NPUs required"'
  for ARM in "${ARMS[@]}"; do
    python -I -c 'import sys; from transformers import AutoTokenizer; assert AutoTokenizer.from_pretrained(sys.argv[1]).eos_token_id==151645, "unexpected EOS"' "${MODELS[$ARM]}"
  done
fi

if ! [[ "$NUM_SHARDS" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_SHARDS must be a positive integer: $NUM_SHARDS" >&2
  exit 2
fi
IFS=',' read -r -a CARD_IDS <<< "$CARDS"
if [ "${#CARD_IDS[@]}" -lt "$NUM_SHARDS" ]; then
  echo "NUM_SHARDS=$NUM_SHARDS but CARDS=$CARDS lists only ${#CARD_IDS[@]} device(s)" >&2
  exit 2
fi
EXPECTED_N=$(python -I -c 'import sys; print(sum(1 for line in open(sys.argv[1], encoding="utf-8") if line.strip()))' "$DATA")
if [ "$DRY_RUN" != "1" ] && [ "$EXPECTED_N" != "1534" ]; then
  echo "expected exactly 1534 final-test questions, got $EXPECTED_N" >&2
  exit 2
fi
mkdir -p "$EVAL_DIR/logs"

shard_complete() {  # $1=summary.json $2=count_field $3=records.jsonl
  python -I - "$@" <<'PY'
import json, sys
from pathlib import Path
try:
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    count = int(data.get(sys.argv[2], 0))
except Exception:
    raise SystemExit(1)
if count <= 0:
    raise SystemExit(1)
path = Path(sys.argv[3])
if not path.is_file():
    raise SystemExit(1)
lines = sum(1 for line in path.open(encoding="utf-8") if line.strip())
if lines != count:
    raise SystemExit(1)
raise SystemExit(0)
PY
}

for ARM in "${ARMS[@]}"; do
  MODEL_DIR="${MODELS[$ARM]}"
  OUT="$EVAL_DIR/test1534_${ARM}_greedy.json"
  echo "== test1534: $ARM ($MODEL_DIR) =="
  if [ "$OVERWRITE" != "1" ] && [ -f "$OUT" ]; then
    python -I - "$OUT" "$DATA" "$MODEL_DIR" "$EXPECTED_N" <<'PY'
import hashlib,json,sys
from pathlib import Path
out,data,model,n=Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4])
summary=json.loads(out.read_text(encoding='utf-8'))
records=[json.loads(x) for x in out.with_suffix('.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
rows=[json.loads(x) for x in data.read_text(encoding='utf-8').splitlines() if x.strip()]
assert summary.get('n')==len(records)==len(rows)==n
assert summary.get('runtime_contract')=='A-e1.2-typed-v1' and summary.get('score_mode')=='bird_set'
assert Path(summary['model']).resolve()==model.resolve()
assert summary.get('data_sha256')==hashlib.sha256(data.read_bytes()).hexdigest()
assert len({r['id'] for r in records})==n and {r['id'] for r in records}=={r['id'] for r in rows}
assert not any(r.get('infrastructure_error') for r in records)
PY
    echo "report exists: $OUT"
    continue
  fi

  if [ "$DRY_RUN" = "1" ]; then
    if [ "$NUM_SHARDS" = "1" ]; then
      echo "[dry-run] evaluate_agent.py --data $DATA --limit 0 --model $MODEL_DIR"
    else
      for SHARD in $(seq 0 $((NUM_SHARDS - 1))); do
        echo "[dry-run] CARDS=${CARD_IDS[$SHARD]} evaluate_agent.py --data $DATA --limit 0 --model $MODEL_DIR --shard-index $SHARD --num-shards $NUM_SHARDS"
      done
    fi
    continue
  fi

  if [ "$NUM_SHARDS" = "1" ]; then
    python -I -u eval/evaluate_agent.py \
      --data "$DATA" --limit 0 --engine vllm --model "$MODEL_DIR" \
      --runtime-contract "$CONTRACT" \
      --gpu-memory-utilization "$GPU_MEM_UTIL" \
      --resume-trace \
      --out "$OUT" \
      --trace-dir "$EVAL_DIR/test1534_${ARM}_greedy_traces" \
      > "$EVAL_DIR/logs/test1534_${ARM}_greedy.log" 2>&1
  else
    SHARD_DIR="$EVAL_DIR/test1534_${ARM}_greedy_shards"
    mkdir -p "$SHARD_DIR"
    pids=()
    for SHARD in $(seq 0 $((NUM_SHARDS - 1))); do
      if [ "$OVERWRITE" != "1" ] && shard_complete \
          "$SHARD_DIR/shard_${SHARD}.json" n "$SHARD_DIR/shard_${SHARD}.jsonl"; then
        echo "shard $SHARD already complete; skipping"
        continue
      fi
      (
        export ASCEND_RT_VISIBLE_DEVICES="${CARD_IDS[$SHARD]}"
        python -I -u eval/evaluate_agent.py \
          --data "$DATA" --limit 0 --engine vllm --model "$MODEL_DIR" \
          --shard-index "$SHARD" --num-shards "$NUM_SHARDS" \
          --runtime-contract "$CONTRACT" \
          --gpu-memory-utilization "$GPU_MEM_UTIL" \
          --resume-trace \
          --out "$SHARD_DIR/shard_${SHARD}.json" \
          --trace-dir "$SHARD_DIR/trace_${SHARD}" \
          > "$EVAL_DIR/logs/test1534_${ARM}_greedy_shard_${SHARD}.log" 2>&1
      ) &
      pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do
      wait "$pid" || status=1
    done
    if [ "$status" -ne 0 ]; then
      echo "at least one test1534 shard failed for $ARM; see $EVAL_DIR/logs" >&2
      exit 1
    fi
    shard_args=()
    for SHARD in $(seq 0 $((NUM_SHARDS - 1))); do
      shard_args+=(--shard "$SHARD_DIR/shard_${SHARD}.json")
    done
    python -I scripts/stage5_merge_shards.py "${shard_args[@]}" \
      --out "$OUT" --records-jsonl "${OUT%.json}.jsonl" \
      --expected-n "$EXPECTED_N"
  fi
  python -I - "$OUT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print(json.dumps({k: d[k] for k in
                  ("n", "ex", "valid", "no_answer", "infrastructure_error")
                  if k in d}, ensure_ascii=False))
PY
done
