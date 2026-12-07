#!/usr/bin/env bash
# Evaluate ref-plan GRPO checkpoints on Val300 (greedy) and G8
# (G8_LIMIT=100 default; G8_LIMIT=0 or 300 = full Val300 G8).
#
# Usage:
#   ARM=standard bash scripts/stage5_eval_val300.sh RUN_DIR 100 200 300
#   ARM=narrow KEEP_EXPORT=1 bash scripts/stage5_eval_val300.sh RUN_DIR 100 300
#   CARDS=0,1,2,3 NUM_SHARDS=4 ARM=standard \
#     bash scripts/stage5_eval_val300.sh RUN_DIR 100 200 300
#       # one shard per visible card for both Val300 greedy and the G8 probe;
#       # shards with a complete summary are skipped on rerun.
#   G8_LIMIT=300 CARDS=0,1,2,3 NUM_SHARDS=4 ARM=standard \
#     bash scripts/stage5_eval_val300.sh RUN_DIR 300
#       # full Val300 G8 for the final checkpoint (PLAN.md §7).
#
# For each step this script:
#   1. merges RUN_DIR/global_step_<step>/actor to RUN_DIR/hf_step_<step>;
#      older steps lose their FSDP shards to checkpoint rotation but keep
#      actor/huggingface, which is evaluated directly instead of merging;
#   2. runs Val300 greedy with eval/evaluate_agent.py (skip if report exists);
#   3. runs G8 on G8_LIMIT questions with scripts/stage5_probe_pass8.py
#      (default 100; skip if report exists);
#   4. deletes the merged HF export unless KEEP_EXPORT=1.
#
# Parallel probing: every invocation is a single vLLM process, so after the
# training run ends one invocation per visible card can probe different steps
# at once (env.sh maps CARDS to ASCEND_RT_VISIBLE_DEVICES):
#   for pair in "0 100" "1 200" "2 300"; do set -- $pair; \
#     CARDS=$1 ARM=standard \
#     bash scripts/stage5_eval_val300.sh RUN_DIR $2 & done; wait
#
# It never runs test1534 and never trains.  Only the selected checkpoint may be
# evaluated on test1534 after the Val300 selection report is written (PLAN.md §9).
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/common_env.sh"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

RUN_DIR="${1:?usage: ARM=standard $0 RUN_DIR STEP [STEP ...]}"
shift
STEPS=("$@")
if [ "${#STEPS[@]}" -eq 0 ]; then
  echo "give at least one step: $0 RUN_DIR STEP [STEP ...]" >&2
  exit 2
fi
ARM="${ARM:?set ARM=standard|narrow|standard_matched|base for report names}"
EVAL_DIR="${EVAL_DIR:-reports/m6/refplan_20261127/eval}"
DATA="${DATA:-artifacts/datasets/val300.jsonl}"
CONTRACT="${CONTRACT:-A-e1.2-typed-v1}"
G8_LIMIT="${G8_LIMIT:-100}"
G8_N="${G8_N:-8}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.8}"
KEEP_EXPORT="${KEEP_EXPORT:-0}"
OVERWRITE="${OVERWRITE:-0}"
DRY_RUN="${DRY_RUN:-0}"
GREEDY_ONLY="${GREEDY_ONLY:-0}"
RESUME_TRACE="${RESUME_TRACE:-0}"
RESUME_ARGS=()
if [ "$RESUME_TRACE" = "1" ]; then RESUME_ARGS=(--resume-trace); fi
NUM_SHARDS="${NUM_SHARDS:-1}"
export CARDS="${CARDS:-0}"

# Test1534 has its own explicitly gated, once-only entry point.
python -I -c 'import pathlib,sys; p=pathlib.Path(sys.argv[1]).resolve(); test=pathlib.Path("data/processed/bird_agent/test.jsonl").resolve(); assert p != test, "Test1534 is prohibited in this launcher"' "$DATA"

if [ ! -d "$RUN_DIR" ]; then
  echo "run dir missing: $RUN_DIR" >&2
  exit 2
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
if [ "$DRY_RUN" != "1" ]; then
  if [ "$CARDS" != "0,1,2,3" ] || [ "$NUM_SHARDS" != "4" ]; then
    echo "formal evaluation requires CARDS=0,1,2,3 and NUM_SHARDS=4" >&2
    exit 2
  fi
  python -I -c 'import torch, torch_npu; assert torch.npu.device_count() == 4, "four visible NPUs required"; print("visible NPUs:", torch.npu.device_count())'
fi
EXPECTED_N=$(python -I -c 'import sys; print(sum(1 for line in open(sys.argv[1], encoding="utf-8") if line.strip()))' "$DATA")
G8_EXPECTED="$G8_LIMIT"
if [ "$G8_EXPECTED" = "0" ] || [ "$G8_EXPECTED" -gt "$EXPECTED_N" ]; then
  G8_EXPECTED="$EXPECTED_N"
fi
mkdir -p "$EVAL_DIR/logs"

shard_complete() {  # $1=summary.json $2=count_field [$3=records.jsonl]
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
if len(sys.argv) > 3:
    path = Path(sys.argv[3])
    if not path.is_file():
        raise SystemExit(1)
    lines = sum(1 for line in path.open(encoding="utf-8") if line.strip())
    if lines != count:
        raise SystemExit(1)
raise SystemExit(0)
PY
}

for STEP in "${STEPS[@]}"; do
  ACTOR_DIR="$RUN_DIR/global_step_${STEP}/actor"
  EXPORT_DIR="$RUN_DIR/hf_step_${STEP}"
  GREEDY_OUT="$EVAL_DIR/${ARM}_step${STEP}_val300_greedy.json"
  G8_TAG="val${G8_EXPECTED}_g8"
  G8_OUT="$EVAL_DIR/${ARM}_step${STEP}_${G8_TAG}.json"

  if [ ! -d "$ACTOR_DIR" ]; then
    echo "actor checkpoint missing: $ACTOR_DIR" >&2
    exit 2
  fi

  echo "== step $STEP =="
  MODEL_DIR="$EXPORT_DIR"
  if [ -f "$ACTOR_DIR/huggingface/config.json" ] \
     && compgen -G "$ACTOR_DIR/huggingface/*.safetensors" > /dev/null; then
    # The checkpoint already includes the weights needed for evaluation.
    # Re-exporting the same model would consume significant disk space.
    MODEL_DIR="$ACTOR_DIR/huggingface"
    echo "using in-checkpoint HF export: $MODEL_DIR"
  elif ! compgen -G "$ACTOR_DIR/model_world_size_*.pt" > /dev/null \
       && [ -f "$ACTOR_DIR/huggingface/config.json" ]; then
    # Rotation dropped this step's FSDP shards; the in-checkpoint HF copy is
    # the only weights left and is a complete model directory.
    MODEL_DIR="$ACTOR_DIR/huggingface"
    echo "using in-checkpoint HF export: $MODEL_DIR"
  elif [ ! -f "$EXPORT_DIR/config.json" ]; then
    echo "export: $ACTOR_DIR -> $EXPORT_DIR"
    if [ "$DRY_RUN" = "1" ]; then
      echo "[dry-run] bash scripts/stage3_export_checkpoint.sh $RUN_DIR $STEP"
    else
      bash scripts/stage3_export_checkpoint.sh "$RUN_DIR" "$STEP" "$EXPORT_DIR"
    fi
  else
    echo "export exists: $EXPORT_DIR"
  fi

  if [ "$DRY_RUN" != "1" ]; then
    python -I -c 'import sys; from transformers import AutoTokenizer; t=AutoTokenizer.from_pretrained(sys.argv[1]); assert t.eos_token_id == 151645, f"unexpected EOS: {t.eos_token_id}"' "$MODEL_DIR"
  fi

  if [ "$OVERWRITE" = "1" ] || [ ! -f "$GREEDY_OUT" ]; then
    echo "greedy Val300 -> $GREEDY_OUT (shards=$NUM_SHARDS)"
    if [ "$DRY_RUN" = "1" ]; then
      if [ "$NUM_SHARDS" = "1" ]; then
        echo "[dry-run] evaluate_agent.py --model $MODEL_DIR --limit 0"
      else
        for SHARD in $(seq 0 $((NUM_SHARDS - 1))); do
          echo "[dry-run] CARDS=${CARD_IDS[$SHARD]} evaluate_agent.py --model $MODEL_DIR --limit 0 --shard-index $SHARD --num-shards $NUM_SHARDS"
        done
      fi
    elif [ "$NUM_SHARDS" = "1" ]; then
      python -I -u eval/evaluate_agent.py \
        --data "$DATA" --limit 0 --engine vllm --model "$MODEL_DIR" \
        --runtime-contract "$CONTRACT" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" \
        "${RESUME_ARGS[@]}" \
        --out "$GREEDY_OUT" \
        --trace-dir "$EVAL_DIR/${ARM}_step${STEP}_val300_greedy_traces" \
        > "$EVAL_DIR/logs/${ARM}_step${STEP}_val300_greedy.log" 2>&1
    else
      SHARD_DIR="$EVAL_DIR/${ARM}_step${STEP}_val300_greedy_shards"
      mkdir -p "$SHARD_DIR"
      pids=()
      for SHARD in $(seq 0 $((NUM_SHARDS - 1))); do
        if [ "$OVERWRITE" != "1" ] && shard_complete "$SHARD_DIR/shard_${SHARD}.json" n "$SHARD_DIR/shard_${SHARD}.jsonl"; then
          echo "greedy shard $SHARD already complete; skipping"
          continue
        fi
        (
          export ASCEND_RT_VISIBLE_DEVICES="${CARD_IDS[$SHARD]}"
          python -I -u eval/evaluate_agent.py \
            --data "$DATA" --limit 0 --engine vllm --model "$MODEL_DIR" \
            --shard-index "$SHARD" --num-shards "$NUM_SHARDS" \
            --runtime-contract "$CONTRACT" \
            --gpu-memory-utilization "$GPU_MEM_UTIL" \
            "${RESUME_ARGS[@]}" \
            --out "$SHARD_DIR/shard_${SHARD}.json" \
            --trace-dir "$SHARD_DIR/trace_${SHARD}" \
            > "$EVAL_DIR/logs/${ARM}_step${STEP}_val300_greedy_shard_${SHARD}.log" 2>&1
        ) &
        pids+=("$!")
      done
      status=0
      for pid in "${pids[@]}"; do
        wait "$pid" || status=1
      done
      if [ "$status" -ne 0 ]; then
        echo "at least one greedy shard failed for step $STEP; see $EVAL_DIR/logs" >&2
        exit 1
      fi
      shard_args=()
      for SHARD in $(seq 0 $((NUM_SHARDS - 1))); do
        shard_args+=(--shard "$SHARD_DIR/shard_${SHARD}.json")
      done
      python -I scripts/stage5_merge_shards.py "${shard_args[@]}" \
        --out "$GREEDY_OUT" --records-jsonl "${GREEDY_OUT%.json}.jsonl" \
        --expected-n "$EXPECTED_N"
    fi
  else
    echo "greedy report exists: $GREEDY_OUT"
  fi

  if [ "$GREEDY_ONLY" = "1" ]; then
    continue
  fi
  if [ "$OVERWRITE" = "1" ] || [ ! -f "$G8_OUT" ]; then
    echo "G8 Val$G8_LIMIT -> $G8_OUT (shards=$NUM_SHARDS)"
    if [ "$DRY_RUN" = "1" ]; then
      if [ "$NUM_SHARDS" = "1" ]; then
        echo "[dry-run] probe_pass8.py --model $MODEL_DIR --limit $G8_LIMIT --n $G8_N"
      else
        for SHARD in $(seq 0 $((NUM_SHARDS - 1))); do
          echo "[dry-run] CARDS=${CARD_IDS[$SHARD]} probe_pass8.py --model $MODEL_DIR --limit $G8_LIMIT --n $G8_N --shard-index $SHARD --num-shards $NUM_SHARDS"
        done
      fi
    elif [ "$NUM_SHARDS" = "1" ]; then
      python -I -u scripts/stage5_probe_pass8.py \
        --data "$DATA" --limit "$G8_LIMIT" --seed 0 --n "$G8_N" \
        --model "$MODEL_DIR" --runtime-contract "$CONTRACT" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" \
        --out "$G8_OUT" \
        --trace-dir "$EVAL_DIR/${ARM}_step${STEP}_${G8_TAG}_traces" \
        > "$EVAL_DIR/logs/${ARM}_step${STEP}_${G8_TAG}.log" 2>&1
    else
      G8_SHARD_DIR="$EVAL_DIR/${ARM}_step${STEP}_${G8_TAG}_shards"
      mkdir -p "$G8_SHARD_DIR"
      pids=()
      for SHARD in $(seq 0 $((NUM_SHARDS - 1))); do
        if [ "$OVERWRITE" != "1" ] && shard_complete \
            "$G8_SHARD_DIR/shard_${SHARD}.json" questions \
            "$G8_SHARD_DIR/shard_${SHARD}.jsonl"; then
          echo "G8 shard $SHARD already complete; skipping"
          continue
        fi
        (
          export ASCEND_RT_VISIBLE_DEVICES="${CARD_IDS[$SHARD]}"
          python -I -u scripts/stage5_probe_pass8.py \
            --data "$DATA" --limit "$G8_LIMIT" --seed 0 --n "$G8_N" \
            --shard-index "$SHARD" --num-shards "$NUM_SHARDS" \
            --model "$MODEL_DIR" \
            --runtime-contract "$CONTRACT" --gpu-memory-utilization "$GPU_MEM_UTIL" \
            --out "$G8_SHARD_DIR/shard_${SHARD}.json" \
            --trace-dir "$G8_SHARD_DIR/trace_${SHARD}" \
            > "$EVAL_DIR/logs/${ARM}_step${STEP}_${G8_TAG}_shard_${SHARD}.log" 2>&1
        ) &
        pids+=("$!")
      done
      status=0
      for pid in "${pids[@]}"; do
        wait "$pid" || status=1
      done
      if [ "$status" -ne 0 ]; then
        echo "at least one G8 shard failed for step $STEP; see $EVAL_DIR/logs" >&2
        exit 1
      fi
      python -I - "$G8_SHARD_DIR" "$G8_OUT" "$G8_EXPECTED" "$NUM_SHARDS" "$ROOT/scripts" <<'PY'
import json, sys
from pathlib import Path

shard_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])
expected_n, num_shards = int(sys.argv[3]), int(sys.argv[4])
records = []
for shard in range(num_shards):
    path = shard_dir / f"shard_{shard}.jsonl"
    if not path.is_file():
        raise SystemExit(f"missing shard rollouts: {path}")
    with path.open(encoding="utf-8") as handle:
        records.extend(json.loads(line) for line in handle if line.strip())
ids = [record["id"] for record in records]
if len(ids) != len(set(ids)):
    raise SystemExit("duplicate question ids across probe shards")
if len(ids) != expected_n:
    raise SystemExit(f"expected {expected_n} probe questions, got {len(ids)}")
records.sort(key=lambda record: record["id"])
merged = out_path.with_suffix(".jsonl")
merged.write_text("".join(json.dumps(record, ensure_ascii=False, default=str) + "\n"
                          for record in records), encoding="utf-8")

sys.path.insert(0, sys.argv[5])
import stage5_analyze_g8 as g8

rows = g8.read_jsonl(merged)
n = g8.validate_run("merged", rows)
summary, _ = g8.summarize_run("merged", merged, rows, n)
summary["shards"] = [str(shard_dir / f"shard_{shard}.json") for shard in range(num_shards)]
out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                    encoding="utf-8")
print(json.dumps({key: summary[key] for key in
                  ("questions", "n", "pass@1", "pass@4", "pass@8",
                   "zero_variance_ratio", "mean_tool_calls")}, ensure_ascii=False))
PY
    fi
  else
    echo "G8 report exists: $G8_OUT"
  fi

  if [ "$DRY_RUN" != "1" ] && [ -f "$GREEDY_OUT" ] && [ -f "$G8_OUT" ]; then
    python -I - "$GREEDY_OUT" "$G8_OUT" <<'PY'
import json, sys
greedy = json.load(open(sys.argv[1], encoding="utf-8"))
g8 = json.load(open(sys.argv[2], encoding="utf-8"))
print(json.dumps({
    "step": greedy.get("step", g8.get("step")),
    "greedy_n": greedy.get("n"),
    "greedy_ex": greedy.get("ex"),
    "greedy_valid": greedy.get("valid"),
    "greedy_no_answer": greedy.get("no_answer"),
    "g8_questions": g8.get("questions"),
    "g8_n": g8.get("n"),
    "pass@1": g8.get("pass@1"),
    "pass@8": g8.get("pass@8"),
    "valid_rate": g8.get("valid_rate"),
    "no_answer_rate": g8.get("no_answer_rate"),
    "zero_variance_ratio": g8.get("zero_variance_ratio"),
    "avg_tool_calls": g8.get("avg_tool_calls", g8.get("mean_tool_calls")),
    "avg_rounds": g8.get("avg_rounds", g8.get("mean_rounds")),
}, ensure_ascii=False))
PY
  fi

  if [ "$DRY_RUN" != "1" ] && [ "$KEEP_EXPORT" != "1" ] \
     && [ "$MODEL_DIR" = "$EXPORT_DIR" ] \
     && [ -f "$GREEDY_OUT" ] && [ -f "$G8_OUT" ]; then
    echo "removing export to free disk: $EXPORT_DIR"
    rm -rf "$EXPORT_DIR"
  fi
done
