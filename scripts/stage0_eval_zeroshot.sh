#!/usr/bin/env bash
# Evaluate native Qwen2.5-3B-Instruct (Zero-Shot with --chat-template --stop-after-action)
# under identical A-e1.2-typed-v1 retrieval/observation/budget/bird_set settings on 4x910B4.
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export CARDS="${CARDS:-0,1,2,3}"
source "$ROOT/scripts/common_env.sh"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

MODEL="${MODEL:-/home/ma-user/work/env_verify/models/Qwen2.5-3B-Instruct}"

python -I -c 'import torch, torch_npu; n=torch.npu.device_count(); assert n==4, f"expected 4 NPUs, got {n}"; print("verified visible NPUs:", n)'

shard_complete() {
  local sjson="$1" sjsonl="$2" expected="$3"
  python -I - "$sjson" "$sjsonl" "$expected" <<'PY'
import json, sys
from pathlib import Path
jp, lp, exp = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
if not jp.is_file() or not lp.is_file():
    raise SystemExit(1)
d = json.loads(jp.read_text(encoding="utf-8"))
lines = sum(1 for l in lp.read_text(encoding="utf-8").splitlines() if l.strip())
if d.get("n") != exp or lines != exp or not d.get("chat_template") or not d.get("stop_after_action"):
    raise SystemExit(1)
PY
}

run_4shards() {
  local NAME="$1" DATA="$2" EXPECTED_N="$3"
  local SDIR="reports/m6/sprint_v2/eval/qwen25_3b_zeroshot_chat_${NAME}_greedy_shards"
  local OUT="reports/m6/sprint_v2/eval/qwen25_3b_zeroshot_chat_${NAME}_greedy.json"
  local OUTL="reports/m6/sprint_v2/eval/qwen25_3b_zeroshot_chat_${NAME}_greedy.jsonl"
  mkdir -p "$SDIR" "reports/m6/sprint_v2/eval/logs"
  echo "[$(date)] Starting Qwen2.5-3B Zero-Shot Chat $NAME ($EXPECTED_N Qs)..."
  local PIDS=()
  for i in 0 1 2 3; do
    local exp_shard=$(( (EXPECTED_N + 3 - i) / 4 ))
    if shard_complete "$SDIR/shard_${i}.json" "$SDIR/shard_${i}.jsonl" "$exp_shard"; then
      echo "[$NAME] shard $i already complete ($exp_shard); skipping"
      continue
    fi
    (
      export ASCEND_RT_VISIBLE_DEVICES="$i"
      python -I -u eval/evaluate_agent.py \
        --data "$DATA" --limit 0 --engine vllm --model "$MODEL" \
        --shard-index "$i" --num-shards 4 \
        --backend unified \
        --retrieval-version E1.2 \
        --observation-mode compact_v2 \
        --prompt-mode query \
        --score-mode bird_set \
        --max-rounds 5 --max-tools 4 --max-schema-lookups 2 --max-sql-executes 2 \
        --max-observation-tokens 1024 --observation-budget 1024 \
        --max-context 8192 --max-model-len 8192 --timeout 10 \
        --gpu-memory-utilization 0.8 \
        --chat-template --stop-after-action \
        --resume-trace \
        --out "$SDIR/shard_${i}.json" \
        --trace-dir "$SDIR/trace_${i}"
    ) > "reports/m6/sprint_v2/eval/logs/qwen25_zeroshot_chat_${NAME}_shard_${i}.log" 2>&1 &
    PIDS+=($!)
    echo "[$NAME] shard $i pid=${PIDS[-1]} (expected $exp_shard)"
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
  python -I scripts/stage5_merge_shards.py \
    --shard "$SDIR/shard_0.json" --shard "$SDIR/shard_1.json" \
    --shard "$SDIR/shard_2.json" --shard "$SDIR/shard_3.json" \
    --out "$OUT" --records-jsonl "$OUTL" --expected-n "$EXPECTED_N"
  echo "[$(date)] Finished Qwen2.5-3B Zero-Shot Chat $NAME -> $OUT"
}

run_4shards val300 artifacts/datasets/val300.jsonl 300
run_4shards test1534 data/processed/bird_agent/test.jsonl 1534
echo "[$(date)] ALL ZERO-SHOT CHAT EVALS COMPLETED"
