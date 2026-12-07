# PIPELINE — SQLRL Agentic RL for BIRD Multi-Turn SQL

This file is the single authoritative description of the post-training pipeline. Every stage below has a fixed input anchor, a runnable script, and a measured output that the next stage consumes.

```
Stage 0  Zero-Shot anchor          Qwen2.5-3B-Instruct (fair chat protocol)
Stage 1  Cold-Start LoRA           Spider + BIRD SQL LoRA -> step_600_merged
Stage 2  RFT-SFT full-parameter    3,148 on-policy trajectories -> epoch_2
Stage 3  GRPO v1 on-policy RL      veRL + AgentLoop, 300 steps -> global_step_200
Stage 4  GRPO v2 hard-case mining  Privileged Hints + LUFFY -> global_step_150
Stage 5  Unified eval + inference  Exec-Vote@8 + frozen selection + Test1534
```

## Stage 0 — Zero-Shot anchor

| Item | Value |
|---|---|
| Purpose | Un-tuned base model accuracy, the floor every later stage must beat |
| Model | `Qwen2.5-3B-Instruct` (fair chat protocol: `--chat-template --stop-after-action`) |
| Script | `scripts/stage0_eval_zeroshot.sh` |
| Output | Val300 greedy 8.33% (25/300); Test1534 greedy 3.52% (54/1534) |
| Finding | 0.33% / 0.46% schema-lookup rate; 47.9% no-answer. Cold-Start is mandatory |

## Stage 1 — Cold-Start LoRA

| Item | Value |
|---|---|
| Purpose | Teach the agent the multi-turn tool protocol before any RL |
| Data | `full_tool_unique.jsonl` 4,424 rows / 4,194 questions, 594,557 supervised tokens |
| Scripts | `stage1_collect_lora_{a,b,c}.sh`, `stage1_build_sft_data.py`, `stage1_train_lora.sh`, `stage1_merge_adapter.py` |
| Training | LoRA r=16, alpha=32, lr=5e-5, 1 epoch / 1,106 steps |
| Output anchor | `artifacts/checkpoints/step_600_merged` |
| Measured | Val300 55.33% (+47.00pp); Test1534 34.81% |

## Stage 2 — RFT-SFT full-parameter

| Item | Value |
|---|---|
| Purpose | Convert the LoRA adapter into a full-parameter model on on-policy trajectories |
| Data | 4,190 dedup tasks (62 DB) -> `n=4` rollout with `step_600_merged` -> 3,148 accepted trajectories |
| Filtering | EX correctness + tool-preference + SQL dedup + max 2 per question + loss_mask=0 on failures |
| Scripts | `stage1_collect_lora_{a,b,c}.sh`, `stage2_build_rl_pool.py`, `stage1_build_sft_data.py`, `stage2_train_full_3ep.sh` |
| Training | 4x910B4 FSDP, lr=5e-6, effective batch=8, 3 epochs / 1,182 steps |
| Output anchor | `outputs/m6_08m/student_sft_full_lowlr_5e6/epoch_2/hf_model` |
| Measured | Val300 59.00%; Test1534 36.57% |

## Stage 3 — GRPO v1 on-policy RL

| Item | Value |
|---|---|
| Purpose | First on-policy RL pass; verified reward on the agent loop |
| Data | `rl_A_typed_v1.parquet`, 1,801 questions / 61 DB, zero overlap with SFT |
| Scripts | `stage3_train_grpo_v1.sh`, `stage3_check_readiness.py`, `stage3_export_checkpoint.sh` |
| Training | `G=8`, 8 prompts/update, lr=1e-6, KL=0.001, 300 steps (4x910B4, 6h42m) |
| Output anchor | `global_step_200/actor/huggingface` |
| Measured | Val300 66.00% (+7.0pp); Test1534 44.65% |
| Saturation | zero-variance groups reach 73.5–78.5% late in training; entropy ~0.015–0.025 |

## Stage 4 — GRPO v2 hard-case mining

| Item | Value |
|---|---|
| Purpose | Break the all-wrong deadlock that plain GRPO cannot escape |
| Data | 3,617 expanded RL pool + 409 privileged hints + 237 questions / 445 hint-guided trajectories |
| Scripts | `stage4_extract_hard_questions.py`, `stage4_generate_hints.py`, `stage4_sample_hints.py`, `stage4_prepare_smoke.py`, `stage4_check_readiness.py`, `stage4_train_grpo_v2.sh` |
| Guards | `stage4_audit_smoke.py`, `stage4_check_continuation.py`, `stage4_continuation_allowlist.json` |
| Training | step150 anchor, DAPO dynamic filtering + LUFFY bounded shaping (gamma=0.1), 0->250 steps |
| Output anchor | `global_step_150` (frozen selection) |
| Measured | Val300 70.00% (+4.00pp, McNemar p=0.0169); Test1534 46.15% (708/1534) |
| Deadlock | 177 all-wrong questions: pass@8 8.47% -> 23.73% (p=7e-6) |

## Stage 5 — Unified eval and inference extension

| Item | Value |
|---|---|
| Purpose | Pick one checkpoint, prove it once on the held-out set, and lift inference |
| Scripts | `stage5_eval_val300.sh`, `stage5_eval_g8.py`, `stage5_probe_pass8.py`, `stage5_select_checkpoint.py`, `stage5_freeze_selection.py`, `stage5_summarize_training.py`, `stage5_supervise_training.py`, `stage5_eval_test1534.sh` |
| Analysis | `stage5_analyze_behavior.py`, `stage5_analyze_paired.py`, `stage5_analyze_g8.py`, `stage5_render_report.py`, `stage5_merge_shards.py` |
| Selection | 5-step Val300 greedy: 66.00 -> 66.33 -> 70.00 -> 67.00 -> 68.00 -> step150 frozen |
| Inference | Exec-Vote@8 = 72.00% on Val300 (vs 71.67% for v1) |
| Final gate | Test1534 46.15%, run once after freeze, `CONFIRM=1` required |

## What each stage costs and rules out

| Claim | Status |
|---|---|
| Stage 0 -> 1 is the single largest jump (+47pp Val300) | robust, p < 1e-30 |
| Stage 1 -> 2 gains +3.67pp | robust on Val300 |
| Stage 2 -> 3 gains +7.0pp | robust, p < 1e-20 |
| Stage 3 -> 4 gains +4.00pp Val300 | McNemar p=0.0169 |
| Stage 3 -> 4 Test1534 delta | +1.50pp, p=0.077 — weak positive, not robust |
| Black-box teacher distillation into 3B | neutral (61.0% vs 61.0%, p=1.0) — ruled out |
| LoRA or single-card substitution for Stages 2–4 | forbidden; 4x910B4 full-parameter only |

## Reproduction contract

1. Read `configs/` before running anything; the train configs name the launcher and the output pattern.
2. `source scripts/common_env.sh` first — it clears `PYTORCH_NPU_ALLOC_CONF` for -Ascend.
3. Every script is dry-run by default; pass `RUN=1` (train) or `CONFIRM=1` (final test).
4. Datasets, checkpoints, logs and reports stay local; they are git-ignored.
5. Do not evaluate Test1534 more than once per arm.