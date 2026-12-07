# SQLRL — Agentic RL for BIRD Multi-Turn SQL Agents

A complete, reproducible post-training pipeline for a retrieval-augmented multi-turn SQL agent, built on [BIRD](https://bird-bench.github.io/). The agent answers questions by calling three tools (`schema_lookup`, `sql_execute`, `answer`) against a read-only SQLite sandbox.

This repository ships **code only**. Datasets, checkpoints, logs and evaluation outputs stay local and are excluded by `.gitignore`.

## Pipeline (Stage 0 → 5)

Every stage is a runnable step with a fixed input anchor and a measured output. See [`docs/PIPELINE.md`](docs/PIPELINE.md) for the full table (goal, data, scripts, artifacts, acceptance metric).

```
Stage 0  Zero-Shot anchor        Qwen2.5-3B-Instruct, fair chat protocol
Stage 1  Cold-Start LoRA         Spider + BIRD LoRA -> step_600_merged
Stage 2  RFT-SFT full-parameter  3,148 on-policy trajectories -> epoch_2
Stage 3  GRPO v1 (on-policy RL)  veRL + AgentLoop, 300 steps -> global_step_200
Stage 4  GRPO v2 (hard-case)     Privileged Hints + LUFFY injection -> global_step_150
Stage 5  Unified eval            Exec-Vote@8 + frozen selection + Test1534
```

Measured BIRD execution accuracy (EX) across the pipeline:

| Model | Val300 greedy | Test1534 greedy |
|---|---|---|
| Stage 0 Zero-Shot | 8.33% (25/300) | 3.52% (54/1534) |
| Stage 1 Cold-Start | 55.33% | 34.81% |
| Stage 2 RFT-SFT | 59.00% | 36.57% |
| Stage 3 GRPO v1 step200 | 66.00% | 44.65% |
| **Stage 4 GRPO v2 step150 (frozen)** | **70.00%** | **46.15% (708/1534)** |

Val300 is the checkpoint-selection set; Test1534 (BIRD official dev) is touched once, after the selection is frozen.

## Repository layout

```
agent/          multi-turn agent loop, SQL episode runtime, protocol, contract
retrieval/      catalog parsing, BM25 schema retrieval, E1.1/E1.2 observations
tools/          read-only SQL worker, sql_execute, schema_lookup
reward/         BIRD-compatible EX reward
eval/           agent / retrieval evaluation, gold extraction, paired statistics
data/           dataset construction and split-leakage validation
train/          GRPO/DAPO trainer entry points, dynamic sampling, padding, off-policy injection
e1_alignment/   alignment dataset build, SFT training (LoRA + full), provenance
configs/        agent loop, data, train configurations
scripts/        stage-prefixed run scripts (stage0_ … stage5_)
tests/          contract and unit tests
docs/           pipeline documentation
```

Scripts are named after the stage they serve: `stage{N}_{verb}_{object}.sh|.py`.
Shared helpers use the `common_` prefix.

## Requirements

| Item | Version |
|---|---|
| Accelerator | Ascend 910B4, 32 GB HBM × 4 |
| CANN | 8.5.1 |
| Python | 3.11 |
| PyTorch / torch_npu | 2.9 |
| veRL | 0.8.0.dev0 |
|  / -Ascend | 0.16.0 |

Extra SQL parsing dependencies:

```bash
pip install -r requirements-rebuild.txt
```

External paths are never hardcoded; override them with environment variables:

| Variable | Purpose | Default |
|---|---|---|
| `SQLRL_VERL_ENV` | veRL quickstart env script | `$HOME/work/verl_quickstart/scripts/env.sh` |
| `SQLRL_MODEL_ROOT` | base model directory | `$HOME/work/env_verify/models` |
| `SQLRL_VERL_ROOT` | veRL source tree | `$HOME/verl` |
| `CARDS` | visible NPU ids | `0,1,2,3` |

Local credentials live in `.env`, which is git-ignored:

```bash
cp .env.example .env
# fill WANDB_API_KEY / GLM_API_KEY as needed; never commit .env
```

## Quick start

```bash
source scripts/common_env.sh

# Stage 1 data build
python3 data/build_metadata.py
python3 scripts/stage1_build_sft_data.py

# Stage 2 full-parameter SFT (4 NPUs)
bash scripts/stage2_train_full_3ep.sh

# Stage 3 on-policy GRPO
bash scripts/stage3_train_grpo_v1.sh

# Stage 5 evaluation
bash scripts/stage5_eval_val300.sh
bash scripts/stage5_eval_test1534.sh        # requires CONFIRM=1

# tests
python3 -m pytest tests -q
```

## Conventions

- Never commit `.env`, credentials, model weights, datasets, checkpoints, logs or experiment output.
- `docs/` holds stable documentation; experiment records stay on the machine.
- New configuration keys go to `.env.example` with empty or fictional values.
- Scripts resolve the repository root from their own location; machine paths come from the variables above.

## Results caveats

- Stage 2 → Stage 4 gains on Val300 are 5 dB-spread; the Test1534 delta over GRPO v1 is +1.50pp (McNemar p=0.077), a weak positive signal, not a robust claim.
- Agentic RL alone (Stage 3/4) is neutral-to-slightly-positive on top of a well-tuned SFT; most of the pipeline gain comes from Stage 1 → 2.
- All runs are single-node, 4× Ascend 910B4, full-parameter (no LoRA) beyond Stage 1.
