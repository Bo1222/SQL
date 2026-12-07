# SQLRL — 面向 BIRD 多轮 SQL Agent 的 Agentic RL

基于 [BIRD](https://bird-bench.github.io/) 构建的检索增强多轮 SQL Agent 全流程后训练管线，可完整复现。模型通过调用三个工具（`schema_lookup`、`sql_execute`、`answer`）在只读 SQLite 沙箱上自主检索 schema、执行 SQL 并提交答案。

本仓库**只提交代码**。数据集、checkpoint、日志与评测产物均留在本地，由 `.gitignore` 排除。

## 流水线（Stage 0 → 5）

每一阶段都是可运行的独立步骤，拥有固定的输入锚点与实测输出。完整表格（目标 / 数据 / 脚本 / 产物 / 验收指标）见 [`docs/PIPELINE.md`](docs/PIPELINE.md)。

```
Stage 0  Zero-Shot 锚点          Qwen2.5-3B-Instruct，公平 Chat 协议
Stage 1  Cold-Start LoRA         Spider + BIRD LoRA
Stage 2  RFT-SFT 全参微调        3,148 条同分布在线轨迹
Stage 3  GRPO v1（on-policy RL） veRL + AgentLoop，300 步
Stage 4  GRPO v2（难题攻坚）      Privileged Hint + LUFFY 注入
Stage 5  统一评测                Exec-Vote@8 + 冻结选点 + Test1534
```

全流程实测 BIRD 执行准确率（EX）：

| 模型 | Val300 greedy | Test1534 greedy |
|---|---|---|
| Stage 0 Zero-Shot | 8.33%（25/300） | 3.52%（54/1534） |
| Stage 1 Cold-Start | 55.33% | 34.81% |
| Stage 2 RFT-SFT | 59.00% | 36.57% |
| Stage 3 GRPO v1 step200 | 66.00% | 44.65% |
| **Stage 4 GRPO v2 step150（冻结选点）** | **70.00%** | **46.15%（708/1534）** |

Val300 为 checkpoint 选点集；Test1534（BIRD 官方 dev）仅在选点冻结后评测一次。

## 仓库结构

```
agent/         多轮 Agent 循环、SQL episode 运行时、协议与运行时契约
retrieval/     catalog 解析、BM25 schema 检索、E1.1/E1.2 Observation
tools/         只读 SQL worker、sql_execute、schema_lookup
reward/        BIRD 兼容的 EX 奖励
eval/          Agent / 检索评测、gold 抽取、配对统计
data/          数据集构建与切分泄漏校验
train/         GRPO/DAPO 训练入口、动态采样、padding、off-policy 注入
e1_alignment/  对齐数据构建、SFT 训练（LoRA + 全参）、provenance
configs/       Agent loop、数据、训练配置
scripts/       按阶段前缀的运行脚本（stage0_ … stage5_）
tests/         契约与单元测试
docs/          流水线文档
```

脚本按所服务的阶段命名：`stage{N}_{动词}_{对象}.sh|.py`。共用组件使用 `common_` 前缀。

## 环境要求

| 项目 | 版本 |
|---|---|
| 加速卡 | Ascend 910B4，32 GB HBM × 4 |
| CANN | 8.5.1 |
| Python | 3.11 |
| PyTorch / torch_npu | 2.9 |
| veRL | 0.8.0.dev0 |
|  / -Ascend | 0.16.0 |

额外的 SQL 解析依赖：

```bash
pip install -r requirements-rebuild.txt
```

外部路径不做硬编码，通过环境变量覆盖：

| 变量 | 用途 | 默认值 |
|---|---|---|
| `SQLRL_VERL_ENV` | veRL quickstart 环境脚本 | `$HOME/work/verl_quickstart/scripts/env.sh` |
| `SQLRL_MODEL_ROOT` | 基础模型目录 | `$HOME/work/env_verify/models` |
| `SQLRL_VERL_ROOT` | veRL 源码目录 | `$HOME/verl` |
| `CARDS` | 可见 NPU 编号 | `0,1,2,3` |

本地凭证放在 `.env`（已被 Git 忽略）：

```bash
cp .env.example .env
# 按需填写 WANDB_API_KEY / GLM_API_KEY；不要提交 .env
```

## 快速开始

```bash
source scripts/common_env.sh

# Stage 1 数据构建
python3 data/build_metadata.py
python3 scripts/stage1_build_sft_data.py

# Stage 2 全参 SFT（4 卡）
bash scripts/stage2_train_full_3ep.sh

# Stage 3 on-policy GRPO
bash scripts/stage3_train_grpo_v1.sh

# Stage 5 评测
bash scripts/stage5_eval_val300.sh
bash scripts/stage5_eval_test1534.sh        # 需 CONFIRM=1

# 测试
python3 -m pytest tests -q
```

## 仓库约定

- 不提交 `.env`、凭证、模型权重、数据集、checkpoint、日志与实验产物。
- `docs/` 存放稳定文档；实验记录留在本机。
- 新增配置项写入 `.env.example`，只使用空值或虚构示例。
- 脚本从自身位置解析仓库根目录；机器相关路径一律通过上表环境变量传入。

## 结果说明与边界

- Stage 2 → Stage 4 在 Val300 上覆盖 5 个检查点档位；Test1534 相对 GRPO v1 的增量为 +1.50pp（McNemar p=0.077），属弱正信号，不宣称稳健提升。
- 单纯的 Agentic RL（Stage 3/4）在已充分调优的 SFT 之上为中性偏略正；管线主要增益来自 Stage 1 → 2。
- 全部实验为单机 4× Ascend 910B4；Stage 1 之后均为全参微调（不使用 LoRA）。
