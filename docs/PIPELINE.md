# PIPELINE — 面向 BIRD 多轮 SQL 任务的 SQLRL 智能体强化学习流水线

本文档是整个后训练（Post-Training）流水线的唯一权威说明。以下每个阶段均具有固定的输入锚点、可直接运行的执行脚本，以及经过实测验证、供下一阶段使用的输出产物。

```
阶段 0  Zero-Shot 基线评估       Qwen2.5-3B-Instruct（公平对话协议）
阶段 1  Cold-Start LoRA 冷启动   Spider + BIRD SQL LoRA -> step_600_merged
阶段 2  RFT-SFT 全参数微调        3,148 条 On-Policy 轨迹 -> epoch_2
阶段 3  GRPO v1 同策略强化学习    veRL + AgentLoop，300 步 -> global_step_200
阶段 4  GRPO v2 困难样本挖掘      特权提示 + LUFFY -> global_step_150
阶段 5  统一评估与推理增强        Exec-Vote@8 + 冻结模型选择 + Test1534
```

## 阶段 0 — Zero-Shot 基线评估

| 项目 | 内容 |
|---|---|
| 阶段目标 | 评估未经任务微调的基础模型准确率，建立后续所有训练阶段必须超越的性能下限 |
| 基础模型 | `Qwen2.5-3B-Instruct`（采用公平对话协议：`--chat-template --stop-after-action`） |
| 执行脚本 | `scripts/stage0_eval_zeroshot.sh` |
| 输出结果 | Val300 贪心解码准确率为 8.33%（25/300）；Test1534 贪心解码准确率为 3.52%（54/1534） |
| 核心发现 | 数据库模式（Schema）查询率分别仅为 0.33% / 0.46%；无答案率达到 47.9%。因此，冷启动训练不可省略 |

## 阶段 1 — Cold-Start LoRA 冷启动训练

| 项目 | 内容 |
|---|---|
| 阶段目标 | 在开展强化学习之前，使智能体掌握多轮交互与工具调用协议 |
| 训练数据 | `full_tool_unique.jsonl`，包含 4,424 条样本、4,194 个问题，共计 594,557 个监督训练 Token |
| 执行脚本 | `stage1_collect_lora_{a,b,c}.sh`、`stage1_build_sft_data.py`、`stage1_train_lora.sh`、`stage1_merge_adapter.py` |
| 训练配置 | LoRA r=16，alpha=32，学习率 lr=5e-5，训练 1 个 Epoch，共 1,106 步 |
| 输出锚点 | `artifacts/checkpoints/step_600_merged` |
| 实测结果 | Val300 准确率达到 55.33%（提升 47.00 个百分点）；Test1534 准确率达到 34.81% |

## 阶段 2 — RFT-SFT 全参数监督微调

| 项目 | 内容 |
|---|---|
| 阶段目标 | 基于同策略（On-Policy）采样轨迹，将 LoRA 适配后的模型进一步训练为全参数微调模型 |
| 训练数据 | 4,190 个去重后的任务，覆盖 62 个数据库；使用 `step_600_merged` 进行 `n=4` 的 Rollout 采样，最终获得 3,148 条通过筛选的轨迹 |
| 数据筛选 | SQL 执行正确性（EX）检查 + 工具调用偏好筛选 + SQL 去重 + 每个问题最多保留 2 条轨迹 + 失败样本设置 `loss_mask=0` |
| 执行脚本 | `stage1_collect_lora_{a,b,c}.sh`、`stage2_build_rl_pool.py`、`stage1_build_sft_data.py`、`stage2_train_full_3ep.sh` |
| 训练配置 | 4 张 910B4 加速卡，采用 FSDP 全分片数据并行；学习率 lr=5e-6，有效 Batch Size=8，训练 3 个 Epoch，共 1,182 步 |
| 输出锚点 | `outputs/m6_08m/student_sft_full_lowlr_5e6/epoch_2/hf_model` |
| 实测结果 | Val300 准确率达到 59.00%；Test1534 准确率达到 36.57% |

## 阶段 3 — GRPO v1 同策略强化学习

| 项目 | 内容 |
|---|---|
| 阶段目标 | 开展第一轮同策略强化学习，在智能体执行循环（AgentLoop）中使用可验证奖励进行策略优化 |
| 训练数据 | `rl_A_typed_v1.parquet`，包含 1,801 个问题，覆盖 61 个数据库，与 SFT 训练数据不存在任何重叠 |
| 执行脚本 | `stage3_train_grpo_v1.sh`、`stage3_check_readiness.py`、`stage3_export_checkpoint.sh` |
| 训练配置 | `G=8`，每次参数更新使用 8 个 Prompt，学习率 lr=1e-6，KL 系数为 0.001，共训练 300 步；使用 4 张 910B4 加速卡，耗时 6 小时 42 分钟 |
| 输出锚点 | `global_step_200/actor/huggingface` |
| 实测结果 | Val300 准确率达到 66.00%（提升 7.0 个百分点）；Test1534 准确率达到 44.65% |
| 训练饱和现象 | 训练后期，零方差采样组占比达到 73.5%–78.5%；策略熵约为 0.015–0.025 |

## 阶段 4 — GRPO v2 困难样本挖掘

| 项目 | 内容 |
|---|---|
| 阶段目标 | 打破标准 GRPO 无法自行摆脱的全错死锁（All-Wrong Deadlock），提升模型在困难问题上的探索与求解能力 |
| 训练数据 | 扩充后的强化学习任务池包含 3,617 个任务，并生成 409 条特权提示（Privileged Hints）；最终获得覆盖 237 个问题的 445 条提示引导轨迹 |
| 执行脚本 | `stage4_extract_hard_questions.py`、`stage4_generate_hints.py`、`stage4_sample_hints.py`、`stage4_prepare_smoke.py`、`stage4_check_readiness.py`、`stage4_train_grpo_v2.sh` |
| 安全检查与约束 | `stage4_audit_smoke.py`、`stage4_check_continuation.py`、`stage4_continuation_allowlist.json` |
| 训练配置 | 以 step150 为锚点，采用 DAPO 动态过滤机制与 LUFFY 有界塑形（Bounded Shaping，gamma=0.1），训练步数范围为 0–250 步 |
| 输出锚点 | `global_step_150`（冻结后的模型选择结果） |
| 实测结果 | Val300 准确率达到 70.00%（提升 4.00 个百分点，McNemar 检验 p=0.0169）；Test1534 准确率达到 46.15%（708/1534） |
| 死锁突破效果 | 在 177 个全错问题上，pass@8 从 8.47% 提升至 23.73%（p=7e-6） |

## 阶段 5 — 统一评估与推理增强

| 项目 | 内容 |
|---|---|
| 阶段目标 | 选择并冻结唯一的最终模型检查点，在独立留出测试集上进行一次性验证，同时通过推理增强策略进一步提升性能 |
| 执行脚本 | `stage5_eval_val300.sh`、`stage5_eval_g8.py`、`stage5_probe_pass8.py`、`stage5_select_checkpoint.py`、`stage5_freeze_selection.py`、`stage5_summarize_training.py`、`stage5_supervise_training.py`、`stage5_eval_test1534.sh` |
| 分析脚本 | `stage5_analyze_behavior.py`、`stage5_analyze_paired.py`、`stage5_analyze_g8.py`、`stage5_render_report.py`、`stage5_merge_shards.py` |
| 模型选择 | 对 5 个检查点进行 Val300 贪心解码评估，准确率依次为 66.00% → 66.33% → 70.00% → 67.00% → 68.00%，最终选择并冻结 step150 |
| 推理增强 | 在 Val300 上采用基于 SQL 执行结果的投票策略 Exec-Vote@8，准确率达到 72.00%（GRPO v1 为 71.67%） |
| 最终评估门禁 | Test1534 准确率为 46.15%；仅允许在模型选择冻结后执行一次，且必须显式设置 `CONFIRM=1` |

## 各阶段的性能收益、训练约束与排除结论

| 实验结论 | 验证状态 |
|---|---|
| 阶段 0 → 阶段 1 带来了整个流水线中最大的单阶段性能提升（Val300 提升 47 个百分点） | 结论稳健，p < 1e-30 |
| 阶段 1 → 阶段 2 提升 3.67 个百分点 | 在 Val300 上结论稳健 |
| 阶段 2 → 阶段 3 提升 7.0 个百分点 | 结论稳健，p < 1e-20 |
| 阶段 3 → 阶段 4 在 Val300 上提升 4.00 个百分点 | McNemar 检验 p=0.0169 |
| 阶段 3 → 阶段 4 在 Test1534 上的性能变化 | 提升 1.50 个百分点，p=0.077；呈现弱正向收益，但尚未达到统计显著性，结论不够稳健 |
| 将黑盒教师模型的能力蒸馏至 3B 学生模型 | 无明显收益（61.0% vs 61.0%，p=1.0），已排除该技术路线 |

## 实验复现规范

1. 执行任何训练或评估任务之前，必须首先阅读 `configs/` 目录下的配置文件。训练配置文件中明确指定了任务启动器及输出路径命名规则。

2. 首先执行以下命令，初始化公共运行环境：

   ```bash
   source scripts/common_env.sh
   ```

   该脚本会针对 Ascend 运行环境清除 `PYTORCH_NPU_ALLOC_CONF` 环境变量。

3. 所有脚本默认以 Dry-Run模式运行，不会直接启动实际训练或最终测试。正式执行时必须显式传入对应的控制变量：

   - `RUN=1`：启动实际训练任务。
   - `CONFIRM=1`：执行最终测试集评估。

4. 数据集、模型检查点、训练日志及评估报告均保存在本地，并通过 Git 忽略规则排除在版本控制之外。

5. 对于每个独立实验组（Experimental Arm），Test1534 测试集最多只允许评估一次，不得通过重复测试进行检查点选择或超参数调整。