# 合理课程学习流程：gate-based NvN curriculum（2026-11-17）

## 为什么重做

旧课程的问题：

1. 每阶段固定 256 步，太短；
2. 不设 gate：B10 只有 7/10 也直接升 B11；
3. 顺序覆盖，没有旧场景 replay；
4. 1v2 课程只改 B 血量，对手行为/装备/协作不变。

## 新流程

代码：

- `rl/src/mc_rl/curriculum.py`：阶段定义、gate、参数生成；
- `rl/src/mc_rl/train_nvn_curriculum.py`：带 gate 的 runner；
- 单测：`test_curriculum_gate_and_args`。

## 阶段表

| stage | 队伍 | B HP | eval | gate |
|---|---|---:|---:|---:|
| 1v1 | 1v1 | 20 | 20 | 80% |
| 2v2 | 2v2 | 20 | 20 | 80% |
| 1v2_b8 | 1v2 | 8 | 20 | 90% |
| 1v2_b10 | 1v2 | 10 | 20 | 80% |
| 1v2_b11 | 1v2 | 11 | 20 | 60% |
| 1v2_b12 | 1v2 | 12 | 50 | 40% |
| 2v3_b12 | 2v3 | 12 | 20 | 80% |

## 晋级规则

```text
wins / episodes >= min_win_rate
```

- 通过：保存 stage policy，作为下一阶段 init；
- 未通过：同一阶段重试，PPO 步数翻倍（2048 → 4096 → 8192）；
- 重试上限 `max_retries=2`；
- 仍失败：写 `curriculum_state.json`，状态 **BLOCKED**，**不进入下一阶段**；
- 不静默降级、不跳过 stage。

## 运行

先启动本地 server + NvN bridge，然后：

```bash
cd rl
.venv/bin/python -B -m mc_rl.train_nvn_curriculum \
  --init runs/nvn-phase2/distill-B/bc/rnn_bc.pt \
  --out runs/nvn-curriculum-v2
```

只跑部分阶段：

```bash
.venv/bin/python -B -m mc_rl.train_nvn_curriculum \
  --init runs/nvn-phase2/1v2-pointer-dagger/bc/rnn_bc.pt \
  --out runs/nvn-curriculum-v2-1v2 \
  --stages 1v2_b8,1v2_b10,1v2_b11,1v2_b12
```

只看阶段表：

```bash
.venv/bin/python -B -m mc_rl.train_nvn_curriculum --init dummy --out /tmp/x --dry-run
```

## 课程维度

当前已接入：

- 队伍构成：1v1 / 2v2 / 1v2 / 2v3；
- B 队血量：8 / 10 / 11 / 12；
- A 队血量固定 20；
- gate、重试、warm-start。

保留但尚未接入 bridge：

- `b_behavior`：passive / chase / standard / aggressive；
- B 队装备/护甲；
- B 队协作/集火；
- 出生距离；
- A1 资源加成；
- 旧场景 replay / 混合采样。

这些是下一轮需要补的“真实难度维度”，不能只靠 HP。

## Gate 阈值理由

- 1v1/2v2：80%，低于 80% 说明基础 combat 不稳；
- B8：90%，简单难度必须稳定；
- B10：80%；
- B11：60%，这是 B10→B12 的桥；
- B12：40%，当前 1v2 best 是 48%，40% 是最低可用线；**不是最终目标**；
- 2v3：80%，2v3 B12 已有 98%（A mixture），gate 应高。

## 注意

1. 这是**评估门控**，不是自动提升算法；
2. 每阶段仍用短/中 PPO；训练步数默认 2048，不是 256；
3. 失败时先停在当前 stage，不进入更难 stage；
4. 正式结果必须 50 种子；20 局只用于 gate 筛查；
5. 1v2 B12 通过 40% 只代表“可用”，不代表 teacher 10/10 的水平。

## 下一步

1. 把 `b_behavior` 接入 nvn-bridge 与 NvnTargetEnv；
2. 在 B11/B12 加教师 DAgger 恢复状态；
3. 加旧场景 replay，避免顺序覆盖；
4. 用 50 种子跑完整 gate 链；
5. 如果 B12 仍不过，接受 A mixture 或明确 1v2 不支持。
