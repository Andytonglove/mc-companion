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

| stage | 队伍 | B HP | B 行为 | B 装备 | 出生距 | eval | gate |
|---|---|---:|---|---|---:|---:|---:|
| 1v1 | 1v1 | 20 | standard | default | 3.5 | 20 | 80% |
| 2v2 | 2v2 | 20 | standard | default | 3.5 | 20 | 80% |
| 1v2_b8 | 1v2 | 8 | passive | none | 5.0 | 20 | 90% |
| 1v2_b10 | 1v2 | 10 | chase | leather | 4.5 | 20 | 80% |
| 1v2_b11 | 1v2 | 11 | standard | default | 4.0 | 20 | 60% |
| 1v2_b12 | 1v2 | 12 | standard | default | 3.5 | 50 | 40% |
| 1v2_b12_hard | 1v2 | 12 | aggressive | iron | 2.8 | 50 | 30% |
| 2v3_b12 | 2v3 | 12 | standard | default | 3.5 | 20 | 80% |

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

当前已接入 bridge 与 Python 参数：

- 队伍构成：1v1 / 2v2 / 1v2 / 2v3；
- B 队血量：8 / 10 / 11 / 12；
- B 行为：`passive` / `chase` / `standard` / `aggressive` / `focus`；
- B 装备：`none` / `leather` / `default` / `iron` / `diamond`；
- 出生距离：2.2–9；
- A 队装备固定；
- gate、重试、warm-start。

尚未接入：

- B 队显式集火/包抄 AI（`focus` 只是强制打 A1，不是包抄）；
- A1 资源加成；
- 旧场景 replay / 混合采样；
- 教师按 B 难度重新生成示范。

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


## 2026-11-17 冒烟验证

- 1v2 B8 / B 被动 / 无装备 / 距离 5.0：**3/3**；
- 1v2 B12 / B aggressive / 铁甲 / 距离 2.8：**0/3**；
- 说明行为、装备、出生距离三个旋钮已生效。

注意：这是冒烟，不是 50 种子成绩。

## 从零 PPO（不用 teacher）

teacher 不是必须的；它只是 BC 冷启动/样本效率工具。

已加入 `FROM_SCRATCH_STAGES` 与 `--suite from_scratch`：

| stage | 队伍 | B HP | B 行为 | B 装备 | 距离 | eval | gate |
|---|---|---:|---|---|---:|---:|---:|
| scratch_1v1_passive | 1v1 | 20 | passive | none | 5.0 | 20 | 90% |
| scratch_1v1_chase | 1v1 | 20 | chase | none | 4.5 | 20 | 80% |
| scratch_1v1_standard | 1v1 | 20 | standard | default | 3.5 | 20 | 70% |
| scratch_1v2_b8 | 1v2 | 8 | chase | none | 4.5 | 20 | 80% |
| scratch_1v2_b10 | 1v2 | 10 | standard | leather | 4.0 | 20 | 70% |
| scratch_1v2_b12 | 1v2 | 12 | standard | default | 3.5 | 50 | 40% |

运行：

```bash
cd rl
.venv/bin/python -B -m mc_rl.train_nvn_curriculum \
  --suite from_scratch \
  --init "" \
  --out runs/nvn-scratch-curriculum
```

### 已验证

- 从零 PPO，1v1 / B 被动 / 无装备 / 距离 5.0：
  - 2048 步，lr 3e-4；
  - **20/20**。
- 说明不用 teacher，PPO 可以在最简场景学会接近/攻击。

### 尚未验证

- 1v1 standard 及之后阶段未完成（实验卡住/终止）；
- 1v2 B12 从零 PPO 尚未验证；
- 不能因为 1v1 passive 20/20 就宣称“从零可做完整 1v2”。

### 结论

- **teacher 不是必需**；
- 从零 PPO 可行，但需要：
  - 极简起始场景（passive/无装备/远距离）；
  - 足够步数（2048+，不是 256）；
  - gate 通过才升级；
  - 密集奖励/动作 mask/更长训练。
- 对 1v2 B12，teacher/DAgger 仍是更省样本的路线；从零路线成本更高。
