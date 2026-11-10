# A：任务奖励 + 信用分配 + 长训练（2026-11-09）

## 这次改了什么

去掉所有 oracle choice/hit 奖励，只保留战斗 outcome，并增强信用分配：

- **target 信用**：对“选中目标”的伤害额外 +0.10/HP；击杀选中目标额外 +1；
- **全灭奖励** +5（每局一次）；
- **友伤/无效目标**：`targetMasked` -1.0；被拒友伤尝试 -1.0（bridge 另有 -0.5）；
- **关闭 distance shaping**（`MM_DISTANCE_SHAPING=0`），避免“朝当前目标走”把 target 选择混进来；
- PPO 更长：`n_steps=512`、`batch=128`、**4,096 步**（BC 冷启动 200 epochs），每 512 步 checkpoint；
- 20 个配对种子（60000–60019）评估各 checkpoint。

## 结果

| 训练步数 | wins | target acc | targetMasked | 被拒友伤 | mean steps | selfHP |
|---:|---:|---:|---:|---:|---:|---:|
| 768（旧 task-only） | 18/20 | 96.59% | 9 | 36 | 40.85 | 9.9 |
| 1024 | 17/20 | 96.88% | 5 | **25** | 41.1 | 12.5 |
| 2048 | 16/20 | **98.45%** | **0** | 40 | 40.4 | **14.35** |
| 3072 | 17/20 | 93.64% | 9 | 56 | 42.6 | 10.4 |
| 4096 | 17/20 | 98.19% | 8 | 60 | 40.05 | 13.25 |

## 解读

1. **加长训练没有让 wins 提升**：768→4096 的 wins 在 16–18/20 之间波动，没有单调趋势。
2. **target acc 也不单调**：93.6%–98.5% 来回跳；3072 反而最差，4096 又回到 98.2%。说明目标选择在训练中不稳定，可能是奖励尺度/信用分配/单环境噪声。
3. **2048 是这批里最均衡的点**：target 98.45%、targetMasked 0、selfHP 14.35；但被拒友伤 40，仍比 1024 的 25 高。
4. **1024 最“安全”**：被拒友伤 25、selfHP 12.5，但 target 96.88、wins 17。
5. **4096 的 target 98.19% 但友伤尝试 60**：更像“打得更准但更激进”，不是全面更好。
6. 硬约束仍然有效：所有被拒尝试都没有变成真实友伤；targetMasked 也只是被置 0，没有伤到队友。

## 结论

- **信用分配改进有初步效果**：target 信用 + 全灭奖励 + 关 distance shaping 后，2048 的 target 98.45% / targetMasked 0 / selfHP 14.35，比 768 task-only 的 96.59/9/9.9 好。
- **但“更长”本身不是解药**：4096 没有超过 2048，且 wins 没有提升；当前 16–18/20 的波动更像样本/环境噪声，不是训练步数不足。
- 目前没有“既 wins 最高、target 最高、友伤最低”的 checkpoint；需要按目标选：
  - 均衡 → 2048；
  - 安全/少友伤 → 1024；
  - target 优先 → 2048/4096（但 4096 友伤 60）。

## 下一步

1. **先解决评估噪声**：20 种子太小；候选 checkpoint 用 50–100 种子复评，或固定 5 个训练 seed 做重复实验，再谈“更长更好”。
2. **奖励尺度/价值函数**：value_loss 长期 16–20，target credit/clear bonus 可能让 return 尺度偏大；做 reward normalization / 调 target credit（0.05/0.10/0.20）对比。
3. **并行环境**：单环境 1.4 steps/s，长训练的 wall-clock 成本高；多 bridge/多 server 并行才能支持 20k+ 步和更多 seed。
4. **target 信用**：目前只对“选中目标”的伤害加成；可以试“选中目标击杀 +2”“切换目标惩罚/集火奖励”，但保持无 oracle。
5. 如果 target 仍不收敛，再考虑**学习 target value / 反事实 rollout**，而不是回退到 oracle 奖励。
6. B 保持长期目标。

## 产物

- `rl/runs/target-a-task-long/{policy.zip,checkpoints/ppo_*_steps.zip,eval.json,eval-1024/2048/3072.json}`
- 旧 task-only：`rl/runs/target-a-taskreward/`
- 服务端/桥已关闭。
