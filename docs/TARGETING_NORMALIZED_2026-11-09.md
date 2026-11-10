# A：reward normalization 优化（2026-11-09）

## 这次做了什么

在 task-outcome + 信用分配的基础上加 **reward normalization**：

- 起点：`target-a-task-long/checkpoints/ppo_2048_steps.zip`（4k 训练的第 2048 步）；
- 再训 **2,048 步**；
- `VecNormalize(norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)`；
- 奖励仍是无 oracle 的 task outcome：选中目标伤害 +0.10/HP、选中击杀 +1、全灭 +5、targetMasked/友伤惩罚；distance shaping 关闭；
- `n_steps=512`、`batch=128`、每 512 步 checkpoint；
- 20 个配对种子评估。

## 训练

| 指标 | 未归一化（task-long 2048） | 归一化（+2048） |
|---|---:|---:|
| 末 value_loss | 16–20 | **0.73** |
| 末 explained_variance | 0.03–0.14 | 0.04 |
| 末 approx_kl | ~0.005 | 0.0073 |

归一化把 value loss 从 16–20 降到 **0.73**，value 学习稳定很多。

## 评估（20 配对种子）

| 指标 | 未归一化 2048 | 归一化 2048 | tuned（旧 choice 0.15） |
|---|---:|---:|---:|
| wins | 16/20 | **19/20** | 18/20 |
| target acc（诊断） | **98.45%** | 94.96% | 99.15% |
| targetMasked | **0** | 3 | 4 |
| 被拒友伤 | 40 | 40 | **19** |
| mean steps | 40.4 | 43.35 | 42.05 |
| selfHP | **14.35** | 11.5 | **14.4** |

## 解读

- **reward normalization 修好了 value 学习**：value_loss 0.73，训练更稳定；wins 从 16/20 提到 **19/20**，是当前最高。
- **但 target 质量和存活下降**：target 98.45→94.96、selfHP 14.35→11.5、targetMasked 0→3；友伤尝试仍 40。它更像“打得更凶、更容易赢”，而不是“更会选择目标”。
- 与 tuned 比：归一化 wins 更高（19 vs 18），但 target 更低、友伤更多（40 vs 19）、selfHP 更低。
- 结论：归一化是**训练稳定性优化**，不是 target 质量优化；当前最优仍是按目标选：
  - 纯 wins → 归一化 2048（19/20）；
  - 均衡/存活 → 未归一化 2048（98.45、masked 0、selfHP 14.35）；
  - 友伤最少 → tuned（19 次）。

## 下一步

1. **归一化 + target credit 扫参**：0.05 / 0.10 / 0.20，看能否在保持 19/20 的同时把 target 拉回 98%+。
2. **归一化 checkpoint 曲线**：评估 512/1024/1536，找 normalized 下的最佳平衡点。
3. **扩评估种子**：当前 20 种子下 16–19 的差异仍可能是噪声；候选至少 50 种子。
4. **并行环境**：单环境 ~1.4 steps/s，长训练成本高；多 bridge/server 才能做 20k+ 步和多种子。
5. 稳定后再扩 K=3。

## 产物

- `rl/runs/target-a-task-norm/{policy.zip,vecnormalize.pkl,eval.json,checkpoints/}`
- 对照：`rl/runs/target-a-task-long/`、`rl/runs/target-a-ppo-tuned2/`
- 服务端/桥已关闭。
