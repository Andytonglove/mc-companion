# A：奖励调优后的 PPO（2026-11-09 夜）

## 这次做了什么

第一轮 A PPO（`14e5d81`）虽然 19/20，但 target acc 从 99.77% 掉到 92.72%，被拒友伤尝试 14→46。原因是伤害/击杀奖励远大于 `+0.02` 的 oracle 选择奖励。

调优：

- oracle 选择奖励 **0.02 → 0.15**
- 友伤尝试惩罚 **0.5 → 1.0**
- 新增 `targetMasked` 惩罚 **1.0**
- 从第一轮 A PPO 权重继续，再跑 **768 步**（而不是重新从 BC 开始）
- 每 256 步保存 checkpoint；客户端加 60s 超时，避免 bridge 断线时无限挂起

> 另：先试过“从 BC 重新训 2,048 步 + 新奖励”，跑到 1,536 步时 bridge keepalive 超时、进程挂住，已停止；本轮结果来自“旧 PPO 权重 + 768 步”的稳定续训。

## 训练

| 阶段 | 值 |
|---|---:|
| 起点 | `rl/runs/target-a-ppo/policy.zip` |
| 续训步数 | 768（3×256） |
| 用时 | 419s，约 1.8 steps/s |
| 末 approx_kl | 0.00296 |
| 末 explained_variance | 0.47 |
| 末 value_loss | 3.74 |

## 评估对比（20 独立种子）

| 指标 | A BC | A PPO（旧奖励） | A PPO tuned |
|---|---:|---:|---:|
| wins | 15/20 | **19/20** | **18/20** |
| target acc（vs oracle） | **99.77%** | 92.72% | **99.15%** |
| targetMasked | 2 | 4 | 4 |
| 被拒友伤尝试 | 14 | 46 | **19** |
| 平均步数 | 44.05 | 43.4 | 42.05 |
| selfHP mean | 12.75 | 12.55 | **14.4** |

- target acc 812/819，逐局稳定；targetMasked 仍是 4（策略偶尔选队友，被 env 置 0）。
- 友伤尝试从 46 降到 19，接近 BC 的 14；selfHP 14.4 是三组里最高。
- 18/20 vs 19/20 在 20 局里是噪声范围，不应据此说 tuned 更差；但 tuned 的 target 选择和承伤明显更好。

## 结论

1. **奖励权重是有效的**：提高 oracle 选择奖励 + targetMasked/友伤惩罚后，target acc 从 92.7% 回到 99.2%，友伤尝试 46→19，胜率基本保持（18/20）。
2. 当前最佳平衡是 **A PPO tuned**：target 选择接近 BC，wins 接近旧 PPO，selfHP 最高。
3. **硬约束仍然必要**：仍有 19 次被拒友伤尝试、4 次选到队友；没有 `ally_target`/`ally_in_cone`/target mask 这些会变成真实伤害。
4. 18/20 仍有提升空间：一局失败 + 2 局未胜；下一步看 checkpoint 256/512 是否能选出更好的点，并扩 K=3。

## 产物

- `rl/runs/target-a-ppo-tuned2/{policy.zip,eval.json,pretrain.json,checkpoints/ppo_{256,512,768}_steps.zip}`
- 第一轮：`rl/runs/target-a-ppo/`
- 报告：[TARGETING_PPO_2026-11-09.md](TARGETING_PPO_2026-11-09.md)
- 服务端/桥已关闭。
