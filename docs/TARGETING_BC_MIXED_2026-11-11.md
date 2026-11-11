# 混合场景 BC + PPO（2026-11-11）

## 设置

先按场景收 oracle demos：

| 场景 | 局数 | 样本 |
|---|---:|---:|
| 1v2 zombie | 20 | 1008 |
| 1v2 mixed（zombie+skeleton） | 20 | 543 |
| 2v2 mixed（+主动 ally） | 20 | 583 |
| 2v3 mixed（zombie+skeleton+spider） | 20 | 684 |
| **合并** | **80** | **2818** |

训练：

- BC 冷启动 200 epoch（合并 demos，loss 0.043）；
- PPO 4 env（四个场景 bridge），2,048 步；
- task outcome，target credit 0.10，无 oracle 主奖励；
- 每场景 50 个种子（60000–60049）。

## 50 种子结果

| 场景 | wins | target acc | targetMasked | 被拒友伤 | selfHP |
|---|---:|---:|---:|---:|---:|
| 1v2 zombie | 47/50（**94%**） | **99.70%** | 2 | 0 | 8.78 |
| 1v2 mixed | 44/50（**88%**） | **96.13%** | 7 | 0 | 16.94 |
| 2v2 mixed | **50/50（100%）** | **98.23%** | 16 | 268 | 16.10 |
| 2v3 mixed | 47/50（**94%**） | **77.42%** | 27 | 74 | 18.44 |

## 和“混合 PPO 无 BC”对比

| 场景 | 4k 混合 PPO wins | BC+PPO wins | 4k target | BC+PPO target |
|---|---:|---:|---:|---:|
| 1v2 zombie | 86% | **94%** | 87.13% | **99.70%** |
| 1v2 mixed | 78% | **88%** | 81.96% | **96.13%** |
| 2v2 mixed | 100% | 100% | 91.56% | **98.23%** |
| 2v3 mixed | 82% | **94%** | 65.15% | **77.42%** |

## 结论

1. **按场景 BC 冷启动是有效解**：所有场景 wins 不降或提升；target 提升 6.7–14.2 个点。
2. **2v3 从 82%→94%**，target 65.2→77.4；但 77.4 仍是四场景最低，2v3 目标排序还没完全解决。
3. **2v2 100%**，target 98.2；但友伤尝试 268（5.36/局）仍然很高，硬 gate 在挡。
4. **1v2 zombie 94%、target 99.7**，但 selfHP 8.78 很低；打得很伤。
5. BC 只用了 2,818 个样本、PPO 只有 2,048 步；这个结果已经说明“场景化 demos”比继续堆混合 PPO 更有效。

## 下一步

1. **2v3 课程**：先用 HP 20/20/20 三目标教选目标，再改 8/14/20；观察 target 是否能上 90%。
2. **压 targetMasked/友伤尝试**：2v2 的 268 次尝试要单独分析；加 masked 步 penalty 或更强 ally 槽负奖励。
3. **更长 PPO**：2,048→4,096/8,192，但先保持每场景 50 种子，不要只看总平均。
4. **动态随机化**：bridge reset 接受 `targets/types/healths/positions`，每 episode 抽场景；当前仍是 4 个固定 bridge。
5. **队友**：脚本主动队友只是 baseline；真正 2v3 协作需要学习队友/self-play。

## 产物

- demos：`rl/runs/target-a-bc-mixed/`（四个场景 + 合并 `demos.npz`）
- 策略：`rl/runs/target-a-bc-mixed-ppo/`（`policy.zip`、`eval-25-*`、`eval-50b-*`）
- 服务端/场景池已关闭。
