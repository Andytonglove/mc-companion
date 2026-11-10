# A：5-seed 基线与 K=3（2026-11-09）

## 1. 5-seed 基线（同配置、同 50 评估种子）

配置：task outcome、target credit 0.10、无 normalization、单 env、2,048 步、BC 200 epochs。

| seed | wins | target acc | targetMasked | 被拒友伤 | selfHP |
|---:|---:|---:|---:|---:|---:|
| 42 | 46/50（92%） | 93.62% | 12 | 143 | 13.48 |
| 43 | 41/50（82%） | 98.50% | 16 | 91 | 12.44 |
| 44 | 45/50（90%） | 94.04% | 21 | 101 | 12.9 |
| 46 | **47/50（94%）** | 91.36% | 12 | 152 | 12.14 |
| 47 | 45/50（90%） | 92.95% | 16 | 108 | 13.98 |
| **5-seed 合计** | **224/250（89.6%）** | **94.07%** | 77 | 595 | 12.99 |

- 5-seed wins 范围 **82–94%**，均值 **89.6%**；单次训练不能代表配置。
- target acc 与 wins 不相关（seed43 98.5% 但 82%；seed46 91.4% 却 94%）。
- 被拒友伤仍然全部被硬约束拦住；seed46 友伤尝试 152 偏高。

> seed45（2 arena、2,048 总步）47/50、94%、targetMasked42，采样/步数与上面不一致，只作旁证，不纳入 5-seed 均值。

## 2. K=3 zero-shot

3 个目标 HP **8/14/20**，用 seed42 的 K=2 checkpoint 直接评估 25 种子：

| 指标 | K=2 基线（seed42 50 种子） | K=3 zero-shot（25 种子） |
|---|---:|---:|
| wins | 46/50（92%） | **4/25（16%）** |
| target acc | 93.62% | **35.41%** |
| targetMasked | 12 | 32 |
| 被拒友伤 | 143 | 60 |
| selfHP | 13.48 | 7.92 |
| mean steps | 43.38 | 73.8 |

K=3 直接崩：target 头基本不会选第三目标，target acc 35%，wins 16%。

## 3. K=3 2,048 步 PPO 微调

从 seed42 checkpoint 继续 2,048 步，仍 task outcome，3 目标：

| 指标 | K=3 zero-shot | K=3 +2k PPO |
|---|---:|---:|
| wins | 4/25（16%） | 5/15（33%） |
| target acc | 35.41% | 50.41% |
| targetMasked | 32 | 9 |
| 被拒友伤 | 60 | 17 |
| selfHP | 7.92 | 6.87 |

有改善，但仍远低于 K=2：target 50%、wins 33%、HP 6.87。2k PPO 不足以让 target 头从 2 目标迁移到 3 目标。

## 4. 结论

1. **K=2 的配置级胜率是 89.6%（82–94%），不是稳定的 94%。**
2. **K=3 不能靠 zero-shot；2k PPO 也只能部分恢复。**
3. 原因很直接：K=2 策略只见过 target 槽 0/1，K=3 的 target 2 是新动作；PPO 在短程内没有足够信号学会它。
4. 下一步应走 **K=3 BC/DAgger 冷启动**，而不是继续加 PPO 步数或调 reward。

## 5. 下一步计划

1. **收集 K=3 教师 demos**：3 目标（先用 HP 20/20/20 降低优先级干扰），20–30 局，oracle/teacher 选目标。
2. **BC 冷启动** K=3 target head（其余头沿用 K=2 初始化）。
3. **PPO 微调 4k**，task outcome，target credit 0.10，50 种子评估。
4. 若 K=3 稳定，再把 HP 改成 8/14/20，检验排序；最后加 focus-fire/过杀。
5. K=2 基线保留为 fallback；不要再用 20 种子或单 seed 选模。

## 产物

- `rl/runs/target-a-seed46/{eval-50.json,policy.zip}`
- `rl/runs/target-a-seed47/{eval-50.json,policy.zip}`
- `rl/runs/target-a-k3/{eval-25a.json}`
- `rl/runs/target-a-k3-finetune/{policy.zip,eval.json,checkpoints/}`
- 服务端/桥已关闭。
