# 多v多目标选择 A/B：BC 学习实验（2026-11-09）

## 设置

- Arena：1v2 僵尸 + 1 个被动队友；目标 HP **8 / 20**（低 HP 目标让“最优目标”非平凡）。
- 模式：
  - **A**：`TargetLockEnv`（8 头，target + 移动/攻击；bridge 全自动 `lookAt`）
  - **B**：`MicroLockEnv`（10 头，target + yaw/pitch；bridge 只在 20° 锥内微锁）
- 教师：`multi_mob_oracle`（低 HP + 射程 + threat + 距离）。
- BC：102 维 obs → 128×2 MLP → 各动作头；target 头 loss 权重 2.0，300 epochs。
- 评估：独立种子；A 20 局，B 10 局。

## BC 训练指标

| | A | B |
|---|---:|---:|
| 采集局数 | 20 | **5**（bridge 超时，未采满 20） |
| 样本数 | 907 | 442 |
| train/val | 730/177 | 344/98 |
| val target acc | **99.44%** | 95.92% |
| val 各头 acc | target .994 / forward .932 / 其余 1.0 | target .959 / forward .704 / strafe 1.0 / yaw .827 / pitch 1.0 / attack .816 |
| final val loss | 0.274 | 4.58（明显过拟合） |

## 独立评估

| 指标 | A（BC） | B（BC） |
|---|---:|---:|
| episodes | 20 | 10 |
| wins | **15/20** | **1/10** |
| target acc（vs oracle） | **99.77%**（853/855） | **80.49%**（619/769） |
| targetMasked（策略选到队友、被 env 置 0） | 2 | **11** |
| 被拒绝的友伤尝试 | 14（`ally_target`/`ally_in_cone`） | 8 |
| 平均步数 | 44.05 | 82.3 |
| selfHP mean | 12.75 | 5.3 |

## 解读

1. **A 的 target 头能学会“打最优敌人”**：val target acc 99.4%，独立 eval 99.8%；15/20 胜。选目标这件事在 A 的接口下是可学的。
2. **B 的目标选择也学到了一部分，但方向和攻击头明显更难**：target acc 80.5%，yaw 头 val acc 82.7%、attack 头 81.6%；1/10 胜，平均 82 步、selfHP 5.3。方向/对齐仍是 B 的瓶颈，和 1v1 的 Stage21/anneal 结论一致。
3. **友伤约束是 load-bearing**：A 有 14 次、B 有 8 次攻击尝试被 `ally_target`/`ally_in_cone` 拒绝；如果去掉硬约束，这些会变成真实友伤。target mask 另外挡住了 A 2 次、B 11 次“选到队友”的输出。
4. **B 的数据量是混淆项**：B 只采了 5 局（bridge keepalive 超时），A 有 20 局；B 的 80.5% 不能直接当成上限。但即使按样本量折算，B 的 yaw/attack 头也明显比 A 的 target 头难学。
5. A 的 15/20 仍不是“完整战斗能力”：selfHP 12.75，说明会被僵尸打；target 选对不等于走位/时机最优。

## 结论

- **先走 A**：target 头 + 全自动锁定已经能稳定学“打谁”，适合作为多v多目标选择的主干。
- **B 作为下一步的技能升级**：保留 A 的 target 头（可冻结），单独训练 yaw/attack/走位 + 20° 微锁；用 BC/DAgger，不要从零 PPO。
- **友伤**：target mask + `ally_target` + `ally_in_cone` 三层必须保留；BC 自己会选队友/朝队友挥砍，不能只靠奖励。

## 下一步

1. **A + PPO**：从 A 的 BC 权重出发，奖励里加“命中 oracle 目标”小加成，20 种子评估 target acc / wins / 友伤 0。
2. **B 补数据**：每次批量重启 bridge（keepalive 问题），采 20–40 局；冻结 A target 头，只训 yaw/attack/移动；再做 DAgger。
3. **2v2**：队伍语义、focus-fire、保护队友；target 头复用。
4. **目标函数**：当前 oracle 权重固定（低 HP/射程/threat/距离），后续加过杀、集火、队友仇恨。

## 产物

- A：`rl/runs/target-a-bc/{demos.npz,bc.pt,eval.json}`
- B：`rl/runs/target-b-bc/{demos.npz,bc.pt,eval.json}`
- 代码：`rl/src/mc_rl/multi_mob_bc.py`、`multi_mob_modes.py`、`multi_mob_oracle.py`、`tools/multi-mob-bridge.mjs`
- 服务端/桥已关闭。
