# A：去掉 oracle reward 的纯任务奖励 PPO（2026-11-09）

## 目的

验证一个原则：**oracle 不是最优目标，不应把“选 oracle”或“命中 oracle”当 PPO 的奖励**。PPO 只应优化战斗结果——伤害、承伤、击杀、存活、友伤；target 选择让策略自己学。

本轮把 `choice_bonus` 设为 **0.0**：

- 不奖励选中 oracle 目标；
- 不奖励命中/击杀 oracle 目标；
- 保留安全约束：`targetMasked` 惩罚 1.0、友伤尝试惩罚 1.0（bridge 另有 -0.5）；
- BC 冷启动仍用 oracle 示范（200 epochs），之后 PPO **768 步**；
- 20 独立种子评估。

> 注：这不是“绝对纯 outcome”，因为仍保留了安全惩罚和 bridge 的少量距离 shaping；但 targeting 相关的 oracle reward 已全部移除。

## 结果

| 指标 | A BC | A PPO tuned（choice 0.15） | A PPO task-only（choice 0） |
|---|---:|---:|---:|
| wins | 15/20 | 18/20 | **18/20** |
| target acc（仅诊断） | **99.77%** | 99.15% | 96.59% |
| targetMasked | 2 | 4 | **9** |
| 被拒友伤尝试 | 14 | **19** | 36 |
| mean steps | 44.05 | 42.05 | 40.85 |
| selfHP mean | 12.75 | **14.4** | 9.9 |

- **wins 没有提升**：18/20，与 tuned 相同；纯任务奖励没有让它赢得更多。
- **target acc 下降**：99.15% → 96.59%，说明策略不再模仿 oracle，开始按自己的伤害/击杀收益选目标。
- **targetMasked 和友伤尝试上升**：4→9、19→36；更激进/更近的目标选择，更多选到队友槽、更多挥砍锥里有队友（全部被硬约束拒绝）。
- **selfHP 下降**：14.4→9.9；赢是赢，但承伤更差。

## 解读

1. **“oracle reward 不该进 PPO”这个原则是对的**：去掉后策略仍在 18/20，说明赢不靠“对齐 oracle”。
2. **但纯任务奖励在 768 步里没有自己学出更好的 target**：target acc 下降、友伤尝试上升、selfHP 下降，说明它学到的是“更激进的近身打法”，不是“更优的目标选择”。
3. 这是**信用分配/探索**问题，不是“必须加 oracle reward”：
   - 目标选择对伤害/击杀的贡献被 delay、被移动/攻击/承伤混合；
   - 768 步、单环境、2 目标，样本不足以区分“打 A 还是 B 更好”；
   - 安全惩罚虽然拦住了真实友伤，但没教它“提前不要朝队友挥”。
4. **oracle 的正确位置**：BC 冷启动 + 诊断；PPO 主奖励保持任务 outcome。若用 choice bonus 做 curriculum，应 anneal 到 0，最终以任务奖励为准。

## 下一步（继续 A）

1. **任务奖励补齐**（target-agnostic）：
   - 全灭奖励（clear all）+；
   - 队友实际伤害/倒地惩罚（若开启友伤）；
   - 击杀/伤害按目标 HP 归一，避免“抢残血”偏差；
   - 超时/无效攻击已有惩罚。
2. **提高信用分配**：并行环境 / 更长训练 / 每 512 步 eval；不要用 target acc 选模。
3. **target 评估**：target acc 只做诊断；主指标 wins、selfHP、友伤、TTK/集火。
4. 如果任务奖励下 target 仍不收敛，再考虑：
   - 学习 target value/critic（Q(s,target)），而不是手写 oracle；
   - 反事实 rollout 生成 target 标签（昂贵但更接近“最优”）。
5. B 保持长期目标，不占主线。

## 产物

- `rl/runs/target-a-taskreward/{policy.zip,eval.json,checkpoints/}`
- 对照：`rl/runs/target-a-ppo-tuned2/`、`rl/runs/target-a-ppo/`、`rl/runs/target-a-bc/`
- 服务端/桥已关闭。
