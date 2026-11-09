# Assist anneal 微调记录（2026-11-09）

## 配置

- 起点：`rl/runs/curriculum-stage20-baseline/policy.zip`（Stage20，assist on，16/20）。
- 三段微调，每段 1,024 步，seed 42/43/44，RecurrentPPO 同超参（`n_steps=128`、`batch=64`、`n_epochs=4`、`lr=3e-4`、`ent_coef=0.02`）：
  1. **gate 90°**（Stage26）→ `runs/anneal-seg1-gate90`
  2. **gate 45°**（Stage23）→ `runs/anneal-seg2-gate45`
  3. **gate 0°**（Stage21）→ `runs/anneal-seg3-gate0`
- 每段训练时不跑 eval（`--eval-seeds 0`），最后统一在 **Stage21（assist off）** 用 20 个独立种子（421000–421019）评估。

## 每段训练曲线（首/末）

| 段 | gate | steps | wall_s | ep_rew（首→末） | ep_len（首→末） | approx_kl（末） | entropy（末） | value_loss（首→末） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| seg1 | 90° | 1024 | 273.0 | 15.27 → 14.44 | 31.9 → 30.9 | 0.00547 | -8.798 | 6.04 → 5.53 |
| seg2 | 45° | 1024 | 244.5 | 13.94 → 11.28 | 41.3 → 39.8 | 0.00114 | -8.828 | 4.23 → 7.78 |
| seg3 | 0° | 1024 | 215.4 | -19.62 → -6.49 | 93.5 → 82.2 | 0.00054 | -8.842 | 34.79 → 25.27 |

- gate 90°→45° 时 reward 从 14.4 掉到 11.3；gate 0° 时首块 -19.6、末块 -6.5，episode 拉长到 ~82 步。
- KL 很小（seg3 末 0.00054），说明 1k 步/段（8 个 PPO update）对策略分布的推动非常有限。

## 最终 assist-off 评估（Stage21，20 种子）

| 指标 | Stage21 零样本（anneal 前） | anneal 后 |
|---|---:|---:|
| wins（strict kill） | 0/20 | **0/20** |
| targetDead | 0/20 | 0/20 |
| invalid 局数 | 20/20 | **15/20** |
| invalid 次数/局 | 25.05 | **19.85**（总 397） |
| 平均步数 | 100.0 | 99.85 |
| selfHP mean | 10.4 | **12.7** |
| selfHP 0（死亡）局 | 0 | 1/20 |

结论：

- **1k 步/段的 anneal 仍然学不会瞄准**：0/20，target 基本满血（14.1/20），没有击杀。
- 只有轻微改善：非法攻击局 20→15、次数 25→20，selfHP 10.4→12.7；说明策略开始“少乱打一点”，但离学会对准还很远。
- gate 0 段的 reward 崩塌（-19.6 → -6.5）说明：一旦撤掉 autoaim，现有策略的进攻行为本身就不成立；不是“再微调一点”能解决的。
- 1k 步/段只有 8 个 PPO update，KL <0.006；这个预算不足以让 yaw/pitch 头从“从未有效学习”变成可用。

## 下一步建议（按性价比）

1. **BC/DAgger 教师**（优先）：`_combat_teacher_action` 已用统一 bins，能主动转身；采 20–40 局 → BC → DAgger → PPO（assist off）。这比继续 anneal 更直接，因为教师直接给 yaw/pitch 监督信号。
2. **更长 anneal**：若坚持 PPO，至少 4k–8k 步/段（90°→60°→30°→0°），并加 **yaw/pitch 合法性 mask**（只在 |yaw|<0.22 且 |pitch|<0.5 时允许 attack），减少 397 次无效攻击的噪声。
3. **1v1 不要用“粗转 + 扇形自动瞄准”替代学习瞄准**：1v1 只有一个目标，扇形最近敌人等价于 autoaim，不能证明 heading；该方案留给 1vK（target 头 + 粗转 + assist）更合适。

## 产物

- `rl/runs/anneal-seg1-gate90/{curve.json,policy.zip}`
- `rl/runs/anneal-seg2-gate45/{curve.json,policy.zip}`
- `rl/runs/anneal-seg3-gate0/{curve.json,policy.zip,eval-assist-off.json}`
- 起点与 Stage21 零样本：`rl/runs/curriculum-stage20-baseline/`
