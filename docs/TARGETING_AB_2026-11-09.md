# 多v多目标选择 A/B 实验记录（2026-11-09）

## 这次补了什么

### 队友 / team 语义
- `tools/multi-mob-bridge.mjs` 现在会额外连接一个被动队友 bot（默认 `MultiMobAlly`），实体带 `isAlly: true`；`entitiesFor` 只暴露 **tracked targets + ally**，不会再把旧局的僵尸/路人当成目标槽。
- 目标槽带 `threat`（4 格内 hostile/player = 1），队友槽 `threat=0`。
- `multi_entity.target_mask` 已排除 `isAlly`；`multi_mob_env.step` 再做一层 sanitize：如果策略/调用方选了队友或死目标，target 置 0 并标记 `targetMasked`，不会把 ally 传给 bridge。

### 友伤硬约束
- `combat-rules.checkAttack` 新增：
  - `targetIsAlly` → `ally_target`
  - `allyInCone` → `ally_in_cone`（队友 3.2 格内、正前 60° 锥）
- multi-mob bridge 的攻击路径会传这两个参数；被拒绝的友伤尝试计入 `allyAttackAttempts`，reward `-0.5/次`。
- 目标选择被 mask 后仍允许移动/举盾/跳跃，不会整步 no-op。

### A/B 动作模式
- `TargetLockEnv`：8 头，`target + forward + strafe + attack + shield + jump + sprint + use`；yaw/pitch 固定中性，bridge `assist='full'` 每步 `lookAt(选中目标)`。
- `MicroLockEnv`：10 头完整动作；bridge `assist='micro'`，只有目标已在 **20° 锥** 内才 `lookAt` 补正，否则由策略 yaw/pitch 头转向。
- bridge 仍支持 `assist='none'` 做纯朝向对照。

### 工具
- `multi_mob_oracle.py`：规则 oracle（低 HP + 在射程 + 威胁 + 距离），供脚本化 A/B 和后续 BC 教师使用。
- `eval_multi_mob_modes.py`：跑脚本化 oracle，并做 **bad-probe**：强制选择队友槽，验证 mask/legality。
- 测试：RL **118 passed**；JS combat/action **7 passed**。

## 实验设置

- 1v2 僵尸 + 1 个被动队友 bot；`K=2`，`MM_MAX_STEPS=100`，固定竞技场。
- 脚本化 oracle 选择最优敌人；A 用全自动锁定，B 用方向头 + 20° 微锁。
- 5 个独立种子（pilot）；不是训练策略，oracle 选目标按构造就是最优，所以本轮**不测“学没学会选目标”**，只测执行/接口/友伤约束。

## 结果

| 指标 | A：目标头 + 全自动锁定 | B：目标头 + 方向头 + 微锁 |
|---|---:|---:|
| wins | **3/5** | **0/5** |
| 平均步数 | 51.8 | 79.4 |
| selfHP mean | 4.2 | 9.0 |
| 友伤尝试（ally_target/ally_in_cone 被拒） | **0** | **4** |
| targetMasked 次数 | 0 | 0 |
| bad-probe（强制选队友） | `targetMasked=true`, `target_missing`, allyDamage 0 | 同上 |

- A 能完成 3/5 击杀；目标头选人 + `lookAt` 全锁定，攻击链路可用。
- B 在同样 oracle 下 0/5；方向头 + 20° 微锁的转向/对齐明显更难，且 4 次攻击被 `ally_in_cone` 拒绝（友伤约束确实在工作）。
- 两个模式的 bad-probe 都被 mask 成 `target_missing`，没有实际队友伤害；**友伤硬约束可用**。
- 注意：`ally health loss` 在原始 JSON 里包含僵尸打队友的伤害（A 110 / B 164），**不是 bot 友伤**；bot 友伤看 `allyAttackAttempts`。

## 结论（pilot）

1. **A 更适合先做**：把“选谁”从“怎么对准”里拆出来，执行链路已跑通；后续可把 A 的 target 头接到 B 的方向/微锁上。
2. **B 不是“再加一点微锁”就能等价**：方向头 + 微锁在 oracle 下仍 0/5，和 1v1 的 Stage21/anneal 结论一致——朝向是独立难点。
3. **友伤必须靠硬约束**：target mask + `ally_target`/`ally_in_cone` 两层都能挡住；不能指望 RL 自己学会不打队友。
4. 5 局只是 pilot，不能作为最终学习可行性结论；下一步要用 BC/PPO 训练 target 头，并用 20 种子评估“选目标准确率 + 友伤 0”。

## 产物

- `rl/runs/ab-a-k2.json`（A）
- `rl/runs/ab-b-k2.json`（B）
- 代码：`tools/multi-mob-bridge.mjs`、`tools/combat-rules.mjs`、`rl/src/mc_rl/multi_mob_env.py`、`multi_mob_modes.py`、`multi_mob_oracle.py`、`eval_multi_mob_modes.py`
- 服务端/桥已关闭（25567/25576/8912 均无监听）。
