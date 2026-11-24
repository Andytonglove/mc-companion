# NvN 通用打斗模型 · 执行 TODO（2026-11-19）

> 目标：让同一个通用打斗 policy 在 Minecraft 场景下支持 NvN，对手可以是不同装备玩家、怪物、混编队伍。
>
> 本文是接下来执行的唯一 TODO 清单。每完成一项，更新本文件的状态和结果，不另开平行清单。

---

## 0. 当前成功方案（优先复现）

B1 = v2 通用 actor + A2 独立 zero-init adapter BC 冷启动。

- 复现文档：`docs/NVN_B1_REPRODUCTION_2026-11-21.md`
- 复现脚本：`scripts/reproduce_b1.sh`
- 权重：`rl/runs/nvn-general-pointer/obs-v2/dual-bc/adapter/policy.pt`
- 结果：2v2 45/50（90%）、3v3 48/50（96%）、4v4 50/50（100%）

---

## 1. 当前基线（不要回退）

### 模型

```text
RecurrentEntityPointerPolicy
obs v2: 717 = 7 + 7*(23 slot + 58 archetype + 12 equipment + 8 special) + 3
权重: rl/runs/nvn-general-pointer/obs-v2/1v2-ft/policy.pt
```

### 50 种子 / 筛查结果

| 配置 | 结果 | 备注 |
|---|---:|---|
| 1v1 | 18/20 | v2 |
| 1v2 B12 | 41/50（82%） | v2 |
| 2v2 | 31/50（62%） | v2，当前最弱 |
| 2v3 B12 | 18/20 | v2 |
| 3v3 B12 | 50/50 | v2 |
| 4v4 B12 | 20/20 | v2 |
| 1v2 hard leather | 20/20 | v2 |

### 已证伪/不可用

- hard-only 微调：1v2 hard 100%，但 2v2 从 80% 掉到 50%。
- 2v2-only PPO：2v2 从 62% 掉到 45%。
- PFSP 长跑 2048 步：standard 从 92% 掉到 30%。
- 双 learner 朴素共享 policy：2v2 6/20；双 PPO 512 步 0/10。
- 仅加队友意图字段：2v2 仍是 62%。

### 当前结论

```text
v2 单 policy 是当前唯一可用通用基线。
2v2 是瓶颈，原因不是“训练不够”，而是缺 centralized critic / 信用分配 / 协同机制。
```

---

## 1. 执行原则（所有任务适用）

1. **50 种子才算结论**；10–20 局只用于筛查。
2. 每个实验必须记录：
   - 配置；
   - 种子范围；
   - 胜率；
   - 是否替换基线；
   - 失败原因。
3. 不能只报提升项；**回归必须同时报**。
4. 旧 v1（577）与 v2（717）不能直接比较。
5. hard 配置先测 teacher；teacher 0/10 的配置不作为训练目标。
6. 训练/评估一次只用一个 server + 一个 bridge，避免 RCON 并发。
7. 每完成一项：测试通过、提交、更新本文件状态。

---

## 2. P0：MAPPO 2v2（最高优先）

### 目标

用 MAPPO 替代当前“共享 actor + 平均 value”的 dual PPO，先把 2v2 做到 **≥70%（50 种子）**，同时 1v2 不低于 **75%**。

### P0-1 队伍级终止条件

**问题**：当前 `NvnTargetEnv` 在 A1 死亡时结束 episode，A2 无法继续，A1 也拿不到后续信用。

**改动**：

- [ ] bridge 增加 `teamTermination` 选项；
- [ ] 开启时：
  - A 队全灭 → done；
  - B 队全灭 → done；
  - timeout → done；
  - **A1 单独死亡不等于 done**；
- [ ] `NvnDualEnv` 默认开启；
- [ ] A1 死亡后不再发送 A1 动作，或用 no-op/mask；
- [ ] 测试：A1 死亡后 A2 仍能继续，直到 A 队全灭。

**验收**：

```text
2v2 手动 smoke：A1 死后 episode 不结束；
A 队全灭 / B 队全灭 / timeout 才结束。
```

### P0-2 Centralized critic

**新增**：`rl/src/mc_rl/mappo.py` 或 `train_mappo_dual.py`

- [ ] `CentralizedCritic`：
  ```text
  input = concat(o1, o2, alive1, alive2, team_stats)
  output = V_team
  ```
- [ ] team_stats：
  - A 队总血；
  - B 队总血；
  - A/B 存活人数；
  - 时间步。
- [ ] value normalization（running mean/std）；
- [ ] critic 只在训练时使用，评估不需要。

**验收**：

```text
V_team shape = (B, 1)；
2v2 smoke 不报 shape/NaN。
```

### P0-3 Agent identity（不是 role label）

- [ ] 给 actor 加 identity embedding：
  ```text
  A1 -> [1, 0]
  A2 -> [0, 1]
  ```
- [ ] `embedding = embedding + identity_proj(identity)`；
- [ ] **不要**输入 `primary/support` 这类人工角色；
- [ ] 角色由策略自己学。

**验收**：

```text
同一 policy，identity 不同，输出可以不同；
去掉 identity 的对照组结果记录。
```

### P0-4 MAPPO trainer

- [ ] `rl/src/mc_rl/train_mappo_dual.py`
- [ ] 共享 actor + centralized critic；
- [ ] team reward；
- [ ] GAE(λ=0.95)；
- [ ] PPO clip 0.2；
- [ ] per-agent actor loss，再求和/平均；
- [ ] actor loss 只对 alive agent 计算；
- [ ] entropy 0.01；
- [ ] 初始 lr 1e-5，epochs 5，minibatch 256；
- [ ] 先 5000 步，再按曲线调整。

**验收**：

```text
2v2 smoke 500 步不崩；
保存 policy.pt + critic.pt；
训练日志含 actor_loss / critic_loss / entropy / value。
```

### P0-5 2v2 评估

- [ ] 2v2 50 种子（独立种子块）；
- [ ] 1v2 50 种子（回归）；
- [ ] 3v3 20 种子（回归）。

**P0 通过条件**：

```text
2v2 ≥70%（目标）
2v2 ≥62%（最低非劣）
1v2 ≥75%
3v3 ≥90%
无 NaN / 无 RCON timeout 导致的假失败
```

如果 2v2 <62%：不替换基线，记录失败并进入 P1。

---

## 3. P1：MA-POCA 死后信用

### 目标

在 MAPPO 基础上，让 A1/A2 死亡后仍能获得团队信用，提升 2v2 和后续 3v3/4v4。

### P1-1 Posthumous token

- [ ] 每个 agent 维护：
  ```text
  last_obs
  last_hidden
  alive
  ```
- [ ] 死亡后：
  - actor 不再输出动作；
  - centralized critic 使用 `last_obs` 或 learned posthumous embedding；
  - 不能直接用全零。
- [ ] 增加 `alive_mask` 给 critic。

### P1-2 GAE / actor loss

- [ ] 死前动作仍参与 GAE；
- [ ] 死后动作不计 actor loss；
- [ ] 团队 reward 持续到 episode 结束；
- [ ] A1 死亡后 A2 继续，A1 的 past action 通过 team return 获得信用。

### P1-3 评估

- [ ] 2v2 50 种子；
- [ ] 1v2 50 种子；
- [ ] 3v3 20 种子。

**P1 通过条件**：

```text
2v2 ≥70%
1v2 ≥75%
3v3 ≥90%
```

如果没有提升：记录“MA-POCA 在当前 2v2 规模无明显收益”，不要强行替换。

---

## 4. P2：角色自涌现（不硬编码）

> 只有在 P0/P1 稳定后才做。

### P2-1 Latent role

- [ ] 每个 episode 为每个 agent 采样 `z_i ~ Categorical(K)`，K=2；
- [ ] actor 输入 `obs + identity + z`；
- [ ] 不指定 z 的含义；
- [ ] 记录不同 z 的行为分布。

### P2-2 对称性破缺 / 防塌缩

- [ ] diversity regularization：不同 z 的动作分布要有差异；
- [ ] 或角色交换增强：随机交换 A1/A2 出生位置/identity；
- [ ] 监控：
  - target overlap；
  - distance distribution；
  - shield/attack ratio；
  - damage taken/dealt。

### P2-3 角色评估

- [ ] 2v2 50 种子；
- [ ] 与 MAPPO 基线对比；
- [ ] 如果角色分化但胜率不升，记录“分化 ≠ 更强”。

**P2 通过条件**：

```text
2v2 ≥75%（目标）
或 2v2 不降且角色指标明显分化
```

---

## 5. P3：对手/装备/怪物池

> 先让 2v2 稳定，再扩分布。

### P3-1 装备池

- [ ] 玩家武器档位：none / wood / stone / iron / diamond；
- [ ] 护甲档位：none / leather / iron / diamond；
- [ ] 盾 / 弓 / 药水；
- [ ] 每 episode 随机 loadout；
- [ ] held-out 装备组合评估。

### P3-2 怪物接入

- [ ] bridge 支持 mob：zombie / skeleton / creeper / spider；
- [ ] mob 的 `kind` 进入 archetype；
- [ ] special 字段真实填充：
  - creeper fuse；
  - skeleton bow drawn；
  - projectile nearby；
  - potion effect。
- [ ] 1v1 mob → 1v2 mixed → 2v2 mixed。

### P3-3 PFSP（修正版）

- [ ] 只用 teacher 可赢的 hard 配置；
- [ ] `--pfsp-floor 0.15`；
- [ ] `--standard-warmup-steps 256`；
- [ ] `eval-every` + best checkpoint + early stop；
- [ ] 禁止固定 2048 长跑直接当结果。

**P3 通过条件**：

```text
装备 held-out ≥50%
1v1 mob ≥60%
mixed 2v2 ≥50%
standard 2v2 不低于 62%
```

---

## 6. P4：评估矩阵

- [ ] 1v1 / 1v2 / 2v2 / 2v3 / 3v3 / 4v4，各 50 种子；
- [ ] hard B（teacher 可赢档）；
- [ ] held-out 装备；
- [ ] mob / mixed；
- [ ] 独立种子块：训练种子与评估种子不重叠；
- [ ] 结果写入 `docs/NVN_RESULTS_<date>.md`。

**P4 通过条件**：

```text
所有主配置 ≥ gate；
2v2 ≥70%；
无“只报最好配置”的结论。
```

---

## 7. P5：真实 1.21.6 专服验收

> 仅在 code + tests 通过后询问用户；不提前征询 EULA。

- [ ] 用户确认接受 Minecraft EULA；
- [ ] 启动本地 1.21.6 专服；
- [ ] 真实 server 跑 1v1/2v2/3v3；
- [ ] 记录延迟、tick、死亡/复活差异；
- [ ] 结果与本地训练服分开报告。

---

## 8. 执行顺序

```text
P0-1 队伍终止
P0-2 centralized critic
P0-3 identity
P0-4 MAPPO trainer
P0-5 2v2/1v2 50 种子
  ↓ 通过
P1-1 posthumous token
P1-2 GAE/actor mask
P1-3 50 种子
  ↓ 通过
P2 角色自涌现
  ↓
P3 装备/怪物/PFSP
  ↓
P4 全矩阵
  ↓
P5 真实专服
```

---

## 9. 每项完成后的记录模板

```text
### <task id> <title>
状态: done / failed / blocked
提交: <sha>
配置: ...
种子: ...
结果: ...
回归: ...
结论: ...
下一步: ...
```

---

## 10. 不要做

- 不要 hard-only 微调后直接替换基线。
- 不要 2v2-only PPO 后直接替换基线。
- 不要用 10–20 局当最终结论。
- 不要给 A1/A2 硬编码 primary/support 标签。
- 不要用 teacher 0/10 的 hard 配置训练。
- 不要在没有 centralized critic 的情况下继续调 dual PPO。
- 不要把 v1/v2 数字混在一起。

---

## P0 执行记录（2026-11-20）

### 状态

| 任务 | 状态 |
|---|---|
| P0-1 队伍级终止 | done |
| P0-2 Centralized critic | done |
| P0-3 Agent identity（zero-init） | done |
| P0-4 MAPPO trainer | done |
| P0-5 2v2 50 种子 | **failed（B1 adapter 修正后 45/50）** |

### 实现

- bridge `teamTermination`：
  - A1 死亡不结束；
  - A 队全灭 / B 队全灭 / timeout 才结束；
  - A1 死后不再发送动作。
- `NvnDualEnv` 默认 `teamTermination=True`；
- `CentralizedCritic(o1,o2,team_stats)`；
- `RecurrentEntityPointerPolicy(identity_size=2)`：
  - A1 `[1,0]`，A2 `[0,1]`；
  - identity projection **zero-init**，初始不破坏旧 policy；
- `train_mappo_dual.py`。

### 结果

| 实验 | 2v2 |
|---|---:|
| MAPPO 512（identity 随机初始化） | 2/10 |
| MAPPO 2048（identity 随机初始化） | 4/20 |
| MAPPO 512（identity zero-init） | 7/20 |
| MAPPO 2048（identity zero-init，lr 3e-5） | **7/20（35%）** |

### 判定

```text
P0 未通过：2v2 35%，低于基线 62%。
```

### 卡点

1. MAPPO 没有把双 learner 拉到基线以上；
2. 延长训练 512→2048 没有提升（7/20 不变）；
3. identity 修正只把 2–4/20 提到 7/20，仍远低于 62%；
4. 说明问题不只是“缺 centralized critic”，而是：
   - 共享 actor 的 A1/A2 行为仍然同质；
   - 2v2 需要协同动作/角色分化；
   - 当前 team reward 不足以教会分工；
   - 可能还缺 BC/DAgger 冷启动或协同 reward。

### 当前决定

```text
不替换 v2 基线（1v2 82%，2v2 62%）。
P0 标记 failed，暂停继续堆 MAPPO 步数。
下一步需要先解决“双 actor 协同/分工”问题，而不是继续调 PPO 超参。
```

### 可选下一步（需要选择）

A. 先做协同 reward（集火/分担/救援），再跑 MAPPO；
B. 先做 A2 的 BC/DAgger 冷启动，再做 MAPPO；
C. 先做 latent role / role selector，让双 actor 分化；
D. 回退到“脚本 A2”路线，先扩装备/怪物池。

---

## P0-A 协同 reward 执行记录（2026-11-20）

### 实现

- `nvn-rules.cooperationReward`：
  - focus fire：A1/A2 同目标且造成伤害 +0.4；
  - peel：A2 血量 <8 且 A1 打的是正在打 A2 的敌人 +0.3；
  - rescue：A1 血量 <8 且 A2 打的是正在打 A1 的敌人 +0.2。
- bridge `cooperationReward` reset 选项；
- `NvnDualEnv` 默认开启；
- 奖励进入 `teamReward`，同时写入 info。

### 结果

| 实验 | 2v2 |
|---|---:|
| MAPPO 2k，无协同 reward | 7/20（35%） |
| MAPPO 2k，有协同 reward | **7/20（35%）** |

### 判定

```text
A 未通过：协同 reward 没有提升 2v2。
```

### 结论

1. 协同 reward 已真实进入训练（reward_sum 有变化）；
2. 但胜率完全不变（7/20）；
3. 说明问题不是“奖励里缺集火/救援”这么简单；
4. 更可能：
   - 双 actor 初始化同质，策略没有分化；
   - 协同事件太稀疏，0.2–0.4 的 shaping 被主奖励淹没；
   - 没有 BC/DAgger 先验，探索不到协同行为；
   - 2v2 需要角色/动作分工，而不只是 reward。
5. 不继续堆 reward shaping。

### 下一步

建议转到 **B：A2 BC/DAgger 冷启动**，再跑 MAPPO。
如果 B 也失败，再考虑 C latent role 或 D 回退脚本 A2。

---

## P0-B BC/DAgger 冷启动执行记录（2026-11-20）

### 实现

- `collect_dual_bc.py`：
  - A1/A2 都由脚本教师驱动；
  - 采集 100 局，2909 个双 agent 样本；
- `train_dual_bc.py`：
  - 共享 actor + identity（A1/A2）；
  - BC 3 epochs，target acc 95.2%；
- `eval_dual_2v2.py`：支持 identity。

### 结果

| 配置 | 结果 |
|---|---:|
| 2v2 dual BC 20 局 | **19/20（95%）** |
| 2v2 dual BC 50 局 | **50/50（100%）** |
| 1v2 单 A1（BC 权重） | **3/20（15%）** |

### 判定

```text
B 部分成功，但不可用：2v2 100%，1v2 崩到 15%。
```

### 结论

1. 双脚本教师数据可以让双 learner 在 2v2 达到 100%；
2. 但共享 actor 在 BC 后把 A1 的 1v2 能力打崩（82% → 15%）；
3. 这是**灾难性遗忘/过拟合 2v2 教师分布**；
4. BC target acc 95% 不代表动作质量；A1 的 1v2 行为需要单独保真；
5. 不能替换 v2 基线。

### 下一步

B 需要修正才能用：

1. BC 数据分身份统计，A1 必须保留 1v2 teacher 数据；
2. A2 单独 adapter/heads，避免改坏 A1；
3. BC 后先做 1v2 + 2v2 双 gate，再 MAPPO；
4. 或者回退 C（latent role）/D（脚本 A2 扩池）。

当前仍以 v2 基线为准：

```text
1v2 82%
2v2 62%
```

---

## P0-B1 A2 adapter 修正（2026-11-20）

### 修正

- `RecurrentEntityPointerPolicy(a2_adapter=True)`：
  - A2 专属 zero-init residual adapter；
  - A1 路径完全不变；
- `train_dual_bc.py --a2-adapter-only`：
  - 只训练 `a2_adapter`，冻结共享 actor；
  - 只使用 A2 教师样本。

### 结果

| 配置 | 结果 |
|---|---:|
| A2 adapter BC target acc | 66.2% |
| 2v2 dual 20 局 | **19/20（95%）** |
| 2v2 dual 50 局 | **45/50（90%）** |
| 1v2 单 A1 20 局 | **17/20（85%）** |

### 判定

```text
B1 成功：2v2 90%，1v2 85%，不再灾难性遗忘。
```

### 说明

- 2v2 从基线 62% 提升到 90%（50 种子）；
- 1v2 保持 85%（20 种子），接近基线 82%；
- A2 通过独立 adapter 学脚本教师行为，A1 共享权重未被破坏；
- 这不是“完全自涌现角色”，而是 A2 适配器冷启动；
- 下一步：
  1. 1v2 50 种子复核；
  2. 3v3/4v4 回归；
  3. 用这个 adapter 权重跑 MAPPO 微调，再测 50 种子。

---

## B1 后续验证（2026-11-21）

### 回归

| 配置 | 结果 |
|---|---:|
| 2v2 dual BC adapter（50 种子） | **45/50（90%）** |
| 1v2 adapter（seed997，25 局） | **12/25（48%）** |
| 1v2 基线同 seed（25 局） | **13/25（52%）** |
| 3v3 adapter（20 局） | **19/20（95%）** |
| 4v4 adapter（20 局） | **20/20（100%）** |

### 1v2 说明

- 之前 1v2 17/20（85%）是好种子块；
- 同一 seed997 下：
  - adapter 12/25；
  - 原 v2 基线 13/25；
- 两者基本一致 → **adapter 没有破坏 A1 的 1v2 能力**；
- 1v2 本身存在明显种子方差（48%–85%），不能只报 85%。

### MAPPO adapter 微调

从 B1 adapter 初始化，1024 步，lr 1e-5：

| 配置 | 20 局 |
|---|---:|
| MAPPO adapter | **17/20（85%）** |
| BC adapter 原版 | **19/20（95%）** |

结论：

```text
MAPPO 微调没有超过 BC adapter；当前 2v2 最佳仍是 B1 BC adapter 90%（50 种子）。
```

### 当前最佳

- 2v2：B1 BC adapter 45/50（90%）
- 3v3：adapter 19/20（95%）
- 4v4：adapter 20/20（100%）
- 1v2：与 v2 基线同 seed 基本一致，但方差大

### 下一步

1. 1v2 50 种子多 seed block 复核；
2. 3v3/4v4 50 种子；
3. 不再用 MAPPO 直接微调 adapter；
4. 转 C（latent role）或 D（脚本 A2 扩装备/怪物池）。

---

## B1 50 种子矩阵（2026-11-21）

| 配置 | 结果 |
|---|---:|
| 2v2 adapter | **45/50（90%）** |
| 3v3 adapter | **48/50（96%）** |
| 4v4 adapter | **50/50（100%）** |
| 1v2 adapter（多 block） | 46/70（66%） |
| 1v2 基线同 seed（seed997） | 13/25 vs adapter 12/25 |

结论：

1. 2v2 90% 稳定；
2. 3v3 96%、4v4 100%；
3. 1v2 方差大（48–85%），adapter 与基线同 seed 基本一致；
4. B1 adapter 是当前最佳通用权重；
5. 2v2 leather 评估在长跑中 RCON 卡住，未完成，不报结果。

### 下一步

- C：latent role（让 A2 adapter 不再依赖硬编码角色）；
- D：脚本 A2 + 装备/怪物池（更直接推进“通用对手”目标）。


---

## P1 装备矩阵（2026-11-21）

```text
B1 2v2：none 10/10，leather 10/10，iron 0/10
teacher 1v2 iron：0/10 -> iron 场景不合法
结论：不在 iron/diamond 上微调；先接 mob
文档：docs/NVN_GEAR_MATRIX_2026-11-21.md
```


---

## P2 mob 零样本迁移（2026-11-21）

```text
B1 717 policy + multi-mob bridge：
zombie 9/10，skeleton 9/10，creeper 5/10（NoAI，不代表爆炸）
结论：zombie/skeleton 可零样本迁移；creeper 需 AI/爆炸逻辑
文档：docs/NVN_MOB_TRANSFER_2026-11-21.md
```


### mob AI 更新（2026-11-21）

```text
zombie 10/10、skeleton 10/10、creeper 8/10（AI，10局）
multi-mob 1v2 初始化阻塞：target 1 entity id missing (entities=3)
下一步：修多目标 spawn 映射，再做 1v2 mixed
```


### 1v2 mob mixed（2026-11-21）

```text
修复 multi-mob 多目标 NoGravity；1v2 2zombie 8/10、zombie+skeleton 8/10（10局）
下一步：50种子；player+mob；2v2 mixed
```


### 1v2 mixed 50 种子（2026-11-21）

```text
zombie+skeleton AI 42/50（84%）
下一步：2 zombie 50种子；player+mob 需 NvN bridge 扩展
```


### mob 矩阵完成（2026-11-22）

```text
1v1 AI：zombie 10/10、skeleton 10/10、creeper 8/10
1v2 AI 50：2 zombie 46/50（92%）；zombie+skeleton 42/50（84%）
下一步：NvN bridge 支持 mob，做 player+mob / 2v2 mixed
```


### player+mob（2026-11-22）

```text
MM_ALLY_ENEMY=1：1 player+zombie 8/10、1 player+skeleton 10/10（10局）
下一步：50种子；双玩家+mob；2v2 mixed
```


### player+zombie 50（2026-11-22）

```text
8/10 + 17/20 + 18/20 = 43/50（86%）
player+skeleton 10/10（未50）
bridge约20局需重启；下一步双玩家+mob/2v2 mixed
```


### player+mob 50（2026-11-22）

```text
player+zombie 43/50（86%）；player+skeleton 49/50（98%）
player+2 zombie 10/10（10局）
下一步：双玩家+mob；2v2 mixed（需NvN bridge多learner+mob）
```


### 2 players + mob（2026-11-22）

```text
MM_ENEMY2=1；2 player+zombie 48/50（96%）；2 player+skeleton 10/10
仍是1 learner vs scripted enemies；下一步2v2/3v3多learner+mob
```


---

## MARL / league 诊断（2026-11-22）

```text
修复 MAPPO LSTM hidden bug 后：7/10 vs BC 10/10（同 seed）
原因：固定 scripted B（非 league）、bridge 只支持 A1/A2 learner、2048步太少、
      全参数更新会破坏 BC、team reward 信用粗、recurrent 截断近似
下一步：bridge 支持 B learner -> NvnLeagueEnv -> frozen opponent pool -> 50k
文档：docs/NVN_MARL_LEAGUE_ANALYSIS_2026-11-22.md
```


---

## League Phase 0（2026-11-22）

```text
bridge支持B1/B2 learner/obs/actions；NvnLeagueEnv；train_league_selfplay
smoke 256: 0/2；2048: 0/10（A/B同权重镜像，结果异常）
阻塞：B action/obs或side bias；先诊断镜像，再跑50k league
文档：docs/NVN_MARL_LEAGUE_ANALYSIS_2026-11-22.md
```


### League 镜像诊断（2026-11-22）

```text
根因：NvnLeagueEnv A1 用 obsA1/entitiesA1，bridge 实际是 obs/entities -> A1全零观测
修复后：1v1镜像6/4/0；2v2镜像8/0/2；league2k 6/0/4
league仍未提升；下一步交换出生侧、A1/A2独立policy、W/L/D评估、50k
```


### Side bias（2026-11-22）

```text
2v2镜像：A在-x 7/0/3；A在+x 0/9/1；随机侧20局7/9/4
结论：固定出生侧是主因；league必须--random-sides
下一步：随机侧重跑league 2k/50k；A1/A2独立policy；重审旧2v2/3v3/4v4
```


### League 2k random sides（2026-11-22）

```text
随机侧评估10局：4W/2L/4D；未训练20局7/9/4
losses 45%->20%，draws 20%->40%，wins约40%；样本小，不能下结论
下一步：50k one-sided league + 50局W/L/D/回合长度；A1/A2独立policy
```


### League 5k（2026-11-23）

```text
5k random sides 评估10局：1W/4L/5D
2k：4W/2L/4D；未训练：7/9/4
训练更久反而退化；draw/timeout无成本、只训A2、共享actor、只打当前快照
下一步：先修timeout/draw reward、A1/A2独立policy、opponent pool；2k趋势不正向不扩50k
```


### draw penalty（2026-11-23）

```text
--draw-penalty 2.0，2k：4W/5L/1D（无惩罚2k 4W/2L/4D）
draw 4->1，但 loss 2->5，没有转成 wins
结论：单纯惩罚 timeout 不够；下一步A1/A2独立policy + opponent pool + 伤害shaping
```


### Scripted opponent pool 1k（2026-11-24）

```text
--scripted-prob 0.3 + draw penalty + random sides：2W/3L/5D
无惩罚2k 4/2/4；draw penalty 2k 4/5/1
结论：对手多样化不是瓶颈；暂停league短跑，改A1/A2独立policy/counterfactual baseline，或转offline RL
```


### 方案A独立CTDE（2026-11-24）

```text
新增 train_mappo_independent（A1/A2独立actor+独立critic+per-agent GAE）
512 smoke 2/1/2；2k 0W/2L/8D
近似reward分解仍粗糙；A2残差可能鼓励少做少错
下一步：真正counterfactual/COMA、BC/KL约束、并行环境；2k不正向不扩50k
```


### 归因独立CTDE（2026-11-24）

```text
bridge per-action health snapshot -> dealtByBot
512 smoke 4/1/0；2k 3W/5L/2D（上一版0/2/8；初始7/9/4）
归因改善但仍低于初始；下一步KL-to-BC、4并行env、真COMA；2k不正向不扩50k
```


### KL-to-BC（2026-11-24）

```text
train_mappo_independent 新增 --kl-coef 0.1，冻结BC参考，对target+7 heads做KL
1k训练完成，a1/a2已存；bridge长跑后评估卡住，暂无有效胜率
下一步：评估前重启server+bridge，先5局smoke，再10/20局，对比无KL/KL
```


### KL-to-BC 1k（2026-11-24）

```text
5局3/1/1 + 10局4/6/0 = 15局7W/7L/1D
未训练20局7/9/4：胜场持平，loss 9->7，draw 4->1
首个不劣于初始且draw下降的league版本；样本小
下一步：50局；≥初始再扩5k/50k；否则保留B1
```


### 长评估污染（2026-11-24）

```text
KL 1k：前8局4W/0L/4D，后12局1W/11L/0D；长块5/11/4
判定bridge状态污染，不能当模型结果；15局7/7/1是有效短块
下一步：评估每5局重启bridge，10 block汇总50局，记录结束原因
```


### Block评估 + KL复测（2026-11-24）

```text
新增 eval_league_independent.py + eval_league_blocks.py（每5局重启bridge）
KL 1k两个block：2/3/0 + 0/4/1 = 10局2W/7L/1D，不优于B1
B1仍最佳；league暂停；若要继续转offline RL或大规摸并行
```
