# mc-companion

Minecraft Java **1.21.6** 中文陪玩 Bot：Node/TypeScript 负责实时游戏控制、规则、
十三项确定性技能、唯一身体调度与 HTTP 桥；Python 负责常驻可靠协调、LLM 规划与可选
judge；另有完全隔离的任务化 RL：`mc-rl-v2`（打斗 `duel` + 寻路 `navigate`，
Gymnasium + SB3 PPO）与 NvN 通用打斗（entity attention + pointer + recurrent
BC/PPO/MAPPO/league，见下文）。

本仓库是依据 `AGENT_REPRODUCTION_SPEC.md`（1359 行规格）从空目录重建的实现。
规格是行为的权威来源；`docs/INTERFACES.md` 固定跨模块签名。

## 项目最终目标

**一句话：构建一个能在真实 Minecraft Java 1.21.6 陪玩环境中稳定运行、并在多种 NvN 对手组合下自主作战的通用中文陪玩 Bot；NvN policy 必须是可泛化、可复现的架构，而不是针对固定阵容调出来的权重。**

项目目标分两层：

### 产品层

- 一个可长期运行的陪玩 Bot：executor + planner + judge + 安全/恢复机制；
- 能接受自然语言目标，生成计划，并在真实服务器上可靠执行；
- 默认单 Bot、单主人、本机 loopback，训练环境与正式陪玩隔离。

### RL / NvN 层

最终要得到的是**通用近战策略架构**，不是某个固定 checkpoint：

1. **队伍规模泛化**
   - 1v1、1v2、2v2、3v3、4v4；
   - 队友数量、敌方数量变化时不崩。

2. **对手类型泛化**
   - 不同装备等级的玩家；
   - zombie / skeleton / creeper / spider 等原版 mob；
   - player + mob 混编；
   - 未见过的组合作为 held-out。

3. **角色由 policy 学出来**
   - 目标不是硬编码“A1 主攻、A2 辅助”；
   - 主攻/集火/拉扯/掩护/救援应由策略根据局面产生；
   - 至少要做到独立 agent policy，而不是只加一个 A2 adapter。

4. **训练可复现**
   - 从教师数据、BC/DAgger、PPO、league self-play 到评估有完整命令；
   - checkpoint、dataset、随机种子和评估 seed block 可追溯；
   - 关键资产有 SHA256。

5. **评估可信**
   - 独立种子、held-out 对手、随机出生侧；
   - 50 局为最终口径；
   - 报告 W/L/D、回合长度、双方伤害；
   - 训练 loss / 训练期胜率不能替代独立评估。

### 验收口径

| 维度 | 最终目标 |
|---|---|
| 工程质量 | executor/planner/RL 测试与跨语言用例通过 |
| 纯玩家 NvN | 2v2 / 3v3 / 4v4 在 50 独立种子上不劣于 B1，并有 held-out 对手结果 |
| 装备泛化 | none / leather / iron 等公平场景；高装备需 A 队同步配装，不能拿 teacher 都赢不了的场景当模型失败 |
| mob 泛化 | 单 mob 与 1v2 mixed mob 有 50 种子结果 |
| player+mob | 单 learner 与多 learner 两种口径分开报告，不能混写 |
| 角色 | 至少完成独立 actor + per-agent credit；最终目标是角色自涌现 |
| 真实服务器 | 1.21.6 专服验收；接受 EULA / 启动服务器前必须先取得用户确认 |

### 明确非目标

- 不是“只把 2v2 刷到 100%”的固定权重 demo；
- 不是用脚本教师代打来充当模型成绩；
- 不是硬编码角色后宣称“角色已学会”；
- 不是只报训练奖励或训练期成功率；
- 不是在固定出生侧、固定对手上得到的单一数字。

### 当前差距

```text
已完成：
  - Shared-Role-v1（Phase 3A）：单权重动态潜角色（num_roles=2）通吃 2v2/3v3/4v4，
    400 局规模套件 94.50%（纯 PvP 95.71%，3v3_standard 与 4v4_fair_iron 双 100%），零样本 2v3 人怪 88%
  - Equip-Kite-v1（Phase 3B）：721 维自身装备与冷却观测 + 无盾硬屏蔽 + 后撤解锁与风筝，
    400 局全装备套件 97.25%（无盾铁剑/空手/无盾打僵+骷 四项 100% 全胜）
  - CTDE-Tactical-v1（Phase 1 & 2）：独立双 Actor 角色自涌现 + 统一 Bridge 零样本 Mob/混编 400 局 93.5%
  - Phase 4 产品层回接（executor/ 伴游战斗模块）：nvnPolicyCombat.ts 持久化推理客户端 + 721 维野外观测与
    主人 isAlly 协同 + 1 格地形跨障辅助 + attack_mob / guardHost / selfDefense 无缝接管与断线自动回退
  - 交互式 1.21.6 本地旁观斗兽场（tools/nvn-live-arena.mjs + scripts/nvn_live_policy_server.py）
未完成：真实 1.21.6 正式专服的 EULA/启动与真人主人端到端验收（需用户确认后才执行）
```

## 最新状态（2026-11-27）

### 当前最佳通用单权重 NvN 模型：Phase 3 冻结资产

Phase 3 提供两套互补的**单权重动态潜角色**正式冻结资产（1 份 ~1.1MB 权重直接部署任意 `A1..A4` 槽位，零槽位硬编码）：

1. **`Shared-Role-v1`（带盾团战与多规模冠军）**：
   - 冻结目录：[artifacts/nvn-shared-role-v1/](artifacts/nvn-shared-role-v1/)（含 `policy.pt`、`SHA256SUMS`、800 局 50-seed 评估摘要）
   - 架构：`RecurrentEntityPointerPolicy`（717-d `obs_v2`、`ego_centric=True`、`num_roles=2`，动态角色分布 `[0.493, 0.507]`）+ 变长 `EntityValueNet` Critic，在 4 路集群上混合 `2v2/3v3/4v4` 训练 20,480 env-steps。
2. **`Equip-Kite-v1`（721 维自身装备感知 + 无盾/空手/打怪冠军）**：
   - 冻结目录：[artifacts/nvn-equip-kite-v1/](artifacts/nvn-equip-kite-v1/)（含 `policy.pt`、`SHA256SUMS`、400 局全装备评估摘要）
   - 架构：在 717-d 基础上追加 4 维自身状态 `selfEquip=[has_shield, weapon_tier, armor_tier, attack_cd]`（零初始化 `self_equip_proj` 平滑热启动）+ 无盾时硬屏蔽举盾动作 + `--unlock-back` 解除 BC 后撤锁死 + 无盾冷却风筝 shaping。

#### 1) `Shared-Role-v1` 规模套件（8 × 50 种子 = 400 局，全员多 Learner，全 `--random-sides`，0/400 平局）

| 场景（50 独立种子，全员 learner） | 双权重 `CTDE-Tactical-v1` (`a1+a2`) | **单权重 `Shared-Role-v1`** | 均伤（输出 / 承伤） |
|---|---:|---:|---:|
| `2v2_standard_full`（1300000） | 48/50（96.0%） | **49/50（98.0%）** | 39.50 / 23.66 |
| `3v3_standard_full`（1301000） | 46/50（92.0%） | **50/50（100.0%）** | 59.82 / 37.20 |
| `4v4_standard_full`（1302000） | 48/50（96.0%） | **49/50（98.0%）** | 78.90 / 48.00 |
| `2v2_aggressive_heldout_full`（1306000） | 42/50（84.0%） | **45/50（90.0%）** | 38.64 / 30.70 |
| `3v3_aggressive_heldout_full`（1303000） | 40/50（80.0%） | **43/50（86.0%）** | 57.88 / 47.06 |
| `2v2_fair_iron_full`（1307000） | 48/50（96.0%） | **49/50（98.0%）** | 39.35 / 26.01 |
| `4v4_fair_iron_full`（1304000） | 49/50（98.0%） | **50/50（100.0%）** | 79.69 / 48.99 |
| `3v3_player_2mob_full`（1305000，零样本） | **48/50（96.0%）** | 43/50（86.0%） | 56.66 / 20.24 |
| **纯 PvP 7 套件合计（350 局）** | 321/350（91.71%） | **335/350（95.71%）** | **+4.00pp** |
| **全部 8 套件合计（400 局）** | 369/400（92.25%） | **378/400（94.50%）** | **+2.25pp** |

> 零样本少打多摸底（400 局）：`1v1_aggressive` **100%**、`1v1_standard` **88%**、`2v3_player_2mob` **88%**、`2v3_standard` **60%**、`1v2_mobs` **58%**（详见 [Phase 3 完整报告与复现手册](docs/NVN_PHASE3_SHARED_ROLE_AND_EQUIP_REPORT_2026-11-27.md)）。

#### 2) `Equip-Kite-v1` 全装备套件（8 × 50 种子 = 400 局，全员多 Learner，全 `--random-sides`，0/400 平局）

| 场景（50 独立种子） | 装备 | W / L / D | 胜率 | 步数 | 均伤（输出 / 承伤） |
|---|---|---:|---:|---:|---:|
| `1v1_sword_noshield`（1500000） | 铁剑无盾 | 47 / 3 / 0 | **94.0%** | 20.3 | 18.90 / 14.58 |
| `2v2_sword_noshield`（1501000） | 铁剑无盾 | 50 / 0 / 0 | **100.0%** | 30.5 | 39.92 / 29.56 |
| `2v2_iron_noshield`（1502000） | 铁甲无盾 | 49 / 1 / 0 | **98.0%** | 53.7 | 40.00 / 27.78 |
| `2v2_bare_noshield`（1503000） | 空手无盾 | 50 / 0 / 0 | **100.0%** | 161.9 | 39.47 / 28.69 |
| `1v1_bare_noshield`（1504000） | 空手无盾 | 50 / 0 / 0 | **100.0%** | 122.7 | 19.51 / 13.48 |
| `2v2_sword_vs_2mob`（1507000） | 无盾铁剑 vs 僵+骷 | 50 / 0 / 0 | **100.0%** | 42.4 | 40.00 / **9.44** |
| `2v2_default_shielded`（1505000） | 铁剑 + 盾 | 47 / 3 / 0 | **94.0%** | 30.6 | 39.78 / 26.82 |
| `3v3_default_shielded`（1506000） | 铁剑 + 盾 | 46 / 4 / 0 | **92.0%** | 33.6 | 59.36 / 44.10 |
| **全部 8 套件合计（400 局）** | **全装备混合** | **389 / 11 / 0** | **97.25%** | — | — |

完整架构细节、消融对比、训练/评测命令及本地 1.21.6 旁观斗兽场实测指南见 [docs/NVN_PHASE3_SHARED_ROLE_AND_EQUIP_REPORT_2026-11-27.md](docs/NVN_PHASE3_SHARED_ROLE_AND_EQUIP_REPORT_2026-11-27.md)。

### Phase 1 & 2 独立双 Actor 里程碑：CTDE-Tactical-v1（角色自涌现）

```text
权重：rl/runs/nvn-ego/ctde-tactical-20k/best/{a1,a2}.pt
冻结副本：artifacts/nvn-ctde-tactical-v1/{a1,a2}.pt（含 ego-bc-anchor.pt 与 SHA256SUMS）
```

**CTDE-Tactical-v1** = `ego-centric`（换边/旋转严格不变）+ **独立双 Actor（无 `a2_adapter`、无角色硬编码）** + 4 路并行分片集群 + Critic 预热 + 连续序列 BPTT + 解放 `strafe/shield/jump/sprint` 战术头 + 统一 EMA-PFSP 对手池 + 双门控晋级（`update 36` 以 `standard 12/12 + anchor 12/12` 全胜晋级）。

全套 **8 × 50 种子（400 局，全 `--random-sides`，虚拟 tick 冷却，0/400 平局）** 独立评估：

| 场景（50 独立种子，随机出生侧） | `ego-bc` 锚点 | **CTDE-Tactical-v1** | 均伤（输出 / 承伤） |
|---|---:|---:|---:|
| 2v2 vs `standard`（995000） | 35/50（70%） | **44/50（88.0%）** | 39.06 / 29.88 |
| 2v2 vs `ego-bc` 锚点（995000） | 50%（镜像） | **39/50（78.0%）** | 39.02 / 31.54 |
| 2v2 vs **held-out `aggressive`**（996000） | 15/50（30%） | **37/50（74.0%）** | 38.34 / 32.56 |
| 2v2 vs **held-out `focus`**（997000） | 50/50（100%） | **50/50（100.0%）** | 39.40 / 20.68 |
| 2v2 **公平铁甲** `iron vs iron`（998000） | 9/10（筛查） | **48/50（96.0%）** | 38.89 / 29.21 |
| 3v3 全 20 HP（单 learner，999000） | — | **37/50（74.0%）** | 56.44 / 50.34 |

关键突破：

- **Side Bias 彻底消除**：镜像 `-x` vs `+x` 从旧 B1 的 `7/0/3` vs `0/9/1` 变为 `4/6/0` vs `5/5/0`（0 平局）；
- **无硬编码角色自涌现**：A1/A2 从相同 `ego-bc` 权重与对称奖励起步，自发分化为 **A1 侧移主攻手**（`strf=81.2%`）与 **A2 举盾前排**（`shld=65.0%`）；
- **长连接稳定与高吞吐**：长连接 `RconClient` + 2-tick 同步步长 + `shieldRaised` 持盾状态保持 + `120s` keepalive 加固 + 4 路分片集群（`scripts/nvn_cluster.py`），连续 1,000+ 局零断连、零污染、零平局。

#### CTDE-Tactical-v1 多 Learner（A1+A2）零样本 Mob & Player+Mob（统一 Bridge，8 × 50 种子，0/400 平局）

通过统一 `tools/nvn-bridge.mjs`（支持 `bMobs` / 显式 `teams.B` 混编，复现脚本见 [scripts/eval_mixed_mob_suite.py](scripts/eval_mixed_mob_suite.py)），在 **双独立 Learner（`A1+A2`）** 口径下、全 `--random-sides` 零样本实测总胜率 **374/400（93.5%）**：

| 场景（50 独立种子，双 Learner A1+A2） | 敌方阵容（B 队） | W / L / D | 胜率 | 均伤（输出 / 承伤） |
|---|---|---:|---:|---:|
| `2v2_2zombie`（1200000） | 2 × Zombie | 50 / 0 / 0 | **100.0%** | 40.00 / 12.82 |
| `2v2_zombie_skeleton`（1201000） | Zombie + 持弓 Skeleton | 50 / 0 / 0 | **100.0%** | 40.00 / 9.40 |
| `2v2_zombie_spider`（1207000） | Zombie + Spider | 50 / 0 / 0 | **100.0%** | 36.00 / 8.60 |
| `2v2_player_zombie`（1203000） | 1 脚本玩家 + Zombie | 50 / 0 / 0 | **100.0%** | 38.88 / 21.36 |
| `2v2_player_skeleton`（1204000） | 1 脚本玩家 + 持弓 Skeleton | 49 / 1 / 0 | **98.0%** | 39.48 / 20.76 |
| `2v3_player_zombie_skeleton`（1205000） | 1 脚本玩家 + Zombie + Skeleton（2 打 3） | 46 / 4 / 0 | **92.0%** | 58.00 / 24.86 |
| `2v2_zombie_creeper`（1202000） | Zombie + 真爆炸 Creeper | 43 / 7 / 0 | **86.0%** | 38.68 / 27.15 |
| `2v3_2player_zombie`（1206000） | 2 脚本玩家 + Zombie（2 打 3） | 36 / 14 / 0 | **72.0%** | 55.00 / 32.06 |

完整根因诊断、实验对比与一键复现见 [docs/NVN_CTDE_TACTICAL_BREAKTHROUGH_2026-11-26.md](docs/NVN_CTDE_TACTICAL_BREAKTHROUGH_2026-11-26.md) 与阶段复盘 [docs/PROJECT_RETROSPECTIVE_2026-11-26.md](docs/PROJECT_RETROSPECTIVE_2026-11-26.md)。

### 历史基线与零样本 Mob 参考：B1（保留对照）

```text
权重：rl/runs/nvn-general-pointer/obs-v2/dual-bc/adapter/policy.pt
冻结副本：artifacts/nvn-b1/b1-adapter.pt
```

B1 = **v2 通用 actor（world-frame）+ A2 zero-init adapter 的 BC 冷启动**，保留作为零样本 mob / player+mob 与历史对照基线。

| 场景 | 结果 |
|---|---:|
| 2v2 standard（固定 `-x` 侧） | **45/50（90%）** |
| 3v3 standard B12（单 learner，敌方 12 HP） | **48/50（96%）** |
| 4v4 standard B12（单 learner，敌方 12 HP） | **50/50（100%）** |
| 1v2 standard B12 | 46/70（66%，多 block；旧 v2 基线 41/50=82%，不同 block，方差大） |
| 1v2 同 seed 基线 vs adapter | 13/25 vs 12/25（无回归） |

装备筛查（2v2，旧不对称配置：仅 B 队穿甲，10 局）：

| B gear | 结果 |
|---|---:|
| none | 10/10 |
| leather | 10/10 |
| iron | 0/10（旧 bridge 写死 A 队无甲；现已支持 `aGear/bGear` 对称配装，见上方公平铁甲 48/50=96%） |

### B1 零样本泛化（没有为 mob 训练）

单 mob（AI，10 局筛查）：

```text
zombie   10/10
skeleton 10/10
creeper   8/10
```

1v2 mob（50 种子）：

```text
2 zombie          46/50（92%）
zombie + skeleton 42/50（84%）
```

player + mob（敌方玩家为脚本 bot，单 learner）：

```text
player + zombie        43/50（86%）
player + skeleton      49/50（98%）
2 player + zombie      48/50（96%）
player + 2 zombie      10/10（10 局筛查）
```

注意：这些是 **1 learner vs 脚本敌人**，不是 2v2 多 learner；不能当作完整 NvN 成绩。

### B1 训练链

```text
v1 1v2 B12（577 obs）
  -> v1→v2 zero-pad（717 obs）
  -> v2 1v2 PPO 微调（base）
  -> 双脚本教师采集 100 局 / 2909 样本
  -> 冻结共享 actor，只训练 A2 zero-init adapter（BC，3 epochs，lr 1e-4）
  -> B1
```

关键点：

- A1 保持 v2 base 能力，不被 2v2 BC 破坏；
- A2 只加 zero-init residual adapter；
- B1 的 A2 仍是硬编码 adapter，不是角色自涌现。

完整复现见 [docs/NVN_B1_REPRODUCTION_2026-11-21.md](docs/NVN_B1_REPRODUCTION_2026-11-21.md)，
一键脚本见 [scripts/reproduce_b1.sh](scripts/reproduce_b1.sh)。

配套记录：

- [NVN_PHASE3_SHARED_ROLE_AND_EQUIP_REPORT_2026-11-27.md](docs/NVN_PHASE3_SHARED_ROLE_AND_EQUIP_REPORT_2026-11-27.md)：Phase 3 单权重动态潜角色（2v2–4v4）、721 维自身装备感知/无盾风筝与完整复现手册
- [NVN_CTDE_TACTICAL_BREAKTHROUGH_2026-11-26.md](docs/NVN_CTDE_TACTICAL_BREAKTHROUGH_2026-11-26.md)：P0 根因修复、4 路并行 CTDE/League 突破与角色自涌现复现
- [PROJECT_RETROSPECTIVE_2026-11-26.md](docs/PROJECT_RETROSPECTIVE_2026-11-26.md)：Phase 1–2 阶段复盘
- [NVN_MOB_TRANSFER_2026-11-21.md](docs/NVN_MOB_TRANSFER_2026-11-21.md)：mob / player+mob 零样本
- [NVN_GEAR_MATRIX_2026-11-21.md](docs/NVN_GEAR_MATRIX_2026-11-21.md)：旧不对称装备矩阵筛查
- [NVN_MARL_LEAGUE_ANALYSIS_2026-11-22.md](docs/NVN_MARL_LEAGUE_ANALYSIS_2026-11-22.md)：早期 MARL / league 诊断历史

### MARL / league 现状（已打通正收益与角色自涌现）

此前 11-22～11-24 的 MAPPO / League / KL-1k 实验全部退化，代码审计定位出 7 个底层根因并已完成修复（详见 [突破报告](docs/NVN_CTDE_TACTICAL_BREAKTHROUGH_2026-11-26.md)）：

1. 观测改为 `ego_centric=True`（消除世界坐标 Side Bias）+ `entityFocusStats` 视角对称；
2. 恢复 2-tick 同步步长 + `attributeDamage` 零延迟归因 + `symmetric_agent_rewards` 对称分账；
3. `RconClient` 长连接复用 + `shieldRaised` 持盾保持 + `120s` keepalive + 4 路分片集群；
4. `scriptedCooldownTicks` 虚拟 tick 冷却（消除单服/4服墙上时钟漂移）；
5. Critic 预热（`3e-4`）+ 连续切片 BPTT + `--unlock-tactical-heads` 解除前向 KL 对 `strafe/shield/jump/sprint` 的锁死 + 统一 EMA-PFSP 与双门控。

修复后在 4 路并行 20k 步上跑出 **`CTDE-Tactical-v1`**（见上方 400 局 50 种子矩阵），正式取代旧 B1 成为纯玩家 NvN 与多智能体训练基线。

### 验证

```text
Executor Node/TS：427/427 passed（含 6 条 Phase 4 NvN 战斗接入、断线回退与配置回归测试）
跨语言推理 E2E：Node NvnPolicyClient <-> Python nvn_live_policy_server.py 双冻结权重（721-d & 717-d）实测通过
RL Python：test_nvn_p0_fixes.py 12/12 passed（覆盖 ego 不变性、BPTT、EMA-PFSP、潜角色、721 维自身装备与无盾屏蔽）
JS 规则测试：tools/nvn-rules.test.mjs 19/19 passed（覆盖 1v1..4v4 全员 learner 与人怪混编）
冻结资产校验：artifacts/nvn-shared-role-v1 与 artifacts/nvn-equip-kite-v1 SHA256SUMS 全部通过
```

### Phase 4 伴游实战启用方式（零侵入、断线自动降级）

默认未设置 `MC_NVN_POLICY_PORT` 时保持原有 `mineflayer-pvp` 行为；启用单权重 NvN 实战战斗只需两步：

```bash
# 1) 启动单权重实时推理服务（默认加载 artifacts/nvn-equip-kite-v1/policy.pt，监听 127.0.0.1:8940）
node tools/start-nvn-policy.mjs

# 2) 启动 executor 时传入 MC_NVN_POLICY_PORT=8940（可选 MC_NVN_POLICY_TIMEOUT_MS=150、MC_NVN_CHASE_GUARD=true）
MC_NVN_POLICY_PORT=8940 node tools/start-executor.mjs
```

> 当 `attack_mob`、护主反射 `guardHost` 或自卫反射 `selfDefense` 触发时，将自动调用 NvN 单权重模型实时推理（主人编码为 `isAlly=true`，自动探测周围 4 向地形与 1 格跨障、副手有盾自动装备）；若推理服务不可达或超时，将在毫秒级自动降级回 `mineflayer-pvp`，绝不卡死伴游调度器。

### 仍缺

- 真实 1.21.6 专服的 EULA/启动与真人主人闭环验收（需用户确认后才执行）。

## 目录

```text
executor/   Node/TS：调度器、13 技能、反射、HTTP 桥、RL 桥、测试
planner/    Python：常驻协调器（daemon）、模型客户端、目标校验、judge
rl/         Python：Gymnasium Env、PPO、示范采集、BC、评估
schemas/    跨语言 JSON Schema 与共享正反例（Node + Python 都消费）
tools/      服务器/训练启动器、RCON、DSH 启动器、实服验收脚本
docs/       接口图、运行手册、缺口说明
artifacts/ 冻结的关键 checkpoint / dataset / 复现清单
validation/ 已提交的验收证据（运行时会新增）
```

## 快速开始（本机，不含真实服务器）

```bash
# Node executor
cd executor
npm ci --cache ./.npm-cache
npm run typecheck && npm test

# Python planner
cd ../planner
python3.11 -m venv .venv        # 或 uv venv --python 3.11 .venv
.venv/bin/pip install --require-hashes -r requirements-dev.lock.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python -B -m pytest tests -q -p no:cacheprovider

# Python RL（CPU）
cd ../rl
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-resolved-cpu.txt
MPLCONFIGDIR=$PWD/runs/mpl-cache .venv/bin/python -B -m unittest discover -s tests -v
```

完整启动顺序、端口与验收步骤见 [docs/RUNNING.md](docs/RUNNING.md)；
已知缺口与"未完成项"清单见 [docs/KNOWN_GAPS.md](docs/KNOWN_GAPS.md)。

## 边界

- 默认单 Bot、单主人、本机 loopback；正式陪玩与 RL 训练完全隔离（不同世界、账号、端口、密码）。
- LLM 只能生成"计划"，不能运行代码、控制台命令、RCON、鼠标或直接控制身体。
- 不能把 HTTP 202 当动作完成；未知副作用标记 `effectState=unknown` 且不自动重试。
- 训练成绩只统计模型独立输出动作的结果，脚本教师代打不计入模型成绩。

## 历史验收（2026-10-24；executor/planner/RL v1）

| 验收 | 结果 |
|---|---|
| executor 类型检查 + 构建 + 编译产物测试 | 通过；**417/417** 测试 |
| planner pytest | **553 passed, 3 skipped**（skip 为跨语言用例，需夹具） |
| 跨语言 HTTP（真实 TS 桥夹具 + 真实 Python 协调器） | **3 passed** |
| rl unittest（fake bridge） | **103 passed** |
| tools 自测 | **19 passed**（9 + 10） |
| 真实 1.21.6 专服，bot-only | **12/12 场景**：合成链、放桌、装备回读、采矿双证、采集、击杀、68 格小屋 |
| 反射线上 | selfDefense 触发并执行；selfPreservation `lava_escape`→`flee` |
| 隔离 RL 协议（真实训练服 + RCON 致死） | **15/15** |
| 真实模型 → 原子计划 → 执行 → 反馈 | 成功（`deepseek-flash`，$0.00034） |
| 自托管 judge（v1/systemone，so1 + Qwen0.5B） | 真实概率、shadow 模式可接入 |
| RL 训练链路（演示→BC→DAgger→PPO→评估） | 打斗静止僵尸 **10/10 kill**（PPO）；会还手僵尸：DAgger 策略 + 安全层 **150/150 kill、0 死亡**；combat（铁剑+盾+铁甲 vs 僵尸/苦力怕/骷髅/蜘蛛）**80/80、0 死亡** |
| RL 寻路任务（mc-rl-v2 `navigate`） | 脚本教师 8/9 局到终点；BC 与 BC→PPO 独立评估均 **5/5 success**（第一阶段中线可通课程） |

一键复跑：`node scripts/verify-all.mjs`（写 `validation/verification-summary.json`）。
实服技能验收：`node scripts/live-acceptance.mjs`（证据 `validation/live-skill-acceptance.json`）。
完整证据矩阵与真实模型/RL 实验记录见 [docs/REPRODUCTION_REPORT.md](docs/REPRODUCTION_REPORT.md)；
RL 任务契约与寻路 runbook 见 [docs/RL_TASKS.md](docs/RL_TASKS.md)。

这些数字是**本机观测值**，不是重跑保证；训练/RL 没有真实服务器成绩。已知缺口、未验证项
与本次修复过的真实缺陷见 `docs/KNOWN_GAPS.md`。
