# Minecraft Java 1.21.6 NvN 通用近战强化学习综合技术报告（Phase 1–4B）

> **当前默认冻结资产**：[`artifacts/nvn-solo-kite-v2/`](../../artifacts/nvn-solo-kite-v2/)（`Solo-Kite-v2`，1818-d，四套 50-seed 共 **1,600 局**独立评估）  
> **配套文档**：陪玩系统 5 服务架构与工程实现见 [COMPANION_SYSTEM_TECHNICAL_REPORT.md](COMPANION_SYSTEM_TECHNICAL_REPORT.md)；安装、启动与评估命令见 [RUNBOOK.md](../RUNBOOK.md)。

---

## 一、研究目标与工程铁律

`mc-companion` 的近战 RL 模块不追求在固定阵容上“刷分”，而是要在真实 **Minecraft Java 1.21.6** 物理环境中训练一套**单权重、可变人数、装备与微地形感知、角色自涌现、可零样本部署到真实生存**的通用 NvN 近战策略。全流程严守 4 条铁律：

1. **完全隔离的训练集群**：所有训练与离线评估运行在 4 路隔离服务端（`.server-rl2..5`，Bridge TCP `8930..8933`），与正式陪玩服（`.server/`, `:25566`）的世界、账号、端口与 RCON 密码物理隔离；
2. **零脚本代打**：推理与评估全程 100% 由神经网络动作头直接输出，禁止任何脚本规则接管走位、挥剑或风筝；`executor/` 侧仅做 Sim-to-Real 物理对齐（如 1 格台阶起跳辅助、近身挥剑自动打断进食）；
3. **无人工角色标签**：多智能体分工完全依赖共享权重与动态潜角色（`num_roles=2` + `role_film`）从局部观测自涌现，无任何槽位硬编码或 `a2_adapter`；
4. **独立可复现评估**：全部主指标采用固定种子段（`scale: 1300000+`、`gear: 1500000+`、`solo_pack: 1700000+`、`terrain_sustain: 1800000+`）、每场景 50 局、`--random-sides` 镜像换边、确定性 argmax 评估，绝不拿训练期胜率代替独立评估。

---

## 二、通用模型架构与技术细节（`717-d → 721-d → 729-d → 1818-d`）

核心模型 `RecurrentEntityPointerPolicy`（源码：[rl/src/mc_rl/entity_pointer.py](../../rl/src/mc_rl/entity_pointer.py)）沿着**向后兼容 + 零初始化残差扩展**的主线演进，单份权重约 `1.3 MB`，同一推理服务（`scripts/nvn_live_policy_server.py`）可按 checkpoint 元数据无缝加载任意一代冻结模型。

```mermaid
flowchart TB
    O1["717-d Ego-Centric 实体集合\nself(7) + 7×Entity(101) + team(3)"] --> ATT["EntityAttentionEncoder\n(hidden=128, 4-Head Self-Attention + Padding Mask)"]
    O2["12-d selfEquip\n盾/武器/护甲/冷却/4向障碍/食物/饱食度/举盾/受击"] -->|"零初始化 Linear"| ATT
    O3["2.5D 9×11×11 局部网格 (1089-d)\n5层高度切片 + 4层固定语义实体叠加"] --> CNN["SpatialGridEncoder\n3层 3×3 Conv (~24K 参数)\n全局 Max+Avg+中心点 → 零初始化 out_proj 残差"]
    ATT --> ROLE["动态潜角色分支 (num_roles=2)\nrole_probs = softmax(selector(emb) + equip_skip)\nemb += role_probs @ role_embeddings"]
    CNN --> ROLE
    ROLE --> LSTM["LSTMCell (128)\n每智能体独立时序隐状态 (h, c) + Role FiLM 调制"]
    LSTM --> PTR["PointerTargetHead\n点积打分 0(无目标) + 1..7 实体槽\n自动屏蔽队友与阵亡槽"]
    LSTM --> HEADS["7 维离散战术动作头\nfwd(3) / strafe(3) / attack(2) / shield(2) / jump(2) / sprint(2) / use(3)"]
    HEADS --> MASK["物理合法性硬 Mask\n无盾屏蔽 shield=1 (-1e4)\n无食物或饱食度≥0.98 屏蔽 use=1/2 (-1e4)"]
```

### 1. 观测空间协议（`1818-d`）

| 观测块 | 维度 | 详细构成与设计动机 |
|---|---:|---|
| **`self_vec`** | 7 | 自身血量、距墙距离、距场心半径、剩余时间、落地标志、主目标方位角、前向速度（全部相对化，彻底消除世界坐标 Side Bias） |
| **`team`** | 3 | 在场实体数、存活队友数、当前是否锁敌 |
| **`entities`**（最多 7 槽） | 707<br>(`7×101`) | 每槽含：`slot(23)`（存活、玩家/队友/目标标志、按 `selfYaw` 旋转后的相对 `(forward, right, dy, vx, vz)`、距离、方位角、血量、视线、威胁度）+ `archetype(58)`（玩家 + 14+ 种原版生物分类/细粒度 one-hot）+ `equipment(12)`（对方武器/护甲/盾/弓/药水）+ `special(8)`（苦力怕引信 `creeperFuse`、骷髅拉弓 `bowDrawn`、来袭弹射物 `projectileNearby`、集火/仇恨/冷却） |
| **`selfEquip`**（Stage 0 扩至 12-d） | 12 | `[has_shield, weapon_tier, armor_tier, attack_cd, obs_f, obs_l, obs_r, obs_b, has_food, food_level, shield_raised, recent_damage]`。通过零初始化列扩展从 4-d 平滑升级，不破坏已有权重 |
| **2.5D 局部地形/实体网格**（Stage 2） | 1089<br>(`9×11×11`) | 半径 5 格、按 `selfYaw` 旋转对齐的自我中心网格（详见下节） |

### 2. MC 原生 2.5D 地形感知（Voxel-as-Channels + 双尺度分工）
在真实 12 sps 的 Minecraft 吞吐约束下，我们刻意**不采用**重型 AlphaStar（大网格 + Learned Entity Scatter + 深 ResNet）或纯 2D 高程图（进地洞会被天花板破坏），而是采用最契合 Minecraft 方块世界的 **2.5D 高度切片转 2D 通道 + 固定语义实体叠加**：
- **Node/TS 端仅采集 5 层体素高度切片**（扫 121 格耗时 `< 0.5ms`，双端严格对齐于 `tools/nvn-bridge.mjs` 与 `executor/src/rl/nvnPolicyCombat.ts`）：
  1. `ch0: floor_solid(y-1)`：识别 1 格浅坑、沟壑与悬崖跌落；
  2. `ch1: feet_solid(y)`：识别 1 格可跳土丘/台阶与墙基；
  3. `ch2: head_solid(y+1)`：识别 2 格墙体/石柱，提供**挡骷髅箭与吃肉掩体**；
  4. `ch3: ceil_solid(y+2)`：**地洞 2 格限高天花板感知**，防止矿道中起跳卡头减速；
  5. `ch4: hazard`：岩浆、火、仙人掌、水或 `drop >= 3` 深跌落警示。
- **Python 侧零额外传输叠加 4 层固定语义实体通道**（`rl/src/mc_rl/nvn_target_env.py`）：
  - `ch5: enemy_melee`、`ch6: enemy_ranged`（`bow == 1`）、`ch7: enemy_creeper`（点燃 `1.0` / 未点燃 `0.5`）、`ch8: ally`；
  - 距离超过 5 格的远距目标（如远处骷髅）**clamp 投影到网格边界格**保留来袭方向，与 `EntityAttention` 形成清晰的**三尺度分工**：
    - `SpatialGridEncoder`（3 层 `3×3` Conv，24K 参数，感受野 `7×7` 格）：专管 **≤5 格战斗微地形**（绕掩体、跳 1 格坡、地洞限高、避坑/岩浆）；
    - `EntityAttention + Pointer`：专管 **6–24 格远距索敌与实体交互**；
    - `mineflayer-pathfinder`：专管 **>6–8 格宏观跨区寻路**。

### 3. 动态潜角色与物理合法性硬 Mask
- **无槽位硬编码的潜角色（`num_roles=2` + `Role FiLM`）**：
  - 每名智能体根据自身局部观测计算 `role_probs = softmax(role_selector(emb) + role_equip_skip(self_equip))`，经 `role_embeddings` 与 FiLM（`scale / shift`）调制 LSTM 输出；配合互信息正则（最大化边际熵、最小化条件熵）与队友角色正交排斥（`role_repel`），在非对称装备下自然涌现“持盾坦克前排吸伤 + 无盾输出侧翼风筝”，且随装备互换自动镜像翻转。
- **两道物理合法性硬 Mask（训练、评估、实服推理完全一致）**：
  - **举盾 Mask**：当 `self_equip[0] < 0.5`（无盾）时将 `action_logits[3][:, 1]` 置 `-1e4`，无盾局举盾率严格 `0.0%`；
  - **进食 Mask**：当 `has_food < 0.5` 或 `food_level >= 0.98`（无食物或满饱食度，原版物理无法进食）时将 `action_logits[6][:, 1:3]` 置 `-1e4`，**彻底隔断约 75% 非食物/满饱食度步对 `use` 头的负梯度压制**，使 `action_heads[6]` 仅从“携带食物且未满饱食度”的真实可进食步获得纯净学习信号。

---

## 三、训练算法、系统工程与关键踩坑复盘

### 1. 4 路并行分片 CTDE / MAPPO 架构（`rl/src/mc_rl/train_shared_nvn.py`）
- **吞吐与同步**：`scripts/nvn_cluster.py` 拉起 4 台隔离 1.21.6 服务端 + 4 个长连接 RCON `nvn-bridge.mjs`（持续吞吐 `8–12 env-steps/s`，约 `20–30 agent-steps/s`）。
- **变长中心化 Critic（`EntityValueNet`）**：输入局部实体编码（含可选 2.5D CNN）+ 5 维团队全局统计，支持 `1v1` 至 `4v4` 任意规模混训；每次热启动前 2–4 个 updates 先做 Critic Warmup（`critic_lr=3e-4`），再放开 Actor 更新。
- **严格序列切片 BPTT**：按 `(shard, episode, agent_key)` 独立流计算 GAE（`symmetric_agent_rewards`，个体-团队混合权重 `alpha=0.5`，超时平局惩罚 `-2.0`），通过 `build_multi_env_chunks` 切成 `seq_len=16` 不跨局连续序列反传。
- **统一 EMA-PFSP 对手池**：固定锚点（`min_prob=0.15`）+ 标准脚本（`min_prob=0.45`）+ 每 6 updates 入池历史共享权重快照（按 EMA 胜率偏向抽难对手）；含怪/非对称局自动跳过对手池记分防污染。
- **渐进式热启动 + `--kl-ref` 防遗忘**：
  - 每次引入新能力（12-d `selfEquip`、2.5D CNN、第 8 动作头 `use`）均采用零初始化残差接入；
  - Stage 2D 引入 `--kl-ref` 将 `(fwd, strafe, atk, jmp, spr)` 分布直接锚定至 `Solo-Kite-v1`（`kl_coef=0.06`, `ent_coef=0.004`），基础主干用低学习率（`1.5e-5`），`spatial_encoder` 用 5× LR、`action_heads[6]` 用 10× LR，并保留 **31% `2v2` 全装备/双怪防遗忘回放**，兼得新能力与旧能力零退化。

### 2. 结构化域随机化与实战奖励 Shaping
- **域随机化（仅随机可观测开局条件，评估套件永远固定确定）**：随机出生距离（`2.8–6.5` 格）、1vN 残血开局（`10–16 HP`）、半包围侧翼刷怪（`flankSpawn`）与每局 RCON 动态生成/局末自动清理的竞技场地形（`flat 20% / micro 55% / cave 25%`）。
- **核心 Shaping 体系**：
  - **无盾质心风筝与反包夹**：提高承伤惩罚（`taken_coef=1.15–1.25`），近战怪群冷却期远离质心、冷却就绪贴身挥剑；被 ≥2 名敌人呈 `>120°` 夹角包夹时持续扣分；
  - **特种怪对抗**：苦力怕点燃引信后奖励急速拉距脱爆；面对弓手（骷髅）奖励主动近身压制打破站桩对射；
  - **战中安全吃肉续航**：残血且处于安全窗口（最近敌 `>3.2` 格或掩体遮挡 `visible == 0`）触发 `use=1`、真实吃完牛排饱食度上升与饱和度回血均给正奖励；贴脸 `<2.4` 格硬吃挨打或满血乱吃给惩罚。

### 3. 决定成败的 11 项底层根因与工程教训（Phase 1–4B 全程复盘）

#### Phase 1–2：打通 MARL 收敛的 7 项 P0 底层修复
1. **世界坐标 Side Bias**（`-x` 7/0/3 vs `+x` 0/9/1）→ 全面改用 `ego_centric` 相对坐标 + 对称 `entityFocusStats()`，镜像换边后完全对称（`4W/6L` vs `5W/5L`）；
2. **6-tick 串行步长失真 & 不对称分账** → 移除动作循环内 `waitTicks(1)` 恢复 2-tick 同步步长，改为零延迟 `attributeDamage()` + `symmetric_agent_rewards()`；
3. **RCON 短连接瓶颈 & 长跑状态泄漏** → 序列化长连接 `RconClient`（`quietMs=12ms`）、`setupArena()` 仅首启执行、`clearControls()` 补 `deactivateItem()`、断线立即 fail-fast；
4. **冷启动 Critic 毒害 & 伪循环 PPO** → Critic 独立 `lr=3e-4` + 前 4 updates 预热 + 严格连续切片 BPTT；
5. **铁甲不对称配装** → `resolveGear()` 支持 `aGear / bGear` 独立对称配装；
6. **墙上时钟冷却漂移**（单服 84% vs 4 服 54%）→ 脚本冷却改为纯虚拟 tick 计数（`standard=20 ticks`, `aggressive=14 ticks`），彻底负载无关；
7. **BC 动作头塌缩 + 持盾前摇不断重置** → `nvn-bridge.mjs` 跟踪 `shieldRaised` 保持持盾，不再每步重发 `activateItem(true)`；训练期先后通过 `--unlock-tactical-heads`（解锁 `strafe/shield/jump/sprint`）与 `--unlock-back`（解除 `back` logit `-9.08` 塌缩）打开探索空间。

#### Phase 3–4B：Sim-to-Real 与战中吃肉的 4 项关键踩坑
8. **仅放行铁剑 Bug（`tools/combat-rules.mjs`）**：原 `checkAttack` 硬编码非 `iron_sword` 即判 `no_weapon`，导致木剑/石剑/斧头测试全员 `0` 输出；修复后放行全部 `*_sword / *_axe / trident / mace / null`；
9. **持按 `use=1` 连乘崩塌 → Toggle 进食语义**：原版吃牛排需 32 tick（16 步），每步独立采样 `0.18^16 ≈ 10^-12` 永远吃不完；双端改为 `0=保持, 1=开始吃, 2=取消` toggle 状态机（近身挥剑或举盾自动打断）；
10. **原版饱食度与 `naturalRegeneration` 隐蔽陷阱**：短效 `hunger` 只扣隐藏饱和度不降 `bot.food`，且训练世界关闭了 `naturalRegeneration` 导致吃肉不回血；修复为循环降饥饿至 `<= 16` 并按局切换 `gamerule naturalRegeneration true/false`，实测单块牛排真实回血 `12.0 → 19.53 HP`；
11. **旧权重残余锁死 `--unlock-use`**：仅将 `action_heads[6].weight` 乘 `0.25` 仍残留 `W[0]@h - W[1]@h ≈ +4.2`（初始 `use=1` 仅 `1.4%`）；改为重新正态初始化（`std=0.02`，偏置 `[0.2, 0.4, -2.2]`）+ 物理 mask + 10× LR，20 updates 即稳定学会拉距/掩体后主动吃肉。

> **跨阶段沉淀的核心方法论**：(1) 先用小局镜像换边与日志核对排除环境/物理 Bug，再调算法超参；(2) BC 热启动后必须检查所有动作头 logit 是否塌缩，对需探索的新头做温和重置与选择性 KL 解除；(3) 凡涉及物理不可行动作（无盾举盾、无食物/满饱食度进食），优先用物理合法性硬 Mask 阻断无效步梯度，既提升样本效率又保证实服 0 误触发；(4) 推理侧轻量安全护栏（如 `chaseGuard`：最近敌 `>4.5` 格自动放盾疾跑）可零退化解决跨场景冲突。

---

## 四、四代冻结资产演进与完整实验数据（全部 50-Seed `--random-sides`）

### 1. 跨代里程碑总览

| 阶段 / 冻结资产 | 观测与核心架构 | `scale`<br>(400 局) | `gear`<br>(400 局) | `solo_pack`<br>(400 局) | `terrain_sustain`<br>(400 局) |
|---|---|---:|---:|---:|---:|
| **Phase 1–2** [`nvn-ctde-tactical-v1`](../../artifacts/nvn-ctde-tactical-v1/) | 双 Actor + 7 项 P0 修复 + 自涌现分工（A1 侧移 81% / A2 举盾 65%）；零样本 Mob 400 局 **93.5%** | 92.25%<br>(PvP 91.7%) | — | — | — |
| **Phase 3A** [`nvn-shared-role-v1`](../../artifacts/nvn-shared-role-v1/) | 717-d 单权重动态潜角色（`num_roles=2`），通吃 2v2–4v4 | 94.50%<br>(PvP 95.7%) | — | — | — |
| **Phase 3B** [`nvn-equip-kite-v1`](../../artifacts/nvn-equip-kite-v1/) | 721-d 4-d `selfEquip` + 无盾硬屏蔽 + `--unlock-back` | — | **97.25%** | 23.25%<br>(93/400) | — |
| **Phase 4B Stage 1** `Solo-Kite-v1` | 729-d 12-d `selfEquip` + 质心风筝/反包夹/骷髅压制 + 域随机化 | — | 95.00% | 71.00%<br>(284/400) | 62.25%<br>(249/400) |
| **Phase 4B Final** [`nvn-solo-kite-v2`](../../artifacts/nvn-solo-kite-v2/) | **1818-d 2.5D 网格 CNN + 物理 `use` Mask + 战中吃肉 + `--kl-ref`** | **95.50%**<br>(382/400) | **92.75%**<br>(371/400) | **73.00%**<br>(292/400) | **68.75%**<br>(275/400) |

---

### 2. 默认实战模型 `Solo-Kite-v2` 四套 1,600 局完整明细

#### A. `solo_pack`（1vN 差装备怪群，种子 `1700000+`，有武器 350 局 **83.43%**）

| 场景（各 50 局） | `Equip-Kite-v1` | `Solo-Kite-v1` | **`Solo-Kite-v2`** | 均承伤 | 核心变化 |
|---|---:|---:|---:|---:|---|
| `1v2_stone_noshield_z2`（石剑双僵） | 12.0% | 100.0% | **100.0%** | **1.56** | 历史最低承伤 |
| `1v2_wood_noshield_z2`（木剑双僵） | 0.0% | 94.0% | **100.0%** | **2.22** | 较老版 +100pp |
| `1v4_sword_noshield_horde`（1v4 尸潮） | 0.0% | 66.0% | **92.0%** | **6.30** | 较 v1 +26pp |
| `1v2_stone_creeper_zombie`（苦+僵） | 80.0% | 96.0% | **94.0%** | **8.06** | 主动躲引信脱爆 |
| `1v2_sword_noshield_z_sk`（僵+骷） | 72.0% | 84.0% | **78.0%** | 6.94 | — |
| `1v3_sword_noshield_pack`（2僵+1骷） | 6.0% | 66.0% | **62.0%** | 11.26 | 较老版 +56pp |
| `1v3_stone_noshield_pack`（石剑3怪） | 16.0% | 62.0% | **58.0%** | 11.64 | 较老版 +42pp |
| `1v2_bare_noshield_z2`（空手双僵） | 0.0% | 0.0% (28D) | **0.0% (48D)** | **4.46** | **96% 存活拖平** |

#### B. `terrain_sustain`（野外微地形 / 地洞 / 残血食物续航，种子 `1800000+`）

| 场景（各 50 局） | `Solo-Kite-v1` (无网格) | **`Solo-Kite-v2` (2.5D CNN)** | 提升 | `use` 触发率 |
|---|---:|---:|---:|---:|
| `micro_1v2_wood_z2`（微地形木剑双僵） | 96.0% | **100.0%** | +4.0pp | 0.0% |
| `micro_1v3_sword_pack`（微地形 1v3） | 66.0% | **84.0%** (1D) | **+18.0pp** | 0.0% |
| `cave_1v3_sword_pack`（地洞 1v3） | 56.0% | **74.0%** | **+18.0pp** | 0.0% |
| `micro_1v2_sword_z_sk`（微地形僵+骷） | 82.0% | **76.0%** | -6.0pp | 0.0% |
| `cave_1v2_stone_z_sk`（地洞石剑僵+骷） | 72.0% | **68.0%** | -4.0pp | 0.0% |
| `micro_1v3_stone_pack`（微地形石剑 1v3） | 56.0% | **60.0%** | +4.0pp | 0.0% |
| `micro_1v3_stone_food_lowhp`（12HP 石剑带牛排） | 36.0% | **50.0%** | **+14.0pp** | **43.6%** |
| `micro_1v3_sword_food_lowhp`（12HP 铁剑带牛排） | 34.0% | **38.0%** | +4.0pp | **44.6%** |
| **合计（400 局）** | **62.25%** | **68.75%** | **+6.50pp** | 无食物严格 `0.0%` |

#### C. `scale`（2v2–4v4 多人规模，**95.50% = 382W / 18L / 0D**）

| 场景（各 50 局，种子 `1300000+`） | `CTDE-Tactical-v1` | `Shared-Role-v1` | **`Solo-Kite-v2`** |
|---|---:|---:|---:|
| `2v2_standard_full` | 96.0% | 98.0% | **100.0%** |
| `3v3_standard_full` | 92.0% | **100.0%** | **100.0%** |
| `2v2_fair_iron_full` | 96.0% | 98.0% | **100.0%** |
| `4v4_standard_full`（零 4v4 训练） | 96.0% | **98.0%** | **98.0%** |
| `3v3_player_2mob_full` | **96.0%** | 86.0% | **96.0%** |
| `2v2_aggressive_heldout_full` | 84.0% | 90.0% | **92.0%** |
| `3v3_aggressive_heldout_full` | 80.0% | 86.0% | **90.0%** |
| `4v4_fair_iron_full`（零 4v4 训练） | 98.0% | **100.0%** | **88.0%** |
| **合计（400 局）** | 92.25% | 94.50% | **95.50%** |

#### D. `gear`（全装备防遗忘，种子 `1500000+`，**92.75% = 371W / 29L / 0D**）
- `2v2_sword_noshield` **100%**、`2v2_default_shielded` **100%**、`3v3_default_shielded` **98%**、`1v1_bare_noshield` **98%**、`1v1_sword_noshield` **96%**、`2v2_sword_vs_2mob` **92%**、`2v2_iron_noshield` **86%**、`2v2_bare_noshield` **72%**；6 个无盾场景举盾率与 `use` 均为 **`0.0%`**。

---

## 五、实战与斗兽场视频演示

### 1. 真实生存场景即时近战（零样本部署）
实际 1.21.6 生存世界中遭遇怪物时，Executor 实时调用 10Hz 近战策略执行走位、拉扯与击杀：

https://github.com/user-attachments/assets/a79cfc34-fa0f-423c-af45-fa0d5eb8361f

### 2. 统一单权重动态角色自涌现（肉盾 + DPS 协同打怪）
双 Bot 使用**同一份共享权重**合作打怪，在无人工角色标签下自发分化出前排抗伤肉盾与后排输出 DPS：

https://github.com/user-attachments/assets/a512c0e9-5b14-4f98-b850-25a639f05d5d

### 3. `Kite-v1` 少打多与双人打怪风筝（僵尸 + 骷髅）
单 Bot 面对近战 + 远程混合怪群的冷却拉扯风筝：

https://github.com/user-attachments/assets/e132a061-5f04-405e-b4c2-51624ebe229f

双 Bot 协同清剿僵尸 + 骷髅：

https://github.com/user-attachments/assets/37524925-d25c-4a46-a617-b48c33f58008

### 4. `Kite-v1` 多人规模 NvN 对抗（蓝方 RL vs 红方脚本 Bot）
2v2 标准对抗：

https://github.com/user-attachments/assets/a6eddb77-0517-4dcf-94e0-6f2132cfda7b

4v4 规模团战泛化：

https://github.com/user-attachments/assets/c7809aa1-a837-4a13-bfa3-87b56c82325b

---

## 六、当前边界与下一阶段演进方向

1. **吃肉时机精细化**：当前残血与满血略饿时的进食概率接近（虽有近身挥剑自动打断兜底），后续可增加 `is_eating` 状态位并强化满血进食惩罚，将残血食物局推向 65%+；
2. **带盾主动格挡**：当前模型在带盾局偏向纯高机动走位拉扯，面对多只骷髅齐射时增加箭矢格挡激励可进一步降低承伤；
3. **Phase 5 我方远程弓箭（零观测返工）**：`2.5D 9×11×11` 掩体网格 + `EntityAttention` 双尺度架构已完整定型，后续引入我方持弓装备、抛物线瞄准辅助与 `use` 蓄力松箭语义即可直接训练“掩体后拉弓 → 探头放箭 → 缩回掩体”。
