# Minecraft Java 1.21.6 NvN 通用近战强化学习技术报告（Phase 1–4B）

> **当前默认冻结资产**：[`artifacts/nvn-solo-kite-v2/`](../../artifacts/nvn-solo-kite-v2/)（`Solo-Kite-v2`，1818-d，四套 50-seed 共 **1,600 局**独立评估）  
> **配套报告**：陪玩系统 5 服务架构与工程实现详见 [COMPANION_SYSTEM_TECHNICAL_REPORT.md](COMPANION_SYSTEM_TECHNICAL_REPORT.md)；早期分阶段原始记录见 `docs/reports/` 历史报告与 [RL_PHASE4_OPTIMIZATION_PLAN.md](../RL_PHASE4_OPTIMIZATION_PLAN.md)。

---

## 一、研究目标与工程铁律

`mc-companion` 的战斗模块不追求在固定阵容上“刷分”，而是要在真实 **Minecraft Java 1.21.6** 物理环境中训练一套**通用、可扩展、装备/地形感知、可零样本泛化至真实生存**的单权重 NvN 近战策略：

1. **严格隔离训练环境**：所有训练与离线评估运行在 4 路隔离集群（`.server-rl2..5`，端口 `8930..8933`），永不触碰正式陪玩服（`.server/`）；
2. **零脚本代打**：推理与评估全程 100% 由神经网络动作头直接输出，禁止任何脚本规则接管走位/挥剑/风筝；Executor 仅做 Sim-to-Real 物理对齐（如 1 格台阶起跳辅助、近身攻击打断进食）；
3. **无人工角色标签**：多智能体分工完全依赖共享权重 + 动态潜角色从观测自涌现；
4. **独立可复现评估**：全部主指标采用固定种子段（`1300000+` / `1500000+` / `1700000+` / `1800000+`）、每场景 50 局、`--random-sides` 镜像换边、确定性 argmax 评估，绝不拿训练期胜率代替独立评估。

---

## 二、通用模型架构演进（717-d → 721-d → 729-d → 1818-d）

整个 Phase 1–4B 沿着**向后兼容 + 零初始化残差扩展**的主线演进，同一推理服务（`scripts/nvn_live_policy_server.py`）可按 checkpoint 元数据无缝加载任意一代权重：

```mermaid
flowchart TB
    O1["717-d Ego-Centric 实体集合\nself(7) + 7×Entity(101) + team(3)"] --> ATT["EntityAttentionEncoder\n(4-Head Self-Attention)"]
    O2["12-d selfEquip\n盾/武器/护甲/冷却/4向障碍/食物/饱食度/举盾/受击"] -->|"零初始化 Linear"| ATT
    O3["2.5D 9×11×11 局部网格\n5层高度切片 + 4层语义实体叠加"] --> CNN["SpatialGridEncoder\n3层 3×3 Conv (~24K 参数)\n零初始化 out_proj 残差"]
    ATT --> MERGE["Embedding + 潜角色 Role FiLM\n(num_roles=2, 无槽位硬编码)"]
    CNN --> MERGE
    MERGE --> LSTM["LSTMCell (hidden=128)"]
    LSTM --> PTR["Pointer Target Head\n(任意 N 实体索敌, 屏蔽友军/死槽)"]
    LSTM --> HEADS["7 维离散战术动作头\nfwd / strafe / attack / shield / jump / sprint / use"]
    HEADS --> MASK["物理合法性硬 Mask\n无盾屏蔽 shield=1 · 无食物/满饱食度屏蔽 use=1/2"]
```

### 1. 观测空间设计（`1818-d`）
- **自我中心化（Ego-Centric）实体集合（`717-d`）**：将所有坐标、速度、朝向按 `selfYaw` 旋转至自我坐标系，彻底消除场地朝向偏差；支持最多 7 个动态实体槽位（含敌我玩家、僵尸、骷髅、蜘蛛、苦力怕等），每槽含几何/血量/视线/类型 one-hot/装备/特殊状态（苦力怕引信 `creeperFuse`、骷髅拉弓 `bowDrawn`、来袭弹射物 `projectileNearby`）。
- **12 维自身状态向量 `selfEquip`（Stage 0 从 4-d 扩展至 12-d）**：
  `[has_shield, weapon_tier, armor_tier, attack_cd, obs_front, obs_left, obs_right, obs_back, has_food, food_level, shield_raised, recent_damage]`。
  让模型同时看清武器阶位、护甲、冷却进度、四向贴身障碍、是否有食物、饱食度与瞬时受击。
- **2.5D 高度切片地形网格 + 固定语义实体叠加（`9 × 11 × 11 = 1089-d`，Stage 2）**：
  - **为什么不上重型 AlphaStar Learned Scatter 或纯高程图**：在 12 sps 真实 MC 吞吐下，重型大网格 + 深 ResNet 样本效率过低；纯高程图进入地洞会被天花板破坏，纯射线会漏掉 1 格石柱与浅坑；
  - **MC 原生 2.5D Voxel-as-Channels 方案**：Node/TS 端仅扫 121 格（耗时 `< 0.5ms`）采集 5 层体素高度切片——`floor_solid(y-1)`（识坑/悬崖）、`feet_solid(y)`（1 格可跳台阶）、`head_solid(y+1)`（2 格墙体/挡箭掩体柱）、`ceil_solid(y+2)`（地洞 2 格限高防卡头）、`hazard`（岩浆/火/水/深跌落）；
  - **Python 侧零方差实体叠加**：将 `entities` 投影到 4 个固定语义通道（`enemy_melee`、`enemy_ranged`、`enemy_creeper`、`ally`），超过 5 格的远距目标 clamp 投影至网格边界格保留来袭方向，与 `EntityAttention` 形成**双尺度分工**（CNN 管 ≤5 格微地形与掩体关系，`EntityAttention` 管 6–24 格远距索敌，`mineflayer-pathfinder` 管跨区长距离寻路）。

### 2. 动作空间与物理合法性硬 Mask（`rl/src/mc_rl/entity_pointer.py`）
8 维组合动作 `[target(N+1), forward(3), strafe(3), attack(2), shield(2), jump(2), sprint(2), use(3)]`，其中：
- **举盾物理 Mask**：当 `self_equip[0] < 0.5`（无盾）时，将 `action_logits[3][:, 1]` 置 `-1e4`，确保训练与推理零无效举盾；
- **进食物理 Mask（Stage 2D 关键突破）**：当 `has_food < 0.5` 或 `food_level >= 0.98` 时，将 `action_logits[6][:, 1:3]` 置 `-1e4`。
  - **原因**：在未加 mask 的 Stage 2C 中，约 75% 训练步无食物或满饱食度，持续压低 `use=1` logit 导致确定性评测输出 `use=0.0%`；加物理 mask 后，不可进食步对 `action_heads[6]` 梯度严格为 `0`，仅在“有食物且未满饱食度”步产生 100% 纯净学习信号，确定性吃肉率立刻从 `0%` 跃升至 `44%`。

---

## 三、训练方法论与核心工程踩坑复盘

### 1. 渐进式热启动与防遗忘体系（`rl/src/mc_rl/train_shared_nvn.py`）
- **零初始化维度平滑扩展**：`4-d → 12-d selfEquip`（列零填充）与 `spatial_grid: 0 → 11`（`SpatialGridEncoder.out_proj` 零初始化）保证热启动第 0 步与前代策略数学完全等价；
- **分层学习率 + `--kl-ref` 主干锚定**：升级 2.5D CNN 与解锁 `use` 头时，基础主干用低学习率（`1.5e-5`）并经 `--kl-ref` 直接锚定 `Solo-Kite-v1` 的 `(fwd, strafe, atk, jmp, spr)` 分布（`kl_coef=0.06`, `ent_coef=0.004`），同时给 `spatial_encoder` 5× LR、`action_heads[6]` 10× LR，并保留 **31% `2v2` 全装备/双怪回放**，彻底解决了 Stage 2C 的 `sprint` 漂移与 `gear` 遗忘问题；
- **结构化域随机化（仅随机可观测开局条件）**：随机刷新距离（`2.8–6.5` 格）、1vN 残血开局（`10–16 HP`）、半包围侧翼刷新（`flankSpawn`）与竞技场地形混合（`flat 20% / micro 55% / cave 25%`，每局 RCON 生成与局末自动清理）。

### 2. 实战奖励 Shaping（全部基于可观测物理状态）
- **少打多质心风筝 & 反包夹（Stage 1）**：提高承伤惩罚（`taken_coef=1.15–1.25`），近战怪群冷却期远离质心、冷却就绪贴身挥剑；被 ≥2 个敌人呈 `>120°` 夹角包夹时持续施压；苦力怕点燃引信后奖励急速拉距；面对弓手（骷髅）奖励主动近身压制；
- **安全窗口吃肉续航（Stage 2）**：残血且处于安全窗口（最近敌 `>3.2` 格或掩体遮挡 `visible == 0`）触发 `use=1`、真实吃下牛排饱食度上升与饱和度回血均给正向信用；贴脸 `<2.4` 格硬吃挨打给惩罚。

### 3. 四次高价值底层踩坑复盘（直接决定成败）
1. **`tools/combat-rules.mjs` 仅放行铁剑 Bug（Stage 0）**：原 `checkAttack` 硬编码 `weaponName !== 'iron_sword'` 即判 `no_weapon`，导致木剑/石剑/斧头测试全员 `0` 输出；修复后放行全部 `*_sword / *_axe / trident / mace / null`，立即解锁低配武器训练。
2. **持按 `use=1` 概率连乘崩塌 → Toggle 进食语义（Stage 2）**：原版吃牛排需持续 32 tick（16 步），按每步独立采样 `0.18^16 ≈ 10^-12` 永远吃不完；改为 `0=保持, 1=开始吃, 2=主动取消` 的 toggle 状态机（近身挥剑或举盾自动打断），配合重置 `action_heads[6]` 权重（`std=0.02`，取消偏置 `-2.2`）使单次触发即可完整吃完。
3. **原版饱食度与 `naturalRegeneration` 隐蔽陷阱（Stage 2）**：`hunger 1 40` 6 tick 仅消耗 `0.3/5.0` 隐藏饱和度，`bot.food` 仍为 `20.0` 导致无法进食；同时训练世界曾关闭 `naturalRegeneration`，导致吃牛排不回血。修复为循环降饥饿至 `<= 16` 并按局自动切换 `gamerule naturalRegeneration true/false`，实测单块牛排真实回血 `12.0 → 19.53 HP`。
4. **旧权重残余导致 `--unlock-use` 失效（Stage 2D）**：仅将 `action_heads[6].weight` 乘 `0.25` 时，`W[0]@h - W[1]@h` 仍残留 `+4.2`，把初始 `use=1` 锁死在 `1.4%`；改为重新正态初始化 `action_heads[6].weight` 后，20 updates 内即涌现出“拉距/掩体后 `use=1`（94.7%），贴脸优先作战”的策略分化。

---

## 四、四代冻结资产演进与 `Solo-Kite-v2` 完整 1,600 局结果

### 1. 跨阶段总览（50-Seed 固定配置，`--random-sides`，确定性评估）

| 阶段 / 冻结资产 | 架构核心 | `scale` (400 局) | `gear` (400 局) | `solo_pack` (400 局) | `terrain_sustain` (400 局) |
|---|---|---:|---:|---:|---:|
| Phase 1–2 `CTDE-Tactical-v1` | 双 Actor + 7 项 P0 修复 + 自涌现分工 | 92.25% (PvP 91.7%) | — | — | — |
| Phase 3A `Shared-Role-v1` | 717-d 单权重动态潜角色（`num_roles=2`） | 94.50% (PvP 95.7%) | — | — | — |
| Phase 3B `Equip-Kite-v1` | 721-d 自身装备感知 + 无盾硬屏蔽 | — | **97.25%** | 23.25% (93/400) | — |
| Stage 1 `Solo-Kite-v1` | 729-d 12-d `selfEquip` + 质心风筝/反包夹 | — | 95.00% | 71.00% (284/400) | 62.25% (249/400) |
| **Stage 2D+3 `Solo-Kite-v2`** | **1818-d 2.5D 网格 CNN + 物理 `use` Mask + 吃肉** | **95.50%** (382/400) | **92.75%** (371/400) | **73.00%** (292/400) | **68.75%** (275/400) |

### 2. `Solo-Kite-v2` 四套 1,600 局细分成绩单

#### A. `solo_pack`（1vN 差装备怪群，种子 `1700000+`，有武器 350 局 **83.43%**）

| 场景（各 50 局） | `Equip-Kite-v1` | `Solo-Kite-v1` | **`Solo-Kite-v2`** | 均承伤 | 关键亮点 |
|---|---:|---:|---:|---:|---|
| `1v2_stone_noshield_z2`（石剑双僵） | 12.0% | 100.0% | **100.0%** | **1.56** | 历史最低承伤 |
| `1v2_wood_noshield_z2`（木剑双僵） | 0.0% | 94.0% | **100.0%** | **2.22** | 较老版 +100pp |
| `1v4_sword_noshield_horde`（1v4 尸潮） | 0.0% | 66.0% | **92.0%** | **6.30** | 较 v1 +26pp |
| `1v2_stone_creeper_zombie`（苦+僵） | 80.0% | 96.0% | **94.0%** | **8.06** | 主动躲引信爆炸 |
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

#### C. `scale`（2v2–4v4 多人规模，**95.50% = 382W / 18L / 0D**）与 `gear`（全装备，**92.75% = 371W / 29L / 0D**）
- **`scale`（零 3v3/4v4 训练零样本泛化）**：`2v2_standard` **100%**、`3v3_standard` **100%**、`2v2_fair_iron` **100%**、`4v4_standard` **98%**、`3v3_player_2mob` **96%**、`2v2_aggressive` **92%**、`3v3_aggressive` **90%**、`4v4_fair_iron` **88%**；
- **`gear`**：`2v2_sword` **100%**、`2v2_default` **100%**、`3v3_default` **98%**、`1v1_bare` **98%**、`1v1_sword` **96%**、`2v2_sword_vs_2mob` **92%**、`2v2_iron_noshield` **86%**、`2v2_bare` **72%**；6 个无盾场景举盾率与 `use` 均为 **`0.0%`**。

---

## 五、当前边界与后续演进方向

1. **吃肉时机精细化**：当前残血与满血且略饿时的进食概率接近（虽有近身挥剑自动打断兜底），后续可增加 `is_eating` 状态位并强化满血进食惩罚，将残血食物局推向 65%+；
2. **带盾主动格挡**：当前模型在带盾局偏向纯高机动走位拉扯（虽 2v2/3v3 仍 100%/98%），面对多只骷髅齐射时增加箭矢格挡激励可进一步降低承伤；
3. **Phase 5 我方远程弓箭（零观测返工）**：`2.5D 9×11×11` 掩体网格 + `EntityAttention` 双尺度架构已完整定型，后续引入我方持弓装备、抛物线瞄准辅助与 `use` 蓄力松箭语义即可直接训练“掩体后拉弓 → 探头放箭 → 缩回掩体”。

---

## 六、冻结资产校验与一键复现

```bash
# 校验冻结模型与四套 1,600 局评估摘要 SHA-256
cd artifacts/nvn-solo-kite-v2 && shasum -a 256 -c SHA256SUMS

# 启动默认实时推理服务（127.0.0.1:8940，打印 self_equip=12 spatial_grid=11）
node tools/start-nvn-policy.mjs

# 离线 4 路集群复现 50-seed 评估（先启动 scripts/nvn_cluster.py --shards 4）
rl/.venv/bin/python -u scripts/eval_nvn_scale_suite.py \
  --policy artifacts/nvn-solo-kite-v2/policy.pt \
  --preset terrain_sustain --episodes 50 \
  --out-dir rl/runs/nvn-ego/repro-terrain-sustain
```
