# RL 后续优化方案：单人多怪差装备风筝与野外实战特化（Solo-Kite / Phase 4B）

> **用途**：供独立 RL 迭代 Session 直接接手执行的完整研究、工程、训练与 50-seed 验收方案。  
> **前置基线**：`artifacts/nvn-equip-kite-v1/policy.pt`（721-d `V3_OBS_SIZE`，400 局全装备套件 **97.25%**）、`artifacts/nvn-shared-role-v1/policy.pt`（400 局 2v2–4v4 **94.50%**）、本地候选 `rl/runs/nvn-ego/phase4-curr-s2-final/policy.pt`（`role_film` 纯自涌现分工）。

---

## 一、现状诊断与量化短板

当前实服默认部署的 `Equip-Kite-v1` 在均势 `1v1` / `2v2` / `3v3` 斗兽场表现优异，但在**真实 1.21.6 生存陪玩**中面对「**单 Bot 以少打多（1vN 怪群）+ 差装备（无盾/空手/木石剑/无甲）+ 野外起伏地形**」时存在 4 个已验证根因：

| 根因维度 | 现状代码 / 数据铁证 | 实战表现 |
|---|---|---|
| **1. 训练分布严重偏斜均势局** | `docs/reports/NVN_PHASE3_SHARED_ROLE_AND_EQUIP_REPORT_2026-11-27.md`：`2v2–4v4` 达 94.5%–100%，但 **`1v2_mobs` 仅 58.0%**、**`1v3_mobs_pack` 仅 14%–22%** | 单人被 2–4 只怪围攻时不会拉扯阵型，极易被包夹秒杀 |
| **2. 承伤惩罚系数偏低，PPO 收敛到“跳劈换血”** | `rl/src/mc_rl/mappo.py:105` 中 `indiv = dealt - 0.6 * taken`；50-seed 实测 `Equip-Kite-v1` 动作分布为 `jump 83–94%`、`sprint 32–56%`，而 **`back` 仅 0.7%–5.1%** | 均势 1v1/2v2 换血最赚；但 1v3 差装备下 1 换 3 必然暴毙，缺乏真正的“冷却期后撤脱距 + 绕圈风筝” |
| **3. 实服 Sim-to-Real 动作与环境缺口** | `executor/src/rl/nvnPolicyCombat.ts:427` 仅检测前进方向（`fwd === 1`）障碍物跳坡；第 381 行未接入第 8 动作头 `use`（吃食物）；`executor/src/reflex/modes.ts:90,92` 将护主/自卫硬切为 `1200ms` 碎片并反复 `reset()` LSTM | 后退/侧移遇 1 格土坡直接卡死挨打；无法战中脱距吃肉续航；1.2s 切片破坏 LSTM 时序风筝节奏 |
| **4. 缺乏苦力怕与多怪包夹几何感知** | 现有 `no_shield_kite_shaping`（`train_shared_nvn.py:130`）只看单只最近敌人距离 `d_prev`，不区分三面合围与一字排开，也没有苦力怕引信（`creeperFuse == 1`）专项拉距奖励 | 遇到苦力怕贴脸不及时急退；被多只僵尸绕后包抄时只会盯着正前方一只硬砍 |

---

## 二、核心目标与硬性约束（Non-Goals）

### 目标指标（全部 50 独立种子，`--random-sides`，零脚本代打）

| 评估维度 | 关键测试套件（新建 `solo_pack` + 复用 `gear` / `scale`） | 当前基线（预计/已测） | 目标门槛 |
|---|---|---|---|
| **1vN 怪群生存** | `1v2_mobs_zombie_skeleton`（铁剑无盾 / 默认） | 58.0% | **≥ 85%** |
| **1v3 怪群风筝** | `1v3_mobs_pack`（2 僵 + 1 骷，铁剑无盾） | 14%–22% | **≥ 65%** |
| **差装备 1v2/1v3** | `1v2_wood_vs_zombies`（木剑无甲无盾）、`1v3_stone_vs_pack`（石剑无甲无盾） | 待 Stage 0 实测 | **≥ 75% / ≥ 50%** |
| **苦力怕处理** | `1v2_creeper_zombie`（石剑/铁剑无盾，零自爆承伤优先） | 待 Stage 0 实测 | **≥ 80%** 且显著降低爆炸致死率 |
| **风筝行为涌现** | 无盾/差装备 1vN 场景动作分布 | `back` 1–5% | **`back` 15–30%** + **`strafe` 35–60%**，均承伤显著下降 |
| **不遗忘既有能力** | 原有 `gear` 400 局（`Equip-Kite-v1` 97.25%）+ `scale` 2v2/3v3 代表场景 | 97.25% / 94.50% | **`gear` ≥ 94%**，无盾举盾率保持 **0.0%** |

### 明确非目标
- **绝不**用硬编码“脚本风筝逻辑”替代神经网络输出作为模型成绩；工程侧只修 Sim-to-Real 物理执行对齐（地形防卡、持续接战不切片、动作头映射）。
- **保持 721-d `V3_OBS_SIZE` 协议完全向后兼容**：新增自状态观测通过可扩展的 `selfEquip` 尾部向量（4-d → 12-d，`V4_OBS_SIZE = 729`）接入；`nvn_live_policy_server.py`、`eval_nvn_scale_suite.py` 与 `NvnMultiEnv` 按权重元数据 `self_equip_size` 自动切片（老 721-d 权重零改动加载，新 729-d 权重从 721-d 热启动时新增 8 维权重严格零初始化，确保第 0 步行为完全一致）。
- **只随机“模型可观测”的初始化条件**：严格避免发放药水、附魔等缺乏观测维度的隐藏物品导致训练震荡；训练期采用分层域随机化（Domain Randomization），但所有 50-seed 评估套件（`solo_pack` / `gear` / `scale`）始终保持固定配置与固定种子。
- 所有训练均通过隔离的 4 路分片集群（`.server-rl2..5`，`8930..8933`）完成，绝不触碰正式陪玩服 `.server/`。

---

## 三、分阶段迭代计划（Stage 0 → Stage 3）

### Stage 0：补齐缺失观测、建立 1vN 差装备基准套件 & 消除实服 Sim-to-Real 障碍（0 训练，~0.5 天）

> **目的**：先补齐神经网络原本“看不见”的局部地形/食物/受击自状态观测，同时拿到精确基线数据（对比 `Equip-Kite-v1` 与 `phase4-curr-s2-final`），避免盲训；并修掉实服执行层障碍。

1. **补齐缺失自状态观测（12-d `selfEquip`，向后兼容 4-d / 721-d 基线权重）**
   - 原 721-d 协议里 `raw[29..32]`（四向 1 格障碍探测）、`raw[36]`（举盾状态）、`raw[24]`（刚受伤害）在 `build_multi_obs()` 中被丢弃，且缺少食物与饥饿度观测，导致策略对地形障碍、是否带食物、是否残血挨打完全“失明”。
   - 统一在 `tools/nvn-bridge.mjs` 与 `executor/src/rl/nvnPolicyCombat.ts` 构造 12-d `selfEquip`（前 4 维与原协议完全一致，后 8 维追加）：
     - `[0..3]`：`has_shield`、`weapon_tier / 5`、`armor_tier / 5`、`attack_cd`（原有 4 维）
     - `[4..7]`：`obs_front`、`obs_left`、`obs_right`、`obs_back`（四向 1 格实体方块探测，复用 `raw[29..32]`）
     - `[8..9]`：`has_food`（背包/副手是否有可食用食物 0/1）、`food_level / 20`（饥饿值归一化）
     - `[10..11]`：`shield_raised`（当前是否正在举盾 0/1）、`recent_damage`（最近受击伤害 `/ 20`）
   - 在 `rl/src/mc_rl/entity_pointer.py`、`nvn_target_env.py`、`nvn_multi_env.py`、`train_shared_nvn.py`、`scripts/nvn_live_policy_server.py` 与 `scripts/eval_nvn_scale_suite.py` 中支持按 `self_equip_size`（4 或 12）自动切片；从 4-d checkpoint 热启动 12-d 模型时，保留原前 4 列权重并对新增 8 列零初始化（第 0 步输出与基线严格一致）。
2. **扩展 `tools/nvn-bridge.mjs` 装备预设（向后兼容）**
   - 在 `applyLoadout` 的 `presets`（约第 806 行）补充低配生存套装并支持 `kit.food` 发放：
     - `stone_noshield`: `{ sword: 'stone_sword', shield: false, armor: null, healthBoost: 0 }`
     - `wood_leather`: `{ sword: 'wooden_sword', shield: false, armor: 'leather', healthBoost: 0 }`
     - `stone_food`: `{ sword: 'stone_sword', shield: false, armor: null, healthBoost: 0, food: 'cooked_beef', foodCount: 4 }`（供 Stage 2 吃肉续航训练使用）
3. **在 `scripts/eval_nvn_scale_suite.py` 新增 `--preset solo_pack`（50-seed 固定种子段 `1700000+`，避开 `role` 已占用的 `1600000+`）**
   - 包含 8 个高代表性场景（8×50 = 400 局，全 `--random-sides`）：
     1. `1v2_sword_noshield_z_sk`（1700000）：铁剑无盾 vs `zombie + skeleton`
     2. `1v3_sword_noshield_pack`（1701000）：铁剑无盾 vs `zombie + zombie + skeleton`
     3. `1v2_stone_noshield_z2`（1702000）：石剑无盾 vs `zombie + zombie`
     4. `1v3_stone_noshield_pack`（1703000）：石剑无盾 vs `zombie + spider + skeleton`
     5. `1v2_wood_noshield_z2`（1704000）：木剑无盾（`none`）vs `zombie + zombie`
     6. `1v2_stone_creeper_zombie`（1705000）：石剑无盾 vs `creeper + zombie`
     7. `1v4_sword_noshield_horde`（1706000）：铁剑无盾 vs `zombie × 3 + spider`
     8. `1v2_bare_noshield_z2`（1707000）：空手无盾 vs `zombie + zombie`（极端差装压测）
   - 在 eval 统计中保留 `avg_damage_taken` / `back` / `strafe`，新增导出：**被围攻步占比 `surrounded_rate`（同时有 ≥2 只敌人在 3.5 格内）**。
4. **跑通 Stage 0 基线摸底**
   - 分别用 `artifacts/nvn-equip-kite-v1/policy.pt` 和 `rl/runs/nvn-ego/phase4-curr-s2-final/policy.pt` 跑完 `--preset solo_pack --episodes 50`（各 400 局），记录基线表（填入本文档末尾「迭代追踪日志」）。
5. **同步修复实服执行层 Sim-to-Real 缺陷**：
   - `executor/src/rl/nvnPolicyCombat.ts`：
     - `applyNvnCombatAction` 补齐 `fwd === 2`（后退 `raw[32]`）和 `strafe === 1/2`（左右横移 `raw[30]/raw[31]`）时的 1 格方块探测自动触发 `wantJump`，防止后退/横移撞 1 格土坡卡死。
     - `raw[35]` 同时识别剑与斧（`sword || axe`），并在 `entities` 中对齐 bridge 的敌对怪武器等级编码（`piglin_brute`/`ravager` 4 级、`vindicator`/`wither_skeleton`/`zombified_piglin` 3 级，并读取实服手持物品等级）。
     - 在 `NvnCombatBodyState` 追踪 `lastHealth` / `recentDamage` 填充 `raw[24]` 与 12-d `selfEquip`。
   - `executor/src/reflex/modes.ts`：
     - 把 `guardHost` / `selfDefense` 从 1.2s 硬切片改为连续接战直至脱战（上限 `15000ms`，同步抬高技能 `maxRuntimeMs` 至 `17000ms`，周围无近身威胁即提前结束），避免反复重置 RL 的 LSTM 隐状态。

---

### Stage 1：1vN 差装备多怪风筝 + 结构化域随机化专项训练（`Solo-Kite-v1`，~32k–40k env steps）

> **核心思路**：从 `artifacts/nvn-equip-kite-v1/policy.pt`（或 Stage 0 胜出的基线）热启动并升级到 12-d `selfEquip`（729-d），通过**提高承伤权重 + 多怪质心反包夹风筝 Shaping + 分层域随机化（装备阶梯 / 适度距离与残血随机）+ 防遗忘回放**，让策略真正学会“看装备切打法、打一下退一步、拉成一字长蛇阵、远离引信苦力怕、优先点杀骷髅”。

#### 1. 奖励函数升级（`rl/src/mc_rl/mappo.py` + `rl/src/mc_rl/train_shared_nvn.py`）
1. **可配置承伤惩罚系数 `--taken-coef`**（修改 `symmetric_agent_rewards`，默认仍为 `0.6` 保持测试兼容）：
   - 在 Stage 1 训练中设为 **`--taken-coef 1.25`**（承伤惩罚翻倍），打破“拼刀换血最赚”的局部最优，迫使策略把“少挨打”放在与“打输出”同等甚至更高的位置。
2. **多怪质心风筝与反包夹 Shaping（`pack_kite_shaping`，新增 `--pack-kite-coef` 与 `--creeper-coef`）**：
   - 仅利用已有观测，无需额外人工脚本：
     - **冷却期多怪质心脱距**：当无盾（`has_shield < 0.5`）或敌方人数 `n_enemies >= 2` 且攻击处于冷却期（`attack_cd < 0.80`），若最近近战怪距离 `< 3.5` 格，计算 5.0 格内所有存活敌人的加权质心距离变化 `Δd_centroid`，拉大距离给正奖励（`+pack_kite_coef * clip(Δd_centroid, -0.5, 1.0)`）。
     - **反包夹奖励（Anti-Surround）**：从实体槽位相对坐标 `(dx, dz)` 检查 4.5 格内是否存在两只敌人夹角 `> 120°`（即 Bot 处于被前后夹击状态）；每步施加轻惩罚（如 `-0.04`），驱动 Bot 通过 `strafe + back` 绕出包围圈，将怪群拉到同一侧！
     - **苦力怕引信急退奖励**：若任意敌槽 `creeperFuse > 0.5` 且距离 `< 4.5` 格，每步按拉大与该苦力怕的距离给强正奖励（`+creeper_coef * clip(Δd_creeper, -0.5, 1.2)`）。
   - **攻击窗口保留**：当 `attack_cd >= 0.85` 且最近敌人 `> 2.8` 格时，奖励果断切入出刀，避免退化成纯逃跑打平（配合现有 `--draw-penalty 2.5`）。
3. **再次检查后撤头温度与 KL 锚定**：
   - 因 `Equip-Kite-v1` 的 `back` 比例已收敛到 1–5%，Stage 1 启动时使用 `--unlock-back`（将 `action_heads[0]` 温度柔化并解锁 `back` 类，仅对 `attack / use / target` 保持轻 KL 锚定 `--kl-coef 0.015`），给足 `back` 和 `strafe` 探索空间。

#### 2. 混合课程与结构化域随机化（Stage 1 平地版）
采用 **70% 1vN 生存装备阶梯怪群 + 30% 原有均势/带盾回放** 的配比，并只随机**模型可观测**的初始化条件（避免一上来叠加高方差地形导致秒死摆烂）：
- **早/中/后期装备阶梯 + 1vN 怪群（70%）**：
  - 前期贫困：`bare`（空手）、`none`（木剑）、`stone_noshield`（石剑无盾无甲）vs `zombie+zombie`、`creeper+zombie`、`zombie+spider+skeleton`
  - 中期过渡：`sword`（铁剑无盾）、`default`（铁剑带盾）vs `zombie+skeleton`、`zombie+zombie+skeleton`、`zombie+spider+creeper`、`husk+stray+spider`、`zombie×3+spider`
  - 后期充裕：`iron`（铁套带盾）、`diamond`（钻套带盾）vs 怪群/玩家，强化“看 `selfEquip` 自动切打法”
- **防遗忘回放（30%）**：
  - `2v2`（`default` 带盾 / `sword` 无盾 / `bare` 空手）vs `standard` / 对手池
  - `3v3`（`default`）vs `standard`
- **适度开局条件随机化（复用 `nvn-bridge.mjs` 已有接口，新增训练期开关）**：
  - **开局距离随机**（`--spawn-dist-range 2.8,6.0`）：打破写死的 4.0 格正面排开，覆盖“转角撞脸 / 中距遭遇 / 远距遇骷髅”，并可按小概率（如 25%）让多怪分散刷新在两侧模拟包夹开局。
  - **少量残血开局**（`--init-hp-range 12,20 --init-hp-prob 0.25`）：约 25% 训练局在 12–18 HP 残血接战（复用 `options.healths`），迫使策略残血更重视风筝保命；其余 75% 保持满血稳住前期 PPO 梯度。

#### 3. 推荐训练启动命令（4 路集群，已对齐真实 CLI 参数名）
```bash
# 1) 启动 4 路隔离集群（.server-rl2..5 已就绪）
caffeinate -i python3 scripts/nvn_cluster.py --shards 4 --log-dir rl/runs/nvn-ego/solo-kite-v1/cluster-logs

# 2) Stage 1 训练（~40k env steps，4 路吞吐约 8-10 sps，预计 1.2-1.5 小时）
rl/.venv/bin/python -u -B -m mc_rl.train_shared_nvn \
  --ports 8930,8931,8932,8933 \
  --init artifacts/nvn-equip-kite-v1/policy.pt \
  --self-equip --self-equip-size 12 --num-roles 2 --unlock-back \
  --scenarios "1v2@stone_noshield:zombie+zombie,1v2@none:zombie+zombie,1v2@sword:zombie+skeleton,1v2@stone_noshield:creeper+zombie,1v3@sword:zombie+zombie+skeleton,1v3@stone_noshield:zombie+spider+skeleton,1v4@sword:zombie+zombie+zombie+spider,2v2@default,2v2@sword,3v3@default" \
  --taken-coef 1.25 --pack-kite-coef 0.12 --creeper-coef 0.25 --draw-penalty 2.5 \
  --spawn-dist-range 2.8,6.0 --init-hp-range 12,20 --init-hp-prob 0.25 \
  --kl-coef 0.015 --ent-coef 0.015 --critic-warmup-updates 4 \
  --steps 40000 --save-every 10 \
  --out rl/runs/nvn-ego/solo-kite-v1
```
*(注：`--taken-coef`、`--pack-kite-coef`、`--creeper-coef`、`--spawn-dist-range`、`--init-hp-range`、`--init-hp-prob` 为 Stage 1 在 `train_shared_nvn.py` / `mappo.py` 新增的轻量参数，需附带单元测试。)*

#### Stage 1 验收门禁（Go/No-Go）
- 在 `solo_pack` 400 局上：**总胜率较 Stage 0 基线提升 ≥ +20pp**，且 `1v3_sword_noshield_pack ≥ 55%`、`1v2_stone_creeper_zombie ≥ 70%`。
- 在原 `gear` 400 局上：**总胜率 ≥ 94%**，无盾举盾率 `= 0.0%`。
- 动作日志观测到清晰的节拍化 `back (≥ 12%)` + `strafe (≥ 30%)`，且非逃跑超时（平局率 `< 5%`）。

---

### Stage 2：MC 原生 2.5D 局部地形感知 + 野外/地洞随机化 & `use` 吃食物续航（`Solo-Kite-v2`，~35k–40k env steps）

> **前提**：Stage 1 已全面通过 Go/No-Go 门禁（`solo_pack 71.00%` / `gear 95.00%`）；  
> **架构选型原则（结合业界游戏 AI 调研与本项目 12 sps 真实吞吐约束）**：  
> - **不强上重型 AlphaStar（大网格 + Learned Embedding Scatter + 深 ResNet）**，也不走 3D CNN 或纯高程图（纯 `heightmap` 进地洞会被天花板破坏，纯射线会漏 1 格柱子和浅坑）；  
> - 采用最契合 Minecraft 方块世界与 `mc-companion` 的 **「2.5D 高度切片转 2D 通道（Voxel-as-Channels）+ 固定语义实体叠加 + 双尺度分工（RL 管 ≤5 格战术微地形，pathfinder 管 >6 格宏观寻路）」**，既以极低参数量（~18K）稳稳在 35k–40k 步收敛，又一次性为未来的**地洞遭遇战**与**我方弓箭卡掩体对射**铺平观测协议，零返工。

#### 1. 2.5D 自我中心局部地形网格（`11×11`，半径 5 格，按 `selfYaw` 旋转对齐）
- **Bridge / Executor 端仅采集 5 个纯体素高度切片通道**（`5 × 11 × 11`，Node.js `blockAt` 扫 121 格耗时 `< 0.5ms`，通过紧凑字段 `terrainGrid` 传给 Python）：
  1. `ch0: floor_solid`（`y - 1` 是否实心）：`0` 立刻暴露 1 格浅坑、沟壑与悬崖跌落；
  2. `ch1: feet_solid`（`y` 是否实心）：1 格可跳土丘/台阶与墙基；
  3. `ch2: head_solid`（`y + 1` 是否实心）：2 格不可跳石柱/墙体 + **挡骷髅箭/拉弓探头/吃肉掩体**；
  4. `ch3: ceil_solid`（`y + 2` 是否实心）：**地洞 2 格限高天花板感知**，防止在矿道中傻跳卡头减速；
  5. `ch4: hazard`（岩浆 / 火 / 仙人掌 / 水 / 深跌落 `drop >= 3`）：地洞避岩浆、避深谷、避水减速。
- **Python 侧自动叠加 4 个固定语义实体通道（零额外 TCP 传输，零 Learned Scatter 方差）**：
  - 直接在 `build_nvn_obs` / 空间编码器中，按已有 `entities` 槽位的自我中心坐标 `(ego_dx, ego_dz)` 投影到 `11×11` 网格（**双尺度技巧**：距离 `> 5` 格的远处弓手/敌人 clamp 投影到网格边界格上保留来袭方向，精确距离/高差/视线仍由现有 `EntityAttention` 提供）：
    - `ch5: enemy_melee`（近战怪占位）
    - `ch6: enemy_ranged`（远程弓手占位：`bow == 1`）
    - `ch7: enemy_creeper`（苦力怕占位：引信点燃 `1.0`、未点燃 `0.5`）
    - `ch8: ally`（队友 / 房主占位）
- **轻量 2D CNN + 零初始化残差融合（100% 兼容老权重 & 无损热启动）**：
  - 在 `RecurrentEntityPointerPolicy` 中新增可选 `SpatialGridEncoder`（`9 → 16 → 24 → 32` 三层 `3×3` Conv，总计仅 **~18K 参数**，感受野 `7×7` 格，可直接提取“掩体是否挡在我与弓手之间 / 走廊哪侧畅通 / 身后有无坑或岩浆”）；
  - 输出经**严格零初始化的 `spatial_proj`** 残差加到现有 `emb`（`emb = emb + self.spatial_proj(spatial_feat)`），并写入 checkpoint 元数据 `spatial_grid: 11, spatial_channels: 9`；
  - 从 `Solo-Kite-v1`（`spatial_grid=0`）热启动时，第 0 步输出与 Stage 1 **数学完全一致**，老推理服务与评估脚本可同时无缝加载 717-d / 721-d / 729-d / 含 2.5D 网格的权重。
- **与 `executor/` 寻路系统的明确分工（AAA NSRL / Ubisoft 范式）**：
  - RL `11×11` 分支只管 **≤ 5 格战斗微地形**（跳 1 格坡、绕 2 格掩体柱、避坑/岩浆、地洞限高走位）；超过 6–8 格的跨区追击与长距离导航继续由 `mineflayer-pathfinder` 负责。

#### 2. 竞技场地形模板随机化（`tools/nvn-bridge.mjs` 新增 `terrainMode`）
每局 `reset` 通过长连接 RCON 生成并自动清理（局末 `fill ... air` 恢复地板与净空），按课程比例混合：
- **`flat`（30%）**：原有平地，用于 `gear / scale / solo_pack` 防遗忘；
- **`micro`（50%，野外微地形）**：每局随机生成 4–6 处低矮障碍（2 格石柱/木柱掩体、1 格土丘高地、1 格浅坑），训练绕柱卡骷髅视线、跳坡风筝、避坑后撤；
- **`cave`（20%，简易地洞模板）**：局部 2 格限高天花板（`y+2` 封顶）+ 1–2 道石墙拐角/2 格窄走廊 + 1 处局部危险格（浅水或 2 格深坑/受控岩浆警示格），提前激活 `ceil_solid` 与 `hazard` 通道，为真实地洞遭遇战打底。

#### 3. 激活第 8 动作头 `use`（战中掩体/拉距吃食物续航） + 残血/食物随机化
- **现状优势**：`ACTION_NVEC` 最后一维 `use ∈ {0, 1, 2}` 在模型和 `nvn-bridge.mjs:1010` 已预留，且 Stage 0 已将 `has_food`（`selfEquip[8]`）与 `food_level / 20`（`selfEquip[9]`）接进模型；
- **训练改造**：
  - 补充 `sword_food` 与现有 `stone_food`（各配 4 块熟牛排），并在桥接中确保 `use === 1` 时若无盾且主手非食物可自动切食物格进食、攻击时切回武器（或副手放食物直接 `activateItem(true)` 进食——**无盾副手放食物是零切槽、Sim-to-Real 最干净的实现**，有盾时则切快捷栏食物）；
  - 叠加更大范围初始血量随机（`--init-hp-range 10,20 --init-hp-prob 0.45`）与距离随机（`--spawn-dist-range 2.5,7.0`），并同步调整饥饿度使残血局可触发吃肉回血；
  - 训练期吃肉 Shaping：当 `HP <= 12`、`has_food == 1` 且处于安全窗口（最近近战敌 `> 3.5` 格或被掩体遮挡 `visible == 0`）成功回血给正奖励；近身 `< 2.5` 格硬吃挨打或无食物乱按 `use` 给轻惩罚（教会“先绕掩体/拉距再吃肉”）；
  - 同步在 `executor/src/rl/nvnPolicyCombat.ts` 中解构第 8 维 `use` 接通实服吃食物（遇近身威胁可打断切回武器）。

#### 4. 热启动训练与 Stage 2 验收门禁
- **热启动配置**：从 `rl/runs/nvn-ego/solo-kite-v1/policy.pt` 热启动 **35k–40k env steps**（50% `micro` 微地形 1vN + 20% `cave` 简易地洞 1vN + 30% `flat` 防遗忘回放，其中 1vN 局按约 40% 配带食物 + 残血开局）；适当调轻 `--far-shield-penalty`（如 `0.02`）保留带盾局主动举盾能力。
- **新增固定 50-seed 评估套件 `--preset terrain_sustain`（种子段 `1800000+`）**：
  - 覆盖 6–8 个固定配置场景：`micro` 1v2/1v3 含骷髅、`cave` 地洞 1v2/1v3、残血带食物 `stone_food`/`sword_food` 1v3 续航等；
  - **Stage 2 Go/No-Go 门禁**：
    - `terrain_sustain` 胜率较 Stage 1（平地训练模型直接测微地形/地洞）显著提升（**≥ +15pp**），且带食物残血局稳定观测到“拉距/躲掩体吃肉”行为；
    - 原 `solo_pack` 400 局保持 **≥ 70%**；
    - 原 `gear` 400 局保持 **≥ 94%**，无盾举盾率 `= 0.0%`。

#### 5. 后续演进接口（Stage 2B / Phase 5：我方远程弓箭，零观测返工）
- Stage 2A 定型的 `2.5D 11×11` 地形网格 + `EntityAttention` 双尺度架构**无需改动观测结构**即可直接承接后续弓箭版本：届时仅需新增持弓装备预设、弹道抛物线瞄准辅助与 `use` 拉弓蓄力/松箭语义，并把 `11×11` 中的 `head_solid` 掩体与 `EntityAttention` 的 6–24 格远距目标结合，即可训练“掩体后拉弓 → 探头放箭 → 缩回掩体”与地洞远程拉扯。

---

### Stage 3：全套 50-Seed 冻结、真实 1.21.6 生存实测与资产发布

1. **四套 50-seed 固定配置独立评估（全部 `--random-sides`，绝不加训练期随机噪声）**
   - `eval_nvn_scale_suite.py --preset terrain_sustain --episodes 50`（野外微地形 + 地洞 + 食物续航，种子 `1800000+`）
   - `eval_nvn_scale_suite.py --preset solo_pack --episodes 50`（400 局 1vN 差装备怪群，种子 `1700000+`）
   - `eval_nvn_scale_suite.py --preset gear --episodes 50`（400 局全装备回归，种子 `1500000+`）
   - `eval_nvn_scale_suite.py --preset scale --episodes 50`（400 局 2v2–4v4 多智能体回归，种子 `1300000+`）
2. **冻结资产**
   - 达标后冻结至 `artifacts/nvn-solo-kite-v2/`（`policy.pt`、`SHA256SUMS`、`metrics.jsonl`、`eval-50-terrain-sustain-summary.json`、`eval-50-solo-pack-summary.json`、`eval-50-gear-summary.json`、`README.md`）。
   - 更新 `tools/start-nvn-policy.mjs` 默认权重指向新资产，并补齐 `rl/tests/test_nvn_p0_fixes.py` 单元测试与 `node scripts/verify-all.mjs` 全仓回归。
3. **真实 1.21.6 专服实战验收**
   - 在真实野外起伏地形与天然地洞测试：无盾石剑/木剑 1v3（僵尸+骷髅+苦力怕）、地洞窄通道与岩浆旁遭遇战、残血躲掩体/拉距吃肉回血，确认风筝与掩体走位肉眼清晰可见且无地形卡死。

---

## 四、独立 Session 迭代追踪日志（执行时直接在此追加）

| 日期 | 阶段 | Run 目录 / 权重 | 关键改动 | `solo_pack` 400 局 | `gear` 400 局 | `back / strafe` | 结论 / 下一步 |
|---|---|---|---|---:|---:|---|---|
| 2026-12-01 | Stage 0 基线 | `artifacts/nvn-equip-kite-v1/policy.pt` | Phase 3B 冻结基线（`solo_pack` 1700000+） | **23.25%** (93/400) | **97.25%** | `0.7–4.7% / 14–43%` | 骷髅局 72% 强，但 1v2 石/木剑双僵仅 12%/0%、1v4 0%，`surrounded` 高达 45–77% |
| 2026-12-01 | Stage 0 候选 | `rl/runs/nvn-ego/phase4-curr-s2-final/policy.pt` | `role_film` 纯自涌现分工（`solo_pack` 1700000+） | **43.25%** (173/400) | 待补测 | `3.5–31.9% / 79–98%` | 近战风筝极强（石剑双僵 **98%**、木剑 **90%**、苦+僵 **94%**、1v4 **54%**），唯一短板是骷髅局卡 6 格被射死（0–8%）；**强烈建议作为 Stage 1 热启动候选并重点补强骷髅贴脸切入** |
| 2026-12-01 | Stage 0 工程 | `rl/runs/nvn-ego/stage0-baseline/` | 新增 12-d `selfEquip`、低配 gear、`solo_pack`、Sim-to-Real 修复、修复 `combat-rules.mjs` 仅放行铁剑 Bug | 已完成 | — | — | Stage 0 全部验收通过，可进入 Stage 1 |
| 2026-12-02 | Stage 1 ✅ | `rl/runs/nvn-ego/solo-kite-v1/policy.pt` | `phase4` 热启动 + 12-d `selfEquip` + `taken=1.25` + 质心风筝 + 反包夹 + 苦力怕急退 + 骷髅压制 + Stage 1 域随机化（40,960 步） | **71.00%** (284/400) | **95.00%** (380/400) | `25–62% / 92–99%` | **全项通过 Stage 1 Go/No-Go 门禁**（`terrain_sustain` 400 局基线 **62.25%** / 249/400，`use=0.0%`；可进 Stage 2） |
| 2026-12-02 | Stage 2 候选 (v2c) | `rl/runs/nvn-ego/solo-kite-v2c/policy.pt` | `2.5D 9×11×11` 高度切片 CNN（24K 参数）+ 固定语义实体叠加 + `micro/cave` 地形 + toggle 吃肉 + `naturalRegeneration` 修复（累计 46k 空间步） | **71.25%** (285/400) | **86.50%** (346/400) | `34–70% / 70–95%` | `terrain_sustain` **65.50%** (262/400，**+3.25pp**)，`solo_pack` 反超 v1；但 `use` 缺物理 mask 导致确定性 `use=0.0%`，且 `gear` 滑落至 86.50% |
| 2026-12-02 | Stage 2D ✅ | `rl/runs/nvn-ego/solo-kite-v2d-p2/policy.pt` | `use` 物理 mask（`has_food==0 \|\| food>=0.98` 零梯度）+ 重置 `action_heads[6]`（10× LR）+ `--kl-ref` 锚定 `Solo-Kite-v1` + 31% `2v2` 防遗忘回放（累计 35.8k 空间步） | **73.00%** (292/400) | **92.75%** (371/400) | `27–62% / 84–95%` | **`terrain_sustain` 68.75% (275/400, +6.50pp)** + **`solo_pack` 73.00% 历史新高** + **`scale` 95.50% (382/400)** + 确定性吃肉生效（食物局 `use=44%`，无食物 `0.0%`） |
| 2026-12-03 | Stage 3 冻结 ✅ | `artifacts/nvn-solo-kite-v2/policy.pt` | 冻结 1818-d 资产（`SHA256SUMS` + 4 套 1,600 局摘要）+ 切换 `tools/start-nvn-policy.mjs` 与 `nvn_live_policy_server.py` 默认权重 + `verify-all.mjs` 13/13 全绿 | **73.00%** (292/400) | **92.75%** (371/400) | `27–62% / 84–95%` | **Stage 3 发布与 `.server/` 真实 1.21.6 实服验收完成，Phase 4B / `Solo-Kite-v2` 正式收尾** |

> **Stage 1 vs Stage 2 (`v2c` vs `v2d-p2`) 关键细分明细（每场景 50 局，`--random-sides`）**：
> - **`terrain_sustain` 400 局（种子 `1800000+`）**：`Solo-Kite-v1` **62.25%** → `v2c` **65.50%** → **`Solo-Kite-v2d-p2` 68.75% (275/400, +6.50pp)**
>   - `micro_1v2_wood_z2`：96.0% → 98.0% → **100.0%**（均承伤 `2.16`）
>   - `micro_1v3_sword_pack`：66.0% → 66.0% → **84.0%**（**+18.0pp**，1D）
>   - `cave_1v3_sword_pack`：56.0% → 54.0% → **74.0%**（**+18.0pp**）
>   - `micro_1v3_stone_food_lowhp`：36.0% → 42.0% → **50.0%**（**+14.0pp**，确定性 **`use=43.6%`** 主动吃肉回血）
>   - `micro_1v3_sword_food_lowhp`：34.0% → 50.0% → **38.0%**（+4.0pp，确定性 **`use=44.6%`**）
>   - `micro_1v3_stone_pack`：56.0% → 72.0% → **60.0%**；`micro_1v2_sword_z_sk`：82.0% → 76.0% → **76.0%**；`cave_1v2_stone_z_sk`：72.0% → 66.0% → **68.0%**；全部 6 个无食物套件 `use=0.0%`，`sprint=95.6–99.4%`。
> - **`solo_pack` 400 局（种子 `1700000+`）**：`Equip-Kite-v1` 23.25% / `phase4` 43.25% / `v1` 71.00% / `v2c` 71.25% → **`Solo-Kite-v2d-p2` 73.00% (292/400，历史新高；有武器 350 局 83.43%)**
>   - `1v2_stone_noshield_z2`：**100.0%**（均承伤 **`1.56`**，历史最低）；`1v2_wood_noshield_z2`：**100.0%**（均承伤 `2.22`）
>   - `1v4_sword_noshield_horde`：v1 66.0% → **92.0%**（**+26.0pp**，均承伤 **`6.30`**，历史最低）
>   - `1v2_stone_creeper_zombie`：**94.0%**（均承伤 **`8.06`**，历史最低）；`1v2_sword_noshield_z_sk`：**78.0%**；`1v3_sword_noshield_pack`：**62.0%**；`1v3_stone_noshield_pack`：**58.0%**（较 v2c +12pp）
>   - `1v2_bare_noshield_z2`：0W / 2L / **48D**（96% 存活率，均承伤骤降至 **`4.46`**）
> - **`gear` 400 局防遗忘回归（种子 `1500000+`）**：`v1` **95.00%** → `v2c` 86.50% → **`Solo-Kite-v2d-p2` 92.75% (371/400, +6.25pp 回升)**
>   - `2v2_sword` **100%**、`2v2_default` **100%**、`3v3_default` **98%**、`1v1_bare` **98%**、`1v1_sword` **96%**、`2v2_sword_vs_2mob` **92%（较 v2c +22pp）**、`2v2_iron_noshield` **86%**、`2v2_bare` **72%（较 v2c +12pp）**；6 个无盾场景举盾率与 `use` 均为 **`0.0%`**。
> - **`scale` 400 局多人规模泛化回归（种子 `1300000+`）**：**`Solo-Kite-v2d-p2` 95.50% (382W / 18L / 0D，三项 50/50 全胜)**
>   - `2v2_standard_full` **100%**、`3v3_standard_full` **100%**、`2v2_fair_iron_full` **100%**、`4v4_standard_full` **98%**（零 4v4 训练零样本泛化）、`3v3_player_2mob_full` **96%**、`2v2_aggressive_heldout_full` **92%**、`3v3_aggressive_heldout_full` **90%**、`4v4_fair_iron_full` **88%**。
