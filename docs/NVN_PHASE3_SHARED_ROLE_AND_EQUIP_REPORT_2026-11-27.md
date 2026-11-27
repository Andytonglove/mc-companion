# NvN Phase 3 实验进展、模型方案与复现手册（2026-11-27）

> 本文系统汇总 `mc-companion` 从早期 B1 到 **Phase 3（可变编队单权重潜角色策略 `Shared-Role-v1` + 721 维自身装备感知与无盾风筝策略 `Equip-Kite-v1`）** 的演进路线、模型与训练方案、关键消融发现、全部 50-seed 评估证据，以及完整的一键复现与游戏内实测命令。

---

## 一、项目演进总览

| 阶段 | 里程碑资产 | 核心架构与训练突破 | 关键 50-seed 成果（全 `--random-sides`） |
|---|---|---|---|
| **历史基线** | `artifacts/nvn-b1/` | World-frame 717-d obs + 冻结 A1 + `a2_adapter` BC 冷启动 | 固定 `-x` 侧 2v2 90%，存在严重 Side Bias 与硬编码角色 |
| **Phase 1（P0 + 战术解锁）** | `artifacts/nvn-ctde-tactical-v1/` | 7 项 P0 修复（`ego_centric`、长连接 RCON、2-tick 同步、虚拟 tick 冷却、持盾保持、Critic 预热 + BPTT）+ `--unlock-tactical-heads` + 4 路 EMA-PFSP 双门控 | 双独立 Actor 角色自涌现（A1 侧移 81.2% / A2 举盾 65.0%）；2v2 standard **88%**、anchor **78%**、公平铁甲 **96%** |
| **Phase 2（统一 Bridge 接入 Mob）** | `artifacts/nvn-ctde-tactical-v1/` | 统一 `tools/nvn-bridge.mjs` 与 `tools/nvn-rules.mjs`，支持 14 种原版敌对生物及 `bMobs`/显式混编 | 双 Learner 零样本 Mob & Player+Mob 8×50 局 **93.5%（374W/26L/0D）** |
| **Phase 3A（单权重 2v2–4v4）** | `artifacts/nvn-shared-role-v1/` | 放开 `A1..A4`/`B1..B4` 全员 learner + **单权重动态潜角色（`num_roles=2`）** + 变长 `EntityValueNet` Critic | **1 份权重**通吃 2v2/3v3/4v4，400 局 **94.50%**（纯 PvP **95.71%**，`3v3_standard` 与 `4v4_fair_iron` 双 **100%** 全胜）；零样本 `2v3` PvP **60%**、`2v3` 人怪 **88%** |
| **Phase 3B（装备感知 + 无盾风筝）** | `artifacts/nvn-equip-kite-v1/` | **721 维自身装备与冷却观测 `selfEquip`**（零初始化热启动）+ 无盾硬屏蔽举盾头 + `--unlock-back` 解除 BC 后撤锁死 + `--kite-coef` 无盾风筝 shaping | 8×50 局全装备混合总胜率 **97.25%（389W/11L/0D）**，拿下 `2v2 无盾铁剑`、`2v2 空手`、`1v1 空手`、`2v2 无盾打僵+骷` **四项 100% 全胜** |
| **Phase 4（待推进）** | `executor/` 产品化集成 | 将单权重推理服务回接伴游主链路 + 野外地形/物品栏/吃食物协同 + 正式 1.21.6 专服验收 | 已交付交互式本地旁观斗兽场 `tools/nvn-live-arena.mjs` + `scripts/nvn_live_policy_server.py` 作为实战推理雏形 |

---

## 二、最终模型架构与训练方案

### 1. 网络结构（`RecurrentEntityPointerPolicy`，单权重 ~1.1 MB）

源码见 [rl/src/mc_rl/entity_pointer.py](file:///Users/sharedcare/Projects/mc-companion/rl/src/mc_rl/entity_pointer.py)：

```text
输入观测（局部 Ego-Centric，换边与旋转严格不变）：
  ├─ self_vec (7 维)：血量、距墙距离、距中心半径、剩余时间、落地标志、主目标方位角、前向速度
  ├─ team (3 维)：在场实体数、队友数、当前是否锁敌
  ├─ self_equip (4 维，v3 可选)：[has_shield, weapon_tier, armor_tier, attack_cooldown]
  └─ entities (最多 7 槽 × 101 维)：
       ├─ slot (23 维)：存活、玩家/队友/目标标志、类型标志、相对距离/坐标/速度、方位角、血量、射程、视线、威胁度
       ├─ archetype (58 维)：玩家 + 14+ 原版生物分类与细粒度 one-hot
       ├─ equipment (12 维)：对方武器/护甲/盾/弓/药水
       └─ special (8 维)：苦力怕引信、拉弓状态、附近投射物、集火/仇恨、攻击冷却
           │
           ▼
  EntityAttentionEncoder (hidden=128, 4-head MultiheadAttention + padding mask)
    self_token = self_proj(self_vec) + team_proj(team) [+ zero-init self_equip_proj(self_equip)]
           │
           ▼
  Dynamic Latent Role Branch (num_roles=2)
    role_probs = softmax(role_selector(emb))
    emb = emb + role_probs @ role_embeddings   # 无槽位硬编码，按局势动态选角色
           │
           ▼
  LSTMCell (128) ──► 保持每名智能体独立时序隐状态 (h, c)
           │
           ├─► PointerTargetHead：点积打分 0(无目标) + 1..7 实体槽，自动屏蔽队友与阵亡槽
           └─► 7 个并发动作头：forward(3) / strafe(3) / attack(2) / shield(2) / jump(2) / sprint(2) / use(3)
                 └─ 若 self_equip[0] < 0.5（无盾），shield=1 logit 硬屏蔽为 -1e4（零无效举盾、零 NaN）
```

### 2. 训练方案（[rl/src/mc_rl/train_shared_nvn.py](file:///Users/sharedcare/Projects/mc-companion/rl/src/mc_rl/train_shared_nvn.py)）

- **4 路并行分片集群**（[scripts/nvn_cluster.py](file:///Users/sharedcare/Projects/mc-companion/scripts/nvn_cluster.py)）：4 台隔离 Minecraft 1.21.6 服务端（`.server-rl2..5`，端口 `25568/25578/25588/25598`）+ 4 个 `tools/nvn-bridge.mjs`（TCP `8930..8933`），配合 `caffeinate -i` 防 macOS 休眠，持续吞吐 `7.2–10.2 env-steps/s`（约 `20–30 agent-steps/s`）。
- **变长中心化 Critic（`EntityValueNet`）**：以局部实体注意力编码 + 5 维全局团队统计为输入，支持 `1v1` 到 `4v4` 任意人数无痛混训；前 3–4 个 updates 先做 Critic Warmup（`critic_lr=3e-4`），再放开 Actor 更新。
- **按智能体独立轨迹切片 BPTT**：每名智能体独立计算 GAE（对称个体-团队混合奖励 `alpha=0.5` + 协同奖励 + 平局惩罚 `-2.0`），通过 `build_multi_env_chunks` 严格按分片与回合边界切分 `seq_len=16` 连续序列做 BPTT。
- **统一 EMA-PFSP 对手池**：固定锚点（`min_prob=0.15`）+ 标准脚本（`min_prob=0.45`）+ 每 6 updates 入池历史共享快照（上限 10 员，按 EMA 胜率偏向抽难对手）；非对称或含怪场景自动切标准对手并跳过对手池记分，防止 PFSP 胜率污染。
- **两次关键“BC Logit 坍缩解锁”**：
  1. **`--unlock-tactical-heads`**（Phase 1 / 3A）：解除早期 BC 对 `strafe / shield / jump / sprint` 头的锁死，仅锚定核心基础头。
  2. **`--unlock-back`**（Phase 3B）：实测发现旧权重 `action_heads[0]` 的后撤 logit 被 BC 压死在 **`-9.08`**（概率 `0.002%`）。将 `action_heads[0]` 温度柔和至 `0.35x` 并重置 `back` 行权重后，起手即获得 `~12%` 后撤探索概率，同时只对 `attack / use`（以及 `target`）做 KL 锚定，使训练期后撤率稳定涌现到 `18%–22%`。
- **无盾风筝 Shaping（`--kite-coef`）**：仅在 `has_shield == 0` 时生效——攻击冷却期（`cd < 0.78`）在 3.4 格内后撤脱距给正奖励，冷却就绪（`cd >= 0.85`）压进攻击距离给正奖励，**完全不干扰带盾近战格挡**。

---

## 三、核心实验与消融结果（全部 50 独立种子，`--random-sides`）

### 1. 2v2 / 3v3 / 4v4 全员 Multi-Learner 规模套件（8×50 = 400 局，0 平局）

| 场景（50 seeds，全员 learner） | 双权重 `CTDE-Tactical-v1` (`a1+a2`) | **单权重 `Shared-Role-v1`** | 均伤（输出 / 承伤） |
|---|---:|---:|---:|
| `2v2_standard_full` (1300000) | 96.0% (48/2/0) | **98.0% (49/1/0)** | 39.50 / 23.66 |
| `3v3_standard_full` (1301000) | 92.0% (46/4/0) | **100.0% (50/0/0)** | 59.82 / 37.20 |
| `4v4_standard_full` (1302000) | 96.0% (48/2/0) | **98.0% (49/1/0)** | 78.90 / 48.00 |
| `2v2_aggressive_heldout_full` (1306000) | 84.0% (42/8/0) | **90.0% (45/5/0)** | 38.64 / 30.70 |
| `3v3_aggressive_heldout_full` (1303000) | 80.0% (40/10/0) | **86.0% (43/7/0)** | 57.88 / 47.06 |
| `2v2_fair_iron_full` (1307000) | 96.0% (48/2/0) | **98.0% (49/1/0)** | 39.35 / 26.01 |
| `4v4_fair_iron_full` (1304000) | 98.0% (49/1/0) | **100.0% (50/0/0)** | 79.69 / 48.99 |
| `3v3_player_2mob_full` (1305000, 零样本) | **96.0% (48/2/0)** | 86.0% (43/7/0) | 56.66 / 20.24 |
| **纯 PvP 7 套件（350 局）** | 91.71% (321/29/0) | **95.71% (335/15/0)** | **+4.00pp** |
| **全部 8 套件（400 局）** | 92.25% (369/31/0) | **94.50% (378/22/0)** | **+2.25pp** |

### 2. 少打多 & 人怪混编零样本与消融（8×50 = 400 局）

| 场景（50 seeds，同装 `default`） | `Shared-Role-v1`（2v2–4v4 原版） | `v2`（混训无 shaping） | `v3`（混训 + 远距追击 shaping） |
|---|---:|---:|---:|
| `1v1_standard_full` (1400000) | 88.0% (44/6/0) | 98.0% (49/1/0) | **100.0% (50/0/0)** |
| `1v1_aggressive_heldout` (1401000) | **100.0% (50/0/0)** | 96.0% (48/2/0) | **100.0% (50/0/0)** |
| `1v2_standard_full` (1402000) | 8.0% (4/46/0) | **16.0% (8/42/0)** | 0.0% (0/50/0) |
| `2v3_standard_full` (1403000) | 60.0% (30/20/0) | **70.0% (35/15/0)** | 48.0% (24/26/0) |
| `1v3_standard_full` (1404000) | 0.0% (伤 26.9) | 0.0% (伤 **33.5**) | 0.0% (伤 26.0) |
| `2v3_player_2mob` (1407000) | **88.0% (44/5/1)** | 58.0% (29/18/3) | 70.0% (35/12/3) |
| `1v2_mobs_zombie_skeleton` (1405000) | **58.0% (29/17/4)** | 16.0% (8/24/18) | 30.0% (15/24/11) |
| `1v3_mobs_pack` (1406000) | 14.0% (7/40/3) | 6.0% (3/41/6) | **22.0% (11/37/2)** |
| **8 套件总胜数（400 局）** | **198W（综合冠军）** | 169W | 185W |

**消融洞察**：混训少打多 PvP 会把举盾率推高到 `0.56`（使 `2v3` 涨到 70%、`1v2` 翻倍到 16%），但在 Minecraft 里举盾会减速 80%，导致追击后撤骷髅时出现 18 局超时平局；加入远距离追击 shaping（`v3`）后怪局大幅回弹、1v1 拿下双 100%，但综合 8 套件仍由 `Shared-Role-v1`（198W）领跑。因此在实战推理层（`scripts/nvn_live_policy_server.py`）增加轻量 `chaseGuard`（最近敌人在 4.5 格之外自动放盾疾跑）即可零退化根治追骷髅问题。

### 3. 全装备感知与无盾风筝套件（`Equip-Kite-v1`，8×50 = 400 局，0 平局）

| 场景（50 seeds，全员 learner） | 装备 | W / L / D | 胜率 | 步数 | 均伤（输出 / 承伤） | 动作分布（`back / strafe / shield / jump / sprint`） |
|---|---|---:|---:|---:|---:|---|
| `1v1_sword_noshield` (1500000) | 铁剑无盾 | 47 / 3 / 0 | **94.0%** | 20.3 | 18.90 / 14.58 | `0.7% / 46.6% / 0.0% / 83.2% / 55.3%` |
| `2v2_sword_noshield` (1501000) | 铁剑无盾 | 50 / 0 / 0 | **100.0%** | 30.5 | 39.92 / 29.56 | `2.3% / 19.0% / 0.0% / 65.7% / 32.3%` |
| `2v2_iron_noshield` (1502000) | 铁甲无盾 | 49 / 1 / 0 | **98.0%** | 53.7 | 40.00 / 27.78 | `2.2% / 6.2% / 0.0% / 55.9% / 28.1%` |
| `2v2_bare_noshield` (1503000) | 空手无盾 | 50 / 0 / 0 | **100.0%** | 161.9 | 39.47 / 28.69 | `5.1% / 11.6% / 0.0% / 92.3% / 32.7%` |
| `1v1_bare_noshield` (1504000) | 空手无盾 | 50 / 0 / 0 | **100.0%** | 122.7 | 19.51 / 13.48 | `2.5% / 28.4% / 0.0% / 94.4% / 46.5%` |
| `2v2_sword_vs_2mob` (1507000) | 无盾铁剑 vs 僵+骷 | 50 / 0 / 0 | **100.0%** | 42.4 | 40.00 / **9.44** | `1.6% / 30.1% / 0.0% / 94.5% / 56.2%` |
| `2v2_default_shielded` (1505000) | 铁剑 + 盾 | 47 / 3 / 0 | **94.0%** | 30.6 | 39.78 / 26.82 | `3.2% / 19.3% / 8.1% / 74.8% / 32.8%` |
| `3v3_default_shielded` (1506000) | 铁剑 + 盾 | 46 / 4 / 0 | **92.0%** | 33.6 | 59.36 / 44.10 | `3.9% / 9.6% / 1.7% / 75.8% / 26.6%` |
| **全部 8 套件合计（400 局）** | **全装备混合** | **389 / 11 / 0** | **97.25%** | — | — | 无盾 0.0% 举盾，高跳劈/侧移/疾跑击退 |

---

## 四、一键复现手册

### 1. 校验冻结资产与单元测试（无需启动 Minecraft）

```bash
# 校验两套 Phase 3 冻结资产 SHA256
(cd artifacts/nvn-shared-role-v1 && shasum -a 256 -c SHA256SUMS)
(cd artifacts/nvn-equip-kite-v1 && shasum -a 256 -c SHA256SUMS)

# 运行规则与策略回归测试
node --test tools/nvn-rules.test.mjs
rl/.venv/bin/python -B -m pytest rl/tests/test_nvn_p0_fixes.py -v
```

### 2. 启动 4 路隔离 RL 集群（所有训练与 50-seed 评估共用）

> 使用隔离目录 `.server-rl2..5`（与正式服 `.server/` 完全隔离），macOS 建议加 `caffeinate -i` 防止长跑休眠断连。

```bash
caffeinate -i python3 scripts/nvn_cluster.py --shards 4 --log-dir rl/runs/nvn-ego/cluster-logs
# 等待输出：CLUSTER READY 8930,8931,8932,8933
```

### 3. 复现训练

**A. 复现 `Shared-Role-v1`（2v2/3v3/4v4 单权重动态潜角色，20,480 env-steps）**

```bash
rl/.venv/bin/python -B -m mc_rl.train_shared_nvn \
  --init artifacts/nvn-ctde-tactical-v1/ego-bc-anchor.pt \
  --ports 8930,8931,8932,8933 \
  --sizes 2v2,3v3,4v4 \
  --num-roles 2 \
  --unlock-tactical-heads --tactical-init-bias 1.0 \
  --steps 20480 --rollout 512 --epochs 4 --seq-len 16 \
  --critic-warmup-updates 4 --critic-lr 3e-4 --lr 2.5e-5 \
  --kl-coef 0.08 --ent-coef 0.01 --role-div-coef 0.02 \
  --scripted-min-prob 0.45 --pool-update-every 6 --save-every 10 \
  --seed 101 --out rl/runs/nvn-ego/repro-shared-v1
```

**B. 复现 `Equip-Kite-v1`（721 维装备感知 + 无盾屏蔽 + 后撤解锁与风筝，两段式）**

```bash
# 第一段：零初始化接入 self_equip_proj 预热 20 updates（10,240 步）
rl/.venv/bin/python -B -m mc_rl.train_shared_nvn \
  --init artifacts/nvn-shared-role-v1/policy.pt \
  --ports 8930,8931,8932,8933 \
  --scenarios 2v2@default,3v3@default,4v4@default,2v2@sword,2v2@sword,1v1@sword,3v3@sword,2v2@iron_noshield,2v2@bare,1v1@bare,2v3@default,2v2@sword:0+zombie+skeleton \
  --num-roles 2 --self-equip \
  --steps 10240 --rollout 512 --epochs 4 --seq-len 16 \
  --critic-warmup-updates 4 --critic-lr 3e-4 --lr 3e-5 \
  --kl-coef 0.03 --ent-coef 0.015 --role-div-coef 0.015 \
  --kite-coef 0.12 --approach-coef 0.06 --far-shield-penalty 0.03 --far-dist 4.5 \
  --scripted-min-prob 0.45 --pool-update-every 6 --save-every 10 \
  --seed 404 --out rl/runs/nvn-ego/repro-equip-stage1

# 第二段：解锁后撤 logit 并精调 30 updates（15,360 步）
rl/.venv/bin/python -B -m mc_rl.train_shared_nvn \
  --init rl/runs/nvn-ego/repro-equip-stage1/ckpt-upd-20/policy.pt \
  --ports 8930,8931,8932,8933 \
  --scenarios 2v2@default,3v3@default,4v4@default,2v2@sword,2v2@sword,1v1@sword,3v3@sword,2v2@iron_noshield,2v2@bare,1v1@bare,2v3@default,2v2@sword:0+zombie+skeleton \
  --num-roles 2 --self-equip --unlock-back \
  --steps 15360 --rollout 512 --epochs 4 --seq-len 16 \
  --critic-warmup-updates 3 --critic-lr 3e-4 --lr 3e-5 \
  --kl-coef 0.03 --ent-coef 0.015 --role-div-coef 0.015 \
  --kite-coef 0.15 --approach-coef 0.06 --far-shield-penalty 0.03 --far-dist 4.5 \
  --scripted-min-prob 0.45 --pool-update-every 6 --save-every 10 \
  --seed 505 --out rl/runs/nvn-ego/repro-equip-kite-v1
```

### 4. 复现 50-Seed 独立评估（三套 400 局套件，支持 `--skip-existing` 断点续跑）

```bash
# 1) 2v2 / 3v3 / 4v4 规模主套件（400 局）
rl/.venv/bin/python -B scripts/eval_nvn_scale_suite.py \
  --policy artifacts/nvn-shared-role-v1/policy.pt \
  --preset scale --episodes 50 --out-dir rl/runs/nvn-ego/eval-scale-50

# 2) 少打多 & 怪群非对称套件（400 局）
rl/.venv/bin/python -B scripts/eval_nvn_scale_suite.py \
  --policy artifacts/nvn-shared-role-v1/policy.pt \
  --preset asymmetric --episodes 50 --out-dir rl/runs/nvn-ego/eval-asym-50

# 3) 全装备（无盾/空手/带盾/无盾打怪）套件（400 局）
rl/.venv/bin/python -B scripts/eval_nvn_scale_suite.py \
  --policy artifacts/nvn-equip-kite-v1/policy.pt \
  --preset gear --episodes 50 --out-dir rl/runs/nvn-ego/eval-gear-50
```

### 5. 启动本地 1.21.6 交互式旁观斗兽场（游戏内实测）

```bash
# 终端 1：启动本地 1.21.6 离线测试服（127.0.0.1:25568）
MC_RL_SERVER_DIR=.server-rl2 node tools/start-rl-server.mjs

# 终端 2：启动实时推理服务（可替换加载 Shared-Role-v1 或 Equip-Kite-v1）
rl/.venv/bin/python -B scripts/nvn_live_policy_server.py \
  --policy artifacts/nvn-equip-kite-v1/policy.pt --port 8940

# 终端 3：启动 8 机器人旁观斗兽场
node tools/nvn-live-arena.mjs
```

Minecraft Java 1.21.6 客户端直连 `127.0.0.1:25568`（自动切旁观视角），聊天框支持：
- `!1v1` / `!1v2` / `!2v2` / `!2v3` / `!3v3` / `!4v4`（可后接 `ai` / `agg` / 怪名）
- `!fight <青方人数> <红方列表>`（例：`!fight 2 script zombie skeleton`、`!fight 1 zombie zombie skeleton`、`!fight 2 ai ai`）
- `!gear bare | sword | iron_noshield | default | iron | diamond`、`!chase on | off`、`!stop`
