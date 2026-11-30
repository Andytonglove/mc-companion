# mc-companion 项目阶段盘点与技术复盘（2026-11-26）

> 本文档用于项目阶段性复盘，系统梳理当前进展与最终目标的差距、现行模型架构与训练方案、此前遭遇的 7 个底层瓶颈及根治过程，以及沉淀出的 RL/MARL 工程方法论与后续行动路线。

---

## 一、项目最终目标与当前总进度

**一句话目标**：构建一个能在真实 Minecraft Java 1.21.6 陪玩环境中稳定运行、并在多种 NvN 对手组合下自主作战的通用中文陪玩 Bot；NvN 策略必须是**可泛化、可复现、角色自涌现**的通用架构，而非针对固定阵容过拟合的权重。

**当前总体完成度：约 80%–85%**。核心 RL/MARL 理论与工程堵点（侧偏、环境稳定性、吞吐、冷启动退化、战术探索锁死、角色自涌现）以及 **Phase 2 统一 Bridge 接入 Mob**（多 Learner 零样本 Mob & Player+Mob 400 局 93.5%）已全部打通；剩余工作集中在 **3v3/4v4 全员多 Learner 角色泛化** 与 **产品层回接及真实专服验收**。

### 对照最终验收口径的逐项盘点

| 验收维度 | 当前状态 | 已有实测证据 | 距离最终目标的剩余差距 |
|---|---|---|---|
| **工程质量 & 可复现** | **已达标** | RL Python `165/165`、JS 规则+RCON `34/34`；冻结产物带 `SHA256SUMS`（`artifacts/nvn-ctde-tactical-v1/`）与一键复现命令 | 随 Phase 2/3 同步补充测试 |
| **纯玩家 NvN + 评估可信** | **2v2 强达标，3v3/4v4 部分达标** | 50 种子随机侧（虚拟 tick，0/400 平局）：2v2 `standard 88%`、`anchor 78%`、held-out `aggressive 74%`、`focus 100%`；3v3 全 20 HP 单 learner `74%` | 3v3 / 4v4 需从“1 learner + 脚本队友”升级为**全员多 learner** |
| **角色自涌现** | **2v2 已突破** | 无 `a2_adapter`、无硬编码、同权重起点 + 对称奖励下，A1 自发分化为**侧移主攻手**（`strf=81.2%`），A2 自发分化为**举盾前排**（`shld=65.0%`） | 需升级为可扩展到 3–4 人的**共享策略 + Latent Role / 动态换位**架构 |
| **装备泛化** | **已打通并高分通过** | 对称 `aGear/bGear` 公平铁甲 50 种子 **`48/50（96.0%）`** | 补齐 `leather` / `diamond` / 非对称混装 50 种子矩阵 |
| **Mob & Player+Mob** | **多 learner 零样本已强达标** | 统一 `nvn-bridge.mjs` 下双 Learner `CTDE-Tactical-v1` 8 × 50 种子（400 局，0 平局）总胜率 **93.5%**：`2 zombie / zombie+skeleton / zombie+spider / player+zombie` 全 **100%**、`player+skeleton` **98%**、`2v3 player+zombie+skeleton` **92%**、`zombie+creeper` **86%**、`2v3 2player+zombie` **72%** | 可按需补做 creeper / 2v3 混编专项微调 |
| **产品层与真实 1.21.6 专服** | **底座已过，尚未合龙** | v1 执行器/规划器 12/12 bot-only 技能验收通过，但 NvN RL 策略仍独立在 `rl/` | 将 NvN 策略封装接入 `executor/`（保留安全反射兜底），经用户确认后完成真实 1.21.6 专服与真人主人（`guardHost` / `regroup` / LLM 下发）闭环验收 |

---

## 二、现行模型结构与训练方案

### 1. 输入观测契约：717 维 `ego-centric obs v2`

实现文件：`rl/src/mc_rl/multi_entity.py`、`rl/src/mc_rl/nvn_target_env.py`、`tools/nvn-bridge.mjs`

```text
717 = 7 (self)
    + 7 × (23 slot + 58 archetype + 12 equipment + 8 special)
    + 3 (team)
```

* **完全自我中心化（`ego_centric=True`）**：
  * 每个实体的 `(dx, dz)` 与 `(vx, vz)` 按自身朝向 `self_yaw` 旋转为自我中心分量 `(forward, right)`；
  * `self` 块移除世界坐标 `(localX, z, self_yaw)`，替换为旋转/换边严格不变的 `(wallDist, radialDist, timeLeft)`；
  * `focusGroup`、`aggroOnLearner`、`recentDealt` 通过 `entityFocusStats()` 按当前观察者视角（A1/A2/B1/B2）对称计算，彻底消除世界坐标与队伍硬编码偏差。

### 2. 网络结构：`RecurrentEntityPointerPolicy` + `CentralizedCritic`（CTDE）

实现文件：`rl/src/mc_rl/entity_pointer.py`、`rl/src/mc_rl/mappo.py`

```mermaid
flowchart LR
    OBS["717-d Ego-Centric Obs"] --> ENC["EntityAttentionEncoder (hidden=128, heads=4)"]
    ENC --> EMB["Pooled Embedding (128)"]
    ENC --> TOK["Entity Tokens (7x128)"]
    EMB --> LSTM["LSTMCell (128 -> 128)"]
    LSTM --> H["Hidden State h_t (128)"]
    H --> PTR["PointerTargetHead (no-target + 7 masked slots)"]
    TOK --> PTR
    H --> HEADS["7 Action Heads: fwd(3), strf(3), atk(2), shld(2), jmp(2), spr(2), use(3)"]

    O12["Training Only: o1 + o2 + 5 team_stats (1439-d)"] --> CRITIC["Per-Agent CentralizedCritic (256 -> 256 -> 1)"]
```

* **去中心化执行（Decentralized Execution）**：每个智能体仅消费自身局部 717 维观测，单权重约 1.1 MB；当前 `CTDE-Tactical-v1` 使用两个独立 Actor（`a1.pt` / `a2.pt`，均关闭旧 `a2_adapter`）。
* **中心化训练（Centralized Training）**：训练期 A1/A2 各配一个独立 `CentralizedCritic(1439 -> 256 -> 256 -> 1)`，同时看到双人观测与 5 维队伍状态，降低多智能体环境非平稳性方差。

### 3. 训练方案：两阶段 BC → 4 路并行 CTDE + 解放战术头 + 统一 EMA-PFSP + 双门控

实现文件：`rl/src/mc_rl/train_mappo_independent.py`、`rl/src/mc_rl/mappo.py`、`scripts/nvn_cluster.py`

```mermaid
flowchart TD
    S1["Stage 1: 100-ep ego-centric + random-sides 双脚本教师采集"] --> S2["BC 冷启动 8 epochs -> ego-bc-anchor.pt (target_acc 98.2%)"]
    S2 --> S3["Stage 2: 4 路并行分片集群 (.server-rl2..5) 采样 (rollout=512)"]
    S3 --> W["前 4 轮 Critic 预热 (冻结 Actor, critic_lr=3e-4)"]
    W --> T["连续 16 步切片 LSTM BPTT (build_multi_env_chunks + unroll_chunk)"]
    T --> U["解放战术头: 软化 strafe/shield/jump/sprint 并解除 KL; 仅对 target/fwd/atk/use 保留 kl=0.08"]
    U --> R["对称无泄漏奖励 symmetric_agent_rewards + draw_penalty=2.0"]
    R --> P["统一 EMA-PFSP 对手池 (anchor + scripted:standard 永久 pinned)"]
    P --> G["每 6 轮 4 路并行双门控 (12 standard + 12 anchor)"]
    G -- "PASS (std>=70% & anc>=55%)" --> PROMOTE["晋级入池 + 刷新 best/{a1,a2}.pt"]
    G -- "HOLD" --> S3
    PROMOTE --> S3
```

**关键超参（`CTDE-Tactical-v1` 复现配置）**：
* 步数与并行：`4` 路独立 MC 分片，总步数 `20,480`（`40` updates × `512` steps/update），`seq_len=16`，`epochs=4`；
* 优化器：`critic_lr=3e-4`（前 4 轮预热），`actor_lr=3e-5`，`ent_coef=0.01`，`kl_coef=0.08`（仅锚定 `target/forward/attack/use`），`tactical_init_bias=1.0`；
* 对手池与门控：`--unified-pfsp --scripted-min-prob 0.25`，`--gate-every 6 --gate-episodes 12 --gate-standard-min 0.70 --gate-anchor-min 0.55`。

---

## 三、此前遇到的 7 个核心瓶颈与解决复盘

11-22～11-24 期间，MAPPO / League / Independent CTDE / KL-1k 连续退化（`0W/2L/8D`、`1W/4L/5D`、`2W/7L/1D`），一度被怀疑“在线 MARL 在当前环境不可行”。通过逐层审计源码与实服日志，最终定位出 **7 个叠加在一起的真实底层缺陷**并逐一清除：

| # | 瓶颈现象 | 真实底层根因 | 解决方案 | 量化前后对比 |
|---|---|---|---|---|
| **1** | **极端出生侧偏差** | `multi_entity.py` 直接喂入世界坐标 `localX/z/dx/dz/vx/vz/self_yaw`；`nvn-bridge.mjs` 的 `entityFocusInfo` 与 `recentDealt` 硬编码了 `A1` 与 A 队 | 新增 `ego_centric=True` 自我中心旋转特征 + `entityFocusStats()` 视角对称 | 镜像 `-x` vs `+x` 从 **`7/0/3` vs `0/9/1`** 变为 **`4/6/0` vs `5/5/0`**（0 平局） |
| **2** | **物理步长失真 + 奖励泄漏** | `nvn-bridge.mjs` 为测 `dealtByBot` 在每个 bot 后插 `waitTicks(1)`，把 2v2 从 2-tick 同步拖成 6-tick 串行；且 `r2 = team_r - r1` 把未归因伤害全送给 A2 | 删除循环内 `waitTicks(1)` 恢复 2-tick 同步；新增纯函数 `attributeDamage()` 零延迟归因 + `symmetric_agent_rewards()` | 拖平局现象彻底消失：**600+ 局测试全程 0 平局** |
| **3** | **第 8 局后断崖连败 + 吞吐极慢** | `rcon.mjs` 每次命令新建 TCP + 120ms 盲等；每次 reset 重建场地；`clearControls` 漏关盾牌；`self` 读漂移客户端坐标；断线只写被丢弃的 stderr；30s keepalive 超时 | 新增序列化长连接 `RconClient`（`quietMs=12ms`，适配 1.21.6 RCON）；场地只建一次；补 `deactivateItem()`；`self` 读 `posCache`；断线立即报错；`checkTimeoutInterval=120s` | 从 8–20 局污染崩塌变为**连续 1,000+ 局零断连、零漂移** |
| **4** | **冷启动 Critic 毒害 Actor + 伪循环 PPO** | 43.5 万参数随机 Critic 用 `lr=1e-5` 几乎学不动；单步随机打乱样本喂过时 `(h,c)` 且无熵项；对手不更新 | 增加 `critic_lr=3e-4` + 4 轮 Critic 预热 + 连续切片 BPTT + 熵项 + 4 路集群并行 | 首次实现 MARL 正向爬升（6k 步即稳超 BC 锚点） |
| **5** | **铁甲 0/10 假失败** | `applyLoadout()` 写死 A 队永远无甲，只给 B 队穿铁甲 | 新增 `resolveGear()` 支持 `aGear/bGear` 对称配装 | 公平铁甲 50 种子从 `0/10` 跃升至 **`48/50（96.0%）`** |
| **6** | **单服 84% vs 4 服 54% 基准漂移 + 盾牌失效** | `scriptedAct()` 用墙上时间 `Date.now()` 判冷却导致快服限速、4 服满速；`applyAction()` 每步重发 `activateItem(true)` 不断重置 5-tick 持盾前摇 | 改纯虚拟 tick 冷却 `scriptedCooldownTicks()` + 跟踪 `shieldRaised` 跨步持盾 | 消除 CPU 负载对评测难度的干扰；盾牌真正可挡 100% 剑伤 |
| **7** | **前向 KL 锁死战术头（最核心天花板）** | 非举盾脚本教师把 `strafe/shield/jump/sprint` 训塌缩至 `p≈0`；全头 `KL(π_BC \|\| π_θ)` 封死一切战术探索，RL 只能卡在 52%–58% | `--unlock-tactical-heads` 软化 4 个战术头至 ~25% 探索并解除 KL，配合统一 EMA-PFSP + 双门控 | 全面突破：**`standard 88%`、`anchor 78%`、`held-out aggressive 74%`、`fair iron 96%`**，并自发涌现角色分工 |

---

## 四、实验演进总表与角色自涌现数据

### 1. 50 种子全矩阵对比（全 `--random-sides`，虚拟 tick 基准，0 平局）

| 评估场景（50 独立种子） | `ego-bc` 初始锚点 | 锁战术头 `CTDE-20k` | **解放战术头 `CTDE-Tactical-v1`** | 均伤（输出 / 承伤） |
|---|---:|---:|---:|---:|
| 2v2 vs `standard`（995000） | `35/50`（70%） | `27/50`（54%） | **`44W/6L/0D`（88.0%）** | 39.06 / 29.88 |
| 2v2 vs `ego-bc` 锚点（995000） | 50%（镜像） | `29/50`（58%） | **`39W/11L/0D`（78.0%）** | 39.02 / 31.54 |
| 2v2 vs **held-out `aggressive`**（996000） | `15/50`（30%） | `23/50`（46%） | **`37W/13L/0D`（74.0%）** | 38.34 / 32.56 |
| 2v2 vs **held-out `focus`**（997000） | `50/50`（100%） | `50/50`（100%） | **`50W/0L/0D`（100.0%）** | 39.40 / 20.68 |
| 2v2 **公平铁甲** `iron vs iron`（998000） | 9/10（筛查） | `39/50`（78%） | **`48W/2L/0D`（96.0%）** | 38.89 / 29.21 |
| 3v3 全 20 HP（单 learner，999000） | — | `31/50`（62%） | **`37W/13L/0D`（74.0%）** | 56.44 / 50.34 |

### 2. 确定性策略动作分布与角色分化（500 步真实观测）

```text
ego-bc (anchor)   : fwd=0.822  strf=0.000  atk=0.654  shld=0.000  jmp=0.000
tactical-best A1  : fwd=0.818  strf=0.812  atk=0.656  shld=0.000  jmp=0.000  <- 侧移绕打主攻手
tactical-best A2  : fwd=0.810  strf=0.000  atk=0.614  shld=0.650  jmp=0.000  <- 举盾抗伤前排
tactical-upd40 A1 : fwd=0.812  strf=0.816  atk=0.666  shld=0.000  jmp=0.814  <- 侧移 + 跳劈暴击
tactical-upd40 A2 : fwd=0.794  strf=0.000  atk=0.614  shld=0.398  jmp=0.394  <- 举盾 + 跳劈前排
```

---

## 五、沉淀出的 6 条核心工程与 RL 方法论（复盘精华）

1. **先审计环境对称性与物理时钟，再怀疑 RL 算法**：本次超过一半的“MARL 失败”实际源自世界坐标泄漏、视角硬编码、6-tick 步长失真、墙上时钟冷却和持盾前摇重置。**镜像自博弈 + 交换出生侧（50/50 校验）** 应作为任何多智能体环境上线的第一道强门禁。
2. **永远监控真实动作分布，警惕“KL 锚定锁死非教师能力”**：从弱教师 BC 热启动 RL 时，教师从未使用的动作头会被 BC 训到极端饱和；全头前向 `KL(π_BC || π_θ)` 会直接杀死 RL 超越教师的可能。必须区分**基础能力头（保留弱 KL 防崩）**与**战术探索头（软化初始化 + 解除 KL）**。
3. **热启动 Actor 必须先预热 Critic**：用 40 万随机参数的 Critic + 极小学习率直接算 GAE，等价于拿噪声去锤收敛好的策略；先冻结 Actor 用大 `critic_lr` 预热 4 轮，是小样本在线 PPO 稳健起飞的前提。
4. **仿真步进与控制协议绝不混用墙上时钟**：冷却、计时、持续按键（如持盾）必须严格绑定虚拟游戏 tick 与显式状态机，确保单核与多核并发下是完全等价的 MDP。
5. **长跑基础设施必须 Fail-Loudly + 日志落盘**：静默吞错（`DEVNULL`）和僵尸断线比直接崩溃更致命——它会制造出看似“模型越训越差”的假数据。
6. **League 自博弈必须配 EMA-PFSP + 多维双门控**：把关键基准（如 `anchor`、`scripted:standard`）永久 pin 在 EMA-PFSP 池内，并要求候选快照同时通过多项门控才晋级，才能避免非传递性漂移与灾难性遗忘。

---

## 六、冻结资产、关键提交与下一阶段行动清单

### 已冻结资产与提交索引
* **冻结目录**：`artifacts/nvn-ctde-tactical-v1/`（`a1.pt`、`a2.pt`、`ego-bc-anchor.pt`、`gate.json`、`eval-50-summary.json`、`SHA256SUMS`）
* **完整复现文档**：`docs/reports/NVN_CTDE_TACTICAL_BREAKTHROUGH_2026-11-26.md`
* **Git 里程碑提交（`main`）**：
  * `3c3a082`：`fix(nvn): persistent RCON, 2-tick symmetry, ego-centric obs, shield & tick cooldown`
  * `e2ed26f`：`feat(rl): 4-shard parallel CTDE, EMA-PFSP dual-gate, and tactical head unlock`
  * `3d5eef5`：`docs(nvn): freeze CTDE-Tactical-v1 artifacts (88% std / 78% anc / 96% iron) and update README`

### 下一阶段行动清单（通往最终目标的最后两步）
1. **Phase 2 — 统一 NvN Bridge 支持 Mob（已完成 ✅）**：已在 `tools/nvn-rules.mjs` 与 `tools/nvn-bridge.mjs` 合入 14 种原版敌对 Mob 支持，并完成 `CTDE-Tactical-v1` 双独立 Learner 8 × 50 种子（400 局，0 平局）零样本验收，总胜率 **93.5%**（`scripts/eval_mixed_mob_suite.py`，结果归档于 `artifacts/nvn-ctde-tactical-v1/eval-mixed-mob-50-summary.json`）。
2. **Phase 3 — 3v3/4v4 全员多 Learner 与动态角色架构**：从 2 个独立权重升级为**单套共享权重 + Latent Role / 动态换位**（支持 1v1..4v4 任意人数直接部署），并在 3v3/4v4 全员 learner 50 种子上完成验证。
3. **Phase 4 — 产品层集成与真实 1.21.6 专服验收**：将通用 NvN 策略接入 `executor/` 实时战斗控制（保留安全反射层兜底），经用户确认 EULA 与启动后完成真实 1.21.6 专服 + 真人主人（`guardHost`/`regroup`/真实 LLM 计划执行）端到端验收。
