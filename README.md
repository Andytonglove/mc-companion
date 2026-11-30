# mc-companion

Minecraft Java **1.21.6** 中文陪玩 Bot：Node/TypeScript 负责实时游戏控制、规则路由、十三项确定性技能、唯一身体调度与 HTTP 桥；Python 负责常驻协调、LLM 规划与本地自托管 JEV（`v1/systemone`）；`rl/` 提供独立隔离的通用 NvN 近战策略（Entity-Attention + Pointer + Recurrent + 动态潜角色）与任务化单智能体 RL（`mc-rl-v2`）。

本仓库以 [`AGENT_REPRODUCTION_SPEC.md`](AGENT_REPRODUCTION_SPEC.md) 为权威行为规格，[`docs/INTERFACES.md`](docs/INTERFACES.md) 固定跨模块签名；全部文档与模块清单见 [`docs/README.md`](docs/README.md)。

---

## 项目目标与最新状态（2026-11-29）

**最终目标**：构建一个能在真实 Minecraft Java 1.21.6 陪玩环境中稳定运行、并在多种 NvN 对手组合下自主作战的通用中文陪玩 Bot；NvN 策略必须是可泛化、可复现、角色自涌现的通用架构，而不是针对固定阵容调出来的权重。

```text
已完成：
  - 完整 5 服务陪玩闭环实服验收（2026-11-29）：正式 1.21.6 专服 + Node Executor + Python LLM Planner +
    本地 JEV (Qwen2.5-0.5B ~82ms 混合路由) + Phase 4 NvN RL 实时战斗策略，真人主人端到端跑通
  - 实服可靠性与手感加固：collect_blocks 契约补齐、地表暴露面优先扫描、follow 自动让路、
    按 1.21.6 注册表自动切换最优工具/空手、显式牲畜狩猎与掉落拾取、STOP_TIMEOUT 故障自愈、快速通道汇报
  - Shared-Role-v1（Phase 3A）：单权重动态潜角色（num_roles=2）通吃 2v2/3v3/4v4，
    400 局规模套件 94.50%（纯 PvP 95.71%，3v3_standard 与 4v4_fair_iron 双 100%），零样本 2v3 人怪 88%
  - Equip-Kite-v1（Phase 3B）：721 维自身装备与冷却观测 + 无盾硬屏蔽 + 后撤解锁与风筝，
    400 局全装备套件 97.25%（无盾铁剑/空手/无盾打僵+骷 四项 100% 全胜）
  - 纯自学习角色分工（Emergent Role，0 人工角色标签）：role_film + 纯团队奖励 + PvP/PvE 课程化训练，
    涌现“坦克前排顶盾吸伤 + 脆皮外侧高横移绕圈风筝”（Normal/SWAP 全随装备镜像翻转）
  - CTDE-Tactical-v1（Phase 1 & 2）：独立双 Actor 角色自涌现 + 统一 Bridge 零样本 Mob/混编 400 局 93.5%
  - 交互式 1.21.6 本地旁观斗兽场（tools/nvn-live-arena.mjs + !role / !rolepvp 指令）
待继续优化：
  - 1.21.6 下 give_item 扔出后 5s 拾取确认偶尔未捕获 playerCollect 事件
  - Emergent Role 阶段模型对高血量 Boss（劫掠兽/猪灵蛮兵）收割胜率进一步提升（当前偏向保守拉扯打平）
```

<details>
<summary>验收口径与明确非目标</summary>

| 维度 | 最终目标 |
|---|---|
| 工程质量 | executor / planner / judge / RL 测试与跨语言用例通过 |
| 纯玩家 NvN | 2v2 / 3v3 / 4v4 在 50 独立种子上不劣于 B1，并有 held-out 对手结果 |
| 装备泛化 | none / leather / iron 等公平场景；高装备需 A 队同步配装 |
| mob 泛化 | 单 mob 与 1v2 mixed mob 有 50 种子结果 |
| player+mob | 单 learner 与多 learner 两种口径分开报告，不混写 |
| 角色 | 至少完成独立 actor + per-agent credit；最终目标是角色自涌现 |
| 真实服务器 | 1.21.6 专服验收；接受 EULA / 启动服务器前必须先取得用户确认 |

**明确非目标**：不刷单一固定阵容权重、不用脚本教师代打充当模型成绩、不靠硬编码角色宣称学会分工、不拿训练期胜率代替独立评估。

</details>

---

## 系统架构与 5 服务启动

`mc-companion` 采用 **5 服务分层解耦架构**，严格分离「实时身体控制（Node）」「本地 JEV 意图路由」「多步任务规划与对话（Python + LLM）」与「毫秒级近战决策（Python NvN RL）」：

```mermaid
flowchart TD
    P["玩家 (Minecraft Java 1.21.6)<br/>127.0.0.1:25566"] -->|公屏中文指令| E_CHAT["Executor 聊天入口<br/>executor/src/index.ts"]

    E_CHAT -->|"1. 急停词 (停/别动)"| STOP["0ms 同步急停<br/>取消任务 + 清空队列"]
    E_CHAT -->|"2. 明确动作 / 查询 (0ms 正则)"| ROUTER["ChatRouter 规则路由<br/>chatRouter.ts"]
    E_CHAT -->|"3. 模糊口语 / 闲聊"| JEV["本地 JEV 意图路由 (~82ms)<br/>Qwen2.5-0.5B v1/systemone (:8792)"]
    JEV -->|7路分类 + 置信度| ROUTER

    ROUTER -->|"快速通道 (跟我来/过来/砍4个木头)"| SCHED["唯一身体调度器 TaskScheduler<br/>P0 反射 > P1 玩家 > P2 仲裁 > P3 计划<br/>follow 自动让路 + 故障态自愈"]
    ROUTER -->|"复杂动作 / 问答 / 闲聊 (写入 commandLog)"| BRIDGE["Executor HTTP 桥 (:8766)"]

    BRIDGE <-->|"轮询命令 / 观测 / 下发计划 / 播报"| PLANNER["Python Planner 守护进程<br/>mc_planner/daemon.py"]
    PLANNER -->|"目标解析与安全边界拦截"| GOALS["goals.py<br/>(白名单 / 不支持能力诚实拒答)"]
    GOALS -->|"复杂多步目标"| LLM["在线 LLM 规划器<br/>planner.py (拆解 1~4 步技能链)"]
    GOALS -->|"问答 / 闲聊"| DIALOG["Dialogue 对话回复"]
    LLM -->|POST /plans| BRIDGE --> SCHED

    SCHED -->|"13 项确定性技能<br/>(自动切斧/镐/铲或空手 + 地表暴露扫描)"| SKILLS["技能执行层<br/>collect / mine / craft / place / build / give / attack_mob"]
    SCHED -->|"敌对怪近战"| NVN["Phase 4 NvN RL 实时策略 (:8940)<br/>Equip-Kite-v1 (断线毫秒级降级 mineflayer-pvp)"]
    SCHED -.->|"P0 最高优先级抢占"| REFLEX["底层安全反射 ReflexEngine<br/>selfPreservation / guardHost / selfDefense / regroup"]

    SKILLS -->|任务回执与产出校验| FEEDBACK["公屏汇报<br/>Planner 播报 + 快速通道播报"] --> P
```

### 四层智能分工

| 层级 | 负责模块 | 延迟 / 成本 | 职责边界 | 典型例子 |
| --- | --- | :---: | --- | --- |
| **规则与反射层** | Node `chatRouter.ts` + `ReflexEngine` | `0ms` / 零成本 | 急停、高频确定指令、防淹死/躲岩浆/护主/自卫与安全边界 | `停`、`跟我来`、`砍4个木头`、落水自保 |
| **本地 JEV 层** | `judge/` (`v1/systemone`, `Qwen2.5-0.5B` MPS) | `~82ms` / 零 API 费 | 单次前向读 logits 做**封闭选择题**（7 路意图路由 / 候选仲裁），不生成自由文本 | `到我这边来` → `come`；`先做什么好？` → `chat` |
| **在线 LLM 层** | `planner/` (`planner.py` / `dialogue.py`) | `1～3s` / API 计费 | 做**开放式主观题**：结合背包与环境观测编排 1～4 步原子计划或中文对话 | `采集一些牛肉给我` → 狩猎+拾取+交付 |
| **近战 RL 层** | `rl/` + `scripts/nvn_live_policy_server.py` (`:8940`) | `~10ms` / 零 API 费 | 10Hz 高频近战微操（目标选择、举盾、走位、风筝、主人 `isAlly=true`），断线自动回退 `mineflayer-pvp` | `attack_mob`、`guardHost`、`selfDefense` |

### 完整陪玩 5 件套启动顺序

```bash
# 1) 正式 1.21.6 Minecraft 服务端（127.0.0.1:25566, RCON 25575；首次需用户确认并执行 setup-server --accept-eula）
#    若系统默认 java 即为 Java 21，可省略 MC_JAVA 前缀直接运行 node tools/start-server.mjs
MC_JAVA=.tools/jdk21/Contents/Home/bin/java node tools/start-server.mjs

# 2) Phase 4 NvN 单权重实战策略服务（127.0.0.1:8940，默认加载 artifacts/nvn-equip-kite-v1/policy.pt）
node tools/start-nvn-policy.mjs

# 3) 本地自托管 JEV 意图路由服务（127.0.0.1:8792，推荐 Qwen2.5-0.5B on mps ~82ms）
node tools/start-judge.mjs --backend so1 --model Qwen/Qwen2.5-0.5B-Instruct --device mps --port 8792

# 4) Node Executor（HTTP 桥 127.0.0.1:8766，混合路由 + Phase 4 NvN 战斗接入；未设 MC_NVN_POLICY_PORT 则保持 mineflayer-pvp）
MC_HOST=127.0.0.1 MC_PORT=25566 MC_VERSION=1.21.6 MC_USERNAME=Companion MC_AUTH=offline \
HOST_PLAYER=你的游戏ID BRIDGE_HOST=127.0.0.1 BRIDGE_PORT=8766 FORWARD_CHAT=true \
MC_NVN_POLICY_PORT=8940 MC_INTENT_JUDGE_URL=http://127.0.0.1:8792 \
MC_INTENT_JUDGE_MODEL=Qwen/Qwen2.5-0.5B-Instruct MC_INTENT_JUDGE_THRESHOLD=0.45 \
MC_INTENT_JUDGE_TIMEOUT_MS=1500 MC_INTENT_JUDGE_ALL=false \
node tools/start-executor.mjs

# 5) Python Planner 守护进程（读取 planner/.env 的 LLM 配置，对接 127.0.0.1:8766）
cd planner && JEV_BASE_URL=http://127.0.0.1:8792 JEV_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
JEV_ENDPOINT=v1/systemone MC_JUDGE_MODE=shadow \
.venv/bin/python -u -B -m mc_planner.daemon --base-url http://127.0.0.1:8766 \
  --env-file .env --checkpoint runs/coordinator.json
```

完整安装、端口隔离、4 路训练集群（首次执行 `node tools/setup-shards.mjs` 初始化 `.server-rl2..5`）与本地旁观斗兽场命令见 [`docs/RUNNING.md`](docs/RUNNING.md)。

---

## 核心 NvN RL 冻结资产与独立评估（50-Seed，`--random-sides`）

### Phase 3 单权重动态潜角色（[完整报告与复现手册](docs/reports/NVN_PHASE3_SHARED_ROLE_AND_EQUIP_REPORT_2026-11-27.md)）

1. **`Shared-Role-v1`**（[`artifacts/nvn-shared-role-v1/`](artifacts/nvn-shared-role-v1/)）：717-d `ego_centric` `obs_v2` + `num_roles=2`，1 份 ~1.1MB 权重直接部署 `A1..A4` 任意槽位。
   - **规模套件（8×50 = 400 局，全员多 Learner，0 平局）**：总胜率 **94.50%（378/400）**，纯 PvP 7 套件 **95.71%（335/350）**，其中 `3v3_standard`（50/50）与 `4v4_fair_iron`（50/50）双 **100%**；对比双权重 `CTDE-Tactical-v1`（92.25% / 91.71%）全面提升。
   - **零样本少打多/怪群摸底（400 局）**：`1v1_aggressive` **100%**、`1v1_standard` **88%**、`2v3_player_2mob` **88%**、`2v3_standard` **60%**、`1v2_mobs` **58%**。
2. **`Equip-Kite-v1`**（[`artifacts/nvn-equip-kite-v1/`](artifacts/nvn-equip-kite-v1/)）：721-d `selfEquip`（盾/武器/护甲/冷却）+ 无盾硬屏蔽举盾头 + `--unlock-back` 后撤风筝。
   - **全装备套件（8×50 = 400 局，全员多 Learner，0 平局）**：总胜率 **97.25%（389W/11L/0D）**，`2v2_sword_noshield`、`2v2_bare_noshield`、`1v1_bare_noshield`、`2v2_sword_vs_2mob` 四项 **100%** 全胜，`2v2_iron_noshield` **98%**、`1v1_sword_noshield` / `2v2_default_shielded` **94%**、`3v3_default_shielded` **92%**。

### Phase 1 & 2 双 Actor 里程碑：`CTDE-Tactical-v1`（[突破报告](docs/reports/NVN_CTDE_TACTICAL_BREAKTHROUGH_2026-11-26.md) · [阶段复盘](docs/reports/PROJECT_RETROSPECTIVE_2026-11-26.md)）

- 冻结资产：[`artifacts/nvn-ctde-tactical-v1/`](artifacts/nvn-ctde-tactical-v1/)（`a1.pt`、`a2.pt`、`ego-bc-anchor.pt`、`SHA256SUMS`）。
- 修复 7 项底层 P0 根因后，2v2 对称起点无硬编码自发分化出 **A1 侧移主攻（`strf=81.2%`）+ A2 举盾前排（`shld=65.0%`）**：
  - 纯 PvP（400 局，0 平局）：2v2 `standard` **88.0%**、`ego-bc` 锚点 **78.0%**、held-out `aggressive` **74.0%**、held-out `focus` **100.0%**、公平铁甲 `iron vs iron` **96.0%**、3v3（单 learner）**74.0%**。
  - 双 Learner 零样本 Mob & Player+Mob（8×50 = 400 局，0 平局）：总胜率 **93.5%（374/400）**，含 `2 zombie` / `zombie+skeleton` / `zombie+spider` / `player+zombie` 全 **100%**、`player+skeleton` **98%**、`2v3 player+zombie+skeleton` **92%**。

---

## 仓库目录结构

```text
mc-companion/
├── executor/    Node/TS：唯一身体调度器、13 技能、反射、HTTP 桥、JEV 路由、Phase 4 NvN 实战接入与 RL v2 桥
├── planner/     Python：常驻协调器（daemon）、目标解析、LLM 规划器、对话模块与 JEV 仲裁
├── judge/       Python：本地自托管 JEV（v1/systemone）logits 分类服务（so1 / rule 后端）
├── rl/          Python：Task RL（mc-rl-v2）与 NvN Entity-Pointer MARL 训练/评估
├── schemas/     跨语言 JSON Schema（schemas/bridge/v1）与共享正反例 cases.json
├── scripts/     全仓回归（verify-all.mjs）、跨语言验证、4 路集群、实时策略服务与 50-seed 评估套件
├── tools/       Minecraft 服务端/服务启动器、RCON 与 NvN 桥/斗兽场
├── artifacts/   带 SHA256SUMS 的冻结模型资产（nvn-ctde-tactical-v1 / nvn-shared-role-v1 / nvn-equip-kite-v1）
├── validation/  本机验收输出目录（运行 verify-all.mjs 生成，说明见 validation/README.md）
└── docs/        核心手册、Phase 1–3 里程碑报告与调研资料（索引见 docs/README.md）
```

> 详细文档导航、交互式视觉演示（[`docs/mc-companion-showcase.html`](docs/mc-companion-showcase.html)）以及 `scripts/`、`tools/`、`rl/src/mc_rl/` 模块清单见 [`docs/README.md`](docs/README.md)。

---

## 本地测试与验证

```bash
# Node Executor（typecheck + build + 431 项单元/技能/Phase 4 NvN 回归）
cd executor && npm ci --cache ./.npm-cache && npm run typecheck && npm test

# Python Planner（572 passed, 3 skipped；skip 为跨语言夹具用例）
cd ../planner && .venv/bin/python -B -m pytest tests -q -p no:cacheprovider

# Python Judge
cd ../judge && .venv/bin/python -B -m pytest tests -q -p no:cacheprovider

# Python RL（CPU unittest + NvN P0 回归）
cd ../rl && MPLCONFIGDIR=$PWD/runs/mpl-cache .venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B -m pytest tests/test_nvn_p0_fixes.py -v

# 工具规则与一键全仓回归（输出写 validation/verification-summary.json）
cd ..
node --test tools/nvn-rules.test.mjs
node scripts/verify-all.mjs
```

---

## 安全边界与文档指引

- 默认单 Bot、单主人、本机 loopback；正式陪玩（`25566`）与 RL 训练（`25567` / `25568..25598`）世界、账号、端口与密码完全隔离。
- LLM 只能生成有限白名单的 1～4 步计划，不能直接运行代码、控制台命令、RCON 或直接控制身体。
- 不把 HTTP 202 当动作完成；未知副作用标记 `effectState=unknown` 且不自动重试；训练成绩只统计模型独立输出。
- 已知缺口与当前边界见 [`docs/KNOWN_GAPS.md`](docs/KNOWN_GAPS.md)；v1/v2 初版重建实测记录见 [`docs/REPRODUCTION_REPORT.md`](docs/REPRODUCTION_REPORT.md)；`mc-rl-v2` 契约见 [`docs/RL_TASKS.md`](docs/RL_TASKS.md)。
