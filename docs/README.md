# mc-companion 文档总索引与项目地图

本目录汇总 `mc-companion` 的技术报告、运行手册、跨模块接口契约、历史阶段记录与调研材料。

---

## 一、主技术报告（推荐入口，`docs/reports/`）

| 报告 | 定位 | 核心内容 |
|---|---|---|
| [`COMPANION_SYSTEM_TECHNICAL_REPORT.md`](reports/COMPANION_SYSTEM_TECHNICAL_REPORT.md) | **系统架构与工程实现** | 5 服务分层解耦架构、唯一身体调度器、13 项确定性技能、反射中断自动续跑（`taskResume` + `PlanExecutor`）、本地 JEV 路由、`/craft-check` 真实配方防幻觉与 13 套件全仓回归 |
| [`NVN_RL_TECHNICAL_REPORT.md`](reports/NVN_RL_TECHNICAL_REPORT.md) | **NvN 通用近战 RL（Phase 1–4B）** | `Entity-Pointer + Role FiLM + 12-d selfEquip + 2.5D 9×11×11 地形/实体网格 CNN + 物理 shield/use Mask` 完整架构、训练方法论、底层踩坑复盘与 `Solo-Kite-v2` 1,600 局 50-seed 数据 |

---

## 二、核心现役文档（`docs/`）

| 文档 | 用途 | 适用读者 |
|---|---|---|
| [`RUNNING.md`](RUNNING.md) | 完整运行手册：5 服务陪玩启动顺序、Phase 4 NvN 策略服务、4 路 RL 集群、斗兽场、回归测试与排障 | 部署与实服测试 |
| [`INTERFACES.md`](INTERFACES.md) | 跨模块接口与边界：Node/TS 调度器/技能/HTTP 桥、JEV 意图路由、Phase 4 NvN 推理接入、`mc-rl-v2` 与 `judge/` 协议 | 工程开发 |
| [`KNOWN_GAPS.md`](KNOWN_GAPS.md) | 当前已验证项、历史已修缺陷、未验证边界与已知缺口 | 验收与排障 |
| [`RL_TASKS.md`](RL_TASKS.md) | 任务化 RL（`mc-rl-v2`：`duel` / `navigate` / `combat`）观测/动作/奖励契约与 runbook | RL 基础链路 |
| [`mc-companion-showcase.html`](mc-companion-showcase.html) | 交互式视觉演说与 RL 深度图解（浏览器直接打开） | 架构演示 |

---

## 三、历史阶段记录与过程文档（`docs/reports/` & `docs/`）

| 报告 | 里程碑 | 核心结论 |
|---|---|---|
| [`RL_PHASE4_OPTIMIZATION_PLAN.md`](RL_PHASE4_OPTIMIZATION_PLAN.md) | **Phase 4B 迭代日志** | `Solo-Kite-v2`（Stage 0 → 1 → 2D → 3）完整方案演进、域随机化、2.5D 网格设计与分阶段实验记录 |
| [`NVN_PHASE3_SHARED_ROLE_AND_EQUIP_REPORT_2026-11-27.md`](reports/NVN_PHASE3_SHARED_ROLE_AND_EQUIP_REPORT_2026-11-27.md) | **Phase 3** | 单权重动态潜角色 `Shared-Role-v1`（2v2–4v4，400 局 **94.50%** / 纯 PvP **95.71%**) 与 721 维装备感知 `Equip-Kite-v1`（400 局 **97.25%**) 架构、消融与一键复现手册 |
| [`NVN_CTDE_TACTICAL_BREAKTHROUGH_2026-11-26.md`](reports/NVN_CTDE_TACTICAL_BREAKTHROUGH_2026-11-26.md) | **Phase 1 & 2** | 7 项 P0 底层修复（ego-centric、2-tick 对称、虚拟 tick 冷却、持盾保持、BPTT、Critic 预热、解放战术头）+ 独立双 Actor 角色自涌现 `CTDE-Tactical-v1` |
| [`PROJECT_RETROSPECTIVE_2026-11-26.md`](reports/PROJECT_RETROSPECTIVE_2026-11-26.md) | **阶段复盘** | 项目进展盘点、7 个核心瓶颈复盘与 6 条 MARL 工程方法论 |
| [`NVN_ARCHITECTURE_2026-11-12.md`](reports/NVN_ARCHITECTURE_2026-11-12.md) | **架构设计** | Entity-set attention + LSTM + Pointer target head 通用 NvN 模型设计 |

---

## 四、调研资料（`docs/research/`）

- [`OPEN_SOURCE_NVN_2026-11-16.md`](research/OPEN_SOURCE_NVN_2026-11-16.md)：AlphaStar / DI-star / Neural MMO / SMAC / Melting Pot 多智能体方案调研与对本项目的启示
- [`MULTI_AGENT_HEADING_TARGETING.zh-CN.md`](research/MULTI_AGENT_HEADING_TARGETING.zh-CN.md)：多v多游戏 RL 中「朝向」与「索敌」的社区做法调研

---

## 五、全仓目录与脚本导览

### 顶层目录

```text
mc-companion/
├── executor/    Node/TypeScript：唯一身体调度器、13 项技能、反射、任务续跑、HTTP 桥、JEV 路由、Phase 4 NvN 实战接入、RL v2 桥
├── planner/     Python：常驻协调器（daemon）、目标解析、LLM 规划器、对话回复、/craft-check 与 JEV 候选仲裁
├── judge/       Python：本地自托管 JEV（v1/systemone）logits 分类服务（so1 / rule 后端）
├── rl/          Python：Task RL（mc-rl-v2）与 NvN Entity-Pointer MARL 训练/评估代码
├── schemas/     跨语言 JSON Schema（schemas/bridge/v1）与共享测试夹具 cases.json
├── scripts/     跨语言/全仓回归脚本、4 路分片集群、实时策略服务与 50-seed 评估套件
├── tools/       Minecraft 服务端/服务进程启动器、RCON、NvN 桥与斗兽场
├── artifacts/   带 SHA256SUMS 的冻结模型资产（nvn-ctde-tactical-v1 / nvn-shared-role-v1 / nvn-equip-kite-v1 / nvn-solo-kite-v2）
├── validation/  本地验收输出目录（由 verify-all.mjs 生成，参见 validation/README.md）
└── docs/        核心手册、技术报告与调研材料
```

### `scripts/` 一览

| 脚本 | 作用 |
|---|---|
| `verify-all.mjs` | 一键跑 executor / planner / judge / cross-language / rl / tools 回归并写 `validation/verification-summary.json` |
| `verify-cross-language.mjs` | 跨语言 HTTP 链集成验证（真实 Node 夹具 + Python 协调器） |
| `live-acceptance.mjs` | 真实 1.21.6 专服 bot-only 12 场景验收，输出 `validation/live-skill-acceptance.json` |
| `gen-notices.mjs` | 生成 `THIRD_PARTY_NOTICES.md` |
| `nvn_cluster.py` | 拉起 4 路隔离 Minecraft 1.21.6 服务端（`.server-rl2..5`）+ 4 个 `tools/nvn-bridge.mjs`（`8930..8933`） |
| `nvn_live_policy_server.py` | Phase 4 单权重实时推理 TCP 服务（默认端口 `8940`，默认加载 `artifacts/nvn-solo-kite-v2/policy.pt`） |
| `eval_nvn_scale_suite.py` | Phase 3/4 统一 50-seed 套件评测（`scale` / `gear` / `solo_pack` / `terrain_sustain` / `asymmetric` / `coop` 等预设） |
| `eval_ctde_suite.py` / `eval_mixed_mob_suite.py` | CTDE-Tactical-v1 纯 PvP / 人怪混编评估脚本 |

### `tools/` 一览

- **服务端与 5 服务陪玩启动**：`setup-server.mjs`、`start-server.mjs`、`server.properties.template`、`start-executor.mjs`、`start-judge.mjs`、`start-nvn-policy.mjs`、`start-planner-dsh.mjs`、`rcon.mjs`
- **隔离 RL 服与 NvN 斗兽场/桥**：`setup-rl-server.mjs`、`setup-shards.mjs`、`start-rl-server.mjs`、`start-rl-training.mjs`、`nvn-bridge.mjs`、`nvn-rules.mjs`、`nvn-live-arena.mjs`、`action-bins.mjs`、`combat-rules.mjs`
- **实服验收**：`verify-advanced-live.mjs`、`verify-rl-live.mjs`
- **工具单测（`node --test tools/*.test.mjs`）**：`action-bins.test.mjs`、`combat-rules.test.mjs`、`nvn-rules.test.mjs`、`rcon.test.mjs`、`setup-rl-server.test.mjs`、`start-planner-dsh.test.mjs`

### `artifacts/` 说明

- 根目录 [`artifacts/`](../artifacts/) 存放带 `SHA256SUMS` 的正式冻结 NvN 里程碑资产：`nvn-ctde-tactical-v1/`、`nvn-shared-role-v1/`、`nvn-equip-kite-v1/`、**`nvn-solo-kite-v2/`（当前默认实战权重）**。
