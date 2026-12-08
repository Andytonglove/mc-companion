# mc-companion 文档索引

> **语言 / Language**: **简体中文** · [English](README.en.md)

本目录提供 `mc-companion` 的运行手册、两份综合技术报告、交互式架构演示以及全仓模块导览。

---

## 一、核心文档

| 文档 | 用途 | 适用读者 |
|---|---|---|
| [`RUNBOOK.md`](RUNBOOK.md) | 完整运行手册：环境安装、端口隔离、5 服务陪玩栈 / 3 服务纯战斗启动、本地旁观斗兽场、4 路 RL 评估集群与排障 | 部署与实战使用 |
| [`reports/COMPANION_SYSTEM_TECHNICAL_REPORT.md`](reports/COMPANION_SYSTEM_TECHNICAL_REPORT.md) | **陪玩系统架构与工程实现报告**：5 服务分层、唯一身体调度器、19 技能、反射中断续跑、本地 JEV 路由、`/craft-check` 防幻觉与回归验证 | 系统工程阅读 |
| [`reports/NVN_RL_TECHNICAL_REPORT.md`](reports/NVN_RL_TECHNICAL_REPORT.md) | **NvN 通用近战强化学习综合技术报告（Phase 1–4B）**：Entity-Pointer + 2.5D 地形 CNN + 物理 Mask 架构、11 项底层踩坑复盘与 `Solo-Kite-v2` 1,600 局完整数据 | RL / 算法阅读 |
| [`mc-companion-showcase.html`](mc-companion-showcase.html) | 交互式视觉演说与架构图解（浏览器直接打开） | 项目展示 |
| [`ROADMAP_2026-12.md`](ROADMAP_2026-12.md) | **v2 路线图与演进记录**：自发协作型陪玩搭子主线（双系统 JEV+LLM 协作、真实感知与库存缺口引擎、Stage 0–3 落地进展与下阶段规划） | 规划与迭代 |

---

## 二、仓库结构与脚本导览

### 顶层目录

```text
mc-companion/
├── executor/    Node/TypeScript：唯一身体调度器（P0–P4）、19 项技能、反射与 0ms 伴随表现、安全脱困、HTTP 桥、JEV 路由与 Phase 4 NvN 实战接入
├── planner/     Python：常驻协调器（daemon）、System 1 JEV 态势直觉闸门 + System 2 主动协作大脑、共享黑板、世界记忆、库存缺口引擎与中文对话
├── judge/       Python：本地自托管 JEV（v1/systemone）logits 分类服务（so1 / rule 后端）
├── rl/          Python：NvN Entity-Pointer MARL 训练/评估代码与单测
├── schemas/     跨语言 JSON Schema（schemas/bridge/v1）与共享测试夹具
├── scripts/     全仓回归（verify-all.mjs）、跨语言验证、4 路隔离集群、实时策略服务与 50-seed 评估套件
├── tools/       Minecraft 服务端/服务启动器、RCON、NvN 桥与本地旁观斗兽场
├── artifacts/   带 SHA256SUMS 的冻结模型资产（当前默认：nvn-solo-kite-v2）
├── validation/  本地验收输出目录（运行 verify-all.mjs 生成）
└── docs/        运行手册、综合技术报告与架构图资源
```

### 常用脚本一览

| 脚本 | 作用 |
|---|---|
| `scripts/verify-all.mjs` | 一键跑 executor / planner / judge / cross-language / rl / tools 全仓回归套件 |
| `scripts/eval-companion.mjs` / `trace-replay.mjs` | v2 双人协作离线剧本评测与实服决策 Trace 回放 |
| `scripts/nvn_live_policy_server.py` | Phase 4 单权重实时推理 TCP 服务（默认 `:8940`，加载 `artifacts/nvn-solo-kite-v2/policy.pt`） |
| `scripts/nvn_cluster.py` | 拉起 4 路隔离 Minecraft 1.21.6 服务端（`.server-rl2..5`）+ 4 个 `tools/nvn-bridge.mjs`（`8930..8933`） |
| `scripts/eval_nvn_scale_suite.py` | 统一 50-seed 套件评测（`scale` / `gear` / `solo_pack` / `terrain_sustain`） |
| `tools/start-server.mjs` / `start-nvn-policy.mjs` / `start-judge.mjs` / `start-executor.mjs` | 正式陪玩 5 服务栈启动器 |
| `tools/nvn-live-arena.mjs` | 隔离服 1.21.6 本地旁观斗兽场 |
