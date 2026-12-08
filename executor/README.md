# mc-executor

Node.js / TypeScript 实时游戏执行层（Minecraft Java **1.21.6** + Mineflayer）：拥有唯一身体调度所有权（`P0–P4`）、19 项确定性技能、安全反射与 0ms 伴随表现、Loopback HTTP 桥、本地 JEV 意图路由与 Phase 4 NvN 实时战斗接入。

## 目录结构

```text
executor/
├── src/
│   ├── index.ts                 启动入口：接线 config → plugins → scheduler → chatRouter → reflex → bridge
│   ├── config.ts                严格环境变量解析（含 MC_INTENT_JUDGE_* 与 MC_NVN_POLICY_*）
│   ├── plugins.ts               Mineflayer 插件加载与 playerCollect 冲突清理
│   ├── core/
│   │   ├── scheduler.ts         唯一身体调度器 TaskScheduler（Reflex=0 > Player=1 > Arbiter=2 > Plan=3）
│   │   ├── chatRouter.ts        主人聊天信任边界、0ms 急停、规则快速通道与 JEV 意图分发
│   │   ├── intentJudge.ts       本地 JEV（v1/systemone）7 路意图分类客户端
│   │   ├── commands.ts          CommandLog（长轮询、claim/ack、intentRevision 校验）
│   │   ├── plans.ts             PlanLedger + PlanExecutor（1~4 步原子计划）
│   │   ├── ledger.ts            TaskLedger（首写胜出、24h TTL、身份永不复用）
│   │   ├── observation.ts       世界/背包/聊天/自身状态观测快照
│   │   ├── telemetry.ts / metrics.ts / selfFlags.ts / types.ts
│   ├── bridge/
│   │   ├── protocol.ts          Ajv 2020 协议校验（消费 schemas/bridge/v1）
│   │   └── plannerBridge.ts     HTTP 桥（/health, /skills, /observation, /commands, /plans, /say ...）
│   ├── reflex/modes.ts          P0 安全反射（selfPreservation / guardHost / unstuck / selfDefense / cowardice / regroup）
│   ├── skills/                  13 项白名单公开技能（registry.ts 固定目录）
│   ├── rl/
│   │   ├── nvnPolicyCombat.ts   Phase 4 实时 NvN 单权重战斗推理客户端与 721-d 野外观测构造
│   │   ├── server.ts / controller.ts / contract.ts / navigate.ts / rcon.ts / episodeSkill.ts  隔离 RL v2 桥
│   └── probe/observe.ts         只读连接探针
└── test/                        对应单元测试与 coordinatorServer 跨语言夹具
```

## 13 项公开技能（`src/skills/registry.ts`）

`follow`、`go_to_host`、`collect_blocks`、`pickup_items`、`inventory`、`give_item`、`drop_item`、`craft_item`、`place_block`、`attack_mob`、`equip_item`、`mine_blocks`、`build_shelter`（另有内部独占技能 `rl_combat_episode` 仅用于隔离 RL 桥接）。

## 构建与测试

```bash
cd executor
npm ci --cache ./.npm-cache
npm run typecheck
npm run build
npm test
```

## 运行与配置

参考模板 [`executor/.env.example`](.env.example)：

- `MC_PORT` / `BRIDGE_PORT` 代码默认值为 `55916` / `8765`，本机实服显式使用 `25566` / `8766`。
- 可选接入本地 JEV 路由：设置 `MC_INTENT_JUDGE_URL=http://127.0.0.1:8792`。
- 可选接入 Phase 4 NvN 实战战斗：设置 `MC_NVN_POLICY_PORT=8940`（断线或超时会自动降级回 `mineflayer-pvp`）。

系统架构与模块边界见 [`../docs/reports/COMPANION_SYSTEM_TECHNICAL_REPORT.md`](../docs/reports/COMPANION_SYSTEM_TECHNICAL_REPORT.md)，完整启动顺序见 [`../docs/RUNBOOK.md`](../docs/RUNBOOK.md)。
