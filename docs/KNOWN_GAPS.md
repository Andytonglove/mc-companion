# 已知缺口与边界（2026-11-29 更新）

本文件区分记录**已验证项**、**历史及近期已修复缺陷**、**未验证/待优化项**与**架构边界**。没有实测证据支撑的项目统一标为未验证，不作质量保证书。

---

## 1. 已验证现状（截至 2026-11-29）

| 范围 | 结果与说明 | 证据 / 依据 |
|---|---|---|
| **5 服务陪玩闭环（真实 1.21.6 专服 + 真人主人）** | 正式服（`25566`）+ Node Executor（`8766`）+ Python LLM Planner + 本地 JEV `Qwen2.5-0.5B`（`8792`, ~82ms）+ Phase 4 NvN RL 实时战斗（`8940`）端到端跑通 | [`README.md`](../README.md) |
| **Phase 3 单权重 NvN 冻结资产** | `Shared-Role-v1` 8×50 种子规模套件 **94.50%**（纯 PvP 95.71%）；`Equip-Kite-v1` 8×50 种子全装备套件 **97.25%**（4 项 100% 全胜）；`SHA256SUMS` 校验通过 | [`artifacts/nvn-shared-role-v1/`](../artifacts/nvn-shared-role-v1/)、[`artifacts/nvn-equip-kite-v1/`](../artifacts/nvn-equip-kite-v1/)、[`NVN_PHASE3_SHARED_ROLE_AND_EQUIP_REPORT_2026-11-27.md`](reports/NVN_PHASE3_SHARED_ROLE_AND_EQUIP_REPORT_2026-11-27.md) |
| **Phase 1 & 2 双 Actor 里程碑** | `CTDE-Tactical-v1` 纯 PvP 400 局（2v2 `standard 88%` / `anchor 78%` / `iron 96%`），零样本 Mob & Player+Mob 400 局 **93.5%** | [`artifacts/nvn-ctde-tactical-v1/`](../artifacts/nvn-ctde-tactical-v1/)、[`NVN_CTDE_TACTICAL_BREAKTHROUGH_2026-11-26.md`](reports/NVN_CTDE_TACTICAL_BREAKTHROUGH_2026-11-26.md) |
| **初版重建工程与技能验收基线（2026-10-25）** | `verify-all.mjs` 全绿、1.21.6 bot-only 12/12 技能场景通过、反射线上触发、隔离 RL 协议 15/15、真实模型链（$0.00034）通过 | [`REPRODUCTION_REPORT.md`](REPRODUCTION_REPORT.md)、[`validation/`](../validation/README.md) |

---

## 2. 已发现并修复的核心缺陷（避免复现）

### 2.1 执行器、技能与 `mc-rl-v2` 修复（初版重建）

1. **`bot.blockAt` 只接受 `Vec3`**：传 plain `{x,y,z}` 会抛 `pos.floored is not a function` 并被吞掉，导致采矿/合成/建造/岩浆检测与 RL 地形探测失灵；已统一改 `Vec3` 并让 `fakeBot.blockAt` 主动抛错拦截。
2. **异步放置/合成/掉落时序**：小屋放置改 2s 窗口轮询后再判 `unknown`；`GoalNear` 容差导致站位重叠拒放，改相距 ≥2 格 + `GoalBlock` 补位；批量合成改逐次合成并核验库存增量；采矿掉落窗口内主动靠近一步拾取。
3. **跨层契约与 UUID/断线处理**：`collect_blocks` 补齐 `collected` 等兼容字段；1.21.6 `[I; a,b,c,d]` UUID 数组解析；`respawn:false` 重连显式重生；训练服断线立即退出交由 supervisor 重启；RL 训练场按规格 §10.1 补齐平台与校验。

### 2.2 NvN MARL 与 Phase 4 实服加固（2026-11）

1. **NvN 7 项 P0 根因清除**：观测完全 `ego_centric` 旋转化消除侧偏；恢复 2-tick 同步步长与零延迟伤害归因 `attributeDamage()`；长连接序列化 `RconClient`（`quietMs=12ms`）与 `shieldRaised` 状态保持；`scriptedCooldownTicks()` 消除墙上时钟漂移；Critic 预热 + 连续切片 BPTT + `--unlock-tactical-heads` / `--unlock-back` 解除 BC logit 锁死（详见 [`PROJECT_RETROSPECTIVE_2026-11-26.md`](reports/PROJECT_RETROSPECTIVE_2026-11-26.md)）。
2. **伴游实服交互加固**：`collect_blocks` 地表暴露面优先扫描、按 1.21.6 注册表自动切换最优工具/空手、`follow` 自动让路、显式牲畜狩猎与掉落拾取、`STOP_TIMEOUT` 重生/新指令条件下安全自愈，以及快车道任务公屏汇报。

---

## 3. 未验证与待继续优化项

- **1.21.6 下 `give_item` 拾取确认**：扔出物品后 5 秒内等待主人拾取偶尔未捕获 `playerCollect` 事件（后续可结合物品实体消失与距离做更稳健的交付确认）。
- **Emergent Role 对高血量高伤 Boss 收割**：纯自学习角色分工（`role_film`）对猪灵蛮兵/劫掠兽等 Boss 已涌现坦克顶盾 + 脆皮绕圈风筝，但偏向保守拉扯打平，仍需收割阶段微调拉高击杀率。
- **部分罕见反射边界**：`cowardice`（`health ≤ 6` + 10 格内敌对）与 `unstuck` 的真实长时间极端地形行为主要由单测覆盖，未做专项线上长跑压测。
- **单智能体 `mc-rl-v2` `navigate`**：目前仍属第一阶段中线可通课程，随机迷宫与多障泛化未开展（主力已转入通用 NvN 架构）。

---

## 4. 已知系统边界与技术限制

### 4.1 执行器 / 协议

- Node 台账只在进程内，**不是跨进程崩溃的 exactly-once**；进程重启后旧计划变为 `unknown`，不会自动重做。
- `give/drop/craft/place` 部分失败仍可能标为 `effectState=unknown` 且 `retrySafe=false`，客户端必须同时检查 `reason` 与 `retrySafe`。
- `collect_blocks` 已知部分完成的一次性恢复计划已接入 `planner/src/mc_planner/arbiter/service.py`（通过 `recovery.py` 的 `build_recovery_payload`，带 `rootFailureId` / `recoveryAttempt=1`、4 步上限、累计产量核验）；不支持二次恢复或非 `collect_blocks` 技能。
- 事件日志超过 10,000 条的 `gap` 路径有实现但无专门压测；长轮询在 `pending=1` 过滤记录时可能被轻微提前唤醒。
- 1.21.6 逐次合成窗口同步仍依赖 `bot.craft` 底层行为；原始 `collect` 包（`pickupItemCount`）仅在单测覆盖。

### 4.2 反射与 Phase 4 战斗接入

- `pickup_items` 只报告靠近拾取动作执行情况，不等价于全量物品入包数量证明。
- `onFire: null` 表示当前版本/时机不可读，不折算为 `false`。
- `guardHost` 的已确认攻击者可以是另一名玩家；未知来源伤害不会清除 3 秒窗口内已确认来源。
- Phase 4 战斗中 `MC_NVN_POLICY_PORT` 未设置时默认走 `mineflayer-pvp`；若启用了推理端口但服务超时/断开，会在重连退避期自动降级回 `mineflayer-pvp`。
- `MC_DISABLE_REFLEX=1` 是**测试专用开关**，生产环境不得启用。

### 4.3 规划器 / JEV / `judge/`

- 目标解析（`goals.py`）基于有限能力白名单与模板，不支持白名单之外的能力（会诚实拒答）。
- 预算 `reserve` 与下一次 checkpoint 落盘之间若进程硬崩溃，可能丢失单次估算；RPM/并发信号量不跨重启持久化。
- `planner` 侧 `--judge` 默认 `shadow` 模式，离线 P3 gates 未接入自动授权（报告 `NOT EVIDENCED`）；`executor` 侧 `MC_INTENT_JUDGE_URL` 通过 `v1/systemone` 做 7 路封闭意图路由，超阈值采信、超时或低置信度回退正则路由，急停词不经过模型。
- 同一 `checkpoint` 文件禁止同时启动两个 `mc_planner.daemon` 进程；另外若工作目录在 `planner/` 下运行 daemon，请显式传 `--checkpoint runs/coordinator.json`，否则默认相对路径 `"planner/runs/coordinator.json"` 会生成嵌套的 `planner/planner/runs/`。

### 4.4 RL（NvN 与 `mc-rl-v2`）

- NvN 在线战斗桥与真实 1.21.6 服务端受真实物理 tick 速率约束（4 路分片集群约 7–10 env-steps/s）。
- `mc-rl-v2` 隔离桥（`executor/dist/src/rl/server.js`）必须跑编译后的 `dist/` 产物（依赖 `ROOT` 相对路径解析），且 HTTP owner 无 TTL，客户端崩溃后需重启桥释放。
- 禁止用训练期探索胜率或脚本教师成绩代替独立种子评估成绩。

### 4.5 工具 / 本机环境

- `tools/start-planner-dsh.mjs` 仅适配包含 `api`/`baseURL`/`apiKeyEnv` 的旧格式 DSH 配置，不兼容新插件式 DSH 配置；YAML 回退解析器不支持锚点/别名/merge key/多文档。
- 本机代理环境变量 `NO_PROXY` 若含 `[::1]` 会导致 `httpx` 抛出 `Invalid port`，调在线模型前需清理。

---

## 5. 复现时不入库、需在本机重新生成的目录与凭据

- `.server/`、`.server-rl/`、`.server-rl2..5/`（服务端 JAR、EULA、世界存档、RCON 密码与日志）——已 gitignore。
- `planner/runs/`、`rl/runs/`（运行 checkpoint、训练日志、未冻结的中间模型与 dataset）——已 gitignore。
- `planner/.env`、`executor/.env`、`judge/.hf-cache/`、`.tools/`（本地 JDK、模型缓存与 API 密钥）——已 gitignore。
