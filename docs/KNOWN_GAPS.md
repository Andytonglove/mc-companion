# 已知缺口与边界（重建版，2026-10-25 更新）

本文件记录**重建后的实际状态**，区分"已验证"、"未验证"与"已知缺口"。没有证据支撑的
项目一律写"未验证"，不要把本文件读成质量保证。

## 1. 已验证（本机实测）

完整矩阵见 `docs/REPRODUCTION_REPORT.md`，证据在 `validation/`。

| 范围 | 结果 | 证据 |
|---|---|---|
| executor 编译产物测试 | 417/417，typecheck/build 通过 | `verification-summary.json` |
| planner pytest | 549 passed / 3 skipped | 同上 |
| 跨语言 HTTP（真实桥夹具 + 协调器） | 3 passed | 同上 |
| rl unittest（fake bridge） | 103/103 | 同上 |
| tools 自测 | 19/19 | 同上 |
| 真实 1.21.6 专服 bot-only | 12/12 | `live-skill-acceptance.json` |
| 反射线上（selfDefense / selfPreservation） | 任务触发并执行 | `reflex-live.json` |
| 隔离 RL 协议（含真实 RCON 致死） | 15/15 | `rl-live-verification.json` |
| 真实模型 → 原子计划 → 执行 → 反馈 | 成功（$0.00034） | `real-model-chain.json` |
| RL 训练链路（演示→BC→PPO→评估） | 全流程跑通；模型质量见下 | `rl/runs/`（本机，未入库） |

## 2. 本次发现并修复的缺陷（原理保留，避免复现）

1. **`bot.blockAt` 只接受 Vec3**：传 `{x,y,z}` 会抛 `pos.floored is not a function` 并被吞掉，
   导致采矿/合成/建造查表与反射岩浆检测静默失效。统一改 `Vec3`；`fakeBot.blockAt` 现在
   **主动抛错**模拟生产契约，防止再被掩盖。
2. **小屋放置"一次轮询就判失败"**：服务端方块更新与库存同步是异步的，首轮未见变化不是
   失败证据；改为在 2 s 窗口内轮询，窗口结束才记 `effectState=unknown`。
3. **站位与目标格重叠**：`GoalNear` 容差让 bot 停在目标格内，服务端拒绝放置
   （"the block is still air"）；改为站位至少相距 2 格并按 `GoalBlock` 精确补位一次。
4. **批量合成失同步丢产出**：`bot.craft(recipe, N)` 中一次点击被拒会整批丢失（实测 4/8）；
   改为逐次合成、逐次核验库存增量。
5. **采矿掉落不在拾取范围**：掉落窗口内最多走一步靠近掉落点（失败不影响已知/未知判定）。
6. **训练场 prepare 缺失**：RL 桥从未执行规格 10.1 的地形/gamerule/出生点准备，
   `fullReady:false`、僵尸被召唤在虚空上方；已补齐并校验平台存在后才传送。
7. **UUID 解析**：1.21.6 的 `data get entity … UUID` 返回 `[I; a,b,c,d]` 整型数组，
   旧解析只认带连字符形式；已支持两种格式（两条回归测试）。
8. **死亡后重连卡死**：`respawn:false` 下机器人若在上一会话死亡，登录后永远等不到
   `spawn`；桥在登录后检测死亡并显式重生。
9. **断线未检测**：训练服丢弃连接后桥仍报 `ready`，`reset` 卡在 tick 等待；桥在断线后
   记录并退出，交由 supervisor 重启。
10. **RL 地形探测用 plain object 调 `bot.blockAt`**：mineflayer 会抛
    `pos.floored is not a function` 并被 `catch` 吞掉，导致 RL 观测里的
    `gapAhead/headBlocked/wallAhead/solidLeft/solidRight` 恒为"空气"，寻路无法学。
    已统一改 `Vec3` 并加 controller 回归测试。
11. **跨层 kind 契约不一致**：`collect_blocks` 返回 `data.kind='collect'`，规划器目标校验
    只认 `'collected'/'mined'/...`，采集成功会被报"未确认"；已对齐（保留旧 kind 兼容）。

## 3. 未验证

- **真人主人场景**：`give_item`/`drop_item` 的主机拾取、`/say` 之外的真实聊天反馈、
  `guardHost`（需主人受伤）、`regroup`（主人 24..128 格）、`cowardice`、`unstuck` 的线上行为。
- **真实正式世界**：只验证了本机专服与 RCON 搭建的隔离区域；没有大样本/长时间验收。
- **模型质量**：见 §4.3；没有"稳定战斗"或"移动僵尸/多目标"结论。
- **DSH 桌面端复用**：当前 DSH 版本的 deepseek provider 是 Anthropic Messages 协议
  （`https://api.deepseek.com/anthropic`），本项目模型客户端只实现 OpenAI Chat；
  因此改用同一凭据的官方 OpenAI 兼容端点（`/v1/chat/completions`），不是 DSH 聊天会话代理。

## 4. 已知缺口（与规格 §15.1 一致）

### 4.1 执行器/协议
- Node 台账只在进程内，**不是跨进程崩溃的 exactly-once**；重启后旧计划变 unknown，不自动重做。
- `give/drop/craft/place` 的部分失败已尽量标 `effectState=unknown` 且 `retrySafe=false`，
  但客户端仍须检查 `reason` 与 `retrySafe`，不能只看 effectState。
- 唯一恢复（`collect_blocks` 的 known partial）已由 Python 构造并接入协调器失败路径
  （`arbiter/recovery.py`：剩余数量 + 未执行尾步、`rootFailureId`/`recoveryAttempt=1`、
  身份换新、4 步上限），完成时用"原计划已确认数量 + 恢复计划数量"做累计校验。
  仍未覆盖：恢复计划本身失败/未知时的二次恢复（按规格不允许）、非 collect 技能。
- 长轮询在 `pending=1` 过滤掉新记录时也会被唤醒（轻微低效）。
- 事件日志 >10000 的 gap 路径有实现但未被测试覆盖；没有队列长度上限。
- 1.21.6 逐次点击的 window/stateId 同步仍委托 `bot.craft`；技能只做开窗检查、
  每次合成后读游标/同步库存、3×3 关闭前同步并回拷。
- 原始 `collect` 包（`pickupItemCount`）有模拟客户端测试，**没有真实服务器验证**。

### 4.2 反射与感知
- `pickup_items` 只报告"靠近次数"，不是拾取数量证明。
- 燃烧标志在部分情况下不可读；摘要里 `onFire: null` 表示未知，不折成 false。
- 护主的"已确认攻击者"可以是另一名玩家；未知 source 不会清掉 3 秒内旧来源。
- `MC_DISABLE_REFLEX=1` 是**测试专用开关**（不在产品配置中），用于让确定性战斗计划
  不被优先级 0 的自卫反射抢占。

### 4.3 RL（`mc-rl-v2`：duel + navigate）
- 协议与训练链路已在真实训练服跑通，v2 新增 `navigate` 任务（48 维观测、8 头动作，
  含 jump/sprint）。本轮实测：脚本教师 160 步 / 9 局 = **8 success + 1 步数上限**；
  40 局示范（724 transitions）→ BC（留出集 joint 1.0000）→ 独立评估 **5/5 success**、
  meanReturn 19.14；BC→PPO 1024 步（40 次更新）后独立评估仍 **5/5 success**、meanReturn 18.96。
  **这只是第一阶段课程**（走廊中线永远可通，缺口/台阶/侧柱固定），
  不代表泛化寻路；随机门洞、绕障、复杂地形、多目标均未验证。
- **打斗（duel）已重训**：80 局示范/1021 transitions → BC（joint 0.898）**0/10 kill**（移动头不前进，击退后停在射程外）；DAgger 2 轮（1978 transitions）后 **10/10 kill**；再从 DAgger 策略做 PPO 1024 步（40 updates），训练期 **81/81 kill**、独立评估 **10/10 kill**（5 刀一杀、0 受伤）。
- **会还手的僵尸（pursuit）**：v10 盾优先教师 + BC/DAgger + 安全层，独立评估 **150/150 kill、0 death、0 out-of-arena**（三组互不重叠的 50 个种子）。**纯模型不加安全层是 99/100**：偶发 no-op（不攻击、不举盾、不转向）会在 12 步内被持剑僵尸打死；安全层只接管朝向（教师规则）和“非攻击步强制举盾”，攻击/移动仍由模型决定。PPO 对照 99/100，加安全层 49/50，不是最终交付。
- 本轮环境修复（会影响可复现性）：盾牌状态跨 step 保持；pursuit reset 冻结目标、4.5–5.5 格外启动 AI、开局 20 HP。`shieldActive` 观测现在反映真实状态，不再是恒定 0。
- **combat（公平信息）已闭合（1v1 四类）**：铁剑+盾+铁胸甲，无弓、无 guard；最终策略四类各 20 个新种子 **80/80 kill、0 death、0 out-of-arena、0 timeout**。关键修复：出界线从 ±10 对齐墙内 ±11.8（旧值留下 2 格远程怪风筝区）；骷髅 DAgger 1 轮补追击时序。**仍有限制**：只验证 1v1 固定竞技场/固定套件，未做 1vN/NvN、装备随机化、复杂地形；`estimatedTargetHealth` 是估计值。PPO 3072 步热启动**没有超过 BC**（164/165，2 死/1 出界；无伤奖励版 160/162）。加上 critic 预热 + `target_kl=0.002` + 苦力怕课程后 PPO 不再崩（苦力怕 20/20、僵尸/骷髅/蜘蛛各 10/10），苦力怕无伤 8/20、均伤 7.2（BC 7/20、7.82），但统一 PPO 仍未做到四类同时无伤。**苦力怕已用 hit-and-run 专用 BC 解决：20/20、全程 0 伤害**；把苦力怕数据并入统一 BC 后，苦力怕 13/20 无伤、均伤 3.84，但僵尸/骷髅掉血变多（僵尸 19/20、骷髅均伤 5.88），说明统一策略存在取舍。生产候选为 **portfolio 蒸馏单模型**：四类 80/80、0 死/0 出界；苦力怕 20/20 零伤、僵尸 17/20 零伤；骷髅/蜘蛛仍会掉血（均伤 3.70/1.92）。对蒸馏模型继续混合 PPO 后，骷髅/蜘蛛改善（2.91/0.88）但**僵尸退到 18/20（2 死）**，因此混合 PPO 不作生产；下一步做分对手 PPO 后再蒸馏/路由。可变 loadout 的条件化 BC 已跑通：剑系三种 loadout 对僵尸/苦力怕/蜘蛛全胜，**骷髅仍 0/5（无盾时全死）**，需要骷髅专项数据/DAgger；空手仅苦力怕可胜。
- `navigate` 的终点/缺口/台阶由种子在 `executor/src/rl/navigate.ts` 里确定；观测只有
  6 个方向探测，没有地图/LiDAR，迷宫类地形不可学。
- `navigate` 掉落（y<79）后身体仍在下坠；重置路径必须先显式重生再 readiness 检查，
  否则会 503（本轮已修）。`shieldActive` 仍通常恒 0；reset 不清 `attackIssued`。
- 伤害/击杀归因是 UUID HP 差 + 近期合法攻击，不是服务器 killer 事件。
- HTTP owner 无 TTL；客户端崩溃可能留下 owner，需要原 client stop 或重启桥。
- CPU-only 强制；`tools/start-rl-training.mjs` 仍接受 cuda/mps，Python 会拒绝以避免虚报。

### 4.4 规划器/judge
- 目标是有限模板，不是通用 NLU；部分响应分支只拒显式 unknown，未做全量 schema 校验。
- 预算 reserve 与下一次 checkpoint 写入之间崩溃会丢一次估算；RPM/semaphore 不持久化。
- judge 默认 shadow、auto 关闭；离线 P3 gates 未接入授权（返回 `NOT EVIDENCED`）。
- 本机 `planner/.env` 的价格字段是估算值（$0.5/$1.5 每百万 token），不是官方报价；
  预算上限 $1 仍生效。真实模型链只在内存夹具上跑过，没有对正式专服发过模型计划。

### 4.5 工具/平台
- `start-planner-dsh.mjs` 面向"provider 带 api/baseURL/apiKeyEnv"的 DSH 配置格式；
  当前 DSH 版本用插件式配置（只有模型列表），该启动器**无法解析**，见 §3 的说明。
- YAML 回退解析器不支持锚点/别名/merge key/多文档，`!!js` 永不求值。
- RL 桥必须跑 `dist/src/rl/server.js`（ROOT 依赖编译目录），不能直接 tsx。
- 本机 HTTP 代理环境的 `NO_PROXY` 含 `[::1]` 会让 httpx 抛 `Invalid port`；
  运行模型调用前需清理该项（已在报告中记录）。

## 5. 复现时需要重新生成、不能继承的东西

- `.server/` / `.server-rl/`（世界、server.jar、RCON 密码、白名单）——已忽略，不入库。
- `planner/runs/`、`rl/runs/`（checkpoint、token、日志、NPZ/ZIP）——已忽略。
- 模型权重与演示数据：需要重新采集/训练，且与 token 分开存放。
- 真实 LLM 端点与 key：只放在本机 `planner/.env`（已 ignore）。
