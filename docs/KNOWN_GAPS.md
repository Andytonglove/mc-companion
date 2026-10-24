# 已知缺口与边界（重建版）

本文件记录**重建后的实际状态**，区分"规格声明的历史缺口"与"本次重建新发现"。
不要把它读成"已通过的质量结论"：没有证据支撑的项目一律写"未验证"。

## 1. 本次重建实际跑过的验证

| 套件 | 结果 | 说明 |
|---|---|---|
| executor `npm test`（编译产物） | 见 `validation/verification-summary.json` | 调度/技能/协议/RL 契约/运行时 |
| planner `pytest` | 549 passed, 3 skipped | 3 个 skip 是跨语言 HTTP 用例（需 `MC_INTEGRATION_READY`） |
| 跨语言 HTTP | 3 passed | 真实 TS 桥（内存夹具）+ 真实 Python 协调器；动作为内存、模型为 mock |
| rl `unittest` | 88 passed | 全部使用 fake bridge，不是游戏战绩 |
| tools 自测 | 19 passed | setup-rl-server 9 + start-planner-dsh 10 |
| 真实 1.21.6 专服（bot-only） | 12/12 场景 | `validation/live-skill-acceptance.json` |

真实专服验收的场景：health/capabilities、13 技能目录、场景搭建（RCON）、合成木板、
合成工作台、放置工作台、合成木剑、装备木剑/铁镐（回读实际槽）、铁镐采煤矿
（世界改变 + 掉落入包）、采集原木、击杀静止 NoAI 僵尸（同实体死亡）、建 5×5 小屋
（68 格 / 顶 25 / 地基 25 / 内空 27 / 门口 2 / 窗 3，`complete:true`）。

**没有做的真实场景**：需要真人主人的交付（`give_item`/`drop_item` 的主机拾取）、
真实反射引擎的线上行为（见 §3.2）、真实 LLM（未配置模型，L3 只跑了 mock/stub）、
隔离 RL 专服与训练（本机只跑了 fake-bridge 测试）、长时间/大样本验收。

## 2. 本次重建中发现并修复的真实缺陷（保留原理，避免复现）

1. **`bot.blockAt` 只接受 Vec3**。mineflayer 内部调用 `pos.floored()`；传 `{x,y,z}`
   会抛异常。原有实现把异常吞掉，于是静默变成"没有方块"：
   - `mining.ts`/`crafting.ts`/`building.ts` 的查表全部失败 → 采矿 38ms 内 `partial_mined`；
   - `reflex/modes.ts` 的岩浆检测同样失败（自保反射不会触发）；
   - 桥测试夹具也中招。
   修复：统一用 `Vec3`；`fakeBot.blockAt` 现在**主动抛错**模拟生产契约，避免再被掩盖。
2. **小屋放置的"一次轮询就放弃"**。服务端方块更新与库存同步是异步的，首轮"世界未变
   + 库存未减"不是失败证据。修复：在 2s 窗口内持续轮询，只有到窗口结束仍未确认才记
   `effectState=unknown`。
3. **小屋站位与目标格重叠**。`GoalNear` 的容差会让 bot 停在目标格内，服务端拒绝放置
   （"the block is still air"）。修复：站立点至少相距 2 格（切比雪夫），并对 `GoalBlock`
   精确补位一次，仍重叠则明确失败而不是记未知。
4. **合成成批操作**。一次 `bot.craft(recipe, N)` 中若有一次点击因 1.21.6 stateId 失同步
   被拒绝，会整批丢产出（实测 2 操作只到账 4/8）。修复：逐次合成、逐次核验库存增量。
5. **采矿掉落未进入拾取范围**。修复：在 2s 掉落窗口内最多走一步靠近掉落点（失败不影响
   未知/已知判定）。
6. **桥夹具的 `/tasks/:id` 需要账本**才能区分 202/410；桥把 `ledger` 作为可选依赖，
   运行时必须传入（`scheduler.results`）。

## 3. 与规格 §15.1 一致的未修复缺口

### 3.1 执行器/协议
- Node 台账只在进程内，**不是跨进程崩溃的 exactly-once**；重启后旧计划变 unknown，不自动重做。
- `give/drop/craft/place` 的部分失败（`toss_timeout`、`delivery_unconfirmed`、
  `placement_unconfirmed`、`craft_unconfirmed`）已尽量标 `effectState=unknown` 且
  `retrySafe=false`，但**客户端仍必须检查 `reason` 与 `retrySafe`**，不能只看 effectState。
- 唯一恢复只对 `collect_blocks` 的 known partial 开放；**Python 侧不构造恢复计划**，
  只校验 `rootFailureId`/`recoveryAttempt` 字段；"原计划 + 恢复计划"的累计证据缺失。
- 长轮询在 `pending=1` 过滤掉新记录时也会被唤醒（轻微低效，不影响语义）。
- 事件日志 >10000 的 gap 路径有实现但未被测试覆盖。
- 没有队列长度上限（计划/结果/事件有上限）。

### 3.2 反射与感知
- `pickup_items` 只报告"靠近次数"，不是拾取数量证明（规格明确如此）。
- 自身燃烧标志在 1.21.6 上可能不可读；摘要里 `onFire: null` 表示未知，不折成 false。
- 护主的"已确认攻击者"可以是另一名玩家；未知 source 不会清掉 3 秒内旧来源。
- 真实反射链：单测覆盖了触发/优先级/冷却，但**线上只验证了"关闭反射时的技能链"**；
  `MC_DISABLE_REFLEX=1` 是**测试专用开关**（不在规格配置里），用于让确定性战斗计划
  不被优先级 0 的自卫反射抢占。生产默认不设置。

### 3.3 合成/背包
- 逐次点击的 window/stateId 同步仍委托给 mineflayer 的 `bot.craft`；技能只做
  "打开窗口前检查、每次合成后读游标/同步库存、3×3 关闭前同步并回拷"。
  没有自己重实现每个 click 的 stateId 校验。
- 原始 `collect` 包（`pickupItemCount`）路径有模拟客户端测试，**没有真实服务器验证**。

### 3.4 规划器/judge
- 目标是有限模板，不是通用 NLU；部分响应分支只拒显式 unknown，未做全量 schema 校验。
- 预算 reserve 与下一次 checkpoint 写入之间崩溃会丢一次估算；RPM/semaphore 不持久化。
- judge 默认 shadow、auto 关闭；离线 P3 gates 未接入授权（返回 `NOT EVIDENCED`）；
  self_report 的 confidence 不是正确率。
- 夹具的简化技能不返回 `result.data.kind`，所以目标校验对夹具计划如实报"未验证"，
  没有为了好看放宽。

### 3.5 RL
- 只在本机用 fake bridge 跑通环境/训练/BC/评估；**没有启动 RL 专服、没有真实示范采集、
  没有真实 PPO 训练**。历史成绩数字属于原项目记录，不是本次重建的保证值。
- `shieldActive` 观测通常恒 0（step 的 finally 先清盾再取观测）；reset 不清 `attackIssued`。
- 伤害/击杀归因是 UUID HP 差 + 近期合法攻击，不是服务器 killer 事件。
- HTTP owner 无 TTL；客户端崩溃可能留下 owner，需要原 client stop 或重启桥。
- CPU-only 强制；`tools/start-rl-training.mjs` 仍接受 cuda/mps，Python 会拒绝以避免虚报。

### 3.6 工具/平台
- `start-planner-dsh.mjs` 优先用 DSH 应用里的 YAML 解析器；取不到时退到内部子集解析器
  （不支持锚点/别名/merge key/多文档，`!!js` 永不求值）。
- 构建路径：RL 桥必须跑 `dist/src/rl/server.js`（ROOT 依赖编译目录），不能直接 tsx。
- 自动 Java 探测是兜底；本机用 `.tools/jdk21` 的 Temurin 21 显式指定，已实测拒绝 Java 18。
- 大样本/长时验收（P1 长跟随、P2 百条真实模型任务、P3 校准）未做。

## 4. 复现时需要重新生成、不能继承的东西

- `.server/` / `.server-rl/`（世界、server.jar、RCON 密码、白名单）——已忽略，不入库。
- `planner/runs/`、`rl/runs/`（checkpoint、token、日志、NPZ/ZIP）。
- 任何模型权重与演示数据：需要重新采集/训练，且与 token 分开存放。
- 真实 LLM 端点与 key：只放在本机 `.env`。
