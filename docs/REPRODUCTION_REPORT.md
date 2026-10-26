# 复现报告（本机实测）

本报告记录"重建 mc-companion 并实际运行"的全部可核对结果。所有数字来自本机执行，
命令与证据文件都在仓库内；没有重跑的项一律标注"未验证"。历史训练成绩属于原项目记录，
**不是**本次重建的保证值。

## 1. 环境

| 组件 | 版本 / 位置 |
|---|---|
| macOS | arm64，10 核 / 32 GiB |
| Node | 26.3.1（executor 与 tools） |
| Python | 3.11.11；`planner/.venv`、`rl/.venv` 两个独立虚拟环境 |
| Java | Temurin 21.0.13（`.tools/jdk21`，通过 `MC_JAVA` 指定；系统自带 18/17/11 与 brew 23 均未使用） |
| Minecraft | Java 1.21.6 官方服务端（SHA1 `6e64…c59b`，57554576 bytes） |
| 正式专服 | `127.0.0.1:25566`，RCON 25575，`online-mode=false`，loopback |
| 隔离训练服 | `127.0.0.1:25567`，RCON 25576，白名单仅 `RLFighter`，独立世界/密码 |
| 模型 | DeepSeek OpenAI 兼容端点 `https://api.deepseek.com/v1`，`deepseek-flash`（来自本机 DSH 凭据库的 `DEEPSEEK_API_KEY`，只写入本机 `planner/.env`，不入库） |

## 2. 代码规模

提交 `0f6a609`：155 个文件、约 5.1 万行增量。三包：`executor/`（Node/TS）、
`planner/`（Python）、`rl/`（Python），另有 `schemas/`、`tools/`、`scripts/`、`docs/`、
`validation/`。

## 3. 自动化回归

命令：`node scripts/verify-all.mjs`（结果 `validation/verification-summary.json`）。

| 套件 | 结果 | 覆盖 |
|---|---|---|
| executor `tsc --noEmit` | exit 0 | 全仓严格类型检查 |
| executor `npm run build` | exit 0 | `dist/src` 编译产物 |
| executor 编译产物 `node --test` | **417 / 417** | 调度/台账/命令日志/原子计划/13 技能/桥/反射/运行时/RL 契约 |
| planner `pytest` | **553 passed, 3 skipped** | 协调器/checkpoint/预算/严格 JSON/目标校验/judge/daemon/一次性恢复 |
| 跨语言 HTTP | **3 passed** | 真实 TS 夹具 + 真实 Python 协调器（claim → 原子计划 → done → 重复 payload 200） |
| rl `unittest` | **103 / 103** | Gym 客户端、PPO/BC/评估/产物（fake bridge） |
| tools 自测 | **19 / 19** | setup-rl-server 9 + start-planner-dsh 10 |

## 4. 真实 1.21.6 专服（bot-only）

`node scripts/live-acceptance.mjs`，证据 `validation/live-skill-acceptance.json`：

| # | 场景 | 结果 |
|---|---|---|
| 1 | bridge/13 技能目录 | PASS |
| 2 | RCON 场景搭建 + 传送 | PASS |
| 3 | 合成木板（count 8） | PASS |
| 4 | 合成工作台 | PASS |
| 5 | 放置工作台（世界+库存双证） | PASS |
| 6 | 合成木剑 | PASS |
| 7 | 装备木剑（回读实际槽） | PASS |
| 8 | 装备铁镐（回读实际槽） | PASS |
| 9 | 铁镐采煤矿 ×2（世界改变 + 入包） | PASS |
| 10 | 采集橡木原木 ×2 | PASS |
| 11 | 击杀静止 NoAI 僵尸（同实体死亡） | PASS |
| 12 | 建 5×5 小屋 | PASS（68 格、顶 25、地基 25、内空 27、门口 2、窗 3，`complete:true`） |

## 5. 反射线上行为

证据 `validation/reflex-live.json`。

- **selfDefense**：在 4 格内召唤僵尸后，优先级 0 的 `reflex_self_defense` 任务被提交并执行
  （有界 pvp 1.2 s），Player 任务被正确打断；观察期内共 10 次。
- **selfPreservation**：在脚下放置岩浆后触发 `lava_escape`（`remainingLava:false`）随后 `flee`，
  观察快照 `onFire:true`（该版本可读）。
- **未线上验证**：guardHost（需要真人主人受伤）、regroup（主人 24..128 格）、cowardice
  （health≤6 + 10 格敌对）、unstuck（移动但无进度）——单测覆盖，线上未构造。

## 6. 隔离 RL 实服

启动：`.server-rl`（25567/25576）→ `node executor/dist/src/rl/server.js`（8890）。
证据 `validation/rl-live-verification.json`（`tools/verify-rl-live.mjs --allow-rcon-kill`）。

**15 / 15 通过**：无 token 401、健康/48 维、reset（`rl-1-42`）、第二 client 409、
step 契约、重复 step 同响应且不重复动作、同 step 不同动作 409、旧 episode 409、
冲突后当前回合仍可 step、RCON 致死 → `selfHealth` 锁 0 且只终结一次、显式 reset 恢复
（health 1）并可继续、`/stop` 释放 owner。

### 6.1 训练链路（真实桥，非 fake）

| 步骤 | 结果 |
|---|---|
| 冒烟（scripted 诊断） | 64 步 / 6 回合：5 kill + 1 incomplete；**不是模型成绩** |
| 示范采集（文档推荐参数） | 48/48 回合、615 步、48 次击杀（教师），`complete=True` |
| BC（250 epoch、batch 128） | 1000 次更新；留出集 joint accuracy **0.806**、attack precision **1.0**、recall **0.96**、loss 0.125 |
| BC 独立评估（seed 29000..29004） | **0/5 kill**、5 timeout、均值 −2.136 |
| BC→PPO 微调（2048 步、lr 5e-5、ent .001） | 80 次真实更新、8 个检查点、训练期 41 kill/50 回合 |
| PPO 独立评估（同种子） | **0/5 kill**、5 timeout、均值 −2.746 |

对照规格记载的历史结果（BC 单独 0/5、BC→PPO 3/5）：本次重建在**本机**没有复现出微调增益，
这是一个真实结果，不宣称"训练成功"；采样时序、随机种子与小样本都不同。训练期间
41/50 击杀来自探索采样，而确定性评估 0/5，正好印证书中"不要用采样期数字冒充模型成绩"。

## 7. 真实模型整链（无真人）

- `mc_planner.verify_model`：`deepseek-flash`，一次调用 762 ms，usage 9/1 tokens，**未发送任何游戏动作**。
- 内存夹具链（真实 TS 桥 + 真实 Python 协调器 + 真实模型）：
  命令"收集两块橡木原木，然后汇报背包数量" → 模型生成
  `collect_blocks{oak_log,2}` → `inventory` 两步原子计划（priority 1）→ 两步执行成功
  → 目标校验通过 → `/say` 反馈"完成了：收集两块橡木原木，然后汇报背包数量"。
  预算消耗 $0.0003445。证据 `validation/real-model-chain.json`、`validation/real-model-chain-fixture.log`。

## 8. 本次发现并修复的缺陷

1. `bot.blockAt` 只接受 Vec3：采矿/合成/建造/反射岩浆检测静默失效；统一修复并让 fakeBot 主动抛错。
2. 小屋放置"一次轮询即判失败"：异步方块更新/库存同步被误判，改为窗口内轮询。
3. `GoalNear` 容差使 bot 停在目标格内，服务端拒绝放置；改为站位≥2 格 + `GoalBlock` 补位。
4. 批量 `bot.craft(recipe,N)` 单次点击失同步会整批丢产出；改为逐次合成逐次核验。
5. 采矿掉落不在拾取范围；掉落窗口内最多走一步靠近。
6. **训练场 prepare 完全缺失**（`fullReady:false`、僵尸掉到 y=-60）；按规格 10.1 补齐
   gamerule/forceload/fill/屏障/出生点/传送，并校验平台存在后才传送。
7. `data get entity … UUID` 在 1.21.6 返回 `[I; a,b,c,d]`，解析器只认带连字符 UUID；
   增加整型数组解析（两条回归测试）。
8. 机器人死亡后重连（`respawn:false`）会永远等不到 `spawn`；桥在登录后检测死亡并显式重生。
9. 训练服丢弃连接后桥仍报 ready，reset 卡在 tick 等待；桥在断线后退出以便重启。
10. **跨层契约不一致**：`collect_blocks` 返回 `data.kind='collect'`，规划器目标校验只认
    `'collected'/'mined'/...`，导致采集成功被报"未确认"；已对齐并保留旧 kind 兼容。

## 9. 未验证 / 已知缺口

见 `docs/KNOWN_GAPS.md`。要点：真人主人的 `give_item`/`drop_item` 拾取、`guardHost`/`regroup`
线上行为、模型质量与长时大样本、planner 的 `collect` 恢复计划构造、1.21.6 逐次点击同步
仍委托 mineflayer、RL owner 无 TTL、DSH 桌面端的 deepseek 插件是 Anthropic Messages
协议（本项目只实现 OpenAI Chat，故改走官方 OpenAI 兼容端点）。

## 10. 复跑入口

```bash
node scripts/verify-all.mjs                  # 全量回归
node scripts/live-acceptance.mjs             # 正式专服 bot-only 12 场景
node tools/verify-rl-live.mjs --allow-rcon-kill   # 隔离 RL 协议 15 项
# 真实模型链（需要本机 planner/.env 与网络代理）
node executor/dist/test/fixtures/coordinatorServer.js /tmp/ready.json
cd planner && .venv/bin/python -B -m mc_planner.daemon --base-url <fixture> --env-file .env --once
```
