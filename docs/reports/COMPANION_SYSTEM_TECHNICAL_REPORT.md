# mc-companion 陪玩智能体系统架构与工程实现技术报告

> **版本基线**：2026-12-03 · Minecraft Java **1.21.6** · 全仓回归 `verify-all.mjs` **13/13 套件全通过**  
> **配套文档**：近战强化学习与 NvN 通用战斗架构详见 [NVN_RL_TECHNICAL_REPORT.md](NVN_RL_TECHNICAL_REPORT.md)；安装与运行步骤详见 [RUNBOOK.md](../RUNBOOK.md)。

---

## 一、设计目标与核心架构原则

在真实 Minecraft Java 1.21.6 多人陪玩场景中，一个“能听懂中文、能干活、能聊天、遇怪能风筝护主”的智能体面临三组天然冲突：
1. **延迟冲突**：急停、防溺水、近战走位要求 `0–100ms` 响应，而多步任务规划与自然语言闲聊需要 `1–3s` 的 LLM 推理；
2. **身体所有权冲突**：多条指令、自卫反射、长时多步计划与近战策略若同时操控 Mineflayer，必然造成按键互抢、状态撕裂与副作用失控；
3. **安全与可靠性冲突**：LLM 不能直接执行控制台命令或自由代码，网络/推理异常不能导致已产生副作用的动作被盲目重放。

为此，`mc-companion` 采用 **5 服务分层解耦架构** + **四层智能分工** + **唯一身体调度器（Single Body Owner）**：

```mermaid
flowchart LR
    P["真人主人 (MC 1.21.6)"] -->|"公屏聊天 / 游戏状态"| S["① MC 1.21.6 专服 (:25566)"]
    S <-->|"Mineflayer 协议"| E["④ Node Executor (:8766)\n唯一身体调度器 + 13 技能 + 反射 + TaskResume"]
    E -->|"0ms 规则未命中 · 封闭意图分类"| J["③ 本地 JEV 服务 (:8792)\nQwen2.5-0.5B v1/systemone (~82ms)"]
    E <-->|"HTTP /commands /plans /craft-check"| PL["⑤ Python Planner (daemon)\n常驻协调器 + LLM 规划/对话 + 仲裁"]
    E <-->|"TCP 10Hz 观测/动作 (~10ms)"| RL["② NvN RL 策略服务 (:8940)\nSolo-Kite-v2 (1818-d)"]
```

### 四层智能分工

| 智能层 | 负责模块 | 延迟 / 成本 | 职责边界 | 典型例子 |
|---|---|---:|---|---|
| **规则与反射层** | `executor/src/core/chatRouter.ts`<br>`executor/src/reflex/modes.ts` | `0ms` / 零成本 | 急停、高频确定指令、防溺水/避岩浆/护主/自卫与超距脱战 | `停`、`跟我来`、`砍4个木头`、落水自保、遇怪自卫 |
| **本地 JEV 层** | `judge/` (`v1/systemone`)<br>`executor/src/core/intentJudge.ts` | `~82ms` / 零 API 费 | 单次前向读 logits 做**封闭选择题**（意图路由与候选仲裁），不生成自由文本 | `到我这边来` → `come`；`先做什么好？` → `chat` |
| **在线 LLM 层** | `planner/` (`planner.py` / `dialogue.py` / `arbiter/service.py`) | `1–3s` / API 计费 | 做**开放式主观题**：结合实时背包、周边观测与 `/craft-check` 配方事实编排 1–4 步白名单计划或中文对话 | `采集一些牛肉给我` → 狩猎+拾取+交付；`做石剑还缺什么？` |
| **近战 RL 层** | `rl/` + `scripts/nvn_live_policy_server.py` + `executor/src/rl/nvnPolicyCombat.ts` | `~10ms` / 零 API 费 | 10Hz 高频近战微操（目标选择、风筝、2.5D 微地形/地洞走位、战中吃肉、主人 `isAlly=true`），断线自动回退 `mineflayer-pvp` | `attack_mob`、`guardHost`、`selfDefense` |

---

## 二、Node/TypeScript 执行层：唯一身体与确定性技能

Node 进程（`executor/`）是唯一连接 Minecraft 服务端并拥有身体控制权的进程，对外在 `127.0.0.1:8766` 暴露契约化 HTTP 桥。

### 1. 唯一身体调度器与状态机不变量（`executor/src/core/scheduler.ts`）
- **单活任务与优先级抢占**：同一时刻仅允许 1 个活跃任务驱动身体；优先级分级保证安全与战斗反射（`P0`）可抢占普通玩家任务与多步计划，主人 `stop` 立即触发 `intentRevision` 递增并取消当前计划与任务。
- **双版本防陈旧护栏（`sessionId` + `intentRevision`）**：
  - Bot 死亡/重生或断线重连会推进 `sessionId`；
  - 主人发送新控制指令或急停会推进 `intentRevision`；
  - 任何携带旧 `sessionId` 或旧 `intentRevision` 的计划/步骤均被拒绝执行，杜绝“死后继续跑旧任务”或“刚喊停却又接到延迟 LLM 计划”。
- **副作用诚实语义（`effectState`）**：
  - HTTP `202 Accepted` 仅代表任务入队，不代表完成；
  - 技能执行后依据真实世界观测确认产出（背包增量、实体击杀等）；若超时或异常导致副作用不可确认，标记 `effectState = 'unknown'` 并**严禁自动重放**，交由上层向主人诚实汇报。

### 2. 13 项确定性技能与实服可靠性加固（`executor/src/skills/`）
执行层封装了 13 项可校验、可取消的原子技能（`go_to_host`、`follow`、`collect_blocks`、`mine_blocks`、`craft_item`、`place_block`、`give_item`、`equip_item`、`attack_mob`、`eat_food`、`look_at`、`wait`、`chat` 等），并针对 1.21.6 实服手感做了系统性加固：
- **工具与采集适配**：按 1.21.6 方块注册表自动切换最优工具/空手；地表暴露面优先扫描，避免傻挖地底；支持显式牲畜狩猎与掉落物拾取闭环；
- **移动与交互体验**：`follow` 靠近主人自动让路防顶人；`STOP_TIMEOUT` 故障自愈防止状态机锁死；快通道任务完成后由 Executor 直接给出简洁中文播报。

### 3. 反射系统与任务中断自动续跑（`modes.ts`、`taskResume.ts`、`plans.ts`）
在真实生存中，Bot 经常在“砍树/挖矿/跟随主人”途中突然遭遇怪物袭击。若战斗结束后直接丢失原任务，陪玩体验会严重割裂。系统在**完全不破坏调度器不变量**的前提下，实现了双层无缝续跑：
- **快通道与常驻跟随续跑（`executor/src/core/taskResume.ts` · `TaskResumeController`）**：
  - 监听调度器 `onTaskEnd` 事件，当可恢复技能（`follow`、`go_to_host`、`collect_blocks`、`mine_blocks`、`attack_mob`）被 `preempted by reflex` 抢占且 `effectState !== 'unknown'` 时，自动扣减已完成量（`collected / mined / killed`），记录剩余目标数；
  - 待反射战斗结束、`scheduler` 回到 `idle` 并经过 `600ms` 稳定期及 `isAreaSafe()` 周边安全确认后，自动重新提交剩余任务（单次 `intentRevision` 最多续跑 `maxResumes = 3` 次防死循环）；
  - 只要主人下达 `stop`、新控制指令或 Bot 死亡/重生，立即清空挂起任务与常驻跟随状态。
- **多步 LLM 计划步骤级续跑（`executor/src/core/plans.ts` · `PlanExecutor.runStepWithReflexResume`）**：
  - 多步计划中的每一步同样具备反射中断恢复能力：等待最多 `20s` 直至反射清空回到 `idle`，校验 `sessionId / intentRevision / fault` 一致后按剩余量续跑该步骤并合并最终统计指标。
- **连续战斗反射与超距脱战（`executor/src/reflex/modes.ts`）**：
  - `guardHost`（护主）与 `selfDefense`（自卫）在持续交战中实时接入 Phase 4 NvN RL 策略；
  - 新增超距脱战保护（目标距离超过 `14` 格自动脱离连续战斗反射），防止 Bot 为追一只残血远怪丢下主人跑丢。

---

## 三、混合意图路由与本地 JEV 分类服务

为兼顾“零延迟响应常见指令”与“不滥用昂贵云端 LLM”，聊天入口采用三级漏斗路由：

1. **信任边界校验（`executor/src/core/chatRouter.ts`）**：
   - 仅当 `forwardChat = true` 且发言人严格匹配 `HOST_PLAYER`（并识别 1.21.6 / mineflayer 4.39 的 `<%s> %s`、`chat.type.text` 等玩家聊天键）时，才可授权身体动作或写入受信任指令日志；其他玩家/系统消息仅作只读上下文。
2. **第一级：0ms 确定性规则快通道（`chatRouter.ts`）**：
   - 整句急停词（`停 / 站住 / 别跟了 / stop` 等）直接推进 `intentRevision` 并取消运行中计划；
   - 明确单步指令（`过来`、`跟我来`、`砍4个木头` 等，支持中文数字与 40+ 方块同义词映射）直接提交技能，零延迟起动；
   - 复合句（含 `然后/并且/顺便` 或多动作动词）和问句（`够做工作台吗？`、`先做什么好？`）绝不截断为快通道，完整送往下游。
3. **第二级：~82ms 本地 JEV 封闭选择题（`judge/` + `intentJudge.ts`）**：
   - 规则未命中的自然表达发往本机 `127.0.0.1:8792`（`judge/` 提供 `v1/systemone` 接口，Apple Silicon MPS 上运行 `Qwen2.5-0.5B-Instruct` 仅需 `~82ms`）；
   - 通过单次前向读取受控候选 token 的 logits 概率分布完成分类（置信度超过 `MC_INTENT_JUDGE_THRESHOLD=0.45` 即生效），覆盖 `stop / come / follow / control / query / chat` 等封闭路由，并支持超时/离线自动回退。
4. **第三级：只读查询 vs 控制指令分离**：
   - `query` / `chat` 类只读问题**绝不推进 `intentRevision`、绝不打断正在执行的身体任务**，保证主人边让 Bot 砍树边聊天/查背包时丝滑无打断。

---

## 四、Python 常驻协调器、真实配方校验与中文对话

Python 侧（`planner/`）作为无身体所有权的常驻守护进程，通过长轮询与增量游标消费 Executor 的受信任指令队列：

1. **幂等状态机与断点恢复（`planner/src/mc_planner/arbiter/service.py`）**：
   - 完整生命周期：`CLAIMED → PLANNING → READY → SUBMITTING → MONITORING → DONE / FAILED / SUPERSEDED / UNKNOWN`；
   - 在 `POST /plans` 之前先将完整计划载荷落盘至 `checkpoint`，若网络丢失回执则原样重发同一 `planId`（绝不重新生成重复计划），并严格遵守截止时间与版本一致校验；
   - Coordinator 永远不替新意图调用 `POST /cancel`，身体取消权完全归属 Node。
2. **基于真实 1.21.6 数据的 `/craft-check` 防幻觉机制**：
   - 针对中文陪玩中高频的合成咨询（如“这些够做工作台吗？”、“做石剑还缺什么材料？”），Executor 新增 `GET /craft-check` 接口（`executor/src/bridge/plannerBridge.ts`），直接查询 Bot 实时背包、附近工作台与 1.21.6 真实配方；
   - Planner 在 `_mentioned_craft_target()` 命中可合成物品时主动调用 `/craft-check`，通过 `_format_craft_check_context()` 渲染出精确的中文缺料事实注入上下文，彻底消除 LLM 编造配方或数错背包的问题。
3. **本地优先的中文只读对话（`planner/src/mc_planner/dialogue.py`）**：
   - 简单问候、血量/位置状态查询、背包统计优先在本地零成本生成自然中文（内置完整中文化物品词表与量词：`块/根/把/面/张`）；
   - 需要推理的开放对话再调用受限 LLM（`max_tokens=180`、硬截断 180 字、剥离换行与 `/` 命令前缀），防止误发服务端命令。

---

## 五、安全边界与全仓跨语言验证体系

### 1. 安全边界
- **环境与端口隔离**：默认单 Bot、单主人、本机 `127.0.0.1` loopback；正式陪玩服（`.server/`, `:25566`）与 RL 训练集群（`.server-rl2..5`, `:25568..25598`）的世界、账号、RCON 端口与密码完全隔离；
- **LLM 最小权限**：Planner 只能产出有限白名单（1–4 步）的结构化 JSON 计划（经 `schemas/bridge/v1` 跨语言 Schema 校验），无法执行任意代码、RCON 或直接操控按键。

### 2. 全仓自动化回归（`node scripts/verify-all.mjs`）
一条命令串联 Node / Python / 跨语言 HTTP 链 / RL / 工具规则共 **13 个测试套件**，结果写入 `validation/verification-summary.json`（最新 2026-12-03 运行全绿）：

| 套件 | 覆盖范围 | 最新状态 |
|---|---|---|
| `executor:typecheck` / `build` / `tests` | TS 严格类型检查与编译 | PASS |
| `executor:node-test` | 调度器、13 技能、聊天路由、任务续跑、反射、Phase 4 RL 桥接 | **440 / 440 PASS** |
| `planner:pytest` | 协调器状态机、目标解析、对话、`/craft-check`、仲裁器 | **579 passed** (3 skipped) |
| `judge:pytest` | 本地 JEV HTTP 服务与路由边界 | **13 passed** |
| `cross-language:http-chain` | 真实 Node 夹具 + Python 协调器端到端幂等契约 | **3 passed** |
| `rl:unittest` + `rl:nvn-p0-pytest` | Task RL + NvN 实体指针/2.5D 网格/物理 Mask 回归 | **105 + 17 passed** |
| `tools:*`（4 套件） | `nvn-rules`、`rcon`、`setup-rl-server`、`start-planner-dsh` | **43 / 43 PASS** |

---

## 六、真实 1.21.6 实服运行演示

### 1. 玩家中文自然语言指令交互
展示真人玩家通过公屏发送中文指令，经由混合意图路由、唯一身体调度器与技能/规划链路完成端到端响应与反馈：

https://github.com/user-attachments/assets/e753bfb1-1c5a-482d-a379-8f9cc1cad064

### 2. 实际游戏场景即时战斗策略
展示真实生存场景下，Executor 通过 `:8940` TCP 策略服务实时驱动 10Hz 近战微操与护主/自卫：

https://github.com/user-attachments/assets/a79cfc34-fa0f-423c-af45-fa0d5eb8361f
