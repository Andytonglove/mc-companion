# mc-companion 陪玩智能体系统架构与工程实现技术报告

> **语言 / Language**: **简体中文** · [English](COMPANION_SYSTEM_TECHNICAL_REPORT.en.md)

> **版本基线**：2026-12-08（v2 · 自发协作型陪玩搭子架构）· Minecraft Java **1.21.6** · 19 项公开技能 · 双系统协作（System 1 本地 JEV + System 2 云端 LLM）  
> **配套文档**：近战强化学习与 NvN 通用战斗架构详见 [NVN_RL_TECHNICAL_REPORT.md](NVN_RL_TECHNICAL_REPORT.md)；安装与运行步骤详见 [RUNBOOK.md](../RUNBOOK.md)。

---

## 一、设计目标与核心架构原则

在真实 Minecraft Java 1.21.6 多人陪玩场景中，一个“能主动陪伴、能听懂中文、能干活、能聊天、遇怪能风筝护主”的智能体面临四组天然冲突：
1. **延迟冲突**：急停、防溺水、伴随回头、近战走位要求 `0–100ms` 响应，高频环境态势直觉要求 `<200ms` 且零云端费用，而复杂多步规划与自然语言闲聊需要 `1–3s` 的云端 LLM 推理；
2. **身体所有权冲突**：安全反射、玩家指令、长时多步计划、主动协作微行为与近战策略若同时操控 Mineflayer，必然造成按键互抢、状态撕裂与副作用失控；
3. **自发性与克制冲突**：既希望 Bot 不需事事下令（如空闲跟随、按背包+仓库缺口补采露面矿、洞穴照明、捡漏、白天安全打猎），又绝不能擅自挖地道/伐木、在野外浪费火把或疯狂刷屏；
4. **安全与言行一致冲突**：LLM 不能直接执行控制台命令或自由代码；网络/推理异常不能盲目重放未知副作用；被安全阀拦截的动作严禁向玩家说出虚假承诺。

为此，`mc-companion` 采用 **5 服务分层解耦架构** + **双系统协作认知（System 1 本地 JEV + System 2 云端 LLM）** + **唯一身体调度器（`P0–P4`）**：

```mermaid
flowchart LR
    P["真人主人 (MC 1.21.6)"] -->|"公屏聊天 / 行为时间线 / 视线"| S["① MC 1.21.6 专服 (:25566)"]
    S <-->|"Mineflayer 协议"| E["④ Node Executor (:8766)\n唯一身体调度 (P0-P4) + 19技能 + 反射/0ms伴随 + 24m真实感知"]
    E -->|"0ms 规则未命中 · 模糊路由"| J["③ 本地 JEV 服务 (:8792)\nQwen2.5-0.5B v1/systemone (~60-160ms)"]
    E <-->|"HTTP /observation /signals /commands /plans /proactive /craft-check"| PL["⑤ Python Planner (daemon)\nSystem 1 JEV闸门 + System 2 云端协作大脑 + CoopState/WorldMemory"]
    PL <-->|"4s 态势直觉 (v1/systemone)"| J
    E <-->|"TCP 10Hz 观测/动作 (~10ms)"| RL["② NvN RL 策略服务 (:8940)\nSolo-Kite-v2 (1818-d)"]
```

### 四层智能分工

| 智能层 | 负责模块 | 延迟 / 成本 | 职责边界 | 典型例子 |
|---|---|---:|---|---|
| **规则、伴随与反射层** | `executor/src/core/chatRouter.ts`<br>`executor/src/reflex/{modes,companionPresence}.ts` | `0ms` / 零成本 | 急停（锁 `stayPut`）、确定指令、默认空闲跟随、0ms 回头/蹲起/让路/洞穴照明/收工作台、防溺水游岸、避岩浆、3D LOS 护主自卫 | `停`、`跟我来`、`砍4个木头`、闲时自动跟跑、落水游岸、遇怪自卫 |
| **本地 JEV 快思考（System 1）** | `judge/` (`v1/systemone`)<br>`executor/src/core/intentJudge.ts`<br>`planner/src/mc_planner/system1_gate.py` | `~60–160ms` / 零 API 费 | ① 聊天模糊口语封闭路由；② 4s 节拍高频态势直觉闸门（动态可行候选过滤 + Grounded 参数绑定，不自由生成参数） | `到我这边来` → `come`；捡掉落物、按背包+仓库缺口采露面矿、洞穴插火把、自主补给 |
| **在线 LLM 慢思考（System 2）** | `planner/` (`proactive.py` / `planner.py` / `dialogue.py` / `arbiter/service.py`) | `1–3s` / API 计费 | 开放式协作与多步规划：结合 `CoopState` 共享黑板、`WorldMemory` 仓库记忆、`/craft-check` 配方事实与库存缺口编排 1–4 步计划或中文对话，受**言行一致锁**约束 | `给我你的镐`、`帮我把这个地方打通`、`做石剑还缺什么？`、黄昏过夜分工提议 |
| **近战 RL 层** | `rl/` + `scripts/nvn_live_policy_server.py` + `executor/src/rl/nvnPolicyCombat.ts` | `~10ms` / 零 API 费 | 10Hz 高频近战微操（目标选择、风筝、2.5D 微地形/地洞走位、战中吃肉、挥刀前复核武器/空手、主人 `isAlly=true`），断线自动回退 `mineflayer-pvp` | `attack_mob`、`guardHost`、`selfDefense` |

---

## 二、Node/TypeScript 执行层：唯一身体与确定性技能

Node 进程（`executor/`）是唯一连接 Minecraft 服务端并拥有身体控制权的进程，对外在 `127.0.0.1:8766` 暴露契约化 HTTP 桥。

### 1. 唯一身体调度器与状态机不变量（`executor/src/core/scheduler.ts`）
- **单活任务与五级优先级抢占（`P0..P4`）**：同一时刻仅允许 1 个活跃任务驱动身体；优先级分级为 `P0 Reflex > P1 Player > P2 Arbiter > P3 Plan > P4 Proactive`，任何安全反射或玩家指令都可 0ms 抢占后台伴随与主动行为；主人 `stop` 立即递增 `intentRevision`、取消当前计划并开启 `stayPut` 锁。
- **双版本防陈旧护栏（`sessionId` + `intentRevision`）**：
  - Bot 死亡/重生或断线重连会推进 `sessionId`；
  - 主人发送新控制指令或急停会推进 `intentRevision`；
  - 任何携带旧 `sessionId` 或旧 `intentRevision` 的计划/步骤/异步主动思考均被丢弃，杜绝“死后继续跑旧任务”或“刚喊停却又接到延迟 LLM 计划”。
- **副作用诚实语义（`effectState`）**：
  - HTTP `202 Accepted` 仅代表任务入队，不代表完成；
  - 技能执行后依据真实世界观测确认产出（背包增量、实体击杀等）；若超时或异常导致副作用不可确认，标记 `effectState = 'unknown'` 并**严禁自动重放**，交由上层向主人诚实汇报。

### 2. 19 项确定性技能、真实感知与实服可靠性加固（`executor/src/skills/`、`hostTracker.ts`）
执行层封装了 **19 项**可校验、可取消的公开技能（`follow`、`go_to_host`、`travel`、`collect_blocks`、`mine_blocks`、`pickup_items`、`inventory`、`give_item`、`drop_item`、`craft_item`、`place_block`、`attack_mob`、`equip_item`、`build_shelter`、`place_torch`、`sleep`、`chest`、`smelt`、`share_supply`），并配套真实感知与多轮实服加固：
- **24m 真实世界感知（`hostTracker.ts` + `observation.ts`）**：聚合 60 秒玩家行为时间线、`gazeTarget` 准星落点、24 格内敌对怪/可猎杀动物/精确掉落物（`droppedItem`）、`skyLight`/`outdoors`（露天判定）与**仅限真正露面的附近资源**（过滤埋地假矿），输出 4 类通用变化信号供 Planner 消费；
- **严格工具/武器/空手切换**：按 1.21.6 注册表自动升级背包最高级匹配工具（伐木用斧、采石用镐、战斗用剑/斧），无合适工具或武器时对任意非匹配手持物（含火把、泥土等）优先 0ms 切快捷栏空槽实现空手作业；NvN 每次挥刀前再次复核手持物；
- **采矿与寻路脱困安全**：石材/地形禁挖垂直竖井（`vertical_downward`），放行洞穴坡面露面矿石（保留 `isUnderOwnFeet` 防挖空脚底）；禁用 `mineflayer-collectblock` 内部 1×1 搭柱；正常行走允许 0 摔伤落差 `maxDropDown = 3`，卡住时自动切换安全脱困模式并在 ≥4 格高崖侧搭落脚方块安全下崖；
- **野外火把与工作台礼仪**：自动插火把检查 7 格光照间距与 `isOutdoorsOpenSky`（野外露天自动跳过，显式指令照常执行）；工作台 14 格内复用并在闲时自动收回。

### 3. 反射系统、0ms 伴随表现与任务中断续跑（`modes.ts`、`companionPresence.ts`、`taskResume.ts`）
- **0ms 真人伴随表现（`executor/src/reflex/companionPresence.ts`，Priority 4）**：未显式 `stop`（`stayPut = false`）时，空闲 1.5s 且距离 >4.5 格自动跟回玩家身边；支持闻声 0ms 回头看人、蹲起回应、建造/挖矿避让准星、洞穴暗处照明、顺手捡漏、收工作台与集火协助玩家目标；
- **快通道与多步计划双层无缝续跑（`taskResume.ts`、`plans.ts`）**：可恢复技能被 `P0` 反射抢占且 `effectState !== 'unknown'` 时，自动扣减已完成量并在安全恢复后按剩余量续跑；
- **3D 视线战斗评估与水域自救（`modes.ts`）**：战斗介入前综合校验 3D 视线、高度差与寻路绕路代价，杜绝隔墙空追；水下自动上浮并游向干岸；目标超距自动脱战。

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

## 四、Python 双系统协作大脑、仓库库存引擎与言行一致护栏

Python 侧（`planner/`）作为无身体所有权的常驻守护进程，通过长轮询消费 Executor 的受信任指令队列与变化信号，内置 `httpx` 传输异常连接池自动重置（兼容系统休眠唤醒）：

1. **System 1 本地 JEV 态势直觉闸门（`planner/src/mc_planner/system1_gate.py`）**：
   - 以 4 秒快节拍响应环境变化（`MC_SYSTEM1_MODE=active|shadow|off`），先根据实时观测动态过滤物理可行的候选姿态（`stay_silent`、`assist_gather`、`support_logistics`、`self_supply`、`regroup_near`、`escalate_llm`），再由本地 `Qwen2.5-0.5B` 做单次前向分类（~60–160ms，零 API 费）；
   - 所有动作参数由确定性 **Grounded Goal Binder** 从真实感知绑定（如洞穴暗度 `light <= 4` 且非露天才插火把），杜绝小模型编造参数；复杂社交与提议升级至 System 2。
2. **背包 + 仓库联合库存驱动引擎（`survival_needs.py` + `world_memory.py`）**：
   - 汇总 Bot 当前背包与 `WorldMemory`（SQLite 持久化家、箱子带新鲜度快照、POI 与偏好）中的矿石/锭/矿物块存量，按储备配额自动判断缺口；附近发现露面矿石且存量未达标时直接按缺口补采，存量一达标即自动停手；同时在白天安全且缺正经口粮时支持自主打猎（1–2 只）。
3. **System 2 协作大脑、幂等规划与言行一致锁（`proactive.py`、`planner.py`、`arbiter/service.py`）**：
   - `CoopState` 维护共享目标、分工角色、待确认提议、近轮对话与自主性档位（`lively / balanced / obedient`）；
   - `LlmPlanner` 支持口语指代消解（结合 `gazeTarget` 与背包自动解析“给我你的镐”“打通正前方”等），部分采集续采恢复计划自动刷新 `deadlineS`；
   - **言行一致硬不变量**：`ProactiveBrain` 中凡是被安全阀或库存校验拦下的动作，严禁原样输出陈述性承诺句；只读 `Dialogue` 禁止假装已执行动作或混淆玩家与 Bot 的武器装备；
   - 延续 `/craft-check` 真实 1.21.6 配方缺料核查与本地优先中文问答，彻底消除编造配方与数错背包。

---

## 五、安全边界与全仓跨语言验证体系

### 1. 安全边界
- **环境与端口隔离**：默认单 Bot、单主人、本机 `127.0.0.1` loopback；正式陪玩服（`.server/`, `:25566`）与 RL 训练集群（`.server-rl2..5`, `:25568..25598`）的世界、账号、RCON 端口与密码完全隔离；
- **LLM 最小权限**：Planner 只能产出有限白名单（1–4 步）的结构化 JSON 计划或低影响 P4 主动动作（经 `schemas/bridge/v1` 跨语言 Schema 校验），无法执行任意代码、RCON 或直接操控按键。

### 2. 全仓自动化回归（`node scripts/verify-all.mjs`）
一条命令串联 Node / Python / 跨语言 HTTP 链 / RL / 工具规则共 **13 个测试套件**，结果写入 `validation/verification-summary.json`（并配套 `node scripts/eval-companion.mjs` 离线协作剧本评测与 `scripts/trace-replay.mjs` 决策回放）：

| 套件 | 覆盖范围 | 最新状态 |
|---|---|---|
| `executor:typecheck` / `build` / `tests` | TS 严格类型检查与编译 | PASS |
| `executor:node-test` | 调度器（P0–P4）、19 技能、伴随表现、安全脱困、聊天路由、任务续跑、反射、Phase 4 RL 桥接 | **PASS**（核心回归 84/84 全绿） |
| `planner:pytest` | 协调器状态机、System 1 JEV 闸门、主动协作大脑、库存缺口引擎、言行一致、`/craft-check` 与对话 | **596 passed** (3 skipped) |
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
