# mc-companion

> **语言 / Language**: **简体中文** · [English](README.en.md)

能在真实 **Minecraft Java（`1.21.6` – `26.1` 可配置多版本）** 生存世界里与你一起玩的 **中/英双语（`MC_LANG=auto|zh|en`）** AI 陪玩搭子：**无需处处下令即可自主跟随陪伴、看得懂玩家行为与环境变化、按背包与仓库库存缺口顺手采矿与补给、自动跟随你的聊天语言交互、遇险能 10Hz RL 风筝护主并在安全后无缝续跑**。

---

## 系统架构（v2 · 自发协作型陪玩搭子）

采用 **5 服务分层解耦架构** + **双系统协作认知（System 1 本地快直觉 + System 2 云端慢推理）**，所有身体动作统一收口至唯一身体调度器（`P0 Reflex > P1 Player > P2 Arbiter > P3 Plan > P4 Proactive`）：

![mc-companion v2 五服务双系统协作架构](docs/assets/architecture.png)

| 层级 | 延迟 / 成本 | 负责的事情 | 示例 |
| --- | :---: | --- | --- |
| **规则、伴随与反射层** | `0ms` / 免费 | 急停、精确指令、默认空闲跟随与安全脱困、防溺水/岩浆、洞穴照明、护主自卫 | `停`、`跟我来`、`砍4个木头`、闲时跟跑/回头/蹲起回应 |
| **本地 JEV 快思考（System 1）** | `~60–160ms` / 免费 | 聊天模糊意图分流 + 高频态势直觉（Grounded 参数绑定，0 云端成本） | `到我这边来` → 过来；捡掉落物、按库存缺口采露面矿、暗处插火把 |
| **在线 LLM 慢思考（System 2）** | `1–3s` / API | 多步任务编排、共享协作黑板与仓库记忆、真实配方查缺料、中文闲聊与提议分工 | `给我你的镐`、`帮我把这个地方打通`、`做石剑还缺什么？` |
| **近战 RL 策略** | `~10ms` / 免费 | 10Hz 近战微操、少打多风筝、地形/地洞走位与战中吃肉回血 | 遇怪自卫、主动护主、清怪 |

- **单身体与优先级护栏**：任何安全反射（`P0`）或玩家指令（`P1`）都能 0ms 抢占后台伴随与主动动作（`P4`），急停词绕过所有模型。
- **快慢双系统协同**：高频态势判断（捡漏、按「背包 + 仓库记忆」库存缺口补采露面矿、洞穴照明、生存补给）由本地 0.5B JEV 零成本完成；复杂多步规划、指代消解与分工对话由云端 LLM 承担。
- **行为边界与言行一致**：无指令时默认空闲跟随（显式 `stop` 即锁定原地）、野外露天不浪费火把、不擅自挖地道或伐木；被安全阀拦截的动作严禁发出虚假行动承诺，只读问答不假装执行动作。
- **多版本与双语支持**：支持 `Minecraft 1.21.6` – `26.1`（`MC_VERSION` 配置或留空自动协商，自动适配铜装备/铜箱子与挖矿速度修复）；支持 `MC_LANG=auto|zh|en`（默认 `auto` 自动跟随玩家中/英文聊天）。

---

## 实战演示（Demo）

### 1. 中文自然语言陪玩交互
真实 1.21.6 服务端内，玩家通过公屏输入中文自然语言指令，Companion 实时路由、规划并执行反馈：

https://github.com/user-attachments/assets/e753bfb1-1c5a-482d-a379-8f9cc1cad064

### 2. 真实生存场景即时近战
实际生存遭遇敌对生物时，Executor 实时接入 10Hz RL 策略执行高频走位与挥剑风筝：

https://github.com/user-attachments/assets/a79cfc34-fa0f-423c-af45-fa0d5eb8361f

### 3. 单权重自涌现分工：肉盾 + DPS 协同打怪
两个 Bot 加载**完全相同的单份权重**，无人工角色标签，按局势与装备自发分化为「前排抗伤肉盾」与「外侧输出 DPS」协同清怪：

https://github.com/user-attachments/assets/a512c0e9-5b14-4f98-b850-25a639f05d5d

<details>
<summary>展开更多斗兽场演示（1vN 少打多风筝 / 2v2 / 4v4 规模对抗）</summary>

#### `Kite-v1` 单挑僵尸 + 骷髅（少打多冷却风筝）

https://github.com/user-attachments/assets/e132a061-5f04-405e-b4c2-51624ebe229f

#### `Kite-v1` 双 Bot 协同打僵尸 + 骷髅

https://github.com/user-attachments/assets/37524925-d25c-4a46-a617-b48c33f58008

#### `Kite-v1` 2v2 对抗（蓝方 RL vs 红方脚本 Bot）

https://github.com/user-attachments/assets/a6eddb77-0517-4dcf-94e0-6f2132cfda7b

#### `Kite-v1` 4v4 规模团战（蓝方 RL vs 红方脚本 Bot）

https://github.com/user-attachments/assets/c7809aa1-a837-4a13-bfa3-87b56c82325b

</details>

---

## 核心成果

### 1. 真实 1.21.6 生存陪玩闭环
- **全流程实服跑通**：内置 **19 项公开技能**（跟随、采矿、拾取、合成、建造、熔炼、箱子存取、插火把、睡觉、分享补给、狩猎、战斗等），支持真人主人中文互动与指代消解、默认空闲跟随与安全搭方块脱困、严格工具/武器/空手切换、背包+仓库库存驱动按缺口采矿、野外不浪费火把、**言行一致硬护栏**，以及遇怪自动 RL 护主后无缝续跑。
- **全仓自动化验证**：支持 `node scripts/verify-all.mjs` 多套件联合回归（Node Executor + Python Planner + Local Judge + 跨语言 HTTP 链 + RL + 工具链）。

### 2. 实战近战 RL 模型成绩单（`Solo-Kite-v3` · 2,400 局 6×50-Seed 独立评估）

默认实战权重 [`artifacts/nvn-solo-kite-v3/`](artifacts/nvn-solo-kite-v3/)（Phase 5 `SpatialNavSkip` 左右等变危险地形专家）在 6 套固定 50-seed 基准（共 2,400 局、`--random-sides`、零脚本代打）上全面验证：

| 评估套件（各 400 局） | 战绩 (W/L/D) | 胜率 | 核心亮点（对比 `Solo-Kite-v2`） |
|---|---:|---:|---|
| **危险地形纯神经策略 (`hazard_terrain` off)** | 352 / 46 / 2 | **88.00%** | **+16.50pp**；悬崖跌落 `27.25%→9.75%`（-64%），落水 `6.81%→0.59%`（-91%） |
| **危险地形实服安全罩 (`hazard_terrain` live)** | 336 / 50 / 14 | **84.00%** | **+5.25pp**；悬崖跌落 `12.50%→3.00%`（-76%），护盾拦截率下降 56.5% |
| **微地形 / 地洞 / 残血吃肉 (`terrain_sustain`)** | 346 / 54 / 0 | **86.50%** | **+17.75pp**；野外/地洞 1v2 **96–100%**，残血带牛排主动吃肉回血 |
| **1vN 差装备怪群 (`solo_pack`)** | 335 / 24 / 41 | **83.75%** | **+10.75pp**；有武器 350 局 **95.71%**，4 项 50/50 全胜 |
| **全装备防遗忘 (`gear`)** | 400 / 0 / 0 | **100.00%** | **400/400 不败横扫**；无盾 6 套基准举盾率严格 **0%** |
| **多人规模泛化 (`scale`, 2v2–4v4)** | 392 / 8 / 0 | **98.00%** | **+2.50pp**；3v3 / 4v4 / 2v2 铁套四项 **100%** |

---

## 快速开始

### 环境准备
- **Java 21**（运行 Minecraft 1.21.6 服务端）、**Node.js 20+**（Executor 与工具）、**Python 3.11+**（Planner / Judge / RL 推理服务）
- 首次初始化正式服、安装依赖与配置 `planner/.env` 请见 [`docs/RUNBOOK.md`](docs/RUNBOOK.md)。

### 启动完整 5 服务陪玩栈

```bash
# 1) 启动 1.21.6 正式专服（:25566，若默认 java 即为 Java 21 可省略 MC_JAVA）
MC_JAVA=/绝对路径/.tools/jdk21/Contents/Home/bin/java node tools/start-server.mjs

# 2) 启动 Solo-Kite-v3 实时战斗策略服务（:8940，默认加载 artifacts/nvn-solo-kite-v3/policy.pt）
node tools/start-nvn-policy.mjs

# 3) 启动本地 JEV 意图路由服务（:8792，可选，不启动则回退规则+LLM）
node tools/start-judge.mjs --backend so1 --model Qwen/Qwen2.5-0.5B-Instruct --device mps --port 8792

# 4) 启动 Node Executor（:8766，将 你的游戏ID 替换为你的 MC 用户名）
MC_HOST=127.0.0.1 MC_PORT=25566 MC_VERSION=1.21.6 MC_USERNAME=Companion MC_AUTH=offline \
HOST_PLAYER=你的游戏ID BRIDGE_HOST=127.0.0.1 BRIDGE_PORT=8766 FORWARD_CHAT=true \
MC_NVN_POLICY_PORT=8940 MC_INTENT_JUDGE_URL=http://127.0.0.1:8792 \
MC_INTENT_JUDGE_MODEL=Qwen/Qwen2.5-0.5B-Instruct MC_INTENT_JUDGE_THRESHOLD=0.45 \
node tools/start-executor.mjs

# 5) 启动 Python Planner（开启 System 1 本地快直觉 + System 2 主动协作大脑与中文对话）
cd planner && JEV_BASE_URL=http://127.0.0.1:8792 JEV_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
JEV_ENDPOINT=v1/systemone MC_JUDGE_MODE=shadow MC_SYSTEM1_MODE=active \
MC_AUTONOMY=lively MC_PROACTIVE=1 \
.venv/bin/python -u -B -m mc_planner.daemon --base-url http://127.0.0.1:8766 \
  --env-file .env --checkpoint runs/coordinator.json
```

> **仅测 RL 战斗 / 护主？** 只需启动 **① 服务端 + ② 策略服务 + ④ Executor**（去掉 `MC_INTENT_JUDGE_*` 变量）即可在 `127.0.0.1:25566` 直接开打。

### 游戏内常用指令示例
- **快捷控制**：`跟我来`、`过来`、`砍4个木头`、`停`、`站住`
- **多步任务**：`采集一些牛肉给我`、`帮我挖8个圆石然后做把石剑`、`帮我清理附近的僵尸`
- **状态与问答（不打断当前干活）**：`你背包里有什么？`、`做工作台还缺什么材料？`、`先做什么比较好？`

### 一键回归验证

```bash
node scripts/verify-all.mjs
```

---

## 技术报告与深入阅读

技术实现细节、架构权衡、训练方法论与完整实验数据均独立沉淀在 `docs/` 中：

| 文档 | 内容说明 |
|---|---|
| **[陪玩系统架构与工程实现报告](docs/reports/COMPANION_SYSTEM_TECHNICAL_REPORT.md)** | 5 服务分层设计、唯一身体调度器、任务中断自动续跑、本地 JEV 路由、`/craft-check` 防幻觉与安全边界 |
| **[NvN 通用近战强化学习技术报告（Phase 1–4B）](docs/reports/NVN_RL_TECHNICAL_REPORT.md)** | Entity-Pointer + 2.5D 地形 CNN + 物理 Mask 架构、域随机化与 Shaping、踩坑复盘及 1,600 局完整数据 |
| **[运行手册（RUNBOOK.md）](docs/RUNBOOK.md)** | 完整安装、端口隔离、4 路训练集群、本地旁观斗兽场与排障指南 |
| **[交互式项目演示（Showcase）](docs/mc-companion-showcase.html)** | 浏览器直接打开的交互式架构与 RL 图解 |
| **[冻结模型资产（Solo-Kite-v3）](artifacts/nvn-solo-kite-v3/README.md)** | Phase 5 权重文件、`SHA256SUMS` 与 6 套 2,400 局 50-seed 评估 JSON |
| **[全仓文档索引（docs/README.md）](docs/README.md)** | 跨模块接口契约、已知边界、历史阶段报告与仓库脚本清单 |
