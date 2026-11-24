# mc-companion

Minecraft Java **1.21.6** 中文陪玩 Bot：Node/TypeScript 负责实时游戏控制、规则、
十三项确定性技能、唯一身体调度与 HTTP 桥；Python 负责常驻可靠协调、LLM 规划与可选
judge；另有完全隔离的任务化 RL：`mc-rl-v2`（打斗 `duel` + 寻路 `navigate`，
Gymnasium + SB3 PPO）与 NvN 通用打斗（entity attention + pointer + recurrent
BC/PPO/MAPPO/league，见下文）。

本仓库是依据 `AGENT_REPRODUCTION_SPEC.md`（1359 行规格）从空目录重建的实现。
规格是行为的权威来源；`docs/INTERFACES.md` 固定跨模块签名。

## 最新状态（2026-11-24）

### 当前最佳 NvN 模型：B1

```text
权重：rl/runs/nvn-general-pointer/obs-v2/dual-bc/adapter/policy.pt
冻结副本：artifacts/nvn-b1/b1-adapter.pt
```

B1 = **v2 通用 actor + A2 zero-init adapter 的 BC 冷启动**，不是 MAPPO/自博弈产物。

| 场景 | 结果 |
|---|---:|
| 2v2 standard | **45/50（90%）** |
| 3v3 standard B12 | **48/50（96%）** |
| 4v4 standard B12 | **50/50（100%）** |
| 1v2 standard B12 | 46/70（66%，多 block；旧 v2 基线 41/50=82%，不同 block，方差大） |
| 1v2 同 seed 基线 vs adapter | 13/25 vs 12/25（无回归） |

装备筛查（2v2，10 局）：

| B gear | 结果 |
|---|---:|
| none | 10/10 |
| leather | 10/10 |
| iron | 0/10 |

iron 不是模型失败：scripted teacher 在 1v2 standard+iron 下也是 **0/10**，属于场景失衡；当前不在 iron/diamond 上微调。

### B1 零样本泛化（没有为 mob 训练）

单 mob（AI，10 局筛查）：

```text
zombie   10/10
skeleton 10/10
creeper   8/10
```

1v2 mob（50 种子）：

```text
2 zombie          46/50（92%）
zombie + skeleton 42/50（84%）
```

player + mob（敌方玩家为脚本 bot，单 learner）：

```text
player + zombie        43/50（86%）
player + skeleton      49/50（98%）
2 player + zombie      48/50（96%）
player + 2 zombie      10/10（10 局筛查）
```

注意：这些是 **1 learner vs 脚本敌人**，不是 2v2 多 learner；不能当作完整 NvN 成绩。

### B1 训练链

```text
v1 1v2 B12（577 obs）
  -> v1→v2 zero-pad（717 obs）
  -> v2 1v2 PPO 微调（base）
  -> 双脚本教师采集 100 局 / 2909 样本
  -> 冻结共享 actor，只训练 A2 zero-init adapter（BC，3 epochs，lr 1e-4）
  -> B1
```

关键点：

- A1 保持 v2 base 能力，不被 2v2 BC 破坏；
- A2 只加 zero-init residual adapter；
- B1 的 A2 仍是硬编码 adapter，不是角色自涌现。

完整复现见 [docs/NVN_B1_REPRODUCTION_2026-11-21.md](docs/NVN_B1_REPRODUCTION_2026-11-21.md)，
一键脚本见 [scripts/reproduce_b1.sh](scripts/reproduce_b1.sh)。

配套记录：

- [NVN_MOB_TRANSFER_2026-11-21.md](docs/NVN_MOB_TRANSFER_2026-11-21.md)：mob / player+mob 零样本
- [NVN_GEAR_MATRIX_2026-11-21.md](docs/NVN_GEAR_MATRIX_2026-11-21.md)：装备矩阵
- [NVN_MARL_LEAGUE_ANALYSIS_2026-11-22.md](docs/NVN_MARL_LEAGUE_ANALYSIS_2026-11-22.md)：MARL / league 诊断

### MARL / league 现状（未解决）

已尝试：

| 方案 | 结果 |
|---|---|
| MAPPO（修复 recurrent hidden 后） | 2v2 同 seed **7/10**，低于 BC adapter 10/10 |
| one-sided league 2k | 4W / 2L / 4D（随机侧） |
| league 5k | 1W / 4L / 5D（退化） |
| 独立 actor + per-agent critic（近似 reward） | 0W / 2L / 8D |
| 独立 actor + 伤害归因 | 3W / 5L / 2D |
| KL-to-BC 1k（干净 5 局/block） | 2W / 7L / 1D，不优于 B1 |

诊断结论：

1. 共享 actor + 只训 A2 adapter 使角色无法独立学习；
2. 团队奖励 + 共享 advantage 的信用分配不可识别；
3. 固定 scripted 对手不是 self-play；
4. 长连接 bridge 会累积状态，**必须每 5 局重启 bridge 再评估**；
5. 2k/5k 短跑不足以证明 MARL 有效。

当前决定：

```text
保留 B1 作为交付基线
league 暂停
下一步优先 offline RL（IQL/AWAC）或大规模并行环境
```

### 验证

```text
RL Python：156 passed
JS 规则测试：13 passed
```

### 仍缺

- 真正的多 learner self-play / league；
- 角色自涌现（role assignment 由 policy 学出来）；
- 公平的 iron/diamond 装备场景（A 队需要同步配装）；
- mob 专项训练与真实客户端验收；
- 真实 1.21.6 专服的 EULA/启动验收（需用户确认后才执行）。

## 目录

```text
executor/   Node/TS：调度器、13 技能、反射、HTTP 桥、RL 桥、测试
planner/    Python：常驻协调器（daemon）、模型客户端、目标校验、judge
rl/         Python：Gymnasium Env、PPO、示范采集、BC、评估
schemas/    跨语言 JSON Schema 与共享正反例（Node + Python 都消费）
tools/      服务器/训练启动器、RCON、DSH 启动器、实服验收脚本
docs/       接口图、运行手册、缺口说明
artifacts/ 冻结的关键 checkpoint / dataset / 复现清单
validation/ 已提交的验收证据（运行时会新增）
```

## 快速开始（本机，不含真实服务器）

```bash
# Node executor
cd executor
npm ci --cache ./.npm-cache
npm run typecheck && npm test

# Python planner
cd ../planner
python3.11 -m venv .venv        # 或 uv venv --python 3.11 .venv
.venv/bin/pip install --require-hashes -r requirements-dev.lock.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python -B -m pytest tests -q -p no:cacheprovider

# Python RL（CPU）
cd ../rl
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-resolved-cpu.txt
MPLCONFIGDIR=$PWD/runs/mpl-cache .venv/bin/python -B -m unittest discover -s tests -v
```

完整启动顺序、端口与验收步骤见 [docs/RUNNING.md](docs/RUNNING.md)；
已知缺口与"未完成项"清单见 [docs/KNOWN_GAPS.md](docs/KNOWN_GAPS.md)。

## 边界

- 默认单 Bot、单主人、本机 loopback；正式陪玩与 RL 训练完全隔离（不同世界、账号、端口、密码）。
- LLM 只能生成"计划"，不能运行代码、控制台命令、RCON、鼠标或直接控制身体。
- 不能把 HTTP 202 当动作完成；未知副作用标记 `effectState=unknown` 且不自动重试。
- 训练成绩只统计模型独立输出动作的结果，脚本教师代打不计入模型成绩。

## 历史验收（2026-10-24；executor/planner/RL v1）

| 验收 | 结果 |
|---|---|
| executor 类型检查 + 构建 + 编译产物测试 | 通过；**417/417** 测试 |
| planner pytest | **553 passed, 3 skipped**（skip 为跨语言用例，需夹具） |
| 跨语言 HTTP（真实 TS 桥夹具 + 真实 Python 协调器） | **3 passed** |
| rl unittest（fake bridge） | **103 passed** |
| tools 自测 | **19 passed**（9 + 10） |
| 真实 1.21.6 专服，bot-only | **12/12 场景**：合成链、放桌、装备回读、采矿双证、采集、击杀、68 格小屋 |
| 反射线上 | selfDefense 触发并执行；selfPreservation `lava_escape`→`flee` |
| 隔离 RL 协议（真实训练服 + RCON 致死） | **15/15** |
| 真实模型 → 原子计划 → 执行 → 反馈 | 成功（`deepseek-flash`，$0.00034） |
| 自托管 judge（v1/systemone，so1 + Qwen0.5B） | 真实概率、shadow 模式可接入 |
| RL 训练链路（演示→BC→DAgger→PPO→评估） | 打斗静止僵尸 **10/10 kill**（PPO）；会还手僵尸：DAgger 策略 + 安全层 **150/150 kill、0 死亡**；combat（铁剑+盾+铁甲 vs 僵尸/苦力怕/骷髅/蜘蛛）**80/80、0 死亡** |
| RL 寻路任务（mc-rl-v2 `navigate`） | 脚本教师 8/9 局到终点；BC 与 BC→PPO 独立评估均 **5/5 success**（第一阶段中线可通课程） |

一键复跑：`node scripts/verify-all.mjs`（写 `validation/verification-summary.json`）。
实服技能验收：`node scripts/live-acceptance.mjs`（证据 `validation/live-skill-acceptance.json`）。
完整证据矩阵与真实模型/RL 实验记录见 [docs/REPRODUCTION_REPORT.md](docs/REPRODUCTION_REPORT.md)；
RL 任务契约与寻路 runbook 见 [docs/RL_TASKS.md](docs/RL_TASKS.md)。

这些数字是**本机观测值**，不是重跑保证；训练/RL 没有真实服务器成绩。已知缺口、未验证项
与本次修复过的真实缺陷见 `docs/KNOWN_GAPS.md`。
