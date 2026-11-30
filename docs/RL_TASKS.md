# RL 任务契约（mc-rl-v2）与训练 Runbook

本文件描述 2026-10-25 引入的任务化 RL 契约 `mc-rl-v2`：把原先只支持"打斗"的
`mc-rl-v1` 扩展为**同一观测/动作空间下的多任务**，新增 `navigate`（寻路/跳跃）任务。
训练与评估仍然只走隔离训练服（25567）+ 隔离 RL 桥（8890），不接触正式世界。

## 1. 为什么升级

`mc-rl-v1` 的硬限制让它无法表达"不需要规划的低层控制"：

- 观测固定 32 维、只描述"打斗目标"（僵尸位置/血量/可见性），没有目标点或地形；
- 动作只有 6 个头，**没有 jump / sprint**，走不过缺口、上不了台阶；
- 协议只有 `stage: stationary|pursuit`，没有任务概念，要加寻路必须另起一套桥。

v2 的取舍：**同一套 48 维观测 + 8 头动作，所有任务共用**。打斗与寻路都能用同一
策略容器训练/评估，后续可做多任务共享策略；代价是旧示范/旧权重作废，需要重采。

## 2. 任务

| task | 说明 | 终止条件（优先级从高到低） |
|---|---|---|
| `duel` | 与训练服上的 `mc_rl_target` 僵尸决斗；`stage` 仍为 `stationary`/`pursuit` | kill > death > out-of-arena > target-lost（truncated）> 400 ticks / 60 s |
| `navigate` | 从走廊西端跑到东端终点；种子决定缺口/台阶/侧柱/门洞位置 | success > fell/death > out-of-course > 600 ticks / 60 s |

`navigate` 的场地（`executor/src/rl/navigate.ts`，纯函数、种子确定）：

- 石地板 y=79（范围 ±12），侧墙 z=±4、y=80..82，形成 7 格宽走廊；
- 起点 (-9.5, 80, 0.5)，终点 (9.5, 80, 0.5)；终点判定：水平距离 ≤1.0 且 y∈[79.5,81.5]；
- 两道横墙 x=-4 / x=2，各有 2 宽 2 高的门洞（z0∈{-1,0}，覆盖中线，第一阶段中线永远可通）；
- x=-7..-6 一条 2 宽地板缺口（必须跳）；x=6 一格高台阶（必须跳上）；
- 1..2 根侧柱（z=±2），只放在两侧，不堵中线；
- 掉落判定 y<79.0；越界判定 |x|>11.5 或 |z|>5.5 或 y>84。

> 第一阶段刻意保持"中线可通"：脚本教师（不含转向/寻门）就能 100% 完成，
> 便于验证环境与训练链路。真正的绕障/避坑泛化需要下一阶段的随机门洞与地形课程。

## 3. 观测（48 维 float32，范围 [-1,1]）

前 32 维保持 v1 打斗特征顺序不变（老权重/文档可对照），第 32..47 维是任务扩展：

| # | 名称 | 含义 |
|---|---|---|
| 0..31 | `selfHealth`…`hasWeapon` | v1 打斗特征（`navigate` 任务里把"焦点"换成终点） |
| 32 | `goalForward` | 终点在本体坐标系的前向分量 /16 |
| 33 | `goalRight` | 终点在本体坐标系的右向分量 /16 |
| 34 | `goalDy` | 终点与脚部高度差 /8 |
| 35 | `goalDistance` | 到终点 3D 距离 /24 |
| 36 | `goalSinYawError` | 终点方向 yaw 误差的正弦 |
| 37 | `goalCosYawError` | 终点方向 yaw 误差的余弦 |
| 38 | `gapAhead` | 前方 1.5 格处（脚下一格）无地面 |
| 39 | `headBlocked` | 前方 0.6 格、头高处有实心方块 |
| 40 | `wallAhead` | 前方 1.5 格、脚高处有实心方块 |
| 41 | `solidLeft` | 左侧 0.9 格、脚高处实心 |
| 42 | `solidRight` | 右侧 0.9 格、脚高处实心 |
| 43 | `goalVelocityAlign` | 速度在目标方向上的分量 /0.6 |
| 44 | `taskNavigate` | 当前任务是否为 navigate（1/0） |
| 45 | `jumpReady` | 在地面且头顶 2 格无阻挡 |
| 46 | `sprintActive` | 当前是否在疾跑 |
| 47 | `courseProgress` | 1 − 当前距离/初始距离（clamp 0..1） |

地形探测使用 `Vec3` 调 `bot.blockAt`。此前的 plain object 调用会被 mineflayer
抛出 `pos.floored is not a function` 并被吞掉，导致所有探测恒为"空气"——v2 已修。

## 4. 动作（8 头 MultiDiscrete）

```
MultiDiscrete([3, 3, 5, 3, 2, 2, 2, 2])
头: forward(0/前/后) strafe(0/左/右) yaw(0,-15,-5,+5,+15 度)
    pitch(0,-10,+10 度) attack(0/1) shield(0/1) jump(0/1) sprint(0/1)
```

每个 step 至少 4 个真实物理 tick（`actionTicks=4`，`hold-minimum-variable-step`）。
`navigate` 任务里 attack/shield 会被接受但忽略；`duel` 任务同样可以 jump/sprint。

## 5. 奖励

`duel`（与 v1 相同权重）：

```
0.25*targetDamage - 0.3*selfDamage + 5*kill - 5*(death|outOfArena)
- 0.03*invalidAttack - 0.01 - 0.5*timeout + 0.03*(min(oldD,8)-min(d,8))
```

`navigate`：

```
0.5*(oldDistance - distance) - 0.01 + 10*success - 5*fell - 5*outOfCourse - 0.5*timeout
```

其中 `success/fell/out-of-course` 是终止项，`timeout` 只在截断且未成功时计。
奖励分量全部写入 `info.rewardComponents`（`progress/timeCost/success/fell/outOfCourse/timeout/total`）。

## 6. 协议差异（相对 v1）

- `protocolVersion: "mc-rl-v2"`；
- `/health` 新增 `tasks: [{id, stages, observationSize, actionNvec, featureNames}]`；
- `POST /reset` body 支持 `task: "duel"|"navigate"`（缺省 `duel` 保持 v1 客户端可用）；
  `task=navigate` 时传 `stage` 会被 400 拒绝；
- `info` 新增 `task`、`success`、`goalDistance`；
- journal 记录新增 `task`；
- 终止/截断语义不变（`terminated`/`truncated` 互斥，`reason` 字符串）。

## 7. Python 训练/评估接口

```bash
cd rl

# 诊断（脚本教师，navigate）
MPLCONFIGDIR=$PWD/runs/mpl-cache .venv/bin/python -B -m mc_rl.smoke \
  --base-url http://127.0.0.1:8890 --policy scripted --task navigate --steps 64

# 示范采集（种子决定场地布局）
MPLCONFIGDIR=$PWD/runs/mpl-cache .venv/bin/python -B -m mc_rl.imitation collect \
  --base-url http://127.0.0.1:8890 --task navigate \
  --run-dir runs/demos-nav --episodes 40 --max-steps 80 --seed 3000

# 行为克隆
.venv/bin/python -B -m mc_rl.imitation train \
  --dataset runs/demos-nav/demonstrations.npz --run-dir runs/bc-nav --epochs 200 --batch-size 64

# 独立评估（--task 必须与训练一致）
MPLCONFIGDIR=$PWD/runs/mpl-cache .venv/bin/python -B -m mc_rl.evaluate \
  --base-url http://127.0.0.1:8890 --task navigate \
  --model runs/bc-nav/bc_policy.zip --run-dir runs/eval-bc-nav --episodes 5

# PPO 微调（从 BC 权重继续；CPU）
cd ..
node tools/start-rl-training.mjs --task navigate --resume rl/runs/bc-nav/bc_policy.zip \
  --run-dir rl/runs/ppo-nav --total-timesteps 2048 --walltime-seconds 1200
```

`evaluation.json` 的 `aggregates` 现在同时给出 `successes/successRate/falls/outOfCourse/
killRate/returns`；`train` 的 `episodes` 段增加 `successes/falls/outOfCourse`。
`smoke` 的 `outcomes` 增加 `success/fall/outOfCourse`，并继续标注
`training=false / scoreEligible=false`（脚本教师成绩不是模型成绩）。

## 8. 本轮实测（2026-10-25，本机训练服）

| 步骤 | 结果 |
|---|---|
| `navigate` 脚本教师 smoke（160 步 / 9 局） | 8 success、1 local-step-limit（步数上限），0 fall |
| 示范采集（40 局，seed 3000） | 724 transitions |
| BC（200 epochs） | holdout joint accuracy 1.0000 |
| BC 独立评估（5 局） | **5/5 success**，meanReturn 19.14，successRate 1.0 |
| PPO 微调（1024 步，从 BC 起步） | 56/56 训练期 bridge 局全部 success；独立评估 **5/5 success**、meanReturn 18.96 |

这些数字是**本机观测值**，不是"已解决寻路"的结论：第一阶段场地中线可通，
教师策略是确定性直走+跳跃，BC 复现它并不证明泛化。真正的绕障/随机门洞/复杂地形
尚未验证（见 `docs/KNOWN_GAPS.md` §4.3）。

## 9. 打斗（duel）训练记录（2026-10-25/26）

装备固定：双方铁剑 + 盾 + 铁胸甲；`stationary` 的僵尸 `NoAI:1b`（不还手，测命中/走位），`pursuit` 的僵尸有 AI（会追会打）。

| 阶段 | 结果 |
|---|---|
| 脚本教师基线（stationary，200 步/16 局） | **15/15 kill**，每局 8–16 步 |
| 纯 BC（80 局示范 / 1021 transitions，joint 0.898、attack recall 0.99） | 独立评估 **0/10**，全部超时；逐帧对比显示移动头不前进，击退后停在 3.5 格外狂按攻击（非法） |
| DAgger（2 轮 × 30 局 learner 轨迹 + 教师标注，聚合成 1978 transitions） | 第 2 轮 rollout **10/30 kill**；最终 BC 独立评估 **10/10 kill**（5 刀一杀、0 受伤） |
| PPO 微调（stationary，1024 步 / 40 updates，从 DAgger 策略起步） | 训练期 **81/81 局 kill、0 death**；独立评估 **10/10 kill**、meanReturn 9.91 |
| 零样本 pursuit（会还手的僵尸） | 静止策略零样本 3/5 kill；再从静止 PPO 策略做 pursuit 微调 1024 步（40 updates）→ 训练期 79 kill/24 death，独立评估 **8/10 kill**（2 death） |
| v10：盾优先教师（2026-10-26） | 300+ 局实测：规则教师 **30/30**、线上 smoke 15/15；无需后撤，只“合法就砍、否则举盾、挨打后退一步” |
| v10 示范 → BC → DAgger | 60 局/861 transitions → BC 留出 joint 0.878（attack 1.0/1.0）；纯 BC 在 100 局里 99/100（1 次 no-op 死亡）；DAgger 第 1 轮（+557 transitions）仍 99/100 |
| **最终交付：DAgger 策略 + 安全层** | **150/150 kill、0 death、0 out-of-arena**（种子 10700–10749 / 11200–11249 / 11300–11349，与训练种子不重叠），平均 ~15 步 |
| PPO 对照 | 从 BC 微调 1024 步后独立评估 **99/100**（1 次 no-op 死亡）；加安全层 49/50，未作为最终交付 |

要点：

- **盾牌必须跨 step 保持**：控制器原先每步结束收盾，步与步之间的空窗会被僵尸白打；改成显式设置、只在 episode 结束释放后，教师/策略的伤害才稳定为 0。
- **pursuit reset 原本带伤开局**：僵尸在装备/瞄准阶段就自由行动，开局只有 12.6 HP。改为冻结召唤 + 4.5–5.5 格外启动 AI，开局固定 20 HP。
- **纯策略仍有 rare failure**：BC/PPO 偶尔输出“既不攻击也不举盾也不转向”的 no-op，面对持剑僵尸会 12 步内被打死。最终交付在模型外加了**确定性安全层**：朝向由教师的 yaw/pitch 规则给出，非攻击步强制举盾；模型仍决定攻击与移动。150 个未见种子上零失败。
- BC 单靠“模仿得好”（joint 0.898）不够——**分布一漂移就全盘失效**；DAgger 的价值是在 learner 自己会去到的状态上补教师标签。
- PPO 只在 DAgger 策略之上做小幅微调（`lr=5e-5`、`ent=1e-3`），没有从零探索；短预算从零学打斗仍不现实。
- 训练期的 `caffeinate -dimsu` 是必要的：Mac 睡眠 15 分钟会让桥 keepalive 超时退出，表现为“训练神秘失败”。
- 本轮修了两个环境缺陷：控制指令执行中本体死亡会被当成 500（现返回真正终局）；上局死亡未重生会让下一次 reset 卡 503（现启用自动重生 + 死亡事件锁存）。

## 10. 已知边界

- `duel` 已在静止僵尸上达标（10/10 kill），但**会还手的僵尸为 8/10（80%）**，仍有 2 次死亡；盾牌动作头仍未被策略学会使用；
- `navigate` 观测没有地图/LiDAR，只有 6 个方向探测，复杂迷宫不可学；
- 掉落立即终止，但身体仍在下坠，重置路径依赖"先显式重生再 readiness"的修复；
- HTTP owner 仍无 TTL（客户端崩溃需重启桥），这是 v1 遗留缺口；
- 训练/评估与桥独占：同一时刻只能有一个 Gym 客户端持有 owner，第二个会 409。

## 10. combat 任务（P0/P1，2026-10-26）

`combat` 是 `mc-rl-v3` 设计（`docs/archive/rl-v3-typed/RL_V3_PLAN.md`）的第一个落地任务，协议外壳仍是 `mc-rl-v2`，但观测是 **88 维、任务专属、公平信息**，动作是 **9 头**（8 个 v2 头 + `use`：0 无 / 1 拉弓 / 2 释放）：

- 删除了 RCON 读来的 `targetHealth`；观测里的 `estimatedTargetHealth` 由“命中事件累计伤害 + 武器/护甲伤害模型 + 不确定度”估计，RCON 只用于奖励/评估真值；
- 新增 `targetZombie/targetSkeleton/targetCreeper` 类型位、`selfX/selfZ/boundaryDistance`、武器/护甲属性；
- 新增最近 4 条事件环（age/actor/type/magnitude/dir）与 `estimatedTargetReady`、`projectileAge`、`fuseEstimate` 等事件推断特征；
- reset 支持 `opponent=zombie|skeleton|creeper|spider`：玩家固定铁剑+盾+铁胸甲；僵尸同套件，骷髅弓，苦力怕/蜘蛛无装备；全部冻结召唤、4.5–5.5 格外启动 AI。**弓箭实验已停用**：combat 玩家套件不再给弓；`use` 头仍保留在协议里，仅作未来食物/药水扩展，不参与当前策略。
- 竞技场修正：物理墙在 ±12，旧“出界”判定是 ±10，中间 2 格成了远程怪的合法风筝区。现把出界线对齐到墙内 ±11.8，玩家可以追到墙边把骷髅逼角。
- combat yaw 有 7 档（含 ±1°），用于弓箭瞄准；观测新增 `usingItem/bowDrawTicks/arrowCount/selectedItemClass/offhandShield/projectileInFlight/lastProjectileAge/aimArc`。

### 实测（训练服、无 guard、CPU）

| 策略 | 僵尸 | 骷髅 | 苦力怕 |
|---|---|---|---|
| 规则教师（各 20 局，seed 6000/6200） | 20/20 | 20/20（seed 6000） | 20/20 |
| BC（仅僵尸 40 局，688 transitions） | **18/20**（2 死） | — | — |
| 混合 BC（40 僵尸 + 20 骷髅 + 20 苦力怕，1425 transitions） | **15/15** | **1/15**（14 次出界） | **15/15** |
| 混合 BC + 骷髅 DAgger + 边界安全层 | 10/10 | **3/15**（7 出界、5 超时） | 10/10 |
| 近战教师（铁剑+盾，墙角修正后） | 30/30 | **5/5（9600–9604）** | 20/20 | 20/20 |
| 近战混合 BC（90 局/1451 transitions） | **10/10** | **4/10**（4 超时、1 死、5 杀） | **10/10** | **10/10** |
| **最终：混合 BC + 骷髅 DAgger 1 轮** | **20/20** | **20/20** | **20/20** | **20/20** |

**最终结论（2026-10-27 00:10）**：铁剑+盾+铁胸甲路线闭合。`runs/dagger-combat-melee-skeleton-4/round-1/bc/bc_policy.zip` 在四类各 20 个新种子上 **80/80 kill、0 death、0 out-of-arena、0 timeout**（僵尸 10000–10019、苦力怕 10200–10219、蜘蛛 10400–10419、骷髅 10600–10619；平均步数 16.2 / 7.1 / 15.3 / 28.9）。关键修复是出界线对齐墙内（±11.8），让近战能把骷髅逼到墙角；骷髅 DAgger 1 轮补上了“追击/墙角”的时序。**没有使用弓，也没有 guard**。

复跑示例：

```bash
cd rl
MPLCONFIGDIR=$PWD/runs/mpl-cache .venv/bin/python -B -m mc_rl.imitation collect \
  --base-url http://127.0.0.1:8890 --task combat --opponent zombie \
  --run-dir runs/demos-combat-zombie-1 --episodes 40 --max-steps 60 --seed 3000
MPLCONFIGDIR=$PWD/runs/mpl-cache .venv/bin/python -B -m mc_rl.imitation train \
  --dataset runs/demos-combat-zombie-1/demonstrations.npz --run-dir runs/bc-combat-zombie-1 --epochs 300
```

### PPO 上限实验（2026-10-27）

从最终近战 BC 策略热启动，`--task combat --opponent mixed`，3072 步、低学习率 1e-5、低熵 5e-4；随后把 combat 的自伤惩罚从 -0.3 提到 -0.8，并加“无伤击杀 +2”再跑 3072 步。

| 指标（同 10 个种子/类） | BC | PPO（原奖励） | PPO（无伤奖励） |
|---|---|---|---|
| 训练期胜率 | — | 164/165（1 出界） | 160/162（2 死、1 出界） |
| 僵尸 无伤/均伤/步数 | 5/10、3.68、15.4 | 7/10、2.94、16.3 | **7/10、2.21、15.1** |
| 苦力怕 无伤/均伤/步数 | 3/10、7.38、7.0 | 3/10、9.01、7.0 | 1/10、**9.86**、7.0 |
| 蜘蛛 无伤/均伤/步数 | 4/10、1.28、15.5 | 4/10、1.12、13.1 | 4/10、0.96、17.0 |
| 骷髅 无伤/均伤/步数 | 4/10、3.02、30.5 | 4/10、2.36、34.3 | 1/10、4.71、28.5 |

结论：**PPO 没有超过 BC 的稳定性**。它在僵尸/蜘蛛上略少掉血，但骷髅/苦力怕更差，训练期还出现死亡/出界；3072 步的低学习率热启动不足以把“无伤”学出来。无伤上限未达到，苦力怕爆炸仍是最大伤害源（均伤 7–10，最高 18.6）。因此当前生产候选仍是 BC 策略；PPO 保留为实验分支。

下一步若要冲无伤：给苦力怕单独做“砍一刀→后退重置引信→再上”的教师/课程，并把无伤奖励做成阶段性课程（先僵尸/蜘蛛，再骷髅/苦力怕），而不是全对手混训。

### PPO 迭代 2：critic 预热 + KL 约束 + 分对手课程（2026-10-27）

实现：
- `--critic-warmup-steps/--critic-warmup-epochs`：冻结 actor，用 BC 策略采 256/512 步，只训 value，再进 PPO；
- `--target-kl 0.002`：PPO early-stop，限制策略漂移；
- `--opponent creeper` 分对手课程，先从最大无伤缺口开始。

苦力怕专项（lr 1e-5、ent 2e-4、warmup 256、target_kl 0.002，实际跑到 1152/2048 步）：

| 对手 | 胜率 | 无伤/10 | 均伤 | 最高伤 | 平均步数 |
|---|---|---|---|---|---|
| 苦力怕（20 局） | **20/20** | **8/20** | **7.20** | 20.0 | 7.2 |
| 僵尸（10 局） | **10/10** | 7/10 | 2.21 | 7.36 | 14.3 |
| 骷髅（10 局） | **10/10** | 3/10 | 3.03 | 5.82 | 31.3 |
| 蜘蛛（10 局） | **10/10** | 3/10 | 1.60 | 3.2 | 17.9 |

对照 BC：苦力怕 20/20、无伤 7/20、均伤 7.82；僵尸 5/10 无伤、3.68；骷髅 4/10、3.02；蜘蛛 4/10、1.28。

结论：**KL + critic 预热让 PPO 不再崩**（全部 0 死/0 出界），苦力怕/僵尸的掉血略好于 BC；但**无伤仍未达成**（苦力怕最高伤 20，仍有接近爆炸致死的局），蜘蛛反而比 BC 略差。PPO 仍不是生产候选，BC 仍是 80/80 的默认；苦力怕专项 PPO 保留为实验分支。

### 苦力怕 hit-and-run 与无伤突破（2026-10-27）

苦力怕没有客户端可见的引信进度（1.21.6 metadata 只有 `swell_dir`），所以教师改为**纯时序 hit-and-run**：攻击后冷却未好就一律后撤，冷却好了再上，靠离开爆炸半径重置引信。

- 教师 10 局：**10/10 杀、全程 selfHP 20.0（0 伤害）**；
- 30 局示范 → 苦力怕专用 BC：**20/20 杀、20/20 无伤、均伤 0、最高伤 0、平均 8.4 步**（seeds 15500–15519）。
- 把苦力怕示范替换进混合数据重训统一 BC：苦力怕 20/20、无伤 13/20、均伤 3.84（旧 BC 7.82）；再补骷髅 DAgger 后：僵尸 19/20（1 死）、骷髅 20/20（均伤 5.88）、蜘蛛 20/20（1.04）、苦力怕 20/20（3.84）。**统一策略有明显取舍**：苦力怕/蜘蛛改善，僵尸/骷髅掉血变多；苦力怕专用 BC 是最稳的无伤解。

结论：**苦力怕的无伤已经解决（专用策略）**；统一策略还没做到“四类同时无伤”，当前生产仍是 BC 80/80，苦力怕可挂专用策略。

### Portfolio 蒸馏成单一模型（2026-10-27）

把“按对手路由”的最优专家（苦力怕零伤专用、僵尸/骷髅旧 BC、蜘蛛统一策略）各跑 30 局，采 2122 条示范，训练一个学生 BC（`mc_rl.distill`）：

| 对手 | 胜率 | 无伤/20 | 均伤 | 最高伤 | 平均步数 |
|---|---|---|---|---|---|
| 苦力怕 | **20/20** | **20/20** | **0** | 0 | 9.0 |
| 僵尸 | **20/20** | 17/20 | 1.47 | 14.72 | 16.0 |
| 骷髅 | **20/20** | 6/20 | 3.70 | 11.64 | 33.5 |
| 蜘蛛 | **20/20** | 5/20 | 1.92 | 4.8 | 17.1 |

合计 **80/80 kill、0 death、0 out-of-arena**。对比旧 BC：苦力怕从 7.82 降到 0、僵尸从 3.68 降到 1.47；骷髅 3.02→3.70（略差）、蜘蛛 1.28→1.92（略差）。单模型已同时拿到“苦力怕零伤 + 僵尸接近零伤”，是当前最佳单一生产候选；骷髅/蜘蛛的无伤仍需下一轮。

复跑：

```bash
cd rl
MPLCONFIGDIR=$PWD/runs/mpl-cache .venv/bin/python -B -m mc_rl.distill \
  --base-url http://127.0.0.1:8890 --run-dir runs/demos-combat-distill-1 \
  --episodes 30 --seed 18000
MPLCONFIGDIR=$PWD/runs/mpl-cache .venv/bin/python -B -m mc_rl.imitation train \
  --dataset runs/demos-combat-distill-1/demonstrations.npz --run-dir runs/bc-combat-distill-1 --epochs 300
```

### 对蒸馏模型继续 PPO（2026-10-27）

从蒸馏单模型热启动，`--task combat --opponent mixed`，critic 预热 256 步、`target_kl=0.002`、lr 1e-5、ent 2e-4，跑 2048 步：

| 对手 | 胜率 | 无伤/20 | 均伤 | 最高伤 | 平均步数 |
|---|---|---|---|---|---|
| 苦力怕 | **20/20** | **20/20** | **0** | 0 | 8.6 |
| 僵尸 | 18/20（2 死） | 15/20 | 3.10 | 20.0 | 16.1 |
| 骷髅 | **20/20** | 9/20 | 2.91 | 7.66 | 34.0 |
| 蜘蛛 | **20/20** | 11/20 | **0.88** | 3.2 | 13.3 |

对比蒸馏 BC：骷髅 3.70→2.91（无伤 6→9）、蜘蛛 1.92→0.88（无伤 5→11）明显改善；苦力怕保持零伤；但**僵尸从 20/20 退到 18/20（2 死）**。训练期 115/117（2 个未完成片段）、0 死/0 出界，说明失败集中在僵尸的未见种子。

结论：PPO 在**骷髅/蜘蛛**上确实能超过 BC，但混合 PPO 会牺牲僵尸。下一步应做**分对手 PPO**（骷髅/蜘蛛单独训）再拿回来蒸馏，或直接按对手路由 PPO/BC，而不是继续混合 PPO。

### 可变 loadout P0（2026-10-27）

reset 现在接受 `loadout = {weapon: iron_sword|iron_axe|fist, shield: bool, armor: iron_chestplate|none}`；每局固定，动作空间不变。观测复用现有 `offhandShield` 表示“是否持有盾”，`weaponDamage/weaponSpeed/armorPoints` 表示武器与护甲，因此 88 维不变。无盾时 shield 头被控制器强制为 no-op；空手时目标血量估计按拳头 1 点伤害。

教师可行性（每格 2 局，种子 22000/22001）：

| loadout | 僵尸 | 骷髅 | 苦力怕 | 蜘蛛 |
|---|---|---|---|---|
| 剑+盾+无甲 | 2/2，20 HP | 2/2，20 HP | 2/2，20 HP | 2/2，18 HP |
| 剑+无盾+甲 | 2/2，20 HP | 2/2，5.6/1.3 HP | 2/2，10.2/15.7 HP | 2/2，18.4/15.2 HP |
| 剑+无盾+无甲 | 2/2，20/4 HP | 2/2，4 HP | 2/2，9.7/15 HP | 1 胜 1 死 |
| 空手+无盾+无甲 | 2 死 | 2 死 | **2/2，1.5/2.1 HP** | 2 死 |

结论：剑系三种都能赢，无甲/无盾的伤害明显上升；**空手目前只对苦力怕可赢**，对僵尸/骷髅/蜘蛛需要新的卡距/走位策略，不能承诺全胜。下一步按此矩阵采示范、训条件化 BC/蒸馏。

### 条件化 loadout BC（2026-10-27）

采集 3 种剑系 loadout × 4 对手，每格 10 局（共 1793 transitions），训一个条件化 BC（`bc-combat-loadout-1`）。每格 5 个新种子评估：

| loadout | 僵尸 | 骷髅 | 苦力怕 | 蜘蛛 |
|---|---|---|---|---|
| 剑+盾+无甲 | 5/5，18.4 HP | **0/5**（1 死） | 5/5，17.8 HP | 5/5，15.6 HP |
| 剑+无盾+甲 | 5/5，18.5 HP | **0/5**（5 死） | 5/5，13.2 HP | 5/5，14.2 HP |
| 剑+无盾+无甲 | 5/5，18.4 HP | **0/5**（5 死） | 5/5，10.2 HP | 5/5，15.2 HP |

结论：**僵尸/苦力怕/蜘蛛在三种剑系 loadout 下都全胜**，伤害随防御下降而上升（苦力怕 17.8→13.2→10.2 HP）；**骷髅是唯一崩点**，无盾时 5/5 死亡。教师本身能赢骷髅（每格 2/2），说明是 BC 没学会无甲/无盾下的追击与节奏，需要骷髅专项示范/DAgger，而不是换环境。

### 场景修正：原版对手 + 永久夜晚（2026-10-27）

用户实机验证发现三个场景错误，已修正：

1. **僵尸/骷髅白天燃烧**：combat reset 现在强制 `time set midnight` + `gamerule doDaylightCycle false`；
2. **蜘蛛白天不主动攻击**：永久夜晚后蜘蛛保持敌对；
3. **对手僵尸被额外装了铁剑/盾/铁甲**：reset 不再给任何对手发装备；只有 bot 按 loadout 领装备。`RL_COMBAT_STATS.zombie` 改为原版（armor 0，equipment []）。

修正后快速验证（蒸馏固定套件，3 局/类，种子 32000–32002）：僵尸 3/3（20/20/15.1 HP）、骷髅 3/3（20 HP）、苦力怕 3/3（20 HP）、蜘蛛 3/3（20/16.8/18.4 HP）。**此前所有“武装僵尸”成绩不再代表用户要求的场景**，需要按原版对手重新评估。

### 夜晚场景下的 loadout 重评（2026-10-27）

按修正后的夜晚/原版对手重评旧条件化 BC，并补采夜晚骷髅数据（`swn` 20/20、`sna` 14/14 教师示范；`snn` 采集失败）：

| loadout | 僵尸 | 骷髅（条件化 BC） | 苦力怕 | 蜘蛛 |
|---|---|---|---|---|
| 剑+盾+无甲 | 5/5，17.0 HP | **0/5（全超时）** | 5/5，20 HP | 5/5，17.2 HP |
| 剑+无盾+甲 | 5/5，15.6 HP | **2/5（2 死）** | 5/5，9.9 HP | 5/5，15.5 HP |
| 剑+无盾+无甲 | 5/5，14.6 HP | **1/5（4 死）** | 5/5，9.8 HP | 5/5，11.6 HP |

骷髅专用回退（固定套件蒸馏模型直接加载不同 loadout）：

| loadout | 骷髅 |
|---|---|
| 剑+盾+无甲 | **5/5，18.4 HP** |
| 剑+无盾+甲 | **4/5（1 死），3.1 HP** |
| 剑+无盾+无甲 | 2/5（3 死），3.0 HP |

结论：**非骷髅格子已全部拿下**（三种剑系 loadout × 僵尸/苦力怕/蜘蛛全胜）；骷髅用固定套件专用回退可覆盖 `swn` 5/5、`sna` 4/5，**`snn` 骷髅仍是 2/5，是唯一未闭合格**。条件化 BC 的骷髅专项数据还不足，后续应单独对 `snn` 做 DAgger/教师改进。

### 空手（fist）实测（2026-10-27）

夜晚/原版对手，教师带 `{weapon: fist, shield: false, armor: none}`：

- 苦力怕：3/3 杀，但只剩 **1.2 / 2.9 / 1.3 HP**（种子的运气成分很大）；
- 僵尸、骷髅、蜘蛛：**0/3，全部死亡**；
- 用同一教师采 20 局苦力怕：**0 杀**，447 步，`kills_observed=0`，BC joint 0.488，不可用。

原因：拳头 1 伤、无盾无甲、无食物/方块，僵尸 20 HP、蜘蛛 16 HP、骷髅远程，当前动作空间下没有稳定换血/卡距手段；苦力怕也只是“偶尔能在爆炸前打死”。

结论：**空手不作为可交付组合**。若要支持，需要先改机制/教师（例如长距离 hit-and-run、利用地形/坠落、允许捡地面物品），否则只能把空手标记为不可行。下一阶段优先补 `snn` 骷髅，而不是空手。

### 奖励函数 v2：命中奖励（2026-10-28）

原 combat 奖励（每步）：

- 造成伤害 `+0.25 × targetDamage`
- 自身受伤 `-0.8 × selfDamage`（duel 为 -0.3）
- 击杀 `+5`；无伤击杀 `+2`
- 死亡/出界 `-5`；非法攻击 `-0.03`；每步 `-0.01`；超时 `-0.5`
- 距离塑形 `0.03 × (oldDistance - distance)`（clamp 8）

问题：拳头一拳 1 伤只值 `+0.25`，被僵尸打一下 3 伤是 `-2.4`，所以“打一下换一下”是负收益；击杀奖励只在最后才有，空手策略理性上会选择不打。

v2 改动：

- 造成伤害权重从 `0.25` 提到 **`0.5`/HP**；
- **不再加固定命中奖励**：固定 +0.35/次会让拳头每点伤害拿得比剑还多，违背“武器越好越简单”；
- 空手（weaponDamage ≤ 1）自身伤害惩罚从 `-0.8` 降到 `-0.4`；
- 其余项不变。

示例：铁剑一次 6 伤 `+3.0`，四刀击杀再拿 `+5`；拳头一次 1 伤 `+0.5`，20 拳击杀 `+10 + 5`。强武器每点伤害的收益不变，但每次成功动作的回报更高，符合武器差异。需要重新训练才能看到效果；旧策略不受影响。

### 纯 RL 空手试跑（2026-10-28）

用奖励 v3、`fist/no shield/no armor` vs 苦力怕，从零 PPO（1024 步、lr 3e-4、ent 0.01）：

- 环境本身 reset/step 正常（手动 zero-action 可跑）；
- 随机策略在首步频繁 **out-of-arena / invalid attack（not_melee）**，episode 极短，没有形成有效击杀；
- 训练入口曾因 `use` 头随机触发切弓而取消任务，已修为“无弓时 use 为 no-op”。

结论：**从零纯 RL 目前学不动**，不是奖励完全没信号，而是随机策略连“靠近/不越界/合法攻击”都过不了。下一步必须先做动作 mask/课程/势能塑形，或先用教师示范 BC 引导，再上 PPO；不建议继续从零堆步数。

### 空手纯 RL 首轮结果（2026-10-28）

发现并修复两个非奖励问题：

1. **跳跃上界错误**：竞技场 `RL_ARENA_MAX_Y` 原为 81，正常跳跃约 81.25，随机按跳即被判 out-of-arena；改为 **82.5**。
2. **动作 mask**：`MaskedCombatEnv` 无盾不举盾、无弓不按 use、不在攻击距离不攻击、贴边强制回中。

修正后：

- mask 随机策略 vs 苦力怕：10/10 kill（此前 10/10 out-of-arena）；
- **masked PPO（1024 步，fist/no shield/no armor vs creeper）：20 局 18 局有效击杀、2 局同归于尽，平均剩余 9.8 HP**；
- 这不是“稳定零伤”，但已经从“打不到”跨到“能赢”，说明纯 RL + mask + 按伤害奖励对空手苦力怕是可行的。

仍未验证：空手对僵尸/骷髅/蜘蛛、无盾无甲剑的纯 RL。固定套件/BC 在这些格子的结果仍更好。

### masked PPO 扩展到无盾无甲（2026-10-28）

`--mask` 已接入正式 `mc_rl.train` 入口。结果：

- **空手 vs 苦力怕**：20 局 18 局有效击杀、2 局同归于尽，平均 9.8 HP；可视为“能赢但非稳定”。
- **无盾无甲剑 vs 僵尸**：masked PPO 1024 步，33 局 **1 杀、31 死、0 出界**。mask 解决了越界，但没有教会无盾下的换血/脱离；纯 RL 从零仍不够。

结论：mask 是必要前置，但不是充分条件。无盾无甲对高威胁近战需要 **BC/教师先验 + PPO 微调** 或课程（先慢速/无 AI 僵尸），而不是从零堆步数。

### BC 先验 + mask + PPO：snn 僵尸闭合（2026-10-28）

从 `bc-combat-loadout-night-1` 热启动，`--mask`、snn（剑+无盾+无甲）vs 僵尸，1024 步、critic 预热 256、`target_kl=0.002`、lr 1e-5：

- 训练期 87/89 kill、0 death、0 out-of-arena；
- 未见种子 20 局：**20/20 有效击杀、0 同归于尽、均剩 16.3 HP、13.9 步**；
- 对比：从零 PPO 33 局只 1 杀、31 死。结论：**BC 先验 + mask 是低防御 loadout 的关键**。

snn 骷髅同样从 BC 热启动：14 局仅 2 杀、11 死，先停；骷髅仍是 loadout 唯一未闭合格。

### BC 的上限与 snn 骷髅教师（2026-10-28）

- **纯 BC 不会超过教师**：它只模仿教师访问到的状态；教师做不到的动作不会被发明。
- **BC 先验 + PPO 可以超过教师**：snn 僵尸是实例——教师只是能赢，BC 先验 + mask + PPO 做到 20/20、均 16.3 HP。
- 若教师本身不稳（snn 骷髅），BC 只会继承失败，必须先补教师/DAgger 或改机制，不能指望 PPO 凭空变强。

snn 骷髅教师改进：无盾时冲刺接近，箭在飞时跳跃 + 侧移。5 局 3 胜（此前 0–1/5），仍不足；连续侧移反而更差（2/5）。下一步需要**掩体/卡墙**或 DAgger，而不是继续调教师参数。

### snn 骷髅 DAgger 一轮（2026-10-28）

- 条件化 BC 初始化，`--opponent skeleton --loadout snn`，DAgger 20 局/1 轮，再用 10 个新种子评估；
- 结果：**3/10 有效击杀、7 死、平均剩余 2.5 HP**（此前 BC 先验 PPO 14 局 2 杀/11 死）；
- 有改善但仍不闭合。无盾骷髅的核心问题是缺少掩体/绕箭空间，DAgger 只能补教师覆盖到的状态。

下一步建议：给竞技场加柱子/掩体，或先做“无弓骷髅 → 有弓骷髅”的课程，而不是继续加 DAgger 轮数。

### snn 骷髅 direct BC→PPO（2026-10-28）

从 DAgger BC（3/10）热启动，mask + PPO 1024 步、critic 预热 256、target_kl 0.002：

- 训练 35 局：18 kill、15 death、0 out-of-arena；
- 未见种子 20 局：**9 胜、11 死、均剩 2.2 HP、36.6 步**；
- 对比纯 BC 3/10，PPO 有提升，但仍远未闭合。

结论：BC→PPO 对 snn 骷髅是“改善但不足”；瓶颈是教师覆盖不到的无盾绕箭/近身状态，继续 PPO 预算不会自动解决，需要掩体/课程/更好的教师。

### 竞技场掩体实验（2026-10-28）

在 combat 竞技场四角加 4 根 3 格高石柱（仅 combat，duel 不受影响）。同一 snn 骷髅 BC→PPO 模型（原 9/20）：

- **14/20 有效击杀、6 死、均剩 6.1 HP、30.3 步**。

掩体把胜率从 45% 提到 70%，确认 snn 骷髅的核心瓶颈是“空旷场地 + 无盾”，不是继续加 PPO 步数。仍未闭合；下一步可以基于带掩体场景重采 BC/PPO，或把掩体做得更利于绕箭（L 形/双柱）。

### 树作为掩体（2026-10-28）

- 四角 3 格高石柱：snn 骷髅 BC→PPO 14/20；
- **四角 3 格高树干（oak log）**：13/20、7 死、均 5.4 HP；
- 树干 + 远角树冠：8–9/20，树冠挡路，反而更差。

结论：树干掩体与石柱效果基本持平，树冠不适合放在竞技场内。保留树干方案（更符合场景需求）。

### 树干掩体 + 继续 PPO（2026-10-28）

- 四角 3 格高 oak_log 树干：原 snn 骷髅 BC→PPO 模型复评 **13/20**（7 死、均 5.4 HP）；
- 在树干场景继续 PPO 1024 步：训练 19/35 杀、16 死；未见种子 **9/20**，比微调前 13/20 更差；
- 结论：掩体有效，但**不能只靠继续 PPO**；需要带掩体场景重新采教师/BC，再走 BC→PPO。树冠版本 8–9/20，已放弃。

### 带掩体的 snn 骷髅教师/BC（2026-10-28）

- 树干掩体下，教师 **8/10**（此前 3/5）；
- 采 30 局示范（30/30 教师杀）训专用 BC：joint **0.366**，评估 **0/10**；加到 2000 epochs 仍选 epoch 250、joint 不变，不是欠训；
- 同一 30 局数据 BC→PPO 仍只 9/20；原条件化 BC→PPO 在树干场景是 13/20。

结论：snn 骷髅的教师动作（无盾冲刺/跳跃/侧移的时序）BC 难模仿；当前最快路径是**直接用教师 8/10**，或继续改教师到 10/10，而不是再堆 BC 数据。

### DAgger + PPO 超过教师：snn 骷髅 16/20（2026-10-28）

- 有树干掩体时教师 8/10；
- DAgger 一轮（20 局、教师在线标注）后 BC **8/10**，追上教师；
- 再从 DAgger BC 走 mask + PPO（1024 步、critic 预热 256、target_kl 0.002）：
  - 训练 40 局：27 杀、13 死、0 出界；
  - 未见种子 20 局：**16 胜、4 死、均剩 9.2 HP、27.9 步**（80%）。

**这是“BC/DAgger 先验 → PPO 超过教师”的第一个明确证据**；仍不是 100%，但已从教师 80% 抬到 80%（同水平）且 HP 更高/更稳定。下一步继续 DAgger 2–3 轮 + 更多 PPO，目标 18–20/20。

### DAgger 第二轮 + 更长 PPO（2026-10-28）

- 从第一轮 PPO（16/20）再跑 DAgger 20 局：BC 评估 **7/10**；
- 从该 BC 跑 2048 步 PPO：训练 43/69 杀、27 死；未见种子 **14/20**，低于第一轮 16/20。
- 结论：16/20 后出现 plateau；继续加 DAgger 轮数/PPO 步数没有收益，下一步要换杠杆（更有多样性的 DAgger 种子、教师提升、recurrent/帧堆叠或课程），而不是堆预算。

### 2 tick + RNN 首轮（2026-10-28）

- `RL_COMBAT_ACTION_TICKS=2`：combat 每动作 2 tick（100 ms），duel 仍 4 tick；executor 418/418。
- `MaskedCombatEnv` 增加攻击冷却 mask（`attackCooldown < 0.999` 不允许攻击）。
- `rnn_bc.py`：按 RecurrentPPO 的 LSTM(88)->MLP(64)->action 结构做序列 BC；`train_rnn.py` 支持 RNN PPO 热启动。
- 结果：
  - RNN BC（混合数据）对僵尸 9/10；RNN PPO 512 步后 **18/20、均 12 HP**（旧 MLP 20/20、16.3 HP）。
  - 2 tick 下旧 MLP 骷髅 **8/20**（4 tick 是 16/20），说明控制语义变了，必须重训。
  - 2-tick 教师采 30 局骷髅 **30/30 杀**，但 RNN BC **0/10**、MLP BC **1/10**；同数据 BC 都克隆失败，是当前瓶颈。

结论：2 tick + RNN 的链路已经跑通（僵尸 18/20），但骷髅的 2-tick BC 需要更多/更对味的示范或 DAgger，尚未闭合。

### RNN DAgger 扩样（2026-10-28 晚）

- 2-tick 教师采 100 局 snn 骷髅，30/30 样本均杀；
- RNN BC（100 局）joint 0.689，评估 **0/10**；
- 用该 RNN 跑 30 局 DAgger（教师在线标注 learner 状态），混入后 RNN BC joint 0.875，评估 **4/10**；
- 再从该 RNN BC 走 1024 步 PPO：**9/20、11 死、均 4.0 HP、55.5 步**。
- 对照：旧 4-tick MLP 是 16/20；2-tick 下旧 MLP 只有 8/20。

结论：2-tick + RNN 对僵尸 18/20 有效；骷髅仍有明显差距，需要更多 DAgger 轮次/更长 PPO，或接受 4-tick 基线。

### 2-tick RNN 骷髅追平 4-tick 基线（2026-10-29）

- 100 局 2-tick 教师示范 + 100 局 RNN DAgger；RNN BC joint 0.868（6/10）；
- PPO 4k：13/20；继续到 8k：**16/20、4 死、均 9.4 HP、35.4 步**；
- 对照：4-tick MLP 16/20（均 9.2 HP）；2-tick 旧 MLP 仅 8/20。

结论：**控制周期减半后，RNN 策略已追平 4-tick 基线**，但还没有超过；下一步要么继续 8k+，要么加“冲刺接近/横向闪箭”奖励（当前奖励未动）。

### 100-seed 复评与树位修复（2026-10-29）

- 旧树位（±4, ±4）落在骷髅出生环（中心 0.5,0.5，半径 4.5–5.5，树距中心约 4.95），会生成在树干里；
- 旧树位 100 个新种子：**65/100 有效击杀、35 死、均 5.8 HP**——16/20 是 20 种子的小样本，真实约 65%；
- 树移到中心四周 (4,0)/(0,4)：20 种子 **15/20、5 死、0 target-lost、均 6.3 HP**；卡树消失，但样本仍小，需要 100 局确认。

下一步：新树位跑 100 局；并给训练/评估加并行环境或训练专用 tickrate，当前单环境 100 局约 30 分钟，瓶颈是 20 TPS + reset。

### 控制回路提速与树位修复（2026-10-29）

- 每步 `finally` 里清空 controls 会造成“走 2 tick、停一下、再走”，既顿又慢；已移除，下一步动作直接覆盖全部 movement booleans。
- 去掉每步重复的 `controls clear`、零角度 look、状态未变的 shield 命令。
- 目标血量 RCON 只在真的攻击/目标消失时查询，不再每步查询（公平信息层本来就不把它放进 obs）。
- 实测：step **266ms → 170ms**（2 tick 物理下限 100ms），reset **约 2.8s → 2.5s**。
- 树干从 (±4,±4)（距中心 4.95，落在出生环 4.5–5.5）移到 (4,0)/(0,4)，避免骷髅生成在树里；20 种子 15/20、0 target-lost。

进一步提速：单环境受 20 TPS + 100ms 控制下限约束；最有效的是 2–4 个独立训练服/机器人并行，或训练专用 tickrate（需同速率部署才有意义）。

### 双环境并行提速（2026-10-29）

第二套独立训练服/桥：

- `.server-rl2`：server 25568、RCON 25577、bridge 8891、bot `RLFighter2`；
- 复制 `.server-rl` 后改端口，`MC_RL_SERVER_DIR=.server-rl2` 启动；
- bridge 用 `MC_RL_PORT=8891 MC_RL_SERVER_PORT=25568 MC_RL_RCON_PORT=25577 MC_RL_RCON_PASSWORD=... MC_RL_USERNAME=RLFighter2`；
- `.server-rl2/` 已加入 gitignore。

实测：

- 并行评估：2 环境各 10 局，20 局 **74.4s**（两台均 10/10），单环境约 2x 时间；
- 并行训练：`train_rnn --env-urls http://127.0.0.1:8890,http://127.0.0.1:8891`，256 步 **49.1s**；单环境同口径约 0.5s/step，并行约 0.19s/step。

限制：每套服/桥/机器人独立，2 套约多 1.5 GB Java 内存；继续加到 4 套需确认内存。

### 箭矢观测 + 重训（2026-10-29）

- combat obs 从 88 升到 **92**，末尾新增：
  `projectileRelativeForward`, `projectileRelativeRight`, `projectileDistance`, `projectileTimeToImpact`；
- 旧 88 维模型/示范全部失效，已用新 obs 重采 100 局 2-tick 教师示范；
- RNN BC joint 0.874，10 局 10/10；**100 个新种子：84 胜、5 死、均 12.4 HP**；
- 对照：无箭特征的旧 RNN 100 种子只有 65/100。

结论：把箭的相对位置/速度给策略后，躲箭和胜率明显提升；下一步可接 PPO 微调，或做空手可行性矩阵。

### 空手 FSM 教师尝试（2026-10-29）

- 新增有状态 `EmptyHandFSM`：approach → strike → pass-through → turn → re-approach，骷髅箭来按相对方向横移；
- 8 局/对手：
  - 僵尸：**0/8，全部死亡**（38–53 步）；
  - 骷髅：**0/8，但 0 死、全部 timeout，剩余 4–16 HP**；
  - 蜘蛛：**0/8，全部死亡**（56–117 步）。
- 结论：FSM 已能躲箭（骷髅不再被箭射死），但**攻击转化**失败；拳头 20 拳 + 攻击时机/跳劈/击退控制仍不够，脚本教师不足以作为空手 BC 的可靠标签。
- 下一步：录制玩家实际空手操作做 BC/DAgger，或继续做更完整的玩家式 FSM（跳劈、sprint reset、目标保持）。

### self-play 攻击层修复（2026-10-29）

两个问题一起导致 pilot 失败：

1. **目标取错**：pilot 里 A 用 `other.players[name]` 查目标，实际查到的是 A 自己，bot 在攻击自己，服务端返回 `invalid_entity_attacked` 并踢人；改为 `bot.players[otherName].entity`。
2. **训练服 `pvp=false`**：即使攻击合法也不掉血；`.server-rl/server.properties` 改为 `pvp=true` 并重启，setup-rl-server 默认也改为 `pvp=true`。

修复后 pilot 实测：`SelfPlayA/B` 同场 snn，双方互相掉血，最终 **A 死亡、B 剩余 10.58 HP**；血量/击杀归因可用。

### self-play 最小训练闭环（2026-10-29）

- `tools/selfplay-bridge.mjs`：同服双 bot，A 由策略控制，B 为脚本 aggressive；TCP 8899，2-tick/step，reset/血量/奖励。
- `rl/src/mc_rl/selfplay_env.py`：24 维观测、9 头 MultiDiscrete。
- `rl/src/mc_rl/train_selfplay.py`：PPO 单侧训练 + 对脚本 B 的评估。
- 首次 256 步 PPO：3 局 0 胜，但两局把 B 打到 14/5 HP；样本不足，尚未证明收益。

### self-play snn pilot 收尾（2026-10-29）

- 训练闭环：25567 双 bot、2-tick bridge、A 策略 vs B 脚本或冻结 4096 模型。
- 四轮迭代全部 0/3 胜：
  - 2048 步：最好 20/2；
  - 4096 步：最好 20/2；
  - 奖励修正（攻击 +0.02、击杀 +10、300 步）：0/3；
  - 对冻结 4096 B：0/3。
- 结论：当前 24 维观测 + 稀疏伤害奖励 + 1–4k 步 PPO 不足以产出可交付 snn 双人对战策略；保留 `rl/runs/combat-selfplay-snn-pilot/policy.zip` 作为最好 checkpoint，不应作为正式策略交付。
- 瓶颈：obs 缺攻击冷却/命中/地形、奖励稀疏、300 步上限、单步约 0.3s、无课程/league。

### self-play 观测补全（2026-10-29）

- self-play 观测从 **24 → 40 维**：
  - 双方 HP、距离、yaw/pitch 误差、位置、边界；
  - 双方三轴速度（本地前/右/上）；
  - 攻击冷却、命中/挥击时效、最近受伤；
  - 前/后/左/右地形阻挡、jumpReady、sprint；
  - 武器/护甲/盾状态、目标高度、剩余时间。
- `tools/selfplay-bridge.mjs` 与 `SelfPlayEnv` 均改为 40 维；旧 24 维 self-play checkpoint 不兼容。
- 40 维 256 步 smoke：2 局 0 胜，最好一局 20 / 2.1 HP；仅验证接口，不是收益结论。

### self-play 双环境并行（2026-10-29）

- `selfplay-bridge` 支持 `SP_SERVER_PORT` / `SP_RCON_PORT` / `SP_TCP_PORT`；
- 第二套：25568 / 25577 / 8899 之外再起 8900；
- `train_selfplay --env-ports 8899,8900` 使用 `SubprocVecEnv`，实测 **5 fps**（单环境约 1 fps）。
- 40 维、2 环境、4096 步：评估 **0/3，三局均 20/20**，策略塌成不交战；加速有效，但训练仍未产生有效攻击/击杀。

### self-play 课程实验（2026-10-29）

- `selfplay-bridge` 新增 `SP_B_MODE=passive|walk|full` 与 `SP_B_HEALTH=<20..1>`；
- 训练脚本新增 `--init` 支持课程 warm start；
- 结果：
  - B passive、20 HP、1024 步：0/3，三局 20/20，A 不攻击；
  - B passive + 接近/攻击密集奖励：0/3，但出现 20/14、20/2.1；
  - B passive、6 HP（`/damage` 设置）：0/3，B 剩余 5/20/5，A 反而 1 HP。
- 结论：课程本身不足以让 PPO 学会收尾；B 血量重置后还出现 20 HP 回合，说明 reset/胜负判定也需核查；下一步应先修 reset 一致性，再用 BC/教师先验，而不是继续加课程难度。

### self-play BC 课程首个正向结果（2026-10-29）

- 修复 B 被击杀后快速重生导致 bridge 看不到胜负的问题：用“血量从低位跳回满血”判定击杀/死亡。
- 课程：B passive、6 HP；脚本教师 100/100 击杀。
- 用教师示范训 MLP BC（40 维、9 头）：**10/10 击杀**，约 4 步/局。
- 说明：这是课程第一阶段的 BC 先验，不是 full-B self-play 的最终策略；下一步用 BC 热启动 PPO，再升 walk/full。

### self-play BC→PPO full 20HP 结果（2026-10-29）

- 40 维 self-play、9 头、BC 先验 + PPO 1024 步；
- passive 6HP：5/5 胜；
- walk 20HP：5/5 胜；
- **full 20HP aggressive B：20 局 15 胜、5 死**，多数 8–15 步结束，A 常剩 2 HP；
- 评估修复：用 `bDied` 判定，不再依赖 B 重生后的 HP；
- 产物：`rl/runs/combat-selfplay-full20-bcppo/policy.zip`。
- 注意：这是 40 维 self-play 单侧策略，尚未与 92 维 mob 策略统一。

### 统一 policy：混合训练首轮（2026-10-29）

- 同一 92 维 RecurrentPPO 同时跑 mob（8890）与 self-play（8899）；
- 从骷髅模型热启动，2048 步；
- 评估：**骷髅 5/5**，PvP full 20HP **0/5**；
- 说明统一接口/权重可跑两类环境，但玩家侧尚未学会；下一步需单独扩 PvP 数据/课程，再做混合比例调整。

### 92 维 DAgger（2026-10-29）

- 以 40 维 full20 强策略为教师，92 维 BC 为学生；
- 3 轮 DAgger：学生胜 11/20、0/20、10/20；评估 0/10、5/10、**7/10**；
- 产物：`rl/runs/combat-selfplay-92-dagger/policy.pt`；
- 说明 92 维 PvP 可以正向，下一步把该先验用于 PPO/混合 mob。

### 混合 92 维 BC（2026-10-29）

- mob 教师（92 维骷髅 RNN）30 局 + PvP 教师（40 维 full20）30 局，1600 标签；
- 92 维共享 MLP 训 120 轮；
- 评估：**PvP 7/10**，**骷髅 0/10**；
- 结论：简单混合数据会让模型偏向 PvP，mob 行为未保留；下一步要目标条件化/数据比例/分阶段混合，而不是继续堆样本。

### 实体类型观测与 typed 环境（2026-10-29）

- 新增 `entity_types.py`：64 类 one-hot（敌对/牲畜/玩家/unknown）+ 14 个 traits；
- 新增 `typed_envs.py`：92 维 mob / self-play obs 追加 78 维类型，统一为 **170 维**；
- `typed_mixed_bc.py` 小样本探测 659 条：PvP 0/10、骷髅 0/10；
- 结论：schema/环境管线完成，但 2+2 局数据远不足，不能判断类型条件效果；需按类型充分采集。

### typed 四项评估矩阵（2026-10-30）

当前 170 维 typed policy（659 标签小样本）：

- 僵尸：**0/5**（4 死、1 超时）
- 骷髅：**0/5**（存活到 100 步但未击杀）
- cow：**0/5**（cow 满血）
- 玩家 full20：**0/5**（不交战）

结论：schema/环境可跑四项，但小样本模型没有有效行为；不是类型 one-hot 本身无效，需按类型补数据重训。

### typed 离线 BC 负结果（2026-10-30）

- 骷髅 2522 + PvP 400，共 2922 条 170 维样本；
- 共享 MLP 100 轮，loss 2.63；
- 评估：**骷髅 0/10，玩家 0/10**。
- 结论：仅追加类型 one-hot/traits 不足以解决共享策略干扰；需要条件化网络/分阶段训练/样本平衡，或每类单独头。

### 共享 trunk 双头蒸馏（2026-10-30）

- 共享 170→128→128 trunk，mob/PvP 两个 27-logit 头；
- 教师：骷髅示范 + 92 维 PvP DAgger；
- 蒸馏 loss 2.49，四项评估 **zombie 0、skeleton 0、cow 0、player 0（各 10 局）**；
- 教师本身正向（PvP 7/10、骷髅 5/5），失败点在共享表示/蒸馏，而非环境或数据缺失。

### typed 诊断（2026-10-30）

- 训练集精度：mob head **88.4%**、PvP head **100%** → 不是欠拟合；
- 发现 `TypedCombatEnv` 类型向量在 `__init__` 时 `self.opponent` 仍为 None，全部编码成 **unknown**；
- 已改为 reset 后编码；修复后 skeleton/zombie/cow 类型索引正确（5/2/37）；
- 修复后 shared-trunk 仍四项 0/5，说明还剩**真实环境动作/分布对齐**问题，不是 type 字段缺失。

### typed 骷髅 DAgger（2026-10-30）

- 初始 3022 条，3 轮 DAgger 增至 4022 条；
- 固定种子评估：初始 0/5，round0/1/2 均 **0/5**；
- 教师同种子 3/3，学生仍不击杀；
- 结论：在当前 typed wrapper/动作执行下，DAgger 也没有把教师行为迁移给学生；下一步应停止盲目迭代，先做单步动作/奖励/执行层对照。

### typed 根因定位（2026-10-30）

- 规则战斗教师在 typed 环境固定种子 **5/5**；
- 学生 170 维 BC/DAgger 均 **0/5**；
- 单步 trace：学生能到 1.0 格、冷却满，但 attack 头恒 0；
- attack 头加权后开始攻击并打掉部分血量，但随后**后撤/停止追击**，0/5；
- 强制前进+攻击仅 1/5，自伤高，仍有朝向/时机问题。

**结论**：环境/观测/类型编码正常；根因是学生学到的**攻击头 + 交战节奏**与教师不一致，不是服务端拒绝或数据缺失。

### typed RecurrentPPO 5k mob probe（2026-10-30）

- 170 维 typed 环境，`RecurrentPPO`/`MlpLstmPolicy`，5120 步（约 972s）；
- 固定种子 40001–40005：**0/5**，目标全程 20 HP，自身 16–20 HP；
- 5k 步内没有学会攻击/命中，属于样本不足或探索不足，不是环境错误；
- 产物 `rl/runs/typed-rnn-skeleton-5000/policy.zip`。

### 4 实例并行 typed PPO 20k（2026-10-30）

- 4 套隔离服 + controller（8890–8893），`SubprocVecEnv`，20k 步；
- 训练约 27 分钟（单实例 5k 约 16 分钟，单实例 20k 预计约 64 分钟），并行约 **2.4x**；
- 固定种子 40001–40005：**0/5**，目标全程 20 HP，自身 12–20 HP；
- 5k 与 20k 都没有学会接战，说明瓶颈不是单纯步数，需要弱 BC 初始化/奖励/课程。

### 旧配方在新 170 维上的小样本 BC（2026-10-30）

- 规则教师 12 局全部击杀，采 320 条；
- 170 维 BC 120 轮，loss 3.12，固定种子 **0/5**，目标满血；
- 与旧配方（100 教师 + 100 DAgger + 8k PPO）差距在数据量/训练量；
- 320 条不足以复现旧结果，不能据此否定配方。

### 100 局规则教师 BC（2026-10-30）

- 规则教师 100 局 **98 胜**，采 3296 条；
- 170 维 BC 300 轮，loss 2.01；
- 固定种子 40001–40005：**2/5**（两局击杀，两局自身 0 HP，一局未击杀）；
- 已出现正向击杀，但还不够稳；BC→PPO 8k 因 subproc bridge EOF 中断，需重启 bridge 后重试。

### BC 先验 + PPO 8k（2026-10-30）

- BC 100 局数据：2/5；
- SB3 PPO 从 BC 权重初始化，8k 步，单实例约 27 分钟；
- 固定种子：**0/5**，目标剩 14–20 HP，比 BC 的 2/5 回退；
- 结论：当前 PPO 微调破坏 BC 先验，需 KL/BC 正则或冻结部分网络，而不是直接 PPO。

### 旧配方在 170 维复现成功（2026-10-31）

- 规则教师 100 局 **97 胜**，3432 条 episode 数据；
- **170 维 RNN BC**：joint 0.583，固定种子 **4/5**；
- **RNN BC → RecurrentPPO 8k**（正确旧配方，非 MLP BC→PPO）：固定种子 **5/5**，全部击杀；
- 关键修正：RNN BC 的 `Box(-1,1)` 观测空间必须与 typed env 对齐。
- 产物：`rl/runs/typed-rnn-bc/rnn_bc.zip`、`rl/runs/typed-rnn-ppo-8000/policy.zip`。


> 从零复现当前最佳 typed 配方，见 [`RL_TYPED_RECIPE.md`](archive/rl-v3-typed/RL_TYPED_RECIPE.md)。
