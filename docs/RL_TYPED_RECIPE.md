# mc-companion typed combat：最佳方案与从零复现

> 更新时间：2026-10-31
> 适用：Minecraft 1.21.6 隔离训练服 + 2-tick combat + 170 维 typed observation
> 当前已验证：骷髅固定种子 40001–40005 **5/5**

## 1. 目标与现状

### 总目标

训练一个 policy，同时支持：

- 打原版 mob（僵尸、骷髅、牛等）；
- 和玩家（bot）对战。

### 当前已验证的最佳结果

| 方案 | 结果 | 说明 |
|---|---|---|
| 规则教师（typed 环境） | 97/100 | 教师上界，不是学习策略 |
| 170 维 RNN BC | 4/5 | 固定种子 40001–40005 |
| **RNN BC → RecurrentPPO 8k** | **5/5** | 当前最佳 typed mob 策略 |
| 旧 92 维 RNN 骷髅 | 84/100 | 旧配方，不是 170 typed |
| 旧 4-tick 僵尸 | 20/20 | 旧配方 |
| 92 维 PvP DAgger | 7/10 full20 | 玩家侧，独立模型 |

注意：5/5 是固定 5 个种子的结果，不等价于 100 局统计；扩种子集前不要宣称稳定 100%。

## 2. 最佳方案一句话

> **规则教师采 100 局 episode 数据 → 170 维 RNN BC（MlpLstmPolicy）→ RecurrentPPO warm-start → 8k PPO 微调 → 固定种子评估。**

不是：

- 从零 PPO；
- MLP BC 直接拷进 PPO；
- 单一 MLP 混训 mob/玩家；
- 用 obs 的 index 1 当目标血量。

## 3. 环境与观测

### 动作

- 9 个动作头：forward、strafe、yaw、pitch、attack、shield、jump、sprint、use；
- 2-tick 控制；
- `MaskedCombatEnv` 负责明显非法动作的 mask。

### 观测（170 维）

```text
92 维 combat 特征
+ 64 维实体类型 one-hot
+ 14 维 entity traits
= 170 维
```

实现位置：

- `rl/src/mc_rl/entity_types.py`
  - 64 类：hostile / passive / player / unknown；
  - 14 traits：max_hp、armor、damage、range、speed、height、width、ranged、explosive、flying、undead、arthropod、illager、passive。
- `rl/src/mc_rl/typed_envs.py`
  - `TypedCombatEnv`：92 + 78；
  - `TypedSelfPlayEnv`：同样 170；
  - observation_space 必须是 `Box(-1,1,(170,),float32)`。

### 关键修复：类型向量必须在 reset 后编码

错误写法：

```python
self._type = type_vector(self.opponent)  # __init__ 时 opponent 仍是 None
```

正确写法：

```python
def reset(self, **kwargs):
    obs, info = super().reset(**kwargs)
    self._type = type_vector(self.opponent)  # reset 后才是实际对手
    return self._augment(obs), info
```

否则所有 mob 都会被编码成 `unknown`，评估会莫名其妙全 0。

## 4. 数据采集

### 教师

优先使用脚本规则教师：

```python
from mc_rl.imitation import _combat_teacher_action
action = _combat_teacher_action(obs[:92], "skeleton")
```

规则教师在 typed 环境固定种子可到 5/5，100 局约 97 胜。

### 采集规模

- 至少 **100 局**；
- 每局最多 100 步；
- 保存 `episodeIds`，不能只存扁平 transitions。

### 采集命令

```bash
cd rl
MPLCONFIGDIR=$PWD/runs/mpl-cache \
.venv/bin/python -B -m mc_rl.collect_typed_rnn_bc
```

输出：

```text
runs/typed-rnn-demos/demonstrations.npz
  observations: (N, 170) float32
  actions:      (N, 9) int64
  episodeIds:   (N,)
```

当前产出：100 局、约 3432 条，教师 97/100。

## 5. RNN BC（关键步骤）

### 为什么不是 MLP BC

`rnn_bc.py` 明确说明：

> RecurrentPPO cannot warm-start from the MLP BC container：actor 是 LSTM → MLP → action head。

旧配方是：

```text
episode 序列 → 训练 MlpLstmPolicy 的 actor → 导出 RecurrentPPO → PPO 微调
```

不是：

```text
MLP BC 权重 → 硬拷进 PPO
```

### 实现

- 复制 `rnn_bc.py` 为 `rnn_bc_typed.py`；
- `OBS_SIZE = 170`；
- 使用 `ACTION_NVEC_COMBAT`；
- 按 `episodeIds` 切 episode；
- 训练 `RecurrentPPO("MlpLstmPolicy", dummy_env)` 的 actor；
- 保存 `rnn_bc.zip`。

### 命令

```bash
cd rl
MPLCONFIGDIR=$PWD/runs/mpl-cache \
.venv/bin/python -B -m mc_rl.rnn_bc_typed \
  --dataset runs/typed-rnn-demos/demonstrations.npz \
  --run-dir runs/typed-rnn-bc \
  --epochs 30
```

参考结果：

```text
epochs=30, transitions=3432, joint≈0.583
```

固定种子评估：**4/5**。

## 6. PPO warm-start（正确方式）

### 加载方式

必须让 BC 与环境的观测空间一致：

```python
model = RecurrentPPO.load("runs/typed-rnn-bc/rnn_bc.zip", device="cpu")
model.set_env(env)  # env.observation_space = Box(-1,1,(170,),float32)
```

如果 env 是 `Box(-inf,inf)`，会报：

```text
Observation spaces do not match: Box(-1,1,(170,)) != Box(-inf,inf,(170,))
```

修复：`TypedCombatEnv` / `TypedSelfPlayEnv` 的 observation_space 统一为 `Box(-1,1, (170,), float32)`。

### 训练命令

```bash
cd rl
MPLCONFIGDIR=$PWD/runs/mpl-cache \
.venv/bin/python -B -m mc_rl.train_typed_rnn_init \
  --timesteps 8000
```

实现文件：`rl/src/mc_rl/train_typed_rnn_init.py`

关键超参：

```text
RecurrentPPO / MlpLstmPolicy
learning_rate = 1e-4
n_steps = 128（默认）
batch_size = 64
n_epochs = 5
lstm_hidden = 64
total_timesteps = 8000
```

### 当前结果

固定种子 40001–40005：

```text
40001  target 0  self 16  kill
40002  target 0  self 15  kill
40003  target 0  self 16  kill
40004  target 0  self 13  kill
40005  target 0  self 16  kill
wins 5/5
```

产物：

```text
rl/runs/typed-rnn-bc/rnn_bc.zip
rl/runs/typed-rnn-ppo-8000/policy.zip
```

## 7. 评估口径（必须固定）

### 固定种子

```text
40001, 40002, 40003, 40004, 40005
```

### 正确字段

mob：

```python
killed = (
    info.get("reason") == "kill"
    or info.get("killConfirmed")
    or info.get("targetHealth", 20) <= 0
)
```

玩家：

```python
killed = bool(info.get("bDied")) or info.get("oppHealth", 20) <= 0
```

### 不要用

```python
obs[1]  # 这是 selfAbsorption，不是 targetHealth
```

用 `obs[1]` 判断目标血量会产生假阳性（之前出现过“全部 5/5”的错误结论）。

### `reason` 可能缺失

目标已经 0 HP，但 `reason=None`、`killConfirmed=False` 是出现过的；必须用 `info["targetHealth"]` 兜底。

## 8. 踩过的坑与修复

| 坑 | 现象 | 修复 |
|---|---|---|
| Type vector 在 `__init__` 编码 | 所有 mob 都是 unknown | 改到 `reset()` 之后 |
| MLP BC → PPO | 5k/20k 从零、BC 后回退 0/5 | 用 RNN BC → RecurrentPPO |
| 观测空间不一致 | `Box(-1,1)` vs `Box(-inf,inf)` | typed env 统一 `Box(-1,1)` |
| 只用 12 局数据 | BC loss 3.12，0/5 | 至少 100 局，约 3400 条 |
| 从零 PPO | 目标全程 20 HP，不接战 | 不要从零；先 BC 先验 |
| 用 `obs[1]` 判目标血量 | 假阳性 5/5 | 用 `info.targetHealth` / `killConfirmed` |
| 只认 `reason=="kill"` | 实际击杀被记 0 | 加 `targetHealth<=0` 兜底 |
| 4 个 bridge 并行 | subproc EOF / owner 409 | 重启 controller；单实例更稳 |
| Java 版本 | `UnsupportedClassVersionError` | 用 Java 21（`/opt/homebrew/opt/openjdk@21/bin/java`） |
| 多实例端口写错 | server3/4 抢 25568 | 显式 25569/25570、RCON 25578/25579 |
| 混训单一 MLP | PvP 保留、mob 归零 | mob/PvP 分开训练，再共享 trunk/条件头 |
| 从零 PPO 20k | 0/5，目标满血 | 不是步数问题，是配方问题 |

## 9. 从零复现清单

### 前置

- Java 21；
- 隔离训练服（25567/25568/...）；
- controller（8890/8891/...）；
- `rl` venv 已安装依赖。

### 步骤

1. 启动训练服与 controller；
2. 运行采集：

```bash
cd rl
MPLCONFIGDIR=$PWD/runs/mpl-cache \
.venv/bin/python -B -m mc_rl.collect_typed_rnn_bc
```

3. 训练 RNN BC：

```bash
MPLCONFIGDIR=$PWD/runs/mpl-cache \
.venv/bin/python -B -m mc_rl.rnn_bc_typed \
  --dataset runs/typed-rnn-demos/demonstrations.npz \
  --run-dir runs/typed-rnn-bc --epochs 30
```

4. PPO warm-start：

```bash
MPLCONFIGDIR=$PWD/runs/mpl-cache \
.venv/bin/python -B -m mc_rl.train_typed_rnn_init --timesteps 8000
```

5. 评估固定种子 40001–40005，按第 7 节口径；
6. 只有连续多个种子集稳定正向，才迁移到 zombie/cow/玩家。

## 9.1 外部种子验证（2026-10-31）

- 骷髅：未参与训练的 30 个种子（41001–41030）**24/30 = 80%**；
- 失败局多为 100 步超时且目标剩 2 HP；说明策略已接近稳定但补刀仍会拖。

## 9.2 僵尸复制（2026-10-31）

- 规则教师：100/100；2231 条；
- 170 RNN BC：joint 0.470；
- 固定种子 50001–50005：**1/5**（一局击杀）；
- 数据量/训练量不足，未进入 PPO；不能按骷髅结论直接宣称僵尸成功。

## 9.3 僵尸验证（2026-10-31）

- 100 局教师 100/100，2231 条；
- RNN BC **60 轮**（30 轮不够）：joint 0.558；
- 固定种子 50001–50005：**5/5**；
- 未参与训练的种子 51001–51020：**20/20**；
- 结论：僵尸与骷髅都能用同一 RNN BC 配方，关键是 BC 训练轮数足够（60 轮）。

## 9.4 cow 验证（2026-10-31）

- 规则教师 100/100，1557 条；
- RNN BC 60 轮 joint 0.617；
- 固定种子 60001–60005：**4/5**；
- 未参与训练 61001–61020：**17/20 = 85%**；
- 失败局多为 100 步超时、目标剩 4 HP。

## 9.5 PvP 首轮（2026-10-31）

- 教师：92 维 DAgger，30 局 **19/30**；
- 170 维数据仅 **321 条**；
- RNN BC 60 轮：joint 1.000（明显过拟合）；
- 固定种子 70001–70005：**3/5**。
- 结论：PvP 有正向起点，但样本远少于 mob，不能按稳定策略对待；需扩到更多局并做独立种子验证。

## 9.6 PvP 扩数据（2026-10-31）

- 教师 92 维 DAgger 100 局 **57/100**，1053 条；
- RNN BC 60 轮 joint 0.982，固定种子 **1/5**；
- RNN BC 20 轮 joint 0.965，固定种子 **2/5**；
- 结论：PvP 仍过拟合/数据不足，不能进入 PPO；下一步需要更强教师、DAgger 或更长 episode 数据。

## 9.7 PvP 教师对比（2026-11-01）

- 40 维脚本教师 full20：**0/30**（目标全程 20 HP），不可用；
- 92 维 DAgger 教师 full20：57/100，是目前较好的 PvP 教师；
- 结论：PvP 仍未解决，瓶颈首先是教师强度，不是 BC 训练。

## 9.8 PvP 40 PPO 教师（2026-11-01）

- 40 维 full20 PPO 教师（独立 15/20）在 **170 typed env** 上 10 局 **0/10**，目标全程 20 HP；
- 不能直接把 40 维教师动作迁到 170 环境并假设有效；
- 92 DAgger 教师仍是唯一有正向的 PvP 教师（57/100），但不足以支撑 BC。
- 结论：PvP 的下一瓶颈是 **教师/观测迁移**，不是 BC 轮数。

## 9.9 PvP PPO warm-start（2026-11-01）

- 从 170 维 PvP RNN BC 初始化 RecurrentPPO，8k 步；
- 固定种子 70001–70005：**0/5**，全部 300 步超时、双方 20 HP；
- PPO 把 PvP 行为推成不交战；不能靠当前 BC 初始化救 PvP。

## 9.10 PvP 课程阶段 0：木桩（2026-11-01）

- B：`SP_B_MODE=passive`，不移动、不反击；
- 规则教师：100/100；
- 数据：1054 条；
- RNN BC 60 轮：joint 0.877；
- 未参与训练 20 个种子：**20/20**；
- 阶段 0 达标，下一步切 `walk` 移动靶。

## 9.11 PvP 课程结果（2026-11-01）

| 阶段 | B 模式 | 教师 | 数据 | BC | 独立种子 |
|---|---|---|---|---|---|
| 0 木桩 | passive | 100/100 | 1054 | joint 0.877 | **20/20** |
| 1 移动靶 | walk | 100/100 | 879 | joint 0.869 | **20/20** |
| 2 会反击 | full | 99/100 | 898 | joint 0.930 | **20/20** |

关键：先木桩，再移动靶，最后 full；不要从 full 直接开训。

## 9.12 PvP full 独立种子扩展（2026-11-01）

- 再测未参与训练种子 150401–150430：**29/30 = 96.7%**；
- 唯一失败：目标剩 1.58 HP 未补掉；
- 结论：PvP full 阶段稳定，可进入统一模型阶段。

## 9.13 保守 PPO 续训（2026-11-01）

- 从 stage2 full BC（29/30）初始化；
- PPO 2k，lr=3e-5、n_epochs=1、target_kl=0.01、clip=0.1；
- 独立种子 150501–150510：**0/10**；
- 结论：仅调小学习率/KL 不够，仍会破坏 BC；必须加真正的 BC 辅助 loss 或冻结策略。

## 9.14 新 reward（2026-11-01）

新 PvP reward 只保留：

```text
对对手伤害 +1/点
自身受伤   -0.6/点
击杀       +10
自身死亡   -5
每步       -0.01
超时       -1（未分胜负）
```

移除了距离 shaping 与近身攻击奖励。  
用该 reward 从 stage2 BC 做 PPO 2k：独立种子 150501–150510 仍 **0/10**；奖励修改没有解决 PPO 破坏 BC 的问题。

## 9.15 PPO + BC 辅助更新（2026-11-01）

- PPO 每轮更新后做 4 步 BC 辅助更新（stage2 full 数据）；
- 独立种子 150601–150610：**0/10**；
- 结论：这种“外挂式、更新后补 BC”的锚定仍不够；必须把 BC loss 放进 PPO 优化目标，或冻结策略网络。

## 9.16 从零 PPO + 课程（2026-11-01）

- 不用 BC，从随机初始化开始；
- 阶段 0 passive、2k 步；
- 独立种子 160001–160010：**0/10**，全部 100 步超时；
- 结论：仅课程不能弥补 PPO 的样本效率；木桩阶段也需要更长训练或动作先验。

## 9.17 PvP 动作映射修复 + 5k 从零 PPO（2026-11-01）

- 修复 `selfplay-bridge` 9 头动作解构：jump/sprint/shield/use 归位；
- 从零 PPO passive 5k 步；
- 独立种子 160001–160010：**3/10**，首次出现从零 PPO 击杀；
- 失败局仍多数 100 步超时，目标有 2–14 HP 伤害，说明开始接战但收尾不足。

## 9.18 从零 PPO 5k→10k（2026-11-02）

- 5k 模型独立种子 3/10；
- 续训到 10k 已保存 `runs/typed-pvp-scratch-passive-10000/policy.zip`；
- 10k 评估首个种子仍 0 击杀，且评估速度很慢，未完成 10 种子；
- 目前不能宣称 10k 比 5k 好；需要完整独立种子后再判断。

## 9.19 从零 PPO 5k vs 10k（2026-11-02）

- 5k：160001–10 **3/10**；同一组更难种子 160301–10 **0/10**；
- 10k：160301–10 **0/10**；
- 不能证明 10k 变差，但也没有稳定提升；从零 PPO 仍远弱于 BC 29/30。

## 9.20 从零 PPO 10k 的 30 种子结论（2026-11-02）

- 10k checkpoint，独立种子 161001–161030：**0/30**；
- 全部 100 步超时、目标 20 HP；
- 5k 曾在另一组 3/10，但方差极大；
- 结论：当前从零 PPO 配置在 passive 木桩上也不稳定，不能作为主路线。

## 9.21 PPO 5k→25k reward/胜率曲线（2026-11-02）

固定种子 162101–162105，每点 5 局：

| checkpoint | 胜率 | mean reward |
|---|---|---|
| 5k | 0/5 | -1.0 |
| 10k | 0/5 | -1.0 |
| 15k | 0/5 | -1.0 |
| 20k | 0/5 | -1.0 |
| 25k | 0/5 | -1.0 |

全部 100 步超时；reward 恒为超时惩罚 -1。  
曲线文件：`rl/runs/typed-pvp-scratch-50k/curve.json`、`curve.png`。  
50k 训练因耗时停在 25k，未宣称 50k 结果。

## 9.22 从阶段 0 BC 接 PPO（2026-11-02）

- 起点：passive 木桩 BC，20/20；
- PPO 2k，lr=3e-5、n_epochs=1、target_kl=0.01；
- 独立种子 162201–162210：**0/10**；
- 结论：即使 BC 已在最简单木桩上 20/20，自由 PPO 仍会把它破坏成不接战。

## 9.23 动作修复后的 clean BC 与同目标 BC-loss PPO（2026-11-02）

根因：9 头动作修复后，旧 BC/PPO 权重（在错位动作空间下训练）全部失效，旧结论作废。

- clean bridge：规则教师 passive 20/20；
- clean BC：种子 162401–10 **10/10**，种子 150101–20 **20/20**，均 12.6 步；
- 从 clean BC 接 PPO，BC 交叉熵并入每个 minibatch 的 PPO loss，2k 步；
- 种子 150101–20：**20/20**，均 **10.4 步**；
- 首次做到 PPO 不退化且略快；更多种子仍需验证。

## 9.24 clean BC / BC-loss PPO 50 种子（2026-11-02）

同一组种子 163001–163050：

| 模型 | 胜率 | 平均步数 |
|---|---|---|
| clean BC | **50/50** | 11.2 |
| BC-loss PPO | **49/50** | 12.1 |

- 木桩阶段 BC 稳定 50/50；
- PPO 基本保住但掉 1 局、平均更慢；
- 20 种子的 10.4 步是方差，不能作为加速结论。

## 9.25 clean 动作空间下的 PvP 课程（2026-11-02）

| 阶段 | 教师 | BC | BC-loss PPO |
|---|---|---|---|
| passive | 20/20 | 50/50 (11.2 步) | 49/50 (12.1 步) |
| walk | 20/20 | 10/10 (10.2 步) | 10/10 (9.9 步) |
| full | 18/20 | 9/10 (11.2 步) | 9/10 (12.0 步) |

- 全部在修好的 9 头动作空间下；
- walk 的 PPO 略快且无损；
- full 的 PPO 未提升，仍 9/10；
- 旧 full 29/30 属错位动作空间，不能与 clean 结果混用。

## 9.26 PPO 无法超过 BC 的诊断（2026-11-02）

full 阶段，同一组种子 163301–163310：

| 策略 | 胜率 |
|---|---|
| 规则教师 | 0/10 |
| clean BC | 9/10 |
| BC-loss PPO (coef 1.0) | 9/10 |
| BC-loss PPO (coef 0.3) | 0/10 |

- 教师不是上限：它在评估种子上比 BC 差；
- coef 1.0：BC 约束压住 PPO，策略几乎不变；
- coef 0.3：PPO 更新立即破坏 BC，0/10；
- 当前 2k 更新没有稳定中间地带；不是简单“PPO 不够强”，而是 BC 锚定与 PPO 探索的冲突未被解决。

## 9.27 扁平离散动作 + 简单 reward（2026-11-03）

- 新动作：13 个语义离散动作，yaw/pitch 由 wrapper 自动瞄准；
- reward 去掉超时 -1，仅保留伤害、双方死亡、每步 -0.01；
- 规则教师 passive 3/3；
- 离散 BC：**10/10**，joint 0.964；
- 从离散 BC 接 BC-loss PPO 2k：**0/10**；
- 结论：动作扁平化让 BC 更容易，但 PPO 仍会破坏 BC；下一步必须改用 DAgger/离线 RL，或冻结策略。

## 9.28 bridge 性能优化（2026-11-03）

- 去掉每步两次 RCON 血量查询，改用 mineflayer `bot.health` 缓存；
- 固定 `sleep(100)` 改为 `bot.waitForTicks(2)`；
- 实测单实例 **50 步 5.16s ≈ 9.68 step/s**（优化前约 3–4 step/s）；
- 规则教师 3/3，行为/击杀判定未变；
- 剩余瓶颈：单环境串行、reset、TCP 往返；并行需多 bridge/server。

## 9.29 从零 PPO + 13 动作离散空间（2026-11-03）

- 无 BC；13 语义动作 + 自动瞄准；简单 reward；
- 10k 步，passive 木桩；
- 首组种子 165001–165020：**19/20**；
- 独立扩测 165101–165150：**46/50 = 92%**，均 57.1 步；
- 结论：极简离散动作让 PPO 首次从零学会木桩；但收尾慢，仍不如 BC 的约 10 步。

## 9.30 离散 PPO 课程：passive → walk → full（2026-11-03）

- passive：从零 46/50 (92%)、均 57 步；
- walk：passive warm-start 迁移 10/10，再训 10k 后 **20/20**、均约 55 步；
- full：walk 直接迁移 1/10；warm-start 10k 后 **3/20**，多数局能把 B 打到 1–9 HP 但收不掉；
- full 20k 续训因环境慢/服务端不稳定未完成；
- 结论：极简动作空间让 passive/walk 成立；full 的收尾仍是瓶颈。

## 9.31 full 10k 续训与 reward 曲线（2026-11-03）

从 full 10k（3/20）续训 10k，记录 `ep_rew_mean`：

- reward：512 步 10.5 → 5120 步 13.0 → 6656 步 11.4 → 10240 步 **13.5**；
- 平均 episode 长度约 23–27 步；
- 续训后独立种子 166601–166620：**5/20**（之前 3/20）；
- 结论：有提升但仍是低胜率，full 收尾/稳定性未解决。

曲线：`rl/runs/typed-pvp-discrete-full-20000/curve.png`。

## 9.32 full 50k 尝试：reward 反转，提前停止（2026-11-03）

从 full 20k（5/20）续训，计划 50k：

- 512 步 reward 8.6；
- 3072 步 11.3；
- 5120 步 10.5、ep_len 44；
- 10240 步 reward **7.6**、ep_len **96**；
- 10k checkpoint 独立种子 166701–166710：**0/10**，全部 100 步超时。

结论：不是“reward 缓慢上升”，而是 5k 后开始学**拖时间/不结束**。已停止，不继续 50k 无效训练。

## 9.33 full 短 episode（40 步）实验（2026-11-03）

- `SP_MAX_STEPS=40`，full B，20 HP；
- 从 full 20k（5/20）续训 10k；
- 训练曲线 reward 10.8 → 12.6，ep_len 24–27；
- 同一组种子 167101–167120：
  - short40：**2/20**
  - baseline full 20k：**4/20**
- 结论：短 episode 没有改善收尾，反而更差；reward 仍可与胜率脱节。

曲线：`rl/runs/typed-pvp-discrete-full-short40-10000/curve.png`。

## 9.34 short40 续训 20k：继续恶化（2026-11-03）

- 从 short40 10k（2/20）续训 20k；
- 前 2.5k 步 reward 7.9–8.6，低于 short40 的 12.6；
- ep_len 约 20 步；
- 趋势不支持继续，已停止。

### reward 与胜率背离的原因

- reward 的伤害项独立于胜利：打伤即可拿正分；
- 超时没有终止惩罚，只有每步 -0.01；
- 训练 `ep_rew_mean` 与评估胜率不是同一目标；
- 策略可以在“打伤但不收尾”的区域拿到更高 reward。

## 9.35 干净胜负 reward 试验（2026-11-03）

reward：

```text
胜利 +10，失败 -5，超时 -5，每步 -0.01
```

- full、40 步上限、从 full 20k 续训；
- reward 512 步 1.96 → 5632 步 **3.02** → 8704 步 **0.34**；
- 约 8.7k 时 reset 超时崩溃，未保存最终模型；
- 无最终胜率数据；曲线没有持续改善，后期接近全超时。

结论：干净 reward 没有显示稳定学习信号，且可能过稀疏；需要重跑或 hybrid（伤害 + 超时判负）。

## 9.36 hybrid reward（2026-11-03）

reward：

```text
伤害 +0.2/点
击杀 +10
自身死亡 -5
超时 -5
每步 -0.01
```

- full、40 步上限、从 full 20k 续训 10k；
- reward 4.8 → 7.0 → 6.1（平台约 6–7）；
- 独立种子 167401–167420：hybrid **2/20**；同组 baseline full 20k 也是 **2/20**；
- reward shaping 没有提升胜率。

## 9.37 reset 优化与双竞技场（2026-11-03）

- bridge 参数化 `SP_ARENA_ID` / `SP_ARENA_X`，bot 名带 arena 后缀，位置按 arena 偏移；
- reset 只操作本对 bot，去掉全局 `kill` / 每局 `time set` / 两次 300ms sleep，改 `waitForTicks(2)`；
- 起 arena0(x=0, 8899) 与 arena1(x=1000, 8900)，两边都可独立 reset/step；
- 并行 2×100 步 = **50.1s**；串行 2×100 步 = **89.4s**，约 **1.78×** 吞吐；
- 剩余瓶颈：每 episode reset 的 RCON 命令、server tick、5 HP 短局导致 reset 频繁。

## 9.38 datapack reset 与并行结论（2026-11-04）

- 每个 arena 一个 datapack function：`arena:reset0/1`，一次 RCON 完成 tp+回血；
- reset 延迟：**0.96s → 0.31s**（10 次实测）；
- 2 arena 并行 400 步：**50.1s → 25.8s**（约 15.5 step/s）；
- 但 `RecurrentPPO + SubprocVecEnv` 跑 512 步仍要 **242s（约 4.5 step/s）**；
- 结论：环境并行有效，SB3 RecurrentPPO 的向量收集路径没有利用并行；训练侧需 custom collector 或单 env + reset 优化。

## 9.39 自定义 recurrent collector 调研（2026-11-04）

- 检查 `RecurrentPPO.collect_rollouts`：已一次 `env.step(actions)` 批量驱动所有 env，并按 env 维护 LSTM state；
- 策略直接驱动 2 arena：200 步 **15.1s ≈ 13.3 step/s**；
- RecurrentPPO 512 步：**4.2 fps**；
- 改成 2048 步 / 1 epoch / batch 512：**7.35 fps**；
- 结论：collector 不是瓶颈，**recurrent PPO 更新**才是；自定义 collector 不会解决同步更新的开销。

## 9.40 单 env + 优化 reset：5 HP 阶段（2026-11-04）

- arena0 B5，hybrid reward，40 步，从 full 20k 续训 5k；
- reset 用 `arena:reset0`，A 20 / B 5 正确；
- 训练曲线：512 步 reward 10.3 / len 7.6；3584 步 5.3 / len 20.2；5000 步结束；
- 独立种子 167501–167510：**8/10**，均 36.4 步；
- 训练 reward 后段下降，但评估仍 8/10，说明 5 HP 任务本身容易，reward 不可靠；
- 单 env 5k 约 26 分钟，仍需优化。

## 9.41 健康课程 10 HP：无收益，停止（2026-11-04）

- 从 5 HP 8/10 模型续训，B=10，hybrid，40 步，5k；
- 训练 reward：11.4（初始）→ 3.2@3584 → **-2.7@5120**；
- ep_len：15.7 → 36.5；
- 独立种子 167601–167610：**0/10，全部 40 步超时**；
- 结论：10 HP 没有收益，按规则停止，不进入 15/20 HP。

## 9.42 10 HP 失败诊断（2026-11-04）

同一组种子 167601–167605，B=10：

| 模型 | 胜率 | 总伤害 | 每步动作 |
|---|---|---|---|
| full 20k | 0/5 | 39.2 | 100% action 11 |
| 5 HP 模型 | 2/5 | 31.4 | 100% action 11 |
| 10 HP 模型 | 0/5 | 33.8 | 100% action 11 |

- 三个模型 deterministic 都只选 `sprint_attack`；
- h5 随机采样时动作分布正常，但胜率仅 1/5；
- 平均距离 2.2–3.0，伤害能打出来，但被击退后无法重新贴近/连续命中；
- 结论：不是 10 HP 的奖励或种子问题，而是**策略退化成单一 sprint_attack，缺乏击退后的恢复/追击动作**；5 HP 一两次命中即可，掩盖了这个问题。
- 10 HP 直接续训会把策略推成更差的单一动作，不能继续加血。

## 9.43 10 HP 评估修正：40 步不是主因（2026-11-04）

5 HP 与 10 HP 都使用 `SP_MAX_STEPS=40`。

受控复测（bridge 在线，reset 返回 A20/B10）：

| 模型 | 40 步 | 60 步 |
|---|---|---|
| full 20k | 4/5 | 5/5 |
| 5 HP | 4/5 | 5/5 |
| 10 HP | **10/10**（167601–167610） | 5/5 |

- 10 HP 平均约 19 步，40 步足够；
- 60 步只是留余量；
- 之前 9.42 的 0/10 无效：评估时 bot 掉线，reset 返回缓存，所有动作无伤害；RCON 显示 `No entity found`；
- **撤回**“策略退化为单一 sprint_attack 导致 10 HP 失败”的结论；action 11 本身可以完成击杀；
- 5 HP 40 步平均 36.4 是胜局偏长，但 40 步仍可完成。

## 9.44 健康课程汇总：15 HP 达标，20 HP 无收益（2026-11-04）

| 阶段 | 步数上限 | 独立种子 | 胜率 | 均步 |
|---|---|---|---|---|
| 5 HP | 40 | 167501–510 | 8/10 | 36.4 |
| 10 HP | 40 | 167601–610 | 10/10 | ~19 |
| 15 HP | 60 | 167701–705 | 0/5 | 60 |
| 15 HP | 100 | 167701–710 | **8/10** | 24.9 |
| 20 HP | 120 | 167801–810 | **2/10** | 95.8 |

- 15 HP 在 60 步被截断，100 步才达标；课程 horizon 必须随血量增加；
- 20 HP 受控对照：h15 3/5、h20 2/5，训练没有提升；
- 20 HP 每局已能造成约 95/200 总伤害，但无法收尾；
- 课程停在 15 HP，不继续 20 HP。

## 9.45 健康课程 reward 曲线（2026-11-04）

四阶段 `ep_rew_mean`：

| B HP | 起始 | 峰值 | 结束 | 末段 ep_len | 独立评估 |
|---|---|---|---|---|---|
| 5 | 10.34 | 10.34 | 3.62 | 32.3 | 8/10 |
| 10 | 11.58 | 11.58 | -2.69 | 36.5 | 10/10 |
| 15 | 10.96 | 10.96 | 2.05 | 44.3 | 8/10（100 步） |
| 20 | 2.16 | 4.90 | 4.30 | 49.9 | 2/10（120 步） |

- 5/10/15 都是“先高后降”，但评估仍在 8–10/10，训练 reward 不能替代胜率；
- 20 HP 曲线没有冲高，评估也最低；
- 15 HP 训练用 60 步、评估用 100 步；20 HP 训练/评估 120 步。

图：`rl/runs/typed-pvp-health-curriculum/curves.png`。

## 9.46 reward 峰值点 vs 最终点胜率（2026-11-04）

10 HP，从 full 20k 续训 2k，每 512 步 checkpoint：

| 步数 | ep_rew_mean | 胜率（种子 167601–610） | 均步 |
|---|---|---|---|
| 512（峰值） | **11.17** | **7/10** | 47.3 |
| 2048（最终） | 10.36 | **7/10** | 49.8 |

- 512 步 reward 最高，但胜率与最终相同；
- 早期 5 种子结果（3/5 vs 2/5）是噪声；
- 直接证明 reward 峰值 ≠ 胜率峰值；
- 模型选择必须用独立种子胜率，不能用 `ep_rew_mean`。

## 9.47 terminal reward + 胜率选模：20 HP 崩（2026-11-04）

reward：

```text
胜利 +10
自身死亡 -10
超时 -10
对目标伤害 +0.1/点
自身受伤 -0.02/点
每步 -0.005
```

- 从 15 HP 模型续训 20 HP，5k，每 512 步用 5 个固定种子按胜率选 best；
- reward：1.58@5632 → -1.27@7680；
- 判分：5632 步 2/5，之后 0/5；
- best checkpoint 167801–810：**0/10，均 118.5 步**；
- 结论：terminal reward 在 20 HP 过稀疏/惩罚过重，策略退化为拖到超时；不采用。

## 9.48 damage-only objective：初步正信号（2026-11-04）

reward：

```text
对目标伤害   +1/点
自身受伤     -0.6/点
无击杀/死亡/超时项
```

20 HP，从 15 HP 模型续训，按固定种子平均伤害选 checkpoint：

| 步数 | 造成伤害 | 承受伤害 | 胜率(5) |
|---|---|---|---|
| 5632 | 16.7 | 16.9 | 1/5 |
| 6144 | **19.9** | **6.9** | **5/5** |
| 6656 | 19.4 | 18.5 | 3/5 |
| 7168 | 19.5 | 19.5 | 3/5 |
| 7680 | 19.1 | 19.5 | 1/5 |

- 6144 步是明显的高质量点：几乎打满 20 伤害，自身只掉约 7，且 5/5；
- 之后训练退化，说明 damage-only 也有高方差；
- 训练在 7680 后因 RCON timeout 中断；
- 重启服务器后独立 10 种子为 0/10，但 h15 基线也仅 1/10，判定为环境退化，**该 10 种子结果无效**；
- 暂不能把 5/5 当作最终结论，需重启稳定 server 后复测。

## 9.49 最终推荐 objective：damage differential（2026-11-04）

```text
r = +1.0 × 对目标伤害 − 0.8 × 自身受伤
```

- 无击杀、死亡、超时项；
- checkpoint 按固定种子的 `damage_dealt − 0.8 × damage_taken` 选择；
- 胜率只作辅助指标；
- 训练脚本：`rl/src/mc_rl/train_damage_objective.py`；
- bridge 模式：`SP_REWARD_MODE=damage`。

## 9.50 damage differential 训练结果：早期峰值不泛化（2026-11-04）

配置：

```text
r = +1.0 × 对 B 伤害 − 0.8 × 自身受伤
无击杀/死亡/超时
```

20 HP，从 15 HP 模型续训 5k，按 `dealt - 0.8*taken` 选 checkpoint：

| 步数 | 造成伤害 | 承受伤害 | 胜率(5) |
|---|---|---|---|
| 5632 | **19.9** | **5.4** | **5/5** |
| 6144 | 18.3 | 19.3 | 2/5 |
| 7680 | 16.1 | 19.0 | 0/5 |
| 10240 | 15.9 | 19.3 | 0/5 |

独立测试（167801–810）：

| checkpoint | 伤害 | 承伤 | 胜率 |
|---|---|---|---|
| best(5632) | 16.1 | 19.1 | **0/10** |
| final | 16.6 | 19.7 | 2/10 |

- 5632 的 5/5 不能泛化到独立测试；是 seed split 上的幸运点；
- 后期策略退化为**换血**：伤害约 16，但承伤约 19，几乎必死；
- 0.8 权重仍不足以阻止换血；
- damage-diff 目标没有解决 20 HP 收尾问题。

## 9.51 自伤权重 1.0 与 train reward 偏差（2026-11-04）

1.0 权重，B20，从 h15 续训：

| 步数 | 造成伤害 | 承受伤害 | 胜率(5) |
|---|---|---|---|
| 5632 | 19.2 | 19.5 | 2/5 |
| 6144 | 15.9 | 17.6 | 1/5 |
| 6656 | 8.8 | 19.4 | 0/5 |

- 训练迅速退化，已停止；
- best 独立测试 0/10，只造成 5.4 伤害、承伤 18.6；
- 1.0 权重比 0.8 更差。

### 为什么 train reward 升但评估伤害下降

- `ep_rew_mean` 是**每局累计 return**；episode 从 44 步增长到 61 步，累计命中会增加 return；
- 评估 `damage_dealt` 用 `20 - min(oppHealth)`，是**净 HP**；train reward 是逐 step 伤害事件之和；
- B 被击杀后 `doImmediateRespawn=true`，当步 final health 回到 20，`bDied` 才标记；
- 训练是随机采样，评估是 deterministic；
- 因此 `ep_rew_mean` 不能与净伤害直接比较，也不能作为选模指标。

## 9.52 固定 horizon 归一化 damage objective（2026-11-04）

新增 bridge 模式：

```text
SP_REWARD_MODE=damage_norm
r_t = (对 B 伤害 - 1.0 × 自身受伤) / 120
无击杀/死亡/超时项
```

训练（B20，h15 初始化，每 512 步用 10 个固定种子评估，按每步伤害差选 checkpoint）：

| 步数 | dealt | taken | steps | score | 选模胜率 |
|---|---|---|---|---|---|
| 5632 | 15.4 | 16.47 | 20.9 | -0.0509 | 4/10 |
| 6144 | **19.54** | **13.79** | 76.5 | **+0.0752** | **7/10** |
| 6656 | 13.64 | 13.65 | 99.5 | -0.0001 | 5/10 |
| 7168 | 0 | 0 | 120 | 0 | 0/10 |
| 7680 | 0 | 0 | 120 | 0 | 0/10 |

- best = 6144；
- 独立测试 167801–810：**2/10**，dealt 16.67 / taken 17.12，steps 24.7，score -0.0179；
- 归一化后选模指标不再被 episode 长度完全带偏，但策略仍在 7k 后退化；
- 仍不能作为 20 HP 稳定方案。

## 9.53 阶段 A：potential reward + 对手池 + 多 arena（2026-11-04）

- bridge 新增 `SP_REWARD_MODE=potential`：
  `r_t = 0.99*Φ(s_t+1) - Φ(s_t)`，`Φ=(B_hp-A_hp)/40`，死亡/击杀只 ±0.2；
- bridge 新增 `SP_OPPONENT_POOL`，默认 6 种：full20/full15/full10/walk20/passive20/aggressive20；
- Python `reset(options={'opponent': id})` 已支持；
- `max-players` 提到 20；
- **8 arena 压垮 server**：arena2 reset 出现 RCON timeout；回退到 **4 arena** 后 4 个 reset 均正常；
- 4 arena raw 吞吐约 16 step/s；
- 训练脚本 `train_pool_potential.py` 已写，但首次训练在训练后评估阶段卡住（worker 仍占用 8899，评估又连同一端口），无有效训练结果；已修 `venv.close()`，待重跑。

## 9.54 阶段 A 4 arena 持续运行失败（2026-11-05）

- 重启后 4 arena 初始 reset 正常；
- 4 env 训练到约 25.6k timesteps（约 15 分钟）后，4 个 arena 的 A/B 全部 keepalive timeout；
- 训练和逐对手评估都继续跑在掉线 bot 上，结果无效；
- 8 arena 会立即 RCON timeout；4 arena 也无法持续稳定；
- 结论：真实 MC 单 server 的稳定并行上限低于 4，阶段 A 需降到 2 arena，或每 N 分钟重启 server/bridge；否则模型结果不可信。

## 9.55 阶段 A：2 arena + potential + 对手池（2026-11-05）

- server + 2 arena，potential reward + 6 对手池；
- 2 env × 512，共 5k 步；训练期间 bot 全程在线；
- reward 曲线：-0.38 → -1.12 → 0.03 平台；
- 逐对手评估（各 5 种子）：

| 对手 | 胜率 | dealt | taken | steps |
|---|---:|---:|---:|---:|
| full20 | 0/5 | 14.5 | 17.56 | 119.2 |
| full15 | 4/5 | 14.96 | 18.69 | 112.8 |
| full10 | 5/5 | 9.77 | 12.01 | 77.0 |
| walk20 | 0/5 | 10.88 | 0 | 120 |
| passive20 | 0/5 | 11.26 | 0 | 120 |
| aggressive20 | 0/5 | 18.35 | 18.14 | 120 |

- full20 追加 10 种子：**0/10**，dealt 16.23 / taken 19.28；
- potential + 对手池没有解决 full20 收尾；对 walk/passive 也打不死；
- 2 arena 在本次约 10 分钟训练内稳定，未见掉线。

## 9.56 horizon 扫描（2026-11-05）

同一 2 arena potential+pool 模型，各 10 种子：

| 对手 | 120 | 160 | 200 | 240 |
|---|---:|---:|---:|---:|
| full20 胜率 | 2/10 | 1/10 | 4/10 | 2/10 |
| full20 均步 | 32.3 | 30.5 | 29.1 | 29.5 |
| walk20 胜率 | 0/10 | 1/10 | 1/10 | **10/10** |
| walk20 dealt | 11.2 | 15.9 | 18.4 | **19.85** |
| passive20 胜率 | 0/10 | 0/10 | 1/10 | **8/10** |
| passive20 dealt | 10.9 | 10.2 | 16.8 | **18.1** |

- walk/passive 明确是 horizon 瓶颈：240 步几乎全胜；
- full20 不是 horizon：各 horizon 都只有 1–4/10，约 30 步就结束，属于早期互相打死/换血；
- 因此下一步应分开处理：
  - 训练统一用 240 步；
  - full20 做生存/防守专项，不是继续加 horizon。

## 9.57 240 步 + full20 过采样训练（2026-11-05）

- 2 arena，max_steps=240；
- 采样权重：full20 50%、full15 20%、full10 10%、walk20 10%、passive20 10%；
- 从上一版 potential+pool 模型续训 5k；
- 训练后评估阶段 bot 掉线，重启 bridge 后对保存模型补测 full20 10 种子：

| 指标 | 结果 |
|---|---:|
| 胜率 | **2/10** |
| dealt | 17.22 |
| taken | 17.50 |
| steps | 32.3 |
| timeouts | 0 |

- 与 120 步结果（约 18/18、30 步）几乎一致；
- 更长 horizon + full20 过采样没有解决 full20 的早期换血；
- 下一阶段必须做 full20 生存/防守专项，而不是继续调 horizon/采样。

## 9.58 full20 防守诊断 + slow 课程（2026-11-05）

诊断（weighted 模型，full20，5 局）：

```text
动作 11 (sprint_attack): 160/160
shield: 0
```

说明策略完全没有防守动作，只会换血。

尝试 full20 慢攻课程：

- `full20slow`：B 每 10 步才攻击一次；
- 训练 2k，slow 权重 60%，normal full20 20%；
- 训练后 normal full20 10 种子：**0/10**，dealt **4.46**，taken 17.71；
- slow full20 5 种子：0/5，dealt 3.16，taken 13.2。

结论：

- 当前策略不探索 shield；
- slow 课程让伤害能力崩塌，没有学会防守；
- 单纯降低对手攻击频率不是有效课程。

## 9.59 装备审计：训练 bot 没有盾（2026-11-05）

证据：

- `selfplay-bridge.mjs` 启动装备只有：
  - `gamemode survival`
  - `clear`
  - `give minecraft:iron_sword 1`
  - `effect clear`
- 没有 `minecraft:shield`，没有 offhand 装备；
- bridge 自己的注释：
  - `No shield/use item in the current PvP loadout; keep indices aligned.`
- `DiscreteCombatEnv` 的 action 12 → `shield=1` → `bot.activateItem()`；没有盾时该动作是 no-op；
- `env.py` 的 `DEFAULT_COMBAT_LOADOUT` 虽然写 `shield: true`，但 selfplay bridge 没有使用这个 loadout。

结论：

- A/B 双方都只有铁剑；
- 之前“策略 100% 选 action 11、shield 0 次，说明策略不探索防守”的判断**不成立**；
- shield 0 次是因为没有盾，不是策略偏好；
- slow 课程“没学会防守”的解释也需要撤回，至少不能归因于策略拒绝 shield。

## 9.60 full20 失败原因分层（2026-11-05）

### 已修：盾装备

- bridge 给 A/B 主手 `iron_sword`，副手 `minecraft:shield`；
- action 12 改为 `bot.activateItem(true)`（副手），之前默认主手，会激活剑；
- `obs[36]` 改为真实 shieldActive；
- 验证：A 连续举盾 30 步，B 贴脸攻击，`dmgSelf=0`，`aUsing=true`，副手为 shield，格挡生效。

### 控制实验（full20，10 种子，240 步）

| A 策略 | 胜率 | dealt | taken | steps |
|---|---:|---:|---:|---:|
| 当前 PPO policy | 1/10 | 16.81 | 17.67 | 32.3 |
| 固定 action 11（sprint_attack） | 1/10 | 16.64 | 17.11 | 30.2 |
| 裸脚本：forward+sprint+attack | 1/10 | 14.41 | 16.25 | 29.4 |
| 固定 action 11 vs passive20 | 5/5 | 19.14 | 0 | 57.4 |

结论：

- 不是“模型不够大/训练不够久”单独导致；连手写 A 都打不过 full20；
- full20 脚本 B 是**零反应延迟 + 每步 lookAt + 2.8 格内攻击**的完美对手；
- A 的攻击命中率约 28%，B 约 31%；A 攻击次数更多但很多是无效距离攻击；
- A 需要的是“少挨一下”（盾/后撤/距离控制），而不是继续堆攻击动作。

### 因此

- 盾和攻击互斥是**需要修的结构问题**，但不是 full20 失败的唯一原因；
- 即使修好动作空间，也必须同时让 A 能防守，并给 B 增加反应延迟/攻击间隔做公平性对照；
- 训练目标应从“打满 20 血”改成“先活过 B 的 3 次有效攻击”。

## 9.61 full20 分层诊断 + 因子化动作（2026-11-05）

### full20 失败的原因分层

1. **盾根本没装备**：已修；副手 shield + `activateItem(true)`；实测格挡 30 步 `dmgSelf=0`；
2. **脚本 B 是超人类对手**：
   - 每步 `lookAt`，零反应延迟；
   - 距离 ≤2.8 每步尝试攻击；
   - 控制实验：policy 1/10、固定 action11 1/10、裸 forward+sprint+attack 1/10；
   - 同一 action11 打 passive20 是 5/5；
   - A/B 命中率约 28%/31%，A 攻击次数更多但无效距离攻击更多；
3. **训练分布有 HP 优势**：B15/B10 赢得多，B20 等血时没有防守能力；
4. **扁平 13 动作**：shield 与移动/攻击互斥，但没有盾时这不是唯一原因；
5. **reward 次要**：potential 不直接奖励“少挨打”，但动作/对手问题更前置。

### 因子化动作

新增 `FactorizedCombatEnv`：

```text
move:   none/forward/back/left/right/sprint-forward   6
combat: none/attack/shield                            3
jump:   no/yes                                        2
= 36 组合
```

- 支持 shield + move；
- 支持 attack + move；
- 保留自动瞄准；
- 实测 `[5,2,0]` 举盾+前进时 `aUsing=true`、副手 shield；
- 旧 Discrete13 模型不兼容，新模型需从头/先验训练。

### Knight Battle 迁移判断

不能直接搬代码：Unity C#/ML-Agents + 3D 物理 vs Java MC + Node bridge + Python SB3。
可迁移的是设计：

- 因子化动作（已实现）；
- shield 独立分支 + 移速惩罚；
- HP 归一化、伤害/击杀比例、存活小惩罚；
- timeout 按 HP/优势判；
- self-play / 对手池，而不是零延迟完美脚本；
- 小格挡奖励（+0.02）避免防守主导。

## 9.62 tuned-B + factorized cold start（2026-11-05）

B 难度固化进 selfplay bridge：

```text
reaction 350ms
attack cooldown 1100ms
aim noise 0.12
sprint false
```

因子化动作从零训练 5k（2 arena，240 步，full20 50%）：

| 对手 | 胜率 | dealt | taken | combat 分布(none/attack/shield) |
|---|---:|---:|---:|---|
| full20 | 0/10 | 0.00 | 18.00 | 451/0/0 |
| full15 | 0/5 | 0.00 | 18.00 | 206/0/0 |
| full10 | 0/5 | 0.00 | 18.00 | 213/0/0 |
| walk20 | 0/5 | 0.00 | 0 | 1200/0/0 |
| passive20 | 0/5 | 0.00 | 0 | 1200/0/0 |

- 策略只选 `move=left` 和 `combat=none`；
- 从未攻击、从未举盾；
- 因子化 wrapper 本身正常（smoke test 已验证），问题是**新策略冷启动没有探索到 combat 分支**；
- 5k 步不足，且 potential reward 对“横移不挨打”也有零奖励，策略陷入不动/横移局部最优。

## 9.63 Knight reward + self-play（2026-11-05）

实现：

- bridge 新增 `SP_REWARD_MODE=knight`：
  - 命中 +0.3
  - 自身受伤 -0.2
  - 击杀 `+3 - step/maxSteps`
  - 死亡 `-(3 - step/maxSteps)`
  - 每步 `-1/maxSteps`
  - 盾挡成功 +0.02
- 新增 A/B 双模型 self-play：
  - `FactorizedRoleEnv` 同时返回 obsA/obsB、rewardA/rewardB；
  - 交替训练 P0（A）和 P1（B），每轮 512 步，对手为冻结 checkpoint；
  - PPO + factorized `[6,3,2]`，2 arena。

结果（4 轮，P0/P1 各 2048 步）：

```text
eval P0 vs frozen P1, 10 seeds:
wins 0/10
dealt 0.00
taken 0.00
steps 240
```

动作分布：

```text
combat: none 720 / attack 0 / shield 0
move:   forward 720
```

reward audit：

```text
脚本 A action=sprint_attack vs passive
命中步 +0.25
空挥步 -0.05
```

所以 Knight reward 接线正确，但 2k 步 self-play 仍没有探索到攻击：
- 不是一个“reward 符号错误”；
- 是冷启动 + 训练量不足；
- Knight Battle 的 MA-POCA/self-play 很可能训练了远多于 2k 步，且其场景/动作空间更小。

## 9.64 attack bootstrap：MaskablePPO 强制 combat=attack（2026-11-05）

实现：

- `ForcedAttackEnv` 提供 flattened action mask（11 维）；
- 前 1024 个 env step：
  - `combat=none` 非法
  - `combat=shield` 非法
  - 只允许 `combat=attack`
- `MaskablePPO`，保证 logprob 与实际动作一致；
- Knight reward + tuned B，2 arena，5k 步。

结果（mask 放开后评估）：

| 对手 | 胜率 | dealt | taken | combat(none/attack/shield) |
|---|---:|---:|---:|---|
| full20 | 0/10 | 0.00 | 18.00 | 399/9/0 |
| full15 | 0/5 | 0.00 | 18.00 | 211/0/0 |
| full10 | 0/5 | 1.20 | 18.20 | 205/10/0 |
| passive20 | 0/5 | 3.60 | 0 | 1193/7/0 |

- 强制阶段 reward 能到 2–3（有命中）；
- mask 放开后策略又退回 `combat=none`；
- 1024 步强制不足以让 attack 成为稳定策略；
- 仅“强制选攻击”不够，还需要更长 bootstrap 或攻击先验/教师。

## 9.65 分阶段攻击 mask（2026-11-05）

实现：

```text
阶段1 0–2000：近距离只允许 attack；远距离只允许 move/none
阶段2 2000–4000：近距离允许 attack/shield，禁止 none
阶段3 4000+：全部放开
```

MaskablePPO + Knight reward + tuned B，6k 步。

结果：

| 对手 | 胜率 | dealt | taken | combat(none/attack/shield) | moves |
|---|---:|---:|---:|---|---|
| full20 | 0/10 | 4.14 | 18.00 | 0/544/0 | right 542 |
| full15 | 0/5 | 3.18 | 18.00 | 0/259/0 | right 259 |
| full10 | 0/5 | 3.88 | 18.00 | 0/274/0 | right 273 |
| passive20 | 0/5 | 0.00 | 0 | 0/1200/0 | right 1200 |

结论：

- 分阶段 mask **成功让策略稳定选择 attack**；
- 但移动坍缩为一直向右，既没有接近也没有 aim/距离控制；
- 攻击次数很多但命中/伤害很低（full20 4.14，passive 0）；
- 现在瓶颈从 combat 分支转移到 **movement/positioning**。

## 9.66 BC/DAgger 解决 full20（2026-11-05）

### 教师基准

`teacher40`（kite 规则，40 维 bridge obs）对 tuned full20：

```text
10/10
dealt 18.0
taken 3.6
steps 29.9
attack 14% / shield 86%
```

### BC

- 教师数据：30 局 full20 + 10 局 full15 + 10 局 full10；
- PPO-shaped MLP，多分类 CE；
- 验证集准确率 98.8%；
- full20 独立 10 种子：**5/10**，dealt 12.33 / taken 12.0。

### DAgger

- 第 1 轮：BC 策略跑 15 局，教师给访问状态打标签，重训；
  - full20：0/10，dealt 4.2 / taken 15.3（退化）
- 第 2 轮：继续聚合 15 局，重训；
  - full20：**10/10**，dealt 19.2 / taken 11.4，steps 161.7
  - full15：5/5
  - full10：5/5

held-out 179900–179909：

```text
full20 10/10
dealt 19.3
taken 12.7
steps 156.3
```

### 结论

- BC 单独有分布漂移：训练准确率高但 full20 只有 5/10；
- DAgger 第 2 轮修正后达到 **20/20 独立种子**（10 评估 + 10 held-out）；
- 这是当前第一个在 tuned full20 上稳定全胜的策略；
- 仍是规则教师的模仿策略，不是纯 PPO 从零学会；
- 模型备份：`rl/artifacts/bc-selfplay/full20-dagger-policy.zip`（gitignore，需单独保留）。

## 9.67 hard B 验证 + PPO 微调（2026-11-05）

原始 hard B：

```text
reaction 0ms
attack cooldown 0ms
aim noise 0
sprint true
```

DAgger 策略：

| 对手 | 胜率 | dealt | taken | steps |
|---|---:|---:|---:|---:|
| full20 | 10/10 | 18.1 | 11.43 | 24.6 |
| full15 | 5/5 | 12.6 | 8.96 | 19.6 |
| full10 | 5/5 | 6.8 | 6.56 | 14.0 |

teacher 同样 10/10、5/5、5/5。

PPO 微调（从 DAgger 初始化，5e-5，2k 步，Knight reward）：

| 对手 | 胜率 | dealt | taken | steps |
|---|---:|---:|---:|---:|
| full20 | 10/10 | 19.15 | 16.71 | 138.5 |
| full15 | 5/5 | 14.4 | 12.24 | 104.8 |
| full10 | 5/5 | 9.4 | 8.8 | 71.4 |

结论：

- DAgger 策略对原始 hard B 仍 10/10，跨 full15/full10 也全胜；
- PPO 微调没有提升，反而 taken 和 steps 明显变差；
- 保留 DAgger 作为当前最佳策略，不做 PPO 部署；
- 模型备份：`rl/artifacts/bc-selfplay/full20-dagger-policy.zip`。

## 9.68 DAgger 初始化后的 PPO self-play（2026-11-05）

A/B 都从 DAgger 初始化：

- raw 9 头动作；
- 交替 PPO，每边 2×512 步；
- Knight reward；
- self-play（对手是冻结的另一边）。

self-play 互测：

```text
P0 vs P1: 1/10, dealt 5.4, taken 13.2
P1 vs P0: 7/10, dealt 15.2, taken 12.0
```

说明 side/policy 不对称，self-play 没有形成对称强策略。

对脚本 B：

| 模型 | 对手 | 胜率 | dealt | taken | steps |
|---|---|---|---:|---:|---:|
| P0 | tuned full20 | 10/10 | 18.4 | 5.4 | 30.2 |
| P1 | tuned full20 | 10/10 | 18.2 | 7.2 | 29.0 |
| P0 | hard full20 | 10/10 | 18.26 | 12.47 | 26.1 |
| P1 | hard full20 | 10/10 | 17.8 | 13.39 | 25.8 |

对照：

```text
DAgger hard full20: 10/10, 18.1/11.43, 24.6
```

结论：

- self-play 没有突破 DAgger 上限；
- tuned B 上 P0 taken 5.4 是特定对手收益，hard B 上退化到 12.47；
- 交替 self-play 出现明显不对称/漂移；
- 当前最佳仍是 DAgger 模型。

## 9.69 from-scratch raw self-play（2026-11-05）

- A/B 都随机初始化；
- raw 9 头动作；
- Knight reward；
- 交替 PPO，每边 4×512=2048 步；
- 不用 DAgger、不用脚本 B。

结果（P0 vs P1，10 种子）：

```text
胜率     1/10
dealt    4.50
taken    2.10
steps    238.3
```

动作分布（heads: forward/strafe/yaw/pitch/attack/shield/jump/sprint/use）：

```text
2383 / 2357 / 5394 / 0 / 2383 / 434 / 2383 / 125 / 0
```

- 动作分散，没有形成有效攻击/防守；
- 大量超时；
- 2048 步/边远不足以从零学会 raw 9 头 PvP；
- Knight Battle 的 MA-POCA self-play 很可能训练了远多于 2k 步，且场景/动作更小。

## 9.70 from-scratch raw self-play 5k/边（2026-11-05）

同一配置，训练量从 2048 提到 5120 步/边（10 轮 × 512）。

结果（P0 vs P1，10 种子）：

| 训练量/边 | 胜率 | dealt | taken | steps |
|---|---:|---:|---:|---:|
| 2048 | 1/10 | 4.50 | 2.10 | 238.3 |
| 5120 | **2/10** | **7.05** | 1.18 | 222.7 |

动作分布（5120 步后）：

```text
forward 2227 / strafe 4085 / yaw 3225 / pitch 0
attack 1787 / shield 1922 / jump 2226 / sprint 611 / use 2102
```

结论：

- 5k 比 2k 有改善：dealt 4.5 → 7.05，胜局 1→2；
- 但仍以超时为主（222 步），没有形成有效终结；
- 5k/边仍远不足以学会 raw 9 头 PvP；
- 若继续 from-scratch，需要至少数万步/边，当前实时 MC 成本很高；
- DAgger 仍是唯一稳定 full20 策略。

## 9.71 多 arena 并行擂台采集（2026-11-05）

新增：

- `tools/start-arena-pool.mjs`：启动 N 个 arena bridge；
- `rl/src/mc_rl/tournament.py`：并行擂台 + winner-stays 轮换；
- `rl/src/mc_rl/run_tournament.py`：CLI 采集；
- `docs/ARENA_POOL.zh-CN.md`：运行说明。

实测：

| arena | bots | steps/s |
|---:|---:|---:|
| 1 | 2 | ~16 |
| 3 | 6 | 27.5 |
| 4 | 8 | 32–35 |

3000 步 / 4 arena：32.1 steps/s、30 matches、0 errors、0 bot timeouts。

数据同时保存 A/B 的：

```text
obs, action, reward, done, policy name
```

局限：

- 只验证 arena 0–3；
- 2 bots/arena；
- 未实现 bot 超时自动重连；
- 数据尚未接入训练。

## 10. 已知限制

- 当前 5/5 只覆盖 skeleton 的 5 个固定种子；
- zombie/cow/玩家尚未用同一配方重训并验证；
- 170 维统一 policy 还未完成；
- 旧 92 维 zombie 20/20、skeleton 84/100 仍是最强的统计结果，但和 typed 170 不是同一模型；
- 规则教师 97/100 是上界参考，不是最终交付。

## 11. 下一步

1. 把同一 RNN BC→PPO 配方复制到 zombie；
2. 再复制到 cow（被动目标，验证接近/攻击）；
3. PvP 用 92 维 DAgger 的教师数据，迁移到 170；
4. mob/PvP 都正向后再做共享 trunk、条件头；
5. 评估矩阵固定：僵尸、骷髅、cow、玩家。
