# 16 Arena 并行 + Recurrent PPO 目标架构

## 1. 先给结论

当前单 MC server：

```text
1 arena / 2 bots    ~16 steps/s
3 arena / 6 bots    27.5 steps/s
4 arena / 8 bots    32–35 steps/s
8 arena / 16 bots   已过载
```

因此 **16 arena / 32 bots 不能靠单 server 直接扩展**。

要支持 16 arena，推荐：

```text
4 个 MC server 分片
每个 shard 4 arena / 8 bots
中央 Python RPPO trainer
```

或资源更紧时：

```text
8 个 shard × 2 arena
```

## 2. 目标架构

```text
Shard 0: MC server 0  (25568/25577)  arena 0..3  → bridges 8899..8902
Shard 1: MC server 1  (25578/25587)  arena 4..7  → bridges 8903..8906
Shard 2: MC server 2  (25588/25597)  arena 8..11 → bridges 8907..8910
Shard 3: MC server 3  (25598/25607)  arena 12..15→ bridges 8911..8914
                         │
                         ▼
                ArenaWorker / VecEnv (16 arenas)
                         │
                 轨迹 + LSTM state + episode_start
                         ▼
                Central RPPO trainer (GPU/CPU)
                         │
                   broadcast weights
```

每个 arena 2 bots，总计 32 bots。

## 3. RPPO 的关键约束

### 3.1 按 arena 维护 LSTM state

每个 arena 是独立 episode：

```text
obsA/B
actionA/B
rewardA/B
done/truncated
episode_start
policy_version
```

RPPO 的 hidden state 必须按 arena 保存，episode reset 时清零。  
不能把 16 个 arena 的时间步随意 flatten 成一个序列。

### 3.2 按 rollout 固定策略

一次 rollout 内：

```text
policy version 固定
对手固定
arena 不轮换 policy
```

PPO 的 ratio 依赖 on-policy 数据。  
winner-stays/challenger 轮换只能在 rollout 之间发生。

### 3.3 两条 policy 不能混 batch

A/B 是不同策略：

```text
A 的 transition 只对应 π_A
B 的 transition 只对应 π_B
```

两种做法：

1. **共享策略 + side token**（推荐，接近 MA-POCA）
2. A/B 两个模型，各自 PPO 更新，交替同步

不要把一个 PPO batch 同时更新两个独立策略。

### 3.4 RPPO 更新成本

之前实测：

```text
2 arena 环境：15.5 step/s
RecurrentPPO 512 步：242s，4.2 fps
2048 步 / 1 epoch：7.35 fps
```

collector 不是瓶颈；**recurrent update** 是瓶颈。

16 arena 的采样会更宽，但不能把 `n_steps` 无限拉长：

```text
n_steps 256–512 / arena
BPTT 64–128
batch 以 sequence 为单位
```

否则 BPTT 显存/时间会爆炸。

## 4. 推荐训练循环

```text
for iteration:
  1. broadcast current weights
  2. 16 arenas × 256 steps = 4096 transitions
  3. 按 arena 组 sequence，保留 episode_start/done
  4. 共享策略：A/B 都进同一 PPO buffer（带 side token）
     或两个模型：分别更新
  5. PPO update（GPU，sequence minibatch）
  6. 评估 / 更新 league / 轮换 challenger
```

## 5. 16 arena 资源估计

```text
4 × MC server：每个约 1.5–2GB RAM
32 × mineflayer bots：CPU 很重
Python trainer：1 GPU 或强 CPU
```

风险不在显存，而在：

```text
Java server tick
32 个 bot 客户端
Mineflayer 实体/物理处理
loopback 网络
```

## 6. 和 IsaacSim 的区别

IsaacSim：

```text
GPU 并行物理
无真实网络 bot
上千 env 可同进程
```

MC：

```text
真实 Java server tick
每个 bot 是独立客户端
网络 + 实体同步
2 tick/step
```

所以不能按 IsaacSim 的 `num_envs=4000` 类比 MC。  
MC 更接近**分布式实时系统**，不是 GPU 向量化环境。

## 7. 三条路线

### 路线 A：多 server 分片（最现实）

```text
4 shard × 4 arena
中央 RPPO
```

优点：保留真实 MC。  
缺点：32 bots 成本高，运维复杂。

### 路线 B：server-side fake player / mod

用 Fabric/Carpet 类 fake player 在服务端控制 bot，减少 32 个 mineflayer 客户端。  
优点：单 server 可承载更多 arena。  
缺点：需要写 mod，工作量大。

### 路线 C：轻量 sim + MC 验证

```text
自建 headless combat sim / GPU sim
用 MC 做最终验证和 sim-to-real
```

优点：能真正接近 IsaacSim 的并行规模。  
缺点：sim-to-real gap。

## 8. 建议的落地顺序

1. 先把 **4 arena / 8 bots** 的 RPPO 训练循环跑通；
2. 再做 **2 shard × 4 arena**（8 arena）验证分布式；
3. 最后扩到 **4 shard × 4 arena**（16 arena）；
4. 若瓶颈是 bot 客户端，再考虑 fake player / mod；
5. 若瓶颈是 MC tick，转路线 C。

## 9. 双策略 RPPO（16 arena 长训结果）

关键修复：raw 9 头 RPPO 的 yaw/pitch 不再由策略负责，改由自动瞄准覆盖；策略仍控制移动/攻击/盾/跳跃/冲刺。否则从零训练会出现 `pitch=0` 永远打不中。

16 arena / 4 shard / 32 bots：

```text
10 轮 × 512 步
A/B 各 10,240 步
```

评估：

```text
8 seeds: 7/8, dealt 16.35, taken 15.75, 35.0 steps
held-out 20 seeds (183100-183119):
18/20, dealt 16.9, taken 14.17, 32.8 steps
```

这是从零 RPPO self-play 第一次形成有效战斗。

### 对称性检查

| 方向 | 胜率 | dealt | taken | steps |
|---|---:|---:|---:|---:|
| P0 vs P1 | 18/20 | 15.13 | 13.94 | 35.1 |
| P1 vs P0 | 10/20 | 16.86 | 14.56 | 34.0 |

结论：存在明显侧别/策略不对称，P1 侧较弱；不能把 P0 的 18/20 当作双方对称能力。

## 4/16 arena 早期验证

`multiarena_selfplay.py` + `train_dual_rppo.py`：

- A/B 各一个 RPPO；
- 每边 16 个 env 可扩展（本次 4）；
- 交替训练，对手为冻结的另一边；
- LSTM state 按 env 维护，episode reset 清空。

16 arena 结果（1 轮，A/B 各 1024 步）：

```text
eval P0 vs P1, 8 seeds:
wins 0/8
dealt 0.00
taken 0.00
steps 240
```

接口、16 路 LSTM state、4 shard 均通过；仍是冷启动无终结。

4 arena 结果：

```text
A/B 各 2 轮 × 512 步 = 1024 步
eval P0 vs P1, 8 seeds:
wins 0/8
dealt 10.99
taken 0
steps 240
```

结论：

- 双策略/双 LSTM 的接口已跑通；
- 但仍是从零随机初始化，1024 步不足以学会终结；
- 下一步应把双策略扩展到 16 arena，并配合 DAgger 先验/更长训练。

## 10. 共享策略 + side token（20k 结果）

### zero-sum 复测

把 A/B transition 的 reward 改成：

```text
A: rA - rB
B: rB - rA
```

20,480 步，32 虚拟 env：

```text
93.16 steps/s
eval 10 局：A 0 胜 / B 0 胜 / 10 draw
ep_len 85.6
```

zero-sum 去掉了协作激励，但**镜像共享策略仍然收敛到平局**。

### 早期协作奖励结果


实现：

- 一个 RPPO 同时控制 A/B；
- observation 追加 side token（A=1，B=0）；
- 32 路 virtual env（16 arena ×2 side）；
- 20,480 步，82.8 steps/s。

结果：

```text
self-play eval:
episodes 10
A wins   0
B wins   0
draws    10
ep_len   192.8
```

原因：

- A/B 的 transition 都进入同一 PPO，奖励按各自 side 返回；
- 策略可以同时最大化 A/B 收益，于是学会“不打架/拖延”的均衡；
- 共享策略需要 **zero-sum reward**（A 的 reward = rA - rB，B 的 reward = rB - rA），否则不是对抗目标。

## 11. 双 RPPO 跨策略评估

| 对局 | 胜率 | dealt | taken | steps |
|---|---:|---:|---:|---:|
| P0 vs DAgger | 0/10 | 8.71 | 17.86 | 43.7 |
| P1 vs DAgger | 3/10 | 8.79 | 16.80 | 32.6 |
| P0 vs teacher | 10/10 | 16.46 | 12.60 | 32.2 |
| P1 vs teacher | 8/10 | 17.33 | 14.40 | 35.1 |

结论：

- 双 RPPO 能赢规则教师，但**输给 DAgger**；
- 说明它主要在 self-play/teacher 分布内强，跨策略泛化不足；
- DAgger 仍是当前最强基准；
- 下一步应把 DAgger 作为 league anchor，而不是只让 P0/P1 互打。

## 12. League 门控

规则：

```text
DAgger = anchor
候选先过 DAgger 20 种子（≥60%）
再过 hard B 20 种子（≥60%）
```

结果：

| 候选 | 对 DAgger | 对 hard B | 结论 |
|---|---:|---:|---|
| P0 | 4/20 | 未测 | 拒绝 |
| P1 | 16/20 | 15/20 | 接受为 challenger |

P1 hard B 细节：dealt 18.30 / taken 16.88 / 27.8 步。  
DAgger anchor 仍是 hard B 20/20、taken 11.43；因此 **DAgger 继续做 anchor，P1 只进 league 挑战者池**。

## 13. P1 vs DAgger 继续训练（失败）

配置：

```text
起点 P1
对手固定 DAgger
16 arena
20,480 步
75.95s / 269.65 steps/s
```

门控：

```text
candidate vs DAgger:
wins 0/20
dealt 0.0
taken 0.0
steps 240
passed false
```

结论：固定 DAgger 继续训练导致候选坍缩为不交战，门控拒绝。  
P1 仍是已接受的 challenger；新候选不得替换。

## 14. 混合对手池（DAgger/P0/P1/teacher）

配置：

```text
起点 P1
16 arena
episode 级采样对手
20,480 步
161.97 steps/s
```

门控：

```text
vs DAgger: 5/20
dealt 9.15
taken 16.28
steps 36.4
passed false
```

结论：混合池避免了 0 伤害坍缩，但仍明显弱于 DAgger，门控拒绝。  
P1 仍是 accepted challenger，DAgger 仍是 anchor。

## 15. 奖励 shaping + 冻结前半层（失败）

配置：

```text
起点 P1
混合对手池
Knight + 0.5*damage + 0.1*closing - 0.005
冻结除 action_net/value_net 外的参数
20,480 步
161.43 steps/s
```

门控：

```text
vs DAgger: 0/20
dealt 0.0
taken 0.0
steps 240
passed false
```

结论：冻结特征 + 局部奖励 shaping 仍坍缩为不交战。  
不能靠“冻结 + 奖励”救回 P1；需要换训练目标/架构，或直接用 league 数据做离线学习。

## 16. 当前已具备

Phase 1–3 已实测：

| arena | shard | bots | RPPO 采样/更新 |
|---:|---:|---:|---|
| 4 | 1 | 8 | 1024 步通过 |
| 8 | 2 | 16 | 1024 步通过 |
| **16** | **4** | **32** | **1024 步通过，90.7 steps/s** |

16 arena 实测：

```text
4 server shard
32 bots
0 timeout
RPPO 16 路采集 + 更新
1024 steps / 11.29s = 90.7 steps/s
```

复现：

```bash
# 先停掉全部 server
node tools/setup-shards.mjs
# 然后分别启动 4 个 server 与 4 个 arena pool
```

注意：当前 `train_multiarena_rppo` 仍是 **A 策略 + 脚本 B** 的 16 路 RPPO，尚未接入 A/B 双策略 self-play。


- 4 arena 采集器：`tools/start-arena-pool.mjs`、`tournament.py`；
- 数据格式：`obsA/B, actA/B, rewA/B, done, policy`；
- 实测 32.1 steps/s；
- 未实现 16 arena 分片、中央 RPPO trainer、自动重连。


## 17. 从零长训 20k：knight vs knight_attack（2026-11-06）

每轮指标已写入：

```text
rl/runs/selfplay-long/knight/metrics.json
rl/runs/selfplay-long/knight_attack/metrics.json
```

### knight

- 20k 后 P0 侧 8/8，dealt 18.75 / taken 0.32；
- P1 侧 9/20，19.18 / 19.19；
- 对 DAgger 0/20，单边压制，不能进 league。

### knight_attack

shaping：`+0.5*damage +0.1*closing -0.005`。

- 20k P0 侧 7/8，dealt 19.74 / taken 10.03；
- P1 侧 14/20，19.31 / 18.42；
- **对 DAgger 20/20**，19.79 / 15.78；
- **对 hard B 15/20**，18.18 / 15.98。

P1 = `rl/artifacts/dual-rppo/p1-knight-attack-20k.zip`。

### 结论

- reward shaping 明显优于纯 Knight；
- 但 20k 仍不是完全对称：P0 侧更强；
- DAgger 仍是 anchor：hard B 20/20、taken 11.43，优于新 P1 的 15/20、taken 15.98。


## 18. 续训到 40k（未提升）

从 20k `knight_attack` 的 pA/pB 继续 20 轮：

```text
pA/pB 各 40,960 步
1184.61s
```

指标：

- P1 reward 约 6.0–6.4 平台；
- P0 reward 从 ~6.4 降到 ~5.28；
- 最终 P0 vs P1 4/8；
- P1 反向 10/20（20k 时为 14/20）。

结论：40k 没有继续提升，反而略退化。  
40k 对 DAgger 门控为 **0/20**（6.82/19.02/180.8），也失败。

保留 `p1-knight-attack-20k.zip` 作为最佳 P1；20k 是当前最优点。

续训 metrics：

```text
rl/runs/selfplay-long/continued/knight_attack/metrics.json
```

已同时记录 pA/pB 两侧 `ep_rew_mean` / `ep_len_mean`。


## 19. Kite reward 与 kite 对手（2026-11-06）

已补：

- `KiteTeacherOpp`：受伤/对手挥刀时后退举盾，保持 2.2–3.4 格；
- `kite` reward：
  ```text
  +0.3 * damage
  -0.8 * taken
  +0.1  * opponent_miss
  +0.03 * keep_distance(2.2–5.0)
  -0.045 * too_close(<1.5)
  -0.005 / step
  ```

从零 16 arena 双策略到 round 6 的观察：

```text
pA_ep_rew ≈ +3.4 ~ +8.5
pB_ep_rew ≈ -10 ~ -12
eval: 0/8, dealt 0, taken 18.8
```

结论：kite shaping 在交替双策略里加剧了 reward 不对称；不能直接用于当前 dual self-play。  
KiteTeacherOpp 已进入 mixed opponent pool，下一步应固定教师/用 DAgger 数据，而不是从零双策略直接上 kite reward。


## 20. 方案 A：单策略 + 固定对手池（突破）

配置：

```text
起点 P1
对手池: DAgger / P0 / P1 / Teacher / KiteTeacher
objective: 3*win - 3*loss + 0.2*dealt - 0.2*taken - 0.005
16 arena
```

结果：

| 测试 | 胜率 | dealt | taken | steps |
|---|---:|---:|---:|---:|
| DAgger 20 种子 | 19/20 | 19.71 | 8.65 | 77.2 |
| hard B 20 种子 | 20/20 | 19.20 | 0.90 | 49.2 |
| hard B held-out 20 | 20/20 | 19.24 | 1.15 | 52.0 |
| DAgger held-out 20 | 19/20 | 19.43 | 10.73 | 75.7 |
| 实服 live 5 | 5/5 | 19.42 | 1.10 | 45.0 |

模型：

```text
rl/artifacts/dual-rppo/p1-fixedpool-20k.zip
```

这是目前最强 PvP 结果，已超过 DAgger 的 hard B 表现（DAgger taken 11.43）。

训练曲线：

```text
rl/artifacts/dual-rppo/fixedpool_curve.json
rl/runs/fixed-pool-curve/curve.json
```

注意：曲线后段 ep_rew 下降，说明固定池训练 20k 后也开始过训练；应早停/换池。


## 21. P1 → mob 92→40 诊断（2026-11-06）

新增 `rl/src/mc_rl/combat40_adapter.py`，把 92 维 combat obs 映射到 P1 的 40 维。

P1 实跑结果：

| 对手 | 胜率 | 备注 |
|---|---:|---|
| skeleton | 3/5 | 两局 100 步未终结，一局 targetHP5 |
| zombie | 2/3 | 一局 100 步 targetHP11 |
| creeper | 3/3 | 两局自身低血 |

结论：

- 92→40 适配器能让 P1 打 mob，但不是稳定方案；
- 适配器丢失 target type、creeper fuse、投射物等关键字段；
- 只能作为诊断，不应作为最终整合架构；
- mob 侧已有原生 92 维 RNN 策略，动作空间同为 9 头，适合做统一 92 维的起点。


## 22. 统一 92 维训练（第一版）

实现：

- `PvP92Env`: 40→92 + autoaim
- mob: native 92
- 8 PvP + 1 mob
- `SubprocVecEnv`，9 env

训练：

```text
8,640 步
392.36s
22.02 steps/s
```

评估：

```text
mob skeleton: 4/5
PvP vs scripted: 0/5
```

结论：92 维管线跑通，但 **mob 主导，PvP 没学起来**。  
下一步不是继续 joint PPO，而是先做 **P1→92 蒸馏**，再按域采样/加权。


## 23. P1 40→92 蒸馏（成功）

用 P1 40 维在 PvP 采 40 局（32 胜、2,733 步），映射到 92 维，BC 到 mob 92 维 RNN。

BC：

```text
loss 52.69 → 1.14（30 epochs）
```

评估：

| 测试 | 结果 |
|---|---:|
| PvP vs scripted B | 10/10，18.83 / 5.30 / 47.9 |
| PvP vs hard B | 20/20，19.06 / 2.12 / 52.3 |
| mob skeleton | 1/5 |
| mob zombie | 5/5 |
| mob creeper | 5/5 |

结论：**92 维 PvP 蒸馏成功**，但 skeleton retention 退化。下一步先 PvP PPO 微调，再做 mob/PvP 联合课程，保护 skeleton。


## 24. 92 维联合课程 + skeleton 保留（结果）

流程：

```text
p1-92-bc
→ PvP PPO 5,120 步
→ PvP hard B 20/20（19.36/0.07/52.0）
→ 1 PvP + skeleton 联合 9,280 步
→ joint PvP hard B 20/20（19.26/0.60/53.0）
→ skeleton-only 保留 11,328 步
```

最终 retention：

| 域 | 结果 |
|---|---:|
| PvP hard B | 20/20，19.54 / 1.78 / 51.6 |
| skeleton | 1/6 |
| zombie | 5/6 |
| creeper | 6/6 |

结论：

- 92 维 **PvP 已稳定过 hard B**；
- skeleton 始终无法保留；
- 单纯联合采样 / skeleton 单独微调都不够，属于单共享策略的域冲突；
- 下一步应做 **domain-specific head / 两 head 共享 trunk**，或大幅提高 skeleton replay + 梯度平衡，而不是继续同一 head 混训。


## 25. 170 维双域（当前可用方案）

P1 40→170 蒸馏（92→92 数据 + type_vector("player")），BC loss 21.46→1.47：

```text
PvP 170 vs scripted: 10/10
PvP 170 vs hard B:   20/20, 19.18/2.04, 49.0
```

170 维 mob 模型 `typed-rnn-bc`：

```text
skeleton 5/5
zombie   5/5
```

Domain router：

```text
targetOther(player) → P1-170
其他 target type    → typed-rnn-bc
```

整合评估：

| 域 | 结果 |
|---|---:|
| PvP hard B | 20/20，19.33 / 1.73 / 50.0 |
| skeleton | 4/5 |
| zombie | 5/5 |
| creeper | 5/5 |

结论：**170 维双模型路由已经可用**；尚未做成单共享网络，但接口、类型编码、评估矩阵全部打通。下一步若要坚持单模型，需共享 trunk + 两 head。


## 26. 单共享 170 维 / 单 head 对照（2026-11-07）

配置：

```text
170 维 typed
4 PvP + 1 skeleton
single action head
init p1-170-bc
4,160 步
```

结果：

```text
PvP scripted: 10/10, 19.28 / 3.70 / 52.5
skeleton:     0/5
zombie:       0/5
creeper:      5/5
```

结论：加入 type observation 后，单 head 仍然保不住 skeleton/zombie。  
这是动作头/表示冲突，不是缺少类型位；下一步不要再做单 head 混合，改共享 trunk + 分域 head。
