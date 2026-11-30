# NvN MARL / League 突破与复现文档：CTDE-Tactical-v1（2026-11-26）

> **摘要**：通过系统排查并修复 7 个底层环境/观测/算法根因（世界坐标泄漏、视角不对称、6-tick 步长失真、RCON 短连接瓶颈、长跑状态泄漏、脚本墙上时钟冷却与持盾前摇重置、前向 KL 锁死战术头），我们在 **无硬编码角色、无 `a2_adapter`、对称奖励与同权重起点** 的 4 路并行 Independent CTDE + 统一 EMA-PFSP + 双门控训练中，首次实现了**全面碾压 BC 锚点与 held-out 对手**以及**真实的双角色自涌现**。

---

## 1. 根因修复清单（全部在源码与实服定位验证）

| # | 问题现象 | 真实代码根因 | 修复方案 |
|---|---|---|---|
| 1 | 极端出生侧偏差（`-x` 7/0/3 vs `+x` 0/9/1） | `multi_entity.py` 直接喂入世界坐标 `localX / z / dx / dz / vx / vz / self_yaw`；`nvn-bridge.mjs` 的 `entityFocusInfo()` 与 `recentDealt` 硬编码了 `A1` 与 A 队 | 新增 `ego_centric=True`（按 `self_yaw` 旋转到自我中心 `(forward, right)`，用 `(wallDist, radialDist, timeLeft)` 替换绝对坐标）；抽出纯函数 `entityFocusStats()` 实现 A1/A2/B1/B2 视角完全对称 |
| 2 | MARL/League 退化且控制节奏错乱 | `nvn-bridge.mjs` 为统计 `dealtByBot` 在每个 bot 动作后插了 `waitTicks(1)`，把 2v2 从 2-tick 同步步长拖成 6-tick 串行回合；且 `r2 = team_r - r1` 把未归因伤害免费送给 A2 | 移除循环内 `waitTicks(1)`，恢复 2-tick 同步步长；抽出纯函数 `attributeDamage()` 做零延迟、无跨队泄漏归因；用 `symmetric_agent_rewards()` 实现严格对称分账 + 超时平局惩罚 |
| 3 | 第 8 局后断崖连败 / 长跑卡死 / 极慢吞吐 | `rcon.mjs` 每次命令新建 TCP + 120ms quiet 窗；每次 `reset()` 重建场地；`clearControls()` 漏关盾牌；`self` 位置读客户端漂移缓存；掉线只打 stderr 且被丢进 `DEVNULL` | 新增序列化长连接 `RconClient`（`quietMs=12ms`，适配原版 1.21.6 RCON）；`setupArena()` 仅首启执行；`clearControls()` 补 `deactivateItem()`；`self` 优先读 `posCache`；断线立刻报错；`checkTimeoutInterval=120s` |
| 4 | 冷启动 Critic 毒害 Actor + 伪循环 PPO | 43.5 万参数随机 Critic 用 `lr=1e-5` 仅训 64 步；单步随机打乱样本喂入过时 `(h, c)` 且无熵奖励；对手从不更新或无门控覆盖 | 新增 Critic 独立学习率（`3e-4`）+ 前 4 轮冻结 Actor 预热；改为不跨局/不跨环境的连续切片 BPTT（`sequence_chunks` / `build_multi_env_chunks` + `unroll_chunk`）+ 熵奖励 + 4 路并行分片集群 |
| 5 | 铁甲 0/10 失衡 | `applyLoadout()` 写死 A 队永远 `'default'` 无甲，只给 B 队穿铁甲 | 抽出 `resolveGear()` 支持 `aGear` / `bGear` 独立对称配装 |
| 6 | 单服（84%）vs 4 服（54%）脚本难度漂移 | `scriptedAct()` 用墙上时间 `Date.now() - lastAttackAt < 1050ms`，快服被限速到 10 步/刀，4 服并发恢复满速 7 步/刀 | 抽出 `scriptedCooldownTicks()`，改用纯虚拟 tick 冷却（`standard=20 ticks`, `aggressive=14 ticks`），彻底负载无关 |
| 7 | RL 被锁死在 55% 天花板、学不会盾/走位 | `ego-bc` 把非教师动作头（`strafe / shield / jump / sprint`）训塌缩到 `p≈0`；全头 `KL(π_BC \|\| π_θ)` 封死探索；且 `nvn-bridge.mjs` 每步重发 `activateItem(true)` 不断重置 5-tick 持盾前摇 | `nvn-bridge.mjs` 跟踪 `shieldRaised` 保持持盾状态；`train_mappo_independent.py` 新增 `--unlock-tactical-heads`（软化 4 个战术头至 ~25% 探索并对其解除 KL，仅对 `target/forward/attack/use` 保留选择性 KL）+ 统一 EMA-PFSP 池 + 双门控晋级 |

---

## 2. 实验演进与 50 种子最终对比（全部 `--random-sides`，0 平局）

### 镜像对称性验证（消除 Side Bias）

| 模型 | A 在 `-x`（10 局） | A 在 `+x`（10 局） | 结论 |
|---|---:|---:|---|
| 修复前 B1 | `7W / 0L / 3D` | `0W / 9L / 1D` | 严重世界坐标过拟合 |
| 修复后 `ego-bc` | **`4W / 6L / 0D`**（36.8 步） | **`5W / 5L / 0D`**（36.9 步） | **完全对称、0 平局** |

### 核心 50 种子基准矩阵（400 局全 `--random-sides`，虚拟 tick 基准）

| 评估场景（50 独立种子，seed 范围） | `ego-bc` 锚点 | 锁战术头 `CTDE-20k` | **解放战术头 `CTDE-Tactical-v1`** | 净提升 |
|---|---:|---:|---:|---|
| 2v2 vs `standard`（995000–995049） | `35/50`（70%） | `27/50`（54%） | **`44W/6L/0D`（88.0%）**<br>均步 38.8，伤 `39.06 / 29.88` | **+18% vs BC / +34% vs 锁头** |
| 2v2 vs `ego-bc` 锚点（995000–995049） | 50%（镜像） | `29/50`（58%） | **`39W/11L/0D`（78.0%）**<br>均步 34.3，伤 `39.02 / 31.54` | **+28% 稳压 BC 锚点** |
| 2v2 vs **held-out `aggressive`**（996000–996049） | `15/50`（30%） | `23/50`（46%） | **`37W/13L/0D`（74.0%）**<br>均步 36.3，伤 `38.34 / 32.56` | **+44% vs 同基准锚点** |
| 2v2 vs **held-out `focus`**（997000–997049） | `50/50`（100%） | `50/50`（100%） | **`50W/0L/0D`（100.0%）**<br>均步 39.6，伤 `39.40 / 20.68` | **满分零退化** |
| 2v2 **公平铁甲** `iron vs iron`（998000–998049） | 9/10（筛查） | `39/50`（78%） | **`48W/2L/0D`（96.0%）**<br>均步 64.9，伤 `38.89 / 29.21` | **+18% vs 锁头** |
| 3v3 全 20 HP（单 learner，999000–999049） | — | `31/50`（62%） | **`37W/13L/0D`（74.0%）**<br>均步 47.7，伤 `56.44 / 50.34` | **+12% 零样本人数泛化** |

---

## 3. 无硬编码的角色自涌现（Role Emergence）

两个独立 Actor 从完全相同的 `ego-bc-anchor.pt` 初始化，训练全程使用完全对称的 `symmetric_agent_rewards()`，未做任何角色划分或 `a2_adapter`。对 500 步观测的确定性策略动作统计显示：

```text
ego-bc (anchor)   : fwd=0.822  strf=0.000  atk=0.654  shld=0.000  jmp=0.000
tactical-best A1  : fwd=0.818  strf=0.812  atk=0.656  shld=0.000  jmp=0.000  <- 侧移绕打主攻手
tactical-best A2  : fwd=0.810  strf=0.000  atk=0.614  shld=0.650  jmp=0.000  <- 举盾抗伤前排
tactical-upd40 A1 : fwd=0.812  strf=0.816  atk=0.666  shld=0.000  jmp=0.814  <- 进一步演化出跳劈暴击
tactical-upd40 A2 : fwd=0.794  strf=0.000  atk=0.614  shld=0.398  jmp=0.394  <- 盾 + 跳劈混合前排
```

配合 `update 36` 双门控全胜晋级（`standard 12/12 + anchor 12/12`），证明角色分工与高阶 Minecraft PvP 战术可以由端到端独立 MARL + League 自发涌现。

---

## 4. 冻结产物与 SHA256

目录：`artifacts/nvn-ctde-tactical-v1/`

| 文件 | SHA256 | 说明 |
|---|---|---|
| `a1.pt` | `6ce7cf1d97cc1e529b06c470eb2ff9db9be74d74799e4dd640a3a78beec85a1a` | A1 独立 Actor（侧移主攻） |
| `a2.pt` | `fc1c80cec2a55459032d8b9d86abf4e6c4356be1946518f7ffd30dc17aa8160f` | A2 独立 Actor（举盾前排） |
| `ego-bc-anchor.pt` | `2968e13933f5e120e31729a03ab0d8a45e353f004a026b19fba463d352b0a103` | 初始 ego-centric BC 锚点 |
| `gate.json` | `ff84c2298415a0e9c65628f4e47b77069ea7c03af84b1b48cab3f4b55dd9f6da` | update 36 双门控晋级记录 |
| `eval-50-summary.json` | `45b09eac6f756c6ed1026f66e4b4c6da3a91fa8de11371f03facc85472286f8a` | 400 局（8×50 种子）评估汇总 |

校验：

```bash
cd artifacts/nvn-ctde-tactical-v1 && shasum -a 256 -c SHA256SUMS
```

---

## 5. 一键复现命令

### 5.1 启动 4 路分片训练集群

```bash
python3 scripts/nvn_cluster.py --shards 4 --log-dir rl/runs/nvn-ego/cluster-logs
```

### 5.2（可选）重采 ego-centric + random-sides BC 锚点

```bash
rl/.venv/bin/python -B -m mc_rl.collect_dual_bc \
  --port 8930 --episodes 100 --random-sides --ego-centric \
  --out rl/runs/nvn-ego/dual-bc/dataset.npz

rl/.venv/bin/python -B -m mc_rl.train_dual_bc \
  --dataset rl/runs/nvn-ego/dual-bc/dataset.npz \
  --epochs 8 --lr 1e-4 --ego-centric \
  --out rl/runs/nvn-ego/dual-bc/model
```

### 5.3 4 路并行 CTDE + 解放战术头 + 统一 EMA-PFSP + 双门控训练

```bash
rl/.venv/bin/python -B -m mc_rl.train_mappo_independent \
  --init artifacts/nvn-ctde-tactical-v1/ego-bc-anchor.pt \
  --ports 8930,8931,8932,8933 \
  --ego-centric --unlock-tactical-heads --tactical-init-bias 1.0 \
  --steps 20480 --rollout 512 --epochs 4 --seq-len 16 \
  --critic-warmup-updates 4 --critic-lr 3e-4 --lr 3e-5 \
  --kl-coef 0.08 --ent-coef 0.01 --draw-penalty 2.0 \
  --unified-pfsp --scripted-min-prob 0.25 \
  --gate-every 6 --gate-episodes 12 \
  --gate-standard-min 0.70 --gate-anchor-min 0.55 \
  --pool-size 16 --save-every 10 --eval-episodes 20 \
  --out rl/runs/nvn-ego/ctde-tactical-20k
```

### 5.4 4 路并行 8 × 50 种子独立评估

```bash
rl/.venv/bin/python -B scripts/eval_ctde_suite.py \
  --a1 artifacts/nvn-ctde-tactical-v1/a1.pt \
  --a2 artifacts/nvn-ctde-tactical-v1/a2.pt \
  --anchor artifacts/nvn-ctde-tactical-v1/ego-bc-anchor.pt \
  --episodes 50 \
  --out-dir rl/runs/nvn-ego/ctde-tactical-20k/eval-50-suite
```
