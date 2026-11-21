# B1 方案复现文档（2026-11-21）

> 目标：从零复现当前最成功的 NvN 方案 **B1：v2 通用 actor + A2 独立 adapter 的 BC 冷启动**。
>
> 本文只描述已验证的流程。不要把它和“完全自涌现角色”混为一谈：B1 的 A2 仍然是一个独立 adapter，不是纯 MAPPO 自博弈产物。

---

## 1. 当前结果（复现目标）

最终权重：

```text
rl/runs/nvn-general-pointer/obs-v2/dual-bc/adapter/policy.pt
```

已验证结果：

| 配置 | 局数 | 胜率 |
|---|---:|---:|
| 2v2 standard | 50 | **45/50（90%）** |
| 3v3 standard B12 | 50 | **48/50（96%）** |
| 4v4 standard B12 | 50 | **50/50（100%）** |
| 1v2 standard B12 | 70（多 block） | **46/70（66%）** |
| 1v2 同 seed 基线对照 | 25 | 13/25 vs adapter 12/25 |

说明：

- 2v2/3v3/4v4 是 50 种子；
- 1v2 方差很大（48%–85%），必须多 seed block；
- 2v2 leather 的长评估曾 RCON 卡住，未纳入结果。

---

## 2. B1 到底是什么

```text
A1: v2 通用 actor（1v2 B12 warm-start + v2 微调）
A2: 同一 actor + zero-init A2 adapter
训练: 两个脚本教师采集 2v2 数据 -> 只训练 A2 adapter（冻结共享 actor）
```

关键点：

1. **A2 adapter 是 zero-init**，初始等价于 A1；
2. BC 只训练 adapter，不更新共享 encoder/heads；
3. A1 的 1v2 能力不会被 BC 改坏；
4. A2 学的是脚本教师的 2v2 行为；
5. 这不是端到端角色分配，而是“角色适配器冷启动”。

---

## 3. 最终产物

| 文件 | 大小 | SHA256 |
|---|---:|---|
| `rl/runs/nvn-general-pointer/1v2-b12/policy.pt` | 1.1M | `7f75a2f2776cf82441781b8403be8315dafdae5dd6c2e6a6aa1f23365d00a35b` |
| `rl/runs/nvn-general-pointer/obs-v2/1v2-ft/policy.pt` | 1.1M | `eaa589ca8967a69abe76b8cb9c2edabaf47260aada93f2e1a7789deb2b95f621` |
| `rl/runs/nvn-general-pointer/obs-v2/dual-bc/dataset.npz` | 624K | `7d89bd90766400cb518c94e28c907193ab8dd2bca1afec1f92b2b49ab6fde174` |
| `rl/runs/nvn-general-pointer/obs-v2/dual-bc/adapter/policy.pt` | 1.2M | `f358be5eb877e7e79c75f1492c79323c9fe21412991bb6b3e1a1380303556a45` |

> `rl/runs/` 在 gitignore 中。复现前必须先备份/恢复这些文件，或按第 5 节重新生成。

---

## 4. 快速复现（已有 v2 base）

这是最短路径，依赖：

- v2 base checkpoint：`rl/runs/nvn-general-pointer/obs-v2/1v2-ft/policy.pt`
- 或重新按第 5 节生成。

### 4.1 启动环境

```bash
cd /Users/sharedcare/Projects/mc-companion

# Minecraft 1.21.6 server（本地训练服）
MC_RL_SERVER_DIR=.server-rl2 node tools/start-rl-server.mjs

# 另一个终端：NvN bridge
NVN_SERVER_PORT=25568 \
NVN_RCON_PORT=25577 \
NVN_RCON_PASSWORD_PATH=.server-rl2/server.properties \
NVN_TCP_PORT=8930 \
NVN_ARENA_ID=4 \
NVN_ARENA_X=4000 \
node tools/nvn-bridge.mjs
```

检查：

```bash
nc -z 127.0.0.1 25568   # server
nc -z 127.0.0.1 8930    # bridge
```

### 4.2 采集双脚本教师数据

```bash
cd rl
.venv/bin/python -B -m mc_rl.collect_dual_bc \
  --port 8930 --episodes 100 \
  --out runs/nvn-general-pointer/obs-v2/dual-bc/dataset.npz
```

预期：

```text
episodes=100
samples≈2909
```

采集时：

- A1/A2 都是 scripted；
- teamTermination=true；
- cooperationReward=false；
- 2v2、standard B、B HP 20、distance 3.5。

### 4.3 训练 A2 adapter

```bash
cd rl
.venv/bin/python -B -m mc_rl.train_dual_bc \
  --dataset runs/nvn-general-pointer/obs-v2/dual-bc/dataset.npz \
  --init runs/nvn-general-pointer/obs-v2/1v2-ft/policy.pt \
  --out runs/nvn-general-pointer/obs-v2/dual-bc/adapter \
  --epochs 3 --lr 1e-4 --a2-adapter-only
```

预期：

```text
target_acc ≈ 0.66
```

### 4.4 评估 2v2

```bash
cd rl
.venv/bin/python -B -m mc_rl.eval_dual_2v2 \
  --checkpoint runs/nvn-general-pointer/obs-v2/dual-bc/adapter/policy.pt \
  --port 8930 --episodes 50 --seed 995000 \
  --out runs/nvn-general-pointer/obs-v2/dual-bc/adapter/eval-2v2-50.json
```

预期：

```text
45/50（90%）
```

### 4.5 评估 3v3 / 4v4

```bash
cd rl
.venv/bin/python -B -m mc_rl.eval_entity_pointer --nvn --obs-v2 \
  --a-size 3 --b-size 3 --b-hp 12 --max-entities 7 --recurrent \
  --b-behavior standard --b-gear default --distance 3.5 \
  --checkpoint runs/nvn-general-pointer/obs-v2/dual-bc/adapter/policy.pt \
  --port 8930 --episodes 50 --seed 999000 \
  --out runs/nvn-general-pointer/obs-v2/dual-bc/adapter/eval-3v3-50.json

.venv/bin/python -B -m mc_rl.eval_entity_pointer --nvn --obs-v2 \
  --a-size 4 --b-size 4 --b-hp 12 --max-entities 7 --recurrent \
  --b-behavior standard --b-gear default --distance 3.5 \
  --checkpoint runs/nvn-general-pointer/obs-v2/dual-bc/adapter/policy.pt \
  --port 8930 --episodes 50 --seed 1000000 \
  --out runs/nvn-general-pointer/obs-v2/dual-bc/adapter/eval-4v4-50.json
```

预期（50 局）：

```text
3v3 ≈ 48/50
4v4 ≈ 50/50
```

> 长评估建议每 25 局分段。超过 50 局可能触发 RCON timeout。

---

## 5. 从零复现（没有 v2 base）

完整链路：

```text
v1 从零课程 -> v1 1v2 B12
-> zero-pad 到 v2 717
-> v2 1v2 微调
-> B1 双教师 BC adapter
```

### 5.1 v1 从零课程

```bash
cd rl
.venv/bin/python -B -m mc_rl.train_nvn_curriculum \
  --suite from_scratch --init "" \
  --out runs/nvn-scratch
```

说明：

- 阶段：1v1 passive → chase → standard → 1v2 B8 → B10 → B12；
- 产物在 `runs/nvn-scratch/attempt*/.../policy.pt`；
- 目标阶段是 `scratch_1v2_b12`；
- 这一步是 v1 577 obs，不是 v2。

如果只想要“可复现 B1 的最小路径”，使用已备份的 v1 B12：

```text
rl/runs/nvn-general-pointer/1v2-b12/policy.pt
```

### 5.2 v1 -> v2 zero-pad

```bash
cd rl
.venv/bin/python -B -m mc_rl.adapt_obs_v1_to_v2 \
  --init runs/nvn-general-pointer/1v2-b12/policy.pt \
  --out runs/nvn-general-pointer/obs-v2/init-from-b12.pt
```

作用：

- `entity_proj` 输入从 81 维扩到 101 维；
- 新增 20 列（equipment 12 + special 8）置零；
- 初始策略在新增块为 0 时与 v1 等价。

### 5.3 v2 1v2 微调

```bash
cd rl
.venv/bin/python -B -m mc_rl.train_entity_pointer_ppo \
  --recurrent --nvn --obs-v2 --port 8930 \
  --a-size 1 --b-size 2 --b-hp 12 --max-entities 7 \
  --b-behavior standard --b-gear default --distance 3.5 \
  --init runs/nvn-general-pointer/obs-v2/init-from-b12.pt \
  --steps 2048 --lr 1e-5 \
  --out runs/nvn-general-pointer/obs-v2/1v2-ft \
  --seed 86 --eval-episodes 10
```

预期：

```text
1v2 10/10 左右（筛查）
```

这一步产物就是快速路径的 v2 base。

### 5.4 然后执行第 4.2–4.5 节

---

## 6. 观测与模型契约

### obs v2

```text
717 = 7 self
    + 7 × (23 slot + 58 archetype + 12 equipment + 8 special)
    + 3 team
```

每实体 token = 101 维。

equipment 12：

```text
weapon tier one-hot 5
armor tier one-hot 4
shield
bow
potion
```

special 8：

```text
creeper fuse
bow drawn
projectile nearby
potion effect
aggro on learner
focus group
line of sight
attack cooldown
```

### 模型

```text
RecurrentEntityPointerPolicy
entity attention + LSTM + pointer target
hidden=128, heads=4
obs_v2=True
identity_size=2
a2_adapter=True
```

动作：

```text
target 8（no-target + 7 slots）
+ 7 heads [3,3,2,2,2,2,3]
```

A1 identity `[1,0]`，A2 identity `[0,1]`。  
`a2_adapter` 是 zero-init residual；A1 mask 为 0，A2 mask 为 1。

---

## 7. 评估协议（必须遵守）

1. 训练 loss / 训练奖励不能当结论；
2. 10–20 局只筛查；
3. 最终结论用 50 种子；
4. 1v2 至少跑两个独立 seed block；
5. 长评估每 25 局分段；
6. 每次记录 seed 范围。

已使用 seed block：

```text
2v2: 995000–995049
3v3: 999000–999019 + 1002000–1002029
4v4: 1000000–1000019 + 1003000–1003029
1v2: 994000–994019, 997000–997024, 1001000–1001024
```

---

## 8. 验证

```bash
cd rl
.venv/bin/python -B -m pytest tests -q

cd ..
node --test tools/nvn-rules.test.mjs
```

预期：

```text
156 passed
13 JS tests passed
```

---

## 9. 已知坑

1. **v1 577 / v2 717 不兼容**，不能直接加载；必须走 `adapt_obs_v1_to_v2`。
2. 全共享 actor 做双 BC 会把 A1 1v2 打到 15%；必须用 `--a2-adapter-only`。
3. adapter 必须 zero-init，否则初始策略被随机扰动。
4. `--a2-adapter` 必须在模型/评估/训练三处一致。
5. 长评估 RCON 可能卡住；25 局分段。
6. `runs/` 被 gitignore；必须单独备份 checkpoint/dataset。
7. 1v2 方差大；不要只报 17/20 的高点。
8. 2v2 100% 的双 BC 全共享权重不可用（1v2 崩）。
9. hard-only 微调会遗忘 standard；不要直接替换基线。

---

## 10. 已知限制

- A2 adapter 仍是角色专用，不是完全自涌现；
- 1v2 66%（70 局）低于旧 82% 的 seed block，但同 seed 对比无回归；
- 2v2 leather 未完成；
- 3v3/4v4 只在 standard B12；
- 没有 mob / 混编对手；
- 没有真实 1.21.6 专服验收。

---

## 11. 一句话复现

```bash
# 1. 启动 server + bridge
# 2. collect_dual_bc -> dataset.npz
# 3. train_dual_bc --a2-adapter-only
# 4. eval_dual_2v2 / eval_entity_pointer
```

目标结果：

```text
2v2 90%
3v3 96%
4v4 100%
```

权重：

```text
rl/runs/nvn-general-pointer/obs-v2/dual-bc/adapter/policy.pt
```
