# 2-bot 对手池 / 动态随机化（2026-11-11）

## 设置

- A 起点：`runs/two-bot-target-4k/policy.zip`（对 2k B 39/50）
- 训练：从 4k 再训 2,048 步
- 对手池：`ppo_2048_steps.zip` + `two-bot-target-4k/policy.zip`
- 每 episode 随机：
  - 初始距离 2.5–7.5
  - A/B 初始 HP 10–20
- bridge：`SP_TARGET_HEAD=1`

## 50 种子结果

| 评估对手 | wins |
|---|---:|
| frozen 2k B | **36/50（72%）** |
| frozen 4k B | **39/50（78%）** |

10 局诊断：7/10；以 50 种子为准。

## 对比

| 策略 | vs 2k | vs 4k |
|---|---:|---:|
| 4k（单一 2k 对手训练） | 39/50（78%） | — |
| 4k + pool/随机化 2k | 36/50（72%） | 39/50（78%） |

## 结论

1. **对手池 + 距离/HP 随机化没有提升**：vs 2k 反而从 78% 掉到 72%。
2. 对 4k B 是 78%，说明训练没有被完全破坏，但没有超过原 4k 的 2k 表现。
3. 2,048 步不够；也可能随机化让任务变难，需要更长训练/课程。
4. 10 局 7/10 仍不可靠。
5. 2v2/2v3 N-bot 仍未实现。

## 下一步

1. 8k 长训练，每 1k 用 50 种子评估。
2. 随机化课程：先固定距离，再加 HP/位置。
3. 对手池按难度加权，不要均匀抽。
4. N-bot/2v2。

## 产物

- `rl/runs/two-bot-target-pool-2k/policy.zip`
- `rl/runs/two-bot-target-pool-2k/eval-50-vs2k.json`
- `rl/runs/two-bot-target-pool-2k/eval-50-vs4k.json`
- bridge 新 reset options：`distance` / `aHealth` / `bHealth`
- env：`opponent_paths`、`randomize`
- trainer：`--opponents`、`--randomize`
