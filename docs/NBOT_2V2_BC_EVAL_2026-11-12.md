# 2v2 BC 50 种子评估 + 从零 PPO 讨论（2026-11-12）

## BC 50 种子

- checkpoint：`runs/nbot-2v2-bc-fixed/bc/rnn_bc.zip`
- 50 局，seed 160000–160049：

```text
22/50（44%）
```

对比：

| 策略 | 2v2 团队胜 |
|---|---:|
| scripted A1 教师 | 28/50（56%） |
| BC-only | 22/50（44%） |
| BC + PPO 1k | 2/10（10 局诊断） |

结论：BC 接近但仍低于教师 12 个点；PPO 1k 严重破坏 BC。2v2 还没有超过教师的策略。

## 从零 PPO selfplay 还能不能行？

之前 1v1 bot vs bot 的结果：

- 40 维 SelfPlayEnv，从零 PPO 2,048 步对脚本 B：7/10；
- frozen self league 2,048 步：8/10。

所以 **1v1 从零 PPO selfplay 是成立的**。

但当前 2v2 不同：

1. 334 维 obs + 8 头 target-lock；
2. A1 是单 learner，A2/B1/B2 都是脚本；
3. 团队奖励，信用分配更难；
4. 2v2 的脚本教师也只有 56%，不是强教师；
5. 当前 PPO 是从 8k 2-bot warm start，不是从零 2v2 PPO；就已经 0/10。

结论：

- **1v1 from-scratch PPO 仍然可行**；
- **2v2 from-scratch PPO 还没有被证明**，当前证据是 PPO 早期会破坏 BC/随机策略；
- 不能把 1v1 的经验直接外推到 2v2。

## 建议

1. 保留 BC 作为 2v2 baseline（44%），先做低 lr/KL/早停 PPO，不让 PPO 破坏 BC；
2. 同时开一条 **from-scratch 2v2 PPO** 长跑（对手池/课程/更大 batch），但必须 50 种子评估；
3. 不要把“1v1 从零能学”当成“2v2 从零也能学”的结论。

## 产物

- `rl/src/mc_rl/eval_nbot_target.py`
- `rl/runs/nbot-2v2-bc-fixed/bc/eval-50.json`：22/50
- BC：`rl/runs/nbot-2v2-bc-fixed/bc/rnn_bc.zip`
