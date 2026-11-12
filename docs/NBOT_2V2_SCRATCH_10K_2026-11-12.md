# 2v2 真 from-scratch 10k PPO（2026-11-12）

## 设置

- `--init ""`（显式空 init，真 from-scratch）
- 2v2 N-bot bridge：A1 learner + A2/B1/B2 脚本
- 334 维 obs、8 头 target-lock
- 10,240 步
- 评估：10 局 + 50 局

## 结果

```text
10 局：0/10
50 局：0/50
```

训练末：

```text
n_updates 78
value_loss 95.9
```

没有任何胜局。

## 对比

| 策略 | 2v2 团队胜 |
|---|---:|
| scripted teacher | 28/50（56%） |
| BC-only | 22/50（44%） |
| 低 lr BC PPO 512 | 3/10 |
| 真 scratch 1k | 1/10 |
| **真 scratch 10k** | **0/50** |

## 结论

1. **当前 2v2 配方下，from-scratch PPO 10k 完全学不出来**（0/50）。
2. 这不是“再多跑一点”的问题；1v1 from-scratch 7/10 不能外推到 2v2。
3. 最可能问题：
   - 团队奖励/信用分配不适合 target-head + 3 脚本 bot；
   - 动作空间大、每局稀疏胜负；
   - 脚本对手固定且强，课程不足；
   - 单 learner 对 3 脚本，探索信号不足。
4. 2v2 目前 best 仍是 **BC 44%**，teacher 56%。

## 下一步

1. 检查 PPO 是否真的在攻击/选中目标（按步统计 damageEnemies/attack）；
2. 改奖励：更多 dense damage/targeting，减少 timeout；
3. 课程：先 1v1 vs 脚本，再 2v2；或队友也学习；
4. 若仍无信号，放弃“单 learner + 3 脚本”的 2v2 from-scratch 路线，改 BC/league。

## 产物

- `rl/runs/nbot-2v2-scratch-10k/policy.zip`
- `eval.json`：0/10
- `eval-50.json`：0/50
- 文档：本文件
