# 2v2 并行实验：低 lr BC PPO vs 真 from-scratch PPO（2026-11-12）

两个 arena 并行：

- 8920 / arena 4000：BC 起点，低 lr / KL
- 8921 / arena 6000：无 init，真 from-scratch

## 结果

| 实验 | 设置 | 10 局团队胜 |
|---|---|---:|
| BC-only（基线） | 50 局 | 22/50（44%） |
| 低 lr BC PPO | 512 步，lr3e-5，n_epochs1，target_kl0.01 | **3/10** |
| 真 from-scratch PPO | 1,024 步，lr3e-4 | **1/10** |
| 之前“from-scratch” | 实际默认 init=two-bot-8k | 0/10（无效实验） |

## 结论

1. **低 lr/KL 仍然破坏 BC**：BC 5/10 → 3/10（10 局同一评估口径下 BC 5/10）。
2. **真 from-scratch 2v2 PPO 1k 只有 1/10**，不成立。
3. 之前以为的“from-scratch”实验实际用了默认 `--init two-bot-target-8k`，不是真 scratch；这点已纠正。
4. 1v1 from-scratch PPO 可行（7/10、league 8/10），但 2v2 尚未复现。
5. 2v2 当前最好仍是 **BC 44%**，未超过教师 56%。

## 下一步

1. BC PPO 用极低 lr（1e-5）+ 只评估保存 best，不直接覆盖 BC；
2. from-scratch 需要更长（10k+）、对手池和课程，不能 1k 下结论；
3. 50 种子评估 BC 低 lr 版本，而不是 10 局。

## 产物

- 低 lr：`rl/runs/nbot-2v2-low-lr/policy.zip`、`eval.json`（3/10）
- 真 scratch：`rl/runs/nbot-2v2-scratch-true/policy.zip`、`eval.json`（1/10）
- trainer：`train_nbot_target.py` 新增 `--learning-rate/--n-epochs/--clip-range/--target-kl`
