# 2v2 scripted A1 baseline（2026-11-12）

## 目的

Learner A1 在 2v2 训练 1k/4k 都是 0/10。先判断是“环境不平衡”还是“策略不会打 2v2”。

## 方法

- bridge 加 `NB_A1_SCRIPTED=1`：A1 也由与 A2/B1/B2 相同的脚本控制；
- 50 局，seed 110000–110049；
- 团队胜标准：B 队全灭。

## 结果

```text
scripted A1: 28/50（56%）
```

## 结论

1. **环境不是一边倒**：脚本 A1 能赢 56%，说明 2v2 bridge/队伍/奖励基本可用。
2. **Learner 0/10 是策略问题**，不是 bridge 崩：
   - 8k 2-bot policy 不会 2v2；
   - 只 PPO 4k 不够；
   - 需要 BC/脚本教师或课程。
3. 2v2 的下一步应是 **scripted A1 → BC → PPO**，而不是继续从 2-bot policy 直接 PPO。

## 产物

- bridge：`NB_A1_SCRIPTED=1`
- `rl/src/mc_rl/eval_nbot_scripted.py`
- `rl/runs/nbot-2v2-scripted-baseline.json`：28/50
- 脚本 A1 与 B 队同规则；learner 训练仍 0/10。

## 下一步

1. 用 scripted A1 收 334 维 2v2 demos（20–30 局）；
2. RNN BC 冷启动；
3. 再 PPO 2k–4k；
4. 50 种子评估。
