# self-play league 2k（2026-11-11）

## 设置

- 起点：`runs/selfplay-rcon-2k/final.zip`（40 维 SelfPlayEnv，脚本 B 7/10）
- 对手：同一个 `final.zip` 作为 frozen PPO B
- 训练：`train_selfplay.py --init final.zip --opponent final.zip`
- 2,048 步，1 env，`runs/selfplay-league-2k`
- 评估：10 局，对同一个 frozen B

## 结果

```text
wins 8/10
```

评估行：

```text
(20,20,300) (20,20,300)
(20,0,72) (20,0,78) (20,0,78) (20,0,78) (20,0,78)
(20,0,171) (20,0,172) (20,0,72)
```

- 8 局 A 满血、B 0 HP；
- 2 局 300 步超时；
- 对 frozen self 的 8/10 高于脚本 B 的 7/10，league 训练有效。

## 结论

1. **self-play league 可训练**：A 从 frozen self 继续训练，8/10。
2. 仍是 **40 维 SelfPlayEnv**，不是 target-head 334。
3. **multi-agent bridge 未实现**：2v2/2v3 双 policy bot 还没有环境。
4. 当前 selfplay 是“单学习 bot + frozen/脚本对手”，不是真正同时多智能体。

## 下一步

1. 多 B 模式/50 局评估。
2. 2-bot multi-agent bridge（target-lock 8 头）。
3. 随机化扩 50 种子。

## 产物

- `rl/runs/selfplay-league-2k/final.zip`
- `rl/runs/selfplay-league-2k/eval.txt`
- 文档：本文件
