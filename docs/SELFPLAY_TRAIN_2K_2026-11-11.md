# Self-play 2k 训练结果（2026-11-11）

## 设置

- bridge：`tools/selfplay-bridge.mjs`，A 学习、B 脚本
- B 目标位置用 RCON 实际坐标（修复缓存后）
- 环境：`SelfPlayEnv`，40 维 obs、9 头动作
- 训练：PPO 2,048 步，1 env，`runs/selfplay-rcon-2k`
- 评估：10 局，seed 9000+

## 结果

```text
wins 7/10
```

评估行：

```text
(20,20,52)  (20,0,218)  (20,0,104)  (20,0,46)  (20,0,103)
(20,20,300) (20,20,29)  (20,0,171)  (20,0,219) (20,0,160)
```

- 7 局 A 满血、B 0 HP；
- 3 局未赢：一次 300 步超时、一次 52 步、一次 29 步；
- 之前同一 bridge 是 0/10、双方 20 HP；现在有明确学习信号。

## 结论

1. **self-play 训练链路已经成立**：2k PPO 从 0/10 到 7/10。
2. 这仍是 **40 维 SelfPlayEnv**，不是 target-head 334。
3. **multi-agent bridge 未实现**：2v2/2v3 双 policy bot 还没有环境。
4. RCON 目标位置修复是 selfplay 从“无伤害”到“可训练”的关键。

## 下一步

1. 把 selfplay 的训练/评估扩展到 50 局、多个 B 模式（full/walk/passive）。
2. 做 2-bot multi-agent bridge（target-lock 8 头），再扩 2v2/2v3。
3. 随机化扩 50 种子。
4. 不再用 target acc 选模。

## 产物

- `rl/runs/selfplay-rcon-2k/final.zip`
- `rl/runs/selfplay-rcon-2k/eval.txt`
- 文档：本文件
