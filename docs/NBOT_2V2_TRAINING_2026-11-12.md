# 2v2 N-bot 训练结果（2026-11-12）

## 设置

- A1 起点：`runs/two-bot-target-8k/policy.zip`
- A2/B1/B2：bridge 脚本策略
- Env：334 obs、8 头 target-lock
- bridge：spawnpoint + auto respawn（避免 `failed to respawn`）
- 2v2 训练：1k、4k 各一次

## 结果

| 训练步数 | 10 局团队胜 |
|---|---:|
| 512（smoke） | 0/10 |
| 1,024 | 0/10 |
| 4,096 | 0/10 |

- 所有结果都是 **0/10**；
- 不能说明 2v2 训练成功；
- 10 局本身也只是诊断，但连续 0 说明不是样本波动。

## 已修的 bridge 问题

- 2k 训练曾因 `NbotA2/NbotB1 respawn` 失败中断；
- 已加 `ensureAlive` 4 轮重试；
- 改 `respawn:true`，让 bot 在 arena spawnpoint 自动复活；
- 4k 训练/评估完成，没有再因 respawn 崩溃。

## 结论

1. **2v2 环境能跑，但 learner 打不过脚本 3 bot**。
2. 0/10 说明问题在训练/平衡，不是 bridge 崩溃：
   - B1+B2 两个脚本可能集火 A1；
   - A2 脚本队友贡献不明；
   - 8k 2-bot policy 不会打 2v2；
   - 4k 步不够或奖励信号不适合团队。
3. 没有 2v2 成功结论；2v3 不做。

## 下一步

1. 加一个 **scripted A1 baseline**（与 B 相同脚本）测环境是否平衡；
2. 若 scripted A1 也 0/10，先修 bridge/队伍平衡，不是训练；
3. 若 scripted A1 能赢，检查 A1 obs/target mask/action 是否让 learner 无法选中 B；
4. 再谈 4k 以上训练与 50 种子。

## 产物

- `rl/runs/nbot-2v2-1k-autorespawn/policy.zip`：0/10
- `rl/runs/nbot-2v2-4k/policy.zip`：0/10
- bridge：`tools/nbot-bridge.mjs`（auto respawn + ensureAlive retry）
- Env/trainer：`rl/src/mc_rl/nbot_target_env.py`、`train_nbot_target.py`
