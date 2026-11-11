# 2v2 N-bot 最小实现（2026-11-11）

## 实现

### Bridge

`tools/nbot-bridge.mjs`：

- 4 个 player bot：A1 learner、A2 脚本队友、B1/B2 脚本对手；
- A1 固定 4 槽 `[B1, B2, A2, empty]`；
- A2 `isAlly`，target mask 排除；
- 脚本 bot 用 RCON 实际坐标追击/瞄准/攻击；
- `respawn:false` 死斗，reset 手动复活；
- 端口 8920，arena 可配。

`tools/nbot-rules.mjs`：槽映射、target mask、团队奖励。

### Env / Train

- `rl/src/mc_rl/nbot_target_env.py`：334 obs、8 头 target-lock、`action_masks()`；
- `rl/src/mc_rl/train_nbot_target.py`：从 8k 2-bot checkpoint warm start，按团队胜负评估；
- `multi_entity.py` 增加 `present:false` 空槽语义（旧调用默认行为不变）。

## 验证

- 离线：RL **130 passed**；JS **13 passed**；
- 本地 1.21.6 实测：
  - 20 随机步：B 队掉 21 血，A2 掉 6 血（双方非满血）；
  - A1 1HP 时 42 步死亡终止，reset 后四个 bot 回满 20；
- 2v2 smoke：512 步 + 10 局评估 **0/10**（不能当成功）；
- 2k 训练在 reset 时遇到 `failed to respawn before reset: NbotA24`；已加 `ensureAlive` 多轮重试（最多 4×6s），但尚未重跑 2k。

## 结论

- **2v2 最小环境/训练/评估接口已补齐**；
- 还没有 2v2 训练成功结果；
- 需要先用重试后的 bridge 重跑 2k/4k，并做 50 种子评估；
- 2v3 需 5 槽/392 obs，未做。

## 下一步

1. 重跑 2v2 2k（respawn 重试）；
2. 50 种子评估；
3. 再扩 2v3。
