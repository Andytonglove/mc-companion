# 2-bot target-head 334 self-play（2026-11-11）

## 实现

### Bridge

`tools/selfplay-bridge.mjs` 新增 `SP_TARGET_HEAD=1`：

- 两个 player bot：A 学习、B frozen/脚本；
- 每个 bot 的 action 是 target-lock 8 头：

```text
target, forward, strafe, attack, shield, jump, sprint, use
```

- target 槽 1 = 对手；bridge 自动 `lookAt`，再执行攻击；
- 支持 `actionB`，用于 frozen target-head 对手。

### Env

`rl/src/mc_rl/two_bot_target_env.py`：

- 334 维 obs = 102 target-lock + 4×58 archetype/traits/modifiers；
- 8 头动作；
- `opponent_path` 加载 frozen 334 RecurrentPPO，B 的 LSTM state 独立维护。

### Train / Eval

- `train_two_bot_target.py`：A 从 2k checkpoint warm start，对 frozen 2k B 训练 1,024 步；
- `eval_two_bot_target.py`：50 种子评估。

## 结果

### 桥接 sanity

20 步随机动作：

```text
A HP 8 / B HP 5
```

双方都能造成伤害，target-head 2-bot 环境成立。

### 训练评估

A：`runs/two-bot-target-1k/policy.zip`  
B：`runs/typed-target-bc-mixed/ppo4k/checkpoints/ppo_2048_steps.zip`（frozen）

10 局：

```text
8/10
```

50 局：

```text
25/50（50%）
```

**50 种子结果为准**；10 局的 8/10 是样本太小，不能当结论。

## 结论

1. **2-bot target-head 334 self-play 环境已经实现**：bridge、env、train、eval 都跑通。
2. 训练 1k 步后 50 种子只有 **50%**；10 局 8/10 不可靠。
3. 当前 B 是 frozen 2k checkpoint；A 只训了 1k 步，self-play 还远没收敛。
4. 2v2/2v3 多 bot 仍未实现；目前只支持 2 个 bot。
5. 随机化 96/100 仍是固定 4 场景的 25 局/场景，不是 50 种子。

## 下一步

1. 2-bot self-play 扩到 4k–8k，每 1k 用 50 种子评估。
2. 对手池：多个 frozen checkpoint，而不是单一 B。
3. 动态随机化接入 2-bot（位置/血量/装备/初始距离）。
4. 扩到 2v2/2v3 需要 N-bot bridge。

## 产物

- `rl/src/mc_rl/two_bot_target_env.py`
- `rl/src/mc_rl/train_two_bot_target.py`
- `rl/src/mc_rl/eval_two_bot_target.py`
- `rl/runs/two-bot-target-1k/policy.zip`
- `rl/runs/two-bot-target-1k/eval-50.json`
- bridge：`tools/selfplay-bridge.mjs`（`SP_TARGET_HEAD=1`）
