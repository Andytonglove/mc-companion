# 动态随机化与 self-play 支持（2026-11-11）

## 动态随机化：已实现

### Bridge

`tools/multi-mob-bridge.mjs` 的 `reset(options)` 现在支持：

```json
{
  "targets": 2,
  "types": ["zombie", "skeleton"],
  "healths": [8, 14],
  "positions": [[5, 0], [-4, 4]]
}
```

- `targets`：1..K（K 是该 arena 的最大目标数）；
- `types`：每个目标的类型；
- `healths`：每个目标出生血量；
- `positions`：每个目标的 arena 相对坐标。
- 默认行为不变（不传 options 时仍按 env 固定配置）。

### Env

新增 `RandomizedTypedTargetLockEnv`：

- 每 episode 随机 `targets` 1..max、类型、HP 8–20、位置 ±1.5 格；
- 仍输出 **334 维**、8 头 target-lock；
- 不改变模型接口。

### Trainer

`train_typed_target_lock.py` 新增：

```text
--randomize
--scenario-specs "8912:2:zombie;8913:2:zombie,skeleton;8914:2:zombie,skeleton;8915:3:zombie,skeleton,spider"
```

每个 env 内按 episode 随机，不依赖固定 4 场景。

### 验证

实测 8912：

```text
custom reset: 1 skeleton, 12 HP -> obs (334,), targets [("skeleton",12)]
random reset:
  [("skeleton",15), ("zombie",9)]
  [("skeleton",17)]
  [("zombie",15)]
  [("zombie",10), ("zombie",17)]
```

## self-play：接口有，但还不算可训练

现状：

- `SelfPlayEnv` / `TypedSelfPlayEnv` 支持 A 学习、B 脚本；
- `SelfPlayEnv(opponent_path=...)` 支持 frozen PPO B，但 **B 的 obs 是 40 维**；
- 170 维 typed final 模型在 selfplay bridge 上评估 **0/10**、双方 20 HP、steps 42–44；
- 40 维 pilot 也 **0/10**、双方 20 HP。

结论：

- 0/10 不是“策略弱”，是当前 selfplay 里 A/B 没有有效交锋；
- 需要先修 bridge：B 追击/攻击、A/B 是否同地板、攻击是否实际执行；
- 真正的 **target-head 334 双策略 selfplay** 还需要 multi-agent bridge（两个 bot 都收 8 头 target-lock action），当前 `multi-mob-bridge` 只控制一个学习 bot，不能直接支持。

## 下一步

1. **动态随机化 warm start**：从 2k best 开始，`--randomize` 训 1k–2k，评估随机场景 50 种子。
2. **修 selfplay bridge**：B 追击/攻击验证；先让脚本 B 能造成伤害。
3. **multi-agent bridge**：2 个 policy bot 的 target-lock 接口，再做 2v2/2v3。
4. 不让 target acc 参与选模；动态随机化后仍按 wins/selfHP/友伤评估。

## 产物

- `tools/multi-mob-bridge.mjs`：reset options
- `rl/src/mc_rl/typed_target_lock.py`：`RandomizedTypedTargetLockEnv`
- `rl/src/mc_rl/train_typed_target_lock.py`：`--randomize`
- 验证：8912 custom + 4 次随机 reset 正常
