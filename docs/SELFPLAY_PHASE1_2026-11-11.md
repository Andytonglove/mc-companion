# Self-play Phase 1：1v1 基座（2026-11-11）

## 目标

按计划先做最小的 1v1 self-play 基座：

- 复用现有 `tools/selfplay-bridge.mjs` + `rl/src/mc_rl/selfplay_env.py`；
- A 为学习策略，B 为脚本/冻结策略；
- 后续再把 B 换成 frozen checkpoint，做 league；
- 不把 target acc 当主指标。

## 已做

### 1. 接口

- `selfplay-bridge`：两个 player bot（`SelfPlayA0`/`SelfPlayB0`），2 tick/step；
- `SelfPlayEnv`：40-d obs、13 个扁平动作；
- `train_selfplay.py`：PPO，可选 `--opponent <ppo.zip>` 冻结对手。

### 2. 冻结对手兼容性

尝试 `runs/selfplay-frozen-1/final.zip` 作为 frozen B：

```text
ValueError: Unexpected observation shape (40,) for Box environment,
please use (24,) ...
```

该 checkpoint 是 **24-d obs** 旧接口，和当前 40-d selfplay 不兼容。不能直接当 frozen 对手。

### 3. 对脚本 B 的 1v1 pilot

没有 frozen 对手，先用脚本 B 跑 2,048 步 PPO：

- 训练 fps ~7，2,048 步约 268s；
- rollout ep_rew_mean ≈ **-16.3**；
- 评估 10 局：**0/10 wins**，A/B 都 20 HP，steps 51–89，奖励约 -16.3；
- 说明这一版 **A/B 没有产生有效伤害**，不是“学会了但打不过”。

## 结论

- self-play 接口能跑通（连接、reset、step、eval 都完成）；
- 但 1v1 战斗基座 **还没有有效交锋**：0/10、双方满血、奖励恒定；
- 当前不能把 0/10 解释为“策略弱”，应先排查 selfplay bridge 的攻击/站位/动作应用；
- frozen opponent 需要 40-d obs checkpoint，旧 24-d checkpoint 不能复用。

## 下一步（Phase 1 修复）

1. **检查 selfplay bridge**：A/B 是否实际进入攻击距离、B 脚本是否执行 attack、`actionB` 是否被应用。
2. **检查 Arena**：`SelfPlayA0/B0` 是否在同一个有地板的 arena；如果掉出/卡住，会双方满血。
3. **用脚本 B 的强 baseline** 验证 A 能造成伤害；再上 PPO。
4. **训练 8k 步**，仍用脚本 B；确认有伤害后再换 frozen 40-d checkpoint。
5. **建立 40-d frozen pool**：从本轮 selfplay 训练中保存 checkpoint，作为后续 league 对手。
6. 通过后再做 multi-agent 2v2/2v3 bridge、动态随机化、长 PPO。

## 说明

- 动态随机化与 self-play 队友/对手尚未接入；本轮只验证了 1v1 self-play 接口。
- 目标选择不再作为主指标；后续评估用 wins、双方 HP、伤害、友伤、TTK。
- 当前 multi-mob BC+PPO 结果仍保留为 mob 场景基线，不是 self-play 最终形态。

## 产物

- `rl/runs/selfplay-multiagent-1/`（2k 训练、eval）
- 命令：`python -m mc_rl.train_selfplay --env-ports 8899 --timesteps 2048 ...`
- server/bridge 已关闭。
