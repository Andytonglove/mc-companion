# Typed target-lock v2：战斗 archetype + 334 维 obs（2026-11-11）

## 分类

从 69 个物种改为 **32 个战斗 archetype**，不再按物种区分：

- passive_animal / passive_aquatic / passive_flying
- neutral_melee / neutral_special
- melee_slow / melee_fast / melee_swarm / melee_charge / melee_heavy / melee_jump
- ranged_bow / ranged_crossbow / ranged_potion / ranged_fireball / ranged_laser / ranged_levitate / ranged_wind / ranged_spit
- explosive / summoner / flying_swoop
- boss_wither / boss_dragon / boss_warden
- player / unknown / other + reserved

同战斗逻辑的物种归一类，差异放到 traits + modifiers：

- zombie/husk/drowned → `melee_slow` + 不同 modifier（burn/hunger/aquatic/trident）；
- zombified_piglin → `neutral_melee` + fire_immune；
- wither/dragon/warden → 三个独立 boss 类；
- 牲畜 → `passive_animal`，但 traits 仍保留各自 HP/速度/体型差异。

类型向量：

```
32 archetype one-hot
+ 14 traits
+ 12 modifiers
= 58 维
```

旧 `entity_types` 的 78 维向量保持不变，避免破坏既有 170 checkpoint；新模型用 `entity_archetypes`。

## 新环境

`TypedTargetLockEnv`：

```
102 维 target-lock 多槽 obs
+ 4 slot × 58 维 archetype/trait/modifier
= 334 维
```

动作仍是 target-lock 8 头：

```
target, forward, strafe, attack, shield, jump, sprint, use
= (5,3,3,2,2,2,2,3)
```

- 不用方向头；
- 选中目标后 bridge 完整 `lookAt`；
- 每个槽都有完整类型编码（包括 ally/空槽）。

模型：`RecurrentPPO` + `MlpLstmPolicy`，LSTM 128，输入 334。

## 首轮训练

4 个场景（8912–8915），2,048 步，4 env：

- fps ~1；
- 首轮 1,024 步 600s，2,048 步 1,164s；
- `value_loss 252`、`entropy_loss -7.68`；
- 评估 10 局：**0/10**。

## 结论

- 分类、obs 扩展、Env 接口已经跑通：`TypedTargetLockEnv` reset 返回 **334**，动作 8 头，2v3 场景正常。
- 首轮从零 RecurrentPPO **没有学会**（0/10）；这不是“分类失败”，是缺 BC 冷启动、value 尺度大、2k 步太少。
- 不能把 0/10 当成最终结论；下一步必须加 BC/DAgger 和更长 PPO。

## 下一步

1. **收 334 维 oracle BC demos**：4 场景各 20–30 局，target-lock 8 头。
2. **RNN BC 冷启动**：LSTM actor，334 输入，8 头；再 RecurrentPPO 4k–8k。
3. **value/reward 尺度**：先做 reward normalization 或减小 target credit/clear bonus，避免 value_loss 252。
4. **评估**：每场景 50 种子，不用 target acc 选模。
5. **self-play/随机化**：selfplay bridge 仍未打出伤害，先修 bridge 再谈多智能体。

## 产物

- `rl/src/mc_rl/entity_archetypes.py`：32 类 + 14 traits + 12 modifiers
- `rl/src/mc_rl/typed_target_lock.py`：334 维 env
- `rl/src/mc_rl/train_typed_target_lock.py`：RecurrentPPO 训练/评估
- `rl/tests/test_entity_archetypes.py`：5 项测试通过
- `rl/runs/typed-target-lock-pilot/`：2k pilot、eval
- 服务端/场景池已关闭。
