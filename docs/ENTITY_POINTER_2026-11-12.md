# 实体 attention + pointer target 实现（2026-11-12）

## 已实现

`rl/src/mc_rl/entity_pointer.py`：

- `obs_to_tokens`：334 obs → self(7) + 4×(slot 23 + type 58) + team(3)；
- `EntityAttentionEncoder`：
  - self token + entity tokens；
  - MultiheadAttention + LayerNorm；
  - masked mean pooling；
- `PointerTargetHead`：
  - query/key 点积 over entity tokens；
  - 0 = no target；
  - 队友/死亡/空槽 `-1e9` mask；
- `EntityPointerPolicy`：
  - pointer target + 7 个非 target 头；
  - critic；
  - `act()` 单样本/批量；
  - 不依赖固定 target 头大小，N 可变。

## 测试

`rl/tests/test_entity_pointer.py`：**5 passed**

- token 形状；
- mask 排除 absent/ally；
- 前向形状 + masked logits；
- act 返回 8 头且不选非法槽；
- 梯度可回传。

## BC smoke

用 2v2 scripted demos（475 样本，334 obs）做 behavior cloning：

```text
train target acc 0.961
val target acc   0.874
```

说明 attention+pointer 能消费现有 334 数据并学到目标选择，**不是 NvN 训练结果**。

## 还没做

- 还没有自定义 PPO/RecurrentPPO 集成（SB3 的 `MlpLstmPolicy` 不直接支持 pointer）；
- 还没有动态 roster bridge；
- 还没有可变 N env；
- 还没有 NvN 胜率。

## 下一步

1. 写自定义 PPO（或 SB3 自定义 policy）支持 pointer target + action mask；
2. 动态 roster bridge（队伍规模/controller）；
3. 可变 N token env；
4. scripted teacher → BC → PPO，按 1v1..4v4 课程；
5. 每配置 50–100 种子评估。

## 产物

- `rl/src/mc_rl/entity_pointer.py`
- `rl/tests/test_entity_pointer.py`
- `rl/src/mc_rl/train_entity_pointer_bc.py`
- `rl/runs/entity-pointer-bc/entity_pointer_bc.pt`
- `rl/runs/entity-pointer-bc/metrics.json`
