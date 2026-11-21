# B1 零样本迁移到单 mob（2026-11-21）

## 目的

验证玩家训练的 B1 717-d policy 能否直接打 mob，不改权重。

## 实现

- `rl/src/mc_rl/nvn_mob_env.py`
  - 复用 `tools/multi-mob-bridge.mjs`（1 bot + K mobs）；
  - 把 40-d 原始 obs + entities 重新打包成 717-d v2 obs；
  - mob `kind` 从实体名（zombie/skeleton/creeper）填入 archetype；
  - 动作映射：
    - B1 target slot -> bridge `targetId`；
    - B1 7 个动作头 -> bridge 8 头（yaw/pitch 用 assist 默认）。
- `rl/src/mc_rl/eval_nvn_mob.py`：
  - 加载 B1 adapter/权重；
  - A1 identity；
  - deterministic eval。

## 结果（10 局筛查）

| mob | 结果 |
|---|---:|
| zombie | **9/10** |
| skeleton | **9/10** |
| creeper | **5/10** |

## 结论

1. B1 对 zombie/skeleton **零样本迁移成功**（90%）。
2. 说明 v2 的 type archetype 对 mob 有效。
3. creeper 5/10 不能当真实 creeper 结果：
   - `multi-mob-bridge` 用 `NoAI:1b` 生成目标；
   - creeper 不会靠近/引爆；
   - 只是“打静止 creeper”。
4. 这是单 mob、10 局筛查，不是 50 种子。
5. 没有做 mixed team。

## 下一步

1. 给 creeper 打开 AI/爆炸逻辑；
2. 1v2 zombie+skeleton；
3. 1v2 player+zombie；
4. 再扩到 2v2/3v3 mixed；
5. 全部 50 种子后再下结论。
