# Stage 20 无 gate 基线训练记录（2026-11-09）

## 配置

- 代码：`ec9476a` + 本轮 stage20/eval 修补（同提交）。
- 环境：`.server-rl`（Minecraft 1.21.6，EULA 已接受，`pvp=true`，Java 21），executor RL bridge `127.0.0.1:8890`。
- 课程：**Stage 20 = zombie、full 9 头、`gate=None`（autoaim 常开）**；这是“无 gate 基线”，不是 heading 能力测试。
- 训练：RecurrentPPO `MlpLstmPolicy`，2,048 步，seed 42，`n_steps=128`、`batch=64`、`n_epochs=4`、`lr=3e-4`、`ent_coef=0.02`、CPU。
- 评估：20 个独立种子（`400000 + 20*1000 + i`，即 420000–420019），deterministic，最多 100 步；`wins` 只算 `killConfirmed`/`reason=kill`，`targetDead` 单列。

## 训练曲线（`rl/runs/curriculum-stage20-baseline/curve.json`）

| steps | wall_s | ep_rew_mean | ep_len_mean | approx_kl | entropy_loss | value_loss |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 71.3 | 14.413 | 27.88 | 0.00104 | -9.113 | 27.56 |
| 512 | 138.7 | 13.387 | 29.81 | 0.00096 | -9.107 | 14.66 |
| 768 | 200.4 | 13.303 | 31.42 | 0.00199 | -9.100 | 5.83 |
| 1024 | 262.9 | 13.570 | 32.39 | 0.00154 | -9.083 | 5.07 |
| 1280 | 324.0 | 13.522 | 33.47 | 0.00873 | -9.099 | 5.18 |
| 1536 | 386.4 | 13.532 | 32.89 | 0.00236 | -9.102 | 4.78 |
| 1792 | 452.1 | 13.345 | 33.55 | 0.00305 | -9.085 | 3.02 |
| 2048 | 514.7 | 13.324 | 33.60 | 0.00807 | -9.007 | 3.47 |

- 吞吐约 **3.98 steps/s**；2,048 步 514.7s。
- 期间：reward 14.41 → 13.32（-1.09），episode length 27.9 → 33.6（+5.7），KL 最大 0.0087，entropy 基本不变（-9.11 → -9.01），value loss 27.6 → 3.47。
- 读法：value 在学，策略分布移动很小（KL 长期 <0.01，entropy ~9）；2k 步只是低预算 smoke，不能据此判断收敛。

## 独立评估（`rl/runs/curriculum-stage20-baseline/eval.json`）

| 指标 | 值 |
|---|---:|
| wins（strict kill） | **16/20** |
| targetDead | 16/20 |
| 平均步数 | 85.4（54–100） |
| selfHP | 20 / 20 / 20（min/mean/max） |
| selfDamage | 0（20 局全 0） |
| invalid（末步口径） | 0/20 |

4 个失败局都是 100 步超时，targetHP 分别为 14.10 / 0.24 / 5.24 / 11.14；没有死亡、没有同归于尽。

## 重要限制（不要把 16/20 当成完整战斗能力）

1. **autoaim 常开**：Stage 20 的 `gate=None`，每步都用 `auto_aim_92` 覆盖 yaw/pitch；这 16/20 不证明策略学会了朝向/瞄准。
2. **selfDamage 全 0**：20 局僵尸没有造成伤害。可能是保持距离/击退，也可能是对手行为异常；需要 replay 或“静止靶 × 追击靶”对照才能排除退化策略。
3. **invalid attack 口径**：executor 日志在评估期间仍出现 `yaw_error` / `pitch_error` / `out_of_range` 的非法攻击；原 `eval_stage` 只记录最后一步的 `invalidAttack`，本轮已改为累计计数，但**这次 16/20 用的是旧口径**。下次重跑 eval 才能给出准确 invalid 率。
4. **旧 checkpoint 不可比**：旧 16/20、20/20 来自旧 yaw/pitch 语义；本 16/20 是修复后从零 2k 步的结果，不能和旧数字直接做 A/B。
5. 训练曲线 reward 高不代表胜率；必须看独立 eval 的 strict kill。

## 结论（本轮可支持的范围）

- 修复后的训练/评估链路能跑通；**无 gate 的 2k 步基线在 20 个独立种子上拿到 16/20 strict kill**，说明不需要先堆 6 个 gate stage 才能开始学习。
- 但这只是 **autoaim 常开**的 1v1 zombie 基线；不能推断 heading、assist-off、骷髅、1vK/2v2 的能力。
- 下一步应在同一 seed/评估口径下跑 **Stage 21（zombie, gate=0，assist off）** 和 **Stage 3（skeleton）**，再决定是否需要课程轴；不要直接恢复 gate45 阶梯。

## 复现命令

```bash
# 1) 训练
cd rl && .venv/bin/python -B -m mc_rl.train_curriculum_stage \
  --stage 20 --steps 2048 --out runs/curriculum-stage20-baseline --seed 42

# 2) 产物
# rl/runs/curriculum-stage20-baseline/curve.json
# rl/runs/curriculum-stage20-baseline/policy.zip
# rl/runs/curriculum-stage20-baseline/eval.json
```

服务端/桥已在本轮结束后关闭（25567/25576/8890 均无监听）。

## Stage21：同一策略的 assist-off 复评（2026-11-09）

为了判断 16/20 是策略学会了瞄准，还是 autoaim 在代打，直接用 Stage20 的 `policy.zip` 在 **Stage21（zombie、gate=0、assist off）** 上跑同一组 20 个独立种子（421000–421019）。

| 指标 | Stage20（assist on） | Stage21（assist off） |
|---|---:|---:|
| wins（strict kill） | **16/20** | **0/20** |
| targetDead | 16/20 | 0/20 |
| 平均步数 | 85.4 | 100.0（全部超时） |
| selfHP mean (min–max) | 20（20–20） | 10.4（2–14） |
| targetHP mean (min–max) | 1.54（0–14.1） | 14.83（5.24–20） |
| invalid 局数 | 0（旧末步口径） | 20/20 |
| invalid 次数/局 | 未计 | 25.05（12–40） |

结论：

- **16/20 是 autoaim 驱动的，不是策略学会了朝向**。Stage20 训练时 `gate=None` 每步覆盖 yaw/pitch，策略的 yaw/pitch 头没有拿到有效学习信号；assist off 后它 0/20、全部超时、平均每局 25 次非法攻击、被打到 2–14 HP。
- 这同时说明 **朝向是 load-bearing 的**：只做 target/移动/攻击、不学瞄准，在 1v1 里不成立。
- 下一步不应“从零 assist-off 2k 步”硬跑；应做 **assist anneal 微调**（从 Stage20 权重出发，gate 90°→45°→0°，每段 1–2k 步 + 20 种子 eval），或先用会转身的教师做 BC/DAgger 再 PPO。1vK 才适合“target 头 + 粗转 + assist”的混合。

产物：`rl/runs/curriculum-stage20-baseline/eval-stage21-assist-off.json`。
