# Phase 2-fix：1v2 单独复现（2026-11-17）

## 目的

Gate 2 失败是 1v2 0/50。先验证：是混合干扰，还是 1v2 数据/flat 模型本身不行。

## 实验

### A. 1v2-only

- 数据：1v2 B12 50 局 / 1,167 样本；
- Variable Flat LSTM（577/7/target 8）；
- BC 40 epoch，val target 90.3 / forward 91.6；
- 20 种子：**0/20（0%）**。

### B. 1v2 合并旧数据

- 1v2 50 局 + 旧 1v2 DAgger 170 局 = 5,234 样本 / 220 局；
- BC 40 epoch，val target 94.7 / forward 95.1；
- 20 种子：6/20；
- 追加 30 种子：3/30；
- 合计 50 种子：**9/50（18%）**。

## 结论

1. 1v2-only 也 0/20 → **不只是混合干扰**。
2. 合并数据后 18%，明显低于旧 entity-pointer RNN 的 42%（注意旧结果无 BPTT，口径不同）。
3. 当前 **Variable Flat LSTM 在 1v2 B12 上不行**，而 1v1/2v2 可以。
4. 1v2 仍是通用 NvN 的阻塞点；Gate 2 仍 FAIL，不进入 Phase 3。
5. 不能再用“加数据/混合采样”直接解 1v2。

## 下一步候选

1. **1v2 专用 adapter/expert**：共享 backbone + 1v2 head，避免配置干扰；
2. **entity attention + pointer 只用于 1v2**：旧 pointer 在这任务上 42%，flat 18%；
3. **DAgger 100+ 局**：在 1v2 上继续纠偏，而不是混合；
4. 继续做 1v2 B12 teacher gate，确认 teacher 仍 10/10；
5. 若 1v2 始终 <40%，在 roadmap 中明确“1v2 B12 暂不支持”，不阻塞 1v1/2v2/2v3。

## 产物

- `rl/runs/nvn-phase2/1v2-only-bc/`：0/20
- `rl/runs/nvn-phase2/1v2-merged/bc/`：9/50
- 旧 entity-pointer 1v2：21/50（42%，旧口径）

## C. 1v2 pointer（真 BPTT）

- 数据：1v2 合并 5,234 样本 / 220 局；
- entity attention + LSTM + pointer，真 BPTT；
- val target 98.6 / forward 98.0；
- 20 种子：6/20；
- 追加 30 种子：12/30；
- **合计 50 种子：18/50（36%）**。

## D. 1v2 pointer + DAgger 100

- 起点 C（36%）；
- DAgger 100 局 / 2,400 样本；
- 合并 7,634 样本 / 320 局；
- val target 98.9 / forward 97.7；
- 20 种子：10/20；
- 追加 30 种子：14/30；
- **合计 50 种子：24/50（48%）**。

## 更新结论

1. **1v2 不是完全学不会**：1v2 专用 pointer + DAgger 达到 **48/50**。
2. flat 577 在 1v2 只有 18%，说明 1v2 需要 **pointer 的 target 结构**（或专用 expert）。
3. 但“单一共享模型”还没达成：
   - 1v1 flat 100%；
   - 2v2 flat 78%；
   - 1v2 需要 pointer expert 48%；
   - 混合 flat 的 1v2 是 0%。
4. Phase 2 的 **单模型 Gate** 仍未通过；1v2 专用 expert 已通过单配置 gate。
5. 下一步必须在两种路线中选一：
   - **A. config-conditioned mixture**：flat（1v1/2v2）+ pointer（1v2）路由；
   - **B. 单一 pointer 共享模型**：用 pointer 同时覆盖 1v1/2v2/1v2，需要把 2v2 从 26% 拉起来。
