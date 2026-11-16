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
