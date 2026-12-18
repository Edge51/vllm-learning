# Day 10 学习包（自包含，90 分钟）

> 与 Day 1-9 同格式。题目：Q47-Q50（Mega MoE 上层：融合 / 权重变换 / warmup / L2 依赖）。

---

## ⏱ 90 分钟流程

| 时间 | 动作 |
|---|---|
| 0-20min | 读「背景」三节 + 看图 4（Mega MoE 数据流）/ 图 25（环形槽生命周期） |
| 20-40min | 打开 `mega_moe.hpp:306`（fp8_fp4_mega_moe 入口） |
| 40-50min | **关掉这一页**，自己讲 Q47+Q48 |
| 50-60min | 对照「参考答案」（只看 Q47/Q48），漏 ≥2 点回读源码 |
| 60-80min | 同流程做 Q49/Q50 |
| 80-90min | 写进 notes/07 复述记录区，Day 10 涂 ✅ |

---

## 📖 背景（读完就够了）

**Mega MoE 融合（Q47）**：EP 环形通信 + L1/L2 GEMM + 激活 + combine **一个 kernel**；
对称缓冲 **12 视图**（x / x_sf / topk_idx / topk_weights / L1 激活 / SF / L2 激活 / SF）。
`mega_moe.hpp:306-425`。

**权重变换（Q48）**：`_interleave_weights`（gate/up 按 8 行交错）+ `_transpose_sf_for_utccp`
（SF 转 UTCCP 序）；**必做**（kernel 直接消费）。`mega/__init__.py:120-303`。

**L1 warmup 波（Q49）**：防「L2 先拿任务但 L1 没发」死锁；最后 M 块是瓶颈（前面欠账
在 warmup 补）；环形池容量 = warmup 后 live + 前沿增长 + 余量。`scheduler/mega_moe.cuh:20-90`。

**L2KBlockDependency（Q50）**：64-bit mask，`red_xor_rel` 翻转 L1 N 块的 bit；L2 的 K 块
自旋等自己那段 bit 全翻；**parity（generation 奇偶）** 翻转 expected 免清零。
`scheduler/mega_moe.cuh:152-176`。

---

## 🔍 三个必读源码位置

| 文件 | 行 | 看什么 |
|---|---|---|
| `third_party/DeepGEMM/csrc/apis/mega_moe.hpp` | **306** | `fp8_fp4_mega_moe` 融合入口 |
| `third_party/DeepGEMM/deep_gemm/mega/__init__.py` | **120** | `_interleave_weights`（8 行交错） |
| `third_party/DeepGEMM/deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh` | **20-90, 152-176** | warmup 波 / L2KBlockDependency |

---

## ✅ 参考答案（讲完再看）

**Q47 Mega MoE 融合**
EP 环形通信 + L1/L2 GEMM + 激活 + combine 一个 kernel；对称缓冲 12 视图。
`mega_moe.hpp:306-425`。

**Q48 权重变换**
`_interleave_weights`（gate/up 按 8 行交错）+ `_transpose_sf_for_utccp`（SF 转 UTCCP 序）；
必做，kernel 直接消费。`mega/__init__.py:120-303`。

**Q49 L1 warmup 波**
防「L2 先拿任务但 L1 没发」死锁；最后 M 块是瓶颈（欠账在 warmup 补）；
环形池容量 = warmup 后 live + 前沿增长 + 余量。`scheduler/mega_moe.cuh:20-90`。

**Q50 L2KBlockDependency**
64-bit mask，`red_xor_rel` 翻转 L1 N 块的 bit；L2 K 块自旋等自己的 bit 全翻；
parity 翻转 expected 免清零。`scheduler/mega_moe.cuh:152-176`。

---

## 🪞 复述模板（抄到 notes/07 复述记录区）

```markdown
## 2026-XX-XX: #47 Mega MoE 融合
**一句话回答**：（20 字内）
**2 分钟版**：（必须含：环形通信+GEMM+激活+combine 一个 kernel + 12 视图 + 1 个行号）
**卡点**：（哪里讲不顺）
```

---

## 🚦 完成标准

- [ ] 4 题都能不看书各讲 1 分钟
- [ ] Q47 能说出 12 视图里至少 6 个
- [ ] Q49 能讲清 warmup 为什么防死锁（L2 拿任务但 L1 没发）
- [ ] Q50 能讲清 parity 免清零的机制
- [ ] notes/34 Day 10 涂 ✅

> 卡住就回读源码。**没讲出来 = 没学。**
