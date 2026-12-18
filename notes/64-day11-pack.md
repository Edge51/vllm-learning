# Day 11 学习包（自包含，90 分钟）

> 与 Day 1-10 同格式。题目：Q51-Q55（Mega MoE kernel 内部）。

---

## ⏱ 90 分钟流程

| 时间 | 动作 |
|---|---|
| 0-20min | 读「背景」三节 + 看图 25（环形槽生命周期）/ 图 4（数据流）/ 图 15（grid_sync） |
| 20-40min | 打开 `sm100_fp8_fp4_mega_moe.cuh:700`（五类 warp）读 warp 分工 |
| 40-50min | **关掉这一页**，自己讲 Q51+Q52 |
| 50-60min | 对照「参考答案」（只看 Q51/Q52），漏 ≥2 点回读源码 |
| 60-80min | 同流程做 Q53-Q55 |
| 80-90min | 写进 notes/07 复述记录区，Day 11 涂 ✅ |

---

## 📖 背景（读完就够了）

**五类 warp（Q51）**：dispatch / TMA-A（激活）/ TMA-B（权重）/ MMA（utcmma）/ epilogue；
环形槽**双计数**：`l1_full_count`（到达）+ `l1_empty_count`（复用）。
`sm100_fp8_fp4_mega_moe.cuh:700-952`。

**L2 远程写回（Q52）**：`src_metadata (rank, token, topk)` 指路 → `sym_buffer.map` 写对端
combine 缓冲；combine 段 top-k 归约 + shared ≤ 32。`:1300-1370`。

**拉模式 + min-peeling（Q53）**：rank 轮转按「最少 rank 剩余量」剥轮，`__fns` 找第 n 个
活跃 rank；拉模式**省 permute**、天然负载均衡。`:486-534`。

**SymBuffer.map（Q54）**：`offsets[dst_rank] + ptr` —— 所有 rank 布局相同（对称内存），
地址差翻译直接写对端。`layout/sym_buffer.cuh:20-38`。

**grid_sync 标签位（Q55）**：SM0 加 `kFinishSumTag-(kNumSMs-1)`、其他加 1，总和翻转最高位
= 全到齐；nvlink_barrier 的 counter 低 2 位编码 `(phase, sign)`，信号槽 +1/-1 到达目标，
**免清零**。`comm/barrier.cuh:35-94`。

---

## 🔍 三个必读源码位置

| 文件 | 行 | 看什么 |
|---|---|---|
| `third_party/DeepGEMM/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh` | **700-952** | 五类 warp 分工 |
| 同文件 | **1300-1370** / **486-534** | L2 远程写回 / min-peeling |
| `third_party/DeepGEMM/deep_gemm/include/deep_gemm/layout/sym_buffer.cuh` | **20-38** | SymBuffer.map |
| `third_party/DeepGEMM/deep_gemm/include/deep_gemm/comm/barrier.cuh` | **35-94** | grid_sync 标签位 |

---

## ✅ 参考答案（讲完再看）

**Q51 五类 warp**
dispatch / TMA-A（激活）/ TMA-B（权重）/ MMA（utcmma）/ epilogue；环形槽双计数
`l1_full_count`（到达）+ `l1_empty_count`（复用）。`:700-952`。

**Q52 L2 远程写回**
`src_metadata (rank, token, topk)` 指路 → `sym_buffer.map` 写对端 combine 缓冲；
combine 段 top-k 归约 + shared ≤ 32。`:1300-1370`。

**Q53 拉模式 + min-peeling**
rank 轮转按「最少剩余量」剥轮，`__fns` 找第 n 个活跃 rank；拉模式省 permute + 天然负载
均衡。`:486-534`。

**Q54 SymBuffer.map**
`offsets[dst_rank] + ptr`：所有 rank 布局相同（对称内存），地址差翻译直接写对端。
`sym_buffer.cuh:20-38`。

**Q55 grid_sync 标签位**
SM0 加 `kFinishSumTag-(kNumSMs-1)`、其他加 1，总和翻转最高位 = 全到齐；
nvlink_barrier counter 低 2 位编码 (phase, sign)，信号槽 +1/-1，免清零。
`comm/barrier.cuh:35-94`。

---

## 🪞 复述模板（抄到 notes/07 复述记录区）

```markdown
## 2026-XX-XX: #51 五类 warp
**一句话回答**：（20 字内）
**2 分钟版**：（必须含：5 类 warp + 双计数 + 1 个行号）
**卡点**：（哪里讲不顺）
```

---

## 🚦 完成标准

- [ ] 5 题都能不看书各讲 1 分钟
- [ ] Q51 能列出 5 类 warp + 双计数作用
- [ ] Q54 能讲清「对称内存让地址翻译变成加法」
- [ ] Q55 能讲清「为什么累加和翻转最高位 = 全到齐」
- [ ] notes/34 Day 11 涂 ✅

> 卡住就回读源码。**没讲出来 = 没学。**
