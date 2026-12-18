# Day 7 学习包（自包含，90 分钟）

> 与 Day 1-6 同格式。题目：Q34-Q36（DSA 第一段 / DeepEP 双 warp / defer_epilogue）。

---

## ⏱ 90 分钟流程

| 时间 | 动作 |
|---|---|
| 0-20min | 读「背景」三节 + 看图 3（DSA 全链路）/ 图 9（EP 推 vs 拉）/ 图 19（DeepEP 时序） |
| 20-40min | 打开 `dispatch.cuh`（407 行）读去重/notify/gin.put/slot 分配 |
| 40-50min | **关掉这一页**，自己讲 Q34+Q35 |
| 50-60min | 对照「参考答案」（只看 Q34/Q35），漏 ≥2 点回读源码 |
| 60-80min | 同流程做 Q36 + 周检查（Day 1-7 卡最多的 3 题再讲一遍） |
| 80-90min | 写进 notes/07 复述记录区，Day 7 涂 ✅ |

---

## 📖 背景（读完就够了）

**DSA 第一段（Q34）**：只对**候选块**算 QK^T（稀疏 logits）—— 32 头 → ReLU → 加权 →
单值 bf16；输出列 = `(q_slot_base + q_slot_offset) * SPARSE_BLOCK_KV + token_in_kv_block`
（就是 DeepSelect 的输入列）。`sm100_sparse_mqa_logits.cuh:617-632`。

**DeepEP 双 warp（Q35）**：
- **notify**（:113）：全 grid 归约每 rank/专家 token 数 + `gin.put_value` 通知对端（:155-175）
- **dispatch**（:78-232）：TMA load + top-k **去重**（:102-104）+ slot 分配（:333-341）+
  NVLink tma_store / RDMA gin.put
- 去重：同一 token 多个 top-k 命中同 rank **只算一次**

**defer_epilogue（Q36）**：dispatch 立即返回 EventOverlap；**计算流不阻塞**；
`event.current_stream_wait()` 时才等通信 + 跑 copy epilogue；`previous_event` 做
ubatch 流水；PDL 尾首重叠。`ep.py:623-636`。

---

## 🔍 两个必读源码位置

| 文件 | 行 | 看什么 |
|---|---|---|
| `third_party/DeepEP/deep_ep/include/deep_ep/impls/ep/dispatch.cuh` | **102-104/113/155-175/333-341** | 去重 / notify 归约 / gin.put / slot 分配 |
| `third_party/DeepEP/deep_ep/buffers/ep.py` | **623-636** | defer_epilogue 的延迟等待机制 |

辅助：`DeepGEMM/.../sm100_sparse_mqa_logits.cuh:617-632`（DSA 第一段）

---

## ✅ 参考答案（讲完再看）

**Q34 DSA 第一段**
只对候选块算 QK^T（稀疏 logits），32 头 → ReLU → 加权 → 单值 bf16；输出列 =
`(q_slot_base+q_slot_offset)*SPARSE_BLOCK_KV + token_in_kv_block` = DeepSelect 输入列。
`sm100_sparse_mqa_logits.cuh:617-632`。

**Q35 DeepEP 双 warp**
notify（全 grid 归约每 rank/专家 token 数 + `gin.put_value` 通知对端）+ dispatch
（TMA load + top-k 去重 + slot 分配 + NVLink tma_store / RDMA gin.put）；去重 =
同一 token 多个 top-k 命中同 rank 只算一次。`dispatch.cuh:102-104,113,155-175,333-341`。

**Q36 defer_epilogue**
dispatch 立即返回 EventOverlap；计算流不阻塞；`event.current_stream_wait()` 时才等
通信 + 跑 copy epilogue；`previous_event` 做 ubatch 流水；PDL 尾首重叠。
`ep.py:623-636`。

---

## 🪞 复述模板（抄到 notes/07 复述记录区）

```markdown
## 2026-XX-XX: #35 DeepEP 双 warp
**一句话回答**：（20 字内）
**2 分钟版**：（必须含：notify + dispatch 各做什么 + 去重 + 1 个行号）
**卡点**：（哪里讲不顺）
```

---

## 🚦 完成标准

- [ ] 3 题都能不看书各讲 1 分钟
- [ ] Q34 能说出输出列怎么算（q_slot → SPARSE_BLOCK_KV 映射）
- [ ] Q35 能画出 notify → dispatch 的两步（含去重时机）
- [ ] Q36 能讲清「defer 了什么」= 等通信的时机推迟到 current_stream_wait
- [ ] **周检查**：Day 1-7 卡最多的 3 题再讲一遍
- [ ] notes/34 Day 7 涂 ✅

> 卡住就回读源码。**没讲出来 = 没学。**
