# Day 6 学习包（自包含，90 分钟）

> 与 Day 1-5 同格式。题目：Q28-Q33（split-KV 主 kernel / DeepSelect 流式 TopK）。

---

## ⏱ 90 分钟流程

| 时间 | 动作 |
|---|---|
| 0-20min | 读「背景」三节 + 看图 2（split-KV 流水）/ 图 3（DSA 全链路）/ 图 8（DeepSelect） |
| 20-40min | 打开 `legacy/sm90/decode/dense/splitkv_mla.cuh:1365`（3D 网格） |
| 40-50min | **关掉这一页**，自己讲 Q28+Q29 |
| 50-60min | 对照「参考答案」（只看 Q28/Q29），漏 ≥2 点回读源码 |
| 60-80min | 同流程做 Q30-Q33 |
| 80-90min | 写进 notes/07 复述记录区，Day 6 涂 ✅ |

---

## 📖 背景（读完就够了）

**split-KV 的 3D 网格**（Q28）：`dim3(num_m_block, h_k, num_sm_parts)` —— 并行度拆成
「请求块 × head × SM 段」。batch 小时靠 **SM 段（split）喂满 GPU**。

**REUSE_ROPE**（Q28）：Q 的 RoPE 64 维预取进寄存器 rQ8，`sP1` 别名 sQ 第 8 tile，
省 8KB smem（`splitkv_mla.cuh:990-996`）。

**top-k 索引 → TMA 坐标**（Q29）：索引 = `block_idx * block_size + offset`；warp7 负责
索引转换：`cur_idx / block_size`、`cur_idx % block_size` 拆出 block 和块内偏移
（`kernel.cuh:687-689`），乘 `tma_coords_step_per_block` 得 TMA 行坐标（`:716`）；
无效索引填 -1 防 NaN。

**并行度来源**（Q30）：sm90 dense = split-KV 切 KV 长度（batch 1 靠 split 喂满 SM）；
sm100 sparse = split-KV + **top-k 稀疏**（只算选中的 64 个 KV）。

**DeepSelect 流式 TopK**（Q31）：维护阈值 T（第 k 大），流式扫块只留 > T；T 单调不降；
随机块序避免降序输入退化。

**distort**（Q32）：IEEE 全序 → 无符号整数序：正数（符号 0）翻符号位 → [0x80,0xFF]；
负数（符号 1）全取反 → 越负越小。`bit_utils.cuh:53-90`。

**hit_mask + eq_quota**（Q33）：`set.gtu.s32.bf16x2`（2 元素比较，NaN 算 hit）+ `prmt`
（取位）+ `dp4a`（4 位打包）+ `mad`；append 用 `__ffs` + `mask &= mask-1` 只遍历 set bit。
eq_quota = 大于 pivot 全选、等于 pivot 按配额选（防超 k）。

---

## 🔍 三个必读源码位置

| 文件 | 行 | 看什么 |
|---|---|---|
| `third_party/FlashMLA/csrc/cuda_kernels/legacy/sm90/decode/dense/splitkv_mla.cuh` | **1365** | 3D 网格 `dim3(num_m_block, h_k, num_sm_parts)` |
| 同文件 | **990-996** | REUSE_ROPE：sP1 别名 sQ 第 8 tile |
| `third_party/FlashMLA/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh` | **638/687-689/716** | warp7 索引转换 → TMA 坐标 |

辅助：`DeepSelect/csrc/cuda_kernels/bit_utils.cuh:53`（distort）、`common_parts.cuh:1413`（hit_mask）

---

## ✅ 参考答案（讲完再看）

**Q28 split-KV 主 kernel**
3D 网格 `(num_m_block, h_k, num_sm_parts)`；REUSE_ROPE 把 Q 的 RoPE 64 维预取进寄存器
rQ8，sP1 别名 sQ 第 8 tile，省 8KB smem。`splitkv_mla.cuh:1365,990-996`。

**Q29 top-k 索引 → TMA 坐标**
索引 = `block_idx*block_size + offset`；warp7 用 `cur_idx / block_size`、
`cur_idx % block_size` 拆 block/偏移（:687-689），乘 `tma_coords_step_per_block` 得
TMA 行坐标（:716）；无效索引（-1/超 topk_length）填 -1 防 NaN。

**Q30 并行度来源**
sm90 dense = split-KV 切 KV 长度（batch 1 靠 split 喂满 SM）；
sm100 sparse = split-KV + top-k 稀疏（只算选中的 64 个 KV）。

**Q31 DeepSelect 流式 TopK**
维护阈值 T（第 k 大），流式扫块只留 > T；T 单调不降；随机块序避免降序退化。
`DeepSelect-deep-dive.md`。

**Q32 distort**
IEEE 全序 → 无符号整数序：正数翻符号位 → [0x80,0xFF]；负数全取反 → 越负越小。
`bit_utils.cuh:53-90`。

**Q33 hit_mask + eq_quota**
`set.gtu.s32.bf16x2`（2 元素比较，NaN 算 hit）+ `prmt` + `dp4a` + `mad`；
append 用 `__ffs` + `mask&=mask-1`；eq_quota = 大于 pivot 全选、等于按配额选。
`common_parts.cuh:1413-1428,482-504`。

---

## 🪞 复述模板（抄到 notes/07 复述记录区）

```markdown
## 2026-XX-XX: #28 split-KV 主 kernel
**一句话回答**：（20 字内）
**2 分钟版**：（必须含：3D 网格 + REUSE_ROPE 省 8KB + 1 个行号）
**卡点**：（哪里讲不顺）
```

---

## 🚦 完成标准

- [ ] 6 题都能不看书各讲 1 分钟
- [ ] Q28 能写出 3D 网格三个维度
- [ ] Q29 能说出 warp7 的两步转换（div/mod + 乘 step）
- [ ] Q32 能画 distort 的位变换（正数/负数各一步）
- [ ] notes/34 Day 6 涂 ✅

> 卡住就回读源码。**没讲出来 = 没学。**
