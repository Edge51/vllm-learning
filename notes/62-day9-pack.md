# Day 9 学习包（自包含，90 分钟）

> 与 Day 1-8 同格式。题目：Q41-Q46（CANN 算子 / vllm-ascend / NPU MLA）。

---

## ⏱ 90 分钟流程

| 时间 | 动作 |
|---|---|
| 0-20min | 读「背景」三节 + 看图 20（CANN tiling）/ 图 7（插件架构）/ 图 26（NPU MLA 四路） |
| 20-40min | 打开 `platform.py:464`（attention 查表）+ `mla_v1.py:388`（四路） |
| 40-50min | **关掉这一页**，自己讲 Q41+Q42 |
| 50-60min | 对照「参考答案」（只看 Q41/Q42），漏 ≥2 点回读源码 |
| 60-80min | 同流程做 Q43-Q46 |
| 80-90min | 写进 notes/07 复述记录区，Day 9 涂 ✅ |

---

## 📖 背景（读完就够了）

**CANN 算子结构（Q41）**：host 侧 tiling（算核数/块数/尾块 + SetBlockDim）+ device 侧
AscendC kernel。**TilingData 8 字段**：totalElements / blockSize / perCoreElem /
blockFactor / tailBlockFactor / perCoreTailElem / tailCoreTailElem / usedCoreNums。
`engram_fused_weight_tiling_arch35.h:56-65`。

**UB 预算 16B/元素（Q42）**：x1/x2 双缓冲 bf16（2×2×2B）+ y 双缓冲 f32（2×4B）= 16B；
`blockSize = (ubSize-256)/16`。持久核头核/尾核循环次数不同。`engram_fused_weight_tiling_arch35.cpp:151-198`。

**vllm-ascend 加载（Q43）**：`entry_points` 的 `vllm.platform_plugins` → `register()` 返回
`"vllm_ascend.platform.NPUPlatform"`；`_ensure_global_patch()` 让全局 patch 走 plugin 入口；
`PrivateUse1` = torch 私有后端 dispatch key。`__init__.py:72-75`、`platform.py:240`。

**attention backend 查表（Q44）**：按 `(use_mla, use_sparse, use_compress)` 三元组：
MLA→`mla_v1.AscendMLABackend`、普通→`attention_v1`、SFA→`sfa_v1`、DSA→`dsa_v1`。
`platform.py:464-505`（映射表 :482-485）。

**NPU MLA 四路（Q45）**：FlashMLA（外部 wheel）/ QuantFlashMLA / A3 MLA sink / FIA；
group 内必须统一。「移植」= 定义稳定算子接口（同名 `fused_norm_rope_attn_rope_cast_*`）+
换后端实现，vLLM 侧调度零改动。`mla_v1.py:388-534`（四路选择 :488-492）。

**TND/NTD（Q46）**：NPU 用 TND（token×heads×dim，varlen，`max_seqlen=-1`）输入、
NTD 输出；GPU 用 `[b,s,h,d]` + block_table 分页。`flashmla.py:300-311`（layout_q="TND"）、
`:327-351`（NTD 输出）。

---

## 🔍 三个必读源码位置

| 文件 | 行 | 看什么 |
|---|---|---|
| `third_party/ops-transformer/engram/engram_fused_weight/op_host/engram_fused_weight_tiling_arch35.h` | **56-65** | TilingData 8 字段 |
| `third_party/vllm-ascend/vllm_ascend/platform.py` | **464-505** | attention backend 查表 |
| `third_party/vllm-ascend/vllm_ascend/attention/mla_v1.py` | **388-534** | NPU MLA 四路选择 |

辅助：`flashmla.py:300-311,327-351`（TND/NTD）、`vllm_ascend/__init__.py:72-75`（插件注册）

---

## ✅ 参考答案（讲完再看）

**Q41 CANN 算子结构**
host tiling（核数/块数/尾块 + SetBlockDim）+ device AscendC kernel；TilingData 8 字段。
`engram_fused_weight_tiling_arch35.h:56-65`。

**Q42 UB 预算 16B/元素**
x1/x2 双缓冲 bf16（2×2×2B）+ y 双缓冲 f32（2×4B）= 16B；`blockSize=(ubSize-256)/16`；
头核/尾核循环次数不同。`engram_fused_weight_tiling_arch35.cpp:151-198`。

**Q43 vllm-ascend 加载**
`entry_points` → `vllm.platform_plugins` → `register()` 返回 NPUPlatform qualname；
`_ensure_global_patch()` 让 patch 走 plugin 入口；`PrivateUse1` = torch 私有后端。
`__init__.py:72-75`、`platform.py:240`。

**Q44 attention backend 查表**
`(use_mla, use_sparse, use_compress)` 三元组：MLA→mla_v1、普通→attention_v1、SFA→sfa_v1、
DSA→dsa_v1。`platform.py:464-505`（:482-485 映射表）。

**Q45 NPU MLA 四路**
FlashMLA / QuantFlashMLA / A3 MLA sink / FIA；group 内统一。「移植」= 稳定算子接口 +
换后端，vLLM 调度零改动。`mla_v1.py:388-534`（:488-492）。

**Q46 TND/NTD**
NPU：TND 输入（varlen，max_seqlen=-1）、NTD 输出；GPU：[b,s,h,d] + block_table。
`flashmla.py:300-311,327-351`。

---

## 🪞 复述模板（抄到 notes/07 复述记录区）

```markdown
## 2026-XX-XX: #44 attention backend 查表
**一句话回答**：（20 字内）
**2 分钟版**：（必须含：三元组 → 4 个 backend + 1 个行号）
**卡点**：（哪里讲不顺）
```

---

## 🚦 完成标准

- [ ] 6 题都能不看书各讲 1 分钟
- [ ] Q41 能默写 TilingData 8 字段
- [ ] Q42 能算出 16B 怎么来（2+2+2+2+4+4）
- [ ] Q44 能背出三元组 → backend 映射
- [ ] Q46 能说清 TND vs [b,s,h,d] 的差异
- [ ] notes/34 Day 9 涂 ✅

> 卡住就回读源码。**没讲出来 = 没学。**
