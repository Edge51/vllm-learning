# Day 5 学习包（自包含，90 分钟）

> 与 Day 1-4 同格式。题目：Q22-Q27（MLA 主线：结构 / RoPE / 矩阵吸收 / split-KV / 布局 / 融合 kernel）。

---

## ⏱ 90 分钟流程

| 时间 | 动作 |
|---|---|
| 0-20min | 读「背景」三节 + 看图 1（MLA 结构）/ 图 2（split-KV 流水）/ 图 12（KV 布局） |
| 20-40min | 打开 `deepseek_v2.py:455`（DeepseekV2Attention）读定义 |
| 40-50min | **关掉这一页**，自己讲 Q22+Q23 |
| 50-60min | 对照「参考答案」（只看 Q22/Q23），漏 ≥2 点回读源码 |
| 60-80min | 同流程做 Q24-Q27 |
| 80-90min | 写进 notes/07 复述记录区，Day 5 涂 ✅ |

---

## 📖 背景（读完就够了）

**MLA（Multi-head Latent Attention）**：DeepSeek 的注意力，核心是**低秩压缩**。
不是每头存完整 KV，而是先压成 512 维 latent（c_KV）+ 64 维 RoPE = **576 个数/token**。

**为什么省 57 倍**：
- MHA-128：128 头 × 128 维 × 2B = **32768 B/token/层**
- MLA：576 × 2B = **1152 B** → **56.9×**
- 对 GQA-8（8 组 × 128 维 = 2048/576）只有 **3.6×**

**decoupled RoPE（Q23）**：RoPE 是位置相关的旋转矩阵，夹在 `c_KV @ W_UK` 中间无法
吸收进 W_Q —— 所以拆成「512 维不带位置（压缩）+ 64 维带位置（单独算，所有头共享 =
MQA 形态）」。

**矩阵吸收（Q24）**：`q·(c_KV@W_UK)^T = (q@W_UK^T)·c_KV^T` —— W_UK 吸收进 query。
- 展开形态（prefill：L 大、算力摊薄）
- 吸收形态（decode：L=1、省带宽优先）

**split-KV（Q25）**：decode 的并行度不在 batch 而在 **KV 长度**；按 SM 切 KV 段，
每段算 partial (O_i, m_i, l_i)，combine 用 **log-sum-exp**：`m=max(m_i)`，
`O=Σ O_i·exp(m_i-m) / Σ l_i·exp(m_i-m)`。

**V4.1 vs V4 布局（Q26）**：V4.1 每 token 数据后紧跟自己的 scale（**528 B** = 512 fp8 +
16B ue8m0）；V4 是「数据行在前、scale 行在后」（584 B）。字节数没变 → 旧布局写新
kernel 不报错只误读。`kv_cache_format.h:24,40`。

**融合 kernel（Q27）**：Q RMSNorm → Q RoPE → Core Attn → O RoPE → O cast FP8 ——
省的是**中间结果 HBM 往返**（不是 FLOPs）。

---

## 🔍 三个必读源码位置

| 文件 | 行 | 看什么 |
|---|---|---|
| `third_party/vllm/vllm/model_executor/models/deepseek_v2.py` | **455** | `class DeepseekV2Attention` —— MLA 定义 |
| 同文件 | **518** | `kv_a_proj_with_mqa` —— 压到 512+64 |
| 同文件 | **526** | `kv_b_proj` —— 展开回多头 |

辅助：`FlashMLA/csrc/cuda_kernels/kv_cache_format.h:24,40`（V4.1/V4 布局）

---

## ✅ 参考答案（讲完再看）

**Q22 MLA 省 57 倍**
MHA-128 = 32768B/token/layer；MLA = 576×2 = 1152B（bf16）→ 56.9×；对 GQA-8 只有
3.6×（2048/576）。576 = 512 latent + 64 RoPE。`deepseek_v2.py:455-530`。

**Q23 decoupled RoPE**
RoPE 是位置相关旋转，夹在 `c_KV @ W_UK` 中间无法吸收进 W_Q → 拆「512 不带位置 +
64 带位置」；64 维所有头共享（MQA 形态）。notes/12 §11-12。

**Q24 矩阵吸收**
`q·(c_KV@W_UK)^T = (q@W_UK^T)·c_KV^T`：W_UK 吸收进 query。
prefill 用展开（算力摊薄），decode 用吸收（省带宽）。notes/12 §14。

**Q25 split-KV**
decode 并行在 KV 长度；按 SM 切段，每段 partial (O,m,l)，combine 用 log-sum-exp。
`combine.cu:110-148`。

**Q26 V4.1 vs V4 布局**
V4.1 = 528B（512 fp8 + 16 ue8m0，数据后紧跟 scale）；V4 = 584B（数据行前、scale 行后）；
字节数没变 → 旧布局不报错只误读。`kv_cache_format.h:24,40`。

**Q27 融合 kernel**
Q RMSNorm → Q RoPE → Core Attn → O RoPE → O cast FP8；
省的是中间结果 HBM 往返。`fused_norm_rope_attn_rope_cast.py`。

---

## 🪞 复述模板（抄到 notes/07 复述记录区）

```markdown
## 2026-XX-XX: #22 MLA 结构
**一句话回答**：（20 字内）
**2 分钟版**：（必须含：576=512+64 + 57 倍 + 1 个行号）
**卡点**：（哪里讲不顺）
```

---

## 🚦 完成标准

- [ ] 6 题都能不看书各讲 1 分钟
- [ ] Q22 能默写「32768 → 1152 → 56.9× → 3.6×」数字链
- [ ] Q24 能自己推导矩阵吸收公式
- [ ] Q25 能讲清 log-sum-exp 为什么需要（数值稳定）
- [ ] notes/34 Day 5 涂 ✅

> 卡住就回读源码。**没讲出来 = 没学。**
