# 三框架 KV cache 对照总结（llama.cpp / vLLM / SGLang）

> 定位：KV cache 主题的收口 —— 三个框架对同一个问题的三种答案。
> 面试价值：被问「PagedAttention 是什么」之后几乎必然追问「别的框架怎么做的」。
> 对照基于：llama.cpp（`llama-kv-cache.h`，预分配）+ vLLM v0.34.0（PagedAttention，
> notes/03）+ SGLang（RadixCache + token 级页池，notes/37-40）。
> 🖼 配图：[图 31](35-diagrams.md)（六框架总览）、[图 13](35-diagrams.md)（PagedAttention 映射）、[图 27](35-diagrams.md)（Radix 树）、[图 12](35-diagrams.md)（KV 布局）

---


## 0. 一句话结论

三个框架解决同一个问题（KV 缓存要占多少、怎么共享、怎么复用），但落点完全不同：
**llama.cpp 为单用户预分配连续池（简单够用）；vLLM 为高并发动态分块（PagedAttention：
按需 block + block table + 引用计数）；SGLang 为细粒度前缀复用用基数树 + token 级池
（任意前缀命中 + 叶子驱逐）**。本质是「场景 → 复杂度」的谱系：单机单用户 → 多用户
serving → 多用户 + 共享前缀优化。

---

## 1. 三路对照表

| 维度 | llama.cpp | vLLM | SGLang |
|---|---|---|---|
| 分配策略 | **预分配**（kv_size=n_ctx×层，一次性） | **按需分块**（16-token block） | **token 级池**（page_size=1）+ 树 |
| 索引结构 | cell（token×层）+ slot_info 映射 | block table（逻辑块→物理块） | RadixCache 树路径 → 池索引 |
| 共享机制 | cell 前缀复用（find_slot） | 引用计数 + prefix cache（block hash） | 基数树节点分裂 + lock_ref |
| 释放 | 槽复用（连续池） | ref_cnt→0 回池（FreeKVCacheBlockQueue） | **叶子驱逐**（lock_ref=0） |
| 隔离 | stream（每 sequence 的 cell 集合） | block hash 的 group id | RadixKey 的 extra_key |
| 复杂度 | 低（单序列） | 中（批调度） | 高（树维护） |
| 目标场景 | 本地单用户/小批 | 高并发 serving | 高并发 + 共享 prompt |

---

## 2. 共享粒度的谱系（核心差异）

```
共享粒度（从粗到细）：
llama.cpp ── cell 前缀复用（find_slot：连续池里的前缀复用）
   │         → 粒度 = 预分配池内的连续段
vLLM ────── 固定 block（16 token）+ hash 命中
   │         → 粒度 = 块边界（尾部浪费 ≤16 token）
SGLang ──── 基数树变长段（任意公共前缀）
             → 粒度 = token（无边界损失，命中即从最深共享点续算）
```

- **llama.cpp 的复用是「顺带的」**：find_slot 找连续空槽时尽量复用已有前缀 cell，
  但池是预分配的，前缀共享不是一等设计。
- **vLLM 的复用是「块级的」**：hash 命中整块共享，简单可预测（CUDA graph 友好）。
- **SGLang 的复用是「token 级的」**：radix 树任意前缀命中，命中段中间自动分裂
  （notes/37 §4），共享最细但调度最复杂。

---

## 3. 索引与内存管理对照

| 维度 | llama.cpp | vLLM | SGLang |
|---|---|---|---|
| 分配粒度 | 预分配全部 | 动态 block（16 token） | 动态 token（page_size=1） |
| 索引 | slot_info（ubatch 预计算映射） | block table（每请求） | 树路径 → req_to_token_pool |
| 碎片 | 预分配池内部（不关心） | block 尾部浪费 | 树分裂产生的段间空隙 |
| 驱逐 | 无（本地用完即弃） | LRU 队列（FreeKVCacheBlockQueue） | 叶子 + lock_ref + 驱逐策略 |
| 扩展性 | 极简 | 平衡 | 复杂但最优 |

---

## 4. 为什么差异这么大（场景驱动）

| 场景 | 需求 | 为什么这种设计 |
|---|---|---|
| llama.cpp：本地跑 7B | 单序列、内存受限、无并发 | 预分配最简单；内存即最大约束 → 4-bit 量化比 KV 调度更重要 |
| vLLM：数据中心 serving | 高并发、吞吐、可预测 | 连续批处理需要动态分配；固定块保证 CUDA graph 和调度简单 |
| SGLang：高并发 + 共享 | 多轮对话/共享 prompt 复用 | 前缀命中直接省 prefill 算力 → 树 + token 级池值得复杂度 |

> **面试一句话**：KV cache 的设计是「场景的函数」—— 单用户用预分配，多用户用分块，
> 多用户+共享前缀用树。没有最优，只有最匹配。

---

## 5. 🗣 费曼检查点（三框架 KV cache）

1. 三个框架的分配策略各是什么？（预分配/分块/token 级）
2. 共享粒度从粗到细怎么排？各有什么代价？
3. vLLM 的 block 边界损失和 SGLang 的树维护复杂度怎么权衡？
4. 为什么 llama.cpp 不需要「驱逐」？（本地场景）
5. 什么 workload 该选哪种设计？（本地/纯吞吐/共享前缀）

## 6. 遗留问题（下次继续）

- [ ] llama.cpp 的 graph 优化细节
- [ ] vLLM MoEKernel 框架
- [ ] P7 面试复述（70 题清单已含三框架）
