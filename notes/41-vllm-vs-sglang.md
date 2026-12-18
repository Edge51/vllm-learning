# vLLM ↔ SGLang 完整对照（调度/前缀缓存/架构）

> 定位：SGLang 线（notes/37-40）的收口 —— 把两个框架的核心差异一页讲清。
> 这是面试里「为什么有 SGLang」类问题的标准答案素材。
> 对照基于：vLLM v0.34.0（`third_party/vllm`）+ SGLang main（`third_party/sglang`，HEAD e555245e19）。

---

> 🖼 配图：[图 27](35-diagrams.md)（Radix 树）、[图 13](35-diagrams.md)（PagedAttention 对照）

## 0. 一句话结论

两者都是「连续批处理 + KV 缓存复用」的 serving 引擎，**核心差异在共享粒度与调度哲学**：
vLLM 用**固定块 + 哈希 + 引用计数**（简单、可预测），SGLang 用**基数树 + 节点分裂 +
叶子驱逐**（细粒度共享、省更多但复杂）；调度上 vLLM 是「每步统一 schedule + 异步执行」，
SGLang 是「调度器事件循环 + 显式 prefill/decode 合并 + in-batch 前缀规划」。

---

## 1. 架构对照

| 维度 | vLLM（v1） | SGLang（SRT） |
|---|---|---|
| 执行模型 | EngineCore 主循环 `step()`（core.py:713） | 调度器事件循环 `event_loop_normal/overlap`（scheduler.py:2456/2493） |
| 调度器 | 每步 `schedule()` 同步决策 + `execute_model(non_block)` 异步执行 | `get_next_batch_to_run` 决策 + `run_batch`；overlap 模式用 `inflight_steps` 队列做 CPU/GPU 重叠 |
| prefill/decode | **无相位**（只有 num_computed_tokens 追平，scheduler.py:720-728） | 显式 `forward_mode`（extend/decode），prefill 完**合并**进 running batch |
| 批预算 | `max_num_batched_tokens`（默认 2048）+ `max_num_scheduled_tokens`（默认相等，config/scheduler.py:47-59） | `max_prefill_tokens`（默认 16384，arg_groups/pipeline.py:53-55）+ `max_running_requests` |
| 前缀缓存 | 固定 block 哈希 + ref_cnt（kv_cache_utils.py:166） | **RadixCache 基数树**（radix_cache.py） |

---

## 2. 前缀缓存：vLLM 块哈希 vs SGLang 基数树（核心差异）

| 维度 | vLLM prefix cache | SGLang RadixCache |
|---|---|---|
| 数据结构 | 哈希表（block hash → block）+ 引用计数 | **基数树**（变长 token 段节点 + children） |
| 共享粒度 | 固定块边界（默认 16 token） | **任意公共前缀长度**（段级） |
| 命中路径 | 查哈希表，命中即 ref_cnt++ | 树遍历，命中段中间**分裂节点**（_split_node :767） |
| 释放 | ref_cnt 减到 0 回池 | **叶子驱逐**（无 children + lock_ref=0 才可赶，:642） |
| 隔离 | block hash 的 group id | RadixKey 的 `extra_key`（LoRA/salt/版本） |
| 复用粒度损失 | 命中必须整块对齐（16 token 的尾部浪费） | 无（任意前缀长度都能续算） |
| 复杂度 | 简单、O(1) 查表 | 树维护 + 分裂/合并 + 驱逐策略 |

> **面试一句话**：vLLM 的 prefix cache 是「块级复用」（简单可靠，命中要碰块边界）；
> SGLang 的 RadixCache 是「token 级复用」（任何公共前缀都命中，靠基数树+分裂实现），
> 相同多轮对话/共享 prompt 场景 SGLang 省得更多，代价是调度器复杂度高。

---

## 3. 调度哲学对照

| 环节 | vLLM | SGLang |
|---|---|---|
| 决策频率 | 每步 `schedule()`（v1 无相位，追平 token 数） | 每事件循环迭代 `get_next_batch_to_run` |
| prefill 准入 | token budget + KV 可用性 | `PrefillAdder.add_one_req`：**total_tokens + state_slots 双预算** + 前缀加锁 |
| 前缀参与决策 | 只影响 block 分配（命中少分配） | **命中决定算什么**：`extend_input_len = len - prefix_len`，且 in-batch 去重 |
| 内存不足 | 踢最晚请求（preempt） | 先 `evict_to_free_tokens` 赶叶子，不够才 retract |
| 特殊机制 | 无 | **in-batch prefix caching**（同前缀只跑一个，planner.py:420-465） |
| KV 页粒度 | 16-token block | **page_size=1 的 token 级池**（allocator/token.py:33） |

---

## 4. 生命周期对照（同一条链，两种实现）

```
请求进 → 前缀匹配 → 准入（预算+内存）→ 跑 → KV 写回 → 释放/驱逐

vLLM:    block hash 查表 → budget + KV 可用 → step() → 新 block 写回 → ref_cnt--
SGLang:  radix match(分裂) → 双预算+lock_node → run_batch → checkpoint 入树 → 叶子驱逐
```

---

## 5. 🗣 费曼检查点（vLLM vs SGLang）

1. 两者的前缀缓存本质区别？为什么 SGLang 共享粒度更细？
2. vLLM 的「无相位调度」和 SGLang 的「forward_mode 合并」各怎么理解？
3. SGLang 的 in-batch prefix caching 解决什么问题？vLLM 为什么不需要？
4. KV 页粒度差异（16-token block vs token 级）带来的 trade-off？
5. 面试场景：什么 workload 选 vLLM、什么选 SGLang？（可预测性 vs 共享效率）

## 6. 遗留问题（下次继续）

- [ ] SGLang 的 MLA/DeepGEMM 集成（`compile_deep_gemm.py`）
- [ ] SGLang overlap 调度的 `inflight_steps` 细节
- [ ] 量化/后端对照（vLLM 多后端 vs SGLang 聚焦）
- [ ] P7 面试复述
