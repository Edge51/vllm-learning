# 三框架调度对照：vLLM 无相位 / SGLang forward_mode / llama.cpp ubatch

> 定位：notes/48（KV cache 三路对照）的姊妹篇 —— **调度**维度。
> 面试价值：「vLLM 的调度和 SGLang 差在哪」「llama.cpp 也有批处理吗」。
> 对照基于：vLLM v0.34.0（scheduler.py:716 无相位）+ SGLang（scheduler.py:5015 forward_mode）+
> llama.cpp（llama.h llama_batch + llama-context ubatch）。
> 🖼 配图：[图 31](35-diagrams.md)（四框架总览）、[图 17](35-diagrams.md)（EngineCore.step）、[图 29](35-diagrams.md)（SGLang 调度骨架）、[图 21](35-diagrams.md)（PP 1F1B）

---


## 0. 一句话结论

三个框架都有「批」，但批的**组织单位**不同：vLLM 用**无相位的 token 追平**
（每步只分配 token 数，不区分 prefill/decode）；SGLang 用**显式 forward_mode**
（extend/decode，prefill 完合并进 running）；llama.cpp 用 **ubatch**（用户给一批
token+pos+seq_id，内部按 n_ubatch 切成小块跑图）。**复杂度随并发需求上升**：
llama.cpp 的批是「用户手动的」，vLLM/SGLang 的批是「调度器自动的」。

---

## 1. 三路对照表

| 维度 | vLLM | SGLang | llama.cpp |
|---|---|---|---|
| 批的决策者 | Scheduler（v1 每步 schedule） | Scheduler 事件循环 | **用户手动**（llama_batch） |
| 相位 | **无相位**（num_computed_tokens 追平，scheduler.py:720-728） | 显式 `forward_mode`（extend/decode） | 无相位（每 token 带 pos） |
| prefill 处理 | 首分配 token（chunked 截断） | prefill 批**合并**进 running | 整批直接跑（用户切） |
| 预算 | max_num_batched_tokens（2048） | max_prefill_tokens（16384） | **n_ubatch**（≤ n_batch） |
| 内核切割 | 无（按 token 调度） | 无 | **ubatch 切块**（大批 → 小块跑图） |
| 动态增删 | 每步调度 | 每事件循环迭代 | 每 batch 调用 |
| 场景 | 高并发 serving | 高并发 + 共享前缀 | 单/小批本地 |

---

## 2. llama.cpp 的 llama_batch（用户手动的批）

```c
typedef struct llama_batch {                       // llama.h:276
    int32_t n_tokens;
    llama_token  *  token;      // token id（或 embd）
    float        *  embd;       // 嵌入输入
    llama_pos    *  pos;        // 每个 token 的位置（!! 显式位置）
    int32_t      *  n_seq_id;   // 每个 token 属于几个 sequence
    llama_seq_id ** seq_id;     // 所属 sequence 列表
    int8_t       *  logits;     // 哪些 token 要输出 logits
} llama_batch;
```

- **用户组装**：调用方自己构造 `llama_batch`（token 数组 + 每个 token 的 pos +
  seq_id）—— 批的组成、跨 sequence 的共享全部由用户决定。
- **多 sequence 支持**：`seq_id` 让一个 batch 里混多条序列（每条有自己的 KV
   cell 流，notes/47）—— 但**没有调度器**帮用户决定谁该进批。
- **显式 pos**：llama.cpp 不推断位置，用户传 pos —— 与 vLLM 按
  num_computed_tokens 自动推进不同。

---

## 3. llama.cpp 的 ubatch：大批切小块

```c
// llama-context.h:161-162：一次处理一个 ubatch
llm_graph_result * process_ubatch(const llama_ubatch & ubatch, ...);

// llama-context.cpp:368：ubatch 上限
cparams.n_ubatch = min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);
```

- **为什么切**：一次 `llama_batch` 可能很大（用户给了 512 token），但计算图在
  n_ubatch 内跑（graph 是编译过的，n_ubatch 固定）—— 大批拆成多个 ubatch 顺序跑图。
- 这解决「图编译 vs 动态批大小」的矛盾：图按固定 ubatch 编译，实际 token 数
  任意多 → 循环跑多个 ubatch。
- 对比 vLLM：vLLM 用「动态 batch 形状 + kernel 适配」（连续批处理每步形状都在变），
  llama.cpp 用「固定图 + 切块」—— 两种「处理动态大小」的思路。

---

## 4. 调度哲学总结

| | vLLM | SGLang | llama.cpp |
|---|---|---|---|
| 调度存在吗 | ✅ 自动 | ✅ 自动（+事件循环） | ❌ 无（用户手动） |
| 批大小 | 动态（调度决定） | 动态（调度决定） | 固定图 + ubatch 切块 |
| 相位区分 | 无（token 追平） | 有（forward_mode） | 无（显式 pos） |
| 共享前缀 | block 哈希 | RadixCache（调度时用） | cell 复用（find_slot） |
| 复杂度 | 中 | 高 | 低 |

> **一句话**：llama.cpp 把「调度」留给用户（只提供 batch 数据结构），vLLM/SGLang
> 把「调度」做成引擎核心 —— 前者是库，后者是服务。面试被问「llama.cpp 能并发吗」，
> 答「能但无调度器：并发靠调用方自己组 batch」就到位了。

---

## 5. 🗣 费曼检查点（三框架调度）

1. `llama_batch` 的 7 个字段各是什么？为什么用户要显式传 pos 和 seq_id？
2. ubatch 为什么存在？「固定图 + 切块」和 vLLM 的「动态形状」各解决什么？
3. vLLM 无相位 vs SGLang forward_mode 的本质差异？
4. 三框架里哪些有自动调度器？为什么 llama.cpp 不需要？
5. 面试回答「llama.cpp 怎么多并发」的正确姿势？

## 6. 遗留问题（下次继续）

- [ ] llama.cpp 的 graph 编译细节（固定 ubatch 图的构建）
- [ ] vLLM 的 chunked prefill 内部（无相位里的截断）
- [ ] P7 面试复述
