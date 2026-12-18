# Day 1 学习包（自包含，90 分钟）

> 这一页包含了 Day 1 需要的**全部**材料 —— 不用跳转，读这一页 + 打开两个源码文件就能完成。
> 题目：Q1-Q4（vLLM 请求链路 / prefill vs decode / PagedAttention / 连续批处理）。

---

## ⏱ 90 分钟流程

| 时间 | 动作 |
|---|---|
| 0-20min | 读下面「背景」三节 + 看图（可选：notes/35 图 17） |
| 20-40min | 打开两个源码文件，看 `step` 和 `execute_model` |
| 40-50min | **关掉这一页**，自己讲 Q1+Q2（录音或打字） |
| 50-60min | 对照下面「参考答案」（只看 Q1/Q2），漏 ≥2 点回读源码 |
| 60-80min | 同流程做 Q3/Q4 |
| 80-90min | 把 4 题「一句话回答 + 卡点」写进 notes/07 复述记录区，Day 1 涂 ✅ |

---

## 📖 背景（读完就够了）

**vLLM 是什么**：一个高吞吐的 LLM 推理引擎。核心两件事：PagedAttention（KV cache 分页管理）+ 连续批处理（每步动态组批）。

**一次请求的旅程**：
```
HTTP 请求 → OpenAI API server → ChatCompletion（模板渲染 prompt）→ tokenize
→ AsyncLLM.add_request → EngineCore（调度循环）→ model_runner（GPU 前向）→ 采样
→ detokenize → 流式回包
```

**两个阶段**：
- **prefill**：一次性处理整段 prompt（L 个 token），GEMM 大、compute-bound
- **decode**：一次生成 1 个 token/请求，需要读全部权重 + 全部 KV → **memory-bound**（带宽）

**连续批处理**：每一步都动态决定「哪些请求进批」、「每个请求算多少 token」，不等整批完成。

---

## 🔍 两个必读源码位置

| 文件 | 行 | 看什么 |
|---|---|---|
| `third_party/vllm/vllm/v1/engine/core.py` | **713** | `def step(...)` —— 引擎一步：调度 → 执行 → 输出 |
| `third_party/vllm/vllm/v1/worker/gpu/model_runner.py` | **1826** | `def execute_model(...)` —— GPU 上真正跑模型 |

> 打开文件后，先读 `step` 函数体（约 50 行），理解它怎么把 scheduler 的输出变成 GPU 计算。

---

## ✅ 参考答案（讲完再看）

**Q1 一次请求的完整链路**
OpenAI API server → ChatCompletion（jinja 渲染）→ tokenize → `AsyncLLM.add_request` →
EngineCore（scheduler → model_runner）→ 采样 → detokenize → 流式回传。
关键行号：`v1/engine/core.py:713`（step）。

**Q2 prefill vs decode**
- prefill：一次算 L 个 token，**compute-bound**（GEMM 大，算力打满）
- decode：每步 1 token/请求，**memory-bound**（权重+KV 全读一遍，带宽打满）
- 所以 decode 优化核心是 **KV cache 布局 + 批处理**，不是换更快的 GEMM。

**Q3 PagedAttention**
逻辑 block（连续下标）→ **block table** → 物理 block（可不连续）。
按需分配（`allocate_slots`）；引用计数共享（prefix cache）；preempt 时整块回收。
关键行号：`v1/core/kv_cache_utils.py:166`（KVCacheBlock）、`:254`（FreeKVCacheBlockQueue）。

**Q4 连续批处理**
每步动态增删请求（不等一批跑完）；token budget 在 running/waiting 之间分配。
关键行号：`v1/core/sched/scheduler.py:716`（schedule）。

---

## 🪞 复述模板（抄到 notes/07 复述记录区）

```markdown
## 2026-XX-XX: #1 一次请求的完整链路
**一句话回答**：（20 字内）
**2 分钟版**：（3-5 句，必须含：api_server → EngineCore → model_runner 的链路 + 1 个行号）
**卡点**：（哪里讲不顺 / 需要回读什么）
```

（Q2/Q3/Q4 同模板）

---

## 🚦 完成标准

- [ ] 4 题都能在 **不看书** 的情况下各讲 1 分钟
- [ ] 每题至少报出 **1 个行号或数字**（core.py:713 / 16-token block / 2048 budget）
- [ ] 卡点写下来了（卡点比答案更有价值）
- [ ] notes/34 打卡表 Day 1 涂 ✅

> 做不到就先回读源码 —— 别急着进 Day 2。**没讲出来 = 没学。**
