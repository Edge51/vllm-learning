# Day 2 学习包（自包含，90 分钟）

> 与 [Day 1](54-day1-pack.md) 同格式：读这一页 + 打开源码即可完成。
> 题目：Q5-Q8（调度策略 / KV 满 preempt / prefix caching / EngineCore.step）。

---

## ⏱ 90 分钟流程

| 时间 | 动作 |
|---|---|
| 0-20min | 读下面「背景」三节 + 综述图（notes/35 图 17） |
| 20-40min | 打开 `scheduler.py:716`（schedule）读函数体 |
| 40-50min | **关掉这一页**，自己讲 Q5+Q6 |
| 50-60min | 对照「参考答案」（只看 Q5/Q6），漏 ≥2 点回读源码 |
| 60-80min | 同流程做 Q7/Q8 |
| 80-90min | 写进 notes/07 复述记录区，Day 2 涂 ✅ |

---

## 📖 背景（读完就够了）

**v1 调度的核心思想：无相位**。没有「先 prefill 后 decode」的分支，只有一个循环：
对每个 running/waiting 请求，`num_new_tokens = min(还需算的 token 数, 剩余预算)`。
prefill 只是「第一次算很多 token」，decode 只是「每次算 1 个」。

**预算**：`max_num_batched_tokens`（默认 2048）—— 一步里所有请求分到的 token 总数上限。

**KV 满了怎么办**：**preempt（抢占）** —— 把 running 里最晚的请求踢出、整块 free 回 pool、
放回 waiting，下次重算（v1 没有 swap，v0 才有 swap/recompute）。

**prefix caching**：block 按内容 hash 索引；相同前缀命中即 `ref_cnt++` 共享；
释放按 LRU 回 FreeKVCacheBlockQueue。

**EngineCore.step() 一步**：schedule → execute_model → 处理输出（新 token/EOS/停止）→
返回 EngineCoreOutputs。

---

## 🔍 两个必读源码位置

| 文件 | 行 | 看什么 |
|---|---|---|
| `third_party/vllm/vllm/v1/core/sched/scheduler.py` | **716** | `def schedule(...)` —— 一步调度全逻辑 |
| `third_party/vllm/vllm/v1/core/sched/scheduler.py` | **1853** | `def _preempt_request(...)` —— KV 满时抢占 |

辅助：`v1/core/kv_cache_utils.py:166`（KVCacheBlock）/ `:254`（FreeKVCacheBlockQueue）

---

## ✅ 参考答案（讲完再看）

**Q5 调度策略**
v1 无 prefill/decode 分支，`num_new_tokens = min(剩余, budget)`；
**running 优先**，waiting 首分配 + prefix cache 匹配 + chunked prefill 截断。
行号：`scheduler.py:716`。

**Q6 KV 满**
preempt（踢 running 里最晚的）→ 整块 free 回 pool → 放回 waiting 重算；
v1 无 swap（v0 有 swap/recompute）。
行号：`scheduler.py:1853`。

**Q7 Prefix caching**
block 按**内容 hash** 索引，命中即 `ref_cnt++` 共享；释放时按 **LRU** 出池。
行号：`kv_cache_utils.py:166`（KVCacheBlock）、`:254`（FreeKVCacheBlockQueue）。

**Q8 EngineCore.step()**
schedule → execute_model（model_runner）→ 处理输出（新 token/EOS/停止）→ EngineCoreOutputs。
行号：`core.py:713`。

---

## 🪞 复述模板（抄到 notes/07 复述记录区）

```markdown
## 2026-XX-XX: #5 vLLM 的调度策略
**一句话回答**：（20 字内）
**2 分钟版**：（3-5 句，必须含：无相位 + 预算 + running 优先 + 1 个行号）
**卡点**：（哪里讲不顺 / 需要回读什么）
```

---

## 🚦 完成标准

- [ ] 4 题都能不看书各讲 1 分钟
- [ ] 每题至少 1 个行号/数字（716 / 1853 / 166 / 2048）
- [ ] 能解释「为什么 v1 没有 swap 只有 preempt」（提示：重算成本 vs swap 成本）
- [ ] notes/34 Day 2 涂 ✅

> 卡住就回读源码。**没讲出来 = 没学。**
