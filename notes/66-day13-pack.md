# Day 13 学习包（自包含，90 分钟）

> 与 Day 1-12 同格式。题目：Q62-Q70（SGLang）+ Q79-Q80（lmdeploy）。

---

## ⏱ 90 分钟流程

| 时间 | 动作 |
|---|---|
| 0-20min | 读「背景」三节 + 看图 27（Radix 树）/ 图 29（调度骨架）/ 图 31（六框架） |
| 20-40min | 打开 `radix_cache.py:450`（match_prefix）读树遍历 |
| 40-50min | **关掉这一页**，自己讲 Q62+Q63 |
| 50-60min | 对照「参考答案」（只看 Q62/Q63），漏 ≥2 点回读源码 |
| 60-80min | 同流程做 Q64-Q70 + Q79-Q80 |
| 80-90min | 写进 notes/07 复述记录区，Day 13 涂 ✅ |

---

## 📖 背景（读完就够了）

**RadixCache vs vLLM prefix cache（Q62）**：基数树（**变长段共享**、任意前缀长度命中）
vs 固定块哈希（16-token 边界 + ref_cnt）；SGLang 命中段中间会**分裂节点**。

**match_prefix + _split_node（Q63）**：贪心下钻（`child.key.match`），整段命中吞掉、
段中命中 `_split_node` 一分为二（共享段继承 priority + lock_ref + hash 切片）。
`radix_cache.py:450-513, 741-790`。

**调度准入 + lock_node（Q64）**：`match_kv_cache` 把 `prefix_len/last_node` 写进 req；
`add_one_req` 用 **total_tokens + state_slots 双预算**；`_lock_node` 准入期间临时锁
命中节点防驱逐。`scheduler_components/prefill_admission.py:1131-1145, 1291-1312`。

**in-batch prefix caching（Q65）**：一批里共享前缀的请求只跑一个（leader），其余
`temporary_deprioritized` 下轮跑 —— 用**临时树** `_in_batch_prefix_tree` 记录本批
已计划前缀（真实树是历史缓存，不能预知本批）。`planner.py:420-465`。

**checkpoint vs insert + token 级页池（Q66）**：未 finish → `checkpoint`（中途发布，
chunked prefill 每块发布）；`TokenToKVPoolAllocator` `page_size=1`（**token 级**，任意
前缀粒度共享需要；vLLM 16-token block 是块级）。`common.py:286-301` + `allocator/token.py:28-75`。

**release + evict（Q67）**：`claim_kv_row`（流式会话保留行）vs 普通（checkpoint 入树 →
free_kv_row 从 `cache_protected_len` 起 → unlock）；驱逐只碰**叶子 + lock_ref=0**。
`common.py:443-520`。

**SGLang × DeepGEMM（Q68）**：`DeepGemmRunnerCore.run()` 四路分派（contiguous/masked ×
bf16/fp8）；SwiGLU+量化在 gateup 与 down 两次 GEMM 之间。`moe_runner/deep_gemm.py:435-660`。

**SM120 路径（Q69）**：SM120 的 contiguous GEMM 只吃 standard-layout；`_eligible` 四条件
= SM120 + token≥1024 + 非 bf16 + 非 EP；`ep_scatter/gather` 替代 swizzle。
`deep_gemm_sm120.py:34-140`。

**MoE 架构哲学（Q70）**：vLLM = MoeRunner+MoEKernel 框架（EP/PCP 在层内）；
SGLang = 后端矩阵 + dispatcher 分工（通信在 dispatcher、计算在 runner）。
`moe_runner.py:844-990` vs `moe_runner/`。

**lmdeploy（Q79-80）**：TurboMind（C++ 高性能）+ PyTorch（灵活）双引擎；
**BlockTrie = 块级基数树**（vLLM 块哈希 × SGLang token 树的中间档）。
`turbomind.py:107,572`、`block_trie/trie.py:128-261`。

---

## 🔍 三个必读源码位置

| 文件 | 行 | 看什么 |
|---|---|---|
| `third_party/sglang/python/sglang/srt/mem_cache/radix_cache.py` | **450-513, 741-790** | match_prefix / _split_node |
| `third_party/sglang/python/sglang/srt/managers/scheduler_components/prefill_admission.py` | **1131-1145, 1291-1312** | 准入 + lock_node |
| `third_party/lmdeploy/lmdeploy/pytorch/paging/block_trie/trie.py` | **128-261** | BlockTrie |

辅助：`common.py:443-520`、`allocator/token.py:28-75`、`moe_runner/deep_gemm.py:435-660`、`deep_gemm_sm120.py:34-140`

---

## ✅ 参考答案（讲完再看）

**Q62 RadixCache vs vLLM prefix cache**
基数树（变长段共享、任意前缀命中）vs 固定块哈希（16-token 边界 + ref_cnt）；
命中段中间会分裂节点。`radix_cache.py:361-765`。

**Q63 match_prefix + _split_node**
贪心下钻（child.key.match），整段命中吞掉、段中命中一分为二（共享段继承 priority +
lock_ref + hash 切片）。`radix_cache.py:450-513, 741-790`。

**Q64 调度准入 + lock_node**
`match_kv_cache` 写 prefix_len/last_node；`add_one_req` 双预算（total_tokens +
state_slots）；`_lock_node` 临时锁命中节点防驱逐。`prefill_admission.py:1131-1145, 1291-1312`。

**Q65 in-batch prefix caching**
共享前缀只跑一个 leader，其余 temporary_deprioritized 下轮跑；`_in_batch_prefix_tree`
记录本批已计划前缀。`planner.py:420-465`。

**Q66 checkpoint vs insert + token 级页池**
未 finish → checkpoint（每块发布）；`TokenToKVPoolAllocator` page_size=1（token 级）。
`common.py:286-301` + `allocator/token.py:28-75`。

**Q67 release + evict**
`claim_kv_row`（流式保留）vs 普通（checkpoint → free_kv_row → unlock）；驱逐只碰
叶子 + lock_ref=0。`common.py:443-520`。

**Q68 SGLang × DeepGEMM**
四路分派（contiguous/masked × bf16/fp8）；SwiGLU+量化在 gateup 与 down 之间。
`moe_runner/deep_gemm.py:435-660`。

**Q69 SM120 路径**
只吃 standard-layout；`_eligible` 四条件；ep_scatter/gather 替代 swizzle。
`deep_gemm_sm120.py:34-140`。

**Q70 MoE 架构哲学**
vLLM = runner+kernel 框架（EP 在层内）；SGLang = 后端矩阵 + dispatcher（通信/计算分离）。
`moe_runner.py:844-990` vs `moe_runner/`。

**Q79-80 lmdeploy**
TurboMind（C++）+ PyTorch 双引擎；BlockTrie = 块级基数树（中间档）。
`turbomind.py:107,572`、`trie.py:128-261`。

---

## 🪞 复述模板（抄到 notes/07 复述记录区）

```markdown
## 2026-XX-XX: #62 RadixCache
**一句话回答**：（20 字内）
**2 分钟版**：（必须含：基数树 vs 块哈希 + 分裂 + 1 个行号）
**卡点**：（哪里讲不顺）
```

---

## 🚦 完成标准

- [ ] 11 题都能不看书各讲 1 分钟
- [ ] Q62 能画 Radix 树分裂示意图
- [ ] Q64 能说出双预算 + lock 的原因
- [ ] Q66 能讲清「为什么 SGLang 要 token 级池」（任意前缀粒度）
- [ ] Q80 能讲清 BlockTrie 在谱系里的位置（块哈希→块树→token 树）
- [ ] notes/34 Day 13 涂 ✅

> 卡住就回读源码。**没讲出来 = 没学。**
