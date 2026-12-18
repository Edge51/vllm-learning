# SGLang 调度：RadixCache 如何参与批决策（get_next_batch_to_run / PrefillAdder）

> 仓库：`third_party/sglang`（main，HEAD e555245e19）
> 定位：notes/37 的 §8 遗留 —— **RadixCache 怎么参与调度**：
> `get_next_batch_to_run` 的拓扑、`match_kv_cache` 怎么把命中写进 req、
> `PrefillAdder.add_one_req` 怎么用命中做准入、`lock_node` 怎么防驱逐。
> 学习方式：只走一条线：**批决策骨架 → 前缀命中落库 → 准入（token/状态槽预算）→
> 节点加锁防驱逐 → in-batch prefix caching**。
> 行号全部对照 `managers/scheduler.py`（8264 行）+ `schedule_policies/planner.py` +
> `scheduler_components/prefill_admission.py`（1782 行）+ `mem_cache/common.py` 核验。

---

> 🖼 配图：[图 29](35-diagrams.md)（调度骨架+准入）、[图 27](35-diagrams.md)（Radix 树）

## 0. 一句话结论

SGLang 的调度把 RadixCache 当**准入的第一道信息源**：每个候选请求先 `match_kv_cache`
把最长前缀命中写进 `req.prefix_len` / `req.last_node`（顺带分裂树），准入器
`PrefillAdder` 用「命中长度」决定这步要算多少新 token、要不要为前缀加锁防驱逐；
还有 **in-batch prefix caching**：同一批里共享前缀的请求只跑一个，前缀只算一次。

---

## 0.1 调度链路图（先看图）

> 🖼 相关图：[图 13](35-diagrams.md)（PagedAttention block 映射，对照前缀复用）

```mermaid
flowchart TD
    W["waiting_queue"] --> M1["① match_kv_cache<br>写 req.prefix_len / last_node<br>（树可能被 _split_node）"]
    M1 --> M2["② in-batch prefix tree 去重<br>同前缀只留一个 leader"]
    M2 --> A1["③ PrefillAdder.add_one_req<br>_prefill_charge: total_tokens + state_slots"]
    A1 --> A2["④ _lock_node<br>临时锁住命中节点防 evict"]
    A2 --> R["can_run_list → ScheduleBatch → run_batch"]
    R --> I["⑤ 算完的 KV insert 回 RadixCache"]
    I --> N["下一步：命中 → 只算增量"]
```

---

## 1. 批决策骨架：get_next_batch_to_run（scheduler.py:5015-5160）

```python
def get_next_batch_to_run(self, running_batch, last_batch) -> NextBatchPlan:   # :5015
    ...
    # 1) 把上一轮的 extend（prefill）batch 合并进 running
    if last_batch and last_batch.forward_mode.is_extend():                     # :5057
        last_batch.filter_batch(reqs_to_exclude)
        running_batch.merge_batch(last_batch)                                  # :5086
    # 2) 弹性缩容过渡期：不跑批
    if self._elastic_scale_down_in_transition():                               # :5100
        return NextBatchPlan(batch_to_run=None, running_batch=running_batch)
    # 3) 新 prefill 批（核心：RadixCache 参与）
    prefill_plan = self.get_new_batch_prefill(running_batch)                   # :5112
    # 4) 有 prefill 就跑 prefill，否则跑 decode
    if new_batch is not None:  ret = new_batch                                 # :5139
    else:                      ret = self.update_running_batch(running_batch)  # :5142
```

- 三步：**合并上一轮 prefill → 尝试新 prefill → 否则 decode**。
- SGLang 的 prefill 和 decode 在**同一个调度循环**里混合决策（vLLM v1 也是无相位，
  但 SGLang 显式区分 `forward_mode` 且支持 prefill/decode 合并成同一 batch）。
- `merge_batch` 让上一轮 prefill 的请求直接进入 running —— 这就是「prefill 完成即转
  decode」的合并语义。

---

## 2. 前缀命中落库：match_kv_cache（mem_cache/common.py:217-285）

```python
def match_kv_cache(req, tree_cache, token_ids=None, ...) -> MatchResult:       # :217
    if token_ids is None:
        token_ids = req.origin_input_ids + req.output_ids
    match_result = tree_cache.match_prefix(                                     # :231
        MatchPrefixParams(key=_req_radix_key(tree_cache, req, token_ids, max_prefix_len), ...))
    ...
    req.prefix_len = match_result.device_prefix_len                             # :262
    (req.last_node, req.last_host_node, req.best_match_node,
     req.host_hit_length, req.mamba_host_hit_length) = (...)                    # :263-271
    req.num_matched_prefix_tokens = min(req.prefix_len + req.host_hit_length, max_len)  # :274
```

- **一次 match 把结果写进 req**：`prefix_len`（device 侧命中长度）、`last_node`
  （树节点，用于后续 insert 挂载和加锁）、`host_hit_length`（host 侧命中，分层缓存）。
- 命中段中间会触发 `_split_node`（notes/37 §4）—— **调度路径上会改树结构**，
  所以同一批里前一个请求的 match 可能分裂了后一个请求的路径。
- `match_prefix` 返回的是「设备前缀长度」，调度器据此算 `extend_input_len =
  len(full_untruncated_fill_ids) - req.prefix_len`（prefill_admission.py:563）——
  只算没命中的部分。

---

## 3. 准入：PrefillAdder.add_one_req（prefill_admission.py:1291-1350）

```python
def add_one_req(self, req, has_chunked_req, truncation_align_size):            # :1291
    if self.prefill_max_requests is not None and len(self.can_run_list) >= x:
        return AddReqResult.OTHER
    max_new = self._swa_new_tokens(req)
    total_tokens, state_slots = self._prefill_charge(req)                      # :1300
    if not self.memory_budget.state_slots_fit(state_slots):                    # :1301
        ...
        return AddReqResult.NO_TOKEN
    with self._lock_node(req.last_node):                                       # :1311
        admission = self._select_prefill_admission(                            # :1312
            req, total_tokens=..., state_slots=...,
            host_hit_length=req.host_hit_length, ...)
```

- **两个预算维度**：`total_tokens`（KV token 数）和 `state_slots`（Mamba/状态槽，
  新架构模型的额外状态）—— 任一不够就 `NO_TOKEN` 推迟。
- **`_lock_node(req.last_node)`**（:1131-1145）：准入期间把命中节点**临时加锁**，
  防止 evict 把它回收 —— 前缀还在被「即将运行」的请求引用。

```python
def _lock_node(self, last_node, *, lock_host=False):                           # :1131
    host_lock_params = (self.tree_cache.inc_host_lock_ref(last_node).to_dec_params()
                        if lock_host else None)
    try:
        lock = self.tree_cache.lock(last_node)
        try: yield None
        finally: self.tree_cache.unlock(lock)                                  # 用完解锁
    finally:
        if host_lock_params is not None:
            self.tree_cache.dec_host_lock_ref(last_node, host_lock_params)
```

- 上下文管理器：**准入决策期间 lock，决策完 unlock** —— 决策本身既不分配 slot 也不
  物化 host 命中（:1409-1410 注释），只是「别在决策时被驱逐」。

---

## 4. in-batch prefix caching（planner.py:420-465）

```python
# In-batch prefix caching: of the requests with almost nothing cached that
# share a prefix, only one runs, so the shared prefix is computed once.
for r in waiting_queue:
    prefix_ids = r.origin_input_ids + r.output_ids
    self._match_for_ranking(r, prefix_ids)                     # 先查真实 RadixCache
    if r.prefix_len <= IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD:
        candidates.append((r, prefix_ids[:threshold], threshold))

for r, key_ids, threshold in candidates:
    key = RadixKey.from_req(r, key_ids)
    match_result = self._in_batch_prefix_tree.match_prefix(...) # 查「临时树」
    if match_result.device_prefix_len >= threshold:
        temporary_deprioritized.add(r.rid)                      # 同组只留一个
    else:
        self._in_batch_prefix_tree.insert(...)                  # 否则占位
```

- **动机**：一批里多个请求有相同前缀，但**都还没算过**（RadixCache miss）——
  如果同时跑，前缀会被重复计算 B 次。SGLang 用一个**临时基数树
  `_in_batch_prefix_tree`** 记录本批已计划的请求前缀：同组只保留一个（`leader`），
  其余 `temporary_deprioritized` 本轮不跑（下轮命中后就能复用了）。
- `_match_for_ranking`（:465-473）先查**真实 RadixCache**（可能命中外部存储）：
  只有「几乎没命中」（`prefix_len ≤ 阈值`）的请求才参与 in-batch 去重。
- 这是 SGLang 相对 vLLM 的一个调度层创新：**把「未来会命中的前缀」当资源来规划**。

---

## 5. 完整链路图

```
waiting_queue
   │ ① match_kv_cache → req.prefix_len / req.last_node（树可能被分裂）
   │ ② in-batch prefix tree 去重（同前缀只跑一个）
   ▼
PrefillAdder.add_one_req
   │ ③ _prefill_charge：total_tokens + state_slots 两个预算
   │ ④ _lock_node：临时锁住命中节点，防 evict
   ▼
can_run_list → ScheduleBatch → run_batch
   │ ⑤ 算完的 KV insert 回 RadixCache（叶子继续可驱逐）
   ▼
下一步：命中 → prefix_len > 0 → 只算增量
```

---

## 6. 🗣 费曼检查点（SGLang 调度）

1. `get_next_batch_to_run` 的三步骨架？为什么 prefill 和 decode 能在同一循环里混？
2. `match_kv_cache` 把哪些字段写进 req？`last_node` 为什么关键？
3. `_prefill_charge` 的两个预算各是什么？为什么新架构模型需要 state_slots？
4. `_lock_node` 为什么必须存在？不加锁会怎样？
5. in-batch prefix caching 解决什么问题？`_in_batch_prefix_tree` 和真实 RadixCache
   有什么区别（为什么不能直接用真实树）？
6. SGLang 的「用命中做准入」和 vLLM 的「prefix cache 只影响 block 分配」差在哪？

## 7. 遗留问题（下次继续）

- [ ] `process_batch_result`：新 KV 怎么写回 RadixCache（insert 调用点）
- [ ] `update_running_batch`：decode 批的扩缩逻辑
- [ ] `TokenToKVPoolAllocator` + page_size（与 radix 的 page_aligned 关系）
- [ ] SGLang 的 overlap 调度（`event_loop_overlap` 的 inflight_steps 细节）
- [ ] P7 面试复述
