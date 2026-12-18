# SGLang：KV 写回树与页池分配（checkpoint / TokenToKVPoolAllocator）

> 仓库：`third_party/sglang`（main，HEAD e555245e19）
> 定位：notes/38 的 §7 遗留 —— **算完的 KV 怎么写回 RadixCache**：
> `process_batch_result_prefill` → `checkpoint_kv_cache` → `RadixCache.checkpoint` →
> `_insert_cache` → `insert`；以及页池分配器 `TokenToKVPoolAllocator`。
> 学习方式：只走一条线：**prefill 结果处理 → KV ops 队列 → checkpoint（中途发布）→
> _insert_cache（页对齐 key + 去重释放）→ 页池 alloc/free（free_group 批量回收）**。
> 行号全部对照 `scheduler_components/batch_result_processor.py` +
> `mem_cache/common.py` + `mem_cache/radix_cache.py` + `mem_cache/allocator/token.py` 核验。

---

> 🖼 配图：[图 29](35-diagrams.md)（调度骨架（上游））

## 0. 一句话结论

prefill 算完后，结果处理不是直接「全量 insert」，而是每个请求排一个 **KV op**
（`checkpoint_kv_cache`），在 `_flush_prefill` 里统一执行：`RadixCache.checkpoint`
把「本次 extend 算出的新 KV」发布进树（中途 checkpoint 与最终 insert 语义分开），
内部 `_insert_cache` 做**页对齐 key + 插入 + 暴露重复页并释放**；KV 页本身由
`TokenToKVPoolAllocator` 管理（`page_size=1` 的 token 级池，`free_group` 批量回收）。

---

## 1. 结果处理骨架：process_batch_result_prefill（batch_result_processor.py:432）

```python
def process_batch_result_prefill(self, batch, result):          # :432
    self.token_to_kv_pool_allocator.free_group_begin()          # :438（开始批量回收组）
    kv_ops: List[Callable[[], None]] = []                       # :440（KV 写回操作队列）
    ...
    for i, (req, next_token_id) in enumerate(zip(batch.reqs, next_token_ids)):
        ...
        if req.finished():
            ...
        else:
            kv_ops.append(partial(checkpoint_kv_cache, req, self.tree_cache))  # :717
            # 未完成的请求 → checkpoint（发布本次进度）
    with self.tree_cache.lease_checkpoint_state_slots(checkpoint_reqs):        # :713
        ...
        run_release_ops(kv_ops)                                  # :723（执行 KV 写回）
        self._flush_prefill(...)                                 # :727
```

- **`free_group_begin()`**（:438）：进入「批量回收组」—— 本批所有 `free` 操作先积攒，
  结束时一次合并回空闲列表（避免逐页 sort 的开销）。
- **kv_ops 队列**（:440, :717）：每个未完成请求排一个 `checkpoint_kv_cache` 调用
  （partial 绑定 req + tree_cache）—— **不立即执行**，等 `run_release_ops` 统一跑。
- 为什么排队：checkpoint 需要按行序/组序批量做（`_flush_prefill` 的注释
  「queued in row order」:439），且和 `lease_checkpoint_state_slots`（状态槽租约）
  的释放顺序相关。

---

## 2. checkpoint_kv_cache：发布本次进度（mem_cache/common.py:286-301）

```python
def checkpoint_kv_cache(req, tree_cache) -> None:               # :286
    """Publish what the running request has computed so far, unless it is
    barred from the tree."""
    assert not req.finished()                                    # :291（finish 走 release，不走这）
    up_to = req.extend_end                                       # :292（本次 extend 终点）
    if get_disagg().disaggregation_decode_radix_cache_prompt_only:
        up_to = min(up_to, len(req.origin_input_ids))            # :294-297（disagg 只留 prompt）
    if not req.skip_radix_cache_insert:
        tree_cache.checkpoint(req, up_to=up_to)                  # :298-299（真正写树）
    req.prefix_len = req.extend_end                              # :301（下次从这续）
```

- **checkpoint vs 最终 insert 的分界**：`req.finished()` 为 True 的请求走
  `release_kv_cache`（释放 + 可能最终入树），未完成走 `checkpoint`（中途发布）——
  所以**一个长 prefill 被 chunk 时，每块算完都发布一次**，下一块直接命中。
- **disagg 特例**（:293-297）：decode 侧只保留 prompt KV 时，checkpoint 只发到
  `len(origin_input_ids)`。
- **`skip_radix_cache_insert`**：个别请求（如 retract 后的）被禁止入树（:298）。

---

## 3. RadixCache.checkpoint：页对齐 + 插入（radix_cache.py:594-624）

```python
def checkpoint(self, req, *, up_to: int):                       # :594
    token_ids = req.full_untruncated_fill_ids[:up_to]           # :601
    ...
    radix_key, _, _ = self._insert_cache(                        # :609-611
        req, token_ids, key_limit=key_limit, split_prompt=True)
    # 重新 match 拿最新路径，更新 req_to_token_pool 的索引映射
    match_result = self.match_prefix(MatchPrefixParams(key=radix_key))   # :614
    new_indices = self.path_device_indices(match_result.last_device_node)  # :616
    self.req_to_token_pool.write(
        (req.kv.req_pool_idx, slice(req.kv.cache_protected_len, len(new_indices))),
        new_indices[req.kv.cache_protected_len:])                # :621-624
```

- `_insert_cache` 插入后**重新 match** 一次，拿 `last_device_node` 的完整路径索引，
  写回 `req_to_token_pool` —— 保证该请求后续读 KV 走的是树的实际页。
- `split_prompt=True`（:610）：把叶子在 prompt 边界处再分裂一次，让驱逐可以只丢
  output KV、保留 prompt KV（:571-572 注释）。

---

## 4. _insert_cache：页对齐 key + 插入 + 去重（radix_cache.py:536-580）

```python
def _insert_cache(self, req, token_ids, *, key_limit=None, split_prompt=False):
    kv_indices = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :len(token_ids)]  # :546
    radix_key = RadixKey.from_req(req, token_ids, is_bigram=self.is_eagle)\
                          .page_aligned(self.page_size)          # :549-553（页对齐）
    if key_limit is not None:
        radix_key = radix_key[:key_limit]                        # :554-555
    values = kv_indices[:len(radix_key)].to(dtype=torch.int64, copy=True)  # :557
    priority = req.priority or 0                                 # :560
    result = self.insert(InsertParams(key=radix_key, value=values,
                                      inserted_len=req.kv.cache_inserted_len,
                                      priority=priority))        # :561-568
    req.kv.record_insert(len(radix_key), result.prefix_len)      # :569
    if split_prompt:
        # 把叶子在 prompt 边界分裂，驱逐可只丢 output KV
        prompt_key = RadixKey.from_req(req, token_ids[:len(req.origin_input_ids)], ...)  # :573-576
```

- **key = 页对齐的 token 段**（`page_aligned(page_size)`）；value = 这些 token 在
  KV 池里的实际索引（`req_to_token` 行）。
- `insert` 返回 `result.prefix_len`（实际共享了多少）—— 共享掉的部分对应的重复页
  会在 insert 内部被释放（避免重复占用）。
- `inserted_len`（:565）：树里已插过的长度，用于增量插入。

---

## 5. TokenToKVPoolAllocator：token 级页池（mem_cache/allocator/token.py:28-75）

```python
class TokenToKVPoolAllocator(BaseTokenToKVPoolAllocator):        # :28
    def __init__(self, size, dtype, device, kvcache, need_sort):
        super().__init__(size, 1, ...)                           # page_size = 1（token 级）
    def clear(self):
        # slot 0 保留给 padding token 的假输出
        self.free_pages = torch.arange(1, self.size + 1, ...)    # :42-44
        self.free_group = None
        self.release_pages = torch.empty((0,), ...)              # :46
    def alloc(self, need_size):                                  # :49
        if need_size > len(self.free_pages): return None
        select_index = self.free_pages[:need_size]
        self.free_pages = self.free_pages[need_size:]            # :55-56
        return select_index
    def free(self, free_index):                                  # :58
        if self.free_group is None:
            # 直接合并（need_sort 时先进 release_pages 待排序）
            ...
        else:
            self.free_group.append(...)                          # :74（批量组）
```

- **`page_size = 1`**：SGLang 的 KV 池按**单个 token** 分配（不是 vLLM 的 16-token
  block）—— 因为 RadixCache 的共享粒度是任意长度前缀，页大了反而浪费；
  树的 `page_aligned` 只是把 key 截到 page_size 倍数（RADIX 配置，通常 ≥1）。
- **slot 0 保留**（:41-42）：padding token 的 dummy 输出写到 slot 0，不进池。
- **free_group**（:74）：`free_group_begin()` 后 free 操作先进组，`free_group_end()`
  一次合并 —— 配合 `need_sort`（空闲列表是否要排序，控制碎片）。

---

## 6. 完整生命周期图

```mermaid
flowchart LR
    A["prefill forward 完成"] --> B["process_batch_result_prefill<br>(free_group_begin)"]
    B --> C["每请求排 kv_op<br>= checkpoint_kv_cache(req)"]
    C --> D["run_release_ops(kv_ops)"]
    D --> E["RadixCache.checkpoint<br>(未 finish 的中途发布)"]
    E --> F["_insert_cache<br>页对齐 key + values(池索引)"]
    F --> G["insert → 树（共享去重）"]
    G --> H["重新 match → 更新 req_to_token_pool"]
    B -.-> P["TokenToKVPoolAllocator<br>alloc(决策时) / free(结果后, free_group)"]
```

---

## 7. 🗣 费曼检查点（KV 写回 + 页池）

1. `process_batch_result_prefill` 为什么把 KV 写回排成 `kv_ops` 队列统一跑？
2. checkpoint 和最终 insert 的分界是什么？chunked prefill 每块都发布吗？
3. `_insert_cache` 里 `page_aligned` 和 `values=池索引` 各是什么意思？
4. `split_prompt=True` 解决什么问题？（驱逐时保留 prompt、丢 output）
5. `TokenToKVPoolAllocator` 为什么 `page_size=1`？和 vLLM 的 16-token block 差在哪？
6. `free_group_begin/end` 的批量回收解决什么开销？

## 8. 遗留问题（下次继续）

- [ ] `release_kv_cache`（请求完成时的释放/最终入树路径）
- [ ] `evict_to_free_tokens`（容量不足时的驱逐决策）
- [ ] `path_device_indices`（树路径 → 池索引映射）
- [ ] SGLang 的 MLA/DeepGEMM 集成
- [ ] P7 面试复述
