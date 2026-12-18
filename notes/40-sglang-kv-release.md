# SGLang：KV 生命周期收尾（release_kv_cache / evict_to_free_tokens）

> 仓库：`third_party/sglang`（main，HEAD e555245e19）
> 定位：notes/39 的 §8 遗留 —— **KV 生命周期的最后一段**：
> 请求完成时 `release_kv_cache` 怎么还 KV（checkpoint 入树 + free 页），
> 容量不足时 `evict_to_free_tokens` / `evict_for_alloc` 怎么驱逐前缀缓存。
> 学习方式：只走一条线：**release_kv_cache（claim/checkpoint/free_kv_row）→
> evict 的调用链（决策时 → evict_to_free_tokens → evict_for_alloc）→ 叶子驱逐的防抖**。
> 行号全部对照 `mem_cache/common.py` + `mem_cache/allocator/base.py` + `radix_cache.py` 核验。

---

> 🖼 配图：[图 29](35-diagrams.md)（调度骨架（上游））

## 0. 一句话结论

请求结束分两种：**流式会话**可以 `claim_kv_row` 把逻辑行留着跨轮（KV 不还），
普通请求走「**checkpoint 入树 + free_kv_row 还页 + unlock + 通知树**」五连；
容量不足时调度先 `evict_to_free_tokens` —— 循环 `evict(EvictParams)` 只赶未锁叶子，
直到可分配或无可驱逐，然后才让请求准入（或 retract）。**驱逐永远不碰被引用/锁住的
前缀**，这是 RadixCache 安全的根基。

---

## 1. release_kv_cache：请求结束的还 KV（common.py:443-520）

```python
def release_kv_cache(req, tree_cache, *, checkpoint: bool):      # :443
    assert (not req.kv.holds_kv) == req.kv.is_kv_released
    if not req.kv.holds_kv:                                       # :448（Mamba 先释放状态槽）
        ...
        kv_storage_of(...).release_state_slot(req)                # :456
        return
    req_pool_idx = req.kv.req_pool_idx
    if tree_cache.claim_kv_row(req):                              # :459（流式会话保留行）
        lifecycle.release(req_pool_idx)                           # :465
        kv_storage_of(...).end_network_transfer(req)              # :471
        return

    owned_kv_len = req.owned_kv_len()                             # :474（本请求拥有的 KV 长度）
    if trims_inflight_sampled_tail(tree_cache):                   # :475（overlap 调度下尾 token 可能没算）
        owned_kv_len = drop_inflight_sampled_tail(req, owned_kv_len)  # :476
    checkpoint = checkpoint and not req.skip_radix_cache_insert
    if checkpoint:
        req.refresh_fill_ids()
        tree_cache.checkpoint(req, up_to=owned_kv_len)            # :486（先发布进树）
    ...
    tree_cache.free_kv_row(                                       # :503（还页）
        req.kv, [(req.kv.cache_protected_len, owned_kv_len)], ...)
    tree_cache.unlock(req.lock); req.lock = None                  # :506-507（解锁）
    _release_overallocated_kv_indices(req, owned_kv_len, req.kv.kv_allocated_len, ...)  # :508
    tree_cache.on_release(req, checkpointed=checkpoint)           # :509（通知树，更新驱逐元数据）
    kv_storage_of(...).release_row(req)                           # :512
    req.kv.mark_kv_released()                                     # :513
```

- **两条出路**：
  - `claim_kv_row`（:459）—— 流式会话（streaming session）**保留逻辑行**跨 decode
    轮次，网络传输结束但行不还。
  - 普通 —— **checkpoint 入树（还前先发布）→ free_kv_row 还页 → unlock → 通知树**。
- **`cache_protected_len` 保护前缀**（:504）：free 时从 `cache_protected_len` 开始
  —— 被保护的前缀页**不是这个请求的**（可能被其他请求共享），不能由它 free。
- **`drop_inflight_sampled_tail`**（:512-527）：overlap 调度下请求在最后一个采样
  token 处停止，可能多跑了一行 decode 但没算 KV —— 把它从 owned 里去掉，保证两种
  调度下「下次续读同一段 KV」。

---

## 2. 驱逐的调用链：决策时先腾位（allocator/base.py:282-308）

```python
def evict_to_free_tokens(self, tree_cache, num_tokens) -> bool | None:   # :282
    if tree_cache is None or not tree_cache.supports_prefix_sharing():
        return
    if self.available_size() < num_tokens:                       # :296（不够才赶）
        tree_cache.evict_for_alloc(KVDemand(full_tokens=num_tokens))     # :298（联合回收）
        _evict_until_allocatable(tree_cache, self, num_tokens)   # :299（循环赶）

def check_decode_capacity(self, *, num_tokens, tree_cache, ...):        # :305
    self.evict_to_free_tokens(tree_cache, num_tokens)             # :318
    return self.available_size() >= num_tokens                    # :319（还不行就 retract）
```

- 驱逐时机：**准入前**（`check_decode_capacity` / prefill 预算）—— 先腾位再决定
  跑不跑；`check_decode_capacity` 返回 False 时调度走 **retract**（把请求踢回 waiting）
  而不是硬 alloc 失败。
- `KVDemand`（:298）：把「要多少 token」包装成联合需求，`evict_for_alloc` 跨子池
  回收（window/mamba 等分池）。

---

## 3. _evict_until_allocatable：循环赶叶子（common.py:315-339）

```python
def _evict_until_allocatable(tree_cache, allocator, num_tokens) -> EvictResult:
    total = EvictResult()
    if page_interleave_shard_size(allocator) <= 1:
        return total
    while True:
        available_size = allocator.available_size()
        if available_size >= num_tokens:
            return total
        shortfall = num_tokens - available_size
        result = tree_cache.evict(
            EvictParams(num_tokens=max(shortfall, allocator.page_size))  # :334-336
        )
        total.add(result)
        if result.num_tokens_evicted == 0:                        # :338（无可驱逐 → 停）
            return total
```

- **循环 + 防抖**：一次 `evict` 可能赶不够（跨 class 分页时 evict 抬升的是 MIN 类
  容量下限，实际腾出的少于 token 数，:320-324 注释）—— 所以循环，直到够或
  `num_tokens_evicted == 0` 停。
- **确定性**：循环是确定性的（:323-324 注释），shard 组内各 rank 镜像一致 ——
  多卡不会各赶各的导致不一致。

---

## 4. 叶子驱逐的安全性（radix_cache.py，notes/37 §5 回顾）

```python
def evict(self, params):                                          # :642
    # 从 evictable_leaves 里按策略选叶子；lock_ref != 0 的节点不可驱逐
    ...
def evictable_size(self):                                        # :711
    # 可驱逐 = 未锁叶子的 KV 总量
```

- 驱逐只碰：**叶子（无 children）+ `lock_ref == 0`** —— 活跃请求引用的前缀被
  `lock_node` 锁住（notes/38 §3），不可能被赶走。
- 所以**驱逐永远不破坏正在跑的请求**：它回收的是「没人引用的前缀」，回收后下次
  命中率下降但正确性不变（重新 prefill 即可）。

---

## 5. 完整生命周期图（收尾）

```mermaid
flowchart LR
    A["请求准入<br>(check_decode_capacity)"] -->|"不够"| E["evict_to_free_tokens<br>→ evict_for_alloc → 循环 evict 叶子"]
    E -->|"够了"| A
    A --> B["run_batch（决策时 lock_node）"]
    B --> C["结果处理 checkpoint（中途发布）"]
    C --> D1["完成：release_kv_cache"]
    D1 --> D2{"claim_kv_row?"}
    D2 -->|"流式会话"| S["保留逻辑行（不还）"]
    D2 -->|"普通"| F["checkpoint 入树 → free_kv_row（从 cache_protected_len 起）<br>→ unlock → on_release"]
    F --> G["页回 allocator（free_group 批量）"]
```

---

## 6. 🗣 费曼检查点（KV 生命周期）

1. `release_kv_cache` 的两条出路？`claim_kv_row` 给谁用？
2. free 为什么从 `cache_protected_len` 开始而不是 0？
3. `drop_inflight_sampled_tail` 解决什么问题？（overlap 调度下尾 token 的 KV 歧义）
4. `evict_to_free_tokens` 为什么只在不够时才赶？`check_decode_capacity` False 后
   调度怎么做？
5. `_evict_until_allocatable` 为什么要循环？跨 class 分页时一次 evict 为什么不够？
6. 驱逐为什么永远安全？（叶子 + lock_ref=0）
7. 完整生命周期：准入 → 运行 → checkpoint → 释放，每步和树的什么操作对应？

## 7. 遗留问题（下次继续）

- [ ] SGLang 的 MLA/DeepGEMM 集成（`compile_deep_gemm.py`）
- [ ] `evict_for_alloc` / `reclaim_jointly` 的跨子池联合回收细节
- [ ] vLLM ↔ SGLang 完整调度对照（面试价值高）
- [ ] P7 面试复述
