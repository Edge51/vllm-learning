# SGLang SRT：RadixCache 前缀复用源码漫游（新框架线第一篇）

> 仓库：`third_party/sglang`（main，HEAD e555245e19）
> 定位：学习项目从 vLLM 扩展到 **SGLang** —— 第一篇走 SRT 最核心的特色：
> **RadixCache（基数树前缀复用）**，它是 SGLang 与 vLLM 的 prefix cache 最大的架构差异。
> 学习方式：只走一条线：**调度器事件循环 → RadixCache 结构 → match_prefix（最长前缀匹配）→
> insert → _split_node（节点分裂）→ evict（LRU 风格）**。
> 行号全部对照 `python/sglang/srt/mem_cache/radix_cache.py`（922 行）核验。
> 🖼 配图：[图 27](35-diagrams.md)（Radix 树 match 与分裂）

---

## 0. 一句话结论

SGLang 的前缀缓存是**基数树（radix tree）**：token 序列按公共前缀共享同一段 KV，
`match_prefix` 一次找到最长缓存前缀，命中中间的节点自动**分裂**（`_split_node`）成
「共享段 + 私有段」，evict 只回收**叶子**。相比 vLLM 的「固定块 + 内容 hash + 引用计数」，
SGLang 是「变长段 + 树结构 + 叶子驱逐」，前缀共享更精细（任意长度公共前缀都命中），
代价是树维护复杂度。

---

## 0.1 Radix 树示意图（match 命中间 → 分裂）

```mermaid
flowchart TD
    Root["root"] --> A["A（token 段）"]
    A --> AB["AB（A+B 共享段）"]
    AB --> ABC["ABC"]
    AB --> ABD["ABD"]

    subgraph 分裂前["match(AX...) 命中 AB 段中间（只匹配 A）"]
        X1["新请求 AX..."] -.->|"match 到 A 为止"| AB
    end
    subgraph 分裂后["_split_node：AB 分成 A' + B'"]
        A2["A'（共享前缀，继承 priority）"] --> B2["B'（原 AB 剩余段）"]
        B2 --> B2C["B'C / B'D"]
    end
```

> 读法：多个请求共享同一前缀时共用一段 KV；新请求只匹配到前缀的一部分，
> 就在那里**分裂**，共享段保留、私有段下挂 —— 下次任意请求都能从最深的公共
> 前缀处续算。

---

## 1. 定位：调度器事件循环（managers/scheduler.py，8264 行）

```python
class Scheduler(...):                                  # :555
    def event_loop_normal(self):                       # :2456（普通版）
        while True:
            self.ingest_requests()                     # 收请求
            plan = self.get_next_batch_to_run(...)     # 决策下一批
            if batch:
                result = self.run_batch(batch)         # 执行
                self.process_batch_result(batch, result)
    def event_loop_overlap(self):                      # :2493（CPU/GPU 重叠版）
        # inflight_steps 队列：上一个 batch 的 GPU 结果和下一个 batch 的 CPU 准备重叠
```

- SGLang 的调度器是**独立进程/线程**（manager），通过消息（ingest_requests）收请求。
- 与 vLLM 的 step() 不同：SGLang 有 **event_loop_overlap**（:2493）—— 把上一个 batch
  的 `process_batch_result` 和当前 batch 的决策重叠，靠 `inflight_steps` 队列。
- RadixCache 由调度器持有，每步 `get_next_batch_to_run` 里做前缀匹配/写入。

---

## 2. 数据结构：RadixKey + TreeNode（radix_cache.py:70, 330）

```python
class RadixKey:                                        # :70
    # token id 序列 + extra_key（命名空间标签）
    def __init__(self, ids, extra_key=None, ...):      # :83

class TreeNode:                                        # :330
    def __init__(self, id=None, priority=0):
        self.key: RadixKey             # 本节点存的 token 段
        self.value                     # 对应的 KV 页引用
        self.children: dict            # child_key -> TreeNode
        self.parent
        self.priority / hit_count / last_access_time   # 驱逐元数据
        self.lock_ref                  # 被引用中的节点不可驱逐
    def evicted(self):                                 # :354
```

- **RadixKey = token 序列 + extra_key**：`extra_key` 是命名空间标签（LoRA id、采样盐、
  cache 版本等）—— 相同 token 前缀但 extra_key 不同**不共享**（:455-463 注释）。
  这是 SGLang 比 vLLM 多的一层隔离（vLLM 的 block hash 是「内容 hash + group id」，
  思路类似但粒度不同）。
- **TreeNode**：`key`（一段 token）+ `value`（KV 页）+ children 字典 +
  驱逐元数据（priority/hit_count/last_access_time）+ `lock_ref`。

---

## 3. match_prefix：最长前缀匹配（:450-513, :741-765）

```python
def match_prefix(self, params) -> MatchResult:          # :450
    key = params.key
    if self.disable or len(key) == 0:
        return self._empty_match_result
    key = key.page_aligned(self.page_size)             # 截到 page_size 的整数倍
    value, last_node = self._match_prefix_helper(self.root_node, key)
    return MatchResult(device_prefix_len=sum(len(v) for v in value), ...)

def _match_prefix_helper(self, node, key):             # :741
    child_key = key.child_key(self.page_size)
    value = []
    while len(key) > 0 and child_key in node.children.keys():
        child = node.children[child_key]
        prefix_len = child.key.match(key, page_size=self.page_size)
        if prefix_len < len(child.key):
            new_node = self._split_node(child.key, child, prefix_len)  # 命中段中间 → 分裂
            value.append(new_node.value)
            node = new_node
            break
        else:
            value.append(child.value)                  # 整段命中
            node = child
            key = key[prefix_len:]
            child_key = key.child_key(self.page_size)
    return value, node
```

- **贪心下钻**：从 root 沿 `child_key` 找子节点，`child.key.match(key)` 得到公共前缀长。
- **整段命中**：吞掉整个 child，继续下钻。
- **段中命中**：`prefix_len < len(child.key)` → `_split_node` 把节点**一分为二**：
  「共享前缀段」和「剩余私有段」，然后停在共享段末尾 —— 这就是基数树的关键操作
  （后面详细讲）。
- 返回值 `device_prefix_len` = 命中各段长度之和 —— 调度器据此决定新请求从哪个
  token 开始算（跳过已缓存前缀）。

---

## 4. _split_node：命中中间时分裂节点（:767-790）

```python
def _split_node(self, key, child, split_len):
    # new_node -> child（new_node 继承 child 的 priority，代表共享前缀）
    new_node = TreeNode(priority=child.priority)
    new_node.children = {key[split_len:].child_key(self.page_size): child}
    new_node.parent = child.parent
    new_node.key = child.key[:split_len]          # 新节点：前 split_len 段
    new_node.value = child.value[:split_len].clone()
    child.parent = new_node
    child.key = child.key[split_len:]             # 原节点：剩余段
    child.value = child.value[split_len:].clone()
    new_node.parent.children[key.child_key(self.page_size)] = new_node
    new_node.hash_value, child.hash_value = split_node_hash_value(child.hash_value, split_len, self.page_size)
```

- **分裂语义**：原节点 `child` 存「完整的 A+B 段」，新请求只命中 A → 造一个新节点
  `new_node`（存 A），`child` 缩成 B 挂到 new_node 下。
- **priority 继承**：new_node 继承 child 的 priority（表示共享前缀的「热度」）——
  驱逐时共享段不会因为一次分裂就变冷。
- **lock_ref 继承**（:774）：被锁住的节点分裂后锁也跟着 —— 引用计数语义在分裂后保持。
- **hash 分裂**：`split_node_hash_value` 把已计算的节点 hash 切成两半（:783-785）——
  不用重算整段 hash。

---

## 5. insert 与 evict（:514-642, :711）

```python
def insert(self, params):                              # :514
    # 把新算出来的 KV 段插入树；命中过的前缀段不复写
    ...

def evict(self, params):                               # :642
    # 按驱逐策略回收叶子节点（evictable_leaves 集合）
    ...

def evictable_size(self):                              # :711
    # 可驱逐的 KV 大小（未被锁住的叶子）
```

- **insert**：新请求算完的 KV 段作为新节点挂到 match 结束的节点下；已命中部分不重复
  分配。
- **evict**：只驱逐**叶子**（没有 children 的节点），且 `lock_ref == 0` —— 因为叶子
  不被任何活跃请求引用，回收最安全；`evictable_leaves` 集合维护候选。
- 驱逐策略：默认 LRU（priority/hit_count/last_access_time 综合），可配置
  （`get_eviction_strategy`，:400-406；`eviction_policy` 参数）。

---

## 6. 对照：SGLang RadixCache vs vLLM Prefix Cache

| 维度 | SGLang RadixCache | vLLM prefix cache（v1） |
|---|---|---|
| 结构 | **基数树**（变长段共享） | 固定 block 哈希表（引用计数） |
| 共享粒度 | **任意公共前缀长度**（段级） | 固定块边界（16 token） |
| 命中操作 | 树遍历 + 节点分裂 | 哈希查表 + ref_cnt++ |
| 驱逐 | 叶子节点 + lock_ref 保护 | LRU 队列（FreeKVCacheBlockQueue） |
| 隔离 | `extra_key` 命名空间（LoRA/salt/版本） | block hash 的 group id |
| 复杂度 | 树维护 + 分裂/合并 | 简单，但共享粒度粗 |

> 一句话：**vLLM 用「块哈希 + 引用计数」实现粗粒度共享（简单）；SGLang 用「基数树 +
> 节点分裂」实现细粒度共享（复杂但省得更多）**。SGLang 的论文（RadixAttention）核心
> 就是这个：公共前缀可以跨越请求任意复用，而不是只能整块复用。

---

## 7. 🗣 费曼检查点（RadixCache）

1. RadixCache 的节点结构是什么？`RadixKey` 为什么带 `extra_key`？
2. `match_prefix` 的遍历逻辑？什么情况下会触发 `_split_node`？
3. `_split_node` 做了什么？为什么 priority 和 lock_ref 要继承？
4. 为什么 evict 只回收叶子节点？
5. SGLang 和 vLLM 的前缀缓存本质区别是什么？各有什么代价？
6. `event_loop_overlap` 和 `event_loop_normal` 差在哪？

## 8. 遗留问题（下次继续）

- [ ] `get_next_batch_to_run`：RadixCache 怎么参与批决策（SGLang 调度核心）
- [ ] `process_batch_result`：新 KV 怎么写回树
- [ ] SGLang 的 TokenToKVPoolAllocator（页池分配）
- [ ] SGLang 的 MLA/DeepGEMM 集成（`compile_deep_gemm.py`）
- [ ] vLLM vs SGLang 完整调度对照笔记
