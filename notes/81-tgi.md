# text-generation-inference：HuggingFace 的 Rust 推理服务（v3 后端的 radix 前缀缓存）

> 仓库：`third_party/text-generation-inference`（main，HEAD b4adbf2f）
> 定位：第八框架视角 —— **生产服务工程**（Rust 路由 + 多后端）。
> 学习方式：只走一条线：**TGI 定位（Rust router + 后端矩阵）→ v3 后端
> （BackendV3 + radix.rs）→ radix 前缀缓存的实现 → 与 SGLang RadixCache 对照**。
> 行号全部对照 `backends/v3/src/backend.rs` + `backends/v3/src/radix.rs` 核验。
> 🖼 配图：[图 27](35-diagrams.md)（Radix 树，对照用）、[图 31](35-diagrams.md)（七框架总览）

---


## 0. 一句话结论

TGI 是 HuggingFace 的 LLM 推理服务：**Rust 写的 router**（请求管理/流式/验证）+
**后端矩阵**（v2/v3/llamacpp/trtllm/gaudi/neuron）。它的 **v3 后端自带一个
`RadixTrie`** —— 注释明说「heavily inspired by radix attention from sglang」
（radix.rs:217），但实现是 **block 对齐**（block_size）+ **叶子按 recency 驱逐**
（`leaves: BTreeSet<(u64, NodeId)>`）—— 与 SGLang 的 token 级变长段形成对照。

---

## 1. TGI 定位：Rust router + 后端矩阵

```
text-generation-inference/
├── router/            # Rust：请求路由（chat/validation/usage）
├── backends/          # 后端矩阵：v2 / v3 / llamacpp / trtllm / gaudi / neuron
├── clients/ benchmark/ assets/
```

- **router 是 Rust 服务层**：验证请求、调度、流式、统计 —— 与 vLLM 的 api_server
  同职责，但 Rust 实现（性能/内存可控）。
- **后端矩阵**：同一服务框架接不同计算后端（原生 v3 / llama.cpp / TRT-LLM /
  Gaudi / Neuron）—— 与 SGLang 的 runner 矩阵、DeepInfer 的 backend 类似。

---

## 2. v3 后端：BackendV3 + RadixTrie（backend.rs:18-27）

```rust
pub struct BackendV3 {                     // :18（原生 PyTorch/vLLM 系后端）
    ...
}
impl BackendV3 {                           // :27
    ...
}
impl Backend for BackendV3 {               // :77（Backend trait）
    ...
}
```

- v3 后端是原生引擎（PyTorch + 自己的调度/前缀缓存），v2 是旧版、llamacpp 等是
  桥接 —— 同一 `Backend` trait 下多实现（可插拔）。

---

## 3. RadixTrie：block 对齐的 radix（radix.rs:217-280）

```rust
// Radix trie that is heavily inspired by radix attention from sglang.  :217
// - 这个 trie 优化前缀缓存：
//   - 普通 radix trie 存离散值；这里插入 abc(xyz) 后 a(x) 和 ab(xy) 也能查到
//   - 每个 value 与 key 同长（:221-224）
//   - 节点存 last access time 和 reference count（:226-227）

pub struct RadixTrie {
    root: DefaultKey,                          // :237
    leaves: BTreeSet<(u64, NodeId)>,           // :240（叶子按 recency 递增排序）
    nodes: SlotMap<NodeId, TrieNode>,          // :243
    time: u64,                                 // :246（单调计数器，免系统调用）
    block_size: usize,                         // :249（所有块按此对齐）
}

impl RadixTrie {
    pub fn new(block_size: usize) -> Self { ... }        // :253
    pub fn find(&mut self, key: &[u32], blocks: &mut Vec<u32>) -> NodeId {  // :279
        // 找最长前缀，写 blocks，返回节点 id（可做 refcount++）
        // 会更新遍历节点的 access time
    }
}
```

- **block 对齐**：`block_size`（:249）—— 前缀以块为单位（非 token 级）。
- **叶子 recency 驱逐**：`leaves: BTreeSet<(u64, NodeId)>`（:240）按访问时间排序，
  驱逐取最旧叶子 —— 与 SGLang 的「叶子 + lock_ref」驱逐同思路。
- **refcount**（:226-227 注释 + find 的 NodeId 用途）：命中节点引用计数，释放回池。

---

## 4. 对照：TGI RadixTrie vs SGLang RadixCache vs vLLM

| 维度 | TGI v3 RadixTrie | SGLang RadixCache | vLLM prefix cache |
|---|---|---|---|
| 结构 | **radix trie**（block 对齐） | radix trie（token 级变长段） | 块哈希表 |
| 共享粒度 | block（block_size） | 任意 token 前缀 | 16-token 块 |
| 驱逐 | **叶子按 recency**（BTreeSet） | 叶子 + lock_ref + 策略 | LRU 队列 |
| 继承 | **源自 SGLang**（注释明说） | 原创 | 独立 |
| 实现 | Rust（SlotMap/BTreeSet） | Python | Python |

> **一句话**：TGI 把 SGLang 的 radix 思路搬进 Rust 服务端，但退回到 **block 对齐**
> （简化 + 与块式 KV 存储一致）—— 又一次「token 级 vs 块级」的权衡实例，
> 佐证「共享粒度是场景选择」（notes/48）。

---

## 5. 🗣 费曼检查点（TGI）

1. TGI 的 router 和后端矩阵各是什么？（Rust 服务 + 多后端）
2. v3 的 RadixTrie 和 SGLang 的差在哪？（block 对齐 vs token 级）
3. `leaves: BTreeSet<(u64, NodeId)>` 解决什么？（recency 驱逐）
4. `find` 返回 NodeId 的用途？（refcount++）
5. 为什么 TGI 选 block 对齐而不是 token 级？（简化 + 块式 KV 一致）
6. 这佐证了什么？（共享粒度是场景选择）

## 6. 遗留问题（下次继续）

- [ ] TGI router 的调度（Rust 实现细节）
- [ ] BackendV3 的 KV 存储（block_allocator）
- [ ] 八框架完整对照
- [ ] P7 面试复述
