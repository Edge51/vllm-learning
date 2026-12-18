# lmdeploy：第四框架视角（TurboMind + PyTorch BlockTrie）

> 仓库：`third_party/lmdeploy`（main，HEAD 8dd3d225）
> 定位：学习项目的**第四个框架** —— lmdeploy（OpenMMLab 系 serving 引擎）。
> 学习方式：只走一条线：**双引擎结构（TurboMind C++ / PyTorch）→ PyTorch 引擎的
> paging 层 → BlockTrie（块级基数树）→ 在「块哈希 vs token 级树」谱系中的位置**。
> 行号全部对照 `lmdeploy/pytorch/paging/block_trie/trie.py` 核验。
> 🖼 配图：[图 31](35-diagrams.md)（五框架总览）、[图 27](35-diagrams.md)（SGLang Radix 树，对照用）、[图 13](35-diagrams.md)（PagedAttention 块映射）、[图 28](35-diagrams.md)（项目全景）

---


## 0. 一句话结论

lmdeploy 提供**两代引擎**：TurboMind（C++ 高性能）和 PyTorch（灵活调试/新模型）。
它的 PyTorch 引擎用 **BlockTrie**（块级基数树）做前缀缓存 —— **每节点是一个固定
block（block_size 个 token）**，介于 vLLM（纯块哈希表）和 SGLang（token 级变长段树）
之间：**树的共享能力 + 块的固定形状**。这是「前缀缓存谱系」的中间档。

---

## 1. 双引擎结构（lmdeploy/）

```
lmdeploy/
├── turbomind/     # TurboMind：C++ 引擎（class TurboMind :107 / TurboMindInstance :572）
├── pytorch/       # PyTorch 引擎（paging/scheduler/engine）
└── serve/         # 服务层
```

- **TurboMind**（turbomind.py:107）：C++ 核心（weight 转换、KV cache、attention
  kernel），Python 只做配置和转发；`TurboMindInstance`（:572）按 cuda_stream 建实例。
- **PyTorch 引擎**：`pytorch/paging/` 完整实现了调度/分页/前缀缓存 —— 用 PyTorch
  生态（flash_attn、deep_gemm 第三方绑定），新模型落地快。
- 两个引擎共享配置模型（`TurbomindEngineConfig`，:127-140）—— 同一模型可在
  TurboMind（性能）或 PyTorch（灵活）下跑。

---

## 2. PyTorch 引擎的 paging 层（pytorch/paging/）

```
paging/
├── block_trie/    # BlockTrie（块级基数树，本轮主角）+ node/lifecycle
├── block_manager/ # 逻辑块管理
├── scheduler.py   # 调度器
├── state_manager.py / seq_states/
├── eviction_helper/  # 驱逐（recompute 等策略）
└── kv_load/save_coordinator.py   # PD 分离的 KV 转移
```

- 组件与 vLLM/SGLang 对应：block_trie ≈ SGLang radix_cache，block_manager ≈
  vLLM block_pool，scheduler ≈ 两者 scheduler，eviction ≈ 叶子驱逐。
- `decode_checkpoint.py` 用 block_trie 的 `state_checkpoints` 做检查点（:69-119）——
  SSM/循环模型的前缀状态也能复用。

---

## 3. BlockTrie：块级基数树（trie.py:128-…）

```python
class BlockTrie:
    """Prefix-cache facade for trie KV reuse and SSM state reuse.
    调度流：match(seq) 试探复用前缀 → scheduler 准入 → allocate(seq) 挂上新块 →
    evict() 在压力下释放树拥有的叶子。"""
    def __init__(self, *, allocator, block_size, enabled, checkpoint_state_manager=None):
        self.block_size = block_size                       # :153（每节点一个块的 token 数）
        self._roots: dict[str, Node] = dict()              # :170（按 adapter 分区根）
        self._checkpoint_index = StateCheckpointIndex(self.block_size, self._hash_block)
        self._kv_lifecycle = KVBlockLifecycle(...)         # KV 引用事务 + 叶子驱逐
```

- **节点 = 一个 block**：`match`/`insert` 的粒度是 `block_size` 个 token
  （:242-261 循环按 block_size 步进）—— 与 SGLang 的变长段不同，节点是**定长块**。
- **adapter 分区**（`_roots: dict[str, Node]`，:170）：不同 LoRA/adapter 用不同根
  树 —— 与 SGLang 的 `extra_key` 同思路（隔离）。
- **KVBlockLifecycle**：树拥有的 KV 块的引用计数 + 叶子驱逐（`evict()`）——
  兼具 vLLM 的 ref_cnt 和 SGLang 的叶子驱逐。
- **checkpoint 支持**（:162-167）：SSM 状态也可按精确 step 稀疏发布（循环模型
  的前缀复用，超出普通 attention 的范畴）。

---

## 4. 前缀缓存谱系：四框架定位

| 框架 | 结构 | 共享粒度 | 特点 |
|---|---|---|---|
| vLLM | 块哈希表 | **固定块**（16 token） | 简单、可预测 |
| **lmdeploy** | **块级基数树** | **固定块**（block_size token） | 树结构 + 固定块形状（中间档） |
| SGLang | 变长段基数树 | **任意 token 段** | 共享最细、调度最复杂 |
| llama.cpp | 预分配池 + cell 复用 | 连续段 | 最简单（无调度器） |

> **一句话**：lmdeploy 的 BlockTrie 是「vLLM 的块 × SGLang 的树」的杂交 —— 想要
> 树的前缀复用能力，又不想放弃固定块的 CUDA graph/调度可预测性。它的「块大小」
> 就是块哈希和 token 级之间的旋钮。

---

## 5. 🗣 费曼检查点（lmdeploy）

1. lmdeploy 的双引擎各是什么？TurboMind 和 PyTorch 引擎分别适合什么？
2. BlockTrie 的节点粒度是什么？和 SGLang 的变长段差在哪？
3. `_roots: dict[str, Node]` 解决什么？（adapter 隔离）
4. BlockTrie 的 evict 和 vLLM 的 ref_cnt、SGLang 的叶子驱逐什么关系？
5. 四框架在前缀缓存谱系里的位置？（块哈希 / 块树 / token 树 / 预分配池）
6. 为什么 lmdeploy 选「块树」而不是「token 树」？（固定块的可预测性）

## 6. 遗留问题（下次继续）

- [ ] TurboMind C++ 引擎的 kernel 层（weight 转换/attention）
- [ ] lmdeploy 的 scheduler（PyTorch 引擎调度细节）
- [ ] 四框架完整对照总结（架构/前缀/调度/量化）
- [ ] P7 面试复述
