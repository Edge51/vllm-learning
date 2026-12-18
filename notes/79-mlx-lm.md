# mlx-lm：Apple 的推理框架（MLX 统一内存 + 量化 KV cache）

> 仓库：`third_party/mlx-lm`（main，HEAD bd0c171）
> 定位：第六框架视角 —— Apple MLX 生态（与 GPU/CUDA 系完全不同的计算模型）。
> 学习方式：只走一条线：**MLX 数组框架（统一内存）→ KV cache 实现
> （KVCache/QuantizedKVCache/ConcatenateKVCache）→ 与 CUDA 系框架的对照**。
> 行号全部对照 `mlx_lm/models/cache.py` 核验。
> 🖼 配图：[图 13](35-diagrams.md)（PagedAttention，对照用）、[图 31](35-diagrams.md)（框架总览）

---


## 0. 一句话结论

mlx-lm 跑在 **MLX**（Apple 的统一内存数组框架）上：CPU/GPU 共享同一块内存，
**没有显存/HBM 的搬运边界**。它的 KV cache 也因此简单：`KVCache` 按 `step=256`
**预分配大块 + offset 写入**（没有分页/块表）；还提供 **`QuantizedKVCache`**（64 组
8/4-bit 量化 KV）省内存。这是「单机统一内存」场景的极简答案 —— 与 CUDA 系的分页
/树/池设计对比鲜明。

---

## 1. MLX 与统一内存（为什么设计会不同）

- **MLX**：Apple 的数组框架，CPU/GPU **统一内存**（Apple Silicon 共享内存）。
- 后果：
  - **没有 host↔device 拷贝**（不像 CUDA 的 H2D/D2H）—— 调度/执行边界消失。
  - **没有显存预算**问题到「分页」级别 —— 内存够就直接放。
  - 单机场景（Apple Silicon），不做多机/集群 —— 调度器需求低。
- 所以 KV cache 不需要 PagedAttention 的分块，也不需要 RadixCache 的树。

---

## 2. KVCache：预分配 + offset 写入（cache.py:339-400）

```python
class KVCache(_BaseCache):
    step = 256                                        # :341（预分配步长）

    def update_and_fetch(self, keys, values):         # :346
        prev = self.offset
        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:
            # 空间不够 → 预分配新块（step 对齐，保留已写部分）:350-363
            n_steps = (self.step + keys.shape[2] - 1) // self.step
            k_shape = (B, n_kv_heads, n_steps * self.step, k_head_dim)
            new_k = mx.zeros(k_shape, keys.dtype)
            ...
            self.keys = mx.concatenate([self.keys, new_k], axis=2)   # :360
        self.offset += keys.shape[2]                  # :365
        self.keys[..., prev:self.offset, :] = keys    # :366（写入新段）
        return self.keys_and_values()                 # :368

    def keys_and_values(self):                        # :370
        # 只返回已写的部分（offset 截断）
        if self.offset < self.keys.shape[2]:
            return self.keys[..., :self.offset, :], ...
        return self.keys, self.values
```

- **预分配 + 追加**：空间不够就扩块（step=256 对齐），否则直接 `offset` 写 ——
  没有分页、没有 block table。
- **返回已写部分**（:370-374）：attention 只看 `[:offset]` —— 简单的长度截断。
- **trim**（:380-383）：裁剪 offset（支持 prompt caching 的「重算到某点」）。

---

## 3. QuantizedKVCache：量化 KV（cache.py:252-…）

```python
class QuantizedKVCache(_BaseCache):
    step = 256
    def __init__(self, group_size: int = 64, bits: int = 8):   # :257
        ...
    def update_and_fetch(self, keys, values):                  # :261
        el_per_int = 8 * mx.uint32.size // self.bits           # :264
        shape = (B, n_kv_heads, new_steps)                     # :265
        ...
        # 量化存：group_size 个元素共享 scale（int 打包）
```

- **group_size=64 / bits=8/4**：每 64 个 KV 元素共享一个 scale，量化后按 int 打包
  存储 —— 与 DeepSeek 的 FP8 block scale 思路同源，但更激进（可到 4-bit）。
- **to_quantized**（KVCache:392-398）：运行时把普通 cache 转量化（省内存）。

---

## 4. 对照：mlx-lm vs CUDA 系框架的 KV cache

| 维度 | mlx-lm | vLLM | SGLang | llama.cpp |
|---|---|---|---|---|
| 内存模型 | **统一内存**（无拷贝） | 显存/HBM | 显存/HBM | 系统内存 |
| KV 管理 | **预分配 + offset** | 分块 + block table | token 池 + 树 | 预分配 cell |
| 量化 KV | **内置 QuantizedKVCache**（4-8bit） | FP8 KV（V4.1 等） | — | — |
| 并行 | 单机 | 5D 并行 | 多机 | 单机 |
| 目标 | Apple Silicon 单机 | 数据中心 | 数据中心 | 本地 |

> **一句话**：mlx-lm 是「统一内存单机」的极简答案 —— 没有分页/树/池，预分配 +
> offset 就够；量化 KV 是它的内存杀手锏。CUDA 系框架的一切复杂度（分页/调度/驱逐）
> 都源于「显存稀缺 + 多卡共享」—— 内存模型决定设计。

---

## 5. 🗣 费曼检查点（mlx-lm）

1. MLX 的统一内存对 KV cache 设计意味着什么？
2. `KVCache.update_and_fetch` 怎么扩块？（step=256 对齐 + 保留已写）
3. `keys_and_values` 为什么只返回 `[:offset]`？
4. QuantizedKVCache 的 group_size/bits 是什么？（每 64 元素共享 scale）
5. 为什么 mlx-lm 不需要 PagedAttention/RadixCache？（无显存稀缺 + 单机）
6. 「内存模型决定设计」怎么理解？（对比 CUDA 系）

## 6. 遗留问题（下次继续）

- [ ] mlx-lm 的量化（mx.quantize 机制）
- [ ] MLX 的 lazy evaluation（图构建）
- [ ] mlc-llm（TVM 编译系）对照
- [ ] P7 面试复述
