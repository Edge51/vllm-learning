# llama.cpp：GGUF 格式与 KV cache（文件层 + 缓存层）

> 仓库：`third_party/llama.cpp`（main，HEAD cecd42194）
> 定位：notes/46 的 §6 遗留 —— **GGUF 模型文件格式** + **llama_kv_cache 实现**，
> 与 vLLM 的 PagedAttention（notes/03）对照。
> 学习方式：只走一条线：**GGUF 文件布局（magic/kv/tensor_info/data）→ gguf_context →
> llama_kv_cache（cells/streams/slots）→ 与 PagedAttention 的对照**。
> 行号全部对照 `ggml/src/gguf.cpp` + `src/llama-kv-cache.h` 核验。
> 🖼 配图：[图 13](35-diagrams.md)（PagedAttention 映射，对照用）、[图 28](35-diagrams.md)（项目全景）

---


## 0. 一句话结论

GGUF 是 llama.cpp 的模型文件格式：**header（magic+version+n_kv+n_tensors）→ kv 元数据
列表 → tensor info 列表（名称/形状/类型/偏移）→ 对齐后的权重数据**。KV cache 用
**llama_kv_cache**：按 `kv_size`（n_ctx×层数）**预分配**，以 **cell**（一 token 一层）
为单位、按 sequence 组织成 **stream**，ubatch 通过 **slot_info**（token→cell 映射）写入
—— 是「预分配连续池 + 显式索引」，不是 vLLM 的「按需分块 + block table」。

---

## 1. GGUF 文件布局（gguf.cpp）

### 1.1 常量与 header（:42-43, :219-230）

```c
#define GGUF_MAGIC   "GGUF"        // 4 字节魔数（:42）
#define GGUF_VERSION 3             // 版本 3（:43）

struct gguf_context {              // :219
    uint32_t version;
    std::vector<struct gguf_kv> kv;              // 元数据键值对
    std::vector<struct gguf_tensor_info> info;   // tensor 信息
    size_t alignment;                            // 对齐（GGUF_DEFAULT_ALIGNMENT）
    size_t offset;                               // data 区相对文件头的偏移
    size_t size;                                 // data 字节数
    void * data;                                 // 权重数据指针
};
```

### 1.2 文件结构（读取端 :447-540）

```
[magic "GGUF"] [version u32] [n_tensors i64] [n_kv i64]
  → [kv 元数据 ×n_kv]（key + type + 值，可含数组）
  → [tensor_info ×n_tensors]（名称/维度/类型/偏移）
  → [对齐 padding] → [权重 data]
```

- **magic 校验**（:447-462）：读 4 字节比对 `GGUF_MAGIC`。
- **n_tensors / n_kv**（:472-473, :506-521）：文件先写数量，再写元素 —— 读取端
  先读数量再循环（:538）。
- **gguf_tensor_info**（:215-218）：内嵌 `ggml_tensor t`（名称/形状/类型，与运行时的
  tensor 同构）+ `offset`（相对 data 区起点，必须是 alignment 倍数）。
- **gguf_kv**（:133-140）：key + `is_array`/type + 数据 —— 存超参数（层数、head 数、
  上下文长度、tokenizer 等）。

> 一句话：**GGUF = 自描述的模型文件** —— 运行时 `gguf_init_from_file` 读 header 恢复
> 计算图结构，data 区按 offset 映射进内存（可 mmap），量化权重直接以 q4_0 等块布局存在。

---

## 2. llama_kv_cache（llama-kv-cache.h:20-…）

```c
class llama_kv_cache : public llama_memory_i {     // :20
    // slot_info：每个 ubatch 的 token→cell 索引（token[i] -> cells[idxs[i]]）:31-57
    struct slot_info {
        uint32_t s0, s1;                           // stream 范围
        std::vector<llama_seq_id> strm;            // 涉及的 sequence
        std::vector<idx_vec_t> idxs;               // 每 sequence 的 cell 索引
    };
    ...
    llama_kv_cache(uint32_t kv_size, uint32_t n_seq_max, ...);   // :99-121（预分配）
    // get_cells(seq_id)：某 sequence 的 cell 集合
    // store：按 head 位置把 k_cur/v_cur 写进 cache（:213）
    // find_slot：找一个能容纳 ubatch 的 cell 槽（:227）
};
```

- **预分配**：`kv_size`（≈ n_ctx × 层数）在初始化时就固定 —— 没有「按需分配 +
  回收」的动态池。
- **cell = 一个 token 一层的 KV**：以 token 粒度索引，按 sequence 分组（stream）。
- **slot_info**（:31-57）：每个 ubatch 算好「哪些 token 进哪些 cell」的映射
  （`token[i] -> cells[idxs[i]]`）—— 这是 llama.cpp 的「索引」机制。
- **find_slot**（:227）：找能容纳 ubatch 的 cell 槽 —— 有 cell 复用逻辑
  （前缀相同则复用 head），但架构上是**预分配池 + 显式槽管理**。

---

## 3. 对照：llama.cpp KV cache vs vLLM PagedAttention

| 维度 | llama.cpp | vLLM PagedAttention |
|---|---|---|
| 分配策略 | **预分配**（kv_size = n_ctx×层，一次性） | **按需分块**（FreeKVCacheBlockQueue） |
| 索引单位 | cell（token×层）+ slot_info 映射 | block（16 token）+ block table |
| 内存复用 | cell 前缀复用（find_slot） | 引用计数 + prefix cache |
| 序列组织 | stream（每 sequence 的 cell 集合） | block table（逻辑块→物理块） |
| 调度影响 | 单/小批（无连续批处理） | 连续批处理核心 |
| 目标 | 本地单用户 | 高并发 serving |

> **一句话**：llama.cpp 为「单序列/小批 + 极简」预分配连续 KV，vLLM 为「任意并发 +
> 共享前缀」动态分块。两者都做「前缀复用」（find_slot vs prefix cache），但前者
> 简单粗暴、后者精细调度 —— 场景决定复杂度。

---

## 4. 🗣 费曼检查点（GGUF / KV cache）

1. GGUF 文件的 4 段结构是什么？`gguf_context` 的 6 个字段各是什么？
2. `gguf_tensor_info` 的 offset 为什么必须对齐？data 区可以 mmap 的意义？
3. llama_kv_cache 的 cell/stream/slot_info 各是什么？
4. `find_slot` 和 vLLM 的 block 分配差在哪？
5. 为什么 llama.cpp 不需要连续批处理也能工作？（单用户场景）
6. 预分配 vs 按需分配的内存 trade-off？

## 5. 遗留问题（下次继续）

- [ ] llama.cpp 的 graph 优化（算子融合/内存复用）
- [ ] GGUF 的 tokenizer 序列化
- [ ] 三框架（llama.cpp/vLLM/SGLang）KV cache 三路对照总结
- [ ] P7 面试复述
