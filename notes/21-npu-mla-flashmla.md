# NPU 版 MLA backend + FlashMLA 移植（P6 收尾）

> 仓库：`third_party/vllm-ascend`（v0.30.0.post2 时代）
> 定位：P6 收尾 —— **NPU 上的 MLA attention 怎么实现**，以及 GPU FlashMLA 在 NPU 侧的「移植」长什么样。
> 学习方式：只走一条线：**backend 选择（FlashMLA/QuantFlashMLA/A3 sink/FIA）→ AscendMLAAttention
> （KV cache 布局特化）→ 外部 FlashMLA wheel 的加载 → 与 GPU FlashMLA（notes/12）对照**。
> 行号全部对照 `third_party/vllm-ascend/` 实际源码核验。

---

> 🖼 配图：[图 11](35-diagrams.md)（CUDA→Ascend 映射）

## 0. 一句话结论

NPU 上的 MLA decode 有**四条路**：FlashMLA（外部 Ascend wheel）、QuantFlashMLA（FP8 版）、
A3 MLA sink（A3 专用）、FIA（FlashInfer-style 回退）。「NPU 移植 FlashMLA」不是把 CUDA kernel
翻成 AscendC，而是**约定同一套算子名（`fused_norm_rope_attn_rope_cast_*`），从一个外部 wheel
动态加载 NPU 实现** —— 接口不变、实现换后端，这正是「硬件插件」的思路。

---

## 1. backend 选择：四选一（mla_v1.py:534-567）

```python
flashmla_choices = {impl.use_flashmla for layer_names}
a3_choices = {impl.use_a3_mla_sink for layer_names}
if len(flashmla_choices) > 1 or len(a3_choices) > 1:
    raise ValueError("MLA layers in one attention group must use the same decode backend")
backend_name = "QuantFlashMLA" if first_impl.use_quant_flashmla else "FlashMLA"
# → "A3 MLA sink" / "FlashMLA" / "QuantFlashMLA" / "FIA"
```

- 一个 attention group 内所有 MLA 层**必须同一后端**（:538-539 直接报错）。
- `FlashMLAMetadataBuilder`（:560-567）：decode 元数据构建器，带 `attn_mask`（splitfuse 的）
  和 `adapter`（QuantFlashMLA 时）。
- **FIA 负责 prefill、FlashMLA 负责 decode**（`_build_external_flashmla` :569-603 注释
  "Keep FIA prefill metadata, but build decode inputs from device state"）——
  NPU 上 prefill 走 FIA 的 history gather，decode 走 FlashMLA。

---

## 2. FlashMLAImpl：调外部算子（attention/flashmla.py:263-364）

```python
class FlashMLAImpl:
    @classmethod
    def load(cls, config):
        available_ops = get_flashmla_ops()      # 从外部包拿 attention_op + metadata_op
        if available_ops is None:
            raise RuntimeError("FlashMLA requires cann_ops_transformer.ops.flash_mla and flash_mla_metadata. ...")
        attention_op, metadata_op = available_ops
        return cls(config, attention_op, metadata_op)

    def build_metadata(self, cache_seqlens, cu_seqlens_q, seqused_q=None):
        return self.metadata_op(cache_seqlens,
            num_heads_q=config.num_heads, num_heads_kv=FLASHMLA_NUM_KV_HEADS,  # 1
            cu_seqlens_q=..., max_seqlen_q=-1, max_seqlen_kv=-1,
            head_dim_qk=FLASHMLA_QK_DIM,       # 576
            head_dim_v=FLASHMLA_V_DIM,         # 512
            mask_mode=..., layout_q="TND", ...)

    def attention(self, q, k_cache, *, block_table, cache_seqlens, cu_seqlens_q, metadata, ...):
        output, lse = self.attention_op(q, k_cache,
            block_table=..., cache_seqlens=..., cu_seqlens_q=...,
            metadata=metadata, head_dim_v=512, softmax_scale=...,
            layout_q="TND", layout_kv=..., layout_out="NTD", ...)
```

- **元数据由设备侧算子生成**（`metadata_op`），不像 GPU FlashMLA 是 `get_decoding_sched_meta`
  单独 kernel —— 但语义相同（给 attention op 的调度信息）。
- 布局不同：NPU 用 **TND**（token×num_heads×head_dim，varlen 风格）输入、**NTD** 输出；
  GPU FlashMLA 是 `[batch, seq, heads, dim]` + block_table 分页（notes/12 §2）。
- `max_seqlen_q/kv = -1`：varlen 模式（由 cu_seqlens 决定长度）。

---

## 3. 外部 wheel 加载（third_party/flashmla/_load.py）

```python
def external_flashmla_root():
    for package in ("flash_mla_ascend", "vllm_ascend_kernels"):
        spec = find_spec(package)
        if spec is not None and (root / "_flashmla_C.so").is_file():
            return root

OPERATOR_NAMES = (
    "fused_norm_rope_attn_rope_cast_fwd",
    "fused_norm_rope_attn_rope_cast_decode",
)

def load_library():
    torch.ops.load_library(str(LIBRARY_PATH))   # 动态加载 NPU 版 extension
```

- **算子名与 GPU FlashMLA 完全一致**（`fused_norm_rope_attn_rope_cast_*`）——
  但实现来自 `flash_mla_ascend` / `vllm_ascend_kernels` 外部 wheel（NPU 二进制）。
- `third_party/flashmla/fused_norm_rope_attn_rope_cast.py`：`prefill` / `decode` 两个 Python
  包装（:15, :106）—— 对照 GPU 版（notes/12 §7）同名同结构。

---

## 4. AscendMLAAttention：KV cache 布局特化（mla_v1.py:174-293）

`class AscendMLAAttention(MLAAttention)`：

- `supports_pcp_dcp = True`（:185）：Ascend 支持 PCP+DCP（上游 gate 在类上，Ascend 选择 opt-in）。
- `_get_ascend_cache_layout`（:217-277）：把上游 `MLAAttentionSpec` 转成
  `AscendMLAAttentionSpec`，追加 Ascend 字段：
  - `num_query_heads / kv_lora_rank / qk_rope_head_dim`
  - `cache_sparse_sfa_turboquant / c8 / hif8`（SFA 的量化变体）
  - `store_on_host`（DSpark 草稿 KV 可放 host）
- `_get_kv_cache_format`（:295-…）：head_size / dtype / cache_dtype_str 三元组 ——
  NPU 的 MLA 缓存布局（含 FP8 变体）。
- DFlash 特化（:222-227）：草稿层保留完整 KV，窗口在 decode kernel 里应用
  （`FullAttentionManager.config()`，:206-207）。

---

## 5. 对照表：GPU FlashMLA（notes/12）vs NPU FlashMLA

| 维度 | GPU（flash_mla 仓库） | NPU（vllm-ascend 外部 wheel） |
|---|---|---|
| 算子名 | `fused_norm_rope_attn_rope_cast_fwd/decode` | **同名**（接口约定） |
| 实现 | CUTLASS/手写 CUDA kernel | 外部 `flash_mla_ascend` wheel（CANN 二进制） |
| 布局 | `[b, s, h, d]` + block_table 分页 | **TND varlen** 输入、NTD 输出 |
| 元数据 | `get_decoding_sched_meta` kernel | `metadata_op` 设备侧算子 |
| 调度 | split-KV + combine（notes/12 §A） | 由外部包负责（vllm 不干预） |
| 缓存格式 | 528B fp8 / 288B fp4 交错（V4.1） | 外部包支持（kv_cache 布局由 AscendMLAAttentionSpec 描述） |
| 集成 | vLLM 直接调 | vLLM 通过 `torch.ops.load_library` 动态加载 |

> 🔎 关键认知：**「移植」= 定义稳定的算子接口 + 换后端实现**。NPU 版不用重写
> vLLM 侧的任何调度/元数据逻辑 —— `FlashMLAImpl` 只要包装外部算子的 `attention_op` /
> `metadata_op`。这比逐行翻译 CUDA 便宜一个数量级，和 TileKernels 的「算法层复用」
> （notes/18）是同一个思想。

---

## 6. 完整链路（NPU MLA decode）

```
AscendMLAMetadataBuilder（mla_v1.py:457-…）
  → 选后端：FlashMLA / QuantFlashMLA / A3 sink / FIA（:534-567）
  → FlashMLAMetadataBuilder.build()（外部 metadata_op 或 FIA 元数据）
  → AscendMLAAttention.forward_mqa 类路径
  → FlashMLAImpl.attention() → attention_op（外部 wheel）
  → NTD 输出
```

- QuantFlashMLA 用 `adapter`（:552-559）：`return_softmax_lse` 在 DCP > 1 时开启
  （decode context parallel 需要 LSE 做后续通信）。
- graph 捕获限制（:576-577）：`retain_for_graph` 要求 decode-only batch。

---

## 7. 🗣 费曼检查点（P6 收尾）

1. NPU MLA decode 的四条路是什么？一个 group 内为什么必须统一？
2. `FlashMLAImpl.load()` 从哪拿算子？找不到会怎样？
3. NPU FlashMLA 的布局（TND/NTD）和 GPU 版（batch + block_table）差在哪？
4. 「NPU 移植 FlashMLA」到底移植了什么、没移植什么？（提示：接口 vs 实现）
5. `AscendMLAAttentionSpec` 比上游 spec 多了哪些字段？为什么需要？
6. prefill 为什么走 FIA 而不是 FlashMLA？
7. 这个外部 wheel + 动态加载的模式，和 DeepJIT 的运行时编译有什么异同？

## 8. 遗留问题（下次继续）

- [ ] `FlashMLAMetadataBuilder` 内部（外部 metadata_op 的调用细节）
- [ ] `QuantFlashMLAImpl`（FP8 版 adapter 的差异）
- [ ] FIA（FlashInfer-style）prefill 路径：为什么 NPU 用 FIA 做 prefill
- [ ] P7 面试复述：把 12-21 轮所有笔记的费曼检查点过一遍
