# NPU MLA 的 FIA 与 QuantFlashMLA 路径（P6 遗留补全）

> 仓库：`third_party/vllm-ascend`（releases/v0.34.0）
> 定位：notes/21 §7 遗留 —— **MLA 四路 decode backend 里的 FIA 与 QuantFlashMLA**：
> 当 FlashMLA wheel 不可用（无算子/不支持 head 数）时走什么路径、FP8 cache 怎么做量化缩放。
> 学习方式：只走一条线：**backend 选择（四路）→ FIA（无 FlashMLA 时的降级）→
> QuantFlashMLA（FP8 cache 的量化/反量化）**。
> 行号全部对照 `vllm_ascend/attention/mla_v1.py`（v0.34.0）核验。

---

> 🖼 配图：[图 7](35-diagrams.md)（vLLM-Ascend 插件架构）、[图 11](35-diagrams.md)（CUDA→Ascend 映射）

## 0.1 全景图（四路选择 + QuantFlashMLA 量化补偿）

> 🖼 渲染图：![图 26](</slides/diagrams/fig26.png>)

```mermaid
flowchart TD
    subgraph 选择["四路 backend 选择（mla_v1.py:480-513）"]
        C1["A3 sink（A3 硬件）"] -->|"是"| S1["用 A3MLAAdapter"]
        C2["FlashMLA wheel 可用？<br>head 数匹配 且 已装"] -->|"是"| S2["FlashMLA / QuantFlashMLA"]
        C2 -->|"否"| S3["FIA（NPU 原生降级）"]
    end

    S1 --> G["group 内必须同一条路<br>（不同层混用 → ValueError）"]
    S2 --> G
    S3 --> G

    subgraph QF["QuantFlashMLA（FP8 cache 量化）"]
        W["写入：prefill 后写 cache"]
        W --> W1["latent(512): ×fak_descale_reciprocal<br>静态 scale 量化 → fp8"]
        W --> W2["RoPE(64): unit scale<br>直接 cast fp8"]
        R["读取：decode query"]
        R --> R1["q_rope ÷ kv_descale（补偿 unit-scale RoPE）"]
        R1 --> R2["cat(q_nope, q_rope) 576 维<br>→ npu_dynamic_quant（每 token/head 一个 scale）"]
        W1 --> K["c_KV(FP8 cache)"]
        W2 --> K
        K --> M["FlashMLA/外部算子 576 维点积<br>等效应用 k_descale"]
        R2 --> M
    end
```

---

## 0. 一句话结论

MLA decode 有四条路（FlashMLA / QuantFlashMLA / A3 sink / FIA），由「FlashMLA wheel 是否
可用 + 是否量化 cache + 是否 A3 硬件」决定；**FIA**（`npu_fused_infer_attention_score`）
是 FlashMLA 不可用时的 NPU 原生降级路径，靠「先算完整 history attention 再拼分块」规避
FlashMLA 对 query 布局的假设；**QuantFlashMLA** 在 FlashMLA 基础上加一层**量化适配**
（latent 按静态 scale 量化进 cache、decode query 用 `k_descale` 补偿），让 FP8 cache 的
量化缩放与 FlashMLA 的 576 维点积语义对齐。

---

## 1. 四路 backend 选择（:480-513）

```python
flashmla_choices = {impl.use_flashmla for name in layer_names}
a3_choices = {getattr(impl, "use_a3_mla_sink", False) for name in layer_names}
self.use_a3_mla_sink = True in a3_choices
if len(flashmla_choices) > 1 or len(a3_choices) > 1:
    raise ValueError("MLA layers in one attention group must use the same decode backend")
backend_name = "QuantFlashMLA" if first_impl.use_quant_flashmla else "FlashMLA"
logger.info("MLA decode backend for group starting at %s: %s",
            layer_names[0],
            "A3 MLA sink" if self.use_a3_mla_sink else
            backend_name if True in flashmla_choices else "FIA")
```

- **选择顺序**：A3 sink（A3 硬件）> FlashMLA/QuantFlashMLA（wheel 可用）> **FIA**（兜底）。
- **group 一致性硬约束**：同一 attention group 内所有层必须同一条路（:488-489）——
  因为 backend 状态（`flashmla_state`）按 group 建。
- 是否走 FlashMLA 由 `use_flashmla` 决定（:1246-1260）：
  `num_heads * query_gather_size in MLA_FLASH_SUPPORTED_Q_HEADS and get_flashmla_ops() is not None`
  —— head 数匹配 **且** 外部 FlashMLA wheel 已装。两者缺一 → FIA。

---

## 2. FIA：FlashMLA 不可用时的 NPU 原生路径

### 2.1 语义（:516-534）

```python
def _build_external_flashmla(self, common_prefix_len, common, *, retain_for_graph=False):
    """Keep FIA prefill metadata, but build decode inputs from device state."""
    ...
    if self.num_prefills:
        # FIA's existing history gather needs exact host prefill lengths.
        self.query_lens = (common.query_start_loc_cpu[1:] - common.query_start_loc_cpu[:-1])[:common.num_reqs]
        self.seq_lens = common._seq_lens_cpu if common._seq_lens_cpu is not None else common.seq_lens_cpu
        if self.seq_lens is None:
            raise RuntimeError("FIA prefill requires the runner's CPU sequence lengths")
        prefill = self.build_prefill_metadata(common_prefix_len, common)
```

- **名字**：`_build_external_flashmla` —— 即使用 FlashMLA 布局但由**外部算子**
  （`npu_fused_infer_attention_score`）执行。
- **关键差异**：FIA 的 prefill（history gather）需要**精确的 host 侧 seq_len**
  （`:529`）—— 因为它不能像 FlashMLA 那样从 device state 推断，所以必须保留
  CPU 镜像（`query_start_loc_cpu`、`_seq_lens_cpu`）。

### 2.2 FIA 的 seq_len padding 限制（:610-635）

```python
FIA_SEQ_LEN_LIMIT = 16
need_padding = (
    num_reqs_pad_size != 0
    and len(common_attn_metadata.actual_seq_lengths_q) > num_reqs
    and common_attn_metadata.actual_seq_lengths_q[num_reqs] - actual_seq_lengths_q[-1] > FIA_SEQ_LEN_LIMIT
)
if need_padding:
    padding_seq_len_q = common_attn_metadata.actual_seq_lengths_q[num_reqs:...]
    interpolated = np.round(np.linspace(start_val, end_val, num_step + 1)[1:]).astype(int)
    actual_seq_lengths_q = actual_seq_lengths_q + interpolated
```

- `npu_fused_infer_attention_score` 要求 **每个 request 的 seq_len ≤ 16**（FIA 的
  varlen 布局假设），超了就**线性插值**把 padding 请求的 seq_len 摊开 —— 满足算子
  约束又不破坏 varlen 语义。
- 这是「算子约束反推 host 侧数据整理」的典型例子：FlashMLA 的 metadata builder
  不需要这东西，FIA 需要。

---

## 3. QuantFlashMLA：FlashMLA + FP8 cache 量化

### 3.1 总览

QuantFlashMLA = 用 `QuantFlashMLAImpl` 包一层适配（:499-507），核心是**让 FP8 KV cache
的量化缩放与 FlashMLA 的点积语义一致**：
- 写入侧：latent（c_KV）按**checkpoint 静态 scale** 量化，positional（RoPE）直接
  FP8 cast（保持 unit scale）。
- 读取侧：decode query 先除以 `k_descale` 再量化（`_quantize_flashmla_query` :111-114），
  等效于「对完整的 576 维点积应用 k_descale」（:1908 注释）。

### 3.2 写入侧（prefill 后写 cache，:1716-1760）

```python
kv_c_normed = self.kv_a_layernorm(kv_c.contiguous())
...
if self.use_quant_flashmla:
    # QuantFlashMLA applies k_descale to the complete 576-wide dot.
    cache_k_nope = torch.mul(kv_c_normed.to(self.fak_descale_reciprocal.dtype),
                             self.fak_descale_reciprocal).to(kv_cache[0].dtype)  # latent: 静态 scale 量化
    cache_k_pe = k_pe.to(kv_cache[1].dtype)                                    # RoPE: 原始 FP8 cast
```

- **latent 切片**（512 维）：先乘 `fak_descale_reciprocal`（checkpoint 静态 scale 的
  倒数）再转 FP8 —— 用**每张量一个 scale** 量化。
- **RoPE 切片**（64 维）：直接 `.to(fp8)` —— 保持 unit scale（不乘 scale）。
- 为什么分开：FlashMLA 的 cache 里 RoPE 是 unit scale（notes/12 §6），QuantFlashMLA
  保持这一约定，只在 latent 上做 checkpoint scale。

### 3.3 读取侧（decode，:111-114 + :1908 注释）

```python
def _quantize_flashmla_query(q_nope, q_rope, kv_descale):
    # The cache stores RoPE at unit scale. Compensate before computing one
    # dynamic scale per token/head across all latent and positional channels.
    q_rope = (q_rope.float() / kv_descale).to(q_nope.dtype)
    return torch_npu.npu_dynamic_quant(torch.cat((q_nope, q_rope), dim=-1),
                                       dst_type=torch.float8_e4m3fn)
```

- decode 时 query 整体（nope + rope 拼成 576 维）做**动态量化**（每 token/head 一个
  scale）；因为 cache 里 latent 已乘过 `fak_descale_reciprocal`，query 侧除以
  `kv_descale` 补偿，让**乘积恢复原始数学值** —— 等效于对 576 维点积统一应用
  k_descale（:1908：「QuantFlashMLA applies k_descale to the complete 576-wide dot」）。

### 3.4 前置约束

```python
if self.use_quant_flashmla and not (cache_kv_c.dtype == cache_k_pe.dtype == torch.float8_e4m3fn):
    raise ValueError("QuantFlashMLA prefill history requires FP8 latent and positional cache.")
# (:1699)
if self.fak_descale_reciprocal.numel() != 1:
    raise ValueError("QuantFlashMLA requires a single per-tensor latent KV scale")
# (:1406-1407)
```

- FP8 cache 前提（latent + positional 都 e4m3fn）。
- **单 per-tensor scale** 前提（`fak_descale_reciprocal` 必须 1 个元素）—— 因为
  FlashMLA 的 576 维点积里只能乘一个统一 scale（:1406-1407）。这是 QuantFlashMLA 与
  block-scale 格式不兼容的原因。

### 3.5 writer workspace（:1400-1437）

- 量化 cache 的写入走「dense PROLOG workspace」：`block_size =
  min(AscendMLABackend.get_supported_kernel_block_sizes())`（量化版用 backend kernel
  几何，非量化的才用 `min(block_size, PROLOG_V3_MAX_BLOCK_SIZE)`）。
- writer 的 ABI 要求**稠密 per-channel scale 向量**，而 QuantFlashMLA 只有一个
  per-tensor scale —— 用 `reshape(1).expand(kv_lora_rank)` 广播填满（:1417-1419）。
- 这解释了「为什么量化路径要单独 workspace」：scale 布局不同 + 按 slot 散射写入。

---

## 4. 🗣 费曼检查点（FIA / QuantFlashMLA）

1. MLA decode 四路 backend 的选择顺序？group 一致性为什么是硬约束？
2. `use_flashmla` 为真的两个条件是什么？（head 数匹配 + wheel 已装）
3. FIA 和 FlashMLA 的 metadata 差异在哪？为什么 FIA 需要 host 侧 seq_len？
4. FIA 的 16 token 限制怎么处理？（padding 插值）
5. QuantFlashMLA 写 cache 时 latent 和 RoPE 各怎么量化？为什么分开？
6. decode query 为什么要除以 kv_descale？和「576 维点积应用 k_descale」什么关系？
7. QuantFlashMLA 为什么必须单 per-tensor scale？和 block-scale 为什么不兼容？

## 5. 遗留问题（下次继续）

- [ ] `npu_fused_infer_attention_score` 的算子语义（TND varlen ≤16 的来历）
- [ ] `A3MLAAdapter`（A3 sink）的具体机制
- [ ] `FlashMLAMetadataBuilder` 的 TND 布局细节（与图 5/图 46 的衔接）
- [ ] P7 面试复述（90 题 + 笔记 12-32 的费曼检查点）
