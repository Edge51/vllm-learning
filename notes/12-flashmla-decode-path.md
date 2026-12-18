# FlashMLA decode 路径源码漫游（源码核验版）

> 仓库：`third_party/FlashMLA`（upstream，2026.09.30 布局：V4.1 交错 KV cache）
> 学习方式：只走一条小路径 —— **Python 接口 → torch.ops → C++ 入口 → split-KV 调度 → kernel → combine**。
> 本文所有行号都对着 `third_party/FlashMLA/` 实际源码核验过，请边读边对照。

---

## 0. 一句话结论

FlashMLA 对外暴露 **4 个 forward 算子 + 2 个融合算子**（`api.cpp`），decode 路径的核心技巧是
**split-KV**：把 KV 序列按 SM 数量切成多段、每段独立算 partial output/LSE，再用
log-sum-exp 合并 —— 因为 decode 的并行度不在 batch 而在 KV 长度上。

---

## 1. 算子清单：csrc/api/api.cpp（全部行号已核验）

| 算子 | api.cpp 行 | 用途 |
|---|---|---|
| `sparse_decode_fwd` | :8 | 稀疏（top-k 索引）decode |
| `dense_decode_fwd` | :9 | 稠密 decode |
| `sparse_prefill_fwd` | :10 | 稀疏 prefill |
| `dense_prefill_fwd` | :11 | 稠密 prefill（CUTLASS FMHA） |
| `fused_norm_rope_attn_rope_cast_fwd` | :12 | 融合 prefill：Q norm→Q rope→attn→O rope→cast fp8 |
| `fused_norm_rope_attn_rope_cast_decode` | :13 | 融合 decode（同一组动作，decode 版） |

- 注册用 `STABLE_TORCH_LIBRARY`（:7），实现注册在 `STABLE_TORCH_LIBRARY_IMPL(..., CUDA, ...)`（:24-36）。
- 每个算子带 `TORCH_BOX` 包装，绑定到 `interfaces.h` 里声明的 C++ 函数。
- `PyInit__flashmla_C`（:39-43）只为了 vLLM 能把 `_flashmla_C` 当模块 import；真正的注册走 torch.ops。

> 🔎 读代码时注意：这是 **abi3 单轮子** 的设计（`__init__.py` 用 `torch.ops.load_library`
> 加载 `_flashmla_C*.so`，`setup.py:219` 附近注释说明走 CPython Limited API）。

---

## 2. Python 侧分派：flash_mla/flash_mla_interface.py

`flash_mla_with_kvcache()`（:59 起）是唯一入口，分派逻辑在 :188-207：

```python
if topk is not None:          # 给了 indices → 稀疏
    ... flash_mla_cuda.sparse_decode_fwd(...)   # :192-200
else:                         # 稠密：必须给 block_table + cache_seqlens
    ... flash_mla_cuda.dense_decode_fwd(...)    # :202-206
```

- `topk = indices_in_kvcache.shape[-1] if indices_in_kvcache is not None else None`（:143）
- `sched_meta`（`FlashMLASchedMeta`，:13 起）只初始化一次：第一次调用做 shape 校验并建
  `config`，之后每次调用核对 `config` 与输入一致（:153-186），不一致就 assert。
- 返回 `(out, softmax_lse)`，并把新的 `tile_scheduler_metadata` / `num_splits` 存回
  `sched_meta` 复用（:208-209）—— 这就是「每请求按需选 kernel、元数据跨调用复用」。

### KV cache 布局（同一文件 docstring，:105-141，全部核验）

| 模型 | 每 token 字节 | 构成 |
|---|---|---|
| V3 / V3.1 / V3.2 bf16 | 1152 | 512 NoPE + 64 RoPE，各 bf16 |
| V3.2 FP8（head_dim=576） | 656 | 512 B fp8 NoPE + 16 B 4×fp32 scale + 128 B bf16 RoPE |
| V3.2 NVFP4（SM100） | 352 | 256 B e2m1 NoPE + 64 B fp8 RoPE + 32 B scale |
| V4（head_dim=512） | 584 | 448 B fp8 NoPE + 64 B bf16 RoPE + 8 B scale（7+1 pad） |
| V4.1 | 528 | 512 B fp8（**RoPE 也量化了**）+ 16 B e8m0 scale |
| V4.1 fp4（extra cache） | 288 | 256 B e2m1 + 32 B e4m3 scale |

⚠️ **V4.1 是交错布局（interleaved）**：每个 token 的数据后面紧跟自己的 scale；
V4 是「整个 page 的数据行在前、scale 行在后」。字节数没变 —— 旧布局写进新 kernel
**不会报错，会被误读**（interface.py:163-165 明确写了这句）。

> 这就是 deck 第 17 页「布局决定字节数、写错不报错只误读」的源码出处。

---

## 3. C++ 入口：csrc/api/dense_decode.cpp（稠密 decode）

完整读一遍（248 行），主干：

1. **架构检查**（:24-28）：`Arch arch = Arch(); if (!arch.is_sm90a())` 直接报错 ——
   稠密 decode 目前只支持 SM90a（H100 及同代）。
2. **形状检查**（:54-67）：
   - `head_size_k` 只接受 **576 或 512**（:58），`head_size_v` 只接受 512（:59）
   - `page_block_size` 必须 64（:65）
   - `num_heads_q % num_heads_k == 0`（:67）→ GQA 分组成立
3. **reshape**（:74-78）：把 q 从 `[b, s_q, h_q, d]` 展成 `[b, s_q*h_q/h_k, h_k, d]`，
   即每个 K 头对应一组 Q 头，变成「MQA 形态」方便 kernel 复用 KV。
4. **split 数计算**（:79）：
   ```cpp
   int num_sm_parts = std::max(arch.num_sms / num_heads_k / ceil_div(seqlen_q_ori*num_heads_q/num_heads_k, 64), 1);
   ```
   即按 SM 数 / KV 头数 / (每个 KV 头承载的 Q 行数÷64) 算分段数 —— 目标是把 KV 切成
   足够多段喂满 SM。
5. **调度元数据**（:104-132）：首次调用（没传 metadata）时分配
   `tile_scheduler_metadata[num_sm_parts][DecodingSchedMetaSize/4]` 和
   `num_splits[batch+1]`，调 `run_get_decoding_sched_meta_kernel`。
   关键：`topk == -1`（:115 注释）→ 选 **稠密调度器**，读 `seqlens_k` 而不是索引。
6. **主 kernel**（:184-202）：按 dtype（bf16/half）× head_size（576/512）四选一，
   调 `legacy::sm90::decode::dense::run_flash_splitkv_mla_kernel`。
   → 每一段产生 partial `out_accum[lse_accum]`（:173-180，`total_num_splits = batch + num_sm_parts`）。
7. **combine kernel**（:204-234）：把 partial 合并成最终 out/lse，再 reshape 回
   `[b, s_q, h_q, d_v]`（:236-245）。

> 🔎 注意主 kernel 在 `legacy/sm90/` 下 —— 当前主线 kernel 是 sm100 的 V4.1 版
> （`sparse_decode.cpp` 里 V4.1 走 `sm100/decode/sparse/head64/`），sm90 的 dense 版保留在
> legacy 供 V3/V3.2 用。这是「两代架构并存」的直接证据。

---

## 4. 调度元数据 kernel：get_decoding_sched_meta.cu

`smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu`：

- **1 个 block、32 线程**（:30-31 注释）—— 单 warp 贪心分配。
- 每个 request 算 `num_blocks = ceil(s_k / block_size_topk)`（:51-53），累计
  `total_num_blocks`，然后按「块数比例」把 block 分到 `num_sm_parts` 个 partition，
  写 `DecodingSchedMeta`（`params.h:102-113`，32 字节：`begin/end_req_idx`、
  `begin/end_block_idx`、`begin_split_idx`、首尾 request 是否被切开）。
- 输出 `num_splits_ptr[batch+1]`（累积 split 计数）—— combine kernel 靠它知道
  每个 batch 的 partial 范围。

> 这就是 `DecodingSchedMeta` 的结构：一个 partition = 一段 request 范围 × 一段 block 范围，
> 首尾 request 可能被跨 partition 切开（`is_first_req_splitted`）。

---

## 5. combine kernel：smxx/decode/combine/combine.cu（核验重点）

第 43-186 行是主 kernel `flash_fwd_mla_combine_kernel`，对照 deck 第 16 页：

- **grid**：`[b, s_q, ceil(h_q/8)]`，每个 block 处理 8 个头（`BLOCK_SIZE_M=8`，:225），
  一个 warp 一个头（`NUM_THREADS = 8*32`，:226，:48）。
- **提前退出**：`my_num_splits == 1` 直接 return（:67-69）—— 只切了一段就不用合并。
- **两阶段合并**（:110-148）：
  1. 每 warp 取本头各 split 的 LSE → warp 内 `__shfl_xor_sync` butterfly 求 `max_lse`
  2. `sum_lse = Σ exp2(lse_i - max_lse)`，`global_lse = log2(sum_lse) + max_lse`（:127）
  3. scale = `exp2(lse_i - global_lse)` 存 shared memory（:146）
  4. 加权累加 partial out（:160-174）
- **attn_sink**（:131-142）：把 sink token 当作一个额外的「伪 split」参与 LSE 合并：
  `global_lse += log2(1 + exp2(attn_sink - global_lse))`；`+inf` sink 让输出全零，
  `-inf` 无效果 —— 对应 interface 里 `attn_sink` 的语义。
- **PDL 重叠**（:229-241）：用 `cudaLaunchKernelEx` +
  `cudaLaunchAttributeProgrammaticStreamSerialization` 启动，`cudaGridDependencySynchronize()`
  （:88）等上一个 MLA kernel —— 两个 kernel 在同一流上串行但免了 launch 间隙。

### 192/224/256 桶阶梯（:189-220）

`MLA_NUM_SPLITS_SWITCH` 把 split 数按 32/64/96/128/160/**192/224/256** 分桶做模板实例化。
注释（:189-190）说明：GPU 的 SM 足够多时可以要 >160 个 split，不加桶会触发
`KU_ASSERT` —— 这是 upstream #199 的修复。**deck 第 16 页「桶阶梯 192/224/256」出处在这。**

---

## 6. KV cache 格式：csrc/cuda_kernels/kv_cache_format.h（核验重点）

88 行，核心是 `KVCacheFormat<MT>` 模板（:15-44）：

```cpp
static constexpr bool IS_INTERLEAVED = MT == ModelType::V41 || MT == ModelType::V41_FP4;  // :24
static constexpr int BYTES_PER_TOKEN = ...;  // 656 / 584 / 528 / 288 / 352（:40）
static_assert(!IS_INTERLEAVED || BYTES_PER_TOKEN == QUANT_BYTES + NUM_SCALES_EACH_TOKEN*SCALE_BYTES);  // :43
```

- `D_QK`：V32/NVFP4 是 576，V4/V4.1 是 512（:25）—— 对应 V3 576 vs V4 512 的架构差异。
- `QUANT_TILE_SIZE`：共享一个 scale 的维度数，V4.1 fp8 是 32、fp4 是 16（:31）。
- 头注释（:5-14）就写了「每个 V4.1 token 存 [raw data, 1-byte scales]，连续 token 相距
  BYTES_PER_TOKEN（interleaved）」；V3.2/V4 是「page 的数据行在前、scale 行在后」，
  **2026.09.30 版本把后两种移进 legacy/，没有 kernel 同时读两种布局**。

---

## 7. 融合 kernel：flash_mla/fused_norm_rope_attn_rope_cast.py

- `prefill()`（:10-97）和 `decode()`（:100-）包装同一个 C++ 算子
  `fused_norm_rope_attn_rope_cast_fwd / _decode`（api.cpp:12-13）。
- docstring（:34-35）明确：**Q RMSNorm → Q RoPE → Core Attn（稀疏 attention）→ O RoPE →
  O cast 到 FP8**，只支持 sm100/sm103。
- 返回 `(out_fp8, out_sf, max_logits, lse)`，其中 `out_sf` 恒为 per-32 的 scale 格式（:80）。
- 输出可直接喂给 `deep_gemm.fp8_einsum`（:74-76 注释）—— FlashMLA 融合 kernel 和
  DeepGEMM 的衔接点：decode 的 attention 结果以 fp8 写出，下一层的 GEMM 直接消费。

> 这就是 deck 第 18 页「五件事一个 kernel」的源码：norm→rope→attn→rope→cast，
> 省的是中间结果在 HBM 的往返，不是 FLOPs。

---

## 8. 🗣 费曼检查点（用自己的话讲，对着代码核验）

1. FlashMLA 对外暴露哪几个算子？稠密/稀疏、prefill/decode 怎么组合成 2×2？
2. `flash_mla_with_kvcache` 怎么判断走稀疏还是稠密？分派代码在哪一行？
3. `num_sm_parts` 怎么算的？为什么 decode 要 split-KV？（提示：decode 的并行度来源）
4. combine kernel 用什么公式合并多段 partial？`attn_sink` 在公式里怎么体现？
5. V4.1 的 KV cache 布局和 V4 差在哪？为什么「写错不会报错」？
6. 融合 kernel 是哪五件事？省了什么、没省什么？

## 9. 遗留问题（下次继续）

- [ ] `run_flash_splitkv_mla_kernel` 内部：主 kernel 怎么按 `DecodingSchedMeta` 分段、每段
      用多少个 CTA（`legacy/sm90/decode/dense/splitkv_mla.h`）
- [ ] 稀疏 decode 的 `sm100/decode/sparse/head64/kernel.h`：top-k 索引怎么转 block 地址
- [ ] DeepGEMM 的 `fp8_einsum` 怎么消费 FlashMLA 的 fp8 输出（跨仓库接口对齐）
