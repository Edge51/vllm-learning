# FlashMLA decode 路径源码漫游（源码核验版）

> 仓库：`third_party/FlashMLA`（upstream，2026.09.30 布局：V4.1 交错 KV cache）
> 学习方式：只走一条小路径 —— **Python 接口 → torch.ops → C++ 入口 → split-KV 调度 → kernel → combine**。
> 本文所有行号都对着 `third_party/FlashMLA/` 实际源码核验过，请边读边对照。

---

> 🖼 配图：[图 1](35-diagrams.md)（MLA 结构）、[图 2](35-diagrams.md)（split-KV 流水）、[图 12](35-diagrams.md)（KV 布局）、[图 22](35-diagrams.md)（REUSE_ROPE）

## 0. 一句话结论

FlashMLA 对外暴露 **4 个 forward 算子 + 2 个融合算子**（`api.cpp`），decode 路径的核心技巧是
**split-KV**：把 KV 序列按 SM 数量切成多段、每段独立算 partial output/LSE，再用
log-sum-exp 合并 —— 因为 decode 的并行度不在 batch 而在 KV 长度上。

### 0.1 全景图（先看图建立直觉，再读下文）

```mermaid
flowchart LR
    subgraph 调度["get_decoding_sched_meta（1 warp 贪心）"]
        S1["每 request 算 num_blocks"] --> S2["按比例分到 num_sm_parts 段"]
        S2 --> S3["DecodingSchedMeta (32B)"]
    end
    S3 --> G["3D 网格 (m_block, h_k, num_sm_parts)"]

    subgraph 主kernel["splitkv_mla.cuh"]
        G --> K1["每个 partition 串行处理一段 request"]
        K1 --> K2["WG0: QKᵀ + softmax → sP"]
        K1 --> K3["WG1: PV GEMM"]
        K2 --> K4["online softmax（log2 域 LSE）"]
        K3 --> K4
        K4 --> K5{"is_no_split?"}
        K5 -->|是| OUT["直写 out/lse"]
        K5 -->|否| ACC["写 oaccum/lseaccum（split 槽）"]
    end

    ACC --> CB["combine kernel: log-sum-exp 合并"]
    OUT --> FIN["最终 out, lse"]
    CB --> FIN
```

> 完整图集见 `notes/35-diagrams.md`（MLA 结构 / DSA 三段 / Mega MoE / TMEM / 三架构 / vLLM-Ascend）。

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

- [x] `run_flash_splitkv_mla_kernel` 内部：主 kernel 怎么按 `DecodingSchedMeta` 分段、每段
      用多少个 CTA（`legacy/sm90/decode/dense/splitkv_mla.cuh`）→ ✅ 2026-12-19 已读
- [ ] 稀疏 decode 的 `sm100/decode/sparse/head64/kernel.h`：top-k 索引怎么转 block 地址
- [ ] DeepGEMM 的 `fp8_einsum` 怎么消费 FlashMLA 的 fp8 输出（跨仓库接口对齐）

---

# 附：split-KV 主 kernel 源码漫游（legacy/sm90/decode/dense/splitkv_mla.cuh）

> 2026-12-19 追加。1376 行，只走一条线：**launcher 网格 → 调度元数据消费 → 请求循环 →
> 双 warpgroup 流水线 → no_split/split 两路写出**。行号全部对照核验。

## A1. Launcher：3D 网格把「分段 × KV 头 × Q 块」铺满 SM

`run_flash_splitkv_mla_kernel`（:1290-1374）：

- 三张 TMA 描述符（Q/K/O）各建一次（:1303-1349），Q 的 tile 是
  `[BLOCK_SIZE_M=64, HEAD_DIM_K]`，K 的 tile 是 `[PAGE_BLOCK_SIZE=64, 64]`（K 按 64 维一 tile 切，
  方便后面只取 RoPE 那 64 维）。
- 网格（:1365）：`dim3(num_m_block, params.h_k, params.num_sm_parts)`
  - **z = 哪个 SM 分段**（partition），y = 哪个 KV 头，x = 哪一坨 64 个 Q 行
  - 每个 CTA 对应 kernel 注释（:971）里的「一个 request 的一段 [start_block_idx, end_block_idx) 的 KV」
- 用 `cudaLaunchKernelEx` + ProgrammaticStreamSerialization（:1359-1372）—— 与 combine kernel
  同一个 PDL 机制，两个 kernel 在流上串行启动但免 launch 间隙。

## A2. 主 kernel 骨架（:965-1287）

```cpp
DecodingSchedMeta sched_meta = params.tile_scheduler_metadata_ptr[partition_idx];  // :1033
if (sched_meta.begin_req_idx >= params.b) return;                                   // :1034

for (int batch_idx = sched_meta.begin_req_idx; batch_idx <= sched_meta.end_req_idx; ++batch_idx) {
    // 每个 request 的块范围：首/尾 request 用 sched_meta 切出来的边界，中间整段
    int start_block_idx = batch_idx == begin ? sched_meta.begin_block_idx : 0;      // :1044
    int end_block_idx   = batch_idx == end   ? sched_meta.end_block_idx : ceil_div(seqlen_k, 64); // :1045
    bool is_no_split = batch_idx 不是首尾被切开的 request;                          // :1046
    ...QK^T + softmax + PV 流水线...
    if (is_no_split) store 到 out/lse 最终位置; else store 到 oaccum/lseaccum;       // :1245-1277
}
```

要点：

1. **一个 CTA 串行处理一段里的多个 request**：循环从 `begin_req_idx` 到 `end_req_idx`
   （:1040）。中间 request 独占整个 KV（`is_no_split=true`），只有被 partition 边界切开的
   首尾 request 才产生 partial（写到 accum 缓冲）。
2. **因果 mask 优化**（:1048-1077）：把 mask 拆成「公共长度 common_mask_len（所有 token 都有的
   部分）+ 每个 token 自己的右边界 rRightBorderForQSeq」。公共部分直接缩短 `end_block_idx`
   （少算整块），只对最后两块 KV 做逐 token 的 mask —— 注释（:1063-1064）说得很清楚。
3. **双 warpgroup 软件流水线**：
   - WG0（:1120-1162）：`P = Q @ K^T` → softmax → 把 P 存 smem（sP0/sP1），并做
     `rO += P @ V` 的本地部分
   - WG1（:1164-1198）：消费 WG0 产出的 sP，做 `rO += P @ V` 的远端部分
   - 两个 warpgroup 用 `NamedBarrier`（traits.h:109-115）同步，形成
     「K TMA 预取 ↔ QK^T ↔ softmax ↔ PV GEMM」的 2-4 block 流水（`wg0_subroutine` :746-836
     里 K0/K1 双缓冲轮流推进）。
4. **online softmax 累积**：rL 先 warp 内 `__shfl_xor_sync` 归约（:1201-1204），再跨 warpgroup
   归约（:1206-1224）；`rL == 0.0f 或 NaN 时置 1.0f`（:1226-1233，注释解释 QK^T 里 ~1e12 的
   大值会让 exp2 下溢成 0，置 1 对齐旧版 MLA kernel 行为）。
5. **两路写出**（:1244-1277）：
   - `is_no_split`：直接写最终 `out/lse`，`lse = logf(L) + M/log2e`（:1251）
   - split：`split_idx = num_splits_ptr[batch_idx] + n_split_idx`（:1257），写进
     `oaccum/lseaccum` 的对应 split 槽，`lse = log2f(L) + M`（:1273）—— 用 log2 域存，
     combine kernel 那边直接用 exp2 合并，省一次换底。
6. **PDL 收尾**：最后一个 request 处理完调 `cudaTriggerProgrammaticLaunchCompletion()`
   （:1241）—— 告诉硬件「主 kernel 快完了，combine 可以启动」，实现两 kernel 尾首重叠。

## A3. REUSE_ROPE：把 576 维里的「最后 64 维」白嫖掉

`traits.h:24-26`：

```cpp
static constexpr int TILE_SIZE_K = 64;
static constexpr int REUSE_ROPE = (TILE_SIZE_K == PAGE_BLOCK_SIZE)
                              && (TILE_SIZE_K == (HEAD_DIM_K - HEAD_DIM_V));   // 64==64 && 64==64 → true
```

- 576 = 512 (NoPE) + 64 (RoPE)，而 K 的 TMA tile 就是 64 维 —— 所以 **RoPE 那 64 维恰好是
  一个独立 tile**。
- 主 kernel 里（:990-996）：`sP1`（P 矩阵的第二缓冲，形状 `[64, 64]`）直接
  `flat_divide(sQ, [64,64])(_, _, _0, _8)` 别名 **sQ 的第 8 个 tile**（即 Q 的最后 64 列 =
  RoPE 部分）的共享内存。
- 为什么安全？QK^T 计算每个 KV block 都要用 Q 的 RoPE 列，但 Q 的 RoPE tile 只在 QK^T
  GEMM 里被读 —— 内核在 :1115-1118 把它 **预取进寄存器 `rQ8`**（`retrieve_rP_from_sP(rQ8,
  local_tile(sQ, [64,64], Coord<_0,_8>))`），之后 sQ 那块 smem 就没人读了，可以安全地
  当作 sP1 复用。
- 效果：`smem_sP[REUSE_ROPE ? 1 : 2]`（traits.h:83）—— 省一块 `[64,64]` bf16 smem
  （8 KB），换来更高 occupancy。这是「576/512/64 的整除关系直接变成内存优化」的教科书例子。

> 🔎 读代码注意：主 kernel 在 `legacy/sm90/`，当前主线是 sm100 V4.1（`sparse_decode.cpp` 里
> V4.1 走 `sm100/decode/sparse/head64/`）。sm90 版是 V3/V3.2 时代的主力，结构最经典，
> 适合先读它把「split-KV 怎么在 kernel 里落地」讲清楚。

## A4. 这条链路的完整闭环（对照 §3-§7 拼起来）

```
flash_mla_with_kvcache()                      interface.py:188-207
  → dense_decode_fwd (torch.ops)              api.cpp:9
  → dense_attn_decode_interface               dense_decode.cpp:11
    → get_decoding_sched_meta_kernel          get_decoding_sched_meta.cu（1 warp 贪心分块）
    → run_flash_splitkv_mla_kernel            splitkv_mla.cuh:1291（3D 网格，见 A1-A3）
      每个 partition 写 oaccum/lseaccum       splitkv_mla.cuh:1255-1277
    → run_flash_mla_combine_kernel            combine.cu:223（log-sum-exp 合并）
  → (out, lse) 回传
```



---

# 附 B：稀疏 decode 源码漫游（sm100/decode/sparse/head64/）

> 2026-12-19 追加第二段。回答 §9 遗留问题「top-k 索引怎么转 block 地址」。
> 文件：`csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh`（742 行）+ `config.h`（191 行）。
> 这是 **SM100 架构**（Blackwell）：tensor memory (TMEM)、utcmma、TMA gather4、dual-GEMM ——
> 和 sm90 dense 版（WGMMA + 双 warpgroup 流水线）是两套完全不同的实现。

## B1. 入口与网格

- 调度表：`sparse_decode.cpp:70-92` 的 `Decode_Sm100_Head64_Impl`，要求
  `h_q == 64`（:86），只支持 V4.1 / V4.1+fp4 的 KV 格式对（`SupportedKVFormats` :73-76）。
- `get_meta`（:79-83）：`num_sm_parts = max(num_sms / s_q, 1)`，`block_size_topk = 64`，
  `fixed_overhead_num_blocks = 5`。
- launcher（kernel.cuh:733）：`grid = (params.s_q, ENABLE_SPLITKV ? num_sm_parts : b, 1)`，
  **384 线程 = 3 个 warpgroup**（config.h:82 注释）：
  - wg0：exp/softmax（128 线程）+ utcmma 主计算（每个 warpgroup 有自己的活）
  - wg1：raw KV 生产者 + 索引变换
  - wg2：dequant（fp8→bf16）
- ⚠️ **不用 PDL**（kernel.cuh:732 注释 "Don't use PDL because of potential compiler bugs!"）
  —— 和 sm90 dense 版（PDL + combine）形成对照。

## B2. top-k 索引 → TMA 坐标：warp 7（索引变换 warp）

这是 §9 问题的正解。`kernel.cuh:535-616`：

1. **索引的语义**（interface.py:94 docstring）：
   ```
   indices_in_kvcache[i][j][k] = (page block index) * block_size + (offset within the block)
   ```
2. 每个 lane 一次处理 2 个索引（`int2`，:553/569），**decode 用除法/取模**（:570-573）：
   ```cpp
   int kv_block_idx = (unsigned int)cur_idx / cur_block_size;   // 第几个 KV block
   int idx_in_block = (unsigned int)cur_idx % cur_block_size;   // block 内第几个 token
   ```
3. 转成 **TMA 坐标**（:584）：
   ```cpp
   tma_coords[i] = block_idx_arr[i] * cur_tma_coords_step_per_block
                 + idx_in_block_arr[i] * tma_coords_step_per_token;   // token 步长 = 1
   ```
   其中 `tma_coords_step_per_block = stride_kv_block / BYTES_PER_TOKEN`（:540）
   —— 因为交错布局下每个 token 占一行 TMA（`tma_coords_step_per_token = 1`，:539），
   一个 block 在 TMA 坐标里跨 `stride_kv_block / 每 token 字节数` 行。
4. **valid mask**（:582-588）：`cur_idx == -1` 或位置超过 `topk_length` → 无效，
   坐标填 -1（防 gather 拷入 NaN），同时把 2 bit valid mask 按 lane 归约后写入
   `is_token_valid`。这个 mask 后面在 softmax 阶段被 `retrieve_mask_and_reduce_p`
   消费（:202-214），把无效 token 的 P 清零。

## B3. 消费坐标：warp 5（raw KV 生产者）

`kernel.cuh:505-534`：等 `bar_valid_coord_ready` 后，按 `tma_coord` 数组逐个
`ku::tma_gather4`（:520）把每个 token 的「交错 raw data + scales」整行 gather 进 smem
`raw_quant` 缓冲，`arrive_and_expect_tx` 声明期望字节数（:530）。
两个原始块缓冲（`NUM_BUFS=2`）轮流填，和索引缓冲（`NUM_INDEX_BUFS=4`）解耦。

## B4. dequant warpgroup：fp8/fp4 → bf16 K tile

`kernel.cuh:621-660` + `config.h:59-67` 的 `KVBlockDequantizer`：
- 按 `RAW_TOKEN_SMEM_STRIDE`（fp8 576B、fp4 288B，每行 token 的 smem 步长带 pad 防 bank conflict）
  读 raw 缓冲，反量化成 `[B_TOPK=64, D_FP8]` 的 bf16 tile。
- `static_assert(ExtraKVFormat::D_FP8 + ExtraKVFormat::D_FP4 == D_FP8)`（config.h:62）：
  主 kv 和 extra_kv 反量化后落进**同一个 bf16 tile**，方便 dual-GEMM 一次覆盖。

## B5. 主计算 wg0：TMEM + dual-GEMM + online softmax

`kernel.cuh:440-503`（utcmma 主循环）+ :190-299（softmax）：

1. Q 用 UTCCP 搬进 **tensor memory**（:448 `SM100_UTCCP_128dp256bit_1cta`），
   TMEM 列布局见 config.h:100-106（`O=0, Q=256, P=400`）。
2. **dual-GEMM**（:473-481 注释）：RoPE 64 维是 D_Q=512 里的最后 64 维，和 NoPE 最后 64 维
   耦合组成 dual GEMM 视图 —— `|0|2|4|6| / |1|3|5|7|`，一个 dual GEMM 覆盖全部 512 维，
   QK 和 SV 都用 `ku::utcmma_*`（:490/:498）。
3. **online softmax**（:190-299）：log2 域（`sm_scale_div_log2` 预计算），
   `real_mi == -inf`（无有效索引）时 `li=0, mi=-inf`（:281-286）；rescale O 阈值
   `cur_pi_max - mi > 6.0f`（:224）—— 超过 6 才重缩放 O，避免频繁 rescale。
4. 每块算完 S 写 smem（:256-259）供 SV GEMM 用；`is_no_split` 直写 out/lse，
   split 写 accum（:296-299 附近）。

## B6. 完整对照表：sm90 dense decode vs sm100 sparse decode

| 维度 | sm90 dense（V3/V3.2） | sm100 sparse（V4.1） |
|---|---|---|
| 文件 | `legacy/sm90/decode/dense/splitkv_mla.cuh` | `sm100/decode/sparse/head64/kernel.cuh` |
| 网格 | `(num_m_block, h_k, num_sm_parts)` | `(s_q, num_sm_parts 或 b, 1)` |
| 线程 | 256（2 warpgroup） | 384（3 warpgroup） |
| KV 加载 | TMA 按 block 顺序预取（K0/K1 双缓冲） | TMA gather4 按 top-k 索引随机 gather |
| GEMM | WGMMA（sm90 指令） | utcmma + TMEM（sm100） |
| KV 格式 | bf16 / 656B fp8（V3.2） | 528B fp8 / 288B fp4 交错（V4.1） |
| softmax | bf16 P 存 smem，两路归约 | TMEM P + valid mask 清零无效 token |
| PDL | ✅ 与 combine 尾首重叠 | ❌（编译器 bug，kernel.cuh:732） |
| 并行度来源 | split-KV 切 KV 长度 | split-KV + top-k 稀疏（只算 64 个选中的 KV） |

## B7. 费曼检查点（B 部分）

1. 一个 top-k 索引 `idx` 怎么变成 TMA 坐标？除法和取模各得到什么？
2. `tma_coords_step_per_block` 为什么是 `stride_kv_block / BYTES_PER_TOKEN`？
3. 无效索引（-1 / 超 topk_length）怎么处理？valid mask 在哪被消费？
4. dual-GEMM 为什么能一次覆盖全部 512 维？RoPE 64 维在视图里排在哪？
5. sm90 dense 和 sm100 sparse 的并行度来源分别是什么？为什么 sparse 版不用 PDL？

> 遗留：§9 最后一个问题（DeepGEMM fp8_einsum 怎么消费 FlashMLA 输出）留到 DeepGEMM 笔记。

---

# 附 C：跨仓库衔接 — FlashMLA fp8 输出 → DeepGEMM fp8_einsum

> 2026-12-19 追加第三段，收掉 §9 最后一个遗留问题。
> 一句话结论：**FlashMLA 融合 kernel 写出的 scale 就是 DeepGEMM 要求的「预变换 int32 MN-major」
> 布局，所以 fp8_einsum 直接消费、零 repack**。

## C1. FlashMLA 侧：out_sf 的布局契约

`flash_mla/fused_norm_rope_attn_rope_cast.py:67-84`（docstring，核验过）：

```python
out_fp8: [s_q, n_wv_group, wv_group_size * d_v], fp8_e4m3, contiguous
out_sf:  [s_q, n_wv_group, wv_group_size * d_v / (32*4)], int32,
         with stride 1 along the token dim (MN-major)
```

- 融合 kernel **恒以 per-32 粒度**产出 scale（docstring 明说 "ALWAYS stored in the per-32
  scaled format, even if num_per_channels is 128"）。
- 可写进共享缓冲区的一段：`torch.empty((n_wv_group, wv_group_size*d_v//128,
  ceil4(N)), dtype=torch.int32).permute(2, 0, 1)[start:end]` —— prefill 和 decode 段各写
  一段互不重叠的 token 范围，最后**一次 fp8_einsum 消费全部 N 个 token**。

## C2. DeepGEMM 侧：fp8_einsum 的输入契约

`csrc/apis/einsum.hpp:307-365`（核验过）：

- 只支持 4 个硬编码表达式（:203-215）；`bhr,hdr->bhd` 是 MLA 的 O 投影形状：
  A=`[b,h,r]`（attention 输出）、B=`[h,d,r]`（wo_a 权重）、D=`[b,h,d]`（z）。
- 内部把 A 和 SFA 一起 `permute(1,0,2)` 成 `(batch, m, n, k)` 顺序（:325-326）——
  `(h, b, d, r)`，即 batch=h（组）、m=b（token）、n=d、k=r。
- 预变换 SF 的 Section 3 契约（`docs/scaling-factor-format.md`）：
  ```
  dtype: int32 (4×UE8M0 packed), shape: [·, mn, ceil_div(k, gran_k*4)]
  stride(-2): 1            ← MN-major（MN 维连续）
  stride(-1): align(mn,4)  ← TMA 16 字节对齐
  ```
- `fp8_bmm` 里对 SF 只做 `check_sf_layout` 校验（einsum.hpp:270），**不 repack** ——
  生产路径走「预变换」分支。

## C3. 为什么两边天然对齐（对照）

| 契约点 | FlashMLA out_sf | DeepGEMM 要求 | 结论 |
|---|---|---|---|
| dtype | int32（packed UE8M0，per-32） | int32（packed UE8M0） | ✅ |
| token 维连续（MN-major） | stride 1 along token dim | stride(-2) == 1 | ✅ |
| head 维 stride | `ceil4(N)`（缓冲区例子里的 permute 后 stride） | stride(-1) == align(mn,4) | ✅ |
| 粒度 | per-32 | gran_k = 32（recipe=(1,1,32)） | ✅ |

- FlashMLA 的 `out_sf` docstring 甚至直接写了这条约束（:74-76 注释）：
  "DeepGEMM requires the scale buffer's head-dim stride to equal ceil4(N) for the N
  it is finally called with" —— 两个仓库的作者互相知道对方的布局，接口是**共同设计**的。

## C4. vLLM 生产调用点（真实接线）

`third_party/vllm/vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py:280-321`
（`_o_proj`，核验过）：

```python
fp8_einsum(
    "bhr,hdr->bhd",
    (attn_out.data[:, :groups], attn_out.scale[:, :groups]),   # FlashMLA 融合 kernel 输出
    (self.wo_a.weight, self.wo_a.weight_scale),                # wo_a 权重（预变换并缓存）
    (z, z_scale) if quantize else z,
    recipe=self._einsum_recipe,
    use_128x4_sfd_layout=quantize,
)
```

- docstring（:283-289）明说：inverse RoPE 和 FP8 cast 已经在 attention kernel 里做完，
  **scale 已经是 DeepGEMM 的 packed-ue8m0 MN-major 布局，einsum 无需 repack**。
- `compute_fp8_einsum_recipe`（`deepseek_v4/nvidia/ops/o_proj.py:29-42`）：
  SM90 → `recipe=(1,128,128)` + FP32 块 scale；SM100 → `recipe=(1,1,block_size)` +
  packed E8M0 —— 架构决定 recipe 和 scale 布局。
- 输出 z 再经 `wo_b`（可含 GEMM-RS reduce-scatter 融合，:318-321）完成 O 投影。

## C5. 费曼检查点（C 部分）

1. FlashMLA 融合 kernel 的 out_sf 长什么样？为什么 DeepGEMM 能直接吃、不用 repack？
2. `bhr,hdr->bhd` 里 b/h/r 各代表 MLA 的什么？内部 permute 后 (batch,m,n,k) 是什么？
3. Section 3 契约的三个要点（dtype/shape/stride）分别对应 FlashMLA 的什么？
4. 一个混合 step 里 prefill 和 decode 段怎么共享一块 scale 缓冲区？

> ✅ §9 三个遗留问题全部闭环：split-KV 主 kernel（§A）、稀疏 top-k 寻址（§B）、
> DeepGEMM 衔接（§C）。FlashMLA 仓库的 decode 路径学习告一段落，下一步转 DeepGEMM
> 主战（grouped GEMM / FP8 kernel）或 DSA/DeepSelect。
