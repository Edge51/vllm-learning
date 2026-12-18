# DeepGEMM 稀疏 MQA Logits：DSA indexer 的上游 kernel

> 仓库：`third_party/DeepGEMM`（SM100 专用）
> 定位：DSA 第一段的**候选打分** —— 对候选 KV 块算 QK^T 稀疏 logits，喂给 DeepSelect 做 top-k。
> 学习方式：只走一条线：**Python 包装 → C++ API → 调度器（metadata）→ kernel 主循环 → logits 输出列映射**。
> 行号全部对照 `third_party/DeepGEMM/` 实际源码核验。

---

> 🖼 配图：[图 3](35-diagrams.md)（DSA 三段全链路）

## 0. 一句话结论

DSA 的完整流水是：

```
candidate-source 层：fp8_fp4_(paged_)sparse_mqa_logits   ← 本笔记
    ↓ 产出 bf16 稀疏 logits [rows, num_sparse_cols]
DeepSelect topk（notes/13）                               ← 只对候选列做 top-k
    ↓ 产出 top-k 稀疏索引
FlashMLA 稀疏 decode（notes/12 §B）                       ← 只算选中的 KV
```

本笔记讲第一段：**DeepGEMM 怎么只对「候选块」算 QK^T 并加权融合成单值 logits**。

---

## 1. Python 包装：deep_gemm/_C.py

`_C.py:302-339`（核验过）—— 三个相关接口：

```python
get_sparse_mqa_logits_metadata(cu_seq_len_k_start, cu_seq_len_k_end, num_kv_tokens,
                               sparse_kv_block_indices, qk_dtype, sparse_block_kv, use_unaligned_ks)
get_paged_sparse_mqa_logits_metadata(context_lens, block_table, indices, page_kv,
                                     sparse_kv_block_indices, qk_dtype, sparse_block_kv)
fp8_fp4_sparse_mqa_logits(q, kv, weights, metadata, num_max_sparse_blocks, sparse_block_kv, use_unaligned_ks=False)
fp8_fp4_paged_sparse_mqa_logits(q, kv_cache, weights, metadata, num_max_sparse_blocks, sparse_block_kv)
```

- 输入 `q = (q_fp8, q_sf)` 是 **fp8/fp4 量化过的 query**（MLP 侧 cast 完再进来）。
- 输入 `weights`：把 MLA 的 `W_UQ` 吸收后的**逐头权重**，用来把 32 头的 QK^T 融合成单值。
- `metadata`：由 metadata 接口先算好的调度（KV split 划分 + SM 分配），主 kernel 直接消费。
- `sparse_block_kv`：每个候选块含多少个 KV token（8 或 16）。

---

## 2. C++ 侧：csrc/apis/attention.hpp + jit kernel 入口

`csrc/apis/attention.hpp:380-488` 的宿主函数，核心在
`launch_sm100_sparse_mqa_logits`（`csrc/jit_kernels/impls/sm100_sparse_mqa_logits.hpp:38-133`）：

### 2.1 关键常量（`deep_gemm/include/deep_gemm/layout/sparse_mqa_logits.cuh:14-24`）

```cpp
kNumSparseSlotBits = 16;    // 稀疏 slot 用 16 bit 编码
kInvalidSparseSlot = (1<<16) - 1;
kNumMaxHeads = 32;          // MLA 的 128 头按 4 压缩 → 32 组？不，这里是 QK 投影头数
kHeadDim = 128;             // 每头维度
kNumKVTokensPerTMA = 128;
kBlockQ = 2;                // 一次处理 2 个 query token
```

### 2.2 split-KV 划分

```cpp
get_sparse_mqa_split_kv(): fp4 → 640，fp8 → 512   // sm100_sparse_mqa_logits.hpp:15-18
```

- 每个 KV split 覆盖 `SPLIT_KV = 512/640` 个 KV token，被切成 `SPLIT_KV / sparse_block_kv`
  个候选块；每个 math warpgroup 处理一个 128-token tile。
- `num_math_warpgroups = split_kv / 128`（:48）—— 640/128=5 或 512/128=4 个数学 warpgroup。

### 2.3 JIT 编译 + 启动

- kernel 是 **DeepGEMM 惯用的 JIT 编译**（:95-109）：拼一段 C++ 源码（含模板参数
  `kNumHeads/sparse_block_kv/split_kv/...`），运行时编译。
- 启动：`grid = (num_sms, 1, 1)`（整卡铺满），`block = get_num_threads(num_math_warpgroups)`。
- paged / 非 paged 两套：非 paged 走 `tensor_map_kv`（普通 TMA 二维），paged 走
  `kv.stride(0)` 页表寻址。

---

## 3. 调度器：sm100_sparse_mqa_logits_metadata（先算再跑）

`deep_gemm/include/deep_gemm/scheduler/sm100_sparse_mqa_logits_metadata.cuh`（475 行）：

### 3.1 元数据布局（layout/sparse_mqa_logits.cuh:26-93）

```cpp
struct MetadataHeader   { num_kv_splits; num_waves; use_unaligned_ks; num_sms; };
struct KVSplitHeader    { q_token_base; packed_num_kv_blocks; q0_slot_base; q1_slot_base; };
                        // packed 里带 kContiguousFlag(0x80000000) / kPartialTailFlag(0x40000000)
struct KVBlockInfo      { physical_kv_block_idx; packed_slot_offsets; };  // 2×16bit slot
struct ScheduleEntry    { kv_split_begin; kv_split_end; q_token_base; num_q_tokens; };
```

- `KVBlockInfo.packed_slot_offsets`：q0/q1 两个 token 在这个块里的**稀疏输出列偏移**（各 16 bit）。
- 元数据总大小 = header + splits×块信息 + 调度条目（`sm100_sparse_mqa_logits.hpp:20-36`）。

### 3.2 调度构建（scheduler 文件 :124-161）

- 每个 query token 的候选块数可能不同 → 按 `num_kv_splits` 分桶（histogram），
  每个 token 的 splits 切成 ≤ `kNumKVSplitsPerEntry=8` 的条目。
- `build_paged_schedule`：把 (q_token, kv_split 范围) 打包成 `ScheduleEntry`，再
  `balance_wave_entries`（:85-122）按 **split 数做负载均衡**：每个 SM 拿到近似等量的
  KV split 工作；两波（two-wave）时反转第二波的 SM 映射（:117），让两波活跃 SM 集合互补。

### 3.3 分派细节（:202-209）

- 非 paged：一个 CTA 处理 `BLOCK_Q=2` 个连续 query token 的元数据；
  paged：一个 CTA 处理一个 token（保持 request 内连续）。
- `kNumMaxHeads = 32`、`BLOCK_Q == 2`、`kNumThreads == 256` 都是 `static_assert` 钉死的（:181）。

---

## 4. 主 kernel：sm100_sparse_mqa_logits.cuh（688 行）

### 4.1 warpgroup 分工

`impls/sm100_sparse_mqa_logits.cuh:540-645`（核验过）：

- **copy warpgroup**：把 KV 块 + scale 拷进 smem（cp.async，:540-549），
  paged 路径按 `KVBlockInfo.physical_kv_block_idx` 逐块取地址；partial tail 走 `zfill` 掩码路径
  （:461-504，无效 token 用零长度 copy 填 0 防 NaN）。
- **math warpgroup**：`kNumMathWarpGroups` 个，每个负责 `UMMA_M=128` 个 KV token 的 QK^T。

### 4.2 主循环（:559-638）

```cpp
while (true) {
    q_stage = q_pipeline.advance(); ... if (num_q_tokens == 0) break;
    // 对每个 KV split：
    for (kv_split_idx ...) {
        // 128-token tile per math warpgroup
        token_in_kv_split = warpgroup_idx * UMMA_M + math_thread_idx;
        kv_block_idx_in_split = token_in_kv_split / SPARSE_BLOCK_KV;
        token_in_kv_block     = token_in_kv_split % SPARSE_BLOCK_KV;
        // 读 metadata
        q0_slot_base / q1_slot_base / packed_slot_offsets
        // utcmma：Q 与这个 split 的 KV 做 QK^T → TMEM
        // 逐头累加：
        for (head_base ...) {
            tmem_load_32dp32b(accum);                       // TMEM → 寄存器
            sum = __hfma2(relu_bf16x2(accum), weights, sum); // 加权融合（Relu！）
        }
        reduced = sum.x + sum.y;                             // 32 头 → 单值
        // 写回压缩 logits 列：
        output_col_idx = (q_slot_base + q_slot_offset) * SPARSE_BLOCK_KV + token_in_kv_block;
        output_rows[q_token][output_col_idx] = reduced;
    }
}
```

### 4.3 三个值得注意的设计

1. **`__hfma2(ptx::cvt_relu_bf16x2_f32(accum), weights, sum)`**（:620-621）：
   QK^T 结果先 **ReLU** 再乘权重。DSA 的 logits 是「正分数加权」—— 负分数对选 top-k 无贡献，
   直接截断成 0，避免负分干扰排序。
2. **输出列映射**（:627-632）：`q_slot_base + q_slot_offset` 是**这个 token 在压缩 logits 里的
   column 组号**，乘 `SPARSE_BLOCK_KV` 加上块内偏移得到列号 —— 即 logits 输出布局就是
   DeepSelect 的输入布局（`[rows, num_sparse_blocks * sparse_block_kv]`），零搬运衔接。
3. **paged 与 tail**：partial tail 的块用 `cp_async_cg_zfill` 填 0（:493-496），
   保证无效 KV token 的 logits 是 0（不是 NaN），DeepSelect 侧再按 `end` 截断。

### 4.4 输出布局

```
logits: [num_q_tokens, num_max_sparse_blocks * sparse_block_kv], bf16, stride 1
```

- 列 = 候选块的全局列号（slot 组 × 块大小 + 块内偏移），**每行长度 = 候选块数 × 块大小**。
- 正是 DeepSelect 的输入（bf16 + row stride 对齐），也是
  `sparse_indexer.py` 里 `check_deep_select_layout(num_sparse_cols, topk_tokens)` 校验的对象。

---

## 5. vLLM 接线：candidate-source → indexer 消费

`third_party/vllm/vllm/v1/attention/backends/mla/sparse_indexer.py`（核验过）：

- 文件 docstring（:3-11）：candidate-source 层用 `fp8_fp4_(paged_)sparse_mqa_logits`
  只给候选块打分，**不**对整个 context 算稠密 logits。
- `SparseMQARowsMetadata`（:38-60）：
  - `sparse_indices: [rows, num_sparse_blocks]` — DeepGEMM 的稀疏块 id（candidate 发布）
  - `end: [rows]` — 每行有效稀疏列数（DeepSelect 的 `end` 参数）
  - `col_indices: [rows, topk]` — DeepSelect 的 top-k 输出列号
- 一次 step 里**所有 consumer 层共享同一份 candidate 扩展和 DeepGEMM 调度**
  （docstring :8-11）：第一个 consumer 层填 `kernel_metadata` / `sparse_indices` / `end`，
  后面的层复用。
- `sparse_indexer.py:127-151`（上轮笔记）：DeepSelect 在 bf16 logits 上做 top-k，
  输出 `col_indices`，再映射回 KV 地址喂 FlashMLA。

---

## 6. 完整闭环：DSA 两段式稀疏（三份笔记拼起来）

```
① candidate 打分     DeepGEMM fp8_fp4_sparse_mqa_logits  本笔记
      Q(fp8) × KV候选块(压缩cache) → 32头QK^T → ReLU+加权 → bf16 logits
      ↓
② top-k 选择         DeepSelect（notes/13）
      流式阈值 + radix-select → 每 token 选 top-k 个候选位置
      ↓
③ 稀疏 decode        FlashMLA（notes/12 §B）
      top-k 索引 → TMA gather4 → dequant → dual-GEMM（只算选中的 64 个 KV）
```

- ①② 的输出格式是共同设计的：`logits[rows, cols]` 与 `indices[rows, topk]` 布局互相衔接。
- ②③ 的衔接：`col_indices`（稀疏列号）→ `compute_global_topk_indices_and_lens`
  （flash_mla_mega_attn.py:430-433）转成 `block * page + offset` 的 FlashMLA 索引。

---

## 7. 🗣 费曼检查点（DeepGEMM 稀疏 MQA logits）

1. DSA 第一段为什么只对「候选块」算 QK^T？候选块是谁选的、怎么发布？
2. `SPLIT_KV`（512/640）和 `sparse_block_kv`（8/16）是什么关系？math warpgroup 数怎么算？
3. metadata kernel 先算什么？`ScheduleEntry` 和 `KVBlockInfo` 各存什么？
4. 为什么 QK^T 结果要 ReLU 再乘权重？（提示：选 top-k 只需要正分）
5. 输出列 `(q_slot_base + q_slot_offset) * SPARSE_BLOCK_KV + token_in_kv_block` 每个部分是什么？
6. 为什么输出布局能让 DeepSelect「零搬运」直接消费？

## 8. 遗留问题（下次继续）

- [ ] utcmma 的 TMEM 阶段流水（`kNumTmemStages=5`）和 Q 的双缓冲（`kNumQStages=2`）细节
- [ ] `weights` 的构造：MLA 的 W_UQ 吸收后怎么变成 `[BLOCK_Q, kNumHeads/2]` bf16
- [ ] 非 paged 路径的 `use_unaligned_ks`：对齐 vs 性能的取舍
- [ ] 采样器场景（fp32 vocab 128K）与 indexer 场景差异（notes/13 §9 遗留）
