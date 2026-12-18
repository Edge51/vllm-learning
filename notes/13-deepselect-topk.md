# DeepSelect：DSA 的 TopK 内核源码漫游

> 仓库：`third_party/DeepSelect`（v1.0.0，2026.09.10）
> 定位：DeepSeek Sparse Attention（DSA）的 **TopK kernel** + 采样器，比 `torch.topk` 快 2~20×。
> 学习方式：官方 deep-dive 文档（`docs/DeepSelect-deep-dive.md`）+ 源码核验，只走一条线：
> **算法（三阶段）→ 位运算实现（distort / hit_mask / __ffs）→ 两段式 radix-select → vLLM 接线**。

---

> 🖼 配图：[图 8](35-diagrams.md)（DeepSelect 阈值演进）

## 0. 一句话结论

DeepSelect 不是「一次排完」，而是**维护一个 top-k 阈值 T，流式扫过输入、只留下可能进 top-k 的候选，
阈值单调上升、候选越扫越少**；为了不让最坏输入把性能拖垮，**块按伪随机顺序访问**。
实现上的核心是：把 bf16/float 的 IEEE 序 **distort 成无符号整数序**，然后用 `set` + `prmt` + `dp4a`
一次比较 16 个元素、生成一个 16-bit hit mask，再用 `__ffs` 逐位取出。

---

## 1. 算法：三阶段 + 随机块序

`docs/DeepSelect-deep-dive.md` 的伪代码（核验过）：

```text
DeepSelectTopk(x[0:N), k, B, B2):
    topk_candidate = []                     # shared memory
    topk_threshold = -inf
    p = random_permutation(ceil_div(N, B))  # 与输入无关
    for block in p:
        lo, hi = block*B, min((block+1)*B, N)
        for j in range(lo, hi):
            if x[j] > topk_threshold:       # Filter
                topk_candidate.append((x[j], j))
        if len(topk_candidate) >= k + B2:   # Compact
            topk_candidate = RadixSelectTopK(topk_candidate, k)
            topk_threshold = min(v for v, _ in topk_candidate)
    return RadixSelectTopK(topk_candidate, k)
```

- **Scan**：每次读一个 block（连续访问，全局内存只读一遍）。
- **Filter**：用当前阈值 T 过滤，只把 `> T` 的追加进候选。
- **Compact**：候选超过 `k + B2` 时，用 **radix-select** 缩回 k 个，并把 T 提到第 k 大。
- **为什么随机块序**：T 单调上升，若输入按降序排列，T 会很快变得很大，后面几乎全被过滤 ——
  随机序保证**期望意义上**每个 block 都贡献约 `L/i` 个元素。
- **期望上界**（文档 §Expected Upper Bound）：
  ```
  E[W] ≤ (1 + k/B2) · L · H_m，  L = k + B + B2，m = ceil(N/B)，H_m = 调和数
  → O((1 + k/B2)(k + B + B2) log(N/B))
  ```
  当 `B, B2 = Θ(k)` 时，TopK 阶段额外计算只有 `O(k log(N/B))`，远小于输入 N。

---

## 2. 实现地图（DeepSelect 仓库）

| 文件 | 作用 |
|---|---|
| `csrc/api.cpp` | 宿主入口 `topk()`，参数/形状/stride 检查，按 dtype 分派 |
| `csrc/cuda_kernels/config.h` | `TopkSelectConfig<elements_per_round, reconstruct_threshold, ...>` |
| `csrc/cuda_kernels/v3/topk_select.cuh` | **bf16 lightning indexer 版** kernel 入口（149 行） |
| `csrc/cuda_kernels/v3_fp32/` | float32 采样器版（多一套 instantiation） |
| `csrc/cuda_kernels/v3_cluster/` | Threadblock Cluster 版（小 batch / wave quantization 场景） |
| `csrc/cuda_kernels/common_parts.cuh` | **算法核心**（1517 行）：distort、histogram、scan_segs、reconstruct、epilogue |
| `csrc/cuda_kernels/bit_utils.cuh` | `distort` / `distort_x2`（IEEE 序 → 无符号序） |

---

## 3. 关键常量：B / B2 / 段 / 窗口（`common_parts.cuh:284-390`）

```cpp
NUM_ELEMS_PER_THREAD_PER_ROUND = 16;     // 每线程每轮 16 个元素（正好塞进一个 16-bit mask）
NUM_ELEMS_PER_SEG   = 512;               // 段大小 = 随机序的粒度
NUM_ELEMS_PER_ROUND = 16 * NUM_THREADS;  // 一轮 = 全部线程各读 16 个
NUM_TAIL_ELEMS      = 4096;              // 尾部按原序访问（避免随机序的尾部开销）
NUM_ELEMS_IN_INIT_WINDOW = 32768 / sizeof(ValueT);  // 初始窗口 = 32 KiB
RECONSTRUCT_THRESHOLD = Config::reconstruct_threshold;  // = 文档里的 B2
```

- **Init 阶段**：先读「尾部 + 前几个 perm 段」进 32 KiB 初始窗口，选一次 k 个，得到初始 T。
- **Main 阶段**：按伪随机序扫剩余段。
- `reconstruct_trigger = num_main_rounds > 16 ? RECONSTRUCT_THRESHOLD/4 : RECONSTRUCT_THRESHOLD`
  （:1390 注释）：**长行**（>16 轮）提前紧缩阈值 —— 初始窗口占比太小、pivot 远离真值，
  提前 reconstruct 压紧阈值能显著降低后续 append 率；短行不这么干（reconstruct 本身不便宜）。
- 尾部处理：`num_perm_segs = num_input_segs <= NUM_SEGS_IN_INIT_WINDOW ? 0 : (num_input_segs-1)/NUM_TAIL_SEGS*NUM_TAIL_SEGS`
  （v3/topk_select.cuh:75）—— 输入太短就完全不置换。

---

## 4. 位运算实现：distort + hit_mask + __ffs（文档 §Implementation 的源码核验）

### 4.1 distort：IEEE 754 全序 → 无符号整数序（`bit_utils.cuh:53-90`）

```cpp
// 正数（符号位 0）：只翻符号位 → [0x8000, 0xFFFF]
// 负数（符号位 1）：全部取反（~）→ 越负越小
uint16_t mask = (x & 0x8000) ? 0xFFFF : 0x8000;
return x ^ mask;
```

- 效果：distort 后**无符号整数比较 == 浮点全序比较**。
- 批量版 `distort_x2` 用 `prmt.b32` + `or.b32` 一次处理 2 个 bf16（:78-90）。
- `un_distort` 是精确逆变换（reconstruct 求 pivot 后要还原成 bf16 比较）。

### 4.2 hit_mask：一次比较 16 个元素（`common_parts.cuh:1413-1428`）

每线程每轮 16 个 bf16 = 8 个 `bf16x2`，用 4 条 PTX 生成 16-bit mask：

```asm
set.gtu.s32.bf16x2 r0, v0, thr;   // 2 元素比较，NaN 算 hit（gtu = greater-than-unordered）
set.gtu.s32.bf16x2 r1, v1, thr;
prmt.b32  ind, r0, r1, 0x7531;    // 从 4 个 16-bit 结果里各取 1 bit → 4 个 0x00/0xFF 字节
dp4a.s32.s32 nib, ind, 0xF8FCFEFF, 0;  // 4 个字节按权重 1/2/4/8 打包成一个 nibble
mad.lo.u32 hit_mask, hit_mask, 16, nib; // 拼进 16-bit mask
```

- 为什么 `gtu`：**NaN 必须算 hit**（NaN 进候选缓冲，后面 census 报错），否则会被静默丢弃。
- 一次比较 2 个、一次打包 4 个 —— 16 个元素只要 12 条指令左右，而不是 16 次分支。

### 4.3 append：`__ffs` + `mask &= mask - 1`（`common_parts.cuh:1470-1485`）

文档里的核心技巧，源码核验：

```cpp
uint32_t mask = hit_mask & (hit_mask - 1u);   // 跳过最低位（该位已单独存）
while (mask != 0) {
    uint32_t e = __ffs(mask) - 1u;            // 取最低 set bit 的下标
    mask &= mask - 1u;                         // 清掉最低 set bit
    // 从 smem 读值，写到 incoming_topk_pairs[dst_ptr++]
}
```

- 为什么省：朴素做法要「第一遍数个数、第二遍再放」；这里**一遍生成 mask，之后只遍历 set bit**。
- 偶数个元素配对成一个 8 字节 `{index, value}` 直接 `st.shared.v2.u32` 写出。
- **lane prefix**（:1458-1463）：每 lane 的命中数 ≤16，用 5 次 `__ballot_sync`（每个 bit 一次）
  + `__popc` 算前缀，比 5 步 shuffle 扫描短得多。

### 4.4 整数加法 → 浮点加法（`common_parts.cuh:1083-1087`）

```cpp
if constexpr (USE_CLUSTER_ADDRESSING) ADD("add.u32 %0, %0, 8;");
else                                  ADD("add.f32 %0, %0, 0f00000008;");  // 8 = 0x00000008 的 float 位模式
```

- 文档解释：比较/位运算指令和整数加法争硬件资源；`x,y ≤ 2^22` 时
  `x+y == __float_as_uint(__uint_as_float(x) + __uint_as_float(y))`（都当 denormal 加），
  而浮点加吞吐是整数乘加的两倍 —— 所以**指针偏移用 `add.f32`**。
- 读起来反直觉，但这是「用数值表示换吞吐」的典型：**整数语义 + 浮点指令**。

---

## 5. Compact：两段式 radix-select（`common_parts.cuh:1060-1129`）

候选超过阈值时调用，目标：从候选里选出第 k 大，并把阈值 T 更新为它。

### 5.1 两段直方图

1. **MSB 直方图**（`histogram_radix_msb` :900-926）：对每个候选取 distort 后的高 8 位，
   `red.shared.add.u32` 原子加到 256 个桶（`NUM_RECONSTRUCT_BUCKETS = 1<<8 = 256`）。
2. **找 pivot 桶**（`find_pivot_in_histogram` :529-582）：warp 每个 lane 读 8 个桶 →
   后缀和 → 找「第 k 大落在哪个桶」的 lane → `smem.reconstruct_pivot_bucket`。
3. **LSB 直方图**（`histogram_radix_lsb_for_pivot_msb` :931-964）：只对 MSB 等于 pivot 桶的
   元素，取低 8 位再直方图 → 精确定位到「8+8=16 位」内的 pivot。
4. 两次 `find_pivot_in_histogram` 后，`pivot_distorted = (hi8<<8)|lo8`，再 `un_distort` 回 bf16。

### 5.2 tie 处理：eq_quota（`compute_equal_quota_and_prefix` :482-504）

- 选 k 个时，**大于 pivot 的全选**，**等于 pivot 的按配额选**（否则可能选出超过 k 个）。
- 计算：`eq_quota = num_total_eq_quota - num_eq_before`，`cnt_gt/cnt_eq` 打包成
  `(gt<<16)|eq` 一个 u32 做跨 warp 归约（减少同步次数）。
- `copy_selected_pairs_to_survivor`（:1027-1058）里逐元素判断 `g0 | (quota>0 && eq0)`，
  满足才写，并原子扣减 quota。

### 5.3 结果写回

- `reconstruct` 返回新阈值（`threshold_x2_bits = reconstruct(num_incomers)`，:1503），
  候选缓冲 A/B 交换（`survivor_buf_idx`），`num_incomers = 0` 重新计数。
- 扫描结束时 `reconstruct(num_incomers)` 做最后一次（:1508-1511），epilogue 保证存活候选
  ≥ k 个（`PLACEHOLDER_PAIR = -INF` 填充）。

---

## 6. Kernel 入口（`v3/topk_select.cuh:47-119`）

```cpp
topk_select_kernel_devfunc(args, tma_params):
    end_vocab_idx = args.end_ptr ? __ldg(end_ptr + batch_idx) : vocab_size;  // 变长行
    if (end_vocab_idx <= topk) { EpilogueT::topk_select_epilogue<true>(...); return; }  // 短行直接排序

    init_shared_memory(...)
    // 计算 num_perm_segs / num_rounds / num_init_rounds
    scan_segs<false>(...)        // ← 算法主体：init 窗口 + 主循环（见 §1/§4）
    have_nan = __syncthreads_or(have_nan)
    if (have_nan) { take_action_when_have_nan(...); return; }
    stage_output_and_epilogue<sorted_index>(...)   // 排序输出（可选）
```

- 一个 CTA 处理**一个 batch row**（`blockIdx.x = batch_idx`），TMA 做全局→共享的块搬运。
- `sorted_value` 仅 fp32 支持（API 检查）；`sorted_index` 会走 epilogue 的 block radix sort。
- **NaN 语义**：`abort_when_nan_found=True` 时 `trap()` 中止；`False` 时把
  `0x3F3F3F3F` 写进 `output_idx[batch][0]` 再退出（interface.py 文档）。

---

## 7. vLLM 接线：DSA 的 indexer 用 DeepSelect 做 top-k

`third_party/vllm/vllm/v1/attention/backends/mla/sparse_indexer.py:127-151`（核验过）：

- **强制要求**：`if not has_deep_select(): raise ValueError(... requires the DeepSelect top-k
  extension (vllm._deepselect_C) ...)` —— V4.1 的 indexer **只有 DeepSelect 一条路**，
  没有 fp32 回退（docstring 明说 "there is no fp32 fallback"）。
- `topk_backend` 只接受 `"auto"` / `"deep_select"`。
- 输入是 **bf16 稀疏 logits**（`sparse logits are bf16 [rows, num_sparse_cols]`），
  正好命中 DeepSelect 的 Lightning Indexer 场景（bf16 + topk ≤ 4096）。
- `check_deep_select_layout(num_sparse_cols, topk_tokens)` 校验 stride 对齐
  （`get_stride_requirement()` 返回输入/输出的字节对齐要求）。
- 一个 row = 一个 query token，`end` 支持变长（不同 query 的候选列数不同）。

> 这回答了「DSA 两段式稀疏」里**第一段（线性 indexer 选 top-k）**的 kernel 实现；
> 第二段（FlashMLA 稀疏 decode 只算选中的 64 个 KV）已在 `notes/12` §B 学过。

---

## 8. 🗣 费曼检查点（DeepSelect）

1. 为什么 TopK 可以「流式 + 阈值」做，而不需要把 N 个元素全排一遍？阈值为什么单调？
2. 随机块序解决什么最坏情况？期望复杂度公式里 `(1 + k/B2)` 从哪来？
3. `distort` 为什么能把浮点序变成无符号整数序？正数和负数分别怎么处理？
4. 16 个元素怎么用 4 条 PTX 变成一个 16-bit mask？为什么用 `gtu` 而不是 `gt`？
5. `__ffs` + `mask &= mask - 1` 相比「两遍扫描」省了什么？
6. `eq_quota` 解决什么问题？不处理 tie 会怎样？
7. 为什么指针偏移可以用 `add.f32` 代替 `add.u32`？前提条件是什么？

## 9. 遗留问题（下次继续）

- [ ] `v3_cluster` 版：Threadblock Cluster 怎么把一个序列切到多个 SM（文档最后一段）
- [ ] `stage_output_and_epilogue` 的 BlockRadixSort（sorted_index 路径）
- [ ] DeepGEMM 的 `fp8_fp4_paged_sparse_mqa_logits` 怎么产出 indexer 的 logits（DSA 第一段上游）
- [ ] 采样器场景（fp32 + vocab 128K）与 indexer 场景的 kernel 差异
