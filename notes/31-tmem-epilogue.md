# TMEM 读取与 epilogue：tcgen05.ld 的用法（SM100 收尾）

> 仓库：`third_party/DeepGEMM`
> 定位：notes/30 的 §6 遗留 —— **TMEM → 寄存器的读取**（epilogue 消费 MMA 结果），
> 以及 epilogue 里的流水（预取 + fence + 释放）。
> 学习方式：只走一条线：**tcgen05.ld 指令族 → 16dp256b1x（Mega MoE 用）→
> epilogue 预取流水（load_epi_block / prefetch / release）→ fence 语义**。
> 行号全部对照 `third-party/cutlass/include/cute/arch/copy_sm100.hpp` +
> `deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh` 核验。

---

> 🖼 配图：[图 5](35-diagrams.md)（TMEM/tcgen05）

## 0. 一句话结论

MMA 结果在 TMEM 里，epilogue 用 **`tcgen05.ld`**（TMEM → 寄存器）读出来再处理。
Mega MoE 用的是 `SM100_TMEM_LOAD_16dp256b1x`：一次读 **16 个 DP lane × 256-bit**，
两次调用（第二个地址带 DP 偏移 `0x00100000`）凑齐 32 个 lane 的一个 atom。
epilogue 用「寄存器环预取」隐藏 TMEM 读延迟，`fence_view_async_tmem_load` 保证读可见，
读完释放 TMEM 列片（`tcgen05.dealloc`）。

---

## 1. tcgen05.ld 指令族（copy_sm100.hpp:3474-…）

```cpp
struct SM100_TMEM_LOAD_32dp32b4x {
    copy(src_addr, dst0, dst1, dst2, dst3) {
        asm("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];");
        //  32 个 DP lane × 32-bit × 4 = 128 bit/线程的读取
    }
};
struct SM100_TMEM_LOAD_32dp32b4x_16b { ... "32x32b.x4.b32" ... };   // 16-bit 变体
```

- **命名**：`32x32b.x4` = 32 个 DP × 32-bit × 4 个值（每个 warp 线程读 4 个 u32）。
- 族系：`4x/8x/16x/32x/64x/128x`（读 4~128 个值），deep_gemm 的
  `tmem_load_32dp32b<kNumValues>`（tcgen05.cuh:216-230）按 N 选型。
- 变体：`_16b`（16-bit 载荷，bf16 场景）。

---

## 2. Mega MoE 用的：16dp256b1x（copy_sm100.hpp:1023-1026 用法）

```cpp
cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr, values[0..3]);       // 读 16 DP × 256bit
cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000, values[4..7]);  // 第二个 DP 半区
```

- **为什么 16dp 而不是 32dp**：`SM100_TMEM_LOAD_16dp256b1x` 一次读 16 个 DP lane ×
  256-bit（每线程 4 个 u32），**两次调用**分别读 DP lane 0-15 和 16-31。
- **`| 0x00100000` 的语义**（已对照 `cute/pointer.hpp` + `tmem_allocator_sm100.hpp`）：
  TMEM 地址 = 列号（高 16 位）| DP 偏移（低 16 位）；uint32 类型下 `DP = 1<<16`，
  所以 **16 个 lane 的偏移 = `16 << 16 = 0x00100000`** —— 第二次调用读 DP lane 16-31。
- 一个 `ATOM_M=8` 的 store block 读 8 行 × `ATOM_M` 个值：两个 16dp 调用凑 32 lane。

---

## 3. epilogue 的预取流水（sm100_fp8_fp4_mega_moe.cuh:1016-1062）

```cpp
// 把 TMEM 的 store block 读到「寄存器环」（kNumBuffers 级）
load_epi_block(s, raw_values):
    for i < kNumAtomsPerStore:
        tmem_addr = accum_stage_idx * UMMA_N + wg*WG_BLOCK_M + (s*kNumAtomsPerStore + i)*ATOM_M;
        SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr, values[0..3]);
        SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000, values[4..7]);

// 最后一个有效块：fence + 立即释放 TMEM（后面不再读它）
load_epi_block_if_valid(s, ...):
    if (s < num_valid_store_blocks) {
        load_epi_block(s, raw_values);
        if (s + 1 == num_valid_store_blocks) {
            fence_view_async_tmem_load();   // 保证 TMEM 读可见
            release_tmem();                 // 释放该 TMEM 列片（tcgen05.dealloc）
        }
    }

// 预取前 kNumPrefetchStages 块（不等）；无有效块直接释放
prefetch_prologue(...):
    for s < kNumBuffers - 1: load_epi_block_if_valid(s, ...);
    if (num_valid_store_blocks == 0) release_tmem();

// 处理块 s 前：等它的读（kNumPrefetchStages 轮前发的），再发 s + prefetch 的读
wait_and_prefetch_next(s, ...):
    fence_view_async_tmem_load();
    if (kNumPrefetchStages > 0) load_epi_block_if_valid(s + kNumPrefetchStages, ...);
```

- **寄存器环预取**：`raw_values[kNumBuffers][kNumAtomsPerStore][ATOM_M]` 三级数组，
  块 `s` 的处理和块 `s+kNumPrefetchStages` 的 TMEM 读重叠 —— 隐藏 TMEM 读延迟
  （TMEM 读是慢速异步操作）。
- **fence 位置**：`fence_view_async_tmem_load()`（:1037, :1059）在「等之前发的读」和
  「读下一块」之间 —— 保证之前 async TMEM 读的结果对当前线程可见（async 视图 fence）。
- **提前释放**：最后一个有效块读完立即 `release_tmem()`（:1038）—— 不等的块就不用
  占着 TMEM 列，提高流水利用率。
- 之后（notes/24 §5）读出的值做 SwiGLU + amax + FP8 cast 写回。

---

## 4. fence 语义小结（贯穿 29-30 轮的收集）

| fence | 指令 | 作用 |
|---|---|---|
| 线程同步前 | `tcgen05.fence::before_thread_sync` | 保证 TMEM 写（MMA/UTCCP）在 bar.sync 前可见 |
| 线程同步后 | `tcgen05.fence::after_thread_sync` | 保证 TMEM 读在 bar.sync 后不被重排 |
| 异步读可见 | `fence_view_async_tmem_load` | TMEM async 读结果对当前线程可见 |
| 操作数可见 | `wgmma.fence.sync.aligned`（SM90） | WGMMA 操作数（smem/寄存器）就绪 |

- 这些 fence 都源于同一个问题：**TMEM 是异步硬件资源，普通线程同步不保证它与
  寄存器的顺序**，必须显式 fence。

---

## 5. 🗣 费曼检查点（TMEM 读/epilogue）

1. `tcgen05.ld.32x32b.x4` 的 32/32/4 各是什么？一次读多少数据？
2. Mega MoE 为什么用 `16dp256b1x` 两次调用而不是一次 32dp？`0x00100000` 是什么？
3. 寄存器环预取怎么隐藏 TMEM 读延迟？`kNumBuffers` 和 `kNumPrefetchStages` 什么关系？
4. `fence_view_async_tmem_load` 为什么要放在「等读」和「发下一块读」之间？
5. 为什么最后一个有效块要提前 `release_tmem`？释放的是谁分配的什么？
6. TMEM 读出来的数据在 Mega MoE 里做什么？（SwiGLU + amax + FP8 cast？）
7. `before/after_thread_sync` 和 `fence_view_async_tmem_load` 各解决 TMEM 的什么问题？

## 6. 遗留问题（下次继续）

- [ ] SM120 的 MMA/存储差异（`sm120_gemm.cuh`、`sm120_epilogue.hpp`）
- [ ] `tcgen05.st` 的完整用法（哪些场景写 TMEM 而不是靠 MMA/UTCCP）
- [ ] `ATOM_M` / `STORE_BLOCK_M_L1/L2` 的推导（epilogue 分块粒度）
- [ ] P7 面试复述（46 题 + 笔记 12-30 的费曼检查点）
