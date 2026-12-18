# TMEM 分配 + 指令描述符 + UTCCP（SM100 存储与拷贝底层）

> 仓库：`third_party/DeepGEMM`
> 定位：notes/29 的 §9 遗留 —— **SM100 的存储与拷贝底层**：TMEM 分配原语、
> `InstrDescriptorBlockScaled` 位宽、UTCCP 拷贝指令。
> 学习方式：只走一条线：**TMEM 分配/释放 → 指令描述符位宽 → UTCCP 拷贝 →
> Mega MoE 里的组装**。
> 行号全部对照 `third-party/cutlass/` 头文件 + `deep_gemm/` 源码核验。

---

> 🖼 配图：[图 5](35-diagrams.md)（TMEM/tcgen05）、[图 10](35-diagrams.md)（描述符位域）

## 0. 一句话结论

TMEM（tensor memory）是 SM100 的片上累加器阵列（128 DP × 512 COL × 32bit），
用 `tcgen05.alloc/dealloc` 按**列片**（32 列）分配，2x1SM 集群共享分配权。
MMA 的形状/格式编码在 `InstrDescriptorBlockScaled`（32-bit：M/N 维 + A/B SF id + 格式），
数据进 TMEM 靠 **UTCCP**（`tcgen05.cp`，smem → TMEM 的异步拷贝）。

---

## 1. TMEM 分配：tcgen05.alloc / dealloc（tmem_allocator_sm100.hpp，183 行）

### 1.1 容量与常量（:45-53）

```cpp
using MAX_CAPACITY_BITS = Int<128*512*32>;   // 128 DP × 512 COL × 32bit
using DP_b = constant<int32_t, (1 << 21)>;   // DP（数据通路）步长（bit 寻址）
template <class T = uint32_t>
using DP = constant<int32_t, shiftl((1 << 16), tmem_ptr<T>::OffsetShift)>;  // 类型步长
```

- **TMEM 几何**：128 个 data-path（DP）lane × 512 列 × 32-bit —— 每列 128 DP × 4B =
  512B；总容量 256KB。
- 寻址：列地址为主（MMA 的 `tmem_c` 是列号），DP 步长 `1<<21` bit（bit 寻址时
  DP 之间的间隔）。

### 1.2 Allocator1Sm（:60-111）

```cpp
class Allocator1Sm {
    static constexpr int ColumnsPerAllocationSlice = 32;   // 最小分配单位 32 列
    static constexpr int Sm100TmemCapacityColumns = 512;

    allocate(num_columns, dst_ptr) {
        asm("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
            :: "r"(dst_intptr), "r"(num_columns));
        // 分配结果（TMEM 基地址）写进共享内存
    }
    free(tmem_ptr, num_columns) {
        asm("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_ptr), "r"(num_columns));
    }
    release_allocation_lock() {
        asm("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
};
```

- **约束**（注释 :68-74）：单 warp 全活跃、同一时间只有一个 warp 分配、重复分配必须
  同一 warp —— TMEM 分配是**每 CTA 一个分配许可**的硬件机制。
- `num_columns` 必须 32~512 且为 2 的幂（= 列片粒度）。
- 分配结果写到 `dst_ptr`（共享内存）—— kernel 里 `tmem_ptr_in_smem` 读取。

### 1.3 Allocator2Sm（:117-181）

```cpp
"tcgen05.alloc.cta_group::2...";   // 2x1SM 集群：两个 CTA 必须给相同 dst_ptr
```

- 集群共享分配：**两个 CTA 的同一逻辑 warp 同时发 `cta_group::2` 分配**，拿到
  **同一个 TMEM 区**（累加器跨 SM 共享的基础）。

---

## 2. InstrDescriptorBlockScaled：32-bit 指令描述符（mma_sm100_desc.hpp:425-463）

```cpp
struct InstrDescriptorBlockScaled {
    // 低 32 位
    sparsity_       : 1,  // bit [0,1)
    a_format_       : 3,  // bit [1,4)  : 0=E4M3, 1=E5M2, 3=E2M3, 4=E3M2, 5=E2M1（MXF8F6F4）
    a_major_        : 1,  // bit [4,5)
    b_format_       : 3,  // bit [5,8)
    ...
    n_dim_          : 6,  // bit [17,23) : 3 LSB 不含，N=8~256（存的是 N>>3）
    m_dim_          : 5,  // bit [24,29) : 4 LSB 不含，M=64/128/256（存 M>>4）
    max_shift_      : 2;  // bit [30,32) : WS 指令最大 shift
};
// BlockScaled 版追加：
    b_sf_id_        : 2,  // bit [4,6)  : Matrix B Scale Factor ID
    a_format_       : 3,  // bit [7,9)
    ...
    n_dim_          : 6,  // N>>3
    scale_format_   : 1,  // bit [23,24) : 0=E4M3, 1=E8M0
    m_dim_          : 5,  // M>>4
    a_sf_id_        : 2,  // bit [29,31) : Matrix A Scale Factor ID
    k_size_         : 1;  // bit [31,32) : MMA-K 维
};
```

- **形状编码**：`m_dim_ = M>>4`（M 以 16 为单位）、`n_dim_ = N>>3`（N 以 8 为单位）
  —— 寄存器位宽限制（5 bit 存 M、6 bit 存 N）。
- **SF id**：`a_sf_id_` / `b_sf_id_` = 2-bit，来自 **TMEM 地址高 2 位**
  （:604-605）：`(tmem_sfa_addr & 0xC0000000) >> 30` —— SFA/SFB 列号的高位编码成 id，
  MMA 从 TMEM 里按 id 找 scale。
- `a_format_`：MXF8F6F4 的格式枚举（E4M3/E5M2/E2M3/E3M2/E2M1）—— 混合格式的编码。
- 这就是 Mega MoE 里 `make_runtime_instr_desc_with_sf_id`（mma/sm100.cuh:144-148）
  填 `a_sf_id_/b_sf_id_` 的位域。

---

## 3. UTCCP：smem → TMEM 的异步拷贝（copy_sm100.hpp:369-…）

```cpp
struct SM100_UTCCP_128dp256bit_1cta {
    copy(src_addr /*uint64 smem desc*/, dst_addr /*uint32 tmem col*/) {
        asm("tcgen05.cp.cta_group::1.128x256b [%0], %1;"
            :: "r"(dst_addr), "l"(src_addr));
    }
};
struct SM100_UTCCP_128dp256bit_2cta { ... "cta_group::2.128x256b" ... };
struct SM100_UTCCP_128dp128bit_1cta { ... "128x128b" ... };
```

- **`tcgen05.cp`**：把 smem 数据拷进 TMEM（UTCCP = Universal Tensor Core Copy）。
  - `128x256b`：128 个 DP lane × 256-bit 载荷（每 lane 32B）；`128x128b` 是半宽版。
  - 源是 **smem 描述符**（64-bit），目标是 **TMEM 列地址**（32-bit）。
- Mega MoE 里 SF 走 UTCCP（notes/24 :900-913）：SFA/SFB 从 smem 拷进 TMEM 专用列
  （`kTmemStartColOfSFA/SFB`），之后 MMA 按 SF id 读 —— 这就是「scale 住 TMEM」的机制。
- `128dp256bit` 的变体：`2cta`（集群版，两个 CTA 协作）、`1cta`（单 CTA）。

---

## 4. 组装：Mega MoE 里的完整使用（sm100_fp8_fp4_mega_moe.cuh）

```cpp
// 1. TMEM 分配（kernel 开头）
Allocator().allocate(kNumTmemCols, &shared_storage.tmem_ptr_in_smem);   // :287

// 2. MMA 时 SF 先 UTCCP 进 TMEM
cute_utccp_t::copy(sf_desc, kTmemStartColOfSFA + i * 4);                // :906

// 3. 指令描述符组装
const auto runtime_instr_desc = make_runtime_instr_desc_with_sf_id(
    instr_desc, k, k);                                                  // :918-919
ptx::SM100_MMA_MXF8F6F4_2x1SM_SS::fma(
    b_desc, a_desc, accum_stage_idx * UMMA_N,
    k_block_idx > 0 or ..., runtime_instr_desc,
    kTmemStartColOfSFB, kTmemStartColOfSFA);                            // :924-927

// 4. 结束释放
Allocator().free(0, kNumTmemCols);                                      // :1381
```

---

## 5. 🗣 费曼检查点（TMEM/UTCCP/指令描述符）

1. TMEM 的几何是什么（DP × COL × bit）？为什么按 32 列分配？
2. `Allocator2Sm` 和 `Allocator1Sm` 差在哪？为什么 2x1SM 要两个 CTA 给相同 dst_ptr？
3. `m_dim_ = M>>4` / `n_dim_ = N>>3` 为什么这样编码？
4. `a_sf_id_` 从哪来？为什么是 TMEM 地址的高 2 位？
5. `a_format_` 的枚举是什么？MXF8F6F4 混合格式怎么表达？
6. `tcgen05.cp.128x256b` 的 128/256 各是什么？源和目标各是什么寻址？
7. 为什么 scale 要 UTCCP 进 TMEM 而不是留在 smem 让 MMA 读？

## 6. 遗留问题（下次继续）

- [ ] `tcgen05.ld` / `tcgen05.st`（TMEM → 寄存器/全局的读取）—— epilogue 用
- [ ] `tcgen05.fence::before/after_thread_sync` 的完整语义（cache 一致性）
- [ ] SM120 的 MMA 差异（`sm120_gemm.cuh` 相关）
- [ ] P7 面试复述（90 题 + 笔记 12-29 的费曼检查点）
