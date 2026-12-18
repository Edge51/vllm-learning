# WGMMA 指令与 GMMA 描述符编码（SM90 MMA 底层）

> 仓库：`third_party/DeepGEMM`
> 定位：notes/27 的 §7 遗留 —— **SM90 Mega MoE 的 MMA 底层**：WGMMA 的异步流水语义 +
> 共享内存描述符（GMMA descriptor）怎么编码。
> 学习方式：只走一条线：**WGMMA 流水原语（fence/commit/wait）→ smem 描述符字段 →
> layout type（swizzle 模式）→ 描述符地址推进**。
> 行号全部对照 `deep_gemm/include/deep_gemm/ptx/wgmma.cuh`（29 行）+
> `deep_gemm/include/deep_gemm/mma/sm90.cuh`（330 行）核验。

---

> 🖼 配图：[图 10](35-diagrams.md)（描述符位域）

## 0. 一句话结论

WGMMA 是**异步的 warpgroup 级 MMA**：发指令后不等结果，靠 `wgmma.commit_group` 把
一组指令「成组提交」，`wgmma.wait_group` 等到前 N 组完成。A/B 操作数通过
**GMMA 描述符**引用共享内存（64-bit：起始地址 + layout type + 两个 byte offset），
描述符编码了 swizzle 布局 —— 这决定了 smem 里数据怎么排、WGMMA 怎么读。

---

## 1. WGMMA 异步流水原语（ptx/wgmma.cuh，29 行）

```cpp
CUTLASS_DEVICE void warpgroup_arrive() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");       // 数据就绪围栏
}
CUTLASS_DEVICE void warpgroup_commit_batch() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); // 提交一组 WGMMA
}
CUTLASS_DEVICE void warpgroup_fence_operand(float& reg) {           // RS 操作数依赖围栏
    asm volatile("" : "+f"(reg) :: "memory");
}
template <int N>
CUTLASS_DEVICE void warpgroup_wait() {
    DG_STATIC_ASSERT(N >= 0 and N <= 7, "WGMMA wait: N must be in range [0, 7]");
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");  // 等前 N 组
}
```

- 四条指令构成 WGMMA 的**异步流水协议**：
  1. `wgmma.fence` —— 保证 smem/寄存器操作数对 WGMMA 可见（写操作数后的围栏）
  2. `wgmma.*`（MMA 本体，见 mma/sm90.cuh 的 `MMA::fma`）—— 异步发射
  3. `wgmma.commit_group` —— 把已发射的指令标记为一组（组 = 一次可等待的单位）
  4. `wgmma.wait_group N` —— 等「还没完成」的组数 ≤ N（N=0 全等）
- 这是和「TMEM + tcgen05 流水」平行的 Hopper 异步机制；`fence_operand` 用于
  RS-WGMMA（寄存器操作数）—— 寄存器被上一指令写后要先 fence 再当 WGMMA 操作数。

---

## 2. GMMA 描述符：64-bit 编码（mma/sm90.cuh:231-246）

```cpp
cute::GmmaDescriptor make_smem_desc(PointerType smem_ptr, const int& layout_type,
                                    const uint32_t& leading_byte_offset = 0,
                                    const uint32_t& stride_byte_offset = 1024) {
    // NOTES: 默认 LBO/SBO 是 K-major 的
    const auto uint_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    desc.bitfield.start_address_    = uint_ptr >> 4;      // 基地址（16B 对齐，去掉低 4 位）
    desc.bitfield.layout_type_      = layout_type;        // swizzle 模式（2 bit）
    desc.bitfield.leading_byte_offset_  = leading_byte_offset >> 4;   // 原子内偏移
    desc.bitfield.stride_byte_offset_   = stride_byte_offset >> 4;    // 原子间步长
    desc.bitfield.base_offset_ = 0;
    return desc;
}
```

- **描述符字段**（都在 bitfield 里，64-bit 总宽；`third-party/cutlass/include/cute/arch/mma_sm90_desc.hpp:110-125`）：
  - `start_address_`：**14 bit**，smem 地址右移 4（16 字节对齐），另有 2 bit 未用
  - `leading_byte_offset_`（LBO）：**14 bit**，原子内部字节偏移（右移 4 存）
  - `stride_byte_offset_`（SBO）：**14 bit**，原子间字节步长（右移 4 存）
  - `base_offset_`：3 bit
  - `layout_type_`：**2 bit**，编码 swizzle（见 §3）
- `__cvta_generic_to_shared`：通用地址 → 共享内存地址（cvta 指令）。

---

## 3. layout type：swizzle 模式映射（mma/sm90.cuh:260-272）

```cpp
to_gmma_layout_type<kSwizzleMode>() {
    if (kSwizzleMode == 0)   return LayoutType::INTERLEAVE;
    if (kSwizzleMode == 16)  return LayoutType::INTERLEAVE;   // 16B = 无 swizzle 但交错
    if (kSwizzleMode == 32)  return LayoutType::B32;          // 32B swizzle
    if (kSwizzleMode == 64)  return LayoutType::B64;          // 64B swizzle
    if (kSwizzleMode == 128) return LayoutType::B128;         // 128B swizzle
}
```

- swizzle 模式 = **bank 冲突避免的粒度**（32/64/128 字节 = 把连续行 XOR 交错到不同
  bank 组）。SM90 Mega MoE 里：`kSwizzleAMode = 128`、`kSwizzleBMode = 64`、
  `kSwizzleSharedBMode = 128`（sm90_fp8_fp4_mega_moe.cuh:231-233）。
- `INTERLEAVE`（0/16）：无 swizzle，数据按 16B 原子交错（normal layout）。

---

## 4. 描述符地址推进（mma/sm90.cuh:274-316）

```cpp
// K-major：K 是连续维
get_gmma_desc_stride_k<kMajorMode, BLOCK_MN, kSwizzleMode, dtype_t>() {
    return kMajorMode == Major::K ? 1 : get_inner_block_atom_size<BLOCK_MN, kSwizzleMode, dtype_t>();
}

advance_gmma_desc_lo(base, mn_idx, k_idx, offset=0) {
    return base + ((offset + mn_idx*BLOCK_K + k_idx*stride_k) * sizeof(dtype_t)) >> 4;
}

make_gmma_desc(base_smem_ptr, mn_idx, k_idx) {
    if (kMajorMode == Major::K) {
        // K-major：swizzle 必须 128B（BLOCK_K 恒 128）
        DG_STATIC_ASSERT(kSwizzleMode == BLOCK_K * sizeof(dtype_t), ...);
        stride_byte_offset = 8 * BLOCK_K * sizeof(dtype_t);   // 8 行一个原子，行间步长
        leading_byte_offset = 0;                               // K 上只有 1 个原子
        return make_smem_desc(base + mn_idx*BLOCK_K + k_idx*stride_k, layout, 0, stride_byte_offset);
    } else {
        // MN-major：原子大小 = kSwizzleMode（MN 上）
        stride_byte_offset = 8 * BLOCK_MN_ATOM * sizeof(dtype_t);
        leading_byte_offset = BLOCK_K * BLOCK_MN_ATOM * sizeof(dtype_t);
        if (kSwizzleMode == 16) swap(stride, leading);        // 16B 时 LBO/SBO 交换
        return make_smem_desc(base + mn_idx*BLOCK_K + k_idx*stride_k, layout, leading, stride);
    }
}
```

- **原子形状**：GMMA 的 smem 原子是 `8 × kSwizzleMode`（K-major 时 8 行 × 128B 的
  K 段；MN-major 时 128B × 8 行的 MN 段）—— 注释 :291, :305 写明。
- `mn_idx`/`k_idx` 推进：K-major 时 `mn_idx` 步进 `BLOCK_K` 个元素（换一行的 K 段）、
  `k_idx` 步进 `stride_k`（K 连续，步长 1 个元素）；地址右移 4 进描述符低 32 位。
- `kSwizzleMode == 16` 的 swap（:311-312）：16B 时 LBO/SBO 语义互换（非 swizzle 交错的
  特殊性）。

---

## 5. 在 Mega MoE 里的用法（sm90_fp8_fp4_mega_moe.cuh:909-913）

```cpp
// RS 路径：A 是寄存器（FP4 反量化），只有 B 需要描述符
auto b_desc = mma::sm90::make_smem_desc(
    shared_storage.smem_a[0] + (kTokensOnM ? math_wg_idx * WGMMA::M * BLOCK_K : 0u),
    to_gmma_layout_type<Major::K, kSwizzleAMode, a_dtype_t>());
// SS 路径：A 也是共享内存，需要描述符
auto shared_a_desc = mma::sm90::make_smem_desc(
    shared_storage.smem_b[0] + (kTokensOnM ? 0 : first_row_tile_idx * WGMMA::M * kNumSharedWeightBytesPerRow),
    to_gmma_layout_type<Major::K, kSwizzleSharedBMode, shared_b_dtype_t>());
```

- `kTokensOnM`（notes/27 §3）决定 token 在 A 还是 B：A 在寄存器时只建 B 描述符；
  A 也在 smem 时建两个描述符。
- 描述符携带**base + mn/k 偏移**，WGMMA 发射时直接 `MMA::fma(desc_a, desc_b, accum, ...)`。

---

## 6. 🗣 费曼检查点（WGMMA/GMMA 描述符）

1. WGMMA 的四条异步原语各做什么？为什么要「成组提交」而不是逐条等？
2. `wait_group N` 的 N 语义是什么？（还没完成 ≤ N？已完成 ≥ 若干？）
3. GMMA 描述符的 5 个字段各编码什么？为什么地址要右移 4？
4. LBO 和 SBO 各是什么？K-major 和 MN-major 的原子形状差在哪？
5. swizzle 模式（32/64/128B）解决什么问题？为什么 16B 时 LBO/SBO 要 swap？
6. RS-WGMMA 和 SS-WGMMA 各需要几个描述符？为什么？
7. `advance_gmma_desc_lo` 的 mn/k 步进怎么算？右移 4 的意义？

## 7. 遗留问题（下次继续）

- [ ] `SM100_MMA_MXF8F6F4_2x1SM_SS` 的 tcgen05 指令语义（utcmma 的 smem 描述符编码）
- [ ] `cute::GmmaDescriptor` 的确切位宽布局 ✅ 已核（14+14+14+3+2 bit，见 §2）
- [ ] `MMA::fma` 的 `ScaleOut::One/Zero` 语义（累加 vs 覆盖）
- [ ] P7 面试复述（46 题 + 笔记 12-28 的费曼检查点）
