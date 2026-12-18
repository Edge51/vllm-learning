# SM100 tcgen05 MMA：utcmma 指令与 TMEM 流水（对比 WGMMA）

> 仓库：`third_party/DeepGEMM`
> 定位：notes/28 的 §7 遗留 —— **SM100 的 MMA 底层**：`tcgen05.mma` 指令语义 +
> TMEM 累加器流水，与 SM90 的 WGMMA（notes/28）正面对照。
> 学习方式：只走一条线：**tcgen05.mma 指令格式 → MXF8F6F4 block_scale 变体 →
> TMEM 描述符 → fence/commit 流水 → 与 WGMMA 对照**。
> 行号全部对照 `deep_gemm/include/deep_gemm/ptx/tcgen05.cuh`（245 行）+
> `deep_gemm/include/deep_gemm/mma/sm100.cuh`（160 行）核验。

---

> 🖼 配图：[图 5](35-diagrams.md)（TMEM/tcgen05）、[图 6](35-diagrams.md)（三架构 MMA）

## 0. 一句话结论

SM100 的 MMA 是 **`tcgen05.mma`**（tensor core gen5）：A/B 通过 64-bit smem 描述符引用
共享内存，累加器在 **TMEM**（tensor memory，按列地址寻址），scale 也走 TMEM 专用列。
`cta_group::2` = **2x1SM 集群**（两个 SM 共享一个 TMEM 累加器）—— 这是 Mega MoE 用的
形态。异步语义和 WGMMA 平行：`tcgen05.commit` 成组、mbarrier 等完成、fence 隔离线程同步。

---

## 1. 指令格式：tcgen05.mma（tcgen05.cuh:55-86）

```cpp
struct SM100_MMA_MXF8F6F4_SS {
    fma(desc_a, desc_b, tmem_c, scale_c, desc, tmem_sfa, tmem_sfb) {
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%5], [%6], p;\n\t"
        //                        ^tmem_c       ^desc_a ^desc_b ^desc  ^tmem_sfa ^tmem_sfb
    }
};
struct SM100_MMA_MXF8F6F4_2x1SM_SS {          // Mega MoE 用的
    "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%5], [%6], p;\n\t"
};
```

- **指令字段**：
  - `cta_group::1` / `::2`：1 SM 或 **2x1SM 集群**（2 个 SM 协作，共享 TMEM 累加器）
  - `kind::mxf8f6f4`：操作数类型 —— A/B 可以是 MXFP8/F6/F4 的混合（`mxf8f6f4`）
  - `.block_scale`：block scale 模式（scale 在 TMEM 列里）
  - `[%0]` = TMEM 累加器地址（列号），`%1/%2` = A/B 的 64-bit smem 描述符
  - `%3` = 指令描述符高 32 位（`desc >> 32`），`p` = scale_c 非零谓词
    （`setp.ne.b32 p, scale_c, 0` —— scale_c 是否启用累加缩放）
  - `[%5]/[%6]` = SFA/SFB 的 **TMEM 列地址**（scale 也住在 TMEM！）
- 其他变体（同文件）：`kind::f16`（:29）、`kind::f8f6f4`（:99，非 block_scale）、
  `kind::mxf4.block_scale.block32`（:138，NVFP4）、`kind::mxf4nvf4`（:183）。

---

## 2. TMEM 描述符（mma/sm100.cuh:13-55）

```cpp
cute::UMMA::SmemDescriptor make_smem_desc(LayoutType layout, void* smem_ptr,
                                          const uint32_t& stride_byte_offset,
                                          const uint32_t& leading_byte_offset) {
    desc.version_ = 1;         // SM100 版本
    desc.lbo_mode_ = 0;        // legacy 模式
    desc.layout_type_ = layout;
    desc.start_address_ = cast_smem_ptr_to_uint(smem_ptr) >> 4;   // 16B 对齐
    desc.stride_byte_offset_ = stride_byte_offset >> 4;
    desc.leading_byte_offset_ = leading_byte_offset >> 4;
    return desc;
}

// UTCCP 的 SF 描述符：K-major 默认，原子 8×128bit，K 上只有 1 个原子 → LBO=0
make_sf_desc(smem_ptr) {
    return make_smem_desc(SWIZZLE_NONE, smem_ptr, 8 * 16, 0);   // SBO = 8 行 × 16B
}
```

- 字段名与 WGMMA 的 GmmaDescriptor 相同（start/LBO/SBO/layout），但**多了 version 和
  lbo_mode** —— SM100 的 UMMA 描述符格式升级。
- `make_sf_desc`（:42-49）：SF 描述符用 SWIZZLE_NONE（UTCCP 拷贝的 K-major 布局，
  128-bit 宽 → K 上 1 个原子 → LBO=0，SBO = 8×16B）。
- `replace_smem_desc_addr`（:51-55）：只改 start_address（描述符复用，换基址）。

---

## 3. Layout type：UMMA 版 swizzle（mma/sm100.cuh:64-81）

```cpp
to_umma_layout_type<kMajorMode, kSwizzleMode, kUseBase32, dtype_t>() {
    // 特例：float MN-major 或 kUseBase32 → SWIZZLE_128B_BASE32B（base 32B）
    if ((dtype_t == float and Major::MN) or kUseBase32)
        return SWIZZLE_128B_BASE32B;
    // 常规
    if (kSwizzleMode == 0 or 16)  return SWIZZLE_NONE;   // 16B = 无 swizzle 但交错
    if (kSwizzleMode == 32)  return SWIZZLE_32B;
    if (kSwizzleMode == 64)  return SWIZZLE_64B;
    if (kSwizzleMode == 128) return SWIZZLE_128B;
}
get_atom_base(layout) { return layout == SWIZZLE_128B_BASE32B ? 32 : 16; }
```

- 与 SM90 的映射几乎一样，多一个 `SWIZZLE_128B_BASE32B`（128B swizzle 但 base 32B，
  给 float 和 kUseBase32 用）。
- `get_atom_base`（:57-60）：原子的 MN 基数（16B 或 32B），决定 `num_non_contiguous =
  128 / atom_base`（:107）—— 128B 行里有几个原子。

---

## 4. 描述符地址推进（mma/sm100.cuh:83-142）

```cpp
advance_umma_desc_lo(base, offset, k_idx) {
    const uint32_t kPackFactor = get_smem_pack_factor<dtype_t>();
    const uint32_t byte_offset = (offset + k_idx * stride_k) * sizeof(dtype_t) / kPackFactor;
    return base + (byte_offset >> 4u);      // 右移 4 = 16B 对齐
}

make_umma_desc(base_smem_ptr, mn_idx, k_idx) {
    if (Major::K) {
        // K-major：swizzle*pack == BLOCK_K*sizeof（每块 K 上正好 1 个原子 → LBO=0）
        DG_STATIC_ASSERT(kSwizzleMode * kPackFactor == BLOCK_K * sizeof(dtype_t), ...);
        stride_byte_offset = num_non_contiguous * BLOCK_K * sizeof(dtype_t) / kPackFactor;
        leading_byte_offset = 0;
        ...
    } else {
        // MN-major：16B 时 LBO/SBO 互换（同 SM90）
        stride = num_non_contiguous * BLOCK_MN_ATOM * sizeof(dtype_t);
        leading = BLOCK_K * BLOCK_MN_ATOM * sizeof(dtype_t);
        if (kSwizzleMode == 16) swap(stride, leading);
    }
}
```

- **`kPackFactor`**（:92, :103）：FP8/FP4 的打包因子（4-bit 类型 2 个/字节），
  地址按打包后的字节算 —— 比 SM90 多的一层（SM90 的 FP4 走寄存器，smem 只有 FP8）。
- K-major 断言（:111）：`kSwizzleMode * kPackFactor == BLOCK_K * sizeof(dtype_t)` ——
  K 上 1 个 swizzle 原子，LBO 才能为 0。
- MN-major 只支持 `kPackFactor <= 1`（:122）—— 打包只在 K-major 下用。

---

## 5. 指令描述符：运行时组装（mma/sm100.cuh:144-158）

```cpp
// 把 SF id 写进指令描述符（高 32 位）
make_runtime_instr_desc_with_sf_id(desc, sfa_id, sfb_id) {
    desc.a_sf_id_ = sfa_id; desc.b_sf_id_ = sfb_id;
    return static_cast<uint64_t>(static_cast<uint32_t>(desc)) << 32;
}
// 动态改 UMMA N（尾块小 M 用小 N）
update_instr_desc_with_umma_n(desc, umma_n) { desc.n_dim_ = umma_n >> 3; }
```

- 指令描述符（`InstrDescriptorBlockScaled`）编码 MMA 的**形状和 SF id**：M/N/K 维、
  `a_sf_id`/`b_sf_id`（引用 TMEM 里 SFA/SFB 列的编号）。
- `n_dim_ = umma_n >> 3`：N 以 8 为单位存（寄存器位宽限制）。
- Mega MoE 里（sm100_fp8_fp4_mega_moe.cuh:918-927）每 k 循环 `make_runtime_instr_desc_with_sf_id`
  后 `fma(b_desc, a_desc, accum_stage_idx*UMMA_N, ..., kTmemStartColOfSFB, kTmemStartColOfSFA)`。

---

## 6. 异步流水：fence / commit / mbarrier（tcgen05.cuh:232-245）

```cpp
umma_arrive_no_elect(barrier) {
    asm("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];");
    //      提交 MMA 组 → 到达共享内存里的 mbarrier（cluster 作用域）
}
tcgen05_before_thread_sync() { asm("tcgen05.fence::before_thread_sync;"); }   // 同步前 fence
tcgen05_after_thread_sync()  { asm("tcgen05.fence::after_thread_sync;"); }    // 同步后 fence
```

- **提交**：`tcgen05.commit` 把已发射的 MMA 标记成一组，并**自动到达一个 mbarrier**
  —— 消费者等 mbarrier 就知道这组 MMA 完成（不需要 wait_group 计数，比 WGMMA 更直接）。
- **fence 对**：`before_thread_sync` / `after_thread_sync` 包住 `bar.sync`/mbarrier 等待
  —— 保证 TMEM 读写与线程同步的正确顺序（TMEM 是异步资源，线程同步可能重排）。
- Mega MoE 用法（sm100_fp8_fp4_mega_moe.cuh:871-884）：`tmem_empty_barriers.wait` 前
  `tcgen05_after_thread_sync`，`umma_arrive_multicast_2x1SM` 后 `empty_barrier_arrive`。

---

## 7. 对照表：WGMMA（SM90）vs tcgen05 MMA（SM100）

| 维度 | WGMMA（SM90） | tcgen05.mma（SM100） |
|---|---|---|
| 指令 | `wgmma.f32...` | `tcgen05.mma.cta_group::{1,2}...` |
| 累加器 | **寄存器**（`float accum[]`） | **TMEM**（列地址寻址） |
| 集群 | 无 | `cta_group::2` = 2x1SM 共享 TMEM |
| 描述符 | `GmmaDescriptor`（14+14+14+3+2 bit） | `UMMA::SmemDescriptor`（+version/lbo_mode） |
| 打包 | 无（FP4 走寄存器 RS） | `kPackFactor`（FP8/FP4 打包进 smem 描述符地址） |
| Scale 位置 | smem 描述符 / 寄存器 | **TMEM 专用列**（UTCCP 拷入） |
| 完成通知 | `wgmma.commit_group` + `wait_group N` | `tcgen05.commit` + **mbarrier 自动到达** |
| 线程同步 fence | 无专用 | `tcgen05.fence::before/after_thread_sync` 对 |

> 一句话：**SM90 用寄存器当累加器、靠 wait_group 计数；SM100 用 TMEM 当累加器、
> scale 也进 TMEM、靠 mbarrier 自动到达**。指令描述符格式升级（version/lbo_mode）
> 但 LBO/SBO/start/layout 的编码思路一脉相承。

---

## 8. 🗣 费曼检查点（tcgen05）

1. `tcgen05.mma.cta_group::2` 的 `::2` 是什么？为什么 Mega MoE 用它？
2. `kind::mxf8f6f4.block_scale` 每个词什么意思？`p` 谓词从哪来、控制什么？
3. 为什么 SFA/SFB 是 `[%5]/[%6]` 的 TMEM 列而不是 smem 地址？
4. SM100 描述符比 SM90 多了什么字段？`kPackFactor` 解决什么问题？
5. `tcgen05.commit` 和 WGMMA 的 `commit_group` 有什么本质区别？
6. `before/after_thread_sync` fence 对为什么必要？
7. `update_instr_desc_with_umma_n` 为什么 `n_dim_ = umma_n >> 3`？

## 9. 遗留问题（下次继续）

- [ ] `tcgen05.alloc` / `tcgen05.relinquish_alloc_permit`（TMEM 分配原语）
- [ ] `InstrDescriptorBlockScaled` 的确切位宽（a_sf_id/b_sf_id/n_dim 布局）
- [ ] UTCCP（`SM100_UTCCP_128dp256bit_1cta`）的拷贝语义
- [ ] P7 面试复述（46 题 + 笔记 12-28 的费曼检查点）
