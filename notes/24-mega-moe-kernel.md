# Mega MoE Kernel：四 warp 角色 + L1/L2 环 + combine（源码漫游）

> 仓库：`third_party/DeepGEMM`
> 定位：notes/23 的 §8 遗留 —— **`sm100_fp8_fp4_mega_moe.cuh`（1546 行）kernel 主体**：
> warp 角色分工、L1 epilogue（FP8 cast + 写激活）、L2 epilogue（NVLink 写回原 rank）、combine。
> 学习方式：只走一条线：**warp 角色 → TMA 加载 warp（A/B）→ MMA warp → 调度 warp →
> L1 epilogue（FP8 + SF）→ L2 epilogue（NVLink 远程写）→ combine（top-k 归约）**。
> 行号全部对照实际源码核验。

---

> 🖼 配图：[图 25](35-diagrams.md)（环形槽生命周期）

## 0. 一句话结论

Mega MoE kernel 是**一台完整的 MoE 流水线工厂**：dispatch warp 做 EP 通信、TMA warp 搬
激活/权重、MMA warp 发 utcmma、epilogue warp 做 L1 的 FP8 cast 与 L2 的 NVLink 远程写回，
最后 combine 段按 top-k 权重归约。整条流水由 `MegaMoEScheduler`（notes/23）驱动，
L1→L2 的依赖用 64-bit mask 追踪，L1 的空槽计数管理**环形缓冲复用**。

### 0.1 数据流图（先看图，再读下文）

```mermaid
flowchart TD
    subgraph EP["dispatch warps（拉模式）"]
        P1["计数打包 (1<<32)|count 广播"] --> P2["rank 轮转 min-peeling"]
        P2 --> P3["TMA 从远端 input 拉到本地 L1 环槽"]
    end
    P3 --> A["TMA-A: 激活 → smem"]
    W["TMA-B: 专家权重 → smem"] --> B["utcmma（TMEM 累加）"]
    A --> B
    B --> E1["L1 epilogue: SwiGLU + FP8 cast"]
    E1 --> E2["L2 输入（l2_acts + UE8M0 scale）"]
    E2 --> B2["L2 utcmma（等 l2_full_mask）"]
    B2 --> E3["L2 epilogue: src_metadata 指路"]
    E3 --> E4["NVLink 写回原 rank combine 缓冲"]
    E4 --> C["combine: top-k 加权归约 → y"]
```

> 完整图集见 `notes/35-diagrams.md`。

---

## 1. Warp 角色分工（kernel 入口附近）

| warp 范围 | 角色 | 职责 |
|---|---|---|
| `warp_idx < kNumDispatchWarps` | dispatch（EP 通信） | 环形交换 token（对称缓冲），见 notes/22 |
| `== kNumDispatchWarps` | **TMA-A warp** | 搬 token 激活 + SFA（:700-761） |
| `== kNumDispatchWarps+1` | **TMA-B warp** | 搬专家权重 + SFB（:762-…） |
| `== kNumDispatchWarps+2` | **MMA warp** | utcmma 指令发射（:854-944） |
| `== kNumDispatchWarps+3` | **调度 warp** | 只有 leader CTA 跑 `scheduler.mainloop`（:949-951） |
| `>= kNumDispatchWarps + kNumMMANonEpilogueWarps` | **epilogue warps** | L1/L2 结果处理 + combine（:952-…） |

- epilogue warpgroup 划分（:975-979）：`WG_BLOCK_M = BLOCK_M/2`，2 warpgroup 分 BM，
  4 warp 分 BN，store block 再按 `ATOM_M` 切。

---

## 2. TMA-A warp：等 token 到达 + 搬激活（:700-761）

```cpp
while (scheduler.get_next_task(task_info)) {
    // 按 phase 选 tensor map（Linear1/2、SharedLinear1/2）
    const uint32_t pool_block_idx = task_info.pool_block_idx;
    const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
    const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;

    // 等整个 token 到达（dispatch 写完）
    if (Linear1) { while (ld_acq(l1_full_count[block_idx]) != expected); }
    else if (SharedLinear2) { while (ld_acq(shared_l2_full_count) != expected_blocks); }

    L2KBlockDependency l2dep(mask[ring_block_idx], pool_block_idx / kNumRingBlocks);
    for (k_block) {
        if (Linear2) l2dep.wait(k_block);        // L2 等 L1 就绪
        empty_barriers[stage].wait(phase ^ 1);   // 等消费者释放
        tma::copy<...>(tensor_map_a, smem_a, k_idx, m_idx, 2);  // 2-CTA multicast
        ...
    }
}
```

- **环形槽位映射**：`pool_block_idx % kNumRingBlocks` —— 物理槽循环复用，
  逻辑 pool 块索引 → ring 槽 + generation（`pool_block_idx / kNumRingBlocks`）。
- L1 要等 `l1_full_count` 到 `BLOCK_M * (generation+1)`（:721-722）—— dispatch 端每填满
  一个槽就加一次计数，环形复用后计数必须按 generation 累计。

---

## 3. TMA-B warp：搬专家权重（:762-…）

```cpp
const auto n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0 : 1);
const uint32_t half_n = shape_n / 2, n_idx = n_block_idx * BLOCK_N, half_idx = n_idx >= half_n;
// gate/up 交错：n_idx >= half_n 时是 up 半区（interleave 后 N 维 = [gate; up]）
tma::copy_nd<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t, 4>(
    tensor_map_b, smem_b, 2, k_idx, half_n_idx, half_idx, expert_idx);
tma::copy<BLOCK_N, 1, 0>(tensor_map_sfb, smem_sfb, sfb_n_idx, sfb_k_idx, 2);
```

- `n_block_idx = n_cluster_idx * 2 + CTA-in-cluster`：2-CTA cluster 各负责 N 的一半。
- **expert_idx 进 TMA 坐标**（:794）：`sfb_k_idx = local_expert_idx * shape_sfb_k + ...`
  —— 权重按专家寻址（每专家的权重是独立的 `[N, K]` 块，TMA 用 expert 维索引）。

---

## 4. MMA warp：utcmma + SF 进 TMEM（:854-944）

```cpp
while (scheduler.get_next_task(task_info)) {
    // 按有效 M 动态调 UMMA N（尾块小 M 用小 N）
    mma::sm100::update_instr_desc_with_umma_n(instr_desc, task_info.get_umma_aligned_valid_m());
    // 等 TMEM 空（accumulator 流水，kNumEpilogueStages 级）
    tmem_empty_barriers[accum_stage_idx].wait(accum_phase ^ 1);
    for (k_block) {
        full_barriers[stage].wait(phase);          // 等 TMA 完成
        // UTCCP 把 SFA/SFB 拷进 TMEM（scale 也走 TMEM！）
        cute_utccp_t::copy(sf_desc, kTmemStartColOfSFA + i*4);
        // UMMA 指令
        ptx::SM100_MMA_MXF8F6F4_2x1SM_SS::fma(b_desc, a_desc, accum_stage_idx*UMMA_N, ...);
    }
}
```

- **SF 走 UTCCP 进 TMEM**（:900-913）：SFA/SFB 的 scale 用 UTCCP 拷到 TMEM 的专用列
  （`kTmemStartColOfSFA/SFB`），utcmma 直接读 —— 不像普通 GEMM 是 smem。
- `SM100_MMA_MXF8F6F4_2x1SM_SS`：2x1SM（双 SM 集群）的 MXFP8/F6/F4 融合 MMA。
- 多播 `umma_arrive_multicast_2x1SM`（:878）：barrier 按 2-CTA 多播到达。

---

## 5. L1 epilogue：激活 + FP8 cast（:1180-1271）

```cpp
// 计算 amax → UE8M0 scale
const uint2 sf_exp = {get_ue8m0_sf_exp(amax.x), get_ue8m0_sf_exp(amax.y)};
const float2 sf_inv = {get_ue8m0_sf_inv(sf_exp.x), ...};
// SwiGLU：gate 和 up 各自缩放
const auto fp8x4 = __nv_fp8x4_e4m3(make_float4(upper, lower));
// STSM 写 smem（64B swizzle，SwiGLU 所以除以 2）
ptx::SM100_U8x4_STSM_T<__nv_fp8x4_e4m3>::copy(fp8x4_values, smem_ptr);
// SF 写 l2_sf_buffer（UE8M0，MN-major）
sf_base_ptr[sf_addr] = sf_exp.x;
// TMA store 激活到 l1 输出缓冲
cute::SM90_TMA_STORE_2D::copy(tensor_map_l1_output, smem_d.l1, out_n_idx, m_idx);
// 通知 L2 + 计数
L2KBlockDependency::arrive(l2_full_mask[ring_block_idx], n_block_idx);  // L2 依赖就绪
red_add(l1_empty_count[ring_block_idx], 1);                            // 环形槽可复用
```

- L1 输出 = **FP8 激活 + UE8M0 scale**（`l2_acts` 缓冲），SwiGLU 的 gate/up 在
  interleave 布局里相邻。
- 两条计数（:1264-1268）：
  - `l2_full_mask` 翻转 → 告诉 L2「这个 N 块可以算了」
  - `l1_empty_count` +1 → 告诉 dispatch「环形槽空了，可以覆盖」

---

## 6. L2 epilogue：NVLink 远程写回原 rank（:1272-1375）

```cpp
// 读源元数据（这个 token 原来属于哪个 rank/token/topk 槽）
const auto& [dst_rank_idx, dst_token_idx, dst_topk_idx] = cached_src_metadata[j];
// 目标 = combine 缓冲里 (dst_topk_idx, dst_token_idx) 的槽
const auto dst_token = buffer.combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                   .get_data_buffer(dst_token_idx);
// NVLink 直接写对端显存
*sym_buffer.map(dst_ptr, dst_rank_idx) = packed;
```

- `TokenSrcMetadata`（:1305-1307）：`(rank_idx, token_idx, topk_idx)` 三元组 ——
  L2 输出直接按源元数据**写回原 rank 的 combine 缓冲**，一步完成「结果送回去」。
- `sym_buffer.map(ptr, dst_rank_idx)`：对称缓冲的跨 rank 映射（每 rank 同一布局，
  map 到对端的地址空间）—— 这就是 DeepEP combine 的「远程写」在 Mega MoE 里的形式。

---

## 7. Combine：top-k 归约写回（:1383-…）

```cpp
// 每个 warp 处理一个 token 的 top-k 归约
// 3 槽 chunk（2 load + 1 store），TMA 对齐 16B
combine_load_buffer = smem_buffer + (epilogue_warp_idx + i*kNumEpilogueWarps)*kNumChunkBytes;
// 从 combine_token_buffer 的多个 topk 槽 load，乘 topk_weights 累加
```

- 约束（:1404）：`kNumTopk + (shared?1:0) <= 32` —— top-k + 共享专家必须塞进一个 warp。
- 归约结果写回 `y`（最终输出）。

---

## 8. 完整数据流（一张图）

```
dispatch warp ──token──► 对称缓冲 x ──TMA-A──► smem_a ──► TMEM/utcmma ──► TMEM accum
                                                     ▲
TMA-B ──专家权重+SF──► smem_b ──────────────────────┘
                                                     ▼ L1 epilogue（SwiGLU + FP8 cast）
                                      l2_acts（FP8 + UE8M0 SF）◄── 环形槽（l1_empty_count 管复用）
                                                     ▼ TMA-A（Linear2 phase）
                                      L2 utcmma（等 l2_full_mask）
                                                     ▼ L2 epilogue
                        NVLink ──► 原 rank 的 combine 缓冲（src_metadata 指路）
                                                     ▼ combine（top-k 加权归约）
                                              y（最终输出）
```

---

## 9. 🗣 费曼检查点（Mega MoE Kernel）

1. 四个 warp 角色各做什么？为什么调度 warp 只有 leader CTA 跑 mainloop？
2. `pool_block_idx % kNumRingBlocks` 和 `pool_block_idx / kNumRingBlocks` 各是什么？环形复用怎么计数？
3. L1 epilogue 为什么要把结果 cast 成 FP8？SF 存到哪个缓冲？UE8M0 的 scale 怎么算？
4. `l1_full_count` / `l1_empty_count` / `l2_full_mask` 各是谁写谁读？环形复用靠哪条？
5. L2 epilogue 怎么把结果送回原 rank？`src_metadata` 三元组是什么？
6. combine 段为什么限制 `topk + shared <= 32`？
7. SF 走 UTCCP 进 TMEM 和普通 GEMM 的 SF 处理有什么不同？

## 10. 遗留问题（下次继续）

- [ ] dispatch warp 的完整实现（kernel 前半段，EP 环形交换细节）
- [ ] `SM100_MMA_MXF8F6F4_2x1SM_SS` 的指令语义（MXF8/F6/F4 混合）
- [ ] `sm90_fp8_fp4_mega_moe`（SM90 版）与 SM100 的差异
- [ ] P7 面试复述（90 题 + 本轮内容）
