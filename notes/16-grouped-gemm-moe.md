# DeepGEMM Grouped GEMM：MoE 专家计算的 kernel 漫游

> 仓库：`third_party/DeepGEMM`（SM100/SM90/SM120 多架构）
> 定位：MoE 的**专家计算层** —— token 按专家分组后，每个专家一个 GEMM，拼成一个 grouped GEMM。
> 学习方式：只走一条线：**API 契约 → grouped_layout 语义 → 调度器（Scheduler）→ kernel 主循环 → vLLM 的 permute/unpermute**。
> 行号全部对照 `third_party/DeepGEMM/` + `third_party/vllm/` 实际源码核验。

---

> 🖼 配图：[图 23](35-diagrams.md)（grouped GEMM 调度）

## 0. 一句话结论

MoE 的专家计算 = 一个 `[M,K] @ [G,N,K].mT` 的 **M-grouped GEMM**：M 行 token 已经按专家排好
（contiguous layout，`grouped_layout` 告诉每一行属于哪个专家），B 是 `[G,N,K]` 的专家权重。
调度器把「token 块 × 专家」拆成 1D 网格，按 `grouped_layout` 找每个 token 块的专家号、
再从 B 里取对应专家的权重块 —— 一次 launch 算完所有专家，不逐专家循环。

---

## 1. API 契约：m_grouped_fp8_fp4_gemm_nt_contiguous

`csrc/apis/gemm.hpp:197-275`（核验过）：

```cpp
m_grouped_fp8_fp4_gemm_nt_contiguous(
    (a, sfa),          // [M, K] fp8/fp4 激活 + scale
    (b, sfb),          // [G, N, K] 专家权重 + scale（K-major）
    d,                 // [M, N] bf16 输出
    grouped_layout,    // int32：M-grouped 的专家归属信息
    recipe, use_psum_layout, ensure_zero_padding, ...)
```

- **形状**：`[M, K] @ [G, N, K].mT` → 对每个专家 g，做 `[M_g, K] @ [N, K].mT = [M_g, N]`，
  M 行按专家切分后拼回 `[M, N]`。
- A 必须 K-major（:213），B 在 fp8/fp4 下也要求 K-major（:214-215）。
- `grouped_layout` 两种语义（:229-236）：
  - 非 psum：`[M]`，**每行 token 的专家 id**（`-1` = padding，调度器跳过）
  - psum：`[num_groups]`，**每个专家的累计 token 数终点**
- 架构分派（:252-274）：SM90 fp8 + fp32 scale → `sm90_m_grouped_fp8_gemm`；
  SM100 → `sm100_m_grouped_fp8_fp4_gemm_contiguous_1d1d`（int32 packed scale）；
  SM120 → `sm120_m_grouped_fp8_fp4_gemm_contiguous_1d1d`。

### 三种 M-grouped 变体

| 变体 | 用途 |
|---|---|
| `nt_contiguous` | token 已按专家排好（常见路径） |
| `nn_contiguous` | B 转置包装（`transpose(b, 1, 2)`，gemm.hpp:289） |
| `nt_masked` | token 未排序，`masked_m` 给每专家 token 数（gemm.hpp:294） |

---

## 2. JIT 启动：sm100_fp8_fp4_gemm_1d1d.hpp

`csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp:170-253`（核验过）：

- `GemmDesc`（:191-206）：`gemm_type = MGroupedContiguous`、`m/n/k/num_groups`、
  dtype、`major_a/b`、`expected_m` —— 传入 `get_best_config` 做**运行时启发式选配置**。
- TMA 描述符（:210-229）：
  - A：`make_tma_a_desc(...)`，tile `[load_block_m, block_k]`
  - **B：`make_tma_b_desc(..., num_groups)`（:218）** —— B 的 TMA 带 group 维，按专家寻址
  - D：`make_tma_cd_desc(...)`
  - SFA/SFB：`make_tma_sf_desc(..., num_groups, ...)` —— scale 同样按 group
- 启动：`grid = (num_sms, 1, 1)` + `cluster_dim`（:236-239）—— 持久 kernel 占满整卡。
- 非 psum 的 `grouped_layout` 直接传原始指针（:246）—— kernel 侧逐行读专家 id。

---

## 3. 调度器：Scheduler<MGroupedContiguous>（scheduler/gemm.cuh）

`deep_gemm/include/deep_gemm/scheduler/gemm.cuh`（345 行，核验过）：

### 3.1 1D 块索引 → (m_block, n_block)（:130-165）

```cpp
// kIsMulticastOnA=false（默认分组在 M 上）：
m_block_idx = first_block_idx + in_group_idx % num_blocks_in_group;
n_block_idx = in_group_idx / num_blocks_in_group;
```

- 块按 **num_blocks_per_group = secondary * kNum1DBlocksPerGroup** 分组成「swizzle 块」，
  组内交错分配 —— 让相邻 SM 处理相邻块，改善 L2 命中（:133-137 注释 "Swizzle for better L2 usages"）。
- `kNum1DBlocksPerGroup`（:12-23）：在 `{8, 16}` 里选 `usage` 最小的 ——
  权衡「组大小 × 次要维块数 + 剩余 SM × 主要维块数」。

### 3.2 get_global_idx：grouped_layout 怎么变成地址（:167-195）

```cpp
else if constexpr (kGemmType == GemmType::MGroupedContiguous) {
    const auto offset = kWithGroupOffset ? max(0, grouped_layout[m_block_idx * BLOCK_M]) : 0;
    return offset * shape_dim + block_idx * block_size;
}
```

- **关键**：`grouped_layout[m_block_idx * BLOCK_M]` 取**这个 token 块的第一个 token 的专家 id**
  —— contiguous layout 保证块内 token 属于同一专家，所以取行首即可。
- `kWithGroupOffset=true` 时（B 的 MN 寻址，gemm.cuh:235-238 的 `kBWithGroupMNOffset`）：
  `n_idx = expert_id * shape_n + n_block_idx * BLOCK_N` —— **专家 id 是 B 的 group 维索引**。
- A 的 M 寻址不用 group offset（contiguous A 是全局 M 行号），只有
  `MGroupedMasked` 才需要（:231）。

### 3.3 get_next_block：持久调度（:206-…）

- `next_block_idx = (++current_iter) * kNumSMs + blockIdx.x` —— 每个 SM 每次取下一个块
  （持久 kernel 的标准模式）。
- MGroupedContiguous 是非 psum 路径：`num_blocks = num_m_blocks * num_n_blocks`（构造器 :119-121），
  每块都是独立 `[BLOCK_M, BLOCK_N]` 输出，无组间依赖。

---

## 4. kernel 主循环：sm100_fp8_fp4_gemm_1d1d.cuh

`deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh`（579 行，核验过 :195-309）：

- **TMA load warp**（warp 0，:213-300）：持久循环 `while (scheduler.get_next_block(...))`，
  按 `k_block_idx` 切 K 循环；SF 的 TMA 先发（:260-277，让转置和 A/B 搬运重叠），
  A/B 的 TMA 按 major 选 tile 形状（:280-291），`arrive_and_expect_tx` 声明字节数。
- **MMA issue warp**（warp 1，:301-…）：构造 block-scaled utcmma 指令描述符
  （`make_instr_desc_block_scaled<a,b,float,ue8m0>`，:305-308），发 utcmma 到 TMEM。
- 计算 warpgroup：等 `full_barriers` → `utcmma` → epilogue 写回。

> 完整 MM 循环（K 流水、TMEM 双缓冲）与 sm100 GEMM 主线相同，这里只记录 grouped 特有部分。

---

## 5. vLLM 接线：permute → grouped GEMM → unpermute

`third_party/vllm/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:330-444`
（DeepGemmExperts，核验过）：

### 5.1 deepgemm_moe_permute（deep_gemm_utils.py:467-…）

把「token × topk」散开成「按专家连续的行」：

```python
# grouped_layout 两种：
use_psum_layout=False: torch.full((M_sum,), -1)   # 每行专家 id，-1 是 padding
use_psum_layout=True:  torch.empty((num_experts,)) # 每专家累计终点
ep_scatter(recv_x, recv_topk, num_recv_tokens_per_expert,
           output_tensor=aq_out, m_indices=grouped_layout, output_index=inv_perm, ...)
```

- `M_sum`（:350-356）：按 **M 对齐**（`get_mk_alignment_for_contiguous_layout()[0]`）向上取整
  到专家 token 数的总行数 —— 不足的对齐行填 padding。
- `ep_scatter`（deep_gemm_utils.py:277-…）：两个 Triton kernel：
  - kernel 1：按每专家 token 数算 `expert_start_loc`（前缀和）和 `m_indices`（行 → 专家 id）
  - kernel 2：把 `recv_x[token, topk]` 散写到 `output_tensor[expert_start_loc[expert] + k]`
- `inv_perm` 记录原始 (token, topk) 位置，unpermute 时用。

### 5.2 两次 grouped GEMM（:397-432）

```python
mm1_out = ...  # gate/up：m_grouped_fp8_gemm_nt_contiguous((a1q, a1q_scale), (w1, w1_scale), ...)
a2q, a2q_scale = self._act_mul_quant(mm1_out, activation=SILU, ...)   # 激活 + 再量化
mm2_out = ...  # down：m_grouped_fp8_gemm_nt_contiguous((a2q, a2q_scale), (w2, w2_scale), ...)
```

- **psum layout**（:362-373）：SM90 / SM100 UE8M0 且激活可融合时开 ——
  `grouped_layout` 变成 `[num_experts]` 累计终点，SFA 打包跳过 gap 行（省显存/省算 padding）。
- MXFP8 用 `recipe_a = (1, block_shape[1])`（1×32 激活 scale 粒度，:391-395）。
- `mk_alignment_scope(align_used)`（:403）：**把 DG 的 BLOCK_M 启发式上限到对齐值**，
  否则 cudagraph 重放时调度器可能取错专家 id（:400-402 注释）。

### 5.3 unpermute + reduce（:437-444）

```python
deepgemm_unpermute_and_reduce(mm2_out, topk_ids, topk_weights, inv_perm, output)
```

- 按 `inv_perm` 把行散回 (token, topk)，乘 topk_weights 累加到 output ——
  MoE 的最终输出是多个专家结果的加权和。

---

## 6. 完整 MoE 流水（DeepEP + DeepGEMM 拼起来）

```
① DeepEP dispatch（notes/15）        token → 目的 rank 的接收缓冲（按专家连续）
② deepgemm_moe_permute（ep_scatter） 接 token 按专家排成 M_sum 行 + grouped_layout
③ m_grouped_fp8_gemm × 2             [M,K]@[G,N,K].mT 一次算完所有专家（本笔记）
④ deepgemm_unpermute_and_reduce      topk 加权累加回原 token
⑤ DeepEP combine                     reduce 结果送回原 rank
```

- ①的展开模式（`do_expand=True`，每 token 每专家一个 slot）和 ②的 contiguous 布局
  是**同一个「按专家连续」的设计** —— 共享同一份语义，DeepEP 的 recv 缓冲可以直接
  当 grouped GEMM 的 A 输入。
- grouped GEMM 的 B 权重 `[G, N, K]` 的 G 维 = 每 rank 的本地专家数（`num_experts`），
  EP 切分后每 rank 只持有自己那份。

---

## 7. 🗣 费曼检查点（Grouped GEMM）

1. `[M,K] @ [G,N,K].mT` 怎么表达「每专家一个 GEMM」？M 行怎么分给 G 个专家？
2. contiguous layout 的 `grouped_layout` 存什么？为什么取 `m_block_idx * BLOCK_M` 行首的
   专家 id 就够了（块内假设）？
3. 调度器怎么把 1D 块索引 swizzle 成 (m_block, n_block)？为什么 swizzle 能改善 L2？
4. B 的 group 维寻址 `expert_id * shape_n + ...` 在哪一行代码？A 为什么不加 group offset？
5. psum layout 和 contiguous layout 的 `grouped_layout` 各是什么形状？各自省了什么？
6. `ep_scatter` 的两个 Triton kernel 各做什么？`inv_perm` 为什么需要？
7. DeepEP 的 `do_expand` 和这里的 contiguous 布局有什么关系？

## 8. 遗留问题（下次继续）

- [ ] `get_best_config` 启发式：怎么从 GemmDesc 选 BLOCK_M/BLOCK_N/流水深度（heuristics/sm100.hpp）
- [ ] 完整 K 流水细节（`kNumStages` 多缓冲、TMEM 双缓冲、`utcmma` 指令序列）
- [ ] `m_grouped_fp8_gemm_nt_masked`（masked 变体）的调度差异
- [ ] SM90 的 `sm90_m_grouped_fp8_gemm_contiguous_1d2d` 与 SM100 的差异
- [ ] FP4 专家权重（DeepGemmFP4Experts，deep_gemm_moe.py:447-…）的额外处理
