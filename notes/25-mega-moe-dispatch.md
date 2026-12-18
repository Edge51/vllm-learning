# Mega MoE Dispatch Warp：EP 环形交换的完整实现

> 仓库：`third_party/DeepGEMM`
> 定位：notes/24 的 §10 遗留 —— **kernel 前半段 dispatch warp**：token 怎么从所有 rank
> 聚到本地、环形缓冲怎么复填。这是 Mega MoE 的「EP 通信」部分（与 DeepEP notes/15 对照）。
> 学习方式：只走一条线：**计数阶段 → 写源索引 → 网格同步 → 广播专家计数 → NVLink 屏障 →
> 拉取阶段（rank 轮转 + TMA 拉取 + 环槽等待）→ 清理**。
> 行号全部对照 `deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh`（1546 行）核验。

---

> 🖼 配图：[图 9](35-diagrams.md)（推 vs 拉）

## 0. 一句话结论

Dispatch warp 做的是 **EP all-to-all 的「拉」模式**：每个 rank 先把「我要给谁多少 token」
**广播**出去（expert send count），所有 rank 的计数到齐后，每个 rank **按专家轮转地拉取**
属于自己本地专家的 token（TMA 从远端的 input_token_buffer 拉进本地 L1 环形缓冲）。
和 DeepEP（notes/15）的「推」模式（notify + dispatch 写对端）互补 —— 一个主动拉、一个主动推。

---

## 1. 计数阶段：统计每个专家的 token 数（:371-384）

```cpp
read_topk_idx([&](token_topk_idx, expert_idx) {
    atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);   // smem 原子加
});
ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

// 把「本 SM 的计数 + 到达数」打包成 int64 原子加到全局
for (i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
    const uint64_t send_value = (1ull << 32) | expert_token_count[i];   // 高 32 = 到达数
    expert_token_count[i] = atomic_add(workspace.get_expert_send_count_ptr(i), send_value);
}
```

- `read_topk_idx`（:352-369）：每个 warp 处理 `kNumTokensPerWarp * kNumTopk` 个
  (token, topk) 对，跨 SM 步进（`i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp`）。
- **打包语义**：`(1<<32) | count` —— 低 32 位是 token 数、高 32 位是「几个 SM 加过」。
  这样一次原子加同时累计计数和到达数，`expert_send_count` 读回来就知道「数字齐了没」。
- `expert_idx >= 0` 才计数（-1 是 padding，:364-365）。

---

## 2. 写源索引：告诉对端「这个 token 是谁」（:387-393）

```cpp
read_topk_idx([&](token_topk_idx, expert_idx) {
    const auto dst_rank_idx = expert_idx / kNumExpertsPerRank;     // 专家属于哪个 rank
    const auto dst_slot_idx = atomicAdd_block(expert_token_count + expert_idx, 1);  // 分配槽位
    const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
        expert_idx % kNumExpertsPerRank,        // 本地专家号
        sym_buffer.rank_idx,                    // 源 rank
        dst_slot_idx);                          // 槽位
    *sym_buffer.map(dst_ptr, dst_rank_idx) = token_topk_idx;   // 写到目的 rank 的缓冲
});
```

- 每个 token 的「源身份」`token_topk_idx` 写到**目的 rank** 的对称缓冲里
  （`sym_buffer.map(ptr, dst_rank_idx)` 映射到对端地址空间）—— 之后 combine 靠它还原。
- `expert_idx / kNumExpertsPerRank`：专家 → rank 的映射（每 rank 持 `kNumExpertsPerRank` 个）。

---

## 3. 网格同步 + 广播专家计数（:396-425）

```cpp
comm::grid_sync<kNumSMs, kDispatchGridSyncIndex>(workspace, sm_idx, thread_idx, ...);

if (sm_idx == 0) {
    // 记录 peer 的 grid index（CUDA graph 重放时 grid ID 可能复用）
    if (thread_idx < kNumRanks) {
        ptx::st_rel_sys(workspace.get_combine_ready_grid_idx_ptr(thread_idx), 0);
        *sym_buffer.map(workspace.get_peer_grid_idx_ptr(rank_idx), thread_idx) = grid_idx + 1;
    }
    // 把每个专家的计数广播给所有 rank
    for (i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
        const auto expert_status = *workspace.get_expert_send_count_ptr(i);
        *sym_buffer.map(workspace.get_expert_recv_count_ptr(rank_idx, dst_local_expert_idx), dst_rank_idx)
            = expert_status & 0xffffffff;                        // 低 32 位 = 计数
        ptx::atomic_add_sys(
            sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
            expert_status);                                      // 整个 int64 加到「和」
    }
}
```

- **两处写**：`expert_recv_count`（每 rank 的值，给 rank 轮转用）和
  `expert_recv_count_sum`（所有 rank 的和，给 scheduler 算总 M 块用）。
- `expert_recv_count_sum` 的**高 32 位累计到达数** —— scheduler 的
  `fetch_expert_recv_count`（notes/23 :324-345）轮询到 `SM×rank` 才继续。

---

## 4. 拉取阶段：rank 轮转（:439-534）

### 4.1 等计数到齐（:452）

```cpp
scheduler.fetch_expert_recv_count();   // 等所有 SM×rank 写完，拿到每专家总 token 数
```

### 4.2 逐 token 分配（rank 轮转，:455-534）

```cpp
for (token_idx = sm_idx*kNumDispatchWarps + warp_idx; ; token_idx += kNumGlobalWarps) {
    // 推进到当前 token 所属的专家
    while (token_idx >= expert_end_idx) { current_expert_idx++; ... }

    // 载入该专家的 per-rank 计数（专家切换时）
    if (expert 变了) stored_rank_count = expert_recv_count[rank][expert];

    // 迭代式 min-peeling：把 token 公平分给各 rank
    remaining[] = stored_rank_count[];
    while (true) {
        length = min(remaining[]);           // 最少 rank 的剩余量
        num_round_tokens = length * num_active_ranks;
        if (slot_idx < num_round_tokens) {
            // 落在本轮：用 ballot 找第 slot_idx_in_round 个活跃 rank
            current_rank_in_expert_idx = i*32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
            break;
        }
        slot_idx -= num_round_tokens;
        offset += length;
        remaining[] -= min(remaining[], length);   // 剥掉本轮
    }
}
```

- **为什么要轮转**：一个专家可能收到来自多个 rank 的 token；直接按 rank 顺序分会让
  负载不均（某些 rank 的 token 集中）。min-peeling 保证每轮每个活跃 rank 拿相同数量，
  整体均匀。
- `__fns(mask, 0, n)`：找第 n 个 set bit —— 在 lane 位掩码里定位第 n 个活跃 rank。

---

## 5. 拉取：环槽等待 + TMA 拉取（:536-625）

### 5.1 读源身份（:536-540）

```cpp
const uint32_t src_token_topk_idx = *workspace.get_src_token_topk_idx_ptr(
    current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
const uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;
```

### 5.2 等环槽可用（:550-556）

```cpp
const auto l1_empty_count_target = (pool_block_idx / kNumRingBlocks) * kNumL1BlockNs;
if (l1_empty_count_target > 0) {
    while (ld_acq(l1_empty_count[pool_block_idx % kNumRingBlocks]) < l1_empty_count_target);
}
```

- **环槽复用**：`l1_empty_count` 是 epilogue 写的（notes/24 :1267），dispatch 读；
  目标 = `generation * kNumL1BlockNs` —— 每代所有 N 块都释放后才能复填。

### 5.3 TMA 拉取（:558-581）

```cpp
const auto src_base_ptr = sym_buffer.map(input_token_buffer.get_data_buffer(src_token_idx), 
                                          current_rank_in_expert_idx);   // 远端地址
const auto dst_base_ptr = l1_token_buffer.get_data_buffer(pool_token_idx % kNumRingTokens);
for (i < kNumChunks) {
    ptx::tma_load_1d(pull_buffer, src_base_ptr + i*kNumBytesPerPull, pull_mbarrier, kNumBytesPerPull);
    ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumBytesPerPull);
    issue_and_wait_pull_store(i);   // 等 TMA load → TMA store 到本地
}
```

- **TMA load → TMA store 接力**：从远端 rank 的 `input_token_buffer` 拉到 smem 暂存
  （`pull_buffer`），再 store 到本地 `l1_token_buffer` —— 每 chunk 1 次 load + 1 次 store。
- 权重和 SF 单独读（:585-605）：权重先读（:585-587，让远端延迟和 SF 拷贝重叠），
  SF 按 `kHidden/128` 个 uint32 逐 lane 读。

### 5.4 写元数据 + 环槽满（:608-623）

```cpp
*buffer.l1_topk_weights_buffer.get_data_buffer(pool_token_idx % kNumRingTokens).get_base_ptr<float>() = weight;
*workspace.get_token_src_metadata_ptr(pool_token_idx) =
    {current_rank_in_expert_idx, src_token_idx, src_topk_idx};   // combine 写回用
const bool is_last_token = (token_idx == expert_end_idx - 1);
ptx::red_add_rel(l1_full_count[pool_block_idx % kNumRingBlocks],
                 is_last_token ? BLOCK_M - (token_idx_in_expert % BLOCK_M) : 1u);
```

- **环槽满计数**：普通 +1，**最后一个 token 补到 `BLOCK_M`**（尾块部分行也算满）——
  这样 TMA-A warp（notes/24 :719-722）等的 `BLOCK_M*(generation+1)` 对尾块也成立。
- `token_src_metadata` 三元组 = 写回 combine 的「地址」：`(rank, token, topk)`。

---

## 6. 清理阶段（:627-686）

```cpp
if (sm_idx == 0) {
    // SM0：清 expert_send_count、task 计数器、shared_l2_full_count
} else {
    // 其他 SM：按专家清理（读计数 → 清 expert_recv_count_sum → 清 per-rank 计数 → 清环计数）
    // 顺便累加 cumulative_local_expert_recv_stats（EPLB 统计）
}
// 等所有 rank 清理完
comm::nvlink_barrier<...>(...);
```

- **清理与 combine 重叠**（:628 注释 "overlapped with combine reduction epilogue"）——
  清理不阻塞计算。
- `cumulative_local_expert_recv_stats`（:667-668）：EPLB 的在线专家负载统计，cumulative 累加。

---

## 7. 与 DeepEP（notes/15）的对照

| 维度 | DeepEP（推模式） | Mega MoE dispatch（拉模式） |
|---|---|---|
| 通知 | notify warp 统计 + `gin.put_value` 通知对端 | 计数打包 `(1<<32)|count` 原子加 + 广播 |
| 数据搬运 | dispatch warp 写对端 recv 缓冲 | **TMA 从远端 input 缓冲拉到本地** |
| 槽位 | 目的 rank 的 recv 槽（`atomic_add_sender_counter`） | 本地 L1 环槽（`l1_empty_count` 管复用） |
| 元数据 | `src_token_global_idx = rank*max_tokens + token` | `token_src_metadata (rank, token, topk)` |
| 完成通知 | barrier + PDL | `l1_full_count` 计数 + NVLink 屏障 |
| 负载均衡 | 无（按 top-k 直接发） | **min-peeling rank 轮转**（均匀分） |

> 拉模式的优点：**数据只搬一次**（推模式写对端 + 对端读本地 = 两次？不，推也是写一次）。
> 真正区别：拉模式让「本地 L1 缓冲」直接作为 GEMM 输入，**省一次 permute**；
> 且 rank 轮转天然保证负载均衡。

---

## 8. 🗣 费曼检查点（Dispatch Warp）

1. 计数为什么用 `(1<<32)|count` 打包原子加？读回来怎么判断「到齐了」？
2. 「写源索引」写到哪？为什么用 `sym_buffer.map(ptr, dst_rank)`？
3. 为什么需要「rank 轮转」？min-peeling 算法怎么保证公平？
4. `l1_empty_count` 和 `l1_full_count` 分别是谁写谁读？尾块为什么补 `BLOCK_M - 余数`？
5. TMA load → TMA store 接力的作用是什么？为什么权重先读？
6. DeepEP 的「推」和 Mega MoE 的「拉」各有什么优劣？
7. 清理为什么能和 combine 重叠？

## 9. 遗留问题（下次继续）

- [ ] `comm::grid_sync` / `nvlink_barrier` 的实现（comm/ 目录）
- [ ] `SM100_MMA_MXF8F6F4_2x1SM_SS` 的 MXF8/F6/F4 混合指令语义
- [ ] SM90 版 Mega MoE 的差异（无 2x1SM、不同 SF 处理）
- [ ] P7 面试复述（90 题 + 笔记 12-25 的费曼检查点）
