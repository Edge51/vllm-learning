# Mega MoE Scheduler：环形任务调度的源码漫游

> 仓库：`third_party/DeepGEMM`
> 定位：notes/22 的 §7 遗留 —— **Mega MoE kernel 内部怎么调度**：L1/L2 任务的产生、依赖、
> 环形缓冲复用、warmup 防死锁、共享专家任务。
> 学习方式：只走一条线：**环形容量推导 → 专家接收数同步 → L1/L2 任务生成（create_task）→
> L2KBlockDependency（L1→L2 依赖）→ 调度主循环（warmup + 交错）**。
> 行号全部对照 `deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh`（580 行）核验。

---

> 🖼 配图：[图 4](35-diagrams.md)（Mega MoE 数据流）、[图 25](35-diagrams.md)（环形槽生命周期）

## 0. 一句话结论

Mega MoE 的调度器把「一个 rank 的 token 按专家分组」变成**全局 pool block 空间**：
每个专家分到 `ceil(num_tokens_expert / BLOCK_M)` 个 M 块，全部专家拼成一条
`num_total_m_blocks` 的池；任务 = `(phase, expert, m_block, n_cluster)`，L1/L2 各自
一个任务队列，L2 用 **64-bit mask** 追踪自己需要的 L1 N 块是否就绪（避免死锁），
环形缓冲容量按「warmup 波 + 前沿增长 + 余量」上界推导。

---

## 1. 两个常量函数（:15-90）

### 1.1 最小 L1 warmup 波数（`get_num_l1_warmup_waves`，:20-52）

```cpp
// 第一个 L2 wave 会触及多个 M 块；它们的 L1 N 任务必须全部先发出
const int num_first_l2_wave_m_blocks = ceil_div(num_clusters, num_l2_n_clusters);
const int num_l1_warmup_clusters_for_first_l2_wave =
    ceil_div(num_first_l2_wave_m_blocks * num_l1_n_clusters, num_clusters);
// L1 任务比 L2 任务多时，交错调度会留下 (num_l1_pair - num_l2_pair) 个 L1 任务
// 在每 M 块后面；最后一个 M 块是瓶颈 → 在 warmup 阶段全发出，再加 1 波补舍入
const int num_warmup_waves_for_interleave_schedule =
    ceil_div(num_l1_n_clusters + (num_total_m_blocks-1) * diff, num_clusters) + 1;
```

- **为什么需要 warmup**：L2 任务依赖同 M 块的 L1 输出；若 L2 先拿到任务而 L1 还没发，
  会卡在依赖等待（潜在死锁）。warmup 保证「第一个 L2 wave 覆盖的 M 块的 L1 任务全部已发出」。
- 注释（:32-40）给出直觉：交错调度下每 M 块可能欠 `(L1_pair - L2_pair)` 个 L1 任务，
  最后一个 M 块是瓶颈，前面的 M 块累计欠账都要在 warmup 补。

### 1.2 环形池容量上界（`get_num_max_live_pool_blocks`，:55-90）

```cpp
num_live_blocks_after_warmup = ceil_div(warmup_waves * num_clusters, num_l1_n_clusters);
frontier_growth = num_l2_n_clusters > num_l1_n_clusters ?
    ceil_div(num_total_m_blocks * (num_l2 - num_l1), num_l2) : 0;   // L1 比 L2 快时的增长
wave_margin = ceil_div(num_clusters, min(num_l1_n_clusters, num_l2_n_clusters));
return min(num_total_m_blocks,
           num_live_blocks_after_warmup + frontier_growth + wave_margin + task_group_margin);
```

- 注释（:77-81）：L1 前进比 L2 快时，live block 最多增长约 `total_m_blocks*(B2-B1)/B2`；
  加一整个 global wave 余量覆盖部分波/流水延迟。
- **环形容量与 mask parity 的关系**（:151 注释）：`L2KBlockDependency` 的 64-bit mask
  每轮 ring generation 翻转 parity，容量不够 mask 会复用错乱 —— 所以容量必须按上界分配。

---

## 2. L2KBlockDependency：L1→L2 的依赖追踪（:152-176）

```cpp
struct L2KBlockDependency {
    static constexpr uint64_t kFullMask = kNumL1BlockNs == 64 ? ~0ull : (1ull << kNumL1BlockNs) - 1;
    const uint64_t* mask_ptr;
    uint64_t expected_mask, pending_mask = kFullMask;

    static void arrive(const uint64_t* mask_ptr, const uint32_t& n_block_idx) {
        ptx::red_xor_rel(mask_ptr, 1ull << n_block_idx);   // 原子翻转该 bit
    }
    void wait(const uint32_t& k_block_idx) {
        const auto k_block_mask = ((1ull << kNumL1BlockNsPerL2KBlock) - 1)
                                  << (k_block_idx * kNumL1BlockNsPerL2KBlock);
        while (pending_mask & k_block_mask)
            pending_mask = ptx::ld_acq_gpu(mask_ptr) ^ expected_mask;  // 只等未喂的部分
    }
};
```

- **每完成一个 L1 N 块**：`arrive` 用 `red_xor_rel` 翻转 mask 里对应 bit。
- **L2 的每个 K 块**需要对应的几个 L1 N 块（`kNumL1BlockNsPerL2KBlock = BLOCK_K/(BLOCK_N/2)`）：
  `wait` 只等自己那段的 bit 全部翻转（`pending_mask & k_block_mask` 非零则自旋）。
- parity：`expected_mask = generation_idx & 1 ? 0 : kFullMask`（:164）—— 每代翻转期望值，
  复用同一 mask 槽而不清零（省一次内存清零）。

---

## 3. 专家接收数同步：fetch_expert_recv_count（:324-345）

```cpp
// 每个 lane 缓存 kNumExpertsPerLane 个专家的接收数（i*32 + lane_idx）
do {
    value = ptx::ld_volatile(workspace.get_expert_recv_count_sum_ptr(expert_idx));
} while (static_cast<uint32_t>(value >> 32) != kNumSMs * kNumRanks);  // 等高 32 位 = SM×rank 总数

num_total_m_blocks = get_num_total_pool_blocks();  // Σ ceil(num_tokens_expert / BLOCK_M)
```

- 接收数是 **`(count<<32) | arrival_num` 打包的 int64**（高 32 位是到达数）—— 轮询直到
  所有 SM×rank 都写过（device-side 同步，无 CPU 参与）。
- `get_pool_block_offset`（:310-318）：对 expert_idx 之前的所有专家累加
  `ceil_div(num_tokens, BLOCK_M)` → 每个专家在全局池里的起始 M 块偏移。

---

## 4. create_task：M 块 → 专家归属（:347-380）

```cpp
uint32_t block_offset = 0;
for (i < kNumExpertsPerLane) {
    const uint32_t expert_idx = i * 32 + lane_idx;
    const uint32_t num_m_blocks = ceil_div(stored_num_tokens_per_expert[i], BLOCK_M);
    const uint32_t inclusive_num_m_blocks = warp_inclusive_sum(num_m_blocks, lane_idx);
    const uint32_t lane_pool_block_offset = block_offset + inclusive_num_m_blocks - num_m_blocks;
    const bool is_owner = m_block_idx ∈ [lane_pool_block_offset, +num_m_blocks);
    const uint32_t owner_mask = __ballot_sync(0xffffffff, is_owner);
    if (owner_mask) {
        const uint32_t owner_lane_idx = __ffs(owner_mask) - 1;
        // 从 owner lane 换出 expert_idx / m_block_idx / valid_m
        result.local_expert_idx = ptx::exchange(expert_idx, owner_lane_idx);
        ...
    }
    block_offset += ptx::exchange(inclusive_num_m_blocks, 31);
}
```

- **每 lane 管一组专家**（i*32+lane_idx）；对给定 M 块，谁的范围包含它谁就是 owner，
  `__ballot` + `__ffs` 找到 owner lane，`ptx::exchange`（跨 lane 交换）取回专家信息。
- `valid_m` = `min(num_tokens - owner_m_block_idx*BLOCK_M, BLOCK_M)`：尾块实际行数。

---

## 5. 调度主循环：get_next_task + mainloop（:453-575）

### 5.1 get_next_task：L1/L2 交替（:453-501）

```cpp
while (true) {
    if (num_sched_l1_waves 未 done 且 非零) {
        --num_sched_l1_waves;
        if (not get_next_routed_task_idx<kNumL1Clusters>(l1_count, m, n)) { l1_done; continue; }
        return create_task(Linear1, m, n, L1_SHAPE_N, L1_SHAPE_K);
    } else {
        if (not get_next_routed_task_idx<kNumL2Clusters>(l2_count, m, n)) break;
        if (l1 未 done) num_sched_l1_waves = 1;   // L2 后补一个 L1
        auto task = create_task(Linear2, m, n, L2_SHAPE_N, L2_SHAPE_K);
        // 关键：L2 任务发出前，等它所需的所有 L1 任务已被 claim
        while (ld_volatile(l1_count) < num_required_l1_tasks) {}
        return task;
    }
}
```

- **warmup 阶段只发 L1**（先喂饱），之后 L1/L2 交错（每发一个 L2 补一个 L1，:482-483）。
- 注释（:488-496）：L2 任务要等「它所在 group 的全部 L1 任务已从所有调度队列被 claim」
  —— 这是防死锁的第二道闸（第一道是 warmup）。
- decode 特化（:458-464）：`kDecodeShaped and BLOCK_M <= 64` 时 L1 一次发完再发 L2
  （无 ring 复用 → 每 pool block 独立 ring slot；小 tile 时 L1 epilogue 和 mainloop 一样长）。

### 5.2 mainloop（:532-575）

```cpp
sm_locality_domain_idx = sm_locality_domains[get_sm_idx()];   // 局部域亲和
if constexpr (kHasShared) {
    shared_mainloop<SharedLinear1>(...);      // 共享 L1 不依赖 dispatch，先发
    if (is_shared_l2_early) shared_mainloop<SharedLinear2>(...);
}
fetch_expert_recv_count();                    // 等 dispatch 结果
do { wait_empty_sched_stage(); task_info = get_next_task(); publish_task(...); } while (valid);
// 结尾发 sentinel（BlockPhase::None）结束每个 schedule stage
```

- **共享专家 L1 先发**（:539-546）：不依赖 dispatch，可提前算。
- 共享 L2 的位置取决于「一波能否塞进 dispatch gap」（:538 `is_shared_l2_early`）。
- `publish_task`（:503-513）：lane 0/1 用 `st_async_cluster` 把 task_info 写到集群共享的
  schedule 槽 + `arrive_and_expect_tx` —— **CTA 对（cluster）内的调度通信**。

---

## 6. 调度流水：双 stage + ping-pong（:219-297）

```cpp
static constexpr uint32_t kNumScheduleStages = 2;
// task_info_full_barriers / task_info_empty_barriers / task_infos 各 2 份
wait_empty_sched_stage():  // ping-pong 时先探测另一个 stage
    do { sched_stage_idx ^= 1; } while (not __shfl_sync(..., empty_barriers[sched_stage_idx].test_wait(phase^1), 0));
get_next_task(): full_barriers[stage].wait(phase); task = task_infos[stage]; advance();
```

- 调度器本身也是流水线：生产（claim+publish）和消费（执行任务）用 2 个 stage 解耦；
  ping-pong 模式每个 math warpgroup 绑定一个 stage（`bind_to_sched_stage`，:271-273）。

---

## 7. 🗣 费曼检查点（Mega MoE Scheduler）

1. 为什么需要 L1 warmup 波？「最后一个 M 块是瓶颈」是什么意思？
2. 环形池容量上界由哪几部分构成？为什么容量不够会导致 mask parity 错乱？
3. `L2KBlockDependency` 的 64-bit mask 怎么追踪 L1→L2 依赖？parity 怎么免清零？
4. `create_task` 里 `__ballot` + `__ffs` + `ptx::exchange` 各做什么？
5. L2 任务发出前为什么要等 L1 claim 数？这和 warmup 是什么关系？
6. 共享专家的任务什么时候发？`is_shared_l2_early` 怎么决定？
7. 双 stage 调度流水解决什么？ping-pong 模式下 stage 怎么分？

## 8. 遗留问题（下次继续）

- [ ] `sm100_fp8_fp4_mega_moe` kernel 主体：L1/L2 GEMM 怎么消费 TaskInfo（impls 目录）
- [ ] `ptx::exchange` / `red_xor_rel` / `st_async_cluster` 的 PTX 实现（ptx/ 目录）
- [ ] locality domain：`get_balanced_sm_locality_domains` 怎么分域（跨 die 通信）
- [ ] 环形缓冲的实际读写（pool block 复用怎么在 kernel 里发生）
