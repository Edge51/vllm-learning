# Mega MoE 通信原语：SymBuffer + grid_sync + NVLink barrier

> 仓库：`third_party/DeepGEMM`
> 定位：notes/25 的 §9 遗留 —— **Mega MoE 的通信底座**：跨 rank 地址映射（SymBuffer）、
> 网格同步、NVLink 跨 rank 屏障。
> 学习方式：只走一条线：**SymBuffer 构造（host 侧对称内存）→ map() 地址翻译 →
> grid_sync（标签归约）→ nvlink_barrier（相位信号）**。
> 行号全部对照 `deep_gemm/include/deep_gemm/comm/barrier.cuh` + `layout/sym_buffer.cuh` +
> `deep_gemm/mega/__init__.py` 核验。

---

> 🖼 配图：[图 15](35-diagrams.md)（grid_sync 标签翻转）、[图 16](35-diagrams.md)（nvlink_barrier 相位）

## 0. 一句话结论

Mega MoE 的「EP 通信」不需要 NCCL 集合通信：每个 rank 用 **symm_mem 分配一块对称内存**
（所有 rank 同地址空间可见），`SymBuffer` 记录每个 rank 的基地址差（offsets），
kernel 里 `map(ptr, dst_rank)` 把本地指针**翻译成对端地址** —— 读写对端 = 一次指针运算。
跨 rank 同步用两个原语：`grid_sync`（全 SM 归约）和 `nvlink_barrier`（相位翻转的
NVLink 信号），都有 300 秒超时保护。

---

## 1. SymBuffer：跨 rank 地址翻译表（layout/sym_buffer.cuh，44 行）

```cpp
constexpr static uint32_t kNumMaxRanks = 72;

template <uint32_t kNumRanks = kNumMaxRanks>
struct SymBuffer {
    int64_t base;                 // 本 rank 的缓冲区基地址
    int64_t offsets[kNumMaxRanks]; // 每个 rank 相对本 rank 的地址差
    uint32_t rank_idx;

    explicit SymBuffer(const Container& c, const uint32_t& rank_idx): rank_idx(rank_idx) {
        base = c[rank_idx];
        for (i) offsets[i] = i < size ? (c[i] - base) : 0;
    }

    CUTLASS_DEVICE ptr_t map(const ptr_t& ptr, const uint32_t& dst_rank_idx) const {
        if constexpr (kNumRanks == 1) return ptr;
        int64_t mapped_ptr = offsets[dst_rank_idx] + reinterpret_cast<int64_t>(ptr);
        return *reinterpret_cast<ptr_t*>(&mapped_ptr);
    }
};
```

- **核心：`map(ptr, dst_rank)` = `offsets[dst_rank] + ptr`** —— 因为所有 rank 的缓冲区
  布局**完全相同**（对称），同一个逻辑偏移在 rank r 的物理地址 = `base_r + offset`，
  而 `base_r = base_self + offsets[r]`，所以本地指针加上地址差就是对端地址。
- 全部 kernel 里的 `*sym_buffer.map(ptr, dst_rank) = value` 都是**直接写对端显存**
  （NVLink 可达地址空间），不需要 send/recv 队列。

---

## 2. Host 侧：symm_mem 对称内存（mega/__init__.py:26-88）

```python
if base is None:
    allocator = torch if group.size() == 1 else symm_mem   # 多 rank 用 symm_mem
    self.buffer = allocator.empty(num_bytes, dtype=torch.int8, device='cuda')
    self.handle = (SimpleNamespace(buffer_ptrs=[self.buffer.data_ptr()])
                   if group.size() == 1
                   else symm_mem.rendezvous(self.buffer, group=group))  # 跨 rank 登记
    self.buffer.zero_()
    self.group.barrier()
```

- `symm_mem.rendezvous`：把本 rank 的缓冲区物理地址登记给所有 rank（返回每个 rank 的
  `data_ptr` 列表）—— 这就是 `SymBuffer` 构造器拿到的 `c`（每个 rank 的基地址）。
- **对称**：每个 rank 独立分配**同样大小、同样布局**的缓冲区，只是物理位置不同；
  NVLink 下互相可见（`symm_mem` 是 CUDA symmetric memory 封装）。
- 复用：`base` 参数让多个调用共享同一块缓冲（:78-87，按 `num_bytes` 检查容量）。
- 12 个视图（x / x_sf / topk_idx / topk_weights / shared_l1_acts… / l2_acts）由
  `slice_input_buffers` 按布局切出。

---

## 3. grid_sync：全 SM 标签归约（comm/barrier.cuh:35-53）

```cpp
// 思路来自 cooperative_groups::this_grid().sync()
static constexpr uint32_t kFinishSumTag = 0x80000000u;   // 完成标志位

if (thread_idx == 0) {
    const auto old_value = atomic_add_rel(count_ptr, sm_idx == 0 ? (kFinishSumTag - (kNumSMs - 1)) : 1);
    uint32_t new_value;
    wait_until([&]() { return ((new_value = ld_acq(count_ptr)) ^ old_value) & kFinishSumTag; }, ...);
}
sync_scope();
```

- **算法**：SM 0 加 `kFinishSumTag - (kNumSMs-1)`（一个带着标签的负偏移），其他 SM 各加 1；
  总贡献 = `kFinishSumTag`，于是归约计数器的最高位翻转 = 全部 SM 到齐。
- 每个 SM 用自己的 `old_value` 做 `(new ^ old) & tag` 判断 —— 幂等：同一轮只等
  自己那次加之后的标签翻转。
- 300 秒超时（`kNumTimeoutCycles = 300s × 2GHz`，:12）打印哪个 SM 超时。
- 这是**不用 cooperative launch 也能全网格同步**的技巧（普通 launch 没有 grid.sync）。

---

## 4. nvlink_barrier：跨 rank 相位信号（comm/barrier.cuh:55-94）

```cpp
// 1. 先本地 grid sync（保证所有 SM 都到）
if (sync_prologue) grid_sync<...>(...);

// 2. 只有 SM 0 参与跨 rank 信号
if (sm_idx == 0) {
    const auto status = (*counter_ptr) & 3;          // 低 2 位：相位 + 符号
    const auto signal_phase = status & 1, signal_sign = status >> 1;
    auto* signal_ptr = workspace.get_nvl_barrier_signal_ptr(signal_phase);

    // 发给对端：本 rank 的信号槽 +1（或 -1 当符号翻转）
    if (thread_idx < kNumRanks)
        ptx::red_add_rel_sys(sym_buffer.map(signal_ptr, thread_idx), signal_sign ? -1 : 1);

    if (thread_idx == 0) {
        ptx::red_add(counter_ptr, 1);                // 推进相位
        const int target = signal_sign ? 0 : kNumRanks;   // 所有 rank 都到 = 和达到 kNumRanks
        wait_until([&]() { return ld_acq_sys(signal_ptr) == target; }, ...);
    }
}

// 3. 再本地 grid sync
if (sync_epilogue) grid_sync<...>(...);
```

- **每个 rank 在自己的 signal 槽里 +1**；SM 0 等自己的槽到 `kNumRanks` = 所有 rank 都发过。
- **相位翻转免清零**：`counter` 低 2 位编码 `(phase, sign)`；下一次用另一个 signal 槽，
  `sign` 翻转表示「这次是减 1 到达 0」（对称内存复用不需要显式清零，和
  L2KBlockDependency 的 parity 是同一思想，notes/23）。
- `red_add_rel_sys` + `ld_acq_sys`：system scope 的原子/加载（跨 rank 可见性）。
- `nvlink_barrier_all_ctas`（:97-125）：变体，让**每个 CTA** 先快照相位再参与
  （防 CTA 0 推进相位时其他 CTA 读到旧值）。

---

## 5. 对照：这套原语 vs NCCL（DeepEP）

| 维度 | DeepEP（NCCL Gin） | Mega MoE（自研原语） |
|---|---|---|
| 跨 rank 写 | `gin.put` / `tma_store_1d`（NCCL device API） | `sym_buffer.map` 直接解引用写 |
| 跨 rank 同步 | `gpu_barrier`（NCCL 信号） | `nvlink_barrier`（相位信号 + grid_sync） |
| 前置条件 | NCCL communicator / window | **symm_mem 对称内存**（NVLink 直连） |
| 依赖 | NCCL 2.32+ | 无外部依赖（内核内自足） |
| 适用范围 | 通用多机（RDMA） | 对称内存（单机 NVLink；RDMA 需扩展） |

- 关键区别：DeepEP 是**通用 EP 库**（要支持 RDMA 多机），Mega MoE 的通信是
  **为单机 NVLink 对称内存特化**的极简实现 —— 没有队列、没有协议，只有
  「地址差 + 原子计数」。这是「融合 kernel 里不需要通用通信库」的体现。

---

## 6. 🗣 费曼检查点（通信原语）

1. `sym_buffer.map(ptr, dst_rank)` 为什么是「指针 + 地址差」？对称性从哪来？
2. host 侧 `symm_mem.rendezvous` 做什么？12 个视图怎么切？
3. `grid_sync` 为什么 SM0 加 `kFinishSumTag - (kNumSMs-1)`？标签位怎么用？
4. `nvlink_barrier` 的相位/符号编码是什么？为什么不需要清零？
5. `nvlink_barrier_all_ctas` 和普通版差在哪？
6. Mega MoE 的通信为什么不需要 NCCL？代价是什么？
7. 这套原语换到多机 RDMA 场景缺什么？

## 7. 遗留问题（下次继续）

- [ ] `SM100_MMA_MXF8F6F4_2x1SM_SS` 的 MXF8/F6/F4 混合指令语义
- [ ] SM90 版 Mega MoE 的差异（无 2x1SM、无对称内存？）
- [ ] `symm_mem` 的 CUDA 底层机制（cudaMemPool / fabric 地址）
- [ ] P7 面试复述（46 题 + 笔记 12-25 的费曼检查点）
