# DeepEP：MoE Expert Parallel 的通信库源码漫游

> 仓库：`third_party/DeepEP`（V2.5，2026.09）
> 定位：MoE 训练/推理的 **EP all-to-all** 通信库 —— dispatch（发给专家）与 combine（收回并加权）。
> 学习方式：只走一条线：**API 契约 → dispatch kernel（notify + 数据搬运）→ combine → 异步重叠 → vLLM 接线**。
> 行号全部对照 `third_party/DeepEP/` 实际源码核验。

---

> 🖼 配图：[图 9](35-diagrams.md)（推 vs 拉）、[图 19](35-diagrams.md)（DeepEP dispatch 时序）

## 0. 一句话结论

DeepEP 把「一个 token 按 top-k 路由到不同 rank 的专家」这件事拆成两个 kernel：
**dispatch**（把 token 发到目的 rank 的接收缓冲，并通知对端有多少 token 要来）+
**combine**（把各专家算完的结果按 top-k 权重加权求和、发回原 rank）。
性能关键是**用 NCCL Gin（设备侧 RDMA）做数据搬运 + PDL 让 combine 和下一个 kernel 尾首重叠**。

---

## 1. 架构：V2.5 的 buffer 家族

`deep_ep/buffers/`（核验过）—— 全部继承 `BufferBase`：

| buffer | 用途 |
|---|---|
| `EPBuffer` | **MoE 的 EP dispatch/combine**（本笔记主角） |
| `EngramBuffer` | 远程内存访问（实验性） |
| `PPBuffer` | pipeline parallel send/recv（实验性） |
| `BucketBuffer` | CP/DP 的 all-gather / reduce-scatter / all-reduce（实验性） |

- 通信内核由 **DeepJIT 运行时编译**（README）：安装时只编 host 扩展，kernel 在首次调用时
  按当前设备编模板实例 —— 和 DeepGEMM 的 JIT 是同一套思路。
- 后端：**NCCL Gin**（设备侧通信原语，可复用已有 NCCL communicator）；V1 的 NVSHMEM 已移除。
- 两套传输：**scaleup**（节点内 NVLink）/ **scaleout**（节点间 RDMA）——
  `kIsScaleupNVLink` 模板参数决定走 `tma_store_1d` 还是 `gin.put`。

---

## 2. API 契约：EPBuffer.dispatch / combine

`deep_ep/buffers/ep.py:562-637`（dispatch 文档，核验过）：

```python
dispatch(x, topk_idx, topk_weights,
         num_experts, num_max_tokens_per_rank, expert_alignment,
         num_sms=0, num_qps=0,          # 0 = 自动算
         async_with_compute_stream=False,
         handle=None, do_cpu_sync=None,
         do_expand=False, do_zero_padding=False,
         use_tma_aligned_col_major_sf=False, defer_epilogue=False)
  → (recv_x, recv_topk_idx, recv_topk_weights, handle, event)
```

- `x`：`[num_tokens, hidden]` bf16，或 **FP8 模式 `(fp8_tensor, scale)` 元组**。
- `topk_idx`：`[num_tokens, num_topk]` int64，`-1` = 未选中。
- `handle`：缓存布局（topk_idx、每专家 token 数、slot 分配等），下次 dispatch 可复用省 CPU。
- `do_expand`：展开模式（每个 token 每个选中专家一个 slot），让专家 GEMM 拿到连续行。
- `defer_epilogue`：把「等 CPU 收到 token 数 + 拷贝 epilogue」推迟到
  `event.current_stream_wait()`，实现**计算与通信 overlap**（见 §4）。

`combine`（:770-845）：输入专家输出 `x` + 同一个 `handle` + `topk_weights`，
按 top-k 权重 reduce 回原 token 顺序；`bias` 支持 0/1/2 个最终偏置。

---

## 3. Dispatch kernel：两种 warp 角色

`deep_ep/include/deep_ep/impls/ep/dispatch.cuh`（407 行）：

### 3.1 网格与 warp 划分（:49-75）

```cpp
sm_idx = blockIdx.x;  warp_idx;  lane_idx;
grid = (kNumSMs, 1, 1);  block = (kNumNotifyWarps + kNumDispatchWarps) * 32;
```

- **notify warps**（`warp_idx < kNumNotifyWarps`）：统计「每个 rank / 每个专家会收到多少 token」。
- **dispatch warps**（其余）：真正搬数据。
- 每个 warp 是一个 **channel**（`comm::get_qp_mode` 分配 QP），
  `NCCLGin(nccl_dev_comm, nccl_window, qp_idx, sharing_mode)`（:70）。
- 启动时用 `gpu_barrier` 做一次全 rank 同步（:73-75），保证接收缓冲就绪。

### 3.2 notify 阶段（:78-232）

1. 共享内存里清 `rank_expert_count`（:86-89）。
2. 每个 warp 按 `global_warp_idx = warp_idx*kNumSMs + sm_idx` 跨步遍历 token（:93-106）：
   - 每个 lane 处理一个 top-k 位置（`kNumTopk ≤ 32`）：`atomicAdd_block(expert_count + dst_expert_idx, 1)`
   - rank 计数要**去重**（`ptx::deduplicate`）：一个 token 的多个 top-k 若命中同一 rank 只算一次。
3. **全 grid 归约**（:109-147）：`ptx::red_add` 把每个 SM 的计数写到 workspace，
   SM 0 轮询 `(status>>32) == kNumSMs` 等所有 SM 到齐，合并后用
   `math::encode_decode_positive` 编码（正值编码，避免 0 计数歧义）。
4. **RDMA 发送计数**（:150-232）：SM 0 把每个 rank 的计数用
   `gin.put_value<team_t>(dst_rank_counter, rank_count[i], i, ncclGinOptFlagsAggregateRequests)`
   写到对端 —— 这就是「通知对端我发多少 token 来」。
   - 非 NVLink（RDMA）路径还要写到 `get_scaleup_rank_expert_count_ptr<true>()`。

### 3.3 dispatch 阶段（:258-391）

每个 token 循环（`token_start = dispatch_warp_idx*kNumSMs + sm_idx`，:277-279）：

1. **TMA load 数据**：`ptx::tma_load_1d(tma_buffer.get_hidden_ptr(), x + token_idx*hidden_bytes, mbarrier, hidden_bytes)`（:287-290）。
2. **SF 走 cp.async**（FP8 模式，:294-311）：`kNumSFPacks` 个 scale pack，按 32 个一批
   `cp_async_ca` 搬进 smem，`cp_async_mbarrier_arrive` 挂到同一个 mbarrier 上。
3. **读 top-k**（:313-322）：`dst_expert_idx / kNumExpertsPerRank` 得到目的 rank；
   `dst_expert_idx % kNumExpertsPerRank` 是 rank 内专家号。
4. **去重 + 分配 slot**（:332-348）：每个目的 rank 第一次出现时
   `atomicAdd(get_scaleup_atomic_sender_counter() + dst_rank, 1)` 分配一个接收槽位
   （去重保证同一 token 对同一 rank 只占一个槽）。
5. **写源元数据**（:325-330）：`src_token_global_idx = rank_idx * kNumMaxTokensPerRank + token_idx`
   —— combine 靠它把结果还原到原 token。
6. **TMA store 到发送缓冲**（:358-365，非 NVLink 才需要）。
7. **目标写入**（:367-389）：
   - NVLink（scaleup）：`tma_store_1d(gin.get_sym_ptr(...recv_buffer...), ...)` 直接写对端显存
   - RDMA（scaleout）：先 `tma_store_wait<1>` 等发送缓冲，再
     `gin.put<team_t>(dst, src, bytes, dst_rank)`
8. 最后 `gpu_barrier` 保证数据全部到达，`cudaTriggerProgrammaticLaunchCompletion()`
   触发 copy epilogue kernel（:393-399）。

---

## 4. 异步重叠：把「等通信」塞进计算里

这是 deck 第 29-30 页「真实的重叠判据」的源码落点：

### 4.1 `EventOverlap` + `defer_epilogue`（ep.py:623-636, 700-706）

```python
# defer_epilogue=True 时，dispatch 立即返回 EventOverlap（不返回结果）
event = buffer.dispatch(..., async_with_compute_stream=True, defer_epilogue=True)
# ... 模型计算（专家 GEMM）...
event.current_stream_wait()   # 真正等待 + 跑 copy epilogue
```

- 计算流**不**阻塞等通信 kernel；通信在独立的 comm stream 上跑
  （`get_comm_stream()`，comm/stream.py）。
- `EventOverlap.register_hook_after_wait`：等待时执行的钩子（拷贝 epilogue）。
- `previous_event`：可以让本次 dispatch **等**某个事件（比如上一个 ubatch 的计算完），
  实现 **ubatch 级流水线**（vLLM 的 DBO，见 §5）。

### 4.2 PDL（Programmatic Dependent Launch）

- dispatch kernel 末尾 `cudaTriggerProgrammaticLaunchCompletion()`（dispatch.cuh:399），
  让 copy epilogue kernel 可以在 dispatch 快结束时启动 —— 两个 kernel 尾首重叠。
- copy epilogue 启动时 `enable_pdl = true`（dispatch.hpp:213）。
- **判据**（deck 第 30 页）：只有当 kernel 尾部的固定开销（launch + 尾部空闲）显著时，
  PDL 才有收益；DeepEP 的 kernel 都是 SM 全占 + 长循环，尾部开销占比小，所以收益有限
  但**没有副作用**（`cudaGridDependencySynchronize` 是显式等待点，不会读到脏数据）。

### 4.3 `do_cpu_sync` 的取舍（ep.py:616-618）

- `True`（默认）：CPU 同步等接收数，拿到**精确**的 `num_recv_tokens`（不用 worst case 缓冲）。
- `False`：不阻塞，用 worst case（`R * num_max_tokens_per_rank`），**cudagraph 友好**。
- vLLM 的 decode 用 `False`（graph-safe），prefill 用 `True`（省显存）。

---

## 5. vLLM 接线：deepep_v2.py（MoE 的 prepare/finalize）

`third_party/vllm/vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_v2.py`
（核验过）—— 把 DeepEP 包装成 vLLM 的 `mk.PrepareAndFinalize` 接口：

### 5.1 dispatch（:171-249）

```python
do_expand = not self.use_cudagraph   # decode 展开=False；prefill 展开=True
do_cpu_sync = not self.use_cudagraph # 同上
recv_x, recv_topk_idx, recv_topk_weights, handle, event = self.buffer.dispatch(
    x=token_data, topk_idx=rank_topk_ids, topk_weights=rank_topk_weights,
    num_experts=num_experts, num_max_tokens_per_rank=num_max_tokens_per_rank,
    do_expand=do_expand, do_cpu_sync=do_cpu_sync,
    async_with_compute_stream=False,
)
```

- **quantize 前置**（:408-433）：blockfp8 / mxfp8 模式下先量化再 dispatch（省带宽），
  mxfp8 的 1 字节 UE8M0 scale 要**打包成 4 个 int32**（`_pack_mxfp8_scale`，:42-57）——
  因为 DeepEP 把 scale 当 4 字节 `sf_pack_t` 搬运。
- **`num_max_tokens_per_rank` 取 2 的幂**（:199-215 注释）：
  DeepEP 按这个值 JIT 编译不同 kernel 实例；每 step 传真实 batch 会导致
  **每个 batch size 重编译**（cicc 风暴），取 2 的幂把编译集缩到 ~log2 个。
- `handle` 按 ubatch id 存（`self.handles[a2a_idx]`，:234-235）——
  DBO（dual-batch overlap）下两个 ubatch 各有自己的 handle。

### 5.2 prepare/finalize 异步

- `prepare_async`（:390-444）：量化 + 调 `_do_dispatch`，返回 receiver 闭包。
- `_receiver`（:251-…）：`event.current_stream_wait()` 后取 `recv_x`，
  再按专家数切分（`recv_topk_idx` 转全局专家 id，:568-592 的 `_globalize_recv_topk_idx`）。
- `finalize_async`（:526-547）：`buffer.combine(..., async_with_compute_stream=combine_async)`，
  返回 `combined_x` + event —— 与下一个 ubatch 的 dispatch 重叠。

### 5.3 三种 DeepEP 变体（vLLM 侧）

| 文件 | 场景 |
|---|---|
| `deepep_v2.py` | V2 API（EPBuffer，本笔记） |
| `deepep_ht.py` | high-throughput 变体 |
| `deepep_ll.py` | low-latency 变体 |

---

## 6. 🗣 费曼检查点（DeepEP）

1. dispatch 为什么分 notify / dispatch 两种 warp？notify 统计的「每 rank / 每专家 token 数」给谁用？
2. 一个 token 的 top-k 命中多个专家但落在同一 rank 时，为什么要去重？
3. `src_token_global_idx = rank_idx * kNumMaxTokensPerRank + token_idx` 怎么让 combine 还原 token？
4. NVLink（scaleup）和 RDMA（scaleout）的写入路径差在哪？为什么 RDMA 要先写发送缓冲？
5. `defer_epilogue` + `EventOverlap` 怎么实现「计算不等通信」？`previous_event` 又做什么？
6. 为什么 `num_max_tokens_per_rank` 要取 2 的幂？（提示：JIT 编译缓存）
7. `do_cpu_sync=True/False` 分别适合 prefill 还是 decode？为什么？

## 7. 遗留问题（下次继续）

- [ ] `combine` 的 reduce 细节：`topk_weights` 加权 + `bias` 怎么合并（combine_reduce_epilogue.cuh）
- [ ] `hybrid_dispatch.cuh`：scaleout+scaleup 混合模式（多机）怎么分工
- [ ] `EPHandle.deterministic_sort`（ep.py:113-154）：确定性排序怎么保证可复现
- [ ] `lb_prefetch_weights` / `lb_reduce_grads`（ep.py:854-906）：冗余专家负载均衡
- [ ] `num_sms`/`num_qps` 的理论计算（ep.py:431-561）怎么从专家数/topk 推出
