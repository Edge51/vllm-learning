# 深度自测卡（345 个费曼检查点）

> 用法：与速测卡（notes/33，考知识点）互补 —— 本卡考**理解**：能不看笔记把每问讲清 1 分钟
> 才算真正学会该篇。按主题分组，题目来自各笔记的「🗣 费曼检查点」小节。

## Qwen & DeepSeek 算子优化深度学习会话（10-learning-session-qwen-deepseek）
- [ ] Qwen的Rotary Position Embedding相比绝对位置编码有什么优势？
- [ ] DeepSeek的Grouped-Query Attention如何减少计算量？
- [ ] 这些架构差异如何影响推理优化策略？

## FlashMLA decode 路径源码漫游（源码核验版）（12-flashmla-decode-path）
- [ ] FlashMLA 对外暴露哪几个算子？稠密/稀疏、prefill/decode 怎么组合成 2×2？
- [ ] `flash_mla_with_kvcache` 怎么判断走稀疏还是稠密？分派代码在哪一行？
- [ ] `num_sm_parts` 怎么算的？为什么 decode 要 split-KV？（提示：decode 的并行度来源）
- [ ] combine kernel 用什么公式合并多段 partial？`attn_sink` 在公式里怎么体现？
- [ ] V4.1 的 KV cache 布局和 V4 差在哪？为什么「写错不会报错」？
- [ ] 融合 kernel 是哪五件事？省了什么、没省什么？

## DeepSelect：DSA 的 TopK 内核源码漫游（13-deepselect-topk）
- [ ] 为什么 TopK 可以「流式 + 阈值」做，而不需要把 N 个元素全排一遍？阈值为什么单调？
- [ ] 随机块序解决什么最坏情况？期望复杂度公式里 `(1 + k/B2)` 从哪来？
- [ ] `distort` 为什么能把浮点序变成无符号整数序？正数和负数分别怎么处理？
- [ ] 16 个元素怎么用 4 条 PTX 变成一个 16-bit mask？为什么用 `gtu` 而不是 `gt`？
- [ ] `__ffs` + `mask &= mask - 1` 相比「两遍扫描」省了什么？
- [ ] `eq_quota` 解决什么问题？不处理 tie 会怎样？
- [ ] 为什么指针偏移可以用 `add.f32` 代替 `add.u32`？前提条件是什么？

## DeepGEMM 稀疏 MQA Logits：DSA indexer 的上游 kernel（14-sparse-mqa-logits）
- [ ] DSA 第一段为什么只对「候选块」算 QK^T？候选块是谁选的、怎么发布？
- [ ] `SPLIT_KV`（512/640）和 `sparse_block_kv`（8/16）是什么关系？math warpgroup 数怎么算？
- [ ] metadata kernel 先算什么？`ScheduleEntry` 和 `KVBlockInfo` 各存什么？
- [ ] 为什么 QK^T 结果要 ReLU 再乘权重？（提示：选 top-k 只需要正分）
- [ ] 输出列 `(q_slot_base + q_slot_offset) * SPARSE_BLOCK_KV + token_in_kv_block` 每个部分是什么？
- [ ] 为什么输出布局能让 DeepSelect「零搬运」直接消费？

## DeepEP：MoE Expert Parallel 的通信库源码漫游（15-deepep-ep-communication）
- [ ] dispatch 为什么分 notify / dispatch 两种 warp？notify 统计的「每 rank / 每专家 token 数」给谁用？
- [ ] 一个 token 的 top-k 命中多个专家但落在同一 rank 时，为什么要去重？
- [ ] `src_token_global_idx = rank_idx * kNumMaxTokensPerRank + token_idx` 怎么让 combine 还原 token？
- [ ] NVLink（scaleup）和 RDMA（scaleout）的写入路径差在哪？为什么 RDMA 要先写发送缓冲？
- [ ] `defer_epilogue` + `EventOverlap` 怎么实现「计算不等通信」？`previous_event` 又做什么？
- [ ] 为什么 `num_max_tokens_per_rank` 要取 2 的幂？（提示：JIT 编译缓存）
- [ ] `do_cpu_sync=True/False` 分别适合 prefill 还是 decode？为什么？

## DeepGEMM Grouped GEMM：MoE 专家计算的 kernel 漫游（16-grouped-gemm-moe）
- [ ] `[M,K] @ [G,N,K].mT` 怎么表达「每专家一个 GEMM」？M 行怎么分给 G 个专家？
- [ ] contiguous layout 的 `grouped_layout` 存什么？为什么取 `m_block_idx * BLOCK_M` 行首的
- [ ] 调度器怎么把 1D 块索引 swizzle 成 (m_block, n_block)？为什么 swizzle 能改善 L2？
- [ ] B 的 group 维寻址 `expert_id * shape_n + ...` 在哪一行代码？A 为什么不加 group offset？
- [ ] psum layout 和 contiguous layout 的 `grouped_layout` 各是什么形状？各自省了什么？
- [ ] `ep_scatter` 的两个 Triton kernel 各做什么？`inv_perm` 为什么需要？
- [ ] DeepEP 的 `do_expand` 和这里的 contiguous 布局有什么关系？

## DeepJIT：运行时 JIT 编译底座源码漫游（17-deepjit-runtime）
- [ ] cache key 的 5 部分分别是什么？为什么编译器选项必须进 key？（nvcc 版本变了产物会变）
- [ ] parser 怎么追踪 include？为什么只跟踪 `include_prefixes` 匹配的文件？循环 include 怎么防？
- [ ] 磁盘缓存怎么保证「并发进程要么看到完整条目要么看不到」？`rename` 失败说明什么？
- [ ] `JIT_CACHE_DIR` 支持多个 root 的语义是什么？为什么 3 次 IO 超时后禁用该 root？
- [ ] `cuLaunchKernelEx` 的 3 个 attribute 各对应什么 kernel 特性？（cooperative/cluster/PDL）
- [ ] DeepEP 为什么把 NCCL include 放编译器选项而不是 include_dirs？两种放法对 cache key 有什么不同影响？
- [ ] 编译产物目录里为什么存 `meta.json`？它能用来做什么？

## TileKernels：TileLang 多后端算子库源码漫游（18-tilekernels-multibackend）
- [ ] 三文件结构各管什么？为什么 `_kernel.py` 能同时服务两个后端？
- [ ] `is_ascend()` 怎么检测设备？为什么用一个文件系统路径而不是 CUDA API？
- [ ] topk_gate 的算法是什么？tie 时返回哪个索引？非有限值怎么检查？
- [ ] CUDA 的 `T.reduce_max` 和 Ascend 的 `S.vmax`+`S.vcmax` 各是怎么表达归约的？
- [ ] `T.pdl_sync` 是语言级原语意味着什么？（对比 DeepJIT 的 launch attribute）
- [ ] Engram hash 的输入输出是什么？为什么需要按层不同的乘数？
- [ ] mHC 为什么用 Sinkhorn 而不是 softmax？
- [ ] 给 DCU 加第三个后端，哪些文件要改、哪些不用？

## ops-transformer：CANN 原生算子（Engram）源码漫游 + P6 衔接（19-cann-engram-op）
- [ ] CANN 算子的 host/device 两侧各做什么？TilingData 里 8 个字段每个是什么？
- [ ] `UB_BYTES_PER_ELEMENT = 16` 是怎么推出来的？（双缓冲 x1/x2 bf16 + y f32）
- [ ] 持久核的「头核/尾核循环次数不同」在代码里怎么体现？尾块为什么需要 mask？
- [ ] `__VEC_SCOPE__` 和 `LocalTensor` 有什么区别？`DIST_UNPACK_B16` 省了什么？
- [ ] `KERNEL_TYPE_AIV_ONLY` 意味着什么？什么算子会用 cube 核？
- [ ] 同一算子 TileKernels 和 ops-transformer 的实现差在哪？哪种更适合快速多后端？
- [ ] 这套 host/device 分离结构，对 vLLM-Ascend 适配意味着什么？

## vllm-ascend：NPU 硬件插件架构源码漫游（P6 开荒）（20-vllm-ascend-plugin）
- [ ] vllm-ascend 通过什么机制被 vLLM 加载？`register()` 返回什么？
- [ ] `NPUPlatform` 的 `dispatch_key` / `device_control_env_var` / `simple_compile_backend` 各是什么含义？
- [ ] attention backend 是怎么选的？`(use_mla, use_sparse, use_compress)` 三元的 4 个组合对应什么？
- [ ] `AscendKVCacheConfigBuilder` 的布局优先级链是什么？为什么 DSV4 需要特化缓存布局？
- [ ] `NPUWorker` 继承 GPUWorker 后改了哪些东西？为什么 sleep/wakeup 需要特殊管理？
- [ ] 三种适配方式（接口/继承/patch）各在什么场景用？为什么 patch 要最小化？
- [ ] 私有 torch dispatch key `PrivateUse1` 意味着什么？（对比 CUDA 的公有 key）

## NPU 版 MLA backend + FlashMLA 移植（P6 收尾）（21-npu-mla-flashmla）
- [ ] NPU MLA decode 的四条路是什么？一个 group 内为什么必须统一？
- [ ] `FlashMLAImpl.load()` 从哪拿算子？找不到会怎样？
- [ ] NPU FlashMLA 的布局（TND/NTD）和 GPU 版（batch + block_table）差在哪？
- [ ] 「NPU 移植 FlashMLA」到底移植了什么、没移植什么？（提示：接口 vs 实现）
- [ ] `AscendMLAAttentionSpec` 比上游 spec 多了哪些字段？为什么需要？
- [ ] prefill 为什么走 FIA 而不是 FlashMLA？
- [ ] 这个外部 wheel + 动态加载的模式，和 DeepJIT 的运行时编译有什么异同？

## DeepGEMM Mega MoE：整个 MoE 一个 kernel 源码漫游（22-mega-moe）
- [ ] Mega MoE 的「一个 kernel」把哪些步骤融进去了？中间激活放哪？
- [ ] 对称缓冲是什么？为什么按 `num_max_tokens_per_rank` 对齐？12 个切片视图各是什么？
- [ ] `transform_weights_for_mega_moe` 必做哪些变换？`_interleave_weights` 和 `_transpose_sf_for_utccp` 各解决什么？
- [ ] recipe 为什么钉死 `(1,1,32)`（SM100）/ `(1,1,128)`（SM90）？
- [ ] shared experts 怎么变成「一次 GEMM」？
- [ ] 为什么 Mega MoE 要求 SM100？和 grouped GEMM 的架构要求差在哪？
- [ ] 分步 MoE 和 Mega MoE 的取舍是什么？什么场景该用哪个？

## Mega MoE Scheduler：环形任务调度的源码漫游（23-mega-moe-scheduler）
- [ ] 为什么需要 L1 warmup 波？「最后一个 M 块是瓶颈」是什么意思？
- [ ] 环形池容量上界由哪几部分构成？为什么容量不够会导致 mask parity 错乱？
- [ ] `L2KBlockDependency` 的 64-bit mask 怎么追踪 L1→L2 依赖？parity 怎么免清零？
- [ ] `create_task` 里 `__ballot` + `__ffs` + `ptx::exchange` 各做什么？
- [ ] L2 任务发出前为什么要等 L1 claim 数？这和 warmup 是什么关系？
- [ ] 共享专家的任务什么时候发？`is_shared_l2_early` 怎么决定？
- [ ] 双 stage 调度流水解决什么？ping-pong 模式下 stage 怎么分？

## Mega MoE Kernel：四 warp 角色 + L1/L2 环 + combine（源码漫游（24-mega-moe-kernel）
- [ ] 四个 warp 角色各做什么？为什么调度 warp 只有 leader CTA 跑 mainloop？
- [ ] `pool_block_idx % kNumRingBlocks` 和 `pool_block_idx / kNumRingBlocks` 各是什么？环形复用怎么计数？
- [ ] L1 epilogue 为什么要把结果 cast 成 FP8？SF 存到哪个缓冲？UE8M0 的 scale 怎么算？
- [ ] `l1_full_count` / `l1_empty_count` / `l2_full_mask` 各是谁写谁读？环形复用靠哪条？
- [ ] L2 epilogue 怎么把结果送回原 rank？`src_metadata` 三元组是什么？
- [ ] combine 段为什么限制 `topk + shared <= 32`？
- [ ] SF 走 UTCCP 进 TMEM 和普通 GEMM 的 SF 处理有什么不同？

## Mega MoE Dispatch Warp：EP 环形交换的完整实现（25-mega-moe-dispatch）
- [ ] 计数为什么用 `(1<<32)|count` 打包原子加？读回来怎么判断「到齐了」？
- [ ] 「写源索引」写到哪？为什么用 `sym_buffer.map(ptr, dst_rank)`？
- [ ] 为什么需要「rank 轮转」？min-peeling 算法怎么保证公平？
- [ ] `l1_empty_count` 和 `l1_full_count` 分别是谁写谁读？尾块为什么补 `BLOCK_M - 余数`？
- [ ] TMA load → TMA store 接力的作用是什么？为什么权重先读？
- [ ] DeepEP 的「推」和 Mega MoE 的「拉」各有什么优劣？
- [ ] 清理为什么能和 combine 重叠？

## Mega MoE 通信原语：SymBuffer + grid_sync + NVLink barri（26-mega-moe-comm）
- [ ] `sym_buffer.map(ptr, dst_rank)` 为什么是「指针 + 地址差」？对称性从哪来？
- [ ] host 侧 `symm_mem.rendezvous` 做什么？12 个视图怎么切？
- [ ] `grid_sync` 为什么 SM0 加 `kFinishSumTag - (kNumSMs-1)`？标签位怎么用？
- [ ] `nvlink_barrier` 的相位/符号编码是什么？为什么不需要清零？
- [ ] `nvlink_barrier_all_ctas` 和普通版差在哪？
- [ ] Mega MoE 的通信为什么不需要 NCCL？代价是什么？
- [ ] 这套原语换到多机 RDMA 场景缺什么？

## Mega MoE SM90 版：WGMMA + A/B 交换（与 SM100 对照）（27-mega-moe-sm90）
- [ ] 为什么 SM90 要 swap A/B？WGMMA 的 M/N 各从哪来？
- [ ] RS-WGMMA 和 SS-WGMMA 的区别？什么权重走 RS、什么走 SS？
- [ ] `MMA_64xNx32_F32E4M3E4M3_SS_TN` 每个字段什么意思？
- [ ] `kTokensOnM` 是什么特例？为什么 BLOCK_M=128 + FP8 时不需要 swap？
- [ ] SM90 的累加器在哪？SM100 的呢？
- [ ] 同一个算法（调度/环/依赖）怎么在两代架构复用？DeepJIT 在这里起什么作用？
- [ ] SM90 的 FP4 权重为什么要 clamp 指数和重排？

## WGMMA 指令与 GMMA 描述符编码（SM90 MMA 底层）（28-wgmma-descriptor）
- [ ] WGMMA 的四条异步原语各做什么？为什么要「成组提交」而不是逐条等？
- [ ] `wait_group N` 的 N 语义是什么？（还没完成 ≤ N？已完成 ≥ 若干？）
- [ ] GMMA 描述符的 5 个字段各编码什么？为什么地址要右移 4？
- [ ] LBO 和 SBO 各是什么？K-major 和 MN-major 的原子形状差在哪？
- [ ] swizzle 模式（32/64/128B）解决什么问题？为什么 16B 时 LBO/SBO 要 swap？
- [ ] RS-WGMMA 和 SS-WGMMA 各需要几个描述符？为什么？
- [ ] `advance_gmma_desc_lo` 的 mn/k 步进怎么算？右移 4 的意义？

## SM100 tcgen05 MMA：utcmma 指令与 TMEM 流水（对比 WGMMA）（29-tcgen05-mma）
- [ ] `tcgen05.mma.cta_group::2` 的 `::2` 是什么？为什么 Mega MoE 用它？
- [ ] `kind::mxf8f6f4.block_scale` 每个词什么意思？`p` 谓词从哪来、控制什么？
- [ ] 为什么 SFA/SFB 是 `[%5]/[%6]` 的 TMEM 列而不是 smem 地址？
- [ ] SM100 描述符比 SM90 多了什么字段？`kPackFactor` 解决什么问题？
- [ ] `tcgen05.commit` 和 WGMMA 的 `commit_group` 有什么本质区别？
- [ ] `before/after_thread_sync` fence 对为什么必要？
- [ ] `update_instr_desc_with_umma_n` 为什么 `n_dim_ = umma_n >> 3`？

## TMEM 分配 + 指令描述符 + UTCCP（SM100 存储与拷贝底层）（30-tmem-utccp）
- [ ] TMEM 的几何是什么（DP × COL × bit）？为什么按 32 列分配？
- [ ] `Allocator2Sm` 和 `Allocator1Sm` 差在哪？为什么 2x1SM 要两个 CTA 给相同 dst_ptr？
- [ ] `m_dim_ = M>>4` / `n_dim_ = N>>3` 为什么这样编码？
- [ ] `a_sf_id_` 从哪来？为什么是 TMEM 地址的高 2 位？
- [ ] `a_format_` 的枚举是什么？MXF8F6F4 混合格式怎么表达？
- [ ] `tcgen05.cp.128x256b` 的 128/256 各是什么？源和目标各是什么寻址？
- [ ] 为什么 scale 要 UTCCP 进 TMEM 而不是留在 smem 让 MMA 读？

## TMEM 读取与 epilogue：tcgen05.ld 的用法（SM100 收尾）（31-tmem-epilogue）
- [ ] `tcgen05.ld.32x32b.x4` 的 32/32/4 各是什么？一次读多少数据？
- [ ] Mega MoE 为什么用 `16dp256b1x` 两次调用而不是一次 32dp？`0x00100000` 是什么？
- [ ] 寄存器环预取怎么隐藏 TMEM 读延迟？`kNumBuffers` 和 `kNumPrefetchStages` 什么关系？
- [ ] `fence_view_async_tmem_load` 为什么要放在「等读」和「发下一块读」之间？
- [ ] 为什么最后一个有效块要提前 `release_tmem`？释放的是谁分配的什么？
- [ ] TMEM 读出来的数据在 Mega MoE 里做什么？（SwiGLU + amax + FP8 cast？）
- [ ] `before/after_thread_sync` 和 `fence_view_async_tmem_load` 各解决 TMEM 的什么问题？

## SM120 MMA：m16n8k32 的 mma.sync（三架构 MMA 对照收尾）（32-sm120-mma）
- [ ] SM120 是什么芯片？为什么它和 SM100 的 MMA 不同？
- [ ] `mma.sync.m16n8k32` 的 16/8/32 各是什么？为什么每线程 4 个累加器？
- [ ] `scale_vec::1X` 和 `2X` 差在哪？FP8 和 FP4 各用哪个？
- [ ] 为什么 SM120 的 scale 从寄存器取而不是 TMEM？
- [ ] `kAIsFP4` / `kBIsFP4` / `kIsFP4` 三个模板参数各是什么组合？
- [ ] 为什么 SM120 要求 CUDA 13.0+？
- [ ] 三架构的 MMA 指令各是什么？DeepGEMM 怎么用一套 API 统一？

## NPU MLA 的 FIA 与 QuantFlashMLA 路径（P6 遗留补全）（36-fia-quant-flashmla）
- [ ] MLA decode 四路 backend 的选择顺序？group 一致性为什么是硬约束？
- [ ] `use_flashmla` 为真的两个条件是什么？（head 数匹配 + wheel 已装）
- [ ] FIA 和 FlashMLA 的 metadata 差异在哪？为什么 FIA 需要 host 侧 seq_len？
- [ ] FIA 的 16 token 限制怎么处理？（padding 插值）
- [ ] QuantFlashMLA 写 cache 时 latent 和 RoPE 各怎么量化？为什么分开？
- [ ] decode query 为什么要除以 kv_descale？和「576 维点积应用 k_descale」什么关系？
- [ ] QuantFlashMLA 为什么必须单 per-tensor scale？和 block-scale 为什么不兼容？

## SGLang SRT：RadixCache 前缀复用源码漫游（新框架线第一篇）（37-sglang-radix-cache）
- [ ] RadixCache 的节点结构是什么？`RadixKey` 为什么带 `extra_key`？
- [ ] `match_prefix` 的遍历逻辑？什么情况下会触发 `_split_node`？
- [ ] `_split_node` 做了什么？为什么 priority 和 lock_ref 要继承？
- [ ] 为什么 evict 只回收叶子节点？
- [ ] SGLang 和 vLLM 的前缀缓存本质区别是什么？各有什么代价？
- [ ] `event_loop_overlap` 和 `event_loop_normal` 差在哪？

## SGLang 调度：RadixCache 如何参与批决策（get_next_batch_to_run（38-sglang-scheduling）
- [ ] `get_next_batch_to_run` 的三步骨架？为什么 prefill 和 decode 能在同一循环里混？
- [ ] `match_kv_cache` 把哪些字段写进 req？`last_node` 为什么关键？
- [ ] `_prefill_charge` 的两个预算各是什么？为什么新架构模型需要 state_slots？
- [ ] `_lock_node` 为什么必须存在？不加锁会怎样？
- [ ] in-batch prefix caching 解决什么问题？`_in_batch_prefix_tree` 和真实 RadixCache
- [ ] SGLang 的「用命中做准入」和 vLLM 的「prefix cache 只影响 block 分配」差在哪？

## SGLang：KV 写回树与页池分配（checkpoint / TokenToKVPoolAlloc（39-sglang-kv-writeback）
- [ ] `process_batch_result_prefill` 为什么把 KV 写回排成 `kv_ops` 队列统一跑？
- [ ] checkpoint 和最终 insert 的分界是什么？chunked prefill 每块都发布吗？
- [ ] `_insert_cache` 里 `page_aligned` 和 `values=池索引` 各是什么意思？
- [ ] `split_prompt=True` 解决什么问题？（驱逐时保留 prompt、丢 output）
- [ ] `TokenToKVPoolAllocator` 为什么 `page_size=1`？和 vLLM 的 16-token block 差在哪？
- [ ] `free_group_begin/end` 的批量回收解决什么开销？

## SGLang：KV 生命周期收尾（release_kv_cache / evict_to_free_（40-sglang-kv-release）
- [ ] `release_kv_cache` 的两条出路？`claim_kv_row` 给谁用？
- [ ] free 为什么从 `cache_protected_len` 开始而不是 0？
- [ ] `drop_inflight_sampled_tail` 解决什么问题？（overlap 调度下尾 token 的 KV 歧义）
- [ ] `evict_to_free_tokens` 为什么只在不够时才赶？`check_decode_capacity` False 后
- [ ] `_evict_until_allocatable` 为什么要循环？跨 class 分页时一次 evict 为什么不够？
- [ ] 驱逐为什么永远安全？（叶子 + lock_ref=0）
- [ ] 完整生命周期：准入 → 运行 → checkpoint → 释放，每步和树的什么操作对应？

## vLLM ↔ SGLang 完整对照（调度/前缀缓存/架构）（41-vllm-vs-sglang）
- [ ] 两者的前缀缓存本质区别？为什么 SGLang 共享粒度更细？
- [ ] vLLM 的「无相位调度」和 SGLang 的「forward_mode 合并」各怎么理解？
- [ ] SGLang 的 in-batch prefix caching 解决什么问题？vLLM 为什么不需要？
- [ ] KV 页粒度差异（16-token block vs token 级）带来的 trade-off？
- [ ] 面试场景：什么 workload 选 vLLM、什么选 SGLang？（可预测性 vs 共享效率）

## SGLang 与 DeepGEMM 的集成（moe_runner / deep_gemm.py）（42-sglang-deepgemm）
- [ ] `run()` 的四路分派是什么？contiguous vs masked 各对应 DeepGEMM 哪种 GemmType？
- [ ] `scale_recipes` 和 `tma_align_input_scale` 各解决什么？
- [ ] SGLang 的「gateup GEMM → SwiGLU+量化 → down GEMM」和 vLLM 的融合 epilogue 差在哪？
- [ ] `silu_mul_keep_fp32` / `swiglu_limit` 这些配置怎么影响融合路径选择？
- [ ] SGLang 和 vLLM 集成同一个 DeepGEMM，为什么接线方式不同？

## SGLang MoE 后端矩阵：SM120 路径与 Triton 降级（moe_runner 全景）（43-sglang-moe-backends）
- [ ] `moe_runner/` 下有哪些后端？选择逻辑在哪？
- [ ] SM120 为什么不用 swizzle？masked-standard 为什么在 DSV4 形状下失效？
- [ ] `_eligible` 的四个条件各为什么？（token 下限/非 bf16/非 EP/要 combine）
- [ ] `maybe_pre_permute` / `maybe_post_permute` 各做什么？和 vLLM 的 permute 差在哪？
- [ ] Triton runner 在 CUDA+MXFP8 时为什么报错而不是降级？
- [ ] 这套「后端矩阵 + 降级链」比 vLLM 的接线方式好在哪？

## vLLM ↔ SGLang：MoE 计算层完整对照（runner/quant/dispatch 哲学（44-vllm-vs-sglang-moe）
- [ ] vLLM 的 `_forward_impl` 主链路各步做什么？（gate → dispatch → quant → kernel → combine）
- [ ] monolithic vs modular kernel 差在哪？为什么 vLLM 在迁移？
- [ ] vLLM 的 EP/PCP 处理在 MoE 层内，SGLang 在 dispatcher 层 —— 各自代价？
- [ ] 两个框架对「共享专家」的处理方式？
- [ ] 为什么 vLLM 需要 MoEKernel 抽象而 SGLang 用 runner 矩阵？
- [ ] 面试场景：什么情况下选哪个框架的架构思路？

## SGLang Token Dispatcher：MoE 通信层（standard / DeepEP （45-sglang-token-dispatcher）
- [ ] dispatcher 矩阵里有哪些实现？BaseDispatcher 的 hooks 机制有什么用？
- [ ] `dispatch()` 的 DP all-gather 在哪一步？为什么 FP4 路径要先量化再通信？
- [ ] `local_expert_mapping` 做什么？-1 哨兵代表什么？
- [ ] pad 行为什么要丢弃？（DP attention 的 MAX_LEN pad）
- [ ] combine 的 `reduce_scatterv` 和 dispatch 的 `all_gatherv` 怎么对称？
- [ ] SGLang dispatcher 层 vs vLLM `_maybe_dispatch` 的架构差异？

## llama.cpp / GGML：CPU-first 推理引擎的架构哲学（第三框架对照）（46-llamacpp-ggml）
- [ ] `ggml_tensor` 的 5 个关键字段是什么？为什么量化类型是 tensor 的 type 而不是后处理？
- [ ] `op + src[]` 怎么组成计算图？和命令式 kernel 调用差在哪？
- [ ] q4_0 的块布局是什么？4.5 bit/权重怎么算出来的？
- [ ] backend 抽象怎么做到「同一张图跑所有硬件」？
- [ ] 三框架（llama.cpp/vLLM/SGLang）的目标与架构差异？
- [ ] 为什么 llama.cpp 不需要「连续批处理」也能用？（场景差异）

## llama.cpp：GGUF 格式与 KV cache（文件层 + 缓存层）（47-llamacpp-gguf-kvcache）
- [ ] GGUF 文件的 4 段结构是什么？`gguf_context` 的 6 个字段各是什么？
- [ ] `gguf_tensor_info` 的 offset 为什么必须对齐？data 区可以 mmap 的意义？
- [ ] llama_kv_cache 的 cell/stream/slot_info 各是什么？
- [ ] `find_slot` 和 vLLM 的 block 分配差在哪？
- [ ] 为什么 llama.cpp 不需要连续批处理也能工作？（单用户场景）
- [ ] 预分配 vs 按需分配的内存 trade-off？

## 三框架 KV cache 对照总结（llama.cpp / vLLM / SGLang）（48-kvcache-three-frameworks）
- [ ] 三个框架的分配策略各是什么？（预分配/分块/token 级）
- [ ] 共享粒度从粗到细怎么排？各有什么代价？
- [ ] vLLM 的 block 边界损失和 SGLang 的树维护复杂度怎么权衡？
- [ ] 为什么 llama.cpp 不需要「驱逐」？（本地场景）
- [ ] 什么 workload 该选哪种设计？（本地/纯吞吐/共享前缀）

## 三框架调度对照：vLLM 无相位 / SGLang forward_mode / llama.cpp（50-scheduling-three-frameworks）
- [ ] `llama_batch` 的 7 个字段各是什么？为什么用户要显式传 pos 和 seq_id？
- [ ] ubatch 为什么存在？「固定图 + 切块」和 vLLM 的「动态形状」各解决什么？
- [ ] vLLM 无相位 vs SGLang forward_mode 的本质差异？
- [ ] 三框架里哪些有自动调度器？为什么 llama.cpp 不需要？
- [ ] 面试回答「llama.cpp 怎么多并发」的正确姿势？

## 三框架量化对照：vLLM FP8 / SGLang MXFP8 / llama.cpp q4_0（51-quantization-three-frameworks）
- [ ] vLLM FP8 的两种 scale 粒度？为什么 block-scale 只支持 dynamic 激活？
- [ ] MXFP8 和 block FP8 差在哪？（scale 位置：元数据 vs 独立张量）
- [ ] llama.cpp 为什么只量化权重不量化激活？
- [ ] q4_0 的 4.5 bit/权重怎么算？为什么本地推理需要 4-bit？
- [ ] 三框架的量化坐标各是什么？（位宽/目标/scale 粒度/激活）
- [ ] 面试答「为什么不用 4-bit」的正确姿势？

## lmdeploy：第四框架视角（TurboMind + PyTorch BlockTrie）（52-lmdeploy-blocktrie）
- [ ] lmdeploy 的双引擎各是什么？TurboMind 和 PyTorch 引擎分别适合什么？
- [ ] BlockTrie 的节点粒度是什么？和 SGLang 的变长段差在哪？
- [ ] `_roots: dict[str, Node]` 解决什么？（adapter 隔离）
- [ ] BlockTrie 的 evict 和 vLLM 的 ref_cnt、SGLang 的叶子驱逐什么关系？
- [ ] 四框架在前缀缓存谱系里的位置？（块哈希 / 块树 / token 树 / 预分配池）
- [ ] 为什么 lmdeploy 选「块树」而不是「token 树」？（固定块的可预测性）

## TensorRT-LLM：第五框架视角（attention 后端 + executor 分层）（69-tensorrt-llm）
- [ ] `get_attention_backend` 怎么选后端？为什么延迟导入？
- [ ] `Attention` 类怎么和后端组合？RoPE fusion 为什么是「后端能力」？
- [ ] `GenerationExecutor.submit` 返回什么？和 vLLM 的 step 模型差在哪？
- [ ] 为什么 `tensorrt_llm/executor/executor.py` 是 shim？（迁移信号）
- [ ] 五框架的「引擎外壳」各是什么形态？
- [ ] 字符串注册表 vs 查表（platform.py）的异同？

## 八框架完整对照总结（架构 / 前缀缓存 / 调度 / 量化 / 引擎）（70-five-frameworks-summary）
- [ ] 八框架的定位一句话各是什么？
- [ ] 前缀缓存谱系从粗到细怎么排？各自代价？
- [ ] 引擎形态四种（同步/事件/无/ABC）各自代表什么抽象哲学？
- [ ] 量化坐标怎么定位八框架？
- [ ] 选型框架（「为什么用 X」）从哪三个维度答？
- [ ] 面试「你用过几个框架」怎么答才显得真懂？

## DeepSpec：投机解码（speculative decoding）的 draft 模型训练（71-speculative-decoding）
- [ ] 投机解码为什么能无损加速？（拒绝采样保证分布）
- [ ] draft 猜 k 个 vs target 验证 k+1 个，各自算什么？
- [ ] 接受率怎么影响加速比？
- [ ] DSpark 的 `block_size=7` + `num_anchors=512` 是什么机制？（并行预测 vs 自回归）
- [ ] `target_layer_ids` 为什么能省计算？（特征复用）
- [ ] confidence head 预测什么？为什么能提升接受率？

## 仓库全景导览：DeepSeek 全家桶 + 框架全景（还有哪些值得学）（72-repo-overview）
- [ ] DeepSeek 全家桶里哪些已深挖、哪些待深挖？
- [ ] DeepInfer 的定位是什么？（生产框架 vs 算子库）
- [ ] DeepInfer 的 DSpark 支持和 notes/71 是什么关系？
- [ ] SWA bounded replay 解决什么？（decode 长前缀的 prefill 浪费）
- [ ] batch-invariant 是什么意思？为什么重要？（可复现性）
- [ ] 我们学的算子在 DeepInfer 里各自出现在哪？

## DeepInfer 异步调度：ZOS 与 DeferredRelease（CPU/GPU 重叠）（73-deepinfer-async-scheduling）
- [ ] DeferredRelease 为什么安全？（collect 后推迟一轮释放）
- [ ] pre_sampler_sync 在每步做什么？为什么命名「pre_sampler」？
- [ ] ZOS=True 时调度器处理的是哪一步的输出？
- [ ] MetadataZOS 的 remap 是什么？（当前批 ← 上一步批的匹配）
- [ ] 事件（sample_end_evt/forward_events）怎么让 CPU/GPU 重叠？
- [ ] DeepInfer 的异步调度和 vLLM 的 step 差在哪？

## DeepInfer SWA bounded replay（YoCo 截断：只重放有界后缀）（74-deepinfer-swa-replay）
- [ ] SWA 模型为什么长 prefix 的 prefill 有浪费？
- [ ] YoCo 截断只保留什么？（window + 回退余量）
- [ ] 为什么 `KEEP_TOKENS ≥ window_size + MAX_BACKTRACKING_TOKENS`？
- [ ] `compact` / `mask` / `off` 三态各是什么？
- [ ] 为什么 kvstore 的 SWA block 比 inference 的大？
- [ ] YoCo 和 vLLM prefix cache 各优化什么？（冗余 vs 重复）

## DeepInfer batch-invariant：不同批组成结果一致（确定性推理）（75-deepinfer-batch-invariant）
- [ ] 为什么 float 归约顺序影响结果？（加法不满足结合律）
- [ ] `DEEPINFER_BATCH_INVARIANT` 触发了什么？（两个库切确定性）
- [ ] DeepGEMM 的 `use_deterministic_algorithms` 改什么？
- [ ] 为什么批不变要关 v41f_wv_o_proj？（依赖 num_sms 分派）
- [ ] 确定性模式换来了什么、付出了什么？
- [ ] 什么时候必须开它？（可复现性场景）

## mxllm / ascend_vllm：Ascend NPU 的 vLLM 云适配（PrefixAw（76-mxllm-paq）
- [ ] mxllm 和 vllm-ascend 的定位差在哪？（云适配 vs 平台插件）
- [ ] PAQ 按什么分组？为什么同组相邻调度能提升吞吐？
- [ ] PAQ 为什么能做到 drop-in？（实现 RequestQueue 接口）
- [ ] PAQ 是主动还是被动？和 vLLM prefix cache 差在哪？
- [ ] `PAQ_METRIC_LOG` 埋点解决什么问题？
- [ ] `ascend_vllm/` 和 note 04 的 vllm-cloud 是什么关系？

## vLLM 侧投机解码：Speculator + RejectionSampler（engine 怎么（78-vllm-spec-decode）
- [ ] vLLM 的投机解码在哪个目录？核心两个类是什么？
- [ ] `can_reuse_target_attn_metadata` 省了什么？
- [ ] draft 的 hidden_size 为什么可以不同？（小模型猜大模型）
- [ ] RejectionSampler 怎么保证与 target 分布一致？（min(1, p_t/p_d)）
- [ ] 早停逻辑 `c_i = p_i/p_{i-1}` 是什么意思？
- [ ] DeepSpec 训练和 vLLM 推理怎么配合？

## mlx-lm：Apple 的推理框架（MLX 统一内存 + 量化 KV cache）（79-mlx-lm）
- [ ] MLX 的统一内存对 KV cache 设计意味着什么？
- [ ] `KVCache.update_and_fetch` 怎么扩块？（step=256 对齐 + 保留已写）
- [ ] `keys_and_values` 为什么只返回 `[:offset]`？
- [ ] QuantizedKVCache 的 group_size/bits 是什么？（每 64 元素共享 scale）
- [ ] 为什么 mlx-lm 不需要 PagedAttention/RadixCache？（无显存稀缺 + 单机）
- [ ] 「内存模型决定设计」怎么理解？（对比 CUDA 系）

## mlc-llm：TVM 编译系推理（Engine + Action 的模块化服务层）（80-mlc-llm）
- [ ] mlc-llm 的编译系定位是什么？和 llama.cpp 图执行差在哪？
- [ ] Engine.Create 传什么？（配置 JSON + 设备 + 回调）
- [ ] EngineActionObj.Step 做什么？（输入 state → 调模型 → 采样 → 更新）
- [ ] engine_actions/ 下有哪些动作？（prefill/decode/draft/jumpforward）
- [ ] 三种引擎内核组织（函数/事件/动作对象）各代表什么哲学？
- [ ] TVM 编译 vs 运行时解释的 trade-off？

## text-generation-inference：HuggingFace 的 Rust 推理服务（（81-tgi）
- [ ] TGI 的 router 和后端矩阵各是什么？（Rust 服务 + 多后端）
- [ ] v3 的 RadixTrie 和 SGLang 的差在哪？（block 对齐 vs token 级）
- [ ] `leaves: BTreeSet<(u64, NodeId)>` 解决什么？（recency 驱逐）
- [ ] `find` 返回 NodeId 的用途？（refcount++）
- [ ] 为什么 TGI 选 block 对齐而不是 token 级？（简化 + 块式 KV 一致）
- [ ] 这佐证了什么？（共享粒度是场景选择）

## sgl-kernel-npu：SGLang 的 Ascend NPU kernel 集合（算子层导览（85-sgl-kernel-npu）
- [ ] sgl-kernel-npu 的定位？（SGLang 的 Ascend CANN 算子库）
- [ ] `csrc/` 下算子覆盖哪些类？（attention/activation/norm/rope/mem_cache/sampler…）
- [ ] SGLang 的 `hardware_backend/npu/` 怎么用它？（按需 import 黑盒）
- [ ] `dsv4_*` 系列是什么？（DeepSeek V4 的 NPU 专用实现）
- [ ] 和 vllm-ascend 的分工差在哪？（框架不同：SGLang vs vLLM）
- [ ] 这与 GPU 的 runner 矩阵（notes/43）什么关系？（kernel 矩阵的 Ascend 版）

## DeepEP-Ascend：EP 通信的昇腾移植（HCOMM/UBMEM/URMA + DeepJI（87-deepep-ascend）
- [ ] DeepEP-Ascend 的定位？（DeepEP 的昇腾移植，API 对齐）
- [ ] 用什么昇腾原语？（HCOMM/UBMEM/URMA）
- [ ] dispatch/combine 语义和 DeepEP 一样吗？（是 —— all-to-all 发/收加权）
- [ ] DeepJIT 在这里干什么？（运行时编译 Ascend C 内核）
- [ ] 移植的核心思路？（API 不变、原语全换）
- [ ] 这佐证了什么？（算子库跨硬件移植的范式）

## SGLang-Omni：多阶段 serving runtime（omni/语音/TTS）（88-sglang-omni）
- [ ] SGLang-Omni 的定位？（多阶段 serving runtime）
- [ ] 多阶段解码是什么？（异构阶段：ASR→LLM→TTS）
- [ ] runtime 拥有的五样东西？（拓扑/生命周期/传输/集成层/接口）
- [ ] 它怎么和 SGLang 组合？（编排 + 引擎分工）
- [ ] 支持哪些方向？（TTS/音乐/语音指令/全双工）
- [ ] 和纯文本 serving 差在哪？（多模型流水 vs 单模型自回归）

## deepseek-recipe：请求/响应格式转换层（服务接口的胶水层）（89-deepseek-recipe）
- [ ] deepseek-recipe 的定位？（请求/响应格式转换层）
- [ ] 统一中间格式是什么？（Conversation）
- [ ] 流水是什么？（请求 → Conversation → prompt → tokenize → 输出转回）
- [ ] 调用方负责什么？（模型推理/工具执行/HTTP 传输）
- [ ] 和 SGLang-Omni 的接口层差在哪？（格式翻译 vs 端点编排）
- [ ] 这补全了推理服务的哪一环？（服务接口层）

## sgl-kernel-xpu：SGLang 的 Intel XPU kernel 库（硬件后端矩阵第（90-sgl-kernel-xpu）
- [ ] sgl-kernel-xpu 的定位？（SGLang 的 Intel XPU 官方 kernel 库）
- [ ] 为什么按 Xe20/Xe35 分架构编译？（不同代际 ISA 不同）
- [ ] 覆盖哪些算子？（FMHA/GroupGEMM/LoRA/Hadamard）
- [ ] SGLang 怎么接它？（hardware_backend/xpu + scratchpad patch 兼容）
- [ ] 三硬件矩阵是什么？（NVIDIA/Ascend/XPU 三套 kernel 库）
- [ ] 和 notes/87 的移植范式什么关系？（框架不变、kernel 全换）
