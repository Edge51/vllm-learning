# 面试速测卡（90 题 Answer Key）

> 用途：**复述后对照检查**。每题给 3-5 个「必须说出来」的要点 + 源码位置。
> 用法：先自己讲（1 分钟版），再对照本卡；漏掉的要点记进 07-interview-prep.md 复述记录区。
> ⚠️ 本卡是**检查清单**，不是学习材料 —— 没亲自读源码 = 没学（AGENTS.md 铁律）。

---

## 一、vLLM 核心（1-8）

**1. 请求完整链路**：OpenAI API server → ChatCompletion → jinja 渲染 prompt → tokenize →
AsyncLLM.add_request → EngineCore（scheduler → model_runner）→ 采样 → detokenize → 流式回传。
`vllm/entrypoints/openai/api_server.py` → `v1/engine/core.py:713`（step）

**2. Prefill vs Decode**：prefill 一次算 L 个 token（compute-bound，GEMM 大）；
decode 每次 1 个 token（memory-bound，靠 KV cache 复用历史 K/V，只算新 Q）。
`vllm/v1/worker/gpu/model_runner.py:201`（GPUModelRunner）/ `:1826`（execute_model）

**3. PagedAttention**：逻辑 block（连续下标）→ block table → 物理 block（可不连续）；
按需分配、引用计数共享（prefix cache）、preempt 时整块回收。
`v1/core/kv_cache_utils.py:166`（KVCacheBlock）/ `:254`（FreeKVCacheBlockQueue）+
`v1/core/sched/scheduler.py`（allocate_slots）

**4. 连续批处理**：每步动态增删请求（不是等一批跑完）；token budget 在 running/waiting 间分配。
`v1/core/sched/scheduler.py:716`（schedule）

**5. 调度策略**：v1 无 prefill/decode 分支，只有 `num_new_tokens = min(剩余, budget)`
差值；running 优先，waiting 首分配 + prefix cache 匹配 + chunked prefill 截断。
`scheduler.py:716`（schedule）

**6. KV 满**：preempt（踢 running 里最晚的）→ 整块 free 回 pool → 放回 waiting 重算。
（v1 无 swap，v0 有 swap/recompute）`scheduler.py:1853`（_preempt_request）

**7. Prefix caching**：block 按内容 hash 索引，命中即 ref_cnt++ 共享；释放时按 LRU 出池。
`v1/core/kv_cache_utils.py`（KVCacheBlock/FreeKVCacheBlockQueue）

**8. EngineCore.step()**：schedule → execute_model（model_runner）→ 处理输出（新 token、
EOS、停止）→ 返回 EngineCoreOutputs。`core.py:713`

---

## 二、分布式（9-14）

**9. TP 切分**：ColumnParallel（按输出维切，如 QKV/gate/up，输出拼接）vs RowParallel
（按输入维切，如 o_proj/down_proj，输出 all-reduce）；attention 用列切 + 行切 + 一次 all-reduce。
`vllm/model_executor/layers/linear.py`

**10. 5D 拓扑**：TP × PP × DP × EP × CP 的组（`_TP`/`_PP`/`_DP`/`_EP` 等 ProcessGroup），
`initialize_model_parallel`（parallel_state.py:2085）建组；组内 rank 映射。
`vllm/distributed/parallel_state.py`

**11. PP**：按层切 stage（每 stage 若干 transformer 层），stage 间传 hidden_states +
`AsyncIntermediateTensors`；用 isend/irecv（或 P2P）流水。`v1/executor/multiproc_executor.py`

**12. EP all-to-all**：每个 rank 持部分专家；token 按 top-k 路由到目的 rank 的专家，
dispatch（发）+ combine（收 + 加权）。`vllm/distributed/eplb/` + DeepEP（notes/15）

**13. 多卡启动**：`collective_rpc` 把方法名 + 参数序列化，经 MQ 发给各 Worker 进程执行；
Worker 里 `execute_model`。`v1/executor/multiproc_executor.py:306/339`

**14. PD 分离**：prefill 实例算完 KV cache，经 RDMA（Mooncake/NIXL）传给 decode 实例；
decode 只做自回归。`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/`

---

## 三、function call / Ascend（15-18）

**15. function call 链路**：jinja 模板渲染 messages+tools → tool_parser.adjust_request
（设 structured_outputs）→ 模型输出 → 流式 `extract_tool_calls_streaming`（XML 状态机）/
非流式 `_parse_tool_calls_from_content`（5 分支）→ 组装 tool_calls。
`vllm/entrypoints/openai/chat_completion/serving.py`（本版本）+ `vllm/parser/`（Parser/DelegatingParser）

**16. guided decoding**：JSON Schema → 每步计算合法 token 集合（FSM/grammar）→ logits
掩码；结构化输出保证格式合法。本版本在 `vllm/v1/worker/gpu/structured_outputs.py:15`
（StructuredOutputsWorker，`apply_grammar_bitmask`）

**17. Ascend 架构**：硬件插件（`entry_points` → `NPUPlatform`），vLLM 不 fork；
platform 接口 + 继承（NPUWorker）+ 最小 patch。notes/20

**18. vllm-ascend 关系**：`vllm.platform_plugins` 注册 `NPUPlatform`（`PlatformEnum.OOT`、
`dispatch_key=PrivateUse1`）；`register()` 返回类 qualname。notes/20 §1

---

## 四、进阶开放（19-21）

**19. 加新模型**：`vllm/model_executor/models/` 实现 `__init__`/`forward`/`load_weights`，
注册到 `registry.py`；配置进 `config.py`；测 `tests/models/`。

**20. QPS 暴涨瓶颈**：先看 GPU 利用率（<100% = 调度/CPU 瓶颈）、KV 占用、batch 大小；
调 `max_num_seqs`/`max_num_batched_tokens`、开 prefix cache、TP 扩卡、量化。

**21. vLLM 优势**：PagedAttention + 连续批处理 + 前缀缓存 + 多后端（CUDA/ROCm/TPU/NPU）
+ 生态（OpenAI 兼容、量化、结构化输出）。

---

## 五、DeepSeek 算子栈（22-40）

**22. MLA 省 57 倍**：MHA-128 = 128×128×2B = 32768B/token/layer；MLA = 512+64 个数
= 576×2 = 1152B（bf16）→ 56.9×；对 GQA-8 只有 3.6×（2048/576）。576 = 512 latent + 64 RoPE。
notes/12 开头、`deepseek_v2.py:455-530`（DeepseekV2Attention 定义；kv_a_proj_with_mqa :518-524 压到 512+64、kv_b_proj :526-530 展开）

**23. decoupled RoPE**：RoPE 是位置相关旋转矩阵，夹在 `c_KV @ W_UK` 中间无法吸收进 W_Q；
所以拆成「不带位置的 512 维压缩 + 带位置的 64 维单独算」，64 维所有头共享（MQA 形态）。
notes/12 §11-12

**24. 矩阵吸收**：`q·(c_KV@W_UK)^T = (q@W_UK^T)·c_KV^T` —— W_UK 吸收进 query。
展开形态（prefill，L 大、算力摊薄）vs 吸收形态（decode，L=1、省带宽优先）。notes/12 §14

**25. split-KV**：decode 并行度不在 batch 在 KV 长度；按 SM 切 KV 段，每段算 partial
(O_i, m_i, l_i)，combine 用 log-sum-exp：`m=max(m_i), O=Σ O_i·exp(m_i-m) / Σ l_i·exp(m_i-m)`。
`combine.cu:110-148`、notes/12 §5

**26. V4.1 vs V4 布局**：V4.1 每 token 数据后紧跟自己的 scale（528B = 512 fp8 + 16B ue8m0）；
V4 是「page 数据行在前、scale 行在后」（584B）。字节数没变 → 旧布局写新 kernel 不报错只误读。
`kv_cache_format.h:24,40`

**27. 融合 kernel 五件事**：Q RMSNorm → Q RoPE → Core Attn → O RoPE → O cast FP8；
省的是中间结果 HBM 往返（不是 FLOPs）。`fused_norm_rope_attn_rope_cast.py`

**28. split-KV 主 kernel**：3D 网格 `(num_m_block, h_k, num_sm_parts)`；REUSE_ROPE 把 Q 的
RoPE 64 维预取进寄存器 rQ8，sP1 别名 sQ 第 8 tile，省 8KB smem。`legacy/sm90/decode/dense/splitkv_mla.cuh:1365,990-996`

**29. top-k 索引→TMA 坐标**：索引 = `block_idx * block_size + offset`；warp7（索引转换，
现在 `kernel.cuh:638+`）用 `cur_idx / block_size`、`cur_idx % block_size` 拆出 block 和块内
偏移（`:687-689`），乘 `tma_coords_step_per_block`（= `stride_kv_block / TMA_K_STRIDE`）得
TMA 行坐标（`:716`）；无效索引（-1/超 topk_length）填 -1 防 NaN，2bit valid mask 归约。

**30. 并行度来源**：sm90 dense = split-KV 切 KV 长度（batch 1 时靠 split 喂满 SM）；
sm100 sparse = split-KV + top-k 稀疏（只算选中的 64 个 KV）。notes/12 §B6

**31. DeepSelect 流式 TopK**：维护阈值 T（第 k 大），流式扫块、只留 > T；T 单调不降；
随机块序避免降序输入退化（期望 `O((1+k/B2)(k+B+B2)log(N/B))`）。
`DeepSelect-deep-dive.md`、notes/13 §1

**32. distort**：IEEE 全序 → 无符号整数序：正数（符号 0）翻符号位 → [0x80,0xFF]；
负数（符号 1）全取反 → 越负越小；批量版 `distort_x2` 用 prmt/or。`bit_utils.cuh:53-90`

**33. hit_mask + eq_quota**：`set.gtu.s32.bf16x2`（2 元素比较，NaN 算 hit）+ `prmt`（取位）
+ `dp4a`（4 位打包）+ `mad`（拼 16bit）；append 用 `__ffs` + `mask&=mask-1` 只遍历 set bit。
eq_quota = 大于 pivot 全选、等于 pivot 按剩余配额选（防超 k）。`common_parts.cuh:1413-1428,482-504`

**34. DSA 第一段**：只对候选块算 QK^T（稀疏 logits），32 头 → ReLU → 加权 → 单值 bf16；
输出列 `(q_slot_base+q_slot_offset)*SPARSE_BLOCK_KV + token_in_kv_block` = DeepSelect 输入列。
`sm100_sparse_mqa_logits.cuh:617-632`

**35. DeepEP 双 warp**：notify（全 grid 归约每 rank/专家 token 数 + `gin.put_value` 通知对端）
+ dispatch（TMA load + top-k 去重 + slot 分配 + NVLink tma_store / RDMA gin.put）。
去重：同一 token 多个 top-k 命中同 rank 只算一次。`dispatch.cuh`（去重 :102-104、notify 归约 :113、
gin.put_value :155-175、dispatch slot 分配 :333-341，现 407 行）

**36. defer_epilogue**：dispatch 立即返回 EventOverlap；计算流不阻塞；`event.current_stream_wait()`
时才等通信 + 跑 copy epilogue；`previous_event` 做 ubatch 流水；PDL 尾首重叠。
`ep.py:623-636`、notes/15 §4

**37. grouped_layout 两语义**：contiguous `[M]` 每行专家 id（-1 padding）；psum
`[num_experts]` 累计终点。取 `grouped_layout[m_block*BLOCK_M]`（块首）就够 —— contiguous
保证块内同专家。`scheduler/gemm.cuh:167-195`

**38. DeepJIT cache key 5 部分**：extra_signature + 编译器版本（hash_base，`runtime.hpp:36,52-53`）
→ 编译器选项 → post hook → 代码（含 include 递归哈希）；磁盘缓存「临时目录 → 写
`.committed` → fsync → 原子 rename」。`runtime.hpp:92-98`、`disk.hpp:19-51`

**39. TileKernels 三文件**：`*_kernel.py`（算法 + `is_ascend()` 选后端）/ `*_cuda.py`（T.* 抽象）/
`*_asc.py`（S.* SIMD intrinsic）；给 DCU 加后端 = 改 is_ascend 分支 + intrinsic 映射 + 编译配置。
`topk_gate_{kernel,cuda,asc}.py`

**40. mHC Sinkhorn**：softmax 只归一行、列不受约束 → 能量在通道间漂移；Sinkhorn 反复
行/列归一化收敛到双随机矩阵（行和=列和=1），不放大不缩小能量。`tile_kernels/mhc/`

---

## 六、Ascend 与 CANN（41-46）

**41. CANN 算子结构**：host 侧 tiling（算核数/块数/尾块 + SetBlockDim）+ device 侧
AscendC kernel；TilingData 8 字段：totalElements/blockSize/perCoreElem/blockFactor/
tailBlockFactor/perCoreTailElem/tailCoreTailElem/usedCoreNums。
`engram_fused_weight_tiling_arch35.h:56-65`

**42. UB 预算 16B/元素**：x1/x2 双缓冲 bf16（2×2×2B）+ y 双缓冲 f32（2×4B）= 16B；
`blockSize=(ubSize-256)/16`。持久核头核/尾核循环次数不同（尾核分剩余元素）。
`engram_fused_weight_tiling_arch35.cpp:151-198`

**43. vllm-ascend 加载**：`entry_points` 的 `vllm.platform_plugins` → `register()`
返回 `"vllm_ascend.platform.NPUPlatform"`；`_ensure_global_patch()` 让全局 patch 走 plugin
入口（engine-core 子进程无 conftest）；`PrivateUse1` = torch 私有后端 dispatch key。
`__init__.py:72-75`、`platform.py:240`

**44. attention backend 查表**：按 `(use_mla, use_sparse, use_compress)` 三元组：
MLA→`mla_v1.AscendMLABackend`、普通→`attention_v1`、SFA→`sfa_v1`、DSA→`dsa_v1`；
FA3/FA/PCP/310P 各有前置校验。`platform.py:464-505`（映射表 :482-485）

**45. NPU MLA 四路**：FlashMLA（外部 wheel）/ QuantFlashMLA / A3 MLA sink / FIA；
group 内必须统一。「移植」= 定义稳定算子接口（同名 `fused_norm_rope_attn_rope_cast_*`）
+ 换后端实现，vLLM 侧调度零改动。`mla_v1.py:388-534`（四路选择 :488-492）、notes/21 §5

**46. TND/NTD 差异**：NPU 用 TND（token×heads×dim，varlen，`max_seqlen=-1`）输入、
NTD 输出；GPU 用 `[b,s,h,d]` + block_table 分页。`flashmla.py:300-311`（`layout_q="TND"`）、
`:327-351`（NTD 输出）

---

## 七、Mega MoE 与 MMA 底层（47-61）

**47. Mega MoE 融合**：EP 环形通信 + L1/L2 GEMM + 激活 + combine 一个 kernel；对称缓冲
12 视图（x/x_sf/topk_idx/topk_weights/L1 激活/SF/L2 激活/SF）。`mega_moe.hpp:306-425`

**48. 权重变换**：`_interleave_weights`（gate/up 按 8 行交错）+ `_transpose_sf_for_utccp`
（SF 转 UTCCP 序）；必做（kernel 直接消费）。`mega/__init__.py:120-303`

**49. L1 warmup 波**：防「L2 先拿任务但 L1 没发」死锁；最后 M 块是瓶颈（前面欠账在
warmup 补）；环形池容量 = warmup 后 live + 前沿增长 + 余量。`scheduler/mega_moe.cuh:20-90`

**50. L2KBlockDependency**：64-bit mask，`red_xor_rel` 翻转 L1 N 块的 bit；L2 的 K 块
自旋等自己那段 bit 全翻；parity（generation 奇偶）翻转 expected 免清零。
`scheduler/mega_moe.cuh:152-176`

**51. 五类 warp**：dispatch / TMA-A（激活）/ TMA-B（权重）/ MMA（utcmma）/ epilogue；
环形槽双计数 `l1_full_count`（到达）+ `l1_empty_count`（复用）。`sm100_fp8_fp4_mega_moe.cuh:700-952`

**52. L2 远程写回**：`src_metadata (rank, token, topk)` 指路 → `sym_buffer.map` 写对端
combine 缓冲；combine 段 top-k 归约 + shared ≤ 32。`sm100_fp8_fp4_mega_moe.cuh:1300-1370`

**53. 拉模式 + min-peeling**：rank 轮转按「最少 rank 剩余量」剥轮，`__fns` 找第 n 个活跃
rank；拉模式省 permute、天然负载均衡。`sm100_fp8_fp4_mega_moe.cuh:486-534`

**54. SymBuffer.map**：`offsets[dst_rank] + ptr` —— 所有 rank 布局相同（对称内存），
地址差翻译直接写对端。`layout/sym_buffer.cuh:20-38`

**55. grid_sync 标签位**：SM0 加 `kFinishSumTag-(kNumSMs-1)`、其他加 1，总和翻转最高位
= 全到齐；nvlink_barrier 的 counter 低 2 位编码 `(phase, sign)`，信号槽 +1/-1 到达目标，
免清零。`comm/barrier.cuh:35-94`

**56. SM90 swap A/B**：FP4 权重反量化进寄存器当 A（RS-WGMMA），FP8 权重共享内存当 A
（SS-WGMMA），token 当 B；`kTokensOnM` 特例（FP8 + BLOCK_M=128 不 swap）。
`sm90_fp8_fp4_mega_moe.cuh:200-226`

**57. GMMA 描述符**：start 14bit / LBO 14bit / SBO 14bit / base_offset 3bit / layout 2bit
（均右移 4）；K-major 时 K 上只有 1 个原子 → LBO=0；16B 时 LBO/SBO 互换。
`mma/sm90.cuh:231-316`

**58. tcgen05 `cta_group::2`**：2x1SM 集群共享 TMEM 累加器；scale 也住 TMEM（UTCCP 拷入），
MMA 按 SF id 读。`ptx/tcgen05.cuh:67-86`

**59. TMEM 几何**：128 DP × 512 COL × 32bit（256KB）；`tcgen05.alloc` 按 32 列片；
`m_dim_=M>>4`（5bit）、`n_dim_=N>>3`（6bit）；SF id 从 TMEM 地址高 2 位。
`tmem_allocator_sm100.hpp:45-53`

**60. 16dp 两次调用**：TMEM 地址 = 列号（高 16）\| DP 偏移（低 16），DP=1<<16；
16 lane 偏移 = `0x00100000`；两次调用凑 32 lane。`copy_sm100.hpp:618-636`

**61. 三架构 MMA**：WGMMA（Hopper 64×N×32，寄存器累加）→ tcgen05（数据中心 Blackwell，
TMEM + 2x1SM）→ mma.sync（消费级 Blackwell 16×8，寄存器 + scale_vec）；DeepGEMM 用模板
+ arch_major 分派统一。`mma/sm{90,100,120}.cuh`

---

## 八、SGLang（62-67）

**62. RadixCache vs vLLM prefix cache**：基数树（变长段共享、任意前缀长度命中）vs
固定块哈希（16-token 边界 + ref_cnt）；SGLang 命中段中间会**分裂节点**。
`radix_cache.py:361-765` / notes/37 §2 + 41 §2

**63. match_prefix + _split_node**：贪心下钻（`child.key.match`），整段命中吞掉、
段中命中 `_split_node` 一分为二（共享段继承 priority + lock_ref + hash 切片）。
`radix_cache.py:450-513, 741-790`

**64. 调度准入 + lock_node**：`match_kv_cache` 把 `prefix_len/last_node` 写进 req；
`add_one_req` 用 **total_tokens + state_slots 双预算**；`_lock_node` 准入期间临时锁
命中节点防驱逐。`scheduler_components/prefill_admission.py:1131-1145, 1291-1312` / notes/38

**65. in-batch prefix caching**：一批里共享前缀的请求只跑一个（leader），其余
`temporary_deprioritized` 下轮跑 —— 用**临时树** `_in_batch_prefix_tree` 记录本批
已计划前缀（真实树是历史缓存，不能预知本批）。`planner.py:420-465`

**66. checkpoint vs insert + token 级页池**：未 finish → `checkpoint`（中途发布，
chunked prefill 每块发布）；`TokenToKVPoolAllocator` `page_size=1`（token 级，任意
前缀粒度共享需要；vLLM 16-token block 是块级）。`common.py:286-301` + `allocator/token.py:28-75`

**67. release + evict**：`claim_kv_row`（流式会话保留行）vs 普通（checkpoint 入树 →
free_kv_row 从 `cache_protected_len` 起 → unlock）；驱逐只碰**叶子 + lock_ref=0**，
准入前 `evict_to_free_tokens` 不够才 retract。`common.py:443-520` / notes/40

**68. SGLang × DeepGEMM**：`DeepGemmRunnerCore.run()` 四路分派（contiguous/masked ×
bf16/fp8）；`scale_recipes`（scale 布局）+ `tma_align_input_scale`（TMA 对齐）；
**SwiGLU+量化在 gateup 与 down 两次 GEMM 之间**（SGLang 侧做，非 DeepGEMM 融合
epilogue）。`moe_runner/deep_gemm.py:435-660` / notes/42

**69. SM120 路径**：SM120 的 contiguous GEMM 只吃 standard-layout（不用 swizzle，
masked-standard 在 DSV4 失效 `D//8=64<256`）；`_eligible` 四条件 = SM120 + token≥1024
+ 非 bf16 + 非 EP；`ep_scatter` 连续散开 + `ep_gather` 收回替代 swizzle/masked。
`deep_gemm_sm120.py:34-140` / notes/43

**70. MoE 架构哲学**：vLLM = **MoeRunner+MoEKernel 框架**（monolithic 融合/modular
分步，EP/PCP 在 MoE 层内 `_maybe_dispatch/combine`）；SGLang = **后端矩阵 + dispatcher
分工**（通信在 dispatcher、计算在 runner，各后端声明能力 + 降级链）。
`moe_runner.py:844-990` vs `moe_runner/` / notes/44

---

## 九、跨框架与 llama.cpp（71-74）

**71. llama.cpp / GGML 架构**：不写 kernel 写**计算图** —— `ggml_tensor`（type/buffer/
ne/nb/op/src）+ `ggml_op` 组成 DAG；**量化类型是 tensor 的 type**（q4_0 直接存内存）；
backend 抽象让同一张图跑 CPU/CUDA/Metal。`ggml.h:521-541` / notes/46

**72. q4_0 量化块**：每 32 权重 = 1 fp16 scale（d）+ 16 字节 nibble = 18B/32 = **4.5
bit/权重**；反量化 `dequantize_row_q4_0`。与 DeepSeek FP8 block scale 同源（块内
共享 scale），但粒度更细（32 vs 128）、位宽更低（4 vs 8）。
`ggml-common.h:213-217` / notes/46 §2

**73. GGUF 格式**：4 段 = magic+version → n_tensors/n_kv → kv 元数据 → tensor_info →
对齐权重 data；`gguf_context` 存 version/kv/info/alignment/offset/size，tensor_info
内嵌 ggml_tensor（运行时同构）+ 对齐 offset。`gguf.cpp:219-230,447-540` / notes/47

**74. 三框架 KV cache**：llama.cpp **预分配**（n_ctx×层，cell+slot_info）→ vLLM
**按需分块**（16-token block + block table + ref_cnt）→ SGLang **token 级池 + 基数树**
（任意前缀命中 + 叶子驱逐）；共享粒度从粗到细，复杂度随场景上升 —— **KV 设计是场景
的函数**。notes/48

**75. llama_batch 7 字段**：n_tokens / token / embd / **pos**（显式位置）/ n_seq_id /
**seq_id**（多序列支持）/ logits（哪些 token 要输出）—— 批的组成和跨序列共享由
**用户**决定，无调度器。`llama.h:276-284` / notes/50 §2

**76. 三框架批组织**：vLLM **无相位**（num_computed_tokens 追平）/ SGLang **forward_mode**
（extend/decode 合并）/ llama.cpp **ubatch 切块**（固定图跑任意 token 数）；llama.cpp
是库（批手动）、vLLM/SGLang 是服务（批自动）。`scheduler.py:716` vs `:5015` vs
`llama-context.h:161` / notes/50

**77. vLLM FP8 scale 粒度**：per-tensor（`weight_block_size=None`）或 block 128×128；
激活 `static`/`dynamic`，**block-scale 只支持 dynamic**（静态 scale 覆盖不了每块
动态范围，`fp8.py:125-128`）。`quantization/fp8.py:86,119-131` / notes/51 §2

**78. 三框架量化坐标**：vLLM FP8（8-bit，per-tensor/block 128，动态激活）→ SGLang
MXFP8（微缩放，scale 进元数据，recipe 驱动）→ llama.cpp q4_0（**4-bit，每 32 元素
fp16 scale，只量化权重**）；4-bit 为「跑得起来」的内存优先，FP8/MXFP8 为「跑得快且
准」的平衡。`fp8.py` vs `deep_gemm.py:370` vs `ggml-common.h:213-217` / notes/51

**79. lmdeploy 双引擎**：TurboMind（C++ 高性能：weight 转换/KV/attention kernel）+
PyTorch（灵活调试、新模型落地快，paging 层完整）；同一模型两引擎可选。
`turbomind.py:107,572` / notes/52 §1

**80. BlockTrie**：**块级基数树**（节点 = 固定 block_size 个 token）—— vLLM（块哈希）
和 SGLang（token 级变长段）之间的中间档：**树的共享能力 + 固定块的 CUDA graph
可预测性**；adapter 分区根 + KVBlockLifecycle（引用计数 + 叶子驱逐）。
`paging/block_trie/trie.py:128-261` / notes/52

**81. TRT-LLM attention 后端**：`get_attention_backend(名字)` 按字符串分派
VANILLA/TRTLLM/FLASHINFER，每后端有 dense/sparse 变体；**延迟导入**防循环依赖；
`Attention` 类组合后端（RoPE fusion/output gate 是后端能力开关）。
`backends/utils.py:37-64` + `attention.py:538,799,808` / notes/69

**82. 五框架引擎外壳**：vLLM=EngineCore.step（同步循环）→ SGLang=事件循环+forward_mode
→ llama.cpp=无（用户组 batch）→ lmdeploy=TurboMind/PyTorch 双引擎 → TRT-LLM=
**GenerationExecutor(ABC) + submit/await（异步生成器）**；旧 executor 路径已成 compat shim。
`engine_client/executor.py:80-114` / notes/69 §3

**83. 前缀缓存谱系**：预分配池（llama.cpp，连续段）→ 块哈希（vLLM，16-token 块）→
块树（lmdeploy，block_size 块）→ token 树（SGLang，任意前缀）；粒度越细共享越多、
调度越复杂。notes/70 §2.1

**84. 面试选型答法**：三维度 = 前缀缓存谱系（共享粒度）+ 调度形态（自动/手动）+
量化坐标（位宽×目标）；核心句「**没有最优框架，只有最匹配场景**」。
notes/70 §3

**85. 投机解码**：draft 猜 k 个 → target 一次验证 k+1 → **拒绝采样**保证分布与 target
一致（无损）；接受率越高加速越大（2-3× 常见）。`notes/71 §1`

**86. DSpark 机制**：`block_size=7`（一次猜 7 个）+ `num_anchors=512`（并行预测，
非自回归 7 步）；`target_layer_ids` 复用 target 中间层隐藏态（省重新编码）；
Markov/confidence head 提升接受率。`config/dspark/dspark_qwen3_4b.py:10-29` / notes/71 §3

**87. DeepInfer 异步调度**：DeferredRelease（collect 攒资源 → 下次 pre_sampler_sync
release，与 GPU 计算 overlap）+ ZOS（调度处理**上一步**输出的 token，一步 pipeline）；
MetadataZOS.remap = 当前批←上一步批匹配。`llm_engine.py:71-102,855-935` / notes/73

**88. YoCo 截断**：SWA 只看窗口内 → 长 prefix 大部分白算；只重放
`KEEP_TOKENS`（window + 回退余量，默认 140）；约束 `KEEP_TOKENS ≥ window_size +
MAX_BACKTRACKING_TOKENS`。`model_runner.py:113-124` / notes/74

**89. batch-invariant**：float 归约不满足结合律 → 批组成变 → 归约顺序变 → 结果微差；
`DEEPINFER_BATCH_INVARIANT` 切 DeepGEMM/TileKernels 确定性算法，代价 = 关
v41f_wv_o_proj/v41f_qkv_lora（依赖 num_sms 分派）。`runtime_config.py:58-65` / notes/75

**90. DeepInfer 定位**：生产级推理框架 = FlashMLA/DeepGEMM/DeepEP/TileKernels/DeepSelect +
DSpark 投机 + 异步调度 + SWA replay + batch-invariant 的组装；「从算子到系统」最后一跳。
notes/72 §2

**91. vLLM spec_decode**：`DraftModelSpeculator`（propose：draft 猜 N token，
复用 target attn metadata，hidden_size 可不同）+ `RejectionSampler`（拒绝采样
`min(1,p_t/p_d)` 保分布，早停 `c_i=p_i/p_{i-1}`）。
`speculator.py:151` + `rejection_sampler.py:152` / notes/78

**92. 训练/推理分工**：DeepSpec 训练 draft（DSpark/DFlash/Eagle3 checkpoint）→
vLLM `speculative_config` 加载 + propose/verify；draft 是「小模型猜大模型」，
hidden 尺寸独立。notes/71 + notes/78 §4

**93. mlx-lm KVCache**：MLX 统一内存（无 host↔device 拷贝）→ 无需分页；
`KVCache.update_and_fetch` 预分配 + offset 追加（step=256 扩块，保留已写）；
`keys_and_values` 返回 [:offset]。`cache.py:339-400` / notes/79

**94. 内存模型决定设计**：CUDA 系复杂度源于「显存稀缺 + 多卡共享」（分页/树/池/
驱逐）；mlx-lm 统一内存单机 → 预分配 + offset 就够 + 量化 KV（QuantizedKVCache
64 组 4-8bit）省内存。notes/79 §4

**95. mlc-llm Engine + Action**：TVM 编译系（模型编译成优化 kernels）；
`Engine.Create(配置JSON+设备+回调)`；`EngineActionObj.Step(estate)` 把「每步做什么」
对象化（prefill/decode/draft/jumpforward 各一动作类）。`engine.h:55` + `action.h:32` / notes/80

**96. 四种引擎内核**：函数化（vLLM step）/ 事件（SGLang forward_mode）/ 动作对象
（mlc-llm EngineAction）/ 异步（TRT-LLM submit/await）；同构的引擎循环、四种表达哲学。
notes/80 §4

**97. TGI RadixTrie**：Rust v3 后端的 radix 前缀缓存（注释明说源自 SGLang），但
**block 对齐**（block_size）+ 叶子按 recency 驱逐（`leaves: BTreeSet<(u64,NodeId)>`）；
`find` 返回 NodeId 做 refcount++。`radix.rs:217-280` / notes/81

**98. 八框架执行模型**：vLLM/SGLang=运行时解释 → llama.cpp=图执行 → TRT-LLM=编译
engine → mlx-lm=统一内存 → mlc-llm=TVM 编译 → **TGI=Rust 服务 + 多后端**。
notes/70 §1 + notes/81

**99. sgl-kernel-npu**：SGLang 的 Ascend CANN 算子库（csrc/ 几十个算子）——
`hardware_backend/npu/dsv4_*.py` 按需 import 黑盒（rms_norm/inplace_partial_rotary_mul/
mhc_pre_dpskv4）；dsv4 系列 = DeepSeek V4 的 NPU 专用。`dsv4_memory_pool.py:23-28` / notes/85

**100. Ascend 三层分工**：平台适配（vllm-ascend/mxllm）+ 算子（ops-transformer/
sgl-kernel-npu）+ 框架（SGLang/vLLM）；sgl-kernel-npu 服务 SGLang、vllm-ascend 服务
vLLM —— 框架不同、组合相同。notes/85 §3

**101. DeepEP-Ascend**：DeepEP 的昇腾移植（API 对齐），内核用 HCOMM/UBMEM/URMA +
DeepJIT 运行时编译；ep 内核 = dispatch/combine/prefetch_weights/reduce_grads。
`csrc/kernels/ep/` / notes/87

**102. 移植范式**：API 不变、原语全换（CUDA→Ascend C、NVLink→HCOMM、手写→DeepJIT）；
上层零改动、底层全重写 —— 算子库跨硬件移植的范式。notes/87 §3-4

**103. SGLang-Omni 多阶段解码**：omni/语音/TTS 的 serving runtime，生成拆到**异构
阶段**（ASR→LLM→TTS，计算模式/依赖/资源不同）；runtime 管拓扑/生命周期/传输/集成层/
OpenAI 接口。notes/88 §1-2

**104. Omni vs SGLang**：Omni 编排多模型协作、SGLang 执行单模型；支持 TTS/音乐/语音
指令/全双工/端侧 MLX；统一 `/v1/audio/*`。notes/88 §2-3

**105. deepseek-recipe**：请求/响应格式转换层 —— 多格式（Messages/Chat Completions/
Responses）→ **统一 Conversation** → 渲染 prompt → tokenize → 输出转回；调用方负责
推理/工具/HTTP。`core/src/conversation.rs` / notes/89

**106. 接口层两职责**：格式翻译（recipe）vs 端点编排（Omni）；vLLM api_server 直接
暴露 OpenAI 格式，recipe 让后端「只懂一种格式」也能服务多种 API。notes/89 §3

**107. sgl-kernel-xpu**：SGLang 的 Intel XPU 官方 kernel 库；按 **Xe20/Xe35** 分架构
编译（FMHA decode/prefill、GroupGEMM MXFP4/W4A16/W8A16、LoRA、Hadamard）；
`hardware_backend/xpu` 用 scratchpad patch 兼容。notes/90

**108. 三硬件 kernel 矩阵**：NVIDIA=sgl-kernel(CUDA/SM90-100) / Ascend=sgl-kernel-npu
(Ascend C) / Intel=sgl-kernel-xpu(SYCL/Xe20-35) —— 框架不变、kernel 全换（同 notes/87 范式）。
notes/90 §4

---

## 附图索引（108 题 → 30 图）

> 复述每题前先看对应图建立直觉；图在 `notes/35-diagrams.md` / `slides/diagrams/index.html`。

| Q1→图17 · Q2→图2+17 · Q3→图13 · Q4→图17 · Q5→图17+21 · Q6→图13 · Q7→图13 · Q8→图17 · Q9→图18+14 · Q10→图14 |
| Q11→图21 · Q12→图9+14+19 · Q13→图14 · Q14→图9+19 · Q15→图30+7 · Q16→图30 · Q17→图7 · Q18→图7 · Q19→图28 · Q20→图28 |
| Q21→图28 · Q22→图1+12 · Q23→图1 · Q24→图1 · Q25→图2 · Q26→图12 · Q27→图2+22 · Q28→图2 · Q29→图3 · Q30→图3+2 |
| Q31→图8 · Q32→图8 · Q33→图8 · Q34→图3 · Q35→图9+19 · Q36→图19 · Q37→图23 · Q38→图24 · Q39→图11+20 · Q40→图11 |
| Q41→图20 · Q42→图20 · Q43→图7 · Q44→图7+26 · Q45→图26 · Q46→图26 · Q47→图4+25 · Q48→图4 · Q49→图25 · Q50→图25 |
| Q51→图25+4 · Q52→图4 · Q53→图9 · Q54→图4 · Q55→图15+16 · Q56→图6 · Q57→图10 · Q58→图5 · Q59→图5 · Q60→图5 |
| Q61→图6 · Q62→图27 · Q63→图27 · Q64→图29 · Q65→图29 · Q66→图29 · Q67→图29 · Q68→图23 · Q69→图6+23 · Q70→图28 |
| Q71→图28+6 · Q72→图6 · Q73→图28 · Q74→图13+27+12 |
| Q75→图17+29 · Q76→图17+29+21 |
| Q77→图12 · Q78→图12+6 |
| Q79→图28 · Q80→图27+13 |
| Q81→图28 · Q82→图31 |
| Q83→图31+27+13 · Q84→图31 |
| Q85→图2 · Q86→图28 |
| Q87→图17 · Q88→图13 · Q89→图23+2 · Q90→图28 |
| Q91→图2 · Q92→图28 |
| Q93→图13 · Q94→图31 |
| Q95→图31 · Q96→图31 |
| Q97→图27+31 · Q98→图31 |
| Q99→图7 · Q100→图28 |
| Q101→图9+24 · Q102→图24 |
| Q103→图28+34 · Q104→图28 |
| Q105→图1 · Q106→图1+28 |
| Q107→图31+43 · Q108→图31 |


## 行号核验记录（第 101-102 轮）

> **第 101 轮**：Q62-80 的 19 处行号全部回源码验证一致。
> **第 102 轮**：Q1-61 的 41 处行号全部回源码验证一致
> （core.py:713 step、kv_cache_utils.py:166 KVCacheBlock、scheduler.py:716/:1853、
> deepseek_v2.py:455 MLA、combine.cu:110、kv_cache_format.h:24、
> tmem_allocator_sm100.hpp:45、copy_sm100.hpp:618 SM100_TMEM_LOAD 等）。
> 引用语义全部正确（行号处的类/函数与描述一致）。

## 使用建议

1. **先自己讲**（1 分钟），再对照本卡；漏 2 个以上要点 = 该题重读源码
2. 每题讲完，把「一句话回答 + 卡点」写进 [07-interview-prep.md](07-interview-prep.md) 复述记录区
3. 状态推进：`未学` → `已学(能讲1分钟)` → `已学(能讲2分钟)` → `实战过`
4. 47-61 是区分度最高的部分；62-100（SGLang/跨框架/Ascend 内核/投机解码/DeepInfer）是「多框架视野+系统」的加分项
