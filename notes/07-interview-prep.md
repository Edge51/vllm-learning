# Phase 7: 面试准备与实战

> 🗣 费曼复述区 — 学完后用自己的话写下来。
>
> 用途：把"不知道考什么"的焦虑变成"有限的问题清单"。**覆盖清单 = 过完**。

## 使用方式

- 每题标注状态：`未学` → `已学(能讲1分钟)` → `已学(能讲2分钟)` → `实战过`
- 状态更新在复述通过后进行（铁律：没复述 = 没学）
- 每题关联到学习地图区域，方便回查

---

> 🖼 配图：[图 28](35-diagrams.md)（学习项目全景）

## 自测进度总表（2026-12-19 版）

> **90 题**全部有对应学习材料（笔记 + 源码位置 + 配图指引）。**状态 = 你亲自复述通过后才改**。
> 复述记录写在文末「复述记录区」，用模板。

| 区间 | 题号 | 材料 | 待复述 |
|---|---|---|---|
| 一、vLLM 核心 | 1-8 | notes/00-04 + 学习地图 P0-P3 | ⬜⬜⬜⬜⬜⬜⬜⬜ |
| 二、分布式 | 9-14 | notes/05 | ⬜⬜⬜⬜⬜⬜ |
| 三、function call / ascend | 15-18 | notes/04 + 19-20 | ⬜⬜⬜⬜ |
| 四、进阶开放 | 19-21 | 全图综合 | ⬜⬜⬜ |
| 五、DeepSeek 算子栈 | 22-40 | notes/12-18, 22-32 | ⬜×19 |
| 六、Ascend 与 CANN | 41-46 | notes/19-21 | ⬜⬜⬜⬜⬜⬜ |
| 七、Mega MoE 与 MMA | 47-61 | notes/22-32 | ⬜×15 |
| 八、SGLang | 62-70 | notes/37-44 | ⬜×9 |
| 九、跨框架与 llama.cpp | 71-78 | notes/46-51 | ⬜×8 |
| 十、lmdeploy | 79-80 | notes/52 | ⬜⬜ |
| 十一、TensorRT-LLM | 81-82 | notes/69 | ⬜⬜ |
| 十二、框架收口 | 83-84 | notes/70 | ⬜⬜ |
| 十三、投机解码 | 85-86 | notes/71 | ⬜⬜ |
| 十四、DeepInfer 生产框架 | 87-90 | notes/72-75 | ⬜×4 |
| 十五、投机解码实现 | 91-92 | notes/71+78 | ⬜⬜ |
| 十六、mlx-lm | 93-94 | notes/79 | ⬜⬜ |
| 十七、mlc-llm | 95-96 | notes/80 | ⬜⬜ |
| 十八、TGI | 97-98 | notes/81 | ⬜⬜ |
| 十九、Ascend 内核 | 99-100 | notes/85 | ⬜⬜ |
| 二十、Ascend 通信 | 101-102 | notes/87 | ⬜⬜ |
| 二十一、多模态 serving | 103-104 | notes/88 | ⬜⬜ |
| 二十二、接口层 | 105-106 | notes/89 | ⬜⬜ |
| 二十三、XPU kernel | 107-108 | notes/90 | ⬜⬜ |
| **合计** | 1-108 | 70 份笔记 + 速测卡 notes/33 | **108 题待复述** |

**建议顺序**（按材料依赖）：
1. 先 1-8（vLLM 主线，最熟）→ 9-14（分布式）→ 15-18（工作相关）
2. 再 22-30（FlashMLA/DSA/DeepSelect）→ 31-40（MoE/工程底座）→ 41-46（Ascend）
3. 47-61（Mega MoE + MMA 底层）—— 最深，也最加分
7. 62-100（SGLang/跨框架/投机解码/DeepInfer/Ascend）穿插在框架对照时看
4. 19-21（开放题）穿插，作为综合检验
5. **每题复述后对照 `notes/33-interview-flashcards.md`（Answer Key）检查漏点**
6. **节奏参考 [`notes/34-rehearsal-plan.md`](34-rehearsal-plan.md)（15 天 × 90 题冲刺计划）**

> 🎤 **全真演练**：面试前 1-2 天用 [53-mock-interview.md](53-mock-interview.md)（3 轮 × 5 题 + 评分卡）。

### 双维度导航（按难度 / 按岗位方向选子集）

**按难度分级**（同一水平内由浅入深）：

| 难度 | 题号 | 说明 |
|---|---|---|
| 🟢 基础 | 1-8, 15-21 | vLLM 主线 + 工作相关 + 开放题（最熟，先建立手感） |
| 🟡 进阶 | 9-14, 31-40, 62-67, 79-86 | 分布式 + DeepSeek 工程底座 + SGLang + lmdeploy/TRT-LLM/投机解码 |
| 🔴 硬核 | 22-30, 41-51, 56-61, 68-78, 87-90 | FlashMLA/DSA/CANN/Mega MoE/MMA/跨框架/DeepInfer（区分度最高） |
| ⚫ 最深 | 52-55 | Mega MoE kernel/通信（项目最深处） |

**按岗位方向**（按面试目标筛选）：

| 岗位方向 | 优先题号 | 理由 |
|---|---|---|
| vLLM serving / 推理引擎 | 1-14, 19-21, 62-67, 87 | 调度/内存/分布式/SGLang/异步调度是核心 |
| DeepSeek 算子 | 22-40, 47-61 | FlashMLA/DSA/MoE/MMA 底层 |
| NPU / Ascend | 15-18, 41-46, 68-69 | function call + CANN + NPU MLA |
| 多框架视野 | 44, 48, 50, 51, 62-90 | 跨框架对照 + 五框架 + 投机解码 + DeepInfer（差异化优势） |
| 生产系统 | 73-75, 87-90 | DeepInfer 异步调度/SWA/batch-invariant（系统视角加分项） |
| 全栈综合 | 1-21 + 90 | 主线 + 开放题 + DeepInfer 定位（综合检验） |

---

## 一、vLLM 核心机制（面试必问区 ⭐）

| # | 问题 | 地图区域 | 状态 |
|---|------|---------|------|
| 1 | vLLM 处理一次请求的完整链路是什么？ | P0 请求流 | 已学（待复述） |
| 2 | Prefill 和 decode 的计算差异？为什么 decode 需要 KV cache？ | P1 推理基础 | 已学（待复述） |
| 3 | PagedAttention 解决什么问题？block table 怎么工作？ | P2 内存管理 | 已学（待复述） |
| 4 | 什么是连续批处理（continuous batching）？和传统 batching 区别？ | P3 调度 | 已学（待复述） |
| 5 | vLLM 怎么调度请求的？schedule 策略有哪几种？ | P3 调度 | 已学（待复述） |
| 6 | KV cache 满了怎么办？swap / recompute 策略？ | P3 调度 | 已学（待复述） |
| 7 | 什么是 prefix caching？怎么复用的？ | P3 调度 | 已学（待复述） |
| 8 | EngineCore 主循环 step() 做了什么？ | P0 请求流 | 已学（待复述） |

## 二、分布式推理（P5）

| # | 问题 | 地图区域 | 状态 |
|---|------|---------|------|
| 9 | Tensor parallel 怎么切分模型？ColumnParallel vs RowParallel？ | P5 分布式 | 已学（待复述） |
| 10 | vLLM 的 5D 并行拓扑是什么？组之间怎么通信？ | P5 分布式 | 已学（待复述） |
| 11 | Pipeline parallel 怎么分层的？stage 之间传什么？ | P5 分布式 | 已学（待复述） |
| 12 | Expert parallel 怎么做 all-to-all？ | P5 分布式 | 已学（待复述） |
| 13 | 多卡是怎么启动的？collective_rpc 机制？ | P5 分布式 | 已学（待复述） |
| 14 | Disaggregated prefill/decode 是什么？KV cache 怎么跨实例传？ | P5 分布式 | 已学（待复述） |

## 三、工作相关（🔧 function call / ascend）

| # | 问题 | 地图区域 | 状态 |
|---|------|---------|------|
| 15 | vLLM 怎么支持工具调用/function call 的？ | P4 function call | 已学（待复述） |
| 16 | guided decoding 的原理？ | P4 function call | 已学（待复述） |
| 17 | Ascend 适配的架构是什么？platform 层做什么？ | P6 ascend | 未学 |
| 18 | vllm-ascend 和 vllm 的关系？怎么注册新后端？ | P6 ascend | 未学 |

## 四、进阶/开放性（加分区）

| # | 问题 | 地图区域 | 状态 |
|---|------|---------|------|
| 19 | 怎么给 vLLM 加一个新模型支持？要改哪些地方？ | 全图 | 未学 |
| 20 | 如果 QPS 暴涨，瓶颈在哪？怎么优化？ | 全图 | 未学 |
| 21 | vLLM 相比其他 serving 框架（TGI/SGLang）的核心优势？ | 全图 | 未学 |

## 五、DeepSeek 算子栈（P8，2026-12 新增 ⭐）

> 问题从 notes/12-18 的费曼检查点提炼。每题都标了源码位置，**复述时对着源码核验**。

| # | 问题 | 源码位置 | 状态 |
|---|------|---------|------|
| 22 | MLA 为什么能省 57 倍 KV？对 GQA-8 是几倍？576 这个数怎么来的？ | `deepseek_v2.py` / notes/12 开头 | 未学 |
| 23 | 为什么 RoPE 必须从 MLA 的压缩路径里拆出来（decoupled RoPE）？ | notes/12 §11-12（deck） | 未学 |
| 24 | 矩阵吸收是什么？prefill 和 decode 各用哪种形态？为什么？ | notes/12（deck §14） | 未学 |
| 25 | decode 为什么必须 split-KV？并行度从哪来？combine 用什么公式合并？ | `combine.cu:110-148` / notes/12 §5 | 未学 |
| 26 | V4.1 的 KV cache 布局（528B fp8 / 288B fp4）和 V4 差在哪？为什么写错不报错？ | `kv_cache_format.h:24,40` / notes/12 §6 | 未学 |
| 27 | FlashMLA 融合 kernel 是哪五件事？省了什么、没省什么？ | `fused_norm_rope_attn_rope_cast.py` / notes/12 §7 | 未学 |
| 28 | split-KV 主 kernel 的 3D 网格是什么？REUSE_ROPE 省了什么？ | `legacy/sm90/decode/dense/splitkv_mla.cuh:1365,990-996` / notes/12 §A | 未学 |
| 29 | 稀疏 decode 里 top-k 索引怎么变成 TMA 坐标？valid mask 怎么用？ | `kernel.cuh:570-584` / notes/12 §B | 未学 |
| 30 | sm90 dense 和 sm100 sparse 的并行度来源分别是什么？ | notes/12 §B6 对照表 | 未学 |
| 31 | DeepSelect 为什么能流式做 TopK？阈值为什么单调？随机块序解决什么？ | `DeepSelect-deep-dive.md` / notes/13 §1 | 未学 |
| 32 | `distort` 怎么把 IEEE 浮点序变成无符号整数序？ | `bit_utils.cuh:53-90` / notes/13 §4 | 未学 |
| 33 | 16 个元素怎么用 4 条 PTX 变成 hit_mask？`eq_quota` 解决什么问题？ | `common_parts.cuh:1413-1428,482-504` / notes/13 §4-5 | 未学 |
| 34 | DSA 第一段为什么只对候选块算 QK^T？输出布局怎么让 DeepSelect 零搬运消费？ | `sm100_sparse_mqa_logits.cuh:617-632` / notes/14 | 未学 |
| 35 | DeepEP dispatch 为什么分 notify / dispatch 两种 warp？去重为什么必要？ | `dispatch.cuh:78-232` / notes/15 §3 | 未学 |
| 36 | `defer_epilogue` + `EventOverlap` 怎么实现「计算不等通信」？ | `ep.py:623-636` / notes/15 §4 | 未学 |
| 37 | grouped GEMM 的 `grouped_layout` 两种语义是什么？为什么取块首专家 id 就够？ | `scheduler/gemm.cuh:167-195` / notes/16 §3 | 未学 |
| 38 | DeepJIT 的 cache key 有哪 5 部分？磁盘缓存怎么保证并发安全？ | `runtime.hpp:97-103` / `disk.hpp:47-74` / notes/17 | 未学 |
| 39 | TileKernels 三文件结构各管什么？给 DCU 加后端要改哪些？ | `topk_gate_{kernel,cuda,asc}.py` / notes/18 | 未学 |
| 40 | mHC 为什么用 Sinkhorn 而不是 softmax？ | `tile_kernels/mhc/` / notes/18 §3 | 未学 |

## 六、Ascend 与 CANN（P6，2026-12 新增 🔧）

| # | 问题 | 源码位置 | 状态 |
|---|------|---------|------|
| 41 | CANN 算子的 host/device 两侧各做什么？TilingData 的 8 字段是什么？ | `engram_fused_weight_tiling_arch35.h:56-65` / notes/19 | 未学 |
| 42 | `UB_BYTES_PER_ELEMENT=16` 怎么推出来的？持久核头尾循环为什么不同？ | `engram_fused_weight_tiling_arch35.cpp:151-198` / notes/19 | 未学 |
| 43 | vllm-ascend 怎么被 vLLM 加载？`register()` 返回什么？`PrivateUse1` 是什么？ | `__init__.py:72-75` / `platform.py:240` / notes/20 | 未学 |
| 44 | attention backend 按什么查表？四种组合各对应什么？ | `platform.py:492-542` / notes/20 §2.3 | 未学 |
| 45 | NPU MLA decode 的四条路是什么？「移植 FlashMLA」移植了什么、没移植什么？ | `mla_v1.py:534-567` / notes/21 §5 | 未学 |
| 46 | NPU FlashMLA 的 TND/NTD 布局和 GPU 版差在哪？ | `flashmla.py:339-358` / notes/21 §5 | 未学 |

## 七、Mega MoE 与 MMA 底层（2026-12 新增，🔴 硬核）

> 这是整个项目最深的纵深：从「一个 Python 调用」追到「PTX 指令的每个 bit」。
> 面试里能讲清这组题，算子岗基本稳了。

| # | 问题 | 源码位置 | 状态 |
|---|------|---------|------|
| 47 | Mega MoE 把哪些步骤融进一个 kernel？对称缓冲的 12 个视图是什么？ | `csrc/apis/mega_moe.hpp:306-425` / notes/22 | 未学 |
| 48 | `transform_weights_for_mega_moe` 必做哪些变换？interleave 和 UTCCP 转置各解决什么？ | `mega/__init__.py:120-303` / notes/22 §2 | 未学 |
| 49 | Mega MoE 调度器为什么要 L1 warmup 波？环形池容量上界怎么推？ | `scheduler/mega_moe.cuh:20-90` / notes/23 | 未学 |
| 50 | `L2KBlockDependency` 的 64-bit mask 怎么追踪 L1→L2？parity 为什么免清零？ | `scheduler/mega_moe.cuh:152-176` / notes/23 §2 | 未学 |
| 51 | Mega MoE kernel 的五类 warp 各做什么？环形槽双计数怎么管复用？ | `sm100_fp8_fp4_mega_moe.cuh:700-952` / notes/24 | 未学 |
| 52 | L2 epilogue 怎么把结果送回原 rank？`src_metadata` 三元组是什么？ | `sm100_fp8_fp4_mega_moe.cuh:1300-1370` / notes/24 §6 | 未学 |
| 53 | dispatch 为什么用「拉」而不是「推」？min-peeling rank 轮转怎么保证公平？ | `sm100_fp8_fp4_mega_moe.cuh:486-534` / notes/25 §4 | 未学 |
| 54 | `SymBuffer.map(ptr, dst_rank)` 为什么是「指针 + 地址差」？对称性从哪来？ | `layout/sym_buffer.cuh:20-38` / notes/26 | 未学 |
| 55 | `grid_sync` 的标签位怎么用？`nvlink_barrier` 的相位编码为什么免清零？ | `comm/barrier.cuh:35-94` / notes/26 | 未学 |
| 56 | SM90 的 Mega MoE 为什么要 swap A/B？RS 和 SS-WGMMA 各什么时候用？ | `sm90_fp8_fp4_mega_moe.cuh:200-226` / notes/27 | 未学 |
| 57 | GMMA 描述符的 5 个字段各是什么？K-major 为什么 LBO=0？16B 为什么互换？ | `mma/sm90.cuh:231-316` / notes/28 | 未学 |
| 58 | `tcgen05.mma.cta_group::2` 的 `::2` 是什么？为什么 scale 住 TMEM？ | `ptx/tcgen05.cuh:67-86` / notes/29 | 未学 |
| 59 | TMEM 的几何是什么？`InstrDescriptorBlockScaled` 的 m_dim/n_dim 为什么移位？ | `tmem_allocator_sm100.hpp:45-53` / notes/30 | 未学 |
| 60 | `tcgen05.ld` 的 16dp256b1x 为什么要两次调用？`\|0x00100000` 是什么？ | `copy_sm100.hpp:618-636` / notes/31 §2 | 未学 |
| 61 | 三架构 MMA（WGMMA/tcgen05/mma.sync）各是什么？DeepGEMM 怎么统一？ | `mma/sm{90,100,120}.cuh` / notes/32 §4 | 未学 |

## 八、SGLang（2026-12 新增，第二个 serving 框架）

> SGLang 线（notes/37-41）的面试题。核心：RadixCache 前缀复用 + 调度接入 + 生命周期。

| # | 问题 | 源码位置 | 状态 |
|---|------|---------|------|
| 62 | SGLang 的 RadixCache 是什么？和 vLLM prefix cache 本质区别？ | `radix_cache.py:361-765` / notes/37 | 未学 |
| 63 | `match_prefix` 的遍历逻辑？`_split_node` 什么时候触发、做了什么？ | `radix_cache.py:450-513, 741-790` / notes/37 §3-4 | 未学 |
| 64 | SGLang 调度怎么用前缀命中做准入？`lock_node` 为什么必须？ | `scheduler_components/prefill_admission.py:1131-1145, 1291-1312` / notes/38 §3 | 未学 |
| 65 | in-batch prefix caching 解决什么问题？为什么用临时树而不是真实树？ | `planner.py:420-465` / notes/38 §4 | 未学 |
| 66 | checkpoint 和最终 insert 的分界？`TokenToKVPoolAllocator` 为什么 page_size=1？ | `common.py:286-301` + `allocator/token.py:28-75` / notes/39 | 未学 |
| 67 | `release_kv_cache` 的两条出路？驱逐为什么永远安全？ | `common.py:443-520` / notes/40 | 未学 |
| 68 | SGLang 怎么把 DeepGEMM 当 MoE 计算后端？四路分派是什么？SwiGLU 为什么在两次 GEMM 之间？ | `moe_runner/deep_gemm.py:435-660` / notes/42 | 未学 |
| 69 | SM120 的 DeepGEMM 路径为什么特殊？`_eligible` 四条件是什么？scatter/gather 替代了什么？ | `moe_runner/deep_gemm_sm120.py:34-140` / notes/43 | 未学 |
| 70 | vLLM 和 SGLang 的 MoE 计算层架构哲学差在哪？（runner 框架 vs 后端矩阵 / EP 在层内 vs dispatcher） | `fused_moe/runner/moe_runner.py:844-990` vs `moe_runner/` / notes/44 | 未学 |
| 71 | llama.cpp / GGML 的架构核心是什么？`ggml_tensor` 的 `op+src[]` 怎么组成计算图？ | `ggml.h:521-541` / notes/46 | 未学 |
| 72 | q4_0 量化块布局是什么？4.5 bit/权重怎么算？和 DeepSeek FP8 block scale 差在哪？ | `ggml-common.h:213-217` / notes/46 §2 | 未学 |
| 73 | GGUF 文件的 4 段结构？`gguf_context` 与运行时 tensor 的关系？ | `gguf.cpp:219-230,447-540` / notes/47 | 未学 |
| 74 | 三框架 KV cache 各怎么设计？（llama.cpp 预分配 / vLLM 分块 / SGLang 树）为什么场景决定复杂度？ | notes/48 | 未学 |
| 75 | `llama_batch` 的 7 个字段是什么？为什么用户要显式传 pos 和 seq_id？ | `llama.h:276-284` / notes/50 §2 | 未学 |
| 76 | 三框架的批组织各是什么？（vLLM 无相位 / SGLang forward_mode / llama.cpp ubatch）为什么 llama.cpp 不需要调度器？ | `scheduler.py:716` vs `scheduler.py:5015` vs `llama-context.h:161` / notes/50 | 未学 |
| 77 | vLLM FP8 的 scale 粒度有哪两种？为什么 block-scale 只支持 dynamic 激活？ | `quantization/fp8.py:86,119-131` / notes/51 §2 | 未学 |
| 78 | 三框架量化的坐标各是什么？（vLLM FP8 / SGLang MXFP8 / llama.cpp q4_0）为什么 llama.cpp 用 4-bit？ | `fp8.py` vs `deep_gemm.py:370` vs `ggml-common.h:213-217` / notes/51 | 未学 |
| 79 | lmdeploy 的双引擎各是什么？TurboMind 和 PyTorch 引擎分别适合什么？ | `turbomind.py:107,572` / notes/52 §1 | 未学 |
| 80 | lmdeploy 的 BlockTrie 是什么？它在「块哈希 vs token 级树」谱系中处于什么位置？为什么选块树？ | `paging/block_trie/trie.py:128-261` / notes/52 | 未学 |
| 81 | TensorRT-LLM 的 attention 后端怎么选择？字符串注册表和 vLLM 查表差在哪？ | `backends/utils.py:37-64` / notes/69 | 未学 |
| 82 | 五框架的「引擎外壳」各是什么形态？（vLLM step / SGLang 事件循环 / llama.cpp 无 / lmdeploy 双引擎 / TRT-LLM ABC） | `engine_client/executor.py:80-114` / notes/69 §3 | 未学 |
| 83 | 五框架的前缀缓存谱系从粗到细怎么排？各有什么代价？ | 预分配池→块哈希→块树→token 树 / notes/70 §2.1 | 未学 |
| 84 | 「比较过哪些推理框架？」面试怎么答？（选型三维度 + 应答模板） | notes/70 §3 | 未学 |
| 85 | 投机解码为什么能无损加速？接受率怎么影响加速比？ | notes/71 §1 | 未学 |
| 86 | DSpark 的 `block_size=7` + `num_anchors=512` 是什么机制？`target_layer_ids` 为什么省计算？ | `config/dspark/dspark_qwen3_4b.py:10-29` / notes/71 §3 | 未学 |
| 87 | DeepInfer 的「零开销调度」怎么实现？ZOS 和 DeferredRelease 各做什么？ | `engine/llm_engine.py:71-102,855-935` / notes/73 | 未学 |
| 88 | SWA 模型的 YoCo 截断只重放什么？为什么 `KEEP_TOKENS ≥ window + 回退余量`？ | `worker/model_runner.py:113-124` / notes/74 | 未学 |
| 89 | 为什么同一请求在不同批里结果会不同？batch-invariant 怎么解决、代价是什么？ | `runtime_config.py:58-65` + `v41f_projections.py:40-70` / notes/75 | 未学 |
| 90 | DeepInfer 在「算子 → 系统」里处于什么位置？它组装了哪些我们学过的组件？ | notes/72 §2 | 未学 |
| 91 | vLLM 的投机解码核心两个类是什么？`propose` 和拒绝采样各做什么？ | `v1/worker/gpu/spec_decode/speculator.py:151` + `rejection_sampler.py:152` / notes/78 | 未学 |
| 92 | DeepSpec（训练）和 vLLM spec_decode（推理）怎么分工？draft 的 hidden_size 为什么可以不同？ | notes/71 + notes/78 §4 | 未学 |
| 93 | mlx-lm 的统一内存对 KV cache 设计意味着什么？`KVCache` 怎么管理？（预分配 + offset） | `mlx_lm/models/cache.py:339-400` / notes/79 | 未学 |
| 94 | 「内存模型决定设计」怎么理解？mlx-lm 为什么不需要 PagedAttention/RadixCache？ | notes/79 §4 | 未学 |
| 95 | mlc-llm 的「编译系」定位是什么？EngineAction 抽象解决了什么？ | `cpp/serve/engine.h:55` + `engine_actions/action.h:32` / notes/80 | 未学 |
| 96 | 四种引擎内核组织是什么？（函数化 vLLM / 事件 SGLang / 动作对象 mlc-llm / 异步 TRT-LLM） | notes/80 §4 | 未学 |
| 97 | TGI 的 v3 后端 RadixTrie 和 SGLang 差在哪？（block 对齐 vs token 级）为什么？ | `backends/v3/src/radix.rs:217-280` / notes/81 | 未学 |
| 98 | 八框架的「执行模型」各是什么？（解释/图/编译/统一内存/Rust 服务） | notes/70 §1 + notes/81 | 未学 |
| 99 | sgl-kernel-npu 的定位是什么？SGLang 的 NPU 后端怎么用它？（黑盒 import） | `hardware_backend/npu/dsv4_memory_pool.py:23-28` / notes/85 | 未学 |
| 100 | Ascend 生态三层分工是什么？（平台/算子/框架）sgl-kernel-npu 和 vllm-ascend 差在哪？ | notes/85 §3 | 未学 |
| 101 | DeepEP-Ascend 的定位？它用什么昇腾原语（HCOMM/UBMEM/URMA）？ | `csrc/kernels/ep/` / notes/87 | 未学 |
| 102 | 算子库跨硬件移植的范式是什么？（API 不变、原语全换）DeepJIT 在这里干什么？ | notes/87 §3-4 | 未学 |
| 103 | SGLang-Omni 的定位？「多阶段解码」是什么？（异构阶段流水） | notes/88 §1-2 | 未学 |
| 104 | SGLang-Omni 和 SGLang 怎么分工？（编排 vs 引擎）支持哪些方向？ | notes/88 §2-3 | 未学 |
| 105 | deepseek-recipe 的定位？统一 Conversation 格式解决什么？ | `core/src/conversation.rs` / notes/89 | 未学 |
| 106 | 服务接口层有两类职责？（格式翻译 recipe vs 端点编排 Omni）和 vLLM api_server 差在哪？ | notes/89 §3 | 未学 |
| 107 | sgl-kernel-xpu 的定位？为什么按 Xe20/Xe35 分架构编译？ | `src/FMHADecodeXe35.cmake` / notes/90 | 未学 |
| 108 | SGLang 三硬件 kernel 矩阵是什么？（NVIDIA/Ascend/XPU 三套库）和移植范式什么关系？ | notes/90 §4 | 未学 |

---

## 复述记录区

### 模板

```
## [date]: [问题#] [问题简述]

一句话回答：
（自己写，写完对照代码/笔记检查）

面试版本（能讲 2 分钟）：
（围绕一个例子展开，讲清楚因果链）

卡点：
```

### ✍️ 复述范本（2026-12-19，参考格式，非你的回答）

> 这两篇是「参考回答」，演示模板怎么填、2 分钟版该有多少细节。
> **铁律不变：没亲自读源码 = 没学。** 请对照 `sym_buffer.cuh` / `tcgen05.cuh` 核验后，
> 用自己的话重写，再追加到下方。

---

## 2026-12-19: #54 SymBuffer.map 为什么是「指针 + 地址差」？

**一句话回答**：Mega MoE 所有 rank 分配**同样大小、同样布局**的对称内存，所以
「本地指针 + (目标 rank 基址 − 本 rank 基址)」就是目标 rank 上的同一逻辑位置 ——
一次指针运算完成跨 rank 寻址，不需要 send/recv 协议。

**面试版本**：
- 背景：Mega MoE 把 EP 通信融进 kernel，中间激活放「对称缓冲」。
- 构造：host 侧用 `symm_mem` 给每个 rank 分配 `num_bytes` 的缓冲区（布局相同），
  `rendezvous` 把各 rank 的基址互相登记；device 侧 `SymBuffer` 存 `base`（自己）+ `offsets[]`
  （别人 − 自己）。（`sym_buffer.cuh:20-29`）
- 映射：`map(ptr, dst_rank) = offsets[dst_rank] + ptr`。因为对任意逻辑偏移 x，
  在 rank r 的物理地址 = base_r + x = base_self + offsets[r] + x，而 ptr 已经是
  base_self + x。（`sym_buffer.cuh:32-38`）
- 效果：`*sym_buffer.map(dst_ptr, dst_rank) = value` 直接写对端显存（NVLink 可达），
  所以 dispatch 的「写源索引」「广播计数」、L2 的「结果写回」全是普通赋值，零通信协议。
- 前提：布局对称 + NVLink 地址空间互通；换 RDMA 多机要扩展（没有共享地址空间）。

**卡点**：offsets 是「地址差」而不是「每个 rank 的绝对基址」—— 为什么只存差？
因为 map 是「本地 ptr 出发」，差 = 目标基址 − 本基址，一次加法就够；存绝对基址反而要两次运算。

---

## 2026-12-19: #58 tcgen05 的 cta_group::2 是什么？为什么 scale 住 TMEM？

**一句话回答**：`cta_group::2` 是 2x1SM 集群模式（两个 SM 共享一个 TMEM 累加器），
Mega MoE 用它把 128 行权重的 MMA 分给两个 SM；scale 因为 block_scale 指令要求，由
UTCCP 预拷进 TMEM 的专用列，MMA 按 SF id 引用。

**面试版本**：
- 指令骨架：`tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [tmem_c], desc_a, desc_b, desc, [tmem_sfa], [tmem_sfb], p`。
  （`tcgen05.cuh:76-84`）
- `cta_group::2`：两个 CTA（SM）协作，共享 TMEM 的累加器区 —— A/B 从各自 smem 读，
  写同一个 tmem_c；累加跨 SM 可见。对比 `cta_group::1`（单 SM）。
- 累加器：`[tmem_c]` 是 **TMEM 列地址**（不是寄存器）—— 这是 SM100 与 WGMMA 最大的差别。
- scale 住 TMEM：`kind::mxf8f6f4.block_scale` 需要 block scale 参与 MMA；
  Mega MoE 里 SFA/SFB 先 UTCCP（`tcgen05.cp`）拷进 TMEM 专用列（`kTmemStartColOfSFA/SFB`），
  指令用 `[tmem_sfa]/[tmem_sfb]` 引用 —— scale 不在 smem 描述符里。
- `p`：`setp.ne.b32 p, scale_c, 0` —— 是否启用累加缩放（scale_c 非零才缩）。
- 为什么：2x1SM 让两个 SM 分担 128 行权重（每 SM 64 行），配合 TMEM 共享累加器，
  比单 SM 吞吐翻倍；代价是集群间 barrier/fence 同步（tcgen05.fence 对）。

**卡点**：为什么 scale 不留在 smem 让 MMA 直接读，而要 UTCCP 进 TMEM？—— block_scale
的 utcmma 指令操作数只有 smem 描述符（A/B）+ TMEM 地址（C/SF），scale 是 TMEM 里的
独立资源，UTCCP 拷入后 MMA 按 id 取；这是指令集设计，不是可选项。

---

## 2026-12-19: #1 vLLM 处理一次请求的完整链路

**一句话回答**：请求从 OpenAI API 进来，在 async_llm 排队进 EngineCore，每步
「调度 → 执行模型 → 更新状态 → 采样输出」循环，直到 EOS 后返回并清理。

**面试版本**：
- 入口：`api_server.py` 收到 HTTP 请求 → chat 路由 → `ServingChat` 调 LLM 接口；
  `AsyncLLM.add_request()`（async_llm.py:411）把 prompt + SamplingParams 包成
  `EngineCoreRequest`，发给 EngineCore（v1 架构，独立进程/线程）。
- 主循环：`EngineCore.step()`（core.py:713）每步做四件事 ——
  `scheduler.schedule()` 决定这步跑哪些请求（running 优先、waiting 首分配）、
  `model_executor.execute_model()` 实际跑前向、`update_from_output()` 把新 token 写回
  request 状态、返回 `EngineCoreOutputs`。
- 输出回传：新 token 经异步通道送回 `RequestOutputCollector` → async_llm 更新生成器 →
  ServingChat 流式回传（SSE）。
- 结束：EOS/停止条件触发 → 从 scheduler 移除（finished+清理）→ 释放 KV block
  （ref_cnt 递减回池）。
- 一句话收尾：**请求生命周期 = 进队 → 每步调度/执行/更新 → 出队**，vLLM 的全部机制
  （PagedAttention、连续批处理、prefix cache）都挂在这个循环上。

**卡点**：v1 里「调度」和「执行」是分离的 —— schedule 在 CPU 侧同步做，execute 在
GPU 侧异步（`non_block=True`），所以 grammar bitmask 可以在执行期间并行取。这个
「调度不等执行」是 v1 比 v0 吞吐高的核心。

---

## 2026-12-19: #3 PagedAttention：block table 怎么工作

**一句话回答**：KV cache 按固定大小 block 分配，每个请求维护一张 block table
（逻辑块 → 物理块），物理块可以不连续、可以共享 —— 像操作系统的分页。

**面试版本**：
- 为什么：连续 KV cache 会有**内部碎片**（预分配整段但只用了部分）+ **外部碎片**
  （多请求交错）。按块分配后，碎片只发生在块边界。
- 数据结构：`KVCacheBlock`（kv_cache_utils.py:166）每块记录 `block_id`、
  `ref_cnt`（引用计数）、`block_hash`（prefix cache 用）。请求的 `block table`
  是「逻辑块下标 → 物理块 id」的映射。
- 分配：调度时按需要 `num_new_tokens` 逐块分配，`FreeKVCacheBlockQueue` 管理空闲块
  （按 hash 排序，优先复用被释放的）；preempt 时整块回收。
- 共享：prefix cache 让多个请求的相同前缀块**共享同一物理块**（ref_cnt++）；
  任一个请求不再需要才递减 ref_cnt，减到 0 才回池 —— 这就是「copy-on-write 和
  引用计数」在 KV 缓存上的应用。
- 效果：内存利用率接近 100%（只浪费块内尾部），且 swap/recompute 只搬块不搬 token。

**卡点**：block 大小（`block_size`）是 16 tokens —— 太小则 block table 开销大、
太大则尾部碎片多；vLLM 用「块内 16 token」在两者间折中。prefix cache 的 hash 是
**内容 hash + group id**，不是地址 hash，所以相同内容天然可共享。

---

## 2026-12-19: #2 Prefill vs Decode 的计算差异

**一句话回答**：prefill 一次算整个 prompt（compute-bound、并行度高），decode 一次只算
一个 token（memory-bound、靠 KV cache 复用历史），两者的优化方向完全相反。

**面试版本**：
- Prefill：输入 L 个 token，和整段 KV 一起做 attention —— QK^T 是 `L × L` 大 GEMM，
  计算量大但**并行度高**（一次 launch 喂满所有 SM），瓶颈在算力。
- Decode：每步只有 1 个新 token，Q 和**已缓存的全部 KV** 做 attention —— 计算量小
  但每个 token 都要把 KV 读一遍，**瓶颈在显存带宽**（读多算少）。
- 为什么需要 KV cache：decode 的 K/V 每步都重算一遍代价太高（还要重新 prefill 的历史
  GEMM），缓存后每步只读不重算 —— 把「算」换成「读」。
- 量化影响：prefill 是 FLOPs 密集 → 优先减 FLOPs（量化/剪枝收益大）；decode 是
  带宽密集 → 优先减**字节数**（FP8/FP4 KV cache、更大的 block 减少表开销）。
- 一句话收尾：**prefill 吃算力、decode 吃带宽，所有算子/缓存优化都在改这个比例**
  （比如 MLA 的压缩就是为了减 decode 的 KV 字节数）。

**卡点**：vLLM v1 的调度器里其实没有「prefill 阶段」和「decode 阶段」的二分 ——
每个 request 只有 `num_computed_tokens` 和 `num_tokens_with_spec` 两个数，每步往
「追平」方向分配 token（scheduler.py:720-728 注释明说）。chunked prefill / prefix
cache / speculative decode 都是这个统一框架的特例。面试能讲出这一层就说明读过 v1 调度器。

---

## 2026-12-19: #4 连续批处理 vs 传统 batching

**一句话回答**：传统 batching 等一整批都跑完才换下一批；连续批处理每步动态决定
谁继续跑、谁进、谁出 —— 用 token budget 做全局配额。

**面试版本**：
- 传统（静态 batching）：一批请求一起前向，**批内最慢的（最长的）决定整批完成时间**
  —— 快请求完成也要干等到批结束；新请求必须等批结束才进。GPU 利用率有「波峰-波谷」。
- 连续（continuous batching / iteration-level）：**每步（iteration）重新调度** ——
  `schedule()`（scheduler.py:716）每步从 running（继续）+ waiting（新进/恢复）里挑，
  用 `token_budget = max_num_scheduled_tokens` 分配每个请求这步能拿多少 token。
- 关键数据：`Request.num_computed_tokens` vs `num_tokens_with_spec`（v1/request.py:191）——
  调度只保证「逐步追平」，不区分 prefill/decode（v1 无相位）。
- 完成即退：EOS 的请求立刻从 batch 移除，GPU 资源立刻给别的请求 —— 没有
  「等批结束」的空等，因此利用率平滑。
- 效果：吞吐大幅提升（SGLang 论文里 vLLM 的 continuous batching 是核心卖点之一），
  代价是每步调度开销 + 动态 batch 形状（vLLM 用 prefill 截断/merge 控制形状变化）。

**卡点**：两个预算的关系要讲准 —— `max_num_scheduled_tokens`（scheduler.py:137-140）
**默认等于** `max_num_batched_tokens`，但可以单独调；而 `input_budget`
（scheduler.py:738，prompt 输入的上限）始终取 `max_num_batched_tokens`。也就是说
`max_num_scheduled_tokens` 管调度分出去的 token 总数（含 speculative draft），
`input_budget` 管单步最多处理多少输入 token。这两个数字直接决定连续批处理的
「批大小抖动」。

---

## 2026-12-19: #62 SGLang RadixCache 和 vLLM prefix cache 的本质区别

**一句话回答**：vLLM 是「固定块 + 哈希 + 引用计数」的块级复用，SGLang 是「基数树 +
变长段共享」的 token 级复用 —— SGLang 任意公共前缀都能命中，命中段中间还自动分裂。

**面试版本**：
- 背景：两个框架都要解决「多请求共享 prompt 前缀」—— 相同前缀的 KV 只算一次。
- vLLM（v0.34.0）：KV cache 按**固定块**（默认 16 token）分配，prefix cache 把块的
  「内容哈希」当 key 查表，命中即 `ref_cnt++` 共享（`kv_cache_utils.py:166` KVCacheBlock）。
  代价：**命中必须整块对齐** —— 前缀差 1 个 token 也得从块边界开始，尾部浪费。
- SGLang：`RadixCache`（radix_cache.py）是**基数树**，每个节点是一段变长 token
  （TreeNode.key），共享前缀 = 树上的公共路径。
  - `match_prefix`（:450）沿树贪心下钻，`child.key.match(key)` 得公共前缀长。
  - 命中段中间 → `_split_node`（:767）把节点一分为二：A'（共享前缀，继承 priority/
    lock_ref）+ B'（剩余段）—— **从此任意请求都能从更深的 A' 续算**，无块边界损失。
  - 驱逐只碰叶子 + `lock_ref=0`（:642）—— 活跃请求引用的前缀安全。
- 对照总结（notes/41 §2）：
  | | vLLM | SGLang |
  |---|---|---|
  | 结构 | 块哈希表 | 基数树 |
  | 共享粒度 | 16-token 块 | 任意前缀长度 |
  | 命中 | 查表 + ref_cnt | 树遍历 + 分裂 |
  | 释放 | ref_cnt→0 回池 | 叶子驱逐 |
- 一句话：**vLLM 简单可预测，SGLang 细粒度更省** —— 相同多轮对话/共享 prompt
  workload，SGLang 的复用率高；代价是调度器复杂度（分裂/合并/驱逐策略）。

**卡点**：面试官追问「为什么 vLLM 不直接用树」—— 答：vLLM 优先保证 block 管理简单
和 CUDA graph 可预测（固定块形状），块级复用对多数场景够用；SGLang 把前缀复用当
头等特性（RadixAttention 论文核心），愿意为它付出调度复杂度。

---

<!-- 从下面开始追加你的复述记录 -->
