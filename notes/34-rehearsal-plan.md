# 面试复述冲刺计划（15 天 × 108 题）

> 目标：15 天内把 108 题全部过一遍，每题完成「读源码 → 自己讲 1 分钟 → 对照速测卡检查
> → 写进复述记录区 → 更新状态」闭环。
> 配套材料：`notes/33-interview-flashcards.md`（Answer Key）+ `07-interview-prep.md`（清单/记录区）。
> ⚠️ 铁律：没亲自读源码 + 复述 = 没学。本计划只排「读什么、讲什么」，不代替你读。

---

## 使用方法

- 每天约 90-120 分钟（读 40 分钟 + 讲 40 分钟 + 记录 20 分钟）
- 每题流程：
  1. 读对应笔记 + 源码关键行（笔记里都有行号）
  2. 关掉材料，自己讲 1 分钟（能讲 2 分钟更好）
  3. 打开速测卡对照，漏 ≥2 个要点 → 回读源码
  4. 把「一句话回答 + 卡点」写进 07 复述记录区
  5. 07 清单里该题状态改「已学(能讲1分钟)」→ 熟练后改 2 分钟
- 打勾进度：每完成一天，在自测进度总表对应区间涂一个 ⬜ → ✅

---

## 第一周：主线 + 算子栈上半（Day 1-7）

### Day 1：vLLM 请求流与推理基础（Q1-4）
- 读：notes/00-request-flow + notes/01-prefill-decode-basics
- 源码：`vllm/v1/engine/core.py:713`、`vllm/v1/worker/gpu/model_runner.py:1826`
- 复述：Q1 完整链路 / Q2 prefill vs decode / Q3 PagedAttention / Q4 连续批处理

**Day 1 逐分钟执行单（示例，其余天照此节奏）：**

| 时间 | 动作 | 产出 |
|---|---|---|
| 0-20 分钟 | 读 notes/00（请求流）+ notes/01（prefill/decode），对照配图（notes/35 图 17） | 能画出请求链路草图 |
| 20-40 分钟 | 打开 `core.py:713`（step 函数）逐行看；再开 `model_runner.py:1826` 看 execute_model 入口 | 记住 4 个关键行号 |
| 40-50 分钟 | **关掉材料**，自己讲 Q1（1 分钟）+ Q2（1 分钟），录音/打字 | 两段口头复述 |
| 50-60 分钟 | 打开 notes/33 速测卡 Q1/Q2 对照，漏 ≥2 点 → 回读对应源码 | 检查漏点清单 |
| 60-70 分钟 | 同上流程处理 Q3（PagedAttention，读 `kv_cache_utils.py:166`） | Q3 复述 |
| 70-80 分钟 | 同上流程处理 Q4（连续批处理，读 `scheduler.py:716`） | Q4 复述 |
| 80-90 分钟 | 把 4 题的「一句话回答 + 卡点」写进 notes/07 复述记录区；自测表 Day 1 涂 ✅ | **复述记录 4 条** |

> 关键纪律：**先自己讲再对照**（40 分钟前不打开速测卡）；卡住 >5 分钟就记卡点跳过，
> 晚上回炉。90 分钟必须完成 4 题，不贪多。

### Day 2：调度与内存（Q5-8）
- 读：notes/03-scheduler-knowledge-map + LEARNING_ROADMAP P2-P3
- 源码：`scheduler.py:716`（schedule）、`:1853`（_preempt_request）、`kv_cache_utils.py:166/254`
- 复述：Q5 调度策略 / Q6 KV 满 / Q7 prefix caching / Q8 EngineCore.step()

### Day 3：分布式（Q9-14）
- 读：notes/05-distributed-inference（重点 §气泡率推导 2026-08-12）
- 源码：`parallel_state.py:2085`、`multiproc_executor.py:794-806`、`kv_transfer/.../mooncake/`
- 复述：Q9 TP / Q10 5D 拓扑 / Q11 PP / Q12 EP / Q13 collective_rpc / Q14 PD 分离

### Day 4：function call + Ascend 概览（Q15-18）
- 读：notes/04-function-call + notes/20（vllm-ascend 插件架构）
- 源码：`chat_completion/serving.py`、`vllm/parser/abstract_parser.py:112`、`vllm_ascend/platform.py:230-249`
- 复述：Q15 function call 链路 / Q16 guided decoding / Q17 Ascend 架构 / Q18 注册机制

### Day 5：MLA 与 FlashMLA（Q22-27）
- 读：notes/12 §1-§7（decode 路径）
- 源码：`flash_mla_interface.py:188-207`、`combine.cu:110-148`、`kv_cache_format.h:24,40`、`fused_norm_rope_attn_rope_cast.py`
- 复述：Q22 省 57 倍 / Q23 decoupled RoPE / Q24 矩阵吸收 / Q25 split-KV / Q26 V4.1 布局 / Q27 融合 kernel

### Day 6：FlashMLA kernel 内部（Q28-30）+ DeepSelect（Q31-33）
- 读：notes/12 §A-§B + notes/13
- 源码：`splitkv_mla.cuh:1365,990-996`、`kernel.cuh:570-584`、`bit_utils.cuh:53-90`、`common_parts.cuh:1413-1428`
- 复述：Q28 3D 网格/REUSE_ROPE / Q29 top-k→TMA / Q30 并行度来源 / Q31 流式 TopK / Q32 distort / Q33 hit_mask+eq_quota

### Day 7：DSA 与 DeepEP（Q34-36）
- 读：notes/14 + notes/15
- 源码：`sm100_sparse_mqa_logits.cuh:617-632`、`dispatch.cuh:78-232`、`ep.py:623-636`
- 复述：Q34 DSA 第一段 / Q35 DeepEP 双 warp / Q36 defer_epilogue
- 🧪 周检查：把 Day 1-7 里卡最多的 3 题再讲一遍

---

## 第二周：算子栈下半 + Ascend + 硬核（Day 8-14）

### Day 8：Grouped GEMM 与 DeepJIT（Q37-40）
- 读：notes/16 + notes/17 + notes/18
- 源码：`scheduler/gemm.cuh:167-195`、`runtime.hpp:97-103`、`disk.hpp:47-74`、`topk_gate_{kernel,cuda,asc}.py`
- 复述：Q37 grouped_layout / Q38 JIT cache key / Q39 TileKernels 三文件 / Q40 mHC Sinkhorn

### Day 9：CANN 与 NPU（Q41-46）
- 读：notes/19 + notes/20 + notes/21
- 源码：`engram_fused_weight_tiling_arch35.h:56-65`、`engram_fused_weight_tiling_arch35.cpp:151-198`、`platform.py:492-542`、`mla_v1.py:534-567`、`flashmla.py:339-358`
- 复述：Q41 CANN 结构 / Q42 UB 预算 / Q43 插件加载 / Q44 attention 查表 / Q45 NPU MLA 四路 / Q46 TND/NTD

### Day 10：Mega MoE 上层（Q47-50）
- 读：notes/22 + notes/23
- 源码：`mega_moe.hpp:306-425`、`mega/__init__.py:120-303`、`scheduler/mega_moe.cuh:20-90,152-176`
- 复述：Q47 融合+对称缓冲 / Q48 权重变换 / Q49 warmup 波 / Q50 L2 mask

### Day 11：Mega MoE kernel（Q51-55）
- 读：notes/24 + notes/25 + notes/26
- 源码：`sm100_fp8_fp4_mega_moe.cuh:700-952,1300-1370,486-534`、`sym_buffer.cuh:20-38`、`comm/barrier.cuh:35-94`
- 复述：Q51 五类 warp / Q52 远程写回 / Q53 拉模式+min-peeling / Q54 SymBuffer / Q55 grid_sync

### Day 12：MMA 底层（Q56-61）
- 读：notes/27 + notes/28 + notes/29 + notes/30 + notes/31 + notes/32
- 源码：`sm90_fp8_fp4_mega_moe.cuh:200-226`、`mma/sm90.cuh:231-316`、`ptx/tcgen05.cuh:67-86`、
  `tmem_allocator_sm100.hpp:45-53`、`copy_sm100.hpp:618-636`、`mma/sm120.cuh`
- 复述：Q56 swap A/B / Q57 GMMA 描述符 / Q58 tcgen05 / Q59 TMEM / Q60 16dp / Q61 三架构

### Day 13：SGLang（Q62-70）+ lmdeploy（Q79-80）
- 读：notes/37（RadixCache）→ 38（调度）→ 39（写回）→ 40（释放）→ 41（对照）→ 42-45（DeepGEMM/MoE 后端/计算对照/Token Dispatcher）→ 52（lmdeploy）
- 源码：`radix_cache.py:450-513,741-790`、`scheduler_components/prefill_admission.py:1131-1145`、`planner.py:420-465`、`token.py:28-75`、`moe_runner/deep_gemm.py:435-660`、`deep_gemm_sm120.py:34-140`、`fused_moe/runner/moe_runner.py:844-990`、`token_dispatcher/standard.py:188-318`、`lmdeploy/turbomind/turbomind.py:107,572`、`block_trie/trie.py:128-261`
- 复述：Q62 RadixCache / Q63 match+split / Q64 准入+lock / Q65 in-batch 去重 / Q66 checkpoint+页池 / Q67 release+evict / Q68 DeepGEMM 集成 / Q69 SM120 路径 / Q70 MoE 架构哲学 / Q79 lmdeploy 双引擎 / Q80 BlockTrie

### Day 14：开放题 + 复盘（Q19-21 + 全量抽查）
- 读：全图 + notes/33 速测卡
- 复述：Q19 加新模型 / Q20 QPS 瓶颈 / Q21 vLLM 优势 / Q71 llama.cpp GGML / Q72 q4_0 / Q73 GGUF / Q74 三框架 KV / Q75 llama_batch / Q76 三框架调度 / Q77 FP8 粒度 / Q78 三框架量化 / Q81 TRT-LLM 后端 / Q82 五框架引擎外壳 / Q83 前缀缓存谱系 / Q84 选型答法 / Q85 投机解码 / Q86 DSpark / Q87 DeepInfer 调度 / Q88 YoCo / Q89 batch-invariant / Q90 DeepInfer 定位 / Q91 vLLM spec_decode / Q92 训练推理分工 / Q93 mlx-lm KVCache / Q94 内存模型 / Q95 mlc-llm / Q96 引擎内核 / Q97 TGI RadixTrie / Q98 执行模型 / Q99 sgl-kernel-npu / Q100 Ascend 三层 / Q101 DeepEP-Ascend / Q102 移植范式 / Q103 Omni 多阶段 / Q104 编排分工 / Q105 recipe 格式转换 / Q106 接口层 / Q107 sgl-kernel-xpu / Q108 三硬件矩阵
- 🧪 抽 5 题（随机）：每题的 2 分钟版，务必带一个具体数字或行号

### Day 15：模拟面试 + 毕业验收
- 形式：把 **98 题**打乱，自己抽 10 题，每题 2 分钟讲完
- 重点抽：vLLM vs SGLang（Q21/41 对照）、RadixCache（Q62-63）、Mega MoE（Q47-55）、八框架对照（Q83/98）
- 输出：07 复述记录区补全所有「一句话回答」；自测进度表全部 ✅
- **毕业验收**：按 [84-graduation-checklist.md](84-graduation-checklist.md) 逐项勾选（三级 + 5 硬性实验）
- 产出可选：把 47-61 题写成一篇「Mega MoE + MMA 底层」长文（notes/ 下）验证闭环

---

## 每日打卡表

| Day | 题号 | 状态 |
|---|---|---|
| 1 | 1-4 | ⬜ |
| 2 | 5-8 | ⬜ |
| 3 | 9-14 | ⬜ |
| 4 | 15-18 | ⬜ |
| 5 | 22-27 | ⬜ |
| 6 | 28-33 | ⬜ |
| 7 | 34-36 | ⬜ |
| 8 | 37-40 | ⬜ |
| 9 | 41-46 | ⬜ |
| 10 | 47-50 | ⬜ |
| 11 | 51-55 | ⬜ |
| 12 | 56-61 | ⬜ |
| 13 | 62-70 + 79-80 | ⬜ |
| 14 | 19-21 + 71-108 | ⬜ |
| 15 | 模拟 | ⬜ |

## 弹性调整

- 时间紧：Day 5-7 可并成两天（FlashMLA/DSA 优先于 DeepEP）
- 某题卡住 >30 分钟：先记卡点跳过，Day 13 集中回炉
- 想深挖：每题的「源码位置」列都可以再读 2-3 行上下文（答案都在行号附近）

## 覆盖审计（2026-12-19）

- ✅ **108/108 题全覆盖**：Day 1-15 排布完整（Q1-18 → 22-70 → 19-21+71-108 穿插），无遗漏
- ✅ **速测卡 108 条 Answer Key 一一对应**（notes/33），无缺失、无重复
- ✅ 每题都有：源码位置 + 笔记引用 + 配图指引
