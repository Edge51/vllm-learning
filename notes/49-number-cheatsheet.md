# 面试关键数字速查单（一页浓缩版）

> 用途：面试前夜 / 进门前 5 分钟扫一遍。所有数字来自源码核验的笔记（行号见速测卡）。
> 原则：**数字是可信度的来源** —— 能报出具体数字/行号的回答 vs 泛泛而谈完全不同。

---

## 一、MLA / FlashMLA（Q22-30）

| 数字 | 含义 | 出处 |
|---|---|---|
| **57 倍**（56.9×） | MLA 相对 MHA-128 的 KV 压缩比（32768B → 1152B） | notes/12 |
| **3.6×** | 相对 GQA-8（2048/576） | notes/12 |
| **576** = 512 latent + 64 RoPE | 每 token 每层的 KV 维度 | deepseek_v2.py:455-530 |
| 1152 B | 576 × bf16(2B) | — |
| 528 B | V4.1 FP8 cache /token（512 fp8 + 16 ue8m0） | kv_cache_format.h:42 |
| 584 B | V4 FP8（448 fp8 + 64 bf16 RoPE + 8 scale） | 同 |
| 656 B | V3.2 FP8（512 fp8 + 16 fp32 scale + 128 bf16 RoPE） | 同 |
| 288 B | V4.1 FP4 extra cache（256 e2m1 + 32 e4m3） | 同 |
| QUANT_TILE 32 | V4.1 每 32 维一个 scale → 16 个 scale | kv_cache_format.h:28 |
| num_sm_parts 192/224/256 | split-KV 的桶阶梯 | combine.cu |

## 二、DeepSeek 模型/算子（Q31-40）

| 数字 | 含义 | 出处 |
|---|---|---|
| 7168 | hidden size（V3） | deepseek_v2.py |
| 128 头 × 128 维 | MHA-128 的每 token KV 维度 | notes/12 |
| 8×7168×1B ≈ 57KB | 每 token 每 MoE 层 EP 通信量（FP8, topk 8） | notes/15 §5 |

## 三、Mega MoE（Q47-55）

| 数字 | 含义 | 出处 |
|---|---|---|
| 2x1SM | tcgen05 集群模式（双 SM 共享 TMEM） | tcgen05.cuh:80 |
| 128 DP × 512 COL × 32bit = 256KB | TMEM 几何 | tmem_allocator:45-53 |
| 32 列 | TMEM 最小分配片 | 同 |
| 0x00100000 | 16 DP lane 偏移（DP=1<<16） | copy_sm100:618-636 |
| 64-bit | GMMA/UMMA 描述符 | mma/sm90.cuh:231 |

## 四、vLLM（Q1-18）

| 数字 | 含义 | 出处 |
|---|---|---|
| 16 token | 默认 block size | kv_cache_utils.py |
| 2048 | max_num_batched_tokens 默认 | config/scheduler.py:42 |
| 128 | max_num_seqs 默认 | config/scheduler.py:42 |
| 2048 | DEFAULT_MAX_NUM_BATCHED_TOKENS | config/scheduler.py:40 |
| 5 维 | 5D 并行（TP×PP×DP×EP×CP） | parallel_state.py:2085 |

## 五、SGLang（Q62-70）

| 数字 | 含义 | 出处 |
|---|---|---|
| page_size=1 | token 级 KV 池 | allocator/token.py:33 |
| 1024 | SM120 standard-contig 最小 token 数 | deep_gemm_sm120.py:29 |
| 16384 | max_prefill_tokens 默认 | arg_groups/pipeline.py:55 |
| FIA_SEQ_LEN_LIMIT 16 | NPU fused attention 每请求 seq 上限 | mla_v1.py:616 |

## 六、llama.cpp（Q71-74）

| 数字 | 含义 | 出处 |
|---|---|---|
| **4.5 bit/权重** | q4_0：18B/32 权重（1 fp16 scale + 16B nibble） | ggml-common.h:213-217 |
| QK4_0 = 32 | 每块权重数 | 同 |
| GGUF_VERSION 3 | 文件格式版本 | gguf.h:43 |

## 七、lmdeploy（Q79-80）

| 数字 | 含义 | 出处 |
|---|---|---|
| 双引擎 | TurboMind（C++ 高性能）+ PyTorch（灵活） | turbomind.py:107,572 |
| block_size | BlockTrie 节点 = 一个定长块 | trie.py:153 |
| kv_size = n_ctx×层 | PyTorch 引擎 KV 预分配 | llama-kv-cache 同构 |

## 八、TensorRT-LLM（Q81-82）

| 数字 | 含义 | 出处 |
|---|---|---|
| 3 后端 | VANILLA / TRTLLM / FLASHINFER（字符串注册） | backends/utils.py:37-64 |
| sparse 变体 | 每后端 dense/sparse 两实现 | 同 |
| submit → GenerationResult | executor 异步生成器模型 | engine_client/executor.py:80-114 |

## 九、mlx-lm / mlc-llm / TGI（Q93-98）

| 数字/概念 | 含义 | 出处 |
|---|---|---|
| step = 256 | mlx-lm KVCache 预分配步长 | cache.py:341 |
| quant 64 组 4-8bit | QuantizedKVCache 量化粒度 | cache.py:257 |
| EngineAction.Step | mlc-llm 每步动作对象 | action.h:32-44 |
| block_size 对齐 | TGI RadixTrie 前缀按块对齐 | radix.rs:249 |
| leaves BTreeSet | TGI 叶子按 recency 驱逐 | radix.rs:240 |

---

## 复述前自测（30 秒抽查）

1. MLA 省多少倍？对 GQA-8 呢？（57 / 3.6）
2. V4.1 的 FP8 cache 多少字节？（528）
3. vLLM block 默认多大？（16 token）
4. q4_0 多少 bit/权重？（4.5）
5. TMEM 多大？（128×512×32bit = 256KB）
6. SGLang KV 池粒度？（page_size=1）
7. tcgen05 的 2x1SM 是什么？（双 SM 共享 TMEM）
8. GGUF 版本？（3）
9. TRT-LLM 的 attention 后端有几个？（3：VANILLA/TRTLLM/FLASHINFER）
10. lmdeploy 的双引擎是什么？（TurboMind C++ / PyTorch）
11. DSpark 一次猜几个 token？锚点多少个？（7 / 512）
12. YoCo 截断默认保留多少 token？（140）
13. DeepInfer 的「零开销调度」两个机制？（DeferredRelease + ZOS）
14. mxllm 的 PAQ 按什么分组？（prompt 前缀 block_hashes）
15. mlx-lm 的 KVCache 预分配步长？（256）
16. mlc-llm 的引擎动作抽象叫什么？（EngineAction，Step 接口）
17. TGI 的 v3 radix 按什么对齐？源自谁？（block_size 对齐 / 源自 SGLang）
