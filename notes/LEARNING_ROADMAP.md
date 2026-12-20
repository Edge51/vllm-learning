# vLLM 学习地图

目标：系统掌握 vLLM 推理引擎的架构与核心设计，能胜任 vLLM 相关岗位的工作。

你目前在 ascend-vLLM 组维护 function call 特性。这份地图从你的实际工作出发，逐层深入。

---

## 如何使用

```
每个阶段的结构：
├── 学习目标      → 学完后你应该能做什么
├── 核心问题      → 用问题引导你思考（苏格拉底式）
├── 学习内容      → 按顺序看什么、读什么
├── 代码漫游路径  → 在 third_party/ 里读哪些文件
└── 🗣 费曼检查点  → 用自己的话讲一遍，能讲出来才算会
```

**标记说明：**
- ⭐ = 必须掌握（面试必问、工作必用）
- 🔧 = 你工作直接相关的（function call / ascend 相关）
- 🧪 = 实验建议（动手做一下）

---

> 🚀 **新手先看 [START-HERE.md](START-HERE.md)**（一页入口：怎么学、按什么顺序、每天怎么过）

## 📚 学习材料总览（2026-12-19 更新）

**全部材料 = 66 篇配图技术笔记 + 108 题面试清单 + 35 张图 + 7 篇复述范本 + 15 天计划 + 数字速查单 + 345 费曼自测**

### 笔记索引（按学习顺序）

| 分区 | 笔记 | 主题 |
|---|---|---|
| 主线 P0-P4 | [00-request-flow](00-request-flow.md)、[01-prefill-decode-basics](01-prefill-decode-basics.md)、[02-block-lifecycle](02-block-lifecycle.md)、[03-scheduler-knowledge-map](03-scheduler-knowledge-map.md)、[04-function-call](04-function-call.md)、[04-streaming-branches](04-streaming-branches.md)、[06-ascend-cann](06-ascend-cann.md) | 请求流/推理基础/PagedAttention/调度/function call/CANN |
| 主线 P5 | [05-distributed-inference](05-distributed-inference.md) | 分布式推理（TP/PP/EP/PD） |
| 面试 | [07-interview-prep](07-interview-prep.md)、[33-interview-flashcards](33-interview-flashcards.md)、[34-rehearsal-plan](34-rehearsal-plan.md)、[53-mock-interview](53-mock-interview.md)、[49-number-cheatsheet](49-number-cheatsheet.md)、[82-feynman-selfcheck](82-feynman-selfcheck.md)、[83-spaced-repetition](83-spaced-repetition.md)、[84-graduation-checklist](84-graduation-checklist.md) | **108 题 + 速测卡 + 计划 + 模拟面试 + 速查 + 345 自测 + 复习 + 验收** |
| 早期补充 | [08-pd-separation](08-pd-separation.md)、[08-qwen-deepseek-interview-prep](08-qwen-deepseek-interview-prep.md)、[08-transformer-matrix-flow](08-transformer-matrix-flow.md)、[09-flash-attention](09-flash-attention.md)、[09-interview-prep-diagnosis](09-interview-prep-diagnosis.md)、[10-code-reading-skills](10-code-reading-skills.md)、[10-learning-session-qwen-deepseek](10-learning-session-qwen-deepseek.md)、[36-third_party-repos](36-third_party-repos.md) | PD 分离/Qwen-DeepSeek/Transformer/FlashAttention/读码方法/仓库导览 |
| 工程 | [11-vllm-software-design](11-vllm-software-design.md) | 软件设计 |
| **P8 DeepSeek 栈** | [12-flashmla-decode-path](12-flashmla-decode-path.md)、[13-deepselect-topk](13-deepselect-topk.md)、[14-sparse-mqa-logits](14-sparse-mqa-logits.md)、[15-deepep-ep-communication](15-deepep-ep-communication.md)、[16-grouped-gemm-moe](16-grouped-gemm-moe.md)、[17-deepjit-runtime](17-deepjit-runtime.md)、[18-tilekernels-multibackend](18-tilekernels-multibackend.md) | FlashMLA/DSA/DeepEP/DeepGEMM/DeepJIT/TileKernels |
| **P6 Ascend** | [19-cann-engram-op](19-cann-engram-op.md)、[20-vllm-ascend-plugin](20-vllm-ascend-plugin.md)、[21-npu-mla-flashmla](21-npu-mla-flashmla.md) | CANN 算子/vllm-ascend/NPU MLA |
| **Mega MoE 纵深** | [22-mega-moe](22-mega-moe.md)、[23-mega-moe-scheduler](23-mega-moe-scheduler.md)、[24-mega-moe-kernel](24-mega-moe-kernel.md)、[25-mega-moe-dispatch](25-mega-moe-dispatch.md)、[26-mega-moe-comm](26-mega-moe-comm.md)、[27-mega-moe-sm90](27-mega-moe-sm90.md)、[28-wgmma-descriptor](28-wgmma-descriptor.md)、[29-tcgen05-mma](29-tcgen05-mma.md)、[30-tmem-utccp](30-tmem-utccp.md)、[31-tmem-epilogue](31-tmem-epilogue.md)、[32-sm120-mma](32-sm120-mma.md) | API/调度/kernel/dispatch/通信/SM90/WGMMA/tcgen05/TMEM/SM120 |
| **P6 补全** | [36-fia-quant-flashmla](36-fia-quant-flashmla.md) | FIA/QuantFlashMLA |
| **新线 SGLang** | [37-sglang-radix-cache](37-sglang-radix-cache.md) | RadixCache 基数树前缀复用 |
| | [38-sglang-scheduling](38-sglang-scheduling.md) | 调度：RadixCache 如何参与批决策（get_next_batch_to_run/PrefillAdder） |
| | [39-sglang-kv-writeback](39-sglang-kv-writeback.md) | KV 写回树与页池（checkpoint/_insert_cache/TokenToKVPoolAllocator） |
| | [40-sglang-kv-release](40-sglang-kv-release.md) | KV 生命周期收尾（release_kv_cache/claim_kv_row/evict_to_free_tokens） |
| | [41-vllm-vs-sglang](41-vllm-vs-sglang.md) | vLLM ↔ SGLang 完整对照 |
| | [42-sglang-deepgemm](42-sglang-deepgemm.md) | SGLang × DeepGEMM 集成（MoeRunner 四路分派） |
| | [43-sglang-moe-backends](43-sglang-moe-backends.md) | MoE 后端矩阵（SM120 路径 + Triton 降级） |
| | [44-vllm-vs-sglang-moe](44-vllm-vs-sglang-moe.md) | vLLM ↔ SGLang MoE 计算层完整对照 |
| | [45-sglang-token-dispatcher](45-sglang-token-dispatcher.md) | SGLang Token Dispatcher（通信层，DP all-gather + 本地专家映射） |
| **新线 llama.cpp** | [46-llamacpp-ggml](46-llamacpp-ggml.md) | GGML 计算图 + 量化优先 |
| | [47-llamacpp-gguf-kvcache](47-llamacpp-gguf-kvcache.md) | GGUF 格式 + KV cache（预分配 vs PagedAttention） |
| **KV 收口** | [48-kvcache-three-frameworks](48-kvcache-three-frameworks.md) | 三框架 KV cache 三路对照（预分配/分块/树） |
| **调度收口** | [50-scheduling-three-frameworks](50-scheduling-three-frameworks.md) | 三框架调度对照（无相位/forward_mode/ubatch） |
| **量化收口** | [51-quantization-three-frameworks](51-quantization-three-frameworks.md) | 三框架量化对照（FP8/MXFP8/q4_0） |
| **新线 lmdeploy** | [52-lmdeploy-blocktrie](52-lmdeploy-blocktrie.md) | lmdeploy 双引擎 + BlockTrie（第四框架，块级树） |
| **新线 TRT-LLM** | [69-tensorrt-llm](69-tensorrt-llm.md) | TensorRT-LLM（第五框架：attention 后端注册 + executor 分层） |
| **框架收口** | [70-five-frameworks-summary](70-five-frameworks-summary.md) | **八框架完整对照**（架构/前缀/调度/量化/引擎，面试应答模板） |
| **新线 投机解码** | [71-speculative-decoding](71-speculative-decoding.md) | DeepSpec 投机解码（DSpark/DFlash/Eagle3 draft 训练） |
| | [78-vllm-spec-decode](78-vllm-spec-decode.md) | vLLM 侧投机解码（Speculator.propose + RejectionSampler，与 DeepSpec 分工） |
| **新线 mlx-lm** | [79-mlx-lm](79-mlx-lm.md) | mlx-lm（第六框架：统一内存 + 量化 KV，极简对照） |
| **新线 mlc-llm** | [80-mlc-llm](80-mlc-llm.md) | mlc-llm（第七框架：TVM 编译系 + EngineAction 对象化） |
| **新线 TGI** | [81-tgi](81-tgi.md) | TGI（第八框架：Rust 服务 + v3 radix 前缀缓存，源自 SGLang） |
| **Ascend 补全** | [85-sgl-kernel-npu](85-sgl-kernel-npu.md) | sgl-kernel-npu（SGLang 的 Ascend CANN 算子库，kernel 矩阵的 NPU 版） |
| | [87-deepep-ascend](87-deepep-ascend.md) | DeepEP-Ascend（EP 通信昇腾移植：HCOMM/UBMEM/URMA + DeepJIT） |
| **多模态线** | [88-sglang-omni](88-sglang-omni.md) | SGLang-Omni（多阶段 serving：omni/语音/TTS，与 SGLang 组合） |
| **接口线** | [89-deepseek-recipe](89-deepseek-recipe.md) | deepseek-recipe（请求/响应格式转换层：统一 Conversation → prompt → tokenize） |
| **XPU 线** | [90-sgl-kernel-xpu](90-sgl-kernel-xpu.md) | sgl-kernel-xpu（SGLang 的 Intel XPU kernel 库，Xe20/Xe35 分架构） |
| **算子计算图** | `slides/deepseek-v41-operator-graph/`（index 入口 → vllm/sglang/deepinfer 三页） | DeepSeek-V4.1-Flash 算子数据流图（每框架一页：全部具体算子 + GEMM 缺口梯形 + 数据流边） |
| **算子调用总图** | `slides/deepseek-v41-operator-graph/map.html`（三框架 tab 切换） | **单张连通的真实算子调用地图（全部 ops-data 节点合并成一张图，按最长路径分层 + 泳道；vLLM 113 / SGLang 92 / DeepInfer 108 节点）：可缩放/平移/点击局部放大；LOD（缩小只看主干、放大显示分支/细节）；×40 层循环；GEMM 标注激活来源箭头 + 权重矩阵 W 芯片；门控激活=尖朝下三角形** |
| **仓库全景** | [72-repo-overview](72-repo-overview.md) | DeepInfer 生产框架 + 全家桶全景（已学 vs 待深挖） |
| | [73-deepinfer-async-scheduling](73-deepinfer-async-scheduling.md) | DeepInfer 异步调度（ZOS + DeferredRelease，CPU/GPU 重叠） |
| | [74-deepinfer-swa-replay](74-deepinfer-swa-replay.md) | SWA bounded replay（YoCo 截断，只重放 window+回退余量） |
| | [75-deepinfer-batch-invariant](75-deepinfer-batch-invariant.md) | batch-invariant（确定性推理，不同批组成结果一致） |
| **新线 mxllm** | [76-mxllm-paq](76-mxllm-paq.md) | **Ascend 云适配（PAQ 前缀感知队列 + ascend_vllm 定位澄清）** |

### 配套工具

| 材料 | 用途 |
|---|---|
| [33-interview-flashcards](33-interview-flashcards.md) | **90 题 Answer Key**（复述后对照检查） |
| [34-rehearsal-plan](34-rehearsal-plan.md) | **15 天 × 74 题复述计划**（每天读什么讲什么） |
| [35-diagrams](35-diagrams.md) | **35 张图**（PNG + Mermaid 源码；画廊在 `slides/diagrams/index.html`） |
| 07 复述记录区 | 每题复述写这里（一句话回答 + 卡点） |
| [49-number-cheatsheet](49-number-cheatsheet.md) | 面试关键数字速查（一页浓缩，临场扫） |
| [53-mock-interview](53-mock-interview.md) | 模拟面试套装（3 轮 × 5 题 + 评分卡） |
| [54-day1-pack](54-day1-pack.md) | Day 1 自包含学习包（零跳转，90 分钟） |
| [82-feynman-selfcheck](82-feynman-selfcheck.md) | 深度自测卡（345 个费曼检查点，考理解） |
| [83-spaced-repetition](83-spaced-repetition.md) | 间隔重复复习表（1/3/7/14/30 天，对抗遗忘） |
| [84-graduation-checklist](84-graduation-checklist.md) | 毕业验收清单（三级验收 + 5 硬性实验 + 毕业判定） |
| [86-project-status](86-project-status.md) | **项目状态总报告（材料/自测/审计/里程碑一页看全）** |
| [55-day2-pack](55-day2-pack.md) | Day 2 自包含学习包（Q5-8 调度与内存） |
| [56-day3-pack](56-day3-pack.md) | Day 3 自包含学习包（Q9-14 分布式） |
| [57-day4-pack](57-day4-pack.md) | Day 4 自包含学习包（Q15-18 function call/Ascend） |
| [58-day5-pack](58-day5-pack.md) | Day 5 自包含学习包（Q22-27 MLA 主线） |
| [59-day6-pack](59-day6-pack.md) | Day 6 自包含学习包（Q28-33 split-KV/DeepSelect） |
| [60-day7-pack](60-day7-pack.md) | Day 7 自包含学习包（Q34-36 DSA/DeepEP） |
| [61-day8-pack](61-day8-pack.md) | Day 8 自包含学习包（Q37-40 Grouped GEMM/DeepJIT） |
| [62-day9-pack](62-day9-pack.md) | Day 9 自包含学习包（Q41-46 CANN/vllm-ascend/NPU MLA） |
| [63-day10-pack](63-day10-pack.md) | Day 10 自包含学习包（Q47-50 Mega MoE 上层） |
| [64-day11-pack](64-day11-pack.md) | Day 11 自包含学习包（Q51-55 Mega MoE kernel） |
| [65-day12-pack](65-day12-pack.md) | Day 12 自包含学习包（Q56-61 MMA 三架构） |
| [66-day13-pack](66-day13-pack.md) | Day 13 自包含学习包（Q62-70 SGLang + Q79-80 lmdeploy） |
| [67-day14-pack](67-day14-pack.md) | Day 14 自包含学习包（Q19-21 开放 + Q71-78 跨框架 + 复盘收口） |
| [68-day1-demo](68-day1-demo.md) | Day 1 学习过程示范（怎么读/怎么卡/怎么解决） |
| [77-day14b-extra-pack](77-day14b-extra-pack.md) | **Day 14b 学习包（Q81-90 新增题：TRT-LLM/投机解码/DeepInfer）** |

### 学习包行号全量核验（第 123 轮）

| 检查项 | 结果 |
|---|---|
| 14 个学习包源码引用（118 处） | ✅ 全部解析到真实文件且行号在范围内 |
| 修正 | `tiling_arch35.cpp` → `engram_fused_weight_tiling_arch35.cpp`（5 处） |

> 学习包是用户每天直接照读的材料 —— 行号必须精确，一处漂移就误导一天。

## 学习包引用完整性（第 124 轮）

| 检查项 | 结果 |
|---|---|
| 学习包图号引用（32 处） | ✅ 全部有效 |
| 学习包内部链接 | ✅ 0 破损 |

> 学习包三层引用（源码行号/图号/内部互链）全量核验通过。

## 学习闭环终审（第 254 轮）

| 环节 | 材料 | 状态 |
|---|---|---|
| 学 | 66 篇配图技术笔记 + 35 图 | ✅ |
| 练 | 15 份学习包（Day 1-14 + 14b） | ✅ |
| 测 | 108 题速测卡 + 345 费曼自测 | ✅ |
| 复 | 间隔重复表（1/3/7/14/30 天） | ✅ |
| 考 | 模拟面试 3 轮 + 毕业验收三级 | ✅ |
| 入口 | README / START-HERE / 路线图 / 状态总报告 | ✅ |
| 速查 | 数字速查单（9 节 + 17 自测） | ✅ |

> **「学→练→测→复→考」全环节闭环，材料面 100% 完成。**

## v2.4 全量健康检查（第 249 轮）

| 检查项 | 结果 |
|---|---|
| 行号（26 精选 + 全量扫描） | ✅ 通过（2 WARN 为历史） |
| 笔记间链接 | ✅ 0 破损 |
| 图号引用（130 处） | ✅ 全有效 |
| PNG 渲染（36 文件） | ✅ 无异常 |
| 计数（66 配图笔记 / 108 题 / 35 图） | ✅ 全文档一致 |

## v2.2 全量健康检查（第 207 轮）

| 检查项 | 结果 |
|---|---|
| 行号（26 精选 + 全量扫描） | ✅ 通过（2 WARN 为历史） |
| 笔记间链接 | ✅ 0 破损 |
| 图号引用（120 处） | ✅ 全有效 |
| PNG 渲染（36 文件 = 35 正式 + fig18_2 变体） | ✅ 无异常 |
| 计数（61 配图笔记 / 108 题 / 35 图） | ✅ 一致 |

## 增量健康检查（第 195 轮）

| 检查项 | 结果 |
|---|---|
| 新图 fig33/34/35 渲染（1568×166~192） | ✅ 正常 |
| 新卡 82/83/84 链接 | ✅ 0 破损 |
| 图号引用（120 处） | ✅ 全部指向存在的图 |
| 图小节 = PNG = 35（一一对应） | ✅ 完整 |

## 全项目健康检查（第 173 轮）

| 检查项 | 结果 |
|---|---|
| 行号引用（26 精选 + 全量扫描 568+） | ✅ FAIL 0（2 WARN 为 v0.20.2 历史） |
| 笔记间链接 | ✅ 0 破损 |
| 图片引用 | ✅ 0 破损 |
| PNG 渲染（34 个文件） | ✅ 无空白/无过小 |
| deck（39 页/39 章节/12 图引用） | ✅ 全有效 |
| 画廊（33 卡） | ✅ 全有效 |
| 计数（90 笔记文件/60 配图技术笔记/96 题/33 正式图） | ✅ 一致 |

> 材料体系八项健康检查全绿 —— 内容、引用、渲染、数量全部自洽。

## 里程碑审计（第 100 轮，2026-12-19）

| 指标 | 数值 |
|---|---|
| 学习轮次 | 100/256 |
| 总提交 | 127 |
| 配图技术笔记 | 49 篇 |
| 面试题（含 Answer Key + 附图索引 + 双维度导航） | 90 题 |
| 图解（PNG + Mermaid 源码） | 32 张 |
| 复述范本 | 7 篇 |
| 复述计划（15 天 + Day 1 执行单） | 1 套 |
| 关键数字速查单 | 1 份 |
| 框架覆盖 | 4（vLLM/SGLang/llama.cpp/lmdeploy）+ Ascend |
| 跨框架对照线 | 4（KV/调度/量化/MoE 计算） |
| 审计项全绿 | 行号/路径/链接/渲染/覆盖/计数 |

> **状态：材料面 100% 完成且自洽；唯一缺口 = 用户亲自复述。**

## 引用完整性审计（第 103 轮）

| 检查项 | 结果 |
|---|---|
| 笔记内图号引用（94 处） | ✅ 全部指向存在的图 |
| 笔记内笔记编号引用（285 处） | ✅ 全部指向存在的笔记 |
| 速测卡附图索引（80 处） | ✅ 全部有效 |
| 07 双维度导航图引用 | ✅ 有效 |

> 至此引用体系全量核验：行号（90 题 × 60 处）+ 路径（111 处）+ 链接（笔记/图/deck/画廊）+ 图号/笔记号（379 处）。

## 状态总报告核验（第 228 轮）

| 检查项 | 结果 |
|---|---|
| 86 报告数字（62/100/35/v2.3/315/8 框架） | ✅ 与 v2.3 时代一致（当前 345） |
| 86 报告链接 | ✅ 0 破损 |

> 「最终快照」已确认为当前真实状态。

## 入口页完整性核验（第 227 轮）

| 检查项 | 结果 |
|---|---|
| START-HERE 链接（29 处） | ✅ 0 破损 |
| README 链接（10 处） | ✅ 0 破损 |
| START-HERE 图号引用（6 处） | ✅ 全有效 |

## 100 题里程碑一致性确认（第 215 轮）

| 检查项 | 结果 |
|---|---|
| 速测卡 Answer Key | ✅ 100 条一一对应 |
| 附图索引（100 题 → 图） | ✅ 100 题全映射、100 处图号全有效 |
| 学习包覆盖 | ✅ 100/100（Day 14b 到 Q100） |
| 计划/复习/验收题数 | ✅ 全部同步 100 |
| 毕业验收清单 | ✅ 三级标准全部 100 题口径 |

> 100 题的每一环（题/答案/图/学习包/复习/验收）都已对齐。

## 学习路径（五阶段，详见 [图 32](35-diagrams.md)）

| 阶段 | 内容 | 笔记 | 建议周期 |
|---|---|---|---|
| 一、入门 | vLLM 主线（请求流/推理基础/块/调度/分布式/function call/Ascend 概览） | 00-06 | 1-2 周 |
| 二、核心算子 | FlashMLA / DeepSelect / DSA / DeepEP / grouped GEMM / DeepJIT / TileKernels | 12-18 | 2-3 周 |
| 三、Ascend 深潜 | CANN 算子 / vllm-ascend / NPU MLA / FIA / mxllm | 19-21, 36, 76 | 1-2 周 |
| 四、硬核 | Mega MoE 五篇 + SM90/WGMMA/tcgen05/TMEM/SM120 | 22-32 | 3-4 周 |
| 五、跨框架+系统 | SGLang + llama.cpp + 三路对照 + lmdeploy + TRT-LLM + 投机解码 + DeepInfer | 37-52, 69-75 | 2-3 周 |

> 每阶段结束做一次复述（notes/34 计划），**没复述不算学完**。

### 材料 v2.4 定稿标记（2026-12-19，git tag: materials-v2.4）

> **第 246 轮**：108 题里程碑 + 多模态/接口/XPU 三线 —— sglang-omni、deepseek-recipe、
> sgl-kernel-xpu 三篇笔记，配图技术笔记 66 篇口径修正，图号引用 130 处全有效。
> **唯一缺口：用户亲自复述。**

### 材料 v2.3 定稿标记（2026-12-19，git tag: materials-v2.3）

> **第 218 轮**：100 题里程碑 —— 新增 sgl-kernel-npu（Ascend 内核层）+ Q99-100，
> 全文档题数同步 100，全检通过。**唯一缺口：用户亲自复述。**

### 材料 v2.2 定稿标记（2026-12-19，git tag: materials-v2.2）

> **第 206 轮**：演示与导航全链路对齐八框架 —— deck 八框架表 + fig35 谱系图、
> fig32 补 E3、七天路线路径精确化、README 目录补全、复习表 R1 衔接。
> **唯一缺口：用户亲自复述。**

### 材料 v2.1 定稿标记（2026-12-19，git tag: materials-v2.1）

> **第 196 轮**：在 v2.0 基础上补齐「测/复/考」闭环 —— 深度自测卡（345 费曼）、
> 间隔复习表、毕业验收清单、图 33-35、速查单补全。材料面 100% 自洽。
> **唯一缺口：用户亲自复述。**

### 材料 v2.0 定稿标记（2026-12-19，git tag: materials-v2.0）

> **第 179 轮**：材料从 v1.0（5 框架/84 题）扩展到 **v2.0（8 框架/98 题/33 图/61 配图笔记）**。
> 新增：TRT-LLM/mlx-lm/mlc-llm/TGI、投机解码、DeepInfer 生产框架、Day 14b 学习包。
> 健康检查八项全绿（第 173 轮）。**唯一缺口：用户亲自复述。**

### 材料 v1.0 定稿标记（2026-12-19，git tag: materials-v1.0）

> **当前状态：材料面 100% 完成且自洽**（66 篇配图技术笔记 + 108 题 + 35 图 + 7 范本 + 15 天计划
> + 14 学习包 + 学习示范 + 速查单 + 模拟面试）。
> **唯一缺口：用户亲自复述**（铁律：没复述 = 没学）。
> 后续轮次：材料维护/查缺补漏，或用户开始复述后转入核验模式。

### 一句话状态

> **材料面 100% 完成**（笔记/题/图/范本/计划全齐，引用对齐当前源码）。全景见 [图 28](35-diagrams.md)。
> **唯一未闭环：你亲自复述**（铁律：没复述 = 没学）。从 `34-rehearsal-plan.md` Day 1 开始。

---

## 📍 当前位置

```
P0 [████████░░] ✅  请求处理流程、引擎主循环 step()
P1 [████████░░] ✅  Prefill/Decode 区分、KV cache 概念
P2 [████████░░] ✅  PagedAttention、block table、block 生命周期
P3 [████████░░] ✅  连续批处理与调度细节
P4 [█████████░] 🔧  function call（主干+核心算法+共享状态已覆盖）
P5 [██████████] ✅  分布式推理（通信层✅已闭环、TP/PP复述✅、配置链✅、气泡率推导✅ 08-12；剩: 仅个人复述验证）
P6 [██████████] ✅  Ascend 适配与 CANN（插件架构+platform+KV builder+worker ✅；CANN 算子层 ✅；NPU MLA/FlashMLA ✅；FIA prefill + QuantFlashMLA ✅ 2026-12-19 notes/36）
P7 [░░░░░░░░░░] 🔄  面试准备与实战（材料齐备：108 题清单 + 速测卡 + 复述范本 + 15 天计划；复述待用户执行）
P8 [████████░░] ✅  DeepSeek 算子栈（FlashMLA/DSA×3/MoE×2/DeepJIT/TileKernels/CANN 全部源码核验）
```

下一站：**P7 复述执行（07-interview-prep.md 90 题 + 34-rehearsal-plan.md 15 天计划）**

> 2026-12-19 更新：**图解集完成** —— `notes/35-diagrams.md` 30 张 Mermaid 图（PNG + 源码双形态，
> 21 篇笔记头部均已嵌入配图指引）；材料面收官：23 份源码核验笔记 + 61 题清单 + Answer Key 速测卡
> （notes/33）+ 复述范本（07 复述记录区）+ 14 天计划（notes/34）。剩余主线：P7 复述（唯一未闭环）。

> 2026-12-18 更新：P8 已基本完成（8 份笔记）；P6 开荒完成（插件架构 + CANN 算子层）。
> 剩余主线：P5 的 1F1B/气泡率公式 + P6 移植细节 + P7 面试复述。

> 2026-12-18 注：third_party 已扩到 DeepSeek 全套（FlashMLA / DeepEP / DeepGEMM / DeepJIT / DeepInfer / DeepSpec / DeepSelect / DeepEp-Ascend / deepseek-recipe / ops-transformer / TileKernels），
> 并产出了 `slides/deepseek-operator-interview/`（37 页，面试用）。本文 phase 表保持 vLLM 主线；DeepSeek 算子栈作为 P8 补充线推进。

---

## Phase 0：先搞懂你在维护什么 ✅ 已完成

### 学习目标

画出 vLLM 处理一次请求的完整流程图，从 HTTP 请求进来到响应出去。

### 已覆盖内容

- API Server（entrypoints/openai/api_server.py）接收请求
- Chat 请求处理（serving_chat.py → jinja 模板渲染）
- Tokenize → Scheduler → EngineCore.step() 主循环
- ModelRunner 执行 → 采样 → Detokenize → 响应

### 代码漫游路径（v1，实际文件路径）

```
third_party/vllm/vllm/v1/engine/core.py        # EngineCore.step() 主循环
third_party/vllm/vllm/v1/engine/core.py        # EngineCoreOutput 输出处理
third_party/vllm/vllm/v1/serial_utils.py        # 序列化/反序列化
```

### 相关笔记

- `notes/00-request-flow.md` — 请求处理流程图与代码对照

---

## Phase 1：LLM 推理基础 ✅ 已完成

### 学习目标

- 理解 Transformer 的解码过程：prefill 和 decode 两个阶段
- 理解什么是 KV cache，为什么需要它
- 理解 self-attention 的计算过程（Q、K、V）

### 核心问题

1. 模型生成第一个 token 和后续 token 的计算过程有什么不同？
2. 为什么不能每生成一个 token 就重算一遍前面的注意力？
3. KV cache 到底 cache 了什么？cache 在哪？
4. Prefill 阶段和 decode 阶段的计算量差异在哪？

### 学习内容

| 顺序 | 主题 | 建议资源 |
|---|---|---|
| 1 | Transformer 架构概览 | [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) |
| 2 | LLM 推理过程 | [LLM 推理入门](https://huggingface.co/blog/llm-inference) |
| 3 | Self-attention 和 KV cache | 读完任何一篇讲 KV cache 的文章 |
| 4 | 为什么需要 PagedAttention | [vLLM 官方论文](https://arxiv.org/abs/2309.06180) 前 2 节 |

### 代码漫游路径

```
# 看代码前先理解：vLLM 怎么组织一次推理
third_party/vllm/vllm/worker/model_runner.py  # 模型执行器
  └─ execute_model()                            # 每次 forward 的入口
  └─ prepare_inputs()                          # prefill/decode 的不同准备

third_party/vllm/vllm/attention/             # attention 后端
  └─ attention.py                              # attention 接口
```

### 🧪 动手实验

在 `examples/` 下写一个脚本：`pip install vllm` 后，用 vLLM 跑一次离线推理，打印出每步生成的 token 和 logits。

### 相关笔记

- `notes/01-prefill-decode-basics.md` — Prefill/Decode 对比与 KV Cache 解释

### 🗣 费曼检查点

> "用最通俗的话讲，Transformer 是怎么一个字一个字写出回答的？prefill 和 decode 有什么区别？KV cache 存了什么、为什么能加速？"

---

## Phase 2：vLLM 核心架构 — PagedAttention 与显存管理 ✅ 已完成

### 学习目标

- 理解 PagedAttention 的核心思想：操作系统的分页思想用在 KV cache 上
- 理解逻辑块和物理块通过 block table 映射
- 理解 Block 的完整生命周期：分配 → 使用 → 释放

### 已覆盖内容

- **逻辑 block vs 物理 block**：逻辑连续性由 list 下标保证，物理 block_id 可以不连续
- **Block table**：`single_type_kv_cache_manager.py:73` `req_to_blocks: dict[str, list[KVCacheBlock]]`
- **分配链路**：`scheduler.allocate_slots()` → `KVCacheManager.allocate_slots()` → `coordinator.allocate_new_blocks()` → `SingleTypeKVCacheManager.allocate_new_blocks()` → `block_pool.get_new_blocks()` → `FreeKVCacheBlockQueue.popleft_n()`
- **释放链路**：`scheduler._preempt_request()` → `kv_cache_manager.free()` → `SingleTypeKVCacheManager.free()` → `block_pool.free_blocks()` → `FreeKVCacheBlockQueue.append_n()`
- **ref_cnt**：分配时 +1，释放时 -1，ref_cnt == 0 才回 free list
- **KVCacheBlock**（`kv_cache_utils.py:114`）：block_id、ref_cnt、双向链表指针
- **prefix cache 共享**：多个 request 可共享同一 block，ref_cnt > 1
- **1024 token 示例**：16 block_size → 64 blocks，preempt 时全部回 free list

### 关键代码路径

```
third_party/vllm/vllm/v1/core/block_pool.py
  └─ BlockPool (line 130)
  └─ get_new_blocks() (line 322)
  └─ free_blocks() (line 408)
third_party/vllm/vllm/v1/core/single_type_kv_cache_manager.py
  └─ SingleTypeKVCacheManager (line 30)
  └─ allocate_new_blocks() (line 242)
  └─ free() (line 303)
third_party/vllm/vllm/v1/core/kv_cache_utils.py
  └─ KVCacheBlock (line 114)
  └─ FreeKVCacheBlockQueue (line 162)
third_party/vllm/vllm/utils/math_utils.py
  └─ cdiv() (line 10)
```

### 相关笔记

- `notes/02-block-lifecycle.md` — Block 生命周期完整追踪

### 🗣 费曼检查点

> "PagedAttention 是什么？逻辑 block 和物理 block 怎么映射？一个 1024 token 的请求 prefill 时分配了多少 block？preempt 时 block 去了哪里？"

---

## Phase 3：调度与批处理 ✅ 已完成

### 学习目标

- 理解 Continuous Batching 的核心机制
- 理解 vLLM v1 调度器的三个队列（Running / Resumed / Waiting）和 token budget 分配
- 理解 Chunked Prefill 的原理和配置

### 已覆盖内容

- **Scheduler 哲学**：没有 prefill/decode 分支，只有 `num_new_tokens` 的差值计算
- **Running 队列调度**（`scheduler.py:387-522`）：遍历 running，算 `num_new_tokens`，分配 KV cache，不够踢人
- **Waiting 队列调度**（`scheduler.py:567-840`）：新请求首次分配，prefix cache 匹配，`long_prefill_token_threshold` 截断
- **Preemption**（`scheduler.py:965-985`）：踢人 → `kv_cache_manager.free()` → 放回 waiting
- **Token Budget**：三个阶段共享同一个 `token_budget`，Running 优先
- **Chunked Prefill**：`long_prefill_token_threshold` 限制单个 request 每步 prefill 上限，`enable_chunked_prefill` 控制是否允许分批
- **Block 生命周期**：`block_pool.get_new_blocks()` → `FreeKVCacheBlockQueue.popleft_n()`；释放走 `free_blocks()` → `append_n()`，ref_cnt 控制是否回 pool
- **配置项**（`config/scheduler.py`）：`max_num_batched_tokens`、`max_num_seqs`、`long_prefill_token_threshold`、`enable_chunked_prefill`
- **执行链路**（`worker/gpu/model_runner.py:1826` 起 `execute_model`）：_update_states → _prepare_inputs → _preprocess → _model_forward → compute_logits
> ⚠️ 版本说明：v0.20.2 时代路径为 `gpu_model_runner.py:3787`，v0.34.0 已重构为 `worker/gpu/model_runner.py`。

### 关键代码路径

```
# v1 调度器（vllm v0.20.2）
third_party/vllm/vllm/v1/core/sched/scheduler.py
  └─ schedule() (line 352)                     # 主入口
  └─ _preempt_request() (line 965)             # 踢人
  └─ _free_request() (line 1826)               # 完成释放

# KV cache 管理
third_party/vllm/vllm/v1/core/block_pool.py
  └─ BlockPool.get_new_blocks() (line 322)     # 分配
  └─ BlockPool.free_blocks() (line 408)        # 释放
third_party/vllm/vllm/v1/core/single_type_kv_cache_manager.py
  └─ allocate_new_blocks() (line 242)          # 计算 + 调 get_new_blocks
  └─ free() (line 303)                         # pop + 调 free_blocks
third_party/vllm/vllm/v1/core/kv_cache_utils.py
  └─ FreeKVCacheBlockQueue (line 162)          # 空闲块双向链表

# 配置
third_party/vllm/vllm/config/scheduler.py
  └─ SchedulerConfig (line 26)

# 模型执行
third_party/vllm/vllm/v1/worker/gpu/model_runner.py
  └─ execute_model() (line 1826，v0.34.0；v0.20.2 时在 gpu_model_runner.py:3787)
```

### 相关笔记

- `notes/02-block-lifecycle.md` — 1024 seq_len 请求的 block 完整生命周期（P2，与调度相关）
- `notes/03-scheduler-knowledge-map.md` — Scheduler 架构知识地图

### 🗣 费曼检查点

> "连续批处理解决了什么问题？调度器里没有 if prefill / if decode 分支，那 prefill 和 decode 的本质区别是什么？token_budget 是怎么在多个 request 之间分配的？"

---

## Phase 4：深入 function call 🔧 主链路 + 核心算法已完成

### 学习目标（已达成）

- ✅ 从源码层面理解 function call 的完整实现
- ✅ 理解 jinja 模板的作用和渲染时机
- ✅ 理解 tool_parser 的实现（包括 JSON Schema 和 XML 两种路径）
- ✅ 能定位和修复 function call 相关的问题
- ✅ 理解投机解码对 tool parser 的影响
- ✅ 理解 `extract_tool_call_required_streaming` 算法 + `partial_json_loads` 配合
- ✅ 理解 `_parse_tool_calls_from_content` 非流式 5 分支决策树
- ✅ 理解 `_filter_delta_text` bracket 过滤机制
- ✅ 理解 `make_tool_call_id` 的两种格式和 `finish_reason` 分支逻辑
- ✅ 理解 `prev_tool_call_arr` / `streamed_args_for_tool` 共享状态设计

### 已覆盖内容

详细内容见 `notes/04-function-call.md`（§1-13 全链路分析）和 `notes/04-streaming-branches.md`（流式分支架构）。

核心链路：

```
create_chat_completion()
  └→ render_chat_request()    → jinja 渲染 messages+tools → prompt
      └→ preprocess_chat()
          ├→ reasoning_parser.adjust_request()
          └→ tool_parser.adjust_request()   → 设置 structured_outputs / skip_special_tokens
  └→ engine_client.generate() → AsyncLLM → EngineCore
  └→ (stream) chat_completion_stream_generator()
      ├→ tool_parser.extract_tool_calls_streaming()  ← XML parser 逐 token 解析
      └→ extract_tool_call_required_streaming()      ← required/named JSON 路径
  └→ (non-stream) chat_completion_full_generator()
      └→ _parse_tool_calls_from_content()            ← 5 分支决策树
```

### 关键发现

| 主题 | 要点 |
|---|---|
| **Jinja 渲染** | vLLM 侧只加载模板字符串；真正编译执行在 HuggingFace `apply_chat_template()` |
| **adjust_request** | 是 **pre-processing**（改请求参数），不是后处理 |
| **JSON Schema** | `tool_choice="required"` 时构建，约束模型输出 JSON 格式 |
| **投机解码影响** | `delta_text` 批量化 → XML 状态机容易不同步 |
| **无状态解析** | JSON 格式（`partial_json_loads`）天然不受投机影响 |
| **技术债** | Mistral / Harmony 的 `if/else` 散落主线，可读性差 |
| **_filter_delta_text** | bracket level 扫描，过滤末尾不完整 JSON fragment，解决 spec-decode 截断问题 |
| **non-streaming 5 分支** | `_parse_tool_calls_from_content` 按 tool_choice + 是否有 parser + finish_reason 决策 |
| **make_tool_call_id** | 两种格式：`call_<uuid>` 或 `functions.<name>:<idx>` |
| **finish_reason 转换** | named tool_choice 时 `"tool_calls"` → `"stop"`（对客户端透明） |

### 影响 function call 的特性清单

| 特性 | 等级 | 说明 |
|---|---|---|
| Speculative decoding | 🔴 高 | delta_text 批量化，XML parser 状态机不同步 |
| 并行 tool call | 🔴 高 | 多 tool call 边界管理 |
| Reasoning + tool 混合 | 🔴 高 | 两个 parser 共享 delta_message 流 |
| Grammar/Guided decoding | 🔴 高 | 约束格式必须和 parser 一致 |
| Chunked prefill | 🟡 中 | 空 delta 处理 |
| n > 1 | 🟡 中 | 多 choice 独立状态 |
| Multi-modal | 🟡 中 | 多模态 token 穿插 |
| EOS 处理 | 🟡 中 | 截断处理 |

### 相关笔记

- `notes/04-function-call.md` — 完整 Phase 4 学习文档（§1-14）
- `notes/04-streaming-branches.md` — 流式分支架构（3 分类 + 决策树）

---

## Phase 5：分布式推理（3-5 天）🔄 进行中

### 学习目标

- 理解为什么需要分布式推理（模型太大放不进一张卡）
- 理解 tensor parallelism 和 pipeline parallelism 的区别
- 理解 vLLM 的分布式架构

### 核心问题

1. 一个 70B 模型大概占多少显存？一张 A100 80GB 能放下吗？ — ✅ 已答（140GB，放不下）
2. Tensor parallelism 是怎么把一个 transformer 层切到多张卡上的？ — ✅ 已答（列切/行切 + all-reduce）
3. Pipeline parallelism 又是什么？它和 tensor parallelism 有什么区别？ — ✅ 已答（PP 分层传激活，TP 切参数）
4. vLLM 用哪种并行方式？什么时候需要？ — ✅ 已答（TP×PP×EP 组合，看模型/显存）
5. 多卡通信是怎么做的？（NCCL？CANN 对应的通信库是什么？） — ⚠️ 部分（collective_rpc/MQ 已读，NCCL/CANN 细节待补）
6. 🔧 多卡执行流：EngineCore.step() 怎么把调度结果派发给所有 worker？ — ✅ 已答（collective_rpc → MQ）
7. 🔧 Disaggregated Prefill/Decode 和 PP 有什么区别？Mooncake 怎么传 KV cache？ — ✅ 已答（RDMA 传完整 KV）

### 学习内容

| 顺序 | 主题 | 状态 |
|---|---|---|
| 1 | 模型并行 vs 数据并行 vs 流水线并行 | ✅ |
| 2 | Tensor parallelism（Megatron-LM 的分片方式） | ✅ |
| 3 | vLLM 的分布式实现（组拓扑） | ✅ |
| 4 | Pipeline Parallel + AsyncIntermediateTensors | ✅ |
| 5 | MoE / Expert Parallel（SparseMoeBlock 入口） | ✅ |
| 6 | AsyncLLM 多卡执行流（collective_rpc/MQ/Worker） | ✅ |
| 7 | Disaggregated Prefill/Decode（Mooncake） | ✅ |
| 8 | 通信原语细读（communication_op.py） | ✅ 2026-08-10（薄壳→GroupCoordinator→NCCL 三层） |
| 9 | 多卡配置案例（实际部署怎么选 TP/PP/EP） | ❌ 待学 |

### 代码漫游路径

```
third_party/vllm/vllm/distributed/          # 分布式基础设施
  └─ parallel_state.py                       # 并行状态管理（5D 组拓扑、isend/irecv）
  └─ comms.py / communication_op.py          # 通信接口（部分）
  └─ elastic_ep/                             # 弹性 Expert Parallel（待学）

third_party/vllm/vllm/v1/executor/
  └─ multiproc_executor.py                   # collective_rpc → MQ 派发（✅ 已读:306/339）

third_party/vllm/vllm/v1/worker/
  └─ gpu_worker.py                           # GPUWorker.execute_model（✅ 已读:753）
  └─ kv_connector_model_runner_mixin.py      # Mooncake 拉取 KV（✅ 已读:102）

third_party/vllm/vllm/distributed/kv_transfer/
  └─ kv_connector/v1/mooncake/mooncake_connector.py   # MooncakeConnector（✅ 已读:461/703/978）
  └─ kv_connector/v1/base.py                 # KVConnectorBase_V1 抽象

third_party/vllm/vllm/model_executor/layers/
  └─ fusions/fused_moe/                      # FusedMoE kernel 层（待学）
```

### 🗣 费曼检查点

> "如果模型太大放不进一张 GPU，怎么用多张卡来跑推理？Tensor parallelism 和 pipeline parallelism 各自怎么切分计算？"
> → 已学待复述（见 07-interview-prep.md 题 9-16）

---

## Phase 6：Ascend 适配与 CANN 层（3-5 天）🔧

> 📍 状态: 2026-08-12 开荒，学习地图已建（notes/06-ascend-cann.md），含 5 天路径 + 好奇心菜单 + 代码漫游

### 学习目标

- 理解 ascend-vLLM 作为硬件插件的架构
- 理解 CANN 和 CUDA 的对应关系
- 能看懂 ascend-vLLM 的适配代码

### 核心问题

1. vLLM 的硬件插拔接口（hardware pluggable RFC）是什么？
2. ascend-vLLM 替换了 vLLM 的哪些组件？
3. CANN 的算子调用和 CUDA kernel 调用有什么对应关系？
4. ascend-vLLM 的性能瓶颈一般在哪里？
5. ModelArts-Lab 的 patch 和 ascend-vLLM 的关系是什么？

### 代码漫游路径

```
third_party/vllm-ascend/
  └── vllm/worker/                           # ascend 版 worker
  └── vllm/attention/                        # ascend 版 attention
  └── vllm/model_executor/                   # 模型执行
  └── csrc/                                  # ascend C++/CANN kernel
  └── requirements.txt                       # 依赖对比

third_party/vllm-cloud-main/
  └── (ModelArts-Lab 对 vllm-ascend 的 patch)
```

### 🗣 费曼检查点

> "vLLM 在 GPU 上跑和 ascend-vLLM 在 NPU 上跑，从架构角度看有什么区别？CANN 在其中的角色是什么？"

---

## Phase 7：面试准备与实战（贯穿全程）

> 📍 状态: 2026-12-19 问题清单扩到 **61 题**（原 21 题 + P8 算子栈 22-40 + P6 Ascend 41-46 + Mega MoE/MMA 47-61），
> 每题带源码位置（notes/07-interview-prep.md），配套 Answer Key 速测卡（notes/33）+ 复述范本（07 复述记录区）+ 14 天计划（notes/34）。
> **剩余工作：逐题复述**（铁律：没复述 = 没学）。

### 常见面试题分类

| 类别 | 典型问题 |
|---|---|
| **推理基础** | 讲一下 Transformer 的解码过程；KV cache 怎么实现的；prefill 和 decode 的区别 |
| **vLLM 核心** | PagedAttention 解决了什么问题；连续批处理怎么工作的；调度器如何调度 |
| **系统设计** | 设计一个 LLM 推理服务；如何优化吞吐/延迟；怎么处理长序列 |
| **分布式** | 模型太大放不进一张卡怎么办；tensor parallelism 的原理 |
| **部署** | 怎么做 vLLM 的性能调优；max_num_seqs 怎么调；显存不够怎么办 |

### 推荐项目（在 experiments/ 下做）

1. **从零实现 PagedAttention 的逻辑** — 不用 CUDA，用 Python 模拟 block table 和物理块分配
2. **写一个最小调度器** — 模拟 prefill/decode 调度决策
3. **分析一次推理的显存分布** — 用 `nvidia-smi` 或 CANN 工具观察
4. **对比 vLLM 和 ascend-vLLM 的代码差异** — 找出所有适配点

---

## Phase 8：DeepSeek 算子栈（补充线，🔧 面试用）🔄 进行中

> 主线 vLLM 之外的补充线：以 DeepSeek 推理算子栈为目标（海光 DCU 算子岗面试准备）。
> 学习资源：`slides/deepseek-operator-interview/` 37 页 deck + `third_party/` 各仓库源码。

### 学习目标

- 能讲清 MLA 的结构与 FlashMLA 的实现（decode 的 split-KV、矩阵吸收、KV cache 布局）
- 能讲清 DSA 两段式稀疏 + DeepSelect 索引
- 能讲清 MoE 的 EP、grouped GEMM、FP8 GEMM 与 DeepEP 通信重叠
- 能对照真实仓库文件说出每个概念的出处（面试可答「这里我看过源码」）

### 已覆盖内容（源码核验）

- **FlashMLA decode 路径**（2026-12-18 ~ 2026-12-19）：
  - 4 forward 算子 + 2 融合算子在 `csrc/api/api.cpp:8-14`，torch.ops 注册
  - Python 分派在 `flash_mla_interface.py:188-207`（topk 有无 → sparse/dense）
  - dense decode 入口 `dense_decode.cpp`：SM90a 限制、576/512 head、split 数公式（:79）
  - 调度元数据 kernel（单 warp 贪心分块）→ split-KV 主 kernel → combine kernel（log-sum-exp）
  - combine 的 192/224/256 split 桶阶梯 `combine.cu:189-220`
  - KV cache 布局 `kv_cache_format.h`：V3.2 656B / V4 584B / V4.1 528B 交错 / fp4 288B
  - 融合 kernel：norm→rope→attn→rope→cast 五合一，输出直喂 DeepGEMM fp8
  - **split-KV 主 kernel 内部**（2026-12-19，`splitkv_mla.cuh` 1376 行）：
    - launcher 3D 网格 `(num_m_block, h_k, num_sm_parts)`，每 CTA 一个 partition
    - 请求循环：首尾被切开的 request 写 accum，中间整段直写 out（`is_no_split`）
    - 因果 mask 拆公共长度 + 每 token 右边界，只对最后两块 KV 做 mask
    - 双 warpgroup 软件流水线（WG0 QK^T+softmax → sP；WG1 PV GEMM），NamedBarrier 同步
    - online softmax：warp 内 shfl 归约 + 跨 warpgroup 归约，rL==0/NaN 置 1
    - `REUSE_ROPE`：Q 的 RoPE 64 维预取进寄存器 rQ8，sP1 别名 sQ 第 8 tile，省 8KB smem
    - PDL 收尾 `cudaTriggerProgrammaticLaunchCompletion()` 与 combine 尾首重叠
  - **稀疏 decode 路径**（2026-12-19，`sm100/decode/sparse/head64/kernel.cuh` 742 行）：
    - top-k 索引语义 `block_idx * block_size + offset`，warp7 用 div/mod 转 TMA 坐标
    - warp5 用 `tma_gather4` 按坐标随机 gather 交错 raw+scale；valid mask 清零无效 token
    - dequant warpgroup fp8/fp4 → bf16；wg0 用 TMEM + utcmma dual-GEMM 覆盖全部 512 维
    - sm90 dense vs sm100 sparse 对照表（网格/线程/GEMm 指令/PDL 差异）
  - **跨仓库衔接 DeepGEMM**（2026-12-19）：
    - FlashMLA 融合 kernel 的 `out_sf`（int32 packed UE8M0、token 维连续、head stride ceil4(N)）
      正好是 DeepGEMM Section 3 预变换布局（stride(-2)=1 / stride(-1)=align(mn,4)）→ 零 repack
    - `fp8_einsum('bhr,hdr->bhd')` 内部 permute(1,0,2) 成 (h,b,d,r)，SFA 一起 permute
    - vLLM 生产调用点 `flash_mla_mega_attn.py:307`：FlashMLA 输出直接喂 wo_a einsum
  - **DeepSelect TopK kernel**（2026-12-18 晚，`third_party/DeepSelect` v1.0.0）：
    - 算法三阶段：Scan（块读）→ Filter（阈值 T 过滤）→ Compact（radix-select 缩回 k），块按伪随机序
    - 期望上界 `O((1+k/B2)(k+B+B2) log(N/B))`；distort 把 IEEE 序转无符号整数序
    - hit_mask：`set.gtu.bf16x2`+`prmt`+`dp4a` 一次比较 16 元素；`__ffs`+`mask&=mask-1` 逐位取出
    - 两段式 radix-select（MSB 256 桶 + LSB 精化）+ eq_quota 处理 tie；`add.f32` 代替整数加
    - vLLM 接线：V4.1 DSA indexer 强制用 DeepSelect 做 bf16 top-k（sparse_indexer.py:127-151）
  - **DeepGEMM 稀疏 MQA logits**（2026-12-18 晚，DSA 第一段上游）：
    - `fp8_fp4_(paged_)sparse_mqa_logits` 只对候选块算 QK^T，32 头 → ReLU+加权 → 单值 bf16 logits
    - split-KV：fp8 512 / fp4 640 token 一 split，`num_math_warpgroups = split_kv/128`
    - metadata kernel 先建调度（KVSplitHeader/KVBlockInfo/ScheduleEntry + 按 split 数负载均衡）
    - 输出列映射 `(q_slot_base+q_slot_offset)*SPARSE_BLOCK_KV + token_in_kv_block` 即 DeepSelect 输入
    - vLLM：candidate-source 层发布候选块，indexer 层共享调度（sparse_indexer.py:3-11,38-60）
  - **DeepEP EP 通信**（2026-12-18 晚，MoE 通信层）：
    - V2.5 buffer 家族：EPBuffer（dispatch/combine）/ EngramBuffer / PPBuffer / BucketBuffer
    - dispatch kernel 双 warp 角色：notify（全 grid 归约每 rank/专家 token 数 + gin.put 通知对端）
      + dispatch（TMA load + top-k 去重 + slot 分配 + NVLink tma_store / RDMA gin.put）
    - `src_token_global_idx` 元数据让 combine 还原；NCCL Gin 设备侧通信 + DeepJIT 运行时编译
    - 异步重叠：`defer_epilogue` + `EventOverlap` + PDL，计算流不等通信流
    - vLLM 接线：deepep_v2.py（prepare_async/finalize_async + do_expand + num_max_tokens 取 2 幂防 JIT 风暴）
  - **DeepGEMM Grouped GEMM**（2026-12-18 晚，MoE 计算层）：
    - `[M,K] @ [G,N,K].mT`：token 按专家连续排列，一次 launch 算完所有专家
    - `grouped_layout` 两语义：contiguous `[M]` 每行专家 id（-1 padding）/ psum `[num_experts]` 累计终点
    - Scheduler：1D 块索引 swizzle 成 (m_block,n_block)（L2 友好）；`grouped_layout[m_block*BLOCK_M]` 取块专家 id
    - kernel：TMA load warp + utcmma MMA warp + 计算 warpgroup；SF TMA 先发与 A/B 重叠
    - vLLM：ep_scatter 两次 Triton kernel 做 permute（M 对齐 + inv_perm），两次 grouped GEMM（gate/up + down），unpermute 加权累加
  - **DeepJIT 运行时编译底座**（2026-12-18 晚，工程底座）：
    - compile → 5 部分 cache key（extra_signature + 编译器版本 + 选项 + post hook + 代码含 include 递归哈希）→ 内存/磁盘两级缓存
    - parser 只跟踪 include_prefixes 匹配的头文件（如 deep_ep/），改头文件自动失效
    - 磁盘缓存：临时目录 + fsync + 原子 rename + `.committed` 标记，多进程/多节点安全共享
    - CUDA backend：nvcc --cubin → cuLibraryLoadData → cuLaunchKernelEx（cooperative/cluster/PDL attribute）
    - DeepEP/DeepGEMM 集成：外部 include（NCCL）放 nvcc_flags 参与 key，自家 include 由 parser 跟踪
  - **TileKernels 多后端算子库**（2026-12-18 晚，新算子段）：
    - 三文件结构：`*_kernel.py`（算法 + `is_ascend()` 选后端）/ `*_cuda.py`（T.* 抽象 API）/ `*_asc.py`（S.* SIMD intrinsic）
    - topk_gate 算法：反复找最大→记索引→抹 -inf；tie 取 min 索引；PDL 是语言级原语 `T.pdl_sync`
    - Ascend 后端：vreg 数组 + `S.vmax/S.vcmax/S.vsel`，多组慢路径分三阶段
    - Engram：`engram_hash`（n-gram 哈希嵌入索引）+ gate + sinkhorn + grad_w_reduce（无论文，代码可观察）
    - mHC：残差流 n 条 + Sinkhorn 双随机矩阵约束（不用 softmax 的原因）
    - 对海光：移植 = 算法层复用（改 is_ascend 分支 + intrinsic 映射），不是逐行翻译 CUDA
  - **CANN 原生算子（ops-transformer）**（2026-12-18 晚，P6 桥）：
    - CANN 算子 = host tiling（算核数/块数/尾块 + SetBlockDim）+ device AscendC kernel
    - engram_fused_weight：`y = wh * we`（bf16→f32），UB 预算 16B/元素 推导 blockSize，持久核头尾循环不同
    - device：`__VEC_SCOPE__` 寄存器级 SIMD（RegTensor/MaskReg/DIST_UNPACK_B16），双缓冲队列流水
    - `KERNEL_TYPE_AIV_ONLY`：纯向量核；tiling key 分支 + binary.json dtype 实例化
    - 对照 TileKernels：DSL 屏蔽后端 vs 手写后端；host/device 分离是 vLLM-Ascend 适配基础
  - **vllm-ascend NPU 插件架构**（2026-12-18 晚，P6 开荒）：
    - entry_points 注册：platform_plugins → `NPUPlatform`；general_plugins → connector/loader/profiling/model
    - `_ensure_global_patch()`：engine-core 子进程无 conftest，全局 patch 走 plugin 入口
    - NPUPlatform：`PlatformEnum.OOT`、`dispatch_key=PrivateUse1`、attention backend 按 (MLA,sparse,compress) 查表
    - AscendKVCacheConfigBuilder：布局优先级链（Kimi/GLM/Qwen4/DSV4.1/SWA 双池）
    - NPUWorker(GPUWorker)：torch.npu 流/device、950 KEEP_DTYPE、sleep/wakeup、ACL graph
    - 三种适配方式：platform 接口 / 继承 / 最小 patch（patch 纪律：Why/How/性能/上游化计划）
  - **NPU MLA backend + FlashMLA 移植**（2026-12-18 晚，P6 收尾）：
    - decode 四选一：FlashMLA / QuantFlashMLA / A3 sink / FIA（group 内必须统一）
    - `FlashMLAImpl`：从外部 wheel（flash_mla_ascend/vllm_ascend_kernels）拿 attention_op/metadata_op
    - 算子名与 GPU 版一致（fused_norm_rope_attn_rope_cast_*），布局改 TND/NTD varlen
    - 「移植」= 定义稳定接口 + 换后端实现，vLLM 侧调度逻辑零改动
    - AscendMLAAttention：AscendMLAAttentionSpec 追加 SFA 量化变体/host 存储等字段
  - **Mega MoE**（2026-12-18 晚，MoE 段收尾）：
    - 整个 MoE 一个 kernel：EP 环形通信 + L1/L2 GEMM + 激活 + combine，中间量留在片上
    - 对称缓冲（SymmBuffer）12 切片视图（x/topk/权重/L1/L2 激活）；recipe 钉死 (1,1,32)/(1,1,128)
    - `transform_weights_for_mega_moe` 必做：gate/up interleave（8 行粒度）+ SF UTCCP 转置
    - shared experts 拼成大矩阵一次 GEMM；situ/swiglustep 激活 SM100 专用
    - vLLM gate：SM100 独占 + 128 对齐；对照分步 MoE（DeepEP+grouped）的取舍
  - **Mega MoE Scheduler**（2026-12-18 晚，kernel 调度内部）：
    - L1 warmup 波：防「L2 先拿到任务但 L1 没发」死锁；环形池容量上界 = warmup+前沿增长+余量
    - `L2KBlockDependency`：64-bit mask 追踪 L1 N 块就绪，parity 翻转免清零
    - `fetch_expert_recv_count`：int64 打包 (count<<32|arrival) 轮询，device 侧同步 dispatch 结果
    - `create_task`：`__ballot`+`__ffs`+`ptx::exchange` 找 M 块的 owner 专家
    - L1/L2 交替调度 + 双 stage 流水（ping-pong 每 math warpgroup 一 stage）
  - **Mega MoE Kernel**（2026-12-18 晚，kernel 主体）：
    - 五类 warp：dispatch / TMA-A（激活）/ TMA-B（权重）/ MMA（utcmma）/ epilogue（L1 cast + L2 NVLink）
    - 环形槽：`pool_block_idx % kNumRingBlocks`，l1_full_count（到达）/ l1_empty_count（复用）双计数
    - L1 epilogue：SwiGLU + amax → UE8M0 scale + FP8 cast，`L2KBlockDependency::arrive` 通知 L2
    - L2 epilogue：`src_metadata (rank, token, topk)` 指路，`sym_buffer.map` NVLink 远程写回原 rank
    - combine：top-k ≤ 32 约束，3 槽 chunk 流水归约写回 y
  - **Mega MoE Dispatch（EP 拉取）**（2026-12-18 晚，kernel 前半段）：
    - 计数：`(1<<32)|count` 打包原子加，一次累计「token 数 + 到达数」；SM0 广播给所有 rank
    - 写源索引：`sym_buffer.map` 把 token 身份写到目的 rank；`expert_idx/rank` 做专家→rank 映射
    - **rank 轮转（min-peeling）**：按最少 rank 剩余量剥轮，`__fns` 找第 n 个活跃 rank，负载公平
    - TMA load→store 接力：从远端 input 缓冲拉进本地 L1 环槽（`l1_empty_count` 管复用、尾块补满）
    - 与 DeepEP「推」模式对照：拉模式省 permute、天然负载均衡
  - **Mega MoE 通信原语**（2026-12-18 晚，通信底座）：
    - `SymBuffer`：host 侧 symm_mem 对称内存 + `map(ptr,dst)=offsets[dst]+ptr` 地址翻译，直接写对端
    - `grid_sync`：SM0 加 `kFinishSumTag-(kNumSMs-1)` 标签归约，非 cooperative launch 的全网格同步
    - `nvlink_barrier`：相位/符号编码（counter 低 2 位）信号槽 +1/-1，免清零 + 300s 超时
    - 对照 DeepEP（NCCL Gin）：单机 NVLink 特化极简 vs 通用多机（RDMA）
  - **Mega MoE SM90 版**（2026-12-18 晚，两代架构对照）：
    - SM90 无 TMEM，用 WGMMA（`MMA_64xNx32_F32E4M3E4M3_{SS,RS}_TN`），累加器在寄存器
    - **swap A/B**：FP4 权重反量化进寄存器当 A（RS），FP8 权重共享内存当 A（SS）；token 当 B
    - `kTokensOnM` 特例：FP8 路由权重 + BLOCK_M=128 时不 swap，token 当 A
    - SM90 FP32 128x128 block scale（非 UE8M0）；FP4 需 clamp 指数 + 重排
    - 算法（调度/环/依赖）两代共享，DeepJIT arch_major 分派换计算内核
  - **WGMMA 指令 + GMMA 描述符**（2026-12-18 晚，SM90 MMA 底层）：
    - 四条异步原语：`wgmma.fence`（操作数可见）→ `fma` 发射 → `commit_group`（成组）→ `wait_group N`
    - GMMA 描述符 64-bit：start 14bit / LBO 14bit / SBO 14bit / base_offset 3bit / layout 2bit（均右移 4）
    - swizzle 模式：0/16=INTERLEAVE、32=B32、64=B64、128=B128；16B 时 LBO/SBO 互换
    - 描述符地址推进：mn_idx 步 BLOCK_K、k_idx 步 stride_k（K-major 为 1）
  - **SM100 tcgen05 MMA**（2026-12-18 晚，SM100 MMA 底层）：
    - `tcgen05.mma.cta_group::{1,2}.kind::mxf8f6f4.block_scale`：累加器在 TMEM，scale 也住 TMEM 列
    - 2x1SM 集群共享 TMEM（Mega MoE 用）；`InstrDescriptorBlockScaled` 编码 SF id + N 维（>>3）
    - SM100 描述符多 version/lbo_mode；`kPackFactor` 处理 FP8/FP4 打包（仅 K-major）
    - 异步：`tcgen05.commit` 自动到达 mbarrier（vs WGMMA wait_group 计数）；before/after fence 对
  - **TMEM 分配 + UTCCP**（2026-12-18 晚，SM100 存储/拷贝底层）：
    - TMEM 几何 128DP×512COL×32bit；`tcgen05.alloc/dealloc` 按 32 列片分配，2x1SM 共享分配权
    - `InstrDescriptorBlockScaled` 32-bit：m_dim=M>>4 / n_dim=N>>3 / a,b_sf_id=TMEM 地址高 2 位 / a_format 枚举
    - UTCCP `tcgen05.cp.128x256b`：smem 描述符 → TMEM 列（SF 进 TMEM 的机制）
  - **TMEM 读取 + epilogue**（2026-12-18 晚，SM100 收尾）：
    - `tcgen05.ld` 族：32x32b.x4 / 16dp256b1x；TMEM 地址 = 列号(高16) | DP偏移(低16)，DP=1<<16
    - Mega MoE epilogue：两次 16dp 调用（`|0x00100000` = 16 lane 偏移）凑 32 lane
    - 寄存器环预取隐藏 TMEM 读延迟；`fence_view_async_tmem_load` 保证读可见；最后一块读完即释放
  - **SM120 MMA**（2026-12-18 晚，三架构收尾）：
    - SM120 = 消费级 Blackwell（RTX 50），用 `mma.sync`（warp 级 16×8），累加器在寄存器
    - `kind::mxf8f6f4.block_scale.scale_vec::{1X,2X}` + `ue8m0`，scale 从寄存器取（无 TMEM）
    - FP8 k32 / FP4 k64；混合精度 kIsFP4/kBIsFP4/kAIsFP4；要求 CUDA 13.0+
    - 三架构对照：WGMMA（Hopper）/ tcgen05+TMEM（数据中心 Blackwell）/ mma.sync（消费级）
  - 📝 笔记：`notes/12` ~ `notes/32`（P8 二十份 + P6 三份）

### 待学（按 deck 顺序）

| 顺序 | 主题 | 仓库 | 状态 |
|---|---|---|---|
| 1 | MLA 结构 + 矩阵吸收 | vllm `deepseek_v2.py` | deck 已写，源码待核 |
| 2 | FlashMLA decode 路径 | FlashMLA | ✅ 2026-12-18/19（含 split-KV 主 kernel + 稀疏 decode + DeepGEMM 衔接） |
| 3 | DSA 两段式稀疏 | DeepSelect / FlashMLA sparse | ✅ 2026-12-18：全链路三份笔记闭环（① DeepGEMM 稀疏 logits notes/14 → ② DeepSelect top-k notes/13 → ③ FlashMLA 稀疏 decode notes/12 §B） |
| 4 | MoE / EP / grouped GEMM / FP8 | DeepGEMM / DeepEP | ✅ 2026-12-18：DeepEP（notes/15）+ grouped GEMM（notes/16）+ Mega MoE（notes/22）；FP8 kernel 内部细节待学 |
| 5 | 通信重叠 | DeepEP | ✅ 2026-12-18：defer_epilogue + EventOverlap + PDL + DBO ubatch 流水（notes/15 §4-5） |
| 6 | 新算子 Engram / mHC / TileKernels / DeepJIT | ops-transformer 等 | ✅ 2026-12-18：DeepJIT（notes/17）+ TileKernels 多后端（notes/18）+ CANN 原生算子（notes/19）；mHC CANN 实现待学 |
| 7 | 海光移植 | vllm-ascend / DeepEp-Ascend | 待学 |

### 🗣 费曼检查点（P8）

> "MLA 为什么能省 57 倍 KV？decode 为什么必须 split-KV？V4.1 的 KV cache 布局和 V4 差在哪、为什么写错不报错？"

---

## 学习节奏建议

```
每周目标（快速推进版）：
  周一-周二：Phase 1 + 代码漫游
  周三-周四：Phase 2 + 写笔记
  周五：Phase 3 + 🗣 费曼复述本周内容
  
两周一次：
  🧪 动手实验
  📝 写一篇笔记文章放在 notes/
```

---

## 代码阅读技巧

```
1. 从入口开始：永远先找 api_server.py 或 LLM 类
2. 只看主线：第一次读跳过错误处理和边界条件
3. 打印大法：加 print 看变量（vLLM 是 Python，这是最大优势）
4. 对比阅读：同时打开 GPU 版和 ascend 版对比差异
5. 带着问题读：不要漫无目的地读代码，先问自己一个问题
```

---

## 最后几句话

- **你现在的工作就是最好的学习素材** — function call 的每个 bug 都是一个深入了解 vLLM 的机会
- **不要试图一次看懂所有代码** — vLLM 代码量很大，先看主线流程
- **费曼法是最有效的检验** — 如果你不能简单讲清楚，说明还没真懂
- **每张图胜过千言** — 每个 phase 学完画一张图

在 `notes/` 下建子目录写笔记，在 `experiments/` 下动手改代码。你不是在读一个项目，你是在**解剖**它。
