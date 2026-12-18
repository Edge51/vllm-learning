# Day 14b 学习包（自包含，150 分钟）

> 与 Day 1-14 同格式，覆盖**新增题 Q81-Q108**（TRT-LLM / 投机解码 / DeepInfer / vLLM spec_decode / mlx-lm / mlc-llm / TGI / sgl-kernel-npu / DeepEP-Ascend / SGLang-Omni / deepseek-recipe / sgl-kernel-xpu）。
> 这 10 题是「广度 + 系统视角」加分项 —— 面试官问「还了解什么」时的答案来源。

---

## ⏱ 60 分钟流程

| 时间 | 动作 |
|---|---|
| 0-15min | 读「背景」三节（10 题各 2-3 句） |
| 15-25min | 打开 `tensorrt_llm/_torch/attention/backends/utils.py:37` 看字符串注册 |
| 25-35min | **关掉这一页**，自己讲 Q81+Q82+Q83 |
| 35-45min | 对照「参考答案」，漏 ≥2 点回读 |
| 45-55min | 自己讲 Q85-90（速览即可，每题 1 分钟） |
| 60-70min | 讲 Q91-Q92 |
| 70-80min | 讲 Q93-Q94 |
| 80-90min | 讲 Q95-Q96 |
| 90-100min | 讲 Q97-Q98 |
| 100-110min | 讲 Q99-Q100 |
| 110-120min | 讲 Q101-Q102 |
| 120-130min | 讲 Q103-Q104 |
| 130-140min | 讲 Q105-Q106 |
| 140-150min | 讲 Q107-Q108 + 写进 notes/07 复述记录区 |

---

## 📖 背景（10 题速览）

**Q81 TRT-LLM attention 后端**：`get_attention_backend(名字)` 按字符串分派
VANILLA/TRTLLM/FLASHINFER，每后端 dense/sparse 两变体；延迟导入防循环。
`backends/utils.py:37-64`。

**Q82 五框架引擎外壳**：vLLM=step 同步 → SGLang=事件循环 → llama.cpp=无 →
lmdeploy=双引擎 → TRT-LLM=**GenerationExecutor ABC + submit/await**。
`engine_client/executor.py:80-114`。

**Q83 前缀缓存谱系**：预分配池（llama.cpp）→ 块哈希（vLLM）→ 块树（lmdeploy）→
token 树（SGLang）；粒度越细共享越多、调度越复杂。

**Q84 面试选型答法**：三维度（前缀缓存谱系/调度形态/量化坐标）+「没有最优，只有最
匹配场景」。

**Q85 投机解码**：draft 猜 k → target 验证 k+1 → **拒绝采样**保证无损；接受率决定加速。

**Q86 DSpark**：`block_size=7` + `num_anchors=512`（并行预测）；`target_layer_ids`
复用 target 中间层省计算；Markov/confidence head 提升接受率。
`config/dspark/dspark_qwen3_4b.py:10-29`。

**Q87 DeepInfer 异步调度**：DeferredRelease（collect → 下次 release，与 GPU overlap）+
ZOS（调度处理上一步输出，一步 pipeline）。`engine/llm_engine.py:71-102,855-935`。

**Q88 YoCo 截断**：SWA 只看窗口内 → 长 prefix 白算；只重放 `KEEP_TOKENS`
（window + 回退余量，默认 140）。`worker/model_runner.py:113-124`。

**Q89 batch-invariant**：float 归约不满足结合律 → 批组成变→结果微差；开确定性算法，
代价是关 v41f 加速 kernel。`runtime_config.py:58-65`。

**Q90 DeepInfer 定位**：生产框架 = 算子全家桶 + DSpark + 异步调度 + SWA replay +
batch-invariant 的组装；「算子→系统」最后一跳。

**Q91 vLLM spec_decode**：`DraftModelSpeculator.propose`（draft 猜 N token，复用
target attn metadata，hidden_size 可不同）+ `RejectionSampler`（拒绝采样
`min(1,p_t/p_d)` 保分布，早停 `c_i=p_i/p_{i-1}`）。`speculator.py:151` +
`rejection_sampler.py:152`。

**Q92 训练/推理分工**：DeepSpec 训练 draft（DSpark/DFlash/Eagle3 checkpoint）→
vLLM `speculative_config` 加载 + propose/verify；draft 是「小模型猜大模型」。
notes/71 + notes/78 §4

**Q93 mlx-lm KVCache**：MLX 统一内存（无 host↔device 拷贝）→ 无需分页；
`KVCache.update_and_fetch` 预分配 + offset 追加（step=256 扩块）；`keys_and_values`
返回 [:offset]。`cache.py:339-400`。

**Q94 内存模型决定设计**：CUDA 系复杂度源于显存稀缺+多卡（分页/树/池/驱逐）；
mlx-lm 统一内存单机 → 预分配+offset 就够 + 量化 KV（64 组 4-8bit）。notes/79 §4

**Q95 mlc-llm Engine + Action**：TVM 编译系（模型编译成优化 kernels）；`Engine.Create`
（配置 JSON+设备+回调）；`EngineActionObj.Step(estate)` 把每步做什么对象化
（prefill/decode/draft/jumpforward 各一动作类）。`engine.h:55` + `action.h:32`。

**Q96 四种引擎内核**：函数化（vLLM step）/ 事件（SGLang forward_mode）/ 动作对象
（mlc-llm EngineAction）/ 异步（TRT-LLM submit/await）—— 同构引擎循环、四种表达。

**Q97 TGI RadixTrie**：Rust v3 后端的 radix 前缀缓存（注释明说源自 SGLang），
但 **block 对齐**（block_size）+ 叶子按 recency 驱逐（`leaves: BTreeSet<(u64,NodeId)>`）；
`find` 返回 NodeId 做 refcount++。`radix.rs:217-280`。

**Q98 八框架执行模型**：vLLM/SGLang=运行时解释 → llama.cpp=图执行 → TRT-LLM=编译
engine → mlx-lm=统一内存 → mlc-llm=TVM 编译 → **TGI=Rust 服务 + 多后端**。

**Q99 sgl-kernel-npu**：SGLang 的 Ascend CANN 算子库（csrc/ 几十个算子）——
`hardware_backend/npu/dsv4_*.py` 按需 import 黑盒；dsv4 系列 = DeepSeek V4 NPU 专用。
`dsv4_memory_pool.py:23-28`。

**Q100 Ascend 三层分工**：平台（vllm-ascend/mxllm）+ 算子（ops-transformer/
sgl-kernel-npu）+ 框架（SGLang/vLLM）；sgl-kernel-npu 服务 SGLang、vllm-ascend 服务 vLLM。

**Q101 DeepEP-Ascend**：DeepEP 的昇腾移植（API 对齐），内核用 HCOMM/UBMEM/URMA +
DeepJIT 运行时编译；ep 内核 = dispatch/combine/prefetch_weights/reduce_grads。
`csrc/kernels/ep/`。

**Q102 移植范式**：API 不变、原语全换（CUDA→Ascend C、NVLink→HCOMM、手写→DeepJIT）；
上层零改动、底层全重写 —— 算子库跨硬件移植的范式。

**Q103 SGLang-Omni 多阶段解码**：omni/语音/TTS 的 serving runtime，生成拆到**异构
阶段**（ASR→LLM→TTS，计算模式/依赖/资源不同）；runtime 管拓扑/生命周期/传输/集成层/
OpenAI 接口。

**Q104 Omni vs SGLang**：Omni 编排多模型协作、SGLang 执行单模型；支持 TTS/音乐/语音
指令/全双工/端侧 MLX；统一 `/v1/audio/*`。

**Q105 deepseek-recipe**：请求/响应格式转换层 —— 多格式 → 统一 Conversation → prompt
→ tokenize → 输出转回；调用方负责推理/工具/HTTP。`core/src/conversation.rs`。

**Q106 接口层两职责**：格式翻译（recipe）vs 端点编排（Omni）；vLLM api_server 直接
暴露 OpenAI 格式，recipe 让后端「只懂一种格式」也能服务多种 API。

**Q107 sgl-kernel-xpu**：SGLang 的 Intel XPU 官方 kernel 库；按 Xe20/Xe35 分架构编译
（FMHA decode/prefill、GroupGEMM MXFP4/W4A16/W8A16、LoRA、Hadamard）；
`hardware_backend/xpu` 用 scratchpad patch 兼容。

**Q108 三硬件 kernel 矩阵**：NVIDIA=sgl-kernel(CUDA/SM90-100) / Ascend=sgl-kernel-npu
(Ascend C) / Intel=sgl-kernel-xpu(SYCL/Xe20-35) —— 框架不变、kernel 全换（同移植范式）。

---

## 🔍 必读源码位置

| 文件 | 行 | 看什么 |
|---|---|---|
| `third_party/TensorRT-LLM/tensorrt_llm/_torch/attention/backends/utils.py` | **37-64** | 后端字符串注册 |
| `third_party/TensorRT-LLM/tensorrt_llm/llmapi/engine_client/executor.py` | **80-114** | GenerationExecutor ABC |
| `third_party/DeepInfer/deepinfer/engine/llm_engine.py` | **71-102, 855-935** | DeferredRelease / ZOS |
| `third_party/DeepSpec/config/dspark/dspark_qwen3_4b.py` | **10-29** | DSpark 配置 |

---

## ✅ 参考答案（讲完再看）

见 notes/33 速测卡 81-100 的 Answer Key（与上面「背景」一致，含行号）。

---

## 🚦 完成标准（新增 10 题）

- [ ] 28 题都能各讲 1 分钟
- [ ] Q81/Q82 能说出 TRT-LLM 的两个抽象（后端注册 + executor ABC）
- [ ] Q85 能讲清拒绝采样为什么无损
- [ ] Q87 能讲清 ZOS「处理上一步」的含义
- [ ] Q89 能讲清「归约不满足结合律」这个根因
- [ ] Q90 能把 DeepInfer 组装的所有组件串起来
- [ ] notes/07 复述记录区 新增记录

> 这 28 题是「广度加分项」—— 不需要像 47-61 那样深，但每题要有 1 个行号/数字。
