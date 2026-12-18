# 仓库全景导览：DeepSeek 全家桶 + 框架全景（还有哪些值得学）

> 定位：学习项目第三方的**全景地图** —— 已深挖 vs 待深挖，以及
> DeepInfer（DeepSeek 生产推理框架）的定位。
> 行号/特征全部对照各仓库 README 核验。
> 🖼 配图：[图 28](35-diagrams.md)（项目全景）、[图 31](35-diagrams.md)（五框架总览）

---


## 0. 一句话结论

third_party 里有 **DeepSeek 算子全家桶**（FlashMLA/DeepGEMM/DeepEP/DeepSelect/TileKernels/
DeepJIT/DeepSpec，已深挖）+ **DeepInfer**（生产级推理框架，把整套算子 + DSpark 投机解码
+ 异步调度组装起来，**离线推理核心**）+ 主流框架（vLLM/SGLang/llama.cpp/lmdeploy/TRT-LLM，
已深挖）+ 待深挖（mlc-llm/mlx-lm/mxllm/text-generation-inference 等）。

---

## 1. 已深挖 vs 待深挖

| 类别 | 仓库 | 状态 |
|---|---|---|
| DeepSeek 算子 | FlashMLA / DeepGEMM / DeepEP / DeepSelect / TileKernels / DeepJIT / DeepEp-Ascend | ✅ 已深挖（notes/12-18, 22-32） |
| DeepSeek 模型 | deepseek-recipe（训练配方）/ DeepSpec（draft 训练） | ✅ 已深挖（notes/71） |
| DeepSeek 推理 | **DeepInfer** | 🔧 本轮（见 §2） |
| 主流框架 | vLLM / SGLang / llama.cpp / lmdeploy / TensorRT-LLM | ✅ 已深挖（notes/00-70） |
| Ascend 系 | vllm-ascend / ops-transformer / sgl-kernel-npu / sgl-kernel-xpu / **mxllm** | 部分深挖（vllm-ascend ✅；其余待） |
| 其他框架 | mlc-llm / mlx-lm / text-generation-inference / sglang-omni | ⬜ 待深挖 |

---

## 2. DeepInfer：DeepSeek 生产推理框架（README 核验）

**定位**：驱动 DeepSeek 大规模生产服务的推理框架（开源版 = 离线推理核心）。

### 2.1 支持模型与硬件
- 模型：**DeepSeek-V4.1-Flash**
- 硬件：NVIDIA SM100 / Ascend 950（aarch64）

### 2.2 核心特性（= 我们笔记的组装）
| 特性 | 对应我们已学的 |
|---|---|
| 优化 kernel | FlashMLA / DeepGEMM / DeepEP / TileKernels / DeepSelect / TileLang |
| 并行：Attention DP / balanced CP、MoE EP + EPLB | notes/05（DP/CP/EP） |
| **DSpark + confidence-scheduled 验证** | notes/71（投机解码） |
| **SWA bounded replay**（只重放有界后缀，减 prefill） | 新概念（YoCo 类） |
| **异步调度**（CPU 调度与设备执行重叠，零开销） | notes/38（调度）对比 |
| **batch-invariant inference**（不同批组成结果一致） | 新概念（确定性） |
| 确定性采样 / 结构化输出 | notes/15-18（结构化输出） |

### 2.3 关键 env（面试可报）
- `DEEPINFER_ENABLE_MTP_VARLEN=1` —— 开 DSpark draft
- `DEEPINFER_USE_NEXTN_DECODE` —— draft 最大长度（默认 5）
- `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` + `KEEP_TOKENS=140` —— SWA 重放
- `DEEPINFER_BATCH_INVARIANT=1` —— 批不变推理

> **一句话**：DeepInfer = 把整个 DeepSeek 算子栈 + DSpark + 异步调度组装成生产推理引擎 ——
> 我们学过的每个算子在这里都能找到生产位置。这是「从算子到系统」的最后一跳。

---

## 3. 🗣 费曼检查点（仓库全景）

1. DeepSeek 全家桶里哪些已深挖、哪些待深挖？
2. DeepInfer 的定位是什么？（生产框架 vs 算子库）
3. DeepInfer 的 DSpark 支持和 notes/71 是什么关系？
4. SWA bounded replay 解决什么？（decode 长前缀的 prefill 浪费）
5. batch-invariant 是什么意思？为什么重要？（可复现性）
6. 我们学的算子在 DeepInfer 里各自出现在哪？

## 4. 遗留问题（下次继续）

- [ ] DeepInfer 的异步调度实现（CPU/GPU 重叠）
- [ ] SWA bounded replay 细节（YoCo）
- [ ] mxllm（Ascend 云适配 vLLM）—— 与 vllm-ascend 的关系
- [ ] mlc-llm / mlx-lm（编译型推理）
- [ ] P7 面试复述
