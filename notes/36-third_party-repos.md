# third_party 仓库清单与版本

> 更新于 2026-12-19。third_party/ 全部以 git submodule 方式跟踪。
> 新添加的竞品仓库均为 **shallow clone（depth=1，跟踪默认分支最新代码）**，
> 需要完整历史时执行 `git -C third_party/<name> fetch --unshallow`。

## vLLM 生态（固定 0.34 配套版本分支）

| 仓库 | 上游 | 分支/版本 | HEAD |
| --- | --- | --- | --- |
| vllm | github.com/vllm-project/vllm | `releases/v0.34.0`（v0.34.0） | 62d4bc3c7 |
| vllm-ascend | github.com/vllm-project/vllm-ascend | `releases/v0.34.0` | c46695a99 |

- 更新方式：`git submodule update --remote third_party/vllm third_party/vllm-ascend`
- vllm 上游最新已到 v0.35.0 / v0.36.0rc，本仓库按学习配套固定锁定 0.34 系列。

## DeepSeek 算子/配套仓库（独立版本，跟踪各自 main）

| 仓库 | 上游 | 说明 |
| --- | --- | --- |
| DeepEP | deepseek-ai/DeepEP | 专家并行通信 |
| DeepGEMM | deepseek-ai/DeepGEMM | FP8 GEMM |
| DeepSelect | deepseek-ai/DeepSelect | MLA 稀疏选择 |
| FlashMLA | deepseek-ai/FlashMLA | MLA kernel |
| DeepInfer | deepseek-ai/DeepInfer | 推理框架 |
| DeepJIT | deepseek-ai/DeepJIT | JIT 运行时 |
| DeepSpec | deepseek-ai/DeepSpec | 投机解码 |
| TileKernels | deepseek-ai/TileKernels | 多后端 tile kernel |
| DeepEp-Ascend | deepseek-ai/DeepEp-Ascend | EP-Ascend（V1.1） |
| deepseek-recipe | deepseek-ai/deepseek-recipe | 训练/推理配方（0.2.0） |
| mxllm | gitcode.com/InferTurbo/mxllm | 昇腾 MoE 推理引擎 |
| ops-transformer | gitcode.com/cann/ops-transformer | CANN 算子库 |

## SGLang 及其相关仓库（竞品，跟踪 main）

| 仓库 | 上游 | 说明 |
| --- | --- | --- |
| sglang | sgl-project/sglang | 主框架 |
| sglang-omni | sgl-project/sglang-omni | 多模态/Omni |
| sgl-kernel-npu | sgl-project/sgl-kernel-npu | 昇腾 kernel（NPU） |
| sgl-kernel-xpu | sgl-project/sgl-kernel-xpu | XPU kernel |
| sgl-flash-attn | sgl-project/sgl-flash-attn | FlashAttention 分支 |

## 其他主流推理框架（竞品，跟踪 main/master）

| 仓库 | 上游 | 默认分支 | 备注 |
| --- | --- | --- | --- |
| TensorRT-LLM | NVIDIA/TensorRT-LLM | main | 体积大，shallow |
| llama.cpp | ggml-org/llama.cpp | master | — |
| lmdeploy | InternLM/lmdeploy | main | — |
| text-generation-inference | huggingface/text-generation-inference | main | ⚠️ 上游已 archived |
| mlc-llm | mlc-ai/mlc-llm | main | — |
| mlx-lm | ml-explore/mlx-lm | main | Apple 生态 |

## 说明

- 所有新加 submodule 在 `.gitmodules` 中配置了 `branch`，可用
  `git submodule update --remote` 统一拉到各分支最新。
- TGI 已被 HF 归档（2026 年），仅作历史参考；如不需要可
  `git submodule deinit -f third_party/text-generation-inference` 移除。
