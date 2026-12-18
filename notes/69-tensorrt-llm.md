# TensorRT-LLM：第五框架视角（attention 后端 + executor 分层）

> 仓库：`third_party/TensorRT-LLM`（main，HEAD aa844ba091）
> 定位：主流推理引擎的**第五个视角** —— NVIDIA 官方 TensorRT-LLM。
> 学习方式：只走一条线：**attention 后端注册（GetAttentionBackend）→ Attention 类 →
> executor 分层（GenerationExecutor）→ 与 vLLM/SGLang 的对照**。
> 行号全部对照 `tensorrt_llm/_torch/attention/backends/utils.py` +
> `tensorrt_llm/llmapi/engine_client/executor.py` 核验。
> 🖼 配图：[图 31](35-diagrams.md)（四框架×四维度，可延伸为五框架）、[图 28](35-diagrams.md)（项目全景）

---


## 0. 一句话结论

TRT-LLM 的 PyTorch 前端（`_torch`）用**显式后端注册**选 attention 实现：
`get_attention_backend(名字)` 按字符串分派 `VANILLA` / `TRTLLM` / `FLASHINFER` 等类，
再交给 `Attention` nn.Module 用。执行层是 **`GenerationExecutor`（ABC）**：
`submit(request) → GenerationResult` 的异步生成器模型 —— 与 vLLM 的 EngineCore 同步
step、SGLang 的事件循环都是不同形态的「引擎外壳」。

---

## 1. attention 后端注册（backends/utils.py:37-64）

```python
def get_attention_backend(backend_name: str, sparse_params=None) -> Type[AttentionBackend]:
    from .trtllm import TrtllmAttention        # 延迟导入防循环
    backend_name = backend_name.upper()
    if backend_name == "VANILLA":
        return get_vanilla_sparse_attn_attention_backend(...) if sparse_params else VanillaAttention
    elif backend_name == "TRTLLM":
        return get_trtllm_sparse_attn_attention_backend(...) if sparse_params else TrtllmAttention
    elif backend_name == "FLASHINFER" and IS_FLASHINFER_AVAILABLE:
        from .flashinfer import FlashInferAttention
        ...
```

- **按字符串注册**：`config.attn_backend`（"TRTLLM"/"VANILLA"/"FLASHINFER"…）→ 类。
- **sparse_params 分叉**（每个后端两个变体：dense / sparse）。
- 延迟导入（`from .trtllm import ...` 在函数内）—— 防模块循环依赖。

**Attention 类**（attention.py:538）：`self.attn_backend = config.attn_backend`（:799）→
`attn_cls = get_attention_backend(...)`（:808）→ 组合成 nn.Module。RoPE fusion、
output gate、GQA decode 等都是**后端能力开关**（:581-591 文档串）。

---

## 2. executor 分层（engine_client/executor.py:80-114）

```python
class GenerationExecutor(ABC):                     # :80
    def submit(self, request: GenerationRequest) -> GenerationResult:   # :114
        ...
```

- **异步生成器模型**：`submit` 返回 `GenerationResult`（可迭代/await 的句柄），
  不是「一步 schedule 一次」。
- **旧路径已迁移**：`tensorrt_llm/executor/executor.py` 现在是 **compat shim**
  （36 行，只 re-export + warning）—— 真实现在 `llmapi/engine_client/executor.py`。
- `CppExecutorError`（:69）：C++ 引擎（TRT engine）与 Python 前端之间的错误边界。

---

## 3. 对照：五框架的「引擎外壳」

| 框架 | 引擎外壳 | 调度形态 | attention 选择 |
|---|---|---|---|
| vLLM | EngineCore.step（同步循环） | 每步 schedule | 硬编码/查表（platform） |
| SGLang | 事件循环 + forward_mode | 每事件迭代 | 查表（platform.py） |
| llama.cpp | 无（用户组 batch） | 用户手动 | 单一 kernel |
| lmdeploy | TurboMind / PyTorch 双引擎 | 各有 | runner 矩阵 |
| **TRT-LLM** | **GenerationExecutor（ABC，submit/await）** | **异步生成器** | **字符串注册 + 后端类** |

> 一句话：TRT-LLM 把「引擎」抽象成 **ABC + submit/await 异步接口**（面向用户 API），
> 把「attention 实现」抽象成**字符串注册表**（面向硬件能力）—— 与 vLLM/SGLang 的
> 查表选后端思路相近，但 API 形态更「库化」（不暴露 step）。

---

## 4. 🗣 费曼检查点（TRT-LLM）

1. `get_attention_backend` 怎么选后端？为什么延迟导入？
2. `Attention` 类怎么和后端组合？RoPE fusion 为什么是「后端能力」？
3. `GenerationExecutor.submit` 返回什么？和 vLLM 的 step 模型差在哪？
4. 为什么 `tensorrt_llm/executor/executor.py` 是 shim？（迁移信号）
5. 五框架的「引擎外壳」各是什么形态？
6. 字符串注册表 vs 查表（platform.py）的异同？

## 5. 遗留问题（下次继续）

- [ ] TRT-LLM 的 C++ engine（TRT engine + plugin）与 Python 前端的边界
- [ ] `_torch/pyexecutor` 的调度实现
- [ ] 五框架完整对照总结
- [ ] P7 面试复述
