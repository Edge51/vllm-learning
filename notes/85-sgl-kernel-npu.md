# sgl-kernel-npu：SGLang 的 Ascend NPU kernel 集合（算子层导览）

> 仓库：`third_party/sgl-kernel-npu`（main，HEAD d9f05897）
> 定位：Ascend 生态的**内核层**补全 —— SGLang 在 NPU 上用的 CANN 算子集合
> （与 vllm-ascend/mxllm 的插件层互补：那些是平台适配，这是具体算子）。
> 学习方式：只走一条线：**仓库结构 → 算子目录全景 → 与 SGLang NPU backend 的接线 →
> 与 vllm-ascend 的对照**。
> 行号全部对照 `sglang/srt/hardware_backend/npu/` 的 import 核验。
> 🖼 配图：[图 7](35-diagrams.md)（vLLM-Ascend 插件架构，对照用）、[图 31](35-diagrams.md)（八框架总览）

---


## 0. 一句话结论

sgl-kernel-npu 是 SGLang 在 **Ascend NPU 上的算子库**（CANN 实现）：`csrc/` 下几十个
CANN 算子（attention/activation/alloc/norm/rope…），Python 侧 `sgl_kernel_npu.operators.*`
导出。SGLang 的 `hardware_backend/npu/`（NPU 硬件后端）按需 import 它们（如
`dsv4_memory_pool.py` 用 `rms_norm`、`dsv4_rope.py` 用 `inplace_partial_rotary_mul`）——
**这是 SGLang 的「kernel 矩阵」在 Ascend 上的对应物**（对比 notes/43 的 GPU runner 矩阵）。

---

## 1. 仓库结构

```
sgl-kernel-npu/
├── csrc/        # CANN 算子（op_host tiling + op_kernel AscendC）
│   ├── attention/    # ada_block_sparse / chunk_gated_delta_rule / kv_quant_sparse_attn...
│   ├── activation/ alloc_extend/ norm/ rope/ sampler/ ...
├── python/      # sgl_kernel_npu.operators.* 导出
└── benchmark/ cmake/ include/ docs/
```

- **算子覆盖面**：attention（稀疏/量化）、activation、norm（rms_norm）、rope、
  mem_cache（KV 池）、sampler（token bitmask）、hyper_conn（mHC，DeepSeek V4）等。

---

## 2. 与 SGLang NPU backend 的接线（hardware_backend/npu/）

```python
# dsv4_memory_pool.py:23-28
from sgl_kernel_npu.operators.mem_cache import (...)
from sgl_kernel_npu.operators.norm import rms_norm

# dsv4_rope.py:158
from sgl_kernel_npu.operators.rope import inplace_partial_rotary_mul

# dsv4_mhc.py:32
from sgl_kernel_npu.operators.hyper_conn import mhc_pre_dpskv4
```

- SGLang 的 NPU 后端（`hardware_backend/npu/`）把算子当**黑盒** import：
  算子实现（CANN）在 sgl-kernel-npu，调度/布局逻辑在 sglang 侧。
- `dsv4_*` 命名 = DeepSeek V4 在 NPU 上的专用实现（KV 布局/内存池/mHC/RoPE）。

---

## 3. 对照：Ascend 生态三层的 kernel 分工

| 仓库 | 层 | 职责 |
|---|---|---|
| vllm-ascend / mxllm | **平台适配** | NPUPlatform 注册、worker/调度集成 |
| ops-transformer | 算子（部分） | CANN 原生算子（Engram 等） |
| **sgl-kernel-npu** | **算子（SGLang 专属）** | SGLang NPU 后端 import 的 CANN 算子 |
| TileKernels | 算子（TileLang 多后端） | 含 Ascend 后端 |

> **一句话**：sgl-kernel-npu 补上「SGLang × Ascend」这一格 —— 与 vllm-ascend
> （vLLM × Ascend）对照，两者都是「框架 + Ascend 算子库」的组合，只是服务的框架不同。

---

## 4. 🗣 费曼检查点（sgl-kernel-npu）

1. sgl-kernel-npu 的定位？（SGLang 的 Ascend CANN 算子库）
2. `csrc/` 下算子覆盖哪些类？（attention/activation/norm/rope/mem_cache/sampler…）
3. SGLang 的 `hardware_backend/npu/` 怎么用它？（按需 import 黑盒）
4. `dsv4_*` 系列是什么？（DeepSeek V4 的 NPU 专用实现）
5. 和 vllm-ascend 的分工差在哪？（框架不同：SGLang vs vLLM）
6. 这与 GPU 的 runner 矩阵（notes/43）什么关系？（kernel 矩阵的 Ascend 版）

## 5. 遗留问题（下次继续）

- [ ] 单个 CANN 算子（如 kv_quant_sparse_attn）的 tiling 实现
- [ ] sgl-kernel-xpu（另一个硬件后端）
- [ ] SGLang NPU 与 GPU 后端的完整对照
- [ ] P7 面试复述
