# sgl-kernel-xpu：SGLang 的 Intel XPU kernel 库（硬件后端矩阵第三极）

> 仓库：`third_party/sgl-kernel-xpu`（main，HEAD 8092c92）
> 定位：SGLang 的**硬件后端矩阵**第三极（NVIDIA / Ascend / **Intel XPU**）——
> 与 sgl-kernel-npu（notes/85）对照。
> 学习方式：只走一条线：**定位（Intel XPU 官方 kernel）→ 按架构编译的算子 →
> 与 sglang hardware_backend/xpu 接线 → 三硬件对照**。
> 🖼 配图：[图 31](35-diagrams.md)（八框架总览）、[图 43](35-diagrams.md)（SGLang MoE 后端矩阵，对照用）

---


## 0. 一句话结论

sgl-kernel-xpu 是 SGLang 在 **Intel XPU**（Arc 等）上的官方 kernel 库：
按 **GPU 架构代际编译**（Xe20 / Xe35），覆盖 FMHA（Flash-MLA 风格 decode/prefill）、
GroupGEMM（MXFP4/W4A16/W8A16）、LoRA（Chunked SGMV）、Hadamard 变换等。
SGLang 的 `hardware_backend/xpu/` 通过 scratchpad patch 与之兼容 ——
**与 sgl-kernel-npu 一起构成「SGLang × 三硬件」的 kernel 矩阵**。

---

## 1. 定位（README 核验）

> "official kernel library of the SGLang framework for Intel XPU, which delivers
> high-performance, production-ready compute primitives on Intel XPU platforms."

- 安装需 Intel GPU 驱动 + oneAPI（`source setvars.sh`）。
- 目前仅源码构建。

---

## 2. 按架构代际编译（src/ 核验）

```
src/
├── FMHADecodeXe20.cmake / FMHADecodeXe35.cmake    # decode 分架构
├── FMHAPrefillXe20.cmake / FMHAPrefillXe35.cmake  # prefill 分架构
├── GroupGemmMxfp4W4A16Xe35.cmake                  # 量化 GEMM
├── GroupGemmW4A16Xe20.cmake / GroupGemmW8A16Xe20.cmake
├── ChunkedSgmvLoraExpandFwd / ShrinkFwd.cmake     # LoRA
└── GateUpLoraBFwd.cmake
```

- **Xe20 / Xe35**：按 Intel GPU 架构代际编译不同 kernel（如 FMHA decode/prefill、
  GroupGEMM）—— 与 NVIDIA 的 SM90/SM100 分架构编译（notes/27-32）同思路。
- **算子覆盖**：FMHA（attention）、GroupGEMM（MoE/量化）、LoRA（chunked SGMV）、
  Hadamard 变换（量化预处理）。

---

## 3. 与 SGLang XPU 后端接线

```python
# sglang/srt/hardware_backend/xpu/xpu_scratchpad_patch.py:17-30
# - 兼容当前与未来 sgl-kernel-xpu 版本
# - 若 sgl-kernel-xpu 定义 _XPU_GRAPH_SAFE = True，patch 自动生效
# - 若未来重构移除 _get_moe_ws / _get_gdn_workspace，patch 需同步
```

- 与 NPU 侧（notes/85）一样：**框架侧按需 import + 兼容层**。
- scratchpad patch 解决「XPU 后端与 kernel 库版本兼容」—— 框架适配的细节。

---

## 4. 对照：SGLang × 三硬件 kernel 矩阵

| 硬件 | kernel 库 | 编译方式 | 架构代际 |
|---|---|---|---|
| NVIDIA GPU | sgl-kernel（同仓） | CUDA | SM90/SM100/SM120 |
| Ascend NPU | **sgl-kernel-npu**（notes/85） | Ascend C + CANN | — |
| Intel XPU | **sgl-kernel-xpu**（本篇） | SYCL/oneAPI | **Xe20/Xe35** |

> **一句话**：同一框架（SGLang）三种硬件三套 kernel 库 —— **框架不变、kernel 全换**
> （与 notes/87 的 DeepEP 移植范式一致）。这是「推理框架的硬件后端矩阵」的完整图景。

---

## 5. 🗣 费曼检查点（sgl-kernel-xpu）

1. sgl-kernel-xpu 的定位？（SGLang 的 Intel XPU 官方 kernel 库）
2. 为什么按 Xe20/Xe35 分架构编译？（不同代际 ISA 不同）
3. 覆盖哪些算子？（FMHA/GroupGEMM/LoRA/Hadamard）
4. SGLang 怎么接它？（hardware_backend/xpu + scratchpad patch 兼容）
5. 三硬件矩阵是什么？（NVIDIA/Ascend/XPU 三套 kernel 库）
6. 和 notes/87 的移植范式什么关系？（框架不变、kernel 全换）

## 6. 遗留问题（下次继续）

- [ ] FMHA 在 Xe 上的实现（与 CUDA FlashMLA 对照）
- [ ] scratchpad patch 的细节
- [ ] 三硬件完整对照表
- [ ] P7 面试复述
