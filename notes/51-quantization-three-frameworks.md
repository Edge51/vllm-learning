# 三框架量化对照：vLLM FP8 / SGLang MXFP8 / llama.cpp q4_0

> 定位：跨框架系列第三条线 —— **量化**。面试高频：「FP8 精度怎么保住」「为什么 llama.cpp 能 4-bit」。
> 对照基于：vLLM v0.34.0（`quantization/fp8.py`）+ SGLang（DeepGemmMoeQuantInfo/MXFP8，
> notes/42-43）+ llama.cpp（q4_0 块布局，notes/46）。
> 🖼 配图：[图 31](35-diagrams.md)（四框架总览）、[图 12](35-diagrams.md)（KV 字节布局，量化相关）、[图 6](35-diagrams.md)（MMA 三架构）

---

## 0. 一句话结论

三个框架对「低精度」的取舍落在三个不同坐标：**vLLM 用 FP8 + 可配置 scale 粒度**
（per-tensor 或 block 128×128，激活 static/dynamic）；**SGLang 走 MXFP8**（微缩放格式，
scale 进张量元数据，DeepGEMM recipe 驱动）；**llama.cpp 用 q4_0 等 GGML 块格式**
（每 32 元素一个 fp16 scale + 4-bit nibble，直接以 4-bit 存内存）。**坐标由目标决定**：
serving 要精度×吞吐（FP8/MXFP8 够用），本地要内存×速度（4-bit 才行）。

---

## 1. 三路对照表

| 维度 | vLLM（FP8） | SGLang（MXFP8） | llama.cpp（q4_0） |
|---|---|---|---|
| 位宽 | **8-bit**（e4m3/e5m2） | 8/6/4-bit（MX 格式族） | **4-bit**（+2/3/6-bit 变体） |
| scale 粒度 | per-tensor 或 **block 128×128**（weight_block_size） | MX 块（每 32 元素）+ UE8M0 | **每 32 元素一个 fp16 scale** |
| 激活量化 | **static/dynamic**（ACTIVATION_SCHEMES，fp8.py:86） | per-token-group 动态 | 无（激活保持 FP16，仅权重量化） |
| 格式来源 | 训练后量化（checkpoint 带 scale） | DeepGEMM recipe 约定 | **GGUF 文件直接存 4-bit** |
| 部署 | 数据中心 serving | 数据中心 serving | 本地/边缘（内存受限） |
| 核心文件 | `quantization/fp8.py` | `DeepGemmMoeQuantInfo.scale_recipes` | `ggml-common.h`（block_q4_0） |

---

## 2. vLLM FP8 的 scale 选择（fp8.py）

```python
ACTIVATION_SCHEMES = ["static", "dynamic"]        # :86
class Fp8LinearMethod:
    def __init__(self, ..., weight_block_size=None, activation_scheme="dynamic", ...):
        if weight_block_size is not None:
            if activation_scheme != "dynamic":
                raise ValueError("block scale only supports dynamic activation...")  # :125-128
        self.weight_block_size = weight_block_size  # :131（None=per-tensor，[128,128]=block）
```

- **两种 scale 粒度**：`weight_block_size=None` → per-tensor（整层一个 scale，
  简单）；`[128,128]` → **每 128×128 tile 一个 scale**（隔离离群值，精度高）。
- **激活两种方案**：`static`（用校准的固定 scale）vs `dynamic`（运行时每 token-group
  算）—— **block-scale 只支持 dynamic 激活**（:125-128），因为静态 scale 无法
  覆盖每块的动态范围。
- **MoE 变体**（:198-206）：FP8 MoE 按需求转 MXFP4（ROCm 上
  `Fp8BlockExpertsAsMxfp4FusedMoE`）—— vLLM 也在向 MX 格式靠拢。
- **KV cache 量化**（Fp8KVCacheMethod）：FP8 KV cache（notes/12 §6 的 V4.1 528B 同源思路）。

---

## 3. SGLang MXFP8 的 recipe 驱动（notes/42-43 回顾）

```python
class DeepGemmMoeQuantInfo(MoeQuantInfo):         # moe_runner/deep_gemm.py:370
    # block_shape（128×128 或 MXFP8 的 32×32）
    # scale_recipes(activation_block_size, hidden_size, ...)  → recipe_a/recipe_b
```

- **MXFP8**：微缩放（Microscaling）格式 —— scale 是**张量元数据的一部分**（MX 块
  每 32 元素共享 8-bit 指数），由硬件（Blackwell）原生支持。
- DeepGEMM 的 `recipe_a/recipe_b` 描述 scale 布局（per-token-group / MX 块 /
  UE8M0）—— 量化格式由 **kernel 的 recipe** 决定，而不是框架硬编码。
- SGLang 的 MoE runner 里：`use_mxfp8` → `scale_block_size = block_shape[1]`；
  激活 `sglang_per_token_group_quant_fp8`（动态，block 128）—— 与 vLLM 的
  dynamic 激活同思路，但权重侧更灵活（MX 或 block）。

---

## 4. llama.cpp q4_0：内存优先的 4-bit（ggml-common.h:213-217）

```c
typedef struct {
    ggml_half d;           // delta：每 32 元素 1 个 fp16 scale
    uint8_t qs[QK4_0 / 2]; // 32 个 4-bit nibble = 16 字节
} block_q4_0;              // 共 18 字节 / 32 权重 = 4.5 bit/权重
```

- **为什么 4-bit**：本地推理的瓶颈是**内存**（7B 模型 FP16 = 14GB，q4_0 = ~4GB）——
  宁可牺牲精度换「能在 8GB 卡/16GB 内存上跑」。
- **只量化权重，不量化激活**（激活保持 FP16）—— 因为推理时激活只在计算中短暂存在，
  不像权重常驻内存。
- 与 vLLM/SGLang 的 FP8 比：**位宽更低、格式更老**（无硬件张量核心原生支持，
  CPU/GPU 靠 dequantize kernel），但**内存收益更大**。

---

## 5. 量化坐标总结

```
位宽：     4-bit ─────────── 8-bit
           llama.cpp q4_0    vLLM FP8 / SGLang MXFP8
目标：     内存优先（本地）  精度×吞吐（数据中心）
scale：    每 32 元素 fp16    per-tensor / block 128 / MX 块
激活：     不量化             static / dynamic
硬件支持： 软件反量化         张量核心原生（FP8/MX）
```

> **一句话**：llama.cpp 为「跑得起来」选 4-bit 块格式；vLLM/SGLang 为「跑得快且准」
> 选 FP8/MXFP8（原生指令 + 精细 scale）。面试被问「为什么不用 4-bit」—— 答
> 「4-bit 精度损失在长上下文/复杂任务不可接受，而数据中心有带宽预算；FP8 + 动态
> scale 是精度/速度的平衡点」。

---

## 6. 🗣 费曼检查点（量化对照）

1. vLLM FP8 的两种 scale 粒度？为什么 block-scale 只支持 dynamic 激活？
2. MXFP8 和 block FP8 差在哪？（scale 位置：元数据 vs 独立张量）
3. llama.cpp 为什么只量化权重不量化激活？
4. q4_0 的 4.5 bit/权重怎么算？为什么本地推理需要 4-bit？
5. 三框架的量化坐标各是什么？（位宽/目标/scale 粒度/激活）
6. 面试答「为什么不用 4-bit」的正确姿势？

## 7. 遗留问题（下次继续）

- [ ] vLLM 的 MoE 量化 oracle（fp8 → mxfp4 重量化路径）
- [ ] SGLang 的 NVFP4（w4a4）路径
- [ ] P7 面试复述
