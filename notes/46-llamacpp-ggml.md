# llama.cpp / GGML：CPU-first 推理引擎的架构哲学（第三框架对照）

> 仓库：`third_party/llama.cpp`（main，HEAD cecd42194）
> 定位：学习项目的**第三个框架视角** —— 与 vLLM（GPU serving）、SGLang（GPU serving + radix）
> 形成对照：llama.cpp 是 **CPU-first + 图执行 + 量化优先**的推理引擎。
> 学习方式：只走一条线：**ggml_tensor（统一张量）→ ggml_op（计算图节点）→
> q4_0 量化块布局 → backend 抽象 → 与 GPU 框架的哲学差异**。
> 行号全部对照 `third_party/llama.cpp/ggml/include/ggml.h` + `ggml/src/ggml-common.h` 核验。
> 🖼 配图：[图 28](35-diagrams.md)（学习项目全景，三框架视角）、[图 6](35-diagrams.md)（三架构 MMA，GPU kernel 对照）

---


## 0. 一句话结论

llama.cpp 不写 kernel，而是写**计算图**：`ggml_tensor`（统一张量：类型/形状/stride/op/
src）+ `ggml_op`（MUL_MAT/MUL_MAT_ID 等算子节点）组成 DAG，由 **backend**（CPU/CUDA/
Metal/Vulkan…）执行同一张图。量化是**一等公民**（q4_0/q4_K 等块布局直接进 tensor 类型），
不像 vLLM/SGLang 那样「先 FP16/BF16 再量化 kernel」。**同一份图跑所有硬件**是它的核心
设计，代价是失去 GPU serving 框架的批处理/调度优化。

---

## 1. ggml_tensor：统一张量（ggml.h:521-541）

```c
struct ggml_tensor {
    enum ggml_type type;              // F32/F16/Q4_0/Q8_0/Q4_K...（量化类型是一等公民）
    struct ggml_backend_buffer * buffer;
    int64_t ne[GGML_MAX_DIMS];        // 各维元素数
    size_t  nb[GGML_MAX_DIMS];        // 各维字节 stride
                                      // nb[0] = type_size
                                      // nb[1] = nb[0] * (ne[0] / blck_size) + padding
    enum ggml_op op;                  // 这个 tensor 由哪个算子产生
    struct ggml_tensor * src[GGML_MAX_SRC];   // 输入张量（组成 DAG）
};
```

- **量化类型直接是 tensor 的 type**（:522）：`GGML_TYPE_Q4_0`（:221）、`Q8_0`（:227）、
  `Q4_K`（:231）、`Q6_K`（:233）—— 不是「存 FP16 再用 kernel 量化」，而是**内存里就是
  4-bit**。
- **`op` + `src[]`**（:533, :540）：每个 tensor 记录「我是谁算出来的、输入是谁」——
  整个模型前向就是一串 tensor 构成的 DAG（计算图），不是命令式逐 kernel 调用。
- **`nb[]` 的 block 语义**（:527-530）：量化类型下 stride 按 `blck_size` 算 ——
  32 个 4-bit 元素存成一块。

---

## 2. 量化块布局：q4_0（ggml-common.h:213-217）

```c
#define QK4_0 32
typedef struct {
    ggml_half d;           // delta（每 32 元素的 scale）
    uint8_t qs[QK4_0 / 2]; // nibbles / quants（32 个 4-bit = 16 字节）
} block_q4_0;
static_assert(sizeof(block_q4_0) == sizeof(ggml_half) + QK4_0 / 2);
```

- **每 32 个权重一块**：1 个 fp16 scale + 16 字节 nibble = **18 字节 / 32 权重**
  = 4.5 bit/权重（理论 4 bit + scale 开销）。
- 反量化：`dequantize_row_q4_0`（ggml-quants.c:462）从块布局还原 float ——
  与 DeepSeek 的 FP8 block scale（128 元素/scale）思路同源，但**粒度更细（32）+ 位宽更低（4bit）**。
- 这就是「llama.cpp 能在消费级 CPU/内存上跑」的根基：模型权重直接以 4-bit 存在
  内存里，不用先转 FP16。

---

## 3. Backend 抽象：同一张图跑所有硬件

| 层 | 作用 |
|---|---|
| `ggml_backend_t`（ggml-backend.h:27） | 后端句柄（CPU/CUDA/Metal/Vulkan…） |
| `ggml_backend_buffer` | 后端内存（tensor 的 `buffer` 字段指向它） |
| `ggml_backend_tensor_copy`（:73） | 跨后端搬 tensor（host↔device） |
| `ggml_graph_compute` / backend graph | 在某后端上执行整张 DAG |

- **图与执行分离**：图是设备无关的（纯结构），backend 负责把它翻译成具体 kernel
  或被 CPU 解释执行。同一个模型文件（GGUF）在 x86 CPU / Apple Metal / NVIDIA CUDA
  上跑同一张图。
- 对比：vLLM/SGLang 的 kernel 是**手写/模板化**针对特定 GPU 架构（SM90/SM100/SM120），
  换硬件要重写 kernel；llama.cpp 换硬件**只换 backend**。

---

## 4. 三框架哲学对照

| 维度 | llama.cpp | vLLM | SGLang |
|---|---|---|---|
| 目标硬件 | **CPU-first**（+各种 GPU 后端） | NVIDIA GPU（+Ascend/ROCm） | NVIDIA GPU（+Ascend） |
| 计算表达 | **计算图（DAG）** | 命令式 kernel 调用 | 命令式 runner 调用 |
| 量化 | **tensor 类型即量化**（q4_0/q4_K） | kernel 内动态/静态量化（FP8） | runner 矩阵 + DeepGEMM recipe |
| 性能重心 | 单请求低内存、CPU 可跑 | 高吞吐 serving（批/调度） | 高吞吐 + 前缀复用 |
| 调度 | 极简（单序列/小批） | 连续批处理 + PagedAttention | 连续批处理 + RadixCache |
| 扩展方式 | 加 backend | 加 kernel/后端 | 加 runner/dispatcher |
| 典型用户 | 本地/边缘推理 | 数据中心 serving | 数据中心 serving |

> 一句话：**llama.cpp 用「图 + 量化 + 后端」换可移植性；vLLM/SGLang 用「专用 kernel +
> 调度」换吞吐。前者能在笔记本跑 7B，后者能服务千并发 —— 目标不同，架构必然不同。**

---

## 5. 🗣 费曼检查点（llama.cpp / GGML）

1. `ggml_tensor` 的 5 个关键字段是什么？为什么量化类型是 tensor 的 type 而不是后处理？
2. `op + src[]` 怎么组成计算图？和命令式 kernel 调用差在哪？
3. q4_0 的块布局是什么？4.5 bit/权重怎么算出来的？
4. backend 抽象怎么做到「同一张图跑所有硬件」？
5. 三框架（llama.cpp/vLLM/SGLang）的目标与架构差异？
6. 为什么 llama.cpp 不需要「连续批处理」也能用？（场景差异）

## 6. 遗留问题（下次继续）

- [ ] GGUF 文件格式（模型权重 + metadata 的序列化）
- [ ] ggml 的 graph 优化（算子融合/内存复用）
- [ ] llama.cpp 的 K-V cache 实现（与 PagedAttention 的对照）
- [ ] P7 面试复述
