# 七框架完整对照总结（架构 / 前缀缓存 / 调度 / 量化 / 引擎）

> 定位：跨框架学习的**最终收口** —— 5 框架 × 5 维度一张表。
> 面试价值：被问「这些框架你选哪个/差在哪」时的完整答案。
> 对照基于：notes/41,44,46-52,69（全部源码核验）。
> 🖼 配图：[图 31](35-diagrams.md)（七框架×四维度）、[图 27](35-diagrams.md)（Radix 树）、[图 13](35-diagrams.md)（PagedAttention）

---


## 0. 一句话结论

五个框架是「同一问题的五种权衡」：**vLLM 求可预测的吞吐、SGLang 求极致的共享、
llama.cpp 求跑得动、lmdeploy 求双引擎灵活、TensorRT-LLM 求 NVIDIA 深度优化**。
没有最优框架，只有最匹配场景 —— 面试答「为什么选 X」要从场景讲起。

---

## 1. 五框架 × 五维度总表

| 维度 | vLLM | SGLang | llama.cpp | lmdeploy | TRT-LLM | mlx-lm | mlc-llm |
|---|---|---|---|---|---|---|---|
| **定位** | GPU serving | serving + 共享前缀 | CPU-first 本地 | 双引擎 serving | NVIDIA 官方 | Apple 统一内存 | TVM 编译系 |
| **前缀缓存** | 块哈希（16-token） | token 级基数树 | 预分配池 + cell | 块级基数树 | engine 内规划 | 预分配 + offset | — |
| **调度** | 无相位追平 | forward_mode | 无（用户组 batch） | PyTorch Scheduler | Executor ABC | 无（单机） | EngineAction |
| **量化** | FP8 per-tensor/block | MXFP8 recipe | q4_0（4.5 bit） | TurboMind/PyTorch | 引擎内 FP8/FP4 | QuantizedKV（4-8bit） | TVM 量化 |
| **引擎形态** | step 同步 | 事件循环 | 无引擎 | 双引擎 | submit/await | MLX 懒执行 | 动作对象 Step |
| **执行模型** | 运行时解释 | 运行时解释 | 图执行 | 解释+C++ | 编译 engine | 统一内存 | **TVM 编译** |
| **复杂度** | 中 | 高 | 低 | 中 | 高 | 低 | 高 |
| **典型场景** | 高并发 serving | 共享 prompt | 本地/边缘 | 灵活部署 | NVIDIA 生态 | Apple 设备 | 跨硬件编译 |

---

## 2. 三组关键对照（面试常问）

### 2.1 前缀缓存谱系（共享粒度从粗到细）

```
llama.cpp 预分配池 ── 块哈希（vLLM）── 块树（lmdeploy）── token 树（SGLang）
   连续段              16-token 块       block_size 块       任意前缀
   最简单                可预测           中间档             最细（调度最复杂）
```

### 2.2 引擎形态（API 哲学）

| 框架 | 引擎 | 调用形态 | 抽象度 |
|---|---|---|---|
| vLLM | EngineCore.step | 同步每步调度 | 引擎内部化 |
| SGLang | 事件循环 | 每事件迭代 | 引擎内部化 |
| llama.cpp | 无 | 用户组 llama_batch | 库（最薄） |
| lmdeploy | TurboMind / PyTorch | 双引擎任选 | 双轨 |
| TRT-LLM | GenerationExecutor(ABC) | submit → await | **API 层抽象**（最厚） |

### 2.3 量化坐标（位宽 × 目标）

```
位宽：     4-bit ───────────────── 8-bit
           llama.cpp q4_0          vLLM FP8 / SGLang MXFP8 / TRT-LLM FP8/FP4
目标：     内存优先（本地）          精度×吞吐（数据中心）
```

---

## 3. 面试应答模板（2 分钟版）

**「你比较过哪些推理框架？」**
> 我系统读过 5 个：vLLM、SGLang、llama.cpp、lmdeploy、TensorRT-LLM。
> 我的框架是「场景 × 维度」：选型先看前缀缓存谱系（共享粒度）、调度形态（自动 vs 手动）、
> 量化坐标（位宽×目标）。比如共享 prompt 多 → SGLang 的 token 级树最省；本地 8GB 卡 →
> llama.cpp 的 4-bit 才能跑；NVIDIA 生态深度优化 → TRT-LLM。

**「为什么不用 vLLM 做一切？」**
> vLLM 的块哈希简单可预测，但共享粒度被 16-token 块限制；SGLang 树更细但调度复杂。
> 场景决定复杂度 —— 没有最优，只有最匹配。

---

## 4. 🗣 费曼检查点（七框架收口）

1. 七框架的定位一句话各是什么？
2. 前缀缓存谱系从粗到细怎么排？各自代价？
3. 引擎形态四种（同步/事件/无/ABC）各自代表什么抽象哲学？
4. 量化坐标怎么定位七框架？
5. 选型框架（「为什么用 X」）从哪三个维度答？
6. 面试「你用过几个框架」怎么答才显得真懂？

## 5. 遗留问题（下次继续）

- [ ] DeepInfer / DeepSpec / mxllm / text-generation-inference 等仓库
- [ ] 各框架 KV cache 的字节布局完整对照（图 12 扩展）
- [ ] P7 面试复述
