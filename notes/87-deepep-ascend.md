# DeepEP-Ascend：EP 通信的昇腾移植（HCOMM/UBMEM/URMA + DeepJIT）

> 仓库：`third_party/DeepEp-Ascend`（main，HEAD f5ea304）
> 定位：把 DeepEP（notes/15）、DeepJIT（notes/17）、Ascend 三条线**连起来**：
> DeepEP 的昇腾移植版，API 与 NVIDIA 版对齐，内核用 HCOMM/UBMEM/URMA + DeepJIT 运行时编译。
> 学习方式：只走一条线：**定位（API 对齐 + 昇腾原语）→ 内核结构（ep 的 dispatch/combine）→
> 与 DeepEP 对照 → 与 Ascend 生态对照**。
> 行号全部对照 `csrc/kernels/ep/` + `csrc/comm/` 核验。
> 🖼 配图：[图 9](35-diagrams.md)（EP 推 vs 拉，对照用）、[图 24](35-diagrams.md)（DeepJIT，对照用）

---


## 0. 一句话结论

DeepEP-Ascend = DeepEP 在昇腾 NPU 的移植：**公开 buffer API 与 NVIDIA 版 DeepEP 对齐**
（README 明说），内核用昇腾原语（**HCOMM** 通信、**UBMEM** 片上内存、**URMA** 远端
内存访问）实现 MoE 的 dispatch/combine（EP all-to-all），支持 **FP8 dispatch** 和
**延迟 epilogue**，并通过 **DeepJIT 运行时编译**。**这是「算子/通信库跨硬件移植」的
完整样本** —— API 不变、原语全换。

---

## 1. 定位（README 核验）

- **面向华为昇腾 NPU** 的训练/推理通信库。
- 提供：MoE **dispatch/combine**（EP all-to-all，FP8 dispatch + 延迟 epilogue）；
  PP / CP / DP 的 **Bucket 集合通信**；Engram 远端内存访问（开发中）。
- **公开 buffer API 与 NVIDIA 版 DeepEP 对齐** —— 上层（vLLM/SGLang/DeepInfer）
  换硬件不改代码。
- Ascend C 内核：**HCOMM**（集合通信）、**UBMEM**（统一缓冲片上内存）、**URMA**
  （远端内存访问）完成通信，**DeepJIT 运行时编译**。

---

## 2. 内核结构（csrc/kernels/ep/）

```
csrc/kernels/ep/
├── dispatch.hpp      # 发：token → 目的专家（all-to-all）
├── combine.hpp       # 收：专家结果 → 原 rank（加权合并）
├── prefetch_weights.hpp  # 权重预取
├── reduce_grads.hpp      # 梯度归约（训练侧）
└── lb_get_redundancy_mapping.hpp
```

- **dispatch/combine** 与 DeepEP 的语义一致（notes/15）：dispatch 发 token 到持有所需
  专家的 rank，combine 收回 + 加权。
- **prefetch_weights**：把目标 rank 的专家权重预取到本地 —— 与 DeepEP 的
  weight prefetch（notes/15）对应。
- **csrc/comm/**：HCOMM 的 process_group / topology / stream / barrier 封装
  （topology.cpp:18,134 直接依赖 HCOMM 的 topo_addr_info）。

---

## 3. 对照：DeepEP vs DeepEP-Ascend

| 维度 | DeepEP（NVIDIA） | DeepEP-Ascend（昇腾） |
|---|---|---|
| 硬件 | NVIDIA GPU（NVLink/RDMA） | 昇腾 NPU（HCCS/Clos） |
| 通信原语 | NVLink tma_store / RDMA gin.put | **HCOMM / UBMEM / URMA** |
| 内核语言 | CUDA | **Ascend C** |
| 运行时编译 | — | **DeepJIT**（notes/17 的运行时 JIT） |
| API | 公开 buffer API | **与 DeepEP 对齐** |
| FP8 dispatch | ✅ | ✅ |
| 延迟 epilogue | ✅（defer_epilogue） | ✅ |

> **一句话**：同一个通信库的两种硬件实现 —— **API 不变、原语全换**（CUDA→Ascend C、
> NVLink→HCOMM、手写编译→DeepJIT）。这是「算子移植」的最佳范本：上层零改动，
> 底层全部重写。

---

## 4. 🗣 费曼检查点（DeepEP-Ascend）

1. DeepEP-Ascend 的定位？（DeepEP 的昇腾移植，API 对齐）
2. 用什么昇腾原语？（HCOMM/UBMEM/URMA）
3. dispatch/combine 语义和 DeepEP 一样吗？（是 —— all-to-all 发/收加权）
4. DeepJIT 在这里干什么？（运行时编译 Ascend C 内核）
5. 移植的核心思路？（API 不变、原语全换）
6. 这佐证了什么？（算子库跨硬件移植的范式）

## 5. 遗留问题（下次继续）

- [ ] 单个 dispatch 内核的 Ascend C 实现细节
- [ ] Bucket 集合通信（CP/DP）
- [ ] 与 vllm-ascend/sgl-kernel-npu 的对照
- [ ] P7 面试复述
