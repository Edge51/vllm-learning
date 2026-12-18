# vLLM ↔ SGLang：MoE 计算层完整对照（runner/quant/dispatch 哲学）

> 定位：SGLang 线（notes/42-43）与 vLLM MoE（notes/16）的收口对照。
> 面试价值最高的收尾题：「同样算 MoE，两个框架的架构哲学差在哪」。
> 对照基于：vLLM v0.34.0（`fused_moe/runner/moe_runner.py`）+ SGLang main（`layers/moe/moe_runner/`）。
> 🖼 配图：[图 23](35-diagrams.md)（grouped GEMM）、[图 9](35-diagrams.md)（EP 推 vs 拉）、[图 29](35-diagrams.md)（SGLang 调度）

---


## 0. 一句话结论

两边都走「**路由 → dispatch（发 token 到专家）→ 专家 GEMM → combine（收回加权）**」，
但组织方式相反：vLLM 把 MoE 计算装进 **`MoeRunner` + `MoEKernel` 框架**（monolithic 与
modular 两代 kernel 并存、`_maybe_dispatch/combine` 处理 EP/PCP 并行），SGLang 用
**后端矩阵**（deep_gemm/triton/flashinfer 等 runner，各自声明能力边界 + 资格判定 +
降级链）。**vLLM 重「内核框架的抽象」，SGLang 重「后端可插拔的组合」。**

---

## 1. 顶层流程对照

```
vLLM MoeRunner._forward_impl（moe_runner.py:916）
  ├── gate（可选，融合/独立）
  ├── _maybe_dispatch（EP dispatch / PCP all-gather，:844）
  ├── _apply_quant_method（:606）
  │     ├── monolithic：router_logits 直接进融合 kernel（forward_monolithic）
  │     └── modular：select_experts → forward_modular（topk_weights/ids）
  └── _maybe_combine（EP combine / PCP reduce-scatter，:880）

SGLang runner.run()
  ├── （token dispatcher：EP scatter/gather 在 runner 外）
  ├── 后端矩阵选择（deep_gemm / triton / flashinfer_* ...）
  ├── run() 四路分派（contiguous/masked × bf16/fp8）
  └── 激活量化在 GEMM 之间（SGLang 侧 SwiGLU+quant）
```

---

## 2. 路由与选专家对照

| 维度 | vLLM | SGLang |
|---|---|---|
| 选专家 | `router.select_experts`（:644）→ topk_weights/ids；monolithic 时 logits 直接进 kernel | token dispatcher（standard/EP）预选 topk |
| 路由信息消费 | modular：显式传 topk；monolithic：kernel 内选 | `topk_ids/weights` 传给 runner 的 permute 或 GEMM |
| 共享专家 | `_shared_experts.maybe_forward_async`（多流重叠，:935-939） | runner 配置里处理 |

---

## 3. dispatch/combine 哲学对照（核心差异）

| 维度 | vLLM | SGLang |
|---|---|---|
| 位置 | **runner 内** `_maybe_dispatch`/`_maybe_combine`（EP/PCP 都在 MoE 层处理） | **token dispatcher 层**（standard dispatcher 的 scatter/gather；EP 走 DeepEP） |
| EP 通信 | `get_ep_group().dispatch_router_logits/combine`（naive dispatch） | DeepEP / Mega MoE（runner 外） |
| 序列并行 | `_sequence_parallel_context()` 包住整个 MoE | dispatcher 内处理 |
| 融合 kernel | monolithic（router+GEMM 一体）vs modular（分步）双轨 | runner 矩阵各走各的 |

> **一句话**：vLLM 把「并行（EP/PCP）+ 量化 + 内核」都抽象进 **MoeRunner 框架**，
> 内核可以 monolithic（融合）或 modular（分步）；SGLang 把「通信」放在 **dispatcher**、
> 「计算」放在 **runner 矩阵**，两层的正交组合更自由，但框架更分散。

---

## 4. 内核与量化对照

| 维度 | vLLM | SGLang |
|---|---|---|
| 内核框架 | `MoEKernel`（moe_kernel，quant_method.moe_kernel） | runner 矩阵（deep_gemm/triton/flashinfer） |
| 激活处理 | 融合 epilogue（L1 cast）/ PCP 前预量化（:825-840） | gateup GEMM → SGLang 侧 SwiGLU+quant → down GEMM |
| scale 布局 | `moe_quant_config`（block_shape/scale_swizzle） | `DeepGemmMoeQuantInfo.scale_recipes()` |
| SM120 特例 | —（vLLM 侧走通用框架） | `deep_gemm_sm120`（standard-layout 约束，notes/43） |
| 降级链 | 按 quant_method 选内核（ORACLE 等） | 资格判定 + 显式 NotImplementedError 引导 |

---

## 5. 架构哲学总结

| | vLLM | SGLang |
|---|---|---|
| 设计中心 | **内核框架**（MoeRunner + MoEKernel 抽象） | **后端组合**（runner 矩阵 + dispatcher 分工） |
| 并行处理 | MoE 层内处理（EP/PCP 进 runner） | 分层（dispatcher 管通信，runner 管计算） |
| 内核演进 | monolithic → modular 迁移中（#32567 注释） | 多后端并行，各有能力边界 |
| 扩展方式 | 加 MoEKernel 实现 | 加 runner + 资格判定 |
| 适用 | 需要统一抽象/预测性的场景 | 需要多硬件/多库自由组合的场景 |

> **面试一句话**：vLLM 把 MoE 计算「纵向抽象成框架」（runner+kernel 统一接口），
> SGLang 把 MoE 计算「横向铺成矩阵」（每后端声明能力、自动降级）—— 两者都在解决
> 「同一个 MoE 怎么在不同硬件/量化下高效跑」，只是组织哲学不同。

---

## 6. 🗣 费曼检查点（MoE 计算层对照）

1. vLLM 的 `_forward_impl` 主链路各步做什么？（gate → dispatch → quant → kernel → combine）
2. monolithic vs modular kernel 差在哪？为什么 vLLM 在迁移？
3. vLLM 的 EP/PCP 处理在 MoE 层内，SGLang 在 dispatcher 层 —— 各自代价？
4. 两个框架对「共享专家」的处理方式？
5. 为什么 vLLM 需要 MoEKernel 抽象而 SGLang 用 runner 矩阵？
6. 面试场景：什么情况下选哪个框架的架构思路？

## 7. 遗留问题（下次继续）

- [ ] flashinfer_* 系列实现细节
- [ ] vLLM MoEKernel 框架（moe_kernel/ 目录）
- [ ] P7 面试复述（SGLang 线 62-67 已入清单）
