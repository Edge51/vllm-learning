# SGLang MoE 后端矩阵：SM120 路径与 Triton 降级（moe_runner 全景）

> 仓库：`third_party/sglang`（main，HEAD e555245e19）
> 定位：notes/42 的 §7 遗留 —— **MoE 计算后端的完整矩阵**：
> `deep_gemm_sm120.py`（SM120 专用 contiguous 路径）+
> `triton.py`（通用降级路径）+ `moe_runner/` 目录全景。
> 学习方式：只走一条线：**runner 目录全景 → SM120 为什么特殊（standard-layout 约束）→
> SM120 的 scatter/gather permute → Triton 降级（MXFP8/通用）**。
> 行号全部对照 `third_party/sglang/python/sglang/srt/layers/moe/moe_runner/` 核验。
> 🖼 配图：[图 23](35-diagrams.md)（grouped GEMM 调度）、[图 6](35-diagrams.md)（三架构 MMA，SM120 相关）

---


## 0. 一句话结论

SGLang 的 MoE 计算层是一个**后端矩阵**（`moe_runner/` 下 15+ 个 runner：deep_gemm、
triton、flashinfer_*、marlin、humming、ascend…），由 `--moe-runner-backend` 选择。
DeepGEMM 后端内部又分 **SM120 专用路径**（`deep_gemm_sm120.py`）：SM120 的 contiguous
GEMM 只吃 standard-layout 激活，所以**不用 swizzle、不用 masked-standard 布局**，改用
`ep_scatter` 连续散开 + `ep_gather` 收回；不满足条件（token 太少/EP 非本地专家/bf16）
就落回共享的 masked 路径。**Triton runner** 是通用兜底：无 CUDA graph 优化也能跑，
MXFP8 在 CUDA 上明确拒绝（引导用 deep_gemm/flashinfer）。

---

## 1. Runner 矩阵全景（moe_runner/ 目录）

| runner | 定位 |
|---|---|
| `deep_gemm.py`（2215 行） | DeepGEMM 主力（contiguous/masked × bf16/fp8，notes/42） |
| `deep_gemm_sm120.py`（191 行） | **SM120 专用**：standard-contiguous 路径（本轮主角） |
| `triton.py` | 通用降级：fused_moe 内核（本轮 §3） |
| `flashinfer_*`（5 个） | FlashInfer 系：cutlass/cutedsl/prims/trtllm |
| `marlin.py` / `humming.py` / `aiter.py` / `hpc_ops.py` | 其他量化/后端 |
| `ascend.py` | NPU 后端 |
| `runner.py` / `base.py` | 工厂 + 抽象（MoeRunnerCore/Input/Output） |

- 选择：`runner.py` 按 `config.moe_runner_backend` + 硬件分派；每个 runner 的
  `RunnerInput/Output` 实现同一接口 —— SGLang 的 MoE 计算层是**可插拔后端**的样本。

---

## 2. SM120 为什么特殊（deep_gemm_sm120.py）

### 2.1 两个布局约束（:34-45）

```python
def use_swizzle() -> bool:
    """SM120's contiguous GEMM consumes standard-layout activations only."""
    return not _is_sm120                        # SM120 → False（不用 swizzle）

def allows_masked_standard_layout() -> bool:
    """SM120 cannot serve the masked-standard layout for DSV4 shapes: its varlen
    activation kernel requires D // 8 >= num_experts (512 // 8 = 64 < 256)"""
    return not _is_sm120                        # SM120 → False（不能用 masked-standard）
```

- **SM120 = 消费级 Blackwell**（notes/32）：它的 DeepGEMM contiguous GEMM
  **只接受 standard-layout 激活**（无 swizzle 的朴素布局）。
- masked-standard 布局在 DSV4 形状下失效：varlen 激活内核要求 `D // 8 >= num_experts`
  （512/8=64 < 256 专家）→ SM120 上**不能用 masked** 走这条。

### 2.2 资格判定 `_eligible`（:47-58）

```python
def _eligible(hidden_states, quant_info, runner_config) -> bool:
    return (
        _is_sm120
        and hidden_states.shape[0] >= _STANDARD_CONTIG_MIN_TOKENS   # ≥1024 token
        and quant_info.w13_weight.dtype != torch.bfloat16           # 非 bf16
        and runner_config.num_local_experts == runner_config.num_experts  # 非 EP（全本地专家）
        and not runner_config.no_combine
    )
```

- **四个条件**：SM120 + token ≥ 1024（否则 masked 的 `[experts, capacity, k]`
  暂存在 prefill 尺寸会 OOM，:29-31 注释）+ 非 bf16 + **非 EP**（EP 下非本地专家
  映射成 -1，contiguous 路径不处理）+ 要 combine。
- 任一不满足 → `maybe_pre_permute` 返回 None → 走共享 masked 路径（fallback）。

### 2.3 scatter/gather permute（:59-140）

```python
def maybe_pre_permute(hidden_states, topk_ids, topk_weights, ...):   # :59
    """Contiguous scatter for SM120; None means use the shared masked path."""
    if not _eligible(...): return None
    return _pre_permute_standard_contig(...)

def maybe_post_permute(runner_output, ...):                          # :77
    """Gather matching maybe_pre_permute; None means fall through."""
    ...
    ep_gather(runner_output.hidden_states, topk_ids, topk_weights,
              output_index, gather_out)                              # :92-97
```

- **`_pre_permute_standard_contig`**（:104-140）：
  1. `sglang_per_token_group_quant_fp8`（per-token-group 量化，block 128，
     `column_major_scales`/`scale_tma_aligned`/`scale_ue8m0` 由 DeepGEMM 是否 UE8M0 决定）
  2. `ep_scatter`（:133-135）**连续散开**：把 token 按专家 id 排进专家槽
     （每专家槽 128 的块）→ standard contiguous 输入。
- **`maybe_post_permute`**：`ep_gather` 按 `output_index` 收回结果 + 乘
  `routed_scaling_factor`（:98-100）。
- 这就是「**SM120 用显式 permute 替代 swizzle/masked**」—— 与 vLLM 的
  permute/unpermute（notes/16 §4）同构，但发生在 runner 层。

---

## 3. Triton runner：通用降级（triton.py:83-130）

```python
class TritonRunnerCore(MoeRunnerCore):        # :83
    def run(self, runner_input, quant_info, ...):
        if quant_info.use_mxfp8 and is_hip() and is_gfx95_supported():
            out = fused_experts_mxfp8(...)     # AMD GFX95 专用 MXFP8 路径（:90-115）
        if quant_info.use_mxfp8 and is_cuda():
            raise NotImplementedError(
                "Triton MoE runner does not support NVIDIA MXFP8; use "
                "--moe-runner-backend deep_gemm (or flashinfer_trtllm/cutlass).")  # :117-120
        from ...triton_utils.fused_moe import _fused_moe_kernel_sequence   # :122
```

- **Triton = 最通用的兜底**：任何硬件都能跑（fused_moe Triton 内核），但性能低于
  专用后端。
- **MXFP8 的策略性拒绝**：CUDA 上 Triton 不支持 MXFP8 → 明确 `NotImplementedError`
  引导用户换 deep_gemm/flashinfer —— 后端矩阵里每个 runner 声明自己「能做什么、
  不能做什么」，由用户/工厂选择。
- AMD GFX95 有独立的 `fused_experts_mxfp8`（:90-115）—— 同一个 Triton runner 内部
  再按硬件分派。

---

## 4. 对照：SGLang MoE 后端选择逻辑

```
config.moe_runner_backend
  ├── deep_gemm ── SM120 且有资格？─┬─ 是 → deep_gemm_sm120（scatter/gather）
  │                                 └─ 否 → deep_gemm（contiguous/masked）
  ├── triton ── MXFP8 on CUDA？─┬─ 是 → 报错引导换 deep_gemm
  │                             └─ 否 → fused_moe Triton 内核
  ├── flashinfer_* ── 各自的 cutlass/trtllm 实现
  ├── marlin / humming / aiter ── 量化/性能专用
  └── ascend ── NPU
```

> 一句话：**SGLang 的 MoE 计算层是「后端矩阵 + 资格判定 + 降级链」** —— 每个后端声明
> 自己的能力边界（SM120 布局约束、MXFP8 支持），工厂按硬件 + 配置选最优，不合格自动
> 落回下一级。这比 vLLM 的「少数硬编码路径」更插件化。

---

## 5. 🗣 费曼检查点（MoE 后端矩阵）

1. `moe_runner/` 下有哪些后端？选择逻辑在哪？
2. SM120 为什么不用 swizzle？masked-standard 为什么在 DSV4 形状下失效？
3. `_eligible` 的四个条件各为什么？（token 下限/非 bf16/非 EP/要 combine）
4. `maybe_pre_permute` / `maybe_post_permute` 各做什么？和 vLLM 的 permute 差在哪？
5. Triton runner 在 CUDA+MXFP8 时为什么报错而不是降级？
6. 这套「后端矩阵 + 降级链」比 vLLM 的接线方式好在哪？

## 6. 遗留问题（下次继续）

- [ ] `flashinfer_*` 系列（cutlass/trtllm 的实现差异）
- [ ] `moe_runner/runner.py` 的工厂选择逻辑细节
- [ ] vLLM ↔ SGLang MoE 计算层完整对照
- [ ] P7 面试复述
