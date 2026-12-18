# SGLang 与 DeepGEMM 的集成（moe_runner / deep_gemm.py）

> 仓库：`third_party/sglang`（main，HEAD e555245e19）
> 定位：notes/41 的 §6 遗留 —— **SGLang 怎么把 DeepGEMM 当 MoE 计算后端**：
> `sglang/srt/layers/moe/moe_runner/deep_gemm.py`（2215 行）。
> 学习方式：只走一条线：**Runner 架构（RunnerCore/RunnerInput/RunnerOutput）→
> run() 的四分派（contiguous/masked × bf16/fp8）→ 一个 contiguous FP8 调用的完整链路 →
> 与 DeepGEMM API 的接线**。
> 行号全部对照 `third_party/sglang/python/sglang/srt/layers/moe/moe_runner/deep_gemm.py` 核验。
> 🖼 配图：[图 29](35-diagrams.md)（SGLang 调度骨架）、[图 23](35-diagrams.md)（grouped GEMM 调度）、[图 4](35-diagrams.md)（Mega MoE 数据流）

---


## 0. 一句话结论

SGLang 的 MoE 计算层通过 **`MoeRunner` 抽象**选择后端（DeepGEMM / Triton / 原生），
DeepGEMM 后端是其中一个 `DeepGemmRunnerCore`：`run()` 按「contiguous vs masked」×
「bf16 vs fp8」**四路分派**，每路把 SGLang 的激活/权重格式转成 DeepGEMM 的
`m_grouped_fp8_fp4_gemm_nt_*` API 调用。关键差异：SGLang 在 **gateup（w13）GEMM 后
自己做 SwiGLU + 量化**（融合路径可选），再喂给 down（w2）GEMM —— 与 vLLM 里
DeepGEMM 的融合 epilogue 分工不同。

---

## 1. Runner 架构：MoeRunnerCore 抽象（:435 起）

```python
class DeepGemmRunnerCore(MoeRunnerCore):                    # :435
    def __init__(self, config: MoeRunnerConfig):
        super().__init__(config)
        # 校验：silu_mul_keep_fp32 需要 gated SiLU 且无 gemm1_alpha
        # SM120 的 contiguous GEMM 只吃 standard-layout 激活 → 不用 swizzle
        self.use_swizzle = (get_moe_a2a_backend().is_megamoe()
                            and deep_gemm_sm120.use_swizzle())

    def run(self, runner_input, quant_info, running_state, hooks=None):  # :470
        if not runner_input.use_masked_gemm:
            if weight_dtype == torch.bfloat16:
                hidden_states = self._run_bf16_contiguous_gemm(...)      # bf16 路
            else:
                hidden_states = self._run_contiguous_gemm(...)           # fp8 路
        else:
            if weight_dtype == torch.bfloat16:
                hidden_states = self._run_masked_bf16_gemm(...)          # masked bf16
            else:
                hidden_states = self._run_masked_gemm(...)               # masked fp8
        return DeepGemmRunnerOutput(hidden_states=hidden_states)
```

- **四路分派**（:470-488）：`use_masked_gemm`（激活是否按专家定长 padded）×
  `weight_dtype`（bf16 vs fp8）。masked = 每专家固定 M_max 行（可上 CUDA graph），
  contiguous = 按实际 token 数连续排（省算力，shape 会变）—— 与 DeepGEMM 的
  `MGroupedContiguous` / `MGroupedMasked` 一一对应（notes/16）。
- `silu_mul_keep_fp32`：SGLang 的配置，要求 gated SiLU 且 FP8 权重（:472-478）——
  与 DeepGEMM 的「activation 精度保持」选项对应。

---

## 2. contiguous FP8 主路径：_run_contiguous_gemm（:515-590）

```python
N = quant_info.w13_weight.size(1)                 # 中间维
K = hidden_states_shape[1]                        # hidden
scale_block_size = quant_info.block_shape[1] if quant_info.use_mxfp8 else 128
...
recipe_a, recipe_b = quant_info.scale_recipes(
    activation_block_size=runner_input.activation_scale_block_size,
    hidden_size=K,
    activation_scale_width=hidden_states_scale.shape[-1],
)                                                # :540（UE8M0/MXFP8 scale 布局配方）
w13_weight_fp8 = (quant_info.w13_weight, quant_info.w13_scale)
w2_weight_fp8 = (quant_info.w2_weight, quant_info.w2_scale)
gateup_output = torch.empty((all_tokens, N), dtype=torch.bfloat16)   # :554
if deep_gemm_wrapper.DEEPGEMM_NEED_TMA_ALIGNED_SCALES:
    hidden_states_scale = tma_align_input_scale(hidden_states_scale) # :557（TMA 对齐）

deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_contig(                   # :559 核心调用
    (hidden_states, hidden_states_scale),        # A：激活 + per-token scale
    w13_weight_fp8,                              # B：w13 权重 + scale
    gateup_output,                               # 输出：gate/up 中间
    m_indices,                                   # grouped layout（每 token 专家 id）
    recipe_a=recipe_a, recipe_b=recipe_b,        # scale 布局
)
```

- **`scale_recipes`**（:540）：DeepGEMM 的 FP8 GEMM 需要 A/B 的 scale 布局描述
  （per-token group / per-128-block / MXFP8），SGLang 从 `quant_info` 推导。
- **TMA 对齐**（:557）：DeepGEMM 某些路径要求 scale 按 TMA 能读的布局排 ——
  `tma_align_input_scale` 重排。
- **`m_indices`**：per-token 的专家 id —— 这就是 DeepGEMM 的 `grouped_layout`
  （contiguous 语义，notes/16 §3）。

---

## 3. 融合量化路径：SwiGLU 在 GEMM 之间（:589-660）

```python
fused_bf16_quant = (
    self.config.is_gated
    and self.config.activation == "silu"
    and self.swiglu_limit == 10.0
    and not self.config.silu_mul_keep_fp32
    and quant_info.w13_weight.dtype == torch.float8_e4m3fn
    and scale_block_size == 128
    and _is_fused_activation_quant_shape(all_tokens, N // 2)     # :589-599
)
```

- **融合条件**：gated SiLU + `swiglu_limit == 10.0`（clamp 上限）+ FP8 w13 +
  block scale 128 + shape 匹配 —— 满足就走**融合的 SiLU×Mul + 量化**（`silu_and_mul_contig_post_quant`），
  否则分开做。
- 之后 `silu_and_mul_contig_post_quant` 的输出（BF16 激活 + FP8 scale）直接喂
  down GEMM（`grouped_gemm_nt_f8f8bf16_contig` 第二次调用）—— **gateup 与 down 是
  两次独立 GEMM，中间夹 SGLang 侧的融合激活量化**（不是 DeepGEMM 的 fused epilogue）。

---

## 4. DeepGemmMoeQuantInfo：权重与 scale 的打包描述（:370）

```python
class DeepGemmMoeQuantInfo(MoeQuantInfo):         # :370
    # w13 / w2 的权重 + scale + block_shape（128×128 或 MXFP8）
    # scale_recipes() 推导 DeepGEMM 需要的 recipe_a/recipe_b
```

- 这个类把 SGLang 的量化配置（FP8 e4m3 / MXFP8 / block scale）翻译成 DeepGEMM
  的格式约定 —— 是两库之间的「契约层」。
- `block_shape`：每 128 个元素一个 scale（`scale_block_size`，:530-533）。

---

## 5. 对照：SGLang vs vLLM 的 DeepGEMM 接线

| 维度 | SGLang（moe_runner/deep_gemm.py） | vLLM（deepep_v2.py，notes/15） |
|---|---|---|
| 入口 | `DeepGemmRunnerCore.run()` 四路分派 | `MoE.forward` → deep_gemm 调用 |
| grouped_layout 来源 | `m_indices`（per-token 专家 id） | permute 后按专家排序的连续段 |
| 激活处理 | **SGLang 侧做 SiLU×Mul + 量化**（融合可选） | DeepGEMM 融合 epilogue（L1 cast） |
| scale 描述 | `DeepGemmMoeQuantInfo.scale_recipes()` | 直接传 DeepGEMM 的 recipe 参数 |
| 与 EP 的关系 | `is_megamoe()` 决定 swizzle | DeepEP dispatch/combine 包裹 |

> 一句话：**两库的接线方式不同 —— vLLM 用 DeepEP 的 dispatch/combine 包 DeepGEMM，
> SGLang 用 MoeRunner 的 runner 抽象直接调 DeepGEMM，激活量化放在 SGLang 自己侧**。
> 这说明同一个底层库可以有两种集成哲学（重融合 vs 重组合）。

---

## 6. 🗣 费曼检查点（SGLang × DeepGEMM）

1. `run()` 的四路分派是什么？contiguous vs masked 各对应 DeepGEMM 哪种 GemmType？
2. `scale_recipes` 和 `tma_align_input_scale` 各解决什么？
3. SGLang 的「gateup GEMM → SwiGLU+量化 → down GEMM」和 vLLM 的融合 epilogue 差在哪？
4. `silu_mul_keep_fp32` / `swiglu_limit` 这些配置怎么影响融合路径选择？
5. SGLang 和 vLLM 集成同一个 DeepGEMM，为什么接线方式不同？

## 7. 遗留问题（下次继续）

- [ ] `deep_gemm_sm120.py`（SM120 路径差异）
- [ ] SGLang 的 Triton MoE runner（非 DeepGEMM 时的降级）
- [ ] vLLM ↔ SGLang MoE 计算层完整对照
- [ ] P7 面试复述
