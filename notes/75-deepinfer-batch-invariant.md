# DeepInfer batch-invariant：不同批组成结果一致（确定性推理）

> 仓库：`third_party/DeepInfer`（main，HEAD cdd32f0）
> 定位：notes/74 遗留 —— **「批不变推理」**：README 宣称
> 「keep model results identical across different batch compositions」。
> 学习方式：只走一条线：**问题（同请求在不同批里结果不同）→ 根因（非确定 kernel）→
> 开关（DEEPINFER_BATCH_INVARIANT）→ 代价（关掉加速 kernel）→ 与 vLLM 对照**。
> 行号全部对照 `worker/runtime_config.py` + `model_executor/models/v4_modules/` +
> DeepGEMM `runtime.hpp` 核验。
> 🖼 配图：[图 23](35-diagrams.md)（grouped GEMM，对照用）、[图 2](35-diagrams.md)（split-KV 归约顺序）

---


## 0. 一句话结论

同一条请求在不同批里（不同邻居/不同批大小）结果可能不同 —— 因为部分 kernel 的
归约/分段顺序取决于批组成（**非确定性**）。DeepInfer 用 `DEEPINFER_BATCH_INVARIANT=1`
开启**确定性算法**（DeepGEMM/TileKernels 的 `use_deterministic_algorithms`），代价是
**关闭一批依赖批形状的加速 kernel**（如 v41f_wv_o_proj、v41f_qkv_lora）—— 用吞吐换
**可复现性**。

---

## 1. 为什么默认结果依赖批组成

- **归约顺序**：attention 的 partial 结果（split-KV）合并、MoE 的 combine ——
  float 加法**不满足结合律**（`(a+b)+c ≠ a+(b+c)`），归约顺序变 → 末位 bit 不同。
- **分段/分块**：kernel 按批大小选择分段（SM 分配、block 数），批变 → 分段变 → 结果微差。
- **非确定性 kernel**：部分 kernel 用原子操作/竞争（如 `allow_multiple_reduction`，
  userbuffer.py:80）—— 每次跑可能不同（不只批依赖）。

---

## 2. 开关机制（runtime_config.py:58-65）

```python
def apply_runtime_config(...):
    from deepinfer import PLATFORM, envs
    if PLATFORM.is_gpu:
        deep_gemm.set_pdl(True)
        tile_kernels.set_pdl(True)
    if envs.DEEPINFER_BATCH_INVARIANT:                    # :61
        deep_gemm.use_deterministic_algorithms(True)       # :62
        tile_kernels.use_deterministic_algorithms(True)    # :63
```

- `DEEPINFER_BATCH_INVARIANT`（environ.py:216 定义）→ 两个底层库同时切确定性模式。

---

## 3. 确定性算法是什么（DeepGEMM runtime.hpp:20-26）

```cpp
void use_deterministic_algorithms(const bool enabled) {   // runtime.hpp:20
    deterministic_algorithms = enabled;
}
bool get_deterministic_algorithms() const {               // :24
    return deterministic_algorithms;
}
```

- 这是 DeepGEMM JIT 运行时的**全局开关**：kernel 生成/分派时查它 —— 为 True 时
  选择「确定性的归约/分段实现」（固定顺序，不做竞争性归约）。
- `deep_gemm/_C.py:737` 导出 `use_deterministic_algorithms = _torch_ops.use_deterministic_algorithms`。

---

## 4. 代价：关掉加速 kernel（v41f_projections.py:40-47, 62-70）

```python
attn.use_v41f_wv_o_proj = (
    not envs.DEEPINFER_BATCH_INVARIANT        # 批不变 → 不用这个加速 kernel
    and num_sms > 0
    and hasattr(exp, "v41f_wv_o_proj")
    and ...  # 形状/精度条件
)
attn.use_v41f_qkv_lora = (
    not envs.DEEPINFER_BATCH_INVARIANT
    and ...
)
```

- **v41f_wv_o_proj / v41f_qkv_lora**：V4.1-Flash 的实验性融合 kernel
  （wv_o 投影、qkv_lora），依赖 `num_sms` 分派 —— **批不变时禁用**（它们的分段
  依赖批形状）。
- 同样，`userbuffer.py:80` 的 `allow_multiple_reduction` 在批不变时关掉（多归约
  路径有竞争）。
- 结论：**确定性 = 主动牺牲一批形状相关的优化**。

---

## 5. 对照：batch-invariant vs 其他框架的确定性

| 维度 | DeepInfer | vLLM/SGLang |
|---|---|---|
| 目标 | **同请求不同批结果一致**（批不变） | 默认不保证（接受非确定性） |
| 手段 | 确定性算法开关 + 禁用形状相关 kernel | 无全局开关 |
| 代价 | 吞吐下降（关加速 kernel） | 无（默认快） |
| 使用场景 | 可复现性/审计/对齐实验 | 常规 serving |

> **一句话**：DeepInfer 提供「确定性模式」作为**可选质量开关** —— 需要可复现时
> 关掉一批加速 kernel 换一致性；vLLM/SGLang 默认追求吞吐，不保证批间一致。

---

## 6. 🗣 费曼检查点（batch-invariant）

1. 为什么 float 归约顺序影响结果？（加法不满足结合律）
2. `DEEPINFER_BATCH_INVARIANT` 触发了什么？（两个库切确定性）
3. DeepGEMM 的 `use_deterministic_algorithms` 改什么？
4. 为什么批不变要关 v41f_wv_o_proj？（依赖 num_sms 分派）
5. 确定性模式换来了什么、付出了什么？
6. 什么时候必须开它？（可复现性场景）

## 7. 遗留问题（下次继续）

- [ ] DeepInfer 的 DSpark 验证集成（与 notes/71 对照）
- [ ] YoCo 的向层/consumer 层结构（config.py:163 注释）
- [ ] 各框架的确定性支持完整对照
- [ ] P7 面试复述
