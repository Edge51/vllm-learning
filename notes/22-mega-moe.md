# DeepGEMM Mega MoE：整个 MoE 一个 kernel 源码漫游

> 仓库：`third_party/DeepGEMM`（SM100/SM90）
> 定位：deck MoE 段的收尾 —— **Mega MoE**：把「EP 环形通信 + L1 GEMM(gate/up) + 激活 +
> L2 GEMM(down) + 权重归约」融进**一个 kernel** 的融合 API。
> 学习方式：只走一条线：**Python 包装 → 权重变换（transform_weights_for_mega_moe）→
> C++ 约束（对称缓冲/布局）→ kernel 分派 → vLLM 集成**。
> 行号全部对照 `third_party/DeepGEMM/` + `third_party/vllm/` 实际源码核验。

---

> 🖼 配图：[图 4](35-diagrams.md)（Mega MoE 数据流）

## 0. 一句话结论

Mega MoE 是 DeepSeek V4/V4.1 的 MoE 终极形态：**不再「DeepEP 通信 → permute → 两次
grouped GEMM → unpermute」分步跑，而是把这些全部融进一个 kernel**，中间激活全部留在
片上（TMEM/smem），用一块**对称缓冲（symmetric buffer）**做 rank 间的环形交换。
对外只需一个调用 `fp8_fp4_mega_moe(y, l1_weights, l2_weights, sym_buffer, ...)`。

---

## 1. Python 侧：mega/__init__.py（444 行）

### 1.1 入口（:305-…）

```python
def fp8_fp4_mega_moe(y, l1_weights, l2_weights, sym_buffer,
                     shared_l1_weights=None, shared_l2_weights=None,
                     cumulative_local_expert_recv_stats=None,
                     recipe=None, activation='swiglu', activation_clamp=None,
                     fast_math=True, activation_alpha=1.0, activation_beta=0.0,
                     num_tokens_for_block_m=None):
    recipe = recipe or ((1, 1, 128) if SM90 else (1, 1, 32))
    _C.fp8_fp4_mega_moe(y, l1_weights, l2_weights, ...)
```

- `y`：BF16 输入 `[num_tokens, hidden]`（也是输出缓冲，kernel 就地写回）。
- `l1_weights / l2_weights`：`(weight, sf)` 元组 —— **必须预先经过
  `transform_weights_for_mega_moe`**（§2）。
- `sym_buffer`：`SymmBuffer` 对象（:26-…），按 `num_max_tokens_per_rank` 对齐分配
  （`get_token_alignment_for_mega_moe()`，:36）。
- recipe 钉死：SM90 `(1,1,128)`、SM100 `(1,1,32)` —— 激活 scale 粒度（C++ 侧 :333 断言）。

### 1.2 SymmBuffer（:26-93）

```python
class SymmBuffer:
    def __init__(self, group, num_experts, num_topk, num_max_tokens_per_rank, ...):
        num_max_tokens_per_rank = align(num_max_tokens_per_rank, get_token_alignment_for_mega_moe())
        num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_mega_moe(...)
```

- **对称缓冲**：每个 rank 分配相同布局的缓冲区，kernel 内按 rank 号访问「自己的 + 别人的」
  槽位 —— 这是环形 EP 通信的载体（对端数据写在缓冲区对应槽，读的时候直接从缓冲区读，
  不需要额外的 recv 缓冲）。
- `get_symm_buffer_for_mega_moe(group, ...)`（:95-…）：按 ProcessGroup 创建。

---

## 2. 权重变换：transform_weights_for_mega_moe（:263-303）

### 2.1 为什么需要变换

| 变换 | 作用 |
|---|---|
| `_interleave_weights(w, gran=8)`（:120-…） | **gate/up 行交错**：L1 权重 `[E, 2N, K]` 按 8 行粒度把 gate/up 交织，让 GEMM 的 N 维同时出两个结果 |
| `_transpose_sf_for_utccp(sf)`（:137-…） | **SF 的 UTCCP 转置**：把 SF 行序转成 UTCCP 传输需要的序（`reshape(-1,4,32,sf_k).transpose(2,3)`） |
| `requantize_fp8_weights_for_sm90_mega_moe`（:154） | SM90 FP8 权重重量化（适配 SM90 的 block scale 语义） |
| `relayout_fp4_weights_for_sm90_mega_moe`（:186） | SM90 FP4 权重重排 |
| `clamp_fp4_exponent_span`（:202） | FP4 指数钳制（防溢出） |

### 2.2 分支（:273-303）

```python
if arch_major == 9 and fp32 block scales:   # SM90 FP8 用 128x128 FP32 block scale，不重量化
    return (interleave(l1_w), transform_fp8_block_sf(...)), (l2_w, transform_fp8_block_sf(...))
if arch_major == 9:                          # SM90 FP8/FP4：重量化 + 重排
    ...
if isinstance(l1_weights, tuple):            # SM100：interleave gate/up + SF 转 UTCCP
    l1_w = _interleave_weights(l1_weights[0])
    l1_sf = _transpose_sf_for_utccp(_interleave_weights(l1_weights[1]))
    l2_sf = _transpose_sf_for_utccp(l2_weights[1])
else:                                        # BF16：只 interleave L1，L2 不变
    l1_transformed = _interleave_weights(l1_weights)
```

> ⚠️ 与 grouped GEMM（notes/16）的关键差异：Mega MoE 的权重变换是**必做**的（kernel
> 直接消费 interleave+转置后的布局），而 grouped GEMM 只需要 MN-major 的 SF 布局。
> Mega MoE 用「换权重布局」换「kernel 里零重排」。

---

## 3. C++ 侧：csrc/apis/mega_moe.hpp（1023 行）

### 3.1 约束（:306-405）

```cpp
DG_HOST_ASSERT(rm == 1 and rn == 1 and rk == (arch_major == 9 ? 128 : 32));  // recipe 钉死
DG_HOST_ASSERT(activation == "swiglu" or "swiglustep" or "situ");
// 权重形状：[num_experts_per_rank, intermediate_hidden*2, hidden]（L1）
//          [num_experts_per_rank, hidden, intermediate_hidden]（L2）
// SF 布局：MN-major + TMA 对齐（check_sf_layout）
// 共享专家：FP8（shared_l1/l2 都是 FP8，num_shared_experts = shared_intermediate_hidden / intermediate_hidden）
```

- **shared experts**（:379-399）：`num_shared_experts = shared_intermediate_hidden /
  intermediate_hidden` —— 共享专家 = 把几个专家的权重**拼成一个大矩阵**，一次 GEMM 算完
  （Dense 共享专家等价于「每 token 都路由到」的专家）。
- `num_tokens <= num_max_tokens_per_rank`（:360）：缓冲按最大 token 数分配。

### 3.2 对称缓冲布局（build_symm_buffer_layout，:411-425）

```cpp
// 缓冲切片出：x, x_sf, topk_idx, topk_weights,
//   shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
//   l1_acts, l1_acts_sf, l2_acts, l2_acts_sf
auto [x, x_sf, topk_idx, topk_weights, ...] = slice_symm_buffer_from_layout(sym_buffer, layout_info);
```

- 一块缓冲区切成 12 个视图：**输入（x/topk/weights）、L1 激活、L2 激活**，全部按
  `num_max_tokens_per_rank` 对齐 —— 这就是「中间激活不落全局显存、留在对称缓冲里」的实现。
- `build_symm_buffer_layout` 的输入含 `mma_type`（"fp8xfp8"/"fp8xfp4"）、`activation`、
  `num_shared_experts` —— 布局随这些参数特化（:411-417）。

### 3.3 kernel 分派（:428-480）

```cpp
if (arch_major == 10) {
    if (activation == "situ") launch(sm100_fp8_fp4_mega_moe_situ, alpha, beta, fast_math);
    else                      launch(sm100_fp8_fp4_mega_moe, clamp, is_swiglustep, alpha, beta, fast_math);
} else if (arch_major == 9) {
    sm90_fp8_fp4_mega_moe(..., num_tokens_for_block_m, routed_fp8);
}
```

- **situ 激活**（sigmoid-linear 变体）：SM100 专用 kernel（`mega_moe_situ`），带 alpha/beta。
- SM90 的 `routed_fp8` 标志：决定 weight SF 是 FP32 block scale 还是 int32 packed。
- 调试模式：`DG_COMM_KERNEL_DEBUG` 时每次调用前把对称缓冲清零（:482-485）—— 防脏数据。

### 3.4 其他变体

- `fp4_fp4_mega_moe`（:489-…）：NVFP4 权重（SM100），TRT-LLM 权重布局可选
  （`use_trtllm_weights` 模板），带 post-expert RMSNorm。
- `bf16_mega_moe`（:687-…）：BF16 全程。

---

## 4. vLLM 集成：deep_gemm_mega_moe.py（849 行）

### 4.1 权重格式表（:145-183）

```python
MEGA_MOE_MXFP4  = MegaMoEWeightFormat(name="mxfp4",  mma_type="fp8xfp4", kernel="fp8_fp4_mega_moe", ...)
MEGA_MOE_MXFP8  = MegaMoEWeightFormat(name="mxfp8",  mma_type="fp8xfp8", ...)
MEGA_MOE_NVFP4  = MegaMoEWeightFormat(name="nvfp4",  kernel="nvfp4_mega_moe", ...)
MEGA_MOE_BF16   = MegaMoEWeightFormat(name="bf16",   kernel="bf16_mega_moe", ...)
```

### 4.2 支持性检查（:184-…）

```python
def check_deep_gemm_mega_moe_supported(device, hidden_size, intermediate_size):
    if not current_platform.is_device_capability_family(100):
        raise NotImplementedError("DeepGEMM MegaMoE requires SM100 GPUs.")
    if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
        raise ValueError(...)
```

- **SM100 独占**（vLLM 侧 gate）：Mega MoE 是 Blackwell 时代的特性。
- hidden/intermediate 必须 128 对齐。

### 4.3 forward（:732-…）

```python
def forward(self, hidden_states, topk_weights, topk_ids, shared_experts=None):
    symm_buffer = self.get_symm_buffer()
    if fmt.uses_nvfp4_api:
        prepare_megamoe_nvfp4_inputs(hidden_states, topk_weights, topk_ids,
            symm_buffer.x[:num_tokens], symm_buffer.x_sf[:num_tokens], ...)
    else:
        deep_gemm.fp8_fp4_mega_moe(hidden_states, ...)   # 或 bf16_mega_moe
```

- 输入先拷进对称缓冲的 `x/x_sf/topk_idx/topk_weights` 槽位，然后**一个调用跑完**。
- `VLLM_MOE_SKIP_PADDING`（:769-772）：padding token 可跳过（is_padding mask）。
- `capture_fn(topk_ids)`（:780-782）：EPLB 映射 logical id → physical replica。

---

## 5. 对照：Mega MoE vs 分步 MoE（notes/15+16）

| 维度 | 分步（DeepEP + grouped GEMM） | Mega MoE |
|---|---|---|
| 调用次数 | dispatch + 2×grouped GEMM + combine | **1 次** |
| 中间激活 | 全局显存（recv_x, mm1_out, a2q） | **对称缓冲（片上）** |
| 通信 | DeepEP 独立 kernel（NCCL Gin） | kernel 内环形交换（对称缓冲槽位） |
| 权重布局 | 原生 [E,N,K] + MN-major SF | **interleave gate/up + SF UTCCP 转置**（预变换） |
| 激活 | 单独 kernel（SILU + 量化） | **kernel 内融合**（swiglu/swiglustep/situ） |
| 共享专家 | 另算 | 拼成大矩阵一次 GEMM |
| 架构 | SM90/SM100 都行 | **SM100 独占**（vLLM gate） |

> 一句话：分步 MoE 是「通信和计算各自最优、靠流重叠」，Mega MoE 是「全部融进一个
> kernel、中间量不出片上」。前者灵活（各层可换），后者吞吐高（无全局内存往返）。

---

## 6. 🗣 费曼检查点（Mega MoE）

1. Mega MoE 的「一个 kernel」把哪些步骤融进去了？中间激活放哪？
2. 对称缓冲是什么？为什么按 `num_max_tokens_per_rank` 对齐？12 个切片视图各是什么？
3. `transform_weights_for_mega_moe` 必做哪些变换？`_interleave_weights` 和 `_transpose_sf_for_utccp` 各解决什么？
4. recipe 为什么钉死 `(1,1,32)`（SM100）/ `(1,1,128)`（SM90）？
5. shared experts 怎么变成「一次 GEMM」？
6. 为什么 Mega MoE 要求 SM100？和 grouped GEMM 的架构要求差在哪？
7. 分步 MoE 和 Mega MoE 的取舍是什么？什么场景该用哪个？

## 7. 遗留问题（下次继续）

- [ ] `sm100_fp8_fp4_mega_moe` kernel 内部：环形交换怎么用对称缓冲实现（scheduler/mega_moe.cuh）
- [ ] `locality_domain::get_balanced_sm_locality_domains()`：SM 局部域负载均衡
- [ ] NVFP4 版（`fp4_fp4_mega_moe`）的 post-expert RMSNorm 融合
- [ ] `get_block_m_for_mega_moe` 的启发式（按 rank/专家/token 数选 BLOCK_M）
