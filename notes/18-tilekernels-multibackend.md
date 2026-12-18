# TileKernels：TileLang 多后端算子库源码漫游

> 仓库：`third_party/TileKernels`（2026.09 加入 Ascend 后端）
> 定位：基于 **TileLang** 的算子库 —— MoE 路由、Engram、量化、mHC（流形超连接）。
> 学习方式：只走一条线：**三文件结构（kernel/cuda/asc）→ 运行时后端选择 → topk_gate 双后端对比 → Engram hash → 对海光移植的意义**。
> 行号全部对照 `third_party/TileKernels/` 实际源码核验。
> 🖼 配图：[图 11](35-diagrams.md)（CUDA→Ascend 映射）、[图 20](35-diagrams.md)（CANN tiling 流程）

---

## 0. 一句话结论

TileKernels 的每个算子拆成三个文件：`*_kernel.py`（算法本体 + 运行时选后端）、
`*_cuda.py`（NVIDIA 后端）、`*_asc.py`（昇腾后端）—— **同一份算法、两个后端**。
TileLang 负责「分块、并行、片上内存的声明式描述」，后端负责「编译选项、stream、
dtype/向量宽度、手写 intrinsic」。对海光的意义：移植 = **算法层能否复用**，而不是逐行翻译 CUDA。

---

## 1. 三文件结构（deck 第 33 页的源码核验）

以 MoE topk gate 为例，`tile_kernels/moe/`（核验过）：

| 文件 | 职责 |
|---|---|
| `topk_gate_kernel.py`（43 行） | **算法本体 + 后端选择**：`is_ascend()` 决定导入哪个后端 |
| `topk_gate_cuda.py`（68 行） | NVIDIA：`@tilelang.jit` + `T.*` 抽象 API |
| `topk_gate_asc.py`（157 行） | 昇腾：`@tilelang.jit` + `tilelang.ascend.language.simd as S` 手写向量 intrinsic |

### 1.1 kernel.py：运行时选后端（topk_gate_kernel.py:35-42）

```python
if is_ascend():
    from tile_kernels.moe.topk_gate_asc import get_topk_gate_kernel_asc
    kernel = get_topk_gate_kernel_asc(num_experts, num_topk, get_num_vec_cores())
else:
    kernel = get_topk_gate_kernel_cuda(num_experts, num_topk, use_pdl=get_pdl())
kernel(scores, topk_idx)
```

- `is_ascend()`（config.py:39-41）：**`os.path.exists('/dev/davinci_manager')`** —— 极简检测。
- `get_pdl()` / `get_num_vec_cores()`：运行时可配（config.py:111-118，`set_pdl` 等）。
- 每个算子的 `_kernel.py` 都有同样的结构：断言 → 分配输出 → `is_ascend()` 分支 → 调 kernel。

### 1.2 CUDA 后端：TileLang 抽象 API（topk_gate_cuda.py）

```python
@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def get_topk_gate_kernel_cuda(num_experts, num_topk, use_pdl=False):
    @T.prim_func
    def topk_gate_kernel(scores: T.Tensor[(num_tokens, num_experts), T.float32], topk_idx: ...):
        with T.Kernel(num_tokens, threads=32) as pid:
            if use_pdl: T.pdl_sync()                    # PDL 是语言级原语！
            scores_fragment = T.alloc_fragment(...)     # fragment = 寄存器/片上抽象
            for i in T.Parallel(num_aligned_experts):   # 声明式并行
                scores_fragment[i] = scores[pid, i]
            ...
            T.reduce_max(scores_fragment, amax_fragment)  # 归约原语
```

- 算法 = **每 token 一个线程块，反复「找最大 → 记索引 → 把该位抹成 -inf」**（:52-62），
  top-k 次循环取 k 个最大。
- **tie 规则**：`idx_reducer` 用 `op='min'`（:28）—— 相等时返回**更小索引**。
- 非有限值检查用**延迟单次断言**（:41-46）：`nonfinite_reducer` 累计非有限个数，
  循环外统一 `T.device_assert` —— 注释说「keep the load loop vectorized」。
- `T.pdl_sync() / T.pdl_trigger()`（:24, :66）：PDL 是 TileLang 的**语言级特性**，
  不是手写 CUDA launch attribute —— 这正是「声明式描述」的价值。

### 1.3 Ascend 后端：显式 SIMD intrinsic（topk_gate_asc.py）

```python
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

vector_length = 64   # SIMD 向量长度（每 vreg 的 f32 数）
num_vregs_per_group = ceil_div(min(num_experts, max_vregs_per_group*vector_length), vector_length)

with T.SimdVF():                              # SIMD 向量单元
    scores_vec = S.alloc_local((num_vregs_per_group,), T.float32)
    acc_max = S.vmax(acc_max, scores_vec[i], mask_32b)
    idx = S.vdupv(S.vcmin(acc_min_idx, mask_32b), mask_32b)
```

- 同一算法，但**换了一套存储模型**：CUDA 的 `T.alloc_fragment` → 昇腾的 `S.alloc_local`（vreg 数组）；
  `T.reduce_max` → 手写 `S.vmax` + `S.vcmax`（跨 vreg 归约）；`S.vsel` 做条件选择。
- **多组慢路径**（:106-151）：`num_experts` 大时分数超过 vreg 容量 → 分多组循环：
  Phase 1 每组局部 max → 全局 max；Phase 2 每组 winner 索引 → 全局 min 索引；
  Phase 3 把 winner lane 在 **UB（Unified Buffer）里抹成 -inf**（`S.vsts` 写回 + `S.mem_bar('VST_VLD')`）。
- 这些 `S.v*` 就是 deck 说的「TileLang 表达不了的手写 intrinsic」——
  昇腾 SIMD 指令集与 CUDA 的语义映射（vmax↔reduce_max、vcmps↔isfinite 等）。

---

## 2. Engram：n-gram 哈希嵌入（tile_kernels/engram/）

`engram_hash_kernel.py`（核验过）—— Engram 的一个可观察实现：

```python
def engram_hash(ngram_token_ids, multipliers, vocab_sizes, offsets, image_token_mask=None):
    """Compute n-gram hash embedding indices."""
    # ngram_token_ids: [num_tokens, max_ngram_size] int32
    # multipliers:    [num_ngram_layers, max_ngram_size] int64  每层哈希乘数
    # vocab_sizes:    [num_ngram_layers, max_ngram_size-1, num_embed_table_per_ngram]
    # offsets:        [num_ngram_layers, (max_ngram_size-1) * num_embed_table_per_ngram]
    output = torch.empty((num_ngram_layers, num_tokens, num_out_cols), dtype=torch.int32)
    ...
```

- **输入是 n-gram token id 序列 + 每层哈希乘数**，输出是**哈希后的嵌入表索引**——
  这就是「按哈希寻址的外部记忆」的雏形：不同层的 n-gram 用不同乘数散到不同嵌入表
  （`vocab_sizes` / `offsets` 按层给表大小和偏移）。
- `image_token_mask`：多模态 token 不走哈希（跳过）。
- CUDA 版（engram_hash_cuda.py）用 `T.alloc_local` + 展开循环做逐层哈希；Ascend 版
  （engram_hash_asc.py）同样换 `S.*` SIMD。

> ⚠️ deck 第 31 页纪律：**Engram 没有公开论文**，只能从代码观察 + 合理推断。
> 能确证的是：它有 gate（`engram_gate_fwd/bwd`）、哈希（`engram_hash`）、Sinkhorn
> （`engram_sinkhorn`）、权重梯度归约（`engram_grad_w_reduce`）这几组 kernel；
> 「像外部记忆」是推断，面试要标明。

---

## 3. mHC：流形超连接（tile_kernels/mhc/）

deck 第 32 页的描述（核验目录）：

- `mhc_pre_split_mixes` / `mhc_pre_apply_mix` / `mhc_pre_big_fuse` / `mhc_norm` /
  `mhc_post_head_compute_mix` / `multilayer_recompute` —— mHC 被切成这么多段，
  说明**混合矩阵的拆分/应用/融合是重算子**。
- 核心直觉：残差流从 1 条扩成 n 条，层间用学出来的矩阵混合；**Sinkhorn 反复行/列归一化
  让混合矩阵收敛到双随机矩阵（行和=列和=1）**，不放大不缩小总能量 —— 这就是
  `engram_sinkhorn` / `mhc_sinkhorn` 这类 kernel 的用途。
- 为什么不用 softmax：softmax 只归一行，列不受约束，能量会在通道间漂移。

---

## 4. 对海光移植的意义（deck 第 33 页收尾）

| 层面 | CUDA 后端 | Ascend 后端 | 海光 DCU 要做什么 |
|---|---|---|---|
| 算法 | `*_kernel.py` 同一份 | 同一份 | **复用**（改 `is_ascend()` 检测加一个分支） |
| 抽象 API | `T.Parallel / T.alloc_fragment / T.reduce_max` | `S.alloc_local / S.vmax / S.vsel` | 映射到 DCU 的向量指令 |
| 编译 | `@tilelang.jit` + CUDA toolchain | `@tilelang.jit` + bisheng | 看 TileLang 是否支持 DCU |
| 运行时 | PDL / SM 数 | vector core / UB | `get_num_vec_cores()` 换成 DCU 规格 |

- **移植不是逐行翻译 CUDA**：算法层（`_kernel.py` 里的分块/并行/片上内存描述）能复用，
  工作量就从 O(n) 降到 O(1)；后端层只补 intrinsic 映射 + 编译配置。
- 数值一致性测试是第三端的关键（deck 提到 wavefront / LDS 大小等分块约束）。

---

## 5. 🗣 费曼检查点（TileKernels）

1. 三文件结构各管什么？为什么 `_kernel.py` 能同时服务两个后端？
2. `is_ascend()` 怎么检测设备？为什么用一个文件系统路径而不是 CUDA API？
3. topk_gate 的算法是什么？tie 时返回哪个索引？非有限值怎么检查？
4. CUDA 的 `T.reduce_max` 和 Ascend 的 `S.vmax`+`S.vcmax` 各是怎么表达归约的？
5. `T.pdl_sync` 是语言级原语意味着什么？（对比 DeepJIT 的 launch attribute）
6. Engram hash 的输入输出是什么？为什么需要按层不同的乘数？
7. mHC 为什么用 Sinkhorn 而不是 softmax？
8. 给 DCU 加第三个后端，哪些文件要改、哪些不用？

## 6. 遗留问题（下次继续）

- [ ] TileLang 的 lowering：`@tilelang.jit` 怎么把 prim_func 变成 CUDA / 昇腾 kernel（tilelang 源码）
- [ ] `engram_gate_fwd/bwd` 的 gate 语义：怎么控制读写的强度（`engram_gate_fwd_kernel.py`）
- [ ] `mhc_pre_big_fuse`：多段混合怎么融合进一个 kernel（访存分析）
- [ ] 量化算子族（`tile_kernels/quant/`）：per-token/block/channel FP8/FP4 + SwiGLU 融合
