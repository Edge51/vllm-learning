# Day 8 学习包（自包含，90 分钟）

> 与 Day 1-7 同格式。题目：Q37-Q40（Grouped GEMM / DeepJIT / TileKernels / mHC）。

---

## ⏱ 90 分钟流程

| 时间 | 动作 |
|---|---|
| 0-20min | 读「背景」三节 + 看图 23（grouped GEMM 调度）/ 图 24（DeepJIT 编译缓存） |
| 20-40min | 打开 `gemm.cuh:167`（grouped_layout）读模板 |
| 40-50min | **关掉这一页**，自己讲 Q37+Q38 |
| 50-60min | 对照「参考答案」（只看 Q37/Q38），漏 ≥2 点回读源码 |
| 60-80min | 同流程做 Q39/Q40 |
| 80-90min | 写进 notes/07 复述记录区，Day 8 涂 ✅ |

---

## 📖 背景（读完就够了）

**grouped_layout 两语义（Q37）**：contiguous `[M]` 每行专家 id（-1 padding）；psum
`[num_experts]` 累计终点。取 `grouped_layout[m_block*BLOCK_M]`（块首）就够 ——
**contiguous 保证块内同专家**。`scheduler/gemm.cuh:167-195`。

**DeepJIT cache key 5 部分（Q38）**：extra_signature + 编译器版本（hash_base，
`runtime.hpp:36,52-53`）→ 编译器选项 → post hook → 代码（含 include 递归哈希）；
磁盘缓存 = 「临时目录 → 写 `.committed` → fsync → 原子 rename」。
`runtime.hpp:92-98`、`disk.hpp:19-51`。

**TileKernels 三文件（Q39）**：`*_kernel.py`（算法 + `is_ascend()` 选后端）/
`*_cuda.py`（T.* 抽象）/ `*_asc.py`（S.* SIMD intrinsic）；给 DCU 加后端 =
改 is_ascend 分支 + intrinsic 映射 + 编译配置。

**mHC Sinkhorn（Q40）**：softmax 只归一行、列不受约束 → 能量在通道间漂移；
Sinkhorn 反复行/列归一化收敛到**双随机矩阵**（行和=列和=1），不放大不缩小能量。
`tile_kernels/mhc/`。

---

## 🔍 两个必读源码位置

| 文件 | 行 | 看什么 |
|---|---|---|
| `third_party/DeepGEMM/deep_gemm/include/deep_gemm/scheduler/gemm.cuh` | **167** | grouped_layout 语义 |
| `third_party/DeepJIT/include/deep_jit/runtime/runtime.hpp` | **36/92-98** | cache key 组成 |

辅助：`DeepJIT/include/deep_jit/cache/disk.hpp:19-51`（原子写）、`TileKernels/tile_kernels/moe/topk_gate_{kernel,cuda,asc}.py`

---

## ✅ 参考答案（讲完再看）

**Q37 grouped_layout 两语义**
contiguous `[M]` 每行专家 id（-1 padding）；psum `[num_experts]` 累计终点。取块首
`grouped_layout[m_block*BLOCK_M]` 就够 —— contiguous 保证块内同专家。
`scheduler/gemm.cuh:167-195`。

**Q38 DeepJIT cache key 5 部分**
extra_signature + 编译器版本（hash_base）→ 编译器选项 → post hook → 代码（含 include
递归哈希）；磁盘缓存「临时目录 → 写 `.committed` → fsync → 原子 rename」。
`runtime.hpp:36,52-53,92-98`、`disk.hpp:19-51`。

**Q39 TileKernels 三文件**
`*_kernel.py`（算法 + is_ascend 选后端）/ `*_cuda.py`（T.* 抽象）/ `*_asc.py`（S.*
SIMD intrinsic）；加后端 = 改 is_ascend 分支 + intrinsic 映射 + 编译配置。
`topk_gate_{kernel,cuda,asc}.py`。

**Q40 mHC Sinkhorn**
softmax 只归一行、列不受约束 → 能量漂移；Sinkhorn 反复行/列归一化 → 双随机矩阵
（行和=列和=1），不放大不缩小能量。`tile_kernels/mhc/`。

---

## 🪞 复述模板（抄到 notes/07 复述记录区）

```markdown
## 2026-XX-XX: #37 grouped_layout
**一句话回答**：（20 字内）
**2 分钟版**：（必须含：contiguous 语义 + 块首取值 + 1 个行号）
**卡点**：（哪里讲不顺）
```

---

## 🚦 完成标准

- [ ] 4 题都能不看书各讲 1 分钟
- [ ] Q37 能解释「为什么取块首就够」（块内同专家）
- [ ] Q38 能说出 cache key 5 部分 + 原子写 4 步
- [ ] Q40 能讲清 Sinkhorn 为什么收敛到双随机（行/列交替归一化）
- [ ] notes/34 Day 8 涂 ✅

> 卡住就回读源码。**没讲出来 = 没学。**
