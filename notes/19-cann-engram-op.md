# ops-transformer：CANN 原生算子（Engram）源码漫游 + P6 衔接

> 仓库：`third_party/ops-transformer`（华为 CANN 算子库，AscendC 编写）
> 定位：P8 新算子段的 **Ascend 原生实现**，也是 **P6（Ascend 适配与 CANN）的桥**。
> 学习方式：只走一条线：**CANN 算子结构（host tiling + device kernel）→ engram_fused_weight 的
> host tiling 数学 → device kernel（寄存器级 SIMD）→ 与 TileKernels 的对照 → 对 vLLM-Ascend 的意义**。
> 行号全部对照 `third_party/ops-transformer/` 实际源码核验。

---

> 🖼 配图：[图 20](35-diagrams.md)（CANN tiling 流程）

## 0. 一句话结论

一个 CANN 算子 = **host 侧 tiling（算好每核分多少元素、核数、UB 循环次数）+ device 侧
AscendC kernel（从 GM 拷到 UB、寄存器级 SIMD 计算、写回）**。
EngramFusedWeight 的 device kernel 只有一句乘法 `y = weightHidden * weightEmbed`
（bf16 → f32 双缓冲），但**一半的工程在 tiling**：blockSize 由 UB 容量预算推导，
`usedCoreNums` / 头尾核循环次数 / 尾块 mask 全部由 host 提前算好、下发 tilingData。

---

## 1. CANN 算子的标准结构（对照目录）

```
engram/engram_fused_weight/
├── op_host/engram_fused_weight_tiling_arch35.h    # TilingData 结构 + tiling 类声明
├── op_host/engram_fused_weight_tiling_arch35.cpp  # tiling 计算逻辑（host 侧）
└── op_kernel/engram_fused_weight_kernel.h         # device kernel（AscendC）
└── op_kernel/engram_fused_weight.cpp              # kernel 入口（extern "C" __global__）
```

- **host/device 分离**：host 跑在 CPU（算 tiling），device 跑在 NPU（执行 kernel）。
- `arch35` = 昇腾 950 的代际（Ascend 架构代号），tiling 按架构特化。
- 这是 P6 的核心知识点：**vLLM-Ascend 的算子适配就是在 op_host/op_kernel 两个目录里**
  按 CANN 规范补算子，然后注册进图编译（GE）。

---

## 2. Host tiling：把「分多少、谁分多少」算好（tiling_arch35.cpp:146-215）

### 2.1 TilingData 结构（tiling_arch35.h:56-65）

```cpp
TILING_DATA_FIELD_DEF(int64_t, totalElements);    // 展平总元素数 (hcMult * hiddenSize)
TILING_DATA_FIELD_DEF(int64_t, blockSize);        // 每次 UB 块的元素数
TILING_DATA_FIELD_DEF(int64_t, perCoreElem);      // 头核元素数
TILING_DATA_FIELD_DEF(int64_t, blockFactor);      // 头核 UB 循环次数
TILING_DATA_FIELD_DEF(int64_t, tailBlockFactor);  // 尾核 UB 循环次数
TILING_DATA_FIELD_DEF(int64_t, perCoreTailElem);  // 头核末次循环元素数
TILING_DATA_FIELD_DEF(int64_t, tailCoreTailElem); // 尾核末次循环元素数
TILING_DATA_FIELD_DEF(int64_t, usedCoreNums);     // 实际使用的 AIV 核数
```

### 2.2 blockSize 从 UB 预算推导（DoOpTiling，:151-152）

```cpp
blockSize = (ubSize_ - UB_RESERVED_BYTE) / UB_BYTES_PER_ELEMENT;
// UB_BYTES_PER_ELEMENT = 16（tiling_arch35.h:51 注释）：
//   x1/x2 双缓冲 16-bit 输入 (2*2*2B) + y 双缓冲 FP32 (2*4B) = 16 字节/元素
```

- 注释直接写了 UB 预算公式：**输入 x1/x2 各双缓冲 bf16（2×2×2B）+ 输出 y 双缓冲 f32（2×4B）**
  = 每元素 16 字节 —— tiling 是显式的显存预算计算，不是启发式。

### 2.3 核数/块数/尾块（:154-198）

```cpp
perCoreElem = ceil(totalElements / coreNum);              // 均匀分给所有核
// 小输入抬高 perCoreElem 下限（512/2048/4096/8192 按总量分级）
// → usedCoreNums = ceil(totalElements / perCoreElem)     // 可能少于物理核数
// → blockFactor = ceil(perCoreElem / blockSize)          // 头核循环次数
// → tailCoreElem = totalElements - (usedCoreNums-1)*perCoreElem  // 尾核分到剩余
// → perCoreTailElem / tailCoreTailElem = 每核末次循环的余数
```

- **持久核（persistent kernel）语义**：核数不一定等于块数；每个核在 UB 里循环
  `blockFactor` 次，头核和尾核的循环次数/末次元素数不同（kernel 头注释 :15-17 写明）。
- `PostTiling`（:216-…）：`SetBlockDim(usedCoreNums)`（网格大小）+ `SetTilingKey(0)`
  （选择 kernel 分支）+ workspace 大小。

---

## 3. Device kernel：寄存器级 SIMD（kernel.h:75-183）

### 3.1 Process 主循环（:75-92）

```cpp
offset = GetBlockIdx() * perCoreElem;
loopNum = 尾核 ? tailBlockFactor : blockFactor;     // 头尾核循环次数不同
tailLen = 尾核 ? tailCoreTailElem : perCoreTailElem;
for (i < loopNum) {
    numLen = (i == loopNum-1) ? tailLen : blockSize;  // 末次循环用余数
    CopyIn(...); Compute(numLen); CopyOut(...);        // 经典三段流水
}
```

### 3.2 CopyIn：DataCopyPad 双缓冲（:95-112）

```cpp
DataCopyExtParams { blockCount=1, blockLen=numLen*sizeof(T0), srcStride=0, dstStride=0 };
DataCopyPad<T0>(x1Local, x1Gm[offset], copyParams, padParams);   // GM → UB
inQueueX1.EnQue(x1Local);                                        // 进队列（流水）
```

- `TQue<QuePosition::VECIN, NUM_TWO>`（:202-204）：双缓冲队列 —— CopyIn 和 Compute
  通过队列自然重叠（producer/consumer 流水）。

### 3.3 Compute：`__VEC_SCOPE__` 寄存器级向量（:138-178）

```cpp
__VEC_SCOPE__ {
    RegTensor<T0> x1Bf16One; RegTensor<float> x1F32One;   // 寄存器张量
    MaskReg pregOne;                                       // 谓词寄存器
    for (i < halfLoop) {
        pregOne = UpdateMask<float>(sreg0);
        LoadAlign<T0, DIST_UNPACK_B16>(x1Bf16One, x1Addr + i*stride);  // bf16 解包加载
        Cast<float, T0, castTraitB162B32Even>(x1F32One, x1Bf16One, pregOne); // bf16→f32
        Mul(yF32One, x1F32One, x2F32One, pregOne);          // 核心乘法
        StoreAlign(yAddr + i*stride, yF32One, pregOne);
    }
}
```

- `__VEC_SCOPE__` = 昇腾的**向量寄存器作用域**（类似 CUDA 的寄存器分配，但语言级）；
  `RegTensor` / `MaskReg` 是寄存器级 API —— 比 `LocalTensor`（UB 级）更底层。
- `DIST_UNPACK_B16`：bf16 打包存储 → 加载时解包成 f32（省带宽）。
- `VL = VECTOR_REG_WIDTH / sizeof(float)`（:84）：向量寄存器宽度按 f32 数算。
- 每循环处理 `2*VL` 个元素（双展开 `x1Addr`/`x1AddrTwo`，:131-133, :153-168），
  尾循环用 mask（`UpdateMask` + `pregOne`）收尾 —— 与 TileKernels 的 Ascend 版
  （`S.vmax` 等）是**同一代架构的两种写法**：这是手写 AscendC，那是 TileLang lowering。

### 3.4 入口（cpp:35-47）

```cpp
extern "C" __global__ __aicore__ void engram_fused_weight(...) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);   // 纯向量核（不用 cube）
    if (TILING_KEY_IS(0)) {                            // 按 tiling key 选分支
        GET_TILING_DATA_WITH_STRUCT(EngramFusedWeightTilingData, tilingDataIn, tiling);
        ...
        op.Init(...); op.Process();
    }
}
```

- `KERNEL_TYPE_AIV_ONLY`：这个算子只用 AIV（向量核），不用 cube 核 —— 因为就是逐元素乘法。
- dtype 宏由 `binary.json` 按 dtype 组合下发（cpp:11-17 注释）—— CANN 的多 dtype 实例化机制。

---

## 4. 与 TileKernels 的对照（两份笔记拼起来）

| 维度 | TileKernels（TileLang） | ops-transformer（AscendC 手写） |
|---|---|---|
| 描述语言 | TileLang DSL（声明式） | AscendC（命令式，类 CUDA 风格） |
| 存储抽象 | `S.alloc_local`（vreg）/ `T.alloc_shared` | `RegTensor`（寄存器）/ `LocalTensor`（UB） |
| 向量操作 | `S.vmax / S.vsel / S.vcmps` | `LoadAlign / Cast / Mul / StoreAlign` + `MaskReg` |
| tiling | 编译器（TileLang lowering） | **host 侧手写**（op_host/） |
| 多后端 | CUDA + Ascend 一套 DSL | 只 Ascend |
| 对海光 | 加后端 = 复用算法层（notes/18） | 概念映射（kernel_type/UB/queue → DCU） |

- 关键认知：**同一算子（engram_fused_weight）在两个仓库里是两种写法** ——
  TileKernels 用 TileLang 一套代码降到 CUDA+昇腾；ops-transformer 是昇腾原生的
  AscendC。前者是「DSL 屏蔽后端」，后者是「直接写后端」。
- 对 vLLM-Ascend（P6）：vLLM 跑在昇腾上时，算子可以由 vllm-ascend 的 patch 或
  ops-transformer 提供；tiling 的 host/device 分离 + 持久核 + UB 预算，是理解
  vLLM-Ascend worker/attention 适配的基础概念。

---

## 5. 🗣 费曼检查点（CANN 算子）

1. CANN 算子的 host/device 两侧各做什么？TilingData 里 8 个字段每个是什么？
2. `UB_BYTES_PER_ELEMENT = 16` 是怎么推出来的？（双缓冲 x1/x2 bf16 + y f32）
3. 持久核的「头核/尾核循环次数不同」在代码里怎么体现？尾块为什么需要 mask？
4. `__VEC_SCOPE__` 和 `LocalTensor` 有什么区别？`DIST_UNPACK_B16` 省了什么？
5. `KERNEL_TYPE_AIV_ONLY` 意味着什么？什么算子会用 cube 核？
6. 同一算子 TileKernels 和 ops-transformer 的实现差在哪？哪种更适合快速多后端？
7. 这套 host/device 分离结构，对 vLLM-Ascend 适配意味着什么？

## 6. 遗留问题（下次继续）

- [ ] mHC 的 CANN 实现（mhc_pre）：cube（矩阵乘）+ 向量两阶段的 tiling（mhc_pre_tiling_key.h）
- [ ] `op_host` 的图编译集成：怎么注册进 GE（gert::TilingContext 的机制）
- [ ] 昇腾 950（arch35）的 AIV/cube 核规格与 UB 大小（跨笔记对照 950 规格）
- [ ] P6 主线：vllm-ascend 的 platform 层 / worker 适配（LEARNING_ROADMAP P6）
