# Mega MoE SM90 版：WGMMA + A/B 交换（与 SM100 对照）

> 仓库：`third_party/DeepGEMM`
> 定位：notes/26 的 §7 遗留 —— **SM90 版 Mega MoE**：同一算法在 Hopper 上的实现差异。
> 学习方式：只走一条线：**为什么 swap A/B → RS/SS-WGMMA 选择 → 与 SM100（utcmma+TMEM）对照**。
> 行号全部对照 `deep_gemm/include/deep_gemm/impls/sm90_fp8_fp4_mega_moe.cuh`（1711 行）
> + `deep_gemm/include/deep_gemm/mma/sm90.cuh` 核验。

---

> 🖼 配图：[图 6](35-diagrams.md)（三架构 MMA）

## 0. 一句话结论

SM90 没有 TMEM/utcmma，用 **WGMMA**（warpgroup MMA）。Mega MoE 在 SM90 上的关键技巧是
**交换 A/B**：把 token 放 B（共享内存描述符），把 FP4 权重反量化进寄存器当 A（RS-WGMMA）。
FP8 权重（共享专家）走 SS-WGMMA。这样**每个数学 warpgroup 计算 64 行权重**，
与 SM100 的 2x1SM utcmma 形成两代架构的对照。

---

## 1. MMA 配置：RS/SS 选择（sm90_mega_moe.cuh:200-210）

```cpp
// Always swap A/B, packed FP4 routed weights are dequantized into registers (RS-WGMMA)
// FP8 weights (shared experts, and routed experts with `kRoutedFP8`) are read from shared memory (SS-WGMMA)
using WGMMA = typename mma::sm90::FP8MMARSSelector<BLOCK_M>::type;     // RS = register operand A
using SharedWGMMA = typename mma::sm90::FP8MMASelector<BLOCK_M>::type; // SS = shared operand A
```

- **FP4 权重**：4-bit 打包，WGMMA 不能直接读 → 先反量化进**寄存器**当 A（RS-WGMMA）。
- **FP8 权重**：共享专家（和 `kRoutedFP8` 的路由专家）读共享内存当 A（SS-WGMMA）。
- **swap A/B**：WGMMA 的 `M` 来自 A 侧、`N` 来自 B 侧；Mega MoE 让「权重」当 A
  （`M = 64` 行权重），「token」当 B —— 因为权重行数是 64 的倍数（`BLOCK_N == WGMMA::M * kNumMathWarpgroups`，
  :207 断言每个数学 warpgroup 算 64 行权重），token 数变化不影响。

---

## 2. WGMMA 指令矩阵（mma/sm90.cuh:33-125）

```cpp
// SS：A/B 都在共享内存
template <int N> struct FP8MMASelector {
    if constexpr (N == 8)  return MMA_64x8x32_F32E4M3E4M3_SS_TN();
    ...
    if constexpr (N == 256) return MMA_64x256x32_F32E4M3E4M3_SS_TN();
};
// RS：A 在寄存器（FP4 反量化后）
template <int N> struct FP8MMARSSelector {
    if constexpr (N == 8)   return MMA_64x8x32_F32E4M3E4M3_RS_TN();
    ...  // 只支持 8/16/32/64/128
};
```

- 命名规则：`MMA_64x{N}x32_F32E4M3E4M3_{SS|RS}_TN`：
  - 64 = M（A 侧行数），N 可变（8~256），32 = K
  - `F32E4M3E4M3` = 累加 FP32、A/B 都 FP8 e4m3
  - `SS` = A 从共享内存（smem descriptor），`RS` = A 从寄存器
  - `TN` = A 转置、B 正常（WGMMA 的 TN 布局）
- `FP8MMARS::wgmma(a_registers, desc_b, d, scale_d)`（:106-118）：A 是 4 个 `uint32*`
  （FP4 反量化成的寄存器片段），B 是共享内存描述符。
- **每 WGMMA K=32**：`kNumWGMMAsPerTile = BLOCK_K / WGMMA::K`（:218）—— K 维要循环
  `BLOCK_K/32` 次 WGMMA。

---

## 3. 数学 warpgroup 分工（:210-226）

```cpp
// Cooperative: 两个数学 WG 都算每个 task，各 64 行权重
// Ping-pong: 一个 WG 算整个 task，带自己的 TMA warp/schedule stage/流水/epilogue
constexpr uint32_t kNumPipelines = kPingPong ? kNumMathWarpgroups : 1;
constexpr uint32_t kNumTaskMathWarpgroups = kNumMathWarpgroups / kNumPipelines;
constexpr uint32_t kNumRowTiles = BLOCK_N / WGMMA::M / kNumTaskMathWarpgroups;

// FP8 路由权重在共享内存，BLOCK_M 128 时不需要 swap：
// 每个数学 WG 拿 64 个 token 当 WGMMA A、全部 128 行权重当 WGMMA B
constexpr bool kTokensOnM = kRoutedFP8 and BLOCK_M == 128;
```

- **Cooperative vs ping-pong**：和 SM100 的调度器（notes/23）同概念 —— ping-pong 时
  每个数学 WG 有独立流水（`kNumPipelines` 套 TMA/stage/epilogue 缓冲）。
- **`kTokensOnM` 特例**（:223-226）：FP8 路由权重 + BLOCK_M=128 时**不需要 swap**——
  因为 FP8 权重可以直接从共享内存当 B（`SharedWGMMA::N = 128` 全行），每个 WG 拿 64
  token 当 A。此时一个线程持有 2 个 token，4 个 scale 乘积可以藏在 WGMMA 后面。
- `DG_STATIC_ASSERT(BLOCK_M <= 128, ...)`（:209）：SM90 的数学寄存器放不下 >128。

---

## 4. 关键差异对照表：SM90 vs SM100

| 维度 | SM90（Hopper） | SM100（Blackwell） |
|---|---|---|
| 文件 | `sm90_fp8_fp4_mega_moe.cuh`（1711 行） | `sm100_fp8_fp4_mega_moe.cuh`（1546 行） |
| MMA 指令 | **WGMMA**（`MMA_64xNx32_SS/RS_TN`） | **utcmma**（`SM100_MMA_MXF8F6F4_2x1SM_SS`） |
| 累加器 | 寄存器（`float accum[]`） | **TMEM**（tensor memory 列） |
| A/B 角色 | **swap：权重当 A、token 当 B**（FP4 反量化进寄存器 RS） | 正常：token 当 A、权重当 B |
| FP4 权重 | 反量化到寄存器（RS-WGMMA） | MXF8/F6/F4 混合指令直接吃 |
| SF 处理 | smem 描述符（`to_gmma_layout_type`） | **UTCCP 拷进 TMEM 列**（scale 也走 TMEM） |
| 2x1SM 集群 | 无（单 SM WGMMA） | `2x1SM_SS`（双 SM 集群共享 TMEM） |
| 权重 N 上限 | `BLOCK_N == WGMMA::M * kNumMathWarpgroups`（64 行/WG） | `kNumL1Clusters` 分 N 块 |
| 通信 | 同 SymBuffer / grid_sync / nvlink_barrier | 同 |

> 一句话：**SM90 用「寄存器换 FP4 反量化 + swap A/B」绕开指令限制；SM100 用
> 「TMEM + 2x1SM + MXF8 混合指令」一步到位**。算法（调度/环/依赖）完全共享，
> 只有计算内核不同 —— 这正是 DeepJIT 模板参数分派的价值（`arch_major` 分支）。

---

## 5. SM90 的 amax/SF 处理（与 SM100 的 UE8M0 对照）

- SM90 的 SF 是 **FP32 128x128 block scale**（`transform_fp8_block_sf_for_sm90_mega_moe`，
  mega/__init__.py:172-184）—— 不用 UE8M0 打包。
- `kRoutedFP8` 时 L1 的 block SF 布局（:195-198 注释）：L2 读 block row `j`；
  L1 读 `j & ~1`（gate）和 `(j & ~1)+1`（up）—— 因为 L1 输出是 gate/up 交错
  （interleave 布局，notes/22）。
- `clamp_fp4_exponent_span` / `relayout_fp4_weights`（mega/__init__.py:202-231）：
  SM90 的 FP4 需要指数钳制和重排才能反量化进寄存器。

---

## 6. 🗣 费曼检查点（SM90 版）

1. 为什么 SM90 要 swap A/B？WGMMA 的 M/N 各从哪来？
2. RS-WGMMA 和 SS-WGMMA 的区别？什么权重走 RS、什么走 SS？
3. `MMA_64xNx32_F32E4M3E4M3_SS_TN` 每个字段什么意思？
4. `kTokensOnM` 是什么特例？为什么 BLOCK_M=128 + FP8 时不需要 swap？
5. SM90 的累加器在哪？SM100 的呢？
6. 同一个算法（调度/环/依赖）怎么在两代架构复用？DeepJIT 在这里起什么作用？
7. SM90 的 FP4 权重为什么要 clamp 指数和重排？

## 7. 遗留问题（下次继续）

- [ ] `MMA_64xNx32_F32E4M3E4M3` 的 PTX 汇编（wgmma.f32.16x16x32.f32.e4m3...）细节
- [ ] `to_gmma_layout_type` / smem 描述符编码（sm90 的 GMMA descriptor）
- [ ] 共享专家在 SM90 的 SS-WGMMA 路径（与路由专家的 register 路径拼接）
- [ ] P7 面试复述（46 题 + 笔记 12-26 的费曼检查点）
