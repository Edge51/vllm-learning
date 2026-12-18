# Day 12 学习包（自包含，90 分钟）

> 与 Day 1-11 同格式。题目：Q56-Q61（MMA 底层：SM90/SM100/SM120 三架构）。

---

## ⏱ 90 分钟流程

| 时间 | 动作 |
|---|---|
| 0-20min | 读「背景」三节 + 看图 6（三架构 MMA）/ 图 5（TMEM/tcgen05）/ 图 10（描述符位域） |
| 20-40min | 打开 `mma/sm90.cuh:231`（GMMA 描述符）读位域 |
| 40-50min | **关掉这一页**，自己讲 Q56+Q57 |
| 50-60min | 对照「参考答案」（只看 Q56/Q57），漏 ≥2 点回读源码 |
| 60-80min | 同流程做 Q58-Q61 |
| 80-90min | 写进 notes/07 复述记录区，Day 12 涂 ✅ |

---

## 📖 背景（读完就够了）

**SM90 swap A/B（Q56）**：FP4 权重**反量化进寄存器**当 A（RS-WGMMA），FP8 权重
**共享内存**当 A（SS-WGMMA），token 当 B；`kTokensOnM` 特例（FP8 + BLOCK_M=128 不 swap）。
`sm90_fp8_fp4_mega_moe.cuh:200-226`。

**GMMA 描述符（Q57）**：start 14bit / LBO 14bit / SBO 14bit / base_offset 3bit / layout
2bit（均右移 4）；K-major 时 K 上只有 1 个原子 → **LBO=0**；16B 时 LBO/SBO 互换。
`mma/sm90.cuh:231-316`。

**tcgen05 `cta_group::2`（Q58）**：**2x1SM 集群共享 TMEM 累加器**；scale 也住 TMEM
（UTCCP 拷入），MMA 按 SF id 读。`ptx/tcgen05.cuh:67-86`。

**TMEM 几何（Q59）**：128 DP × 512 COL × 32bit（**256KB**）；`tcgen05.alloc` 按 32 列片；
`m_dim_=M>>4`（5bit）、`n_dim_=N>>3`（6bit）；SF id 从 TMEM 地址高 2 位。
`tmem_allocator_sm100.hpp:45-53`。

**16dp 两次调用（Q60）**：TMEM 地址 = 列号（高 16）\| DP 偏移（低 16），DP=1<<16；
16 lane 偏移 = **0x00100000**；两次调用凑 32 lane。`copy_sm100.hpp:618-636`。

**三架构 MMA（Q61）**：WGMMA（Hopper 64×N×32，寄存器累加）→ tcgen05（数据中心 Blackwell，
TMEM + 2x1SM）→ mma.sync（消费级 Blackwell 16×8，寄存器 + scale_vec）；DeepGEMM 用
模板 + arch_major 分派统一。`mma/sm{90,100,120}.cuh`。

---

## 🔍 三个必读源码位置

| 文件 | 行 | 看什么 |
|---|---|---|
| `third_party/DeepGEMM/deep_gemm/include/deep_gemm/mma/sm90.cuh` | **231-316** | GMMA 描述符位域 |
| `third_party/DeepGEMM/deep_gemm/include/deep_gemm/ptx/tcgen05.cuh` | **67-86** | 2x1SM 集群 |
| `third_party/DeepGEMM/third-party/cutlass/include/cute/arch/tmem_allocator_sm100.hpp` | **45-53** | TMEM 几何 |

辅助：`copy_sm100.hpp:618-636`（16dp）、`sm90_fp8_fp4_mega_moe.cuh:200-226`（swap A/B）、`mma/sm120.cuh`

---

## ✅ 参考答案（讲完再看）

**Q56 SM90 swap A/B**
FP4 权重反量化进寄存器当 A（RS-WGMMA），FP8 权重共享内存当 A（SS-WGMMA），token 当 B；
`kTokensOnM` 特例（FP8 + BLOCK_M=128 不 swap）。`:200-226`。

**Q57 GMMA 描述符**
start 14bit / LBO 14bit / SBO 14bit / base_offset 3bit / layout 2bit（均右移 4）；
K-major → LBO=0；16B 时 LBO/SBO 互换。`mma/sm90.cuh:231-316`。

**Q58 tcgen05 `cta_group::2`**
2x1SM 集群共享 TMEM 累加器；scale 住 TMEM（UTCCP 拷入），MMA 按 SF id 读。
`ptx/tcgen05.cuh:67-86`。

**Q59 TMEM 几何**
128 DP × 512 COL × 32bit（256KB）；alloc 按 32 列片；m_dim_=M>>4、n_dim_=N>>3；
SF id 从 TMEM 地址高 2 位。`tmem_allocator_sm100.hpp:45-53`。

**Q60 16dp 两次调用**
TMEM 地址 = 列号（高 16）| DP 偏移（低 16），DP=1<<16；16 lane 偏移 = 0x00100000；
两次调用凑 32 lane。`copy_sm100.hpp:618-636`。

**Q61 三架构 MMA**
WGMMA（Hopper，寄存器）→ tcgen05（Blackwell 数据中心，TMEM+2x1SM）→ mma.sync
（消费级 Blackwell，16×8）；DeepGEMM 用模板 + arch_major 分派。
`mma/sm{90,100,120}.cuh`。

---

## 🪞 复述模板（抄到 notes/07 复述记录区）

```markdown
## 2026-XX-XX: #58 tcgen05
**一句话回答**：（20 字内）
**2 分钟版**：（必须含：2x1SM + TMEM 累加器 + scale 住 TMEM + 1 个行号）
**卡点**：（哪里讲不顺）
```

---

## 🚦 完成标准

- [ ] 6 题都能不看书各讲 1 分钟
- [ ] Q57 能画出描述符位域（5 个字段 + 位数）
- [ ] Q59 能默写 TMEM 几何（128×512×32bit = 256KB）
- [ ] Q60 能讲清 0x00100000 是什么（16 lane 偏移）
- [ ] Q61 能背出三架构对应（Hopper/数据中心/消费级）
- [ ] notes/34 Day 12 涂 ✅

> 卡住就回读源码。**没讲出来 = 没学。**
