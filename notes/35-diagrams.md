# 学习图解集（Mermaid Diagrams）

> 目的：给最不直观的概念配图（目标 2026-12-19 更新要求）。
> 渲染：GitHub / GitLab / VS Code（Markdown Preview Mermaid）直接渲染 ```mermaid 块。
> 每张图对应笔记 + 源码位置，先看图建立直觉，再回读笔记/源码核对细节。

---

## 图 1：MLA 结构与矩阵吸收（对应 notes/12，deck §11-14）

```mermaid
flowchart TD
    X["x (hidden, 7168)"] --> WDKV["W_DKV 压缩到 512 维"]
    X --> WKR["W_KR 旁路 → 64 维 RoPE"]
    WDKV --> CKV["c_KV (512 维 latent) ← 只缓存这个"]
    WKR --> KR["k_R (64 维, 带位置, 不压缩)"]
    CKV --> WUK["W_UK 展开 → 每头 k_C (128)"]
    CKV --> WUV["W_UV 展开 → 每头 v_C (128)"]
    Q["q"] --> QC["q_C (128 维/头)"]
    QC --> SCORE["score = q_C·k_Cᵀ + q_R·k_Rᵀ"]
    Q --> QR["q_R (64 维 RoPE)"]
    KR --> SCORE
    SCORE --> SM["softmax"] --> O["o = softmax·v_C"]

    subgraph 吸收形态["decode 用（吸收 W_UK 进 query）"]
        A1["q' = q_C @ W_UKᵀ 预计算"] --> A2["score 直接对 512 维 c_KV 算"]
        A3["不展开 c_KV → 省带宽（L=1 时算力免费）"]
    end
```

---

## 图 2：split-KV decode 流水（对应 notes/12 §A-§5）

```mermaid
flowchart LR
    subgraph 调度["get_decoding_sched_meta（1 warp 贪心）"]
        S1["每 request 算 num_blocks"] --> S2["按比例分到 num_sm_parts 段"]
        S2 --> S3["DecodingSchedMeta (32B)"]
    end
    S3 --> G["3D 网格 (m_block, h_k, num_sm_parts)"]

    subgraph 主kernel["splitkv_mla.cuh"]
        G --> K1["每个 partition 串行处理一段 request"]
        K1 --> K2["WG0: QKᵀ + softmax → sP"]
        K1 --> K3["WG1: PV GEMM"]
        K2 --> K4["online softmax（log2 域 LSE）"]
        K3 --> K4
        K4 --> K5{"is_no_split?"}
        K5 -->|是| OUT["直写 out/lse"]
        K5 -->|否| ACC["写 oaccum/lseaccum（split 槽）"]
    end

    ACC --> CB["combine kernel: log-sum-exp 合并"]
    OUT --> FIN["最终 out, lse"]
    CB --> FIN
```

---

## 图 3：DSA 两段式稀疏全链路（对应 notes/13+14+12§B）

```mermaid
flowchart LR
    subgraph 第一段["① 候选打分（DeepGEMM sparse MQA logits）"]
        L1["Q(fp8) × KV 候选块"] --> L2["32 头 QKᵀ → ReLU → 加权"]
        L2 --> L3["bf16 稀疏 logits [rows, 候选列]"]
    end
    subgraph 第二段["② top-k 选择（DeepSelect）"]
        T1["流式阈值 + radix-select"] --> T2["top-k 索引 [rows, topk]"]
    end
    subgraph 第三段["③ 稀疏 decode（FlashMLA）"]
        D1["top-k 索引 → TMA 坐标 (div/mod)"] --> D2["tma_gather4 按坐标取 KV"]
        D2 --> D3["dequant → dual-GEMM 只算选中的 KV"]
    end
    L3 --> T1
    T2 --> D1
```

---

## 图 4：Mega MoE 数据流（对应 notes/22-26）

```mermaid
flowchart TD
    subgraph EP["dispatch warps（拉模式）"]
        P1["计数打包 (1<<32)|count 广播"] --> P2["rank 轮转 min-peeling"]
        P2 --> P3["TMA 从远端 input 拉到本地 L1 环槽"]
    end
    P3 --> A["TMA-A: 激活 → smem"]
    W["TMA-B: 专家权重 → smem"] --> B["utcmma（TMEM 累加）"]
    A --> B
    B --> E1["L1 epilogue: SwiGLU + FP8 cast"]
    E1 --> E2["L2 输入（l2_acts + UE8M0 scale）"]
    E2 --> B2["L2 utcmma（等 l2_full_mask）"]
    B2 --> E3["L2 epilogue: src_metadata 指路"]
    E3 --> E4["NVLink 写回原 rank combine 缓冲"]
    E4 --> C["combine: top-k 加权归约 → y"]

    subgraph 同步["通信原语（notes/26）"]
        SY["grid_sync 标签归约 + nvlink_barrier 相位信号"]
    end
    P1 -.-> SY
    E4 -.-> SY
```

---

## 图 5：TMEM / tcgen05 存储与拷贝（对应 notes/29-31）

```mermaid
flowchart LR
    subgraph SMEM["Shared Memory"]
        SM_A["A + SFA (smem)"]
        SM_B["B + SFB (smem)"]
    end
    subgraph TMEM["Tensor Memory（128 DP × 512 COL × 32bit）"]
        TC["累加器列 tmem_c"]
        TS["SFA 列 (UTCCP 拷入)"]
        TS2["SFB 列 (UTCCP 拷入)"]
    end
    SM_A -->|"desc_a (64-bit smem 描述符)"| MMA["tcgen05.mma.cta_group::2"]
    SM_B -->|"desc_b"| MMA
    MMA -->|"写累加器"| TC
    TS -->|"a_sf_id (TMEM 高2位)"| MMA
    TS2 -->|"b_sf_id"| MMA
    TC -->|"tcgen05.ld 16dp256b1x"| EPI["epilogue 读回寄存器"]
```

---

## 图 6：三架构 MMA 对照（对应 notes/28-32）

```mermaid
flowchart LR
    subgraph SM90["SM90 Hopper（WGMMA）"]
        A1["累加器：寄存器 float accum[]"]
        A2["A/B：GmmaDescriptor（64-bit）"]
        A3["scale：smem 描述符 / 寄存器（RS）"]
        A4["完成：commit_group + wait_group N"]
    end
    subgraph SM100["SM100 数据中心 Blackwell（tcgen05）"]
        B1["累加器：TMEM 列"]
        B2["A/B：UMMA SmemDescriptor"]
        B3["scale：TMEM 专用列（UTCCP 拷入）"]
        B4["完成：tcgen05.commit → mbarrier 自动到达"]
    end
    subgraph SM120["SM120 消费级 Blackwell（mma.sync）"]
        C1["累加器：寄存器 float d[4]"]
        C2["tile：16×8×K"]
        C3["scale：寄存器 scale_vec 1X/2X"]
        C4["完成：同步指令"]
    end
```

---

## 图 7：vLLM-Ascend 插件架构（对应 notes/20）

```mermaid
flowchart TD
    V["vLLM 本体"] -->|"entry_points\nvllm.platform_plugins"| REG["register() → NPUPlatform"]
    V -->|"vllm.general_plugins"| G1["connector / loader / profiling / model"]
    REG --> PL["NPUPlatform（PlatformEnum.OOT, PrivateUse1）"]
    PL --> KV["AscendKVCacheConfigBuilder（布局优先级链）"]
    PL --> AT["attention backend 查表 (MLA, sparse, compress)"]
    PL --> WK["NPUWorker(GPUWorker)（torch.npu 流/950 KEEP_DTYPE/sleep）"]
    G1 --> P["最小 patch（patch/platform + patch/worker）"]
```

---

## 使用建议

1. 先看图建立**空间直觉**（数据从哪到哪、谁等谁）
2. 再回对应笔记读**为什么**（行号在笔记里）
3. 复述时能**白板画出**这些图 = 该主题真懂
4. 图有偏差以源码为准 —— 发现图与源码不符请告诉我修正
