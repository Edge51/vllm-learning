# 学习图解集（Mermaid Diagrams）

> 目的：给最不直观的概念配图（目标 2026-12-19 更新要求）。
> 渲染：每张图同时提供两种形态 —— **🖼 渲染 PNG（任何查看器可见，`slides/diagrams/figN.png`）**
> 和 **Mermaid 源码块**（GitHub/VS Code 可交互渲染，可编辑）。
> 每张图对应笔记 + 源码位置，先看图建立直觉，再回读笔记/源码核对细节。
> 改图：编辑 `slides/diagrams/mmd/figN.mmd` 后用 mermaid-cli 重渲染（见文末「如何重新渲染」）。

---

## 图 1：MLA 结构与矩阵吸收（对应 notes/12，deck §11-14）

> 🖼 渲染图：![图 1](</slides/diagrams/fig1.png>)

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

> 🖼 渲染图：![图 2](</slides/diagrams/fig2.png>)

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

> 🖼 渲染图：![图 3](</slides/diagrams/fig3.png>)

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

> 🖼 渲染图：![图 4](</slides/diagrams/fig4.png>)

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

> 🖼 渲染图：![图 5](</slides/diagrams/fig5.png>)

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

> 🖼 渲染图：![图 6](</slides/diagrams/fig6.png>)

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

> 🖼 渲染图：![图 7](</slides/diagrams/fig7.png>)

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

## 图 8：DeepSelect 流式 TopK（阈值演进，对应 notes/13）

> 🖼 渲染图：![图 8](</slides/diagrams/fig8.png>)

```mermaid
flowchart LR
    subgraph 扫描["流式扫描（块按伪随机序）"]
        B1["块 1 全部进候选<br>(T=-inf)"] --> B2["块 2: 只留 > T"]
        B2 --> B3["候选 ≥ k+B2 → compact"]
        B3 --> T["T = 第 k 大（单调上升）"]
        T --> B4["块 3: 更少元素过阈值"]
        B4 --> B5["候选增长越来越慢"]
    end

    T -.->|"阈值只升不降"| B4

    subgraph compact["compact：两段式 radix-select"]
        C1["distort: IEEE序→无符号整数序"] --> C2["MSB 直方图(256桶)"]
        C2 --> C3["找 pivot 桶 → LSB 精化"]
        C3 --> C4["eq_quota 处理并列"]
    end
    B3 --> C1
    B5 --> C6["最终 radix-select → top-k"]
```

---

## 图 9：DeepEP 推模式 vs Mega MoE 拉模式（对应 notes/15 vs 25）

> 🖼 渲染图：![图 9](</slides/diagrams/fig9.png>)

```mermaid
flowchart LR
    subgraph PUSH["DeepEP（推）"]
        P1["notify warp 统计每 rank/专家 token 数"]
        P1 --> P2["gin.put_value 通知对端"]
        P2 --> P3["dispatch warp 写对端 recv 缓冲"]
        P3 --> P4["对端读自己缓冲 → permute"]
    end
    subgraph PULL["Mega MoE（拉）"]
        L1["计数打包广播 (1<<32)|count"]
        L1 --> L2["rank 轮转 min-peeling 分配槽"]
        L2 --> L3["TMA 从远端 input 拉到本地 L1 环槽"]
        L3 --> L4["本地缓冲直接当 GEMM 输入（省 permute）"]
    end

    P4 -.->|"两段式：通信 + permute 分开"| X["取舍"]
    L4 -.->|"一段式：拉取即 permute"| X
```

---

## 图 10：64-bit 描述符位域（GMMA vs UMMA，对应 notes/28/30）

> 🖼 渲染图：![图 10](</slides/diagrams/fig10.png>)

```mermaid
flowchart LR
    subgraph SM90["GmmaDescriptor (SM90, 64-bit)"]
        A1["start_address: 14bit<br>(smem地址>>4)"]
        A2["layout_type: 2bit<br>(swizzle模式)"]
        A3["LBO: 14bit<br>(原子内偏移)"]
        A4["SBO: 14bit<br>(原子间步长)"]
        A5["base_offset: 3bit"]
        A1 --- A2 --- A3 --- A4 --- A5
    end
    subgraph SM100["UMMA::SmemDescriptor (SM100)"]
        B1["start_address: 16bit"]
        B2["layout_type: 8bit"]
        B3["LBO / SBO: 各14bit"]
        B4["version=1 + lbo_mode=0"]
        B1 --- B2 --- B3 --- B4
    end

    subgraph Instr["InstrDescriptorBlockScaled (32-bit)"]
        C1["a_format: 3bit (E4M3/E5M2/E2M3/E3M2/E2M1)"]
        C2["m_dim: 5bit (M>>4)"]
        C3["n_dim: 6bit (N>>3)"]
        C4["a/b_sf_id: 各2bit (TMEM地址高2位)"]
        C5["scale_format: 1bit + k_size: 1bit"]
        C1 --- C2 --- C3 --- C4 --- C5
    end
```

---

## 图 11：CUDA → Ascend 概念映射（对应 notes/19-21）

> 🖼 渲染图：![图 11](</slides/diagrams/fig11.png>)

```mermaid
flowchart LR
    subgraph CUDA["NVIDIA（GPU）"]
        A1["SM / warpgroup"]
        A2["寄存器 / smem"]
        A3["TMEM（SM100）"]
        A4["CUDA stream / PDL"]
        A5["FlashMLA / DeepGEMM"]
    end
    subgraph NPU["昇腾（NPU）"]
        B1["AIC（cube）/ AIV（向量）核"]
        B2["UB（统一缓冲）/ vreg"]
        B3["L0C / 向量寄存器"]
        B4["torch.npu stream / ACL graph"]
        B5["ATB 扩展 / TileLang / CANN 算子"]
    end
    A1 <--> B1
    A2 <--> B2
    A3 <--> B3
    A4 <--> B4
    A5 <--> B5
```

---

## 图 12：KV cache 字节布局（对应 notes/12 §6，kv_cache_format.h:5-44）

> 🖼 渲染图：![图 12](</slides/diagrams/fig12.png>)

```mermaid
flowchart LR
    subgraph V41["V4.1 fp8：528 B/token（交错 interleaved）"]
        A1["512 B fp8 e4m3<br>（NoPE 448 + RoPE 64，全量化）"] --> A2["16 B scale ue8m0<br>（每 32 维一个）"]
        A1 -.->|"每 token 自带 scale → 相邻 token 相距 528B"| A2
    end
    subgraph V4["V4 fp8：584 B/token（非交错）"]
        B1["448 B fp8 NoPE"] --> B2["64 B bf16 RoPE（不量化）"]
        B2 --> B3["8 B scale（7+1 pad）"]
    end
    subgraph V32["V3.2 fp8：656 B/token"]
        C1["512 B fp8 NoPE"] --> C2["16 B fp32 scale ×4"] --> C3["128 B bf16 RoPE"]
    end
    subgraph V41F4["V4.1 fp4（extra cache）：288 B/token"]
        D1["256 B e2m1 fp4"] --> D2["32 B e4m3 scale"]
    end
```

> 关键：**V4.1 是「数据行 + scale 行交错」**（每 token 自带 scale），V3.2/V4 是「page 的数据行在前、
> 所有 scale 行在后」—— 字节数没变但布局不同，旧布局写进新 kernel **不会报错、只会被误读**
> （kv_cache_format.h:12-13）。

---

## 图 13：PagedAttention 逻辑块 → 物理块映射（对应 P2）

> 🖼 渲染图：![图 13](</slides/diagrams/fig13.png>)

```mermaid
flowchart LR
    subgraph 逻辑["逻辑视角（每个请求）"]
        L["seq 逻辑块 0,1,2,3（连续下标）"]
    end
    subgraph 映射["block table（逻辑→物理）"]
        T["req_blocks: [物理块号列表]"]
    end
    subgraph 物理["物理 KV 池（共享）"]
        P0["物理块 5"]
        P1["物理块 2"]
        P2["物理块 7"]
        P3["物理块 9"]
    end
    L --> T
    T --> P0
    T --> P1
    T --> P2
    T --> P3
    R1["请求 A 和 B 共享同一物理块<br>（prefix cache：ref_cnt++）"] -.-> P2
```

---

## 图 14：EP 分布式组关系（对应 Q10 / notes/05）

> 🖼 渲染图：![图 14](</slides/diagrams/fig14.png>)

```mermaid
flowchart TD
    subgraph 世界["8 卡示例"]
        G0["TP组0<br>卡0 卡1"]
        G1["TP组1<br>卡2 卡3"]
        G2["TP组2<br>卡4 卡5"]
        G3["TP组3<br>卡6 卡7"]
    end
    G0 -.->|"PP 组：TP组0→1→2→3（流水）"| G1
    G1 -.->|"PP 组"| G2
    G2 -.->|"PP 组"| G3
    G0 -.->|"DP/EP 组：每组同号卡"| G1
    G1 -.->|"DP/EP 组"| G2
    G2 -.->|"DP/EP 组"| G3
```

> 5D 并行 = TP × PP × DP × EP × CP 的 **ProcessGroup 集合**；同一张卡同时属于多个组
> （TP 组内通信 + PP 组间流水 + EP 组 all-to-all），组由 `initialize_model_parallel` 建立
> （parallel_state.py:2085）。

---

## 图 15：grid_sync 标签位翻转（对应 notes/26 §3，barrier.cuh:35-53）

> 🖼 渲染图：![图 15](</slides/diagrams/fig15.png>)

```mermaid
sequenceDiagram
    participant C as 计数槽 (grid_sync_count)
    participant S0 as SM 0
    participant S1 as SM 1
    participant Sk as SM k (k≠0)
    Note over C: 初始 0
    S0->>C: 加 (0x80000000 - (kNumSMs-1))<br>→ 计数 = 0x80000001 起步
    S1->>C: 加 1
    Sk->>C: 加 1 (共 kNumSMs-1 个)
    Note over C: 总和 = 0x80000000 + kNumSMs<br>→ 最高位翻转（tag bit 置位）
    S0->>S0: 轮询 (new ^ old) & 0x80000000<br>= 标签翻转 = 全员到齐
    S1->>S1: 各自等自己那次加之后的翻转
    Sk->>Sk: 同上（幂等）
```

> 关键：SM0 加「带标签的负偏移」，其他 SM 各加 1 → 总贡献恰好翻转最高位。
> 每个 SM 用自己的 old_value 判断「我加之后有没有翻」—— 不用 cooperative launch
> 也能全网格同步。

---

## 图 16：nvlink_barrier 相位轮转（对应 notes/26 §4，barrier.cuh:55-94）

> 🖼 渲染图：![图 16](</slides/diagrams/fig16.png>)

```mermaid
stateDiagram-v2
    [*] --> Phase0_Plus
    Phase0_Plus: counter 低2位 = 00<br>phase=0, sign=0
    Phase0_Plus --> Wait0: 每 rank 对 signal[0] +1
    Wait0: 等 signal[0] == kNumRanks
    Wait0 --> Phase1_Minus: counter++ → 01<br>phase=1, sign=0
    Phase1_Minus: counter 低2位 = 01<br>phase=1, sign=0
    Phase1_Minus --> Wait1: 每 rank 对 signal[1] +1
    Wait1: 等 signal[1] == kNumRanks
    Wait1 --> Phase2_Minus: counter++ → 10<br>phase=0, sign=1
    Phase2_Minus: counter 低2位 = 10<br>phase=0, sign=1
    Phase2_Minus --> Wait2: 每 rank 对 signal[0] -1
    Wait2: 等 signal[0] == 0（减到 0）
    Wait2 --> Phase3_Minus: counter++ → 11<br>phase=1, sign=1
    Phase3_Minus: counter 低2位 = 11<br>phase=1, sign=1
    Phase3_Minus --> Wait3: 每 rank 对 signal[1] -1
    Wait3: 等 signal[1] == 0
    Wait3 --> Phase0_Plus: counter++ → 00（回绕）
```

> 关键：`counter & 3` 编码 `(phase, sign)`，两个 signal 槽轮流用；
> sign 翻转表示「这次是减到 0」—— **复用同一内存槽免清零**，和 L2KBlockDependency
> 的 parity 是同一思想。

---

## 图 17：EngineCore.step() 一次迭代（对应 Q8，core.py:713-743）

> 🖼 渲染图：![图 17](</slides/diagrams/fig17.png>)

```mermaid
sequenceDiagram
    participant E as EngineCore
    participant S as Scheduler
    participant M as ModelExecutor
    E->>S: has_requests()
    alt 无请求
        E-->>E: return ({}, False)
    else 有请求
        E->>S: schedule(throttle_prefills)
        S-->>E: SchedulerOutput
        E->>M: execute_model(output, non_block=True)
        E->>S: get_grammar_bitmask(output)
        E->>E: _process_aborts_queue()（执行期间的 abort）
        E->>E: _wait_for_output(future)（阻塞等模型输出）
        alt model_output is None
            E->>M: sample_tokens(grammar_output)
        end
        E->>S: update_from_output(scheduler_output, model_output)
        S-->>E: EngineCoreOutputs（新 token/EOS/停止）
        E->>E: attach_iteration_details + weight_version
        E-->>E: return (outputs, executed)
    end
```

---

## 图 18：TP 切分 Column vs Row（对应 Q9，linear.py:439/1686）

> 🖼 渲染图（Column）：![图 18a](</slides/diagrams/fig18.png>)
> 🖼 渲染图（Row）：![图 18b](</slides/diagrams/fig18_2.png>)

```mermaid
flowchart LR
    subgraph COL["ColumnParallelLinear（按输出维切）"]
        C0["X (M×K)"] --> C1["A_1 (K×N/p)"]
        C0 --> C2["A_2 (K×N/p)"]
        C0 --> C3["A_p (K×N/p)"]
        C1 --> C4["Y_1"]
        C2 --> C5["Y_2"]
        C3 --> C6["Y_p"]
        C4 --> C7["gather → Y (M×N)"]
        C5 --> C7
        C6 --> C7
        note["例：qkv_proj / gate_up_proj —— 每 rank 算自己那列，输出拼接"]
    end
```

```mermaid
flowchart LR
    subgraph ROW["RowParallelLinear（按输入维切）"]
        R0["X_1 (M×K/p)"] --> R1["B_1 (K/p×N)"]
        R0 --> R2["B_2 (K/p×N)"]
        R0 --> R3["B_p (K/p×N)"]
        R1 --> R4["部分和 1"]
        R2 --> R5["部分和 2"]
        R3 --> R6["部分和 p"]
        R4 --> R7["all-reduce → Y (M×N)"]
        R5 --> R7
        R6 --> R7
        note2["例：o_proj / down_proj —— 每 rank 算一部分 K，输出求和"]
    end
```

> 对照：Column 输出沿 N 切（每 rank 独立输出，gather）；Row 输入沿 K 切
> （每 rank 部分和，all-reduce）。attention 的 QKV 用 Column、O 用 Row，
> 一个完整 attention 只有一次 all-reduce。

---

## 图 19：DeepEP dispatch 时序（对应 notes/15 §3-4，dispatch.cuh:78-391）

> 🖼 渲染图：![图 19](</slides/diagrams/fig19.png>)

```mermaid
sequenceDiagram
    participant CPU as CPU
    participant D as dispatch kernel
    participant N as notify warp
    participant R as 对端 rank
    CPU->>D: dispatch(x, topk_idx, topk_weights)
    D->>N: ① 统计每 rank/专家 token 数
    N->>R: ② gin.put_value（通知对端 token 数）
    N->>N: ③ grid 归约计数
    D->>D: ④ dispatch warp：TMA load x
    D->>D: ⑤ top-k 去重（同 token 多 topk 命中同 rank 只发一次）
    D->>R: ⑥ 写对端 recv 缓冲（slot 分配）
    D-->>CPU: 返回 EventOverlap（不等通信完成）
    Note over CPU: defer_epilogue：计算流继续
    CPU->>R: ⑦ event.current_stream_wait() 后才等通信 + 跑拷贝 epilogue
    R->>R: ⑧ 对端读自己缓冲 → permute → 专家计算
```

> 关键：⑥⑦ 之间 CPU 不阻塞（EventOverlap），PDL 让 combine 与下一个 kernel 尾首重叠。

---

## 图 20：CANN host tiling → device kernel（对应 notes/19，engram_fused_weight_tiling_arch35.cpp:151-198）

> 🖼 渲染图：![图 20](</slides/diagrams/fig20.png>)

```mermaid
flowchart TD
    subgraph HOST["host 侧（CPU，tiling）"]
        H1["接收输入 shape + 硬件信息"] --> H2["算 totalElements"]
        H2 --> H3["tiling：blockSize = (ubSize-256)/16<br>perCoreElem / blockFactor / tailBlockFactor"]
        H3 --> H4["打包 TilingData（8 字段）"]
        H4 --> H5["SetBlockDim(usedCoreNums) + 启动 kernel"]
    end
    subgraph DEV["device 侧（AscendC kernel）"]
        D1["GetBlockNum / GetBlockIdx"] --> D2["头核循环：每核整块元素"]
        D2 --> D3["尾核循环：分剩余元素（perCoreTailElem）"]
        D3 --> D4["UB 双缓冲：x1/x2 bf16 + y f32"]
        D4 --> D5["向量指令（AscendC API）写回"]
    end
    H5 -->|"启动"| D1
    H4 -->|"TilingData 经参数传入"| D1
```

> 关键：UB 预算 16B/元素（x 双缓冲 bf16 8B + y 双缓冲 f32 8B）推出 blockSize；
> 头核/尾核循环次数不同是因为尾核要分剩余元素。

---

## 图 21：PP 1F1B 流水与气泡（对应 Q11，notes/05）

> 🖼 渲染图：![图 21](</slides/diagrams/fig21.png>)

```mermaid
flowchart LR
    subgraph W["① warmup（填充流水）"]
        W1["Stage0: F0"] --> W2["F1"] --> W3["F2"] --> W4["F3"]
    end
    subgraph S["② steady state（1F1B 交错）"]
        S1["F4 → B0"] --> S2["F5 → B1"] --> S3["F6 → B2"] --> S4["F7 → B3"]
    end
    subgraph C["③ cooldown（排空）"]
        C1["B4"] --> C2["B5"] --> C3["B6"] --> C4["B7"]
    end
    W4 --> S1
    S4 --> C1

    subgraph BUB["气泡（Stage 等待上游/下游）"]
        b1["head bubble：warmup 期间下游空等 = PP-1"]
        b2["tail bubble：cooldown 期间上游空等 = PP-1"]
        b3["气泡率 = (PP-1) / (PP-1+mb)"]
    end
    W1 -.-> b1
    C4 -.-> b2
```

> 图读法：warmup 阶段只有 forward（下游还没数据 → 气泡 PP-1 步）；steady 阶段
> 一 forward 一 backward 交错填满；cooldown 只剩 backward（上游已空闲 → 尾部气泡）。
> mb（micro-batch）越大，气泡占比越小 —— `(PP-1)/(PP-1+mb)`。
> 注：vLLM **推理**没有训练的反向 1F1B，但 PP stage 间 isend/irecv 的流水结构同构；
> 推理的「warmup 气泡」表现为首个 token 延迟（TTFT）。

> 气泡率 = `(PP-1)/(PP-1+mb)`（mb = micro-batch 数）。PP 越大气泡越多，靠增多 micro-batch 摊薄。
> vLLM 推理**没有**训练那种 1F1B 交错调度（无梯度/无反向），但 stage 间 isend/irecv 流水同构。

---

## 图 22：FlashMLA REUSE_ROPE 显存复用（对应 notes/12 §A3，traits.h:24-26,83）

> 🖼 渲染图：![图 22](</slides/diagrams/fig22.png>)

```mermaid
flowchart LR
    subgraph K["KV tile：576 = 512 NoPE + 64 RoPE"]
        K1["sK [64, 512] NoPE"] --> K2["sK 第 8 tile = RoPE 64 维"]
    end
    subgraph Q["Q tile 布局（同样 64 一 tile）"]
        Q1["sQ tile 0-7 (512 维)"] --> Q2["sQ 第 8 tile = Q 的 RoPE 64 维"]
    end
    Q2 -->|"① 先预取进寄存器 rQ8"| R["rQ8（QKᵀ 用）"]
    R -->|"② sQ 第 8 tile 不再被读"| S["sP1 复用这块 smem（[64,64] bf16 = 8KB）"]
    S -->|"③ smem_sP 只需 1 块而非 2 块"| O["occupancy ↑"]
```

> 关键：`REUSE_ROPE = (TILE_SIZE_K == PAGE_BLOCK_SIZE) && (TILE_SIZE_K == HEAD_DIM_K - HEAD_DIM_V)`
> → 64==64 && 64==64；因为 576-512=64 恰好一个 K tile，Q 的 RoPE 列与 P 矩阵第二缓冲
> 同形状，预取进寄存器后 smem 可安全别名 —— 「576/512/64 的整除关系直接变成内存优化」。

---

## 图 23：DeepGEMM grouped GEMM 调度（对应 notes/16 §3，scheduler/gemm.cuh:51-215）

> 🖼 渲染图：![图 23](</slides/diagrams/fig23.png>)

```mermaid
flowchart TD
    subgraph T["四种 GemmType"]
        N["Normal：num_blocks = m_blocks×n_blocks×splitK"]
        MGC["MGroupedContiguous：<br>offset = grouped_layout[m_block*BLOCK_M]<br>（每行专家 id，块内同专家）"]
        MGM["MGroupedMasked：<br>offset = current_group_idx（psize 掩码）"]
        KG["is_k_grouped_contiguous：<br>offset = current_group_idx × shape_dim<br>（group_idx 当 M 偏移）"]
    end
    T --> S["get_global_idx → 全局地址"]
    S --> SW["get_swizzled_block_idx<br>（kNum1DBlocksPerGroup 分组，L2 友好）"]
    SW --> MAC["kIsMulticastOnA：<br>主维 = n_blocks，次维 = m_blocks"]
    MAC --> W["每 block 从 0 到 num_blocks 贪心分配"]
```

> 关键：`grouped_layout` 两种语义 —— **contiguous**（每行专家 id，取块首 `[m_block*BLOCK_M]`
> 即够，因为同一块必属同一专家）vs **psum**（累计终点）。swizzle 分组是为了 L2 复用。

---

## 图 24：DeepJIT 编译与磁盘缓存（对应 notes/17，runtime.hpp:97-103 / disk.hpp:47-74）

> 🖼 渲染图：![图 24](</slides/diagrams/fig24.png>)

```mermaid
sequenceDiagram
    participant S as 源码 + options
    participant K as cache_key
    participant D as 磁盘缓存 root
    participant C as nvcc/编译器
    participant T as 临时目录
    S->>K: ① extra_signature + 编译器版本 + 选项 + post hook + 代码哈希
    K-->>K: 5 部分 join → digest
    K->>D: ② 查 <root>/cache/<tag>.<digest>/.committed
    alt 命中
        D-->>S: 直接加载产物（hit）
    else 未命中
        K->>T: ③ 建临时目录（写在 root 内）
        T->>C: ④ 调编译器编译
        C-->>T: 产物文件
        T->>T: ⑤ write_file_sync(.committed) + fsync
        T->>D: ⑥ 原子 rename 为正式条目
        D-->>S: 成功（并发安全：临时目录隔离 + 原子发布）
    end
```

> 关键：**临时目录写在 root 内 + 先写 `.committed` 标记 + 原子 rename** —— 多进程/多节点
> 同时编译不会互相踩（各自临时目录），rename 原子性保证读者永远看到完整条目。

---

## 图 25：Mega MoE 环形槽生命周期（对应 notes/24 §3）

> 🖼 渲染图：![图 25](</slides/diagrams/fig25.png>)

```mermaid
stateDiagram-v2
    [*] --> 空闲: l1_empty_count 计满
    空闲 --> 已填充: TMA 拉取到达<br>l1_full_count++
    已填充 --> 计算中: MMA warp 消费
    计算中 --> 已写回: epilogue 写 l1_acts
    已写回 --> 空闲: l1_empty_count++（槽可复用）
    已写回 --> L2依赖就绪: 翻转 64-bit mask 对应 bit
    L2依赖就绪 --> [*]: L2 GEMM 等位后消费
```

> 关键：`l1_full_count`（到达数）与 `l1_empty_count`（复用数）**双计数**分别管
> 「数据到没到」和「槽能不能复用」；L2 的 K 块依赖由 64-bit mask 的位翻转表示
> （`red_xor_rel`），round 用完翻转 parity 免清零。

---

## 图 26：NPU MLA 四路选择 + QuantFlashMLA 量化补偿（对应 notes/36）

> 🖼 渲染图：![图 26](</slides/diagrams/fig26.png>)

```mermaid
flowchart TD
    subgraph 选择["四路 backend 选择（mla_v1.py:480-513）"]
        C1["A3 sink（A3 硬件）"] -->|"是"| S1["用 A3MLAAdapter"]
        C2["FlashMLA wheel 可用？<br>head 数匹配 且 已装"] -->|"是"| S2["FlashMLA / QuantFlashMLA"]
        C2 -->|"否"| S3["FIA（NPU 原生降级）"]
    end

    S1 --> G["group 内必须同一条路<br>（不同层混用 → ValueError）"]
    S2 --> G
    S3 --> G

    subgraph QF["QuantFlashMLA（FP8 cache 量化）"]
        W["写入：prefill 后写 cache"]
        W --> W1["latent(512): ×fak_descale_reciprocal<br>静态 scale 量化 → fp8"]
        W --> W2["RoPE(64): unit scale<br>直接 cast fp8"]
        R["读取：decode query"]
        R --> R1["q_rope ÷ kv_descale（补偿 unit-scale RoPE）"]
        R1 --> R2["cat(q_nope, q_rope) 576 维<br>→ npu_dynamic_quant（每 token/head 一个 scale）"]
        W1 --> K["c_KV(FP8 cache)"]
        W2 --> K
        K --> M["FlashMLA/外部算子 576 维点积<br>等效应用 k_descale"]
        R2 --> M
    end
```

> 读法：上半是四路选择（A3 > FlashMLA > FIA），下半是 QuantFlashMLA 的量化闭环
> （写入静态量化 + 读取动态量化 + k_descale 补偿 → 等效对 576 维点积应用统一 scale）。

---

## 图 27：SGLang Radix 树 match 与节点分裂（对应 notes/37）

> 🖼 渲染图：![图 27](</slides/diagrams/fig27.png>)

```mermaid
flowchart TD
    Root["root"] --> A["A（token 段）"]
    A --> AB["AB（A+B 共享段）"]
    AB --> ABC["ABC"]
    AB --> ABD["ABD"]

    subgraph 分裂前["match(AX...) 命中 AB 段中间（只匹配 A）"]
        X1["新请求 AX..."] -.->|"match 到 A 为止"| AB
    end
    subgraph 分裂后["_split_node：AB 分成 A' + B'"]
        A2["A'（共享前缀，继承 priority）"] --> B2["B'（原 AB 剩余段）"]
        B2 --> B2C["B'C / B'D"]
    end
```

> 读法：上部分是原树（root→A→AB→ABC/ABD）；下两框是「命中段中间」时发生的事 ——
> 新请求 AX 只匹配到 A，`_split_node` 把 AB 拆成 A'（共享前缀，继承 priority/lock_ref）
> 和 B'（原剩余段），B'C/B'D 挂在 B' 下。下次请求就能从更深的 A' 处续算。

---

## 图 28：学习项目全景（6+ 框架 × 材料体系）

> 🖼 渲染图：![图 28](</slides/diagrams/fig28.png>)

```mermaid
mindmap
  root((推理框架学习项目))
    框架线
      vLLM 主线
        P0-P5 请求流/调度/分布式
        P7 面试
      DeepSeek 算子栈 P8
        FlashMLA / DSA / DeepEP
        DeepGEMM / DeepJIT
        Mega MoE + MMA 底层
      Ascend P6
        CANN / vllm-ascend 插件
        NPU MLA / FIA / mxllm
      SGLang
        RadixCache / 调度 / KV 生命周期 / MoE
      llama.cpp + lmdeploy
        GGML / BlockTrie
      TensorRT-LLM
        attention 后端 / executor ABC
      DeepInfer
        异步调度 / SWA replay / batch-invariant
      投机解码
        DSpark / DFlash / Eagle3
    材料体系
      66 篇配图笔记
      108 题面试清单
      35 张图
      7 篇范本
      15 天计划
    核心概念
      前缀缓存
        块哈希 vLLM
        块树 lmdeploy
        基数树 SGLang
      KV cache 布局
      MMA 三架构
      EP 通信
    当前状态
      材料 100%
      复述待你
```

> 读法：上部分是学习范围（6+ 框架 + Ascend + 投机解码），左下是材料体系，
> 右下是贯穿的核心概念，底部是当前状态 —— 打开这张图就能回答「我学到哪了、还剩什么」。

---

---

## 图 29：SGLang 调度骨架 + RadixCache 准入（对应 notes/38）

> 🖼 渲染图：![图 29](</slides/diagrams/fig29.png>)

```mermaid
flowchart LR
    subgraph 决策["get_next_batch_to_run 骨架"]
        direction TB
        G1["① 合并上轮 prefill"]
        G2["② 弹性缩容过渡？"]
        G3["③ get_new_batch_prefill"]
        G4{"新 prefill?"}
        G5["跑 prefill"]
        G6["update_running_batch → decode"]
        G1 --> G2 --> G3 --> G4
        G4 -->|"有"| G5
        G4 -->|"无"| G6
    end
    subgraph 准入["RadixCache 参与准入"]
        direction TB
        A1["① match_kv_cache<br>prefix_len / last_node"]
        A2["② in-batch 去重<br>同前缀只留 leader"]
        A3["③ add_one_req<br>双预算"]
        A4["④ _lock_node 防 evict"]
        A5["can_run_list → run_batch"]
        A1 --> A2 --> A3 --> A4 --> A5
    end
    G3 --> A1
    A5 --> G5
```

> 读法：左列是批决策骨架（合并→尝试 prefill→否则 decode），右列是 RadixCache 如何
> 参与准入（match 落库→in-batch 去重→双预算→加锁→运行）。

---

## 图 30：function call 流式状态机（对应 Q15 / notes/04）

> 🖼 渲染图：![图 30](</slides/diagrams/fig30.png>)

```mermaid
stateDiagram-v2
    [*] --> 等待tool_call: 每次收到 delta_text
    等待tool_call --> 检测到开始: 含 <tool_call>
    检测到开始 --> in_function: 含 <function=name>
    in_function --> 解析参数: 含 <parameter=name>
    解析参数 --> in_function: </parameter> 结束<br>param_count++
    解析参数 --> JSON构建: json_started
    JSON构建 --> JSON构建: 累积片段<br>（streamed_args_for_tool）
    JSON构建 --> in_function: json_closed<br>参数完成
    in_function --> 检测到开始: 下一个 <function=...>
    检测到开始 --> [*]: delta_text 空（EOS）<br>检查完整 → 返回/清空
```

> 读法：每次新 token 都推进状态机 —— 7 个状态变量（is_tool_call_started /
> in_function / in_param / json_started / json_closed / param_count / accumulated_params）
> 决定「现在在解析哪个 XML 段」。JSON 参数是流式累积的（streamed_args_for_tool），
> EOS 时检查完整性再决定返回还是清空。

---

## 图内容准确性抽查记录（2026-12-19）

| 图 | 核验内容 | 结论 |
|---|---|---|
| fig12 KV 布局 | 528/584/656/288 字节数 + V41 tile=32 | ✅ 与 `kv_cache_format.h` 一致 |
| fig27 Radix 分裂 | priority 继承 / 新节点=前缀段 / 原节点=剩余段 / lock_ref 继承 | ✅ 与 `_split_node` 一致 |
| fig25 环形槽 | `l1_full_count`/`l1_empty_count` 双计数 | ✅ 与 kernel 一致 |
| fig4 Mega MoE | `src_metadata` 三元组 = rank/token/topk | ✅ 与 `layout/mega_moe.cuh:47-50` 一致 |
| fig17 EngineCore | wait 在 process 之前 | ✅ 之前已修正 |

> 抽检方法：图表里的每个数字/字段名/顺序都回源码 grep 确认，不靠记忆。

---

## 链接完整性审计（2026-12-19）

| 检查项 | 结果 |
|---|---|
| 笔记间 Markdown 链接（notes/*.md 互引） | ✅ 0 破损 |
| 笔记内图片引用（32 处 `slides/diagrams/figN.png`） | ✅ 0 破损 |
| deck 图引用（11 处 chip/内嵌） | ✅ 0 破损 |
| 画廊页引用（31 处） | ✅ 0 破损 |

---

## 图 31：八框架 × 四维度总览（架构/前缀缓存/调度/量化）

> 🖼 渲染图：![图 31](</slides/diagrams/fig31.png>)

```mermaid
flowchart TB
    subgraph 框架["八框架总览"]
        F1["vLLM"]
        F2["SGLang"]
        F3["llama.cpp"]
        F4["lmdeploy"]
        F5["TensorRT-LLM"]
        F6["mlx-lm"]
        F7["mlc-llm"]
        F8["TGI"]
    end

    subgraph 前缀缓存["前缀缓存谱系"]
        P1["块哈希表<br>（vLLM: 16-token block）"]
        P2["块级基数树<br>（lmdeploy: block_size 块）"]
        P3["token 级基数树<br>（SGLang: 任意前缀）"]
        P4["预分配池 + cell 复用<br>（llama.cpp: n_ctx×层）"]
        P5["（TRT-LLM: engine 内规划）"]
        P6["预分配 + offset<br>（mlx-lm: 统一内存）"]
        P7["（mlc-llm: TVM 编译）"]
        P8["block 对齐 radix<br>（TGI: 源自 SGLang）"]
    end

    subgraph 调度["调度/引擎"]
        S1["无相位 token 追平<br>（vLLM）"]
        S2["forward_mode 合并<br>（SGLang）"]
        S3["用户手动 llama_batch<br>（llama.cpp）"]
        S4["PyTorch Scheduler<br>（lmdeploy）"]
        S5["GenerationExecutor ABC<br>（TRT-LLM submit/await）"]
        S6["无（单机，MLX 懒执行）<br>（mlx-lm）"]
        S7["EngineAction 对象化<br>（mlc-llm: Step 分发）"]
        S8["Rust router<br>（TGI: 多后端 Backend trait）"]
    end

    subgraph 量化["量化"]
        Q1["FP8 per-tensor/block<br>（vLLM）"]
        Q2["MXFP8 recipe 驱动<br>（SGLang）"]
        Q3["q4_0 每32元素 fp16 scale<br>（llama.cpp）"]
        Q4["TurboMind/PyTorch 量化<br>（lmdeploy）"]
        Q5["（TRT-LLM: 引擎内 FP8/FP4）"]
        Q6["QuantizedKVCache<br>（mlx-lm: 64组 4-8bit）"]
        Q7["TVM 量化<br>（mlc-llm）"]
        Q8["（TGI: 随后端）"]
    end

    F1 --> P1 & S1 & Q1
    F2 --> P3 & S2 & Q2
    F3 --> P4 & S3 & Q3
    F4 --> P2 & S4 & Q4
    F5 --> P5 & S5 & Q5
    F6 --> P6 & S6 & Q6
    F7 --> P7 & S7 & Q7
    F8 --> P8 & S8 & Q8
```

> 读法：一个框架一行 —— 前缀缓存结构、调度方式、量化选择。
> 这是八框架学习（notes/41,44,46-52,69,79,80,81）的一页收口。

---

## 图 32：学习路径图（五阶段 × 61 篇笔记）

> 🖼 渲染图：![图 32](</slides/diagrams/fig32.png>)

```mermaid
flowchart LR
    subgraph 阶段1["阶段一：入门（1-2 周）"]
        A1["00-03 请求流/prefill/block/调度"]
        A2["04 function call → 05 分布式 → 06 Ascend 概览"]
    end
    subgraph 阶段2["阶段二：核心算子（2-3 周）"]
        B1["12 FlashMLA → 13 DeepSelect → 14 DSA"]
        B2["15 DeepEP → 16 grouped GEMM → 17 DeepJIT → 18 TileKernels"]
    end
    subgraph 阶段3["阶段三：Ascend 深潜（1-2 周）"]
        C1["19 CANN → 20 vllm-ascend → 21 NPU MLA"]
        C2["36 FIA → 76 mxllm/PAQ"]
    end
    subgraph 阶段4["阶段四：硬核（3-4 周）"]
        D1["22-26 Mega MoE 五篇"]
        D2["27 SM90 → 28 WGMMA → 29 tcgen05 → 30 TMEM → 31 epilogue → 32 SM120"]
    end
    subgraph 阶段5["阶段五：跨框架+系统（2-3 周）"]
        E1["37-45 SGLang → 46-47 llama.cpp → 48-52 对照/lmdeploy"]
        E2["69 TRT-LLM → 70 八框架总表 → 71 投机解码 → 72-75 DeepInfer"]
        E3["78 vLLM spec_decode → 79 mlx-lm → 80 mlc-llm → 81 TGI"]
    end
    A1 --> A2 --> B1 --> B2 --> C1 --> C2 --> D1 --> D2 --> E1 --> E2 --> E3
```

> 读法：一条主线五个阶段 —— 先 vLLM 主线（建立框架感），再 DeepSeek 算子（核心），
> 然后 Ascend（工作相关），硬核 MMA/Mega MoE（深度），最后跨框架+系统（广度）。
> 每阶段后做一次复述（notes/34 计划）。

---

## 图 33：投机解码流程（draft 猜 → target 验证 → 拒绝采样）

> 🖼 渲染图：![图 33](</slides/diagrams/fig33.png>)

```mermaid
flowchart LR
    subgraph draft["draft 模型（小）"]
        D1["猜 k 个 token<br>（block 并行 / 自回归）"]
    end
    subgraph target["target 模型（大）"]
        T1["一次前向验证 k+1 个位置"]
        T2["按序比较 p_target vs p_draft"]
    end
    subgraph accept["拒绝采样（无损）"]
        A1["接受前缀：min(1, p_t/p_d)"]
        A2["首个被拒 token → 用 target 采样补"]
        A3["被拒点之后全部丢弃"]
    end
    D1 --> T1 --> T2 --> A1
    A1 -->|"接受 ≥1 → 一步多 token"| OUT["输出 n 个新 token"]
    A1 --> A2 --> A3
    A3 -.->|"被拒丢弃（保分布一致）"| OUT

    style D1 fill:#e3f2fd
    style T1 fill:#fff3e0
    style A1 fill:#e8f5e9
```

> 读法：小模型猜 k 个 → 大模型一次验证 k+1 个 → 拒绝采样（min(1,p_t/p_d)）决定接受
> 前缀 → 一步产出 ≥1 个 token。接受率越高加速越大（2-3×）。
> 训练侧 = DeepSpec（notes/71），推理侧 = vLLM spec_decode（notes/78）。

---

## 图 34：学习闭环（读 → 练 → 测 → 复 → 考）

> 🖼 渲染图：![图 34](</slides/diagrams/fig34.png>)

```mermaid
flowchart LR
    subgraph 学["📖 学"]
        A1["读笔记+图<br>（66 篇配图笔记 / 35 图）"]
        A2["开源码对照<br>（行号核验过）"]
    end
    subgraph 练["✍️ 练"]
        B1["Day 1-14 学习包<br>（98/98 零门槛）"]
        B2["自己讲 1 分钟<br>（关掉材料）"]
    end
    subgraph 测["🧪 测"]
        C1["速测卡 98 题<br>（知识点）"]
        C2["费曼自测 315 题<br>（理解）"]
    end
    subgraph 复["🔁 复"]
        D1["间隔重复<br>（1/3/7/14/30 天）"]
        D2["卡点追踪<br>（清零=掌握）"]
    end
    subgraph 考["🎓 考"]
        E1["模拟面试<br>（3 轮 × 5 题）"]
        E2["毕业验收<br>（三级 + 5 实验）"]
    end
    A1 --> A2 --> B1 --> B2 --> C1 --> C2 --> D1 --> D2 --> E1 --> E2
    E2 -.->|"没通过→回炉"| B2
```

> 读法：这是整个项目的**使用流程** —— 每一环都有对应材料（注释里标了数量）。
> 核心纪律：练的环节必须「关掉材料自己讲」；考没通过就回炉重练。

---

## 图 35：执行模型谱系（解释 → 图 → 编译 → 统一内存 → 服务）

> 🖼 渲染图：![图 35](</slides/diagrams/fig35.png>)

```mermaid
flowchart LR
    subgraph 解释型["运行时解释（灵活，改模型快）"]
        A1["vLLM<br>step 同步"]
        A2["SGLang<br>事件循环"]
        A3["lmdeploy<br>解释+C++"]
    end
    subgraph 图执行["图执行（设备无关）"]
        B1["llama.cpp<br>GGML DAG"]
    end
    subgraph 编译型["编译型（性能优先）"]
        C1["TRT-LLM<br>编译 engine"]
        C2["mlc-llm<br>TVM 编译"]
    end
    subgraph 统一内存["统一内存（无拷贝）"]
        D1["mlx-lm<br>MLX 懒执行"]
    end
    subgraph 服务["服务层（多后端）"]
        E1["TGI<br>Rust router"]
    end
    A1 --> A2 --> A3
    A3 --> B1
    B1 --> C1
    C1 --> C2
    C2 --> D1
    D1 --> E1
    A1 -.->|"同属解释型"| A3
```

> 读法：八框架按**执行模型**分类 —— 解释型（改模型快）→ 图执行（设备无关）→
> 编译型（性能优先）→ 统一内存（无拷贝）→ 服务层（多后端）。
> 这是 notes/70 的图化版：**执行模型决定设计复杂度**。

---

## 使用建议

1. 先看图建立**空间直觉**（数据从哪到哪、谁等谁）
2. 再回对应笔记读**为什么**（行号在笔记里）
3. 复述时能**白板画出**这些图 = 该主题真懂
4. 图有偏差以源码为准 —— 发现图与源码不符请告诉我修正

---

## 如何重新渲染（改图后）

```bash
# mermaid-cli 已装在 .tools/mmdc/（git 忽略，重装方法见下）
.tools/mmdc/node_modules/.bin/mmdc \
  -i slides/diagrams/mmd/figN.mmd \
  -o slides/diagrams/figN.png \
  -p slides/diagrams/puppeteer.json -b white -s 2

# 重装 mermaid-cli（如 .tools 丢失）：
#   npm install --prefix .tools/mmdc --cache .tools/.npm-cache @mermaid-js/mermaid-cli
# 依赖系统 chromium（/usr/bin/chromium），配置在 slides/diagrams/puppeteer.json
```
