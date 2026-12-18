# Day 3 学习包（自包含，90 分钟）

> 与 Day 1/2 同格式。题目：Q9-Q14（分布式：TP/PP/EP/DP/多卡启动/PD 分离）。

---

## ⏱ 90 分钟流程

| 时间 | 动作 |
|---|---|
| 0-20min | 读「背景」三节 + 看图 18（TP 切分）/ 图 21（PP 1F1B）/ 图 14（EP 组） |
| 20-40min | 打开 `linear.py:439`（ColumnParallelLinear）读类头 + `multiproc_executor.py:794` 附近 |
| 40-50min | **关掉这一页**，自己讲 Q9+Q10 |
| 50-60min | 对照「参考答案」（只看 Q9/Q10），漏 ≥2 点回读源码 |
| 60-80min | 同流程做 Q11-Q14 |
| 80-90min | 写进 notes/07 复述记录区，Day 3 涂 ✅ |

---

## 📖 背景（读完就够了）

**四种并行切分**：
- **TP（张量并行）**：把**一个算子的权重**切到多卡。
  - ColumnParallel：按**输出维**切（如 QKV/gate/up），各卡算部分输出 → **拼接**
  - RowParallel：按**输入维**切（如 o_proj/down_proj），各卡算部分和 → **all-reduce**
- **PP（流水并行）**：按**层**切 stage（每 stage 若干 transformer 层），stage 间传
  hidden_states，用 isend/irecv 流水（1F1B 见 notes/05）。
- **EP（专家并行）**：每个 rank 持**部分专家**；token 按 top-k 路由到目的 rank 的专家
  （dispatch 发 + combine 收+加权，all-to-all）。
- **DP（数据并行）**：每个 rank 持**完整模型**、处理不同请求（数据复制）。

**5D 并行拓扑**（`initialize_model_parallel`，`parallel_state.py:2085`）：
TP × PP × DP × EP × CP 各建一个 ProcessGroup，组内 rank 有映射。

**多卡怎么启动**：`collective_rpc` 把「方法名 + 参数」序列化 → 经 MQ 发给各 Worker 进程
执行 → 返回值回主进程。每个 Worker 跑自己的 `execute_model`。

**PD 分离**：prefill 实例算完 KV cache，经 RDMA（Mooncake/NIXL）传给 decode 实例；
decode 实例只做自回归（见 notes/08）。

---

## 🔍 三个必读源码位置

| 文件 | 行 | 看什么 |
|---|---|---|
| `third_party/vllm/vllm/model_executor/layers/linear.py` | **439** | `class ColumnParallelLinear` —— TP 列切 |
| 同文件 | **1686** | `class RowParallelLinear` —— TP 行切 |
| `third_party/vllm/vllm/distributed/parallel_state.py` | **2085** | `initialize_model_parallel` —— 5D 组 |

辅助：`v1/executor/multiproc_executor.py:794`（collective_rpc 注释）、`:306/339`（Worker 执行）

---

## ✅ 参考答案（讲完再看）

**Q9 TP 切分**
ColumnParallel（按输出维切：QKV/gate/up，输出**拼接**）vs RowParallel（按输入维切：
o_proj/down_proj，输出 **all-reduce**）；attention 用列切+行切+一次 all-reduce。
行号：`linear.py:439/1686`。

**Q10 5D 拓扑**
TP × PP × DP × EP × CP 的组（`_TP`/`_PP`/`_DP`/`_EP` 等 ProcessGroup），
`initialize_model_parallel`（`parallel_state.py:2085`）建组 + rank 映射。

**Q11 PP**
按层切 stage，stage 间传 hidden_states + `AsyncIntermediateTensors`；
isend/irecv（或 P2P）流水。行号：`multiproc_executor.py`。

**Q12 EP all-to-all**
每 rank 持部分专家；token 按 top-k 路由到目的 rank 专家；dispatch（发）+ combine
（收+加权）。`vllm/distributed/eplb/` + DeepEP。

**Q13 多卡启动**
`collective_rpc` 方法名+参数序列化 → MQ 发各 Worker 执行；Worker 里 `execute_model`。
行号：`multiproc_executor.py:306/339`。

**Q14 PD 分离**
prefill 算完 KV cache → RDMA（Mooncake/NIXL）传 decode 实例 → decode 只自回归。
`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/`。

---

## 🪞 复述模板（抄到 notes/07 复述记录区）

```markdown
## 2026-XX-XX: #9 TP 切分
**一句话回答**：（20 字内）
**2 分钟版**：（必须含：列切拼接/行切 all-reduce + 1 个行号）
**卡点**：（哪里讲不顺）
```

---

## 🚦 完成标准

- [ ] 6 题都能不看书各讲 1 分钟
- [ ] Q9 能画出 Column vs Row 的数据流（在纸上）
- [ ] Q10 能说出 5 个组名（TP/PP/DP/EP/CP）
- [ ] 每题至少 1 个行号/数字
- [ ] notes/34 Day 3 涂 ✅

> 卡住就回读源码。**没讲出来 = 没学。**
