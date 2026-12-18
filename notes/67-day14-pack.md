# Day 14 学习包（自包含，90 分钟）

> 与 Day 1-13 同格式。题目：Q19-Q21（开放题）+ Q71-Q78（跨框架）+ 全量抽查复盘。
> **这是 15 天系列的收口日** —— 之后就是 Day 15 模拟面试。

---

## ⏱ 90 分钟流程

| 时间 | 动作 |
|---|---|
| 0-20min | 读「背景」三节 + 看图 28（项目全景）/ 图 31（六框架四维） |
| 20-40min | 打开 `vllm/model_executor/models/registry.py`（模型注册）看结构 |
| 40-50min | **关掉这一页**，自己讲 Q19+Q20 |
| 50-60min | 对照「参考答案」（只看 Q19/Q20），漏 ≥2 点回读 |
| 60-80min | 同流程做 Q21 + Q71-Q78（跨框架 8 题快讲） |
| 80-90min | 🧪 **抽 5 题随机**：每题 2 分钟版带一个数字/行号；写复述记录，Day 14 涂 ✅ |

---

## 📖 背景（读完就够了）

**Q19 加新模型**：`vllm/model_executor/models/` 实现 `__init__`/`forward`/`load_weights`，
注册到 `registry.py`；配置进 `config.py`；测 `tests/models/`。

**Q20 QPS 瓶颈**：先看 GPU 利用率（<100% = 调度/CPU 瓶颈）、KV 占用、batch 大小；
调 `max_num_seqs`/`max_num_batched_tokens`、开 prefix cache、TP 扩卡、量化。

**Q21 vLLM 优势**：PagedAttention + 连续批处理 + 前缀缓存 + 多后端（CUDA/ROCm/TPU/NPU）
+ 生态（OpenAI 兼容、量化、结构化输出）。

**跨框架快讲（Q71-78）**：
- Q71 llama.cpp GGML：图执行（`ggml_tensor` op+src）+ 量化即类型
- Q72 q4_0：每 32 权重 = fp16 scale + 16B nibble = **4.5 bit**
- Q73 GGUF：magic+version → n_tensors/n_kv → kv 元数据 → tensor_info → 对齐 data
- Q74 三框架 KV：预分配 / 分块 / 树 —— **场景决定复杂度**
- Q75 llama_batch：用户手动传 pos + seq_id（无调度器）
- Q76 三框架调度：无相位 / forward_mode / ubatch
- Q77 vLLM FP8：per-tensor 或 block 128；block 只支持 dynamic 激活
- Q78 三框架量化：FP8 / MXFP8 / q4_0 的坐标（位宽×目标）

---

## 🔍 必读源码位置

| 文件 | 行 | 看什么 |
|---|---|---|
| `third_party/vllm/vllm/model_executor/models/registry.py` | — | 模型注册机制 |
| `third_party/llama.cpp/ggml/include/ggml.h` | **521** | ggml_tensor（op+src） |
| `third_party/llama.cpp/ggml/src/ggml-common.h` | **213** | block_q4_0 |
| `third_party/vllm/vllm/model_executor/layers/quantization/fp8.py` | **86/125** | FP8 方案/block-dynamic |

---

## ✅ 参考答案（讲完再看）

**Q19 加新模型**
`models/` 实现 `__init__`/`forward`/`load_weights`，注册 `registry.py`，配置 `config.py`，
测 `tests/models/`。

**Q20 QPS 瓶颈**
先看 GPU 利用率（<100% = 调度/CPU 瓶颈）、KV 占用、batch 大小；调
`max_num_seqs`/`max_num_batched_tokens`、开 prefix cache、TP 扩卡、量化。

**Q21 vLLM 优势**
PagedAttention + 连续批处理 + 前缀缓存 + 多后端 + 生态。

**Q71-78**：见上面「背景」的跨框架快讲（每题 2 句话 + 1 数字/行号）。

---

## 🪞 复述模板（抄到 notes/07 复述记录区）

```markdown
## 2026-XX-XX: #19 加新模型
**一句话回答**：（20 字内）
**2 分钟版**：（必须含：三步实现 + registry + 1 个路径）
**卡点**：（哪里讲不顺）
```

---

## 🚦 完成标准（15 天总收口）

- [ ] Q19-21 能讲（开放题 = 综合检验）
- [ ] Q71-78 每题能给出 1 个数字/行号
- [ ] 🧪 抽 5 题随机 2 分钟版通过（带数字/行号）
- [ ] 14 天打卡表全部 ✅
- [ ] 复述记录区 ≥ 1 条自己写的记录
- [ ] **明天做 Day 15 模拟面试**（notes/53，3 轮 × 5 题 + 评分卡）

> 15 天不是读完，是**每天能指着一个路径讲清一件事**。Day 15 见。
