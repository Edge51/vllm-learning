# DeepSpec：投机解码（speculative decoding）的 draft 模型训练

> 仓库：`third_party/DeepSpec`（main，HEAD 005e03b）
> 定位：推理加速的另一条主轴 —— **投机解码**（与 PagedAttention/连续批处理并列）。
> 学习方式：只走一条线：**投机解码原理 → DeepSpec 三种 draft 模型（DSpark/DFlash/Eagle3）
> → DSpark 配置字段 → 与推理引擎的配合**。
> 行号全部对照 `config/dspark/dspark_qwen3_4b.py` + `modeling/dspark/` 核验。
> 🖼 配图：[图 33](35-diagrams.md)（投机解码流程）、[图 2](35-diagrams.md)（decode 流水，对比用）

---


## 0. 一句话结论

投机解码 = **小模型（draft）先猜 k 个 token，大模型（target）一次验证并接受最长前缀**
—— 把 decode 的串行步数换成「猜+验」的并行。DeepSpec 是 DeepSeek 开源的
**draft 模型训练框架**（不推理引擎本身）：支持 DSpark / DFlash / Eagle3 三种
draft 架构，输出 draft checkpoint 供 vLLM/SGLang 的 spec decode 使用。

---

## 1. 投机解码原理（30 秒版）

```
普通 decode：每步跑一次 target 模型 → 1 token（带宽瓶颈、串行）
投机 decode：
  ① draft 模型自回归/并行猜 k 个 token
  ② target 模型一次前向验证 k+1 个位置
  ③ 从前往后接受与 target 分布一致的 token，遇到拒绝就停
  ④ 被拒绝的 token 丢弃，target 再补一个
收益：一次 target 前向产出 ≥1 token（接受率高时可 2-3 倍）
代价：draft 模型的计算 + 验证的额外显存
```

- **正确性**：用「拒绝采样」保证输出分布与 target 完全一致（无损加速）。
- **关键指标**：**接受率**（acceptance rate）—— 决定实际加速比。

---

## 2. DeepSpec 的三种 draft 模型

| 模型 | 定位 | 配置 |
|---|---|---|
| **DSpark** | DeepSeek 自研（confidence-scheduled） | `config/dspark/*` |
| **DFlash** | 另一条线（flash 式并行 draft） | `config/dflash/*` |
| **Eagle3** | 业界通用（EAGLE-3 论文实现） | `config/eagle3/*` |

- 都是「**在 target 模型的隐藏态上训练小 draft**」—— 用 target 的中间层特征
  （`target_layer_ids`）作为 draft 的输入，比从 token 重新编码更省。
- 训练产出 checkpoint（如 `dspark_qwen3_4b_block7`）→ 交给推理引擎做 spec decode。

---

## 3. DSpark 配置解剖（dspark_qwen3_4b.py:10-29）

```python
model = dict(
    target_model_name_or_path=QWEN_3_4B,
    block_size=7,                 # 一次猜 7 个 token（block 长度）
    num_draft_layers=5,           # draft 只有 5 层（小模型）
    target_layer_ids=[1, 9, 17, 25, 33],   # 取 target 这 5 层的隐藏态做输入
    mask_token_id=151669,
    num_anchors=512,              # anchor（锚点）数量：并行预测的起点
    ## markov head
    markov_rank=256,              # Markov 头（低秩）建模 token 间转移
    markov_head_type='vanilla',
    ## confidence head
    confidence_head_alpha=1.0,    # 置信度头（预测每个位置的可接受性）
    confidence_head_with_markov=True,
    ## loss
    loss_decay_gamma=4.0,         # 位置衰减（越靠后越难猜）
    ce_loss_alpha=0.1,
    l1_loss_alpha=0.9,
)
```

- **block_size=7**：draft 一次并行猜 7 个（不是自回归 7 步）—— 靠 **anchor** 机制
  （`num_anchors=512` 个锚点，每个锚点并行预测一个 block）。
- **target_layer_ids**：draft 吃 target 的 5 个中间层 —— 特征复用（EAGLE 系核心思想）。
- **Markov head**（`markov_rank=256`）：建模相邻 token 的转移概率（提升接受率）。
- **confidence head**：预测每个位置「target 会不会接受」（DSpark 的核心创新，
  confidence-scheduled）。
- **loss_decay_gamma=4.0**：越靠后的位置 loss 权重越低（猜得越远越不准）。

---

## 4. 与推理引擎的配合

```
DeepSpec（训练）→ draft checkpoint
        ↓
vLLM / SGLang（推理时的 spec decode 配置）
  - vLLM: speculative_config = {"model": draft, "num_speculative_tokens": k}
  - SGLang: --speculative-algorithm EAGLE --speculative-draft-model-path ...
```

- **训练与推理分离**：DeepSpec 只训 draft；引擎负责「猜+验」的调度与 KV 管理
  （draft 的 KV 也要缓存，见 notes/03 的 spec decode 部分）。
- 这是推理框架领域的重要方向：**用模型层面的冗余换系统层面的吞吐**。

---

## 5. 🗣 费曼检查点（投机解码）

1. 投机解码为什么能无损加速？（拒绝采样保证分布）
2. draft 猜 k 个 vs target 验证 k+1 个，各自算什么？
3. 接受率怎么影响加速比？
4. DSpark 的 `block_size=7` + `num_anchors=512` 是什么机制？（并行预测 vs 自回归）
5. `target_layer_ids` 为什么能省计算？（特征复用）
6. confidence head 预测什么？为什么能提升接受率？

## 6. 遗留问题（下次继续）

- [ ] EAGLE3 与 DSpark 的架构差异
- [ ] vLLM 的 spec decode 实现（spec_decode/）
- [ ] 接受率的理论推导
- [ ] P7 面试复述
