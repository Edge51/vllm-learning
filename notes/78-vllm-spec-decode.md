# vLLM 侧投机解码：Speculator + RejectionSampler（engine 怎么用 draft）

> 仓库：`third_party/vllm`（v0.34.0）
> 定位：notes/71 的 §6 遗留 —— **推理引擎侧怎么实现投机解码**（与 DeepSpec 的
> draft 训练对照：训练是 DeepSpec 的事，跑是 engine 的事）。
> 学习方式：只走一条线：**vLLM v1 的 spec_decode 包结构 → DraftModelSpeculator
> （propose）→ RejectionSampler（accept/reject）→ 与 DeepSpec 的配合**。
> 行号全部对照 `vllm/v1/worker/gpu/spec_decode/` 核验。
> 🖼 配图：[图 2](35-diagrams.md)（decode 流水，对比用）、[图 28](35-diagrams.md)（项目全景）

---


## 0. 一句话结论

vLLM v1 的投机解码在 `v1/worker/gpu/spec_decode/`：**`DraftModelSpeculator.propose()`
让 draft 模型猜 N 个 token**（draft prefill 复用 target 的 attention metadata），
**`RejectionSampler` 用拒绝采样接受前缀**（`rejection_sample` 内核）。draft 模型就是
DeepSpec 训练产出的（Eagle3/DSpark/MTP 等，包里有对应目录）—— **训练（DeepSpec）
与推理（vLLM spec_decode）分工明确**。

---

## 1. 包结构（v1/worker/gpu/spec_decode/）

```
spec_decode/
├── speculator.py          # BaseSpeculator + DraftModelSpeculator（propose）
├── rejection_sampler.py   # RejectionSampler（accept/reject 内核）
├── rejection_sampler_utils.py  # rejection_sample 内核
├── adaptive_verification.py    # 按 batch 自适应 draft token 预算
├── eagle/ dflash/ dspark/ mtp/ gemma4/ xpress/ ...  # 各 draft 方法
├── draft_logits.py / extract_hidden_states.py        # draft 输入准备
└── acceptance_estimator.py
```

- **方法目录齐全**：Eagle（EAGLE 系）、DSpark、MTP、DFlash —— 与 DeepSpec 支持的
  draft 模型一一对应，draft checkpoint 直接喂进来。

---

## 2. DraftModelSpeculator（speculator.py:151-…）

```python
class DraftModelSpeculator(BaseSpeculator):                    # :151
    # Draft prefill runs on the target's batch, so it can reuse the target
    # forward's attention metadata. Otherwise the drafter rebuilds it.
    can_reuse_target_attn_metadata: bool = True                # :155

    def __init__(self, vllm_config, device):                   # :157
        ...
        self.method = self.speculative_config.method
        self.num_speculative_steps = self.speculative_config.num_speculative_tokens  # :171
        self.draft_model_config = self.speculative_config.draft_model_config
        # draft 的 hidden size 可以不同于 target（如 Llama 3.3 70B）     :185-190
        self.hidden_size = self.draft_model_config.get_hidden_size()
        # HC-multiplexed residuals（DeepSeek V4 的 hc_mult）宽度适配    :192-200
```

- **复用 target metadata**（:153-155）：draft prefill 跑在 target 的批上，复用其
  attention metadata —— 省一次重建。
- **num_speculative_steps**（:171）：每次猜几个 token（配置决定，如 5）。
- **hidden_size 独立**（:185-190）：draft 模型可以比 target 小很多（这就是「小模型
  猜大模型」），buffer 按 draft 的尺寸建。

---

## 3. RejectionSampler（rejection_sampler.py:152-173）

```python
class RejectionSampler:                                   # :152
    def __init__(self, sampler, spec_config, device, *, watermark_key=None):
        ...
        rejection_sample_method = spec_config.rejection_sample_method   # :167
        if rejection_sample_method == "synthetic":        # :173（合成/其他方法分支）
```

- **rejection_sample 内核**（rejection_sampler_utils.py:24）：实现标准拒绝采样 ——
  draft 提议 token 以概率 `min(1, p_target/p_draft)` 接受（保证与 target 分布一致）。
- 早停逻辑：`c_i = p_i / p_{i-1}`（rejection_sampler.py:38 注释）—— 第一个被拒的
  token 之后全停。
- 结果：**接受前缀被保留，拒绝点用 target 采样补** —— 与 notes/71 §1 的原理完全对应。

---

## 4. 对照：vLLM spec_decode vs DeepSpec

| 维度 | DeepSpec | vLLM spec_decode |
|---|---|---|
| 职责 | **训练** draft 模型（DSpark/DFlash/Eagle3） | **推理**：加载 draft + propose + verify |
| 产出/输入 | draft checkpoint（block7 等） | `speculative_config` 指向 draft 路径 |
| 核心机制 | 训练目标（接受率/block/anchor） | propose（Speculator）+ accept（RejectionSampler） |
| 与 target 配合 | 用 target 中间层特征 | 复用 target attn metadata |

> **一句话**：DeepSpec 负责「造一个会猜的 draft」，vLLM spec_decode 负责「用这个
> draft 猜 + 验证」—— 两者拼起来才是完整的投机解码系统。

---

## 5. 🗣 费曼检查点（vLLM spec_decode）

1. vLLM 的投机解码在哪个目录？核心两个类是什么？
2. `can_reuse_target_attn_metadata` 省了什么？
3. draft 的 hidden_size 为什么可以不同？（小模型猜大模型）
4. RejectionSampler 怎么保证与 target 分布一致？（min(1, p_t/p_d)）
5. 早停逻辑 `c_i = p_i/p_{i-1}` 是什么意思？
6. DeepSpec 训练和 vLLM 推理怎么配合？

## 6. 遗留问题（下次继续）

- [ ] adaptive_verification（按 batch 自适应 draft 预算）
- [ ] acceptance_estimator
- [ ] 各方法目录（eagle/dspark/mtp）的差异
- [ ] P7 面试复述
