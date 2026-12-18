# DeepInfer SWA bounded replay（YoCo 截断：只重放有界后缀）

> 仓库：`third_party/DeepInfer`（main，HEAD cdd32f0）
> 定位：notes/73 遗留 —— **SWA 模型（滑动窗口注意力）的长 prefix prefill 优化**。
> 学习方式：只走一条线：**问题（SWA 长前缀白算）→ YoCo 截断（只保留有界后缀）→
> 三个 env 与约束 → 与 vLLM prefix cache 的对照**。
> 行号全部对照 `deepinfer/worker/model_runner.py` + `worker/cache_engine.py` 核验。
> 🖼 配图：[图 13](35-diagrams.md)（PagedAttention，对照用）、[图 27](35-diagrams.md)（Radix 树，对照用）

---


## 0. 一句话结论

SWA（sliding window attention）模型每个 token 只看最近 `window_size` 个 token ——
所以**长 prefix 里大部分位置对最终输出没有影响**。DeepInfer 的 **YoCo 截断**
（`DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` + `KEEP_TOKENS=140`）只重放
**有界后缀**（window + 最大回退余量），把「重算整个长 prefix」降成「重算 140 个 token」。
约束：`KEEP_TOKENS ≥ window_size + MAX_BACKTRACKING_TOKENS`。

---

## 1. 问题：SWA 长前缀的浪费

- **SWA**：每层只看窗口内（如 128-256 token），窗口外的历史**不参与计算**。
- 常规 prefill：整段 prompt 都算一遍（L 个 token 的 QK^T + FFN），但**只有最后
  window_size 个 token 影响第一个 decode 的输出** —— 前面的算力白费。
- 尤其「长 prefix + 短生成」（如 8K prompt 只生成 100 token）—— 浪费最大化。

---

## 2. YoCo 截断（model_runner.py:113-124）

```python
self.yoco_prefill_truncation_mode = envs.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE   # :113
if self.yoco_prefill_truncation_mode != "off":
    # Prefill history covers business rollback; future MTP writes need ring capacity,
    # not extra history.
    assert self.window_size > 0
    assert self.window_size + envs.DEEPINFER_MAX_BACKTRACKING_TOKENS \
           <= envs.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS, (                            # :119-123
        f"DEEPINFER_YOCO_PREFILL_KEEP_TOKENS ({...}) must be >= "
        f"window_size ({self.window_size}) + business backtracking limit ({...})")
```

- **三态模式**：`off` / `mask` / `compact`（`YOCO_PREFILL_TRUNCATION_MODES`，
  model_runner.py:250-251 —— decode 恒用 `off`）。
- **约束**（:119-123）：`KEEP_TOKENS ≥ window_size + MAX_BACKTRACKING_TOKENS` ——
  保留的后缀必须覆盖「SWA 窗口」+「业务允许的回退长度」（回退 = 用户/系统要求
  重算最近 N 个 token 的场景）。
- **默认值**（README）：`KEEP_TOKENS=140`（V4.1 默认）—— 只重放 140 个 token，
  而非整段 prompt。

---

## 3. KV store 视角（cache_engine.py:90-113）

```python
def get_inference_swa_block_size(cfg): ...          # :90
def get_yoco_store_extra_tokens() -> int:           # :96
    """YoCo 截断开启时，参与落盘重排的 state ring 额外多存的 token 数。"""

def get_kvstore_swa_block_size(cfg) -> int:         # :101
    """kvstore 视角的 swa_block_size：inference 大小 + prefill 落盘多存的部分。
    YoCo 截断开启时再叠加锚点回退余量 get_yoco_store_extra_tokens()。"""
    return get_inference_swa_block_size(cfg) + (
        (envs.DEEPINFER_PREFILL_STORE_EXTRA_SIZE + get_yoco_store_extra_tokens())
        if envs.DEEPINFER_PREFILL_STORE_EXTRA_STATE else 0)
```

- **落盘多存**：prefill 的 KV 落盘时，SWA block 比 inference 需要的大
  （`PREFILL_STORE_EXTRA_SIZE` + YoCo 回退余量）—— 因为后续可能要回退重放。
- **ring 结构**（:149-154）：`index attn state: [num_state_seqs, ring_size, 2, index_dim]`
  —— SWA 状态用 ring（环形）存，容量 = window + 余量。

---

## 4. 对照：YoCo 截断 vs vLLM prefix cache

| 维度 | DeepInfer YoCo | vLLM prefix cache |
|---|---|---|
| 优化对象 | **SWA 模型**的长 prefix prefill | 通用前缀复用（任意模型） |
| 机制 | 只重放**有界后缀**（window+回退） | 缓存匹配 block，跳过已算前缀 |
| 前提 | 模型是 SWA（窗口外无影响） | 前缀完全相同 |
| 代价 | 回退时需重算（ring 容量保证） | 块哈希匹配开销 |
| 收益 | 极长 prompt 的 prefill 直降 | 共享前缀的请求省算力 |

> **一句话**：vLLM 用「缓存复用」跳过重复前缀；DeepInfer YoCo 用「模型结构特性」
> （SWA 窗口外无影响）**丢弃**不需要的历史 —— 前者省重复，后者省冗余。

---

## 5. 🗣 费曼检查点（SWA bounded replay）

1. SWA 模型为什么长 prefix 的 prefill 有浪费？
2. YoCo 截断只保留什么？（window + 回退余量）
3. 为什么 `KEEP_TOKENS ≥ window_size + MAX_BACKTRACKING_TOKENS`？
4. `compact` / `mask` / `off` 三态各是什么？
5. 为什么 kvstore 的 SWA block 比 inference 的大？
6. YoCo 和 vLLM prefix cache 各优化什么？（冗余 vs 重复）

## 6. 遗留问题（下次继续）

- [ ] YoCo 的「向层/consumer 层」结构（config.py:163 注释）
- [ ] batch-invariant 的实现
- [ ] DeepInfer 的 DSpark 验证集成
- [ ] P7 面试复述
