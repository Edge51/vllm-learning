# SGLang Token Dispatcher：MoE 通信层（standard / DeepEP / flashinfer）

> 仓库：`third_party/sglang`（main，HEAD e555245e19）
> 定位：notes/44 的对照里提到「SGLang 把通信放 dispatcher 层」—— 本篇深入这层：
> `layers/moe/token_dispatcher/`（standard/deepep/flashinfer/mooncake/nixl…）。
> 学习方式：只走一条线：**dispatcher 目录全景 → StandardDispatcher.dispatch（DP all-gather +
> 本地专家映射）→ combine → 与 vLLM `_maybe_dispatch` 的接线对照**。
> 行号全部对照 `third_party/sglang/python/sglang/srt/layers/moe/token_dispatcher/standard.py`（319 行）核验。
> 🖼 配图：[图 9](35-diagrams.md)（EP 推 vs 拉）、[图 14](35-diagrams.md)（EP 组关系）、[图 29](35-diagrams.md)（SGLang 调度骨架）

---


## 0. 一句话结论

SGLang 把 MoE 的「token 到专家」通信独立成 **`TokenDispatcher`** 层（standard /
deepep / flashinfer / mooncake / nixl / moriep / pplx…）：`dispatch()` 把 hidden_states +
topk 发给正确的专家（DP 下先 all-gather、EP 下走 DeepEP），`combine()` 把专家结果收回。
StandardDispatcher 负责「**数据并行 all-gather + 全局专家 id → 本地专家 id 映射**」，
EP 相关的由 deepep 等专用 dispatcher 接管 —— 与 vLLM 在 MoE 层内 `_maybe_dispatch`
处理 EP/PCP 的设计（notes/44）形成鲜明对照。

---

## 1. Dispatcher 矩阵全景（token_dispatcher/ 目录）

| dispatcher | 定位 |
|---|---|
| `standard.py`（319 行） | 默认：DP all-gather + 本地专家映射（本轮主角） |
| `deepep.py` / `deepep_v2.py` | DeepEP 推模式（notes/15 同源） |
| `flashinfer.py` + `flashinfer_utils.py` | FlashInfer 的 MoE 通信（cutlass all-gather 等） |
| `mooncake.py` / `nixl.py` | RDMA 通信（PD 分离场景） |
| `moriep.py` / `pplx.py` | 其他 EP 变体 |
| `staged.py` | 分段式（chunked）dispatch |
| `ascend_ops.py` | NPU |
| `base.py` | `BaseDispatcher` 抽象（dispatch/combine + hooks） |

- **BaseDispatcher**（base.py:332-355）：`dispatch(hidden_states, topk_output)` +
  `combine(combine_input)` 两个抽象方法 + **hooks 机制**（`_pre_dispatch_hooks` 等，
  :344-349）—— 通信前后可插桩（overlap/性能分析）。

---

## 2. StandardDispatcher.dispatch（standard.py:188-306）

```python
def dispatch(self, hidden_states, topk_output) -> StandardDispatchOutput:   # :188
    needs_dp_allgather = self.fp4_allgather                                  # :192
    if needs_dp_allgather and not use_fp4_payload:
        # ① DP：tp_group.all_gatherv（topk_weights + topk_ids + hidden_states） :199-203
        topk_weights, topk_ids, hidden_states = get_parallel().tp_group.all_gatherv(...)
    elif needs_dp_allgather:
        # ② DP + FP4：先量化再通信（省带宽），通信后 swizzle                      :215-256
        x, x_sf = fp4_quantize_flashinfer(hidden_states, global_scale, ...)
        topk_weights, topk_ids, x, x_sf = tp_group.all_gatherv(...)
        x_sf = nvfp4_block_scale_interleave_flashinfer(x_sf)                  # 通信后 swizzle
    ...
    if self.moe_ep_size > 1 and ...:
        self.local_expert_mapping = self._build_local_expert_mapping()       # :260-266
    if self.local_expert_mapping is not None and not skip:
        topk_ids_local = _map_topk_ids_to_local_experts(
            topk_output.topk_ids, self.local_expert_mapping)                 # :279-281
        if is_dp_max_padding():
            mask_dp_pad_moe_topk_ids(topk_ids_local)                        # :286（丢弃 pad 行）
        topk_output = topk_output._replace(topk_ids=topk_ids_local)
    return StandardDispatchOutput(hidden_states, hidden_states_scale, topk_output)  # :302-305
```

- **① DP all-gather**（:199-203）：数据并行下，每个 rank 只有部分 token —— 先
  `tp_group.all_gatherv` 把 hidden + topk 收齐（按 `get_dp_global_num_tokens()` 的
  每 rank 大小）。
- **② FP4 先量化再通信**（:215-256）：通信量减半（FP4），通信后再 swizzle scale
  ——「quantize before comm, swizzle after」注释（:225）。
- **本地专家映射**（:279-281）：EP 下全局专家 id → 本 rank 本地专家 id
  （`_map_topk_ids_to_local_experts`）；-1 = 非本地专家（drop 哨兵，:287-288 注释）。
- **pad 行丢弃**（:283-286）：DP attention 的 MAX_LEN pad 行带陈旧 hidden 通过路由，
  直接 mask 掉 —— 防 grouped-GEMM workspace 爆炸。

---

## 3. StandardDispatcher.combine（:309-318）

```python
def combine(self, combine_input: StandardCombineInput) -> torch.Tensor:      # :309
    hidden_states = combine_input.hidden_states
    if self.fp4_allgather:
        hidden_states, global_hidden_states = (get_local_dp_buffer(...), hidden_states)
        get_parallel().tp_group.reduce_scatterv(                              # :314-317
            global_hidden_states, output=hidden_states,
            sizes=get_dp_global_num_tokens())
    return hidden_states
```

- combine 与 dispatch 对称：FP4 路径下 `reduce_scatterv` 把专家结果按 DP 份额分回
  各 rank；非 FP4 路径 combine 基本是直通（EP 时由 runner 的 gather 处理，见
  deep_gemm_sm120 的 `ep_gather`，notes/43）。

---

## 4. 对照：SGLang dispatcher vs vLLM _maybe_dispatch（notes/44 深化）

| 维度 | SGLang StandardDispatcher | vLLM `_maybe_dispatch`（moe_runner.py:844） |
|---|---|---|
| 位置 | `layers/moe/token_dispatcher/`（独立层） | MoE runner 内部方法 |
| DP 处理 | `tp_group.all_gatherv`（:199） | —（vLLM 主路径无此步） |
| EP 处理 | 换 deepep/mooncake 等专用 dispatcher | `get_ep_group().dispatch_router_logits`（naive） |
| 专家 id 映射 | `local_expert_mapping`（:279） | EP combine 时处理 |
| 通信前量化 | **FP4 先量化再 all-gather**（:215） | PCP 前预量化（moe_runner.py:825-840） |
| 可扩展性 | 新增 dispatcher 类（多后端矩阵） | MoE 层内 if/else 分支 |

> **一句话**：SGLang 把「通信」做成**独立可替换的 dispatcher 矩阵**（standard/deepep/
> flashinfer/mooncake 任选），vLLM 把通信做进 **MoE runner 的方法**（naive/EP/PCP
> 分支）—— 前者横向可插拔，后者纵向内聚。这是两者架构哲学在通信层的体现。

---

## 5. 🗣 费曼检查点（Token Dispatcher）

1. dispatcher 矩阵里有哪些实现？BaseDispatcher 的 hooks 机制有什么用？
2. `dispatch()` 的 DP all-gather 在哪一步？为什么 FP4 路径要先量化再通信？
3. `local_expert_mapping` 做什么？-1 哨兵代表什么？
4. pad 行为什么要丢弃？（DP attention 的 MAX_LEN pad）
5. combine 的 `reduce_scatterv` 和 dispatch 的 `all_gatherv` 怎么对称？
6. SGLang dispatcher 层 vs vLLM `_maybe_dispatch` 的架构差异？

## 6. 遗留问题（下次继续）

- [ ] `deepep.py` / `deepep_v2.py`（DeepEP 在 SGLang 的封装差异）
- [ ] `staged.py`（分段式 dispatch 细节）
- [ ] SGLang × vLLM 通信层完整对照（dispatcher vs naive）
- [ ] P7 面试复述
