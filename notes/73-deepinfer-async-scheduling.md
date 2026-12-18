# DeepInfer 异步调度：ZOS 与 DeferredRelease（CPU/GPU 重叠）

> 仓库：`third_party/DeepInfer`（main，HEAD cdd32f0）
> 定位：notes/72 遗留第一项 —— **生产级推理引擎的异步调度**（README 宣称
> 「zero-overhead batch scheduler」）。
> 学习方式：只走一条线：**DeferredRelease（资源释放推迟）→ pre_sampler_sync →
> ZOS（处理上一步输出）→ 与 vLLM step 的对照**。
> 行号全部对照 `deepinfer/engine/llm_engine.py` + `worker/zos_status.py` 核验。
> 🖼 配图：[图 17](35-diagrams.md)（EngineCore.step，对照用）、[图 29](35-diagrams.md)（SGLang 调度骨架）

---


## 0. 一句话结论

DeepInfer 的「零开销调度」= 两个重叠机制：**DeferredRelease** 把资源释放推迟到
下一次 `pre_sampler_sync`（与 GPU 计算 overlap）；**ZOS**（zero-overhead scheduling）
让调度器处理「上一步输出的 token」而不是当前 step（一步 pipeline，CPU 调度与上一步
GPU 执行并行）。核心是**把「回收」和「调度输入准备」从关键路径上挪走**。

---

## 1. DeferredRelease：资源释放推迟（llm_engine.py:71-102）

```python
class DeferredRelease:
    """延后一轮释放 step 产出的资源，保证调用方读完。
    回收（collect）要释放的资源；在下一次的 pre_sampler_sync 时释放（release），
    与 GPU 计算 overlap。"""                                   # :71-73

    def collect_sequence_metadata(self, seq_metadata_list):    # :90
        self.sequence_metadata_to_release.extend(seq_metadata_list)

    def collect_request_outputs(self, request_outputs):        # :93
        self.request_outputs_to_release = np.concatenate(...)

    def collect_clone_unpins(self, states_to_unpin, blocks_to_unpin):  # :96-99

    def release(self) -> None:                                 # :101
        """在 pre_sampler_sync 调用，释放资源"""
```

- **collect 与 release 分离**：本 step 产出的资源（sequence metadata、request outputs、
  clone 的 unpin 列表）先 `collect` 攒着，**下一次** `pre_sampler_sync` 才真正释放。
- **为什么安全**：调用方（entrypoint）在本 step 内读完 outputs；下一次 step 开始时
  释放 —— 相当于给「读」留了一个 step 的安全窗，同时释放动作与 GPU 计算重叠。
- 注释明说「与 GPU 计算 overlap」（:72）—— 释放的 CPU 开销不再卡关键路径。

---

## 2. pre_sampler_sync：同步点（:859-883）

```python
def pre_sampler_sync(self, scheduler_outputs: SchedulerOutputs) -> None:
    self.deferred_release.release()               # :861（先释放上一轮的）
    if not scheduler_outputs.prompt_run:
        if self.copy_state_event is not None:
            self.copy_state_event.synchronize()   # :865（等 KV copy）
        self.do_save_kvcache(...)                 # :868
    else:
        self.pe_prepare_save_kvcache(...)
    if self._so_matcher_builder is not None:
        self._so_matcher_builder.pump()           # 结构化输出匹配器
    if self.engine_type in [COMPLETION, NORMAL]:
        for seq in scheduler_outputs.finished_seqs:
            self.finalize_seq(seq)
```

- **pre_sampler_sync 是每步的「CPU 收尾点」**：释放资源、保存 KV、finalize 结束序列。
- 命名「pre_sampler」：在采样器启动前完成这些 CPU 工作 —— 采样/下一步 GPU 计算
  开始时，这些开销已经结束。

---

## 3. ZOS：处理上一步输出（:855-856 + zos_status.py）

```python
# llm_engine.py:855-856 注释
- ZOS=False: 处理当前 step
- ZOS=True: 处理上一个 step 输出的 token
```

**MetadataZOS**（zos_status.py:22-45）：上一步的完整状态打包 ——
`remap`（当前批 ← 上一步批的匹配，-1=新来）、`seqlens_q/k`、`prev_sampled_token_ids`、
`prev_predict_token_ids`（MTP draft）、`prev_num_accepted_tokens`、`cu_seqlens_q`。

**WorkerStepState**（:10-20）：本步 worker 状态，含 `sample_end_evt`、`forward_events`、
`sample_events`（事件流水）—— **上一步的 forward/sample 事件与本步调度重叠**。

- ZOS 的本质：**一步 pipeline** —— step N 的 CPU 调度（用 step N-1 的采样结果）
  与 step N-1 的 GPU 执行并行。
- `remap` 是关键：当前批怎么映射回上一步的批（复用 KV/状态），新来的请求 -1 处理。

---

## 4. 对照：DeepInfer 异步调度 vs vLLM step

| 维度 | DeepInfer | vLLM（v1） |
|---|---|---|
| 调度粒度 | step（ZOS 一步 pipeline） | step（无相位 token 追平） |
| 资源释放 | **DeferredRelease**（推迟一轮 + overlap） | ref_cnt→0 立即回池 |
| CPU/GPU 重叠 | **ZOS**（调度用上一步输出） | 调度与执行同 step（wakeup 后有重叠） |
| KV 保存 | pre_sampler_sync（显式同步点） | scheduler 输出决定 |
| 关键状态 | MetadataZOS（remap/seqlens/prev tokens） | num_computed_tokens 追平 |

> 一句话：DeepInfer 把「调度」进一步 pipeline 化 —— **CPU 永远在算上一步，GPU 永远
> 在跑当前步**，中间用事件（events）和 DeferredRelease 对齐；vLLM 是同 step 内
> schedule→execute，重叠靠 worker wakeup。都是「隐藏 CPU 开销」，但 DeepInfer 的
> 形态更显式（ZOS 开关 + 事件流）。

---

## 5. 🗣 费曼检查点（异步调度）

1. DeferredRelease 为什么安全？（collect 后推迟一轮释放）
2. pre_sampler_sync 在每步做什么？为什么命名「pre_sampler」？
3. ZOS=True 时调度器处理的是哪一步的输出？
4. MetadataZOS 的 remap 是什么？（当前批 ← 上一步批的匹配）
5. 事件（sample_end_evt/forward_events）怎么让 CPU/GPU 重叠？
6. DeepInfer 的异步调度和 vLLM 的 step 差在哪？

## 6. 遗留问题（下次继续）

- [ ] SWA bounded replay（YoCo 截断）
- [ ] batch-invariant 的实现（为什么不同批组成结果一致）
- [ ] DeepInfer 的 DSpark 验证集成（与 notes/71 对照）
- [ ] P7 面试复述
