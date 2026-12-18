# mxllm / ascend_vllm：Ascend NPU 的 vLLM 云适配（PrefixAwareQueue）

> 仓库：`third_party/mxllm`（main，HEAD ea164f01）
> 定位：notes/72 遗留 —— **Ascend NPU 上的 vLLM 云适配**（README：cloud adaptation of vLLM）。
> **注意**：`ascend_vllm/` 就是 note 04 早期引用的 `ascend_vllm/`（第 62-64 轮找不到
> 的 vllm-cloud 来源 —— 现在在 mxllm 仓库里）。
> 学习方式：只走一条线：**包结构 → PrefixAwareQueue（按前缀分组调度）→
> 与 vllm-ascend 的对照**。
> 行号全部对照 `ascend_vllm/prefix_aware/prefix_aware_queue.py` 核验。
> 🖼 配图：[图 27](35-diagrams.md)（Radix 树，对照用）、[图 7](35-diagrams.md)（vLLM-Ascend 插件架构）

---


## 0. 一句话结论

mxllm = 华为 Ascend NPU 上的 **vLLM 云适配**：不 fork vLLM，而是作为**插件层**提供
`ascend_vllm/` 包（platform/patch/attention/worker/spec_decode）。它的一个亮点是
**PrefixAwareQueue（PAQ）**：把等待队列**按 prompt 前缀分组**，同组请求相邻调度，
第一个算前缀 KV、后续命中缓存 —— 在 vLLM 的 FCFS 队列上做前缀感知的调度增强。

---

## 1. 包结构（ascend_vllm/）

```
ascend_vllm/
├── platform.py        # NPU 平台注册（与 vllm-ascend 同思路）
├── patch/             # 对 vLLM 的最小 patch（platform 子目录）
├── attention/         # 自定义 attention（fa4_v1/fia_cache/fia_sink_v1/kimi_k3...）
├── prefix_aware/      # PAQ：前缀感知队列（本轮主角）
├── spec_decode/       # 投机解码的 Ascend 实现
├── middleware/ worker/ ops/ distributed/
└── dspark_config.py   # DSpark 配置（与 notes/71 呼应）
```

- 覆盖 vLLM 的 worker/attention/scheduler 关键层 —— 云适配（cloud adaptation）的
  典型插件形态。

---

## 2. PrefixAwareQueue（prefix_aware_queue.py:1-60）

```python
# 按 prompt 前缀（block_hashes[0:N]）分组 waiting 请求：
# 同组相邻调度，第一个算前缀 KV，后续命中缓存（省重算）。
# 公共 API 与 FCFSRequestQueue / RequestQueue 相同 → 可 drop-in 替换
# self.waiting / self.skipped_waiting（Scheduler / RecomputeScheduler）。   # :1-27
```

- **核心思想**：vLLM 的 prefix cache 是「被动命中」（调度后查 hash）；
  PAQ 是**主动编排** —— 先把共享前缀的请求排到一起，让缓存命中最大化。
- **drop-in 替换**：实现 `RequestQueue`/`SchedulingPolicy` 接口（import 自
  `vllm.v1.core.sched.request_queue`，:44-45）→ 可无缝换进 Scheduler。
- **度量**：`PAQ_METRIC_LOG` 记录每次调度决策（JSONL）供事后分析（:28-39，埋点 A）。

---

## 3. 对照：PAQ vs vLLM prefix cache vs SGLang radix

| 维度 | mxllm PAQ | vLLM prefix cache | SGLang RadixCache |
|---|---|---|---|
| 机制 | **调度前按前缀分组** | 调度后块哈希命中 | 准入时 match 前缀 |
| 主动/被动 | **主动编排**（改队列顺序） | 被动（命中即省） | 主动（match 参与准入） |
| 目标 | 前缀命中率最大化 | 前缀复用 | 任意前缀 + 驱逐 |
| 与调度耦合 | 替换 RequestQueue | 独立于调度 | 深度耦合准入 |

> **一句话**：PAQ 是「调度前把同前缀请求排一起」的编排技巧 —— 介于 vLLM 的被动
> hash 命中与 SGLang 的深度 match 之间，实现成本低（drop-in 队列）、收益直接
> （同组缓存复用）。

---

## 4. 🗣 费曼检查点（mxllm/PAQ）

1. mxllm 和 vllm-ascend 的定位差在哪？（云适配 vs 平台插件）
2. PAQ 按什么分组？为什么同组相邻调度能提升吞吐？
3. PAQ 为什么能做到 drop-in？（实现 RequestQueue 接口）
4. PAQ 是主动还是被动？和 vLLM prefix cache 差在哪？
5. `PAQ_METRIC_LOG` 埋点解决什么问题？
6. `ascend_vllm/` 和 note 04 的 vllm-cloud 是什么关系？

## 5. 遗留问题（下次继续）

- [ ] mxllm 的 spec_decode（Ascend 上的投机解码）
- [ ] mxllm 与 vllm-ascend 的完整对照
- [ ] PAQ 的 starvation 处理（group_switch 日志）
- [ ] P7 面试复述
