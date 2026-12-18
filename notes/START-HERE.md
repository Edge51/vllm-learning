# 🚀 从这里开始（学习项目入口）

> 61 篇笔记 + 90 题 + 32 图 + 计划 + 速查单，**入口全在这页**。
> 目标：成为推理框架领域专家（你自己的学习项目）。

---

## 1. 先看这四样（10 分钟建立全局）

| 材料 | 看什么 |
|---|---|
| 📍 [86-project-status.md](86-project-status.md) | **项目状态总报告（材料/自测/审计/里程碑一页看全）** |
| 📍 [LEARNING_ROADMAP.md](LEARNING_ROADMAP.md) | 材料总览 + 五阶段学习路径 + phase 进度 |
| 🖼 图 28（[35-diagrams.md](35-diagrams.md) 全景） | 「我学到哪了、有什么」 |
| 🖼 图 32（学习路径图） | 「按什么顺序学」 |

## 2. 怎么学（铁律）

> 🖼 **学习闭环一图看全**：[图 34](35-diagrams.md)（读 → 练 → 测 → 复 → 考）

> **没亲自读源码 + 没复述 = 没学。** 材料是辅助，不是替代。

```
读笔记（含配图）→ 打开源码对应行 → 关掉材料自己讲 1 分钟
→ 对照速测卡检查 → 写进 07 复述记录区 → 更新状态
```

## 3. 五阶段路径（约 8-12 周）

| 阶段 | 笔记 | 周期 | 阶段出口 |
|---|---|---|---|
| 一、入门（vLLM 主线） | 00-06 | 1-2 周 | 讲清 Q1-18 |
| 二、核心算子（DeepSeek 栈） | 12-18 | 2-3 周 | 讲清 Q22-40 |
| 三、Ascend 深潜 | 19-21, 36 | 1-2 周 | 讲清 Q41-46 |
| 四、硬核（Mega MoE + MMA） | 22-32 | 3-4 周 | 讲清 Q47-61 |
| 五、跨框架 | 37-52 | 2 周 | 讲清 Q62-80 |

## 4. 每天怎么过（15 天计划）

- [34-rehearsal-plan.md](34-rehearsal-plan.md) —— 总计划
- **零门槛学习包（Day 1-14，读一个文件 + 开源码即可）**：

| Day | 题 | 学习包 | Day | 题 | 学习包 |
|---|---|---|---|---|---|
| 1 | Q1-4 | [54](54-day1-pack.md) | 8 | Q37-40 | [61](61-day8-pack.md) |
| 2 | Q5-8 | [55](55-day2-pack.md) | 9 | Q41-46 | [62](62-day9-pack.md) |
| 3 | Q9-14 | [56](56-day3-pack.md) | 10 | Q47-50 | [63](63-day10-pack.md) |
| 4 | Q15-18 | [57](57-day4-pack.md) | 11 | Q51-55 | [64](64-day11-pack.md) |
| 5 | Q22-27 | [58](58-day5-pack.md) | 12 | Q56-61 | [65](65-day12-pack.md) |
| 6 | Q28-33 | [59](59-day6-pack.md) | 13 | Q62-80 | [66](66-day13-pack.md) |
| 7 | Q34-36 | [60](60-day7-pack.md) | 14 | Q19-21,71-100 | [67](67-day14-pack.md) + [77](77-day14b-extra-pack.md) |
| 7b | — | — | 14b | Q81-90 | [77](77-day14b-extra-pack.md) |

- 每题流程：读 → 讲 → 对照 → 记录

## 5. 面试冲刺三件套

| 材料 | 时机 |
|---|---|
| [33-interview-flashcards.md](33-interview-flashcards.md)（90 题 Answer Key） | 复述后对照 |
| [49-number-cheatsheet.md](49-number-cheatsheet.md)（关键数字） | 面试前夜/临场 |
| [53-mock-interview.md](53-mock-interview.md)（3 轮模拟面试 + 评分卡） | 面试前 1-2 天全真演练 |
| [82-feynman-selfcheck.md](82-feynman-selfcheck.md)（345 个理解自测） | 学完每篇后自测理解 |
| [83-spaced-repetition.md](83-spaced-repetition.md)（1/3/7/14/30 天复习） | 学完后长期巩固 |
| [07-interview-prep.md](07-interview-prep.md)（90 题清单 + 双维度导航） | 选题 + 记录复述 |

## 6. 八框架速览（图 31 + 图 35）

| 框架 | 一句话定位 | 核心笔记 |
|---|---|---|
| vLLM | GPU serving 引擎（PagedAttention + 连续批处理） | 00-06, 11 |
| SGLang | GPU serving + RadixCache 前缀复用 | 37-45 |
| llama.cpp | CPU-first + GGML 图 + 4-bit 量化 | 46-47 |
| lmdeploy | 双引擎（TurboMind C++ / PyTorch）+ BlockTrie | 52 |
| TensorRT-LLM | NVIDIA 官方引擎（attention 后端注册 + executor ABC） | 69 |
| mlx-lm | Apple 统一内存 + QuantizedKVCache | 79 |
| mlc-llm | TVM 编译系 + EngineAction | 80 |
| TGI | HuggingFace Rust 服务 + block radix | 81 |

---

**开始方式**：打开 [LEARNING_ROADMAP.md](LEARNING_ROADMAP.md) → 图 32 选阶段 → 读该阶段第一篇笔记 → 对照源码 → 自己讲 → 记录。

> 🚀 **第一天零门槛**：直接打开 [54-day1-pack.md](54-day1-pack.md) —— 90 分钟自包含学习包，
> 不用跳转任何文件。
