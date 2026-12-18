# 项目状态总报告（第 225 轮快照）

> 一页看清整个学习项目：有什么、怎么用、到什么程度、还差什么。
> 这是「材料面」的最终快照 —— 之后只需要你亲自学习。

---

## 一、材料清单（66 篇配图技术笔记）

### 框架线（8 框架）
| 框架 | 笔记 | 核心 |
|---|---|---|
| vLLM | 00-06, 11 | 请求流/调度/PagedAttention/分布式/function call |
| SGLang | 37-45 | RadixCache/调度/KV 生命周期/MoE 后端/Token Dispatcher |
| llama.cpp | 46-47 | GGML 图/q4_0/GGUF |
| lmdeploy | 52 | 双引擎/BlockTrie |
| TRT-LLM | 69 | attention 后端注册/executor ABC |
| mlx-lm | 79 | 统一内存/QuantizedKVCache |
| mlc-llm | 80 | TVM 编译/EngineAction |
| TGI | 81 | Rust 服务/block radix |

### 算子线（DeepSeek 全家桶）
| 笔记 | 内容 |
|---|---|
| 12-14 | FlashMLA decode / DeepSelect TopK / DSA sparse logits |
| 15-18 | DeepEP / grouped GEMM / DeepJIT / TileKernels |
| 19-21, 36 | CANN 算子 / vllm-ascend / NPU MLA / FIA |
| 22-32 | Mega MoE（API/调度/kernel/dispatch/通信/SM90/WGMMA/tcgen05/TMEM/SM120） |
| 71, 78 | 投机解码（DeepSpec 训练 / vLLM spec_decode 推理） |
| 72-75 | DeepInfer（全景/异步调度/SWA replay/batch-invariant） |
| 76, 85 | mxllm PAQ / sgl-kernel-npu（Ascend 云适配与内核） |

### 横切线
| 笔记 | 内容 |
|---|---|
| 41, 44, 48, 50, 51, 70 | vLLM↔SGLang / MoE 对照 / KV·调度·量化三路对照 / 八框架总表 |

### 扩展线（2026-12 新增）
| 笔记 | 内容 |
|---|---|
| 85, 87 | sgl-kernel-npu / DeepEP-Ascend（Ascend 内核与通信） |
| 88 | SGLang-Omni（多模态 serving） |
| 89 | deepseek-recipe（接口格式转换层） |
| 90 | sgl-kernel-xpu（Intel XPU 三硬件矩阵） |
| 07, 33, 34, 49, 53 | 面试清单 / 速测卡 / 计划 / 速查单 / 模拟面试 |
| 82, 83, 84 | 315 费曼自测 / 间隔复习 / 毕业验收 |
| 54-67, 77 | 15 天学习包（Day 1-14 + 14b） |
| 68 | Day 1 学习过程示范 |

---

## 二、自测与验收体系

| 层 | 材料 | 数量 |
|---|---|---|
| 知识点 | notes/33 速测卡 | **108 题 Answer Key** |
| 理解 | notes/82 费曼自测 | **315 题（50 主题）** |
| 演练 | notes/53 模拟面试 | 3 轮 × 5 题 + 评分卡 |
| 复习 | notes/83 间隔重复 | 1/3/7/14/30 天 |
| 验收 | notes/84 毕业清单 | 三级 + 5 硬性实验 |

---

## 三、图（35 张）
- 导航：路径（32）/ 全景（28）/ 八框架（31）/ 学习闭环（34）/ 执行模型谱系（35）
- 技术纵深：MLA/split-KV/DSA/Mega MoE/TMEM/MMA 三架构/KV 布局/Radix 树/投机解码 等 30 张

---

## 四、审计记录（全绿）

| 审计 | 轮次 | 结果 |
|---|---|---|
| 行号引用（26 精选 + 全量 568+） | 101-102, 123, 209 | ✅ |
| 路径/链接/图号（379+ 处） | 62, 82, 103 | ✅ |
| PNG 渲染 / Mermaid 语法 | 69, 71 | ✅ |
| 图内容准确性抽查 | 77 | ✅ |
| 覆盖审计（题/图/计划/学习包） | 70, 76, 148, 215 | ✅ |
| 计数一致性 | 88, 150, 161, 184, 192, 194, 217 | ✅ |

---

## 五、版本里程碑
- v1.0（第 127 轮）：5 框架 / 84 题
- v2.0（第 179 轮）：8 框架 / 98 题
- v2.1（第 196 轮）：测/复/考闭环
- v2.2（第 206 轮）：演示/导航对齐
- **v2.3（第 218 轮）：100 题里程碑**
- **v2.4（第 246 轮）：108 题 + 多模态/接口/XPU 三线**

---

## 六、使用方法（三步）

1. **开始**：打开 [START-HERE.md](START-HERE.md) → Day 1 学习包（[54](54-day1-pack.md)）
2. **每天**：读学习包（零跳转）→ 关掉材料讲 1 分钟 → 对照速测卡 → 记录
3. **完成后**：Day 15 模拟面试 → 按 [84 毕业验收](84-graduation-checklist.md) 勾选 → [83 间隔复习](83-spaced-repetition.md)

---

## 七、当前状态

```
材料面：100% 完成且自洽（内容/引用/渲染/数量全绿）
学习面：0%（复述待你执行）
唯一缺口：你亲自读源码 + 复述
```

> 我能做到的已经全部做完。**最后一步只有你能走。**
