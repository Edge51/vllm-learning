# Day 4 学习包（自包含，90 分钟）

> 与 Day 1-3 同格式。题目：Q15-Q18（function call / Ascend 插件架构）。

---

## ⏱ 90 分钟流程

| 时间 | 动作 |
|---|---|
| 0-20min | 读「背景」三节 + 看图 30（function call 状态机）/ 图 7（vLLM-Ascend 插件） |
| 20-40min | 打开 `vllm/parser/abstract_parser.py:112`（Parser 类）+ `:668`（extract_tool_calls_streaming） |
| 40-50min | **关掉这一页**，自己讲 Q15+Q16 |
| 50-60min | 对照「参考答案」（只看 Q15/Q16），漏 ≥2 点回读源码 |
| 60-80min | 同流程做 Q17/Q18 |
| 80-90min | 写进 notes/07 复述记录区，Day 4 涂 ✅ |

---

## 📖 背景（读完就够了）

**function call 是什么**：模型不只输出文本，还输出「调用哪个函数、传什么参数」。
vLLM 把它实现为：**模板渲染（jinja）→ tool parser → 流式/非流式解析 → 组装 tool_calls**。

**Parser 抽象**（本版本在 `vllm/parser/`）：`Parser` 类（`abstract_parser.py:112`）负责
「解析模型输出为 reasoning/content/tool calls」；`ParserEngine` 用声明式引擎实现，
`DelegatingParser` 组合旧的 ReasoningParser/ToolParser 对。

**流式解析 = XML 状态机**（`extract_tool_calls_streaming`，`:668`）：
每次收到新 delta_text 推进状态 —— 检测 `<tool_call>` → `<function=name>` →
`<parameter=name>` → JSON 流式累积 → EOS 检查完整性（见 notes/04 + 图 30）。

**guided decoding**：JSON Schema → 每步计算合法 token 集合（FSM/grammar）→ logits
掩码，保证输出格式合法。在 `v1/worker/gpu/structured_outputs.py:15`。

**vLLM-Ascend 插件架构**：硬件插件通过 `entry_points` 注册 `NPUPlatform`，**vLLM 不
fork**；platform 接口 + 继承（NPUWorker）+ 最小 patch。注册机制：
`vllm.platform_plugins` + `PlatformEnum.OOT` + `dispatch_key=PrivateUse1`。

---

## 🔍 三个必读源码位置

| 文件 | 行 | 看什么 |
|---|---|---|
| `third_party/vllm/vllm/parser/abstract_parser.py` | **112** | `class Parser` —— 解析抽象 |
| 同文件 | **668** | `extract_tool_calls_streaming` —— 流式 XML 状态机 |
| `third_party/vllm/vllm/v1/worker/gpu/structured_outputs.py` | **15** | `StructuredOutputsWorker` —— guided decoding |

辅助：`vllm/parser/response_template.py:420`（ResponseTemplateToolParser）

---

## ✅ 参考答案（讲完再看）

**Q15 function call 链路**
jinja 渲染 messages+tools → tool_parser.adjust_request（设 structured_outputs）→ 模型输出
→ 流式 `extract_tool_calls_streaming`（XML 状态机）/ 非流式（5 分支）→ 组装 tool_calls。
`vllm/entrypoints/openai/chat_completion/serving.py` + `vllm/parser/`。

**Q16 guided decoding**
JSON Schema → 每步算合法 token 集合（FSM/grammar）→ logits 掩码 → 格式合法输出。
`structured_outputs.py:15`（StructuredOutputsWorker，apply_grammar_bitmask）。

**Q17 Ascend 架构**
硬件插件（`entry_points` → `NPUPlatform`），vLLM 不 fork；platform 接口 + 继承
（NPUWorker）+ 最小 patch。notes/20。

**Q18 vllm-ascend 关系**
`vllm.platform_plugins` 注册 `NPUPlatform`（`PlatformEnum.OOT`、`dispatch_key=PrivateUse1`）；
`register()` 返回类 qualname。notes/20 §1。

---

## 🪞 复述模板（抄到 notes/07 复述记录区）

```markdown
## 2026-XX-XX: #15 function call 链路
**一句话回答**：（20 字内）
**2 分钟版**：（必须含：渲染→parser→流式状态机 + 1 个行号）
**卡点**：（哪里讲不顺）
```

---

## 🚦 完成标准

- [ ] 4 题都能不看书各讲 1 分钟
- [ ] Q15 能画出「渲染→解析→组装」三步链路
- [ ] Q16 能说出 guided decoding 的两步（算合法集合 + logits 掩码）
- [ ] Q17/Q18 能讲清「插件不 fork」的含义
- [ ] notes/34 Day 4 涂 ✅

> 卡住就回读源码。**没讲出来 = 没学。**
