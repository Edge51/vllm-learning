# SGLang-Omni：多阶段 serving runtime（omni/语音/TTS）

> 仓库：`third_party/sglang-omni`（main，HEAD 9aee93137）
> 定位：推理框架的**多模态/流式维度** —— 与 SGLang 的纯文本/单模型 serving 互补。
> 学习方式：只走一条线：**定位（多阶段解码）→ 与 SGLang 的组合 → 支持模型 →
> 与纯文本 serving 的对照**。
> 内容对照 README 核验（2026-12 版）。
> 🖼 配图：[图 28](35-diagrams.md)（项目全景）、[图 34](35-diagrams.md)（学习闭环，框架扩展视角）

---


## 0. 一句话结论

SGLang-Omni 是 **omni（全模态）/ 语音 / TTS 模型的多阶段 serving runtime**：
核心设计是**多阶段解码** —— 生成被拆到**异构阶段**（不同计算模式、依赖结构、
资源需求），runtime 拥有**流水线拓扑 / 阶段生命周期 / 阶段间传输 / 模型家族集成层 /
OpenAI 兼容接口**，同时**组合 SGLang** 做高性能自回归调度与执行。
这是「推理框架」从「单模型文本」到「多模型多模态流式」的扩展。

---

## 1. 定位（README:55 核验）

> "multi-stage serving runtime for omni, speech, and TTS models.
> Design target is **multi-stage decoding**: generation split across
> heterogeneous stages with different compute patterns, dependency structures,
> and resource needs."

- **多阶段解码**：一次生成跨越多个阶段 —— 例如 ASR（音频编码）→ LLM（理解/改写）
  → TTS（语音合成），每个阶段计算模式/依赖/资源不同。
- **runtime 拥有的**：
  - 流水线拓扑（stage 怎么串）
  - 阶段生命周期（起停）
  - 阶段间传输（音频/文本中间结果怎么传）
  - 模型家族集成层（新模型接入）
  - OpenAI 兼容 serving（`/v1/audio/speech` 等）
- **组合 SGLang**：自回归调度/执行交给 SGLang —— 不是重造引擎，是**编排引擎**。

---

## 2. 与 SGLang 的关系

```
SGLang-Omni（编排层：拓扑/生命周期/传输/接口）
      │ 组合
      ▼
SGLang（高性能自回归调度 + 模型执行）
```

- **分工**：Omni 管「多模型怎么协作」，SGLang 管「单模型怎么跑快」。
- 与我们学过的对照：就像 **DeepInfer 组装算子**（notes/72）—— Omni 组装模型。

---

## 3. 支持方向（README News 核验）

| 方向 | 例子 |
|---|---|
| TTS | MOSS-TTS（48kHz 流式）/ Higgs Audio v3 / Fish Audio Drama 3（多说话人） |
| 音乐 | MiniMax Music 3（32kHz 立体声） |
| 语音指令 | AuK / AuK-Flash（文本+语音指令 → 24kHz 语音） |
| 全双工 | 原生全双工模型（实时交互） |
| 端侧 | sglang_omni_mlx（Apple Silicon 语音识别） |

- 统一通过 **`/v1/audio/speech`** 等 OpenAI 兼容端点服务（README:43-48）。
- 「组合图 + 持久会话」协调（README:36：composable graphs and persistent sessions）。

---

## 4. 对照：多模态 serving vs 纯文本 serving

| 维度 | SGLang（纯文本） | SGLang-Omni（多模态） |
|---|---|---|
| 模型 | 单模型（LLM） | **多模型流水（ASR+LLM+TTS）** |
| 计算模式 | 自回归 token | **异构阶段**（编码/理解/合成） |
| 依赖 | token 依赖 | **跨阶段依赖**（音频→文本→音频） |
| 资源 | 单引擎 | **多引擎编排** |
| 接口 | `/v1/chat/completions` | + `/v1/audio/*` |

> **一句话**：Omni 把「多模型协作」从「工程拼装」提升为「runtime 一等公民」——
> 流水线拓扑/生命周期/传输都是框架职责，OpenAI 接口统一暴露。

---

## 5. 🗣 费曼检查点（SGLang-Omni）

1. SGLang-Omni 的定位？（多阶段 serving runtime）
2. 多阶段解码是什么？（异构阶段：ASR→LLM→TTS）
3. runtime 拥有的五样东西？（拓扑/生命周期/传输/集成层/接口）
4. 它怎么和 SGLang 组合？（编排 + 引擎分工）
5. 支持哪些方向？（TTS/音乐/语音指令/全双工）
6. 和纯文本 serving 差在哪？（多模型流水 vs 单模型自回归）

## 6. 遗留问题（下次继续）

- [ ] 阶段间传输的实现（音频中间格式）
- [ ] sglang_omni_mlx（端侧语音）
- [ ] 全双工模型的调度
- [ ] P7 面试复述
