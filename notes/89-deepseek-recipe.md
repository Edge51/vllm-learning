# deepseek-recipe：请求/响应格式转换层（服务接口的胶水层）

> 仓库：`third_party/deepseek-recipe`（main，HEAD 935817c）
> 定位：补「服务接口层」视角 —— 推理后端之上、API 服务之下的**格式转换层**。
> 学习方式：只走一条线：**定位（Conversation 统一格式）→ 组件 → 与
> Omni/OpenAI 兼容接口的关系**。
> 内容对照 README 核验（2026-12 版）。
> 🖼 配图：[图 28](35-diagrams.md)（项目全景）、[图 1](35-diagrams.md)（请求流，对照用）

---


## 0. 一句话结论

deepseek-recipe 是一组 **Rust 库 + Python 绑定**，把不同格式的 API 请求**统一转换成
Conversation 格式** → 渲染成 DeepSeek 模型的 prompt → 用 tokenizer 编码成 token ID →
把模型输出转回对应格式。调用方（推理后端）负责**模型推理、工具执行、HTTP 传输**。
—— 这是「推理服务」里常被忽略的一层：**接口格式适配**。

---

## 1. 定位（README 核验）

- **输入**：Messages / Chat Completions / Responses 格式的请求（文本/图像/思考模式/
  客户端工具调用）。
- **统一中间格式**：Conversation。
- **流水**：请求 → 统一 Conversation → 渲染 prompt → tokenizer 编码 → 推理后端 →
  输出 → 转回请求方格式。
- **边界**：模型推理、工具执行、HTTP 传输由调用方提供 —— recipe 只做格式。

---

## 2. 组件（deepseek-recipe-core/src/）

```
core/src/
├── conversation.rs    # 统一 Conversation 格式
├── messages.rs        # 消息结构
├── prompt.rs          # Conversation → prompt 渲染
├── tools.rs           # 工具调用结构
├── special_tokens.rs  # 特殊 token
└── multimodal/        # 图像等多模态内容
```

- **conversation / messages / tools**：统一的请求模型。
- **prompt / special_tokens**：渲染规则（模型家族相关）。
- **multimodal**：图像内容的编码表示（与 Omni 的多模态呼应）。

---

## 3. 对照：接口层在推理服务里的位置

```
API 客户端（不同格式）
   ↓
deepseek-recipe（格式转换：统一 Conversation → prompt → tokenize）
   ↓
推理后端（vLLM/SGLang/DeepInfer —— 模型执行）
   ↑
deepseek-recipe（输出转回格式）
   ↑
API 客户端
```

- **SGLang-Omni**（notes/88）做「OpenAI 兼容接口」；deepseek-recipe 做「多格式
  → 统一 Conversation 的转换」—— 两个都是服务接口层，分工不同：
  - Omni：编排多模型 + 暴露统一端点。
  - recipe：把各种请求格式翻译成模型认识的格式。
- 与 vLLM 的 `api_server` 对照：vLLM 直接暴露 OpenAI 格式；recipe 让后端
  「只懂一种格式」也能服务多种 API。

---

## 4. 🗣 费曼检查点（deepseek-recipe）

1. deepseek-recipe 的定位？（请求/响应格式转换层）
2. 统一中间格式是什么？（Conversation）
3. 流水是什么？（请求 → Conversation → prompt → tokenize → 输出转回）
4. 调用方负责什么？（模型推理/工具执行/HTTP 传输）
5. 和 SGLang-Omni 的接口层差在哪？（格式翻译 vs 端点编排）
6. 这补全了推理服务的哪一环？（服务接口层）

## 5. 遗留问题（下次继续）

- [ ] 具体渲染规则（prompt.rs）
- [ ] 多模态内容的编码
- [ ] 与 vLLM api_server 的对照
- [ ] P7 面试复述
