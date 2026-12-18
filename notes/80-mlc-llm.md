# mlc-llm：TVM 编译系推理（Engine + Action 的模块化服务层）

> 仓库：`third_party/mlc-llm`（main，HEAD f84d991c）
> 定位：第七框架视角 —— **TVM 编译系**（把模型编译成优化 kernel/库，而非运行时解释）。
> 学习方式：只走一条线：**mlc-llm 定位（TVM 编译）→ Engine（服务接口）→
> EngineAction 抽象（每步动作）→ 与 vLLM/SGLang 对照**。
> 行号全部对照 `cpp/serve/engine.h` + `cpp/serve/engine_actions/action.h` 核验。
> 🖼 配图：[图 31](35-diagrams.md)（框架总览）、[图 28](35-diagrams.md)（项目全景）

---


## 0. 一句话结论

mlc-llm 是 **TVM 生态**的 LLM 推理框架：模型先用 TVM 编译成（接近手写的）优化
kernels 再部署（`mlc_llm` 编译器 + runtime）。服务层是 **`Engine`**（C++，Create/Reset/
Step 接口）+ **`EngineAction` 抽象**（prefill/decode/spec 等**动作**，每步调 Step）——
把「每步做什么」拆成可插拔的动作对象，与 vLLM 的 scheduler 一步调度、SGLang 的事件
循环是三种「引擎内核」组织方式。

---

## 1. 定位：TVM 编译系（与解释型/图执行对照）

| 框架 | 执行模型 |
|---|---|
| vLLM / SGLang | **运行时解释**（Python 调度 + 手写/模板 kernel） |
| llama.cpp | **图执行**（GGML 计算图，backend 翻译） |
| TRT-LLM | 编译成 **TRT engine** |
| **mlc-llm** | **TVM 编译**成优化 kernels（`mlc_llm` 编译器） |

- 用 TVM 的 IRModule 编译模型 → 生成针对硬件的 kernel 库 → runtime 加载。
- 优势：跨硬件（CUDA/ROCm/Metal/Vulkan/WebGPU）一套代码编译优化。

---

## 2. Engine 服务接口（engine.h:55-…）

```cpp
class Engine {
 public:
  static Result<EngineCreationOutput> Create(          // :60
      const std::string& engine_config_json_str, Device device,
      FRequestStreamCallback request_stream_callback, ...);

  virtual void Reset() = 0;                            // :69
  virtual bool Empty() = 0;                            // :72
  // 三类接口：engine management / 高层请求管理 / engine "step" action
};
```

- **Create 传入配置 JSON + 设备 + 回调** —— 配置驱动（JSON），回调式结果返回。
- 注释明说：多模型（如 spec 的小模型）未来支持 —— 现在单模型（:44-49 注释）。

---

## 3. EngineAction 抽象（action.h:1-59）

```cpp
/*! 引擎每步可做的「动作」（prefill/decode…）抽象。
 * 核心接口是 Step：输入当前 engine state，调用模型函数（batched-prefill /
 * batched-decode）、跑 sampler、更新 state。 */
class EngineActionObj : public Object {                // :32
 public:
  virtual Array<Request> Step(EngineState estate) = 0;  // :44（每步动作）
  ...
  TVM_FFI_DECLARE_OBJECT_INFO("mlc.serve.EngineAction", ...);  // :54
};
```

- **动作即对象**：`engine_actions/` 下有 `batch_prefill_base` / `batch_decode` /
  `batch_draft`（spec）/ `auto_spec_decode` / `batch_jumpforward` 等 —— 每类
  「一步做什么」是一个 Action 类。
- **Step(estate)**：输入状态、调模型、采样、更新状态 —— 与 vLLM 的 scheduler
  一步调度同构，但表达为**可组合的动作对象**。

---

## 4. 对照：三种引擎内核组织

| 框架 | 引擎内核 | 每步组织 |
|---|---|---|
| vLLM | EngineCore.step（scheduler → runner） | **一步一个函数**（无相位） |
| SGLang | 事件循环 + forward_mode | 每事件迭代 |
| **mlc-llm** | **Engine + EngineAction 集合** | **Step 分发到动作对象**（prefill/decode/spec 各一） |
| TRT-LLM | GenerationExecutor ABC | submit/await 异步 |

> **一句话**：mlc-llm 把「一步做什么」**对象化**（EngineAction 多态），vLLM 把它
> **函数化**（schedule 一步），TRT-LLM 把它**异步化**（submit/await）—— 三种表达
> 同一引擎循环的哲学。

---

## 5. 🗣 费曼检查点（mlc-llm）

1. mlc-llm 的编译系定位是什么？和 llama.cpp 图执行差在哪？
2. Engine.Create 传什么？（配置 JSON + 设备 + 回调）
3. EngineActionObj.Step 做什么？（输入 state → 调模型 → 采样 → 更新）
4. engine_actions/ 下有哪些动作？（prefill/decode/draft/jumpforward）
5. 三种引擎内核组织（函数/事件/动作对象）各代表什么哲学？
6. TVM 编译 vs 运行时解释的 trade-off？

## 6. 遗留问题（下次继续）

- [ ] mlc_llm 编译流程（IRModule → kernels）
- [ ] EngineState 的数据结构（KV/请求管理）
- [ ] 七框架完整对照
- [ ] P7 面试复述
