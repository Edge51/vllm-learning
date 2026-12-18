# Day 1 学习过程示范（一个真实学习者的 90 分钟）

> 目的：展示「用这套材料学习」**到底长什么样** —— 不是标准答案，而是过程示范：
> 怎么读、在哪里卡、卡住后怎么用材料解决。你照这个节奏走即可。
> 材料：`54-day1-pack.md` + 两个源码文件。行号已核验（2026-12-19）。

---

## 0:00-0:20 读背景（学习者独白）

> 「先把 54-day1-pack 的背景读完。vLLM = PagedAttention + 连续批处理，OK 是个高吞吐引擎。
> 一次请求：HTTP → API server → 模板 → tokenize → add_request → EngineCore → 采样 → 回包。
> prefill 算 L 个 token（compute-bound），decode 一次 1 个 token（memory-bound）。
> —— 卡点：为什么 decode 是 memory-bound？我读材料里的解释：每生成一个 token 要把
> 全部权重 + 全部 KV 从显存搬一遍，算力闲着带宽满了。懂了，这是 roofline 思维。」

**示范要点**：背景要读出声/在心里复述，不认识的词（如 compute-bound）当场搞清楚。

## 0:20-0:40 打开源码（学习者独白）

> 「打开 `core.py:713` 的 step 函数。哇，它先 scheduler，然后 model_runner.execute_model，
> 再处理输出。原来 scheduler_output 是中间产物 —— 调度器决定算谁，runner 真正算。
> 再开 `model_runner.py:1826` 的 execute_model：签名一长串参数，函数体开头是
> begin_step / update_pp / finish_requests / add_requests / update_requests ——
> 原来一次执行要同步这么多请求状态。」

**示范要点**：不要求读懂每一行，只要求**能指着一个函数讲出它在链路中的位置**。

## 0:40-0:50 关掉材料自己讲 Q1（录音）

> 「（关掉页面）vLLM 处理请求：HTTP 进来 → API server 用模板渲染 prompt → tokenize →
> AsyncLLM.add_request 进队列 → EngineCore 每步 schedule（core.py:713）→ model_runner
> 在 GPU 上跑（execute_model）→ 采样出 token → detokenize 流式回给用户。」

**示范要点**：**必须关掉材料**。讲不顺的地方就是卡点（比如漏了 add_request 这步）。

## 0:50-0:60 对照速测卡 Q1

> 「对照 notes/33 的 Q1 Answer Key：链路我讲对了，但我没提 'ChatCompletion（jinja 渲染）'
> 这个具体组件 —— 补上。我的行号对了（713）。卡点记录：'入口组件名不熟，重看
> entrypoints 结构'。」

**示范要点**：漏 ≥2 个要点才回读；漏 1 个就补记卡点，不打断节奏。

## 0:60-0:80 Q2/Q3/Q4 同流程

> Q2：prefill compute-bound vs decode memory-bound —— 我默写 roofline 解释过关。
> Q3：PagedAttention 逻辑块→block table→物理块。**卡了**：为什么物理块可以不连续？
> 回读 kv_cache_utils.py:166 的 KVCacheBlock —— 哦，每个 block 有独立地址，block table
> 只是映射表，物理位置无关紧要。解决。
> Q4：连续批处理 —— 每步动态增删，预算 2048 在 running/waiting 间分。OK。

**示范要点**：卡 >5 分钟就记下回读源码，**不要硬刚**。

## 0:80-0:90 写复述记录

```markdown
## 2026-XX-XX: #1 一次请求的完整链路
**一句话回答**：HTTP → 模板 → add_request → EngineCore(713) → runner → 采样回包。
**2 分钟版**：（上面录音的整理版）
**卡点**：ChatCompletion 组件名不熟；物理块不连续的原因。
```

> 打卡表 Day 1 涂 ✅。明天 Day 2（55-day2-pack）。

---

## 五个示范要点（比答案更重要）

1. **先讲再看** —— 40 分钟前不打开速测卡
2. **卡点比答案有价值** —— 每个卡点都记下来，那才是你没学牢的地方
3. **不要求逐行读懂** —— 能指出函数在链路中的位置即可
4. **卡 >5 分钟就跳** —— 别硬刚，标记后晚上回炉
5. **行号是锚点** —— 每题至少记住 1 个行号，那是你「真读过」的证据

> 这就是整个 15 天的节奏。**每天 90 分钟，一个文件，一次自己讲。**
