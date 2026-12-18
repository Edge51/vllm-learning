# vllm-learning

学习项目：成为推理框架领域专家（vLLM / DeepSeek 算子栈 / SGLang / llama.cpp / lmdeploy / TensorRT-LLM / Ascend）。

> 🚀 **从这里开始：[notes/START-HERE.md](notes/START-HERE.md)**（一页入口：怎么学、按什么顺序、每天怎么过）

## 布局

```
third_party/   # 上游 submodules（只读，绝不修改）
notes/         # 学习笔记（LEARNING_ROADMAP.md = 活进度；07 面试清单；33 速测卡；34 计划）
slides/        # HTML deck（面试 deck、图解集画廊）
examples/      # vLLM API 示例脚本
experiments/   # 深入实验
```

## 学习铁律

- **没亲自读源码 + 没复述 = 没学**（AGENTS.md）
- 每次只跟一条小代码路径；笔记带精确 文件:行号
- 提交风格：`学习笔记: <主题> (<要点>)`

## 材料规模

66 篇配图技术笔记 + 108 题面试清单（Answer Key + 附图索引 + 双维度导航）+ 35 张图 + 7 篇复述范本 + 15 天计划 + 关键数字速查单 + 345 费曼自测 + 间隔重复复习表 + 毕业验收清单

## 目录

- 路线图：[notes/LEARNING_ROADMAP.md](notes/LEARNING_ROADMAP.md)
- 入口：[notes/START-HERE.md](notes/START-HERE.md)
- 面试清单：[notes/07-interview-prep.md](notes/07-interview-prep.md)（108 题 + 双维度导航 + 复述记录区）
- 速测卡：[notes/33-interview-flashcards.md](notes/33-interview-flashcards.md)（108 题 Answer Key + 附图索引）
- 深度自测：[notes/82-feynman-selfcheck.md](notes/82-feynman-selfcheck.md)（345 费曼检查点，考理解）
- 复述计划：[notes/34-rehearsal-plan.md](notes/34-rehearsal-plan.md)（15 天 + 学习包）
- 间隔复习：[notes/83-spaced-repetition.md](notes/83-spaced-repetition.md)（1/3/7/14/30 天）
- 毕业验收：[notes/84-graduation-checklist.md](notes/84-graduation-checklist.md)（三级 + 5 实验）
- 图解集：[notes/35-diagrams.md](notes/35-diagrams.md)（35 图；画廊：`slides/diagrams/index.html`）
- 学习包：notes/54-67, 77（Day 1-14 + 14b，零跳转）
- 自检工具：[examples/verify_refs.py](examples/verify_refs.py)（行号漂移检测）
