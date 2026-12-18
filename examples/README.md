# examples/ — 可运行的学习辅助工具

## verify_refs.py —— 引用自检

不依赖安装 vLLM，用于验证笔记里的 `文件:行号 → 类/函数名` 引用是否仍与 `third_party/` 源码一致。

```bash
python3 examples/verify_refs.py
# 26 处核心引用全通过 → exit 0；有漂移 → exit 1 并打印实际行内容
```

**为什么需要它**：submodule 更新后行号会漂移（例如 `execute_model` 从 1810 移到 1826）。
学习前先跑一次，避免照着旧行号读错代码。

**加检查**：在 `CHECKS` 列表加 `(相对 third_party 的路径, 行号, 该行附近应出现的标识)`。

## 当前状态

- vLLM 未安装（只有 torch 2.11），因此这里放的是**静态验证工具**，不是推理示例。
- 若要跑真实推理，需先 `pip install vllm`（RTX 4060 Ti 8GB 建议小模型）。
