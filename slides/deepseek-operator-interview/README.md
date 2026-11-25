# DeepSeek 算子栈全景 · 面试准备 deck

面向「海光 DCU 算子岗」的面试准备材料。主线是 MHA → MLA → DSA → MoE → EP，
每一层都落到 `third_party/` 里一个真实仓库和真实文件位置。

## 打开

用本地静态服务打开（**不要**直接双击 html，`file://` 下自动刷新不生效）：

```bash
./slides/serve.sh          # 默认 8000 端口
# 打开 http://localhost:8000/slides/deepseek-operator-interview/
```

依赖已经**内联**到本目录的 `assets/`（从 `~/.agents/skills/html-ppt/assets` 拷贝，360K），
所以整个文件夹可以搬到任意静态目录下直接跑，不再依赖 skill 的安装位置。

## 自动刷新

`slides/live-reload.js` 每 1.5 秒拉一次 `index.html` 和 `style.css`，内容变了就刷新页面，
**并保留当前页码**（`runtime.js` 会把页码写进 `location.hash`）。

- 页面在后台标签页时不刷新，切回来立即检查一次
- 演讲者弹窗（`S` 打开的窗口）和 `?preview=N` 预览 iframe 不刷新，避免打断计时器
- 调试用：控制台里 `window.__lrReloads` 是已自动刷新的次数

## 键盘

| 键 | 作用 |
|---|---|
| `← →` / `Space` | 翻页 |
| 滚轮 / 触控板上下滑 | 翻页（鼠标一格一页；触控板一次手势一页，惯性不会连翻） |
| `S` | 演讲者视图（当前页 / 下一页 / 逐字稿 / 计时器） |
| `T` | 切换主题 |
| `F` | 全屏 |
| `O` | 总览 |
| `#/N` | 直接跳到第 N 页 |

## 结构（37 页）

| 段落 | 页码 | 内容 |
|---|---|---|
| 开场 | 1–2 | 五个必答问题、怎么用这份材料 |
| MHA 基础 | 3–8 | KV cache 数学、MHA/MQA/GQA、roofline、FlashAttention |
| DeepSeek 全景 | 9–10 | 四个赌注的时间线、六个仓库的分工 |
| MLA | 11–14 | 512+64 的结构、decoupled RoPE、576 这个数、矩阵吸收的取舍 |
| FlashMLA | 15–18 | kernel 矩阵、split-KV、KV cache 字节布局、融合 kernel |
| DSA | 19–22 | 两段式稀疏、lightning indexer、DeepSelect 算法与位运算优化 |
| MoE | 23–28 | 细粒度专家、EP 旅程、grouped GEMM 布局、FP8 GEMM、Mega MoE |
| 通信 | 29–30 | DeepEP 设计、真实的重叠判据 |
| 新算子 | 31–34 | Engram、mHC、TileKernels 多后端、DeepJIT |
| 海光 | 35–37 | 移植概念映射表、性能分析三步法、五句话 + 七天路径 |

## 注意

- 数字来源：`third_party/` 下各仓库的 README 与源码。GPU 规格数字（如 H800 的
  989 TFLOPS / 3.35 TB/s）是公开资料，面试前请自行核对。
- 第 31 页 Engram、第 32 页 mHC 的机理属于「从代码可观察 + 合理推断」，官方论文未公开，
  页面上已明确标注。
- 第 35 页 DCU 映射表是概念对照，**不是规格书**；具体代际参数面试前自己核对。
