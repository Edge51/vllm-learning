#!/usr/bin/env python3
"""把 /tmp/v41_ops/<fw>.json 的逐算子调用链数据生成算子计算图 HTML 页面。

用法: python3 gen_ops_page.py vllm|sglang|deepinfer
输出: slides/deepseek-v41-operator-graph/<fw>.html
"""
import json
import os
import sys

GRAPH_DIR = os.path.dirname(os.path.abspath(__file__))
KIND2SHAPE = {
    "gemm": "gemm", "norm": "norm", "rope": "rope", "quant": "quant",
    "topk": "topk", "softmax": "softmax", "ops": "ops", "act": "act",
    "cache": "cache", "comm": "comm", "attn": "attn", "add": "add", "io": "io",
}

LEGEND = """    <span class="l"><i class="sw-gemm"></i>GEMM（梯形 + 顶部缺口）</span>
    <span class="l"><i class="sw-attn"></i>注意力 kernel</span>
    <span class="l"><i class="sw-norm"></i>Norm</span>
    <span class="l"><i class="sw-rope"></i>RoPE</span>
    <span class="l"><i class="sw-quant"></i>量化 / cast</span>
    <span class="l"><i class="sw-topk"></i>topk / 选择</span>
    <span class="l"><i class="sw-add"></i>加 / 合并</span>
    <span class="l"><i class="sw-cache"></i>KV cache 读写</span>
    <span class="l"><i class="sw-comm"></i>通信 / 搬运</span>
    <span class="l"><i class="sw-act"></i>门控激活（三角形，尖朝下）</span>"""

PAGE_I18N = {
    "vllm": dict(
        title="算子调用计算图 · vLLM + Ascend NPU",
        sub="逐调用的 DeepSeek-V4.1-Flash decode 前向：每个节点 = 代码中一个真实算子/kernel 调用；悬停看源码位置。",
        footer="源码：third_party/vllm-ascend/vllm_ascend/** · third_party/vllm/vllm/models/deepseek_v41/** · third_party/ops-transformer（CANN）",
        back=("sglang.html", "SGLang 版 →"), back2=("deepinfer.html", "DeepInfer 版 →"),
    ),
    "sglang": dict(
        title="算子调用计算图 · SGLang",
        sub="逐调用的 DeepSeek-V4.1-Flash decode 前向：每个节点 = 代码中一个真实算子/kernel 调用；悬停看源码位置。",
        footer="源码：third_party/sglang/python/sglang/srt/** · third_party/sglang/python/sglang/kernels/ops/** · third_party/DeepGEMM / sgl-flash-attn 等",
        back=("vllm.html", "← vLLM 版"), back2=("deepinfer.html", "DeepInfer 版 →"),
    ),
    "deepinfer": dict(
        title="算子调用计算图 · DeepInfer",
        sub="逐调用的 DeepSeek-V4.1-Flash decode 前向：每个节点 = 代码中一个真实算子/kernel 调用；悬停看源码位置。",
        footer="源码：third_party/DeepInfer/deepinfer/model_executor/**（v4_modules / mtp / layers）· DeepGEMM / FlashMLA / DeepSelect / DeepEP 引用",
        back=("vllm.html", "← vLLM 版"), back2=("sglang.html", "← SGLang 版"),
    ),
}


def build_spec(sec):
    cols = sec.get("columns") or []
    multi = len(cols) > 1
    counters = {}
    nodes, known = [], set()
    pref = sec["id"] + "::"
    for n in sec["nodes"]:
        nid = pref + n["id"]
        col = int(n.get("col", 0))
        layer = counters.get(col, 0)
        counters[col] = layer + 1
        out = {
            "id": nid,
            "label": n["label"],
            "shape": KIND2SHAPE.get(n.get("kind", "ops"), "ops"),
            "col": col,
            "layer": layer,
        }
        if n.get("sub"):
            out["sub"] = n["sub"]
        if n.get("tag"):
            out["tag"] = n["tag"]
        if n.get("evidence") and n["evidence"] != "-":
            out["k"] = n["evidence"]
        out["_raw"] = n["id"]
        # 长标签加宽节点，减少缩字
        if len(n["label"]) > 22:
            out["w"] = 240
        nodes.append(out)
        known.add(nid)

    edges, seen = [], set()

    def add_edge(fr, to, label="", tone=""):
        fr, to = pref + fr, pref + to
        if fr not in known or to not in known:
            return
        key = (fr, to)
        if key in seen:
            return
        seen.add(key)
        e = {"from": fr, "to": to}
        if label:
            e["label"] = label
        if tone:
            e["tone"] = tone
        edges.append(e)

    for chain in sec.get("chains") or []:
        ids = [pref + i for i in chain if pref + i in known]
        for a, b in zip(ids, ids[1:]):
            add_edge(a, b)
    for e in sec.get("edges") or []:
        add_edge(e.get("from"), e.get("to"), e.get("label", ""), e.get("tone", ""))

    spec = {"title": sec["title"], "subtitle": sec.get("subtitle", ""), "nodes": nodes, "edges": edges}
    if multi:
        spec["colTitles"] = cols
    return spec


def main(fw):
    data = json.load(open(f"/tmp/v41_ops/{fw}.json"))
    meta = PAGE_I18N[fw]
    chrome = [meta["back"], meta["back2"]]
    sections_html, specs_js = [], []
    total = 0
    for sec in data["sections"]:
        spec = build_spec(sec)
        total += len(spec["nodes"])
        sections_html.append(
            f"""  <section>
    <h2>{sec["title"]}</h2>
    <div class="cap">{sec.get("subtitle", "")}</div>
    <div class="graph" id="g-{sec["id"]}"></div>
  </section>"""
        )
        specs_js.append(
            "  [" + json.dumps("g-" + sec["id"]) + ", " + json.dumps(spec, ensure_ascii=False, indent=1).replace("\n", "\n  ") + "]"
        )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>DeepSeek-V4.1-Flash · {meta["title"]}</title>
<link rel="stylesheet" href="theme.css">
</head>
<body>
<header>
  <h1>DeepSeek-V4.1-Flash · {meta["title"]}</h1>
  <div class="sub">{meta["sub"]}</div>
  <div class="legend">
{LEGEND}
  </div>
</header>

<main>
{chr(10).join(sections_html)}
</main>

<div class="links">
  <a href="index.html">← 返回入口</a>
  <a href="{chrome[0][0]}">{chrome[0][1]}</a>
  <a href="{chrome[1][0]}">{chrome[1][1]}</a>
</div>

<footer>
  {meta["footer"]}<br>
  节点数：{total}（每个节点对应一次真实算子调用；悬停查看源码位置）
</footer>

<script src="graph.js"></script>
<script>
const SPECS = [
{",".join(specs_js)}
];
SPECS.forEach(([id, spec]) => {{
  const el = document.getElementById(id);
  if (el) renderGraph(el, spec);
}});
</script>
</body>
</html>
"""
    out = os.path.join(GRAPH_DIR, f"{fw}.html")
    open(out, "w").write(html)
    print(f"{fw}.html 生成完成: {len(data['sections'])} 节, {total} 节点, {os.path.getsize(out)} bytes")


if __name__ == "__main__":
    main(sys.argv[1])
