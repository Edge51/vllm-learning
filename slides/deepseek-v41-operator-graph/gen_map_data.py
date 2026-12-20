#!/usr/bin/env python3
"""从 ops-data/<fw>.json 生成总图数据 map-data.js。

总图细粒度 = 另一个会话整理的真实逐算子调用（ops-data），
本脚本只做：分节/分行布局信息 + GEMM 权重标签 + 模型级主干拆分。
"""
import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))

FW_NAMES = {"vllm": "vLLM + Ascend NPU", "sglang": "SGLang", "deepinfer": "DeepInfer"}

# GEMM 节点的权重（短名，对照源码模块名）
WEIGHTS = {
    "vllm": {
        "model_lm_head": "lm_head",
        "model_eg_wkv": "engram.wkv",
        "lp_wqa_mm": "attn.wq_a",
        "lp_wqb_mm": "attn.wq_b",
        "lp_wkv_mm": "attn.wkv",
        "lp_cwkv": "compressor.wkv",
        "lp_cwg": "compressor.wgate",
        "lp_wk": "indexer.wk",
        "lp_idxq": "indexer.wq_b",
        "lp_wproj": "weights_proj",
        "lp_prologue": "indexer(fused Q/W)",
        "ds_woa": "wo_a",
        "ds_wob": "wo_b",
        "mo_gate": "gate",
        "mo_gmm1": "experts.gate_up",
        "mo_gmm2": "experts.down",
        "mo_sh_gateup": "shared.gate_up",
        "mo_sh_down": "shared.down",
        "dp_ctxwkv": "context_wkv",
        "dp_lmhead": "draft lm_head",
        "dp_mainproj": "main_proj",
        "dp_markov_bias": "markov_w2",
        "dp_conf_proj": "confidence",
    },
    "sglang": {
        "m2": "embed_tokens",
        "m5": "engram.wkv",
        "m11": "lm_head",
        "a4": "wqkv_a",
        "a6": "wq_b",
        "b1": "wkv",
        "d1": "wkv_gate",
        "e1": "indexer.wq_b",
        "e3": "head_weights",
        "h2": "wo_a",
        "h3": "wo_a",
        "i1": "wo_b",
        "k2": "gate",
        "k3": "gate",
        "n1": "experts.w13",
        "n2": "experts.w13",
        "n3": "experts.w13",
        "p1": "experts.w2",
        "q4": "shared.gate_up",
        "q6": "shared.down",
        "r3": "draft kv proj",
    },
    "deepinfer": {
        "s1_lm_gemm": "lm_head",
        "s1_dproj": "projection",
        "s1_main_kv_proj": "main_kv_proj",
        "s2_prenorm_gemm": "hc_fn (mHC)",
        "s2_q_a_kv_swa_proj": "q_a_kv_swa_proj",
        "s2_v41f_qkv": "q_a_kv_swa+q_b (fused)",
        "s2_q_b_proj": "q_b_proj",
        "s2_kv_swa_proj": "kv_swa_proj",
        "s2_cur_hidden_proj": "current_hidden_proj",
        "s2_shared_kv_proj": "shared_hidden_kv_proj",
        "s3_kproj": "k_proj",
        "s3_wv_einsum": "wv_weight",
        "s3_v41f_wv_o": "wv_weight+out_proj",
        "s3_out_proj": "out_proj",
        "s4_gate_up": "gate_up_proj",
        "s4_down": "down_proj",
        "s4_shared_up": "shared_gate_up",
        "s4_shared_down": "shared_down",
        "s4_mega_moe_fp8": "experts+shared (fused)",
        "s4_mega_moe_bf16": "experts+shared (fused)",
        "s4_grouped_bf16": "experts.gate_up/down",
        "s5_draft_qkv": "draft q/kv",
        "s5_draft_wv_o": "draft wv+o",
        "s5_logits_next": "draft lm_head",
        "s5_markov_w2": "markov_w2",
    },
}


def slim(n, wmap):
    d = {
        "id": n["id"], "label": n["label"], "sub": n.get("sub", ""),
        "kind": n["kind"], "col": int(n.get("col", 0)),
    }
    if n.get("tag"):
        d["tag"] = n["tag"]
    if n.get("evidence"):
        d["ev"] = n["evidence"]
    w = wmap.get(n["id"])
    if w:
        d["wt"] = w
    return d


def assign_rows(nodes):
    cnt = {}
    out = []
    for n in nodes:
        c = int(n.get("col", 0))
        r = cnt.get(c, 0)
        cnt[c] = r + 1
        m = dict(n)
        m["row"] = r
        out.append(m)
    return out, cnt


def split_model(sec, wmap):
    byid = {n["id"]: n for n in sec["nodes"]}
    chains = sec.get("chains", [])
    loop = None
    for n in sec["nodes"]:
        lab = n["label"]
        if "40×" in lab or "layers 循环" in lab or "DecoderLayer" in lab:
            loop = n["id"]
            break
    main = None
    for c in chains:
        if loop and loop in c:
            main = c
            break
    if main is None:
        main = chains[0] if chains else []
    if loop and loop in main:
        i = main.index(loop)
        pre_ids, post_ids = main[:i], main[i + 1:]
    else:
        pre_ids, post_ids = main, []
    other = [c for c in chains if c is not main]
    if not post_ids:
        for c in list(other):
            if not c:
                continue
            lab0 = byid[c[0]]["label"].lower()
            if any(k in lab0 for k in ("combine", "collapse", "head", "norm")):
                post_ids = c
                other.remove(c)
                break
    cols = sec.get("columns") or []

    def to_nodes(ids):
        return [byid[i] for i in ids if i in byid]

    pre = to_nodes(pre_ids)
    post = to_nodes(post_ids)
    sides = []
    for c in other:
        ns = to_nodes(c)
        if not ns:
            continue
        col = int(ns[0].get("col", 0))
        title = cols[col] if col < len(cols) else ""
        sides.append({"title": title, "nodes": ns, "chains": [c]})
    return pre, post, sides


def section_obj(s, wmap, keep_meta=True):
    nodes, cnt = assign_rows([slim(n, wmap) for n in s["nodes"]])
    ncols = max(cnt) + 1 if cnt else 0
    rows = max(cnt.values()) if cnt else 0
    return {
        "id": s["id"],
        "title": s["title"],
        "summary": s.get("subtitle", ""),
        "cols": s.get("columns") or [],
        "nodes": nodes,
        "chains": s.get("chains") or [],
        "edges": s.get("edges") or [],
        "ncols": ncols,
        "rows": rows,
    }


def build(fw):
    with open(os.path.join(BASE, "ops-data", fw + ".json"), encoding="utf-8") as f:
        d = json.load(f)
    wmap = WEIGHTS.get(fw, {})
    secs = d["sections"]
    pre, post, sides = split_model(secs[0], wmap)

    def prep(ns):
        nodes, _ = assign_rows([slim(n, wmap) for n in ns])
        return nodes

    layer_secs = [section_obj(s, wmap) for s in secs[1:4]]
    br = section_obj(secs[4], wmap)

    summary = " → ".join(
        s["title"].split("：")[0].replace("（逐层）", "").replace("（逐调用）", "")
        for s in layer_secs
    )
    return {
        "name": FW_NAMES[fw],
        "pre": prep(pre),
        "post": prep(post),
        "side": [
            {"title": s["title"], "nodes": prep(s["nodes"]), "chains": s["chains"]}
            for s in sides
        ],
        "layer": {
            "title": "DecoderLayer × 40",
            "summary": summary,
            "sections": layer_secs,
        },
        "branch": br,
    }


def main():
    out = {}
    for fw in ("vllm", "sglang", "deepinfer"):
        out[fw] = build(fw)
    js = "window.MAP_DATA = " + json.dumps(out, ensure_ascii=False, indent=1) + ";\n"
    path = os.path.join(BASE, "map-data.js")
    with open(path, "w", encoding="utf-8") as f:
        f.write(js)
    for fw, d in out.items():
        n = len(d["pre"]) + len(d["post"]) + len(d["layer"]["sections"][0]["nodes"]) \
            + len(d["layer"]["sections"][1]["nodes"]) + len(d["layer"]["sections"][2]["nodes"]) \
            + len(d["branch"]["nodes"]) + sum(len(s["nodes"]) for s in d["side"])
        print(f"{fw}: pre={len(d['pre'])} post={len(d['post'])} side={len(d['side'])} "
              f"sections={[s['ncols'] for s in d['layer']['sections']]} branch cols={d['branch']['ncols']} total_nodes={n}")


if __name__ == "__main__":
    main()
