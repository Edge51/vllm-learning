#!/usr/bin/env python3
"""从 ops-data/<fw>.json 生成总图数据 map-data.js —— 单张连通图。

- 合并全部 5 节节点 + 跨节 edges（ops-data 自带）+ 少量 glue 边（层入口/出口/变体归位）
- 去掉 "40×DecoderLayer" 占位节点，把层内容直接接进主干
- 破环（DFS back edge）、按最长路径算层（row），主干（spine）放 lane 0，其余贪心泳道
- 输出: window.MAP_DATA = { fw: { name, nodes, edges, back, loop, lanes, rows } }
"""
import json
import os
import collections

BASE = os.path.dirname(os.path.abspath(__file__))

FW_NAMES = {"vllm": "vLLM + Ascend NPU", "sglang": "SGLang", "deepinfer": "DeepInfer"}

# 权重（短名，对照源码模块名）
WEIGHTS = {
    "vllm": {
        "model_lm_head": "lm_head", "model_eg_wkv": "engram.wkv",
        "lp_wqa_mm": "attn.wq_a", "lp_wqb_mm": "attn.wq_b", "lp_wkv_mm": "attn.wkv",
        "lp_cwkv": "compressor.wkv", "lp_cwg": "compressor.wgate",
        "lp_wk": "indexer.wk", "lp_idxq": "indexer.wq_b", "lp_wproj": "weights_proj",
        "lp_prologue": "indexer(fused Q/W)",
        "ds_woa": "wo_a", "ds_wob": "wo_b",
        "mo_gate": "gate", "mo_gmm1": "experts.gate_up", "mo_gmm2": "experts.down",
        "mo_sh_gateup": "shared.gate_up", "mo_sh_down": "shared.down",
        "dp_ctxwkv": "context_wkv", "dp_lmhead": "draft lm_head", "dp_mainproj": "main_proj",
        "dp_markov_bias": "markov_w2", "dp_conf_proj": "confidence",
    },
    "sglang": {
        "m2": "embed_tokens", "m5": "engram.wkv", "m11": "lm_head",
        "a4": "wqkv_a", "a6": "wq_b", "b1": "wkv", "d1": "wkv_gate",
        "e1": "indexer.wq_b", "e3": "head_weights", "h2": "wo_a", "h3": "wo_a",
        "i1": "wo_b", "k2": "gate", "k3": "gate", "n1": "experts.w13",
        "n2": "experts.w13", "n3": "experts.w13", "p1": "experts.w2",
        "q4": "shared.gate_up", "q6": "shared.down", "r3": "draft kv proj",
    },
    "deepinfer": {
        "s1_lm_gemm": "lm_head", "s1_dproj": "projection", "s1_main_kv_proj": "main_kv_proj",
        "s2_prenorm_gemm": "hc_fn (mHC)", "s2_q_a_kv_swa_proj": "q_a_kv_swa_proj",
        "s2_v41f_qkv": "q_a_kv_swa+q_b (fused)", "s2_q_b_proj": "q_b_proj",
        "s2_kv_swa_proj": "kv_swa_proj", "s2_cur_hidden_proj": "current_hidden_proj",
        "s2_shared_kv_proj": "shared_hidden_kv_proj", "s3_kproj": "k_proj",
        "s3_wv_einsum": "wv_weight", "s3_v41f_wv_o": "wv_weight+out_proj",
        "s3_out_proj": "out_proj", "s4_gate_up": "gate_up_proj", "s4_down": "down_proj",
        "s4_shared_up": "shared_gate_up", "s4_shared_down": "shared_down",
        "s4_mega_moe_fp8": "experts+shared (fused)", "s4_mega_moe_bf16": "experts+shared (fused)",
        "s4_grouped_bf16": "experts.gate_up/down",
        "s5_draft_qkv": "draft q/kv", "s5_draft_wv_o": "draft wv+o",
        "s5_logits_next": "draft lm_head", "s5_markov_w2": "markov_w2",
    },
}

# 占位节点（40×DecoderLayer），去掉后层内容直接接进主干
LOOP_NODES = {"vllm": ["model_layer_loop"], "sglang": ["m7"], "deepinfer": ["s1_loop40"]}

# 主干（lane 0）
SPINE = {
    "vllm": [
        "model_input_ids", "model_embed", "model_hc_expand", "model_pre_mix",
        "lp_hcpre", "lp_attn_norm", "lp_wqa_q", "lp_wqa_mm", "lp_qnorm", "lp_wqb_q",
        "lp_wqb_mm", "lp_qrope", "ds_qli_meta", "ds_qli", "ds_prep", "ds_smla_meta",
        "ds_smla", "ds_invrope", "ds_woa", "ds_wob", "ds_hcpost", "ds_hcpre_ffn",
        "ds_ffn_norm", "mo_gate", "mo_topk", "mo_dispatch", "mo_gmm1", "mo_swiglu",
        "mo_gmm2", "mo_combine", "mo_ar", "mo_muls", "mo_hcpost", "mo_out",
        "model_aux_mean", "model_hc_collapse", "model_final_norm", "model_lm_head",
        "model_logits_gather", "model_logits",
    ],
    "sglang": [
        "m1", "m2", "m3", "m4", "m5", "m6", "a1", "a2", "a4", "a5", "a6", "a7",
        "g2", "h1", "h2", "i1", "i2", "c1", "c2", "c3", "c4", "k1", "k2", "k3",
        "k4", "l1", "n1", "o1", "p1", "q1", "q3", "q4", "q5", "q6", "q7",
        "m8", "m9", "m10", "m11",
    ],
    "deepinfer": [
        "s1_input_ids", "s1_embed", "s1_expand", "s2_expand", "s2_mega_mhc",
        "s2_v41f_qkv", "s2_cur_hidden_proj", "s2_compress_decode", "s2_ca_store",
        "s3_load_ca", "s3_attn_fused", "s3_v41f_wv_o", "s4_gate", "s4_dispatch",
        "s4_gate_up", "s4_swiglu", "s4_down", "s4_combine", "s1_hc_post",
        "s1_pre_apply_mix", "s1_out_norm", "s1_gather_sel", "s1_lm_gemm", "s1_logits",
    ],
}

# glue 边：补跨节连接、层入口/出口、变体归位
GLUE = {
    "vllm": [
        ("model_pre_mix", "lp_hcpre"), ("model_hc_expand", "lp_hcpre"), ("model_eg_inject", "lp_hcpre"),
        ("mo_out", "model_aux_mean"),
        ("lp_qrope", "ds_smla"), ("ds_prep", "ds_smla_meta"), ("lp_cnorm", "ds_cmp_write"),
        ("lp_kvrope", "lp_f32"), ("lp_iqquant", "lp_prologue"), ("lp_prologue", "ds_qli"),
        ("lp_iqquant", "ds_qli_meta"),
        ("ds_qli", "ds_a5_qli"), ("ds_a5_qli", "ds_a5_qsli"), ("ds_a5_qsli", "ds_prep"),
        ("ds_prep", "ds_a5_smla"), ("ds_a5_smla", "ds_invrope"),
        ("ds_invrope", "ds_woa_fp8"), ("ds_woa_fp8", "ds_wob"),
        ("ds_wob", "ds_otp"), ("ds_otp", "ds_otp_rs"), ("ds_otp_rs", "ds_hcpost"),
        ("mo_topk", "mo_topk2"), ("mo_topk", "mo_topk3"),
        ("mo_dispatch", "mo_initr"), ("mo_initr", "mo_permute"), ("mo_permute", "mo_gmm1"),
        ("mo_dispatch", "mo_mega"), ("mo_mega", "mo_combine"),
        ("mo_combine", "mo_unperm"), ("mo_unperm", "mo_ar"),
        ("model_input_ids", "model_eg_mask"),
        ("model_aux_mean", "dp_ctxwkv"), ("model_aux_mean", "dp_embed"),
        ("dp_lmhead", "dp_markov_emb"),
        ("model_aux_mean", "dp_replay"), ("dp_replay", "dp_gather_replay"),
        ("dp_gather_replay", "dp_hchead"), ("dp_hchead", "dp_lmhead"),
    ],
    "sglang": [
        ("m3", "a1"), ("m6", "a1"), ("q7", "m8"), ("b2", "g1"),
        ("a7", "g2"), ("i2", "c1"),
    ],
    "deepinfer": [
        ("s1_expand", "s2_expand"), ("s4_combine", "s1_hc_post"), ("s2_v41f_qkv", "s1_dflash_store"),
        ("s2_mega_mhc", "s2_q_a_kv_swa_proj"), ("s2_q_b_proj", "s2_q_b_rope"),
        ("s2_v41f_qkv", "s2_kv_swa_proj"), ("s2_mega_mhc", "s2_shared_kv_proj"),
        ("s2_cur_hidden_proj", "s2_compress_prefill"), ("s2_cur_hidden_proj", "s2_gather_c1"),
        ("s2_mega_mhc", "s2_big_fuse"), ("s2_big_fuse", "s2_prenorm_gemm"),
        ("s2_prenorm_gemm", "s2_reduce_norm"), ("s2_reduce_norm", "s2_split_mixes"),
        ("s2_split_mixes", "s2_sinkhorn"), ("s2_sinkhorn", "s2_per_token_cast"),
        ("s2_v41f_qkv", "s3_kvswa_store"), ("s2_q_b_proj", "s3_idxq_quant"),
        ("s2_cur_hidden_proj", "s3_kproj"), ("s2_ca_store", "s3_load_ca"),
        ("s3_idxk_store", "s3_meta_sparse"), ("s3_idxk_store", "s3_meta_paged"),
        ("s3_idxk_store", "s3_meta_paged_sparse"),
        ("s3_convert_idx", "s3_attn_kvcache"), ("s3_convert_idx", "s3_attn_sparse"),
        ("s3_attn_kvcache", "s3_wv_einsum"), ("s3_attn_sparse", "s3_wv_einsum"),
        ("s3_ctx_cast", "s3_wv_einsum"),
        ("s3_out_proj", "s4_gate"), ("s3_out_proj", "s4_shared_up"), ("s3_v41f_wv_o", "s4_gate"),
        ("s4_gate", "s4_mega_moe_bf16"), ("s4_gate", "s4_grouped_bf16"),
        ("s2_ca_store", "s5_yoco_compact"), ("s3_topk", "s5_cand_max"),
        ("s1_dflash_layers", "s5_draft_embed"),
        ("s5_main_sample", "s5_bitmask"), ("s5_main_sample", "s5_sum_smaller"),
    ],
}

# 采样（图外）节点：打上「采样（图外）」标签
SAMPLING = {
    "vllm": ["model_sp_mask", "model_sp_cat", "model_sp_logprob"],
    "sglang": [],
    "deepinfer": ["s5_prep_verify", "s5_main_topk", "s5_remap", "s5_main_sample",
                  "s5_accept", "s5_map_lookup", "s5_finalize", "s5_bitmask", "s5_sum_smaller"],
}

# ×40 层循环（层出口 → 层入口）
LOOPS = {
    "vllm": ("mo_out", "lp_hcpre"),
    "sglang": ("q7", "a1"),
    "deepinfer": ("s4_combine", "s2_mega_mhc"),
}

# 关键边标签：hidden_states（final norm 输出 / lm_head 输入）
EDGE_LABELS = {
    "vllm": {("model_final_norm", "model_lm_head"): "hidden_states [n,5120]"},
    "sglang": {("m9", "m10"): "hidden_states [n,5120]"},
    "deepinfer": {("s1_gather_sel", "s1_lm_gemm"): "hidden_states [n,5120]"},
}


def build_graph(fw):
    with open(os.path.join(BASE, "ops-data", fw + ".json"), encoding="utf-8") as f:
        d = json.load(f)
    nodes = {}
    for s in d["sections"]:
        for n in s["nodes"]:
            nodes[n["id"]] = n
    edges = []
    for s in d["sections"]:
        for c in s.get("chains", []):
            for a, b in zip(c, c[1:]):
                edges.append((a, b, "default"))
        for e in s.get("edges", []):
            edges.append((e["from"], e["to"], e.get("tone", "default")))
    edges += [(a, b, "default") for a, b in GLUE[fw]]
    for lp in LOOP_NODES[fw]:
        edges = [(a, b, t) for a, b, t in edges if a != lp and b != lp]
        nodes.pop(lp, None)
    edges = [(a, b, t) for a, b, t in edges if a in nodes and b in nodes]
    seen, es = set(), []
    for a, b, t in edges:
        if (a, b) in seen:
            continue
        seen.add((a, b))
        es.append((a, b, t))
    return nodes, es


def layout(fw):
    nodes, es = build_graph(fw)
    adj = collections.defaultdict(list)
    for a, b, t in es:
        adj[a].append(b)
    state, back = {}, set()

    def dfs(u):
        state[u] = 1
        for v in adj.get(u, []):
            if state.get(v) == 1:
                back.add((u, v))
            elif state.get(v) is None:
                dfs(v)
        state[u] = 2

    roots = [n for n in nodes if not any(b == n for _, b, _ in es)]
    for r in roots:
        if state.get(r) is None:
            dfs(r)
    for n in nodes:
        if state.get(n) is None:
            dfs(n)

    fwd = [(a, b, t) for a, b, t in es if (a, b) not in back]
    indeg = collections.Counter(b for a, b, _ in fwd)
    adj2 = collections.defaultdict(list)
    for a, b, _ in fwd:
        adj2[a].append(b)
    q = collections.deque([n for n in nodes if indeg[n] == 0])
    lvl = {n: 0 for n in nodes}
    while q:
        u = q.popleft()
        for v in adj2[u]:
            lvl[v] = max(lvl[v], lvl[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    spine = [s for s in SPINE[fw] if s in nodes]
    lane = {n: 0 for n in spine}
    used = collections.defaultdict(set)
    for n in spine:
        used[0].add(lvl[n])
    pred = collections.defaultdict(list)
    for a, b, _ in fwd:
        pred[b].append(a)
    for n in sorted([n for n in nodes if n not in lane], key=lambda x: (lvl[x], x)):
        cands = [lane[p] for p in pred[n] if p in lane and lane[p] != 0]
        placed = False
        for L in cands:
            if lvl[n] not in used[L]:
                lane[n] = L
                used[L].add(lvl[n])
                placed = True
                break
        if not placed:
            L = 1
            while lvl[n] in used[L]:
                L += 1
            lane[n] = L
            used[L].add(lvl[n])
    return dict(nodes=nodes, fwd=fwd, back=back, lvl=lvl, lane=lane,
                lanes=len(used), rows=max(lvl.values()) + 1, spine=spine)


def build(fw):
    r = layout(fw)
    wmap = WEIGHTS.get(fw, {})
    nodes = []
    for nid, n in r["nodes"].items():
        item = {
            "id": nid, "label": n["label"], "sub": n.get("sub", ""),
            "kind": n["kind"], "col": r["lane"][nid], "row": r["lvl"][nid],
        }
        if n.get("tag"):
            item["tag"] = n["tag"]
        if n.get("evidence"):
            item["ev"] = n["evidence"]
        w = wmap.get(nid)
        if w:
            item["wt"] = w
        if nid in r["spine"]:
            item["sp"] = 1
        nodes.append(item)
    # 主干终点（输出）放到最底一行，保证它是整张图最下面的节点
    spine_ids = [n for n in nodes if n.get("sp")]
    if spine_ids:
        last = max(spine_ids, key=lambda n: n["row"])
        last["row"] = r["rows"]
        last["out"] = 1
    # 投机解码分支节点打上「投机」标记
    for n in nodes:
        if n["id"].startswith("dp_") or n["id"].startswith("s5_"):
            n["spec"] = 1
    # 采样（图外）节点打标
    for n in nodes:
        if n["id"] in SAMPLING.get(fw, []):
            n["tag"] = (n.get("tag", "") + " · " if n.get("tag") else "") + "采样（图外）"
    nodes.sort(key=lambda x: (x["row"], x["col"]))
    elab = EDGE_LABELS.get(fw, {})
    edges = []
    for a, b, t in r["fwd"]:
        e = {"from": a, "to": b, "tone": t}
        if (a, b) in elab:
            e["label"] = elab[(a, b)]
        edges.append(e)
    backs = [{"from": a, "to": b} for a, b in sorted(r["back"])]
    lo, li = LOOPS[fw]
    return {
        "name": FW_NAMES[fw],
        "nodes": nodes,
        "edges": edges,
        "back": backs,
        "loop": {"from": lo, "to": li, "label": "×40"},
        "lanes": r["lanes"],
        "rows": r["rows"] + 1,
    }


def main():
    out = {fw: build(fw) for fw in ("vllm", "sglang", "deepinfer")}
    js = "window.MAP_DATA = " + json.dumps(out, ensure_ascii=False, indent=1) + ";\n"
    with open(os.path.join(BASE, "map-data.js"), "w", encoding="utf-8") as f:
        f.write(js)
    for fw, d in out.items():
        print(f"{fw}: nodes={len(d['nodes'])} edges={len(d['edges'])} lanes={d['lanes']} rows={d['rows']} back={len(d['back'])}")


if __name__ == "__main__":
    main()
