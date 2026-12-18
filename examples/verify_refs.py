#!/usr/bin/env python3
"""verify_refs.py —— 学习材料引用自检工具（无需安装 vLLM）

用途：验证笔记/学习包里引用的「文件:行号 → 类/函数名」是否仍与 third_party 源码一致。
当上游 submodule 更新导致行号漂移时，这个脚本会报出来，避免照着旧行号读错代码。

用法：
  python3 examples/verify_refs.py            # 检查默认清单
  python3 examples/verify_refs.py --all      # 扫描 notes/*.md 全部 `文件:行号` 引用（启发式）

退出码：0 = 全通过；1 = 有漂移。
"""
import os
import re
import sys
import glob

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TP = os.path.join(BASE, "third_party")

# 核心引用清单：(相对 third_party 的路径, 行号, 期望在该行附近出现的标识)
CHECKS = [
    # vLLM 主线
    ("vllm/vllm/v1/engine/core.py", 713, "def step"),
    ("vllm/vllm/v1/core/sched/scheduler.py", 716, "def schedule"),
    ("vllm/vllm/v1/core/sched/scheduler.py", 1853, "def _preempt_request"),
    ("vllm/vllm/v1/core/kv_cache_utils.py", 166, "class KVCacheBlock"),
    ("vllm/vllm/v1/worker/gpu/model_runner.py", 1826, "def execute_model"),
    ("vllm/vllm/model_executor/layers/linear.py", 439, "class ColumnParallelLinear"),
    ("vllm/vllm/model_executor/layers/linear.py", 1686, "class RowParallelLinear"),
    ("vllm/vllm/distributed/parallel_state.py", 2085, "def initialize_model_parallel"),
    ("vllm/vllm/model_executor/models/deepseek_v2.py", 455, "class DeepseekV2Attention"),
    ("vllm/vllm/parser/abstract_parser.py", 112, "class Parser"),
    ("vllm/vllm/model_executor/layers/quantization/fp8.py", 86, "ACTIVATION_SCHEMES"),
    # SGLang
    ("sglang/python/sglang/srt/mem_cache/radix_cache.py", 361, "class RadixCache"),
    ("sglang/python/sglang/srt/mem_cache/radix_cache.py", 450, "def match_prefix"),
    ("sglang/python/sglang/srt/layers/moe/moe_runner/deep_gemm.py", 435, "class DeepGemmRunnerCore"),
    ("sglang/python/sglang/srt/layers/moe/moe_runner/deep_gemm_sm120.py", 34, "def use_swizzle"),
    # llama.cpp
    ("llama.cpp/ggml/include/ggml.h", 521, "struct ggml_tensor"),
    ("llama.cpp/ggml/src/ggml-common.h", 213, "block_q4_0"),
    ("llama.cpp/ggml/src/gguf.cpp", 219, "struct gguf_context"),
    ("llama.cpp/include/llama.h", 276, "llama_batch"),
    # lmdeploy
    ("lmdeploy/lmdeploy/turbomind/turbomind.py", 107, "class TurboMind"),
    ("lmdeploy/lmdeploy/pytorch/paging/block_trie/trie.py", 128, "class BlockTrie"),
    # DeepGEMM
    ("DeepGEMM/deep_gemm/include/deep_gemm/layout/sym_buffer.cuh", 20, "SymBuffer"),
    ("DeepGEMM/deep_gemm/include/deep_gemm/comm/barrier.cuh", 35, "kGridSyncIndex"),
    # Ascend
    ("vllm-ascend/vllm_ascend/platform.py", 464, "use_compress"),
    ("vllm-ascend/vllm_ascend/attention/mla_v1.py", 388, "external_flashmla"),
    # ops-transformer / Engram
    ("ops-transformer/engram/engram_fused_weight/op_host/engram_fused_weight_tiling_arch35.h",
     56, "EngramFusedWeightTilingData"),
]


def check_one(rel_path, line_no, expect, window=6):
    path = os.path.join(TP, rel_path)
    if not os.path.exists(path):
        return False, f"文件不存在: {rel_path}"
    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = f.read().split("\n")
    if line_no > len(lines):
        return False, f"行号越界: {rel_path}:{line_no}（文件共 {len(lines)} 行）"
    lo = max(0, line_no - 1 - window)
    hi = min(len(lines), line_no - 1 + window + 1)
    seg = "\n".join(lines[lo:hi])
    if expect in seg:
        return True, f"OK {rel_path}:{line_no} → {expect}"
    actual = lines[line_no - 1].strip()[:60]
    return False, f"漂移 {rel_path}:{line_no} 期望含 `{expect}`，实际: {actual}"




def scan_all_notes():
    """--all: 自动提取 notes/*.md 里的 `文件:行号` 引用并验证（basename 解析）。"""
    import glob
    # build basename -> [paths]
    index = {}
    for root, dirs, files in os.walk(TP):
        if ".git" in root:
            continue
        for fn in files:
            p = os.path.join(root, fn)
            index.setdefault(fn, []).append(p)

    ref_pat = re.compile(r'`([a-zA-Z0-9_/\-\.]+\.(?:py|h|hpp|cuh|cpp|cu|hh|hxx)):([\d\-]+(?:,[\d\-]+)*)`')
    results = []  # (status, msg)
    for f in sorted(glob.glob(os.path.join(BASE, "notes", "*.md"))):
        try:
            text = open(f, encoding="utf-8").read()
        except Exception:
            continue
        for m in ref_pat.finditer(text):
            ref, lns = m.group(1), m.group(2)
            base = os.path.basename(ref)
            cands = index.get(base, [])
            if not cands:
                results.append(("WARN", f"{os.path.basename(f)}: {ref} 无匹配文件"))
                continue
            # 就近解析：若 ref 带目录前缀且有候选路径以其结尾，只考虑这些候选；
            # 否则（仅 basename）逐个候选尝试「行号在范围内」即可。
            prefixed = [c for c in cands if c.replace("\\", "/").endswith(ref.replace("\\", "/"))]
            first = int(re.split(r"[,-]", lns)[0])

            def in_range(path):
                return first <= len(open(path, encoding="utf-8", errors="ignore")
                                     .read().split("\n"))

            if prefixed:
                if not any(in_range(c) for c in prefixed):
                    results.append(("FAIL", f"{os.path.basename(f)}: {ref}:{lns} 行号超范围"))
            elif any(in_range(c) for c in cands):
                pass  # basename 能在某个同名文件里对上，视为可解析
            else:
                results.append(("WARN", f"{os.path.basename(f)}: {ref}:{lns} 同名文件存在但行号均超范围（可能跨仓库同名）"))
    return results


def main():
    if "--all" in sys.argv:
        res = scan_all_notes()
        fails = [r for r in res if r[0] == "FAIL"]
        warns = [r for r in res if r[0] == "WARN"]
        print(f"全量扫描：FAIL {len(fails)} / WARN {len(warns)} / 总 {len(res)}\n")
        for s, m in fails[:30]: print("  ❌ " + m)
        for s, m in warns[:30]: print("  ⚠️  " + m)
        print(f"\n{'全部通过' if not fails else f'{len(fails)} 处行号超范围'}")
        return 0 if not fails else 1
    # 默认模式：精选清单
    fails = 0
    print(f"检查 {len(CHECKS)} 处核心引用（window=±6 行）\n")
    for rel, ln, exp in CHECKS:
        ok, msg = check_one(rel, ln, exp)
        print(("  ✅ " if ok else "  ❌ ") + msg)
        if not ok:
            fails += 1
    print(f"\n{'全部通过' if fails == 0 else f'{fails} 处漂移'}（{len(CHECKS)-fails}/{len(CHECKS)}）")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

