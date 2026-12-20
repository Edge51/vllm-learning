window.MAP_DATA = {
 "vllm": {
  "name": "vLLM + Ascend NPU",
  "nodes": [
   {
    "id": "model_input_ids",
    "label": "input_ids",
    "sub": "[n] int32",
    "kind": "io",
    "col": 0,
    "row": 0,
    "sp": 1
   },
   {
    "id": "model_embed",
    "label": "embed_tokens",
    "sub": "vocab→[n,5120]",
    "kind": "ops",
    "col": 0,
    "row": 1,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1185,1478",
    "sp": 1
   },
   {
    "id": "model_eg_mask",
    "label": "engram dead_mask",
    "sub": "sentinel 屏蔽+padding",
    "kind": "ops",
    "col": 1,
    "row": 1,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1550-1557"
   },
   {
    "id": "model_hc_expand",
    "label": "hc_expand",
    "sub": "[n,1,5120]→[n,3,5120]",
    "kind": "ops",
    "col": 0,
    "row": 2,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1985-1987",
    "sp": 1
   },
   {
    "id": "model_eg_req",
    "label": "engram req 索引",
    "sub": "triton _engram_req_index_kernel",
    "kind": "ops",
    "col": 1,
    "row": 2,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/engram/hash_state.py:111-113"
   },
   {
    "id": "model_pre_mix",
    "label": "pre_mix 初始化",
    "sub": "zeros; [:,0]=1.0",
    "kind": "ops",
    "col": 0,
    "row": 3,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1986-1987",
    "sp": 1
   },
   {
    "id": "model_eg_hash",
    "label": "engram hash ids",
    "sub": "triton _hash_ids_kernel",
    "kind": "ops",
    "col": 1,
    "row": 3,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/engram/hash_state.py:121-123"
   },
   {
    "id": "model_eg_gather",
    "label": "hash EDP all_gather",
    "sub": "dp 组 gather 哈希行",
    "kind": "comm",
    "col": 1,
    "row": 4,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/engram/parallel.py:61-76"
   },
   {
    "id": "model_eg_lookup",
    "label": "engram lookup",
    "sub": "gather+dequant int8",
    "kind": "ops",
    "col": 1,
    "row": 5,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/engram/embedding.py:601-626; vllm-ascend/vllm_ascend/ops/triton/engram_lookup.py:62"
   },
   {
    "id": "model_eg_wkv",
    "label": "engram wkv",
    "sub": "[n,(3+1)*5120] Linear",
    "kind": "gemm",
    "col": 1,
    "row": 6,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/engram/layer.py:28-46",
    "wt": "engram.wkv"
   },
   {
    "id": "model_eg_gate",
    "label": "fused_engram_gate",
    "sub": "triton q·k 门控注入",
    "kind": "act",
    "col": 1,
    "row": 7,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/engram/layer.py:50; vllm-ascend/vllm_ascend/ops/triton/engram_gate.py:51"
   },
   {
    "id": "model_eg_inject",
    "label": "Engram 注入",
    "sub": "hidden[:n]+=gated 行",
    "kind": "add",
    "col": 1,
    "row": 8,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:2038-2043"
   },
   {
    "id": "lp_hcpre",
    "label": "npu_hc_pre_v3",
    "sub": "attn mix→x/post/comb/pre",
    "kind": "ops",
    "col": 0,
    "row": 9,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1072-1083",
    "sp": 1
   },
   {
    "id": "lp_attn_norm",
    "label": "attn RMSNorm",
    "sub": "npu_rms_norm [n,5120]",
    "kind": "norm",
    "col": 0,
    "row": 10,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1124; vllm-ascend/vllm_ascend/ops/layernorm.py:108",
    "sp": 1
   },
   {
    "id": "lp_wqa_q",
    "label": "cv_wq_a.quantize",
    "sub": "npu_dynamic_mx_quant FP8",
    "kind": "quant",
    "col": 0,
    "row": 11,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:572; vllm-ascend/vllm_ascend/ops/cv_linear.py:122-128",
    "sp": 1
   },
   {
    "id": "lp_sp_gather",
    "label": "sp_all_gather",
    "sub": "仅 SP 模式",
    "kind": "comm",
    "col": 1,
    "row": 11,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1126"
   },
   {
    "id": "lp_wkv_q",
    "label": "cv_wkv.quantize",
    "sub": "npu_dynamic_mx_quant",
    "kind": "quant",
    "col": 2,
    "row": 11,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:580"
   },
   {
    "id": "lp_wqa_mm",
    "label": "cv_wq_a.matmul",
    "sub": "npu_quant_matmul→[n,1536]",
    "kind": "gemm",
    "col": 0,
    "row": 12,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:582; vllm-ascend/vllm_ascend/ops/cv_linear.py:154",
    "wt": "attn.wq_a",
    "sp": 1
   },
   {
    "id": "lp_wkv_mm",
    "label": "cv_wkv.matmul",
    "sub": "npu_quant_matmul→[n,128]",
    "kind": "gemm",
    "col": 2,
    "row": 12,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:590",
    "wt": "attn.wkv"
   },
   {
    "id": "lp_qnorm",
    "label": "q_norm",
    "sub": "npu_rms_norm 1536",
    "kind": "norm",
    "col": 0,
    "row": 13,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:592",
    "sp": 1
   },
   {
    "id": "lp_kvnorm",
    "label": "kv_norm",
    "sub": "npu_rms_norm 128",
    "kind": "norm",
    "col": 2,
    "row": 13,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:602"
   },
   {
    "id": "lp_wqb_q",
    "label": "cv_wq_b.quantize",
    "sub": "npu_dynamic_mx_quant",
    "kind": "quant",
    "col": 0,
    "row": 14,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:593",
    "sp": 1
   },
   {
    "id": "lp_idxq",
    "label": "indexer.wq_b",
    "sub": "qr→[n,32,64]",
    "kind": "gemm",
    "col": 1,
    "row": 14,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:211,76-83",
    "wt": "indexer.wq_b"
   },
   {
    "id": "lp_kvrope",
    "label": "k RoPE",
    "sub": "inplace_partial_rotary_mul",
    "kind": "rope",
    "col": 2,
    "row": 14,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:603"
   },
   {
    "id": "lp_wqb_mm",
    "label": "cv_wq_b.matmul",
    "sub": "npu_quant_matmul→[n,32,128]",
    "kind": "gemm",
    "col": 0,
    "row": 15,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:606",
    "wt": "attn.wq_b",
    "sp": 1
   },
   {
    "id": "lp_swa_write",
    "label": "SWA cache 写",
    "sub": "A5: kv_compress_epilog_v2(win)",
    "kind": "cache",
    "col": 1,
    "row": 15,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:414,326-346; vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py:303-321"
   },
   {
    "id": "lp_f32",
    "label": "x.float()",
    "sub": "C2 输入转 fp32",
    "kind": "ops",
    "col": 2,
    "row": 15,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:634"
   },
   {
    "id": "lp_wproj",
    "label": "weights_proj",
    "sub": "hidden→[n,32]",
    "kind": "gemm",
    "col": 3,
    "row": 15,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:231-232",
    "wt": "weights_proj"
   },
   {
    "id": "lp_qrope",
    "label": "q RoPE",
    "sub": "inplace_partial_rotary_mul",
    "kind": "rope",
    "col": 0,
    "row": 16,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:475; vllm-ascend/vllm_ascend/device/device_op.py:217-231",
    "sp": 1
   },
   {
    "id": "lp_cwkv",
    "label": "compressor.wkv",
    "sub": "Linear [n,128] fp32",
    "kind": "gemm",
    "col": 2,
    "row": 16,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:638; vllm-ascend/vllm_ascend/models/deepseek_v41/compressor.py:23",
    "wt": "compressor.wkv"
   },
   {
    "id": "lp_iqrope",
    "label": "indexer q RoPE",
    "sub": "inplace_partial_rotary_mul",
    "kind": "rope",
    "col": 3,
    "row": 16,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:229"
   },
   {
    "id": "lp_cwg",
    "label": "compressor.wgate",
    "sub": "Linear [n,128] fp32",
    "kind": "gemm",
    "col": 2,
    "row": 17,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:639; vllm-ascend/vllm_ascend/models/deepseek_v41/compressor.py:26",
    "wt": "compressor.wgate"
   },
   {
    "id": "lp_iqquant",
    "label": "quantize_indexer_query",
    "sub": "triton int8; A5:mxfp4",
    "kind": "quant",
    "col": 3,
    "row": 17,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:234-237; vllm-ascend/vllm_ascend/ops/triton/quantize_indexer_query.py:105; vllm-ascend/vllm_ascend/ops/triton/quantize_mxfp4_indexer.py:187"
   },
   {
    "id": "ds_qli_meta",
    "label": "QLI metadata",
    "sub": "v2_metadata 元数据构建",
    "kind": "ops",
    "col": 0,
    "row": 18,
    "ev": "vllm-ascend/vllm_ascend/device/device_op.py:84; vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:333-350",
    "sp": 1
   },
   {
    "id": "lp_pool",
    "label": "compressor_from_projected",
    "sub": "triton 门控池化+ring 写",
    "kind": "softmax",
    "col": 2,
    "row": 18,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:640; vllm-ascend/vllm_ascend/models/deepseek_v41/compressor.py:57-74; vllm-ascend/vllm_ascend/ops/triton/compressor/compressor_triton.py:737"
   },
   {
    "id": "lp_prologue",
    "label": "indexer_prologue_qw",
    "sub": "融合QW+rope+quant",
    "kind": "gemm",
    "col": 3,
    "row": 18,
    "tag": "alt(Flash 形状融合路径)",
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:101-103",
    "wt": "indexer(fused Q/W)"
   },
   {
    "id": "lp_cnorm",
    "label": "pooled norm",
    "sub": "npu_rms_norm 128",
    "kind": "norm",
    "col": 2,
    "row": 19,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/compressor.py:74"
   },
   {
    "id": "lp_wk",
    "label": "indexer.wk",
    "sub": "Linear [n,64] bf16",
    "kind": "gemm",
    "col": 1,
    "row": 20,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:153,105-110",
    "wt": "indexer.wk"
   },
   {
    "id": "ds_cmp_write",
    "label": "kv_compress_epilog_v2",
    "sub": "MXFP4 压缩 cache 写",
    "kind": "cache",
    "col": 2,
    "row": 20,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py:313-321; ops-transformer/attention/kv_compress_epilog/torch_extension/kv_compress_epilog.py:170"
   },
   {
    "id": "lp_knorm",
    "label": "indexer k_norm",
    "sub": "npu_rms_norm 64",
    "kind": "norm",
    "col": 1,
    "row": 21,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:153"
   },
   {
    "id": "ds_idx_write",
    "label": "write_mxfp4_indexer_cache",
    "sub": "triton MXFP4 写",
    "kind": "cache",
    "col": 2,
    "row": 21,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py:329; vllm-ascend/vllm_ascend/ops/triton/quantize_mxfp4_indexer.py:213"
   },
   {
    "id": "lp_krope",
    "label": "indexer k RoPE",
    "sub": "inplace_partial_rotary_mul",
    "kind": "rope",
    "col": 1,
    "row": 22,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:154"
   },
   {
    "id": "ds_win",
    "label": "build_window_indices",
    "sub": "triton 窗口索引",
    "kind": "ops",
    "col": 2,
    "row": 22,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py:239; vllm-ascend/vllm_ascend/ops/triton/build_window_indices.py:45"
   },
   {
    "id": "lp_kquant",
    "label": "npu_dynamic_quant",
    "sub": "key int8 + scale",
    "kind": "quant",
    "col": 1,
    "row": 23,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:162"
   },
   {
    "id": "ds_slot",
    "label": "build_packed_slot_mapping",
    "sub": "triton A5 槽位映射",
    "kind": "ops",
    "col": 2,
    "row": 23,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py:335; vllm-ascend/vllm_ascend/ops/triton/packed_cache_slot_mapping.py:67"
   },
   {
    "id": "lp_kscatter",
    "label": "indexer K 写缓存",
    "sub": "npu_scatter_nd_update_sk",
    "kind": "cache",
    "col": 1,
    "row": 24,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:163-168; vllm-ascend/vllm_ascend/attention/dsa_v41.py:326-346"
   },
   {
    "id": "ds_qli",
    "label": "npu_quant_lightning_idx3",
    "sub": "INT8 K topk 候选块",
    "kind": "topk",
    "col": 0,
    "row": 25,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:351-367",
    "sp": 1
   },
   {
    "id": "lp_fold",
    "label": "fold_indexer_cache_rows",
    "sub": "triton 折叠缓存(A5)",
    "kind": "cache",
    "col": 1,
    "row": 25,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:159-160; vllm-ascend/vllm_ascend/ops/triton/fold_indexer_cache.py:57"
   },
   {
    "id": "ds_a5_qli",
    "label": "quant_lightning_indexer",
    "sub": "A5 MXFP4 QLI(PA_BBND)",
    "kind": "topk",
    "col": 1,
    "row": 26,
    "tag": "alt(A5 打包缓存路径)",
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py:82-103"
   },
   {
    "id": "ds_a5_qsli",
    "label": "A5 QSLI indexer",
    "sub": "quant_sparse_lightning_indexer",
    "kind": "topk",
    "col": 1,
    "row": 27,
    "tag": "alt(candidate filter 路径)",
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py:156-175"
   },
   {
    "id": "ds_prep",
    "label": "prepare_indexer_indices",
    "sub": "triton 位置 topk 展开",
    "kind": "ops",
    "col": 0,
    "row": 28,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:370-376; vllm-ascend/vllm_ascend/ops/triton/prepare_indexer_indices.py:213",
    "sp": 1
   },
   {
    "id": "ds_smla_meta",
    "label": "sparse_flash_mla_metadata",
    "sub": "CANN 元数据构建",
    "kind": "ops",
    "col": 0,
    "row": 29,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:1543-1677; ops-transformer/attention/sparse_flash_mla/torch_extension/sparse_flash_mla.py:56",
    "sp": 1
   },
   {
    "id": "ds_a5_smla",
    "label": "mixed_quant_sparse_mla",
    "sub": "A5 MXFP 混合量化 SMLA",
    "kind": "attn",
    "col": 1,
    "row": 29,
    "tag": "alt(A5 打包缓存路径)",
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py:272-293; ops-transformer/attention/mixed_quant_sparse_flash_mla/torch_extension/mixed_quant_sparse_flash_mla.py:51"
   },
   {
    "id": "ds_smla",
    "label": "npu_sparse_flash_mla",
    "sub": "decode PA_BBND; prefill TND",
    "kind": "attn",
    "col": 0,
    "row": 30,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:778-803; ops-transformer/attention/sparse_flash_mla/torch_extension/sparse_flash_mla.py:56",
    "sp": 1
   },
   {
    "id": "ds_invrope",
    "label": "逆 RoPE",
    "sub": "inplace_partial_rotary_mul",
    "kind": "rope",
    "col": 0,
    "row": 31,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:849",
    "sp": 1
   },
   {
    "id": "ds_woa",
    "label": "wo_a 分组投影",
    "sub": "npu_transpose_batchmatmul",
    "kind": "gemm",
    "col": 0,
    "row": 32,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v1.py:2272-2318",
    "wt": "wo_a",
    "sp": 1
   },
   {
    "id": "ds_woa_fp8",
    "label": "wo_a FP8 路径",
    "sub": "mx_quant+transpose_quant_bmm",
    "kind": "quant",
    "col": 1,
    "row": 32,
    "tag": "alt(FP8 attention)",
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v1.py:2274-2287"
   },
   {
    "id": "ds_wob",
    "label": "wo_b",
    "sub": "RowParallelLinear→[n,5120]",
    "kind": "gemm",
    "col": 0,
    "row": 33,
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v1.py:2412-2414; vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:496-504",
    "wt": "wo_b",
    "sp": 1
   },
   {
    "id": "ds_otp",
    "label": "OTP all_to_all",
    "sub": "oproj TP 交换",
    "kind": "comm",
    "col": 1,
    "row": 34,
    "tag": "alt(oproj_tp_enable)",
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v1.py:2394"
   },
   {
    "id": "ds_otp_rs",
    "label": "OTP reduce_scatter",
    "sub": "oproj TP RS 归约",
    "kind": "comm",
    "col": 1,
    "row": 35,
    "tag": "alt(oproj_tp_enable)",
    "ev": "vllm-ascend/vllm_ascend/attention/dsa_v1.py:2409"
   },
   {
    "id": "ds_hcpost",
    "label": "npu_hc_post",
    "sub": "attn 残差+comb",
    "kind": "add",
    "col": 0,
    "row": 36,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1085-1091,1130",
    "sp": 1
   },
   {
    "id": "ds_hcpre_ffn",
    "label": "npu_hc_pre_v3",
    "sub": "ffn mix→norm+pre_mix",
    "kind": "ops",
    "col": 0,
    "row": 37,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1133-1139",
    "sp": 1
   },
   {
    "id": "ds_ffn_norm",
    "label": "ffn RMSNorm",
    "sub": "npu_rms_norm",
    "kind": "norm",
    "col": 0,
    "row": 38,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1140",
    "sp": 1
   },
   {
    "id": "mo_gate",
    "label": "gate Linear",
    "sub": "MatMulV3→[n,384] fp32",
    "kind": "gemm",
    "col": 0,
    "row": 39,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:251-259; vllm-ascend/vllm_ascend/ops/fused_moe/gate_linear.py:99-126",
    "wt": "gate",
    "sp": 1
   },
   {
    "id": "mo_sh_gateup",
    "label": "shared gate_up_proj",
    "sub": "MergedColumnParallelLinear",
    "kind": "gemm",
    "col": 1,
    "row": 39,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:197-204; vllm-ascend/vllm_ascend/ops/fused_moe/shared_experts.py:798",
    "wt": "shared.gate_up"
   },
   {
    "id": "mo_topk",
    "label": "moe_gating_top_k_hash",
    "sub": "sqrtsoftplus+bias+topk+renorm",
    "kind": "topk",
    "col": 0,
    "row": 40,
    "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/router/fused_topk_router.py:286-306; ops-transformer/moe/moe_gating_top_k/op_host/moe_gating_top_k_def.cpp:18",
    "sp": 1
   },
   {
    "id": "mo_sh_act",
    "label": "shared npu_swiglu",
    "sub": "AscendSiluAndMul",
    "kind": "act",
    "col": 1,
    "row": 40,
    "ev": "vllm-ascend/vllm_ascend/ops/activation.py:37-39; vllm-ascend/vllm_ascend/ops/fused_moe/shared_experts.py:801-802"
   },
   {
    "id": "mo_dispatch",
    "label": "moe_distribute_dispatch_v2",
    "sub": "MC2 alltoallv 分发",
    "kind": "comm",
    "col": 0,
    "row": 41,
    "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/token_dispatcher.py:259; ops-transformer/mc2/moe_distribute_dispatch/torch_extension/moe_distribute_dispatch.py:97",
    "sp": 1
   },
   {
    "id": "mo_sh_down",
    "label": "shared down_proj",
    "sub": "RowParallelLinear",
    "kind": "gemm",
    "col": 1,
    "row": 41,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:205-213; vllm-ascend/vllm_ascend/ops/fused_moe/shared_experts.py:809",
    "wt": "shared.down"
   },
   {
    "id": "mo_topk2",
    "label": "npu_moe_gating_top_k",
    "sub": "CANN 非hash 回退",
    "kind": "topk",
    "col": 2,
    "row": 41,
    "tag": "alt",
    "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/router/fused_topk_router.py:326-338"
   },
   {
    "id": "mo_topk3",
    "label": "vllm_topk_softplus_sqrt",
    "sub": "torch 回退(CPU/fallback)",
    "kind": "topk",
    "col": 3,
    "row": 41,
    "tag": "alt",
    "ev": "vllm/vllm/model_executor/layers/fused_moe/router/fused_topk_bias_router.py:236-249"
   },
   {
    "id": "mo_initr",
    "label": "npu_moe_init_routing_v2",
    "sub": "AllGather 排序+quant",
    "kind": "ops",
    "col": 1,
    "row": 42,
    "tag": "alt(AllGather)",
    "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/token_dispatcher.py:445; vllm-ascend/vllm_ascend/device/device_op.py:369-393; ops-transformer/moe/moe_init_routing_v2/op_host/moe_init_routing_v2_def.cpp:18"
   },
   {
    "id": "mo_mega",
    "label": "mega_moe/ffn_combine",
    "sub": "FUSED_MC2 融合",
    "kind": "ops",
    "col": 2,
    "row": 42,
    "tag": "alt(FUSED_MC2)",
    "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/moe_comm_method.py:655,712; ops-transformer/mc2/mega_moe"
   },
   {
    "id": "mo_sh_red",
    "label": "shared TP 归约",
    "sub": "all_reduce / reduce_scatter",
    "kind": "comm",
    "col": 3,
    "row": 42,
    "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/fused_moe.py:444-458; vllm-ascend/vllm_ascend/ops/fused_moe/shared_experts.py:887-904"
   },
   {
    "id": "mo_permute",
    "label": "npu_moe_token_permute",
    "sub": "AlltoAllV 本地置换",
    "kind": "ops",
    "col": 1,
    "row": 43,
    "tag": "alt(AllToAllV)",
    "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/token_dispatcher.py:668,779"
   },
   {
    "id": "mo_gmm1",
    "label": "npu_grouped_matmul",
    "sub": "gate_up split_item=2",
    "kind": "gemm",
    "col": 0,
    "row": 44,
    "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/routed_experts.py:249-257",
    "wt": "experts.gate_up",
    "sp": 1
   },
   {
    "id": "mo_swiglu",
    "label": "npu_swiglu",
    "sub": "SiluAndMul(可含 clamp)",
    "kind": "act",
    "col": 0,
    "row": 45,
    "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/moe_mlp.py:115-119",
    "sp": 1
   },
   {
    "id": "mo_gmm2",
    "label": "npu_grouped_matmul",
    "sub": "down 投影",
    "kind": "gemm",
    "col": 0,
    "row": 46,
    "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/routed_experts.py:312-320",
    "wt": "experts.down",
    "sp": 1
   },
   {
    "id": "mo_combine",
    "label": "moe_distribute_combine_v2",
    "sub": "MC2 combine+topk 权重",
    "kind": "comm",
    "col": 0,
    "row": 47,
    "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/token_dispatcher.py:360-366; ops-transformer/mc2/moe_distribute_combine_v2/op_host/moe_distribute_combine_v2_def.cpp:20",
    "sp": 1
   },
   {
    "id": "mo_unperm",
    "label": "npu_moe_token_unpermute",
    "sub": "AllGather 反置换×probs",
    "kind": "ops",
    "col": 1,
    "row": 48,
    "tag": "alt(AllGather)",
    "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/token_dispatcher.py:473-477; ops-transformer/moe/moe_token_unpermute/op_host/moe_token_unpermute_def.cpp:18"
   },
   {
    "id": "mo_ar",
    "label": "TP all_reduce",
    "sub": "routed 输出归约(非SP)",
    "kind": "comm",
    "col": 0,
    "row": 49,
    "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/fused_moe.py:473-487",
    "sp": 1
   },
   {
    "id": "mo_muls",
    "label": "muls_add_triton",
    "sub": "routed·scale+shared",
    "kind": "add",
    "col": 0,
    "row": 50,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:373-381; vllm-ascend/vllm_ascend/ops/triton/mul_add.py:29",
    "sp": 1
   },
   {
    "id": "mo_hcpost",
    "label": "npu_hc_post",
    "sub": "ffn 残差+comb",
    "kind": "add",
    "col": 0,
    "row": 51,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1146",
    "sp": 1
   },
   {
    "id": "mo_out",
    "label": "层输出 hc 流",
    "sub": "[n,3,5120]→下一层",
    "kind": "io",
    "col": 0,
    "row": 52,
    "tag": "io",
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1146-1147",
    "sp": 1
   },
   {
    "id": "model_aux_mean",
    "label": "aux 层均值",
    "sub": "pre-MoE 均值→MTP(dspark)",
    "kind": "ops",
    "col": 0,
    "row": 53,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:2013",
    "sp": 1
   },
   {
    "id": "model_hc_collapse",
    "label": "hc_collapse",
    "sub": "Σ pre_mix·x (mul+sum)",
    "kind": "add",
    "col": 0,
    "row": 54,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:2066,1069-1070",
    "sp": 1
   },
   {
    "id": "dp_ctxwkv",
    "label": "context_wkv_proj",
    "sub": "MergedLinear [n,3·128]",
    "kind": "gemm",
    "col": 1,
    "row": 54,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:205-213,346",
    "wt": "context_wkv",
    "spec": 1
   },
   {
    "id": "dp_embed",
    "label": "draft embed_tokens",
    "sub": "vocab→[n,5120]",
    "kind": "ops",
    "col": 2,
    "row": 54,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:287",
    "spec": 1
   },
   {
    "id": "dp_mainproj",
    "label": "main_proj",
    "sub": "aux→[n,5120]",
    "kind": "gemm",
    "col": 3,
    "row": 54,
    "tag": "aux 汇聚分支",
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:229-241,320-321",
    "wt": "main_proj",
    "spec": 1
   },
   {
    "id": "dp_replay",
    "label": "decoder_replay_forward",
    "sub": "CUDA图 尾部重放",
    "kind": "ops",
    "col": 4,
    "row": 54,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1997-2004; vllm-ascend/vllm_ascend/models/deepseek_v41/decoder_replay_layers.py:103-125",
    "spec": 1
   },
   {
    "id": "model_final_norm",
    "label": "final RMSNorm",
    "sub": "npu_rms_norm [n,5120]",
    "kind": "norm",
    "col": 0,
    "row": 55,
    "ev": "vllm-ascend/vllm_ascend/ops/layernorm.py:108; vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:2069",
    "sp": 1
   },
   {
    "id": "dp_ctxnorm",
    "label": "ctx kv_norm",
    "sub": "npu_rms_norm 128",
    "kind": "norm",
    "col": 1,
    "row": 55,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:330",
    "spec": 1
   },
   {
    "id": "dp_expand",
    "label": "hc_expand",
    "sub": "[n,1,5120]→[n,3,5120]",
    "kind": "ops",
    "col": 2,
    "row": 55,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:298",
    "spec": 1
   },
   {
    "id": "dp_gather_replay",
    "label": "gather_replay_batch",
    "sub": "triton 回放行 gather",
    "kind": "ops",
    "col": 4,
    "row": 55,
    "tag": "alt(重放内部)",
    "ev": "vllm-ascend/vllm_ascend/ops/triton/decoder_replay.py:69",
    "spec": 1
   },
   {
    "id": "model_lm_head",
    "label": "lm_head",
    "sub": "[n,5120]→[n,V/TP]",
    "kind": "gemm",
    "col": 0,
    "row": 56,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:2318; vllm-ascend/vllm_ascend/ops/vocab_parallel_embedding.py:584-590",
    "wt": "lm_head",
    "sp": 1
   },
   {
    "id": "dp_ctxrope",
    "label": "ctx k RoPE",
    "sub": "rotary_emb(cos,sin)",
    "kind": "rope",
    "col": 1,
    "row": 56,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:332",
    "spec": 1
   },
   {
    "id": "dp_layers",
    "label": "3×DSpark层",
    "sub": "复用 dsa_v41 链(无压缩)",
    "kind": "ops",
    "col": 2,
    "row": 56,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:302-310; vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:109-147",
    "spec": 1
   },
   {
    "id": "dp_hchead",
    "label": "hc_head(MTP)",
    "sub": "rsqrt+linear+sigmoid",
    "kind": "act",
    "col": 4,
    "row": 56,
    "tag": "alt(V4 MTP;dspark 草稿不调用)",
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:364-371",
    "spec": 1
   },
   {
    "id": "model_logits_gather",
    "label": "logits TP 归并",
    "sub": "all_gather / lmheadTP",
    "kind": "comm",
    "col": 0,
    "row": 57,
    "ev": "vllm-ascend/vllm_ascend/ops/vocab_parallel_embedding.py:625-641",
    "sp": 1
   },
   {
    "id": "dp_ctxcat",
    "label": "k_nope+k_pe",
    "sub": "concat+contiguous",
    "kind": "ops",
    "col": 1,
    "row": 57,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:333",
    "spec": 1
   },
   {
    "id": "dp_collapse",
    "label": "hc_collapse",
    "sub": "Σ pre_mix·x",
    "kind": "add",
    "col": 2,
    "row": 57,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:312",
    "spec": 1
   },
   {
    "id": "dp_ctxstore",
    "label": "ctx SWA 写",
    "sub": "scatter/epilog_v2(win)",
    "kind": "cache",
    "col": 1,
    "row": 58,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:261-284",
    "spec": 1
   },
   {
    "id": "dp_norm",
    "label": "draft RMSNorm",
    "sub": "npu_rms_norm",
    "kind": "norm",
    "col": 2,
    "row": 58,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:385",
    "spec": 1
   },
   {
    "id": "model_sp_mask",
    "label": "sampling_mask",
    "sub": "triton 打包 mask",
    "kind": "ops",
    "col": 1,
    "row": 59,
    "ev": "vllm-ascend/vllm_ascend/ops/triton/sample/sampling_mask.py:69",
    "tag": "采样（图外）"
   },
   {
    "id": "dp_lmhead",
    "label": "draft lm_head",
    "sub": "ParallelLMHead→logits",
    "kind": "gemm",
    "col": 2,
    "row": 59,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:415-419,379-385",
    "wt": "draft lm_head",
    "spec": 1
   },
   {
    "id": "model_sp_cat",
    "label": "categorical_sample",
    "sub": "triton 分类采样",
    "kind": "ops",
    "col": 1,
    "row": 60,
    "ev": "vllm-ascend/vllm_ascend/ops/triton/sample/categorical_sample.py:309",
    "tag": "采样（图外）"
   },
   {
    "id": "dp_markov_emb",
    "label": "markov embed",
    "sub": "Embedding [n,rank]",
    "kind": "ops",
    "col": 2,
    "row": 60,
    "ev": "vllm/vllm/model_executor/models/qwen3_dspark.py:84-86; vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:373-374",
    "spec": 1
   },
   {
    "id": "model_sp_logprob",
    "label": "fill_logprob_token_ids",
    "sub": "triton logprob 回填",
    "kind": "ops",
    "col": 1,
    "row": 61,
    "ev": "vllm-ascend/vllm_ascend/ops/triton/sample/fill_logprob_token_idx.py:66",
    "tag": "采样（图外）"
   },
   {
    "id": "dp_markov_bias",
    "label": "markov_w2 bias",
    "sub": "ParallelLMHead logits",
    "kind": "gemm",
    "col": 2,
    "row": 61,
    "ev": "vllm/vllm/model_executor/models/qwen3_dspark.py:88-94; vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:376-377",
    "wt": "markov_w2",
    "spec": 1
   },
   {
    "id": "dp_conf_cat",
    "label": "cat(hidden,markov)",
    "sub": "concat fp32",
    "kind": "ops",
    "col": 2,
    "row": 62,
    "ev": "vllm/vllm/model_executor/models/qwen3_dspark.py:186-190",
    "spec": 1
   },
   {
    "id": "dp_conf_proj",
    "label": "confidence proj",
    "sub": "Linear→[n,1]",
    "kind": "gemm",
    "col": 2,
    "row": 63,
    "ev": "vllm/vllm/model_executor/models/qwen3_dspark.py:177-190",
    "wt": "confidence",
    "spec": 1
   },
   {
    "id": "dp_conf_sig",
    "label": "sigmoid",
    "sub": "接受概率",
    "kind": "act",
    "col": 2,
    "row": 64,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:495-497",
    "spec": 1
   },
   {
    "id": "model_logits",
    "label": "logits",
    "sub": "[n,129280] fp32",
    "kind": "io",
    "col": 0,
    "row": 65,
    "tag": "io",
    "sp": 1,
    "out": 1
   }
  ],
  "edges": [
   {
    "from": "model_input_ids",
    "to": "model_embed",
    "tone": "default"
   },
   {
    "from": "model_embed",
    "to": "model_hc_expand",
    "tone": "default"
   },
   {
    "from": "model_hc_expand",
    "to": "model_pre_mix",
    "tone": "default"
   },
   {
    "from": "model_aux_mean",
    "to": "model_hc_collapse",
    "tone": "default"
   },
   {
    "from": "model_hc_collapse",
    "to": "model_final_norm",
    "tone": "default"
   },
   {
    "from": "model_final_norm",
    "to": "model_lm_head",
    "tone": "default",
    "label": "hidden_states [n,5120]"
   },
   {
    "from": "model_lm_head",
    "to": "model_logits_gather",
    "tone": "default"
   },
   {
    "from": "model_logits_gather",
    "to": "model_logits",
    "tone": "default"
   },
   {
    "from": "model_eg_mask",
    "to": "model_eg_req",
    "tone": "default"
   },
   {
    "from": "model_eg_req",
    "to": "model_eg_hash",
    "tone": "default"
   },
   {
    "from": "model_eg_hash",
    "to": "model_eg_gather",
    "tone": "default"
   },
   {
    "from": "model_eg_gather",
    "to": "model_eg_lookup",
    "tone": "default"
   },
   {
    "from": "model_eg_lookup",
    "to": "model_eg_wkv",
    "tone": "default"
   },
   {
    "from": "model_eg_wkv",
    "to": "model_eg_gate",
    "tone": "default"
   },
   {
    "from": "model_eg_gate",
    "to": "model_eg_inject",
    "tone": "default"
   },
   {
    "from": "model_sp_mask",
    "to": "model_sp_cat",
    "tone": "default"
   },
   {
    "from": "model_sp_cat",
    "to": "model_sp_logprob",
    "tone": "default"
   },
   {
    "from": "model_logits",
    "to": "model_sp_mask",
    "tone": "special"
   },
   {
    "from": "lp_hcpre",
    "to": "lp_attn_norm",
    "tone": "default"
   },
   {
    "from": "lp_attn_norm",
    "to": "lp_sp_gather",
    "tone": "default"
   },
   {
    "from": "lp_wqa_q",
    "to": "lp_wqa_mm",
    "tone": "default"
   },
   {
    "from": "lp_wqa_mm",
    "to": "lp_qnorm",
    "tone": "default"
   },
   {
    "from": "lp_qnorm",
    "to": "lp_wqb_q",
    "tone": "default"
   },
   {
    "from": "lp_wqb_q",
    "to": "lp_wqb_mm",
    "tone": "default"
   },
   {
    "from": "lp_wqb_mm",
    "to": "lp_qrope",
    "tone": "default"
   },
   {
    "from": "lp_wkv_q",
    "to": "lp_wkv_mm",
    "tone": "default"
   },
   {
    "from": "lp_wkv_mm",
    "to": "lp_kvnorm",
    "tone": "default"
   },
   {
    "from": "lp_kvnorm",
    "to": "lp_kvrope",
    "tone": "default"
   },
   {
    "from": "lp_kvrope",
    "to": "lp_swa_write",
    "tone": "default"
   },
   {
    "from": "lp_f32",
    "to": "lp_cwkv",
    "tone": "default"
   },
   {
    "from": "lp_cwkv",
    "to": "lp_cwg",
    "tone": "default"
   },
   {
    "from": "lp_cwg",
    "to": "lp_pool",
    "tone": "default"
   },
   {
    "from": "lp_pool",
    "to": "lp_cnorm",
    "tone": "default"
   },
   {
    "from": "lp_wk",
    "to": "lp_knorm",
    "tone": "default"
   },
   {
    "from": "lp_knorm",
    "to": "lp_krope",
    "tone": "default"
   },
   {
    "from": "lp_krope",
    "to": "lp_kquant",
    "tone": "default"
   },
   {
    "from": "lp_kquant",
    "to": "lp_kscatter",
    "tone": "default"
   },
   {
    "from": "lp_kscatter",
    "to": "lp_fold",
    "tone": "default"
   },
   {
    "from": "lp_idxq",
    "to": "lp_wproj",
    "tone": "default"
   },
   {
    "from": "lp_wproj",
    "to": "lp_iqrope",
    "tone": "default"
   },
   {
    "from": "lp_iqrope",
    "to": "lp_iqquant",
    "tone": "default"
   },
   {
    "from": "lp_attn_norm",
    "to": "lp_wqa_q",
    "tone": "default"
   },
   {
    "from": "lp_attn_norm",
    "to": "lp_wkv_q",
    "tone": "kv"
   },
   {
    "from": "lp_qnorm",
    "to": "lp_idxq",
    "tone": "special"
   },
   {
    "from": "lp_attn_norm",
    "to": "lp_wproj",
    "tone": "special"
   },
   {
    "from": "lp_cwkv",
    "to": "lp_pool",
    "tone": "kv"
   },
   {
    "from": "lp_cnorm",
    "to": "lp_wk",
    "tone": "kv"
   },
   {
    "from": "ds_qli_meta",
    "to": "ds_qli",
    "tone": "default"
   },
   {
    "from": "ds_qli",
    "to": "ds_prep",
    "tone": "default"
   },
   {
    "from": "ds_cmp_write",
    "to": "ds_idx_write",
    "tone": "default"
   },
   {
    "from": "ds_idx_write",
    "to": "ds_win",
    "tone": "default"
   },
   {
    "from": "ds_win",
    "to": "ds_slot",
    "tone": "default"
   },
   {
    "from": "ds_smla_meta",
    "to": "ds_smla",
    "tone": "default"
   },
   {
    "from": "ds_invrope",
    "to": "ds_woa",
    "tone": "default"
   },
   {
    "from": "ds_woa",
    "to": "ds_wob",
    "tone": "default"
   },
   {
    "from": "ds_hcpost",
    "to": "ds_hcpre_ffn",
    "tone": "default"
   },
   {
    "from": "ds_hcpre_ffn",
    "to": "ds_ffn_norm",
    "tone": "default"
   },
   {
    "from": "lp_iqquant",
    "to": "ds_qli",
    "tone": "kv"
   },
   {
    "from": "lp_kscatter",
    "to": "ds_qli",
    "tone": "kv"
   },
   {
    "from": "ds_prep",
    "to": "ds_smla",
    "tone": "kv"
   },
   {
    "from": "lp_swa_write",
    "to": "ds_smla",
    "tone": "kv"
   },
   {
    "from": "ds_cmp_write",
    "to": "ds_smla",
    "tone": "kv"
   },
   {
    "from": "ds_win",
    "to": "ds_smla",
    "tone": "kv"
   },
   {
    "from": "ds_smla",
    "to": "ds_invrope",
    "tone": "default"
   },
   {
    "from": "ds_wob",
    "to": "ds_hcpost",
    "tone": "default"
   },
   {
    "from": "mo_gate",
    "to": "mo_topk",
    "tone": "default"
   },
   {
    "from": "mo_gmm1",
    "to": "mo_swiglu",
    "tone": "default"
   },
   {
    "from": "mo_swiglu",
    "to": "mo_gmm2",
    "tone": "default"
   },
   {
    "from": "mo_combine",
    "to": "mo_ar",
    "tone": "default"
   },
   {
    "from": "mo_sh_gateup",
    "to": "mo_sh_act",
    "tone": "default"
   },
   {
    "from": "mo_sh_act",
    "to": "mo_sh_down",
    "tone": "default"
   },
   {
    "from": "mo_sh_down",
    "to": "mo_sh_red",
    "tone": "default"
   },
   {
    "from": "mo_muls",
    "to": "mo_hcpost",
    "tone": "default"
   },
   {
    "from": "mo_hcpost",
    "to": "mo_out",
    "tone": "default"
   },
   {
    "from": "ds_ffn_norm",
    "to": "mo_gate",
    "tone": "default"
   },
   {
    "from": "mo_topk",
    "to": "mo_dispatch",
    "tone": "expert"
   },
   {
    "from": "mo_dispatch",
    "to": "mo_gmm1",
    "tone": "expert"
   },
   {
    "from": "mo_gmm2",
    "to": "mo_combine",
    "tone": "expert"
   },
   {
    "from": "ds_ffn_norm",
    "to": "mo_sh_gateup",
    "tone": "shared"
   },
   {
    "from": "mo_ar",
    "to": "mo_muls",
    "tone": "default"
   },
   {
    "from": "mo_sh_red",
    "to": "mo_muls",
    "tone": "shared"
   },
   {
    "from": "dp_ctxwkv",
    "to": "dp_ctxnorm",
    "tone": "default"
   },
   {
    "from": "dp_ctxnorm",
    "to": "dp_ctxrope",
    "tone": "default"
   },
   {
    "from": "dp_ctxrope",
    "to": "dp_ctxcat",
    "tone": "default"
   },
   {
    "from": "dp_ctxcat",
    "to": "dp_ctxstore",
    "tone": "default"
   },
   {
    "from": "dp_embed",
    "to": "dp_expand",
    "tone": "default"
   },
   {
    "from": "dp_expand",
    "to": "dp_layers",
    "tone": "default"
   },
   {
    "from": "dp_layers",
    "to": "dp_collapse",
    "tone": "default"
   },
   {
    "from": "dp_collapse",
    "to": "dp_norm",
    "tone": "default"
   },
   {
    "from": "dp_norm",
    "to": "dp_lmhead",
    "tone": "default"
   },
   {
    "from": "dp_markov_emb",
    "to": "dp_markov_bias",
    "tone": "default"
   },
   {
    "from": "dp_markov_bias",
    "to": "dp_conf_cat",
    "tone": "default"
   },
   {
    "from": "dp_conf_cat",
    "to": "dp_conf_proj",
    "tone": "default"
   },
   {
    "from": "dp_conf_proj",
    "to": "dp_conf_sig",
    "tone": "default"
   },
   {
    "from": "model_aux_mean",
    "to": "dp_mainproj",
    "tone": "special"
   },
   {
    "from": "dp_mainproj",
    "to": "dp_layers",
    "tone": "special"
   },
   {
    "from": "dp_layers",
    "to": "dp_conf_cat",
    "tone": "special"
   },
   {
    "from": "dp_markov_emb",
    "to": "dp_conf_cat",
    "tone": "special"
   },
   {
    "from": "model_pre_mix",
    "to": "lp_hcpre",
    "tone": "default"
   },
   {
    "from": "model_hc_expand",
    "to": "lp_hcpre",
    "tone": "default"
   },
   {
    "from": "model_eg_inject",
    "to": "lp_hcpre",
    "tone": "default"
   },
   {
    "from": "mo_out",
    "to": "model_aux_mean",
    "tone": "default"
   },
   {
    "from": "lp_qrope",
    "to": "ds_smla",
    "tone": "default"
   },
   {
    "from": "ds_prep",
    "to": "ds_smla_meta",
    "tone": "default"
   },
   {
    "from": "lp_cnorm",
    "to": "ds_cmp_write",
    "tone": "default"
   },
   {
    "from": "lp_kvrope",
    "to": "lp_f32",
    "tone": "default"
   },
   {
    "from": "lp_iqquant",
    "to": "lp_prologue",
    "tone": "default"
   },
   {
    "from": "lp_prologue",
    "to": "ds_qli",
    "tone": "default"
   },
   {
    "from": "lp_iqquant",
    "to": "ds_qli_meta",
    "tone": "default"
   },
   {
    "from": "ds_qli",
    "to": "ds_a5_qli",
    "tone": "default"
   },
   {
    "from": "ds_a5_qli",
    "to": "ds_a5_qsli",
    "tone": "default"
   },
   {
    "from": "ds_a5_qsli",
    "to": "ds_prep",
    "tone": "default"
   },
   {
    "from": "ds_prep",
    "to": "ds_a5_smla",
    "tone": "default"
   },
   {
    "from": "ds_a5_smla",
    "to": "ds_invrope",
    "tone": "default"
   },
   {
    "from": "ds_invrope",
    "to": "ds_woa_fp8",
    "tone": "default"
   },
   {
    "from": "ds_woa_fp8",
    "to": "ds_wob",
    "tone": "default"
   },
   {
    "from": "ds_wob",
    "to": "ds_otp",
    "tone": "default"
   },
   {
    "from": "ds_otp",
    "to": "ds_otp_rs",
    "tone": "default"
   },
   {
    "from": "ds_otp_rs",
    "to": "ds_hcpost",
    "tone": "default"
   },
   {
    "from": "mo_topk",
    "to": "mo_topk2",
    "tone": "default"
   },
   {
    "from": "mo_topk",
    "to": "mo_topk3",
    "tone": "default"
   },
   {
    "from": "mo_dispatch",
    "to": "mo_initr",
    "tone": "default"
   },
   {
    "from": "mo_initr",
    "to": "mo_permute",
    "tone": "default"
   },
   {
    "from": "mo_permute",
    "to": "mo_gmm1",
    "tone": "default"
   },
   {
    "from": "mo_dispatch",
    "to": "mo_mega",
    "tone": "default"
   },
   {
    "from": "mo_mega",
    "to": "mo_combine",
    "tone": "default"
   },
   {
    "from": "mo_combine",
    "to": "mo_unperm",
    "tone": "default"
   },
   {
    "from": "mo_unperm",
    "to": "mo_ar",
    "tone": "default"
   },
   {
    "from": "model_input_ids",
    "to": "model_eg_mask",
    "tone": "default"
   },
   {
    "from": "model_aux_mean",
    "to": "dp_ctxwkv",
    "tone": "default"
   },
   {
    "from": "model_aux_mean",
    "to": "dp_embed",
    "tone": "default"
   },
   {
    "from": "dp_lmhead",
    "to": "dp_markov_emb",
    "tone": "default"
   },
   {
    "from": "model_aux_mean",
    "to": "dp_replay",
    "tone": "default"
   },
   {
    "from": "dp_replay",
    "to": "dp_gather_replay",
    "tone": "default"
   },
   {
    "from": "dp_gather_replay",
    "to": "dp_hchead",
    "tone": "default"
   },
   {
    "from": "dp_hchead",
    "to": "dp_lmhead",
    "tone": "default"
   }
  ],
  "back": [],
  "loop": {
   "from": "mo_out",
   "to": "lp_hcpre",
   "label": "×40"
  },
  "lanes": 5,
  "rows": 66
 },
 "sglang": {
  "name": "SGLang",
  "nodes": [
   {
    "id": "m1",
    "label": "input_ids",
    "sub": "decode 步 token ids [n]",
    "kind": "io",
    "col": 0,
    "row": 0,
    "tag": "io",
    "sp": 1
   },
   {
    "id": "m2",
    "label": "embed_tokens",
    "sub": "VocabParallelEmbedding 查表 [n,5120]",
    "kind": "gemm",
    "col": 0,
    "row": 1,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:4061,4823",
    "wt": "embed_tokens",
    "sp": 1
   },
   {
    "id": "m3",
    "label": "hc_broadcast",
    "sub": "[n,5120]→[n,24,5120] hc_mult=24",
    "kind": "ops",
    "col": 0,
    "row": 2,
    "ev": "third_party/sglang/python/sglang/kernels/ops/layernorm/mhc.py:1867, third_party/sglang/python/sglang/srt/models/deepseek_v4.py:4828",
    "sp": 1
   },
   {
    "id": "m4",
    "label": "engram_hasher",
    "sub": "n-gram hash ids [n,cols]（启用时）",
    "kind": "ops",
    "col": 0,
    "row": 3,
    "tag": "engram",
    "ev": "third_party/sglang/python/sglang/srt/layers/engram.py:280,367; third_party/sglang/python/sglang/srt/models/deepseek_v4.py:4359",
    "sp": 1
   },
   {
    "id": "r1",
    "label": "fused_q_norm_rope",
    "sub": "draft Q norm+RoPE（无 q_head_norm）",
    "kind": "rope",
    "col": 1,
    "row": 3,
    "tag": "dspark",
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_dspark.py:14; third_party/sglang/python/sglang/srt/models/deepseek_v4.py:1868"
   },
   {
    "id": "m5",
    "label": "engram.embed_rows+wkv",
    "sub": "Engram 查表→wkv 投影（侧流提前）",
    "kind": "gemm",
    "col": 0,
    "row": 4,
    "tag": "engram",
    "ev": "third_party/sglang/python/sglang/srt/layers/engram.py:2018,2044; third_party/sglang/python/sglang/srt/models/deepseek_v4.py:4313-4327",
    "wt": "engram.wkv",
    "sp": 1
   },
   {
    "id": "r2",
    "label": "draft_query_rope",
    "sub": "draft_rope_ 逆序（DSpark draft）",
    "kind": "rope",
    "col": 1,
    "row": 4,
    "tag": "dspark",
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_dspark.py:192,310"
   },
   {
    "id": "m6",
    "label": "dp_gather_replicate",
    "sub": "input_ids_global DP-attn 复制",
    "kind": "comm",
    "col": 0,
    "row": 5,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:4847",
    "sp": 1
   },
   {
    "id": "r3",
    "label": "CommitKvProj",
    "sub": "draft KV 提交投影",
    "kind": "gemm",
    "col": 1,
    "row": 5,
    "tag": "dspark",
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_dspark.py:20",
    "wt": "draft kv proj"
   },
   {
    "id": "a1",
    "label": "attn_boundary.prepare",
    "sub": "残差读+流 fork（V4.1 pre_from_prev）",
    "kind": "ops",
    "col": 0,
    "row": 6,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:3894; third_party/sglang/python/sglang/srt/models/deepseek_v4_boundary.py:206",
    "sp": 1
   },
   {
    "id": "r4",
    "label": "DSparkAttention.forward",
    "sub": "compress_ratio=0 注意力（target verify）",
    "kind": "attn",
    "col": 1,
    "row": 6,
    "tag": "dspark",
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_dspark.py:214,296"
   },
   {
    "id": "a2",
    "label": "mhc.combine(attn_hc)",
    "sub": "预mix+norm+量化 [n,24,5120]→[n,5120]",
    "kind": "norm",
    "col": 0,
    "row": 7,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_mhc.py:528; third_party/sglang/python/sglang/srt/models/deepseek_v4_boundary.py:239",
    "sp": 1
   },
   {
    "id": "a4",
    "label": "wqkv_a（或 wq_a/wkv_a）",
    "sub": "fused [n,5120]→[n,1280+512]",
    "kind": "gemm",
    "col": 0,
    "row": 8,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:2354",
    "wt": "wqkv_a",
    "sp": 1
   },
   {
    "id": "a3",
    "label": "mix_stats",
    "sub": "hc 系数统计（stats 侧流）",
    "kind": "ops",
    "col": 1,
    "row": 8,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_mhc.py:376,734"
   },
   {
    "id": "a5",
    "label": "q_norm+fp8量化",
    "sub": "_fused_rmsnorm_fp8_quant/mxfp8",
    "kind": "norm",
    "col": 0,
    "row": 9,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:2419; third_party/sglang/python/sglang/srt/models/deepseek_v4.py:611",
    "sp": 1
   },
   {
    "id": "b1",
    "label": "wkv（或 wqkv_a KV 半）",
    "sub": "[n,5120]→[n,512] kv 隐状态",
    "kind": "gemm",
    "col": 1,
    "row": 9,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:2434",
    "wt": "wkv"
   },
   {
    "id": "e1",
    "label": "indexer.wq_b",
    "sub": "[n,1280]→[n,64,128]",
    "kind": "gemm",
    "col": 2,
    "row": 9,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py:255; third_party/sglang/python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py:174",
    "wt": "indexer.wq_b"
   },
   {
    "id": "a6",
    "label": "wq_b",
    "sub": "[n,1280]→[n,h,192]",
    "kind": "gemm",
    "col": 0,
    "row": 10,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:2429",
    "wt": "wq_b",
    "sp": 1
   },
   {
    "id": "b2",
    "label": "kv_norm+RoPE",
    "sub": "融合进 fused_qk_norm_rope_swa_store",
    "kind": "rope",
    "col": 1,
    "row": 10,
    "ev": "third_party/sglang/python/sglang/kernels/ops/attention/fused_qk_norm_rope_store.py:78"
   },
   {
    "id": "e2",
    "label": "index_q_rope_pack_weights",
    "sub": "fp4 Q+RoPE+hadamard+head 权重",
    "kind": "rope",
    "col": 2,
    "row": 10,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py:175; third_party/sglang/python/sglang/kernels/ops/attention/dsv4/norm_rope.py:263"
   },
   {
    "id": "a7",
    "label": "fused_qk_norm_rope_store",
    "sub": "Q norm+RoPE+pack 融合写",
    "kind": "rope",
    "col": 0,
    "row": 11,
    "ev": "third_party/sglang/python/sglang/kernels/ops/attention/fused_qk_norm_rope_store.py:450; third_party/sglang/python/sglang/srt/models/deepseek_v4.py:2500",
    "sp": 1
   },
   {
    "id": "b3",
    "label": "_fp8_2buff_store",
    "sub": "fp8 nope+rope 双缓冲写 unified kv",
    "kind": "cache",
    "col": 1,
    "row": 11,
    "ev": "third_party/sglang/python/sglang/kernels/ops/attention/fused_qk_norm_rope_store.py:328"
   },
   {
    "id": "e3",
    "label": "head_weights_proj",
    "sub": "[n,5120]→[n,H]（tiny_gemm 小行数）",
    "kind": "gemm",
    "col": 2,
    "row": 11,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py:308,263",
    "wt": "head_weights"
   },
   {
    "id": "g1",
    "label": "dequantize_k_cache_paged",
    "sub": "dequantize_k_cache_paged_dsv4 展平工作区",
    "kind": "ops",
    "col": 3,
    "row": 11,
    "tag": "prefill",
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:4874; third_party/sglang/python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py:33"
   },
   {
    "id": "t1",
    "label": "fused_k_norm_rope_flashmla",
    "sub": "unified 外 KV norm+RoPE 直写",
    "kind": "cache",
    "col": 4,
    "row": 11,
    "ev": "third_party/sglang/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py:2444"
   },
   {
    "id": "u1",
    "label": "cp_materialize_global",
    "sub": "cp_materialize_global_token_order",
    "kind": "comm",
    "col": 5,
    "row": 11,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/compressor.py:156"
   },
   {
    "id": "b4",
    "label": "store_swa_into_unified",
    "sub": "bf16 SWA ring 写（非fp8分支）",
    "kind": "cache",
    "col": 1,
    "row": 12,
    "ev": "third_party/sglang/python/sglang/kernels/ops/kvcache/dsv4_unified_kv_store.py:50"
   },
   {
    "id": "d1",
    "label": "wkv_gate（fused 2D）",
    "sub": "ratio-2 [n,5120]→[n,2·512] fp32",
    "kind": "gemm",
    "col": 2,
    "row": 12,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py:194,196",
    "wt": "wkv_gate"
   },
   {
    "id": "t2",
    "label": "fused_norm_rope_inplace",
    "sub": "bf16 kv 中间态（CP prefill）",
    "kind": "ops",
    "col": 4,
    "row": 12,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:1952"
   },
   {
    "id": "b5",
    "label": "fused_store_cache",
    "sub": "flashmla 布局写 SWA K（radix）",
    "kind": "cache",
    "col": 1,
    "row": 13,
    "ev": "third_party/sglang/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py:2411"
   },
   {
    "id": "d2",
    "label": "c2_decode_pool",
    "sub": "ratio-2 成对池化 ring 缓冲",
    "kind": "ops",
    "col": 2,
    "row": 13,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:3930"
   },
   {
    "id": "t3",
    "label": "cast_q_fp8_q8kv8",
    "sub": "cast_q_fp8_for_q8kv8_prefill",
    "kind": "quant",
    "col": 4,
    "row": 13,
    "tag": "prefill",
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:4967"
   },
   {
    "id": "d3",
    "label": "c2_decode_norm_rope_store",
    "sub": "压缩 latent norm+RoPE 写 extra cache",
    "kind": "cache",
    "col": 2,
    "row": 14,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:3969"
   },
   {
    "id": "t4",
    "label": "sparse_mla_q8kv8_fwd",
    "sub": "sparse_mla_q8kv8_prefill_fwd（SM90）",
    "kind": "attn",
    "col": 4,
    "row": 14,
    "tag": "prefill",
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:5098"
   },
   {
    "id": "d4",
    "label": "c1_decode_norm_rope_store",
    "sub": "ratio-1 直通 norm+RoPE 写",
    "kind": "cache",
    "col": 2,
    "row": 15,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:3969"
   },
   {
    "id": "d5",
    "label": "compress_forward",
    "sub": "C4/C128 门控池化（ape 门控）",
    "kind": "ops",
    "col": 2,
    "row": 16,
    "tag": "c4/c128",
    "ev": "third_party/sglang/python/sglang/kernels/ops/attention/dsv4/compress.py:397; third_party/sglang/python/sglang/srt/layers/attention/dsv4/compressor_v2.py:112"
   },
   {
    "id": "d6",
    "label": "compress_norm_rope_store",
    "sub": "C4/C128 norm+RoPE+写 cache",
    "kind": "cache",
    "col": 2,
    "row": 17,
    "tag": "c4/c128",
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/compressor_v2.py:130"
   },
   {
    "id": "d7",
    "label": "index_k_norm_rope_pack",
    "sub": "index-K fp4 打包写（owns_k）",
    "kind": "cache",
    "col": 2,
    "row": 18,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:4098; third_party/sglang/python/sglang/kernels/ops/attention/dsv4/fp4_indexer.py:304"
   },
   {
    "id": "e4",
    "label": "deep_gemm_fp4_mqa_logits",
    "sub": "fp4 分页 MQA logits（DeepGEMM）",
    "kind": "gemm",
    "col": 1,
    "row": 19,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/v41_indexer/full_topk.py:164; third_party/DeepGEMM/deep_gemm/_C.py:189"
   },
   {
    "id": "d8",
    "label": "set_index_k_fp4",
    "sub": "fp4 index-K 落池",
    "kind": "cache",
    "col": 2,
    "row": 19,
    "ev": "third_party/sglang/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py:2501"
   },
   {
    "id": "f1",
    "label": "topk_page_transform",
    "sub": "deep_select 分页 top-k",
    "kind": "topk",
    "col": 1,
    "row": 20,
    "ev": "third_party/sglang/python/sglang/kernels/ops/attention/deep_select.py:315; third_party/sglang/python/sglang/srt/layers/attention/dsv4/v41_indexer/full_topk.py:210"
   },
   {
    "id": "f2",
    "label": "topk_transform_paged_v2",
    "sub": "sgl-kernel topk+页表变换",
    "kind": "topk",
    "col": 1,
    "row": 21,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/indexer.py:925"
   },
   {
    "id": "g2",
    "label": "flash_mla_with_kvcache",
    "sub": "decode fp8 KV FlashMLA",
    "kind": "attn",
    "col": 0,
    "row": 22,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:4772; third_party/sglang/python/sglang/kernels/ops/attention/flash_mla_interface.py:77",
    "sp": 1
   },
   {
    "id": "f3",
    "label": "selector.dense / paged",
    "sub": "torch topk 兜底",
    "kind": "topk",
    "col": 1,
    "row": 22,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/v41_indexer/full_topk.py:175,146"
   },
   {
    "id": "f4",
    "label": "publish/consume_decode",
    "sub": "候选稀疏表（source/consumer）",
    "kind": "topk",
    "col": 1,
    "row": 23,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/v41_indexer/sparse_table.py:282,410"
   },
   {
    "id": "s1",
    "label": "flash_mla_with_kvcache",
    "sub": "flashmla_backend 包装（decode）",
    "kind": "attn",
    "col": 2,
    "row": 23,
    "ev": "third_party/sglang/python/sglang/kernels/ops/attention/flash_mla_interface.py:77,136"
   },
   {
    "id": "g3",
    "label": "flash_mla_sparse_fwd",
    "sub": "prefill 稀疏注意力（rebased idx）",
    "kind": "attn",
    "col": 3,
    "row": 23,
    "tag": "prefill",
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:4925; third_party/sglang/python/sglang/kernels/ops/attention/flash_mla_interface.py:160"
   },
   {
    "id": "h1",
    "label": "wo_a_fp8_group_quant",
    "sub": "per_token_group_quant_fp8_dsv4_wo_a",
    "kind": "quant",
    "col": 0,
    "row": 24,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:3219",
    "sp": 1
   },
   {
    "id": "s2",
    "label": "aiter_fp4_paged_mqa_logits",
    "sub": "HIP fp4 索引 logits",
    "kind": "ops",
    "col": 2,
    "row": 24,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/indexer.py:986"
   },
   {
    "id": "g4",
    "label": "swapab_attention",
    "sub": "SM100 decode 双A/B注意力",
    "kind": "attn",
    "col": 3,
    "row": 24,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:4712"
   },
   {
    "id": "h2",
    "label": "_fp8_wo_a_einsum",
    "sub": "deep_gemm.fp8_einsum 'bhr,hdr→bhd'",
    "kind": "gemm",
    "col": 0,
    "row": 25,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:708,724",
    "wt": "wo_a",
    "sp": 1
   },
   {
    "id": "s3",
    "label": "tilelang_fp8_mqa_logits",
    "sub": "TileLang 索引 logits（可选）",
    "kind": "ops",
    "col": 2,
    "row": 25,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/indexer.py:810"
   },
   {
    "id": "g5",
    "label": "flash_mla_sm120_decode",
    "sub": "flash_mla_with_kvcache_sm120（SM120）",
    "kind": "attn",
    "col": 3,
    "row": 25,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:4738"
   },
   {
    "id": "i1",
    "label": "wo_b",
    "sub": "RowParallelLinear→[n,5120]",
    "kind": "gemm",
    "col": 0,
    "row": 26,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:3304",
    "wt": "wo_b",
    "sp": 1
   },
   {
    "id": "h3",
    "label": "fused_rope_wo_a_bf16",
    "sub": "逆RoPE+wo_a 融合（小行数）",
    "kind": "gemm",
    "col": 1,
    "row": 26,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:3172",
    "wt": "wo_a"
   },
   {
    "id": "s4",
    "label": "fp8_paged_mqa_logits_torch",
    "sub": "torch 向量化兜底",
    "kind": "ops",
    "col": 2,
    "row": 26,
    "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/indexer.py:814,818"
   },
   {
    "id": "i2",
    "label": "attn_tp_all_reduce",
    "sub": "attn_tp<tp 时补 reduce",
    "kind": "comm",
    "col": 0,
    "row": 27,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:3311",
    "sp": 1
   },
   {
    "id": "h4",
    "label": "fused_rope_inplace",
    "sub": "逆 RoPE（未融合时）",
    "kind": "rope",
    "col": 1,
    "row": 27,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:3160"
   },
   {
    "id": "c1",
    "label": "attn_boundary.finish",
    "sub": "wo_b defer AR 收口",
    "kind": "ops",
    "col": 0,
    "row": 28,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:3902",
    "sp": 1
   },
   {
    "id": "c2",
    "label": "mhc_post_combine_norm",
    "sub": "post+下一 pre 融合（decode 分支）",
    "kind": "norm",
    "col": 0,
    "row": 29,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_mhc.py:916",
    "sp": 1
   },
   {
    "id": "c3",
    "label": "mhc_post / hc_post",
    "sub": "R'=post·x+comb·R [n,24,5120]",
    "kind": "ops",
    "col": 0,
    "row": 30,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_mhc.py:617; third_party/sglang/python/sglang/kernels/ops/layernorm/mhc.py:1319",
    "sp": 1
   },
   {
    "id": "c4",
    "label": "all_reduce（融合）",
    "sub": "TP reduce 与 post 融合",
    "kind": "comm",
    "col": 0,
    "row": 31,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_boundary.py:489; third_party/sglang/python/sglang/srt/models/deepseek_v4.py:3311",
    "sp": 1
   },
   {
    "id": "k1",
    "label": "mega_gate_forward_scope",
    "sub": "门控行掩码按 forward 缓存",
    "kind": "ops",
    "col": 0,
    "row": 32,
    "ev": "third_party/sglang/python/sglang/srt/layers/moe/mega_gate.py:127",
    "sp": 1
   },
   {
    "id": "u2",
    "label": "mhc_stream_mean",
    "sub": "DSpark aux 捕获均值",
    "kind": "ops",
    "col": 5,
    "row": 32,
    "tag": "dspark",
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:4971"
   },
   {
    "id": "k2",
    "label": "bf16_mega_gate",
    "sub": "MegaMoE fused 门控+topk+映射",
    "kind": "gemm",
    "col": 0,
    "row": 33,
    "ev": "third_party/sglang/python/sglang/srt/layers/moe/mega_gate.py:217,8",
    "wt": "gate",
    "sp": 1
   },
   {
    "id": "u3",
    "label": "engram_gate",
    "sub": "Engram 门控加权（层内）",
    "kind": "ops",
    "col": 5,
    "row": 33,
    "tag": "engram",
    "ev": "third_party/sglang/python/sglang/srt/layers/engram.py:2032"
   },
   {
    "id": "k3",
    "label": "gate (MoEGate)",
    "sub": "[n,5120]→[n,E] router logits",
    "kind": "gemm",
    "col": 0,
    "row": 34,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v2.py:1420",
    "wt": "gate",
    "sp": 1
   },
   {
    "id": "u4",
    "label": "mhc_mega_boundary",
    "sub": "Mega-mHC prefill 融合边界",
    "kind": "ops",
    "col": 5,
    "row": 34,
    "tag": "prefill",
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_mhc.py:883"
   },
   {
    "id": "k4",
    "label": "moe_fused_gate",
    "sub": "sqrtsoftplus+bias+topk 融合",
    "kind": "topk",
    "col": 0,
    "row": 35,
    "ev": "third_party/sglang/python/sglang/srt/layers/moe/topk.py:1736; third_party/sglang/python/sglang/kernels/ops/moe/moe_fused_gate.py:285",
    "sp": 1
   },
   {
    "id": "u5",
    "label": "fused_engram_gate",
    "sub": "enGram 门控 kernel",
    "kind": "ops",
    "col": 5,
    "row": 35,
    "tag": "engram",
    "ev": "third_party/sglang/python/sglang/srt/layers/engram.py:28"
   },
   {
    "id": "l1",
    "label": "dispatcher.dispatch",
    "sub": "standard 路由（TP/DP）",
    "kind": "comm",
    "col": 0,
    "row": 36,
    "ev": "third_party/sglang/python/sglang/srt/layers/moe/fused_moe_triton/layer.py:2021",
    "sp": 1
   },
   {
    "id": "l2",
    "label": "low_latency_dispatch",
    "sub": "DeepEP 低延迟 dispatch（EP）",
    "kind": "comm",
    "col": 1,
    "row": 37,
    "ev": "third_party/sglang/python/sglang/srt/layers/moe/token_dispatcher/deepep.py:1112"
   },
   {
    "id": "l3",
    "label": "mega_moe_pre_dispatch",
    "sub": "deep_gemm MegaMoE 预路由",
    "kind": "comm",
    "col": 1,
    "row": 38,
    "ev": "third_party/sglang/python/sglang/srt/layers/moe/mega_moe.py:766"
   },
   {
    "id": "l4",
    "label": "quantize_routed_input",
    "sub": "MXFP8 路由输入预量化（侧流）",
    "kind": "quant",
    "col": 1,
    "row": 39,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v2.py:1448"
   },
   {
    "id": "n1",
    "label": "m_grouped_fp8_fp4",
    "sub": "w13（GroupGemm-1）[n,K]·[E,N,K]",
    "kind": "gemm",
    "col": 0,
    "row": 40,
    "ev": "third_party/sglang/python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:166; third_party/DeepGEMM/deep_gemm/_C.py:129,206",
    "wt": "experts.w13",
    "sp": 1
   },
   {
    "id": "n2",
    "label": "m_grouped_fp8_masked",
    "sub": "fp8_m_grouped_gemm_nt_masked（EP）",
    "kind": "gemm",
    "col": 1,
    "row": 41,
    "ev": "third_party/sglang/python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:90; third_party/DeepGEMM/deep_gemm/_C.py:206",
    "wt": "experts.w13"
   },
   {
    "id": "o1",
    "label": "silu_mul_contig_quant",
    "sub": "silu_and_mul_contig_post_quant",
    "kind": "act",
    "col": 0,
    "row": 42,
    "ev": "third_party/sglang/python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:619,728; third_party/sglang/python/sglang/kernels/ops/activation/silu_and_mul_clamp.py:61",
    "sp": 1
   },
   {
    "id": "n3",
    "label": "m_grouped_bf16_masked",
    "sub": "m_grouped_bf16_gemm_nt_masked",
    "kind": "gemm",
    "col": 1,
    "row": 42,
    "ev": "third_party/sglang/python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:132; third_party/DeepGEMM/deep_gemm/_C.py:254",
    "wt": "experts.w13"
   },
   {
    "id": "o2",
    "label": "silu_and_mul_clamp",
    "sub": "SwiGLU clamp（Hopper）",
    "kind": "act",
    "col": 1,
    "row": 43,
    "ev": "third_party/sglang/python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:753"
   },
   {
    "id": "p1",
    "label": "m_grouped_fp8_fp4",
    "sub": "w2（GroupGemm-2）[n,N/2]·[E,K,N/2]",
    "kind": "gemm",
    "col": 0,
    "row": 44,
    "ev": "third_party/sglang/python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:816,1119; third_party/DeepGEMM/deep_gemm/_C.py:129",
    "wt": "experts.w2",
    "sp": 1
   },
   {
    "id": "o3",
    "label": "relu2",
    "sub": "非 gated 专家激活",
    "kind": "act",
    "col": 1,
    "row": 44,
    "ev": "third_party/sglang/python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:594"
   },
   {
    "id": "q1",
    "label": "dispatcher.combine",
    "sub": "standard 回程 [n,5120]",
    "kind": "comm",
    "col": 0,
    "row": 45,
    "ev": "third_party/sglang/python/sglang/srt/layers/moe/fused_moe_triton/layer.py:2003",
    "sp": 1
   },
   {
    "id": "q2",
    "label": "low_latency_combine",
    "sub": "DeepEP combine（EP）",
    "kind": "comm",
    "col": 1,
    "row": 46,
    "ev": "third_party/sglang/python/sglang/srt/layers/moe/token_dispatcher/deepep.py:1225"
   },
   {
    "id": "q3",
    "label": "tensor_all_reduce",
    "sub": "tensor_model_parallel_all_reduce",
    "kind": "comm",
    "col": 0,
    "row": 47,
    "ev": "third_party/sglang/python/sglang/srt/layers/moe/fused_moe_triton/layer.py:2011",
    "sp": 1
   },
   {
    "id": "q4",
    "label": "shared: gate_up_proj",
    "sub": "共享专家 gate_up [n,2·中]",
    "kind": "gemm",
    "col": 0,
    "row": 48,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v2.py:439,492",
    "wt": "shared.gate_up",
    "sp": 1
   },
   {
    "id": "q5",
    "label": "shared: silu_and_mul_clamp",
    "sub": "共享专家激活",
    "kind": "act",
    "col": 0,
    "row": 49,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v2.py:595",
    "sp": 1
   },
   {
    "id": "q6",
    "label": "shared: down_proj",
    "sub": "共享专家 down（可 fp8 融合）",
    "kind": "gemm",
    "col": 0,
    "row": 50,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v2.py:519",
    "wt": "shared.down",
    "sp": 1
   },
   {
    "id": "q7",
    "label": "moe_finalize_fuse_shared",
    "sub": "共享专家输出融合相加",
    "kind": "ops",
    "col": 0,
    "row": 51,
    "ev": "third_party/sglang/python/sglang/kernels/ops/moe/moe_finalize_fuse_shared.py:33",
    "sp": 1
   },
   {
    "id": "m8",
    "label": "mhc_combine",
    "sub": "末层 [n,24,5120]→[n,5120] 或 hc_head",
    "kind": "norm",
    "col": 0,
    "row": 52,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:4998-5003; third_party/sglang/python/sglang/kernels/ops/layernorm/mhc_head.py:97",
    "sp": 1
   },
   {
    "id": "m9",
    "label": "rmsnorm",
    "sub": "final norm [n,5120]",
    "kind": "norm",
    "col": 0,
    "row": 53,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:5005",
    "sp": 1
   },
   {
    "id": "m10",
    "label": "logits_processor",
    "sub": "gather + lm_head + 采样前处理",
    "kind": "io",
    "col": 0,
    "row": 54,
    "ev": "third_party/sglang/python/sglang/srt/layers/logits_processor.py:646,856",
    "sp": 1
   },
   {
    "id": "m11",
    "label": "lm_head (tied embed)",
    "sub": "[n,5120]→[n,vocab] 对数几率",
    "kind": "gemm",
    "col": 0,
    "row": 56,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:5140",
    "wt": "lm_head",
    "sp": 1,
    "out": 1
   }
  ],
  "edges": [
   {
    "from": "m1",
    "to": "m2",
    "tone": "default"
   },
   {
    "from": "m2",
    "to": "m3",
    "tone": "default"
   },
   {
    "from": "m3",
    "to": "m4",
    "tone": "default"
   },
   {
    "from": "m4",
    "to": "m5",
    "tone": "default"
   },
   {
    "from": "m5",
    "to": "m6",
    "tone": "default"
   },
   {
    "from": "m8",
    "to": "m9",
    "tone": "default"
   },
   {
    "from": "m9",
    "to": "m10",
    "tone": "default",
    "label": "hidden_states [n,5120]"
   },
   {
    "from": "m10",
    "to": "m11",
    "tone": "default"
   },
   {
    "from": "m3",
    "to": "m6",
    "tone": "special"
   },
   {
    "from": "a1",
    "to": "a2",
    "tone": "default"
   },
   {
    "from": "a2",
    "to": "a3",
    "tone": "default"
   },
   {
    "from": "a4",
    "to": "a5",
    "tone": "default"
   },
   {
    "from": "a5",
    "to": "a6",
    "tone": "default"
   },
   {
    "from": "a6",
    "to": "a7",
    "tone": "default"
   },
   {
    "from": "b1",
    "to": "b2",
    "tone": "default"
   },
   {
    "from": "b2",
    "to": "b3",
    "tone": "default"
   },
   {
    "from": "b3",
    "to": "b4",
    "tone": "default"
   },
   {
    "from": "b4",
    "to": "b5",
    "tone": "default"
   },
   {
    "from": "c1",
    "to": "c2",
    "tone": "default"
   },
   {
    "from": "c2",
    "to": "c3",
    "tone": "default"
   },
   {
    "from": "c3",
    "to": "c4",
    "tone": "default"
   },
   {
    "from": "a2",
    "to": "a4",
    "tone": "default"
   },
   {
    "from": "a4",
    "to": "b1",
    "tone": "kv"
   },
   {
    "from": "b2",
    "to": "b5",
    "tone": "kv"
   },
   {
    "from": "a2",
    "to": "c1",
    "tone": "kv"
   },
   {
    "from": "d1",
    "to": "d2",
    "tone": "default"
   },
   {
    "from": "d2",
    "to": "d3",
    "tone": "default"
   },
   {
    "from": "d3",
    "to": "d4",
    "tone": "default"
   },
   {
    "from": "d4",
    "to": "d5",
    "tone": "default"
   },
   {
    "from": "d5",
    "to": "d6",
    "tone": "default"
   },
   {
    "from": "d6",
    "to": "d7",
    "tone": "default"
   },
   {
    "from": "d7",
    "to": "d8",
    "tone": "default"
   },
   {
    "from": "e1",
    "to": "e2",
    "tone": "default"
   },
   {
    "from": "e2",
    "to": "e3",
    "tone": "default"
   },
   {
    "from": "e3",
    "to": "e4",
    "tone": "default"
   },
   {
    "from": "f1",
    "to": "f2",
    "tone": "default"
   },
   {
    "from": "f2",
    "to": "f3",
    "tone": "default"
   },
   {
    "from": "f3",
    "to": "f4",
    "tone": "default"
   },
   {
    "from": "g1",
    "to": "g2",
    "tone": "default"
   },
   {
    "from": "g2",
    "to": "g3",
    "tone": "default"
   },
   {
    "from": "g3",
    "to": "g4",
    "tone": "default"
   },
   {
    "from": "g4",
    "to": "g5",
    "tone": "default"
   },
   {
    "from": "h1",
    "to": "h2",
    "tone": "default"
   },
   {
    "from": "h2",
    "to": "h3",
    "tone": "default"
   },
   {
    "from": "h3",
    "to": "h4",
    "tone": "default"
   },
   {
    "from": "i1",
    "to": "i2",
    "tone": "default"
   },
   {
    "from": "a7",
    "to": "d1",
    "tone": "kv"
   },
   {
    "from": "a4",
    "to": "e1",
    "tone": "kv"
   },
   {
    "from": "a4",
    "to": "e3",
    "tone": "expert"
   },
   {
    "from": "e2",
    "to": "e4",
    "tone": "default"
   },
   {
    "from": "d7",
    "to": "e4",
    "tone": "kv"
   },
   {
    "from": "e4",
    "to": "f1",
    "tone": "expert"
   },
   {
    "from": "e4",
    "to": "f2",
    "tone": "expert"
   },
   {
    "from": "e4",
    "to": "f3",
    "tone": "expert"
   },
   {
    "from": "f1",
    "to": "g2",
    "tone": "expert"
   },
   {
    "from": "f2",
    "to": "g2",
    "tone": "expert"
   },
   {
    "from": "d3",
    "to": "g2",
    "tone": "kv"
   },
   {
    "from": "d4",
    "to": "g2",
    "tone": "kv"
   },
   {
    "from": "g1",
    "to": "g3",
    "tone": "kv"
   },
   {
    "from": "g2",
    "to": "h1",
    "tone": "kv"
   },
   {
    "from": "g3",
    "to": "h1",
    "tone": "kv"
   },
   {
    "from": "h2",
    "to": "i1",
    "tone": "kv"
   },
   {
    "from": "k1",
    "to": "k2",
    "tone": "default"
   },
   {
    "from": "k2",
    "to": "k3",
    "tone": "default"
   },
   {
    "from": "k3",
    "to": "k4",
    "tone": "default"
   },
   {
    "from": "l1",
    "to": "l2",
    "tone": "default"
   },
   {
    "from": "l2",
    "to": "l3",
    "tone": "default"
   },
   {
    "from": "l3",
    "to": "l4",
    "tone": "default"
   },
   {
    "from": "n1",
    "to": "n2",
    "tone": "default"
   },
   {
    "from": "n2",
    "to": "n3",
    "tone": "default"
   },
   {
    "from": "o1",
    "to": "o2",
    "tone": "default"
   },
   {
    "from": "o2",
    "to": "o3",
    "tone": "default"
   },
   {
    "from": "q1",
    "to": "q2",
    "tone": "default"
   },
   {
    "from": "q2",
    "to": "q3",
    "tone": "default"
   },
   {
    "from": "q3",
    "to": "q4",
    "tone": "default"
   },
   {
    "from": "q4",
    "to": "q5",
    "tone": "default"
   },
   {
    "from": "q5",
    "to": "q6",
    "tone": "default"
   },
   {
    "from": "q6",
    "to": "q7",
    "tone": "default"
   },
   {
    "from": "c4",
    "to": "k1",
    "tone": "kv"
   },
   {
    "from": "k1",
    "to": "k3",
    "tone": "default"
   },
   {
    "from": "k4",
    "to": "l1",
    "tone": "expert"
   },
   {
    "from": "k4",
    "to": "l2",
    "tone": "expert"
   },
   {
    "from": "k4",
    "to": "l3",
    "tone": "special"
   },
   {
    "from": "l1",
    "to": "n1",
    "tone": "expert"
   },
   {
    "from": "l2",
    "to": "n2",
    "tone": "expert"
   },
   {
    "from": "l3",
    "to": "n1",
    "tone": "special"
   },
   {
    "from": "l4",
    "to": "n1",
    "tone": "expert"
   },
   {
    "from": "n1",
    "to": "o1",
    "tone": "expert"
   },
   {
    "from": "n1",
    "to": "o2",
    "tone": "expert"
   },
   {
    "from": "n2",
    "to": "o1",
    "tone": "expert"
   },
   {
    "from": "o1",
    "to": "p1",
    "tone": "expert"
   },
   {
    "from": "o2",
    "to": "p1",
    "tone": "expert"
   },
   {
    "from": "p1",
    "to": "q1",
    "tone": "expert"
   },
   {
    "from": "p1",
    "to": "q2",
    "tone": "expert"
   },
   {
    "from": "q1",
    "to": "q3",
    "tone": "special"
   },
   {
    "from": "r1",
    "to": "r2",
    "tone": "default"
   },
   {
    "from": "r2",
    "to": "r3",
    "tone": "default"
   },
   {
    "from": "r3",
    "to": "r4",
    "tone": "default"
   },
   {
    "from": "s1",
    "to": "s2",
    "tone": "default"
   },
   {
    "from": "s2",
    "to": "s3",
    "tone": "default"
   },
   {
    "from": "s3",
    "to": "s4",
    "tone": "default"
   },
   {
    "from": "t1",
    "to": "t2",
    "tone": "default"
   },
   {
    "from": "t2",
    "to": "t3",
    "tone": "default"
   },
   {
    "from": "t3",
    "to": "t4",
    "tone": "default"
   },
   {
    "from": "u1",
    "to": "u2",
    "tone": "default"
   },
   {
    "from": "u2",
    "to": "u3",
    "tone": "default"
   },
   {
    "from": "u3",
    "to": "u4",
    "tone": "default"
   },
   {
    "from": "u4",
    "to": "u5",
    "tone": "default"
   },
   {
    "from": "m3",
    "to": "r1",
    "tone": "special"
   },
   {
    "from": "r1",
    "to": "r4",
    "tone": "special"
   },
   {
    "from": "r4",
    "to": "h1",
    "tone": "special"
   },
   {
    "from": "g2",
    "to": "s1",
    "tone": "special"
   },
   {
    "from": "e4",
    "to": "s2",
    "tone": "special"
   },
   {
    "from": "e4",
    "to": "s3",
    "tone": "special"
   },
   {
    "from": "e4",
    "to": "s4",
    "tone": "special"
   },
   {
    "from": "b2",
    "to": "t1",
    "tone": "kv"
   },
   {
    "from": "b2",
    "to": "t2",
    "tone": "special"
   },
   {
    "from": "g1",
    "to": "t3",
    "tone": "special"
   },
   {
    "from": "b2",
    "to": "u1",
    "tone": "special"
   },
   {
    "from": "c4",
    "to": "u2",
    "tone": "special"
   },
   {
    "from": "a2",
    "to": "u3",
    "tone": "special"
   },
   {
    "from": "c2",
    "to": "u4",
    "tone": "special"
   },
   {
    "from": "m3",
    "to": "a1",
    "tone": "default"
   },
   {
    "from": "m6",
    "to": "a1",
    "tone": "default"
   },
   {
    "from": "q7",
    "to": "m8",
    "tone": "default"
   },
   {
    "from": "b2",
    "to": "g1",
    "tone": "default"
   },
   {
    "from": "a7",
    "to": "g2",
    "tone": "default"
   },
   {
    "from": "i2",
    "to": "c1",
    "tone": "default"
   }
  ],
  "back": [
   {
    "from": "a7",
    "to": "a1"
   },
   {
    "from": "h4",
    "to": "h2"
   },
   {
    "from": "q7",
    "to": "c4"
   }
  ],
  "loop": {
   "from": "q7",
   "to": "a1",
   "label": "×40"
  },
  "lanes": 6,
  "rows": 57
 },
 "deepinfer": {
  "name": "DeepInfer",
  "nodes": [
   {
    "id": "s1_input_ids",
    "label": "input_ids",
    "sub": "输入占位 [n] int32",
    "kind": "io",
    "col": 0,
    "row": 0,
    "tag": "io",
    "sp": 1
   },
   {
    "id": "s1_embed",
    "label": "embed_tokens→gather_tl",
    "sub": "vocab lookup [n,vocab]→[n,5120]",
    "kind": "ops",
    "col": 0,
    "row": 1,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/vocab_parallel_embedding.py:23",
    "sp": 1
   },
   {
    "id": "s1_expand",
    "label": "expand_to_mhc_fwd",
    "sub": "首层 trunk 展开 [n,5120]→[n,4,5120]",
    "kind": "ops",
    "col": 0,
    "row": 2,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/hc.py:199",
    "sp": 1
   },
   {
    "id": "s2_expand",
    "label": "expand_to_mhc_fwd",
    "sub": "仅首层；[n,5120]→[n,4,5120]",
    "kind": "ops",
    "col": 0,
    "row": 3,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/hc.py:199",
    "sp": 1
   },
   {
    "id": "s2_mega_mhc",
    "label": "deep_gemm.mega_mhc",
    "sub": "post+pre+norm+cast 融合，每子层×1（层内×2）",
    "kind": "ops",
    "col": 0,
    "row": 4,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/hc.py:263",
    "sp": 1
   },
   {
    "id": "s2_v41f_qkv",
    "label": "v41f_qkv_lora",
    "sub": "decode 融合 Q_A+KV_A+q_a_norm+q_b+KV 写",
    "kind": "gemm",
    "col": 0,
    "row": 5,
    "tag": "decode",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/v41f_projections.py:138",
    "wt": "q_a_kv_swa+q_b (fused)",
    "sp": 1
   },
   {
    "id": "s2_big_fuse",
    "label": "mhc_pre_big_fuse_fwd",
    "sub": "变体：非 shifted 首层 attn pre（含 reduce）",
    "kind": "ops",
    "col": 1,
    "row": 5,
    "tag": "variant",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mhc_modeling.py:121"
   },
   {
    "id": "s2_q_a_kv_swa_proj",
    "label": "q_a_kv_swa_proj",
    "sub": "Q_A+KV_SWA 融合 [5120]→[1280+512]",
    "kind": "gemm",
    "col": 2,
    "row": 5,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:425",
    "wt": "q_a_kv_swa_proj"
   },
   {
    "id": "s2_shared_kv_proj",
    "label": "shared_hidden_kv_proj",
    "sub": "YOCO：共享 hidden→KV（consumer 源）",
    "kind": "gemm",
    "col": 3,
    "row": 5,
    "tag": "yoco",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:842",
    "wt": "shared_hidden_kv_proj"
   },
   {
    "id": "s2_cur_hidden_proj",
    "label": "current_hidden_proj",
    "sub": "KV A+Gate+index 融合（fp32 输出）",
    "kind": "gemm",
    "col": 0,
    "row": 6,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:527",
    "wt": "current_hidden_proj",
    "sp": 1
   },
   {
    "id": "s1_dflash_store",
    "label": "dflash_input_store_tl",
    "sub": "层37-39 attn-norm 后取特征 mean-reduce",
    "kind": "ops",
    "col": 1,
    "row": 6,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/decoder_layer.py:95"
   },
   {
    "id": "s2_kv_swa_proj",
    "label": "kv_swa_proj",
    "sub": "YOCO swa_share_hidden 变体投影",
    "kind": "gemm",
    "col": 2,
    "row": 6,
    "tag": "variant",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:428",
    "wt": "kv_swa_proj"
   },
   {
    "id": "s2_prenorm_gemm",
    "label": "tf32_hc_prenorm_gemm",
    "sub": "变体：非 mega pre 的 split-K GEMM",
    "kind": "gemm",
    "col": 3,
    "row": 6,
    "tag": "variant",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mhc_ops.py:106",
    "wt": "hc_fn (mHC)"
   },
   {
    "id": "s2_q_a_norm",
    "label": "q_a_norm(norm+cast)",
    "sub": "norm_forward_and_cast [1280]",
    "kind": "norm",
    "col": 4,
    "row": 6,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:492"
   },
   {
    "id": "s3_kvswa_store",
    "label": "fused_norm_rope_cast_store",
    "sub": "kv_swa norm+rope+e4m3 cast+store",
    "kind": "cache",
    "col": 5,
    "row": 6,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:467"
   },
   {
    "id": "s2_compress_decode",
    "label": "compress_and_update_state",
    "sub": "…_decode：C2 门控池化+state 更新（decode）",
    "kind": "ops",
    "col": 0,
    "row": 7,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/compress.py:115",
    "sp": 1
   },
   {
    "id": "s1_dproj",
    "label": "projection(fc)",
    "sub": "[n,3×5120]→[n,5120] 目标层特征融合",
    "kind": "gemm",
    "col": 1,
    "row": 7,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:228",
    "wt": "projection"
   },
   {
    "id": "s2_compress_prefill",
    "label": "compress_and_update_state",
    "sub": "…_prefill：C2 门控池化（prefill 差异）",
    "kind": "ops",
    "col": 2,
    "row": 7,
    "tag": "prefill",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/compress.py:102"
   },
   {
    "id": "s2_gather_c1",
    "label": "gather_tl",
    "sub": "C1 直通：CP 行序恢复/镜像（prefill CP）",
    "kind": "ops",
    "col": 3,
    "row": 7,
    "tag": "prefill",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/compress.py:96"
   },
   {
    "id": "s2_q_b_proj",
    "label": "q_b_proj",
    "sub": "q_b 含 index q_B 列 [1280]→[32768+]",
    "kind": "gemm",
    "col": 4,
    "row": 7,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:492",
    "wt": "q_b_proj"
   },
   {
    "id": "s2_reduce_norm",
    "label": "mhc_reduce_partials+norm",
    "sub": "变体：mhc_reduce_partials_and_rmsnorm",
    "kind": "norm",
    "col": 5,
    "row": 7,
    "tag": "variant",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mhc_ops.py:133"
   },
   {
    "id": "s3_swa_store",
    "label": "store_kv_cache_tl",
    "sub": "SWA 环形写 cache（prefill）",
    "kind": "cache",
    "col": 6,
    "row": 7,
    "tag": "prefill",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:947"
   },
   {
    "id": "s2_ca_store",
    "label": "fused_norm_rope_cast_store",
    "sub": "CA 写 + pre_rope_kv 输出",
    "kind": "cache",
    "col": 0,
    "row": 8,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/compress.py:176",
    "sp": 1
   },
   {
    "id": "s1_dproj_norm",
    "label": "projection_norm",
    "sub": "RMSNorm 5120",
    "kind": "norm",
    "col": 1,
    "row": 8,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:228"
   },
   {
    "id": "s3_idxq_quant",
    "label": "fused_norm_rope_cast_store",
    "sub": "index Q rope+e2m1 FP4 量化",
    "kind": "quant",
    "col": 2,
    "row": 8,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:164"
   },
   {
    "id": "s2_q_b_rope",
    "label": "fused_norm_rope_cast_store",
    "sub": "q_b norm+rope；仅非 fused-attn 配置兜底",
    "kind": "rope",
    "col": 4,
    "row": 8,
    "tag": "variant",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:171"
   },
   {
    "id": "s2_split_mixes",
    "label": "mhc_pre_split_mixes_fwd",
    "sub": "变体：hc_shifted 非 mega pre mix 拆分",
    "kind": "ops",
    "col": 5,
    "row": 8,
    "tag": "variant",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mhc_ops.py:73"
   },
   {
    "id": "s3_load_ca",
    "label": "load_paged_kv_cache_tl",
    "sub": "CA 主 KV 解压 load [total_k_compressed]",
    "kind": "cache",
    "col": 0,
    "row": 9,
    "tag": "prefill",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:922",
    "sp": 1
   },
   {
    "id": "s1_main_kv_proj",
    "label": "main_kv_proj",
    "sub": "[n,5120]→[n,3×512] 3 层 main K",
    "kind": "gemm",
    "col": 1,
    "row": 9,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:229",
    "wt": "main_kv_proj"
   },
   {
    "id": "s3_kproj",
    "label": "k_proj (KProject)",
    "sub": "pre_rope_kv→index K 线性",
    "kind": "gemm",
    "col": 2,
    "row": 9,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:141",
    "wt": "k_proj"
   },
   {
    "id": "s3_mqa_dense_pf",
    "label": "fp8_fp4_mqa_logits",
    "sub": "prefill 密集 MQA logits（relu·weights）",
    "kind": "gemm",
    "col": 3,
    "row": 9,
    "tag": "prefill",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:296"
   },
   {
    "id": "s5_yoco_compact",
    "label": "compact_yoco_boundary",
    "sub": "prefill 截断：yoco_boundary_compact",
    "kind": "ops",
    "col": 4,
    "row": 9,
    "tag": "prefill",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/yoco.py:126",
    "spec": 1
   },
   {
    "id": "s2_sinkhorn",
    "label": "mhc_sinkhorn_fwd",
    "sub": "变体：comb_res_mix 归一化",
    "kind": "ops",
    "col": 5,
    "row": 9,
    "tag": "variant",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mhc_ops.py:93"
   },
   {
    "id": "s1_upd_main_cache",
    "label": "update_main_cache",
    "sub": "fused 写 DFlash main swa_cache",
    "kind": "cache",
    "col": 1,
    "row": 10,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:1043"
   },
   {
    "id": "s3_idxk_store",
    "label": "store_index_kv",
    "sub": "KProject norm+rope+FP4→ica_cache",
    "kind": "cache",
    "col": 2,
    "row": 10,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:143"
   },
   {
    "id": "s3_load_swa",
    "label": "load_paged_kv_cache_tl",
    "sub": "SWA KV load [num_seqs×window]",
    "kind": "cache",
    "col": 3,
    "row": 10,
    "tag": "prefill",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:933"
   },
   {
    "id": "s5_yoco_full_kv",
    "label": "store_yoco_full_kv",
    "sub": "prefill compact：full hidden→KV 写",
    "kind": "cache",
    "col": 4,
    "row": 10,
    "tag": "prefill",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:764",
    "spec": 1
   },
   {
    "id": "s2_per_token_cast",
    "label": "per_token_cast",
    "sub": "变体：非 mxfp8 128-gran 时单独 cast",
    "kind": "quant",
    "col": 5,
    "row": 10,
    "tag": "variant",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/hc.py:306"
   },
   {
    "id": "s1_dflash_layers",
    "label": "3×DFlashDecoderLayer",
    "sub": "draft 层循环占位→⑤ col2/col3 逐算子",
    "kind": "io",
    "col": 1,
    "row": 11,
    "tag": "io"
   },
   {
    "id": "s3_load_ica",
    "label": "load_paged_kv_cache_tl",
    "sub": "ica_cache load（prefill；decode 直读）",
    "kind": "cache",
    "col": 2,
    "row": 11,
    "tag": "prefill",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:187"
   },
   {
    "id": "s3_kv_index_cat",
    "label": "kv_index_cat_tl",
    "sub": "prefill：SWA+CA 索引拼接（跨层缓存复用）",
    "kind": "ops",
    "col": 3,
    "row": 11,
    "tag": "prefill",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:643"
   },
   {
    "id": "s3_meta_paged",
    "label": "get_paged_mqa_logits_meta",
    "sub": "…_paged_mqa_logits_metadata decode",
    "kind": "ops",
    "col": 4,
    "row": 11,
    "tag": "decode",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:389"
   },
   {
    "id": "s3_meta_paged_sparse",
    "label": "get_paged_sparse_mqa_meta",
    "sub": "…_paged_sparse_mqa_logits_metadata",
    "kind": "ops",
    "col": 5,
    "row": 11,
    "tag": "decode",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:407"
   },
   {
    "id": "s3_meta_sparse",
    "label": "get_sparse_mqa_logits_meta",
    "sub": "…_sparse_mqa_logits_metadata prefill",
    "kind": "ops",
    "col": 6,
    "row": 11,
    "tag": "prefill",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:270"
   },
   {
    "id": "s5_cp_ag",
    "label": "userbuffer.cp.all_gather",
    "sub": "CP>1 prefill：KV 跨 rank all-gather",
    "kind": "comm",
    "col": 7,
    "row": 11,
    "tag": "prefill",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:484",
    "spec": 1
   },
   {
    "id": "s5_draft_embed",
    "label": "embed_draft_init_tokens",
    "sub": "golden+noise token→embed（gather）",
    "kind": "ops",
    "col": 1,
    "row": 12,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:248",
    "spec": 1
   },
   {
    "id": "s3_mqa_sparse_pf",
    "label": "fp8_fp4_sparse_mqa_logits",
    "sub": "prefill 候选块内 MQA（candidate 复用）",
    "kind": "gemm",
    "col": 2,
    "row": 12,
    "tag": "prefill",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:314"
   },
   {
    "id": "s3_mqa_paged_dc",
    "label": "fp8_fp4_paged_mqa_logits",
    "sub": "decode 分页 MQA logits",
    "kind": "gemm",
    "col": 4,
    "row": 12,
    "tag": "decode",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:431"
   },
   {
    "id": "s3_mqa_paged_sp",
    "label": "fp8_fp4_paged_sp_logits",
    "sub": "…_paged_sparse_mqa_logits decode",
    "kind": "gemm",
    "col": 5,
    "row": 12,
    "tag": "decode",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:444"
   },
   {
    "id": "s5_gather_mirror",
    "label": "gather_tl",
    "sub": "mirror_cp_reverse_index 行序恢复",
    "kind": "ops",
    "col": 7,
    "row": 12,
    "tag": "prefill",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/deepseek.py:272",
    "spec": 1
   },
   {
    "id": "s5_draft_attn_norm",
    "label": "deep_gemm.mega_mhc",
    "sub": "draft attn-norm（post+pre+norm）",
    "kind": "ops",
    "col": 1,
    "row": 13,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/decoder_layer.py:231",
    "spec": 1
   },
   {
    "id": "s3_topk",
    "label": "deep_select.topk",
    "sub": "每 query 选 top-512（候选 2048 内）",
    "kind": "topk",
    "col": 4,
    "row": 13,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:491"
   },
   {
    "id": "s5_cand_max",
    "label": "candidate_block_max_tl",
    "sub": "候选块 score reduce（source 层）",
    "kind": "topk",
    "col": 1,
    "row": 14,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:212",
    "spec": 1
   },
   {
    "id": "s3_convert_idx",
    "label": "convert_kv_index_tl",
    "sub": "decode：逻辑 index→kvcache 物理 slot",
    "kind": "ops",
    "col": 2,
    "row": 14,
    "tag": "decode",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:505"
   },
   {
    "id": "s5_draft_qkv",
    "label": "v41f_qkv_lora",
    "sub": "draft q/kv 融合投影+KV 写（decode）",
    "kind": "gemm",
    "col": 3,
    "row": 14,
    "tag": "decode",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:1068",
    "wt": "draft q/kv",
    "spec": 1
   },
   {
    "id": "s3_restore_cand",
    "label": "restore_candidate_indices",
    "sub": "候选块内 topk→全局 index（in-place）",
    "kind": "ops",
    "col": 4,
    "row": 14,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:371"
   },
   {
    "id": "s3_attn_fused",
    "label": "fused_norm_rope_attn_cast",
    "sub": "fused_norm_rope_attn_rope_cast 融合",
    "kind": "attn",
    "col": 0,
    "row": 15,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/attention_backend.py:104",
    "sp": 1
   },
   {
    "id": "s3_attn_sparse",
    "label": "flash_mla_sparse_fwd",
    "sub": "非 fused 回退（prefill）",
    "kind": "attn",
    "col": 1,
    "row": 15,
    "tag": "variant",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/attention_backend.py:62"
   },
   {
    "id": "s3_attn_kvcache",
    "label": "flash_mla_with_kvcache",
    "sub": "非 fused 回退（decode）",
    "kind": "attn",
    "col": 2,
    "row": 15,
    "tag": "variant",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/attention_backend.py:120"
   },
   {
    "id": "s5_cand_topk",
    "label": "deep_select.topk",
    "sub": "候选 2048 blocks→top-512 块索引（跨层复用）",
    "kind": "topk",
    "col": 3,
    "row": 15,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:213",
    "spec": 1
   },
   {
    "id": "s5_draft_kv_store",
    "label": "fused_norm_rope_cast_store",
    "sub": "draft KV norm+rope+e4m3 写 swa_cache",
    "kind": "cache",
    "col": 4,
    "row": 15,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:1086",
    "spec": 1
   },
   {
    "id": "s3_v41f_wv_o",
    "label": "v41f_wv_o_proj",
    "sub": "decode 融合 Wv einsum+out_proj",
    "kind": "gemm",
    "col": 0,
    "row": 16,
    "tag": "decode",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/v41f_projections.py:99",
    "wt": "wv_weight+out_proj",
    "sp": 1
   },
   {
    "id": "s3_ctx_cast",
    "label": "per_token_cast",
    "sub": "context→fp8（仅非 fused 输出路径）",
    "kind": "quant",
    "col": 1,
    "row": 16,
    "tag": "variant",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:212"
   },
   {
    "id": "s5_block_cand",
    "label": "block_candidate_idxs",
    "sub": "跨层候选块复用占位（CrossLayerRuntime）",
    "kind": "io",
    "col": 3,
    "row": 16,
    "tag": "io",
    "spec": 1
   },
   {
    "id": "s5_draft_attn",
    "label": "fused_norm_rope_attn_cast",
    "sub": "draft decode attn（fused）",
    "kind": "attn",
    "col": 4,
    "row": 16,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:1109",
    "spec": 1
   },
   {
    "id": "s3_wv_einsum",
    "label": "deep_gemm.fp8_einsum",
    "sub": "Wv 分组 bhr,hdr→bhd [n,8,1024]",
    "kind": "gemm",
    "col": 2,
    "row": 17,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:230",
    "wt": "wv_weight"
   },
   {
    "id": "s5_cand_lens",
    "label": "get_candidate_compact_lens",
    "sub": "候选块内有效长度（组内复用）",
    "kind": "ops",
    "col": 3,
    "row": 17,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:239",
    "spec": 1
   },
   {
    "id": "s5_draft_wv_o",
    "label": "v41f_wv_o_proj",
    "sub": "draft Wv+O 融合",
    "kind": "gemm",
    "col": 4,
    "row": 17,
    "tag": "decode",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:1123",
    "wt": "draft wv+o",
    "spec": 1
   },
   {
    "id": "s3_out_proj",
    "label": "out_proj (fp8_fp4_gemm)",
    "sub": "[n,8×1024]→[n,5120]（prefill/回退）",
    "kind": "gemm",
    "col": 2,
    "row": 18,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:240",
    "wt": "out_proj"
   },
   {
    "id": "s5_draft_ffn_norm",
    "label": "deep_gemm.mega_mhc",
    "sub": "draft ffn-norm（post+pre+norm）",
    "kind": "ops",
    "col": 4,
    "row": 18,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/decoder_layer.py:237",
    "spec": 1
   },
   {
    "id": "s4_gate",
    "label": "deep_gemm.bf16_mega_gate",
    "sub": "内含 sqrtsoftplus+noaux_tc topk+norm",
    "kind": "ops",
    "col": 0,
    "row": 19,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:402",
    "sp": 1
   },
   {
    "id": "s4_shared_up",
    "label": "shared_gate_up_proj",
    "sub": "[5120]→[2×2048]（bf16/fp8）",
    "kind": "gemm",
    "col": 2,
    "row": 19,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:520",
    "wt": "shared_gate_up"
   },
   {
    "id": "s5_draft_moe",
    "label": "DFlash MoE",
    "sub": "同④：bf16_mega_gate→…→combine/mega_moe",
    "kind": "io",
    "col": 4,
    "row": 19,
    "tag": "io",
    "spec": 1
   },
   {
    "id": "s4_dispatch",
    "label": "EPBuffer.dispatch",
    "sub": "topk→EP 通信流（do_expand）",
    "kind": "comm",
    "col": 0,
    "row": 20,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:471",
    "sp": 1
   },
   {
    "id": "s4_grouped_bf16",
    "label": "m_grouped_bf16_gemm_nt",
    "sub": "m_grouped_bf16_gemm_nt_contiguous 兜底",
    "kind": "gemm",
    "col": 1,
    "row": 20,
    "tag": "variant",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:136",
    "wt": "experts.gate_up/down"
   },
   {
    "id": "s4_mega_moe_bf16",
    "label": "deep_gemm.bf16_mega_moe",
    "sub": "bf16 变体（非 fp8 act）",
    "kind": "gemm",
    "col": 2,
    "row": 20,
    "tag": "variant",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:262",
    "wt": "experts+shared (fused)"
   },
   {
    "id": "s4_mega_moe_fp8",
    "label": "deep_gemm.fp8_fp4_mega_moe",
    "sub": "NVL 域内：gate+gemm+combine+shared 全融合",
    "kind": "gemm",
    "col": 3,
    "row": 20,
    "tag": "variant",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:549",
    "wt": "experts+shared (fused)"
   },
   {
    "id": "s4_shared_swiglu",
    "label": "swiglu_forward_and_cast",
    "sub": "shared swiglu（复用同一 kernel）",
    "kind": "act",
    "col": 4,
    "row": 20,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:521"
   },
   {
    "id": "s5_draft_hc_post",
    "label": "mhc_post_fwd",
    "sub": "draft trunk 折叠",
    "kind": "ops",
    "col": 5,
    "row": 20,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:268",
    "spec": 1
   },
   {
    "id": "s4_gate_up",
    "label": "m_grouped_fp8_fp4_gemm",
    "sub": "…_nt_contiguous（gate_up）",
    "kind": "gemm",
    "col": 0,
    "row": 21,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:125",
    "wt": "gate_up_proj",
    "sp": 1
   },
   {
    "id": "s4_shared_down",
    "label": "shared_down_proj",
    "sub": "[2048]→[5120]",
    "kind": "gemm",
    "col": 4,
    "row": 21,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:526",
    "wt": "shared_down"
   },
   {
    "id": "s5_draft_mix",
    "label": "mhc_pre_apply_mix_fwd",
    "sub": "hc_shifted 折叠（draft）",
    "kind": "ops",
    "col": 5,
    "row": 21,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:271",
    "spec": 1
   },
   {
    "id": "s4_swiglu",
    "label": "swiglu_forward_and_cast",
    "sub": "…_per_token_cast + topk 权重乘",
    "kind": "act",
    "col": 0,
    "row": 22,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:438",
    "sp": 1
   },
   {
    "id": "s5_post_norm",
    "label": "post_norm(norm_fwd)",
    "sub": "RMSNorm 5120",
    "kind": "norm",
    "col": 5,
    "row": 22,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:300",
    "spec": 1
   },
   {
    "id": "s4_down",
    "label": "m_grouped_fp8_fp4_gemm",
    "sub": "…_nt_contiguous（down）",
    "kind": "gemm",
    "col": 0,
    "row": 23,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:451",
    "wt": "down_proj",
    "sp": 1
   },
   {
    "id": "s5_logits_next",
    "label": "bf16_gemm_nt",
    "sub": "draft logits [n×block, vocab]",
    "kind": "gemm",
    "col": 5,
    "row": 23,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:301",
    "wt": "draft lm_head",
    "spec": 1
   },
   {
    "id": "s4_combine",
    "label": "EPBuffer.combine",
    "sub": "专家结果×topk_weights 合并+shared bias",
    "kind": "comm",
    "col": 0,
    "row": 24,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:502",
    "sp": 1
   },
   {
    "id": "s5_markov_w1",
    "label": "markov_w1",
    "sub": "vocab→markov_rank embedding lookup",
    "kind": "ops",
    "col": 5,
    "row": 24,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:314",
    "spec": 1
   },
   {
    "id": "s1_hc_post",
    "label": "mhc_post_fwd",
    "sub": "末层 ffn out 折回 trunk",
    "kind": "ops",
    "col": 0,
    "row": 25,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/deepseek.py:255",
    "sp": 1
   },
   {
    "id": "s5_markov_w2",
    "label": "markov_w2",
    "sub": "markov_rank→vocab GEMM（out_acc 累加）",
    "kind": "gemm",
    "col": 5,
    "row": 25,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:315",
    "wt": "markov_w2",
    "spec": 1
   },
   {
    "id": "s1_pre_apply_mix",
    "label": "mhc_pre_apply_mix_fwd",
    "sub": "hc_shifted 末段 mix→单路 [n,5120]",
    "kind": "ops",
    "col": 0,
    "row": 26,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/deepseek.py:258",
    "sp": 1
   },
   {
    "id": "s5_conf_head",
    "label": "confidence_head_fused",
    "sub": "sigmoid(cat(h,markov)@w/temp) 每步×1",
    "kind": "act",
    "col": 5,
    "row": 26,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:77",
    "spec": 1
   },
   {
    "id": "s1_out_norm",
    "label": "output_norm(norm_fwd)",
    "sub": "RMSNorm 5120 (norm_forward)",
    "kind": "norm",
    "col": 0,
    "row": 27,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/deepseek.py:267",
    "sp": 1
   },
   {
    "id": "s5_draft_topk",
    "label": "deep_select.topk",
    "sub": "force_topk 截断 logits",
    "kind": "topk",
    "col": 5,
    "row": 27,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:327",
    "spec": 1
   },
   {
    "id": "s1_gather_sel",
    "label": "gather_tl (selected)",
    "sub": "采样选行（prefill 亦用）",
    "kind": "ops",
    "col": 0,
    "row": 28,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:406",
    "sp": 1
   },
   {
    "id": "s5_draft_sample",
    "label": "fused_sample_tl",
    "sub": "draft 采样（tag=mtp）",
    "kind": "ops",
    "col": 5,
    "row": 28,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:334",
    "spec": 1
   },
   {
    "id": "s1_lm_gemm",
    "label": "bf16_gemm_nt",
    "sub": "LM head GEMM→logits",
    "kind": "gemm",
    "col": 0,
    "row": 29,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/sampler_utils.py:29",
    "wt": "lm_head",
    "sp": 1
   },
   {
    "id": "s5_mtp_store",
    "label": "store_mtp_info_tl",
    "sub": "写 mtp_info_pool（供下轮验证）",
    "kind": "cache",
    "col": 5,
    "row": 29,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:346",
    "spec": 1
   },
   {
    "id": "s5_prep_verify",
    "label": "prepare_verification_input",
    "sub": "decode 验证输入打包",
    "kind": "ops",
    "col": 5,
    "row": 30,
    "tag": "decode · 采样（图外）",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:417",
    "spec": 1
   },
   {
    "id": "s5_main_topk",
    "label": "deep_select.topk",
    "sub": "force_topk 截断（prefill 同）",
    "kind": "topk",
    "col": 5,
    "row": 31,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/sampler_utils.py:166",
    "spec": 1,
    "tag": "采样（图外）"
   },
   {
    "id": "s5_remap",
    "label": "remap_draft_topk_tl",
    "sub": "draft topk 空间→当前 topk 空间",
    "kind": "ops",
    "col": 5,
    "row": 32,
    "tag": "decode · 采样（图外）",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/sampler_utils.py:173",
    "spec": 1
   },
   {
    "id": "s5_main_sample",
    "label": "fused_sample_tl",
    "sub": "rejection 采样（is_verify）",
    "kind": "ops",
    "col": 5,
    "row": 33,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/sampler_utils.py:185",
    "spec": 1,
    "tag": "采样（图外）"
   },
   {
    "id": "s5_bitmask",
    "label": "apply_token_bitmask",
    "sub": "结构化输出掩码（可选）",
    "kind": "ops",
    "col": 1,
    "row": 34,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:385",
    "spec": 1,
    "tag": "采样（图外）"
   },
   {
    "id": "s5_sum_smaller",
    "label": "get_sum_smaller_probs",
    "sub": "sum_smaller_probs（可选）",
    "kind": "ops",
    "col": 2,
    "row": 34,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:577",
    "spec": 1,
    "tag": "采样（图外）"
   },
   {
    "id": "s5_accept",
    "label": "get_accept_result_tl",
    "sub": "接受决策+confidence 统计",
    "kind": "ops",
    "col": 5,
    "row": 34,
    "tag": "decode · 采样（图外）",
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:528",
    "spec": 1
   },
   {
    "id": "s5_map_lookup",
    "label": "map_lookup_tl",
    "sub": "候选→vocab id/logprob 反查",
    "kind": "ops",
    "col": 5,
    "row": 35,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:518",
    "spec": 1,
    "tag": "采样（图外）"
   },
   {
    "id": "s5_finalize",
    "label": "finalize_sampling_tl",
    "sub": "token/logprob/统计落盘",
    "kind": "ops",
    "col": 5,
    "row": 36,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:598",
    "spec": 1,
    "tag": "采样（图外）"
   },
   {
    "id": "s1_logits",
    "label": "logits",
    "sub": "输出占位 [n,vocab] fp32",
    "kind": "io",
    "col": 0,
    "row": 37,
    "tag": "io",
    "sp": 1,
    "out": 1
   }
  ],
  "edges": [
   {
    "from": "s1_input_ids",
    "to": "s1_embed",
    "tone": "default"
   },
   {
    "from": "s1_embed",
    "to": "s1_expand",
    "tone": "default"
   },
   {
    "from": "s1_hc_post",
    "to": "s1_pre_apply_mix",
    "tone": "default"
   },
   {
    "from": "s1_pre_apply_mix",
    "to": "s1_out_norm",
    "tone": "default"
   },
   {
    "from": "s1_out_norm",
    "to": "s1_gather_sel",
    "tone": "default"
   },
   {
    "from": "s1_gather_sel",
    "to": "s1_lm_gemm",
    "tone": "default",
    "label": "hidden_states [n,5120]"
   },
   {
    "from": "s1_lm_gemm",
    "to": "s1_logits",
    "tone": "default"
   },
   {
    "from": "s1_dflash_store",
    "to": "s1_dproj",
    "tone": "default"
   },
   {
    "from": "s1_dproj",
    "to": "s1_dproj_norm",
    "tone": "default"
   },
   {
    "from": "s1_dproj_norm",
    "to": "s1_main_kv_proj",
    "tone": "default"
   },
   {
    "from": "s1_main_kv_proj",
    "to": "s1_upd_main_cache",
    "tone": "default"
   },
   {
    "from": "s1_upd_main_cache",
    "to": "s1_dflash_layers",
    "tone": "default"
   },
   {
    "from": "s2_expand",
    "to": "s2_mega_mhc",
    "tone": "default"
   },
   {
    "from": "s2_cur_hidden_proj",
    "to": "s2_compress_decode",
    "tone": "default"
   },
   {
    "from": "s2_compress_decode",
    "to": "s2_ca_store",
    "tone": "default"
   },
   {
    "from": "s2_mega_mhc",
    "to": "s2_v41f_qkv",
    "tone": "default"
   },
   {
    "from": "s2_v41f_qkv",
    "to": "s2_cur_hidden_proj",
    "tone": "kv"
   },
   {
    "from": "s2_q_a_kv_swa_proj",
    "to": "s2_q_a_norm",
    "tone": "default"
   },
   {
    "from": "s2_q_a_norm",
    "to": "s2_q_b_proj",
    "tone": "default"
   },
   {
    "from": "s2_compress_prefill",
    "to": "s2_ca_store",
    "tone": "kv"
   },
   {
    "from": "s2_shared_kv_proj",
    "to": "s2_compress_decode",
    "tone": "special"
   },
   {
    "from": "s2_gather_c1",
    "to": "s2_ca_store",
    "tone": "kv"
   },
   {
    "from": "s3_kvswa_store",
    "to": "s3_swa_store",
    "tone": "default"
   },
   {
    "from": "s3_swa_store",
    "to": "s3_load_ca",
    "tone": "default"
   },
   {
    "from": "s3_load_ca",
    "to": "s3_load_swa",
    "tone": "default"
   },
   {
    "from": "s3_load_swa",
    "to": "s3_kv_index_cat",
    "tone": "default"
   },
   {
    "from": "s3_idxq_quant",
    "to": "s3_kproj",
    "tone": "default"
   },
   {
    "from": "s3_kproj",
    "to": "s3_idxk_store",
    "tone": "default"
   },
   {
    "from": "s3_idxk_store",
    "to": "s3_load_ica",
    "tone": "default"
   },
   {
    "from": "s3_load_ica",
    "to": "s3_convert_idx",
    "tone": "default"
   },
   {
    "from": "s3_meta_paged",
    "to": "s3_mqa_paged_dc",
    "tone": "default"
   },
   {
    "from": "s3_mqa_paged_dc",
    "to": "s3_topk",
    "tone": "default"
   },
   {
    "from": "s3_attn_fused",
    "to": "s3_v41f_wv_o",
    "tone": "default"
   },
   {
    "from": "s3_idxq_quant",
    "to": "s3_mqa_paged_dc",
    "tone": "kv"
   },
   {
    "from": "s3_idxq_quant",
    "to": "s3_mqa_dense_pf",
    "tone": "kv"
   },
   {
    "from": "s3_load_ica",
    "to": "s3_mqa_sparse_pf",
    "tone": "kv"
   },
   {
    "from": "s3_meta_paged_sparse",
    "to": "s3_mqa_paged_sp",
    "tone": "kv"
   },
   {
    "from": "s3_meta_sparse",
    "to": "s3_mqa_sparse_pf",
    "tone": "kv"
   },
   {
    "from": "s3_mqa_dense_pf",
    "to": "s3_topk",
    "tone": "kv"
   },
   {
    "from": "s3_mqa_sparse_pf",
    "to": "s3_topk",
    "tone": "kv"
   },
   {
    "from": "s3_mqa_paged_sp",
    "to": "s3_topk",
    "tone": "kv"
   },
   {
    "from": "s3_topk",
    "to": "s3_restore_cand",
    "tone": "kv"
   },
   {
    "from": "s3_topk",
    "to": "s3_convert_idx",
    "tone": "kv"
   },
   {
    "from": "s3_convert_idx",
    "to": "s3_attn_fused",
    "tone": "kv"
   },
   {
    "from": "s3_restore_cand",
    "to": "s3_attn_fused",
    "tone": "kv"
   },
   {
    "from": "s3_load_ca",
    "to": "s3_attn_fused",
    "tone": "kv"
   },
   {
    "from": "s3_load_swa",
    "to": "s3_attn_fused",
    "tone": "kv"
   },
   {
    "from": "s3_attn_fused",
    "to": "s3_wv_einsum",
    "tone": "kv"
   },
   {
    "from": "s3_attn_fused",
    "to": "s3_ctx_cast",
    "tone": "default"
   },
   {
    "from": "s3_wv_einsum",
    "to": "s3_out_proj",
    "tone": "default"
   },
   {
    "from": "s4_dispatch",
    "to": "s4_gate_up",
    "tone": "default"
   },
   {
    "from": "s4_gate_up",
    "to": "s4_swiglu",
    "tone": "default"
   },
   {
    "from": "s4_swiglu",
    "to": "s4_down",
    "tone": "default"
   },
   {
    "from": "s4_down",
    "to": "s4_combine",
    "tone": "default"
   },
   {
    "from": "s4_shared_up",
    "to": "s4_shared_swiglu",
    "tone": "default"
   },
   {
    "from": "s4_shared_swiglu",
    "to": "s4_shared_down",
    "tone": "default"
   },
   {
    "from": "s4_gate",
    "to": "s4_dispatch",
    "tone": "expert"
   },
   {
    "from": "s4_shared_down",
    "to": "s4_combine",
    "tone": "shared"
   },
   {
    "from": "s4_gate",
    "to": "s4_mega_moe_fp8",
    "tone": "special"
   },
   {
    "from": "s5_yoco_compact",
    "to": "s5_yoco_full_kv",
    "tone": "default"
   },
   {
    "from": "s5_yoco_full_kv",
    "to": "s5_cp_ag",
    "tone": "default"
   },
   {
    "from": "s5_cp_ag",
    "to": "s5_gather_mirror",
    "tone": "default"
   },
   {
    "from": "s5_cand_max",
    "to": "s5_cand_topk",
    "tone": "default"
   },
   {
    "from": "s5_cand_topk",
    "to": "s5_block_cand",
    "tone": "default"
   },
   {
    "from": "s5_block_cand",
    "to": "s5_cand_lens",
    "tone": "default"
   },
   {
    "from": "s5_draft_embed",
    "to": "s5_draft_attn_norm",
    "tone": "default"
   },
   {
    "from": "s5_draft_attn_norm",
    "to": "s5_draft_qkv",
    "tone": "default"
   },
   {
    "from": "s5_draft_qkv",
    "to": "s5_draft_kv_store",
    "tone": "default"
   },
   {
    "from": "s5_draft_kv_store",
    "to": "s5_draft_attn",
    "tone": "default"
   },
   {
    "from": "s5_draft_attn",
    "to": "s5_draft_wv_o",
    "tone": "default"
   },
   {
    "from": "s5_draft_wv_o",
    "to": "s5_draft_ffn_norm",
    "tone": "default"
   },
   {
    "from": "s5_draft_ffn_norm",
    "to": "s5_draft_moe",
    "tone": "default"
   },
   {
    "from": "s5_draft_hc_post",
    "to": "s5_draft_mix",
    "tone": "default"
   },
   {
    "from": "s5_draft_mix",
    "to": "s5_post_norm",
    "tone": "default"
   },
   {
    "from": "s5_post_norm",
    "to": "s5_logits_next",
    "tone": "default"
   },
   {
    "from": "s5_logits_next",
    "to": "s5_markov_w1",
    "tone": "default"
   },
   {
    "from": "s5_markov_w1",
    "to": "s5_markov_w2",
    "tone": "default"
   },
   {
    "from": "s5_markov_w2",
    "to": "s5_conf_head",
    "tone": "default"
   },
   {
    "from": "s5_conf_head",
    "to": "s5_draft_topk",
    "tone": "default"
   },
   {
    "from": "s5_draft_topk",
    "to": "s5_draft_sample",
    "tone": "default"
   },
   {
    "from": "s5_draft_sample",
    "to": "s5_mtp_store",
    "tone": "default"
   },
   {
    "from": "s5_prep_verify",
    "to": "s5_main_topk",
    "tone": "default"
   },
   {
    "from": "s5_main_topk",
    "to": "s5_remap",
    "tone": "default"
   },
   {
    "from": "s5_remap",
    "to": "s5_main_sample",
    "tone": "default"
   },
   {
    "from": "s5_main_sample",
    "to": "s5_accept",
    "tone": "default"
   },
   {
    "from": "s5_accept",
    "to": "s5_map_lookup",
    "tone": "default"
   },
   {
    "from": "s5_map_lookup",
    "to": "s5_finalize",
    "tone": "default"
   },
   {
    "from": "s5_draft_moe",
    "to": "s5_draft_hc_post",
    "tone": "special"
   },
   {
    "from": "s5_markov_w1",
    "to": "s5_conf_head",
    "tone": "special"
   },
   {
    "from": "s5_markov_w2",
    "to": "s5_draft_topk",
    "tone": "default"
   },
   {
    "from": "s5_mtp_store",
    "to": "s5_prep_verify",
    "tone": "special"
   },
   {
    "from": "s5_main_sample",
    "to": "s5_map_lookup",
    "tone": "default"
   },
   {
    "from": "s5_accept",
    "to": "s5_finalize",
    "tone": "special"
   },
   {
    "from": "s1_expand",
    "to": "s2_expand",
    "tone": "default"
   },
   {
    "from": "s4_combine",
    "to": "s1_hc_post",
    "tone": "default"
   },
   {
    "from": "s2_v41f_qkv",
    "to": "s1_dflash_store",
    "tone": "default"
   },
   {
    "from": "s2_mega_mhc",
    "to": "s2_q_a_kv_swa_proj",
    "tone": "default"
   },
   {
    "from": "s2_q_b_proj",
    "to": "s2_q_b_rope",
    "tone": "default"
   },
   {
    "from": "s2_v41f_qkv",
    "to": "s2_kv_swa_proj",
    "tone": "default"
   },
   {
    "from": "s2_mega_mhc",
    "to": "s2_shared_kv_proj",
    "tone": "default"
   },
   {
    "from": "s2_cur_hidden_proj",
    "to": "s2_compress_prefill",
    "tone": "default"
   },
   {
    "from": "s2_cur_hidden_proj",
    "to": "s2_gather_c1",
    "tone": "default"
   },
   {
    "from": "s2_mega_mhc",
    "to": "s2_big_fuse",
    "tone": "default"
   },
   {
    "from": "s2_big_fuse",
    "to": "s2_prenorm_gemm",
    "tone": "default"
   },
   {
    "from": "s2_prenorm_gemm",
    "to": "s2_reduce_norm",
    "tone": "default"
   },
   {
    "from": "s2_reduce_norm",
    "to": "s2_split_mixes",
    "tone": "default"
   },
   {
    "from": "s2_split_mixes",
    "to": "s2_sinkhorn",
    "tone": "default"
   },
   {
    "from": "s2_sinkhorn",
    "to": "s2_per_token_cast",
    "tone": "default"
   },
   {
    "from": "s2_v41f_qkv",
    "to": "s3_kvswa_store",
    "tone": "default"
   },
   {
    "from": "s2_q_b_proj",
    "to": "s3_idxq_quant",
    "tone": "default"
   },
   {
    "from": "s2_cur_hidden_proj",
    "to": "s3_kproj",
    "tone": "default"
   },
   {
    "from": "s2_ca_store",
    "to": "s3_load_ca",
    "tone": "default"
   },
   {
    "from": "s3_idxk_store",
    "to": "s3_meta_sparse",
    "tone": "default"
   },
   {
    "from": "s3_idxk_store",
    "to": "s3_meta_paged",
    "tone": "default"
   },
   {
    "from": "s3_idxk_store",
    "to": "s3_meta_paged_sparse",
    "tone": "default"
   },
   {
    "from": "s3_convert_idx",
    "to": "s3_attn_kvcache",
    "tone": "default"
   },
   {
    "from": "s3_convert_idx",
    "to": "s3_attn_sparse",
    "tone": "default"
   },
   {
    "from": "s3_attn_kvcache",
    "to": "s3_wv_einsum",
    "tone": "default"
   },
   {
    "from": "s3_attn_sparse",
    "to": "s3_wv_einsum",
    "tone": "default"
   },
   {
    "from": "s3_ctx_cast",
    "to": "s3_wv_einsum",
    "tone": "default"
   },
   {
    "from": "s3_out_proj",
    "to": "s4_gate",
    "tone": "default"
   },
   {
    "from": "s3_out_proj",
    "to": "s4_shared_up",
    "tone": "default"
   },
   {
    "from": "s3_v41f_wv_o",
    "to": "s4_gate",
    "tone": "default"
   },
   {
    "from": "s4_gate",
    "to": "s4_mega_moe_bf16",
    "tone": "default"
   },
   {
    "from": "s4_gate",
    "to": "s4_grouped_bf16",
    "tone": "default"
   },
   {
    "from": "s2_ca_store",
    "to": "s5_yoco_compact",
    "tone": "default"
   },
   {
    "from": "s3_topk",
    "to": "s5_cand_max",
    "tone": "default"
   },
   {
    "from": "s1_dflash_layers",
    "to": "s5_draft_embed",
    "tone": "default"
   },
   {
    "from": "s5_main_sample",
    "to": "s5_bitmask",
    "tone": "default"
   },
   {
    "from": "s5_main_sample",
    "to": "s5_sum_smaller",
    "tone": "default"
   }
  ],
  "back": [
   {
    "from": "s2_ca_store",
    "to": "s2_mega_mhc"
   }
  ],
  "loop": {
   "from": "s4_combine",
   "to": "s2_mega_mhc",
   "label": "×40"
  },
  "lanes": 8,
  "rows": 38
 }
};
