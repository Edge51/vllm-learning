window.MAP_DATA = {
 "vllm": {
  "name": "vLLM + Ascend NPU",
  "pre": [
   {
    "id": "model_input_ids",
    "label": "input_ids",
    "sub": "[n] int32",
    "kind": "io",
    "col": 0,
    "row": 0
   },
   {
    "id": "model_embed",
    "label": "embed_tokens",
    "sub": "vocab→[n,5120]",
    "kind": "ops",
    "col": 0,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1185,1478",
    "row": 1
   },
   {
    "id": "model_hc_expand",
    "label": "hc_expand",
    "sub": "[n,1,5120]→[n,3,5120]",
    "kind": "ops",
    "col": 0,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1985-1987",
    "row": 2
   },
   {
    "id": "model_pre_mix",
    "label": "pre_mix 初始化",
    "sub": "zeros; [:,0]=1.0",
    "kind": "ops",
    "col": 0,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1986-1987",
    "row": 3
   }
  ],
  "post": [
   {
    "id": "model_aux_mean",
    "label": "aux 层均值",
    "sub": "pre-MoE 均值→MTP(dspark)",
    "kind": "ops",
    "col": 0,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:2013",
    "row": 0
   },
   {
    "id": "model_hc_collapse",
    "label": "hc_collapse",
    "sub": "Σ pre_mix·x (mul+sum)",
    "kind": "add",
    "col": 0,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:2066,1069-1070",
    "row": 1
   },
   {
    "id": "model_final_norm",
    "label": "final RMSNorm",
    "sub": "npu_rms_norm [n,5120]",
    "kind": "norm",
    "col": 0,
    "ev": "vllm-ascend/vllm_ascend/ops/layernorm.py:108; vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:2069",
    "row": 2
   },
   {
    "id": "model_lm_head",
    "label": "lm_head",
    "sub": "[n,5120]→[n,V/TP]",
    "kind": "gemm",
    "col": 0,
    "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:2318; vllm-ascend/vllm_ascend/ops/vocab_parallel_embedding.py:584-590",
    "wt": "lm_head",
    "row": 3
   },
   {
    "id": "model_logits_gather",
    "label": "logits TP 归并",
    "sub": "all_gather / lmheadTP",
    "kind": "comm",
    "col": 0,
    "ev": "vllm-ascend/vllm_ascend/ops/vocab_parallel_embedding.py:625-641",
    "row": 4
   },
   {
    "id": "model_logits",
    "label": "logits",
    "sub": "[n,129280] fp32",
    "kind": "io",
    "col": 0,
    "tag": "io",
    "row": 5
   }
  ],
  "side": [
   {
    "title": "Engram(启用时)",
    "nodes": [
     {
      "id": "model_eg_mask",
      "label": "engram dead_mask",
      "sub": "sentinel 屏蔽+padding",
      "kind": "ops",
      "col": 1,
      "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1550-1557",
      "row": 0
     },
     {
      "id": "model_eg_req",
      "label": "engram req 索引",
      "sub": "triton _engram_req_index_kernel",
      "kind": "ops",
      "col": 1,
      "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/engram/hash_state.py:111-113",
      "row": 1
     },
     {
      "id": "model_eg_hash",
      "label": "engram hash ids",
      "sub": "triton _hash_ids_kernel",
      "kind": "ops",
      "col": 1,
      "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/engram/hash_state.py:121-123",
      "row": 2
     },
     {
      "id": "model_eg_gather",
      "label": "hash EDP all_gather",
      "sub": "dp 组 gather 哈希行",
      "kind": "comm",
      "col": 1,
      "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/engram/parallel.py:61-76",
      "row": 3
     },
     {
      "id": "model_eg_lookup",
      "label": "engram lookup",
      "sub": "gather+dequant int8",
      "kind": "ops",
      "col": 1,
      "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/engram/embedding.py:601-626; vllm-ascend/vllm_ascend/ops/triton/engram_lookup.py:62",
      "row": 4
     },
     {
      "id": "model_eg_wkv",
      "label": "engram wkv",
      "sub": "[n,(3+1)*5120] Linear",
      "kind": "gemm",
      "col": 1,
      "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/engram/layer.py:28-46",
      "wt": "engram.wkv",
      "row": 5
     },
     {
      "id": "model_eg_gate",
      "label": "fused_engram_gate",
      "sub": "triton q·k 门控注入",
      "kind": "act",
      "col": 1,
      "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/engram/layer.py:50; vllm-ascend/vllm_ascend/ops/triton/engram_gate.py:51",
      "row": 6
     },
     {
      "id": "model_eg_inject",
      "label": "Engram 注入",
      "sub": "hidden[:n]+=gated 行",
      "kind": "add",
      "col": 1,
      "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:2038-2043",
      "row": 7
     }
    ],
    "chains": [
     [
      "model_eg_mask",
      "model_eg_req",
      "model_eg_hash",
      "model_eg_gather",
      "model_eg_lookup",
      "model_eg_wkv",
      "model_eg_gate",
      "model_eg_inject"
     ]
    ]
   },
   {
    "title": "采样(图外)",
    "nodes": [
     {
      "id": "model_sp_mask",
      "label": "sampling_mask",
      "sub": "triton 打包 mask",
      "kind": "ops",
      "col": 2,
      "ev": "vllm-ascend/vllm_ascend/ops/triton/sample/sampling_mask.py:69",
      "row": 0
     },
     {
      "id": "model_sp_cat",
      "label": "categorical_sample",
      "sub": "triton 分类采样",
      "kind": "ops",
      "col": 2,
      "ev": "vllm-ascend/vllm_ascend/ops/triton/sample/categorical_sample.py:309",
      "row": 1
     },
     {
      "id": "model_sp_logprob",
      "label": "fill_logprob_token_ids",
      "sub": "triton logprob 回填",
      "kind": "ops",
      "col": 2,
      "ev": "vllm-ascend/vllm_ascend/ops/triton/sample/fill_logprob_token_idx.py:66",
      "row": 2
     }
    ],
    "chains": [
     [
      "model_sp_mask",
      "model_sp_cat",
      "model_sp_logprob"
     ]
    ]
   }
  ],
  "layer": {
   "title": "DecoderLayer × 40",
   "summary": "② 层内 mHC+投影+RoPE/量化 → ③ DSA 索引/缓存/注意力/O 投影 → ④ MoE+共享专家",
   "sections": [
    {
     "id": "layer_proj",
     "title": "② 层内 mHC+投影+RoPE/量化（逐层）",
     "summary": "decode 逐 token：npu_hc_pre_v3→attn_norm→Q/KV 投影(量化→matmul)→RoPE；C1/C2 压缩（C2 含 softmax 门控池化）；indexer K 源层写缓存、Q/权重投影",
     "cols": [
      "mHC pre+norm",
      "Q 投影链",
      "KV latent 链",
      "Compressor(C2)",
      "Indexer K(源层)",
      "Indexer Q/权重"
     ],
     "nodes": [
      {
       "id": "lp_hcpre",
       "label": "npu_hc_pre_v3",
       "sub": "attn mix→x/post/comb/pre",
       "kind": "ops",
       "col": 0,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1072-1083",
       "row": 0
      },
      {
       "id": "lp_attn_norm",
       "label": "attn RMSNorm",
       "sub": "npu_rms_norm [n,5120]",
       "kind": "norm",
       "col": 0,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1124; vllm-ascend/vllm_ascend/ops/layernorm.py:108",
       "row": 1
      },
      {
       "id": "lp_sp_gather",
       "label": "sp_all_gather",
       "sub": "仅 SP 模式",
       "kind": "comm",
       "col": 0,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1126",
       "row": 2
      },
      {
       "id": "lp_wqa_q",
       "label": "cv_wq_a.quantize",
       "sub": "npu_dynamic_mx_quant FP8",
       "kind": "quant",
       "col": 1,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:572; vllm-ascend/vllm_ascend/ops/cv_linear.py:122-128",
       "row": 0
      },
      {
       "id": "lp_wqa_mm",
       "label": "cv_wq_a.matmul",
       "sub": "npu_quant_matmul→[n,1536]",
       "kind": "gemm",
       "col": 1,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:582; vllm-ascend/vllm_ascend/ops/cv_linear.py:154",
       "wt": "attn.wq_a",
       "row": 1
      },
      {
       "id": "lp_qnorm",
       "label": "q_norm",
       "sub": "npu_rms_norm 1536",
       "kind": "norm",
       "col": 1,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:592",
       "row": 2
      },
      {
       "id": "lp_wqb_q",
       "label": "cv_wq_b.quantize",
       "sub": "npu_dynamic_mx_quant",
       "kind": "quant",
       "col": 1,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:593",
       "row": 3
      },
      {
       "id": "lp_wqb_mm",
       "label": "cv_wq_b.matmul",
       "sub": "npu_quant_matmul→[n,32,128]",
       "kind": "gemm",
       "col": 1,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:606",
       "wt": "attn.wq_b",
       "row": 4
      },
      {
       "id": "lp_qrope",
       "label": "q RoPE",
       "sub": "inplace_partial_rotary_mul",
       "kind": "rope",
       "col": 1,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:475; vllm-ascend/vllm_ascend/device/device_op.py:217-231",
       "row": 5
      },
      {
       "id": "lp_wkv_q",
       "label": "cv_wkv.quantize",
       "sub": "npu_dynamic_mx_quant",
       "kind": "quant",
       "col": 2,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:580",
       "row": 0
      },
      {
       "id": "lp_wkv_mm",
       "label": "cv_wkv.matmul",
       "sub": "npu_quant_matmul→[n,128]",
       "kind": "gemm",
       "col": 2,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:590",
       "wt": "attn.wkv",
       "row": 1
      },
      {
       "id": "lp_kvnorm",
       "label": "kv_norm",
       "sub": "npu_rms_norm 128",
       "kind": "norm",
       "col": 2,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:602",
       "row": 2
      },
      {
       "id": "lp_kvrope",
       "label": "k RoPE",
       "sub": "inplace_partial_rotary_mul",
       "kind": "rope",
       "col": 2,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:603",
       "row": 3
      },
      {
       "id": "lp_swa_write",
       "label": "SWA cache 写",
       "sub": "A5: kv_compress_epilog_v2(win)",
       "kind": "cache",
       "col": 2,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:414,326-346; vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py:303-321",
       "row": 4
      },
      {
       "id": "lp_f32",
       "label": "x.float()",
       "sub": "C2 输入转 fp32",
       "kind": "ops",
       "col": 3,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:634",
       "row": 0
      },
      {
       "id": "lp_cwkv",
       "label": "compressor.wkv",
       "sub": "Linear [n,128] fp32",
       "kind": "gemm",
       "col": 3,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:638; vllm-ascend/vllm_ascend/models/deepseek_v41/compressor.py:23",
       "wt": "compressor.wkv",
       "row": 1
      },
      {
       "id": "lp_cwg",
       "label": "compressor.wgate",
       "sub": "Linear [n,128] fp32",
       "kind": "gemm",
       "col": 3,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:639; vllm-ascend/vllm_ascend/models/deepseek_v41/compressor.py:26",
       "wt": "compressor.wgate",
       "row": 2
      },
      {
       "id": "lp_pool",
       "label": "compressor_from_projected",
       "sub": "triton 门控池化+ring 写",
       "kind": "softmax",
       "col": 3,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:640; vllm-ascend/vllm_ascend/models/deepseek_v41/compressor.py:57-74; vllm-ascend/vllm_ascend/ops/triton/compressor/compressor_triton.py:737",
       "row": 3
      },
      {
       "id": "lp_cnorm",
       "label": "pooled norm",
       "sub": "npu_rms_norm 128",
       "kind": "norm",
       "col": 3,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/compressor.py:74",
       "row": 4
      },
      {
       "id": "lp_wk",
       "label": "indexer.wk",
       "sub": "Linear [n,64] bf16",
       "kind": "gemm",
       "col": 4,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:153,105-110",
       "wt": "indexer.wk",
       "row": 0
      },
      {
       "id": "lp_knorm",
       "label": "indexer k_norm",
       "sub": "npu_rms_norm 64",
       "kind": "norm",
       "col": 4,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:153",
       "row": 1
      },
      {
       "id": "lp_krope",
       "label": "indexer k RoPE",
       "sub": "inplace_partial_rotary_mul",
       "kind": "rope",
       "col": 4,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:154",
       "row": 2
      },
      {
       "id": "lp_kquant",
       "label": "npu_dynamic_quant",
       "sub": "key int8 + scale",
       "kind": "quant",
       "col": 4,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:162",
       "row": 3
      },
      {
       "id": "lp_kscatter",
       "label": "indexer K 写缓存",
       "sub": "npu_scatter_nd_update_sk",
       "kind": "cache",
       "col": 4,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:163-168; vllm-ascend/vllm_ascend/attention/dsa_v41.py:326-346",
       "row": 4
      },
      {
       "id": "lp_fold",
       "label": "fold_indexer_cache_rows",
       "sub": "triton 折叠缓存(A5)",
       "kind": "cache",
       "col": 4,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:159-160; vllm-ascend/vllm_ascend/ops/triton/fold_indexer_cache.py:57",
       "row": 5
      },
      {
       "id": "lp_idxq",
       "label": "indexer.wq_b",
       "sub": "qr→[n,32,64]",
       "kind": "gemm",
       "col": 5,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:211,76-83",
       "wt": "indexer.wq_b",
       "row": 0
      },
      {
       "id": "lp_wproj",
       "label": "weights_proj",
       "sub": "hidden→[n,32]",
       "kind": "gemm",
       "col": 5,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:231-232",
       "wt": "weights_proj",
       "row": 1
      },
      {
       "id": "lp_iqrope",
       "label": "indexer q RoPE",
       "sub": "inplace_partial_rotary_mul",
       "kind": "rope",
       "col": 5,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:229",
       "row": 2
      },
      {
       "id": "lp_iqquant",
       "label": "quantize_indexer_query",
       "sub": "triton int8; A5:mxfp4",
       "kind": "quant",
       "col": 5,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:234-237; vllm-ascend/vllm_ascend/ops/triton/quantize_indexer_query.py:105; vllm-ascend/vllm_ascend/ops/triton/quantize_mxfp4_indexer.py:187",
       "row": 3
      },
      {
       "id": "lp_prologue",
       "label": "indexer_prologue_qw",
       "sub": "融合QW+rope+quant",
       "kind": "gemm",
       "col": 5,
       "tag": "alt(Flash 形状融合路径)",
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:101-103",
       "wt": "indexer(fused Q/W)",
       "row": 4
      }
     ],
     "chains": [
      [
       "lp_hcpre",
       "lp_attn_norm",
       "lp_sp_gather"
      ],
      [
       "lp_wqa_q",
       "lp_wqa_mm",
       "lp_qnorm",
       "lp_wqb_q",
       "lp_wqb_mm",
       "lp_qrope"
      ],
      [
       "lp_wkv_q",
       "lp_wkv_mm",
       "lp_kvnorm",
       "lp_kvrope",
       "lp_swa_write"
      ],
      [
       "lp_f32",
       "lp_cwkv",
       "lp_cwg",
       "lp_pool",
       "lp_cnorm"
      ],
      [
       "lp_wk",
       "lp_knorm",
       "lp_krope",
       "lp_kquant",
       "lp_kscatter",
       "lp_fold"
      ],
      [
       "lp_idxq",
       "lp_wproj",
       "lp_iqrope",
       "lp_iqquant"
      ]
     ],
     "edges": [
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
       "to": "lp_wqb_q",
       "tone": "default"
      },
      {
       "from": "lp_wqb_mm",
       "to": "lp_qrope",
       "tone": "default"
      },
      {
       "from": "lp_qnorm",
       "to": "lp_idxq",
       "label": "qr 复用",
       "tone": "special"
      },
      {
       "from": "lp_attn_norm",
       "to": "lp_wproj",
       "label": "aux 流",
       "tone": "special"
      },
      {
       "from": "lp_cwkv",
       "to": "lp_pool",
       "label": "kv",
       "tone": "kv"
      },
      {
       "from": "lp_cwg",
       "to": "lp_pool",
       "label": "scores",
       "tone": "default"
      },
      {
       "from": "lp_pool",
       "to": "lp_cnorm",
       "tone": "default"
      },
      {
       "from": "lp_cnorm",
       "to": "lp_wk",
       "label": "latent",
       "tone": "kv"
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
       "tone": "kv"
      }
     ],
     "ncols": 6,
     "rows": 6
    },
    {
     "id": "dsa",
     "title": "③ DSA 索引/缓存/注意力/O 投影",
     "summary": "QLI topk→prepare indices→稀疏 MLA(decode PA_BBND,prefill TND)→逆RoPE→wo_a(分组)→wo_b→hc_post；A5 打包缓存走 kv_compress_epilog_v2 + mixed_quant_sparse_flash_mla",
     "cols": [
      "Indexer 选择",
      "缓存写(A5)",
      "稀疏 MLA",
      "逆RoPE+O 投影",
      "hc_post/残差"
     ],
     "nodes": [
      {
       "id": "ds_qli_meta",
       "label": "QLI metadata",
       "sub": "v2_metadata 元数据构建",
       "kind": "ops",
       "col": 0,
       "ev": "vllm-ascend/vllm_ascend/device/device_op.py:84; vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:333-350",
       "row": 0
      },
      {
       "id": "ds_qli",
       "label": "npu_quant_lightning_idx3",
       "sub": "INT8 K topk 候选块",
       "kind": "topk",
       "col": 0,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:351-367",
       "row": 1
      },
      {
       "id": "ds_prep",
       "label": "prepare_indexer_indices",
       "sub": "triton 位置 topk 展开",
       "kind": "ops",
       "col": 0,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py:370-376; vllm-ascend/vllm_ascend/ops/triton/prepare_indexer_indices.py:213",
       "row": 2
      },
      {
       "id": "ds_a5_qli",
       "label": "quant_lightning_indexer",
       "sub": "A5 MXFP4 QLI(PA_BBND)",
       "kind": "topk",
       "col": 0,
       "tag": "alt(A5 打包缓存路径)",
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py:82-103",
       "row": 3
      },
      {
       "id": "ds_a5_qsli",
       "label": "A5 QSLI indexer",
       "sub": "quant_sparse_lightning_indexer",
       "kind": "topk",
       "col": 0,
       "tag": "alt(candidate filter 路径)",
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py:156-175",
       "row": 4
      },
      {
       "id": "ds_cmp_write",
       "label": "kv_compress_epilog_v2",
       "sub": "MXFP4 压缩 cache 写",
       "kind": "cache",
       "col": 1,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py:313-321; ops-transformer/attention/kv_compress_epilog/torch_extension/kv_compress_epilog.py:170",
       "row": 0
      },
      {
       "id": "ds_idx_write",
       "label": "write_mxfp4_indexer_cache",
       "sub": "triton MXFP4 写",
       "kind": "cache",
       "col": 1,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py:329; vllm-ascend/vllm_ascend/ops/triton/quantize_mxfp4_indexer.py:213",
       "row": 1
      },
      {
       "id": "ds_win",
       "label": "build_window_indices",
       "sub": "triton 窗口索引",
       "kind": "ops",
       "col": 1,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py:239; vllm-ascend/vllm_ascend/ops/triton/build_window_indices.py:45",
       "row": 2
      },
      {
       "id": "ds_slot",
       "label": "build_packed_slot_mapping",
       "sub": "triton A5 槽位映射",
       "kind": "ops",
       "col": 1,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py:335; vllm-ascend/vllm_ascend/ops/triton/packed_cache_slot_mapping.py:67",
       "row": 3
      },
      {
       "id": "ds_smla_meta",
       "label": "sparse_flash_mla_metadata",
       "sub": "CANN 元数据构建",
       "kind": "ops",
       "col": 2,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:1543-1677; ops-transformer/attention/sparse_flash_mla/torch_extension/sparse_flash_mla.py:56",
       "row": 0
      },
      {
       "id": "ds_smla",
       "label": "npu_sparse_flash_mla",
       "sub": "decode PA_BBND; prefill TND",
       "kind": "attn",
       "col": 2,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:778-803; ops-transformer/attention/sparse_flash_mla/torch_extension/sparse_flash_mla.py:56",
       "row": 1
      },
      {
       "id": "ds_a5_smla",
       "label": "mixed_quant_sparse_mla",
       "sub": "A5 MXFP 混合量化 SMLA",
       "kind": "attn",
       "col": 2,
       "tag": "alt(A5 打包缓存路径)",
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/mixed_quant_attention.py:272-293; ops-transformer/attention/mixed_quant_sparse_flash_mla/torch_extension/mixed_quant_sparse_flash_mla.py:51",
       "row": 2
      },
      {
       "id": "ds_invrope",
       "label": "逆 RoPE",
       "sub": "inplace_partial_rotary_mul",
       "kind": "rope",
       "col": 3,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v41.py:849",
       "row": 0
      },
      {
       "id": "ds_woa",
       "label": "wo_a 分组投影",
       "sub": "npu_transpose_batchmatmul",
       "kind": "gemm",
       "col": 3,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v1.py:2272-2318",
       "wt": "wo_a",
       "row": 1
      },
      {
       "id": "ds_woa_fp8",
       "label": "wo_a FP8 路径",
       "sub": "mx_quant+transpose_quant_bmm",
       "kind": "quant",
       "col": 3,
       "tag": "alt(FP8 attention)",
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v1.py:2274-2287",
       "row": 2
      },
      {
       "id": "ds_wob",
       "label": "wo_b",
       "sub": "RowParallelLinear→[n,5120]",
       "kind": "gemm",
       "col": 3,
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v1.py:2412-2414; vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:496-504",
       "wt": "wo_b",
       "row": 3
      },
      {
       "id": "ds_otp",
       "label": "OTP all_to_all",
       "sub": "oproj TP 交换",
       "kind": "comm",
       "col": 3,
       "tag": "alt(oproj_tp_enable)",
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v1.py:2394",
       "row": 4
      },
      {
       "id": "ds_otp_rs",
       "label": "OTP reduce_scatter",
       "sub": "oproj TP RS 归约",
       "kind": "comm",
       "col": 3,
       "tag": "alt(oproj_tp_enable)",
       "ev": "vllm-ascend/vllm_ascend/attention/dsa_v1.py:2409",
       "row": 5
      },
      {
       "id": "ds_hcpost",
       "label": "npu_hc_post",
       "sub": "attn 残差+comb",
       "kind": "add",
       "col": 4,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1085-1091,1130",
       "row": 0
      },
      {
       "id": "ds_hcpre_ffn",
       "label": "npu_hc_pre_v3",
       "sub": "ffn mix→norm+pre_mix",
       "kind": "ops",
       "col": 4,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1133-1139",
       "row": 1
      },
      {
       "id": "ds_ffn_norm",
       "label": "ffn RMSNorm",
       "sub": "npu_rms_norm",
       "kind": "norm",
       "col": 4,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1140",
       "row": 2
      }
     ],
     "chains": [
      [
       "ds_qli_meta",
       "ds_qli",
       "ds_prep"
      ],
      [
       "ds_cmp_write",
       "ds_idx_write",
       "ds_win",
       "ds_slot"
      ],
      [
       "ds_smla_meta",
       "ds_smla"
      ],
      [
       "ds_invrope",
       "ds_woa",
       "ds_wob"
      ],
      [
       "ds_hcpost",
       "ds_hcpre_ffn",
       "ds_ffn_norm"
      ]
     ],
     "edges": [
      {
       "from": "lp_iqquant",
       "to": "ds_qli",
       "label": "[n,32,64] int8",
       "tone": "kv"
      },
      {
       "from": "lp_kscatter",
       "to": "ds_qli",
       "label": "paged INT8 K",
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
       "from": "ds_prep",
       "to": "ds_smla",
       "label": "compressed indices",
       "tone": "kv"
      },
      {
       "from": "lp_swa_write",
       "to": "ds_smla",
       "label": "SWA PA cache",
       "tone": "kv"
      },
      {
       "from": "ds_cmp_write",
       "to": "ds_smla",
       "label": "cmp MXFP4 cache",
       "tone": "kv"
      },
      {
       "from": "ds_win",
       "to": "ds_smla",
       "label": "ori indices",
       "tone": "kv"
      },
      {
       "from": "ds_smla",
       "to": "ds_invrope",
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
       "from": "ds_wob",
       "to": "ds_hcpost",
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
      }
     ],
     "ncols": 5,
     "rows": 6
    },
    {
     "id": "moe",
     "title": "④ MoE+共享专家（逐调用）",
     "summary": "gate Linear→sqrtsoftplus+bias topk→分发(MC2/AllGather/AllToAllV 变体)→npu_grouped_matmul→npu_swiglu→npu_grouped_matmul→合并→TP 归约；共享专家独立列；muls_add_triton 尾加",
     "cols": [
      "路由",
      "分发",
      "专家 GEMM",
      "合并/归约",
      "共享专家",
      "输出"
     ],
     "nodes": [
      {
       "id": "mo_gate",
       "label": "gate Linear",
       "sub": "MatMulV3→[n,384] fp32",
       "kind": "gemm",
       "col": 0,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:251-259; vllm-ascend/vllm_ascend/ops/fused_moe/gate_linear.py:99-126",
       "wt": "gate",
       "row": 0
      },
      {
       "id": "mo_topk",
       "label": "moe_gating_top_k_hash",
       "sub": "sqrtsoftplus+bias+topk+renorm",
       "kind": "topk",
       "col": 0,
       "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/router/fused_topk_router.py:286-306; ops-transformer/moe/moe_gating_top_k/op_host/moe_gating_top_k_def.cpp:18",
       "row": 1
      },
      {
       "id": "mo_topk2",
       "label": "npu_moe_gating_top_k",
       "sub": "CANN 非hash 回退",
       "kind": "topk",
       "col": 0,
       "tag": "alt",
       "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/router/fused_topk_router.py:326-338",
       "row": 2
      },
      {
       "id": "mo_topk3",
       "label": "vllm_topk_softplus_sqrt",
       "sub": "torch 回退(CPU/fallback)",
       "kind": "topk",
       "col": 0,
       "tag": "alt",
       "ev": "vllm/vllm/model_executor/layers/fused_moe/router/fused_topk_bias_router.py:236-249",
       "row": 3
      },
      {
       "id": "mo_dispatch",
       "label": "moe_distribute_dispatch_v2",
       "sub": "MC2 alltoallv 分发",
       "kind": "comm",
       "col": 1,
       "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/token_dispatcher.py:259; ops-transformer/mc2/moe_distribute_dispatch/torch_extension/moe_distribute_dispatch.py:97",
       "row": 0
      },
      {
       "id": "mo_initr",
       "label": "npu_moe_init_routing_v2",
       "sub": "AllGather 排序+quant",
       "kind": "ops",
       "col": 1,
       "tag": "alt(AllGather)",
       "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/token_dispatcher.py:445; vllm-ascend/vllm_ascend/device/device_op.py:369-393; ops-transformer/moe/moe_init_routing_v2/op_host/moe_init_routing_v2_def.cpp:18",
       "row": 1
      },
      {
       "id": "mo_permute",
       "label": "npu_moe_token_permute",
       "sub": "AlltoAllV 本地置换",
       "kind": "ops",
       "col": 1,
       "tag": "alt(AllToAllV)",
       "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/token_dispatcher.py:668,779",
       "row": 2
      },
      {
       "id": "mo_mega",
       "label": "mega_moe/ffn_combine",
       "sub": "FUSED_MC2 融合",
       "kind": "ops",
       "col": 1,
       "tag": "alt(FUSED_MC2)",
       "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/moe_comm_method.py:655,712; ops-transformer/mc2/mega_moe",
       "row": 3
      },
      {
       "id": "mo_gmm1",
       "label": "npu_grouped_matmul",
       "sub": "gate_up split_item=2",
       "kind": "gemm",
       "col": 2,
       "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/routed_experts.py:249-257",
       "wt": "experts.gate_up",
       "row": 0
      },
      {
       "id": "mo_swiglu",
       "label": "npu_swiglu",
       "sub": "SiluAndMul(可含 clamp)",
       "kind": "act",
       "col": 2,
       "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/moe_mlp.py:115-119",
       "row": 1
      },
      {
       "id": "mo_gmm2",
       "label": "npu_grouped_matmul",
       "sub": "down 投影",
       "kind": "gemm",
       "col": 2,
       "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/routed_experts.py:312-320",
       "wt": "experts.down",
       "row": 2
      },
      {
       "id": "mo_combine",
       "label": "moe_distribute_combine_v2",
       "sub": "MC2 combine+topk 权重",
       "kind": "comm",
       "col": 3,
       "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/token_dispatcher.py:360-366; ops-transformer/mc2/moe_distribute_combine_v2/op_host/moe_distribute_combine_v2_def.cpp:20",
       "row": 0
      },
      {
       "id": "mo_unperm",
       "label": "npu_moe_token_unpermute",
       "sub": "AllGather 反置换×probs",
       "kind": "ops",
       "col": 3,
       "tag": "alt(AllGather)",
       "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/token_dispatcher.py:473-477; ops-transformer/moe/moe_token_unpermute/op_host/moe_token_unpermute_def.cpp:18",
       "row": 1
      },
      {
       "id": "mo_ar",
       "label": "TP all_reduce",
       "sub": "routed 输出归约(非SP)",
       "kind": "comm",
       "col": 3,
       "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/fused_moe.py:473-487",
       "row": 2
      },
      {
       "id": "mo_sh_gateup",
       "label": "shared gate_up_proj",
       "sub": "MergedColumnParallelLinear",
       "kind": "gemm",
       "col": 4,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:197-204; vllm-ascend/vllm_ascend/ops/fused_moe/shared_experts.py:798",
       "wt": "shared.gate_up",
       "row": 0
      },
      {
       "id": "mo_sh_act",
       "label": "shared npu_swiglu",
       "sub": "AscendSiluAndMul",
       "kind": "act",
       "col": 4,
       "ev": "vllm-ascend/vllm_ascend/ops/activation.py:37-39; vllm-ascend/vllm_ascend/ops/fused_moe/shared_experts.py:801-802",
       "row": 1
      },
      {
       "id": "mo_sh_down",
       "label": "shared down_proj",
       "sub": "RowParallelLinear",
       "kind": "gemm",
       "col": 4,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:205-213; vllm-ascend/vllm_ascend/ops/fused_moe/shared_experts.py:809",
       "wt": "shared.down",
       "row": 2
      },
      {
       "id": "mo_sh_red",
       "label": "shared TP 归约",
       "sub": "all_reduce / reduce_scatter",
       "kind": "comm",
       "col": 4,
       "ev": "vllm-ascend/vllm_ascend/ops/fused_moe/fused_moe.py:444-458; vllm-ascend/vllm_ascend/ops/fused_moe/shared_experts.py:887-904",
       "row": 3
      },
      {
       "id": "mo_muls",
       "label": "muls_add_triton",
       "sub": "routed·scale+shared",
       "kind": "add",
       "col": 5,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:373-381; vllm-ascend/vllm_ascend/ops/triton/mul_add.py:29",
       "row": 0
      },
      {
       "id": "mo_hcpost",
       "label": "npu_hc_post",
       "sub": "ffn 残差+comb",
       "kind": "add",
       "col": 5,
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1146",
       "row": 1
      },
      {
       "id": "mo_out",
       "label": "层输出 hc 流",
       "sub": "[n,3,5120]→下一层",
       "kind": "io",
       "col": 5,
       "tag": "io",
       "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1146-1147",
       "row": 2
      }
     ],
     "chains": [
      [
       "mo_gate",
       "mo_topk"
      ],
      [
       "mo_dispatch"
      ],
      [
       "mo_gmm1",
       "mo_swiglu",
       "mo_gmm2"
      ],
      [
       "mo_combine",
       "mo_ar"
      ],
      [
       "mo_sh_gateup",
       "mo_sh_act",
       "mo_sh_down",
       "mo_sh_red"
      ],
      [
       "mo_muls",
       "mo_hcpost",
       "mo_out"
      ]
     ],
     "edges": [
      {
       "from": "ds_ffn_norm",
       "to": "mo_gate",
       "tone": "default"
      },
      {
       "from": "mo_gate",
       "to": "mo_topk",
       "tone": "default"
      },
      {
       "from": "mo_topk",
       "to": "mo_dispatch",
       "label": "topk ids/weights",
       "tone": "expert"
      },
      {
       "from": "mo_dispatch",
       "to": "mo_gmm1",
       "label": "专家排序 token",
       "tone": "expert"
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
       "from": "mo_gmm2",
       "to": "mo_combine",
       "label": "expert 输出",
       "tone": "expert"
      },
      {
       "from": "mo_combine",
       "to": "mo_ar",
       "tone": "default"
      },
      {
       "from": "ds_ffn_norm",
       "to": "mo_sh_gateup",
       "tone": "shared"
      },
      {
       "from": "mo_sh_gateup",
       "to": "mo_sh_act",
       "tone": "shared"
      },
      {
       "from": "mo_sh_act",
       "to": "mo_sh_down",
       "tone": "shared"
      },
      {
       "from": "mo_sh_down",
       "to": "mo_sh_red",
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
       "from": "mo_muls",
       "to": "mo_hcpost",
       "tone": "default"
      },
      {
       "from": "mo_hcpost",
       "to": "mo_out",
       "tone": "default"
      }
     ],
     "ncols": 6,
     "rows": 4
    }
   ]
  },
  "branch": {
   "id": "dspark",
   "title": "⑤ MTP/DSpark 与框架特有（启用时）",
   "summary": "DSpark：context_wkv→main_proj→3 草稿层(复用 dsa_v41 链)→collapse→norm→lm_head→markov/置信头；decoder_replay 与 CUDA 图注记单列",
   "cols": [
    "DSpark 上下文KV",
    "DSpark 主干",
    "Markov/置信头",
    "框架特有"
   ],
   "nodes": [
    {
     "id": "dp_ctxwkv",
     "label": "context_wkv_proj",
     "sub": "MergedLinear [n,3·128]",
     "kind": "gemm",
     "col": 0,
     "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:205-213,346",
     "wt": "context_wkv",
     "row": 0
    },
    {
     "id": "dp_ctxnorm",
     "label": "ctx kv_norm",
     "sub": "npu_rms_norm 128",
     "kind": "norm",
     "col": 0,
     "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:330",
     "row": 1
    },
    {
     "id": "dp_ctxrope",
     "label": "ctx k RoPE",
     "sub": "rotary_emb(cos,sin)",
     "kind": "rope",
     "col": 0,
     "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:332",
     "row": 2
    },
    {
     "id": "dp_ctxcat",
     "label": "k_nope+k_pe",
     "sub": "concat+contiguous",
     "kind": "ops",
     "col": 0,
     "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:333",
     "row": 3
    },
    {
     "id": "dp_ctxstore",
     "label": "ctx SWA 写",
     "sub": "scatter/epilog_v2(win)",
     "kind": "cache",
     "col": 0,
     "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:261-284",
     "row": 4
    },
    {
     "id": "dp_embed",
     "label": "draft embed_tokens",
     "sub": "vocab→[n,5120]",
     "kind": "ops",
     "col": 1,
     "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:287",
     "row": 0
    },
    {
     "id": "dp_expand",
     "label": "hc_expand",
     "sub": "[n,1,5120]→[n,3,5120]",
     "kind": "ops",
     "col": 1,
     "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:298",
     "row": 1
    },
    {
     "id": "dp_layers",
     "label": "3×DSpark层",
     "sub": "复用 dsa_v41 链(无压缩)",
     "kind": "ops",
     "col": 1,
     "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:302-310; vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:109-147",
     "row": 2
    },
    {
     "id": "dp_collapse",
     "label": "hc_collapse",
     "sub": "Σ pre_mix·x",
     "kind": "add",
     "col": 1,
     "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:312",
     "row": 3
    },
    {
     "id": "dp_norm",
     "label": "draft RMSNorm",
     "sub": "npu_rms_norm",
     "kind": "norm",
     "col": 1,
     "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:385",
     "row": 4
    },
    {
     "id": "dp_lmhead",
     "label": "draft lm_head",
     "sub": "ParallelLMHead→logits",
     "kind": "gemm",
     "col": 1,
     "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:415-419,379-385",
     "wt": "draft lm_head",
     "row": 5
    },
    {
     "id": "dp_mainproj",
     "label": "main_proj",
     "sub": "aux→[n,5120]",
     "kind": "gemm",
     "col": 1,
     "tag": "aux 汇聚分支",
     "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:229-241,320-321",
     "wt": "main_proj",
     "row": 6
    },
    {
     "id": "dp_markov_emb",
     "label": "markov embed",
     "sub": "Embedding [n,rank]",
     "kind": "ops",
     "col": 2,
     "ev": "vllm/vllm/model_executor/models/qwen3_dspark.py:84-86; vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:373-374",
     "row": 0
    },
    {
     "id": "dp_markov_bias",
     "label": "markov_w2 bias",
     "sub": "ParallelLMHead logits",
     "kind": "gemm",
     "col": 2,
     "ev": "vllm/vllm/model_executor/models/qwen3_dspark.py:88-94; vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:376-377",
     "wt": "markov_w2",
     "row": 1
    },
    {
     "id": "dp_conf_cat",
     "label": "cat(hidden,markov)",
     "sub": "concat fp32",
     "kind": "ops",
     "col": 2,
     "ev": "vllm/vllm/model_executor/models/qwen3_dspark.py:186-190",
     "row": 2
    },
    {
     "id": "dp_conf_proj",
     "label": "confidence proj",
     "sub": "Linear→[n,1]",
     "kind": "gemm",
     "col": 2,
     "ev": "vllm/vllm/model_executor/models/qwen3_dspark.py:177-190",
     "wt": "confidence",
     "row": 3
    },
    {
     "id": "dp_conf_sig",
     "label": "sigmoid",
     "sub": "接受概率",
     "kind": "act",
     "col": 2,
     "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:495-497",
     "row": 4
    },
    {
     "id": "dp_replay",
     "label": "decoder_replay_forward",
     "sub": "CUDA图 尾部重放",
     "kind": "ops",
     "col": 3,
     "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1997-2004; vllm-ascend/vllm_ascend/models/deepseek_v41/decoder_replay_layers.py:103-125",
     "row": 0
    },
    {
     "id": "dp_gather_replay",
     "label": "gather_replay_batch",
     "sub": "triton 回放行 gather",
     "kind": "ops",
     "col": 3,
     "tag": "alt(重放内部)",
     "ev": "vllm-ascend/vllm_ascend/ops/triton/decoder_replay.py:69",
     "row": 1
    },
    {
     "id": "dp_hchead",
     "label": "hc_head(MTP)",
     "sub": "rsqrt+linear+sigmoid",
     "kind": "act",
     "col": 3,
     "tag": "alt(V4 MTP;dspark 草稿不调用)",
     "ev": "vllm-ascend/vllm_ascend/models/deepseek_v41/dspark.py:364-371",
     "row": 2
    }
   ],
   "chains": [
    [
     "dp_ctxwkv",
     "dp_ctxnorm",
     "dp_ctxrope",
     "dp_ctxcat",
     "dp_ctxstore"
    ],
    [
     "dp_embed",
     "dp_expand",
     "dp_layers",
     "dp_collapse",
     "dp_norm",
     "dp_lmhead"
    ],
    [
     "dp_markov_emb",
     "dp_markov_bias",
     "dp_conf_cat",
     "dp_conf_proj",
     "dp_conf_sig"
    ],
    [
     "dp_replay"
    ]
   ],
   "edges": [
    {
     "from": "model_aux_mean",
     "to": "dp_mainproj",
     "label": "aux hc 流",
     "tone": "special"
    },
    {
     "from": "dp_mainproj",
     "to": "dp_layers",
     "tone": "special"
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
     "from": "dp_layers",
     "to": "dp_conf_cat",
     "label": "last hidden",
     "tone": "special"
    },
    {
     "from": "dp_markov_emb",
     "to": "dp_conf_cat",
     "tone": "special"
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
    }
   ],
   "ncols": 4,
   "rows": 7
  }
 },
 "sglang": {
  "name": "SGLang",
  "pre": [
   {
    "id": "m1",
    "label": "input_ids",
    "sub": "decode 步 token ids [n]",
    "kind": "io",
    "col": 0,
    "tag": "io",
    "row": 0
   },
   {
    "id": "m2",
    "label": "embed_tokens",
    "sub": "VocabParallelEmbedding 查表 [n,5120]",
    "kind": "gemm",
    "col": 0,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:4061,4823",
    "wt": "embed_tokens",
    "row": 1
   },
   {
    "id": "m3",
    "label": "hc_broadcast",
    "sub": "[n,5120]→[n,24,5120] hc_mult=24",
    "kind": "ops",
    "col": 0,
    "ev": "third_party/sglang/python/sglang/kernels/ops/layernorm/mhc.py:1867, third_party/sglang/python/sglang/srt/models/deepseek_v4.py:4828",
    "row": 2
   },
   {
    "id": "m4",
    "label": "engram_hasher",
    "sub": "n-gram hash ids [n,cols]（启用时）",
    "kind": "ops",
    "col": 0,
    "tag": "engram",
    "ev": "third_party/sglang/python/sglang/srt/layers/engram.py:280,367; third_party/sglang/python/sglang/srt/models/deepseek_v4.py:4359",
    "row": 3
   },
   {
    "id": "m5",
    "label": "engram.embed_rows+wkv",
    "sub": "Engram 查表→wkv 投影（侧流提前）",
    "kind": "gemm",
    "col": 0,
    "tag": "engram",
    "ev": "third_party/sglang/python/sglang/srt/layers/engram.py:2018,2044; third_party/sglang/python/sglang/srt/models/deepseek_v4.py:4313-4327",
    "wt": "engram.wkv",
    "row": 4
   },
   {
    "id": "m6",
    "label": "dp_gather_replicate",
    "sub": "input_ids_global DP-attn 复制",
    "kind": "comm",
    "col": 0,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:4847",
    "row": 5
   }
  ],
  "post": [
   {
    "id": "m8",
    "label": "mhc_combine",
    "sub": "末层 [n,24,5120]→[n,5120] 或 hc_head",
    "kind": "norm",
    "col": 1,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:4998-5003; third_party/sglang/python/sglang/kernels/ops/layernorm/mhc_head.py:97",
    "row": 0
   },
   {
    "id": "m9",
    "label": "rmsnorm",
    "sub": "final norm [n,5120]",
    "kind": "norm",
    "col": 1,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:5005",
    "row": 1
   },
   {
    "id": "m10",
    "label": "logits_processor",
    "sub": "gather + lm_head + 采样前处理",
    "kind": "io",
    "col": 1,
    "ev": "third_party/sglang/python/sglang/srt/layers/logits_processor.py:646,856",
    "row": 2
   },
   {
    "id": "m11",
    "label": "lm_head (tied embed)",
    "sub": "[n,5120]→[n,vocab] 对数几率",
    "kind": "gemm",
    "col": 1,
    "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:5140",
    "wt": "lm_head",
    "row": 3
   }
  ],
  "side": [],
  "layer": {
   "title": "DecoderLayer × 40",
   "summary": "② 层内 mHC+投影+RoPE/量化 → ③ DSA 压缩/索引/缓存/注意力/O 投影 → ④ MoE+共享专家",
   "sections": [
    {
     "id": "layer-attn-prep",
     "title": "② 层内 mHC+投影+RoPE/量化",
     "summary": "attn_boundary.prepare→mhc.combine(attn_hc)→wqkv_a→q_norm(fp8)→wq_b→fused qk_norm+RoPE→KV 量化/存储；attn_boundary.finish→mhc post（可融合 TP all-reduce）。prefill 差异（2-source 后写）见⑤",
     "cols": [
      "mHC 读边界",
      "Q 链",
      "KV 链/存储",
      "mHC 写边界"
     ],
     "nodes": [
      {
       "id": "a1",
       "label": "attn_boundary.prepare",
       "sub": "残差读+流 fork（V4.1 pre_from_prev）",
       "kind": "ops",
       "col": 0,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:3894; third_party/sglang/python/sglang/srt/models/deepseek_v4_boundary.py:206",
       "row": 0
      },
      {
       "id": "a2",
       "label": "mhc.combine(attn_hc)",
       "sub": "预mix+norm+量化 [n,24,5120]→[n,5120]",
       "kind": "norm",
       "col": 0,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_mhc.py:528; third_party/sglang/python/sglang/srt/models/deepseek_v4_boundary.py:239",
       "row": 1
      },
      {
       "id": "a3",
       "label": "mix_stats",
       "sub": "hc 系数统计（stats 侧流）",
       "kind": "ops",
       "col": 0,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_mhc.py:376,734",
       "row": 2
      },
      {
       "id": "a4",
       "label": "wqkv_a（或 wq_a/wkv_a）",
       "sub": "fused [n,5120]→[n,1280+512]",
       "kind": "gemm",
       "col": 1,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:2354",
       "wt": "wqkv_a",
       "row": 0
      },
      {
       "id": "a5",
       "label": "q_norm+fp8量化",
       "sub": "_fused_rmsnorm_fp8_quant/mxfp8",
       "kind": "norm",
       "col": 1,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:2419; third_party/sglang/python/sglang/srt/models/deepseek_v4.py:611",
       "row": 1
      },
      {
       "id": "a6",
       "label": "wq_b",
       "sub": "[n,1280]→[n,h,192]",
       "kind": "gemm",
       "col": 1,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:2429",
       "wt": "wq_b",
       "row": 2
      },
      {
       "id": "a7",
       "label": "fused_qk_norm_rope_store",
       "sub": "Q norm+RoPE+pack 融合写",
       "kind": "rope",
       "col": 1,
       "ev": "third_party/sglang/python/sglang/kernels/ops/attention/fused_qk_norm_rope_store.py:450; third_party/sglang/python/sglang/srt/models/deepseek_v4.py:2500",
       "row": 3
      },
      {
       "id": "b1",
       "label": "wkv（或 wqkv_a KV 半）",
       "sub": "[n,5120]→[n,512] kv 隐状态",
       "kind": "gemm",
       "col": 2,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:2434",
       "wt": "wkv",
       "row": 0
      },
      {
       "id": "b2",
       "label": "kv_norm+RoPE",
       "sub": "融合进 fused_qk_norm_rope_swa_store",
       "kind": "rope",
       "col": 2,
       "ev": "third_party/sglang/python/sglang/kernels/ops/attention/fused_qk_norm_rope_store.py:78",
       "row": 1
      },
      {
       "id": "b3",
       "label": "_fp8_2buff_store",
       "sub": "fp8 nope+rope 双缓冲写 unified kv",
       "kind": "cache",
       "col": 2,
       "ev": "third_party/sglang/python/sglang/kernels/ops/attention/fused_qk_norm_rope_store.py:328",
       "row": 2
      },
      {
       "id": "b4",
       "label": "store_swa_into_unified",
       "sub": "bf16 SWA ring 写（非fp8分支）",
       "kind": "cache",
       "col": 2,
       "ev": "third_party/sglang/python/sglang/kernels/ops/kvcache/dsv4_unified_kv_store.py:50",
       "row": 3
      },
      {
       "id": "b5",
       "label": "fused_store_cache",
       "sub": "flashmla 布局写 SWA K（radix）",
       "kind": "cache",
       "col": 2,
       "ev": "third_party/sglang/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py:2411",
       "row": 4
      },
      {
       "id": "c1",
       "label": "attn_boundary.finish",
       "sub": "wo_b defer AR 收口",
       "kind": "ops",
       "col": 3,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:3902",
       "row": 0
      },
      {
       "id": "c2",
       "label": "mhc_post_combine_norm",
       "sub": "post+下一 pre 融合（decode 分支）",
       "kind": "norm",
       "col": 3,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_mhc.py:916",
       "row": 1
      },
      {
       "id": "c3",
       "label": "mhc_post / hc_post",
       "sub": "R'=post·x+comb·R [n,24,5120]",
       "kind": "ops",
       "col": 3,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_mhc.py:617; third_party/sglang/python/sglang/kernels/ops/layernorm/mhc.py:1319",
       "row": 2
      },
      {
       "id": "c4",
       "label": "all_reduce（融合）",
       "sub": "TP reduce 与 post 融合",
       "kind": "comm",
       "col": 3,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_boundary.py:489; third_party/sglang/python/sglang/srt/models/deepseek_v4.py:3311",
       "row": 3
      }
     ],
     "chains": [
      [
       "a1",
       "a2",
       "a3"
      ],
      [
       "a4",
       "a5",
       "a6",
       "a7"
      ],
      [
       "b1",
       "b2",
       "b3",
       "b4",
       "b5"
      ],
      [
       "c1",
       "c2",
       "c3",
       "c4"
      ]
     ],
     "edges": [
      {
       "from": "m7",
       "to": "a1",
       "label": "每层入",
       "tone": "kv"
      },
      {
       "from": "a1",
       "to": "a2",
       "label": "残差 [n,24,5120]",
       "tone": "default"
      },
      {
       "from": "a2",
       "to": "a3",
       "label": "系数流",
       "tone": "special"
      },
      {
       "from": "a2",
       "to": "a4",
       "label": "[n,5120]",
       "tone": "default"
      },
      {
       "from": "a4",
       "to": "a5",
       "label": "[n,1792]",
       "tone": "default"
      },
      {
       "from": "a5",
       "to": "a6",
       "label": "fp8/e8m0",
       "tone": "default"
      },
      {
       "from": "a4",
       "to": "b1",
       "label": "kv 半",
       "tone": "kv"
      },
      {
       "from": "b1",
       "to": "b2",
       "label": "[n,512]",
       "tone": "kv"
      },
      {
       "from": "b2",
       "to": "b3",
       "label": "fp8 布局",
       "tone": "kv"
      },
      {
       "from": "b2",
       "to": "b5",
       "label": "bf16 布局",
       "tone": "kv"
      },
      {
       "from": "a6",
       "to": "a7",
       "label": "q 行",
       "tone": "kv"
      },
      {
       "from": "a7",
       "to": "a1",
       "label": "回主链",
       "tone": "special"
      },
      {
       "from": "a2",
       "to": "c1",
       "label": "attn 输出",
       "tone": "kv"
      },
      {
       "from": "c1",
       "to": "c2",
       "label": "wo_b 后",
       "tone": "kv"
      },
      {
       "from": "c2",
       "to": "c3",
       "label": "[n,24,5120]",
       "tone": "default"
      },
      {
       "from": "c3",
       "to": "c4",
       "label": "TP reduce",
       "tone": "special"
      },
      {
       "from": "c4",
       "to": "m7",
       "label": "下一层",
       "tone": "kv"
      }
     ],
     "ncols": 4,
     "rows": 5
    },
    {
     "id": "dsa-index-attn",
     "title": "③ DSA 压缩/索引/缓存/注意力/O 投影",
     "summary": "低比率(1/2)压缩+索引为 V4.1 主路径；C4/C128 门控池化用于高压缩层；decode 走 FlashMLA fp8，prefill 走 flash_mla_sparse_fwd",
     "cols": [
      "压缩(C1/C2/C4)",
      "索引(indexer)",
      "TopK/稀疏选择",
      "注意力后端",
      "wo_a einsum",
      "wo_b"
     ],
     "nodes": [
      {
       "id": "d1",
       "label": "wkv_gate（fused 2D）",
       "sub": "ratio-2 [n,5120]→[n,2·512] fp32",
       "kind": "gemm",
       "col": 0,
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py:194,196",
       "wt": "wkv_gate",
       "row": 0
      },
      {
       "id": "d2",
       "label": "c2_decode_pool",
       "sub": "ratio-2 成对池化 ring 缓冲",
       "kind": "ops",
       "col": 0,
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:3930",
       "row": 1
      },
      {
       "id": "d3",
       "label": "c2_decode_norm_rope_store",
       "sub": "压缩 latent norm+RoPE 写 extra cache",
       "kind": "cache",
       "col": 0,
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:3969",
       "row": 2
      },
      {
       "id": "d4",
       "label": "c1_decode_norm_rope_store",
       "sub": "ratio-1 直通 norm+RoPE 写",
       "kind": "cache",
       "col": 0,
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:3969",
       "row": 3
      },
      {
       "id": "d5",
       "label": "compress_forward",
       "sub": "C4/C128 门控池化（ape 门控）",
       "kind": "ops",
       "col": 0,
       "tag": "c4/c128",
       "ev": "third_party/sglang/python/sglang/kernels/ops/attention/dsv4/compress.py:397; third_party/sglang/python/sglang/srt/layers/attention/dsv4/compressor_v2.py:112",
       "row": 4
      },
      {
       "id": "d6",
       "label": "compress_norm_rope_store",
       "sub": "C4/C128 norm+RoPE+写 cache",
       "kind": "cache",
       "col": 0,
       "tag": "c4/c128",
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/compressor_v2.py:130",
       "row": 5
      },
      {
       "id": "d7",
       "label": "index_k_norm_rope_pack",
       "sub": "index-K fp4 打包写（owns_k）",
       "kind": "cache",
       "col": 0,
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:4098; third_party/sglang/python/sglang/kernels/ops/attention/dsv4/fp4_indexer.py:304",
       "row": 6
      },
      {
       "id": "d8",
       "label": "set_index_k_fp4",
       "sub": "fp4 index-K 落池",
       "kind": "cache",
       "col": 0,
       "ev": "third_party/sglang/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py:2501",
       "row": 7
      },
      {
       "id": "e1",
       "label": "indexer.wq_b",
       "sub": "[n,1280]→[n,64,128]",
       "kind": "gemm",
       "col": 1,
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py:255; third_party/sglang/python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py:174",
       "wt": "indexer.wq_b",
       "row": 0
      },
      {
       "id": "e2",
       "label": "index_q_rope_pack_weights",
       "sub": "fp4 Q+RoPE+hadamard+head 权重",
       "kind": "rope",
       "col": 1,
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py:175; third_party/sglang/python/sglang/kernels/ops/attention/dsv4/norm_rope.py:263",
       "row": 1
      },
      {
       "id": "e3",
       "label": "head_weights_proj",
       "sub": "[n,5120]→[n,H]（tiny_gemm 小行数）",
       "kind": "gemm",
       "col": 1,
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py:308,263",
       "wt": "head_weights",
       "row": 2
      },
      {
       "id": "e4",
       "label": "deep_gemm_fp4_mqa_logits",
       "sub": "fp4 分页 MQA logits（DeepGEMM）",
       "kind": "gemm",
       "col": 1,
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/v41_indexer/full_topk.py:164; third_party/DeepGEMM/deep_gemm/_C.py:189",
       "row": 3
      },
      {
       "id": "f1",
       "label": "topk_page_transform",
       "sub": "deep_select 分页 top-k",
       "kind": "topk",
       "col": 2,
       "ev": "third_party/sglang/python/sglang/kernels/ops/attention/deep_select.py:315; third_party/sglang/python/sglang/srt/layers/attention/dsv4/v41_indexer/full_topk.py:210",
       "row": 0
      },
      {
       "id": "f2",
       "label": "topk_transform_paged_v2",
       "sub": "sgl-kernel topk+页表变换",
       "kind": "topk",
       "col": 2,
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/indexer.py:925",
       "row": 1
      },
      {
       "id": "f3",
       "label": "selector.dense / paged",
       "sub": "torch topk 兜底",
       "kind": "topk",
       "col": 2,
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/v41_indexer/full_topk.py:175,146",
       "row": 2
      },
      {
       "id": "f4",
       "label": "publish/consume_decode",
       "sub": "候选稀疏表（source/consumer）",
       "kind": "topk",
       "col": 2,
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/v41_indexer/sparse_table.py:282,410",
       "row": 3
      },
      {
       "id": "g1",
       "label": "dequantize_k_cache_paged",
       "sub": "dequantize_k_cache_paged_dsv4 展平工作区",
       "kind": "ops",
       "col": 3,
       "tag": "prefill",
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:4874; third_party/sglang/python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py:33",
       "row": 0
      },
      {
       "id": "g2",
       "label": "flash_mla_with_kvcache",
       "sub": "decode fp8 KV FlashMLA",
       "kind": "attn",
       "col": 3,
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:4772; third_party/sglang/python/sglang/kernels/ops/attention/flash_mla_interface.py:77",
       "row": 1
      },
      {
       "id": "g3",
       "label": "flash_mla_sparse_fwd",
       "sub": "prefill 稀疏注意力（rebased idx）",
       "kind": "attn",
       "col": 3,
       "tag": "prefill",
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:4925; third_party/sglang/python/sglang/kernels/ops/attention/flash_mla_interface.py:160",
       "row": 2
      },
      {
       "id": "g4",
       "label": "swapab_attention",
       "sub": "SM100 decode 双A/B注意力",
       "kind": "attn",
       "col": 3,
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:4712",
       "row": 3
      },
      {
       "id": "g5",
       "label": "flash_mla_sm120_decode",
       "sub": "flash_mla_with_kvcache_sm120（SM120）",
       "kind": "attn",
       "col": 3,
       "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:4738",
       "row": 4
      },
      {
       "id": "h1",
       "label": "wo_a_fp8_group_quant",
       "sub": "per_token_group_quant_fp8_dsv4_wo_a",
       "kind": "quant",
       "col": 4,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:3219",
       "row": 0
      },
      {
       "id": "h2",
       "label": "_fp8_wo_a_einsum",
       "sub": "deep_gemm.fp8_einsum 'bhr,hdr→bhd'",
       "kind": "gemm",
       "col": 4,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:708,724",
       "wt": "wo_a",
       "row": 1
      },
      {
       "id": "h3",
       "label": "fused_rope_wo_a_bf16",
       "sub": "逆RoPE+wo_a 融合（小行数）",
       "kind": "gemm",
       "col": 4,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:3172",
       "wt": "wo_a",
       "row": 2
      },
      {
       "id": "h4",
       "label": "fused_rope_inplace",
       "sub": "逆 RoPE（未融合时）",
       "kind": "rope",
       "col": 4,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:3160",
       "row": 3
      },
      {
       "id": "i1",
       "label": "wo_b",
       "sub": "RowParallelLinear→[n,5120]",
       "kind": "gemm",
       "col": 5,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:3304",
       "wt": "wo_b",
       "row": 0
      },
      {
       "id": "i2",
       "label": "attn_tp_all_reduce",
       "sub": "attn_tp<tp 时补 reduce",
       "kind": "comm",
       "col": 5,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:3311",
       "row": 1
      }
     ],
     "chains": [
      [
       "d1",
       "d2",
       "d3",
       "d4",
       "d5",
       "d6",
       "d7",
       "d8"
      ],
      [
       "e1",
       "e2",
       "e3",
       "e4"
      ],
      [
       "f1",
       "f2",
       "f3",
       "f4"
      ],
      [
       "g1",
       "g2",
       "g3",
       "g4",
       "g5"
      ],
      [
       "h1",
       "h2",
       "h3",
       "h4"
      ],
      [
       "i1",
       "i2"
      ]
     ],
     "edges": [
      {
       "from": "a7",
       "to": "d1",
       "label": "x 行",
       "tone": "kv"
      },
      {
       "from": "a4",
       "to": "e1",
       "label": "q_lora",
       "tone": "kv"
      },
      {
       "from": "e1",
       "to": "e2",
       "label": "q [n,h,128]",
       "tone": "default"
      },
      {
       "from": "a4",
       "to": "e3",
       "label": "x",
       "tone": "expert"
      },
      {
       "from": "e2",
       "to": "e4",
       "label": "fp4 q+weights",
       "tone": "default"
      },
      {
       "from": "e3",
       "to": "e4",
       "label": "head weights",
       "tone": "expert"
      },
      {
       "from": "d7",
       "to": "e4",
       "label": "index-K 缓存",
       "tone": "kv"
      },
      {
       "from": "e4",
       "to": "f1",
       "label": "logits",
       "tone": "expert"
      },
      {
       "from": "e4",
       "to": "f2",
       "label": "logits",
       "tone": "expert"
      },
      {
       "from": "e4",
       "to": "f3",
       "label": "logits",
       "tone": "expert"
      },
      {
       "from": "f1",
       "to": "g2",
       "label": "稀疏页索引",
       "tone": "expert"
      },
      {
       "from": "f2",
       "to": "g2",
       "label": "稀疏页索引",
       "tone": "expert"
      },
      {
       "from": "d3",
       "to": "g2",
       "label": "extra cache",
       "tone": "kv"
      },
      {
       "from": "d4",
       "to": "g2",
       "label": "extra cache",
       "tone": "kv"
      },
      {
       "from": "g1",
       "to": "g3",
       "label": "workspace [n,512]",
       "tone": "kv"
      },
      {
       "from": "g2",
       "to": "h1",
       "label": "attn out [n,h,192]",
       "tone": "kv"
      },
      {
       "from": "g3",
       "to": "h1",
       "label": "attn out",
       "tone": "kv"
      },
      {
       "from": "h1",
       "to": "h2",
       "label": "fp8 O",
       "tone": "kv"
      },
      {
       "from": "h4",
       "to": "h2",
       "label": "逆RoPE 后",
       "tone": "kv"
      },
      {
       "from": "h2",
       "to": "i1",
       "label": "[n,G,R]",
       "tone": "kv"
      },
      {
       "from": "i1",
       "to": "i2",
       "label": "TP reduce",
       "tone": "special"
      }
     ],
     "ncols": 6,
     "rows": 8
    },
    {
     "id": "moe",
     "title": "④ MoE+共享专家（逐调用）",
     "summary": "MegaGate/moe_fused_gate→dispatch(standard/DeepEP/MegaMoE)→m_grouped_fp8_fp4×2→silu_and_mul→combine→共享专家 gate_up/silu/down 单列",
     "cols": [
      "gate/topk",
      "dispatch",
      "GroupGemm-1",
      "激活+量化",
      "GroupGemm-2",
      "combine+共享专家"
     ],
     "nodes": [
      {
       "id": "k1",
       "label": "mega_gate_forward_scope",
       "sub": "门控行掩码按 forward 缓存",
       "kind": "ops",
       "col": 0,
       "ev": "third_party/sglang/python/sglang/srt/layers/moe/mega_gate.py:127",
       "row": 0
      },
      {
       "id": "k2",
       "label": "bf16_mega_gate",
       "sub": "MegaMoE fused 门控+topk+映射",
       "kind": "gemm",
       "col": 0,
       "ev": "third_party/sglang/python/sglang/srt/layers/moe/mega_gate.py:217,8",
       "wt": "gate",
       "row": 1
      },
      {
       "id": "k3",
       "label": "gate (MoEGate)",
       "sub": "[n,5120]→[n,E] router logits",
       "kind": "gemm",
       "col": 0,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v2.py:1420",
       "wt": "gate",
       "row": 2
      },
      {
       "id": "k4",
       "label": "moe_fused_gate",
       "sub": "sqrtsoftplus+bias+topk 融合",
       "kind": "topk",
       "col": 0,
       "ev": "third_party/sglang/python/sglang/srt/layers/moe/topk.py:1736; third_party/sglang/python/sglang/kernels/ops/moe/moe_fused_gate.py:285",
       "row": 3
      },
      {
       "id": "l1",
       "label": "dispatcher.dispatch",
       "sub": "standard 路由（TP/DP）",
       "kind": "comm",
       "col": 1,
       "ev": "third_party/sglang/python/sglang/srt/layers/moe/fused_moe_triton/layer.py:2021",
       "row": 0
      },
      {
       "id": "l2",
       "label": "low_latency_dispatch",
       "sub": "DeepEP 低延迟 dispatch（EP）",
       "kind": "comm",
       "col": 1,
       "ev": "third_party/sglang/python/sglang/srt/layers/moe/token_dispatcher/deepep.py:1112",
       "row": 1
      },
      {
       "id": "l3",
       "label": "mega_moe_pre_dispatch",
       "sub": "deep_gemm MegaMoE 预路由",
       "kind": "comm",
       "col": 1,
       "ev": "third_party/sglang/python/sglang/srt/layers/moe/mega_moe.py:766",
       "row": 2
      },
      {
       "id": "l4",
       "label": "quantize_routed_input",
       "sub": "MXFP8 路由输入预量化（侧流）",
       "kind": "quant",
       "col": 1,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v2.py:1448",
       "row": 3
      },
      {
       "id": "n1",
       "label": "m_grouped_fp8_fp4",
       "sub": "w13（GroupGemm-1）[n,K]·[E,N,K]",
       "kind": "gemm",
       "col": 2,
       "ev": "third_party/sglang/python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:166; third_party/DeepGEMM/deep_gemm/_C.py:129,206",
       "wt": "experts.w13",
       "row": 0
      },
      {
       "id": "n2",
       "label": "m_grouped_fp8_masked",
       "sub": "fp8_m_grouped_gemm_nt_masked（EP）",
       "kind": "gemm",
       "col": 2,
       "ev": "third_party/sglang/python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:90; third_party/DeepGEMM/deep_gemm/_C.py:206",
       "wt": "experts.w13",
       "row": 1
      },
      {
       "id": "n3",
       "label": "m_grouped_bf16_masked",
       "sub": "m_grouped_bf16_gemm_nt_masked",
       "kind": "gemm",
       "col": 2,
       "ev": "third_party/sglang/python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:132; third_party/DeepGEMM/deep_gemm/_C.py:254",
       "wt": "experts.w13",
       "row": 2
      },
      {
       "id": "o1",
       "label": "silu_mul_contig_quant",
       "sub": "silu_and_mul_contig_post_quant",
       "kind": "act",
       "col": 3,
       "ev": "third_party/sglang/python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:619,728; third_party/sglang/python/sglang/kernels/ops/activation/silu_and_mul_clamp.py:61",
       "row": 0
      },
      {
       "id": "o2",
       "label": "silu_and_mul_clamp",
       "sub": "SwiGLU clamp（Hopper）",
       "kind": "act",
       "col": 3,
       "ev": "third_party/sglang/python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:753",
       "row": 1
      },
      {
       "id": "o3",
       "label": "relu2",
       "sub": "非 gated 专家激活",
       "kind": "act",
       "col": 3,
       "ev": "third_party/sglang/python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:594",
       "row": 2
      },
      {
       "id": "p1",
       "label": "m_grouped_fp8_fp4",
       "sub": "w2（GroupGemm-2）[n,N/2]·[E,K,N/2]",
       "kind": "gemm",
       "col": 4,
       "ev": "third_party/sglang/python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:816,1119; third_party/DeepGEMM/deep_gemm/_C.py:129",
       "wt": "experts.w2",
       "row": 0
      },
      {
       "id": "q1",
       "label": "dispatcher.combine",
       "sub": "standard 回程 [n,5120]",
       "kind": "comm",
       "col": 5,
       "ev": "third_party/sglang/python/sglang/srt/layers/moe/fused_moe_triton/layer.py:2003",
       "row": 0
      },
      {
       "id": "q2",
       "label": "low_latency_combine",
       "sub": "DeepEP combine（EP）",
       "kind": "comm",
       "col": 5,
       "ev": "third_party/sglang/python/sglang/srt/layers/moe/token_dispatcher/deepep.py:1225",
       "row": 1
      },
      {
       "id": "q3",
       "label": "tensor_all_reduce",
       "sub": "tensor_model_parallel_all_reduce",
       "kind": "comm",
       "col": 5,
       "ev": "third_party/sglang/python/sglang/srt/layers/moe/fused_moe_triton/layer.py:2011",
       "row": 2
      },
      {
       "id": "q4",
       "label": "shared: gate_up_proj",
       "sub": "共享专家 gate_up [n,2·中]",
       "kind": "gemm",
       "col": 5,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v2.py:439,492",
       "wt": "shared.gate_up",
       "row": 3
      },
      {
       "id": "q5",
       "label": "shared: silu_and_mul_clamp",
       "sub": "共享专家激活",
       "kind": "act",
       "col": 5,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v2.py:595",
       "row": 4
      },
      {
       "id": "q6",
       "label": "shared: down_proj",
       "sub": "共享专家 down（可 fp8 融合）",
       "kind": "gemm",
       "col": 5,
       "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v2.py:519",
       "wt": "shared.down",
       "row": 5
      },
      {
       "id": "q7",
       "label": "moe_finalize_fuse_shared",
       "sub": "共享专家输出融合相加",
       "kind": "ops",
       "col": 5,
       "ev": "third_party/sglang/python/sglang/kernels/ops/moe/moe_finalize_fuse_shared.py:33",
       "row": 6
      }
     ],
     "chains": [
      [
       "k1",
       "k2",
       "k3",
       "k4"
      ],
      [
       "l1",
       "l2",
       "l3",
       "l4"
      ],
      [
       "n1",
       "n2",
       "n3"
      ],
      [
       "o1",
       "o2",
       "o3"
      ],
      [
       "p1"
      ],
      [
       "q1",
       "q2",
       "q3",
       "q4",
       "q5",
       "q6",
       "q7"
      ]
     ],
     "edges": [
      {
       "from": "c4",
       "to": "k1",
       "label": "层 FFN 边界",
       "tone": "kv"
      },
      {
       "from": "k1",
       "to": "k2",
       "label": "MegaMoE",
       "tone": "special"
      },
      {
       "from": "k1",
       "to": "k3",
       "label": "常规门控",
       "tone": "default"
      },
      {
       "from": "k3",
       "to": "k4",
       "label": "router logits [n,E]",
       "tone": "default"
      },
      {
       "from": "k4",
       "to": "l1",
       "label": "topk ids/w",
       "tone": "expert"
      },
      {
       "from": "k4",
       "to": "l2",
       "label": "topk ids/w",
       "tone": "expert"
      },
      {
       "from": "k4",
       "to": "l3",
       "label": "MegaMoE topk",
       "tone": "special"
      },
      {
       "from": "l1",
       "to": "n1",
       "label": "routed x",
       "tone": "expert"
      },
      {
       "from": "l2",
       "to": "n2",
       "label": "packed recv",
       "tone": "expert"
      },
      {
       "from": "l3",
       "to": "n1",
       "label": "buf 内",
       "tone": "special"
      },
      {
       "from": "l4",
       "to": "n1",
       "label": "fp8 pre-quant",
       "tone": "expert"
      },
      {
       "from": "n1",
       "to": "o1",
       "label": "gateup [n,N]",
       "tone": "expert"
      },
      {
       "from": "n1",
       "to": "o2",
       "label": "gateup",
       "tone": "expert"
      },
      {
       "from": "n2",
       "to": "o1",
       "label": "masked gateup",
       "tone": "expert"
      },
      {
       "from": "o1",
       "to": "p1",
       "label": "fp8 down in",
       "tone": "expert"
      },
      {
       "from": "o2",
       "to": "p1",
       "label": "bf16 down in",
       "tone": "expert"
      },
      {
       "from": "p1",
       "to": "q1",
       "label": "expert out",
       "tone": "expert"
      },
      {
       "from": "p1",
       "to": "q2",
       "label": "expert out",
       "tone": "expert"
      },
      {
       "from": "q1",
       "to": "q3",
       "label": "TP reduce",
       "tone": "special"
      },
      {
       "from": "q3",
       "to": "q4",
       "label": "共享专家（并行流）",
       "tone": "shared"
      },
      {
       "from": "q4",
       "to": "q5",
       "label": "gate_up",
       "tone": "shared"
      },
      {
       "from": "q5",
       "to": "q6",
       "label": "silu 后",
       "tone": "shared"
      },
      {
       "from": "q6",
       "to": "q7",
       "label": "shared out",
       "tone": "shared"
      },
      {
       "from": "q7",
       "to": "c4",
       "label": "残差加回",
       "tone": "kv"
      }
     ],
     "ncols": 6,
     "rows": 7
    }
   ]
  },
  "branch": {
   "id": "framework",
   "title": "⑤ 框架特有（DSpark/多后端/prefill 差异）",
   "summary": "DSpark 投机（draft rope/commit/verify）、多后端注意力分支、prefill 差异（workspace 解量化、Q8KV8）、CP/Engram/Mega-mHC 原语",
   "cols": [
    "DSpark 投机",
    "索引/注意力后端分支",
    "prefill 差异",
    "通信与杂项"
   ],
   "nodes": [
    {
     "id": "r1",
     "label": "fused_q_norm_rope",
     "sub": "draft Q norm+RoPE（无 q_head_norm）",
     "kind": "rope",
     "col": 0,
     "tag": "dspark",
     "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_dspark.py:14; third_party/sglang/python/sglang/srt/models/deepseek_v4.py:1868",
     "row": 0
    },
    {
     "id": "r2",
     "label": "draft_query_rope",
     "sub": "draft_rope_ 逆序（DSpark draft）",
     "kind": "rope",
     "col": 0,
     "tag": "dspark",
     "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_dspark.py:192,310",
     "row": 1
    },
    {
     "id": "r3",
     "label": "CommitKvProj",
     "sub": "draft KV 提交投影",
     "kind": "gemm",
     "col": 0,
     "tag": "dspark",
     "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_dspark.py:20",
     "wt": "draft kv proj",
     "row": 2
    },
    {
     "id": "r4",
     "label": "DSparkAttention.forward",
     "sub": "compress_ratio=0 注意力（target verify）",
     "kind": "attn",
     "col": 0,
     "tag": "dspark",
     "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_dspark.py:214,296",
     "row": 3
    },
    {
     "id": "s1",
     "label": "flash_mla_with_kvcache",
     "sub": "flashmla_backend 包装（decode）",
     "kind": "attn",
     "col": 1,
     "ev": "third_party/sglang/python/sglang/kernels/ops/attention/flash_mla_interface.py:77,136",
     "row": 0
    },
    {
     "id": "s2",
     "label": "aiter_fp4_paged_mqa_logits",
     "sub": "HIP fp4 索引 logits",
     "kind": "ops",
     "col": 1,
     "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/indexer.py:986",
     "row": 1
    },
    {
     "id": "s3",
     "label": "tilelang_fp8_mqa_logits",
     "sub": "TileLang 索引 logits（可选）",
     "kind": "ops",
     "col": 1,
     "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/indexer.py:810",
     "row": 2
    },
    {
     "id": "s4",
     "label": "fp8_paged_mqa_logits_torch",
     "sub": "torch 向量化兜底",
     "kind": "ops",
     "col": 1,
     "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/indexer.py:814,818",
     "row": 3
    },
    {
     "id": "t1",
     "label": "fused_k_norm_rope_flashmla",
     "sub": "unified 外 KV norm+RoPE 直写",
     "kind": "cache",
     "col": 2,
     "ev": "third_party/sglang/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py:2444",
     "row": 0
    },
    {
     "id": "t2",
     "label": "fused_norm_rope_inplace",
     "sub": "bf16 kv 中间态（CP prefill）",
     "kind": "ops",
     "col": 2,
     "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:1952",
     "row": 1
    },
    {
     "id": "t3",
     "label": "cast_q_fp8_q8kv8",
     "sub": "cast_q_fp8_for_q8kv8_prefill",
     "kind": "quant",
     "col": 2,
     "tag": "prefill",
     "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:4967",
     "row": 2
    },
    {
     "id": "t4",
     "label": "sparse_mla_q8kv8_fwd",
     "sub": "sparse_mla_q8kv8_prefill_fwd（SM90）",
     "kind": "attn",
     "col": 2,
     "tag": "prefill",
     "ev": "third_party/sglang/python/sglang/srt/layers/attention/deepseek_v4_backend.py:5098",
     "row": 3
    },
    {
     "id": "u1",
     "label": "cp_materialize_global",
     "sub": "cp_materialize_global_token_order",
     "kind": "comm",
     "col": 3,
     "ev": "third_party/sglang/python/sglang/srt/layers/attention/dsv4/compressor.py:156",
     "row": 0
    },
    {
     "id": "u2",
     "label": "mhc_stream_mean",
     "sub": "DSpark aux 捕获均值",
     "kind": "ops",
     "col": 3,
     "tag": "dspark",
     "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4.py:4971",
     "row": 1
    },
    {
     "id": "u3",
     "label": "engram_gate",
     "sub": "Engram 门控加权（层内）",
     "kind": "ops",
     "col": 3,
     "tag": "engram",
     "ev": "third_party/sglang/python/sglang/srt/layers/engram.py:2032",
     "row": 2
    },
    {
     "id": "u4",
     "label": "mhc_mega_boundary",
     "sub": "Mega-mHC prefill 融合边界",
     "kind": "ops",
     "col": 3,
     "tag": "prefill",
     "ev": "third_party/sglang/python/sglang/srt/models/deepseek_v4_mhc.py:883",
     "row": 3
    },
    {
     "id": "u5",
     "label": "fused_engram_gate",
     "sub": "enGram 门控 kernel",
     "kind": "ops",
     "col": 3,
     "tag": "engram",
     "ev": "third_party/sglang/python/sglang/srt/layers/engram.py:28",
     "row": 4
    }
   ],
   "chains": [
    [
     "r1",
     "r2",
     "r3",
     "r4"
    ],
    [
     "s1",
     "s2",
     "s3",
     "s4"
    ],
    [
     "t1",
     "t2",
     "t3",
     "t4"
    ],
    [
     "u1",
     "u2",
     "u3",
     "u4",
     "u5"
    ]
   ],
   "edges": [
    {
     "from": "m3",
     "to": "r1",
     "label": "draft x",
     "tone": "special"
    },
    {
     "from": "r1",
     "to": "r4",
     "label": "draft q",
     "tone": "special"
    },
    {
     "from": "r3",
     "to": "r4",
     "label": "KV 提交",
     "tone": "special"
    },
    {
     "from": "r4",
     "to": "h1",
     "label": "draft attn out",
     "tone": "special"
    },
    {
     "from": "g2",
     "to": "s1",
     "label": "decode 分支",
     "tone": "special"
    },
    {
     "from": "e4",
     "to": "s2",
     "label": "HIP 分支",
     "tone": "special"
    },
    {
     "from": "e4",
     "to": "s3",
     "label": "TileLang 分支",
     "tone": "special"
    },
    {
     "from": "e4",
     "to": "s4",
     "label": "torch 分支",
     "tone": "special"
    },
    {
     "from": "b2",
     "to": "t1",
     "label": "非 unified 存储",
     "tone": "kv"
    },
    {
     "from": "b2",
     "to": "t2",
     "label": "CP 中间态",
     "tone": "special"
    },
    {
     "from": "g1",
     "to": "t3",
     "label": "prefill Q8KV8",
     "tone": "special"
    },
    {
     "from": "t3",
     "to": "t4",
     "label": "q fp8",
     "tone": "special"
    },
    {
     "from": "b2",
     "to": "u1",
     "label": "CP all-gather",
     "tone": "special"
    },
    {
     "from": "c4",
     "to": "u2",
     "label": "DSpark aux",
     "tone": "special"
    },
    {
     "from": "a2",
     "to": "u3",
     "label": "Engram 层",
     "tone": "special"
    },
    {
     "from": "c2",
     "to": "u4",
     "label": "Mega prefill",
     "tone": "special"
    }
   ],
   "ncols": 4,
   "rows": 5
  }
 },
 "deepinfer": {
  "name": "DeepInfer",
  "pre": [
   {
    "id": "s1_input_ids",
    "label": "input_ids",
    "sub": "输入占位 [n] int32",
    "kind": "io",
    "col": 0,
    "tag": "io",
    "row": 0
   },
   {
    "id": "s1_embed",
    "label": "embed_tokens→gather_tl",
    "sub": "vocab lookup [n,vocab]→[n,5120]",
    "kind": "ops",
    "col": 0,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/vocab_parallel_embedding.py:23",
    "row": 1
   },
   {
    "id": "s1_expand",
    "label": "expand_to_mhc_fwd",
    "sub": "首层 trunk 展开 [n,5120]→[n,4,5120]",
    "kind": "ops",
    "col": 0,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/hc.py:199",
    "row": 2
   }
  ],
  "post": [
   {
    "id": "s1_hc_post",
    "label": "mhc_post_fwd",
    "sub": "末层 ffn out 折回 trunk",
    "kind": "ops",
    "col": 0,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/deepseek.py:255",
    "row": 0
   },
   {
    "id": "s1_pre_apply_mix",
    "label": "mhc_pre_apply_mix_fwd",
    "sub": "hc_shifted 末段 mix→单路 [n,5120]",
    "kind": "ops",
    "col": 0,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/deepseek.py:258",
    "row": 1
   },
   {
    "id": "s1_out_norm",
    "label": "output_norm(norm_fwd)",
    "sub": "RMSNorm 5120 (norm_forward)",
    "kind": "norm",
    "col": 0,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/models/deepseek.py:267",
    "row": 2
   },
   {
    "id": "s1_gather_sel",
    "label": "gather_tl (selected)",
    "sub": "采样选行（prefill 亦用）",
    "kind": "ops",
    "col": 0,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:406",
    "row": 3
   },
   {
    "id": "s1_lm_gemm",
    "label": "bf16_gemm_nt",
    "sub": "LM head GEMM→logits",
    "kind": "gemm",
    "col": 0,
    "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/sampler_utils.py:29",
    "wt": "lm_head",
    "row": 4
   },
   {
    "id": "s1_logits",
    "label": "logits",
    "sub": "输出占位 [n,vocab] fp32",
    "kind": "io",
    "col": 0,
    "tag": "io",
    "row": 5
   }
  ],
  "side": [
   {
    "title": "DSpark 草稿链",
    "nodes": [
     {
      "id": "s1_dflash_store",
      "label": "dflash_input_store_tl",
      "sub": "层37-39 attn-norm 后取特征 mean-reduce",
      "kind": "ops",
      "col": 1,
      "ev": "third_party/DeepInfer/deepinfer/model_executor/models/decoder_layer.py:95",
      "row": 0
     },
     {
      "id": "s1_dproj",
      "label": "projection(fc)",
      "sub": "[n,3×5120]→[n,5120] 目标层特征融合",
      "kind": "gemm",
      "col": 1,
      "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:228",
      "wt": "projection",
      "row": 1
     },
     {
      "id": "s1_dproj_norm",
      "label": "projection_norm",
      "sub": "RMSNorm 5120",
      "kind": "norm",
      "col": 1,
      "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:228",
      "row": 2
     },
     {
      "id": "s1_main_kv_proj",
      "label": "main_kv_proj",
      "sub": "[n,5120]→[n,3×512] 3 层 main K",
      "kind": "gemm",
      "col": 1,
      "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:229",
      "wt": "main_kv_proj",
      "row": 3
     },
     {
      "id": "s1_upd_main_cache",
      "label": "update_main_cache",
      "sub": "fused 写 DFlash main swa_cache",
      "kind": "cache",
      "col": 1,
      "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:1043",
      "row": 4
     },
     {
      "id": "s1_dflash_layers",
      "label": "3×DFlashDecoderLayer",
      "sub": "draft 层循环占位→⑤ col2/col3 逐算子",
      "kind": "io",
      "col": 1,
      "tag": "io",
      "row": 5
     }
    ],
    "chains": [
     [
      "s1_dflash_store",
      "s1_dproj",
      "s1_dproj_norm",
      "s1_main_kv_proj",
      "s1_upd_main_cache",
      "s1_dflash_layers"
     ]
    ]
   }
  ],
  "layer": {
   "title": "DecoderLayer × 40",
   "summary": "② 层内 mHC + Q/KV 投影与量化 + Compressor → ③ SWA/CA/ICA 缓存 + 稀疏 index + 注意力 + O 投影 → ④ MoE 路由 + EP 计算 + 共享专家",
   "sections": [
    {
     "id": "layer_mhc",
     "title": "② 层内 mHC + Q/KV 投影与量化 + Compressor",
     "summary": "每层：mega_mhc(post+pre+norm+cast)×2 → v41f_qkv_lora(decode 融合)/q_a_kv_swa_proj(prefill) → q_a_norm → q_b_proj → current_hidden_proj → compress_and_update_state(C2 门控池化 / C1 直通) → CA 写+pre_rope_kv；mhc_pre_big_fuse/split_mixes/sinkhorn 为非 mega 变体。",
     "cols": [
      "mHC 融合算子",
      "Q/KV 投影与量化",
      "Compressor C1/C2"
     ],
     "nodes": [
      {
       "id": "s2_expand",
       "label": "expand_to_mhc_fwd",
       "sub": "仅首层；[n,5120]→[n,4,5120]",
       "kind": "ops",
       "col": 0,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/hc.py:199",
       "row": 0
      },
      {
       "id": "s2_mega_mhc",
       "label": "deep_gemm.mega_mhc",
       "sub": "post+pre+norm+cast 融合，每子层×1（层内×2）",
       "kind": "ops",
       "col": 0,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/hc.py:263",
       "row": 1
      },
      {
       "id": "s2_big_fuse",
       "label": "mhc_pre_big_fuse_fwd",
       "sub": "变体：非 shifted 首层 attn pre（含 reduce）",
       "kind": "ops",
       "col": 0,
       "tag": "variant",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mhc_modeling.py:121",
       "row": 2
      },
      {
       "id": "s2_prenorm_gemm",
       "label": "tf32_hc_prenorm_gemm",
       "sub": "变体：非 mega pre 的 split-K GEMM",
       "kind": "gemm",
       "col": 0,
       "tag": "variant",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mhc_ops.py:106",
       "wt": "hc_fn (mHC)",
       "row": 3
      },
      {
       "id": "s2_reduce_norm",
       "label": "mhc_reduce_partials+norm",
       "sub": "变体：mhc_reduce_partials_and_rmsnorm",
       "kind": "norm",
       "col": 0,
       "tag": "variant",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mhc_ops.py:133",
       "row": 4
      },
      {
       "id": "s2_split_mixes",
       "label": "mhc_pre_split_mixes_fwd",
       "sub": "变体：hc_shifted 非 mega pre mix 拆分",
       "kind": "ops",
       "col": 0,
       "tag": "variant",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mhc_ops.py:73",
       "row": 5
      },
      {
       "id": "s2_sinkhorn",
       "label": "mhc_sinkhorn_fwd",
       "sub": "变体：comb_res_mix 归一化",
       "kind": "ops",
       "col": 0,
       "tag": "variant",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mhc_ops.py:93",
       "row": 6
      },
      {
       "id": "s2_per_token_cast",
       "label": "per_token_cast",
       "sub": "变体：非 mxfp8 128-gran 时单独 cast",
       "kind": "quant",
       "col": 0,
       "tag": "variant",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/hc.py:306",
       "row": 7
      },
      {
       "id": "s2_q_a_kv_swa_proj",
       "label": "q_a_kv_swa_proj",
       "sub": "Q_A+KV_SWA 融合 [5120]→[1280+512]",
       "kind": "gemm",
       "col": 1,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:425",
       "wt": "q_a_kv_swa_proj",
       "row": 0
      },
      {
       "id": "s2_v41f_qkv",
       "label": "v41f_qkv_lora",
       "sub": "decode 融合 Q_A+KV_A+q_a_norm+q_b+KV 写",
       "kind": "gemm",
       "col": 1,
       "tag": "decode",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/v41f_projections.py:138",
       "wt": "q_a_kv_swa+q_b (fused)",
       "row": 1
      },
      {
       "id": "s2_q_a_norm",
       "label": "q_a_norm(norm+cast)",
       "sub": "norm_forward_and_cast [1280]",
       "kind": "norm",
       "col": 1,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:492",
       "row": 2
      },
      {
       "id": "s2_q_b_proj",
       "label": "q_b_proj",
       "sub": "q_b 含 index q_B 列 [1280]→[32768+]",
       "kind": "gemm",
       "col": 1,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:492",
       "wt": "q_b_proj",
       "row": 3
      },
      {
       "id": "s2_q_b_rope",
       "label": "fused_norm_rope_cast_store",
       "sub": "q_b norm+rope；仅非 fused-attn 配置兜底",
       "kind": "rope",
       "col": 1,
       "tag": "variant",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:171",
       "row": 4
      },
      {
       "id": "s2_kv_swa_proj",
       "label": "kv_swa_proj",
       "sub": "YOCO swa_share_hidden 变体投影",
       "kind": "gemm",
       "col": 1,
       "tag": "variant",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:428",
       "wt": "kv_swa_proj",
       "row": 5
      },
      {
       "id": "s2_cur_hidden_proj",
       "label": "current_hidden_proj",
       "sub": "KV A+Gate+index 融合（fp32 输出）",
       "kind": "gemm",
       "col": 2,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:527",
       "wt": "current_hidden_proj",
       "row": 0
      },
      {
       "id": "s2_shared_kv_proj",
       "label": "shared_hidden_kv_proj",
       "sub": "YOCO：共享 hidden→KV（consumer 源）",
       "kind": "gemm",
       "col": 2,
       "tag": "yoco",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:842",
       "wt": "shared_hidden_kv_proj",
       "row": 1
      },
      {
       "id": "s2_compress_decode",
       "label": "compress_and_update_state",
       "sub": "…_decode：C2 门控池化+state 更新（decode）",
       "kind": "ops",
       "col": 2,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/compress.py:115",
       "row": 2
      },
      {
       "id": "s2_compress_prefill",
       "label": "compress_and_update_state",
       "sub": "…_prefill：C2 门控池化（prefill 差异）",
       "kind": "ops",
       "col": 2,
       "tag": "prefill",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/compress.py:102",
       "row": 3
      },
      {
       "id": "s2_ca_store",
       "label": "fused_norm_rope_cast_store",
       "sub": "CA 写 + pre_rope_kv 输出",
       "kind": "cache",
       "col": 2,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/compress.py:176",
       "row": 4
      },
      {
       "id": "s2_gather_c1",
       "label": "gather_tl",
       "sub": "C1 直通：CP 行序恢复/镜像（prefill CP）",
       "kind": "ops",
       "col": 2,
       "tag": "prefill",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/compress.py:96",
       "row": 5
      }
     ],
     "chains": [
      [
       "s2_expand",
       "s2_mega_mhc"
      ],
      [
       "s2_v41f_qkv"
      ],
      [
       "s2_cur_hidden_proj",
       "s2_compress_decode",
       "s2_ca_store"
      ]
     ],
     "edges": [
      {
       "from": "s2_mega_mhc",
       "to": "s2_v41f_qkv",
       "label": "attn-norm 输出 fp8",
       "tone": "default"
      },
      {
       "from": "s2_v41f_qkv",
       "to": "s2_cur_hidden_proj",
       "label": "KV 投影（hidden 侧）",
       "tone": "kv"
      },
      {
       "from": "s2_q_a_kv_swa_proj",
       "to": "s2_q_a_norm",
       "label": "q_a [n,1280]",
       "tone": "default"
      },
      {
       "from": "s2_q_a_norm",
       "to": "s2_q_b_proj",
       "label": "[n,1280]",
       "tone": "default"
      },
      {
       "from": "s2_cur_hidden_proj",
       "to": "s2_compress_decode",
       "label": "[n,1152] fp32",
       "tone": "kv"
      },
      {
       "from": "s2_compress_decode",
       "to": "s2_ca_store",
       "label": "[n,576] C2",
       "tone": "kv"
      },
      {
       "from": "s2_compress_prefill",
       "to": "s2_ca_store",
       "label": "prefill 变体",
       "tone": "kv"
      },
      {
       "from": "s2_shared_kv_proj",
       "to": "s2_compress_decode",
       "label": "YOCO KV（shared hidden）",
       "tone": "special"
      },
      {
       "from": "s2_gather_c1",
       "to": "s2_ca_store",
       "label": "C1 直通（CP 排序）",
       "tone": "kv"
      },
      {
       "from": "s2_ca_store",
       "to": "s2_mega_mhc",
       "label": "经③注意力后→ffn post+pre+norm",
       "tone": "default"
      }
     ],
     "ncols": 3,
     "rows": 8
    },
    {
     "id": "attn_cache",
     "title": "③ SWA/CA/ICA 缓存 + 稀疏 index + 注意力 + O 投影",
     "summary": "SWA 写(fused store)/CA·SWA load → index Q/K FP4 量化写读(store_index_kv) → MQA logits(fused_norm_rope_attn_rope_cast 内含 q norm+rope+attn+rope+cast；回退 flash_mla_*)→ deep_select.topk → Wv fp8_einsum / v41f_wv_o_proj 融合 → out_proj。",
     "cols": [
      "SWA/CA 缓存读写",
      "index_attn Q/K 量化与缓存",
      "MQA logits + topk",
      "注意力 + Wv/O 投影"
     ],
     "nodes": [
      {
       "id": "s3_kvswa_store",
       "label": "fused_norm_rope_cast_store",
       "sub": "kv_swa norm+rope+e4m3 cast+store",
       "kind": "cache",
       "col": 0,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:467",
       "row": 0
      },
      {
       "id": "s3_swa_store",
       "label": "store_kv_cache_tl",
       "sub": "SWA 环形写 cache（prefill）",
       "kind": "cache",
       "col": 0,
       "tag": "prefill",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:947",
       "row": 1
      },
      {
       "id": "s3_load_ca",
       "label": "load_paged_kv_cache_tl",
       "sub": "CA 主 KV 解压 load [total_k_compressed]",
       "kind": "cache",
       "col": 0,
       "tag": "prefill",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:922",
       "row": 2
      },
      {
       "id": "s3_load_swa",
       "label": "load_paged_kv_cache_tl",
       "sub": "SWA KV load [num_seqs×window]",
       "kind": "cache",
       "col": 0,
       "tag": "prefill",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:933",
       "row": 3
      },
      {
       "id": "s3_kv_index_cat",
       "label": "kv_index_cat_tl",
       "sub": "prefill：SWA+CA 索引拼接（跨层缓存复用）",
       "kind": "ops",
       "col": 0,
       "tag": "prefill",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:643",
       "row": 4
      },
      {
       "id": "s3_idxq_quant",
       "label": "fused_norm_rope_cast_store",
       "sub": "index Q rope+e2m1 FP4 量化",
       "kind": "quant",
       "col": 1,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:164",
       "row": 0
      },
      {
       "id": "s3_kproj",
       "label": "k_proj (KProject)",
       "sub": "pre_rope_kv→index K 线性",
       "kind": "gemm",
       "col": 1,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:141",
       "wt": "k_proj",
       "row": 1
      },
      {
       "id": "s3_idxk_store",
       "label": "store_index_kv",
       "sub": "KProject norm+rope+FP4→ica_cache",
       "kind": "cache",
       "col": 1,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:143",
       "row": 2
      },
      {
       "id": "s3_load_ica",
       "label": "load_paged_kv_cache_tl",
       "sub": "ica_cache load（prefill；decode 直读）",
       "kind": "cache",
       "col": 1,
       "tag": "prefill",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:187",
       "row": 3
      },
      {
       "id": "s3_restore_cand",
       "label": "restore_candidate_indices",
       "sub": "候选块内 topk→全局 index（in-place）",
       "kind": "ops",
       "col": 1,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:371",
       "row": 4
      },
      {
       "id": "s3_convert_idx",
       "label": "convert_kv_index_tl",
       "sub": "decode：逻辑 index→kvcache 物理 slot",
       "kind": "ops",
       "col": 1,
       "tag": "decode",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:505",
       "row": 5
      },
      {
       "id": "s3_meta_sparse",
       "label": "get_sparse_mqa_logits_meta",
       "sub": "…_sparse_mqa_logits_metadata prefill",
       "kind": "ops",
       "col": 2,
       "tag": "prefill",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:270",
       "row": 0
      },
      {
       "id": "s3_meta_paged",
       "label": "get_paged_mqa_logits_meta",
       "sub": "…_paged_mqa_logits_metadata decode",
       "kind": "ops",
       "col": 2,
       "tag": "decode",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:389",
       "row": 1
      },
      {
       "id": "s3_meta_paged_sparse",
       "label": "get_paged_sparse_mqa_meta",
       "sub": "…_paged_sparse_mqa_logits_metadata",
       "kind": "ops",
       "col": 2,
       "tag": "decode",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:407",
       "row": 2
      },
      {
       "id": "s3_mqa_dense_pf",
       "label": "fp8_fp4_mqa_logits",
       "sub": "prefill 密集 MQA logits（relu·weights）",
       "kind": "gemm",
       "col": 2,
       "tag": "prefill",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:296",
       "row": 3
      },
      {
       "id": "s3_mqa_sparse_pf",
       "label": "fp8_fp4_sparse_mqa_logits",
       "sub": "prefill 候选块内 MQA（candidate 复用）",
       "kind": "gemm",
       "col": 2,
       "tag": "prefill",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:314",
       "row": 4
      },
      {
       "id": "s3_mqa_paged_dc",
       "label": "fp8_fp4_paged_mqa_logits",
       "sub": "decode 分页 MQA logits",
       "kind": "gemm",
       "col": 2,
       "tag": "decode",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:431",
       "row": 5
      },
      {
       "id": "s3_mqa_paged_sp",
       "label": "fp8_fp4_paged_sp_logits",
       "sub": "…_paged_sparse_mqa_logits decode",
       "kind": "gemm",
       "col": 2,
       "tag": "decode",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:444",
       "row": 6
      },
      {
       "id": "s3_topk",
       "label": "deep_select.topk",
       "sub": "每 query 选 top-512（候选 2048 内）",
       "kind": "topk",
       "col": 2,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:491",
       "row": 7
      },
      {
       "id": "s3_attn_fused",
       "label": "fused_norm_rope_attn_cast",
       "sub": "fused_norm_rope_attn_rope_cast 融合",
       "kind": "attn",
       "col": 3,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/attention_backend.py:104",
       "row": 0
      },
      {
       "id": "s3_attn_kvcache",
       "label": "flash_mla_with_kvcache",
       "sub": "非 fused 回退（decode）",
       "kind": "attn",
       "col": 3,
       "tag": "variant",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/attention_backend.py:120",
       "row": 1
      },
      {
       "id": "s3_attn_sparse",
       "label": "flash_mla_sparse_fwd",
       "sub": "非 fused 回退（prefill）",
       "kind": "attn",
       "col": 3,
       "tag": "variant",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/attention_backend.py:62",
       "row": 2
      },
      {
       "id": "s3_ctx_cast",
       "label": "per_token_cast",
       "sub": "context→fp8（仅非 fused 输出路径）",
       "kind": "quant",
       "col": 3,
       "tag": "variant",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:212",
       "row": 3
      },
      {
       "id": "s3_wv_einsum",
       "label": "deep_gemm.fp8_einsum",
       "sub": "Wv 分组 bhr,hdr→bhd [n,8,1024]",
       "kind": "gemm",
       "col": 3,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:230",
       "wt": "wv_weight",
       "row": 4
      },
      {
       "id": "s3_v41f_wv_o",
       "label": "v41f_wv_o_proj",
       "sub": "decode 融合 Wv einsum+out_proj",
       "kind": "gemm",
       "col": 3,
       "tag": "decode",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/v41f_projections.py:99",
       "wt": "wv_weight+out_proj",
       "row": 5
      },
      {
       "id": "s3_out_proj",
       "label": "out_proj (fp8_fp4_gemm)",
       "sub": "[n,8×1024]→[n,5120]（prefill/回退）",
       "kind": "gemm",
       "col": 3,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:240",
       "wt": "out_proj",
       "row": 6
      }
     ],
     "chains": [
      [
       "s3_kvswa_store",
       "s3_swa_store",
       "s3_load_ca",
       "s3_load_swa",
       "s3_kv_index_cat"
      ],
      [
       "s3_idxq_quant",
       "s3_kproj",
       "s3_idxk_store",
       "s3_load_ica",
       "s3_convert_idx"
      ],
      [
       "s3_meta_paged",
       "s3_mqa_paged_dc",
       "s3_topk"
      ],
      [
       "s3_attn_fused",
       "s3_v41f_wv_o"
      ]
     ],
     "edges": [
      {
       "from": "s3_kvswa_store",
       "to": "s3_swa_store",
       "label": "prefill 双写路径",
       "tone": "kv"
      },
      {
       "from": "s3_idxq_quant",
       "to": "s3_mqa_paged_dc",
       "label": "q_fp4/sf",
       "tone": "kv"
      },
      {
       "from": "s3_idxq_quant",
       "to": "s3_mqa_dense_pf",
       "label": "prefill q_fp4",
       "tone": "kv"
      },
      {
       "from": "s3_kproj",
       "to": "s3_idxk_store",
       "label": "index K",
       "tone": "kv"
      },
      {
       "from": "s3_idxk_store",
       "to": "s3_load_ica",
       "label": "写后读 ica_cache（prefill）",
       "tone": "kv"
      },
      {
       "from": "s3_load_ica",
       "to": "s3_mqa_sparse_pf",
       "label": "index K（prefill）",
       "tone": "kv"
      },
      {
       "from": "s3_meta_paged",
       "to": "s3_mqa_paged_dc",
       "label": "sched meta",
       "tone": "kv"
      },
      {
       "from": "s3_meta_paged_sparse",
       "to": "s3_mqa_paged_sp",
       "label": "sched meta",
       "tone": "kv"
      },
      {
       "from": "s3_meta_sparse",
       "to": "s3_mqa_sparse_pf",
       "label": "sched meta",
       "tone": "kv"
      },
      {
       "from": "s3_mqa_paged_dc",
       "to": "s3_topk",
       "label": "p_sum [n,2048]",
       "tone": "kv"
      },
      {
       "from": "s3_mqa_dense_pf",
       "to": "s3_topk",
       "label": "p_sum [n,2048]",
       "tone": "kv"
      },
      {
       "from": "s3_mqa_sparse_pf",
       "to": "s3_topk",
       "label": "p_sum [n,2048]",
       "tone": "kv"
      },
      {
       "from": "s3_mqa_paged_sp",
       "to": "s3_topk",
       "label": "p_sum [n,2048]",
       "tone": "kv"
      },
      {
       "from": "s3_topk",
       "to": "s3_restore_cand",
       "label": "候选内索引",
       "tone": "kv"
      },
      {
       "from": "s3_topk",
       "to": "s3_convert_idx",
       "label": "topk idx",
       "tone": "kv"
      },
      {
       "from": "s3_convert_idx",
       "to": "s3_attn_fused",
       "label": "kv_ca_index",
       "tone": "kv"
      },
      {
       "from": "s3_restore_cand",
       "to": "s3_attn_fused",
       "label": "prefill index",
       "tone": "kv"
      },
      {
       "from": "s3_load_ca",
       "to": "s3_attn_fused",
       "label": "CA KV（prefill load）",
       "tone": "kv"
      },
      {
       "from": "s3_load_swa",
       "to": "s3_attn_fused",
       "label": "SWA KV",
       "tone": "kv"
      },
      {
       "from": "s3_attn_fused",
       "to": "s3_v41f_wv_o",
       "label": "context fp8",
       "tone": "kv"
      },
      {
       "from": "s3_attn_fused",
       "to": "s3_wv_einsum",
       "label": "context fp8（prefill/回退）",
       "tone": "kv"
      },
      {
       "from": "s3_attn_fused",
       "to": "s3_ctx_cast",
       "label": "非 fused 输出需 cast",
       "tone": "default"
      },
      {
       "from": "s3_wv_einsum",
       "to": "s3_out_proj",
       "label": "[n,8×1024]",
       "tone": "default"
      }
     ],
     "ncols": 4,
     "rows": 8
    },
    {
     "id": "moe",
     "title": "④ MoE 路由 + EP 计算 + 共享专家",
     "summary": "bf16_mega_gate（内含 sqrtsoftplus 评分 + noaux_tc topk + norm_topk_prob 归一化）→ EPBuffer.dispatch → m_grouped_fp8_fp4_gemm_nt_contiguous(gate_up) → swiglu_forward_and_per_token_cast → m_grouped_fp8_fp4_gemm_nt_contiguous(down) → EPBuffer.combine(+shared)；NVL 域内走 deep_gemm.fp8_fp4_mega_moe 全融合变体。",
     "cols": [
      "routing",
      "EP dispatch+计算",
      "共享专家",
      "mega_moe 变体"
     ],
     "nodes": [
      {
       "id": "s4_gate",
       "label": "deep_gemm.bf16_mega_gate",
       "sub": "内含 sqrtsoftplus+noaux_tc topk+norm",
       "kind": "ops",
       "col": 0,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:402",
       "row": 0
      },
      {
       "id": "s4_dispatch",
       "label": "EPBuffer.dispatch",
       "sub": "topk→EP 通信流（do_expand）",
       "kind": "comm",
       "col": 1,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:471",
       "row": 0
      },
      {
       "id": "s4_gate_up",
       "label": "m_grouped_fp8_fp4_gemm",
       "sub": "…_nt_contiguous（gate_up）",
       "kind": "gemm",
       "col": 1,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:125",
       "wt": "gate_up_proj",
       "row": 1
      },
      {
       "id": "s4_swiglu",
       "label": "swiglu_forward_and_cast",
       "sub": "…_per_token_cast + topk 权重乘",
       "kind": "act",
       "col": 1,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:438",
       "row": 2
      },
      {
       "id": "s4_down",
       "label": "m_grouped_fp8_fp4_gemm",
       "sub": "…_nt_contiguous（down）",
       "kind": "gemm",
       "col": 1,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:451",
       "wt": "down_proj",
       "row": 3
      },
      {
       "id": "s4_combine",
       "label": "EPBuffer.combine",
       "sub": "专家结果×topk_weights 合并+shared bias",
       "kind": "comm",
       "col": 1,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:502",
       "row": 4
      },
      {
       "id": "s4_shared_up",
       "label": "shared_gate_up_proj",
       "sub": "[5120]→[2×2048]（bf16/fp8）",
       "kind": "gemm",
       "col": 2,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:520",
       "wt": "shared_gate_up",
       "row": 0
      },
      {
       "id": "s4_shared_swiglu",
       "label": "swiglu_forward_and_cast",
       "sub": "shared swiglu（复用同一 kernel）",
       "kind": "act",
       "col": 2,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:521",
       "row": 1
      },
      {
       "id": "s4_shared_down",
       "label": "shared_down_proj",
       "sub": "[2048]→[5120]",
       "kind": "gemm",
       "col": 2,
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:526",
       "wt": "shared_down",
       "row": 2
      },
      {
       "id": "s4_mega_moe_fp8",
       "label": "deep_gemm.fp8_fp4_mega_moe",
       "sub": "NVL 域内：gate+gemm+combine+shared 全融合",
       "kind": "gemm",
       "col": 3,
       "tag": "variant",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:549",
       "wt": "experts+shared (fused)",
       "row": 0
      },
      {
       "id": "s4_mega_moe_bf16",
       "label": "deep_gemm.bf16_mega_moe",
       "sub": "bf16 变体（非 fp8 act）",
       "kind": "gemm",
       "col": 3,
       "tag": "variant",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:262",
       "wt": "experts+shared (fused)",
       "row": 1
      },
      {
       "id": "s4_grouped_bf16",
       "label": "m_grouped_bf16_gemm_nt",
       "sub": "m_grouped_bf16_gemm_nt_contiguous 兜底",
       "kind": "gemm",
       "col": 3,
       "tag": "variant",
       "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/mlp.py:136",
       "wt": "experts.gate_up/down",
       "row": 2
      }
     ],
     "chains": [
      [
       "s4_gate"
      ],
      [
       "s4_dispatch",
       "s4_gate_up",
       "s4_swiglu",
       "s4_down",
       "s4_combine"
      ],
      [
       "s4_shared_up",
       "s4_shared_swiglu",
       "s4_shared_down"
      ],
      [
       "s4_mega_moe_fp8"
      ]
     ],
     "edges": [
      {
       "from": "s4_gate",
       "to": "s4_dispatch",
       "label": "topk_idx/weights",
       "tone": "expert"
      },
      {
       "from": "s4_dispatch",
       "to": "s4_gate_up",
       "label": "dispatched tokens",
       "tone": "expert"
      },
      {
       "from": "s4_gate_up",
       "to": "s4_swiglu",
       "label": "gate_up out",
       "tone": "expert"
      },
      {
       "from": "s4_swiglu",
       "to": "s4_down",
       "label": "fp8 activations",
       "tone": "expert"
      },
      {
       "from": "s4_down",
       "to": "s4_combine",
       "label": "expert out",
       "tone": "expert"
      },
      {
       "from": "s4_shared_up",
       "to": "s4_shared_swiglu",
       "label": "[n,2×2048]",
       "tone": "shared"
      },
      {
       "from": "s4_shared_swiglu",
       "to": "s4_shared_down",
       "label": "[n,2048]",
       "tone": "shared"
      },
      {
       "from": "s4_shared_down",
       "to": "s4_combine",
       "label": "shared bias",
       "tone": "shared"
      },
      {
       "from": "s4_gate",
       "to": "s4_mega_moe_fp8",
       "label": "变体：gate 在内部",
       "tone": "special"
      }
     ],
     "ncols": 4,
     "rows": 5
    }
   ]
  },
  "branch": {
   "id": "yoco_spec",
   "title": "⑤ YOCO 截断/CP、跨层共享、DFlash 投机链、主采样验证",
   "summary": "YOCO：compact 截断+shared_hidden/pre_rope_kv/topk 跨层传递（CrossLayerRuntime）；share-kv/index/candidate 区段复用；DFlash：main cache 写入→3×DFlashDecoderLayer(draft attn+MoE)→hc 折叠→markov_w1/w2→confidence_head_fused→fused_sample→store_mtp_info；主采样含 DSpark 拒绝验证（remap_draft_topk/get_accept_result）。",
   "cols": [
    "YOCO/CP 跨层",
    "share/candidate 复用",
    "DFlash draft attn",
    "DFlash 采样头",
    "主采样/验证"
   ],
   "nodes": [
    {
     "id": "s5_yoco_compact",
     "label": "compact_yoco_boundary",
     "sub": "prefill 截断：yoco_boundary_compact",
     "kind": "ops",
     "col": 0,
     "tag": "prefill",
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/yoco.py:126",
     "row": 0
    },
    {
     "id": "s5_yoco_full_kv",
     "label": "store_yoco_full_kv",
     "sub": "prefill compact：full hidden→KV 写",
     "kind": "cache",
     "col": 0,
     "tag": "prefill",
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:764",
     "row": 1
    },
    {
     "id": "s5_cp_ag",
     "label": "userbuffer.cp.all_gather",
     "sub": "CP>1 prefill：KV 跨 rank all-gather",
     "kind": "comm",
     "col": 0,
     "tag": "prefill",
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:484",
     "row": 2
    },
    {
     "id": "s5_gather_mirror",
     "label": "gather_tl",
     "sub": "mirror_cp_reverse_index 行序恢复",
     "kind": "ops",
     "col": 0,
     "tag": "prefill",
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/deepseek.py:272",
     "row": 3
    },
    {
     "id": "s5_cand_max",
     "label": "candidate_block_max_tl",
     "sub": "候选块 score reduce（source 层）",
     "kind": "topk",
     "col": 1,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:212",
     "row": 0
    },
    {
     "id": "s5_cand_topk",
     "label": "deep_select.topk",
     "sub": "候选 2048 blocks→top-512 块索引（跨层复用）",
     "kind": "topk",
     "col": 1,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:213",
     "row": 1
    },
    {
     "id": "s5_block_cand",
     "label": "block_candidate_idxs",
     "sub": "跨层候选块复用占位（CrossLayerRuntime）",
     "kind": "io",
     "col": 1,
     "tag": "io",
     "row": 2
    },
    {
     "id": "s5_cand_lens",
     "label": "get_candidate_compact_lens",
     "sub": "候选块内有效长度（组内复用）",
     "kind": "ops",
     "col": 1,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/index_attn.py:239",
     "row": 3
    },
    {
     "id": "s5_draft_embed",
     "label": "embed_draft_init_tokens",
     "sub": "golden+noise token→embed（gather）",
     "kind": "ops",
     "col": 2,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:248",
     "row": 0
    },
    {
     "id": "s5_draft_attn_norm",
     "label": "deep_gemm.mega_mhc",
     "sub": "draft attn-norm（post+pre+norm）",
     "kind": "ops",
     "col": 2,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/decoder_layer.py:231",
     "row": 1
    },
    {
     "id": "s5_draft_qkv",
     "label": "v41f_qkv_lora",
     "sub": "draft q/kv 融合投影+KV 写（decode）",
     "kind": "gemm",
     "col": 2,
     "tag": "decode",
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:1068",
     "wt": "draft q/kv",
     "row": 2
    },
    {
     "id": "s5_draft_kv_store",
     "label": "fused_norm_rope_cast_store",
     "sub": "draft KV norm+rope+e4m3 写 swa_cache",
     "kind": "cache",
     "col": 2,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:1086",
     "row": 3
    },
    {
     "id": "s5_draft_attn",
     "label": "fused_norm_rope_attn_cast",
     "sub": "draft decode attn（fused）",
     "kind": "attn",
     "col": 2,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:1109",
     "row": 4
    },
    {
     "id": "s5_draft_wv_o",
     "label": "v41f_wv_o_proj",
     "sub": "draft Wv+O 融合",
     "kind": "gemm",
     "col": 2,
     "tag": "decode",
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:1123",
     "wt": "draft wv+o",
     "row": 5
    },
    {
     "id": "s5_draft_ffn_norm",
     "label": "deep_gemm.mega_mhc",
     "sub": "draft ffn-norm（post+pre+norm）",
     "kind": "ops",
     "col": 2,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/decoder_layer.py:237",
     "row": 6
    },
    {
     "id": "s5_draft_moe",
     "label": "DFlash MoE",
     "sub": "同④：bf16_mega_gate→…→combine/mega_moe",
     "kind": "io",
     "col": 2,
     "tag": "io",
     "row": 7
    },
    {
     "id": "s5_draft_hc_post",
     "label": "mhc_post_fwd",
     "sub": "draft trunk 折叠",
     "kind": "ops",
     "col": 3,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:268",
     "row": 0
    },
    {
     "id": "s5_draft_mix",
     "label": "mhc_pre_apply_mix_fwd",
     "sub": "hc_shifted 折叠（draft）",
     "kind": "ops",
     "col": 3,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:271",
     "row": 1
    },
    {
     "id": "s5_post_norm",
     "label": "post_norm(norm_fwd)",
     "sub": "RMSNorm 5120",
     "kind": "norm",
     "col": 3,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:300",
     "row": 2
    },
    {
     "id": "s5_logits_next",
     "label": "bf16_gemm_nt",
     "sub": "draft logits [n×block, vocab]",
     "kind": "gemm",
     "col": 3,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:301",
     "wt": "draft lm_head",
     "row": 3
    },
    {
     "id": "s5_markov_w1",
     "label": "markov_w1",
     "sub": "vocab→markov_rank embedding lookup",
     "kind": "ops",
     "col": 3,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:314",
     "row": 4
    },
    {
     "id": "s5_markov_w2",
     "label": "markov_w2",
     "sub": "markov_rank→vocab GEMM（out_acc 累加）",
     "kind": "gemm",
     "col": 3,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:315",
     "wt": "markov_w2",
     "row": 5
    },
    {
     "id": "s5_conf_head",
     "label": "confidence_head_fused",
     "sub": "sigmoid(cat(h,markov)@w/temp) 每步×1",
     "kind": "act",
     "col": 3,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:77",
     "row": 6
    },
    {
     "id": "s5_draft_topk",
     "label": "deep_select.topk",
     "sub": "force_topk 截断 logits",
     "kind": "topk",
     "col": 3,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:327",
     "row": 7
    },
    {
     "id": "s5_draft_sample",
     "label": "fused_sample_tl",
     "sub": "draft 采样（tag=mtp）",
     "kind": "ops",
     "col": 3,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:334",
     "row": 8
    },
    {
     "id": "s5_mtp_store",
     "label": "store_mtp_info_tl",
     "sub": "写 mtp_info_pool（供下轮验证）",
     "kind": "cache",
     "col": 3,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/models/mtp/dflash.py:346",
     "row": 9
    },
    {
     "id": "s5_prep_verify",
     "label": "prepare_verification_input",
     "sub": "decode 验证输入打包",
     "kind": "ops",
     "col": 4,
     "tag": "decode",
     "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:417",
     "row": 0
    },
    {
     "id": "s5_main_topk",
     "label": "deep_select.topk",
     "sub": "force_topk 截断（prefill 同）",
     "kind": "topk",
     "col": 4,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/sampler_utils.py:166",
     "row": 1
    },
    {
     "id": "s5_remap",
     "label": "remap_draft_topk_tl",
     "sub": "draft topk 空间→当前 topk 空间",
     "kind": "ops",
     "col": 4,
     "tag": "decode",
     "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/sampler_utils.py:173",
     "row": 2
    },
    {
     "id": "s5_main_sample",
     "label": "fused_sample_tl",
     "sub": "rejection 采样（is_verify）",
     "kind": "ops",
     "col": 4,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/sampler_utils.py:185",
     "row": 3
    },
    {
     "id": "s5_accept",
     "label": "get_accept_result_tl",
     "sub": "接受决策+confidence 统计",
     "kind": "ops",
     "col": 4,
     "tag": "decode",
     "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:528",
     "row": 4
    },
    {
     "id": "s5_map_lookup",
     "label": "map_lookup_tl",
     "sub": "候选→vocab id/logprob 反查",
     "kind": "ops",
     "col": 4,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:518",
     "row": 5
    },
    {
     "id": "s5_finalize",
     "label": "finalize_sampling_tl",
     "sub": "token/logprob/统计落盘",
     "kind": "ops",
     "col": 4,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:598",
     "row": 6
    },
    {
     "id": "s5_bitmask",
     "label": "apply_token_bitmask",
     "sub": "结构化输出掩码（可选）",
     "kind": "ops",
     "col": 4,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:385",
     "row": 7
    },
    {
     "id": "s5_sum_smaller",
     "label": "get_sum_smaller_probs",
     "sub": "sum_smaller_probs（可选）",
     "kind": "ops",
     "col": 4,
     "ev": "third_party/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:577",
     "row": 8
    }
   ],
   "chains": [
    [
     "s5_yoco_compact",
     "s5_yoco_full_kv",
     "s5_cp_ag",
     "s5_gather_mirror"
    ],
    [
     "s5_cand_max",
     "s5_cand_topk",
     "s5_block_cand",
     "s5_cand_lens"
    ],
    [
     "s5_draft_embed",
     "s5_draft_attn_norm",
     "s5_draft_qkv",
     "s5_draft_kv_store",
     "s5_draft_attn",
     "s5_draft_wv_o",
     "s5_draft_ffn_norm",
     "s5_draft_moe"
    ],
    [
     "s5_draft_hc_post",
     "s5_draft_mix",
     "s5_post_norm",
     "s5_logits_next",
     "s5_markov_w1",
     "s5_markov_w2",
     "s5_conf_head",
     "s5_draft_topk",
     "s5_draft_sample",
     "s5_mtp_store"
    ],
    [
     "s5_prep_verify",
     "s5_main_topk",
     "s5_remap",
     "s5_main_sample",
     "s5_accept",
     "s5_map_lookup",
     "s5_finalize"
    ]
   ],
   "edges": [
    {
     "from": "s5_yoco_compact",
     "to": "s5_yoco_full_kv",
     "label": "full hidden（compact 前）",
     "tone": "special"
    },
    {
     "from": "s5_cand_max",
     "to": "s5_cand_topk",
     "label": "block scores",
     "tone": "special"
    },
    {
     "from": "s5_cand_topk",
     "to": "s5_block_cand",
     "label": "候选块索引（跨层）",
     "tone": "special"
    },
    {
     "from": "s5_block_cand",
     "to": "s5_cand_lens",
     "label": "consumer 换算",
     "tone": "special"
    },
    {
     "from": "s5_draft_embed",
     "to": "s5_draft_attn_norm",
     "label": "[n×block,5120]",
     "tone": "special"
    },
    {
     "from": "s5_draft_attn_norm",
     "to": "s5_draft_qkv",
     "label": "fp8 attn-norm",
     "tone": "special"
    },
    {
     "from": "s5_draft_qkv",
     "to": "s5_draft_kv_store",
     "label": "draft KV",
     "tone": "kv"
    },
    {
     "from": "s5_draft_kv_store",
     "to": "s5_draft_attn",
     "label": "写后读 swa_cache",
     "tone": "kv"
    },
    {
     "from": "s5_draft_attn",
     "to": "s5_draft_wv_o",
     "label": "context fp8",
     "tone": "kv"
    },
    {
     "from": "s5_draft_wv_o",
     "to": "s5_draft_ffn_norm",
     "label": "[n×block,5120]",
     "tone": "special"
    },
    {
     "from": "s5_draft_ffn_norm",
     "to": "s5_draft_moe",
     "label": "→④",
     "tone": "expert"
    },
    {
     "from": "s5_draft_moe",
     "to": "s5_draft_hc_post",
     "label": "draft 末层 out",
     "tone": "special"
    },
    {
     "from": "s5_draft_hc_post",
     "to": "s5_draft_mix",
     "label": "hc_shifted",
     "tone": "special"
    },
    {
     "from": "s5_draft_mix",
     "to": "s5_post_norm",
     "label": "[n×block,5120]",
     "tone": "special"
    },
    {
     "from": "s5_post_norm",
     "to": "s5_logits_next",
     "label": "[n×block,5120]",
     "tone": "special"
    },
    {
     "from": "s5_logits_next",
     "to": "s5_markov_w1",
     "label": "[n×block,vocab]",
     "tone": "default"
    },
    {
     "from": "s5_markov_w1",
     "to": "s5_markov_w2",
     "label": "[n×block,rank]",
     "tone": "default"
    },
    {
     "from": "s5_markov_w2",
     "to": "s5_conf_head",
     "label": "修正后 logits",
     "tone": "special"
    },
    {
     "from": "s5_markov_w1",
     "to": "s5_conf_head",
     "label": "markov_emb",
     "tone": "special"
    },
    {
     "from": "s5_markov_w2",
     "to": "s5_draft_topk",
     "label": "logits",
     "tone": "default"
    },
    {
     "from": "s5_draft_topk",
     "to": "s5_draft_sample",
     "label": "topk logits",
     "tone": "default"
    },
    {
     "from": "s5_draft_sample",
     "to": "s5_mtp_store",
     "label": "draft tokens/logprobs",
     "tone": "kv"
    },
    {
     "from": "s5_mtp_store",
     "to": "s5_prep_verify",
     "label": "下轮验证读取 pool",
     "tone": "special"
    },
    {
     "from": "s5_main_topk",
     "to": "s5_remap",
     "label": "topk 空间",
     "tone": "special"
    },
    {
     "from": "s5_remap",
     "to": "s5_main_sample",
     "label": "对齐后 draft logprobs",
     "tone": "special"
    },
    {
     "from": "s5_main_sample",
     "to": "s5_accept",
     "label": "accept_result",
     "tone": "special"
    },
    {
     "from": "s5_main_sample",
     "to": "s5_map_lookup",
     "label": "candidate ids",
     "tone": "default"
    },
    {
     "from": "s5_accept",
     "to": "s5_finalize",
     "label": "统计/置信",
     "tone": "special"
    },
    {
     "from": "s5_map_lookup",
     "to": "s5_finalize",
     "label": "token/logprob",
     "tone": "default"
    }
   ],
   "ncols": 5,
   "rows": 10
  }
 }
};
