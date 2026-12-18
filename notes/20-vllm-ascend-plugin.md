# vllm-ascend：NPU 硬件插件架构源码漫游（P6 开荒）

> 仓库：`third_party/vllm-ascend`（v0.30.0.post2 时代）
> 定位：P6 主线 —— **vLLM 怎么跑在昇腾 NPU 上**（hardware pluggable RFC 的实现）。
> 学习方式：只走一条线：**插件注册（entry_points）→ NPUPlatform（platform 接口实现）→
> KV cache builder → attention backend 选择 → NPUWorker**。
> 行号全部对照 `third_party/vllm-ascend/` 实际源码核验。

---

> 🖼 配图：[图 7](35-diagrams.md)（vLLM-Ascend 插件）

## 0. 一句话结论

vllm-ascend 是 vLLM 的**硬件插件**：通过 `entry_points` 注册 `NPUPlatform`（platform 接口实现）
和 4 个 general plugin，用「继承 + patch + 自定义算子」三种方式适配。核心思路是
**不 fork vLLM**：平台接口能覆盖的走接口（platform/KV builder/attention backend），
覆盖不到的用最小 patch（`vllm_ascend/patch/`），NPU 特有逻辑用继承
（`NPUWorker(GPUWorker)`、`NPUModelRunner(GPUModelRunner)`）。

---

## 1. 插件注册：entry_points（setup.py:506-521）

```python
entry_points={
    "vllm.platform_plugins": ["ascend = vllm_ascend:register"],
    "vllm.general_plugins": [
        "ascend_kv_connector = vllm_ascend:register_connector",
        "ascend_model_loader = vllm_ascend:register_model_loader",
        "ascend_service_profiling = vllm_ascend:register_service_profiling",
        "ascend_model = vllm_ascend:register_model",
    ],
}
```

`vllm_ascend/__init__.py`（核验过）：

- `register()` 返回 `"vllm_ascend.platform.NPUPlatform"`（:72-75）—— vLLM 按 qualname
  解析平台类。
- 4 个 general plugin 各自做一件事：注册 KV/EC/权重 connector、模型 loader（bigtensor/netloader/
  rfork）、profiling 配置、模型注册。
- `_ensure_global_patch()`（:55-69）：**engine-core 子进程里没有 conftest 钩子**，
  影响调度器和引擎的全局 patch 必须通过 plugin 入口点应用 —— 插件机制也是 patch 的分发通道。
- `_triton_available` 兼容（:22-50）：triton-ascend 缺失时建 stub，`_aggregate` 补丁。

---

## 2. NPUPlatform：platform 接口实现（platform.py，2678 行）

### 2.1 类属性（:230-249）

```python
class NPUPlatform(Platform):
    _enum = PlatformEnum.OOT               # Out-Of-Tree 平台
    device_name = device_type = "npu"
    simple_compile_backend = "eager"       # 禁用 torch.compile
    ray_device_key = "NPU"
    device_control_env_var = "ASCEND_RT_VISIBLE_DEVICES"
    dispatch_key = "PrivateUse1"           # torch 的私有 dispatch key
    supported_quantization = [...]
```

- `dispatch_key = "PrivateUse1"`：torch 扩展设备的注册机制（非 CUDA 的私有后端）。
- `simple_compile_backend = "eager"`：NPU 不走 torch.compile 默认路径，用自定义编译
  （`pass_key` :273-280 注册 Inductor custom pass）。

### 2.2 平台能力钩子（选读，:251-430）

| 钩子 | 回答的问题 |
|---|---|
| `supports_eplb()` | 支持 expert load balancing（`stair` 策略 + hixl/torch_gloo 通信器） |
| `get_kv_cache_config_builder_cls()` | 返回 `AscendKVCacheConfigBuilder`（KV cache 布局构建器） |
| `manual_seed_all` | pass（NPU 无 CUDA 式 seed 需求） |
| `register_triton_kernel_overrides()` | 通过官方 dispatcher 装 NPU Triton kernel 覆盖（310P 走自己的采样器路径） |
| `visible_device_id_to_physical_device_id()` | CANN 可见性重排/容器映射 → 物理 NPU id |
| `is_sleep_mode_available` / `is_cumem_allocator_available` | sleep 模式 + CaMem 分配器（自研） |
| `get_hisparse_backend_cls()` | HiSparse（稀疏 attention 的 host pool）后端选择 |
| `opaque_attention_op()` | 注意力是黑盒算子（不走 vLLM 的 kernel 拆分） |

### 2.3 attention backend 选择表（:492-542）

```python
key = (use_mla, use_sparse); backend_key = (*key, use_compress)
backend_map = {
    (True,  False, False): "vllm_ascend.attention.mla_v1.AscendMLABackend",
    (False, False, False): "vllm_ascend.attention.attention_v1.AscendAttentionBackend",
    (True,  True,  False): "vllm_ascend.attention.sfa_v1.AscendSFABackend",
    (True,  False, True):  "vllm_ascend.attention.dsa_v1.AscendDSABackend",
}
```

- 按 (MLA, sparse, compress) 三元组查表 —— **不是 vLLM 的启发式选择器**（注释 :446-450 说明）。
- 特殊路径：FA3（`fa3_v1`）、FlashAttention（`fa_v1`）、FA-NPU-v3、PCP（分布式）各有
  `_validate_*` 前置校验；310P 兼容家族走 `compatibility_backend_map`（只有 attention_v1）。
- KV cache dtype 校验（:468-490）：只查 `supported_kv_cache_dtypes` 声明的后端
  （继承的上游默认是 CUDA 向的，Ascend 不沿用）。

---

## 3. AscendKVCacheConfigBuilder：缓存布局（core/kv_cache_config_builder.py，686 行）

- 继承 `DefaultKVCacheConfigBuilder`，重写 `get_kv_cache_groups`（:126-137）：
  **优先用 Ascend 布局，回退 vLLM 通用布局**。
- 优先级链（:139-188）：Kimi-K3.1 → GLM-Next → Qwen4-Exp MTP → DSV4.1 混合页大小共享槽 →
  Kimi-K3 DSpark 混合分组 → vLLM 通用分组。
- 模型特化：`_get_deepseek_v4_cache_layout`（:454-…）、`_place_deepseek_v4_cache`
  （:653-…）—— DSV4 的压缩 cache + SWA cache 双池布局在 Ascend 侧规划。
- `get_kv_cache_config_from_groups`（:246-…）：从分组 + 块数算最终 `KVCacheConfig`，
  含混合页大小（C128 桶）、复制草稿池、HiSparse admission。

---

## 4. NPUWorker：设备执行层（worker/worker.py，1790 行）

`class NPUWorker(GPUWorker)`（:237）：

```python
def __init__(...):
    adapt_patch()                        # 全局 patch
    ops.register_dummy_fusion_op()       # 注册 dummy 融合算子
    register_ascend_customop(vllm_config) # 注册自定义算子
    init_ascend_config(vllm_config)      # soc version / 日志
    check_ascend_device_type()
    # 310P 用 Model Runner V2 无需 Triton
    with allow_v2_model_runner_without_triton():
        super().__init__(...)            # 继承 GPUWorker 的初始化
```

- 关键差异点：
  - `torch.npu.set_device` + `torch.npu.current_stream`（:659-677）
  - 950 的 `cube_math_type = KEEP_DTYPE`（:669-672）—— NPU matmul 精度语义
  - `set_op_timeout_ms`（:678）—— NPU 算子超时保护
  - sleep/wakeup 管理（`SleepWakeupManager`，:311）+ `_kv_cache_suspended`（:239）
    —— NPU 的省电/唤醒周期
  - `torch_npu._inductor` 懒加载（:690）

---

## 5. 三种适配方式对照（对应 deck / RFC）

| 方式 | 例子 | 适用 |
|---|---|---|
| **platform 接口** | NPUPlatform / AscendKVCacheConfigBuilder / attention backend 表 | vLLM 原生扩展点 |
| **继承** | NPUWorker(GPUWorker) / NPUModelRunner(GPUModelRunner) | NPU 特有执行逻辑 |
| **patch** | `patch/platform/`（调度、并行）+ `patch/worker/`（模型行为） | vLLM 没有扩展点、必须改的行为 |

patch 的纪律（AGENTS.md）：新 patch 要解释目标组件、为何最小、性能影响、上游化计划；
`vllm_ascend/patch/__init__.py` 有描述块登记。

---

## 6. 对照：GPU 侧学到的东西在 NPU 侧怎么看

| GPU 概念（前 11 轮笔记） | NPU 对应 |
|---|---|
| SM / warpgroup / TMEM | AIV（向量核）/ AIC（cube 核）/ UB（统一缓冲）/ L0C |
| PDL / cooperative launch | ATB 扩展 / ACL graph（`encoder_acl_graph.py`） |
| FlashMLA（CUDA kernel） | `vllm_ascend/third_party/flashmla/`（NPU 移植） |
| DeepGEMM / DeepEP | ATB 扩展 / 自研算子（`ops/`） |
| Triton kernel | triton-ascend / TileLang（`ops/tilelang/`） |
| CUDA stream | `torch.npu.current_stream` |

---

## 7. 🗣 费曼检查点（P6）

1. vllm-ascend 通过什么机制被 vLLM 加载？`register()` 返回什么？
2. `NPUPlatform` 的 `dispatch_key` / `device_control_env_var` / `simple_compile_backend` 各是什么含义？
3. attention backend 是怎么选的？`(use_mla, use_sparse, use_compress)` 三元的 4 个组合对应什么？
4. `AscendKVCacheConfigBuilder` 的布局优先级链是什么？为什么 DSV4 需要特化缓存布局？
5. `NPUWorker` 继承 GPUWorker 后改了哪些东西？为什么 sleep/wakeup 需要特殊管理？
6. 三种适配方式（接口/继承/patch）各在什么场景用？为什么 patch 要最小化？
7. 私有 torch dispatch key `PrivateUse1` 意味着什么？（对比 CUDA 的公有 key）

## 8. 遗留问题（下次继续）

- [ ] `vllm_ascend/attention/mla_v1.py`：NPU 版 MLA backend 内部（对比 FlashMLA）
- [ ] `vllm_ascend/third_party/flashmla/`：FlashMLA 的 NPU 移植差异
- [ ] `ops/`：NPU 自定义算子注册机制（register_ascend_customop）
- [ ] model_loader 的 bigtensor/netloader（NPU 模型加载）
- [ ] `patch/__init__.py` 的描述块全表（所有 patch 的 Why/How）
