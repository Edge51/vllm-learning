# DeepJIT：运行时 JIT 编译底座源码漫游

> 仓库：`third_party/DeepJIT`（header-only C++20）
> 定位：DeepEP / DeepGEMM 的**工程底座** —— 运行时编译 CUDA/Ascend kernel、缓存、加载、启动。
> 学习方式：只走一条线：**Runtime.compile 流程 → 5 部分 cache key → 磁盘缓存原子发布 → CUDA backend 编译 → kernel 加载与启动**。
> 行号全部对照 `third_party/DeepJIT/` 实际源码核验。

---

> 🖼 配图：[图 24](35-diagrams.md)（DeepJIT 编译缓存）

## 0. 一句话结论

DeepJIT 是「kernel 库只写设备代码，编译基础设施交给它」的薄底座：
**源码 + 编译器信息 + 选项 → 哈希 key → 内存/磁盘两级缓存 → nvcc 编 CUBIN → Driver API 加载 → `cuLaunchKernelEx` 启动**。
关键设计：5 部分哈希让缓存 key 覆盖所有影响产物的因素；磁盘缓存用「临时目录 + 原子 rename + `.committed` 标记」支持**多进程/多节点共享**。

---

## 1. Runtime 模板：compile → cache → launch（runtime/runtime.hpp，149 行）

### 1.1 结构（:22-63）

```cpp
template <typename Backend>   // CUDA 或 Ascend
class Runtime {
    Config config;  Env env;  Device device;
    CompilerOptions default_compiler_options;  LaunchOptions default_launch_options;
    DiskCache disk_cache;  Backend backend;  Parser parser;
    MemCache<std::string, Kernel> mem_cache;   // 进程内缓存
    hash::FNV1a hash_base;
};
```

- `Config`（config.hpp）：`python_library_root`（必须绝对路径）、`env_prefix`（必须 ≠ "DJ"，全局保留）、
  `include_dirs`、`include_prefixes`。
- 构造时 `hash_base` 先吸收两部分（:55-56）：`extra_signature` + **编译器版本哈希**。
- `JIT_DRY_RUN` 环境变量开启 **Precompiler**（:58-62）：多线程预编译预热缓存（WIP 功能）。

### 1.2 compile（:65-77）

```cpp
std::shared_ptr<Kernel> compile(name, source, override_options) {
    options = default.override_with(override_options);
    key = cache_key(source, options);
    if (precompiler) { precompiler->enqueue(...); return nullptr; }   // 预热模式不阻塞
    return mem_cache.get_or_create(key, [&] { return compile_impl<true>(...); });
}
```

- `mem_cache.get_or_create`：同 key 的并发调用只编一次，其余等同一个 `std::shared_ptr<Kernel>`。

### 1.3 cache_key：5 部分哈希（:97-103）

```cpp
std::string cache_key(source, options) {
    auto hash = hash_base;                    // ① extra_signature + ② 编译器版本
    options.update_hash(hash);                // ③ 编译器选项
    return hash.update(options.get_post_hook_hash(config))  // ④ post hook
               .update(parser.parse_into_hash(source))      // ⑤ 代码 + 它的 include 递归哈希
               .get_hex_digest();
}
```

- ⑤ 是关键：**改任何被 include 的头文件都会改 key** —— 不用管 nvcc 的依赖追踪，自己解析。
- `parser.parse_into_hash`（parser.hpp:105-120）：先哈希源码本身，再逐行找
  `#include <prefix/...>`（只跟踪 `include_prefixes` 匹配的，如 `"deep_ep/"`、`"deep_gemm/"`），
  递归哈希被包含文件；`cache` 缓存文件哈希、`visiting` 检测循环 include。

### 1.4 compile_impl：磁盘缓存的容错循环（:108-139）

```cpp
for (;;) {
    auto entry = disk_cache.entry(name, key, first_root);
    if (not entry.hit) { backend.compile(source, entry.path, ...); entry.commit(); }
    return backend.load(entry.path, ...);   // 或返回路径（不加载）
}
```

- 磁盘缓存 miss 时先编译到**临时目录**再 `commit()`；IO 超时 / 命令超时的目录标记
  `abandoned`（可能还在被使用），跳过该 root 重试下一个。

---

## 2. 磁盘缓存：多进程/多节点共享（cache/disk.hpp，188 行）

### 2.1 目录布局（:84-86）

```
<root>/cache/<tag>.<digest>/    ← 已发布的条目（含 .committed 标记）
<root>/tmp/<uuid>               ← 构建中的临时目录
```

- `entry()`（:130-185）：先按 root 优先级找 `.committed` 标记（hit）；没有就建临时目录。
- `from_env`（:107-128）：`JIT_CACHE_DIR` 支持 `:` 分隔的**多个 root**（读优先、写回退）；
  默认 `~/.dj`。

### 2.2 原子发布（:47-74）

```cpp
std::filesystem::path commit() {
    write_file_sync(source / ".committed", "");   // 先写标记
    fsync_dir(source);                            // fsync 目录（分布式 FS 需要）
    std::filesystem::rename(source, target);      // 整个目录原子 rename
    // 若 rename 失败（别人已发布）：检查 target/.committed 存在则接受，删自己的临时
}
```

- 并发进程编同一个 key：谁先 rename 谁赢，另一个 `rename` 报 `file_exists` → 检查
  `.committed` 存在 → 删自己的临时目录（:58-63）—— **要么看到完整条目，要么看不到**。
- 共享缓存：root 带 SGID 位时（`status.permissions() & set_gid`，:171-172）用
  `0775/0664` 权限（忽略 umask），多用户可写。
- 3 次 IO 超时后禁用该 root（:102-104, :142）。

---

## 3. CUDA backend：nvcc 编译（backend/cuda/backend.hpp，228 行）

### 3.1 工具链发现（:182-225）

```
1. CUDA_HOME / CUDA_PATH
2. which nvcc
3. /usr/local/cuda
→ nvcc = <home>/bin/nvcc（可被 JIT_NVCC_COMPILER 覆盖）
→ cuobjdump 可选（dump SASS 用）
```

- `get_compiler_info`（:63-75）：跑 `nvcc --version` 解析 `release (major).(minor)`，
  **要求 NVCC ≥ 12.9**（`major > 12 or (major==12 and minor>=9)`）。

### 3.2 compile（:77-176）

1. 写 `kernel.cu` 到临时目录（IO 线程，:89-93）。
2. 拼命令：`nvcc kernel.cu --cubin --output-file kernel.cubin <options> --include-path <dirs>`（:98-111）。
3. **`cd 到临时目录再编**（:113-114 注释）：防止同名 include 文件互相干扰。
4. 编译后可选检查：`check_no_spills`（正则 "spilled to local memory"）、
   `check_no_local_memory`（:122-129）—— 开发期抓寄存器溢出。
5. 可选 **post hook**：编完后跑一段 python（:132-137）—— 可对 CUBIN 做后处理。
6. 可选 dump PTX / SASS（:140-154）。
7. 校验 CUBIN 非空，写 `meta.json`（命令、config、编译器信息、选项 —— 可复现性审计，:157-175）。

---

## 4. CUDA kernel：加载与启动（backend/cuda/kernel.hpp，191 行）

### 4.1 加载（:50-94）

```cpp
auto data = read_bytes(dir / "kernel.cubin");                    // IO 线程读
cuLibraryLoadData(&library_handle, data, ...);                   // 从内存加载 CUBIN
cuLibraryGetKernelCount(...)  == 1                               // 要求恰好 1 个 kernel
cuLibraryEnumerateKernels(...); cuKernelGetFunction(...);        // 拿 CUfunction
return std::make_shared<Kernel>(library_handle, kernel_handle);  // 共享所有权，析构时 unload
```

- 注意用 **Driver API 的 lazy 加载**（`driver::lazy_cuLibraryLoadData`）—— 头文件里用函数指针
  动态解析，避免和 PyTorch 加载的 CUDA 符号冲突。

### 4.2 启动（:96-176）

- 断言网格/块/集群/共享内存/PDL 全部**必须显式指定**（:102-118）—— 不给默认值，防漏。
- `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)`（:122-124）设置动态共享内存上限。
- launch attributes（:139-157）：
  - `CU_LAUNCH_ATTRIBUTE_COOPERATIVE` → **cooperative launch**（全 grid 同步）
  - `CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION` → **threadblock cluster**（1D）
  - `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` → **PDL**（程序化依赖启动）
- `cuLaunchKernelEx(&config, kernel, args...)`（:174-175）；stream 默认取当前 PyTorch 流
  （:169-171）—— 无缝接入 PyTorch 执行流。
- 参数处理：`NoRefPtr`（T* 包装）直接传指针，普通值传地址（:25-32）。

---

## 5. DeepEP 怎么用它（集成示例，csrc/runtime/jit.hpp，54 行）

```cpp
const auto config = deep_jit::Config(
    library_root,      // Python 库根（绝对路径）
    "EP",              // env 前缀：EP_*
    {},                // extra_signature
    {library_include_dir},   // DeepEP 自己的 include
    {"deep_ep/"});     // include 前缀（parser 只跟踪这些）

jit = deep_jit::LazyInit<deep_jit::Runtime<deep_jit::CUDA>>([config, nccl_include_dir] {
    auto runtime = std::make_shared<...Runtime<CUDA>>(config);
    // NCCL include 放进 nvcc_flags —— 参与 cache key（改 NCCL 头会失效）
    nvcc_flags += "-I" + nccl_include_dir;
    nvcc_flags += "-DEP_NUM_TOPK_IDX_BITS=...", "-DNCCL_GIN_*...";
    return runtime;
});
```

- 注释（:32-33）点出设计权衡：**NCCL include 放编译器选项里**（因为它是外部库，parser
  不跟踪其内容），而 **DeepEP 自己的 include 由 parser 跟踪**（内容哈希进 key，路径无关）。
- `deep_jit::register_python_api(module, jit)` 暴露 Python 侧接口。
- DeepGEMM 用法相同（`jit->compile(...)` + `jit->launch(...)`），只是 `env_prefix="DG"`、
  include 前缀 `"deep_gemm/"`。

---

## 6. 🗣 费曼检查点（DeepJIT）

1. cache key 的 5 部分分别是什么？为什么编译器选项必须进 key？（nvcc 版本变了产物会变）
2. parser 怎么追踪 include？为什么只跟踪 `include_prefixes` 匹配的文件？循环 include 怎么防？
3. 磁盘缓存怎么保证「并发进程要么看到完整条目要么看不到」？`rename` 失败说明什么？
4. `JIT_CACHE_DIR` 支持多个 root 的语义是什么？为什么 3 次 IO 超时后禁用该 root？
5. `cuLaunchKernelEx` 的 3 个 attribute 各对应什么 kernel 特性？（cooperative/cluster/PDL）
6. DeepEP 为什么把 NCCL include 放编译器选项而不是 include_dirs？两种放法对 cache key 有什么不同影响？
7. 编译产物目录里为什么存 `meta.json`？它能用来做什么？

## 7. 遗留问题（下次继续）

- [ ] Ascend backend：Bisheng + ld.lld 编译流程与 CUDA 的差异（backend/ascend/）
- [ ] `Precompiler`（precompiler.hpp）：多线程预热怎么选 kernel（JIT_DRY_RUN）
- [ ] `hash::FNV1a` 与 `get_hex_digest` 的实现（utils/hash.hpp）
- [ ] `LazyInit` 的线程安全初始化（utils/lazy.hpp）
- [ ] Python 侧 API（python_api.hpp）：怎么让 Python 直接查缓存/编译
