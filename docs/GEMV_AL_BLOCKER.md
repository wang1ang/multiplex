# `gemv_al` 移植问题记录

## 背景

目标是把 `qwen-3.8-mtp-challenge` 中的 aligned GEMV loader 移植到 Python MLX。
当前 MLX fork 已经有并通过验证的 QMV 改动：

- MLX commit `17a2154`: affine INT4/group64 cross-row QMV
- MLX commit `6bc269e`: QMV dispatch 扩展到 M=2..9

本次 `gemv_al` 实验没有提交，已全部回滚；当前 `third_party/mlx` 工作树 clean。

## 涉及文件

Python MLX fork：

```text
multiplex/third_party/mlx/mlx/backend/metal/kernels/gemv.h
multiplex/third_party/mlx/mlx/backend/metal/matmul.cpp
multiplex/third_party/mlx/mlx/backend/metal/jit_kernels.cpp
multiplex/third_party/mlx/mlx/backend/metal/kernels.h
multiplex/third_party/mlx/mlx/backend/metal/nojit_kernels.cpp
```

challenge 参考实现：

```text
qwen-3.8-mtp-challenge/Vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/kernels/gemv.h
qwen-3.8-mtp-challenge/Vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/matmul.cpp
qwen-3.8-mtp-challenge/Vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/jit_kernels.cpp
```

## challenge 的核心改动

### `gemv.h`

1. 增加：

```cpp
template <typename T, typename U, int TN, bool kAligned>
struct GEMVLoader;
```

2. `bfloat16_t`/`half` 且 `TN=4, kAligned=true` 时使用 `vec<T,4>` 加载。
3. `GEMVKernel` 增加 `kAligned` 模板参数。
4. 新增 `gemv_al` kernel，唯一差异是实例化：

```cpp
using gemv_kernel = GEMVKernel<T, BM, BN, SM, SN, TM, TN, kDoAxpby, true>;
```

### `matmul.cpp`

只对非转置 GEMV 做 aligned dispatch：

```cpp
bool aligned = tn == 4 && out.itemsize() == 2 && (mat_ld % 4) == 0 &&
    batch_size_out == 1 && (mat.offset() % 8) == 0 &&
    (vec.offset() % 8) == 0;

kname << (aligned ? "gemv_al_" : "gemv_") << type_to_name(out);
```

### `jit_kernels.cpp`

challenge 没有给 `get_gemv_kernel` 增加 API 参数，而是从 kernel name 判断：

```cpp
bool aligned = kernel_name.compare(0, 8, "gemv_al_") == 0;

transpose_mat ? "gemv_t" : (aligned ? "gemv_al" : "gemv")
```

这点很重要：最初尝试增加 `bool aligned` API 参数，后来确认 challenge 的正确做法是从名称前缀判断。

## 复现步骤

在 macOS Apple Silicon 上：

```bash
cd /Users/yang.wang/models/multiplex
./scripts/build-local-mlx.sh
PYTHONPATH=third_party/mlx/python .venv/bin/python - <<'PY'
import mlx.core as mx
x = mx.ones((1, 4096), dtype=mx.float16)
w = mx.ones((512, 4096), dtype=mx.float16)
y = mx.matmul(x, w.T)
mx.eval(y)
print(y[0, 0])
PY
```

## 实际错误

静态 MLX 编译可以成功，但第一次执行 aligned shape 时失败：

```text
RuntimeError: [metal::Device] Unable to load kernel
 gemv_al_float16_bm4_bn1_sm1_sn32_tm4_tn4_nc0_axpby0
```

同样的错误也出现在：

```text
gemv_al_bfloat16_bm4_bn1_sm1_sn32_tm4_tn4_nc0_axpby0
gemv_al_float16_bm8_bn1_sm1_sn32_tm4_tn4_nc0_axpby0
```

非 aligned baseline GEMV 可以正常运行。

## 已尝试内容

### 尝试 A：完整移植 challenge 代码

- `gemv.h` loader、`kAligned`、`gemv_al` 全部加入；
- `matmul.cpp` 使用 `gemv_al_` 前缀；
- `jit_kernels.cpp` 根据前缀选择 `gemv_al`；
- MLX 编译成功；
- 运行时 `Unable to load kernel gemv_al_*`。

### 尝试 B：给 `get_gemv_kernel` 增加 `bool aligned` 参数

这会导致链接/API 不一致，尤其需要同步：

```text
kernels.h
jit_kernels.cpp
nojit_kernels.cpp
matmul.cpp
```

后来已回滚。challenge 实际不采用这种 API 设计。

### 尝试 C：禁用 `GEMVLoader` 的 vec specialization

把 `half`/`bfloat16_t` 的 vec4 specialization 临时关闭，仅保留 scalar loader；仍然得到同样的：

```text
Unable to load kernel gemv_al_float16_...
```

因此问题大概率不只是 `vec<half,4>` 或 `vec<bfloat16_t,4>` 的类型/对齐语法。

### 尝试 D：让 aligned 路径使用普通 `gemv` 模板但额外传 `kAligned`

也失败，且容易造成 JIT kernel name/source template 参数不一致，因此已回滚，不建议继续此方向。

## 当前状态

```bash
git -C third_party/mlx status --short
```

输出为空。所有 gemv 实验改动已回滚，没有新增 MLX commit。

## 需要重点调查的问题

1. `metal::gemv()` 返回的 JIT source 是否真的包含 `gemv_al` 定义？
2. `get_template_definition(lib_name, "gemv_al", ...)` 生成的 host name 与 `gemv_al` kernel 的 Metal symbol 是否匹配？
3. 当前 MLX 版本的 `gemv.metal`/JIT 生成路径是否允许新增 kernel template？
4. `d.get_library(lib_name, ...)` 是否缓存了同名失败/旧版 metallib？
5. 是否需要清理 MLX 的 Metal pipeline/cache 后再验证？
6. 是否需要设置某个 Metal/JIT debug 环境变量来打印实际编译错误？
7. challenge fork 与 Python MLX 当前 commit 的 `get_template_definition`、`metal::gemv()` 生成机制是否存在隐藏差异？

## 建议的调试方法

不要直接继续扩大移植范围。建议先做一个最小 JIT kernel：

- 在 `gemv.h` 增加一个不使用新 loader 的 `gemv_probe`；
- 从 `jit_kernels.cpp` 用完全相同的 `get_template_definition` 机制生成；
- 如果 `gemv_probe` 也无法加载，问题在 JIT kernel 注册/命名；
- 如果 `gemv_probe` 能加载，再逐步加入 `GEMVLoader` 和 `kAligned`。

另外，最好捕获 Metal 编译器的实际 stderr，而不仅是 MLX 的统一错误：

```text
Unable to load kernel ...
```

目前缺少真正的 Metal source compile diagnostics，这是继续定位的主要障碍。
