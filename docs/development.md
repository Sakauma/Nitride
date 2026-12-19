<!--
/**
  ******************************************************************************
  * @file        development.md
  * @author      Egor Izmaylov
  * @brief       记录新增标准算子的开发检查清单与验证步骤。
  * @details     2026.06.02  V1.0.0  创建
  ******************************************************************************
  * @attention
  ******************************************************************************
*/
-->

# 算子开发检查清单

新增一个标准 ONNX 算子通常涉及以下 **5 个模块** 的协同改动。

基本原则：常规数值与张量算子的核心计算统一放在 `tensor_ops/tensor_ops_*.c`，Python 层仅承担 ONNX 属性解析、Shape 推导、`ctypes` 调用编排以及必要的动态语义 fallback。复杂算子可以保留 Python fallback 作为动态兜底，但不能只提供纯 Python 实现。

对齐要求：代码实现需持续对齐当前环境安装的 ONNX 默认域最新官方算子定义；除纯控制流、序列容器、字符串或元数据查询算子外，新增官方算子均应同步补齐 C 后端内核、`cuda/verify_<op>.cu` 真值程序以及默认数值测试计划。

## 1. C 后端接口 (`tensor_ops/tensor_ops.h`)

- **定义参数结构体**：若算子超参数较多（如 `Conv` / `Pool`），建议定义专用 `struct` 打包传参。
- **声明前向函数**：按统一规范声明 `void <op>_forward(...)`。

## 2. C 后端实现 (`tensor_ops/tensor_ops_*.c`)

- **选择对应分片**：按算子类别放入 `tensor_ops_elementwise.c`、`tensor_ops_activation_extra.c`、`tensor_ops_shape_index.c`、`tensor_ops_conv_pool_roi.c` 等分片，单文件严格控制在 325 行以内。
- **复用公共基础库**：跨算子通用的 `dtype` 读写、坐标映射与 SIMD 微内核优先复用 `tensor_ops/tensor_ops_internal.h` 与 `tensor_ops/internal/*.h`。
- **精度与并行**：
  - 累加与敏感数值路径优先采用 `double` 或高精累加器保证精度；`float32` 热点路径提供 SIMD / 分块矩阵乘快路径。
  - 在安全的外层批次或通道循环上使用 `#pragma omp parallel for` 并设置合理的规模阈值。
  - 仔细核对空张量、`padding`、`stride` 及索引越界保护。

## 3. Python 算子封装 (`nn/operators/`)

- **同步 `ctypes.Structure`**：若 C 端新增了参数结构体，Python 侧需定义字节布局一致的 `ctypes.Structure`。
- **实现算子类**：在对应职责子模块中继承 `Ops`（`nn/Operators.py` 仅做兼容重导出）：
  - `__init__`：保存算子属性，并显式配置 `self.lib.<op>_forward.argtypes`。
  - `forward`：推导输出维度，通过零拷贝 `_borrow_ctensor` / `_alloc_output_ctensor` 构造 `CTensor`，调用 C 后端返回结果张量。
  - `forward_`：完成静态 Shape 与输出 `dtype` 推导，返回 `Tensor_` 占位对象。

## 4. ONNX 导入工厂 (`nn/importer/`)

- 在 `nn/importer/node_factories_*.py` 中通过 `@register_factory("NewOp")` 注册工厂函数。
- 解析 `node.attribute` 中的属性参数，并实例化对应的算子对象接入计算图。

## 5. CUDA 真值与数值校验 (`cuda/` & `tools/numerical/`)

- **编写 CUDA 对照程序 (`cuda/verify_<op>.cu`)**：
  - 使用独立、直观的高精度参考公式编写 CUDA Kernel，优先保证数学真值准确。
  - 在 `main` 中按统一协议读取输入二进制与 `params.bin`，动态内存分配配对释放。
- **接入数值测试框架 (`tools/numerical/`)**：
  - 在 `tools/numerical/runner_cuda_params.py` 中补充参数二进制序列化逻辑。
  - 在 `tools/numerical/cli.py` 的默认测试计划中加入多维度与混合精度（`float32` / `float16` / `bfloat16` / `float8` 等）用例。

## 6. 覆盖率审计

完成算子开发后刷新覆盖率报告：

```bash
make PYTHON=python3 audit
```

该命令会更新 `docs/reports/operator_coverage.md`，核对 `forward()` 是否真实走到了 C 后端、纯 Python 算子是否仅限调度/元数据类，以及 CUDA 对照程序和数值测试计划是否已同步覆盖。

## 7. 发布前完整校验项

涉及 C 后端 ABI、算子覆盖范围、打包配置或核心性能路径的改动，提交或发版前还应执行：

```bash
make PYTHON=python3 abi-check
make PYTHON=python3 onnx-semantic-matrix
make PYTHON=python3 release-check
make PYTHON=python3 release-preflight
make PYTHON=python3 release-artifacts
make PYTHON=python3 manylinux-wheels
make PYTHON=python3 manylinux-wheelhouse-check
make PYTHON=python3 manylinux-wheels-full
make PYTHON=python3 manylinux-wheelhouse-check-full
make PYTHON=python3 model-smoke
make PYTHON=python3 benchmark-smoke
make PYTHON=python3 benchmark-smoke-report
make PYTHON=python3 benchmark-baseline-check
make PYTHON=python3 benchmark-fixed-runner-check
make PYTHON=python3 benchmark
make PYTHON=python3 sanitize
```

各目标职责说明：

- `onnx-semantic-matrix`：刷新官方 ONNX 默认域最新算子语义矩阵，确认全部官方算子（含废弃别名映射）均有扎实的测试或数值验证支撑。
- `release-check`：快速检查包配置、覆盖率、ABI 快照、C 分片行数上限及 CI 脚本完整性。
- `release-preflight`：一键串联语义矩阵、`release-check`、全量 `pytest`、典型模型校验、性能回归、wheel 安装验证与 ASan/UBSan 内存检查，输出 `result/release_preflight.json`。
- `release-artifacts` 与 `manylinux-wheels*`：校验 `sdist` / `wheel` 元数据与跨 Python 版本（`cp310/cp311/cp312`）的 Linux 平台 wheel 结构。
- `model-smoke`：通过 CNN、Transformer Block 与 Embedding MLP 代表性模型检验导入、Shape 推导与 C 后端前向数值精度。
- `benchmark*`：执行日常性能快速检查或与版本化基准线（通用基准 `docs/performance_baseline.json` / 固定机器基准 `docs/performance_fixed_runner_baseline.json`）做回归对比。
- `sanitize`：在 AddressSanitizer 与 UndefinedBehaviorSanitizer 插桩下运行 C 后端回归测试与典型模型推理，排查内存越界、use-after-free 及未定义行为。

若修改了 `tensor_ops/tensor_ops.h` 中的公开枚举、结构体或函数签名，确认兼容性无误后需显式运行 `$PYTHON tools/abi_manifest.py --write` 更新 `docs/abi_manifest.json`。
