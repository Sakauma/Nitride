<!--
/**
  ******************************************************************************
  * @file        onboarding.md
  * @author      Egor Izmaylov
  * @brief       记录工程接手、环境配置与日常校验流程。
  * @details     2026.06.02  V1.0.0  创建
  ******************************************************************************
  * @attention
  ******************************************************************************
*/
-->

# 工程接手指南

## 核心质量要求

日常迭代与代码合入围绕以下四点验收：

1. 常规数值与张量算子的主计算路径必须由 C 后端承载，Python 层仅负责 ONNX 属性解析、Shape 推导、`ctypes` 调用及必要的动态语义 fallback。
2. 自动化校验脚本需确保覆盖率不退化：C ABI 声明与实现严格一致、常规算子无纯 Python 主路径、已实现标准算子全部纳入默认数值测试计划、当前 ONNX 默认域官方算子无导入遗漏，且官方语义矩阵全部具备可靠的测试验证依据。
3. 发布前校验需覆盖包元数据、性能回归基线、ASan/UBSan 内存检查以及 CUDA CI 流程。
4. 通过统一的 `tools/cli.py` 与 `Makefile` 即可完成环境检查、编译、单元测试、计算图校验、CUDA 对照程序编译与数值比对。

以下边界暂不作为强制穷举项：全部官方属性笛卡尔积组合、全部 `dtype` 组合穷举，以及受上游 ONNX `ReferenceEvaluator` 自身实现限制的 `FLOAT8E8M0` `QuantizeLinear output_dtype=24` 官方参考输出比对。

## 环境准备

可直接使用现有虚拟环境并运行环境自检：

```bash
export PYTHON=python3
$PYTHON tools/health_check.py
```

如需从零安装锁定版本的依赖环境：

```bash
$PYTHON -m pip install -r requirements.txt -c constraints.txt
```

运行完整 CUDA 真值比对需要 `nvcc`；若 `nvcc` 不在默认 `PATH` 中，可通过 `NVCC=/path/to/nvcc` 指定。

## 一键全流程校验

在带 CUDA 的机器上快速跑通一轮完整校验：

```bash
$PYTHON tools/verify_all.py --iterations 1
```

日常完整回归可使用默认迭代轮数：

```bash
$PYTHON tools/verify_all.py
```

无本地 CUDA 或仅修改 Python 导入 / Shape 逻辑时，先运行 CPU 校验流程：

```bash
$PYTHON tools/verify_all.py --skip-cuda
```

`tools/verify_all.py` 默认会自动调用严格覆盖率审计（等价于 `$PYTHON tools/audit_ops.py --strict`）；仅在调试审计脚本本身时才使用 `--skip-audit`。

## 核心覆盖指标基线

正常状态下，审计报告与测试应保持以下指标：

- 当前 ONNX 默认域官方算子导入覆盖：`203/203`。
- 官方 ONNX 语义矩阵 `verified`：`203/203`（废弃别名算子均由对应标准算子类显式承接）。
- 常规数值/张量算子纯 Python 主路径数量：`0`。
- 默认数值测试计划：覆盖 `181` 类标准算子，共 `731` 组默认测试用例（其中混合精度用例 `488` 组）。
- 全量单元测试（`python -m pytest -q`）：`866 passed`（部分依赖宿主机真实 GPU/TensorRT 的用例按环境自动 `skip`）。

刷新算子覆盖率报告：

```bash
$PYTHON tools/audit_ops.py --strict --output docs/reports/operator_coverage.md
```

发布前常用校验目标：

```bash
make PYTHON=$PYTHON release-check
make PYTHON=$PYTHON onnx-semantic-matrix
make PYTHON=$PYTHON release-preflight
make PYTHON=$PYTHON release-artifacts
make PYTHON=$PYTHON package-smoke
make PYTHON=$PYTHON manylinux-wheels
make PYTHON=$PYTHON manylinux-wheelhouse-check
make PYTHON=$PYTHON manylinux-wheels-full
make PYTHON=$PYTHON manylinux-wheelhouse-check-full
make PYTHON=$PYTHON abi-check
make PYTHON=$PYTHON model-smoke
make PYTHON=$PYTHON benchmark-smoke
make PYTHON=$PYTHON benchmark-smoke-report
make PYTHON=$PYTHON benchmark-baseline-check
make PYTHON=$PYTHON benchmark-fixed-runner-check
make PYTHON=$PYTHON benchmark
make PYTHON=$PYTHON sanitize
```

在带 GPU 的机器上可先运行关键算子 CUDA 快速验证：

```bash
make PYTHON=$PYTHON verify-cuda-smoke
```

`manylinux-wheels` 依赖 Docker，默认只构建 `cp312-manylinux_x86_64` 包做快速验证；正式发版使用 `manylinux-wheels-full` 和 `manylinux-wheelhouse-check-full` 构建并核对 `cp310/cp311/cp312` 全矩阵，确保包内含 `nn/tensor_ops.so`、`Root-Is-Purelib: false`，且共享库未误放入 `.data/purelib`。

## 代码目录速查

- 标准算子兼容入口：`nn/Operators.py`（实际实现位于 `nn/operators/`）。
- 架构 / LLM / 多模态扩展算子：`nn/arch_ops.py`、`nn/llm_ops.py`、`nn/vlm_ops.py`。
- ONNX 导入入口与节点工厂：`nn/ONNXImport.py`、`nn/importer/node_factories_*.py`。
- 图融合优化与纯 C 图执行计划：`nn/optimizer.py`、`nn/c_graph_executor.py`、`nn/otplan.py`。
- C 公开头文件与内部分片：`tensor_ops/tensor_ops.h`、`tensor_ops/tensor_ops_internal.h`、`tensor_ops/tensor_ops_*.c`。
- 在线 CUDA 后端与独立 C/C++17 运行时：`cuda_runtime/`、`c_runtime/`。
- CUDA 逐算子真值程序与数值比对：`cuda/verify_<op>.cu`、`tools/numerical/`。
- 单元测试：`tests/`。

## 新增或修改标准算子的基本要求

1. Python 算子类中完成参数校验、Shape 推导（`forward_`）与 C 接口调用（`forward`）。
2. C 后端实现核心计算，并在 `tensor_ops/tensor_ops.h` 中声明公开函数（更新 ABI 时同步刷新 `docs/abi_manifest.json`）。
3. `cuda/verify_<op>.cu` 采用独立参考实现，避免直接照搬 C 端代码。
4. 在 `tools/numerical/cli.py` 中补充默认测试计划，按需覆盖 `float32`、`float16`、`bfloat16`、`float8` 或量化类型。
5. 在 `tests/` 中补充与 ONNX `ReferenceEvaluator` 或独立数学真值对齐的 `pytest` 用例。
6. 确保 `tools/audit_ops.py --strict` 与 `make release-check` 通过。

## 常见问题排查

- `tools/health_check.py` 提示缺少依赖：确认当前 `PYTHON` 指向正确的虚拟环境，并按 `requirements.txt` 补齐包。
- 找不到 `nvcc`：检查 CUDA 安装路径或显式传入 `NVCC=/path/to/nvcc`。
- `audit_ops.py --strict` 提示纯 Python 主路径：检查算子 `forward()` 是否真实调用了 `self.lib.<op>_forward`，而非仅在 `__init__` 中绑定签名。
- `audit_ops.py --strict` 或 `abi-check` 提示 C ABI 不一致：核对 `tensor_ops/tensor_ops.h` 声明与 `tensor_ops/tensor_ops_*.c` 实现；仅限单文件内部使用的辅助函数应声明为 `static`，不要暴露到公开头文件。
- 数值比对未通过：先用 `--op <op>` 单独复现，依次排查 `runner` 参数打包字节序、CUDA 对照程序输出类型、C 端低精度舍入写回以及容差配置。
- 计算图校验失败：先重新导出测试模型，再检查 `nn/importer/` 的属性解析与 `forward_()` Shape 推导。

## 临时构建产物清理

以下运行期或编译期临时目录不应纳入版本提交：

- `cache/`
- `onnx_model/`
- `result/`
- `tensor_ops.so` / `tensor_ops_asan.so` / `tensor_ops_cuda.so`
- `.pytest_cache/`
- `__pycache__/`
- `tmp_*.bin`

提交前可执行：

```bash
git clean -fdX
git status --short
```
