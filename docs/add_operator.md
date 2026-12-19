<!--
/**
  ******************************************************************************
  * @file        add_operator.md
  * @author      Egor Izmaylov
  * @brief       说明新增或补齐标准 ONNX 算子的开发步骤与验收清单。
  * @details     2026.06.02  V1.0.0  创建
  ******************************************************************************
  * @attention
  ******************************************************************************
*/
-->

# 新增算子流程

新增标准 ONNX 算子时，需保持导入入口、公开 C ABI 与测试链路一致。除控制流、序列容器、字符串处理等纯调度语义外，常规数值算子的核心计算均应落地在 C 后端。

## 1. Python 算子类封装

1. 在 `nn/operators/` 下对应领域的模块中新增算子类（若属于自定义域的 LLM / 多模态融合算子，则放入 `nn/arch_ops.py`、`nn/llm_ops.py` 或 `nn/vlm_ops.py`）。
2. 跨算子复用的 `dtype` 转换、广播和 Shape 计算逻辑优先放在 `nn/operators/common.py`。
3. 同时实现 `forward_()`（静态 Shape 与类型推导）和 `forward()`（优先调用 C 后端，必要时保留等价 Python fallback）。
4. 确认 `nn/operators/__init__.py` 已导出新算子类，保证 `from nn.Operators import <Op>` 正常可用。

## 2. ONNX 导入工厂

1. 在 `nn/importer/node_factories_*.py` 中新增或扩展节点工厂函数。
2. 使用 `@register_factory("<OpType>")` 注册官方 ONNX `op_type`。
3. 通过 `ImportContext.get_dtype()` 获取输出张量类型，避免重复对整图做类型推导。
4. 对 ONNX 可选输入保留空字符串 `""` 占位，不要擅自挤压后续输入参数的位置索引。

## 3. C ABI 声明与内核实现

1. 如需新增公开 C 函数，先在 `tensor_ops/tensor_ops.h` 中声明签名（并运行 `$PYTHON tools/abi_manifest.py --write` 更新 ABI 清单）。
2. 将具体实现放入对应的 `tensor_ops/tensor_ops_*.c` 分片（注意保持单文件不超过 325 行）。
3. 多分片共用的内部辅助函数放在 `tensor_ops/tensor_ops_internal.h` 或 `tensor_ops/internal/*.h`，避免重复拷贝。
4. 运行 `make PYTHON=$PYTHON check`，确认 `-Wall -Wextra` 下零警告编译通过且 Python 入口语法无误。

## 4. CUDA 真值对照程序

1. 新增 `cuda/verify_<op>.cu`，文件名与数值测试计划中的 `op_name` 保持一致。
2. 运行 `python tools/cli.py compile-cuda --op <op>`，确认编译产物生成到 `cache/verify_<op>`。
3. 输入输出采用统一的二进制文件读写协议，与 `tools/numerical/cuda.py` 对齐。

## 5. 数值测试计划

1. 在 `tools/numerical/cli.py` 的 `build_default_plans()` 中注册该算子的测试规格。
2. 覆盖常见维度、广播组合、混合精度以及关键边界输入。
3. 若算子带额外属性参数，通过 `init_args` 声明并在 `tools/numerical/runner_cuda_params.py` 中补齐参数二进制打包逻辑。
4. 运行 `python tools/cli.py numerical --op <op> --iterations 5 --skip-plots` 验证 C 与 CUDA 数值一致。

## 6. Pytest 单元测试

1. 按算子所属领域在 `tests/test_operator_*.py` 中补充回归测试。
2. 如需单独验证 Python fallback 路径，可使用 `conftest.py` 中的 `_disable_c_backend()`。
3. 同时覆盖 `ONNXImport` 属性解析、`forward_()` Shape 推导、Python fallback 与 C 后端执行结果。
4. 运行 `python -m pytest -q tests` 确认全量测试通过。

## 最小验收命令

```bash
make PYTHON=$PYTHON check
$PYTHON -m pytest -q tests
$PYTHON tools/cli.py compile-cuda --op <op>
$PYTHON tools/cli.py numerical --op <op> --iterations 5 --skip-plots
$PYTHON tools/audit_ops.py --strict --output /tmp/onnx_translator_audit.md
```
