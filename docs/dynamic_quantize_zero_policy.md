# DynamicQuantizeLinear 全零输入处理约定

## 输出约定

当 `DynamicQuantizeLinear` 的输入张量非空、无 `NaN`/`Inf` 且所有元素均为浮点零时，统一返回：

- `y`：与输入同维度的 `uint8` 全零张量；
- `y_scale`：`float32` 标量，二进制位精确等于 `float32(1.0f / 255.0f)`；
- `y_zero_point`：`uint8` 标量 `0`。

由于 IEEE-754 浮点比较中 `+0.0 == -0.0`，全 `+0`、全 `-0` 以及 `+0/-0` 混合输入均走同一分支，确保对外返回的 `y_scale` 与内部量化计算使用的缩放因子完全一致。

## 参考实现依据

上述行为与 ONNX 官方 Python 包中的 `ReferenceEvaluator` 保持严格对齐（核对基准版本为 ONNX `1.21.0`，对应 `onnx/reference/ops/op_dynamic_quantize_linear.py`）：当包含 `0` 锚点后的极值满足 `maxx == minx` 时，官方参考实现先将跨度置为 `float32(1.0)`，再除以 `float32(255)` 得到 `1.0f / 255.0f`（可参考官方源码固定提交：[op_dynamic_quantize_linear.py lines 11–27](https://github.com/onnx/onnx/blob/27d7d6890cb8bfa7ed5cda2f2656f82b6af0736a/onnx/reference/ops/op_dynamic_quantize_linear.py#L11-L27)）。

注：ONNX opset 17 规范本身的函数展开式与部分第三方推理引擎在全零输入边界上存在差异；本工程明确选择与官方 `ReferenceEvaluator` 对齐。

## 判定边界与下溢区分

全零分支必须直接依据输入元素值判定，需同时满足：

1. 张量元素总数大于 0；
2. 所有元素均为有限浮点数（无 `NaN` 或 `Inf`）；
3. 所有元素均满足 `value == 0.0f`。

不能用 `min == max`、`range == 0` 或计算后的 `scale == 0` 代替上述前置判断。例如：极小的非零 `float32` 次正规数（subnormal）在除以 `255` 后可能发生浮点下溢使 `scale` 变为 `0`，这类输入并非全零张量，应继续走常规量化分支并触发 `scale = 1.0f` 的除零保护。全零输入的 `1.0f / 255.0f` 约定与极小非零值的下溢保护属于两条独立逻辑，单元测试需分别覆盖区分。

空张量以及含 `NaN` / `Inf` 的输入不在本约定覆盖范围内。

## 回归测试要求

修改相关实现时，需确保以下回归检查全部通过：

- C 后端与 CUDA 对照程序在全 `+0`、全 `-0` 及 `+0/-0` 混合输入下的三个输出二进制位完全一致（bit-exact）；
- 测试断言能够精确区分 `y_scale` 为 `1.0f / 255.0f`、`1.0f` 与 `0.0f`；
- 非零次正规数下溢仍正常进入常规除零保护分支；
- 常规 `DynamicQuantizeLinear` 数值精度与 `float32` 舍入边界用例不退化；
- 数值测试框架中的全零输入用例同时校验全部三个输出，不使用过宽的误差容差掩盖 `y_scale` 偏差。
