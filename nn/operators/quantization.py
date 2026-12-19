from .common import *


def _expand_blocked_qdq_param(param, input_shape, axis, block_size):
    if param is None or block_size <= 0:
        return param
    arr = np.asarray(param.data)
    rank = len(input_shape)
    if arr.ndim != rank:
        return param
    safe_axis = axis if axis >= 0 else axis + rank
    if safe_axis < 0 or safe_axis >= rank:
        raise ValueError(f"QDQ axis {axis} is out of bounds for rank {rank}")
    expected_shape = list(input_shape)
    expected_shape[safe_axis] = (input_shape[safe_axis] + block_size - 1) // block_size
    if list(arr.shape) == list(input_shape):
        return param
    if list(arr.shape) != expected_shape:
        raise ValueError(
            f"Blocked QDQ parameter shape {arr.shape} does not match expected {tuple(expected_shape)}"
        )
    expanded = np.repeat(arr, block_size, axis=safe_axis)
    slices = tuple(slice(0, dim) for dim in input_shape)
    expanded = np.ascontiguousarray(expanded[slices].astype(nn.DTYPE_TO_NUMPY[param.dtype], copy=False))
    return Tensor(*expanded.shape, dtype=param.dtype, data=expanded)


class QuantizeLinear(Ops):
    def __init__(self, inputs, outputs, axis=1, dtype=None, output_dtype=None, block_size=0, precision=0, saturate=1, version="17"):
        super(QuantizeLinear, self).__init__(inputs, outputs)
        self.output_dtype = output_dtype
        self.dtype = dtype or output_dtype or "uint8"
        self.axis = axis
        self.block_size = int(block_size or 0)
        self.precision = int(precision or 0)
        self.saturate = int(saturate)
        self.version = version

    def _default_zero_point(self):
        if self.dtype == "float8_e8m0":
            return Tensor(1, dtype="float32", data=np.zeros((1,), dtype=np.float32))
        return Tensor(1, dtype=self.dtype, data=np.zeros((1,), dtype=nn.DTYPE_TO_NUMPY[self.dtype]))

    def forward(self, x, y_scale, y_zero_point=None) -> Tensor:
        scale_tensor = y_scale
        zp_tensor = y_zero_point if y_zero_point is not None else self._default_zero_point()

        if self.block_size > 0:
            scale_tensor = _expand_blocked_qdq_param(scale_tensor, list(x.data.shape), self.axis, self.block_size)
            zp_tensor = _expand_blocked_qdq_param(zp_tensor, list(x.data.shape), self.axis, self.block_size)

        if y_scale.data.ndim == 1 and x.data.ndim > 1:
            new_shape = [1] * x.data.ndim
            safe_axis = self.axis if self.axis >= 0 else self.axis + x.data.ndim
            if safe_axis < 0 or safe_axis >= x.data.ndim:
                raise ValueError(f"QuantizeLinear axis {self.axis} is out of bounds for rank {x.data.ndim}")
            new_shape[safe_axis] = y_scale.data.size
            scale_tensor = Tensor(*new_shape, dtype=y_scale.dtype, data=y_scale.data.reshape(new_shape))
            if zp_tensor.data.size == y_scale.data.size:
                zp_tensor = Tensor(*new_shape, dtype=zp_tensor.dtype, data=zp_tensor.data.reshape(new_shape))

        c_func_name = "quantize_linear_forward"
        extra_int_arg = None
        if (self.precision or self.saturate != 1) and hasattr(self.lib, "quantize_linear_forward_precision_saturate"):
            c_func_name = "quantize_linear_forward_precision_saturate"
            extra_int_arg = (self.precision, self.saturate)
        elif self.precision and hasattr(self.lib, "quantize_linear_forward_precision"):
            c_func_name = "quantize_linear_forward_precision"
            extra_int_arg = self.precision
        out_tensor = self._execute_ternary(x, scale_tensor, zp_tensor, c_func_name, extra_int_arg=extra_int_arg)
        values = {"tensor": out_tensor, "parameters": None, "graph": None}
        return values

    def forward_(self, x, y_scale, y_zero_point=None) -> Tensor_:
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None, "graph": None}


class DequantizeLinear(Ops):
    def __init__(self, inputs, outputs, dtype=None, axis=1, output_dtype=None, block_size=0, version="17"):
        super(DequantizeLinear, self).__init__(inputs, outputs)
        self.output_dtype = output_dtype
        self.dtype = dtype or output_dtype or "float32"
        self.axis = axis
        self.block_size = int(block_size or 0)
        self.version = version

    def forward(self, x, x_scale, x_zero_point=None) -> Tensor:
        scale_tensor = x_scale
        zp_tensor = x_zero_point
        if zp_tensor is None:
            if x.dtype == "float8_e8m0":
                zp_tensor = Tensor(1, dtype="float32", data=np.zeros((1,), dtype=np.float32))
            else:
                zp_tensor = Tensor(1, dtype=x.dtype, data=np.zeros((1,), dtype=nn.DTYPE_TO_NUMPY[x.dtype]))
        if self.block_size > 0:
            scale_tensor = _expand_blocked_qdq_param(scale_tensor, list(x.data.shape), self.axis, self.block_size)
            zp_tensor = _expand_blocked_qdq_param(zp_tensor, list(x.data.shape), self.axis, self.block_size)
        if x_scale.data.ndim == 1 and x.data.ndim > 1:
            new_shape = [1] * x.data.ndim
            safe_axis = self.axis if self.axis >= 0 else self.axis + x.data.ndim
            if safe_axis < 0 or safe_axis >= x.data.ndim:
                raise ValueError(f"DequantizeLinear axis {self.axis} is out of bounds for rank {x.data.ndim}")
            new_shape[safe_axis] = x_scale.data.size
            scale_tensor = Tensor(*new_shape, dtype=x_scale.dtype, data=x_scale.data.reshape(new_shape))
            if zp_tensor.data.size == x_scale.data.size:
                zp_tensor = Tensor(*new_shape, dtype=zp_tensor.dtype, data=zp_tensor.data.reshape(new_shape))
        if self.lib is None:
            x_bc, scale_bc, zp_bc = np.broadcast_arrays(
                _tensor_data_as_numeric(x),
                _tensor_data_as_numeric(scale_tensor),
                _tensor_data_as_numeric(zp_tensor),
            )
            out_data = (x_bc.astype(np.float64) - zp_bc.astype(np.float64)) * scale_bc.astype(np.float64)
            out_data = _cast_numeric_to_dtype(out_data, self.dtype)
            out_tensor = Tensor(*out_data.shape, dtype=self.dtype, data=out_data)
            values = {"tensor": out_tensor, "parameters": None, "graph": None}
            return values
        out_tensor = self._execute_ternary(x, scale_tensor, zp_tensor, "dequantize_linear_forward")
        values = {"tensor": out_tensor, "parameters": None, "graph": None}
        return values

    def forward_(self, x, x_scale, x_zero_point=None) -> Tensor_:
        output_tensor = Tensor_(*x.size, dtype=self.dtype)
        values = {"tensor": output_tensor, "parameters": None, "graph": None}
        self.parameters = {"values": values}
        return values
