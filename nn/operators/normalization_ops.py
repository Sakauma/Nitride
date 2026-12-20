from .common import *

class Softmax(Ops):
    def __init__(self, inputs, outputs, axis, dtype, version="17"):
        super(Softmax, self).__init__(inputs, outputs)
        self.axis = axis
        self.dtype = dtype
        self.version = str(version)

        if self.lib:
            self.lib.softmax_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int
            ]

    def forward(self, input: Tensor) -> dict:
        out_shape = input.size

        axis = self.axis
        if axis < 0:
            axis += len(out_shape)
        if axis < 0 or axis >= len(out_shape):
            raise ValueError(f"Softmax axis {self.axis} is out of range for rank {len(out_shape)}")

        input_data = input.data
        c_axis = axis
        c_shape = out_shape
        ver_str = str(self.version)
        if ver_str.isdigit() and int(ver_str) < 13:
            outer = int(np.prod(out_shape[:axis], dtype=np.int64))
            inner = int(np.prod(out_shape[axis:], dtype=np.int64))
            c_shape = (outer, inner)
            input_data = input.data.reshape(c_shape)
            c_axis = 1

        input_c = self._borrow_ctensor(input_data, input.dtype)
        out_raw, output_c = self._alloc_output_ctensor(c_shape, self.dtype)
        self.lib.softmax_forward(input_c, output_c, ctypes.c_int(c_axis))
        out_data = out_raw.reshape(out_shape) if tuple(c_shape) != tuple(out_shape) else out_raw

        out_tensor = Tensor(*out_shape, dtype=self.dtype, data=out_data)
        values = {"tensor": out_tensor, "parameters": None, "graph": None}
        return values

    def forward_(self, input: Tensor_) -> dict:
        output_tensor = Tensor_(*input.size, dtype=self.dtype)
        values = {"tensor": output_tensor, "parameters": None, "graph": None}
        self.parameters = {"values": values}
        return values


class LRN(Ops):
    def __init__(self, inputs, outputs, size, alpha=0.0001, beta=0.75, bias=1.0, dtype="float32", version="17"):
        super(LRN, self).__init__(inputs, outputs)
        self.size = size
        self.alpha = alpha
        self.beta = beta
        self.bias = bias
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.lrn_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float
            ]

    def forward(self, x: Tensor) -> dict:
        if len(x.size) < 3:
            raise ValueError(f"LRN expects input rank >= 3, got {x.size}")
        if self.size <= 0:
            raise ValueError("LRN size must be positive")
        if self.lib is not None and x.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            x_c = self._borrow_ctensor(x.data, x.dtype)
            out_data, out_c = self._alloc_output_ctensor(x.size, self.dtype)
            self.lib.lrn_forward(
                x_c, out_c, ctypes.c_int(self.size),
                ctypes.c_float(self.alpha), ctypes.c_float(self.beta), ctypes.c_float(self.bias)
            )
            return {"tensor": Tensor(*x.size, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}
        data = _tensor_data_as_numeric(x).astype(np.float32, copy=False)
        square_sum = np.zeros_like(data, dtype=np.float32)
        channels = data.shape[1]
        lower = (self.size - 1) // 2
        upper = self.size - 1 - lower
        for c in range(channels):
            begin = max(0, c - lower)
            end = min(channels, c + upper + 1)
            square_sum[:, c, ...] = np.sum(data[:, begin:end, ...] ** 2, axis=1)
        out_data = data / ((self.bias + (self.alpha / self.size) * square_sum) ** self.beta)
        out_data = _cast_numeric_to_dtype(out_data, self.dtype)
        return {"tensor": Tensor(*x.size, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}

    def forward_(self, x: Tensor_) -> dict:
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None, "graph": None}


class MeanVarianceNormalization(Ops):
    def __init__(self, inputs, outputs, axes=None, dtype="float32", version="17"):
        super(MeanVarianceNormalization, self).__init__(inputs, outputs)
        self.axes = list(axes) if axes is not None else [0, 2, 3]
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.mean_variance_normalization_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CReduceParams)
            ]

    def _axes_for_rank(self, rank):
        axes = []
        for ax in self.axes:
            axis = ax + rank if ax < 0 else ax
            if axis < 0 or axis >= rank:
                raise ValueError(f"MeanVarianceNormalization axis {ax} is out of bounds for rank {rank}")
            axes.append(axis)
        return tuple(sorted(set(axes)))

    def forward(self, x: Tensor) -> dict:
        axes = self._axes_for_rank(len(x.size))
        if self.lib is not None and axes and x.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            axes_arr = (ctypes.c_int * len(axes))(*axes)
            c_params = CReduceParams()
            c_params.axes = ctypes.cast(axes_arr, ctypes.POINTER(ctypes.c_int))
            c_params.num_axes = len(axes)
            c_params.keepdims = 1
            x_c = self._borrow_ctensor(x.data, x.dtype)
            out_data, out_c = self._alloc_output_ctensor(x.size, self.dtype)
            self.lib.mean_variance_normalization_forward(x_c, out_c, ctypes.byref(c_params))
            return {"tensor": Tensor(*x.size, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}
        data = _tensor_data_as_numeric(x).astype(np.float32, copy=False)
        mean = np.mean(data, axis=axes, keepdims=True)
        variance = np.mean((data - mean) ** 2, axis=axes, keepdims=True)
        out_data = (data - mean) / (np.sqrt(variance) + np.float32(1e-9))
        out_data = _cast_numeric_to_dtype(out_data, self.dtype)
        return {"tensor": Tensor(*x.size, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}

    def forward_(self, x: Tensor_) -> dict:
        self._axes_for_rank(len(x.size))
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None, "graph": None}


class RMSNormalization(Ops):
    def __init__(self, inputs, outputs, axis=-1, epsilon=1e-5, stash_type=1, dtype="float32", version="23"):
        super().__init__(inputs, outputs)
        self.axis = axis
        self.epsilon = epsilon
        self.stash_type = stash_type
        self.stash_dtype = nn.onnx_dtype_mapping.get(stash_type, "float32")
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.rms_normalization_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.c_int, ctypes.c_float, ctypes.c_int
            ]

    def _resolve_axis_and_scale(self, x_shape, scale_shape):
        rank = len(x_shape)
        axis = self.axis if self.axis >= 0 else self.axis + rank
        if axis < 0 or axis >= rank:
            raise ValueError(f"RMSNormalization axis {self.axis} is out of bounds for rank {rank}")
        if len(scale_shape) > rank:
            raise ValueError(f"RMSNormalization scale rank {len(scale_shape)} exceeds input rank {rank}")
        try:
            np.broadcast_shapes(tuple(x_shape), tuple(scale_shape))
        except ValueError as exc:
            raise ValueError(f"RMSNormalization scale shape {scale_shape} is not broadcastable to {x_shape}") from exc
        return axis

    def forward(self, x, scale):
        x_data = _tensor_data_as_numeric(x)
        scale_data = _tensor_data_as_numeric(scale)
        axis = self._resolve_axis_and_scale(x_data.shape, scale_data.shape)
        if self.lib is not None and x.dtype in nn.DTYPE_MAP and scale.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            x_c = self._borrow_ctensor(x.data, x.dtype)
            scale_c = self._borrow_ctensor(scale.data, scale.dtype)
            out_data, out_c = self._alloc_output_ctensor(x.size, self.dtype)
            self.lib.rms_normalization_forward(
                x_c, scale_c, out_c, ctypes.c_int(axis), ctypes.c_float(self.epsilon), ctypes.c_int(self.stash_type)
            )
            return {"tensor": Tensor(*x.size, dtype=self.dtype, data=out_data), "parameters": None}

        work_dtype = np.float64 if self.stash_dtype == "float64" else np.float32
        work = x_data.astype(work_dtype, copy=False)
        rms_axes = tuple(range(axis, work.ndim))
        mean_square = np.mean(work * work, axis=rms_axes, keepdims=True)
        normalized = work / np.sqrt(mean_square + self.epsilon)
        out_data = normalized * np.asarray(scale_data, dtype=work_dtype)
        out_data = _cast_numeric_to_dtype(out_data, self.dtype)
        return {"tensor": Tensor(*x.size, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, x, scale):
        self._resolve_axis_and_scale(x.size, scale.size)
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Mean(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

        if self.lib:
            self.lib.mean_forward.argtypes = [
                ctypes.POINTER(ctypes.POINTER(CTensor)), ctypes.c_int, ctypes.POINTER(CTensor)
            ]

    def forward(self, *inputs):
        if not inputs:
            raise ValueError("Mean requires at least one input")
        arrays = np.broadcast_arrays(*(x.data for x in inputs))
        if self.lib is not None and self.dtype in nn.DTYPE_MAP and all(x.dtype in nn.DTYPE_MAP for x in inputs):
            input_ctensors = [self._borrow_ctensor(arr, x.dtype) for x, arr in zip(inputs, arrays)]
            input_array = (ctypes.POINTER(CTensor) * len(input_ctensors))(*input_ctensors)
            out_data, output_c = self._alloc_output_ctensor(arrays[0].shape, self.dtype)
            self.lib.mean_forward(input_array, len(input_ctensors), output_c)
        else:
            decoded_arrays = np.broadcast_arrays(*(_tensor_data_as_numeric(x) for x in inputs))
            out_data = np.mean(np.stack(decoded_arrays, axis=0), axis=0)
            out_data = _cast_numeric_to_dtype(out_data, self.dtype)
        return {"tensor": Tensor(*out_data.shape, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, *inputs):
        if not inputs:
            raise ValueError("Mean requires at least one input")
        out_shape = np.broadcast_shapes(*(x.size for x in inputs))
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype), "parameters": None}


class IsInf(Ops):
    def __init__(self, inputs, outputs, detect_negative=1, detect_positive=1, dtype="bool", version="17"):
        super().__init__(inputs, outputs)
        self.detect_neg = detect_negative
        self.detect_pos = detect_positive
        self.dtype = "bool"
        self.version = version

        if self.lib:
            self.lib.isinf_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_int
            ]

    def forward(self, x):
        x_c = self._borrow_ctensor(x.data, x.dtype)
        out_data, out_c = self._alloc_output_ctensor(x.size, self.dtype)
        self.lib.isinf_forward(x_c, out_c, ctypes.c_int(self.detect_pos), ctypes.c_int(self.detect_neg))
        return {"tensor": Tensor(*x.size, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Round(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x): return {"tensor": self._execute_unary(x, "round_forward"), "parameters": None}
    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Erf(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x): return {"tensor": self._execute_unary(x, "erf_forward"), "parameters": None}
    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class BatchNormalization(Ops):
    def __init__(self, inputs, outputs, epsilon=1e-5, momentum=0.9, training_mode=0, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.epsilon = epsilon
        self.momentum = momentum
        self.training_mode = training_mode
        self.dtype = dtype
        self.version = version

        if self.lib:
            self.lib.batch_norm_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.c_float
            ]
            try:
                self.lib.batch_norm_training_forward.argtypes = [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.c_float, ctypes.c_float
                ]
                self._has_batch_norm_training_c_backend = True
            except AttributeError:
                self._has_batch_norm_training_c_backend = False

    @staticmethod
    def _reshape_param(param, rank):
        return _tensor_data_as_numeric(param).reshape((-1,) + (1,) * (rank - 2))

    def _normalize(self, x_data, scale_data, bias_data, mean_data, var_data):
        y = scale_data * (x_data - mean_data) / np.sqrt(var_data + self.epsilon) + bias_data
        return _cast_numeric_to_dtype(y, self.dtype)

    def forward(self, x, scale, B, mean, var):
        x_data = _tensor_data_as_numeric(x)
        rank = x_data.ndim
        scale_data = self._reshape_param(scale, rank)
        bias_data = self._reshape_param(B, rank)

        if self.training_mode:
            if (
                self.lib is not None
                and getattr(self, "_has_batch_norm_training_c_backend", False)
                and self.dtype in nn.DTYPE_MAP
                and all(t.dtype in nn.DTYPE_MAP for t in (x, scale, B, mean, var))
            ):
                x_c = self._borrow_ctensor(x.data, x.dtype)
                s_c = self._borrow_ctensor(scale.data, scale.dtype)
                b_c = self._borrow_ctensor(B.data, B.dtype)
                m_c = self._borrow_ctensor(mean.data, mean.dtype)
                v_c = self._borrow_ctensor(var.data, var.dtype)
                y_data, out_c = self._alloc_output_ctensor(x.size, self.dtype, zero_init=(x.data.size == 0))
                running_mean, running_mean_c = self._alloc_output_ctensor((x.size[1],), self.dtype, zero_init=(x.data.size == 0))
                running_var, running_var_c = self._alloc_output_ctensor((x.size[1],), self.dtype, zero_init=(x.data.size == 0))
                self.lib.batch_norm_training_forward(
                    x_c, s_c, b_c, m_c, v_c,
                    out_c, running_mean_c, running_var_c,
                    ctypes.c_float(self.epsilon), ctypes.c_float(self.momentum)
                )
                outputs = (
                    Tensor(*x.size, dtype=self.dtype, data=y_data),
                    Tensor(x.size[1], dtype=self.dtype, data=running_mean),
                    Tensor(x.size[1], dtype=self.dtype, data=running_var),
                )
            else:
                axes = tuple(axis for axis in range(rank) if axis != 1)
                saved_mean = np.mean(x_data, axis=axes)
                saved_var = np.var(x_data, axis=axes)
                running_mean = _tensor_data_as_numeric(mean) * self.momentum + saved_mean * (1.0 - self.momentum)
                running_var = _tensor_data_as_numeric(var) * self.momentum + saved_var * (1.0 - self.momentum)
                y_data = self._normalize(
                    x_data,
                    scale_data,
                    bias_data,
                    saved_mean.reshape((-1,) + (1,) * (rank - 2)),
                    saved_var.reshape((-1,) + (1,) * (rank - 2)),
                )
                outputs = (
                    Tensor(*x.size, dtype=self.dtype, data=y_data),
                    Tensor(*saved_mean.shape, dtype=self.dtype, data=_cast_numeric_to_dtype(running_mean, self.dtype)),
                    Tensor(*saved_var.shape, dtype=self.dtype, data=_cast_numeric_to_dtype(running_var, self.dtype)),
                )
        else:
            if (
                self.lib is not None
                and self.dtype in nn.DTYPE_MAP
                and all(t.dtype in nn.DTYPE_MAP for t in (x, scale, B, mean, var))
            ):
                x_c = self._borrow_ctensor(x.data, x.dtype)
                s_c = self._borrow_ctensor(scale.data, scale.dtype)
                b_c = self._borrow_ctensor(B.data, B.dtype)
                m_c = self._borrow_ctensor(mean.data, mean.dtype)
                v_c = self._borrow_ctensor(var.data, var.dtype)
                y_data, out_c = self._alloc_output_ctensor(x.size, self.dtype)
                self.lib.batch_norm_forward(x_c, s_c, b_c, m_c, v_c, out_c, ctypes.c_float(self.epsilon))
            else:
                y_data = self._normalize(
                    x_data,
                    scale_data,
                    bias_data,
                    self._reshape_param(mean, rank),
                    self._reshape_param(var, rank),
                )
            outputs = (Tensor(*x.size, dtype=self.dtype, data=y_data),)

        selected = tuple(value for name, value in zip(self.outputs, outputs) if name)
        return {"tensor": selected[0] if len(selected) == 1 else selected, "parameters": None}

    def forward_(self, x, scale, B, mean, var):
        outputs = [Tensor_(*x.size, dtype=self.dtype)]
        if self.training_mode:
            outputs.extend([Tensor_(x.size[1], dtype=self.dtype), Tensor_(x.size[1], dtype=self.dtype)])
        selected = tuple(value for name, value in zip(self.outputs, outputs) if name)
        return {"tensor": selected[0] if len(selected) == 1 else selected, "parameters": None}


class InstanceNormalization(Ops):
    def __init__(self, inputs, outputs, epsilon=1e-5, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.epsilon = epsilon
        self.dtype = dtype
        self.version = version

        if self.lib:
            self.lib.instance_norm_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor), ctypes.c_float
            ]

    def forward(self, x, scale, B):
        x_c = self._borrow_ctensor(x.data, x.dtype)
        s_c = self._borrow_ctensor(scale.data, scale.dtype)
        b_c = self._borrow_ctensor(B.data, B.dtype)
        out_data, out_c = self._alloc_output_ctensor(x.size, self.dtype)
        self.lib.instance_norm_forward(x_c, s_c, b_c, out_c, ctypes.c_float(self.epsilon))
        return {"tensor": Tensor(*x.size, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, x, scale, B): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class LayerNormalization(Ops):
    def __init__(self, inputs, outputs, axis=-1, epsilon=1e-5, stash_type=1, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.axis = axis
        self.epsilon = epsilon
        self.stash_type = stash_type
        if stash_type not in (1, 16):
            raise ValueError(f"LayerNormalization stash_type must be FLOAT (1) or BFLOAT16 (16), got {stash_type}")
        self.stash_dtype = nn.onnx_dtype_mapping[stash_type]
        self.dtype = dtype
        self.version = version

        if self.lib:
            self.lib.layer_norm_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_float
            ]
            try:
                self.lib.layer_norm_multi_output_forward.argtypes = [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.c_int, ctypes.c_float
                ]
                self._has_layer_norm_stats_c_backend = True
            except AttributeError:
                self._has_layer_norm_stats_c_backend = False
            try:
                self.lib.layer_norm_float_stash_forward.argtypes = [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_float
                ]
                self.lib.layer_norm_float_stash_multi_output_forward.argtypes = [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.c_int, ctypes.c_float
                ]
                self._has_layer_norm_float_stash_c_backend = True
            except AttributeError:
                self._has_layer_norm_float_stash_c_backend = False

    def _select_outputs(self, outputs):
        if len(self.outputs) <= 1:
            return outputs[0]
        return tuple(value if name else None for name, value in zip(self.outputs, outputs))

    def forward(self, x, scale=None, B=None):
        x_data = _tensor_data_as_numeric(x)
        rank = x_data.ndim
        axis = self.axis if self.axis >= 0 else self.axis + rank
        if axis < 0 or axis >= rank:
            raise ValueError(f"LayerNormalization axis {self.axis} is out of bounds for rank {rank}")
        row_number = int(np.prod(x_data.shape[:axis], dtype=np.int64)) if axis > 0 else 1
        col_number = int(np.prod(x_data.shape[axis:], dtype=np.int64))
        wants_aux_outputs = len([name for name in self.outputs if name]) > 1
        can_use_c_backend = (
            self.lib is not None
            and self.dtype in nn.DTYPE_MAP
            and self.stash_dtype in nn.DTYPE_MAP
            and x.dtype in nn.DTYPE_MAP
            and (scale is None or scale.dtype in nn.DTYPE_MAP)
            and (B is None or B.dtype in nn.DTYPE_MAP)
            and (scale is None or int(np.prod(scale.size, dtype=np.int64)) == col_number)
            and (B is None or int(np.prod(B.size, dtype=np.int64)) == col_number)
            and self.stash_dtype == "float32"
            and x.dtype in {"float16", "bfloat16", "float32", "float64"}
            and getattr(self, "_has_layer_norm_float_stash_c_backend", False)
        )
        if (
            can_use_c_backend
            and not wants_aux_outputs
        ):
            x_c = self._borrow_ctensor(x.data, x.dtype)
            scale_c = self._borrow_ctensor(scale.data, scale.dtype) if scale is not None else ctypes.POINTER(CTensor)()
            b_c = self._borrow_ctensor(B.data, B.dtype) if B is not None else ctypes.POINTER(CTensor)()
            y_data, out_c = self._alloc_output_ctensor(x.size, self.dtype)
            self.lib.layer_norm_float_stash_forward(x_c, scale_c, b_c, out_c, ctypes.c_int(axis), ctypes.c_float(self.epsilon))
            return {"tensor": Tensor(*x.size, dtype=self.dtype, data=y_data), "parameters": None}
        if can_use_c_backend and wants_aux_outputs and getattr(self, "_has_layer_norm_stats_c_backend", False):
            x_c = self._borrow_ctensor(x.data, x.dtype)
            scale_c = self._borrow_ctensor(scale.data, scale.dtype) if scale is not None else ctypes.POINTER(CTensor)()
            b_c = self._borrow_ctensor(B.data, B.dtype) if B is not None else ctypes.POINTER(CTensor)()
            reduction_shape = tuple(x_data.shape[:axis]) + (1,) * (rank - axis)
            y_data, out_c = self._alloc_output_ctensor(x.size, self.dtype)
            mean_data, mean_c = self._alloc_output_ctensor(reduction_shape, self.stash_dtype, zero_init=(x.data.size == 0))
            inv_std_data, inv_std_c = self._alloc_output_ctensor(reduction_shape, self.stash_dtype, zero_init=(x.data.size == 0))
            self.lib.layer_norm_float_stash_multi_output_forward(
                x_c, scale_c, b_c, out_c, mean_c, inv_std_c, ctypes.c_int(axis), ctypes.c_float(self.epsilon)
            )
            outputs = (
                Tensor(*x.size, dtype=self.dtype, data=y_data),
                Tensor(*reduction_shape, dtype=self.stash_dtype, data=mean_data),
                Tensor(*reduction_shape, dtype=self.stash_dtype, data=inv_std_data),
            )
            return {"tensor": self._select_outputs(outputs), "parameters": None}
        def stash(value):
            value = np.asarray(value, dtype=np.float32)
            if self.stash_dtype == "bfloat16":
                return _bfloat16_bits_to_float32(_float32_to_bfloat16_bits(value))
            return value

        work = stash(x_data).reshape(row_number, col_number)
        sum_value = stash(np.zeros((row_number, 1), dtype=np.float32))
        for col in range(col_number):
            sum_value = stash(sum_value + work[:, col:col + 1])
        mean = stash(sum_value / stash(np.float32(col_number)))
        differences = stash(work - mean)
        square_sum = stash(np.zeros((row_number, 1), dtype=np.float32))
        for col in range(col_number):
            square_sum = stash(square_sum + stash(differences[:, col:col + 1] * differences[:, col:col + 1]))
        variance = stash(square_sum / stash(np.float32(col_number)))
        inv_std = stash(stash(np.float32(1.0)) / stash(np.sqrt(stash(variance + stash(np.float32(self.epsilon))))))
        normalized = stash(differences * inv_std).reshape(x_data.shape)
        normalized_storage = _cast_numeric_to_dtype(normalized, x.dtype)
        normalized = (
            _bfloat16_bits_to_float32(normalized_storage)
            if x.dtype == "bfloat16" else np.asarray(normalized_storage)
        )
        def materialize_x_dtype(value):
            storage = _cast_numeric_to_dtype(value, x.dtype)
            return _bfloat16_bits_to_float32(storage) if x.dtype == "bfloat16" else np.asarray(storage)

        if scale is not None:
            normalized = materialize_x_dtype(normalized * _tensor_data_as_numeric(scale))
        if B is not None:
            normalized = materialize_x_dtype(normalized + _tensor_data_as_numeric(B))

        reduction_shape = tuple(x_data.shape[:axis]) + (1,) * (rank - axis)
        y = Tensor(*x.size, dtype=self.dtype, data=_cast_numeric_to_dtype(normalized, self.dtype))
        mean_tensor = Tensor(*reduction_shape, dtype=self.stash_dtype, data=_cast_numeric_to_dtype(mean.reshape(reduction_shape), self.stash_dtype))
        inv_std_tensor = Tensor(*reduction_shape, dtype=self.stash_dtype, data=_cast_numeric_to_dtype(inv_std.reshape(reduction_shape), self.stash_dtype))
        outputs = (y, mean_tensor, inv_std_tensor)
        return {"tensor": self._select_outputs(outputs), "parameters": None}

    def forward_(self, x, scale=None, B=None):
        rank = len(x.size)
        axis = self.axis if self.axis >= 0 else self.axis + rank
        if axis < 0 or axis >= rank:
            raise ValueError(f"LayerNormalization axis {self.axis} is out of bounds for rank {rank}")
        reduction_shape = tuple(x.size[:axis]) + (1,) * (rank - axis)
        outputs = (
            Tensor_(*x.size, dtype=self.dtype),
            Tensor_(*reduction_shape, dtype=self.stash_dtype),
            Tensor_(*reduction_shape, dtype=self.stash_dtype),
        )
        return {"tensor": self._select_outputs(outputs), "parameters": None}


class Hardmax(Ops):
    def __init__(self, inputs, outputs, axis=-1, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.axis = axis
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.hardmax_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int]

    def forward(self, input):
        input_c = self._borrow_ctensor(input.data, input.dtype)
        out_data, output_c = self._alloc_output_ctensor(input.size, self.dtype)
        self.lib.hardmax_forward(input_c, output_c, ctypes.c_int(self.axis))
        return {"tensor": Tensor(*input.size, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, input):
        return {"tensor": Tensor_(*input.size, dtype=self.dtype), "parameters": None}


class LogSoftmax(Ops):
    def __init__(self, inputs, outputs, axis=-1, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.axis = axis
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.log_softmax_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int]

    def forward(self, input):
        input_c = self._borrow_ctensor(input.data, input.dtype)
        out_data, output_c = self._alloc_output_ctensor(input.size, self.dtype)
        self.lib.log_softmax_forward(input_c, output_c, ctypes.c_int(self.axis))
        return {"tensor": Tensor(*input.size, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, input):
        return {"tensor": Tensor_(*input.size, dtype=self.dtype), "parameters": None}


class LpNormalization(Ops):
    def __init__(self, inputs, outputs, axis=-1, p=2, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.axis = axis
        self.p = p
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.lp_normalization_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_int]

    def forward(self, input):
        axis = self.axis if self.axis >= 0 else self.axis + len(input.size)
        if axis < 0 or axis >= len(input.size):
            raise ValueError(f"LpNormalization axis {self.axis} is out of bounds for rank {len(input.size)}")
        if self.lib is not None and input.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            input_c = self._borrow_ctensor(input.data, input.dtype)
            out_data, output_c = self._alloc_output_ctensor(input.size, self.dtype)
            self.lib.lp_normalization_forward(input_c, output_c, ctypes.c_int(axis), ctypes.c_int(self.p))
            return {"tensor": Tensor(*input.size, dtype=self.dtype, data=out_data), "parameters": None}

        data = _tensor_data_as_numeric(input)
        norm = np.power(np.power(np.abs(data), self.p).sum(axis=axis), 1.0 / self.p)
        norm = np.expand_dims(norm, axis)
        out_data = np.where(norm == 0, 0, data / norm)
        out_data = _cast_numeric_to_dtype(out_data, self.dtype)
        return {"tensor": Tensor(*out_data.shape, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, input):
        return {"tensor": Tensor_(*input.size, dtype=self.dtype), "parameters": None}


class GroupNormalization(Ops):
    def __init__(self, inputs, outputs, num_groups, epsilon=1e-5, stash_type=1, dtype="float32", version="21"):
        super().__init__(inputs, outputs)
        self.num_groups = num_groups
        self.epsilon = epsilon
        self.stash_type = int(stash_type)
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.group_norm_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_float
            ]

    def forward(self, x, scale, bias):
        if self.num_groups > 0 and x.size and len(x.size) >= 2 and x.size[1] % self.num_groups == 0 and (
            self.lib is None or x.dtype in {"float16", "bfloat16"}
        ):
            x_num = _tensor_data_as_numeric(x)
            s_num = _tensor_data_as_numeric(scale).reshape(-1)
            b_num = _tensor_data_as_numeric(bias).reshape(-1)
            n_b, c_ch = x_num.shape[0], x_num.shape[1]
            spatial = x_num.shape[2:]
            stash_np = np.float64 if self.stash_type == 11 else np.float32
            work = x_num.astype(stash_np).reshape(n_b, self.num_groups, c_ch // self.num_groups, -1)
            mean = np.mean(work, axis=(2, 3), keepdims=True)
            var = np.mean((work - mean) ** 2, axis=(2, 3), keepdims=True)
            normed = (work - mean) / np.sqrt(var + stash_np(self.epsilon))
            normed_st = _cast_numeric_to_dtype(normed.reshape(x_num.shape), x.dtype)
            normed_x = _bfloat16_bits_to_float32(normed_st) if x.dtype == "bfloat16" else np.asarray(normed_st)
            bshape = (1, c_ch) + (1,) * len(spatial)
            if s_num.size == self.num_groups and self.num_groups != c_ch:
                s_num = np.repeat(s_num, c_ch // self.num_groups)
            if b_num.size == self.num_groups and self.num_groups != c_ch:
                b_num = np.repeat(b_num, c_ch // self.num_groups)
            y_val = normed_x * s_num.reshape(bshape) + b_num.reshape(bshape)
            return {"tensor": Tensor(*x.size, dtype=self.dtype, data=_cast_numeric_to_dtype(y_val, self.dtype)), "parameters": None}

        x_c = self._borrow_ctensor(x.data, x.dtype)
        s_c = self._borrow_ctensor(scale.data, scale.dtype)
        b_c = self._borrow_ctensor(bias.data, bias.dtype)
        out_data, out_c = self._alloc_output_ctensor(x.size, self.dtype, zero_init=(self.num_groups <= 0 or x.data.size == 0))
        self.lib.group_norm_forward(x_c, s_c, b_c, out_c, ctypes.c_int(self.num_groups), ctypes.c_float(self.epsilon))
        return {"tensor": Tensor(*x.size, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, x, scale, bias):
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}
