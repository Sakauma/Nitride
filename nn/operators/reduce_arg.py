from .common import *

class ReduceBase(Ops):
    def __init__(self, inputs, outputs, axes=None, keepdims=1, dtype="float32", version="17", noop_with_empty_axes=0):
        super().__init__(inputs, outputs)
        self.axes = axes
        self.keepdims = keepdims
        self.dtype = dtype
        self.version = version
        self.noop_with_empty_axes = noop_with_empty_axes

        if self.lib:
            func_name = self._get_c_func_name()
            if hasattr(self.lib, func_name):
                getattr(self.lib, func_name).argtypes = [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CReduceParams)
                ]

    def _get_c_func_name(self):
        raise NotImplementedError

    def _prepare_axes(self, input_shape, runtime_axes=None):
        ndim = len(input_shape)
        target_axes = None

        if runtime_axes is not None:
            target_axes = runtime_axes.data.astype(np.int64).flatten().tolist()
        elif self.axes is not None:
            target_axes = list(self.axes)
        else:
            target_axes = []

        if not target_axes and not self.noop_with_empty_axes:
            target_axes = list(range(ndim))

        normalized_axes = []
        for ax in target_axes:
            if ax < 0: ax += ndim
            normalized_axes.append(ax)

        return sorted(list(set(normalized_axes)))

    def _numpy_reduce(self, data, axes):
        arr = _tensor_data_as_numeric(data)
        op_name = self.__class__.__name__
        if not axes:
            if op_name in {"ReduceL1", "ReduceL2"}:
                out_data = np.abs(arr)
            elif op_name == "ReduceLogSum":
                out_data = np.log(arr)
            elif op_name == "ReduceSumSquare":
                out_data = np.square(arr)
            else:
                out_data = arr.copy()
        else:
            axis = tuple(axes)
            keepdims = bool(self.keepdims)
            op_name = self.__class__.__name__
            if op_name == "ReduceMean":
                out_data = np.mean(arr, axis=axis, keepdims=keepdims)
            elif op_name == "ReduceSum":
                out_data = np.sum(arr, axis=axis, keepdims=keepdims)
            elif op_name == "ReduceMax":
                out_data = np.max(arr, axis=axis, keepdims=keepdims)
            elif op_name == "ReduceMin":
                out_data = np.min(arr, axis=axis, keepdims=keepdims)
            elif op_name == "ReduceProd":
                out_data = np.prod(arr, axis=axis, keepdims=keepdims)
            elif op_name == "ReduceL1":
                out_data = np.sum(np.abs(arr), axis=axis, keepdims=keepdims)
            elif op_name == "ReduceL2":
                out_data = np.sqrt(np.sum(np.square(arr), axis=axis, keepdims=keepdims))
            elif op_name == "ReduceLogSum":
                out_data = np.log(np.sum(arr, axis=axis, keepdims=keepdims))
            elif op_name == "ReduceLogSumExp":
                max_values = np.max(arr, axis=axis, keepdims=True)
                with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                    shifted = np.subtract(arr, max_values)
                    summed = np.sum(np.exp(shifted), axis=axis, keepdims=True, dtype=arr.dtype)
                    out_data = np.log(summed) + max_values
                out_data = np.where(np.isposinf(max_values), np.inf, out_data)
                out_data = np.where(np.isneginf(max_values), -np.inf, out_data)
                if not keepdims:
                    out_data = np.squeeze(out_data, axis=axis)
            elif op_name == "ReduceSumSquare":
                out_data = np.sum(np.square(arr), axis=axis, keepdims=keepdims)
            else:
                raise ValueError(f"Unsupported reduce op {op_name}")

        out_data = _cast_numeric_to_dtype(out_data, self.dtype)
        return Tensor(*out_data.shape, dtype=self.dtype, data=out_data)

    def _calc_out_shape(self, input_shape, axes):
        out_shape = []
        for i in range(len(input_shape)):
            if i in axes:
                if self.keepdims:
                    out_shape.append(1)
            else:
                out_shape.append(input_shape[i])

        if not out_shape and not self.keepdims:
            pass

        return tuple(out_shape)

    def forward(self, data, axes_tensor=None):
        real_axes = self._prepare_axes(data.size, axes_tensor)
        out_shape = self._calc_out_shape(data.size, real_axes)

        if self.lib is None or not real_axes or data.dtype in {"complex64", "complex128"} or self.dtype not in nn.DTYPE_MAP:
            return {"tensor": self._numpy_reduce(data, real_axes), "parameters": None}

        axes_arr = (ctypes.c_int * len(real_axes))(*real_axes)
        c_params = CReduceParams()
        c_params.axes = ctypes.cast(axes_arr, ctypes.POINTER(ctypes.c_int))
        c_params.num_axes = len(real_axes)
        c_params.keepdims = self.keepdims

        input_c = self._borrow_ctensor(data.data, data.dtype)
        out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype, zero_init=(data.data.size == 0))
        getattr(self.lib, self._get_c_func_name())(input_c, output_c, ctypes.byref(c_params))

        return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, data, axes_tensor=None):
        runtime_axes = axes_tensor if (
            axes_tensor is not None
            and hasattr(axes_tensor, "data")
            and axes_tensor.data is not None
        ) else None
        real_axes = self._prepare_axes(data.size, runtime_axes)
        out_shape = self._calc_out_shape(data.size, real_axes)
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype), "parameters": None}


class ReduceMean(ReduceBase):
    def _get_c_func_name(self): return "reduce_mean_forward"


class ReduceSum(ReduceBase):
    def _get_c_func_name(self): return "reduce_sum_forward"


class ReduceMax(ReduceBase):
    def _get_c_func_name(self): return "reduce_max_forward"


class ReduceMin(ReduceBase):
    def _get_c_func_name(self): return "reduce_min_forward"


class ReduceProd(ReduceBase):
    def _get_c_func_name(self): return "reduce_prod_forward"


class ArgBase(Ops):
    def __init__(self, inputs, outputs, axis=0, keepdims=1, select_last_index=0, dtype="int64", version="17"):
        super().__init__(inputs, outputs)
        self.axis = axis
        self.keepdims = keepdims
        self.select_last_index = select_last_index
        self.dtype = "int64"
        self.version = version
        if self.lib:
            func_name = self._get_c_func_name()
            if hasattr(self.lib, func_name):
                getattr(self.lib, func_name).argtypes = [
                    ctypes.POINTER(CTensor),
                    ctypes.POINTER(CTensor),
                    ctypes.c_int,
                    ctypes.c_int,
                ]

    def _get_c_func_name(self): raise NotImplementedError

    def _arg_numpy(self, values, axis):
        if isinstance(self, ArgMax):
            if self.select_last_index:
                reversed_idx = np.argmax(np.flip(values, axis=axis), axis=axis)
                return values.shape[axis] - 1 - reversed_idx
            return np.argmax(values, axis=axis)
        if self.select_last_index:
            reversed_idx = np.argmin(np.flip(values, axis=axis), axis=axis)
            return values.shape[axis] - 1 - reversed_idx
        return np.argmin(values, axis=axis)

    def forward(self, data):
        ndim = len(data.size)
        axis = self.axis if self.axis >= 0 else self.axis + ndim
        if axis < 0 or axis >= ndim:
            raise ValueError(f"axis {self.axis} is out of bounds for rank {ndim}")

        out_shape = list(data.size)
        if self.keepdims:
            out_shape[axis] = 1
        else:
            out_shape.pop(axis)

        if self.lib is not None and data.dtype in nn.DTYPE_MAP:
            input_c = self._borrow_ctensor(data.data, data.dtype)
            out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype, zero_init=(data.data.size == 0))
            getattr(self.lib, self._get_c_func_name())(
                input_c,
                output_c,
                ctypes.c_int(axis),
                ctypes.c_int(self.select_last_index),
            )
            return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

        out_data = self._arg_numpy(_tensor_data_as_numeric(data), axis).astype(np.int64)
        if self.keepdims:
            out_data = np.expand_dims(out_data, axis=axis)
        return {"tensor": Tensor(*out_data.shape, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, data):
        ndim = len(data.size)
        axis = self.axis if self.axis >= 0 else self.axis + ndim
        out_shape = list(data.size)
        if self.keepdims: out_shape[axis] = 1
        else: out_shape.pop(axis)
        return {"tensor": Tensor_(*tuple(out_shape), dtype=self.dtype), "parameters": None}


class ArgMax(ArgBase):
    def _get_c_func_name(self): return "argmax_forward"


class ArgMin(ArgBase):
    def _get_c_func_name(self): return "argmin_forward"


class ReduceL1(ReduceBase):
    def _get_c_func_name(self): return "reduce_l1_forward"


class ReduceL2(ReduceBase):
    def _get_c_func_name(self): return "reduce_l2_forward"


class ReduceLogSum(ReduceBase):
    def _get_c_func_name(self): return "reduce_log_sum_forward"


class ReduceLogSumExp(ReduceBase):
    def _get_c_func_name(self): return "reduce_log_sum_exp_forward"


class ReduceSumSquare(ReduceBase):
    def _get_c_func_name(self): return "reduce_sum_square_forward"
