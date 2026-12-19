from .common import *

class Flatten(Ops):
    def __init__(self, inputs, outputs, axis=1, dtype="float32", version="17"):
        super(Flatten, self).__init__(inputs, outputs)
        self.axis = axis
        self.dtype = dtype
        self.version = version

    def _calc_shape(self, input_shape):
        rank = len(input_shape)
        axis = self.axis if self.axis >= 0 else rank + self.axis
        if axis < 0 or axis > rank:
            raise ValueError(f"Flatten axis {self.axis} is out of bounds for rank {rank} (expected [{-rank}, {rank}])")
        dim_0 = 1
        for i in range(axis):
            dim_0 *= input_shape[i]
        dim_1 = 1
        for i in range(axis, rank):
            dim_1 *= input_shape[i]
        return (dim_0, dim_1)

    def forward(self, input: Tensor) -> dict:
        out_shape = self._calc_shape(input.size)

        if self.lib is not None and input.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            input_c = self._borrow_ctensor(input.data, input.dtype)
            out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype)
            self.lib.flatten_forward(input_c, output_c)
        else:
            out_data = np.asarray(input.data).reshape(out_shape)
            out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))

        out_tensor = Tensor(*out_shape, dtype=self.dtype, data=out_data)
        values = {"tensor": out_tensor, "parameters": None, "graph": None}
        return values

    def forward_(self, input: Tensor_) -> dict:
        out_shape = self._calc_shape(input.size)
        output_tensor = Tensor_(*out_shape, dtype=self.dtype)
        values = {"tensor": output_tensor, "parameters": None, "graph": None}
        self.parameters = {"values": values}
        return values


class Reshape(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17", allowzero=0):
        super(Reshape, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
        self.allowzero = allowzero

    def _resolve_shape(self, input_shape, target_shape):
        final_shape = []
        infer_idx = -1
        known_size = 1
        input_size = 1
        for dim in input_shape:
            input_size *= dim

        for i, dim in enumerate(target_shape):
            dim = int(dim)
            if dim == -1:
                if infer_idx != -1:
                    raise ValueError("Reshape target shape can contain at most one -1 dimension")
                infer_idx = i
                final_shape.append(-1)
            elif dim == 0 and not self.allowzero:
                if i >= len(input_shape):
                    raise ValueError("Reshape target shape uses 0 beyond the input rank")
                copied_dim = int(input_shape[i])
                final_shape.append(copied_dim)
                known_size *= copied_dim
            else:
                final_shape.append(dim)
                known_size *= dim

        if infer_idx != -1:
            if known_size == 0:
                if input_size != 0:
                    raise ValueError("Cannot infer Reshape -1 dimension when known dimensions multiply to 0")
                inferred = 0
            else:
                if input_size % known_size != 0:
                    raise ValueError(f"Cannot reshape input of size {input_size} to target {tuple(target_shape)}")
                inferred = input_size // known_size
            final_shape[infer_idx] = inferred
        elif input_size != known_size:
            raise ValueError(f"Cannot reshape input of size {input_size} to target {tuple(final_shape)}")

        return tuple(final_shape)

    def forward(self, data: Tensor, shape: Tensor) -> dict:
        target_shape = shape.data.astype(np.int64).flatten().tolist()
        final_shape = self._resolve_shape(data.size, target_shape)

        if self.lib is not None and data.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            input_c = self._borrow_ctensor(data.data, data.dtype)
            out_data, output_c = self._alloc_output_ctensor(final_shape, self.dtype)
            self.lib.reshape_forward(input_c, output_c)
        else:
            out_data = np.asarray(data.data).reshape(final_shape)
            out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))

        out_tensor = Tensor(*final_shape, dtype=self.dtype, data=out_data)
        values = {"tensor": out_tensor, "parameters": None, "graph": None}
        return values

    def forward_(self, data: Tensor_, shape: Tensor_) -> dict:
        target_shape = None

        if hasattr(shape, "data") and shape.data is not None:
            try:
                target_shape = shape.data.astype(np.int64).flatten().tolist()
            except Exception:
                target_shape = None

        if target_shape is None:
            print(f"Warning: Reshape (forward_) cannot infer target shape for input {data.size}. Returning input shape.")
            output_tensor = Tensor_(*data.size, dtype=self.dtype)
        else:
            output_tensor = Tensor_(*self._resolve_shape(data.size, target_shape), dtype=self.dtype)

        values = {"tensor": output_tensor, "parameters": None, "graph": None}
        self.parameters = {"values": values}
        return values


class Transpose(Ops):
    def __init__(self, inputs, outputs, perm=None, dtype="float32", version="17"):
        super(Transpose, self).__init__(inputs, outputs)
        self.perm = None if perm is None else list(perm)
        self.dtype = dtype
        self.version = version

        if self.lib:
            self.lib.transpose_forward.argtypes = [
                ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor), ctypes.POINTER(ctypes.c_int)
            ]

    def _resolve_perm(self, rank):
        if self.perm is None or len(self.perm) == 0:
            return list(reversed(range(rank)))
        if len(self.perm) != rank:
            raise ValueError(
                f"❌ Transpose Error: Input rank {rank} does not match perm length {len(self.perm)} ({self.perm})"
            )
        normalized = []
        for ax in self.perm:
            axis = ax + rank if ax < 0 else ax
            if axis < 0 or axis >= rank:
                raise IndexError(f"❌ Transpose Index Error: Perm {self.perm} is out of bounds for rank {rank}")
            if axis in normalized:
                raise ValueError(f"Transpose perm contains duplicate axis {ax}")
            normalized.append(axis)
        return normalized

    def forward(self, input: Tensor) -> dict:
        perm = self._resolve_perm(len(input.size))
        out_shape = [input.size[i] for i in perm]

        if self.lib is not None and input.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            input_c = self._borrow_ctensor(input.data, input.dtype)
            out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype)
            perm_arr = (ctypes.c_int * len(perm))(*perm)
            self.lib.transpose_forward(input_c, output_c, perm_arr)
        else:
            out_data = np.transpose(np.asarray(input.data), axes=perm)
            out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))

        out_tensor = Tensor(*out_shape, dtype=self.dtype, data=out_data)
        values = {"tensor": out_tensor, "parameters": None, "graph": None}
        return values


    def forward_(self, input: Tensor_) -> dict:
        perm = self._resolve_perm(len(input.size))
        out_shape = [input.size[i] for i in perm]

        output_tensor = Tensor_(*out_shape, dtype=self.dtype)
        values = {"tensor": output_tensor, "parameters": None, "graph": None}
        self.parameters = {"values": values}
        return values


class Squeeze(Ops):
    def __init__(self, inputs, outputs, axes=None, dtype="float32", version="17"):
        super(Squeeze, self).__init__(inputs, outputs)
        self.axes = axes
        self.dtype = dtype
        self.version = version

    def _calc_shape(self, in_shape, axes):
        ndim = len(in_shape)
        if axes is not None:
            norm_axes = []
            for ax in axes:
                axis = ax + ndim if ax < 0 else ax
                if axis < 0 or axis >= ndim:
                    raise ValueError(f"Squeeze axis {ax} is out of bounds for input rank {ndim}")
                if axis in norm_axes:
                    raise ValueError(f"Squeeze axis {ax} appears more than once")
                if in_shape[axis] != 1:
                    raise ValueError(f"Cannot squeeze axis {ax} with dimension {in_shape[axis]}")
                norm_axes.append(axis)
        else:
            norm_axes = None

        new_shape = []
        for i, dim in enumerate(in_shape):
            if norm_axes is not None:
                if i in norm_axes:
                    continue
                new_shape.append(dim)
            else:
                if dim != 1:
                    new_shape.append(dim)
        return tuple(new_shape)

    def forward(self, data: Tensor, axes: Tensor = None) -> dict:
        target_axes = self.axes
        if axes is not None:
            target_axes = axes.data.flatten().tolist()

        out_shape = self._calc_shape(data.size, target_axes)

        if self.lib is not None and data.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            input_c = self._borrow_ctensor(data.data, data.dtype)
            out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype)
            self.lib.reshape_forward(input_c, output_c)
        else:
            out_data = np.asarray(data.data).reshape(out_shape)
            out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))

        out_tensor = Tensor(*out_shape, dtype=self.dtype, data=out_data)
        return {"tensor": out_tensor, "parameters": None, "graph": None}

    def forward_(self, data: Tensor_, axes: Tensor_ = None) -> dict:
        target_axes = self.axes
        if target_axes is None and axes is not None and hasattr(axes, 'data') and axes.data is not None:
            try: target_axes = axes.data.flatten().tolist()
            except: pass

        if target_axes is not None:
            out_shape = self._calc_shape(data.size, target_axes)
        elif axes is None:
            out_shape = self._calc_shape(data.size, None)
        else:
            out_shape = data.size

        output_tensor = Tensor_(*out_shape, dtype=self.dtype)
        return {"tensor": output_tensor, "parameters": None, "graph": None}


class Unsqueeze(Ops):
    def __init__(self, inputs, outputs, axes=None, dtype="float32", version="17"):
        super(Unsqueeze, self).__init__(inputs, outputs)
        self.axes = axes
        self.dtype = dtype
        self.version = version

    def _calc_shape(self, in_shape, axes):
        output_rank = len(in_shape) + len(axes)
        norm_axes = []
        for ax in axes:
            axis = ax + output_rank if ax < 0 else ax
            if axis < 0 or axis >= output_rank:
                raise ValueError(f"Unsqueeze axis {ax} is out of bounds for output rank {output_rank}")
            if axis in norm_axes:
                raise ValueError(f"Unsqueeze axis {ax} appears more than once")
            norm_axes.append(axis)

        axes = sorted(norm_axes)
        new_shape = list(in_shape)
        for ax in axes:
            new_shape.insert(ax, 1)
        return tuple(new_shape)

    def forward(self, data: Tensor, axes: Tensor = None) -> dict:
        target_axes = self.axes
        if axes is not None:
            target_axes = axes.data.flatten().tolist()

        out_shape = self._calc_shape(data.size, target_axes)

        if self.lib is not None and data.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            input_c = self._borrow_ctensor(data.data, data.dtype)
            out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype)
            self.lib.reshape_forward(input_c, output_c)
        else:
            out_data = np.asarray(data.data).reshape(out_shape)
            out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))

        out_tensor = Tensor(*out_shape, dtype=self.dtype, data=out_data)
        return {"tensor": out_tensor, "parameters": None, "graph": None}

    def forward_(self, data: Tensor_, axes: Tensor_ = None) -> dict:
        target_axes = self.axes
        if target_axes is None and axes is not None and hasattr(axes, 'data') and axes.data is not None:
            try: target_axes = axes.data.flatten().tolist()
            except: pass

        if target_axes is not None:
            out_shape = self._calc_shape(data.size, target_axes)
        else:
            out_shape = data.size

        output_tensor = Tensor_(*out_shape, dtype=self.dtype)
        return {"tensor": output_tensor, "parameters": None, "graph": None}


class Concat(Ops):
    def __init__(self, inputs, outputs, axis=0, dtype="float32", version="17"):
        super(Concat, self).__init__(inputs, outputs)
        self.axis = axis
        self.dtype = dtype
        self.version = version

        if self.lib:
            self.lib.concat_forward.argtypes = [
                ctypes.POINTER(ctypes.POINTER(nn.CTensor)),
                ctypes.c_int,
                ctypes.POINTER(nn.CTensor),
                ctypes.c_int
            ]

    def _calc_shape(self, input_tensors):
        if not input_tensors:
            raise ValueError("Concat requires at least one input")
        base_shape = list(input_tensors[0].size)
        ndim = len(base_shape)
        axis = self.axis if self.axis >= 0 else self.axis + ndim
        if axis < 0 or axis >= ndim:
            raise ValueError(f"Concat axis {self.axis} is out of bounds for rank {ndim}")

        total_dim = 0
        for t in input_tensors:
            if len(t.size) != ndim:
                raise ValueError(f"Concat input rank mismatch: {t.size} vs {tuple(base_shape)}")
            for dim_idx, (left, right) in enumerate(zip(t.size, base_shape)):
                if dim_idx != axis and left != right:
                    raise ValueError(f"Concat dimension mismatch at axis {dim_idx}: {left} vs {right}")
            total_dim += t.size[axis]

        base_shape[axis] = total_dim
        return tuple(base_shape), axis

    def forward(self, *inputs) -> dict:
        input_list = list(inputs)
        out_shape, axis = self._calc_shape(input_list)
        if self.lib is not None and self.dtype in nn.DTYPE_MAP and all(t.dtype in nn.DTYPE_MAP for t in input_list):
            input_ctensors = [self._borrow_ctensor(t.data, t.dtype) for t in input_list]
            input_array = (ctypes.POINTER(nn.CTensor) * len(input_ctensors))(*input_ctensors)
            out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype)
            self.lib.concat_forward(input_array, len(input_ctensors), output_c, ctypes.c_int(axis))
        else:
            out_data = np.concatenate([np.asarray(tensor.data) for tensor in input_list], axis=axis)
            out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))
        out_tensor = Tensor(*out_shape, dtype=self.dtype, data=out_data)
        values = {"tensor": out_tensor, "parameters": None, "graph": None}
        return values

    def forward_(self, *inputs) -> dict:
        input_list = list(inputs)
        out_shape, _ = self._calc_shape(input_list)
        output_tensor = Tensor_(*out_shape, dtype=self.dtype)
        values = {"tensor": output_tensor, "parameters": None, "graph": None}
        self.parameters = {"values": values}
        return values


class Slice(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super(Slice, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version

        if self.lib:
            self.lib.slice_forward.argtypes = [
                ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor),
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)
            ]

    @staticmethod
    def _resolve_slices(data_shape, starts, ends, axes, steps):
        ndim = len(data_shape)
        if not (len(starts) == len(ends) == len(axes) == len(steps)):
            raise ValueError("Slice starts, ends, axes, and steps must have the same length")

        normalized = [(0, int(dim), 1) for dim in data_shape]
        seen_axes = set()
        for start, end, requested_axis, step in zip(starts, ends, axes, steps):
            axis = int(requested_axis)
            axis = axis + ndim if axis < 0 else axis
            if axis < 0 or axis >= ndim:
                raise ValueError(f"Slice axis {requested_axis} is out of bounds for rank {ndim}")
            if axis in seen_axes:
                raise ValueError(f"Slice axis {requested_axis} appears more than once")
            seen_axes.add(axis)
            step = int(step)
            if step == 0:
                raise ValueError("Slice step cannot be zero")
            dim_len = int(data_shape[axis])
            if dim_len == 0:
                normalized[axis] = (0, 0, step)
                continue
            start = int(start)
            end = int(end)
            if start < 0:
                start += dim_len
            if end < 0:
                end += dim_len
            if step > 0:
                start = max(0, min(start, dim_len))
                end = max(0, min(end, dim_len))
            else:
                start = max(0, min(start, dim_len - 1))
                end = max(-1, min(end, dim_len - 1))
            normalized[axis] = (start, end, step)

        out_shape = []
        for start, end, step in normalized:
            if step > 0:
                length = max(0, (end - start + step - 1) // step)
            else:
                length = max(0, (end - start + step + 1) // step)
            out_shape.append(length)
        out_shape = tuple(out_shape)
        return normalized, out_shape

    def forward(self, data: Tensor, starts: Tensor, ends: Tensor, axes: Tensor = None, steps: Tensor = None) -> dict:
        _starts = starts.data.flatten().tolist()
        _ends = ends.data.flatten().tolist()
        _axes = axes.data.flatten().tolist() if axes is not None else list(range(len(_starts)))
        _steps = steps.data.flatten().tolist() if steps is not None else [1] * len(_starts)

        normalized, out_shape = self._resolve_slices(data.size, _starts, _ends, _axes, _steps)
        ndim = len(data.size)
        full_starts = [item[0] for item in normalized]
        full_steps = [item[2] for item in normalized]

        if self.lib is not None and data.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            input_c = self._borrow_ctensor(data.data, data.dtype)
            out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype)
            c_starts = (ctypes.c_int * ndim)(*full_starts)
            c_steps = (ctypes.c_int * ndim)(*full_steps)
            self.lib.slice_forward(input_c, output_c, c_starts, c_steps)
        else:
            slices = []
            for start, end, step in normalized:
                py_end = None if step < 0 and end == -1 else end
                slices.append(slice(start, py_end, step))
            out_data = np.asarray(data.data)[tuple(slices)]
            out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))

        out_tensor = Tensor(*out_shape, dtype=self.dtype, data=out_data)
        values = {"tensor": out_tensor, "parameters": None, "graph": None}
        return values

    def forward_(self, data: Tensor_, starts: Tensor_, ends: Tensor_, axes: Tensor_ = None, steps: Tensor_ = None) -> dict:
        if (
            hasattr(starts, "data") and starts.data is not None
            and hasattr(ends, "data") and ends.data is not None
            and (axes is None or (hasattr(axes, "data") and axes.data is not None))
            and (steps is None or (hasattr(steps, "data") and steps.data is not None))
        ):
            _starts = starts.data.astype(np.int64).flatten().tolist()
            _ends = ends.data.astype(np.int64).flatten().tolist()
            _axes = axes.data.astype(np.int64).flatten().tolist() if axes is not None else list(range(len(_starts)))
            _steps = steps.data.astype(np.int64).flatten().tolist() if steps is not None else [1] * len(_starts)
            _, out_shape = self._resolve_slices(data.size, _starts, _ends, _axes, _steps)
            output_tensor = Tensor_(*out_shape, dtype=self.dtype)
        else:
            output_tensor = Tensor_(*data.size, dtype=self.dtype)
        values = {"tensor": output_tensor, "parameters": None, "graph": None}
        self.parameters = {"values": values}
        return values


_CAST_ROUND_MODES = {"up": 0, "down": 1, "nearest": 2}


class Cast(Ops):
    def __init__(self, inputs, outputs, dtype, saturate=1, round_mode="up", version="17"):
        super(Cast, self).__init__(inputs, outputs)
        rm = "up" if round_mode is None else str(round_mode)
        if rm not in _CAST_ROUND_MODES:
            raise ValueError(f"Unsupported Cast round_mode {round_mode!r}; expected 'up', 'down', or 'nearest'")
        self.dtype = dtype
        self.saturate = 1 if saturate is None else int(bool(saturate))
        self.round_mode = rm
        self.round_code = _CAST_ROUND_MODES[rm]
        self.version = version
        self._has_options_c = False
        if self.lib:
            self.lib.cast_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]
            if hasattr(self.lib, "cast_with_options_forward"):
                self.lib.cast_with_options_forward.argtypes = [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_int
                ]
                self._has_options_c = True

    def forward(self, input: Tensor) -> dict:
        if self.lib is not None and input.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            input_c = self._borrow_ctensor(input.data, input.dtype)
            out_data, output_c = self._alloc_output_ctensor(input.size, self.dtype)
            if self._has_options_c and (self.saturate != 1 or self.round_mode != "up"):
                self.lib.cast_with_options_forward(
                    input_c, output_c, ctypes.c_int(self.saturate), ctypes.c_int(self.round_code)
                )
            else:
                self.lib.cast_forward(input_c, output_c)
            return {"tensor": Tensor(*input.size, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}
        np_dtype = nn.DTYPE_TO_NUMPY.get(self.dtype)
        if np_dtype is None:
            raise ValueError(f"Cast target dtype {self.dtype!r} is not supported")
        if self.dtype == "string":
            src = nn.storage_to_onnx_array(input.data, input.dtype)
            out_data = np.asarray(src).astype(np.str_)
            return {"tensor": Tensor(*out_data.shape, dtype="string", data=out_data), "parameters": None, "graph": None}
        out_data = _cast_numeric_to_dtype(_tensor_data_as_numeric(input), self.dtype)
        return {"tensor": Tensor(*out_data.shape, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}

    def forward_(self, input: Tensor_) -> dict:
        output_tensor = Tensor_(*input.size, dtype=self.dtype)
        return {"tensor": output_tensor, "parameters": None, "graph": None}


class CastLike(Ops):
    def __init__(self, inputs, outputs, dtype=None, saturate=1, round_mode="up", version="17"):
        super(CastLike, self).__init__(inputs, outputs)
        rm = "up" if round_mode is None else str(round_mode)
        if rm not in _CAST_ROUND_MODES:
            raise ValueError(f"Unsupported CastLike round_mode {round_mode!r}; expected 'up', 'down', or 'nearest'")
        self.dtype = dtype
        self.saturate = 1 if saturate is None else int(bool(saturate))
        self.round_mode = rm
        self.round_code = _CAST_ROUND_MODES[rm]
        self.version = version
        self._has_options_c = False
        if self.lib:
            self.lib.cast_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]
            if hasattr(self.lib, "cast_with_options_forward"):
                self.lib.cast_with_options_forward.argtypes = [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_int
                ]
                self._has_options_c = True

    def forward(self, input: Tensor, target_type: Tensor) -> dict:
        out_dtype = self.dtype or target_type.dtype
        if self.lib is not None and input.dtype in nn.DTYPE_MAP and out_dtype in nn.DTYPE_MAP:
            input_c = self._borrow_ctensor(input.data, input.dtype)
            out_data, output_c = self._alloc_output_ctensor(input.size, out_dtype)
            if self._has_options_c and (self.saturate != 1 or self.round_mode != "up"):
                self.lib.cast_with_options_forward(
                    input_c, output_c, ctypes.c_int(self.saturate), ctypes.c_int(self.round_code)
                )
            else:
                self.lib.cast_forward(input_c, output_c)
            return {"tensor": Tensor(*input.size, dtype=out_dtype, data=out_data), "parameters": None, "graph": None}
        np_dtype = nn.DTYPE_TO_NUMPY.get(out_dtype)
        if np_dtype is None:
            raise ValueError(f"CastLike target dtype {out_dtype!r} is not supported")
        if out_dtype == "string":
            src = nn.storage_to_onnx_array(input.data, input.dtype)
            out_data = np.asarray(src).astype(np.str_)
            return {"tensor": Tensor(*input.size, dtype="string", data=out_data), "parameters": None, "graph": None}
        out_data = _cast_numeric_to_dtype(_tensor_data_as_numeric(input), out_dtype)
        return {"tensor": Tensor(*input.size, dtype=out_dtype, data=out_data), "parameters": None, "graph": None}

    def forward_(self, input: Tensor_, target_type: Tensor_) -> dict:
        out_dtype = self.dtype or target_type.dtype
        return {"tensor": Tensor_(*input.size, dtype=out_dtype), "parameters": None, "graph": None}


def _bitcast_itemsize(dtype):
    if dtype in {"int2", "uint2", "int4", "uint4"}:
        return None
    np_dtype = nn.DTYPE_TO_NUMPY.get(dtype)
    return None if np_dtype is None else np.dtype(np_dtype).itemsize


class BitCast(Ops):
    def __init__(self, inputs, outputs, dtype, version="26"):
        super(BitCast, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.bitcast_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]

    def _validate_dtypes(self, input_dtype):
        in_size = _bitcast_itemsize(input_dtype)
        out_size = _bitcast_itemsize(self.dtype)
        if in_size is None:
            raise ValueError(f"BitCast input dtype {input_dtype!r} is not supported")
        if out_size is None:
            raise ValueError(f"BitCast target dtype {self.dtype!r} is not supported")
        if in_size != out_size:
            raise ValueError(
                f"BitCast requires equal bit-width, got {input_dtype} ({in_size * 8} bits) "
                f"and {self.dtype} ({out_size * 8} bits)"
            )

    def forward(self, input: Tensor) -> dict:
        self._validate_dtypes(input.dtype)
        in_np_dtype = nn.DTYPE_TO_NUMPY[input.dtype]
        out_np_dtype = nn.DTYPE_TO_NUMPY[self.dtype]

        if self.lib is not None and input.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            input_data = np.ascontiguousarray(np.asarray(input.data, dtype=in_np_dtype))
            input_c = self._borrow_ctensor(input_data, input.dtype)
            out_data, output_c = self._alloc_output_ctensor(input.size, self.dtype)
            self.lib.bitcast_forward(input_c, output_c)
        else:
            source = np.ascontiguousarray(np.asarray(input.data, dtype=in_np_dtype))
            out_data = source.view(out_np_dtype).reshape(input.size).copy()

        return {"tensor": Tensor(*input.size, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}

    def forward_(self, input: Tensor_) -> dict:
        self._validate_dtypes(input.dtype)
        return {"tensor": Tensor_(*input.size, dtype=self.dtype), "parameters": None, "graph": None}


class Sum(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super(Sum, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.sum_forward.argtypes = [
                ctypes.POINTER(ctypes.POINTER(CTensor)), ctypes.c_int, ctypes.POINTER(CTensor)
            ]

    def forward(self, *inputs: Tensor) -> dict:
        if not inputs:
            raise ValueError("Sum requires at least one input")
        arrays = np.broadcast_arrays(*(x.data for x in inputs))
        if self.lib is not None and self.dtype in nn.DTYPE_MAP and all(x.dtype in nn.DTYPE_MAP for x in inputs):
            input_ctensors = [self._borrow_ctensor(arr, x.dtype) for x, arr in zip(inputs, arrays)]
            input_array = (ctypes.POINTER(CTensor) * len(input_ctensors))(*input_ctensors)
            out_data, output_c = self._alloc_output_ctensor(arrays[0].shape, self.dtype)
            self.lib.sum_forward(input_array, len(input_ctensors), output_c)
        else:
            out_data = np.zeros(arrays[0].shape, dtype=np.result_type(*(arr.dtype for arr in arrays)))
            for arr in arrays:
                out_data = out_data + arr
            out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))
        return {"tensor": Tensor(*out_data.shape, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}

    def forward_(self, *inputs: Tensor_) -> dict:
        if not inputs:
            raise ValueError("Sum requires at least one input")
        out_shape = np.broadcast_shapes(*(x.size for x in inputs))
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype), "parameters": None, "graph": None}
