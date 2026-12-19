from .common import *

class Shape(Ops):
    def __init__(self, inputs, outputs, start=0, end=None, dtype="int64", version="17"):
        super(Shape, self).__init__(inputs, outputs)
        self.start = start
        self.end = end
        self.dtype = "int64"
        self.version = version

    def forward(self, input: Tensor) -> dict:
        dims = list(input.size)
        end = len(dims) if self.end is None else self.end
        sliced_dims = dims[self.start : end]

        out_data = np.array(sliced_dims, dtype=np.int64)
        out_tensor = Tensor(len(sliced_dims), dtype="int64", data=out_data)

        return {"tensor": out_tensor, "parameters": None, "graph": None}

    def forward_(self, input: Tensor_) -> dict:
        dims = list(input.size)
        end = len(dims) if self.end is None else self.end
        out_len = len(dims[self.start : end])
        return {"tensor": Tensor_(out_len, dtype="int64"), "parameters": None, "graph": None}


class Constant(Ops):
    def __init__(self, inputs, outputs, value=None, dtype="float32", version="17"):
        super(Constant, self).__init__(inputs, outputs)
        self.value = value
        self.dtype = dtype
        self.version = version
        self._cached_static_tensor = None
        self._cached_value_ref = None
        self._cached_dtype = None

    def _normalized_storage(self):
        if isinstance(self.value, Tensor):
            arr = nn.normalize_onnx_array_to_storage(self.value.data, self.dtype)
            return arr, tuple(self.value.size)
        arr = nn.normalize_onnx_array_to_storage(self.value, self.dtype)
        return arr, arr.shape

    def _value_array(self):
        arr, val_shape = self._normalized_storage()
        return arr.copy(), val_shape

    def static_tensor(self) -> Tensor:
        if (
            self._cached_static_tensor is None
            or self._cached_value_ref is not self.value
            or self._cached_dtype != self.dtype
        ):
            arr, val_shape = self._normalized_storage()
            frozen = arr.copy()
            frozen.flags.writeable = False
            self._cached_static_tensor = Tensor(*val_shape, dtype=self.dtype, data=frozen)
            self._cached_value_ref = self.value
            self._cached_dtype = self.dtype
        return self._cached_static_tensor

    def forward(self) -> dict:
        out_data, val_shape = self._value_array()
        return {"tensor": Tensor(*val_shape, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}

    def forward_(self) -> dict:
        out_data, val_shape = self._value_array()
        return {"tensor": Tensor(*val_shape, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}


class ConstantOfShape(Ops):
    def __init__(self, inputs, outputs, value=None, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.value_tensor = None
        if value is not None:
             value_array = nn.normalize_onnx_array_to_storage(value, dtype)
             self.value_tensor = Tensor(*value_array.shape, dtype=dtype, data=value_array)
        else:
             self.value_tensor = Tensor(dtype="float32", data=np.array(0.0, dtype=np.float32))

        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.constant_of_shape_forward.argtypes = [ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor)]

    def forward(self, shape_tensor):
        target_shape = tuple(shape_tensor.data.astype(np.int64).flatten().tolist())
        value_data = np.asarray(self.value_tensor.data)
        if value_data.size != 1:
            raise ValueError("ConstantOfShape expects a single-element value tensor")
        if self.lib is not None and self.dtype in nn.DTYPE_MAP and self.value_tensor.dtype in nn.DTYPE_MAP:
            out_data, output_c = self._alloc_output_ctensor(target_shape, self.dtype)
            value_c = self._borrow_ctensor(value_data, self.value_tensor.dtype)
            self.lib.constant_of_shape_forward(output_c, value_c)
        else:
            fill_value = value_data.reshape(-1)[0] if value_data.shape else value_data.item()
            out_dtype = nn.DTYPE_TO_NUMPY.get(self.dtype, value_data.dtype)
            out_data = np.full(target_shape, fill_value, dtype=out_dtype)
        return {"tensor": Tensor(*target_shape, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, shape_tensor):
        if hasattr(shape_tensor, "data") and shape_tensor.data is not None:
            target_shape = tuple(shape_tensor.data.astype(np.int64).flatten().tolist())
            return {"tensor": Tensor_(*target_shape, dtype=self.dtype), "parameters": None}
        return {"tensor": Tensor_(1, dtype=self.dtype), "parameters": None}


class Range(Ops):
    def __init__(self, inputs, outputs, dtype, stash_type=None, version="17"):
        super().__init__(inputs, outputs)
        if stash_type is not None and int(stash_type) not in {1, 11}:
            raise ValueError(
                f"Unsupported stash_type {stash_type} for Range; expected FLOAT (1) or DOUBLE (11)"
            )
        self.dtype = dtype
        self.stash_type = None if stash_type is None else int(stash_type)
        self.version = version

    def _compute_sequence_or_length(self, start, limit, delta):
        s = _tensor_data_as_numeric(start).item()
        l = _tensor_data_as_numeric(limit).item()
        d = _tensor_data_as_numeric(delta).item()
        if d == 0:
            raise ValueError("Range delta cannot be zero")
        if self.stash_type is not None and self.dtype in {"float16", "bfloat16"}:
            comp_dt = np.float32 if self.stash_type == 1 else np.float64
            seq = np.arange(np.asarray(s, dtype=comp_dt).item(), float(l), float(d), dtype=comp_dt)
            return seq, int(seq.size)
        length = max(int(np.ceil((l - s) / d)), 0)
        return None, length

    def forward(self, start, limit, delta):
        seq, length = self._compute_sequence_or_length(start, limit, delta)
        out_shape = (length,)
        if self.lib is None or self.dtype not in nn.DTYPE_MAP:
            if seq is None:
                s = _tensor_data_as_numeric(start).item()
                l = _tensor_data_as_numeric(limit).item()
                d = _tensor_data_as_numeric(delta).item()
                seq = np.arange(s, l, d)
            out_data = _cast_numeric_to_dtype(seq, self.dtype)
            return {"tensor": Tensor(*out_data.shape, dtype=self.dtype, data=out_data), "parameters": None}
        start_c = self._borrow_ctensor(start.data, start.dtype)
        limit_c = self._borrow_ctensor(limit.data, limit.dtype)
        delta_c = self._borrow_ctensor(delta.data, delta.dtype)
        out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype)
        if self.stash_type is not None and hasattr(self.lib, "range_stash_forward"):
            self.lib.range_stash_forward(start_c, limit_c, delta_c, output_c, ctypes.c_int(self.stash_type))
        else:
            self.lib.range_forward(start_c, limit_c, delta_c, output_c)
        return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, start, limit, delta):
        if all(hasattr(t, "data") and t.data is not None for t in (start, limit, delta)):
            _, length = self._compute_sequence_or_length(start, limit, delta)
            return {"tensor": Tensor_(length, dtype=self.dtype), "parameters": None}
        return {"tensor": Tensor_(1, dtype=self.dtype), "parameters": None}


class Tile(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.tile_forward.argtypes = [ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor)]

    def forward(self, input, repeats):
        rep = repeats.data.astype(np.int64).flatten()
        in_shape = np.array(input.size)
        if len(rep) != len(in_shape):
            raise ValueError(f"Tile: repeats dim {len(rep)} != input dim {len(in_shape)}")

        out_shape = tuple((in_shape * rep).tolist())
        if self.lib is not None and input.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            input_c = self._borrow_ctensor(input.data, input.dtype)
            out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype)
            self.lib.tile_forward(input_c, output_c)
        else:
            out_data = np.tile(np.asarray(input.data), rep)
            out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))
        return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, input, repeats):
        if hasattr(repeats, "data") and repeats.data is not None:
            rep = repeats.data.astype(np.int64).flatten()
            in_shape = np.array(input.size)
            if len(rep) == len(in_shape):
                out_shape = tuple((in_shape * rep).tolist())
                return {"tensor": Tensor_(*out_shape, dtype=self.dtype), "parameters": None}
        return {"tensor": Tensor_(*input.size, dtype=self.dtype), "parameters": None}


class Pad(Ops):
    def __init__(self, inputs, outputs, mode="constant", dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.mode = mode
        self.dtype = dtype
        self.version = version
        mode_map = {"constant": 0, "reflect": 1, "edge": 2, "wrap": 3}
        if mode not in mode_map:
            raise NotImplementedError(f"Pad mode {mode!r} is not supported")
        self.mode_int = mode_map[mode]
        if self.lib:
            self.lib.pad_forward.argtypes = [
                ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor),
                ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor), ctypes.c_int
            ]

    def _calc_shape(self, data_shape, pads):
        p = np.asarray(pads, dtype=np.int64).flatten()
        ndim = len(data_shape)
        if len(p) != 2 * ndim:
            raise ValueError(f"Pad expects {2 * ndim} pad values for rank {ndim}, got {len(p)}")

        out_shape = []
        for i in range(ndim):
            dim = int(data_shape[i] + p[i] + p[i + ndim])
            if dim < 0:
                raise ValueError(f"Pad produces negative dimension {dim} on axis {i}")
            out_shape.append(dim)
        return tuple(out_shape)

    def forward(self, data, pads, constant_value=None):
        p = pads.data.astype(np.int64).flatten()
        out_shape = self._calc_shape(data.size, p)

        if (
            self.lib is not None
            and data.dtype in nn.DTYPE_MAP
            and pads.dtype in nn.DTYPE_MAP
            and self.dtype in nn.DTYPE_MAP
            and (constant_value is None or constant_value.dtype in nn.DTYPE_MAP)
        ):
            data_c = self._borrow_ctensor(data.data, data.dtype)
            pads_c = self._borrow_ctensor(p, "int64")
            out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype, zero_init=True)
            const_c = (
                self._borrow_ctensor(constant_value.data, constant_value.dtype)
                if constant_value is not None else ctypes.POINTER(nn.CTensor)()
            )
            self.lib.pad_forward(data_c, output_c, pads_c, const_c, ctypes.c_int(self.mode_int))
            return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

        in_data = np.asarray(data.data)
        ndim = in_data.ndim
        begins = p[:ndim]
        ends = p[ndim:]

        slices = []
        positive_pads = []
        for axis, (begin, end) in enumerate(zip(begins, ends)):
            crop_start = int(max(-begin, 0))
            crop_end = in_data.shape[axis] - int(max(-end, 0))
            slices.append(slice(crop_start, crop_end))
            positive_pads.append((int(max(begin, 0)), int(max(end, 0))))

        cropped = in_data[tuple(slices)]
        if self.mode == "constant":
            if constant_value is None:
                if self.dtype == "string":
                    pad_value = ""
                elif self.dtype == "bool":
                    pad_value = False
                else:
                    pad_value = 0
            else:
                pad_array = np.asarray(constant_value.data)
                pad_value = pad_array.reshape(-1)[0] if pad_array.shape else pad_array.item()
            out_data = np.pad(cropped, positive_pads, mode="constant", constant_values=pad_value)
        else:
            out_data = np.pad(cropped, positive_pads, mode=self.mode)

        out_dtype = nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype)
        out_data = np.asarray(out_data, dtype=out_dtype)
        if tuple(out_data.shape) != out_shape:
            out_data = out_data.reshape(out_shape)
        return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, data, pads, constant_value=None):
        if hasattr(pads, "data") and pads.data is not None:
            out_shape = self._calc_shape(data.size, pads.data)
        else:
            out_shape = data.size
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype), "parameters": None}


class CenterCropPad(Ops):
    def __init__(self, inputs, outputs, axes=None, dtype="float32", version="18"):
        super().__init__(inputs, outputs)
        self.axes = None if axes is None else list(axes)
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.center_crop_pad_forward.argtypes = [ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor)]

    def _calc_shape(self, data_shape, shape_values):
        rank = len(data_shape)
        target_values = [int(v) for v in np.asarray(shape_values, dtype=np.int64).flatten().tolist()]
        if self.axes is None:
            axes = list(range(rank))
            if len(target_values) != rank:
                raise ValueError(f"CenterCropPad expects {rank} target dimensions, got {len(target_values)}")
        else:
            if len(target_values) != len(self.axes):
                raise ValueError(
                    f"CenterCropPad expects one target dimension per axis, got {len(target_values)} and {len(self.axes)}"
                )
            axes = []
            for axis in self.axes:
                normalized = axis + rank if axis < 0 else axis
                if normalized < 0 or normalized >= rank:
                    raise ValueError(f"CenterCropPad axis {axis} is out of bounds for rank {rank}")
                if normalized in axes:
                    raise ValueError(f"CenterCropPad axis {axis} appears more than once")
                axes.append(normalized)

        out_shape = list(data_shape)
        for axis, target_dim in zip(axes, target_values):
            if target_dim < 0:
                raise ValueError(f"CenterCropPad target dimension must be non-negative, got {target_dim}")
            out_shape[axis] = target_dim
        return tuple(out_shape)

    def _numpy_center_crop_pad(self, data, out_shape):
        source = np.asarray(data.data)
        if self.dtype == "string":
            output = np.full(out_shape, "", dtype=object)
        else:
            out_dtype = nn.DTYPE_TO_NUMPY.get(self.dtype, source.dtype)
            output = np.zeros(out_shape, dtype=out_dtype)
        if 0 in out_shape or 0 in source.shape:
            return np.asarray(output, dtype=np.str_) if self.dtype == "string" else output

        src_slices = []
        dst_slices = []
        for input_dim, output_dim in zip(source.shape, out_shape):
            if input_dim >= output_dim:
                crop_start = (input_dim - output_dim) // 2
                src_slices.append(slice(crop_start, crop_start + output_dim))
                dst_slices.append(slice(0, output_dim))
            else:
                pad_before = (output_dim - input_dim) // 2
                src_slices.append(slice(0, input_dim))
                dst_slices.append(slice(pad_before, pad_before + input_dim))
        output[tuple(dst_slices)] = source[tuple(src_slices)]
        return np.asarray(output, dtype=np.str_) if self.dtype == "string" else output

    def forward(self, data, shape):
        out_shape = self._calc_shape(data.size, shape.data)
        if self.lib is not None and data.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            data_c = self._numpy_to_ctensor(np.ascontiguousarray(data.data), data.dtype)
            output_shape_c = (ctypes.c_int * len(out_shape))(*out_shape)
            output_c = self.lib.create_tensor(output_shape_c, len(out_shape), nn.DTYPE_MAP[self.dtype])
            self.lib.center_crop_pad_forward(data_c, output_c)
            out_data = self._ctensor_to_numpy(output_c, self.dtype)
            self.lib.free_tensor(data_c)
            self.lib.free_tensor(output_c)
        else:
            out_data = self._numpy_center_crop_pad(data, out_shape)
        return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}

    def forward_(self, data, shape):
        if hasattr(shape, "data") and shape.data is not None:
            out_shape = self._calc_shape(data.size, shape.data)
        else:
            out_shape = data.size
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype), "parameters": None, "graph": None}


class Split(Ops):
    def __init__(self, inputs, outputs, axis=0, split=None, num_outputs=None, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.axis = axis
        self.split_attr = None if split is None else [int(v) for v in split]
        self.num_outputs = None if num_outputs is None else int(num_outputs)
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.slice_forward.argtypes = [
                ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor),
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)
            ]

    def _resolve_split_sizes(self, dim_len, split_tensor=None):
        if split_tensor is not None and hasattr(split_tensor, "data") and split_tensor.data is not None:
            return split_tensor.data.astype(np.int64).flatten().tolist()
        if self.split_attr is not None:
            return list(self.split_attr)
        n_out = self.num_outputs if self.num_outputs is not None else len(self.outputs)
        if n_out <= 0:
            raise ValueError("Split num_outputs must be positive")
        if int(self.version) >= 18:
            chunk = (dim_len + n_out - 1) // n_out
            sizes = [chunk] * (n_out - 1)
            last = dim_len - chunk * (n_out - 1)
            sizes.append(last)
            return sizes
        div, remainder = divmod(dim_len, n_out)
        return [div + (1 if idx < remainder else 0) for idx in range(n_out)]

    def forward(self, input, split=None):
        axis = self.axis if self.axis >= 0 else self.axis + len(input.size)
        if axis < 0 or axis >= len(input.size):
            raise ValueError(f"Split axis {self.axis} is out of bounds for rank {len(input.size)}")
        dim_len = input.size[axis]
        split_sizes = self._resolve_split_sizes(dim_len, split)

        if any(size < 0 for size in split_sizes) or sum(split_sizes) != dim_len:
            raise ValueError(f"Split sizes {split_sizes} do not sum to axis dimension {dim_len}")

        if self.lib is not None and input.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            input_c = self._numpy_to_ctensor(np.ascontiguousarray(input.data), input.dtype)
            starts = [0] * len(input.size)
            steps = [1] * len(input.size)
            result_tensors = []
            offset = 0
            for size in split_sizes:
                out_shape = list(input.size)
                out_shape[axis] = int(size)
                starts[axis] = offset
                output_shape_c = (ctypes.c_int * len(out_shape))(*out_shape)
                output_c = self.lib.create_tensor(output_shape_c, len(out_shape), nn.DTYPE_MAP[self.dtype])
                starts_c = (ctypes.c_int * len(starts))(*starts)
                steps_c = (ctypes.c_int * len(steps))(*steps)
                self.lib.slice_forward(input_c, output_c, starts_c, steps_c)
                out_data = self._ctensor_to_numpy(output_c, self.dtype)
                result_tensors.append(Tensor(*out_shape, dtype=self.dtype, data=out_data))
                self.lib.free_tensor(output_c)
                offset += int(size)
            self.lib.free_tensor(input_c)
        else:
            split_points = np.cumsum(split_sizes)[:-1]
            arrays = np.split(np.asarray(input.data), split_points, axis=axis)
            result_tensors = [
                Tensor(*array.shape, dtype=self.dtype, data=np.asarray(array, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, array.dtype)))
                for array in arrays
            ]
        return {"tensor": result_tensors, "parameters": None}

    def forward_(self, input, split=None):
        num_outputs = len(self.outputs)
        axis = self.axis if self.axis >= 0 else self.axis + len(input.size)
        if axis < 0 or axis >= len(input.size):
            out_shapes = [input.size] * num_outputs
        elif split is not None and (not hasattr(split, "data") or split.data is None):
            out_shapes = [tuple(input.size)] * num_outputs
        else:
            split_sizes = self._resolve_split_sizes(input.size[axis], split)
            out_shapes = []
            for size in split_sizes[:num_outputs]:
                out_shape = list(input.size)
                out_shape[axis] = int(size)
                out_shapes.append(tuple(out_shape))
            while len(out_shapes) < num_outputs:
                out_shapes.append(tuple(input.size))

        return {"tensor": [Tensor_(*shape, dtype=self.dtype) for shape in out_shapes], "parameters": None}
