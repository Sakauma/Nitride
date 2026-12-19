from .common import *

class Gather(Ops):
    def __init__(self, inputs, outputs, axis=0, dtype="float32", version="17"):
        super(Gather, self).__init__(inputs, outputs)
        self.axis = axis
        self.dtype = dtype
        self.version = version

        if self.lib:
            self.lib.gather_forward.argtypes = [
                ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor),
                ctypes.POINTER(nn.CTensor), ctypes.c_int
            ]

    def forward(self, data: Tensor, indices: Tensor) -> dict:
        axis = self.axis if self.axis >= 0 else self.axis + len(data.size)
        out_shape = data.size[:axis] + indices.size + data.size[axis+1:]

        if self.lib is not None and data.dtype in nn.DTYPE_MAP and indices.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            data_c = self._borrow_ctensor(data.data, data.dtype)
            indices_c = self._borrow_ctensor(indices.data, indices.dtype)
            out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype, zero_init=(data.data.size == 0))
            self.lib.gather_forward(data_c, indices_c, output_c, ctypes.c_int(axis))
        else:
            out_data = np.take(np.asarray(data.data), np.asarray(indices.data, dtype=np.int64), axis=axis)
            out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))

        return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}

    def forward_(self, data: Tensor_, indices: Tensor_) -> dict:
        try:
            axis = self.axis if self.axis >= 0 else self.axis + len(data.size)
            d_size = list(data.size) if isinstance(data.size, tuple) else data.size
            i_size = list(indices.size) if isinstance(indices.size, tuple) else indices.size
            if axis >= len(d_size): axis = len(d_size) - 1
            out_shape = tuple(d_size[:axis] + i_size + d_size[axis+1:])
        except:
            out_shape = data.size

        return {"tensor": Tensor_(*out_shape, dtype=self.dtype), "parameters": None, "graph": None}


class ScatterND(Ops):
    def __init__(self, inputs, outputs, reduction="none", dtype="float32", version="18"):
        super().__init__(inputs, outputs)
        reduction_codes = {"none": 0, "add": 1, "mul": 2, "max": 3, "min": 4}
        if reduction not in reduction_codes:
            raise ValueError(
                f"ScatterND reduction {reduction!r} is unsupported; "
                "supported reductions are 'none', 'add', 'mul', 'max', and 'min'"
            )
        if reduction in {"max", "min"} and int(version) < 18:
            raise ValueError(f"ScatterND reduction {reduction!r} requires ONNX opset 18 or newer")
        self.reduction_str = reduction
        self.reduction = reduction_codes[reduction]
        self.dtype = dtype
        self.version = str(version)

    def forward(self, data, indices, updates):
        out_dtype = self.dtype or data.dtype
        if (
            self.lib is not None
            and out_dtype in nn.DTYPE_MAP
            and indices.dtype in nn.DTYPE_MAP
            and updates.dtype in nn.DTYPE_MAP
        ):
            out_tensor = Tensor(*data.size, dtype=out_dtype, data=np.array(data.data, copy=True))
            d_c = self._numpy_to_ctensor(out_tensor.data, out_dtype)
            i_c = self._numpy_to_ctensor(indices.data, indices.dtype)
            u_c = self._numpy_to_ctensor(updates.data, updates.dtype)
            self.lib.scatter_nd_forward(d_c, i_c, u_c, ctypes.c_int(self.reduction))
            out_tensor.data = self._ctensor_to_numpy(d_c, out_dtype)
            self.lib.free_tensor(d_c)
            self.lib.free_tensor(i_c)
            self.lib.free_tensor(u_c)
            return {"tensor": out_tensor, "parameters": None}

        from onnx.reference.ops.op_scatternd import ScatterND as _RefScatterND

        y_ref = _RefScatterND._run(
            None,
            nn.storage_to_onnx_array(data.data, data.dtype),
            np.asarray(indices.data, dtype=np.int64),
            nn.storage_to_onnx_array(updates.data, updates.dtype),
            reduction=self.reduction_str,
        )[0]
        return {
            "tensor": Tensor(*data.size, dtype=out_dtype, data=nn.normalize_onnx_array_to_storage(y_ref, out_dtype)),
            "parameters": None,
        }

    def forward_(self, data, indices, updates):
        return {"tensor": Tensor_(*data.size, dtype=self.dtype), "parameters": None}


class TensorScatter(Ops):
    def __init__(self, inputs, outputs, axis=-2, mode="linear", dtype="float32", version="24"):
        super().__init__(inputs, outputs)
        if mode not in {"linear", "circular"}:
            raise ValueError(f"TensorScatter mode must be 'linear' or 'circular', got {mode!r}")
        self.axis = axis
        self.mode = mode
        self.mode_code = 1 if mode == "circular" else 0
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.tensor_scatter_forward.argtypes = [
                ctypes.POINTER(nn.CTensor),
                ctypes.POINTER(nn.CTensor),
                ctypes.POINTER(nn.CTensor),
                ctypes.POINTER(nn.CTensor),
                ctypes.c_int,
                ctypes.c_int,
            ]

    def _normalize_and_validate(self, cache_shape, update_shape):
        cache_shape = tuple(int(dim) for dim in cache_shape)
        update_shape = tuple(int(dim) for dim in update_shape)
        rank = len(cache_shape)
        if rank == 0 or len(update_shape) != rank:
            raise ValueError(f"TensorScatter expects cache/update tensors with the same rank, got {cache_shape} and {update_shape}")
        axis = self.axis + rank if self.axis < 0 else self.axis
        if axis < 0 or axis >= rank:
            raise ValueError(f"TensorScatter axis {self.axis} is out of bounds for rank {rank}")
        if axis == 0:
            raise ValueError("TensorScatter axis cannot be the batch dimension 0")
        for dim, (cache_dim, update_dim) in enumerate(zip(cache_shape, update_shape)):
            if dim == axis:
                if cache_dim < update_dim:
                    raise ValueError(f"TensorScatter update sequence length {update_dim} exceeds cache length {cache_dim}")
            elif cache_dim != update_dim:
                raise ValueError(
                    f"TensorScatter cache/update shapes differ outside axis {axis}: {cache_shape} vs {update_shape}"
                )
        return axis

    def _prepare_write_indices(self, write_indices, batch_size, sequence_length, max_sequence_length):
        if write_indices is None:
            values = np.zeros((batch_size,), dtype=np.int64)
        else:
            values = np.asarray(write_indices.data, dtype=np.int64).reshape(-1)
            if values.size != batch_size:
                raise ValueError(f"TensorScatter write_indices must have shape ({batch_size},), got {write_indices.size}")
        if self.mode == "linear":
            for item in values:
                if item < 0 or item + sequence_length > max_sequence_length:
                    raise ValueError(
                        f"TensorScatter linear mode write index {int(item)} with sequence length {sequence_length} "
                        f"exceeds cache length {max_sequence_length}"
                    )
        return values

    def _numpy_tensor_scatter(self, past_cache, update, write_indices):
        axis = self._normalize_and_validate(past_cache.size, update.size)
        output = np.array(past_cache.data, dtype=object if self.dtype == "string" else past_cache.data.dtype, copy=True)
        update_data = np.asarray(update.data, dtype=object if self.dtype == "string" else update.data.dtype)
        starts = self._prepare_write_indices(write_indices, past_cache.size[0], update.size[axis], past_cache.size[axis])

        for update_coords in np.ndindex(update.size):
            target_coords = list(update_coords)
            target_seq = int(starts[update_coords[0]]) + update_coords[axis]
            if self.mode == "circular":
                target_seq %= past_cache.size[axis]
            target_coords[axis] = target_seq
            output[tuple(target_coords)] = update_data[update_coords]
        return output

    def forward(self, past_cache, update, write_indices=None):
        axis = self._normalize_and_validate(past_cache.size, update.size)
        self._prepare_write_indices(write_indices, past_cache.size[0], update.size[axis], past_cache.size[axis])

        if (
            self.lib is not None
            and past_cache.dtype in nn.DTYPE_MAP
            and update.dtype in nn.DTYPE_MAP
            and self.dtype in nn.DTYPE_MAP
            and (write_indices is None or write_indices.dtype in nn.DTYPE_MAP)
        ):
            cache_c = self._numpy_to_ctensor(np.ascontiguousarray(past_cache.data), past_cache.dtype)
            update_c = self._numpy_to_ctensor(np.ascontiguousarray(update.data), update.dtype)
            if write_indices is None:
                indices_c = None
            else:
                indices_c = self._numpy_to_ctensor(np.ascontiguousarray(write_indices.data), write_indices.dtype)
            output_shape_c = (ctypes.c_int * len(past_cache.size))(*past_cache.size)
            output_c = self.lib.create_tensor(output_shape_c, len(past_cache.size), nn.DTYPE_MAP[self.dtype])

            self.lib.tensor_scatter_forward(
                cache_c,
                update_c,
                indices_c,
                output_c,
                ctypes.c_int(axis),
                ctypes.c_int(self.mode_code),
            )
            out_data = self._ctensor_to_numpy(output_c, self.dtype)
            self.lib.free_tensor(cache_c)
            self.lib.free_tensor(update_c)
            if indices_c is not None:
                self.lib.free_tensor(indices_c)
            self.lib.free_tensor(output_c)
        else:
            out_data = self._numpy_tensor_scatter(past_cache, update, write_indices)
            out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))
        return {"tensor": Tensor(*past_cache.size, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}

    def forward_(self, past_cache, update, write_indices=None):
        self._normalize_and_validate(past_cache.size, update.size)
        return {"tensor": Tensor_(*past_cache.size, dtype=self.dtype), "parameters": None, "graph": None}


class GatherND(Ops):
    def __init__(self, inputs, outputs, batch_dims=0, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.batch_dims = batch_dims
        self.dtype = dtype
        self.version = version

    def forward(self, data, indices):
        idx_shape = list(indices.size)
        data_shape = list(data.size)
        k = idx_shape[-1]
        out_shape = idx_shape[:-1] + data_shape[k + self.batch_dims:]
        out_shape = tuple(out_shape)

        if self.lib is not None and data.dtype in nn.DTYPE_MAP and indices.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            data_c = self._numpy_to_ctensor(np.ascontiguousarray(data.data), data.dtype)
            idx_c = self._numpy_to_ctensor(np.ascontiguousarray(indices.data), indices.dtype)

            output_shape_c = (ctypes.c_int * len(out_shape))(*out_shape)
            output_c = self.lib.create_tensor(output_shape_c, len(out_shape), nn.DTYPE_MAP[self.dtype])

            self.lib.gather_nd_forward(data_c, idx_c, output_c, ctypes.c_int(self.batch_dims))

            out_data = self._ctensor_to_numpy(output_c, self.dtype)
            self.lib.free_tensor(data_c); self.lib.free_tensor(idx_c); self.lib.free_tensor(output_c)
        else:
            data_arr = np.asarray(data.data)
            indices_arr = np.asarray(indices.data, dtype=np.int64)
            out_data = np.empty(out_shape, dtype=data_arr.dtype)
            for prefix in np.ndindex(*idx_shape[:-1]):
                batch_prefix = prefix[:self.batch_dims]
                gather_index = tuple(int(item) for item in indices_arr[prefix])
                out_data[prefix] = data_arr[batch_prefix + gather_index]
            out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))

        return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, data, indices):
        idx_shape = list(indices.size)
        data_shape = list(data.size)
        k = idx_shape[-1]
        out_shape = idx_shape[:-1] + data_shape[k + self.batch_dims:]
        return {"tensor": Tensor_(*tuple(out_shape), dtype=self.dtype), "parameters": None}


class GatherElements(Ops):
    def __init__(self, inputs, outputs, axis=0, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.axis = axis
        self.dtype = dtype
        self.version = version

    def forward(self, data, indices):
        out_shape = indices.size

        axis = self.axis if self.axis >= 0 else self.axis + len(data.size)
        if self.lib is not None and data.dtype in nn.DTYPE_MAP and indices.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            data_c = self._numpy_to_ctensor(np.ascontiguousarray(data.data), data.dtype)
            idx_c = self._numpy_to_ctensor(np.ascontiguousarray(indices.data), indices.dtype)
            output_shape_c = (ctypes.c_int * len(out_shape))(*out_shape)
            output_c = self.lib.create_tensor(output_shape_c, len(out_shape), nn.DTYPE_MAP[self.dtype])

            self.lib.gather_elements_forward(data_c, idx_c, output_c, ctypes.c_int(axis))

            out_data = self._ctensor_to_numpy(output_c, self.dtype)
            self.lib.free_tensor(data_c); self.lib.free_tensor(idx_c); self.lib.free_tensor(output_c)
        else:
            out_data = np.take_along_axis(np.asarray(data.data), np.asarray(indices.data, dtype=np.int64), axis=axis)
            out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))
        return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, data, indices):
        return {"tensor": Tensor_(*indices.size, dtype=self.dtype), "parameters": None}


class NonZero(Ops):
    def __init__(self, inputs, outputs, dtype="int64", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = "int64"
        self.version = version

    def forward(self, input):
        ndim = len(input.size)
        if input.dtype == "string" or self.lib is None or input.dtype not in nn.DTYPE_MAP:
            arr = np.asarray(input.data, dtype=object) != "" if input.dtype == "string" else _tensor_data_as_numeric(input)
            nz = np.asarray(np.nonzero(arr), dtype=np.int64)
            return {"tensor": Tensor(*nz.shape, dtype=self.dtype, data=nz), "parameters": None}

        count = int(np.count_nonzero(_tensor_data_as_numeric(input)))
        out_shape = (ndim, count)
        output_tensor = Tensor(*out_shape, dtype=self.dtype)
        in_c = self._numpy_to_ctensor(input.data, input.dtype)
        out_c = self._numpy_to_ctensor(output_tensor.data, self.dtype)
        self.lib.nonzero_forward(in_c, out_c)
        out_data = self._ctensor_to_numpy(out_c, self.dtype)
        self.lib.free_tensor(in_c); self.lib.free_tensor(out_c)
        output_tensor.data = out_data
        return {"tensor": output_tensor, "parameters": None}

    def forward_(self, input):
        count = int(np.count_nonzero(input.data)) if hasattr(input, "data") and input.data is not None else 1
        return {"tensor": Tensor_(len(input.size), count, dtype=self.dtype), "parameters": None}


class TopK(Ops):
    def __init__(self, inputs, outputs, axis=-1, largest=1, sorted=1, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.axis = axis
        self.largest = largest
        self.sorted = sorted
        self.dtype = dtype
        self.version = version

        if self.lib:
            self.lib.topk_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
            ]

    def forward(self, x, k_tensor):
        K = int(k_tensor.data.item())
        axis = self.axis if self.axis >= 0 else self.axis + len(x.size)
        if axis < 0 or axis >= len(x.size):
            raise ValueError(f"TopK axis {self.axis} is out of bounds for rank {len(x.size)}")
        if K < 0 or K > x.size[axis]:
            raise ValueError(f"TopK K={K} must be in [0, {x.size[axis]}]")

        out_shape = list(x.size)
        out_shape[axis] = K
        out_shape = tuple(out_shape)

        if self.lib is None or x.dtype not in nn.DTYPE_MAP or self.dtype not in nn.DTYPE_MAP:
            data = _tensor_data_as_numeric(x)
            order_data = -data if self.largest else data
            order = np.argsort(order_data, axis=axis, kind="stable")
            top_indices = np.take(order, np.arange(K), axis=axis).astype(np.int64, copy=False)
            top_values = np.take_along_axis(data, top_indices, axis=axis)
            if self.sorted:
                values_data = top_values
                indices_data = top_indices
            else:
                values_data = top_values
                indices_data = top_indices
            values_data = _cast_numeric_to_dtype(values_data, self.dtype)
            return {
                "tensor": [
                    Tensor(*out_shape, dtype=self.dtype, data=values_data),
                    Tensor(*out_shape, dtype="int64", data=indices_data),
                ],
                "parameters": None,
            }

        values_tensor = Tensor(*out_shape, dtype=self.dtype)
        indices_tensor = Tensor(*out_shape, dtype="int64")

        x_c = self._numpy_to_ctensor(x.data, x.dtype)
        v_c = self._numpy_to_ctensor(values_tensor.data, self.dtype)
        i_c = self._numpy_to_ctensor(indices_tensor.data, "int64")

        self.lib.topk_forward(x_c, v_c, i_c, ctypes.c_int(axis), ctypes.c_int(self.largest), ctypes.c_int(self.sorted), ctypes.c_int(K))

        v_data = self._ctensor_to_numpy(v_c, self.dtype)
        i_data = self._ctensor_to_numpy(i_c, "int64")

        values_tensor.data = v_data
        indices_tensor.data = i_data

        self.lib.free_tensor(x_c); self.lib.free_tensor(v_c); self.lib.free_tensor(i_c)

        return {"tensor": [values_tensor, indices_tensor], "parameters": None}

    def forward_(self, x, k_tensor):
        axis = self.axis if self.axis >= 0 else self.axis + len(x.size)
        if axis < 0 or axis >= len(x.size):
            raise ValueError(f"TopK axis {self.axis} is out of bounds for rank {len(x.size)}")
        out_shape = list(x.size)
        if k_tensor is not None and hasattr(k_tensor, "data") and k_tensor.data is not None:
            out_shape[axis] = int(k_tensor.data.item())
        else:
            out_shape[axis] = 1
        out_shape = tuple(out_shape)
        return {"tensor": [Tensor_(*out_shape, dtype=self.dtype), Tensor_(*out_shape, dtype="int64")], "parameters": None}


class CumSum(Ops):
    def __init__(self, inputs, outputs, exclusive=0, reverse=0, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.exclusive = exclusive
        self.reverse = reverse
        self.dtype = dtype
        self.version = version

    def forward(self, x, axis_tensor):
        axis = int(axis_tensor.data.item())
        out_tensor = Tensor(*x.size, dtype=self.dtype)

        x_c = self._numpy_to_ctensor(x.data, self.dtype)
        out_c = self._numpy_to_ctensor(out_tensor.data, self.dtype)

        self.lib.cumsum_forward(x_c, out_c, ctypes.c_int(axis), ctypes.c_int(self.exclusive), ctypes.c_int(self.reverse))

        out_data = self._ctensor_to_numpy(out_c, self.dtype)
        out_tensor.data = out_data
        self.lib.free_tensor(x_c); self.lib.free_tensor(out_c)

        return {"tensor": out_tensor, "parameters": None}

    def forward_(self, x, axis_tensor):
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class CumProd(Ops):
    def __init__(self, inputs, outputs, exclusive=0, reverse=0, dtype="float32", version="26"):
        super().__init__(inputs, outputs)
        self.exclusive = exclusive
        self.reverse = reverse
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.cumprod_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_int, ctypes.c_int
            ]

    def forward(self, x, axis_tensor):
        axis = int(axis_tensor.data.item())
        out_tensor = Tensor(*x.size, dtype=self.dtype)

        x_c = self._numpy_to_ctensor(x.data, self.dtype)
        out_c = self._numpy_to_ctensor(out_tensor.data, self.dtype)

        self.lib.cumprod_forward(x_c, out_c, ctypes.c_int(axis), ctypes.c_int(self.exclusive), ctypes.c_int(self.reverse))

        out_tensor.data = self._ctensor_to_numpy(out_c, self.dtype)
        self.lib.free_tensor(x_c); self.lib.free_tensor(out_c)

        return {"tensor": out_tensor, "parameters": None}

    def forward_(self, x, axis_tensor):
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class OneHot(Ops):
    def __init__(self, inputs, outputs, axis=-1, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.axis = axis
        self.dtype = dtype
        self.version = version

        if self.lib:
            self.lib.one_hot_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int
            ]

    def forward(self, indices, depth_tensor, values):
        depth = int(depth_tensor.data.item())
        if depth < 0:
            raise ValueError(f"OneHot depth must be non-negative, got {depth}")

        out_shape = list(indices.size)
        axis = self.axis if self.axis >= 0 else self.axis + len(out_shape) + 1
        if axis < 0 or axis > len(out_shape):
            raise ValueError(f"OneHot axis {self.axis} is out of bounds for output rank {len(out_shape) + 1}")
        out_shape.insert(axis, depth)
        out_shape = tuple(out_shape)

        out_dtype = values.dtype
        values_arr = np.asarray(values.data)
        if values_arr.size != 2:
            raise ValueError("OneHot values input must contain exactly two elements")
        if (
            self.lib is not None
            and out_dtype in nn.DTYPE_MAP
            and values.dtype in nn.DTYPE_MAP
            and indices.dtype in nn.DTYPE_MAP
        ):
            indices_c = self._numpy_to_ctensor(np.ascontiguousarray(indices.data), indices.dtype)
            values_c = self._numpy_to_ctensor(np.ascontiguousarray(values_arr), values.dtype)
            output_shape_c = (ctypes.c_int * len(out_shape))(*out_shape)
            output_c = self.lib.create_tensor(output_shape_c, len(out_shape), nn.DTYPE_MAP[out_dtype])
            self.lib.one_hot_forward(indices_c, values_c, output_c, ctypes.c_int(axis))
            out_data = self._ctensor_to_numpy(output_c, out_dtype)
            self.lib.free_tensor(indices_c)
            self.lib.free_tensor(values_c)
            self.lib.free_tensor(output_c)
        else:
            off_value, on_value = values_arr.reshape(-1)[:2]
            np_dtype = values_arr.dtype if out_dtype == "string" else nn.DTYPE_TO_NUMPY.get(out_dtype, values_arr.dtype)
            out_data = np.full(out_shape, off_value, dtype=np_dtype)
            indices_arr = np.asarray(indices.data, dtype=np.int64)
            for idx in np.ndindex(indices_arr.shape):
                if depth == 0:
                    continue
                class_index = int(indices_arr[idx])
                if class_index < 0:
                    class_index += depth
                if 0 <= class_index < depth:
                    out_idx = list(idx)
                    out_idx.insert(axis, class_index)
                    out_data[tuple(out_idx)] = on_value

        return {"tensor": Tensor(*out_shape, dtype=out_dtype, data=out_data), "parameters": None}

    def forward_(self, indices, depth_tensor, values):
        out_shape = list(indices.size)
        axis = self.axis if self.axis >= 0 else self.axis + len(out_shape) + 1
        if axis < 0 or axis > len(out_shape):
            raise ValueError(f"OneHot axis {self.axis} is out of bounds for output rank {len(out_shape) + 1}")
        depth = 1
        if depth_tensor is not None and hasattr(depth_tensor, "data") and depth_tensor.data is not None:
            depth = int(depth_tensor.data.item())
            if depth < 0:
                raise ValueError(f"OneHot depth must be non-negative, got {depth}")
        out_shape.insert(axis, depth)
        out_dtype = getattr(values, "dtype", self.dtype)
        return {"tensor": Tensor_(*tuple(out_shape), dtype=out_dtype), "parameters": None}
