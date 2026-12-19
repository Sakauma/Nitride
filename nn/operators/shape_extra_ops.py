from .common import *


class AffineGrid(Ops):
    def __init__(self, inputs, outputs, align_corners=0, dtype="float32", version="20"):
        super().__init__(inputs, outputs)
        self.align_corners = align_corners
        self.dtype = dtype
        self.version = version
        self._has_affine_grid_c_backend = False
        if self.lib:
            try:
                self.lib.affine_grid_forward.argtypes = [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int
                ]
                self._has_affine_grid_c_backend = True
            except AttributeError:
                self._has_affine_grid_c_backend = False

    def _output_shape(self, theta, size_tensor):
        size_values = np.asarray(size_tensor.data, dtype=np.int64).reshape(-1).tolist()
        if len(size_values) not in (4, 5):
            raise ValueError(f"AffineGrid size must be rank 4 or 5, got {size_values}")
        batch = int(size_values[0])
        spatial = tuple(int(v) for v in size_values[2:])
        coord_dim = len(spatial)
        expected_theta = (batch, coord_dim, coord_dim + 1)
        if tuple(theta.size) != expected_theta:
            raise ValueError(f"AffineGrid theta shape must be {expected_theta}, got {theta.size}")
        return (batch,) + spatial + (coord_dim,)

    def forward(self, theta, size):
        out_shape = self._output_shape(theta, size)
        if self._has_affine_grid_c_backend and theta.dtype in nn.DTYPE_MAP and size.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            theta_c = self._borrow_ctensor(theta.data, theta.dtype)
            size_c = self._borrow_ctensor(size.data, size.dtype)
            out_data, out_c = self._alloc_output_ctensor(out_shape, self.dtype)
            self.lib.affine_grid_forward(theta_c, size_c, out_c, ctypes.c_int(self.align_corners))
        else:
            from onnx.reference.ops.op_affine_grid import apply_affine_transform, construct_original_grid

            size_values = np.asarray(size.data, dtype=np.int64).reshape(-1).tolist()
            original_grid = construct_original_grid(size_values[2:], self.align_corners)
            out_data = apply_affine_transform(_tensor_data_as_numeric(theta), original_grid)
            out_data = _cast_numeric_to_dtype(out_data, self.dtype)
        return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}

    def forward_(self, theta, size):
        if hasattr(size, "data") and size.data is not None:
            return {"tensor": Tensor_(*self._output_shape(theta, size), dtype=self.dtype), "parameters": None, "graph": None}
        coord_dim = theta.size[1] if len(theta.size) == 3 else 2
        return {"tensor": Tensor_(*((theta.size[0],) + (1,) * coord_dim + (coord_dim,)), dtype=self.dtype), "parameters": None, "graph": None}


class Expand(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super(Expand, self).__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.expand_forward.argtypes = [ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor)]

    def forward(self, input: Tensor, shape: Tensor) -> dict:
        target_shape = shape.data.astype(np.int64).flatten().tolist()
        input_shape = list(input.size)

        if len(target_shape) < len(input_shape):
            raise ValueError(f"Expand: Target shape dims ({len(target_shape)}) < Input dims ({len(input_shape)}). Input: {input_shape}, Target: {target_shape}")

        pad_len = len(target_shape) - len(input_shape)
        aligned_input = [1] * pad_len + input_shape

        final_shape = []
        for i, (t_dim, i_dim) in enumerate(zip(target_shape, aligned_input)):
            if t_dim == -1:
                final_shape.append(i_dim)
            elif i_dim == 1:
                final_shape.append(t_dim)
            elif i_dim == t_dim:
                final_shape.append(t_dim)
            else:
                raise ValueError(f"Expand: Dimension mismatch at axis {i}. Input dim {i_dim} cannot be broadcast to target dim {t_dim}.")

        final_shape = tuple(final_shape)
        if self.lib is not None and input.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            input_c = self._borrow_ctensor(input.data, input.dtype)
            out_data, output_c = self._alloc_output_ctensor(final_shape, self.dtype)
            self.lib.expand_forward(input_c, output_c)
        else:
            out_data = np.broadcast_to(np.asarray(input.data), final_shape).copy()
            out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))

        return {"tensor": Tensor(*final_shape, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}

    def forward_(self, input: Tensor_, shape: Tensor_) -> dict:
        if hasattr(shape, "data") and shape.data is not None:
            try:
                target_shape = shape.data.astype(np.int64).flatten().tolist()
                input_shape = list(input.size)
                if len(target_shape) >= len(input_shape):
                    pad_len = len(target_shape) - len(input_shape)
                    aligned_input = [1] * pad_len + input_shape
                    final_shape = []
                    for t_dim, i_dim in zip(target_shape, aligned_input):
                        if t_dim == -1:
                            final_shape.append(i_dim)
                        elif i_dim == 1 or i_dim == t_dim:
                            final_shape.append(t_dim)
                        else:
                            raise ValueError
                    return {"tensor": Tensor_(*tuple(final_shape), dtype=self.dtype), "parameters": None, "graph": None}
            except Exception:
                pass
        return {"tensor": Tensor_(1, dtype=self.dtype), "parameters": None, "graph": None}


class Resize(Ops):
    _MODE_MAP = {"nearest": 0, "linear": 1, "cubic": 2}
    _COORD_MAP = {
        "half_pixel": 0,
        "asymmetric": 1,
        "pytorch_half_pixel": 2,
        "tf_half_pixel_for_nn": 3,
        "align_corners": 4,
        "half_pixel_symmetric": 5,
        "tf_crop_and_resize": 6,
    }
    _NEAREST_MAP = {
        "round_prefer_floor": 0,
        "round_prefer_ceil": 1,
        "floor": 2,
        "ceil": 3,
    }

    def __init__(
        self,
        inputs,
        outputs,
        mode="nearest",
        coord_mode="half_pixel",
        nearest_mode="round_prefer_floor",
        cubic_coeff_a=-0.75,
        exclude_outside=0,
        extrapolation_value=0.0,
        antialias=0,
        axes=None,
        keep_aspect_ratio_policy="stretch",
        dtype="float32",
        version="19",
    ):
        super().__init__(inputs, outputs)
        self.mode_str = mode
        self.mode = self._MODE_MAP.get(mode, -1)
        self.coord_mode_str = coord_mode
        self.nearest_mode_str = "round_prefer_floor" if nearest_mode is None else nearest_mode
        self.cubic_coeff_a = float(-0.75 if cubic_coeff_a is None else cubic_coeff_a)
        self.exclude_outside = int(exclude_outside or 0)
        self.extrapolation_value = float(0.0 if extrapolation_value is None else extrapolation_value)
        self.antialias = int(antialias or 0)
        self.axes = list(axes) if axes is not None else None
        self.keep_aspect_ratio_policy = "stretch" if keep_aspect_ratio_policy is None else keep_aspect_ratio_policy
        self.coord_mode = self._COORD_MAP.get(coord_mode, -1)
        self.nearest_mode = self._NEAREST_MAP.get(self.nearest_mode_str, -1)
        self.dtype = dtype
        self.version = version
        self._has_resize_ext_c = False
        if self.lib:
            self.lib.resize_forward.argtypes = [
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            if hasattr(self.lib, "resize_ext_forward"):
                self.lib.resize_ext_forward.argtypes = [
                    ctypes.POINTER(CTensor),
                    ctypes.POINTER(CTensor),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_float,
                    ctypes.c_int,
                    ctypes.c_float,
                    ctypes.c_int,
                ]
                self._has_resize_ext_c = True

    def _resolve_axes(self, rank):
        if self.axes is None:
            return list(range(rank))
        resolved = []
        for a in self.axes:
            ax = int(a) + rank if int(a) < 0 else int(a)
            if ax < 0 or ax >= rank:
                raise ValueError(f"Resize axis {a} out of range for rank {rank}")
            resolved.append(ax)
        return resolved

    def _compute_out_shape_and_scales(self, in_shape_tuple, scales, sizes):
        rank = len(in_shape_tuple)
        axes = self._resolve_axes(rank)
        has_scales = scales is not None and hasattr(scales, "data") and scales.data is not None and scales.data.size > 0
        has_sizes = sizes is not None and hasattr(sizes, "data") and sizes.data is not None and sizes.data.size > 0
        if has_scales:
            s_raw = _tensor_data_as_numeric(scales).astype(np.float64).flatten()
            full_s = np.ones(rank, dtype=np.float64)
            if len(s_raw) == len(axes):
                for idx, ax in enumerate(axes):
                    full_s[ax] = float(s_raw[idx])
            else:
                full_s[:] = s_raw
            out_shape = tuple(int(np.floor(float(in_shape_tuple[i]) * float(full_s[i]))) for i in range(rank))
            return out_shape, full_s, axes
        if has_sizes:
            t_raw = sizes.data.astype(np.int64).flatten()
            out_list = [int(v) for v in in_shape_tuple]
            target_axes = axes if len(t_raw) == len(axes) else list(range(rank))
            for idx, ax in enumerate(target_axes):
                out_list[ax] = int(t_raw[idx])
            full_s = np.array(
                [
                    (float(out_list[i]) / float(in_shape_tuple[i])) if int(in_shape_tuple[i]) > 0 else 1.0
                    for i in range(rank)
                ],
                dtype=np.float64,
            )
            if self.keep_aspect_ratio_policy != "stretch":
                if self.keep_aspect_ratio_policy == "not_larger":
                    sc = min(float(full_s[ax]) for ax in target_axes)
                elif self.keep_aspect_ratio_policy == "not_smaller":
                    sc = max(float(full_s[ax]) for ax in target_axes)
                else:
                    raise ValueError(f"Invalid keep_aspect_ratio_policy={self.keep_aspect_ratio_policy!r}")
                target_set = set(target_axes)
                for i in range(rank):
                    if i in target_set:
                        full_s[i] = sc
                        out_list[i] = int(sc * float(in_shape_tuple[i]) + 0.5)
                    else:
                        full_s[i] = 1.0
                        out_list[i] = int(in_shape_tuple[i])
            return tuple(out_list), full_s, target_axes
        raise ValueError("Resize requires scales or sizes")

    def _normalize_roi(self, rank, axes, roi):
        if roi is None or getattr(roi, "data", None) is None or roi.data.size == 0:
            return None
        raw = _tensor_data_as_numeric(roi).astype(np.float64).flatten()
        if len(raw) == 2 * rank and (self.axes is None or len(axes) == rank):
            return raw
        full_roi = np.concatenate([np.zeros(rank, dtype=np.float64), np.ones(rank, dtype=np.float64)])
        naxes = len(axes)
        if len(raw) == 2 * naxes:
            for i, d in enumerate(axes):
                full_roi[d] = raw[i]
                full_roi[rank + d] = raw[naxes + i]
            return full_roi
        if len(raw) == 2 * rank:
            return raw
        raise ValueError(f"Resize roi length {len(raw)} does not match rank {rank} or axes {axes}")

    def _run_reference_resize(self, x, roi, scales, sizes, scales_data):
        from onnx import helper
        from onnx.reference import ReferenceEvaluator

        dtype_to_onnx = {value: key for key, value in nn.onnx_dtype_mapping.items()}
        elem_type = dtype_to_onnx.get(x.dtype, 1)
        inputs = ["X"]
        graph_inputs = [helper.make_tensor_value_info("X", elem_type, list(x.data.shape))]
        feeds = {"X": nn.storage_to_onnx_array(x.data, x.dtype)}
        if roi is not None and getattr(roi, "data", np.array([])).size > 0:
            inputs.append("roi")
            graph_inputs.append(helper.make_tensor_value_info("roi", dtype_to_onnx.get(roi.dtype, 1), list(roi.data.shape)))
            feeds["roi"] = nn.storage_to_onnx_array(roi.data, roi.dtype)
        else:
            inputs.append("")
        if scales is not None and getattr(scales, "data", np.array([])).size > 0:
            inputs.append("scales")
            graph_inputs.append(helper.make_tensor_value_info("scales", dtype_to_onnx.get(scales.dtype, 1), list(scales.data.shape)))
            feeds["scales"] = _tensor_data_as_numeric(scales).astype(np.float32, copy=False)
        elif sizes is None or getattr(sizes, "data", np.array([])).size == 0:
            inputs.append("scales")
            graph_inputs.append(helper.make_tensor_value_info("scales", 1, list(scales_data.shape)))
            feeds["scales"] = scales_data.astype(np.float32, copy=False)
        else:
            inputs.append("")
        if sizes is not None and getattr(sizes, "data", np.array([])).size > 0:
            inputs.append("sizes")
            graph_inputs.append(helper.make_tensor_value_info("sizes", dtype_to_onnx.get(sizes.dtype, 7), list(sizes.data.shape)))
            feeds["sizes"] = sizes.data.astype(np.int64, copy=False)

        opset_ver = max(int(self.version) if str(self.version).isdigit() else 19, 19)
        kwargs = dict(
            mode=self.mode_str,
            coordinate_transformation_mode=self.coord_mode_str,
            nearest_mode=self.nearest_mode_str,
            cubic_coeff_a=float(self.cubic_coeff_a),
            exclude_outside=int(self.exclude_outside),
            extrapolation_value=float(self.extrapolation_value),
            antialias=int(self.antialias),
            keep_aspect_ratio_policy=self.keep_aspect_ratio_policy,
        )
        if self.axes is not None:
            kwargs["axes"] = list(self.axes)
        node = helper.make_node("Resize", inputs, ["Y"], **kwargs)
        graph = helper.make_graph(
            [node],
            "resize_reference",
            graph_inputs,
            [helper.make_tensor_value_info("Y", elem_type, None)],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset_ver)])
        return ReferenceEvaluator(model).run(None, feeds)[0]

    def forward(self, x, roi=None, scales=None, sizes=None):
        if int(self.version) >= 13 and self.coord_mode_str == "tf_half_pixel_for_nn":
            raise ValueError(f"Invalid coordinate_transformation_mode: {self.coord_mode_str!r}.")
        if self.mode_str == "nearest" and self.antialias:
            raise RuntimeError(f"antilias={self.antialias!r} is not supported for mode={self.mode_str!r}.")
        if self.mode < 0:
            raise ValueError(f"Unexpected value {self.mode_str!r} for mode.")
        if self.coord_mode < 0:
            raise ValueError(f"Invalid coordinate_transformation_mode: {self.coord_mode_str!r}.")
        if self.mode == 0 and self.nearest_mode < 0:
            raise ValueError(f"Unexpected value {self.nearest_mode_str!r}.")

        out_shape, scales_f64, active_axes = self._compute_out_shape_and_scales(x.size, scales, sizes)
        full_roi = self._normalize_roi(len(x.size), active_axes, roi)
        if self.coord_mode == 6 and full_roi is None:
            raise ValueError("roi cannot be None.")

        if self._has_resize_ext_c and x.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            x_c = self._borrow_ctensor(x.data, x.dtype)
            out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype, zero_init=(x.data.size == 0))
            scales_arr = (ctypes.c_double * len(scales_f64))(*scales_f64.tolist())
            roi_ptr = (
                (ctypes.c_double * len(full_roi))(*full_roi.tolist())
                if full_roi is not None
                else ctypes.POINTER(ctypes.c_double)()
            )
            axes_arr = (ctypes.c_int * len(active_axes))(*active_axes)
            self.lib.resize_ext_forward(
                x_c,
                output_c,
                scales_arr,
                roi_ptr,
                axes_arr,
                ctypes.c_int(len(active_axes)),
                ctypes.c_int(self.coord_mode),
                ctypes.c_int(self.mode),
                ctypes.c_int(max(self.nearest_mode, 0)),
                ctypes.c_float(self.cubic_coeff_a),
                ctypes.c_int(self.exclude_outside),
                ctypes.c_float(self.extrapolation_value),
                ctypes.c_int(self.antialias),
            )
            return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

        can_use_legacy_c = (
            self.lib is not None
            and x.dtype in nn.DTYPE_MAP
            and self.dtype in nn.DTYPE_MAP
            and self.mode in {0, 1}
            and 0 <= self.coord_mode <= 5
            and self.nearest_mode >= 0
            and self.exclude_outside == 0
            and self.antialias == 0
            and self.axes is None
            and self.keep_aspect_ratio_policy == "stretch"
        )
        if can_use_legacy_c:
            x_c = self._borrow_ctensor(x.data, x.dtype)
            out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype)
            scales_arr = (ctypes.c_float * len(scales_f64))(*scales_f64.astype(np.float32).tolist())
            self.lib.resize_forward(
                x_c,
                output_c,
                scales_arr,
                ctypes.c_int(self.coord_mode),
                ctypes.c_int(self.mode),
                ctypes.c_int(self.nearest_mode),
            )
            return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

        out_data = self._run_reference_resize(x, roi, scales, sizes, scales_f64.astype(np.float32))
        out_storage = nn.normalize_onnx_array_to_storage(out_data, self.dtype)
        return {"tensor": Tensor(*out_storage.shape, dtype=self.dtype, data=out_storage), "parameters": None}

    def forward_(self, x, roi=None, scales=None, sizes=None):
        has_scales = scales is not None and hasattr(scales, "data") and scales.data is not None and scales.data.size > 0
        has_sizes = sizes is not None and hasattr(sizes, "data") and sizes.data is not None and sizes.data.size > 0
        if has_scales or has_sizes:
            out_shape, _, _ = self._compute_out_shape_and_scales(x.size, scales if has_scales else None, sizes if has_sizes else None)
            return {"tensor": Tensor_(*out_shape, dtype=self.dtype), "parameters": None}
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Size(Ops):
    def __init__(self, inputs, outputs, dtype="int64", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = "int64"
        self.version = version

        if self.lib:
            self.lib.size_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)
            ]

    def forward(self, x):
        if self.lib is not None and x.dtype in nn.DTYPE_MAP:
            input_c = self._borrow_ctensor(x.data, x.dtype)
            out_data, output_c = self._alloc_output_ctensor((), self.dtype)
            self.lib.size_forward(input_c, output_c)
            return {"tensor": Tensor(dtype=self.dtype, data=out_data.reshape(())), "parameters": None}
        return {
            "tensor": Tensor(dtype=self.dtype, data=np.array(int(np.prod(x.size, dtype=np.int64)), dtype=np.int64)),
            "parameters": None,
        }

    def forward_(self, x):
        return {"tensor": Tensor_(dtype="int64"), "parameters": None}


class Tril(Ops):
    def __init__(self, inputs, outputs, k=0, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.k = k
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.triangular_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_int]

    def forward(self, x, k_tensor=None):
        k_val = int(k_tensor.data.item()) if k_tensor is not None else self.k
        x_c = self._borrow_ctensor(x.data, x.dtype)
        out_data, out_c = self._alloc_output_ctensor(x.size, self.dtype)
        self.lib.triangular_forward(x_c, out_c, ctypes.c_int(k_val), ctypes.c_int(0))
        return {"tensor": Tensor(*x.size, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, x, k_tensor=None):
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Triu(Ops):
    def __init__(self, inputs, outputs, k=0, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.k = k
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.triangular_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_int]

    def forward(self, x, k_tensor=None):
        k_val = int(k_tensor.data.item()) if k_tensor is not None else self.k
        x_c = self._borrow_ctensor(x.data, x.dtype)
        out_data, out_c = self._alloc_output_ctensor(x.size, self.dtype)
        self.lib.triangular_forward(x_c, out_c, ctypes.c_int(k_val), ctypes.c_int(1))
        return {"tensor": Tensor(*x.size, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, x, k_tensor=None):
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Trilu(Ops):
    def __init__(self, inputs, outputs, upper=1, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.upper = upper
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.triangular_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_int
            ]

    def forward(self, x, k_tensor=None):
        k_val = int(k_tensor.data.item()) if k_tensor is not None else 0
        if self.lib is not None and x.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            x_c = self._borrow_ctensor(x.data, x.dtype)
            out_data, out_c = self._alloc_output_ctensor(x.size, self.dtype)
            self.lib.triangular_forward(x_c, out_c, ctypes.c_int(k_val), ctypes.c_int(int(self.upper)))
            return {"tensor": Tensor(*x.size, dtype=self.dtype, data=out_data), "parameters": None}

        fn = np.triu if self.upper else np.tril
        out_data = fn(x.data, k=k_val)
        out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))
        return {"tensor": Tensor(*x.size, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, x, k_tensor=None):
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class DepthToSpace(Ops):
    def __init__(self, inputs, outputs, blocksize, mode="DCR", dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        if blocksize is None or int(blocksize) <= 0:
            raise ValueError(f"DepthToSpace blocksize must be positive, got {blocksize!r}")
        if mode not in {"DCR", "CRD"}:
            raise ValueError(f"DepthToSpace mode must be 'DCR' or 'CRD', got {mode!r}")
        self.blocksize = int(blocksize)
        self.mode_str = mode
        self.mode = 0 if mode == "DCR" else 1
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.depth_to_space_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_int
            ]

    def _validate_shape(self, shape):
        if len(shape) != 4:
            raise ValueError(f"DepthToSpace expects 4D input, got {shape}")
        N, C, H, W = map(int, shape)
        bs = self.blocksize
        if C % (bs * bs) != 0:
            raise ValueError(f"DepthToSpace channels {C} must be divisible by blocksize^2 ({bs * bs})")
        return (N, C // (bs * bs), H * bs, W * bs)

    def forward(self, input):
        out_shape = self._validate_shape(input.size)
        bs = self.blocksize
        if self.lib is not None and input.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            in_c = self._borrow_ctensor(input.data, input.dtype)
            out_data, out_c = self._alloc_output_ctensor(out_shape, self.dtype)
            self.lib.depth_to_space_forward(in_c, out_c, ctypes.c_int(bs), ctypes.c_int(self.mode))
            return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

        N, C, H, W = map(int, input.size)
        data = np.asarray(input.data)
        if self.mode == 0:
            reshaped = data.reshape(N, bs, bs, C // (bs * bs), H, W)
            out_data = reshaped.transpose(0, 3, 4, 1, 5, 2).reshape(out_shape)
        else:
            reshaped = data.reshape(N, C // (bs * bs), bs, bs, H, W)
            out_data = reshaped.transpose(0, 1, 4, 2, 5, 3).reshape(out_shape)
        out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, data.dtype))
        return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, input):
        out_shape = self._validate_shape(input.size)
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype), "parameters": None}


class SpaceToDepth(Ops):
    def __init__(self, inputs, outputs, blocksize, mode="DCR", dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        if blocksize is None or int(blocksize) <= 0:
            raise ValueError(f"SpaceToDepth blocksize must be positive, got {blocksize!r}")
        mode_norm = "DCR" if mode is None else str(mode)
        if mode_norm not in {"DCR", "CRD"}:
            raise ValueError(f"Unsupported SpaceToDepth mode {mode!r}. Expected 'DCR' or 'CRD'.")
        self.blocksize = int(blocksize)
        self.mode_str = mode_norm
        self.mode = 0 if mode_norm == "DCR" else 1
        self.dtype = dtype
        self.version = version
        self._has_mode_c = False
        if self.lib:
            self.lib.space_to_depth_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int
            ]
            if hasattr(self.lib, "space_to_depth_mode_forward"):
                self.lib.space_to_depth_mode_forward.argtypes = [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_int
                ]
                self._has_mode_c = True

    def _validate_shape(self, shape):
        if len(shape) != 4:
            raise ValueError(f"SpaceToDepth expects 4D input, got {shape}")
        N, C, H, W = map(int, shape)
        bs = self.blocksize
        if H % bs != 0 or W % bs != 0:
            raise ValueError(f"SpaceToDepth blocksize {bs} must divide spatial shape {(H, W)}")
        return (N, C * bs * bs, H // bs, W // bs)

    def forward(self, input):
        out_shape = self._validate_shape(input.size)
        N, C, H, W = map(int, input.size)
        bs = self.blocksize
        if self.lib is not None and input.dtype in nn.DTYPE_MAP and self.dtype in nn.DTYPE_MAP:
            input_c = self._borrow_ctensor(input.data, input.dtype)
            out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype)
            if self._has_mode_c:
                self.lib.space_to_depth_mode_forward(input_c, output_c, ctypes.c_int(bs), ctypes.c_int(self.mode))
                return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}
            if self.mode == 0:
                self.lib.space_to_depth_forward(input_c, output_c, ctypes.c_int(bs))
                return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

        data = np.asarray(input.data)
        out_data = data.reshape(N, C, H // bs, bs, W // bs, bs)
        if self.mode == 0:
            out_data = out_data.transpose(0, 3, 5, 1, 2, 4).reshape(out_shape)
        else:
            out_data = out_data.transpose(0, 1, 3, 5, 2, 4).reshape(out_shape)
        out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, data.dtype))
        return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, input):
        out_shape = self._validate_shape(input.size)
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype), "parameters": None}


class ReverseSequence(Ops):
    def __init__(self, inputs, outputs, time_axis=0, batch_axis=1, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.time_axis = time_axis
        self.batch_axis = batch_axis
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.reverse_sequence_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.c_int, ctypes.c_int
            ]

    def forward(self, input, sequence_lens):
        if self.lib is None or input.dtype not in nn.DTYPE_MAP or self.dtype not in nn.DTYPE_MAP:
            arr = np.array(input.data, dtype=object if self.dtype == "string" else input.data.dtype, copy=True)
            lens = np.asarray(sequence_lens.data, dtype=np.int64).reshape(-1)
            moved = np.moveaxis(arr, [self.batch_axis, self.time_axis], [0, 1]).copy()
            for b in range(moved.shape[0]):
                L = int(lens[b])
                if L > 1:
                    moved[b, :L] = moved[b, L - 1::-1]
            restored = np.moveaxis(moved, [0, 1], [self.batch_axis, self.time_axis])
            if self.dtype == "string":
                restored = np.asarray(restored, dtype=np.str_)
            return {"tensor": Tensor(*input.size, dtype=self.dtype, data=restored), "parameters": None}

        in_c = self._borrow_ctensor(input.data, input.dtype)
        seq_c = self._borrow_ctensor(sequence_lens.data, sequence_lens.dtype)
        out_data, out_c = self._alloc_output_ctensor(input.size, self.dtype)
        self.lib.reverse_sequence_forward(in_c, seq_c, out_c, ctypes.c_int(self.time_axis), ctypes.c_int(self.batch_axis))
        return {"tensor": Tensor(*input.size, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, input, sequence_lens):
        return {"tensor": Tensor_(*input.size, dtype=self.dtype), "parameters": None}


class Compress(Ops):
    def __init__(self, inputs, outputs, axis=None, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.axis = axis
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.compress_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int
            ]

    def forward(self, input, condition):
        cond = np.asarray(condition.data).astype(bool).reshape(-1)
        if self.axis is None:
            out_shape = (int(np.count_nonzero(cond)),)
            if (
                self.lib is not None
                and cond.size <= int(np.prod(input.size))
                and input.dtype in nn.DTYPE_MAP
                and condition.dtype in nn.DTYPE_MAP
                and self.dtype in nn.DTYPE_MAP
            ):
                input_c = self._borrow_ctensor(input.data, input.dtype)
                cond_c = self._borrow_ctensor(cond.astype(nn.DTYPE_TO_NUMPY[condition.dtype]), condition.dtype)
                out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype)
                self.lib.compress_forward(input_c, cond_c, output_c, ctypes.c_int(-len(input.size) - 1))
            else:
                out_data = np.compress(cond, np.asarray(input.data).reshape(-1), axis=0)
                out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))
            return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

        real_axis = self.axis if self.axis >= 0 else self.axis + len(input.size)
        if real_axis < 0 or real_axis >= len(input.size):
            raise ValueError(f"Compress axis {self.axis} is out of bounds for rank {len(input.size)}")
        if (
            self.lib is not None
            and cond.size <= input.size[real_axis]
            and input.dtype in nn.DTYPE_MAP
            and condition.dtype in nn.DTYPE_MAP
            and self.dtype in nn.DTYPE_MAP
        ):
            out_shape = list(input.size)
            out_shape[real_axis] = int(np.count_nonzero(cond))
            input_c = self._borrow_ctensor(input.data, input.dtype)
            cond_c = self._borrow_ctensor(cond.astype(nn.DTYPE_TO_NUMPY[condition.dtype]), condition.dtype)
            out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype)
            self.lib.compress_forward(input_c, cond_c, output_c, ctypes.c_int(real_axis))
            return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

        out_data = np.compress(cond, np.asarray(input.data), axis=real_axis)
        out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))
        return {"tensor": Tensor(*out_data.shape, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, input, condition):
        if condition is not None and hasattr(condition, "data") and condition.data is not None:
            num_kept = int(np.count_nonzero(condition.data))
        else:
            num_kept = 1
        if self.axis is None:
            return {"tensor": Tensor_(num_kept, dtype=self.dtype), "parameters": None}
        out_shape = list(input.size)
        real_axis = self.axis if self.axis >= 0 else self.axis + len(input.size)
        out_shape[real_axis] = num_kept
        return {"tensor": Tensor_(*tuple(out_shape), dtype=self.dtype), "parameters": None}


class ScatterElements(Ops):
    def __init__(self, inputs, outputs, axis=0, reduction="none", dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.axis = axis
        reduction_codes = {"none": 0, "add": 1, "mul": 2, "max": 3, "min": 4}
        if reduction not in reduction_codes:
            raise ValueError(f"ScatterElements reduction {reduction!r} is unsupported")
        if reduction in {"max", "min"} and int(version) < 18:
            raise ValueError(
                f"ScatterElements reduction {reduction!r} requires ONNX opset 18 or newer"
            )
        self.reduction = reduction_codes[reduction]
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.scatter_elements_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.c_int, ctypes.c_int
            ]

    def forward(self, data, indices, updates):
        if self.lib is None or data.dtype not in nn.DTYPE_MAP or self.dtype not in nn.DTYPE_MAP:
            rank = len(data.size)
            axis = self.axis if self.axis >= 0 else self.axis + rank
            work_dt = object if self.dtype == "string" else data.data.dtype
            out_arr = np.array(data.data, dtype=work_dt, copy=True)
            idx_arr = np.asarray(indices.data, dtype=np.int64)
            upd_arr = np.asarray(updates.data, dtype=work_dt)
            for coord in np.ndindex(idx_arr.shape):
                target_idx = int(idx_arr[coord])
                if target_idx < 0:
                    target_idx += data.size[axis]
                dst_coord = list(coord)
                dst_coord[axis] = target_idx
                dc = tuple(dst_coord)
                if self.reduction == 0:
                    out_arr[dc] = upd_arr[coord]
                elif self.reduction == 1:
                    out_arr[dc] = out_arr[dc] + upd_arr[coord]
                elif self.reduction == 2:
                    out_arr[dc] = out_arr[dc] * upd_arr[coord]
                elif self.reduction == 3:
                    out_arr[dc] = max(out_arr[dc], upd_arr[coord])
                elif self.reduction == 4:
                    out_arr[dc] = min(out_arr[dc], upd_arr[coord])
            if self.dtype == "string":
                out_arr = np.asarray(out_arr, dtype=np.str_)
            return {"tensor": Tensor(*data.size, dtype=self.dtype, data=out_arr), "parameters": None}

        out_data = nn.normalize_onnx_array_to_storage(data.data, self.dtype).copy()
        d_c = self._borrow_ctensor(out_data, self.dtype)
        i_c = self._borrow_ctensor(indices.data, indices.dtype)
        u_c = self._borrow_ctensor(updates.data, updates.dtype)
        self.lib.scatter_elements_forward(d_c, i_c, u_c, ctypes.c_int(self.axis), ctypes.c_int(self.reduction))
        return {"tensor": Tensor(*data.size, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, data, indices, updates):
        return {"tensor": Tensor_(*data.size, dtype=self.dtype), "parameters": None}
