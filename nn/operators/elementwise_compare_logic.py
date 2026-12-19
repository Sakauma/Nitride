from .common import *

class Equal(Ops):
    def __init__(self, inputs, outputs, dtype="bool", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, a, b):
        if a.dtype == "string" or b.dtype == "string":
            out = np.equal(np.asarray(a.data, dtype=object), np.asarray(b.data, dtype=object)).astype(np.bool_)
            return {"tensor": Tensor(*out.shape, dtype="bool", data=out), "parameters": None}
        return {"tensor": self._execute_binary(a, b, "equal_forward"), "parameters": None}
    def forward_(self, a, b):
        try: shape = np.broadcast_shapes(a.size, b.size)
        except: shape = a.size
        return {"tensor": Tensor_(*shape, dtype=self.dtype), "parameters": None}


class Greater(Ops):
    def __init__(self, inputs, outputs, dtype="bool", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, a, b):
        return {"tensor": self._execute_binary(a, b, "greater_forward"), "parameters": None}
    def forward_(self, a, b):
        try: shape = np.broadcast_shapes(a.size, b.size)
        except: shape = a.size
        return {"tensor": Tensor_(*shape, dtype=self.dtype), "parameters": None}


class Less(Ops):
    def __init__(self, inputs, outputs, dtype="bool", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, a, b):
        return {"tensor": self._execute_binary(a, b, "less_forward"), "parameters": None}
    def forward_(self, a, b):
        try: shape = np.broadcast_shapes(a.size, b.size)
        except: shape = a.size
        return {"tensor": Tensor_(*shape, dtype=self.dtype), "parameters": None}


class GreaterOrEqual(Ops):
    def __init__(self, inputs, outputs, dtype="bool", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, a, b):
        return {"tensor": self._execute_binary(a, b, "greater_or_equal_forward"), "parameters": None}
    def forward_(self, a, b):
        try: shape = np.broadcast_shapes(a.size, b.size)
        except: shape = a.size
        return {"tensor": Tensor_(*shape, dtype=self.dtype), "parameters": None}


class LessOrEqual(Ops):
    def __init__(self, inputs, outputs, dtype="bool", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, a, b):
        return {"tensor": self._execute_binary(a, b, "less_or_equal_forward"), "parameters": None}
    def forward_(self, a, b):
        try: shape = np.broadcast_shapes(a.size, b.size)
        except: shape = a.size
        return {"tensor": Tensor_(*shape, dtype=self.dtype), "parameters": None}


class Not(Ops):
    def __init__(self, inputs, outputs, dtype="bool", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x):
        return {"tensor": self._execute_unary(x, "not_forward"), "parameters": None}
    def forward_(self, x):
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class And(Ops):
    def __init__(self, inputs, outputs, dtype="bool", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, a, b):
        return {"tensor": self._execute_binary(a, b, "and_forward"), "parameters": None}
    def forward_(self, a, b):
        try: shape = np.broadcast_shapes(a.size, b.size)
        except: shape = a.size
        return {"tensor": Tensor_(*shape, dtype=self.dtype), "parameters": None}


class Or(Ops):
    def __init__(self, inputs, outputs, dtype="bool", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, a, b):
        return {"tensor": self._execute_binary(a, b, "or_forward"), "parameters": None}
    def forward_(self, a, b):
        try: shape = np.broadcast_shapes(a.size, b.size)
        except: shape = a.size
        return {"tensor": Tensor_(*shape, dtype=self.dtype), "parameters": None}


class Xor(Ops):
    def __init__(self, inputs, outputs, dtype="bool", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, a, b):
        return {"tensor": self._execute_binary(a, b, "xor_forward"), "parameters": None}
    def forward_(self, a, b):
        try: shape = np.broadcast_shapes(a.size, b.size)
        except: shape = a.size
        return {"tensor": Tensor_(*shape, dtype=self.dtype), "parameters": None}


class IsNaN(Ops):
    def __init__(self, inputs, outputs, dtype="bool", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x):
        return {"tensor": self._execute_unary(x, "isnan_forward"), "parameters": None}
    def forward_(self, x):
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Sin(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x):
        return {"tensor": self._execute_unary(x, "sin_forward"), "parameters": None}
    def forward_(self, x):
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Tan(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x):
        return {"tensor": self._execute_unary(x, "tan_forward"), "parameters": None}
    def forward_(self, x):
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Atan(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x):
        return {"tensor": self._execute_unary(x, "atan_forward"), "parameters": None}
    def forward_(self, x):
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Sign(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x):
        return {"tensor": self._execute_unary(x, "sign_forward"), "parameters": None}
    def forward_(self, x):
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Identity(Ops):
    supports_unknown_shape_metadata = True

    def __init__(self, inputs, outputs, dtype, version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.identity_forward.argtypes = [ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor)]
    def forward(self, x):
        if isinstance(x, Tensor):
            out_dtype = self.dtype or x.dtype
            if self.lib is not None and x.dtype in nn.DTYPE_MAP and out_dtype == x.dtype:
                input_c = self._borrow_ctensor(x.data, x.dtype)
                out_data, output_c = self._alloc_output_ctensor(x.size, out_dtype)
                self.lib.identity_forward(input_c, output_c)
            else:
                out_data = np.asarray(x.data).copy()
                out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(out_dtype, out_data.dtype))
            return {"tensor": Tensor(*x.size, dtype=out_dtype, data=out_data), "parameters": None}
        return {"tensor": x, "parameters": None}
    def forward_(self, x):
        if isinstance(x, Tensor_):
            return {
                "tensor": Tensor_.metadata_like(x, dtype=self.dtype or x.dtype),
                "parameters": None,
            }
        return {"tensor": x, "parameters": None}


class Mod(Ops):
    def __init__(self, inputs, outputs, dtype, fmod=0, version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.fmod = fmod
        self.version = version

        if self.lib:
            self.lib.mod_forward.argtypes = [
                ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor),
                ctypes.POINTER(nn.CTensor), ctypes.c_int
            ]

    def forward(self, a, b):
        try:
            a_bc, b_bc = np.broadcast_arrays(a.data, b.data)
        except ValueError:
            raise ValueError(f"Mod operator broadcast failed: {a.size} vs {b.size}")

        out_shape = a_bc.shape

        if self.dtype:
            out_dtype = self.dtype
        else:
            res_type = np.result_type(a_bc, b_bc)
            out_dtype = nn.NUMPY_TO_DTYPE.get(res_type.type, "float32")

        np_type_a = nn.DTYPE_TO_NUMPY[a.dtype]
        np_type_b = nn.DTYPE_TO_NUMPY[b.dtype]

        a_data_safe = np.ascontiguousarray(a_bc.astype(np_type_a))
        b_data_safe = np.ascontiguousarray(b_bc.astype(np_type_b))
        if self.lib is None or out_dtype not in nn.DTYPE_MAP:
            if self.fmod == 1:
                out_data = np.fmod(a_data_safe, b_data_safe)
            elif np.issubdtype(a_data_safe.dtype, np.floating):
                out_data = np.nan_to_num(np.fmod(a_data_safe, b_data_safe))
            else:
                out_data = np.nan_to_num(np.mod(a_data_safe, b_data_safe))
            out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(out_dtype, out_data.dtype))
            return {"tensor": Tensor(*out_shape, dtype=out_dtype, data=out_data), "parameters": None}

        a_c = self._borrow_ctensor(a_data_safe, a.dtype)
        b_c = self._borrow_ctensor(b_data_safe, b.dtype)
        out_data, output_c = self._alloc_output_ctensor(out_shape, out_dtype)
        self.lib.mod_forward(a_c, b_c, output_c, ctypes.c_int(self.fmod))

        return {"tensor": Tensor(*out_shape, dtype=out_dtype, data=out_data), "parameters": None}

    def forward_(self, a, b):
        shape = np.broadcast_shapes(a.size, b.size)
        return {"tensor": Tensor_(*shape, dtype=self.dtype), "parameters": None}


class Where(Ops):
    def __init__(self, inputs, outputs, dtype, version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.where_forward.argtypes = [
                ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor),
                ctypes.POINTER(nn.CTensor), ctypes.POINTER(nn.CTensor)
            ]
    def forward(self, cond, x, y):
        c_raw, x_raw, y_raw = cond.data, x.data, y.data
        if (
            isinstance(c_raw, np.ndarray)
            and isinstance(x_raw, np.ndarray)
            and isinstance(y_raw, np.ndarray)
            and c_raw.shape == x_raw.shape == y_raw.shape
        ):
            cond_data = c_raw if c_raw.dtype == np.bool_ else np.asarray(c_raw, dtype=np.bool_)
            x_data, y_data = x_raw, y_raw
        else:
            cond_data, x_data, y_data = np.broadcast_arrays(
                np.asarray(c_raw, dtype=np.bool_),
                np.asarray(x_raw),
                np.asarray(y_raw),
            )
        out_shape = cond_data.shape
        if (
            self.lib is not None
            and cond.dtype in nn.DTYPE_MAP
            and x.dtype in nn.DTYPE_MAP
            and y.dtype in nn.DTYPE_MAP
            and self.dtype in nn.DTYPE_MAP
        ):
            cond_c = self._borrow_ctensor(cond_data, cond.dtype)
            x_c = self._borrow_ctensor(x_data, x.dtype)
            y_c = self._borrow_ctensor(y_data, y.dtype)
            out_data, output_c = self._alloc_output_ctensor(out_shape, self.dtype)
            self.lib.where_forward(cond_c, x_c, y_c, output_c)
        else:
            out_data = np.where(cond_data, x_data, y_data)
            out_data = np.asarray(out_data, dtype=nn.DTYPE_TO_NUMPY.get(self.dtype, out_data.dtype))
        return {"tensor": Tensor(*out_data.shape, dtype=self.dtype, data=out_data), "parameters": None}
    def forward_(self, cond, x, y):
        try: shape = np.broadcast_shapes(cond.size, x.size, y.size)
        except: shape = x.size
        return {"tensor": Tensor_(*shape, dtype=self.dtype), "parameters": None}


class BitwiseAnd(Ops):
    def __init__(self, inputs, outputs, dtype="int32", version="18"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, a, b):
        return {"tensor": self._execute_binary(a, b, "bitwise_and_forward"), "parameters": None}
    def forward_(self, a, b):
        try: shape = np.broadcast_shapes(a.size, b.size)
        except: shape = a.size
        return {"tensor": Tensor_(*shape, dtype=self.dtype), "parameters": None}


class BitwiseOr(Ops):
    def __init__(self, inputs, outputs, dtype="int32", version="18"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, a, b):
        return {"tensor": self._execute_binary(a, b, "bitwise_or_forward"), "parameters": None}
    def forward_(self, a, b):
        try: shape = np.broadcast_shapes(a.size, b.size)
        except: shape = a.size
        return {"tensor": Tensor_(*shape, dtype=self.dtype), "parameters": None}


class BitwiseXor(Ops):
    def __init__(self, inputs, outputs, dtype="int32", version="18"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, a, b):
        return {"tensor": self._execute_binary(a, b, "bitwise_xor_forward"), "parameters": None}
    def forward_(self, a, b):
        try: shape = np.broadcast_shapes(a.size, b.size)
        except: shape = a.size
        return {"tensor": Tensor_(*shape, dtype=self.dtype), "parameters": None}


class BitwiseNot(Ops):
    def __init__(self, inputs, outputs, dtype="int32", version="18"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x):
        return {"tensor": self._execute_unary(x, "bitwise_not_forward"), "parameters": None}
    def forward_(self, x):
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class BitShift(Ops):
    def __init__(self, inputs, outputs, direction="LEFT", dtype="int32", version="11"):
        super().__init__(inputs, outputs)
        self.direction = direction.upper()
        self.direction_int = 0 if self.direction == "LEFT" else 1
        self.dtype = dtype
        self.version = version

        if self.lib:
            self.lib.bit_shift_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor), ctypes.c_int
            ]

    def forward(self, a, b):
        out_tensor = self._execute_binary_custom(a, b)
        return {"tensor": out_tensor, "parameters": None}

    def _execute_binary_custom(self, input_a, input_b):
        try:
            a_bc, b_bc = np.broadcast_arrays(input_a.data, input_b.data)
        except ValueError as e:
            raise e

        out_shape = a_bc.shape
        out_dtype = self.dtype

        a_c = self._borrow_ctensor(a_bc, input_a.dtype)
        b_c = self._borrow_ctensor(b_bc, input_b.dtype)
        out_data, output_c = self._alloc_output_ctensor(out_shape, out_dtype)
        self.lib.bit_shift_forward(a_c, b_c, output_c, ctypes.c_int(self.direction_int))

        return Tensor(*out_shape, dtype=out_dtype, data=out_data)

    def forward_(self, a, b):
        try: shape = np.broadcast_shapes(a.size, b.size)
        except: shape = a.size
        return {"tensor": Tensor_(*shape, dtype=self.dtype), "parameters": None}
