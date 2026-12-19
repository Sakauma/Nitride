from .common import *

class Elu(Ops):
    def __init__(self, inputs, outputs, alpha=1.0, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.alpha = alpha
        self.dtype = dtype
        self.version = version
        if self.lib: self.lib.elu_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_float]

    def forward(self, x):
        out_tensor = Tensor(*x.size, dtype=self.dtype)
        x_c = self._numpy_to_ctensor(x.data, x.dtype)
        out_c = self._numpy_to_ctensor(out_tensor.data, self.dtype)
        self.lib.elu_forward(x_c, out_c, ctypes.c_float(self.alpha))
        out_tensor.data = self._ctensor_to_numpy(out_c, self.dtype)
        self.lib.free_tensor(x_c); self.lib.free_tensor(out_c)
        return {"tensor": out_tensor, "parameters": None}

    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Selu(Ops):
    def __init__(self, inputs, outputs, alpha=1.67326319217681884765625, gamma=1.05070102214813232421875, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.alpha = alpha
        self.gamma = gamma
        self.dtype = dtype
        self.version = version
        if self.lib: self.lib.selu_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_float, ctypes.c_float]

    def forward(self, x):
        out_tensor = Tensor(*x.size, dtype=self.dtype)
        x_c = self._numpy_to_ctensor(x.data, x.dtype)
        out_c = self._numpy_to_ctensor(out_tensor.data, self.dtype)
        self.lib.selu_forward(x_c, out_c, ctypes.c_float(self.alpha), ctypes.c_float(self.gamma))
        out_tensor.data = self._ctensor_to_numpy(out_c, self.dtype)
        self.lib.free_tensor(x_c); self.lib.free_tensor(out_c)
        return {"tensor": out_tensor, "parameters": None}

    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class LeakyRelu(Ops):
    def __init__(self, inputs, outputs, alpha=0.01, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.alpha = alpha
        self.dtype = dtype
        self.version = version
        if self.lib: self.lib.leaky_relu_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_float]

    def forward(self, x):
        out_tensor = Tensor(*x.size, dtype=self.dtype)
        x_c = self._numpy_to_ctensor(x.data, x.dtype)
        out_c = self._numpy_to_ctensor(out_tensor.data, self.dtype)
        self.lib.leaky_relu_forward(x_c, out_c, ctypes.c_float(self.alpha))
        out_tensor.data = self._ctensor_to_numpy(out_c, self.dtype)
        self.lib.free_tensor(x_c); self.lib.free_tensor(out_c)
        return {"tensor": out_tensor, "parameters": None}

    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class ThresholdedRelu(Ops):
    def __init__(self, inputs, outputs, alpha=1.0, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.alpha = alpha
        self.dtype = dtype
        self.version = version
        if self.lib: self.lib.thresholded_relu_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_float]

    def forward(self, x):
        out_tensor = Tensor(*x.size, dtype=self.dtype)
        x_c = self._numpy_to_ctensor(x.data, x.dtype)
        out_c = self._numpy_to_ctensor(out_tensor.data, self.dtype)
        self.lib.thresholded_relu_forward(x_c, out_c, ctypes.c_float(self.alpha))
        out_tensor.data = self._ctensor_to_numpy(out_c, self.dtype)
        self.lib.free_tensor(x_c); self.lib.free_tensor(out_c)
        return {"tensor": out_tensor, "parameters": None}

    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class HardSigmoid(Ops):
    def __init__(self, inputs, outputs, alpha=0.2, beta=0.5, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.alpha = alpha
        self.beta = beta
        self.dtype = dtype
        self.version = version
        if self.lib: self.lib.hard_sigmoid_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_float, ctypes.c_float]

    def forward(self, x):
        out_tensor = Tensor(*x.size, dtype=self.dtype)
        x_c = self._numpy_to_ctensor(x.data, x.dtype)
        out_c = self._numpy_to_ctensor(out_tensor.data, self.dtype)
        self.lib.hard_sigmoid_forward(x_c, out_c, ctypes.c_float(self.alpha), ctypes.c_float(self.beta))
        out_tensor.data = self._ctensor_to_numpy(out_c, self.dtype)
        self.lib.free_tensor(x_c); self.lib.free_tensor(out_c)
        return {"tensor": out_tensor, "parameters": None}

    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Celu(Ops):
    def __init__(self, inputs, outputs, alpha=1.0, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.alpha = alpha
        self.dtype = dtype
        self.version = version
        if self.lib: self.lib.celu_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_float]

    def forward(self, x):
        out_tensor = Tensor(*x.size, dtype=self.dtype)
        x_c = self._numpy_to_ctensor(x.data, x.dtype)
        out_c = self._numpy_to_ctensor(out_tensor.data, self.dtype)
        self.lib.celu_forward(x_c, out_c, ctypes.c_float(self.alpha))
        out_tensor.data = self._ctensor_to_numpy(out_c, self.dtype)
        self.lib.free_tensor(x_c); self.lib.free_tensor(out_c)
        return {"tensor": out_tensor, "parameters": None}

    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Shrink(Ops):
    def __init__(self, inputs, outputs, bias=0.0, lambd=0.5, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.bias = bias
        self.lambd = lambd
        self.dtype = dtype
        self.version = version
        if self.lib: self.lib.shrink_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_float, ctypes.c_float]

    def forward(self, x):
        out_tensor = Tensor(*x.size, dtype=self.dtype)
        x_c = self._numpy_to_ctensor(x.data, x.dtype)
        out_c = self._numpy_to_ctensor(out_tensor.data, self.dtype)
        self.lib.shrink_forward(x_c, out_c, ctypes.c_float(self.bias), ctypes.c_float(self.lambd))
        out_tensor.data = self._ctensor_to_numpy(out_c, self.dtype)
        self.lib.free_tensor(x_c); self.lib.free_tensor(out_c)
        return {"tensor": out_tensor, "parameters": None}

    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Softplus(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x): return {"tensor": self._execute_unary(x, "softplus_forward"), "parameters": None}
    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Softsign(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x): return {"tensor": self._execute_unary(x, "softsign_forward"), "parameters": None}
    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class HardSwish(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x): return {"tensor": self._execute_unary(x, "hard_swish_forward"), "parameters": None}
    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Swish(Ops):
    def __init__(self, inputs, outputs, alpha=1.0, dtype="float32", version="24"):
        super().__init__(inputs, outputs)
        self.alpha = alpha
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.swish_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_float
            ]

    def forward(self, x):
        out_tensor = Tensor(*x.size, dtype=self.dtype)
        x_c = self._numpy_to_ctensor(x.data, x.dtype)
        out_c = self._numpy_to_ctensor(out_tensor.data, self.dtype)
        self.lib.swish_forward(x_c, out_c, ctypes.c_float(self.alpha))
        out_tensor.data = self._ctensor_to_numpy(out_c, self.dtype)
        self.lib.free_tensor(x_c); self.lib.free_tensor(out_c)
        return {"tensor": out_tensor, "parameters": None}

    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Acos(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x): return {"tensor": self._execute_unary(x, "acos_forward"), "parameters": None}
    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Asin(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x): return {"tensor": self._execute_unary(x, "asin_forward"), "parameters": None}
    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Cosh(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x): return {"tensor": self._execute_unary(x, "cosh_forward"), "parameters": None}
    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Sinh(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x): return {"tensor": self._execute_unary(x, "sinh_forward"), "parameters": None}
    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Asinh(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x): return {"tensor": self._execute_unary(x, "asinh_forward"), "parameters": None}
    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Acosh(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x): return {"tensor": self._execute_unary(x, "acosh_forward"), "parameters": None}
    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Atanh(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x): return {"tensor": self._execute_unary(x, "atanh_forward"), "parameters": None}
    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Gelu(Ops):
    def __init__(self, inputs, outputs, approximate="none", dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.approximate = (approximate or "none").lower()
        if self.approximate not in {"none", "tanh"}:
            raise ValueError(f"Gelu approximate must be 'none' or 'tanh', got {approximate!r}")
        self.dtype = dtype
        self.version = version
        self._gelu_mode_func = None
        if self.lib:
            try:
                self._gelu_mode_func = self.lib.gelu_forward_mode
                self._gelu_mode_func.argtypes = [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int
                ]
            except AttributeError:
                self._gelu_mode_func = None
    def forward(self, x):
        if self.approximate == "none":
            return {"tensor": self._execute_unary(x, "gelu_forward"), "parameters": None}

        if self._gelu_mode_func is None:
            values = _tensor_data_as_numeric(x).astype(np.float64, copy=False)
            out_data = 0.5 * values * (
                1.0 + np.tanh(0.7978845608028654 * (values + 0.044715 * values * values * values))
            )
            return {
                "tensor": Tensor(*x.size, dtype=self.dtype, data=_cast_numeric_to_dtype(out_data, self.dtype)),
                "parameters": None,
            }

        out_tensor = Tensor(*x.size, dtype=self.dtype)
        x_c = self._numpy_to_ctensor(x.data, x.dtype)
        out_c = self._numpy_to_ctensor(out_tensor.data, self.dtype)
        self._gelu_mode_func(x_c, out_c, ctypes.c_int(1))
        out_tensor.data = self._ctensor_to_numpy(out_c, self.dtype)
        self.lib.free_tensor(x_c); self.lib.free_tensor(out_c)
        return {"tensor": out_tensor, "parameters": None}
    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Mish(Ops):
    def __init__(self, inputs, outputs, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = version
    def forward(self, x): return {"tensor": self._execute_unary(x, "mish_forward"), "parameters": None}
    def forward_(self, x): return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class Binarizer(Ops):
    def __init__(self, inputs, outputs, threshold=0.0, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.threshold = threshold
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.binarizer_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_float]

    def forward(self, x):
        out_tensor = Tensor(*x.size, dtype=self.dtype)
        x_c = self._numpy_to_ctensor(x.data, x.dtype)
        out_c = self._numpy_to_ctensor(out_tensor.data, self.dtype)

        self.lib.binarizer_forward(x_c, out_c, ctypes.c_float(self.threshold))

        out_tensor.data = self._ctensor_to_numpy(out_c, self.dtype)
        self.lib.free_tensor(x_c); self.lib.free_tensor(out_c)
        return {"tensor": out_tensor, "parameters": None}

    def forward_(self, x):
        return {"tensor": Tensor_(*x.size, dtype=self.dtype), "parameters": None}


class DynamicQuantizeLinear(Ops):
    def __init__(self, inputs, outputs, dtype="uint8", version="17"):
        super().__init__(inputs, outputs)
        self.dtype = "uint8"
        self.version = version
        if self.lib:
            self.lib.dynamic_quantize_linear_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)
            ]

    def forward(self, x):
        y = Tensor(*x.size, dtype="uint8")
        y_scale = Tensor(dtype="float32")
        y_zp = Tensor(dtype="uint8")

        x_c = self._numpy_to_ctensor(x.data, x.dtype)
        y_c = self._numpy_to_ctensor(y.data, "uint8")
        scale_c = self._numpy_to_ctensor(y_scale.data, "float32")
        zp_c = self._numpy_to_ctensor(y_zp.data, "uint8")

        self.lib.dynamic_quantize_linear_forward(x_c, y_c, scale_c, zp_c)

        y.data = self._ctensor_to_numpy(y_c, "uint8")
        y_scale.data = self._ctensor_to_numpy(scale_c, "float32")
        y_zp.data = self._ctensor_to_numpy(zp_c, "uint8")

        self.lib.free_tensor(x_c); self.lib.free_tensor(y_c); self.lib.free_tensor(scale_c); self.lib.free_tensor(zp_c)

        return {"tensor": [y, y_scale, y_zp], "parameters": None}

    def forward_(self, x):
        return {
            "tensor": [Tensor_(*x.size, dtype="uint8"), Tensor_(dtype="float32"), Tensor_(dtype="uint8")],
            "parameters": None
        }


class SwiGLU(Ops):
    def __init__(self, inputs, outputs, alpha=1.0, dtype="float32", version="28"):
        super().__init__(inputs, outputs)
        self.alpha = 1.0 if alpha is None else float(alpha)
        self.dtype = dtype
        self.version = version
        self._has_swiglu_c = False
        if self.lib and hasattr(self.lib, "swiglu_forward"):
            self.lib.swiglu_forward.argtypes = [
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.c_float,
            ]
            self._has_swiglu_c = True
        self._has_gated_split_c = False
        if self.lib and hasattr(self.lib, "gated_act_split_forward"):
            self.lib.gated_act_split_forward.argtypes = [
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
            ]
            self._has_gated_split_c = True

    def _validate_inputs(self, a, b):
        if tuple(a.size) != tuple(b.size):
            raise ValueError(
                f"SwiGLU requires inputs A and B to have identical shapes (no broadcasting), "
                f"got {a.size} and {b.size}"
            )
        if a.dtype != b.dtype:
            raise ValueError(
                f"SwiGLU requires inputs A and B to have identical dtypes, got {a.dtype} and {b.dtype}"
            )

    def forward(self, a, b=None):
        if b is None:
            if len(a.size) < 1 or int(a.size[-1]) % 2 != 0:
                raise ValueError(f"Single-input SwiGLU requires even last dim, got {a.size}")
            out_dtype = self.dtype or a.dtype
            half_d = int(a.size[-1]) // 2
            out_shape = tuple(int(d) for d in a.size[:-1]) + (half_d,)
            if self._has_gated_split_c and a.dtype in nn.DTYPE_MAP and out_dtype in nn.DTYPE_MAP:
                a_c = self._borrow_ctensor(a.data, a.dtype)
                out_data, out_c = self._alloc_output_ctensor(out_shape, out_dtype)
                self.lib.gated_act_split_forward(a_c, out_c, ctypes.c_int(0), ctypes.c_int(0), ctypes.c_float(self.alpha))
                return {"tensor": Tensor(*out_shape, dtype=out_dtype, data=out_data), "parameters": None}
            full_num = _tensor_data_as_numeric(a).astype(np.float64, copy=False)
            g_num, u_num = full_num[..., :half_d], full_num[..., half_d:]
            z = self.alpha * g_num
            sig = 1.0 / (1.0 + np.exp(-np.clip(z, -700.0, 700.0)))
            out_data = _cast_numeric_to_dtype((g_num * sig) * u_num, out_dtype)
            return {"tensor": Tensor(*out_shape, dtype=out_dtype, data=out_data), "parameters": None}
        self._validate_inputs(a, b)
        out_dtype = self.dtype or a.dtype
        out_shape = tuple(a.size)
        if self._has_swiglu_c and a.dtype in nn.DTYPE_MAP and out_dtype in nn.DTYPE_MAP:
            a_c = self._borrow_ctensor(a.data, a.dtype)
            b_c = self._borrow_ctensor(b.data, b.dtype)
            out_data, out_c = self._alloc_output_ctensor(out_shape, out_dtype)
            self.lib.swiglu_forward(a_c, b_c, out_c, ctypes.c_float(self.alpha))
            return {"tensor": Tensor(*out_shape, dtype=out_dtype, data=out_data), "parameters": None}

        a_num = _tensor_data_as_numeric(a).astype(np.float64, copy=False)
        b_num = _tensor_data_as_numeric(b).astype(np.float64, copy=False)
        z = self.alpha * a_num
        sig = np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-np.clip(z, -700.0, 700.0))), np.exp(np.clip(z, -700.0, 0.0)) / (1.0 + np.exp(np.clip(z, -700.0, 0.0))))
        sig_q = _tensor_data_as_numeric(Tensor(*out_shape, dtype=out_dtype, data=_cast_numeric_to_dtype(sig, out_dtype))).astype(np.float64)
        swish_q = _tensor_data_as_numeric(Tensor(*out_shape, dtype=out_dtype, data=_cast_numeric_to_dtype(a_num * sig_q, out_dtype))).astype(np.float64)
        out_data = _cast_numeric_to_dtype(swish_q * b_num, out_dtype)
        return {"tensor": Tensor(*out_shape, dtype=out_dtype, data=out_data), "parameters": None}

    def forward_(self, a, b=None):
        if b is None:
            out_dtype = self.dtype or a.dtype
            last_d = (a.size[-1] // 2) if (a.size and a.size[-1] is not None) else None
            return {"tensor": Tensor_(*(tuple(a.size[:-1]) + (last_d,)), dtype=out_dtype), "parameters": None}
        if a.size is not None and b.size is not None and all(s is not None for s in a.size) and all(s is not None for s in b.size):
            if tuple(a.size) != tuple(b.size):
                raise ValueError(
                    f"SwiGLU requires inputs A and B to have identical shapes, got {a.size} and {b.size}"
                )
        if a.dtype != b.dtype:
            raise ValueError(f"SwiGLU requires inputs A and B to have identical dtypes, got {a.dtype} and {b.dtype}")
        out_dtype = self.dtype or a.dtype
        return {"tensor": Tensor_(*a.size, dtype=out_dtype), "parameters": None}
