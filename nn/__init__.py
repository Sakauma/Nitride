from collections import OrderedDict
import ctypes
import numpy as np
from typing import List, Union
import os
from pathlib import Path
import nn
from nn.cuda_backend import (
    cuda_device_count,
    cuda_gdn_wy_reset_stats,
    cuda_gdn_wy_set_policy,
    cuda_gdn_wy_stats,
    cuda_nsa_reset_stats,
    cuda_nsa_set_policy,
    cuda_nsa_int4_reset_stats, cuda_nsa_int4_stats, cuda_nsa_stats,
    cuda_vision_tc_reset_stats, cuda_vision_tc_set_policy, cuda_vision_tc_stats,
    cuda_is_available,
    cuda_is_simulated,
    cuda_reset_pool,
    cuda_reset_stats,
    cuda_runtime_stats,
    cuda_synchronize,
    get_backend_lib_for_device,
    get_default_device,
    load_cuda_backend,
    normalize_device_spec,
    pin_tensor_to_cuda,
    set_default_device,
    unload_cuda_backend,
)

def _default_tensor_ops_lib_path():
    package_lib = Path(__file__).resolve().with_name("tensor_ops.so")
    repo_lib = Path(__file__).resolve().parent.parent / "tensor_ops.so"
    for candidate in (package_lib, repo_lib):
        if candidate.exists():
            return str(candidate)
    return str(repo_lib)


TENSOR_OPS_LIB_PATH = os.environ.get("TENSOR_OPS_LIB", _default_tensor_ops_lib_path())

class CTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("shape", ctypes.POINTER(ctypes.c_int)),
        ("ndim", ctypes.c_int),
        ("size", ctypes.c_size_t),
        ("dtype", ctypes.c_int)
    ]

DTYPE_MAP = {
    "float8_e4m3": 0,
    "float8_e5m2": 1,
    "float16": 2,
    "bfloat16": 3,
    "float32": 4,
    "float64": 5,
    "int4": 6,
    "int8": 7,
    "uint8": 8,
    "int16": 9,
    "int32": 10,
    "int64": 11,
    "uint16": 12,
    "uint32": 13,
    "uint64": 14,
    "bool": 15,
    "complex64": 16,
    "complex128": 17,
    "float8_e4m3fnuz": 18,
    "float8_e5m2fnuz": 19,
    "uint4": 20,
    "int2": 21,
    "uint2": 22,
    "float4_e2m1": 23,
    "float8_e8m0": 24,
}

DTYPE_TO_NUMPY = {
    "float8_e4m3": np.uint8,
    "float8_e5m2": np.uint8,
    "float8_e4m3fnuz": np.uint8,
    "float8_e5m2fnuz": np.uint8,
    "float16": np.float16,
    "bfloat16": np.uint16,
    "float32": np.float32,
    "float64": np.float64,
    "int4": np.int8,
    "uint4": np.uint8,
    "int2": np.int8,
    "uint2": np.uint8,
    "float4_e2m1": np.uint8,
    "float8_e8m0": np.uint8,
    "int8": np.int8,
    "uint8": np.uint8,
    "uint16": np.uint16,
    "uint32": np.uint32,
    "uint64": np.uint64,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
    "bool": np.bool_,
    "string": np.str_,
    "complex64": np.complex64,
    "complex128": np.complex128,
}

NUMPY_TO_DTYPE = {
    np.float16: "float16",
    np.float32: "float32",
    np.float64: "float64",
    np.int8: "int8",
    np.uint8: "uint8",
    np.uint16: "uint16",
    np.uint32: "uint32",
    np.uint64: "uint64",
    np.int16: "int16",
    np.int32: "int32",
    np.int64: "int64",
    np.bool_: "bool",
    np.str_: "string",
    np.complex64: "complex64",
    np.complex128: "complex128",
}

try:
    import ml_dtypes as _ml_dtypes
    _ML_DTYPE_TO_LOGICAL = {
        _ml_dtypes.bfloat16: "bfloat16",
        _ml_dtypes.float8_e4m3fn: "float8_e4m3",
        _ml_dtypes.float8_e4m3fnuz: "float8_e4m3fnuz",
        _ml_dtypes.float8_e5m2: "float8_e5m2",
        _ml_dtypes.float8_e5m2fnuz: "float8_e5m2fnuz",
        _ml_dtypes.int4: "int4",
        _ml_dtypes.uint4: "uint4",
    }
    for _attr_name, _logical in (
        ("float4_e2m1fn", "float4_e2m1"),
        ("float8_e8m0fnu", "float8_e8m0"),
        ("int2", "int2"),
        ("uint2", "uint2"),
    ):
        if hasattr(_ml_dtypes, _attr_name):
            _ML_DTYPE_TO_LOGICAL[getattr(_ml_dtypes, _attr_name)] = _logical
    NUMPY_TO_DTYPE.update(_ML_DTYPE_TO_LOGICAL)
    _LOGICAL_TO_ML_DTYPE = {v: np.dtype(k) for k, v in _ML_DTYPE_TO_LOGICAL.items()}
except ImportError:
    _ml_dtypes = None
    _LOGICAL_TO_ML_DTYPE = {}


def _encode_f32_to_bf16_uint16(values):
    data = np.asarray(values, dtype=np.float32)
    bits = data.view(np.uint32)
    lsb = (bits >> 16) & 1
    guard = (bits >> 15) & 1
    sticky = (bits & 0x7FFF) != 0
    rounded = bits + ((guard & (sticky | lsb)).astype(np.uint32) << 16)
    nan_qbits = ((bits >> 16) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(np.isnan(data), nan_qbits, (rounded >> 16).astype(np.uint16)).astype(np.uint16)


def normalize_onnx_array_to_storage(arr, dtype: str) -> np.ndarray:
    a = arr if isinstance(arr, np.ndarray) else np.array(arr, copy=False)
    target_np = DTYPE_TO_NUMPY.get(dtype)
    if target_np is None:
        return np.ascontiguousarray(a)
    target_dt = np.dtype(target_np)

    if dtype == "bfloat16":
        if a.dtype == np.dtype(np.uint16):
            return np.ascontiguousarray(a)
        if a.dtype.name == "bfloat16" and a.dtype.itemsize == 2:
            return np.ascontiguousarray(a).view(np.uint16)
        return np.ascontiguousarray(_encode_f32_to_bf16_uint16(a))

    if dtype in {"float8_e4m3", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz", "float4_e2m1", "float8_e8m0"}:
        if a.dtype == np.dtype(np.uint8):
            return np.ascontiguousarray(a)
        if a.dtype.itemsize == 1 and (a.dtype.name.startswith("float8_") or a.dtype.name.startswith("float4_")):
            return np.ascontiguousarray(a).view(np.uint8)
        if dtype in _LOGICAL_TO_ML_DTYPE:
            return np.ascontiguousarray(a.astype(_LOGICAL_TO_ML_DTYPE[dtype])).view(np.uint8)
        return np.ascontiguousarray(a, dtype=np.uint8)

    if dtype in {"int4", "int2"}:
        if a.dtype == np.dtype(np.int8):
            return np.ascontiguousarray(a)
        if a.dtype.name in {"int4", "int2"}:
            return np.ascontiguousarray(a.astype(np.int8))
        if a.dtype == np.dtype(np.uint8):
            bits = 4 if dtype == "int4" else 2
            mask = (1 << bits) - 1
            sign_bit = 1 << (bits - 1)
            raw = (a & mask).astype(np.int16)
            signed = ((raw ^ sign_bit) - sign_bit).astype(np.int8)
            return np.ascontiguousarray(signed)
        return np.ascontiguousarray(a, dtype=np.int8)

    if dtype in {"uint4", "uint2"}:
        if a.dtype == np.dtype(np.uint8):
            return np.ascontiguousarray(a)
        return np.ascontiguousarray(a.astype(np.uint8))

    if dtype == "string":
        return np.ascontiguousarray(a.astype(np.str_, copy=False))

    if a.dtype == target_dt and a.flags["C_CONTIGUOUS"]:
        return a
    return np.ascontiguousarray(a, dtype=target_dt)


def storage_to_onnx_array(arr, dtype: str) -> np.ndarray:
    storage = normalize_onnx_array_to_storage(arr, dtype)
    if dtype in _LOGICAL_TO_ML_DTYPE:
        ml_dt = _LOGICAL_TO_ML_DTYPE[dtype]
        if dtype in {"int4", "int2", "uint4", "uint2"}:
            return storage.astype(ml_dt)
        return storage.view(ml_dt)
    return storage

NUMPY_TO_DTYPE[np.dtype('intc').type] = "int32" if np.dtype('intc').itemsize == 4 else "int64"
if hasattr(np, 'uint32'):
    NUMPY_TO_DTYPE[np.uint32] = "uint32"
if hasattr(np, 'uint64'):
    NUMPY_TO_DTYPE[np.uint64] = "uint64"

onnx_dtype_mapping = {
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    8: "string",
    9: "bool",
    10: "float16",
    11: "float64",
    12: "uint32",
    13: "uint64",
    14: "complex64",
    15: "complex128",
    16: "bfloat16",
    17: "float8_e4m3",
    18: "float8_e4m3fnuz",
    19: "float8_e5m2",
    20: "float8_e5m2fnuz",
    21: "uint4",
    22: "int4",
    23: "float4_e2m1",
    24: "float8_e8m0",
    25: "uint2",
    26: "int2",
}

class Tensor:

    def __init__(self, *size, dtype="float32", data=None):

        if len(size) == 1 and isinstance(size[0], list):
            self.size = size[0]
        else:
            self.size = size

        self.data_size = 1
        for s in self.size:
            self.data_size *= s
        self.dtype = dtype

        if data is not None:
            self.data = data
        else:
            np_dtype = DTYPE_TO_NUMPY.get(dtype, np.float32)
            self.data = np.zeros(self.size, dtype=np_dtype)

class Tensor_:

    def __init__(self, *size, dtype="float32", rank_known=True):
        if not rank_known:
            if size:
                raise ValueError("unknown-rank Tensor_ cannot declare dimensions")
            self.size = None
        elif len(size) == 1 and isinstance(size[0], list):
            self.size = size[0]
        else:
            self.size = size

        self.data_size = None
        if self.size is not None and all(s is not None for s in self.size):
            self.data_size = 1
            for s in self.size:
                self.data_size *= s
        self.dtype = dtype

    @classmethod
    def metadata_like(cls, tensor, dtype=None):
        output_dtype = dtype or tensor.dtype
        if tensor.size is None:
            return cls(dtype=output_dtype, rank_known=False)
        return cls(*tensor.size, dtype=output_dtype)

    def require_known_rank(self, context="operation"):
        if self.size is None:
            raise ValueError(f"{context} requires a statically known input rank")
        return self.size

    def require_concrete_shape(self, context="operation"):
        shape = self.require_known_rank(context)
        unknown_dims = [index for index, size in enumerate(shape) if size is None]
        if unknown_dims:
            raise ValueError(
                f"{context} requires concrete input dimensions; "
                f"unknown dimension(s): {unknown_dims}"
            )
        return shape

    def __repr__(self):
        return f"Tensor_(size={self.size!r}, dtype={self.dtype!r})"


class Sequence_:

    def __init__(self, element, length=None):
        self.element = element
        self.length = length

    def __repr__(self):
        return f"Sequence_(element={self.element!r}, length={self.length!r})"


class Optional_:

    def __init__(self, element, present=None):
        if present not in (None, False, True):
            raise ValueError("optional presence must be True, False, or None")
        self.element = element
        self.present = present

    def __repr__(self):
        return f"Optional_(element={self.element!r}, present={self.present!r})"

class Ops:
    _lib = None
    _lib_initialized = False

    @classmethod
    def _get_lib(cls):
        if cls._lib is None:
            if not os.path.exists(TENSOR_OPS_LIB_PATH):
                raise FileNotFoundError(
                    f"C backend library not found: {TENSOR_OPS_LIB_PATH}. Run `make` first."
                )
            cls._lib = ctypes.CDLL(TENSOR_OPS_LIB_PATH)

            cls._lib.create_tensor.restype = ctypes.POINTER(CTensor)

            cls._lib.create_tensor.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
            cls._lib.free_tensor.argtypes = [ctypes.POINTER(CTensor)]
            cls._lib.relu_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]
            cls._lib.cos_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]
            cls._lib.abs_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]
            cls._lib.add_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]
            cls._lib.sub_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]
            cls._lib.mul_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]
            cls._lib.div_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]
            cls._lib.quantize_linear_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]
            try:
                cls._lib.quantize_linear_forward_precision.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int]
            except AttributeError:
                pass
            try:
                cls._lib.quantize_linear_forward_precision_saturate.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_int]
            except AttributeError:
                pass
            cls._lib.dequantize_linear_forward.argtypes = [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor)]
            for _opt_sym, _opt_args in (
                ("cast_with_options_forward", [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_int]),
                ("space_to_depth_mode_forward", [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_int]),
                ("range_stash_forward", [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int]),
                ("swiglu_forward", [ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_float]),
                ("causal_conv_with_state_forward", [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int
                ]),
                ("linear_attention_forward", [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int
                ]),
                ("attention_ext_forward", [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_float,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
                ]),
                ("resize_ext_forward", [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_int
                ]),
                ("gemm_relu_forward", [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.POINTER(CTensor), ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int
                ]),
                ("add_rms_norm_forward", [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_float
                ]),
                ("add_layer_norm_forward", [
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                    ctypes.c_int, ctypes.c_float
                ]),
                ("split_last_dim_forward", [
                    ctypes.POINTER(CTensor), ctypes.POINTER(ctypes.POINTER(CTensor)),
                    ctypes.POINTER(ctypes.c_int), ctypes.c_int
                ]),
            ):
                if hasattr(cls._lib, _opt_sym):
                    getattr(cls._lib, _opt_sym).argtypes = _opt_args

            cls._lib.init_cos_lut.argtypes = []
            cls._lib.init_cos_lut()
            cls._lib_initialized = True

        return cls._lib

    def __init__(self, inputs, outputs):
        self.inputs = inputs
        self.outputs = outputs
        self.parameters = {}
        self.name = None
        base_lib = self._get_lib()
        def_dev = get_default_device()
        if base_lib is not None and def_dev != "cpu":
            self.lib, self.device = get_backend_lib_for_device(def_dev, base_lib, CTensor)
        else:
            self.lib = base_lib
            self.device = "cpu"

    def _execute_unary(self, input_tensor, c_func_name):
        out_dtype = self.dtype if self.dtype else input_tensor.dtype
        if input_tensor.dtype in {"complex64", "complex128"}:
            arr = np.asarray(input_tensor.data)
            if c_func_name == "neg_forward":
                res = -arr
            elif c_func_name == "abs_forward":
                res = np.abs(arr)
            elif c_func_name == "reciprocal_forward":
                res = np.reciprocal(arr)
            elif c_func_name == "exp_forward":
                res = np.exp(arr)
            elif c_func_name == "log_forward":
                res = np.log(arr)
            elif c_func_name == "sqrt_forward":
                res = np.sqrt(arr)
            elif c_func_name == "sin_forward":
                res = np.sin(arr)
            elif c_func_name == "cos_forward":
                res = np.cos(arr)
            elif c_func_name == "tan_forward":
                res = np.tan(arr)
            elif c_func_name == "tanh_forward":
                res = np.tanh(arr)
            else:
                res = arr.copy()
            target_np = DTYPE_TO_NUMPY.get(out_dtype, res.dtype)
            res = np.asarray(res, dtype=target_np)
            return Tensor(*input_tensor.size, dtype=out_dtype, data=res)
        input_c = self._borrow_ctensor(input_tensor.data, input_tensor.dtype)
        out_data, output_c = self._alloc_output_ctensor(input_tensor.size, out_dtype)
        getattr(self.lib, c_func_name)(input_c, output_c)
        return Tensor(*input_tensor.size, dtype=out_dtype, data=out_data)

    def _execute_binary(self, input_a, input_b, c_func_name):
        a_raw = input_a.data
        b_raw = input_b.data
        if isinstance(a_raw, np.ndarray) and isinstance(b_raw, np.ndarray) and a_raw.shape == b_raw.shape:
            a_bcast, b_bcast = a_raw, b_raw
        else:
            try:
                a_bcast, b_bcast = np.broadcast_arrays(a_raw, b_raw)
            except ValueError as e:
                print(f"Broadcasting error: {input_a.size} vs {input_b.size}")
                raise e

        out_shape = a_bcast.shape

        if self.dtype:
            out_dtype = self.dtype
        else:
            res_type = np.result_type(a_bcast, b_bcast)
            out_dtype = NUMPY_TO_DTYPE.get(res_type.type, "float32")

        if input_a.dtype in {"complex64", "complex128"} or input_b.dtype in {"complex64", "complex128"}:
            if c_func_name == "add_forward":
                res = np.add(a_bcast, b_bcast)
            elif c_func_name == "sub_forward":
                res = np.subtract(a_bcast, b_bcast)
            elif c_func_name == "mul_forward":
                res = np.multiply(a_bcast, b_bcast)
            elif c_func_name == "div_forward":
                res = np.divide(a_bcast, b_bcast)
            elif c_func_name == "pow_forward":
                res = np.power(a_bcast, b_bcast)
            elif c_func_name == "equal_forward":
                res = np.equal(a_bcast, b_bcast)
            else:
                res = np.asarray(a_bcast)
            target_np = DTYPE_TO_NUMPY.get(out_dtype, res.dtype)
            res = np.asarray(res, dtype=target_np)
            return Tensor(*out_shape, dtype=out_dtype, data=res)

        a_c = self._borrow_ctensor(a_bcast, input_a.dtype)
        b_c = self._borrow_ctensor(b_bcast, input_b.dtype)
        out_data, output_c = self._alloc_output_ctensor(out_shape, out_dtype)
        getattr(self.lib, c_func_name)(a_c, b_c, output_c)
        return Tensor(*out_shape, dtype=out_dtype, data=out_data)

    def _execute_ternary(self, in_a, in_b, in_c, c_func_name, extra_int_arg=None):
        a_raw, b_raw, c_raw = in_a.data, in_b.data, in_c.data
        if (
            isinstance(a_raw, np.ndarray)
            and isinstance(b_raw, np.ndarray)
            and isinstance(c_raw, np.ndarray)
            and a_raw.shape == b_raw.shape == c_raw.shape
        ):
            a_bc, b_bc, c_bc = a_raw, b_raw, c_raw
        else:
            try:
                a_bc, b_bc, c_bc = np.broadcast_arrays(a_raw, b_raw, c_raw)
            except ValueError as e:
                print(f"Broadcasting error in ternary op: {in_a.size}, {in_b.size}, {in_c.size}")
                raise e

        out_shape = a_bc.shape
        out_dtype = self.dtype if self.dtype else "float32"
        a_c = self._borrow_ctensor(a_bc, in_a.dtype)
        b_c = self._borrow_ctensor(b_bc, in_b.dtype)
        c_c = self._borrow_ctensor(c_bc, in_c.dtype)
        out_data, output_c = self._alloc_output_ctensor(out_shape, out_dtype)
        if extra_int_arg is None:
            getattr(self.lib, c_func_name)(a_c, b_c, c_c, output_c)
        else:
            extra_args = extra_int_arg if isinstance(extra_int_arg, (tuple, list)) else (extra_int_arg,)
            getattr(self.lib, c_func_name)(a_c, b_c, c_c, output_c, *[ctypes.c_int(int(arg)) for arg in extra_args])
        return Tensor(*out_shape, dtype=out_dtype, data=out_data)

    def forward(self, input):
        pass

    def forward_(self, input):
        pass

    def _borrow_ctensor(self, arr: np.ndarray, dtype: str) -> ctypes.POINTER(CTensor):
        arr_contig = normalize_onnx_array_to_storage(arr, dtype)
        ndim = arr_contig.ndim
        shape_c = (ctypes.c_int * ndim)(*arr_contig.shape) if ndim > 0 else None
        elem_count = int(arr_contig.size)
        if elem_count == 0:
            dummy = (ctypes.c_uint64 * 1)(0)
            data_ptr = ctypes.addressof(dummy)
        else:
            dummy = None
            data_ptr = int(arr_contig.ctypes.data)
        c_t = CTensor(
            data_ptr,
            ctypes.cast(shape_c, ctypes.POINTER(ctypes.c_int)) if shape_c is not None else ctypes.POINTER(ctypes.c_int)(),
            ndim,
            elem_count,
            DTYPE_MAP[dtype],
        )
        ptr = ctypes.pointer(c_t)
        ptr._keepalive = (c_t, shape_c, arr_contig, dummy)
        return ptr

    def _alloc_output_ctensor(self, out_shape, dtype: str, zero_init: bool = False):
        shape_tuple = tuple(int(d) for d in out_shape)
        np_dtype = DTYPE_TO_NUMPY[dtype]
        out_arr = np.zeros(shape_tuple, dtype=np_dtype) if zero_init else np.empty(shape_tuple, dtype=np_dtype)
        ndim = len(shape_tuple)
        shape_c = (ctypes.c_int * ndim)(*shape_tuple) if ndim > 0 else None
        elem_count = int(out_arr.size)
        if elem_count == 0:
            dummy = (ctypes.c_uint64 * 1)(0)
            data_ptr = ctypes.addressof(dummy)
        else:
            dummy = None
            data_ptr = int(out_arr.ctypes.data)
        c_t = CTensor(
            data_ptr,
            ctypes.cast(shape_c, ctypes.POINTER(ctypes.c_int)) if shape_c is not None else ctypes.POINTER(ctypes.c_int)(),
            ndim,
            elem_count,
            DTYPE_MAP[dtype],
        )
        ptr = ctypes.pointer(c_t)
        ptr._keepalive = (c_t, shape_c, out_arr, dummy)
        return out_arr, ptr

    def _numpy_to_ctensor(self, arr: np.ndarray, dtype: str) -> ctypes.POINTER(CTensor):
        arr_contig = normalize_onnx_array_to_storage(arr, dtype)
        shape = (ctypes.c_int * arr_contig.ndim)(*arr_contig.shape)
        c_tensor = self.lib.create_tensor(shape, arr_contig.ndim, DTYPE_MAP[dtype])
        if not c_tensor:
            raise MemoryError(f"create_tensor returned NULL for shape={arr_contig.shape}, dtype={dtype}")
        data_size = arr_contig.nbytes
        if data_size > 0:
            ctypes.memmove(c_tensor.contents.data, arr_contig.ctypes.data, data_size)
        return c_tensor

    def _ctensor_to_numpy(self, c_tensor: ctypes.POINTER(CTensor), dtype: str) -> np.ndarray:
        if not c_tensor:
            raise MemoryError("_ctensor_to_numpy received NULL CTensor pointer")
        shape = [c_tensor.contents.shape[i] for i in range(c_tensor.contents.ndim)]
        np_dtype = DTYPE_TO_NUMPY[dtype]
        elem_count = int(c_tensor.contents.size)
        if elem_count == 0:
            return np.empty(shape, dtype=np_dtype)
        nbytes = elem_count * np.dtype(np_dtype).itemsize
        arr = np.frombuffer(
            (ctypes.c_byte * nbytes).from_address(c_tensor.contents.data),
            dtype=np_dtype,
        ).reshape(shape)
        return arr.copy()

_UNBOUND_SLOT = object()


def _build_internal_shape_view_step(op, const_by_edge, edge_to_slot, output_name_set):
    if (
        "forward" in op.__dict__
        or len(op.outputs) != 1
        or not op.outputs[0]
        or op.outputs[0] in output_name_set
        or not op.inputs
        or not op.inputs[0]
    ):
        return None

    cls_name = op.__class__.__name__
    data_slot = edge_to_slot[op.inputs[0]]

    if cls_name == "Flatten" and len(op.inputs) == 1:
        def _fast_flatten(x, _op=op):
            out_shape = _op._calc_shape(x.size)
            if x.dtype == _op.dtype and isinstance(x.data, np.ndarray) and x.data.flags["C_CONTIGUOUS"]:
                return Tensor(*out_shape, dtype=_op.dtype, data=x.data.reshape(out_shape))
            return _op.forward(x)
        return _fast_flatten, (data_slot,), False

    if cls_name == "Reshape" and len(op.inputs) == 2 and op.inputs[1]:
        shape_edge = op.inputs[1]
        if shape_edge in const_by_edge:
            fixed_target = const_by_edge[shape_edge].data.astype(np.int64).flatten().tolist()
            def _fast_reshape_const(x, _op=op, _target=fixed_target):
                final_shape = _op._resolve_shape(x.size, _target)
                if x.dtype == _op.dtype and isinstance(x.data, np.ndarray) and x.data.flags["C_CONTIGUOUS"]:
                    return Tensor(*final_shape, dtype=_op.dtype, data=x.data.reshape(final_shape))
                arr = normalize_onnx_array_to_storage(x.data, _op.dtype).reshape(final_shape)
                return Tensor(*final_shape, dtype=_op.dtype, data=arr)
            return _fast_reshape_const, (data_slot,), False

        shape_slot = edge_to_slot[shape_edge]
        def _fast_reshape_dyn(x, shape_t, _op=op):
            target = shape_t.data.astype(np.int64).flatten().tolist()
            final_shape = _op._resolve_shape(x.size, target)
            if x.dtype == _op.dtype and isinstance(x.data, np.ndarray) and x.data.flags["C_CONTIGUOUS"]:
                return Tensor(*final_shape, dtype=_op.dtype, data=x.data.reshape(final_shape))
            return _op.forward(x, shape_t)
        return _fast_reshape_dyn, (data_slot, shape_slot), False

    if cls_name in {"Squeeze", "Unsqueeze"}:
        has_axes_arg = len(op.inputs) >= 2 and bool(op.inputs[1])
        if not has_axes_arg:
            fixed_axes = op.axes
            def _fast_sq_attr(x, _op=op, _axes=fixed_axes):
                out_shape = _op._calc_shape(x.size, _axes)
                if x.dtype == _op.dtype and isinstance(x.data, np.ndarray) and x.data.flags["C_CONTIGUOUS"]:
                    return Tensor(*out_shape, dtype=_op.dtype, data=x.data.reshape(out_shape))
                return _op.forward(x)
            return _fast_sq_attr, (data_slot,), False
        axes_edge = op.inputs[1]
        if axes_edge in const_by_edge:
            fixed_axes = const_by_edge[axes_edge].data.flatten().tolist()
            def _fast_sq_const(x, _op=op, _axes=fixed_axes):
                out_shape = _op._calc_shape(x.size, _axes)
                if x.dtype == _op.dtype and isinstance(x.data, np.ndarray) and x.data.flags["C_CONTIGUOUS"]:
                    return Tensor(*out_shape, dtype=_op.dtype, data=x.data.reshape(out_shape))
                arr = normalize_onnx_array_to_storage(x.data, _op.dtype).reshape(out_shape)
                return Tensor(*out_shape, dtype=_op.dtype, data=arr)
            return _fast_sq_const, (data_slot,), False

    return None


class Graph:

    def __init__(self, ops, input_name, output_name=None, model_name=None, optimize_ir=True, device=None, use_c_vm=True):
        self.input_name = input_name if isinstance(input_name, list) else [input_name]
        self.input_name = [name for name in self.input_name if name]
        if output_name is None:
            self.output_name = []
        elif isinstance(output_name, list):
            self.output_name = [name for name in output_name if name]
        else:
            self.output_name = [output_name] if output_name else []
        self.optimize_ir = bool(optimize_ir)
        self.use_c_vm = bool(use_c_vm)
        self._c_arena_plan_cache = {}
        self._last_arena_stats = None
        self._bound_lib = None
        self._explicit_device = device is not None
        req_dev = get_default_device() if device is None else device
        kind, dev_id = normalize_device_spec(req_dev)
        self.device = (f"cuda:{dev_id}" if dev_id > 0 else "cuda") if kind == "cuda" else "cpu"
        self.ops = OrderedDict()
        self.update(ops)
        self.model_name = model_name

    def _target_backend_lib(self):
        if self._bound_lib is not None:
            return self._bound_lib
        cpu_lib = Ops._get_lib()
        if str(getattr(self, "device", "cpu")).startswith("cuda"):
            target_lib, canonical = get_backend_lib_for_device(self.device, cpu_lib, CTensor)
            self.device = canonical
            self._bound_lib = target_lib
            return target_lib
        self._bound_lib = cpu_lib
        return cpu_lib

    def _apply_device_binding(self):
        self._c_arena_plan_cache.clear()
        self._bound_lib = None
        if not getattr(self, "_explicit_device", False) and getattr(self, "device", "cpu") == "cpu":
            return
        cpu_lib = Ops._get_lib()
        if cpu_lib is None:
            return
        target_lib, canonical = get_backend_lib_for_device(self.device, cpu_lib, CTensor)
        self.device = canonical
        self._bound_lib = target_lib
        seen = set()
        for op in list(self.ops.values()) + list(getattr(self, "_optimized_exec_ops", ())):
            if id(op) in seen:
                continue
            seen.add(id(op))
            op.device = canonical
            if op.lib is not None:
                op.lib = target_lib
        if canonical.startswith("cuda"):
            for slot_val in getattr(self, "_const_slot_template", ()):
                if slot_val is not _UNBOUND_SLOT and hasattr(slot_val, "data") and isinstance(slot_val.data, np.ndarray):
                    if slot_val.dtype in DTYPE_MAP:
                        pin_tensor_to_cuda(slot_val.data)

    def to(self, device):
        self._explicit_device = True
        cpu_lib = Ops._get_lib()
        target_lib, canonical = get_backend_lib_for_device(device, cpu_lib, CTensor)
        self.device = canonical
        self._bound_lib = target_lib
        self._apply_device_binding()
        return self

    def build_int8_calibrator(self, *sample_inputs, **calib_kwargs):
        from nn.trt_calibrator import build_int8_calibrator_for_graph

        samples = list(sample_inputs) if sample_inputs else None
        return build_int8_calibrator_for_graph(self, sample_inputs=samples, **calib_kwargs)

    def compile_tensorrt(self, *sample_inputs, **trt_kwargs):
        from nn.trt_backend import partition_for_tensorrt

        samples = list(sample_inputs) if sample_inputs else None
        return partition_for_tensorrt(self, sample_inputs=samples, **trt_kwargs)

    def export_otplan(self, output_path, *sample_inputs, **otplan_kwargs):
        from nn.otplan import export_graph_to_otplan

        return export_graph_to_otplan(self, output_path, *sample_inputs, **otplan_kwargs)

    def quantize_weights_nbits(self, **quant_kwargs):
        from nn.llm_tools import quantize_graph_weights_nbits

        return quantize_graph_weights_nbits(self, **quant_kwargs)

    def calibrate_awq_and_quantize(self, calibration_batches, **awq_kwargs):
        from nn.vlm_quant_tools import calibrate_awq_scales_and_quantize

        return calibrate_awq_scales_and_quantize(self, calibration_batches, **awq_kwargs)

    def profile_llm(self, **profile_kwargs):
        from nn.llm_tools import profile_llm_graph

        return profile_llm_graph(self, **profile_kwargs)

    def arena_memory_stats(self, *sample_inputs):
        if sample_inputs:
            from nn.c_graph_executor import try_compile_c_arena_plan

            is_cuda = str(getattr(self, "device", "cpu")).startswith("cuda")
            plan = try_compile_c_arena_plan(
                self._optimized_exec_ops,
                self._edge_to_slot,
                self._input_slots,
                self._output_slots,
                self._const_slot_template,
                _UNBOUND_SLOT,
                sample_inputs,
                is_cuda=is_cuda,
            )
            if plan is not None:
                self._last_arena_stats = plan.stats
                return dict(plan.stats)
        if self._last_arena_stats is not None:
            return dict(self._last_arena_stats)
        return {"c_vm_active": False}

    def optimize(self, prune_dead_ops=True):
        from nn.optimizer import optimize_ops_ir

        optimized = optimize_ops_ir(
            list(self.ops.values()),
            self.input_name,
            self.output_name,
            prune_dead_ops=prune_dead_ops,
        )
        self.update(optimized)
        return self

    def update(self, ops):
        ops = list(ops)
        name_dict = {}
        self.ops = OrderedDict()
        accepted_default_edges = set()
        self.output_in_degree = {na: 0 for na in self.input_name}
        produced_edges = []

        for op in ops:
            name = str(op.__class__).split("'")[1].split(".")[-1]
            if name not in name_dict:
                name_dict[name] = 0
            else:
                name_dict[name] += 1

            op_name = op.name or name + ".%d" % name_dict[name]
            if op_name in self.ops:
                suffix = 1
                base_name = op_name
                while f"{base_name}.{suffix}" in self.ops:
                    suffix += 1
                op_name = f"{base_name}.{suffix}"
            op.name = op_name
            self.ops[op.name] = op

            for i in self._op_consumed_edges(op):
                if i and i in self.output_in_degree:
                    self.output_in_degree[i] += 1

            for o in op.outputs:
                if not o:
                    continue
                if o not in self.output_in_degree:
                    self.output_in_degree[o] = 0
                    produced_edges.append(o)
                elif (
                    o in self.input_name
                    and o not in accepted_default_edges
                    and self._is_initializer_default(op)
                ):
                    accepted_default_edges.add(o)
                    continue
                else:
                    raise ValueError(f"output edge name {o} repeat!!!")

        self.default_input_names = [
            name for name in self.input_name if name in accepted_default_edges
        ]

        if not self.output_name:
            self.output_name = [
                edge for edge in produced_edges
                if self.output_in_degree.get(edge, 0) == 0
            ]
        self._compile_execution_plan()

    def _compile_execution_plan(self):
        self._c_arena_plan_cache.clear()
        self._last_arena_stats = None
        self._compiled_output_names = tuple(self.output_name)
        self._has_context_ops = any(
            hasattr(op, "forward_with_context") or bool(getattr(op, "outer_scope_names", None))
            for op in self.ops.values()
        )
        if self._has_context_ops:
            self._optimized_exec_ops = tuple(self.ops.values())
            self._compiled_steps = ()
            self._const_slot_template = ()
            self._edge_to_slot = {}
            self._slot_to_edge = ()
            self._input_slots = ()
            self._output_slots = ()
            return

        if getattr(self, "optimize_ir", True):
            from nn.optimizer import optimize_ops_ir

            exec_ops = optimize_ops_ir(
                list(self.ops.values()),
                self.input_name,
                self.output_name,
                prune_dead_ops=False,
            )
        else:
            exec_ops = list(self.ops.values())
        self._optimized_exec_ops = tuple(exec_ops)
        self._c_vm_eligible = not any(
            "forward" in op.__dict__
            or getattr(op, "is_custom_op", False)
            or getattr(op, "is_trt_subgraph", False)
            or self._is_initializer_default(op)
            for op in exec_ops
        )

        edge_to_slot = {}
        slot_to_edge = []

        def intern_edge(name):
            if name not in edge_to_slot:
                edge_to_slot[name] = len(slot_to_edge)
                slot_to_edge.append(name)
            return edge_to_slot[name]

        for name in self.input_name:
            intern_edge(name)
        for op in exec_ops:
            for i in op.inputs:
                if i:
                    intern_edge(i)
            for o in op.outputs:
                if o:
                    intern_edge(o)
        for name in self.output_name:
            intern_edge(name)

        num_slots = len(slot_to_edge)
        output_name_set = set(self.output_name)
        output_slots = tuple(edge_to_slot[name] for name in self.output_name)
        output_slot_set = set(output_slots)
        const_template = [_UNBOUND_SLOT] * num_slots
        hoisted_const_slots = set()
        const_by_edge = {}
        raw_steps = []

        for op in exec_ops:
            is_overridable = self._is_initializer_default(op)
            is_pure_const = (
                op.__class__.__name__ == "Constant"
                and not op.inputs
                and len(op.outputs) == 1
                and bool(op.outputs[0])
                and hasattr(op, "static_tensor")
                and "forward" not in op.__dict__
            )
            if is_pure_const and not is_overridable and op.outputs[0] not in output_name_set:
                out_edge = op.outputs[0]
                out_s = edge_to_slot[out_edge]
                st = op.static_tensor()
                const_template[out_s] = st
                hoisted_const_slots.add(out_s)
                const_by_edge[out_edge] = st
                continue

            fast_view = _build_internal_shape_view_step(op, const_by_edge, edge_to_slot, output_name_set)
            if fast_view is not None and not is_overridable:
                step_fn, in_slots, has_optional_in = fast_view
            else:
                step_fn = op.forward
                in_slots = tuple(edge_to_slot[na] if na else -1 for na in op.inputs)
                has_optional_in = any(s < 0 for s in in_slots)

            out_slots = tuple(edge_to_slot[na] if na else -1 for na in op.outputs)
            default_static = None
            if is_overridable and is_pure_const and op.outputs[0] not in output_name_set:
                default_static = op.static_tensor()
            raw_steps.append(
                (
                    step_fn,
                    in_slots,
                    has_optional_in,
                    out_slots,
                    len(out_slots) == 1,
                    is_overridable,
                    default_static,
                )
            )

        consumer_steps = [[] for _ in range(num_slots)]
        producer_step = [None] * num_slots
        for step_idx, (_fn, in_slots, _has_opt, out_slots, _single, _is_def, _def_val) in enumerate(raw_steps):
            for s in in_slots:
                if s >= 0:
                    consumer_steps[s].append(step_idx)
            for s in out_slots:
                if s >= 0:
                    producer_step[s] = step_idx

        kills_per_step = [[] for _ in range(len(raw_steps))]
        if raw_steps:
            for s in range(num_slots):
                if s in output_slot_set or s in hoisted_const_slots:
                    continue
                if consumer_steps[s]:
                    kills_per_step[max(consumer_steps[s])].append(s)
                elif producer_step[s] is not None:
                    kills_per_step[producer_step[s]].append(s)

        self._edge_to_slot = edge_to_slot
        self._slot_to_edge = tuple(slot_to_edge)
        self._input_slots = tuple(edge_to_slot[name] for name in self.input_name)
        self._output_slots = output_slots
        self._const_slot_template = tuple(const_template)
        self._compiled_steps = tuple(
            (*step, tuple(kills_per_step[idx]))
            for idx, step in enumerate(raw_steps)
        )
        self._apply_device_binding()

    def _init_edge_data(self, inputs, named_inputs=None):
        named_inputs = dict(named_inputs or {})
        unknown = [name for name in named_inputs if name not in self.input_name]
        if unknown:
            raise ValueError(f"Unknown graph input name(s): {unknown}")

        required_names = [
            name for name in self.input_name if name not in self.default_input_names
        ]
        if len(inputs) == len(self.input_name) and not named_inputs:
            positional_names = list(self.input_name)
        else:
            positional_order = required_names + list(self.default_input_names)
            if len(inputs) > len(positional_order):
                raise ValueError(
                    f"Graph expects at most {len(self.input_name)} inputs, "
                    f"got {len(inputs) + len(named_inputs)}"
                )
            positional_names = positional_order[:len(inputs)]

        edge_data = dict(zip(positional_names, inputs))
        duplicates = [name for name in named_inputs if name in edge_data]
        if duplicates:
            raise ValueError(f"Graph input(s) bound more than once: {duplicates}")
        edge_data.update(named_inputs)

        missing = [name for name in required_names if name not in edge_data]
        if missing:
            if not self.default_input_names and not named_inputs:
                raise ValueError(
                    f"Graph expects {len(self.input_name)} inputs, got {len(inputs)}"
                )
            raise ValueError(f"Missing required graph input(s): {missing}")
        return edge_data

    @staticmethod
    def _is_initializer_default(op):
        return (
            op.__class__.__name__ == "Constant"
            and getattr(op, "is_initializer", False)
            and getattr(op, "is_overridable_initializer", False)
        )

    @classmethod
    def _default_is_overridden(cls, op, edge_data_buffer):
        return (
            cls._is_initializer_default(op)
            and any(name and name in edge_data_buffer for name in op.outputs)
        )

    @staticmethod
    def _unknown_shape_inputs(inputs):
        unknown = []
        for index, value in enumerate(inputs):
            if not isinstance(value, Tensor_):
                continue
            if value.size is None or any(size is None for size in value.size):
                unknown.append((index, value.size))
        return unknown

    @staticmethod
    def _extract_tensor_result(outputs):
        if isinstance(outputs, dict):
            if "tensor" in outputs:
                return outputs["tensor"]
            raise KeyError("operator result dict does not contain 'tensor'")
        return outputs

    @staticmethod
    def _normalize_multi_output(outputs, idx):
        if isinstance(outputs, (list, tuple)):
            if idx < len(outputs):
                return outputs[idx]
            raise IndexError(f"operator returned {len(outputs)} outputs, index {idx} requested")
        if idx == 0:
            return outputs
        raise TypeError(f"operator should return a list/tuple for multiple outputs, got {type(outputs)}")

    @staticmethod
    def _op_consumed_edges(op):
        names = []
        for name in list(op.inputs) + list(getattr(op, "outer_scope_names", [])):
            if name and name not in names:
                names.append(name)
        return names

    def _collect_graph_outputs(self, edge_data_buffer):
        missing = [name for name in self.output_name if name not in edge_data_buffer]
        if missing:
            raise KeyError(f"Graph output(s) not produced: {missing}")
        outputs = [edge_data_buffer[name] for name in self.output_name]
        if len(outputs) == 1:
            return outputs[0]
        return tuple(outputs)

    def _forward_with_edge_dict(self, inputs, named_inputs):
        edge_data_buffer = self._init_edge_data(inputs, named_inputs)
        edge_usage = dict(self.output_in_degree)
        protected_outputs = set(self.output_name)
        outputs = ()

        for op in self.ops.values():
            if self._default_is_overridden(op, edge_data_buffer):
                continue
            op_inputs = tuple(None if not na else edge_data_buffer[na] for na in op.inputs)
            if hasattr(op, "forward_with_context"):
                outputs = self._extract_tensor_result(op.forward_with_context(edge_data_buffer, *op_inputs))
            else:
                outputs = self._extract_tensor_result(op.forward(*op_inputs))

            for inp_na in self._op_consumed_edges(op):
                if inp_na and inp_na in edge_usage:
                    edge_usage[inp_na] -= 1

            for idx, out_na in enumerate(op.outputs):
                if not out_na:
                    continue
                edge_data_buffer[out_na] = (
                    outputs if len(op.outputs) == 1
                    else self._normalize_multi_output(outputs, idx)
                )

            for na in list(edge_data_buffer.keys()):
                if edge_usage.get(na, 0) == 0 and na not in protected_outputs:
                    edge_data_buffer.pop(na)

        return self._collect_graph_outputs(edge_data_buffer)

    def forward(self, *inputs, **named_inputs):
        if self._compiled_output_names != tuple(self.output_name):
            self._compile_execution_plan()
        if self._has_context_ops:
            return self._forward_with_edge_dict(inputs, named_inputs)

        if (
            getattr(self, "use_c_vm", True)
            and getattr(self, "_c_vm_eligible", False)
            and not named_inputs
            and len(inputs) == len(self._input_slots)
            and all(isinstance(t, Tensor) for t in inputs)
        ):
            sig = (self.device, tuple((tuple(t.size), t.dtype) for t in inputs))
            plan = self._c_arena_plan_cache.get(sig)
            if plan is None:
                from nn.c_graph_executor import try_compile_c_arena_plan

                is_cuda = str(getattr(self, "device", "cpu")).startswith("cuda")
                compiled = try_compile_c_arena_plan(
                    self._optimized_exec_ops,
                    self._edge_to_slot,
                    self._input_slots,
                    self._output_slots,
                    self._const_slot_template,
                    _UNBOUND_SLOT,
                    inputs,
                    is_cuda=is_cuda,
                )
                if len(self._c_arena_plan_cache) >= 8:
                    self._c_arena_plan_cache.clear()
                plan = compiled if compiled is not None else False
                self._c_arena_plan_cache[sig] = plan
            if plan:
                c_res = plan.execute(inputs, self._target_backend_lib())
                if c_res is not None:
                    self._last_arena_stats = plan.stats
                    return c_res

        slots = list(self._const_slot_template)
        if not named_inputs and len(inputs) == len(self._input_slots):
            for s, val in zip(self._input_slots, inputs):
                slots[s] = val
        else:
            edge_data = self._init_edge_data(inputs, named_inputs)
            edge_to_slot = self._edge_to_slot
            for k, v in edge_data.items():
                slots[edge_to_slot[k]] = v

        unbound = _UNBOUND_SLOT
        for (
            op_forward,
            in_slots,
            has_optional_in,
            out_slots,
            is_single_out,
            is_overridable_default,
            default_static_tensor,
            kill_slots,
        ) in self._compiled_steps:
            if is_overridable_default:
                if any(s >= 0 and slots[s] is not unbound for s in out_slots):
                    for ks in kill_slots:
                        slots[ks] = unbound
                    continue
                if default_static_tensor is not None:
                    slots[out_slots[0]] = default_static_tensor
                    for ks in kill_slots:
                        slots[ks] = unbound
                    continue

            n_in = len(in_slots)
            if n_in == 0:
                raw = op_forward()
            elif not has_optional_in:
                if n_in == 1:
                    s0 = in_slots[0]
                    v0 = slots[s0]
                    if v0 is unbound:
                        raise KeyError(self._slot_to_edge[s0])
                    raw = op_forward(v0)
                elif n_in == 2:
                    s0, s1 = in_slots
                    v0, v1 = slots[s0], slots[s1]
                    if v0 is unbound or v1 is unbound:
                        raise KeyError(self._slot_to_edge[s0 if v0 is unbound else s1])
                    raw = op_forward(v0, v1)
                else:
                    args = []
                    for s in in_slots:
                        v = slots[s]
                        if v is unbound:
                            raise KeyError(self._slot_to_edge[s])
                        args.append(v)
                    raw = op_forward(*args)
            else:
                args = []
                for s in in_slots:
                    if s < 0:
                        args.append(None)
                    else:
                        v = slots[s]
                        if v is unbound:
                            raise KeyError(self._slot_to_edge[s])
                        args.append(v)
                raw = op_forward(*args)

            if isinstance(raw, dict):
                if "tensor" not in raw:
                    raise KeyError("operator result dict does not contain 'tensor'")
                outputs = raw["tensor"]
            else:
                outputs = raw

            if is_single_out:
                out_s = out_slots[0]
                if out_s >= 0:
                    slots[out_s] = outputs
            else:
                for idx, out_s in enumerate(out_slots):
                    if out_s >= 0:
                        slots[out_s] = self._normalize_multi_output(outputs, idx)

            for ks in kill_slots:
                slots[ks] = unbound

        out_slots = self._output_slots
        if len(out_slots) == 1:
            s0 = out_slots[0]
            val = slots[s0]
            if val is unbound:
                raise KeyError(f"Graph output(s) not produced: {[self.output_name[0]]}")
            return val
        missing = [name for name, s in zip(self.output_name, out_slots) if slots[s] is unbound]
        if missing:
            raise KeyError(f"Graph output(s) not produced: {missing}")
        return tuple(slots[s] for s in out_slots)

    def forward_(self, *inputs, **named_inputs):
        edge_data_buffer = self._init_edge_data(inputs, named_inputs)
        edge_usage = dict(self.output_in_degree)
        protected_outputs = set(self.output_name)
        outputs = ()

        length = len(self.ops)

        for (cc, op_na) in zip(range(length), self.ops):
            op = self.ops[op_na]

            if self._default_is_overridden(op, edge_data_buffer):
                continue

            op_inputs_list = []
            try:
                for na in op.inputs:
                    if na == "":
                        op_inputs_list.append(None)
                    else:
                        if na not in edge_data_buffer:
                            raise KeyError(f"找不到输入边: '{na}'")
                        op_inputs_list.append(edge_data_buffer[na])

                op_inputs = tuple(op_inputs_list)

                unknown_shapes = self._unknown_shape_inputs(op_inputs)
                if (
                    unknown_shapes
                    and not getattr(op, "supports_unknown_shape_metadata", False)
                ):
                    raise ValueError(
                        f"{op.__class__.__name__}.forward_ requires concrete input "
                        f"shape metadata; unknown inputs: {unknown_shapes}"
                    )

            except KeyError as e:
                raise e

            try:
                outputs = op.forward_(*op_inputs)
            except Exception as e:

                input_info = []
                for x in op_inputs:
                    if x is None: input_info.append("None")
                    elif hasattr(x, 'size'): input_info.append(f"Tensor(shape={x.size})")
                    else: input_info.append(str(x))
                print(f"   输入情况: {input_info}")
                raise e

            if isinstance(outputs, dict):
                if "graph" in outputs:
                    outputs, graph = outputs["tensor"], outputs["graph"]
                    do_graph = True
                elif "parameters" in outputs:
                    outputs, parameters = outputs["tensor"], outputs["parameters"]
                    do_graph = False

            for inp_na in self._op_consumed_edges(op):
                if inp_na and inp_na in edge_usage:
                    edge_usage[inp_na] -= 1

            try:
                for idx, out_na in enumerate(op.outputs):
                    if not out_na: continue

                    if len(op.outputs) == 1:
                        edge_data_buffer[out_na] = outputs
                        continue

                    if not isinstance(outputs, (list, tuple)):
                         if idx == 0:
                             edge_data_buffer[out_na] = outputs
                             continue
                         else:
                             raise TypeError(f"算子应返回列表，实际返回: {type(outputs)}")

                    if idx < len(outputs):
                        edge_data_buffer[out_na] = outputs[idx]
                    else:
                        pass
            except Exception as e:
                print(f"❌ [输出分配错误] {op_na}: {e}")
                raise e

            for na in list(edge_data_buffer.keys()):
                if edge_usage.get(na, 0) == 0 and na not in protected_outputs:
                    edge_data_buffer.pop(na)

        return self._collect_graph_outputs(edge_data_buffer)


from nn.custom_ops import (
    CustomOperator,
    clear_custom_ops,
    list_custom_ops,
    register_custom_op,
    unregister_custom_op,
)
from nn.trt_calibrator import (
    OrinInt8Calibrator,
    OrinInt8EntropyCalibrator2,
    OrinInt8MinMaxCalibrator,
    build_int8_calibrator_for_graph,
    compute_int8_scale_from_samples,
    compute_kl_divergence_threshold,
    create_int8_calibrator,
    evaluate_int8_sqnr_db,
    parse_trt_calibration_table,
    serialize_trt_calibration_table,
)
from nn.trt_plugin_template import (
    PRESET_PLUGIN_SPECS,
    TRTPluginSpec,
    build_and_register_trt_plugin,
    build_trt_plugin,
    generate_trt_plugin_makefile,
    generate_trt_plugin_source,
    make_preset_trt_plugin_spec,
    generate_trt_llm_plugins_source,
    write_trt_llm_plugins_project,
    write_trt_plugin_project,
)
from nn.trt_backend import (
    TensorRTSubgraphOp,
    detect_jetson_orin,
    export_trt_hybrid_to_otplan,
    partition_for_tensorrt,
    trt_environment_info,
    trt_is_available,
)
from nn.arch_ops import (
    FlashAttention,
    GatedDeltaNet,
    MambaSelectiveScan,
)
from nn.paged_scheduler import ContinuousBatchEngine, ContinuousBatchRequest, PagedKVCachePool
from nn.otplan import (
    PrefixKVCache,
    OTPlanSession,
    export_graph_to_otplan,
    serialize_arena_plan_to_otplan,
    set_otplan_trt_shim_path,
)
from nn.llm_ops import (
    FusedQKVRoPE,
    GeGLU,
    LogitsSampler,
    MatMulNBits,
    MoEGatedFFN,
    FlashAttentionKVQuant,
    MatMulTransB,
    PagedAttention,
    TRTCompiledEngineOp,
    TiedEmbeddingGather,
)
from nn.gguf_converter import GGUFArchive, convert_gguf_to_otplan, save_gguf_file
from nn.optimizer import fuse_horizontal_matmul_nbits
from nn.llm_tools import (
    KVALUES_IQ4NL,
    dequantize_weights_iq4_nl,
    dequantize_weights_q3_k,
    pack_weights_iq4_nl,
    pack_weights_q3_k,
    LLMGenerator,
    PagedKVCacheManager,
    SamplingConfig,
    SpeculativeDecoder,
    StaticRingKVCache,
    apply_lora_adapters_to_graph,
    build_rope_cos_sin_cache,
    compute_alibi_slopes,
    dequantize_weights_nbits,
    pack_weights_nbits,
    parse_hf_rope_scaling,
    profile_llm_graph,
    quantize_graph_weights_nbits,
    sample_logits,
)
from nn.vlm_ops import (
    LogMelFilterbank,
    MultimodalRoPE,
    QuantizedKVAttention,
    VisionPatchEmbed,
    VisionTokenMerge,
)
from nn.vlm_quant_tools import (
    BPETokenizer,
    QuantizedKVCacheManager,
    build_mel_filterbank_and_window,
    build_mrope_3d_position_ids,
    calibrate_awq_scales_and_quantize,
    serialize_otbpe_vocabulary,
    splice_multimodal_embeddings,
)
from nn.cuda_backend import (
    cuda_alloc_uma_array,
    cuda_get_uma_zero_copy,
    cuda_is_integrated_uma,
    cuda_register_uma_array,
    cuda_set_uma_zero_copy,
    cuda_unregister_uma_array,
)
from nn.hf_converter import (
    SafeTensorsArchive,
    convert_hf_safetensors_to_otplan,
    convert_hf_tokenizer_json_to_otbpe,
    convert_tiktoken_to_otbpe,
    encode_bytes_to_gpt2_unicode,
    save_safetensors_file,
    stream_hf_safetensors_to_otplan,
)

from nn.json_grammar import JsonSchemaConstraint
from nn.llm_tools import dequantize_weights_q4_k, pack_weights_q4_k
from nn.hf_converter import pack_awq_linear_tensors, pack_gptq_linear_tensors, unpack_awq_linear_to_nbits, unpack_gptq_linear_to_nbits
from nn.vlm_pipeline import DraftSpeculativeSession, MultimodalVLMSession, export_audio_encoder_to_otplan, export_multimodal_llm_to_otplan, export_vision_encoder_to_otplan

from nn.otplan import OTLoraAdapter
from nn.hadamard_lora import (
    apply_offline_hadamard_rotation,
    calibrate_awq_pair_scales,
    export_lora_to_otlora,
    fwht_numpy,
    fwht_tensor,
)

from nn.vlm_ops import DARTVisualPrune, QwenPatchEmbed3D
from nn.qwen_vl_tower import (
    QWEN_IMAGE_TOKEN_ID,
    QWEN_VIDEO_TOKEN_ID,
    QWEN_VISION_END_ID,
    QWEN_VISION_START_ID,
    QwenVLMediaProcessor,
    QwenVLMultimodalSession,
    build_qwen_vl_mrope_position_ids,
    build_vit_2d_rotary_pos_ids,
    convert_hf_qwen_vision_tower_to_otplan,
    export_qwen_vl_language_backbone_to_otplan,
    export_qwen_vl_vision_tower_to_otplan,
    prune_visual_tokens_dart,
    smart_resize_hw,
)

from nn.vlm_ops import DinoV3AxialRoPE, DinoV3PatchEmbed, Sam2DecodeMasks
from nn.dinov3_sam2 import (
    DinoV3FeatureSession,
    DinoV3ImageProcessor,
    Sam2StreamingMemoryBank,
    Sam2VideoSession,
    build_dinov3_inv_freq,
    convert_hf_dinov3_to_otplan,
    encode_sam2_sparse_prompts,
    export_dinov3_to_otplan,
    export_sam2_pipeline_to_otplan_bundle,
)
from nn.qwen_hybrid_mtp import (
    QwenHybridMTPSession,
    build_synthetic_qwen3_8_hybrid_checkpoint,
    convert_hf_qwen_mtp_to_otplan,
    export_qwen_hybrid_and_mtp_bundle,
)
from nn.qwen_vl_hybrid_mtp import (
    QwenVLHybridMTPSession,
    QwenVLHybridMTPStreamEvent,
    build_synthetic_qwen3_8_vl_hybrid_checkpoint,
    export_qwen_vl_hybrid_mtp_bundle,
)

from nn.vision_quant_tc import (
    SUPPORTED_VISION_QUANT_MODES,
    VISION_ACT_MODE_CODES,
    VISION_TC_MODE_CODES,
    VisionLinearTC,
    calibrate_vision_awq_scales,
    dequantize_vision_int4_weights_numpy,
    emit_vision_linear_op,
    normalize_vision_quant_mode,
    pack_vision_int4_weights,
    resolve_vision_act_mode_code,
    resolve_vision_hadamard_block,
    resolve_vision_tc_mode_code,
)
