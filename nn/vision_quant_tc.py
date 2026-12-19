from __future__ import annotations

import ctypes
import math
import numpy as np

import nn
from nn import CTensor, DTYPE_MAP, DTYPE_TO_NUMPY, Ops, Tensor, Tensor_
from nn.Operators import ADD as Add, Constant, Erf, MUL as Mul, MatMul, Pow, SIGMOID as Sigmoid, TANH as Tanh
from nn.hadamard_lora import fwht_numpy


VISION_TC_MODE_CODES = {
    "auto": 0,
    "fp16_tc": 1,
    "bf16_tc": 2,
    "fp32": 3,
}

VISION_CODE_TO_TC_MODE = {v: k for k, v in VISION_TC_MODE_CODES.items()}

VISION_ACT_MODE_CODES = {
    "none": 0,
    "gelu_tanh": 1,
    "gelu_erf": 2,
    "silu": 3,
}

VISION_CODE_TO_ACT_MODE = {v: k for k, v in VISION_ACT_MODE_CODES.items()}

SUPPORTED_VISION_QUANT_MODES = (
    "fp32",
    "fp32_fused",
    "fp16_tc",
    "bf16_tc",
    "int4_plain",
    "int4_awq",
    "int4_hadamard",
    "int4_awq_hadamard",
)


def resolve_vision_tc_mode_code(mode: str | int) -> int:
    if isinstance(mode, (int, np.integer)):
        c = int(mode)
        if c not in VISION_CODE_TO_TC_MODE:
            raise ValueError(f"Unsupported vision tc_mode code {c}")
        return c
    key = str(mode).strip().lower()
    if key not in VISION_TC_MODE_CODES:
        raise ValueError(f"Unsupported vision tc_mode {mode!r}; expected one of {sorted(VISION_TC_MODE_CODES)}")
    return VISION_TC_MODE_CODES[key]


def resolve_vision_act_mode_code(act: str | int) -> int:
    if isinstance(act, (int, np.integer)):
        c = int(act)
        if c not in VISION_CODE_TO_ACT_MODE:
            raise ValueError(f"Unsupported vision act_mode code {c}")
        return c
    key = str(act).strip().lower()
    if key in ("", "identity", "linear"):
        return 0
    if key in ("gelu_pytorch_tanh", "tanh_gelu"):
        return 1
    if key in ("gelu", "exact_gelu"):
        return 2
    if key in ("swish",):
        return 3
    if key not in VISION_ACT_MODE_CODES:
        raise ValueError(f"Unsupported vision act_mode {act!r}; expected one of {sorted(VISION_ACT_MODE_CODES)}")
    return VISION_ACT_MODE_CODES[key]


def normalize_vision_quant_mode(mode: str | None) -> str:
    key = "fp32" if mode is None else str(mode).strip().lower()
    aliases = {
        "fp16": "fp16_tc",
        "bf16": "bf16_tc",
        "int4": "int4_awq_hadamard",
        "w4a16": "int4_awq_hadamard",
        "awq": "int4_awq",
        "hadamard": "int4_hadamard",
        "awq_hadamard": "int4_awq_hadamard",
    }
    key = aliases.get(key, key)
    if key not in SUPPORTED_VISION_QUANT_MODES:
        raise ValueError(f"Unsupported vision_quant_mode {mode!r}; expected one of {SUPPORTED_VISION_QUANT_MODES}")
    return key


def resolve_vision_hadamard_block(dim: int, requested_block: int = 0, max_block: int = 128) -> int:
    d = int(dim)
    if d <= 1:
        return 1
    cap = int(max_block) if int(requested_block) <= 0 else int(requested_block)
    if cap <= 1:
        return 1
    p = 1
    while (p << 1) <= cap and (p << 1) <= d and (d % (p << 1)) == 0:
        p <<= 1
    return p


def _apply_vision_act_numpy(x: np.ndarray, act_code: int) -> np.ndarray:
    if act_code == 1:
        inner = 0.7978845608028654 * (x + 0.044715 * (x ** 3))
        return 0.5 * x * (1.0 + np.tanh(inner))
    if act_code == 2:
        from scipy.special import erf as sp_erf
        return 0.5 * x * (1.0 + sp_erf(x * (1.0 / math.sqrt(2.0))))
    if act_code == 3:
        return x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))
    return x


def dequantize_vision_int4_weights_numpy(w_q4: np.ndarray, w_scales: np.ndarray, in_features: int, group_size: int) -> np.ndarray:
    q = np.asarray(w_q4, dtype=np.uint8)
    n_out = int(q.shape[0])
    k_in = int(in_features)
    eff_gs = int(group_size) if int(group_size) > 0 else 32
    low = (q & 0x0F).astype(np.int8)
    low = np.where((low & 0x08) != 0, low | np.int8(-16), low)
    high = ((q >> 4) & 0x0F).astype(np.int8)
    high = np.where((high & 0x08) != 0, high | np.int8(-16), high)
    unpacked = np.empty((n_out, q.shape[1] * 2), dtype=np.float32)
    unpacked[:, 0::2] = low.astype(np.float32)
    unpacked[:, 1::2] = high.astype(np.float32)
    unpacked = unpacked[:, :k_in]
    sc = np.asarray(w_scales, dtype=np.float32)
    n_grp = int(sc.shape[1])
    out = np.empty_like(unpacked)
    for g in range(n_grp):
        k0 = g * eff_gs
        k1 = min(k_in, k0 + eff_gs)
        out[:, k0:k1] = unpacked[:, k0:k1] * sc[:, g : g + 1]
    return out


def pack_vision_int4_weights(
    w_nk: np.ndarray,
    *,
    group_size: int = 32,
    hadamard_block: int = 0,
    awq_scale: np.ndarray | None = None,
    scale_dtype: str = "float16",
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
    w_arr = np.ascontiguousarray(w_nk, dtype=np.float32)
    if w_arr.ndim != 2:
        raise ValueError(f"Expected 2D [N, K] weight array, got {w_arr.shape}")
    n_out, k_in = int(w_arr.shape[0]), int(w_arr.shape[1])
    eff_gs = int(group_size) if int(group_size) > 0 else 32
    n_grp = (k_in + eff_gs - 1) // eff_gs
    pk = (k_in + 1) // 2
    eff_had = resolve_vision_hadamard_block(k_in, hadamard_block) if int(hadamard_block) != 1 else 1
    if int(hadamard_block) == 0:
        eff_had = 1

    q_out = np.zeros((n_out, pk), dtype=np.uint8)
    sc_np_dt = np.float16 if scale_dtype == "float16" else np.float32
    sc_out = np.zeros((n_out, n_grp), dtype=sc_np_dt)
    inv_out = np.ones((k_in,), dtype=np.float32) if awq_scale is not None else None

    lib = Ops._get_lib()
    if lib is not None and hasattr(lib, "vision_quant_pack_int4_forward"):
        lib.vision_quant_pack_int4_forward.argtypes = [
            ctypes.POINTER(CTensor),
            ctypes.POINTER(CTensor),
            ctypes.POINTER(CTensor),
            ctypes.POINTER(CTensor),
            ctypes.POINTER(CTensor),
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.vision_quant_pack_int4_forward.restype = None
        ws_shp = (ctypes.c_int * 2)(n_out, k_in)
        wq_shp = (ctypes.c_int * 2)(n_out, pk)
        sc_shp = (ctypes.c_int * 2)(n_out, n_grp)
        cw = CTensor(w_arr.ctypes.data, ws_shp, 2, w_arr.size, int(DTYPE_MAP["float32"]))
        cq = CTensor(q_out.ctypes.data, wq_shp, 2, q_out.size, int(DTYPE_MAP["uint8"]))
        csc = CTensor(sc_out.ctypes.data, sc_shp, 2, sc_out.size, int(DTYPE_MAP[scale_dtype]))
        if awq_scale is not None:
            awq_arr = np.ascontiguousarray(awq_scale, dtype=np.float32).reshape(k_in)
            k_shp = (ctypes.c_int * 1)(k_in)
            ca = CTensor(awq_arr.ctypes.data, k_shp, 1, k_in, int(DTYPE_MAP["float32"]))
            ci = CTensor(inv_out.ctypes.data, k_shp, 1, k_in, int(DTYPE_MAP["float32"]))
            p_ca = ctypes.byref(ca)
            p_ci = ctypes.byref(ci)
        else:
            p_ca = ctypes.POINTER(CTensor)()
            p_ci = ctypes.POINTER(CTensor)()
        lib.vision_quant_pack_int4_forward(
            ctypes.byref(cw),
            p_ca,
            ctypes.byref(cq),
            ctypes.byref(csc),
            p_ci,
            ctypes.c_int(eff_gs),
            ctypes.c_int(eff_had),
        )
        return q_out, sc_out, inv_out, eff_had

    work = w_arr.astype(np.float64)
    if awq_scale is not None:
        s64 = np.maximum(np.abs(np.asarray(awq_scale, dtype=np.float64).reshape(k_in)), 1e-12)
        work = work * s64[None, :]
        inv_out = (1.0 / s64).astype(np.float32)
    if eff_had > 1:
        work = fwht_numpy(work, eff_had)
    for g in range(n_grp):
        k0 = g * eff_gs
        k1 = min(k_in, k0 + eff_gs)
        seg = work[:, k0:k1]
        amax = np.max(np.abs(seg), axis=1)
        sc = np.where(amax > 1e-12, amax / 7.0, 1.0).astype(sc_np_dt)
        sc_out[:, g] = sc
        sc_f = np.where(np.abs(sc.astype(np.float64)) > 1e-15, sc.astype(np.float64), 1.0)
        q_seg = np.clip(np.rint(seg / sc_f[:, None]), -7, 7).astype(np.int8)
        for k in range(k0, k1):
            nib = (q_seg[:, k - k0].astype(np.int16) & 0x0F).astype(np.uint8)
            if k & 1:
                q_out[:, k >> 1] |= (nib << 4)
            else:
                q_out[:, k >> 1] |= nib
    return q_out, sc_out, inv_out, eff_had


def calibrate_vision_awq_scales(
    w_nk: np.ndarray,
    *,
    act_salience: np.ndarray | None = None,
    act_samples: np.ndarray | None = None,
    group_size: int = 32,
    hadamard_block: int = 0,
    alphas: tuple[float, ...] = (0.0, 0.15, 0.3, 0.5, 0.65, 0.85, 1.0),
    seed: int = 20261223,
) -> tuple[np.ndarray, float]:
    w64 = np.asarray(w_nk, dtype=np.float64)
    n_out, k_in = int(w64.shape[0]), int(w64.shape[1])
    eff_gs = int(group_size) if int(group_size) > 0 else 32
    eff_had = int(hadamard_block) if int(hadamard_block) > 1 else 1

    if act_samples is not None:
        x_cal = np.asarray(act_samples, dtype=np.float64).reshape(-1, k_in)
        if x_cal.shape[0] > 96:
            step = max(1, x_cal.shape[0] // 96)
            x_cal = x_cal[::step][:96]
        sal = np.mean(np.abs(x_cal), axis=0)
    else:
        if act_salience is not None:
            sal = np.abs(np.asarray(act_salience, dtype=np.float64).reshape(k_in))
        else:
            sal = np.linalg.norm(w64, axis=0) / max(1.0, math.sqrt(float(n_out)))
        sal = np.maximum(sal, 1e-6)
        rng = np.random.default_rng(int(seed) + k_in * 17 + n_out * 3)
        x_cal = rng.standard_normal((48, k_in)) * sal[None, :]

    sal = np.maximum(sal, 1e-6)
    sal_norm = sal / np.exp(np.mean(np.log(sal)))
    y_ref = x_cal @ w64.T

    best_alpha = 0.0
    best_mse = float("inf")
    best_s = np.ones((k_in,), dtype=np.float32)

    for alpha in alphas:
        s = np.clip(np.power(sal_norm, float(alpha)), 0.0625, 16.0)
        q4, sc, _, _ = pack_vision_int4_weights(
            w_nk,
            group_size=eff_gs,
            hadamard_block=eff_had,
            awq_scale=s.astype(np.float32),
            scale_dtype="float16",
        )
        w_deq = dequantize_vision_int4_weights_numpy(q4, sc, k_in, eff_gs).astype(np.float64)
        x_sub = x_cal / s[None, :]
        if eff_had > 1:
            x_sub = fwht_numpy(x_sub, eff_had)
        y_hat = x_sub @ w_deq.T
        mse = float(np.mean((y_ref - y_hat) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
            best_s = s.astype(np.float32)

    return best_s, best_alpha


class VisionLinearTC(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        in_features: int,
        out_features: int,
        group_size: int = 0,
        hadamard_block: int = 0,
        act_mode: str | int = "none",
        tc_mode: str | int = "auto",
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.hadamard_block = int(hadamard_block)
        self.act_mode_code = resolve_vision_act_mode_code(act_mode)
        self.act_mode = VISION_CODE_TO_ACT_MODE[self.act_mode_code]
        self.tc_mode_code = resolve_vision_tc_mode_code(tc_mode)
        self.tc_mode = VISION_CODE_TO_TC_MODE[self.tc_mode_code]
        self.dtype = dtype
        self.version = str(version)
        if self.in_features <= 0 or self.out_features <= 0:
            raise ValueError(f"Invalid VisionLinearTC features ({in_features}, {out_features})")
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "vision_linear_tc_forward"):
            self.lib.vision_linear_tc_forward.argtypes = [
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.lib.vision_linear_tc_forward.restype = None
            self._has_c_backend = True

    def _resolve_out_shape(self, x_shape):
        if len(x_shape) < 2:
            raise ValueError(f"VisionLinearTC expects >=2D input, got {x_shape}")
        if int(x_shape[-1]) != self.in_features:
            raise ValueError(f"VisionLinearTC last dim {x_shape[-1]} != in_features={self.in_features}")
        return tuple(int(d) for d in x_shape[:-1]) + (self.out_features,)

    def forward(
        self,
        x: Tensor,
        w_or_q4: Tensor,
        w_scales: Tensor = None,
        pre_scale: Tensor = None,
        bias: Tensor = None,
    ):
        out_shape = self._resolve_out_shape(x.size)
        out_dt = self.dtype or x.dtype
        if (
            self._has_c_backend
            and x.dtype in DTYPE_MAP
            and w_or_q4.dtype in DTYPE_MAP
            and out_dt in DTYPE_MAP
            and (w_scales is None or w_scales.dtype in DTYPE_MAP)
            and (pre_scale is None or pre_scale.dtype in DTYPE_MAP)
            and (bias is None or bias.dtype in DTYPE_MAP)
        ):
            xc = self._borrow_ctensor(x.data, x.dtype)
            wc = self._borrow_ctensor(w_or_q4.data, w_or_q4.dtype)
            sc = self._borrow_ctensor(w_scales.data, w_scales.dtype) if w_scales is not None else ctypes.POINTER(CTensor)()
            pc = self._borrow_ctensor(pre_scale.data, pre_scale.dtype) if pre_scale is not None else ctypes.POINTER(CTensor)()
            bc = self._borrow_ctensor(bias.data, bias.dtype) if bias is not None else ctypes.POINTER(CTensor)()
            y_arr, yc = self._alloc_output_ctensor(out_shape, out_dt)
            self.lib.vision_linear_tc_forward(
                xc,
                wc,
                sc,
                pc,
                bc,
                yc,
                ctypes.c_int(self.in_features),
                ctypes.c_int(self.out_features),
                ctypes.c_int(self.group_size),
                ctypes.c_int(self.hadamard_block),
                ctypes.c_int(self.act_mode_code),
                ctypes.c_int(self.tc_mode_code),
            )
            return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_arr), "parameters": None}

        xf = np.asarray(nn.storage_to_onnx_array(x.data, x.dtype), dtype=np.float64).reshape(-1, self.in_features)
        if pre_scale is not None:
            pf = np.asarray(nn.storage_to_onnx_array(pre_scale.data, pre_scale.dtype), dtype=np.float64).reshape(self.in_features)
            xf = xf * pf[None, :]
        eff_had = resolve_vision_hadamard_block(self.in_features, self.hadamard_block) if self.hadamard_block > 1 else 1
        if eff_had > 1:
            xf = fwht_numpy(xf, eff_had)
        if w_or_q4.dtype == "uint8":
            wf = dequantize_vision_int4_weights_numpy(w_or_q4.data, w_scales.data, self.in_features, self.group_size).astype(np.float64)
        else:
            wf = np.asarray(nn.storage_to_onnx_array(w_or_q4.data, w_or_q4.dtype), dtype=np.float64)
        yf = xf @ wf.T
        if bias is not None:
            bf = np.asarray(nn.storage_to_onnx_array(bias.data, bias.dtype), dtype=np.float64).reshape(self.out_features)
            yf = yf + bf[None, :]
        yf = _apply_vision_act_numpy(yf, self.act_mode_code).reshape(out_shape)
        np_dt = DTYPE_TO_NUMPY.get(out_dt, np.float32)
        return {
            "tensor": Tensor(*out_shape, dtype=out_dt, data=nn.normalize_onnx_array_to_storage(yf.astype(np_dt), out_dt)),
            "parameters": None,
        }

    def forward_(
        self,
        x: Tensor_,
        w_or_q4: Tensor_,
        w_scales: Tensor_ = None,
        pre_scale: Tensor_ = None,
        bias: Tensor_ = None,
    ):
        _ = (w_or_q4, w_scales, pre_scale, bias)
        out_shape = self._resolve_out_shape(x.size)
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype or x.dtype), "parameters": None}


def _append_legacy_act(ops: list, in_name: str, out_name: str, pfx: str, act_code: int) -> None:
    if act_code == 1:
        ops.append(Constant([], [f"{pfx}_half"], value=np.array([0.5], dtype=np.float32), dtype="float32"))
        ops.append(Constant([], [f"{pfx}_one"], value=np.array([1.0], dtype=np.float32), dtype="float32"))
        ops.append(Constant([], [f"{pfx}_three"], value=np.array([3.0], dtype=np.float32), dtype="float32"))
        ops.append(Constant([], [f"{pfx}_coef"], value=np.array([0.044715], dtype=np.float32), dtype="float32"))
        ops.append(Constant([], [f"{pfx}_k"], value=np.array([math.sqrt(2.0 / math.pi)], dtype=np.float32), dtype="float32"))
        ops.append(Pow([in_name, f"{pfx}_three"], [f"{pfx}_x3"], dtype="float32"))
        ops.append(Mul([f"{pfx}_x3", f"{pfx}_coef"], [f"{pfx}_cx3"], dtype="float32"))
        ops.append(Add([in_name, f"{pfx}_cx3"], [f"{pfx}_in"], dtype="float32"))
        ops.append(Mul([f"{pfx}_in", f"{pfx}_k"], [f"{pfx}_arg"], dtype="float32"))
        ops.append(Tanh([f"{pfx}_arg"], [f"{pfx}_th"], dtype="float32"))
        ops.append(Add([f"{pfx}_th", f"{pfx}_one"], [f"{pfx}_th1"], dtype="float32"))
        ops.append(Mul([in_name, f"{pfx}_half"], [f"{pfx}_xh"], dtype="float32"))
        ops.append(Mul([f"{pfx}_xh", f"{pfx}_th1"], [out_name], dtype="float32"))
    elif act_code == 2:
        ops.append(Constant([], [f"{pfx}_half"], value=np.array([0.5], dtype=np.float32), dtype="float32"))
        ops.append(Constant([], [f"{pfx}_one"], value=np.array([1.0], dtype=np.float32), dtype="float32"))
        ops.append(Constant([], [f"{pfx}_inv"], value=np.array([1.0 / math.sqrt(2.0)], dtype=np.float32), dtype="float32"))
        ops.append(Mul([in_name, f"{pfx}_inv"], [f"{pfx}_xs"], dtype="float32"))
        ops.append(Erf([f"{pfx}_xs"], [f"{pfx}_ef"], dtype="float32"))
        ops.append(Add([f"{pfx}_ef", f"{pfx}_one"], [f"{pfx}_ef1"], dtype="float32"))
        ops.append(Mul([in_name, f"{pfx}_half"], [f"{pfx}_xh"], dtype="float32"))
        ops.append(Mul([f"{pfx}_xh", f"{pfx}_ef1"], [out_name], dtype="float32"))
    elif act_code == 3:
        ops.append(Sigmoid([in_name], [f"{pfx}_sig"], dtype="float32"))
        ops.append(Mul([in_name, f"{pfx}_sig"], [out_name], dtype="float32"))


def emit_vision_linear_op(
    ops: list,
    x_name: str,
    w_kn: np.ndarray,
    bias_arr: np.ndarray | None,
    out_name: str,
    pfx: str,
    *,
    quant_mode: str = "fp32",
    group_size: int = 32,
    hadamard_block: int = 0,
    act_mode: str = "none",
    tc_mode: str = "auto",
    act_salience: np.ndarray | None = None,
    act_samples: np.ndarray | None = None,
) -> dict:
    qmode = normalize_vision_quant_mode(quant_mode)
    act_code = resolve_vision_act_mode_code(act_mode)
    w_kn_f32 = np.ascontiguousarray(w_kn, dtype=np.float32)
    if w_kn_f32.ndim != 2:
        raise ValueError(f"emit_vision_linear_op expects 2D [K, N] weight, got {w_kn_f32.shape}")
    k_in, n_out = int(w_kn_f32.shape[0]), int(w_kn_f32.shape[1])

    def _add_const(cname: str, arr: np.ndarray, dt: str) -> str:
        c = Constant([], [cname], value=arr, dtype=dt)
        c.name = f"c_{cname}"
        ops.append(c)
        return cname

    if qmode == "fp32":
        wn = _add_const(f"{pfx}_w", w_kn_f32, "float32")
        mm_out = out_name if (bias_arr is None and act_code == 0) else f"{pfx}_mm"
        ops.append(MatMul([x_name, wn], [mm_out], dtype="float32"))
        cur = mm_out
        if bias_arr is not None:
            bn = _add_const(f"{pfx}_b", np.ascontiguousarray(bias_arr, dtype=np.float32), "float32")
            b_out = out_name if act_code == 0 else f"{pfx}_ba"
            ops.append(Add([cur, bn], [b_out], dtype="float32"))
            cur = b_out
        if act_code != 0:
            _append_legacy_act(ops, cur, out_name, f"{pfx}_act", act_code)
        return {"quant_mode": "fp32", "in_features": k_in, "out_features": n_out, "hadamard_block": 1, "awq_alpha": 0.0}

    w_nk = np.ascontiguousarray(w_kn_f32.T, dtype=np.float32)
    b_name = _add_const(f"{pfx}_b", np.ascontiguousarray(bias_arr, dtype=np.float32), "float32") if bias_arr is not None else ""

    if qmode in ("fp32_fused", "fp16_tc", "bf16_tc"):
        if qmode == "fp16_tc":
            w_dt = "float16"
            w_val = w_nk.astype(np.float16)
            eff_tc = "fp16_tc" if tc_mode == "auto" else tc_mode
        elif qmode == "bf16_tc":
            w_dt = "bfloat16"
            w_val = w_nk
            eff_tc = "bf16_tc" if tc_mode == "auto" else tc_mode
        else:
            w_dt = "float32"
            w_val = w_nk
            eff_tc = "fp32" if tc_mode == "auto" else tc_mode
        wn = _add_const(f"{pfx}_wtc", w_val, w_dt)
        ins = [x_name, wn]
        if b_name:
            ins.extend(["", "", b_name])
        ops.append(
            VisionLinearTC(
                ins,
                [out_name],
                in_features=k_in,
                out_features=n_out,
                group_size=0,
                hadamard_block=0,
                act_mode=act_code,
                tc_mode=eff_tc,
                dtype="float32",
            )
        )
        return {"quant_mode": qmode, "in_features": k_in, "out_features": n_out, "hadamard_block": 1, "awq_alpha": 0.0}

    eff_gs = int(group_size) if int(group_size) > 0 else 32
    use_had = qmode in ("int4_hadamard", "int4_awq_hadamard")
    use_awq = qmode in ("int4_awq", "int4_awq_hadamard")
    eff_had = resolve_vision_hadamard_block(k_in, hadamard_block) if use_had else 1

    awq_s = None
    awq_alpha = 0.0
    if use_awq:
        awq_s, awq_alpha = calibrate_vision_awq_scales(
            w_nk,
            act_salience=act_salience,
            act_samples=act_samples,
            group_size=eff_gs,
            hadamard_block=eff_had,
        )

    q4, sc16, inv_s, actual_had = pack_vision_int4_weights(
        w_nk,
        group_size=eff_gs,
        hadamard_block=eff_had,
        awq_scale=awq_s,
        scale_dtype="float16",
    )
    q_name = _add_const(f"{pfx}_wq4", q4, "uint8")
    sc_name = _add_const(f"{pfx}_wsc", sc16, "float16")
    pre_name = ""
    if inv_s is not None and not np.allclose(inv_s, 1.0, atol=1e-6):
        pre_name = _add_const(f"{pfx}_pre", np.ascontiguousarray(inv_s, dtype=np.float32), "float32")

    eff_tc = "fp16_tc" if tc_mode == "auto" else tc_mode
    ins = [x_name, q_name, sc_name]
    if pre_name or b_name:
        ins.append(pre_name)
    if b_name:
        ins.append(b_name)
    ops.append(
        VisionLinearTC(
            ins,
            [out_name],
            in_features=k_in,
            out_features=n_out,
            group_size=eff_gs,
            hadamard_block=actual_had if actual_had > 1 else 0,
            act_mode=act_code,
            tc_mode=eff_tc,
            dtype="float32",
        )
    )
    return {
        "quant_mode": qmode,
        "in_features": k_in,
        "out_features": n_out,
        "group_size": eff_gs,
        "hadamard_block": actual_had,
        "awq_alpha": awq_alpha,
    }
