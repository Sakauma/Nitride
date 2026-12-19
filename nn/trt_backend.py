import copy
import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

import nn
from nn import DTYPE_TO_NUMPY, Ops, Tensor, Tensor_


try:
    import tensorrt as _trt
except ImportError:
    _trt = None


_DTYPE_TO_ONNX_PROTO = {
    "float32": TensorProto.FLOAT,
    "float16": TensorProto.FLOAT16,
    "bfloat16": TensorProto.BFLOAT16,
    "float64": TensorProto.DOUBLE,
    "int8": TensorProto.INT8,
    "uint8": TensorProto.UINT8,
    "int16": TensorProto.INT16,
    "uint16": TensorProto.UINT16,
    "int32": TensorProto.INT32,
    "uint32": TensorProto.UINT32,
    "int64": TensorProto.INT64,
    "uint64": TensorProto.UINT64,
    "bool": TensorProto.BOOL,
}

_TRT_SUPPORTED_DTYPES = frozenset({
    "float32", "float16", "int8", "int32", "int64", "bool", "uint8",
})

_TRT_CLASS_TO_ONNX_OP = {
    "ADD": "Add",
    "SUB": "Sub",
    "MUL": "Mul",
    "DIV": "Div",
    "RELU": "Relu",
    "SIGMOID": "Sigmoid",
    "TANH": "Tanh",
    "EXP": "Exp",
    "LOG": "Log",
    "SQRT": "Sqrt",
    "ABS": "Abs",
    "NEG": "Neg",
    "COS": "Cos",
    "Sin": "Sin",
    "Erf": "Erf",
    "Reciprocal": "Reciprocal",
    "Ceil": "Ceil",
    "Floor": "Floor",
    "Softplus": "Softplus",
    "HardSwish": "HardSwish",
    "HardSigmoid": "HardSigmoid",
    "Elu": "Elu",
    "Selu": "Selu",
    "LeakyRelu": "LeakyRelu",
    "Mish": "Mish",
    "Gelu": "Gelu",
    "Clip": "Clip",
    "Cast": "Cast",
    "Identity": "Identity",
    "Pow": "Pow",
    "Max": "Max",
    "Min": "Min",
    "Where": "Where",
    "Conv": "Conv",
    "ConvTranspose": "ConvTranspose",
    "MatMul": "MatMul",
    "Gemm": "Gemm",
    "Softmax": "Softmax",
    "LogSoftmax": "LogSoftmax",
    "LayerNormalization": "LayerNormalization",
    "BatchNormalization": "BatchNormalization",
    "InstanceNormalization": "InstanceNormalization",
    "MaxPool": "MaxPool",
    "AveragePool": "AveragePool",
    "GlobalAveragePool": "GlobalAveragePool",
    "GlobalMaxPool": "GlobalMaxPool",
    "Flatten": "Flatten",
    "Reshape": "Reshape",
    "Transpose": "Transpose",
    "Squeeze": "Squeeze",
    "Unsqueeze": "Unsqueeze",
    "Concat": "Concat",
    "Slice": "Slice",
    "Gather": "Gather",
    "Expand": "Expand",
    "Tile": "Tile",
    "Pad": "Pad",
    "ReduceMean": "ReduceMean",
    "ReduceSum": "ReduceSum",
    "ReduceMax": "ReduceMax",
    "ReduceMin": "ReduceMin",
    "ReduceProd": "ReduceProd",
    "Swish": "__COMPOUND_SWISH__",
    "SwiGLU": "__COMPOUND_SWIGLU__",
    "RMSNormalization": "__COMPOUND_RMSNORM__",
    "FusedConvRelu": "__COMPOUND_CONV_RELU__",
    "FusedGemmRelu": "__COMPOUND_GEMM_RELU__",
    "FusedAddLayerNorm": "__COMPOUND_ADD_LN__",
    "FusedAddRMSNorm": "__COMPOUND_ADD_RMS__",
    "FusedHorizontalMatMul": "__COMPOUND_HMATMUL__",
    "FlashAttention": "__COMPOUND_FLASH_ATTN__",
    "GeGLU": "__COMPOUND_GEGLU__",
    "RotaryEmbedding": "__COMPOUND_ROPE__",
    "MatMulTransB": "__COMPOUND_MATMUL_TRANSB__",
}


def detect_jetson_orin() -> bool:
    compat = Path("/proc/device-tree/compatible")
    if compat.exists():
        try:
            raw = compat.read_bytes().decode("utf-8", errors="ignore").lower()
            if "tegra234" in raw or "orin" in raw:
                return True
        except Exception:
            pass
    return False


def trtexec_path() -> str | None:
    found = shutil.which("trtexec")
    if found:
        return found
    for cand in ("/usr/src/tensorrt/bin/trtexec", "/usr/local/tensorrt/bin/trtexec"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _load_cudart():
    for name in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0", "/usr/local/cuda/lib64/libcudart.so"):
        try:
            lib = ctypes.CDLL(name)
            lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
            lib.cudaMalloc.restype = ctypes.c_int
            lib.cudaFree.argtypes = [ctypes.c_void_p]
            lib.cudaFree.restype = ctypes.c_int
            lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            lib.cudaMemcpy.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    return None


def trt_is_available() -> bool:
    return _trt is not None and _load_cudart() is not None


def trt_environment_info() -> dict:
    is_orin = detect_jetson_orin()
    return {
        "arch": platform.machine(),
        "is_jetson_orin": is_orin,
        "recommended_sm": "sm_87" if is_orin else "auto",
        "dla_supported": is_orin,
        "tensorrt_python": _trt.__version__ if _trt is not None else None,
        "trtexec": trtexec_path(),
        "cudart_loaded": _load_cudart() is not None,
        "trt_runtime_ready": trt_is_available(),
    }


def is_op_trt_compatible(op, plugin_ops: set[tuple[str, str]] | None = None) -> bool:
    cls_name = op.__class__.__name__
    if cls_name == "Constant":
        return getattr(op, "dtype", None) in _TRT_SUPPORTED_DTYPES
    if cls_name == "CustomOperator":
        if getattr(op, "trt_plugin_library", None):
            return True
        if plugin_ops and (getattr(op, "domain", ""), getattr(op, "op_type", "")) in plugin_ops:
            return True
        return False
    if cls_name == "MatMulNBits":
        if plugin_ops and (("orin.llm", "MatMulNBits") in plugin_ops or ("", "MatMulNBits") in plugin_ops):
            return True
        return False
    if cls_name == "QuantizedKVAttention":
        if plugin_ops and (("orin.llm", "QuantizedKVAttention") in plugin_ops or ("", "QuantizedKVAttention") in plugin_ops):
            return True
        return False
    if cls_name == "FlashAttention":
        if plugin_ops and (("orin.arch", "FlashAttention") in plugin_ops or ("", "FlashAttention") in plugin_ops):
            return True
        active_outs = [o for o in op.outputs if o]
        active_ins = list(op.inputs)
        while active_ins and active_ins[-1] == "":
            active_ins.pop()
        if (
            len(active_outs) != 1
            or len(active_ins) > 4
            or getattr(op, "window_size", -1) >= 0
            or float(getattr(op, "softcap", 0.0)) != 0.0
        ):
            return False
        return True
    if cls_name not in _TRT_CLASS_TO_ONNX_OP:
        return False
    dt = getattr(op, "dtype", None)
    if dt is not None and dt not in _TRT_SUPPORTED_DTYPES:
        return False
    return True


def _op_to_onnx_nodes_and_inits(op, uid_box: list[int]):
    cls_name = op.__class__.__name__
    nodes = []
    inits = []

    def fresh(tag: str) -> str:
        uid_box[0] += 1
        return f"__trt_{tag}_{uid_box[0]}"

    if cls_name == "Constant":
        st = op.static_tensor()
        arr = nn.storage_to_onnx_array(st.data, st.dtype)
        inits.append(numpy_helper.from_array(np.ascontiguousarray(arr), name=op.outputs[0]))
        return nodes, inits

    if cls_name == "CustomOperator":
        kv = {}
        for k, v in op.attributes.items():
            if isinstance(v, (int, float, str, list, tuple)):
                kv[k] = v
        nodes.append(
            helper.make_node(
                op.op_type,
                list(op.inputs),
                list(op.outputs),
                name=op.name or fresh(op.op_type),
                domain=op.domain,
                **kv,
            )
        )
        return nodes, inits

    if cls_name == "MatMulNBits":
        clean_ins = [i for i in op.inputs if i]
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                clean_ins,
                list(op.outputs),
                name=op.name or fresh("MatMulNBits"),
                domain="orin.llm",
                K=int(op.K),
                N=int(op.N),
                block_size=int(op.block_size),
                bits=int(op.bits),
                act_quant=int(getattr(op, "act_quant", 0)),
            )
        )
        return nodes, inits

    if cls_name == "QuantizedKVAttention":
        clean_ins = [i for i in op.inputs if i]
        nodes.append(
            helper.make_node(
                "QuantizedKVAttention",
                clean_ins,
                list(op.outputs),
                name=op.name or fresh("QuantizedKVAttention"),
                domain="orin.llm",
                q_num_heads=int(op.q_num_heads),
                kv_num_heads=int(op.kv_num_heads),
                scale=float(op.scale),
                is_causal=int(op.is_causal),
                window_size=int(op.window_size),
                softcap=float(op.softcap),
            )
        )
        return nodes, inits

    if cls_name == "FlashAttention" and (
        int(getattr(op, "window_size", -1)) >= 0
        or float(getattr(op, "softcap", 0.0)) != 0.0
        or bool(getattr(op, "_force_trt_plugin", False))
    ):
        clean_ins = [i for i in op.inputs[:3] if i]
        nodes.append(
            helper.make_node(
                "FlashAttention",
                clean_ins,
                [op.outputs[0]],
                name=op.name or fresh("FlashAttention"),
                domain="orin.arch",
                q_num_heads=int(getattr(op, "q_num_heads", 1) or 1),
                kv_num_heads=int(getattr(op, "kv_num_heads", getattr(op, "q_num_heads", 1)) or 1),
                scale=float(getattr(op, "scale", 0.0)),
                is_causal=int(getattr(op, "is_causal", 0)),
                window_size=int(getattr(op, "window_size", -1)),
                softcap=float(getattr(op, "softcap", 0.0)),
            )
        )
        return nodes, inits

    mapped = _TRT_CLASS_TO_ONNX_OP[cls_name]

    if mapped == "__COMPOUND_SWISH__":
        x_in = op.inputs[0]
        alpha = float(getattr(op, "alpha", 1.0))
        if alpha != 1.0:
            a_name = fresh("swish_alpha")
            np_dt = DTYPE_TO_NUMPY.get(op.dtype, np.float32)
            inits.append(numpy_helper.from_array(np.array(alpha, dtype=np_dt), name=a_name))
            ax_name = fresh("swish_ax")
            nodes.append(helper.make_node("Mul", [x_in, a_name], [ax_name]))
        else:
            ax_name = x_in
        sig_name = fresh("swish_sig")
        nodes.append(helper.make_node("Sigmoid", [ax_name], [sig_name]))
        nodes.append(helper.make_node("Mul", [x_in, sig_name], [op.outputs[0]]))
        return nodes, inits

    if mapped == "__COMPOUND_SWIGLU__":
        gate_in, up_in = op.inputs[0], op.inputs[1]
        alpha = float(getattr(op, "alpha", 1.0))
        if alpha != 1.0:
            a_name = fresh("swiglu_alpha")
            np_dt = DTYPE_TO_NUMPY.get(op.dtype, np.float32)
            inits.append(numpy_helper.from_array(np.array(alpha, dtype=np_dt), name=a_name))
            ag_name = fresh("swiglu_ag")
            nodes.append(helper.make_node("Mul", [gate_in, a_name], [ag_name]))
        else:
            ag_name = gate_in
        sig_name = fresh("swiglu_sig")
        sw_name = fresh("swiglu_sw")
        nodes.append(helper.make_node("Sigmoid", [ag_name], [sig_name]))
        nodes.append(helper.make_node("Mul", [gate_in, sig_name], [sw_name]))
        nodes.append(helper.make_node("Mul", [sw_name, up_in], [op.outputs[0]]))
        return nodes, inits

    if mapped == "__COMPOUND_RMSNORM__":
        x_in, sc_in = op.inputs[0], op.inputs[1]
        np_dt = DTYPE_TO_NUMPY.get(op.dtype, np.float32)
        eps_name = fresh("rms_eps")
        axes_name = fresh("rms_axes")
        inits.append(numpy_helper.from_array(np.array(float(op.epsilon), dtype=np_dt), name=eps_name))
        inits.append(numpy_helper.from_array(np.array([int(op.axis)], dtype=np.int64), name=axes_name))
        sq_name = fresh("rms_sq")
        mn_name = fresh("rms_mn")
        ep_name = fresh("rms_ep")
        rt_name = fresh("rms_rt")
        nv_name = fresh("rms_nv")
        nodes.append(helper.make_node("Mul", [x_in, x_in], [sq_name]))
        nodes.append(helper.make_node("ReduceMean", [sq_name, axes_name], [mn_name], keepdims=1))
        nodes.append(helper.make_node("Add", [mn_name, eps_name], [ep_name]))
        nodes.append(helper.make_node("Sqrt", [ep_name], [rt_name]))
        nodes.append(helper.make_node("Div", [x_in, rt_name], [nv_name]))
        nodes.append(helper.make_node("Mul", [nv_name, sc_in], [op.outputs[0]]))
        return nodes, inits

    if mapped == "__COMPOUND_CONV_RELU__":
        mid = fresh("conv_out")
        attrs = {"group": int(op.group)}
        if op.pads is not None:
            attrs["pads"] = [int(v) for v in op.pads]
        if op.strides is not None:
            attrs["strides"] = [int(v) for v in op.strides]
        if op.dilations is not None:
            attrs["dilations"] = [int(v) for v in op.dilations]
        if op.kernel_shape is not None:
            attrs["kernel_shape"] = [int(v) for v in op.kernel_shape]
        if op.auto_pad and op.auto_pad != "NOTSET":
            attrs["auto_pad"] = op.auto_pad
        nodes.append(helper.make_node("Conv", [i for i in op.inputs if i], [mid], **attrs))
        nodes.append(helper.make_node("Relu", [mid], [op.outputs[0]]))
        return nodes, inits

    if mapped == "__COMPOUND_GEMM_RELU__":
        mid = fresh("gemm_out")
        nodes.append(
            helper.make_node(
                "Gemm",
                [i for i in op.inputs if i],
                [mid],
                alpha=float(op.alpha),
                beta=float(op.beta),
                transA=int(op.transA),
                transB=int(op.transB),
            )
        )
        nodes.append(helper.make_node("Relu", [mid], [op.outputs[0]]))
        return nodes, inits

    if mapped == "__COMPOUND_ADD_LN__":
        sum_out = op.outputs[1] if len(op.outputs) >= 2 and op.outputs[1] else fresh("add_ln_sum")
        nodes.append(helper.make_node("Add", [op.inputs[0], op.inputs[1]], [sum_out]))
        ln_ins = [sum_out, op.inputs[2]] + ([op.inputs[3]] if len(op.inputs) >= 4 and op.inputs[3] else [])
        nodes.append(
            helper.make_node(
                "LayerNormalization",
                ln_ins,
                [op.outputs[0]],
                axis=int(op.axis),
                epsilon=float(op.epsilon),
            )
        )
        return nodes, inits

    if mapped == "__COMPOUND_ADD_RMS__":
        sum_out = op.outputs[1] if len(op.outputs) >= 2 and op.outputs[1] else fresh("add_rms_sum")
        nodes.append(helper.make_node("Add", [op.inputs[0], op.inputs[1]], [sum_out]))
        fake_rms = type("RMSNormalization", (), {"inputs": [sum_out, op.inputs[2]], "outputs": [op.outputs[0]], "axis": op.axis, "epsilon": op.epsilon, "dtype": op.dtype})()
        r_nodes, r_inits = _op_to_onnx_nodes_and_inits(fake_rms, uid_box)
        nodes.extend(r_nodes)
        inits.extend(r_inits)
        return nodes, inits

    if mapped == "__COMPOUND_HMATMUL__":
        cat_out = fresh("hmatmul_cat")
        split_name = fresh("hmatmul_splits")
        inits.append(numpy_helper.from_array(np.array(op.split_sizes, dtype=np.int64), name=split_name))
        nodes.append(helper.make_node("MatMul", list(op.inputs), [cat_out]))
        nodes.append(helper.make_node("Split", [cat_out, split_name], list(op.outputs), axis=-1))
        return nodes, inits

    if mapped == "__COMPOUND_GEGLU__":
        gate_in, up_in = op.inputs[0], op.inputs[1]
        approx_s = "tanh" if int(getattr(op, "approximate", 0)) == 1 else "none"
        g_out = fresh("geglu_gelu")
        nodes.append(helper.make_node("Gelu", [gate_in], [g_out], approximate=approx_s))
        nodes.append(helper.make_node("Mul", [g_out, up_in], [op.outputs[0]]))
        return nodes, inits

    if mapped == "__COMPOUND_MATMUL_TRANSB__":
        a_in, b_in = op.inputs[0], op.inputs[1]
        bias_in = op.inputs[2] if len(op.inputs) >= 3 and op.inputs[2] else ""
        bt_out = fresh("mmtb_bt")
        nodes.append(helper.make_node("Transpose", [b_in], [bt_out], perm=[1, 0]))
        if bias_in:
            mm_out = fresh("mmtb_mm")
            nodes.append(helper.make_node("MatMul", [a_in, bt_out], [mm_out]))
            nodes.append(helper.make_node("Add", [mm_out, bias_in], [op.outputs[0]]))
        else:
            nodes.append(helper.make_node("MatMul", [a_in, bt_out], [op.outputs[0]]))
        return nodes, inits

    if mapped == "__COMPOUND_ROPE__":
        x_in, cos_in, sin_in = op.inputs[0], op.inputs[1], op.inputs[2]
        pos_in = op.inputs[3] if len(op.inputs) >= 4 and op.inputs[3] else ""
        num_h = int(getattr(op, "num_heads", 0) or 1)
        interleaved = int(getattr(op, "interleaved", 0) or 0)
        x_shp = fresh("rope_xshp")
        nodes.append(helper.make_node("Shape", [x_in], [x_shp]))
        c0 = fresh("rope_c0")
        c1 = fresh("rope_c1")
        c2 = fresh("rope_c2")
        inits.append(numpy_helper.from_array(np.array([0], dtype=np.int64), name=c0))
        inits.append(numpy_helper.from_array(np.array([1], dtype=np.int64), name=c1))
        inits.append(numpy_helper.from_array(np.array([2], dtype=np.int64), name=c2))
        b_dim = fresh("rope_b")
        s_dim = fresh("rope_s")
        nodes.append(helper.make_node("Slice", [x_shp, c0, c1], [b_dim]))
        nodes.append(helper.make_node("Slice", [x_shp, c1, c2], [s_dim]))
        if pos_in:
            c_sel = fresh("rope_csel")
            s_sel = fresh("rope_ssel")
            nodes.append(helper.make_node("Gather", [cos_in, pos_in], [c_sel], axis=0))
            nodes.append(helper.make_node("Gather", [sin_in, pos_in], [s_sel], axis=0))
            ax_unsq = fresh("rope_unsq_ax")
            inits.append(numpy_helper.from_array(np.array([2], dtype=np.int64), name=ax_unsq))
            c_b = fresh("rope_cb")
            s_b = fresh("rope_sb")
            nodes.append(helper.make_node("Unsqueeze", [c_sel, ax_unsq], [c_b]))
            nodes.append(helper.make_node("Unsqueeze", [s_sel, ax_unsq], [s_b]))
        else:
            c_sl = fresh("rope_csl")
            s_sl = fresh("rope_ssl")
            nodes.append(helper.make_node("Slice", [cos_in, c0, s_dim, c0], [c_sl]))
            nodes.append(helper.make_node("Slice", [sin_in, c0, s_dim, c0], [s_sl]))
            ax_02 = fresh("rope_unsq02")
            inits.append(numpy_helper.from_array(np.array([0, 2], dtype=np.int64), name=ax_02))
            c_b = fresh("rope_cb")
            s_b = fresh("rope_sb")
            nodes.append(helper.make_node("Unsqueeze", [c_sl, ax_02], [c_b]))
            nodes.append(helper.make_node("Unsqueeze", [s_sl, ax_02], [s_b]))

        nh_c = fresh("rope_nh")
        m1_c = fresh("rope_m1")
        inits.append(numpy_helper.from_array(np.array([num_h], dtype=np.int64), name=nh_c))
        inits.append(numpy_helper.from_array(np.array([-1], dtype=np.int64), name=m1_c))
        shp4 = fresh("rope_shp4")
        nodes.append(helper.make_node("Concat", [b_dim, s_dim, nh_c, m1_c], [shp4], axis=0))
        x4 = fresh("rope_x4")
        nodes.append(helper.make_node("Reshape", [x_in, shp4], [x4]))

        if interleaved:
            two_c = fresh("rope_two")
            inits.append(numpy_helper.from_array(np.array([2], dtype=np.int64), name=two_c))
            shp5 = fresh("rope_shp5")
            nodes.append(helper.make_node("Concat", [b_dim, s_dim, nh_c, m1_c, two_c], [shp5], axis=0))
            x5 = fresh("rope_x5")
            nodes.append(helper.make_node("Reshape", [x4, shp5], [x5]))
            ax4 = fresh("rope_ax4")
            inits.append(numpy_helper.from_array(np.array([4], dtype=np.int64), name=ax4))
            x0_u = fresh("rope_x0u")
            x1_u = fresh("rope_x1u")
            nodes.append(helper.make_node("Slice", [x5, c0, c1, ax4], [x0_u]))
            nodes.append(helper.make_node("Slice", [x5, c1, two_c, ax4], [x1_u]))
            x0 = fresh("rope_x0")
            x1 = fresh("rope_x1")
            nodes.append(helper.make_node("Squeeze", [x0_u, ax4], [x0]))
            nodes.append(helper.make_node("Squeeze", [x1_u, ax4], [x1]))
        else:
            ax3 = fresh("rope_ax3")
            inits.append(numpy_helper.from_array(np.array([3], dtype=np.int64), name=ax3))
            x0 = fresh("rope_x0")
            x1 = fresh("rope_x1")
            nodes.append(helper.make_node("Split", [x4], [x0, x1], axis=3, num_outputs=2))

        x0c = fresh("rope_x0c")
        x1s = fresh("rope_x1s")
        x0s = fresh("rope_x0s")
        x1c = fresh("rope_x1c")
        y0 = fresh("rope_y0")
        y1 = fresh("rope_y1")
        nodes.append(helper.make_node("Mul", [x0, c_b], [x0c]))
        nodes.append(helper.make_node("Mul", [x1, s_b], [x1s]))
        nodes.append(helper.make_node("Sub", [x0c, x1s], [y0]))
        nodes.append(helper.make_node("Mul", [x0, s_b], [x0s]))
        nodes.append(helper.make_node("Mul", [x1, c_b], [x1c]))
        nodes.append(helper.make_node("Add", [x0s, x1c], [y1]))

        if interleaved:
            ax4b = fresh("rope_ax4b")
            inits.append(numpy_helper.from_array(np.array([4], dtype=np.int64), name=ax4b))
            y0u = fresh("rope_y0u")
            y1u = fresh("rope_y1u")
            ycat = fresh("rope_ycat")
            nodes.append(helper.make_node("Unsqueeze", [y0, ax4b], [y0u]))
            nodes.append(helper.make_node("Unsqueeze", [y1, ax4b], [y1u]))
            nodes.append(helper.make_node("Concat", [y0u, y1u], [ycat], axis=4))
            nodes.append(helper.make_node("Reshape", [ycat, x_shp], [op.outputs[0]]))
        else:
            ycat = fresh("rope_ycat")
            nodes.append(helper.make_node("Concat", [y0, y1], [ycat], axis=3))
            nodes.append(helper.make_node("Reshape", [ycat, x_shp], [op.outputs[0]]))
        return nodes, inits

    if mapped == "__COMPOUND_FLASH_ATTN__":
        q_in, k_in, v_in = op.inputs[0], op.inputs[1], op.inputs[2]
        bias_in = op.inputs[3] if len(op.inputs) >= 4 and op.inputs[3] else ""
        rank = int(getattr(op, "_fused_rank", 0) or 3)
        qh = int(getattr(op, "q_num_heads", 1) or 1)
        kvh = int(getattr(op, "kv_num_heads", qh) or qh)
        is_causal = int(getattr(op, "is_causal", 0))
        np_dt = DTYPE_TO_NUMPY.get(op.dtype, np.float32)

        q_shp = fresh("fa_qshp")
        nodes.append(helper.make_node("Shape", [q_in], [q_shp]))
        c0 = fresh("fa_c0")
        c1 = fresh("fa_c1")
        c2 = fresh("fa_c2")
        cm1 = fresh("fa_cm1")
        inits.append(numpy_helper.from_array(np.array([0], dtype=np.int64), name=c0))
        inits.append(numpy_helper.from_array(np.array([1], dtype=np.int64), name=c1))
        inits.append(numpy_helper.from_array(np.array([2], dtype=np.int64), name=c2))
        inits.append(numpy_helper.from_array(np.array([-1], dtype=np.int64), name=cm1))

        if rank == 3:
            b_d = fresh("fa_b")
            sq_d = fresh("fa_sq")
            k_shp = fresh("fa_kshp")
            sk_d = fresh("fa_sk")
            qh_c = fresh("fa_qhc")
            kvh_c = fresh("fa_kvhc")
            inits.append(numpy_helper.from_array(np.array([qh], dtype=np.int64), name=qh_c))
            inits.append(numpy_helper.from_array(np.array([kvh], dtype=np.int64), name=kvh_c))
            nodes.append(helper.make_node("Slice", [q_shp, c0, c1], [b_d]))
            nodes.append(helper.make_node("Slice", [q_shp, c1, c2], [sq_d]))
            nodes.append(helper.make_node("Shape", [k_in], [k_shp]))
            nodes.append(helper.make_node("Slice", [k_shp, c1, c2], [sk_d]))
            q4_s = fresh("fa_q4s")
            k4_s = fresh("fa_k4s")
            q4_t = fresh("fa_q4t")
            k4_t = fresh("fa_k4t")
            v4_t = fresh("fa_v4t")
            q4 = fresh("fa_q4")
            k4_raw = fresh("fa_k4raw")
            v4_raw = fresh("fa_v4raw")
            nodes.append(helper.make_node("Concat", [b_d, sq_d, qh_c, cm1], [q4_s], axis=0))
            nodes.append(helper.make_node("Concat", [b_d, sk_d, kvh_c, cm1], [k4_s], axis=0))
            nodes.append(helper.make_node("Reshape", [q_in, q4_s], [q4_t]))
            nodes.append(helper.make_node("Reshape", [k_in, k4_s], [k4_t]))
            nodes.append(helper.make_node("Reshape", [v_in, k4_s], [v4_t]))
            nodes.append(helper.make_node("Transpose", [q4_t], [q4], perm=[0, 2, 1, 3]))
            nodes.append(helper.make_node("Transpose", [k4_t], [k4_raw], perm=[0, 2, 1, 3]))
            nodes.append(helper.make_node("Transpose", [v4_t], [v4_raw], perm=[0, 2, 1, 3]))
        else:
            q4 = q_in
            k4_raw = k_in
            v4_raw = v_in
            c3 = fresh("fa_c3")
            inits.append(numpy_helper.from_array(np.array([3], dtype=np.int64), name=c3))
            b_d = fresh("fa_b")
            sq_d = fresh("fa_sq")
            k_shp = fresh("fa_kshp")
            sk_d = fresh("fa_sk")
            nodes.append(helper.make_node("Slice", [q_shp, c0, c1], [b_d]))
            nodes.append(helper.make_node("Slice", [q_shp, c2, c3], [sq_d]))
            nodes.append(helper.make_node("Shape", [k_in], [k_shp]))
            nodes.append(helper.make_node("Slice", [k_shp, c2, c3], [sk_d]))

        if qh != kvh and qh % kvh == 0:
            rep = qh // kvh
            ax2 = fresh("fa_ax2")
            rep_t = fresh("fa_rept")
            qh_c2 = fresh("fa_qhc2")
            inits.append(numpy_helper.from_array(np.array([2], dtype=np.int64), name=ax2))
            inits.append(numpy_helper.from_array(np.array([1, 1, rep, 1, 1], dtype=np.int64), name=rep_t))
            inits.append(numpy_helper.from_array(np.array([qh], dtype=np.int64), name=qh_c2))
            ku = fresh("fa_ku")
            vu = fresh("fa_vu")
            ktl = fresh("fa_ktl")
            vtl = fresh("fa_vtl")
            exp_s = fresh("fa_exps")
            k4 = fresh("fa_k4")
            v4 = fresh("fa_v4")
            nodes.append(helper.make_node("Unsqueeze", [k4_raw, ax2], [ku]))
            nodes.append(helper.make_node("Unsqueeze", [v4_raw, ax2], [vu]))
            nodes.append(helper.make_node("Tile", [ku, rep_t], [ktl]))
            nodes.append(helper.make_node("Tile", [vu, rep_t], [vtl]))
            nodes.append(helper.make_node("Concat", [b_d, qh_c2, sk_d, cm1], [exp_s], axis=0))
            nodes.append(helper.make_node("Reshape", [ktl, exp_s], [k4]))
            nodes.append(helper.make_node("Reshape", [vtl, exp_s], [v4]))
        else:
            k4 = k4_raw
            v4 = v4_raw

        c3d = fresh("fa_c3d")
        c4d = fresh("fa_c4d")
        inits.append(numpy_helper.from_array(np.array([3], dtype=np.int64), name=c3d))
        inits.append(numpy_helper.from_array(np.array([4], dtype=np.int64), name=c4d))
        q4_shp = fresh("fa_q4shp")
        hd_i64 = fresh("fa_hdi64")
        hd_f = fresh("fa_hdf")
        hd_rt = fresh("fa_hdrt")
        nodes.append(helper.make_node("Shape", [q4], [q4_shp]))
        nodes.append(helper.make_node("Slice", [q4_shp, c3d, c4d], [hd_i64]))
        kt_out = fresh("fa_kt")
        sc_out = fresh("fa_qk")
        mul_out = fresh("fa_scaled")
        nodes.append(helper.make_node("Transpose", [k4], [kt_out], perm=[0, 1, 3, 2]))
        nodes.append(helper.make_node("MatMul", [q4, kt_out], [sc_out]))

        raw_sc = float(getattr(op, "scale", 0.0) or 0.0)
        if raw_sc > 0.0:
            scale_name = fresh("fa_scale")
            inits.append(numpy_helper.from_array(np.array(raw_sc, dtype=np_dt), name=scale_name))
            nodes.append(helper.make_node("Mul", [sc_out, scale_name], [mul_out]))
        else:
            nodes.append(helper.make_node("Cast", [hd_i64], [hd_f], to=int(_DTYPE_TO_ONNX_PROTO.get(op.dtype, TensorProto.FLOAT))))
            nodes.append(helper.make_node("Sqrt", [hd_f], [hd_rt]))
            nodes.append(helper.make_node("Div", [sc_out, hd_rt], [mul_out]))

        pre_sm = mul_out
        if bias_in:
            b_out = fresh("fa_biased")
            nodes.append(helper.make_node("Add", [pre_sm, bias_in], [b_out]))
            pre_sm = b_out

        if is_causal:
            s0_sc = fresh("fa_s0")
            s1_sc = fresh("fa_s1")
            sq_sc = fresh("fa_sqsc")
            sk_sc = fresh("fa_sksc")
            inits.append(numpy_helper.from_array(np.array(0, dtype=np.int64), name=s0_sc))
            inits.append(numpy_helper.from_array(np.array(1, dtype=np.int64), name=s1_sc))
            nodes.append(helper.make_node("Squeeze", [sq_d, c0], [sq_sc]))
            nodes.append(helper.make_node("Squeeze", [sk_d, c0], [sk_sc]))
            rq = fresh("fa_rq")
            rk = fresh("fa_rk")
            diff = fresh("fa_diff")
            rq_off = fresh("fa_rqoff")
            ax_q = fresh("fa_axq")
            ax_k = fresh("fa_axk")
            inits.append(numpy_helper.from_array(np.array([0, 1, 3], dtype=np.int64), name=ax_q))
            inits.append(numpy_helper.from_array(np.array([0, 1, 2], dtype=np.int64), name=ax_k))
            rqu = fresh("fa_rqu")
            rku = fresh("fa_rku")
            gt = fresh("fa_gt")
            ninf = fresh("fa_ninf")
            inits.append(numpy_helper.from_array(np.array(-1e9, dtype=np_dt), name=ninf))
            masked = fresh("fa_masked")
            nodes.append(helper.make_node("Range", [s0_sc, sq_sc, s1_sc], [rq]))
            nodes.append(helper.make_node("Range", [s0_sc, sk_sc, s1_sc], [rk]))
            nodes.append(helper.make_node("Sub", [sk_sc, sq_sc], [diff]))
            nodes.append(helper.make_node("Add", [rq, diff], [rq_off]))
            nodes.append(helper.make_node("Unsqueeze", [rq_off, ax_q], [rqu]))
            nodes.append(helper.make_node("Unsqueeze", [rk, ax_k], [rku]))
            nodes.append(helper.make_node("Greater", [rku, rqu], [gt]))
            nodes.append(helper.make_node("Where", [gt, ninf, pre_sm], [masked]))
            pre_sm = masked

        sm_out = fresh("fa_probs")
        nodes_y4 = fresh("fa_y4") if rank == 3 else op.outputs[0]
        nodes.append(helper.make_node("Softmax", [pre_sm], [sm_out], axis=-1))
        nodes.append(helper.make_node("MatMul", [sm_out, v4], [nodes_y4]))
        if rank == 3:
            yt = fresh("fa_yt")
            nodes.append(helper.make_node("Transpose", [nodes_y4], [yt], perm=[0, 2, 1, 3]))
            nodes.append(helper.make_node("Reshape", [yt, q_shp], [op.outputs[0]]))
        return nodes, inits

    attrs = {}
    if cls_name in {"Conv", "ConvTranspose"}:
        attrs["group"] = int(op.group)
        for k in ("pads", "strides", "dilations", "kernel_shape", "output_padding", "output_shape"):
            val = getattr(op, k, None)
            if val is not None:
                attrs[k] = [int(v) for v in val]
        if getattr(op, "auto_pad", "NOTSET") not in (None, "NOTSET"):
            attrs["auto_pad"] = op.auto_pad
    elif cls_name == "Gemm":
        attrs = {"alpha": float(op.alpha), "beta": float(op.beta), "transA": int(op.transA), "transB": int(op.transB)}
    elif cls_name in {"Softmax", "LogSoftmax", "Flatten", "Gather", "Concat"}:
        attrs["axis"] = int(op.axis)
    elif cls_name == "LayerNormalization":
        attrs = {"axis": int(op.axis), "epsilon": float(op.epsilon)}
    elif cls_name in {"BatchNormalization", "InstanceNormalization"}:
        attrs["epsilon"] = float(op.epsilon)
    elif cls_name in {"MaxPool", "AveragePool"}:
        attrs["kernel_shape"] = [int(v) for v in op.kernel_shape]
        if op.pads is not None:
            attrs["pads"] = [int(v) for v in op.pads]
        if op.strides is not None:
            attrs["strides"] = [int(v) for v in op.strides]
        if getattr(op, "dilations", None) is not None and cls_name == "MaxPool":
            attrs["dilations"] = [int(v) for v in op.dilations]
        attrs["ceil_mode"] = int(getattr(op, "ceil_mode", 0))
        if cls_name == "AveragePool":
            attrs["count_include_pad"] = int(getattr(op, "count_include_pad", 0))
    elif cls_name == "Transpose" and op.perm is not None:
        attrs["perm"] = [int(v) for v in op.perm]
    elif cls_name == "Cast":
        attrs["to"] = int(_DTYPE_TO_ONNX_PROTO[op.dtype])
    elif cls_name == "Gelu":
        attrs["approximate"] = getattr(op, "approximate", "none")
    elif cls_name in {"Elu", "LeakyRelu"}:
        attrs["alpha"] = float(op.alpha)
    elif cls_name == "Selu":
        attrs = {"alpha": float(op.alpha), "gamma": float(op.gamma)}
    elif cls_name == "HardSigmoid":
        attrs = {"alpha": float(op.alpha), "beta": float(op.beta)}
    elif cls_name in {"ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceProd"}:
        attrs["keepdims"] = int(op.keepdims)
        if len(op.inputs) == 1 and getattr(op, "axes", None) is not None:
            axes_name = fresh("red_axes")
            inits.append(numpy_helper.from_array(np.array(op.axes, dtype=np.int64), name=axes_name))
            nodes.append(helper.make_node(mapped, [op.inputs[0], axes_name], list(op.outputs), **attrs))
            return nodes, inits
    elif cls_name in {"Squeeze", "Unsqueeze"} and len(op.inputs) == 1 and getattr(op, "axes", None) is not None:
        axes_name = fresh("sq_axes")
        inits.append(numpy_helper.from_array(np.array(op.axes, dtype=np.int64), name=axes_name))
        nodes.append(helper.make_node(mapped, [op.inputs[0], axes_name], list(op.outputs)))
        return nodes, inits

    clean_ins = list(op.inputs)
    while clean_ins and clean_ins[-1] == "":
        clean_ins.pop()
    nodes.append(helper.make_node(mapped, clean_ins, list(op.outputs), name=op.name or fresh(mapped), **attrs))
    return nodes, inits


def export_subgraph_to_onnx(
    sub_ops: list,
    input_names: list[str],
    output_names: list[str],
    edge_meta: dict[str, tuple[tuple | None, str]],
    opset: int = 20,
    graph_name: str = "trt_subgraph",
    *,
    dynamic_axes: dict[str, dict[int, str]] | None = None,
) -> onnx.ModelProto:
    nodes = []
    inits = []
    custom_domains = set()
    uid_box = [0]

    for op in sub_ops:
        if op.__class__.__name__ == "CustomOperator" and op.domain:
            custom_domains.add(op.domain)
        elif op.__class__.__name__ in {"MatMulNBits", "QuantizedKVAttention"}:
            custom_domains.add("orin.llm")
        elif op.__class__.__name__ == "FlashAttention" and (
            int(getattr(op, "window_size", -1)) >= 0
            or float(getattr(op, "softcap", 0.0)) != 0.0
            or bool(getattr(op, "_force_trt_plugin", False))
        ):
            custom_domains.add("orin.arch")
        n_list, i_list = _op_to_onnx_nodes_and_inits(op, uid_box)
        nodes.extend(n_list)
        inits.extend(i_list)

    dyn_map = dict(dynamic_axes or {})

    def make_vi(edge_name: str):
        shp, dt = edge_meta.get(edge_name, (None, "float32"))
        proto_dt = _DTYPE_TO_ONNX_PROTO.get(dt, TensorProto.FLOAT)
        ax_map = dyn_map.get(edge_name, {})
        dims = None if shp is None else [
            str(ax_map[idx]) if idx in ax_map else (int(d) if d is not None else f"dim_{idx}")
            for idx, d in enumerate(shp)
        ]
        return helper.make_tensor_value_info(edge_name, proto_dt, dims)

    in_vis = [make_vi(na) for na in input_names]
    out_vis = [make_vi(na) for na in output_names]
    g_proto = helper.make_graph(nodes, graph_name, in_vis, out_vis, initializer=inits)
    opset_imports = [helper.make_opsetid("", int(opset))]
    for dom in sorted(custom_domains):
        opset_imports.append(helper.make_opsetid(dom, 1))
    return helper.make_model(g_proto, opset_imports=opset_imports, ir_version=9)


class TensorRTEngineRunner:
    def __init__(
        self,
        onnx_model: onnx.ModelProto,
        input_names: list[str],
        output_names: list[str],
        *,
        fp16: bool = True,
        int8: bool = False,
        dla_core: int | None = None,
        gpu_fallback: bool = True,
        workspace_bytes: int = 1 << 28,
        cache_dir: str | Path | None = None,
        plugin_libs: list[str] | tuple[str, ...] | None = None,
        int8_calibrator=None,
        calib_cache_path: str | Path | None = None,
        fp16_tensors: set[str] | list[str] | tuple[str, ...] | None = None,
        dynamic_seq_axes: dict[str, int] | None = None,
        min_seq_len: int = 1,
        opt_seq_len: int = 128,
        max_seq_len: int = 2048,
    ):
        self.onnx_bytes = onnx_model.SerializeToString()
        self.input_names = list(input_names)
        self.output_names = list(output_names)
        self.fp16 = bool(fp16)
        self.int8 = bool(int8)
        self.dla_core = int(dla_core) if dla_core is not None else None
        self.gpu_fallback = bool(gpu_fallback)
        self.workspace_bytes = int(workspace_bytes)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.plugin_libs = [str(p) for p in (plugin_libs or ())]
        self.int8_calibrator = int8_calibrator
        self.calib_cache_path = Path(calib_cache_path) if calib_cache_path is not None else None
        self.fp16_tensors = set(fp16_tensors or ())
        self.dynamic_seq_axes = {str(k): int(v) for k, v in (dynamic_seq_axes or {}).items()}
        self.min_seq_len = max(1, int(min_seq_len))
        self.max_seq_len = max(self.min_seq_len, int(max_seq_len))
        self.opt_seq_len = min(self.max_seq_len, max(self.min_seq_len, int(opt_seq_len)))
        self._engine = None
        self._context = None
        self._loaded_shape_sig = None
        self.last_engine_path = None

    def _calib_digest(self) -> str:
        if not self.int8:
            return ""
        if self.int8_calibrator is not None and hasattr(self.int8_calibrator, "cache_digest"):
            return str(self.int8_calibrator.cache_digest())
        if self.calib_cache_path is not None and self.calib_cache_path.exists():
            return hashlib.sha256(self.calib_cache_path.read_bytes()).hexdigest()[:16]
        return "uncalibrated"

    def resolve_optimization_profile_shapes(
        self, input_shapes: dict[str, tuple[int, ...]]
    ) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]:
        min_s: dict[str, tuple[int, ...]] = {}
        opt_s: dict[str, tuple[int, ...]] = {}
        max_s: dict[str, tuple[int, ...]] = {}
        for k, shp in input_shapes.items():
            base = [int(d) for d in shp]
            if k in self.dynamic_seq_axes and 0 <= self.dynamic_seq_axes[k] < len(base):
                ax = self.dynamic_seq_axes[k]
                cur_d = base[ax]
                hi = max(self.max_seq_len, cur_d)
                lo = min(self.min_seq_len, hi)
                md = min(hi, max(lo, self.opt_seq_len))
                s_lo, s_md, s_hi = list(base), list(base), list(base)
                s_lo[ax], s_md[ax], s_hi[ax] = lo, md, hi
                min_s[k], opt_s[k], max_s[k] = tuple(s_lo), tuple(s_md), tuple(s_hi)
            else:
                min_s[k] = opt_s[k] = max_s[k] = tuple(base)
        return min_s, opt_s, max_s

    def cache_key(self, input_shapes: dict[str, tuple[int, ...]]) -> str:
        min_s, opt_s, max_s = self.resolve_optimization_profile_shapes(input_shapes)
        meta = {
            "onnx_sha256": hashlib.sha256(self.onnx_bytes).hexdigest(),
            "min_shapes": {k: list(v) for k, v in sorted(min_s.items())},
            "opt_shapes": {k: list(v) for k, v in sorted(opt_s.items())},
            "max_shapes": {k: list(v) for k, v in sorted(max_s.items())},
            "fp16": self.fp16,
            "int8": self.int8,
            "calib": self._calib_digest(),
            "fp16_tensors": sorted(self.fp16_tensors),
            "dla_core": self.dla_core,
            "gpu_fallback": self.gpu_fallback,
            "workspace_bytes": self.workspace_bytes,
            "arch": platform.machine(),
            "trt_ver": _trt.__version__ if _trt is not None else "trtexec",
        }
        return hashlib.sha256(json.dumps(meta, sort_keys=True).encode("utf-8")).hexdigest()[:24]

    def engine_cache_path(self, input_shapes: dict[str, tuple[int, ...]]) -> Path | None:
        if self.cache_dir is None:
            return None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir / f"trt_orin_{self.cache_key(input_shapes)}.engine"

    def resolved_calib_cache_path(self, input_shapes: dict[str, tuple[int, ...]]) -> Path | None:
        if self.calib_cache_path is not None:
            return self.calib_cache_path
        if self.int8_calibrator is not None and getattr(self.int8_calibrator, "cache_file", None) is not None:
            return Path(self.int8_calibrator.cache_file)
        if self.cache_dir is not None and self.int8:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            return self.cache_dir / f"trt_orin_{self.cache_key(input_shapes)}.calib"
        return None

    def _load_plugins(self):
        for plib in self.plugin_libs:
            ctypes.CDLL(str(Path(plib).expanduser().resolve()), mode=ctypes.RTLD_GLOBAL)
        if _trt is not None:
            logger = _trt.Logger(_trt.Logger.ERROR)
            _trt.init_libnvinfer_plugins(logger, "")

    def _apply_int8_dynamic_ranges_and_constraints(self, network, config):
        amaxes = getattr(self.int8_calibrator, "tensor_amaxes", None) or {}
        if amaxes:
            for i in range(network.num_inputs):
                t = network.get_input(i)
                if t.name in amaxes and hasattr(t, "dynamic_range"):
                    am = float(amaxes[t.name])
                    t.dynamic_range = (-am, am)
            for l_idx in range(network.num_layers):
                layer = network.get_layer(l_idx)
                for o_idx in range(layer.num_outputs):
                    out_t = layer.get_output(o_idx)
                    if out_t is not None and out_t.name in amaxes and hasattr(out_t, "dynamic_range"):
                        am = float(amaxes[out_t.name])
                        out_t.dynamic_range = (-am, am)

        if self.fp16_tensors and hasattr(_trt.BuilderFlag, "PREFER_PRECISION_CONSTRAINTS"):
            config.set_flag(_trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
            for l_idx in range(network.num_layers):
                layer = network.get_layer(l_idx)
                hit = layer.name in self.fp16_tensors
                if not hit:
                    for o_idx in range(layer.num_outputs):
                        out_t = layer.get_output(o_idx)
                        if out_t is not None and out_t.name in self.fp16_tensors:
                            hit = True
                            break
                if hit:
                    layer.precision = _trt.DataType.HALF

    def build_serialized_engine(self, input_shapes: dict[str, tuple[int, ...]]) -> bytes:
        cache_path = self.engine_cache_path(input_shapes)
        if cache_path is not None and cache_path.exists():
            self.last_engine_path = str(cache_path)
            return cache_path.read_bytes()

        calib_path = self.resolved_calib_cache_path(input_shapes)
        if self.int8 and self.int8_calibrator is not None and calib_path is not None:
            if getattr(self.int8_calibrator, "cache_file", None) is None:
                self.int8_calibrator.cache_file = calib_path
            raw_calib = self.int8_calibrator.read_calibration_cache()
            if raw_calib and not calib_path.exists():
                calib_path.parent.mkdir(parents=True, exist_ok=True)
                calib_path.write_bytes(raw_calib)

        self._load_plugins()
        if _trt is not None:
            logger = _trt.Logger(_trt.Logger.ERROR)
            builder = _trt.Builder(logger)
            flag = 1 << int(_trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
            network = builder.create_network(flag)
            parser = _trt.OnnxParser(network, logger)
            if not parser.parse(self.onnx_bytes):
                errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
                raise RuntimeError(f"TensorRT ONNX parse failed: {'; '.join(errs)}")
            config = builder.create_builder_config()
            if hasattr(config, "set_memory_pool_limit"):
                config.set_memory_pool_limit(_trt.MemoryPoolType.WORKSPACE, self.workspace_bytes)
            else:
                config.max_workspace_size = self.workspace_bytes
            if self.fp16 and getattr(builder, "platform_has_fast_fp16", True):
                config.set_flag(_trt.BuilderFlag.FP16)
            if self.int8 and getattr(builder, "platform_has_fast_int8", True):
                config.set_flag(_trt.BuilderFlag.INT8)
                if self.int8_calibrator is not None:
                    self.int8_calibrator.reset()
                    config.int8_calibrator = self.int8_calibrator
                self._apply_int8_dynamic_ranges_and_constraints(network, config)
            if self.dla_core is not None and getattr(builder, "num_DLA_cores", 0) > self.dla_core:
                config.default_device_type = _trt.DeviceType.DLA
                config.DLA_core = self.dla_core
                if self.gpu_fallback:
                    config.set_flag(_trt.BuilderFlag.GPU_FALLBACK)
            min_s, opt_s, max_s = self.resolve_optimization_profile_shapes(input_shapes)
            profile = builder.create_optimization_profile()
            has_dynamic = False
            for i in range(network.num_inputs):
                inp = network.get_input(i)
                if (any(int(d) < 0 for d in inp.shape) or inp.name in self.dynamic_seq_axes) and inp.name in input_shapes:
                    profile.set_shape(inp.name, min_s[inp.name], opt_s[inp.name], max_s[inp.name])
                    has_dynamic = True
            if has_dynamic:
                config.add_optimization_profile(profile)
            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError("TensorRT failed to build serialized engine")
            raw_bytes = bytes(serialized)
            if cache_path is not None:
                cache_path.write_bytes(raw_bytes)
                self.last_engine_path = str(cache_path)
            return raw_bytes

        cli = trtexec_path()
        if cli is None:
            raise RuntimeError("Neither Python `tensorrt` nor `trtexec` is installed on this host")
        with tempfile.TemporaryDirectory() as tmp:
            onnx_file = Path(tmp) / "sub.onnx"
            eng_file = cache_path if cache_path is not None else (Path(tmp) / "sub.engine")
            onnx_file.write_bytes(self.onnx_bytes)
            cmd = [cli, f"--onnx={onnx_file}", f"--saveEngine={eng_file}"]
            if self.fp16:
                cmd.append("--fp16")
            if self.int8:
                cmd.append("--int8")
                if calib_path is not None and calib_path.exists():
                    cmd.append(f"--calib={calib_path}")
            if self.dla_core is not None:
                cmd.append(f"--useDLACore={self.dla_core}")
                if self.gpu_fallback:
                    cmd.append("--allowGPUFallback")
            for plib in self.plugin_libs:
                cmd.append(f"--staticPlugins={plib}")
            if input_shapes:
                min_s, opt_s, max_s = self.resolve_optimization_profile_shapes(input_shapes)
                if self.dynamic_seq_axes:
                    cmd.append("--minShapes=" + ",".join(f"{k}:{'x'.join(str(d) for d in v)}" for k, v in min_s.items()))
                    cmd.append("--optShapes=" + ",".join(f"{k}:{'x'.join(str(d) for d in v)}" for k, v in opt_s.items()))
                    cmd.append("--maxShapes=" + ",".join(f"{k}:{'x'.join(str(d) for d in v)}" for k, v in max_s.items()))
                else:
                    spec = ",".join(f"{k}:{'x'.join(str(d) for d in v)}" for k, v in input_shapes.items())
                    cmd.append(f"--shapes={spec}")
            subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            self.last_engine_path = str(eng_file)
            return eng_file.read_bytes()

    def execute(self, input_arrays: dict[str, np.ndarray], output_specs: list[tuple[tuple[int, ...], str]]):
        if _trt is None:
            raise RuntimeError("TensorRT Python runtime is not installed")
        cudart = _load_cudart()
        if cudart is None:
            raise RuntimeError("CUDA runtime (libcudart.so) not found")

        shape_sig = {k: tuple(int(d) for d in v.shape) for k, v in input_arrays.items()}
        prof_key = self.cache_key(shape_sig)
        if self._engine is None or self._loaded_shape_sig != prof_key:
            engine_bytes = self.build_serialized_engine(shape_sig)
            logger = _trt.Logger(_trt.Logger.ERROR)
            runtime = _trt.Runtime(logger)
            self._engine = runtime.deserialize_cuda_engine(engine_bytes)
            self._context = self._engine.create_execution_context()
            self._loaded_shape_sig = prof_key

        dev_ptrs = {}
        out_arrays = []
        try:
            for name in self.input_names:
                arr = np.ascontiguousarray(input_arrays[name])
                if hasattr(self._context, "set_input_shape"):
                    self._context.set_input_shape(name, tuple(int(d) for d in arr.shape))
                dptr = ctypes.c_void_p()
                nbytes = max(16, int(arr.nbytes))
                if cudart.cudaMalloc(ctypes.byref(dptr), ctypes.c_size_t(nbytes)) != 0:
                    raise MemoryError(f"cudaMalloc failed for TensorRT input {name}")
                dev_ptrs[name] = dptr
                if arr.nbytes > 0:
                    cudart.cudaMemcpy(dptr, ctypes.c_void_p(int(arr.ctypes.data)), ctypes.c_size_t(int(arr.nbytes)), 1)

            for name, (shp, dt) in zip(self.output_names, output_specs):
                np_dt = DTYPE_TO_NUMPY[dt]
                out_arr = np.empty(shp, dtype=np_dt)
                out_arrays.append((name, out_arr, dt))
                dptr = ctypes.c_void_p()
                nbytes = max(16, int(out_arr.nbytes))
                if cudart.cudaMalloc(ctypes.byref(dptr), ctypes.c_size_t(nbytes)) != 0:
                    raise MemoryError(f"cudaMalloc failed for TensorRT output {name}")
                dev_ptrs[name] = dptr

            if hasattr(self._context, "set_tensor_address") and hasattr(self._context, "execute_async_v3"):
                for name, dptr in dev_ptrs.items():
                    self._context.set_tensor_address(name, int(dptr.value or 0))
                ok = self._context.execute_async_v3(0)
            else:
                num_io = getattr(self._engine, "num_bindings", len(dev_ptrs))
                bindings = [0] * num_io
                for name, dptr in dev_ptrs.items():
                    b_idx = self._engine.get_binding_index(name)
                    bindings[b_idx] = int(dptr.value or 0)
                ok = self._context.execute_v2(bindings)
            if not ok:
                raise RuntimeError("TensorRT execution context returned failure")

            results = []
            for name, out_arr, dt in out_arrays:
                if out_arr.nbytes > 0:
                    cudart.cudaMemcpy(
                        ctypes.c_void_p(int(out_arr.ctypes.data)),
                        dev_ptrs[name],
                        ctypes.c_size_t(int(out_arr.nbytes)),
                        2,
                    )
                results.append(Tensor(*out_arr.shape, dtype=dt, data=out_arr))
            return results[0] if len(results) == 1 else tuple(results)
        finally:
            for dptr in dev_ptrs.values():
                if dptr.value:
                    cudart.cudaFree(dptr)


class TensorRTSubgraphOp(Ops):
    is_trt_subgraph = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        sub_ops: list,
        onnx_model: onnx.ModelProto,
        fp16: bool = True,
        int8: bool = False,
        dla_core: int | None = None,
        gpu_fallback: bool = True,
        workspace_bytes: int = 1 << 28,
        cache_dir: str | Path | None = None,
        plugin_libs: list[str] | tuple[str, ...] | None = None,
        int8_calibrator=None,
        calib_cache_path: str | Path | None = None,
        fp16_tensors: set[str] | list[str] | tuple[str, ...] | None = None,
        allow_fallback: bool = True,
        fallback_device: str | None = None,
        dynamic_seq_axes: dict[str, int] | None = None,
        min_seq_len: int = 1,
        opt_seq_len: int = 128,
        max_seq_len: int = 2048,
    ):
        super().__init__(inputs, outputs)
        self.sub_ops = list(sub_ops)
        self.onnx_model = onnx_model
        self.allow_fallback = bool(allow_fallback)
        self.int8_calibrator = int8_calibrator
        fb_dev = fallback_device or ("cuda" if nn.cuda_is_available() else "cpu")
        self.fallback_graph = nn.Graph(
            [copy.copy(op) for op in self.sub_ops],
            list(inputs),
            list(outputs),
            optimize_ir=True,
            device=fb_dev,
        )
        all_plugins = list(plugin_libs or ())
        for op in self.sub_ops:
            plib = getattr(op, "trt_plugin_library", None)
            if plib and plib not in all_plugins:
                all_plugins.append(plib)
        self.runner = TensorRTEngineRunner(
            onnx_model,
            list(inputs),
            list(outputs),
            fp16=fp16,
            int8=int8,
            dla_core=dla_core,
            gpu_fallback=gpu_fallback,
            workspace_bytes=workspace_bytes,
            cache_dir=cache_dir,
            plugin_libs=all_plugins,
            int8_calibrator=int8_calibrator,
            calib_cache_path=calib_cache_path,
            fp16_tensors=fp16_tensors,
            dynamic_seq_axes=dynamic_seq_axes,
            min_seq_len=min_seq_len,
            opt_seq_len=opt_seq_len,
            max_seq_len=max_seq_len,
        )
        self.last_backend = None

    def forward(self, *input_tensors):
        if trt_is_available():
            try:
                metas = [Tensor_(*t.size, dtype=t.dtype) for t in input_tensors]
                out_meta = self.fallback_graph.forward_(*metas)
                meta_list = list(out_meta) if isinstance(out_meta, tuple) else [out_meta]
                out_specs = [(tuple(int(d) for d in m.size), m.dtype) for m in meta_list]
                in_map = {
                    na: nn.storage_to_onnx_array(t.data, t.dtype)
                    for na, t in zip(self.inputs, input_tensors)
                }
                res = self.runner.execute(in_map, out_specs)
                self.last_backend = "tensorrt"
                return res
            except Exception:
                if not self.allow_fallback:
                    raise
        elif not self.allow_fallback:
            raise RuntimeError(
                "TensorRT runtime is unavailable on this machine and allow_fallback=False"
            )
        self.last_backend = f"fallback:{self.fallback_graph.device}"
        return self.fallback_graph.forward(*input_tensors)

    def forward_(self, *input_metas):
        return self.fallback_graph.forward_(*input_metas)


def _trace_intermediate_calibration_batches(
    raw_ops: list,
    graph_inputs: list[str],
    top_calibrator,
) -> dict[str, list[np.ndarray]]:
    edge_batches: dict[str, list[np.ndarray]] = {}
    for batch in top_calibrator.batches:
        env: dict[str, Tensor] = {}
        for na in graph_inputs:
            arr = batch[na]
            dt = top_calibrator.input_specs[na][1] if na in top_calibrator.input_specs else "float32"
            t_in = Tensor(*arr.shape, dtype=dt, data=arr)
            env[na] = t_in
            edge_batches.setdefault(na, []).append(arr)

        for op in raw_ops:
            if op.__class__.__name__ == "Constant" and not op.inputs and hasattr(op, "static_tensor"):
                st = op.static_tensor()
                if op.outputs and op.outputs[0]:
                    env[op.outputs[0]] = st
                continue
            op_ins = [None if not i else env[i] for i in op.inputs]
            raw = op.forward(*op_ins)
            res = raw["tensor"] if isinstance(raw, dict) and "tensor" in raw else raw
            outs = list(res) if isinstance(res, (list, tuple)) else [res]
            for o_na, o_val in zip(op.outputs, outs):
                if o_na and isinstance(o_val, Tensor):
                    env[o_na] = o_val
                    edge_batches.setdefault(o_na, []).append(
                        np.ascontiguousarray(nn.storage_to_onnx_array(o_val.data, o_val.dtype))
                    )
    return edge_batches


def partition_for_tensorrt(
    graph: "nn.Graph",
    sample_inputs: list | tuple | None = None,
    *,
    fp16: bool = True,
    int8: bool = False,
    int8_calibrator=None,
    calib_cache_path: str | Path | None = None,
    int8_algorithm: str = "entropy",
    fp16_tensors: set[str] | list[str] | tuple[str, ...] | None = None,
    auto_protect_low_sqnr: bool = False,
    min_sqnr_db: float = 28.0,
    dla_core: int | None = None,
    gpu_fallback: bool = True,
    workspace_bytes: int = 1 << 28,
    cache_dir: str | Path | None = None,
    plugin_libs: list[str] | tuple[str, ...] | None = None,
    plugin_ops: set[tuple[str, str]] | None = None,
    min_subgraph_ops: int = 1,
    allow_fallback: bool = True,
    fallback_device: str | None = None,
    opset: int = 20,
    dynamic_seq: bool = False,
    min_seq_len: int = 1,
    opt_seq_len: int = 128,
    max_seq_len: int = 2048,
) -> "nn.Graph":
    from nn.trt_calibrator import (
         _CalibratorMixin,
        build_int8_calibrator_for_graph,
        serialize_trt_calibration_table,
    )

    raw_ops = list(getattr(graph, "_optimized_exec_ops", None) or graph.ops.values())
    edge_meta: dict[str, tuple[tuple | None, str]] = {}

    if sample_inputs is not None:
        metas = [
            Tensor_(*t.size, dtype=t.dtype) if isinstance(t, Tensor) else t
            for t in sample_inputs
        ]
        for na, m in zip(graph.input_name, metas):
            edge_meta[na] = (tuple(m.size) if m.size is not None else None, m.dtype)
        env = dict(zip(graph.input_name, metas))
        for op in raw_ops:
            try:
                args = [None if not i else env[i] for i in op.inputs]
                raw = op.forward_(*args)
                val = raw["tensor"] if isinstance(raw, dict) and "tensor" in raw else raw
                outs = list(val) if isinstance(val, (list, tuple)) else [val]
                for o_na, o_v in zip(op.outputs, outs):
                    if o_na and isinstance(o_v, (Tensor_, Tensor)):
                        env[o_na] = o_v
                        edge_meta[o_na] = (tuple(o_v.size) if o_v.size is not None else None, o_v.dtype)
            except Exception:
                for o_na in op.outputs:
                    if o_na:
                        edge_meta.setdefault(o_na, (None, getattr(op, "dtype", "float32") or "float32"))
    else:
        for op in raw_ops:
            dt = getattr(op, "dtype", None) or "float32"
            if op.__class__.__name__ == "Constant" and hasattr(op, "static_tensor"):
                st = op.static_tensor()
                edge_meta[op.outputs[0]] = (tuple(int(d) for d in st.size), st.dtype)
            else:
                for o_na in op.outputs:
                    if o_na:
                        edge_meta.setdefault(o_na, (None, dt))

    top_calibrator = None
    traced_edge_batches: dict[str, list[np.ndarray]] = {}
    effective_fp16_tensors = set(fp16_tensors or ())

    if int8 and int8_calibrator is not None:
        if isinstance(int8_calibrator, _CalibratorMixin):
            top_calibrator = int8_calibrator
            if not top_calibrator.tensor_scales:
                top_calibrator.calibrate_host_graph(graph, save_cache=True)
        else:
            top_calibrator = build_int8_calibrator_for_graph(
                graph,
                sample_inputs=sample_inputs,
                batches=int8_calibrator,
                cache_file=calib_cache_path,
                algorithm=int8_algorithm,
                run_host_calibration=True,
            )
        traced_edge_batches = _trace_intermediate_calibration_batches(raw_ops, list(graph.input_name), top_calibrator)
        if auto_protect_low_sqnr:
            effective_fp16_tensors.update(top_calibrator.recommend_fp16_fallback_tensors(min_sqnr_db=min_sqnr_db))

    const_by_edge = {}
    compute_ops = []
    for op in raw_ops:
        if (
            op.__class__.__name__ == "Constant"
            and not op.inputs
            and len(op.outputs) == 1
            and op.outputs[0]
            and not getattr(op, "is_overridable_initializer", False)
            and op.outputs[0] not in set(graph.output_name)
        ):
            const_by_edge[op.outputs[0]] = op
        else:
            compute_ops.append(op)

    new_ops = []
    used_consts = set()
    seg = []
    trt_idx = 0

    all_consumers: dict[str, int] = {}
    for op in compute_ops:
        for i in op.inputs:
            if i:
                all_consumers[i] = all_consumers.get(i, 0) + 1
    for out_na in graph.output_name:
        all_consumers[out_na] = all_consumers.get(out_na, 0) + 1

    def flush_segment():
        nonlocal seg, trt_idx
        if not seg:
            return
        if len(seg) < min_subgraph_ops:
            for s_op in seg:
                for i in s_op.inputs:
                    if i in const_by_edge and i not in used_consts:
                        new_ops.append(const_by_edge[i])
                        used_consts.add(i)
                new_ops.append(s_op)
            seg = []
            return

        seg_consts = []
        seg_const_edges = set()
        produced = set()
        seg_inputs = []
        internal_consumers: dict[str, int] = {}

        for s_op in seg:
            for i in s_op.inputs:
                if not i:
                    continue
                internal_consumers[i] = internal_consumers.get(i, 0) + 1
                if i in const_by_edge and is_op_trt_compatible(const_by_edge[i], plugin_ops):
                    if i not in seg_const_edges:
                        seg_consts.append(const_by_edge[i])
                        seg_const_edges.add(i)
                elif i not in produced and i not in seg_inputs:
                    seg_inputs.append(i)
            for o in s_op.outputs:
                if o:
                    produced.add(o)

        seg_outputs = []
        for s_op in seg:
            for o in s_op.outputs:
                if not o:
                    continue
                if all_consumers.get(o, 0) > internal_consumers.get(o, 0) and o not in seg_outputs:
                    seg_outputs.append(o)

        sub_all = seg_consts + seg
        dyn_axes_onnx: dict[str, dict[int, str]] = {}
        dyn_seq_in: dict[str, int] = {}
        if dynamic_seq:
            for na in seg_inputs:
                shp, _ = edge_meta.get(na, (None, "float32"))
                if shp is not None and len(shp) >= 2:
                    ax = 2 if (len(shp) == 4 and "kv" in na.lower()) else 1
                    if ax < len(shp):
                        dyn_axes_onnx[na] = {ax: "seq_len"}
                        dyn_seq_in[na] = ax
            for na in seg_outputs:
                shp, _ = edge_meta.get(na, (None, "float32"))
                if shp is not None and len(shp) >= 2:
                    dyn_axes_onnx[na] = {1: "seq_len"}
        onnx_proto = export_subgraph_to_onnx(
            sub_all,
            seg_inputs,
            seg_outputs,
            edge_meta,
            opset=opset,
            graph_name=f"trt_part_{trt_idx}",
            dynamic_axes=dyn_axes_onnx if dynamic_seq else None,
        )

        sub_calibrator = None
        sub_calib_path = None
        if top_calibrator is not None and all(na in traced_edge_batches for na in seg_inputs):
            n_b = len(top_calibrator.batches)
            sub_batches = [
                {na: traced_edge_batches[na][b_i] for na in seg_inputs}
                for b_i in range(n_b)
            ]
            sub_specs = {
                na: (tuple(int(d) for d in traced_edge_batches[na][0].shape), edge_meta.get(na, (None, "float32"))[1])
                for na in seg_inputs
            }
            if calib_cache_path is not None:
                base_cp = Path(calib_cache_path)
                sub_calib_path = base_cp if trt_idx == 0 else base_cp.with_name(f"{base_cp.stem}_part{trt_idx}{base_cp.suffix or '.calib'}")
            elif cache_dir is not None:
                sub_calib_path = Path(cache_dir) / f"{graph.model_name or 'model'}_part{trt_idx}.calib"

            sub_calibrator = top_calibrator.subset_for_subgraph(
                seg_inputs,
                sub_specs,
                sub_batches,
                cache_file=sub_calib_path,
            )
            seg_edges = set(seg_inputs) | produced
            seg_scales = {k: v for k, v in top_calibrator.tensor_scales.items() if k in seg_edges}
            if sub_calib_path is not None and seg_scales:
                hdr = "TRT-8700-MinMaxCalibration" if top_calibrator.algorithm == "minmax" else "TRT-8700-EntropyCalibration2"
                sub_calibrator.write_calibration_cache(serialize_trt_calibration_table(seg_scales, header=hdr))
        elif calib_cache_path is not None:
            sub_calib_path = Path(calib_cache_path)

        trt_op = TensorRTSubgraphOp(
            seg_inputs,
            seg_outputs,
            sub_ops=sub_all,
            onnx_model=onnx_proto,
            fp16=fp16,
            int8=int8,
            dla_core=dla_core,
            gpu_fallback=gpu_fallback,
            workspace_bytes=workspace_bytes,
            cache_dir=cache_dir,
            plugin_libs=plugin_libs,
            int8_calibrator=sub_calibrator,
            calib_cache_path=sub_calib_path,
            fp16_tensors=effective_fp16_tensors,
            allow_fallback=allow_fallback,
            fallback_device=fallback_device,
            dynamic_seq_axes=dyn_seq_in if dynamic_seq else None,
            min_seq_len=min_seq_len,
            opt_seq_len=opt_seq_len,
            max_seq_len=max_seq_len,
        )
        trt_op.name = f"TensorRTSubgraph.{trt_idx}"
        trt_idx += 1
        new_ops.append(trt_op)
        seg = []

    for op in compute_ops:
        if is_op_trt_compatible(op, plugin_ops):
            seg.append(op)
        else:
            flush_segment()
            for i in op.inputs:
                if i in const_by_edge and i not in used_consts:
                    new_ops.append(const_by_edge[i])
                    used_consts.add(i)
            new_ops.append(op)
    flush_segment()

    for out_na in graph.output_name:
        if out_na in const_by_edge and out_na not in used_consts:
            new_ops.append(const_by_edge[out_na])
            used_consts.add(out_na)

    out_graph = nn.Graph(
        new_ops,
        list(graph.input_name),
        list(graph.output_name),
        model_name=f"{graph.model_name or 'model'}_trt",
        optimize_ir=False,
        device=fallback_device or graph.device,
    )
    out_graph.int8_calibrator = top_calibrator
    return out_graph


def export_trt_hybrid_to_otplan(
    trt_graph: "nn.Graph",
    output_path: str | Path,
    *sample_inputs: Tensor,
    engine_overrides: dict[str, bytes] | None = None,
    propagate_seq_dim: bool = True,
) -> dict:
    from nn.Operators import Constant
    from nn.llm_ops import TRTCompiledEngineOp

    overrides = dict(engine_overrides or {})
    env: dict[str, Tensor] = dict(zip(trt_graph.input_name, sample_inputs))
    lowered_ops = []
    trt_step_count = 0

    for idx, op in enumerate(trt_graph.ops.values()):
        if isinstance(op, TensorRTSubgraphOp):
            in_tensors = [env[na] for na in op.inputs]
            raw_res = op.forward(*in_tensors)
            val = raw_res["tensor"] if isinstance(raw_res, dict) and "tensor" in raw_res else raw_res
            outs = list(val) if isinstance(val, (list, tuple)) else [val]
            out_specs = []
            for o_na, o_t in zip(op.outputs, outs):
                env[o_na] = o_t
                out_specs.append((tuple(int(d) for d in o_t.size), o_t.dtype))

            key = op.name or f"TensorRTSubgraph.{idx}"
            if key in overrides:
                blob_bytes = bytes(overrides[key])
            elif getattr(op, "_runner", None) is not None and getattr(op._runner, "engine_bytes", None):
                blob_bytes = bytes(op._runner.engine_bytes)
            else:
                blob_bytes = op.onnx_model.SerializeToString()

            blob_edge = f"__trt_engine_blob_{idx}"
            blob_arr = np.frombuffer(blob_bytes, dtype=np.uint8).copy()
            lowered_ops.append(Constant([], [blob_edge], value=blob_arr, dtype="uint8", version="17"))
            lowered_ops.append(
                TRTCompiledEngineOp(
                    [blob_edge, *op.inputs],
                    list(op.outputs),
                    output_specs=out_specs,
                    propagate_seq_dim=1 if propagate_seq_dim else 0,
                )
            )
            trt_step_count += 1
        else:
            if op.__class__.__name__ == "Constant" and hasattr(op, "static_tensor"):
                env[op.outputs[0]] = op.static_tensor()
            else:
                args = [None if not na else env[na] for na in op.inputs]
                raw_res = op.forward(*args)
                val = raw_res["tensor"] if isinstance(raw_res, dict) and "tensor" in raw_res else raw_res
                outs = list(val) if isinstance(val, (list, tuple)) else [val]
                for o_na, o_t in zip(op.outputs, outs):
                    if o_na and isinstance(o_t, Tensor):
                        env[o_na] = o_t
            lowered_ops.append(op)

    hybrid_g = nn.Graph(
        lowered_ops,
        list(trt_graph.input_name),
        list(trt_graph.output_name),
        model_name=f"{trt_graph.model_name or 'trt'}_otplan",
        optimize_ir=False,
    )
    meta = hybrid_g.export_otplan(output_path, *sample_inputs)
    meta["num_trt_engine_steps"] = trt_step_count
    return meta

