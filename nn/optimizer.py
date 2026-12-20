import copy
import ctypes
import numpy as np

import nn
from nn import CTensor, Ops, Tensor, Tensor_
from nn.operators.misc import CConvParams
from nn.operators.common import (
    _cast_numeric_to_dtype,
    _conv_attr,
    _conv_nd_numpy,
    _conv_output_spatial,
    _conv_resolve_pads,
    _tensor_data_as_numeric,
)


_MAX_FOLD_ELEMENTS = 1048576

_NON_FOLDABLE_CLASSES = frozenset({
    "Constant",
    "RandomUniform",
    "RandomUniformLike",
    "RandomNormal",
    "RandomNormalLike",
    "Bernoulli",
    "Multinomial",
    "If",
    "Loop",
    "Scan",
    "SequenceMap",
    "GenericNode",
    "SequenceEmpty",
    "SequenceConstruct",
    "SequenceInsert",
    "SequenceErase",
    "SequenceAt",
    "SplitToSequence",
    "Optional",
    "OptionalGetElement",
    "OptionalHasElement",
    "CustomOperator",
    "TensorRTSubgraphOp",
})

_SINGLE_OUTPUT_TRUSTED_DTYPE_OPS = frozenset({
    "ADD", "SUB", "MUL", "DIV", "RELU", "COS", "ABS", "EXP", "LOG", "SQRT",
    "SIGMOID", "TANH", "Conv", "ConvTranspose", "MatMul", "Gemm", "Softmax",
    "LogSoftmax", "Hardmax", "LayerNormalization", "RMSNormalization",
    "BatchNormalization", "GroupNormalization", "InstanceNormalization",
    "Flatten", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Concat",
    "Slice", "Cast", "Gather", "Where", "MaxPool", "AveragePool",
    "GlobalAveragePool", "GlobalMaxPool", "ReduceMean", "ReduceSum",
    "ReduceMax", "ReduceMin", "ReduceProd", "Swish", "SwiGLU",
    "FusedConvRelu", "FusedGemmRelu", "FusedAddRMSNorm", "FusedAddLayerNorm",
    "RotaryEmbedding", "CausalConvWithState", "LinearAttention",
    "FlashAttention", "MambaSelectiveScan", "GatedDeltaNet",
    "MatMulNBits", "PagedAttention", "MoEGatedFFN", "GeGLU", "LogitsSampler",
    "VisionPatchEmbed", "MultimodalRoPE", "VisionTokenMerge", "QuantizedKVAttention", "LogMelFilterbank",
})


class FusedConvRelu(Ops):
    is_fused_op = True

    def __init__(self, inputs, outputs, pads, strides, dilations, group, dtype="float32", kernel_shape=None, auto_pad="NOTSET", version="17"):
        super().__init__(inputs, outputs)
        self.pads = list(pads) if pads is not None else None
        self.strides = list(strides) if strides is not None else None
        self.dilations = list(dilations) if dilations is not None else None
        self.group = int(group)
        self.kernel_shape = list(kernel_shape) if kernel_shape is not None else None
        self.auto_pad = auto_pad
        self.dtype = dtype
        self.version = version
        if self.lib and hasattr(self.lib, "conv2d_relu_forward"):
            self.lib.conv2d_relu_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor), ctypes.POINTER(CConvParams),
            ]

    def _params(self, x_shape, w_shape):
        spatial_rank = len(x_shape) - 2
        kernel_shape = self.kernel_shape if self.kernel_shape is not None else list(w_shape[2:])
        strides = _conv_attr(self.strides, spatial_rank, 1)
        dilations = _conv_attr(self.dilations, spatial_rank, 1)
        pads = _conv_resolve_pads(list(x_shape[2:]), kernel_shape, self.pads, strides, dilations, self.auto_pad)
        out_spatial = _conv_output_spatial(list(x_shape[2:]), kernel_shape, pads, strides, dilations)
        return kernel_shape, strides, dilations, pads, tuple(x_shape[:1]) + tuple(w_shape[:1]) + out_spatial

    def forward(self, x: Tensor, w: Tensor, b: Tensor = None) -> dict:
        _, strides, dilations, pads, out_shape = self._params(x.size, w.size)
        if self.lib is None or len(x.size) != 4 or not hasattr(self.lib, "conv2d_relu_forward"):
            out_data = _conv_nd_numpy(
                _tensor_data_as_numeric(x),
                _tensor_data_as_numeric(w),
                None if b is None else _tensor_data_as_numeric(b),
                pads=pads,
                strides=strides,
                dilations=dilations,
                group=self.group,
                auto_pad="NOTSET",
                acc_dtype=np.float64,
            )
            out_data = np.where(np.isnan(out_data), np.nan, np.maximum(out_data, 0.0))
            out_data = _cast_numeric_to_dtype(out_data, self.dtype)
            return {"tensor": Tensor(*out_data.shape, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}

        pads_arr = (ctypes.c_int * 4)(*pads)
        strides_arr = (ctypes.c_int * 2)(*strides)
        dilations_arr = (ctypes.c_int * 2)(*dilations)
        c_params = CConvParams(
            ctypes.cast(pads_arr, ctypes.POINTER(ctypes.c_int)),
            ctypes.cast(strides_arr, ctypes.POINTER(ctypes.c_int)),
            ctypes.cast(dilations_arr, ctypes.POINTER(ctypes.c_int)),
            self.group,
        )
        x_c = self._borrow_ctensor(x.data, x.dtype)
        w_c = self._borrow_ctensor(w.data, w.dtype)
        b_c = self._borrow_ctensor(b.data, b.dtype) if b is not None else ctypes.POINTER(CTensor)()
        out_data, out_c = self._alloc_output_ctensor(out_shape, self.dtype, zero_init=(x.data.size == 0 or w.data.size == 0))
        self.lib.conv2d_relu_forward(x_c, w_c, b_c, out_c, ctypes.byref(c_params))
        return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None, "graph": None}

    def forward_(self, x: Tensor_, w: Tensor_, b: Tensor_ = None) -> dict:
        _, _, _, _, out_shape = self._params(x.size, w.size)
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype), "parameters": None, "graph": None}


class FusedGemmRelu(Ops):
    is_fused_op = True

    def __init__(self, inputs, outputs, alpha=1.0, beta=1.0, transA=0, transB=0, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.transA = int(transA)
        self.transB = int(transB)
        self.dtype = dtype
        self.version = version
        if self.lib and hasattr(self.lib, "gemm_relu_forward"):
            self.lib.gemm_relu_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor), ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int,
            ]

    def forward(self, a: Tensor, b: Tensor, c: Tensor = None) -> dict:
        m = a.size[1] if self.transA else a.size[0]
        n = b.size[0] if self.transB else b.size[1]
        out_shape = (m, n)
        c_bcast = None
        if c is not None and self.beta != 0.0:
            c_arr = np.asarray(c.data)
            c_bcast = c_arr if c_arr.shape == out_shape else np.ascontiguousarray(np.broadcast_to(c_arr, out_shape))
        if self.lib is not None and hasattr(self.lib, "gemm_relu_forward"):
            a_c = self._borrow_ctensor(a.data, a.dtype)
            b_c = self._borrow_ctensor(b.data, b.dtype)
            c_c = self._borrow_ctensor(c_bcast, c.dtype) if c_bcast is not None else ctypes.POINTER(CTensor)()
            out_data, out_c = self._alloc_output_ctensor(out_shape, self.dtype, zero_init=(m == 0 or n == 0))
            self.lib.gemm_relu_forward(
                a_c, b_c, c_c, out_c,
                ctypes.c_float(self.alpha), ctypes.c_float(self.beta),
                ctypes.c_int(self.transA), ctypes.c_int(self.transB),
            )
            return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}
        a_m = _tensor_data_as_numeric(a).T if self.transA else _tensor_data_as_numeric(a)
        b_m = _tensor_data_as_numeric(b).T if self.transB else _tensor_data_as_numeric(b)
        res = self.alpha * (a_m @ b_m)
        if c is not None and self.beta != 0.0:
            res = res + self.beta * np.broadcast_to(_tensor_data_as_numeric(c), out_shape)
        res = np.where(np.isnan(res), np.nan, np.maximum(res, 0.0))
        out_data = _cast_numeric_to_dtype(res, self.dtype)
        return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_data), "parameters": None}

    def forward_(self, a: Tensor_, b: Tensor_, c: Tensor_ = None) -> dict:
        m = a.size[1] if self.transA else a.size[0]
        n = b.size[0] if self.transB else b.size[1]
        return {"tensor": Tensor_(m, n, dtype=self.dtype), "parameters": None}


class FusedAddRMSNorm(Ops):
    is_fused_op = True

    def __init__(self, inputs, outputs, axis=-1, epsilon=1e-5, stash_type=1, dtype="float32", version="23"):
        super().__init__(inputs, outputs)
        self.axis = int(axis)
        self.epsilon = float(epsilon)
        self.stash_type = int(stash_type)
        self.dtype = dtype
        self.version = version
        if self.lib and hasattr(self.lib, "add_rms_norm_forward"):
            self.lib.add_rms_norm_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.c_int, ctypes.c_float,
            ]

    def forward(self, a: Tensor, b: Tensor, scale: Tensor):
        need_sum = len(self.outputs) >= 2 and bool(self.outputs[1])
        a_arr, b_arr = a.data, b.data
        if a_arr.shape != b_arr.shape:
            a_arr, b_arr = np.broadcast_arrays(a_arr, b_arr)
        out_shape = a_arr.shape
        ax = self.axis if self.axis >= 0 else self.axis + len(out_shape)
        norm_size = 1
        for d in out_shape[ax:]:
            norm_size *= int(d)
        sc_arr = scale.data
        if sc_arr.size < norm_size:
            sc_arr = np.ascontiguousarray(np.broadcast_to(sc_arr, out_shape[ax:]))
        if self.lib is not None and hasattr(self.lib, "add_rms_norm_forward"):
            a_c = self._borrow_ctensor(a_arr, a.dtype)
            b_c = self._borrow_ctensor(b_arr, b.dtype)
            sc_c = self._borrow_ctensor(sc_arr, scale.dtype)
            norm_data, norm_c = self._alloc_output_ctensor(out_shape, self.dtype)
            if need_sum:
                sum_data, sum_c = self._alloc_output_ctensor(out_shape, self.dtype)
            else:
                sum_data, sum_c = None, ctypes.POINTER(CTensor)()
            self.lib.add_rms_norm_forward(
                a_c, b_c, sc_c, sum_c, norm_c, ctypes.c_int(ax), ctypes.c_float(self.epsilon)
            )
            norm_t = Tensor(*out_shape, dtype=self.dtype, data=norm_data)
            if need_sum:
                return (norm_t, Tensor(*out_shape, dtype=self.dtype, data=sum_data))
            return norm_t
        s = _tensor_data_as_numeric(a) + _tensor_data_as_numeric(b)
        axes = tuple(range(ax, s.ndim))
        rms = np.sqrt(np.mean(s * s, axis=axes, keepdims=True) + self.epsilon)
        n_val = _cast_numeric_to_dtype((s / rms) * _tensor_data_as_numeric(scale), self.dtype)
        norm_t = Tensor(*out_shape, dtype=self.dtype, data=n_val)
        if need_sum:
            return (norm_t, Tensor(*out_shape, dtype=self.dtype, data=_cast_numeric_to_dtype(s, self.dtype)))
        return norm_t

    def forward_(self, a: Tensor_, b: Tensor_, scale: Tensor_):
        need_sum = len(self.outputs) >= 2 and bool(self.outputs[1])
        out_t = Tensor_(*a.size, dtype=self.dtype)
        return (out_t, Tensor_(*a.size, dtype=self.dtype)) if need_sum else out_t


class FusedAddLayerNorm(Ops):
    is_fused_op = True

    def __init__(self, inputs, outputs, axis=-1, epsilon=1e-5, stash_type=1, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.axis = int(axis)
        self.epsilon = float(epsilon)
        self.stash_type = int(stash_type)
        self.dtype = dtype
        self.version = version
        if self.lib and hasattr(self.lib, "add_layer_norm_forward"):
            self.lib.add_layer_norm_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
                ctypes.c_int, ctypes.c_float,
            ]

    def forward(self, a: Tensor, b: Tensor, scale: Tensor, bias: Tensor = None):
        need_sum = len(self.outputs) >= 2 and bool(self.outputs[1])
        a_arr, b_arr = a.data, b.data
        if a_arr.shape != b_arr.shape:
            a_arr, b_arr = np.broadcast_arrays(a_arr, b_arr)
        out_shape = a_arr.shape
        ax = self.axis if self.axis >= 0 else self.axis + len(out_shape)
        norm_size = 1
        for d in out_shape[ax:]:
            norm_size *= int(d)
        sc_arr = scale.data if scale.data.size >= norm_size else np.ascontiguousarray(np.broadcast_to(scale.data, out_shape[ax:]))
        bi_arr = None
        if bias is not None:
            bi_arr = bias.data if bias.data.size >= norm_size else np.ascontiguousarray(np.broadcast_to(bias.data, out_shape[ax:]))
        if self.lib is not None and hasattr(self.lib, "add_layer_norm_forward"):
            a_c = self._borrow_ctensor(a_arr, a.dtype)
            b_c = self._borrow_ctensor(b_arr, b.dtype)
            sc_c = self._borrow_ctensor(sc_arr, scale.dtype)
            bi_c = self._borrow_ctensor(bi_arr, bias.dtype) if bi_arr is not None else ctypes.POINTER(CTensor)()
            norm_data, norm_c = self._alloc_output_ctensor(out_shape, self.dtype)
            if need_sum:
                sum_data, sum_c = self._alloc_output_ctensor(out_shape, self.dtype)
            else:
                sum_data, sum_c = None, ctypes.POINTER(CTensor)()
            self.lib.add_layer_norm_forward(
                a_c, b_c, sc_c, bi_c, sum_c, norm_c, ctypes.c_int(ax), ctypes.c_float(self.epsilon)
            )
            norm_t = Tensor(*out_shape, dtype=self.dtype, data=norm_data)
            if need_sum:
                return (norm_t, Tensor(*out_shape, dtype=self.dtype, data=sum_data))
            return norm_t
        s = _tensor_data_as_numeric(a) + _tensor_data_as_numeric(b)
        axes = tuple(range(ax, s.ndim))
        mean = np.mean(s, axis=axes, keepdims=True)
        var = np.mean((s - mean) ** 2, axis=axes, keepdims=True)
        n_val = ((s - mean) / np.sqrt(var + self.epsilon)) * _tensor_data_as_numeric(scale)
        if bias is not None:
            n_val = n_val + _tensor_data_as_numeric(bias)
        norm_t = Tensor(*out_shape, dtype=self.dtype, data=_cast_numeric_to_dtype(n_val, self.dtype))
        if need_sum:
            return (norm_t, Tensor(*out_shape, dtype=self.dtype, data=_cast_numeric_to_dtype(s, self.dtype)))
        return norm_t

    def forward_(self, a: Tensor_, b: Tensor_, scale: Tensor_, bias: Tensor_ = None):
        need_sum = len(self.outputs) >= 2 and bool(self.outputs[1])
        out_t = Tensor_(*a.size, dtype=self.dtype)
        return (out_t, Tensor_(*a.size, dtype=self.dtype)) if need_sum else out_t


class FusedHorizontalMatMul(Ops):
    is_fused_op = True

    def __init__(self, inputs, outputs, split_sizes, dtype="float32", version="17"):
        super().__init__(inputs, outputs)
        self.split_sizes = [int(s) for s in split_sizes]
        self.total_cols = int(sum(self.split_sizes))
        self.dtype = dtype
        self.version = version
        if self.lib:
            self.lib.matmul_forward.argtypes = [
                ctypes.POINTER(CTensor), ctypes.POINTER(CTensor), ctypes.POINTER(CTensor),
            ]
            if hasattr(self.lib, "split_last_dim_forward"):
                self.lib.split_last_dim_forward.argtypes = [
                    ctypes.POINTER(CTensor),
                    ctypes.POINTER(ctypes.POINTER(CTensor)),
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.c_int,
                ]

    def forward(self, x: Tensor, w_cat: Tensor):
        prefix = tuple(x.size[:-1])
        cat_shape = prefix + (self.total_cols,)
        if self.lib is not None and hasattr(self.lib, "split_last_dim_forward"):
            x_c = self._borrow_ctensor(x.data, x.dtype)
            w_c = self._borrow_ctensor(w_cat.data, w_cat.dtype)
            _, cat_c = self._alloc_output_ctensor(cat_shape, self.dtype)
            self.lib.matmul_forward(x_c, w_c, cat_c)
            n_out = len(self.split_sizes)
            out_ptrs = (ctypes.POINTER(CTensor) * n_out)()
            split_c = (ctypes.c_int * n_out)(*self.split_sizes)
            out_tensors = []
            keep = []
            for cols in self.split_sizes:
                o_shape = prefix + (cols,)
                o_data, o_c = self._alloc_output_ctensor(o_shape, self.dtype)
                keep.append(o_c)
                out_ptrs[len(out_tensors)] = o_c
                out_tensors.append(Tensor(*o_shape, dtype=self.dtype, data=o_data))
            self.lib.split_last_dim_forward(cat_c, out_ptrs, split_c, ctypes.c_int(n_out))
            return tuple(out_tensors)

        cat = _tensor_data_as_numeric(x) @ _tensor_data_as_numeric(w_cat)
        out_tensors = []
        off = 0
        for cols in self.split_sizes:
            part = np.ascontiguousarray(_cast_numeric_to_dtype(cat[..., off:off + cols], self.dtype))
            out_tensors.append(Tensor(*(prefix + (cols,)), dtype=self.dtype, data=part))
            off += cols
        return tuple(out_tensors)

    def forward_(self, x: Tensor_, w_cat: Tensor_):
        prefix = tuple(x.size[:-1])
        return tuple(Tensor(*(prefix + (cols,)), dtype=self.dtype) if isinstance(x, Tensor) else Tensor_(*(prefix + (cols,)), dtype=self.dtype) for cols in self.split_sizes)


def _is_overridable_default(op) -> bool:
    return (
        op.__class__.__name__ == "Constant"
        and bool(getattr(op, "is_initializer", False))
        and bool(getattr(op, "is_overridable_initializer", False))
    )


def _is_pure_static_constant(op, input_name_set: set) -> bool:
    return (
        op.__class__.__name__ == "Constant"
        and not op.inputs
        and len(op.outputs) == 1
        and bool(op.outputs[0])
        and op.outputs[0] not in input_name_set
        and not _is_overridable_default(op)
        and hasattr(op, "static_tensor")
        and "forward" not in op.__dict__
    )


def _clone_with_edges(op, new_inputs=None, new_outputs=None):
    cur_in = list(op.inputs)
    cur_out = list(op.outputs)
    target_in = cur_in if new_inputs is None else list(new_inputs)
    target_out = cur_out if new_outputs is None else list(new_outputs)
    if target_in == cur_in and target_out == cur_out:
        return op
    cloned = copy.copy(op)
    cloned.inputs = target_in
    cloned.outputs = target_out
    return cloned


def _make_constant_op(out_name: str, tensor: Tensor, op_name: str = None, version: str = "17"):
    from nn.Operators import Constant

    c_op = Constant([], [out_name], value=tensor.data.copy(), dtype=tensor.dtype, version=version)
    c_op.name = op_name
    return c_op


def _build_edge_usage(ops: list, input_name_set: set, output_name_set: set):
    const_env = {}
    consumer_counts = {}
    consumers_by_edge = {}
    producer_by_edge = {}
    used_edges = set(input_name_set) | set(output_name_set)

    for idx, op in enumerate(ops):
        if _is_pure_static_constant(op, input_name_set):
            const_env[op.outputs[0]] = op
        for i in op.inputs:
            if i:
                used_edges.add(i)
                consumer_counts[i] = consumer_counts.get(i, 0) + 1
                consumers_by_edge.setdefault(i, []).append(idx)
        for o in op.outputs:
            if o:
                used_edges.add(o)
                producer_by_edge[o] = idx
    return const_env, consumer_counts, consumers_by_edge, producer_by_edge, used_edges


def _fold_constants_pass(ops: list, input_name_set: set) -> tuple[list, bool]:
    const_env = {}
    out_ops = []
    changed = False

    for op in ops:
        if _is_pure_static_constant(op, input_name_set):
            const_env[op.outputs[0]] = op
            out_ops.append(op)
            continue

        cls_name = op.__class__.__name__
        active_inputs = [i for i in op.inputs if i]
        can_fold = (
            bool(active_inputs)
            and cls_name not in _NON_FOLDABLE_CLASSES
            and not getattr(op, "is_fused_op", False)
            and not (cls_name == "Dropout" and getattr(op, "training_mode", 0))
            and "forward" not in op.__dict__
            and not hasattr(op, "forward_with_context")
            and not bool(getattr(op, "outer_scope_names", None))
            and all(i in const_env for i in active_inputs)
            and any(bool(o) for o in op.outputs)
        )
        if not can_fold:
            out_ops.append(op)
            continue

        try:
            call_args = [None if not i else const_env[i].static_tensor() for i in op.inputs]
            raw = op.forward(*call_args)
            val = raw["tensor"] if isinstance(raw, dict) and "tensor" in raw else raw
        except Exception:
            out_ops.append(op)
            continue

        version = getattr(op, "version", "17")
        if len(op.outputs) == 1:
            out_na = op.outputs[0]
            if isinstance(val, Tensor) and val.data_size <= _MAX_FOLD_ELEMENTS:
                c_op = _make_constant_op(out_na, val, op_name=op.name, version=version)
                const_env[out_na] = c_op
                out_ops.append(c_op)
                changed = True
                continue
        elif isinstance(val, (list, tuple)):
            valid = True
            folded_consts = []
            for idx, out_na in enumerate(op.outputs):
                if not out_na:
                    continue
                if idx >= len(val) or not isinstance(val[idx], Tensor) or val[idx].data_size > _MAX_FOLD_ELEMENTS:
                    valid = False
                    break
                c_name = f"{op.name}_fold_{idx}" if op.name else None
                folded_consts.append(_make_constant_op(out_na, val[idx], op_name=c_name, version=version))
            if valid and folded_consts:
                for c_op in folded_consts:
                    const_env[c_op.outputs[0]] = c_op
                    out_ops.append(c_op)
                changed = True
                continue

        out_ops.append(op)

    return out_ops, changed


def _eliminate_noop_pass(ops: list, input_name_set: set, output_name_set: set) -> tuple[list, bool]:
    consumer_counts = {}
    for op in ops:
        for i in list(op.inputs) + list(getattr(op, "outer_scope_names", [])):
            if i:
                consumer_counts[i] = consumer_counts.get(i, 0) + 1

    const_env = {}
    edge_dtypes = {}
    alias_map = {}
    kept = []
    producer_index = {}
    changed = False

    def resolve(edge: str) -> str:
        while edge in alias_map:
            edge = alias_map[edge]
        return edge

    for op in ops:
        rewritten_inputs = [resolve(i) if i else i for i in op.inputs]
        cur_op = _clone_with_edges(op, new_inputs=rewritten_inputs)
        if cur_op is not op:
            changed = True

        if _is_pure_static_constant(cur_op, input_name_set):
            out_e = cur_op.outputs[0]
            const_env[out_e] = cur_op
            edge_dtypes[out_e] = cur_op.dtype
            producer_index[out_e] = len(kept)
            kept.append(cur_op)
            continue

        cls_name = cur_op.__class__.__name__
        is_noop = False
        src_edge = ""
        dst_edge = ""

        if "forward" not in cur_op.__dict__ and not hasattr(cur_op, "forward_with_context"):
            active_outs = [o for o in cur_op.outputs if o]
            if len(active_outs) == 1 and cur_op.inputs and cur_op.inputs[0]:
                src_edge = cur_op.inputs[0]
                dst_edge = active_outs[0]
                src_dt = edge_dtypes.get(src_edge)
                op_dt = getattr(cur_op, "dtype", None)
                if cls_name == "Identity" and len(cur_op.inputs) == 1:
                    if not op_dt or src_dt is None or src_dt == op_dt:
                        is_noop = True
                elif cls_name == "Cast" and len(cur_op.inputs) == 1:
                    if src_dt is not None and src_dt == op_dt and op_dt in nn.DTYPE_MAP:
                        is_noop = True
                elif cls_name == "Dropout" and not getattr(cur_op, "training_mode", 0):
                    def_r = float(getattr(cur_op, "default_ratio", 0.5))
                    ok_ratio = 0.0 <= def_r < 1.0
                    if len(cur_op.inputs) >= 2 and cur_op.inputs[1]:
                        r_edge = cur_op.inputs[1]
                        if r_edge in const_env:
                            r_val = float(np.asarray(const_env[r_edge].static_tensor().data).reshape(-1)[0])
                            ok_ratio = 0.0 <= r_val < 1.0
                        else:
                            ok_ratio = False
                    ok_train = True
                    if len(cur_op.inputs) >= 3 and cur_op.inputs[2]:
                        t_edge = cur_op.inputs[2]
                        if t_edge in const_env:
                            ok_train = not bool(np.asarray(const_env[t_edge].static_tensor().data).reshape(-1)[0])
                        else:
                            ok_train = False
                    if ok_ratio and ok_train and (not op_dt or src_dt is None or src_dt == op_dt):
                        is_noop = True

        if is_noop and src_edge and dst_edge:
            if dst_edge not in output_name_set:
                alias_map[dst_edge] = src_edge
                # Consumers of dst_edge now read src_edge; keep fan-out counts accurate for later rewrites.
                consumer_counts[src_edge] = consumer_counts.get(src_edge, 0) - 1 + consumer_counts.pop(dst_edge, 0)
                if src_edge in edge_dtypes:
                    edge_dtypes[dst_edge] = edge_dtypes[src_edge]
                changed = True
                continue
            if (
                src_edge not in input_name_set
                and src_edge not in output_name_set
                and src_edge in producer_index
                and consumer_counts.get(src_edge, 0) == 1
            ):
                p_idx = producer_index[src_edge]
                p_op = kept[p_idx]
                if not _is_overridable_default(p_op):
                    new_p_outs = [dst_edge if o == src_edge else o for o in p_op.outputs]
                    kept[p_idx] = _clone_with_edges(p_op, new_outputs=new_p_outs)
                    producer_index.pop(src_edge, None)
                    producer_index[dst_edge] = p_idx
                    if src_edge in const_env:
                        const_env[dst_edge] = kept[p_idx]
                    if src_edge in edge_dtypes:
                        edge_dtypes[dst_edge] = edge_dtypes[src_edge]
                    changed = True
                    continue

        if cls_name in _SINGLE_OUTPUT_TRUSTED_DTYPE_OPS and len(cur_op.outputs) == 1 and cur_op.outputs[0]:
            if getattr(cur_op, "dtype", None) in nn.DTYPE_MAP:
                edge_dtypes[cur_op.outputs[0]] = cur_op.dtype
        elif cls_name in {"FusedHorizontalMatMul", "FusedQKVRoPE"} and getattr(cur_op, "dtype", None) in nn.DTYPE_MAP:
            for o in cur_op.outputs:
                if o:
                    edge_dtypes[o] = cur_op.dtype
        for o in cur_op.outputs:
            if o:
                producer_index[o] = len(kept)
        kept.append(cur_op)

    return kept, changed


def _fuse_conv_bn_pass(ops: list, input_name_set: set, output_name_set: set) -> tuple[list, bool]:
    from nn.Operators import Constant, Conv

    const_env, consumer_counts, consumers_by_edge, _, used_edges = _build_edge_usage(
        ops, input_name_set, output_name_set
    )
    bn_to_skip = set()
    conv_replacements = {}
    uid = 0

    def fresh_edge(base: str) -> str:
        nonlocal uid
        while True:
            cand = f"__fused_{base}_{uid}"
            uid += 1
            if cand not in used_edges:
                used_edges.add(cand)
                return cand

    for idx, op in enumerate(ops):
        if (
            op.__class__.__name__ != "Conv"
            or "forward" in op.__dict__
            or len(op.outputs) != 1
            or not op.outputs[0]
            or op.outputs[0] in output_name_set
            or op.dtype not in {"float32", "float64"}
            or len(op.inputs) < 2
        ):
            continue

        conv_out = op.outputs[0]
        if consumer_counts.get(conv_out, 0) != 1:
            continue
        bn_idx = consumers_by_edge[conv_out][0]
        if bn_idx <= idx or bn_idx in bn_to_skip:
            continue
        bn_op = ops[bn_idx]
        if (
            bn_op.__class__.__name__ != "BatchNormalization"
            or "forward" in bn_op.__dict__
            or getattr(bn_op, "training_mode", 0)
            or bn_op.dtype != op.dtype
            or len(bn_op.inputs) < 5
            or bn_op.inputs[0] != conv_out
        ):
            continue
        bn_active_outs = [o for o in bn_op.outputs if o]
        if len(bn_active_outs) != 1:
            continue
        bn_out = bn_active_outs[0]

        w_edge = op.inputs[1]
        b_conv_edge = op.inputs[2] if len(op.inputs) >= 3 and op.inputs[2] else ""
        s_edge, b_bn_edge, m_edge, v_edge = bn_op.inputs[1:5]
        if w_edge not in const_env or any(e not in const_env for e in (s_edge, b_bn_edge, m_edge, v_edge)):
            continue
        if b_conv_edge and b_conv_edge not in const_env:
            continue
        w_const = const_env[w_edge]
        if w_const.dtype != op.dtype:
            continue

        w_t = w_const.static_tensor()
        if len(w_t.size) < 3:
            continue
        c_out = int(w_t.size[0])
        s_arr = np.asarray(const_env[s_edge].static_tensor().data, dtype=np.float64).reshape(-1)
        b_bn_arr = np.asarray(const_env[b_bn_edge].static_tensor().data, dtype=np.float64).reshape(-1)
        m_arr = np.asarray(const_env[m_edge].static_tensor().data, dtype=np.float64).reshape(-1)
        v_arr = np.asarray(const_env[v_edge].static_tensor().data, dtype=np.float64).reshape(-1)
        if not (s_arr.size == c_out == b_bn_arr.size == m_arr.size == v_arr.size):
            continue
        denom_sq = v_arr + float(bn_op.epsilon)
        if np.any(denom_sq <= 0.0) or not np.all(np.isfinite(denom_sq)):
            continue

        if b_conv_edge:
            b_conv_arr = np.asarray(const_env[b_conv_edge].static_tensor().data, dtype=np.float64).reshape(-1)
            if b_conv_arr.size != c_out:
                continue
        else:
            b_conv_arr = np.zeros((c_out,), dtype=np.float64)

        np_dt = np.float32 if op.dtype == "float32" else np.float64
        w_arr = np.asarray(w_t.data, dtype=np.float64)
        factor = s_arr / np.sqrt(denom_sq)
        w_shape_bcast = (c_out,) + (1,) * (w_arr.ndim - 1)
        w_fused = np.ascontiguousarray((w_arr * factor.reshape(w_shape_bcast)).astype(np_dt))
        b_fused = np.ascontiguousarray(((b_conv_arr - m_arr) * factor + b_bn_arr).astype(np_dt))

        w_new_edge = fresh_edge(w_edge)
        b_new_edge = fresh_edge(b_conv_edge or f"{w_edge}_b")
        w_new_const = Constant([], [w_new_edge], value=w_fused, dtype=op.dtype, version=getattr(op, "version", "17"))
        w_new_const.name = f"{op.name}_fused_w" if op.name else None
        b_new_const = Constant([], [b_new_edge], value=b_fused, dtype=op.dtype, version=getattr(op, "version", "17"))
        b_new_const.name = f"{op.name}_fused_b" if op.name else None

        fused_conv = Conv(
            [op.inputs[0], w_new_edge, b_new_edge],
            [bn_out],
            pads=op.pads,
            strides=op.strides,
            dilations=op.dilations,
            group=op.group,
            dtype=op.dtype,
            kernel_shape=op.kernel_shape,
            auto_pad=op.auto_pad,
            version=getattr(op, "version", "17"),
        )
        fused_conv.name = op.name
        conv_replacements[bn_idx] = (w_new_const, b_new_const, fused_conv)
        bn_to_skip.add(idx)

    if not conv_replacements:
        return ops, False

    new_ops = []
    for idx, op in enumerate(ops):
        if idx in bn_to_skip:
            continue
        if idx in conv_replacements:
            new_ops.extend(conv_replacements[idx])
            continue
        new_ops.append(op)
    return new_ops, True


def _fuse_swiglu_pass(ops: list, input_name_set: set, output_name_set: set) -> tuple[list, bool]:
    from nn.Operators import SwiGLU

    _, consumer_counts, consumers_by_edge, _, _ = _build_edge_usage(ops, input_name_set, output_name_set)
    to_skip = set()
    replacements = {}

    for idx, op in enumerate(ops):
        if idx in to_skip or "forward" in op.__dict__:
            continue
        cls_name = op.__class__.__name__

        if (
            cls_name == "Swish"
            and len(op.inputs) == 1
            and op.inputs[0]
            and len(op.outputs) == 1
            and op.outputs[0]
            and op.outputs[0] not in output_name_set
            and getattr(op, "dtype", None) in {"float32", "float64"}
        ):
            sw_out = op.outputs[0]
            if consumer_counts.get(sw_out, 0) != 1:
                continue
            mul_idx = consumers_by_edge[sw_out][0]
            if mul_idx <= idx or mul_idx in to_skip:
                continue
            mul_op = ops[mul_idx]
            if (
                mul_op.__class__.__name__ != "MUL"
                or "forward" in mul_op.__dict__
                or len(mul_op.inputs) != 2
                or len(mul_op.outputs) != 1
                or not mul_op.outputs[0]
                or getattr(mul_op, "dtype", None) != op.dtype
            ):
                continue
            other_edge = mul_op.inputs[1] if mul_op.inputs[0] == sw_out else (mul_op.inputs[0] if mul_op.inputs[1] == sw_out else "")
            if not other_edge:
                continue
            fused = SwiGLU(
                [op.inputs[0], other_edge],
                [mul_op.outputs[0]],
                alpha=float(getattr(op, "alpha", 1.0)),
                dtype=op.dtype,
                version="28",
            )
            fused.name = mul_op.name or op.name
            to_skip.add(idx)
            replacements[mul_idx] = fused
            continue

        if (
            cls_name == "SIGMOID"
            and len(op.inputs) == 1
            and op.inputs[0]
            and len(op.outputs) == 1
            and op.outputs[0]
            and op.outputs[0] not in output_name_set
            and getattr(op, "dtype", None) in {"float32", "float64"}
        ):
            x_edge = op.inputs[0]
            sig_out = op.outputs[0]
            if consumer_counts.get(sig_out, 0) != 1:
                continue
            mul1_idx = consumers_by_edge[sig_out][0]
            if mul1_idx <= idx or mul1_idx in to_skip:
                continue
            mul1 = ops[mul1_idx]
            if (
                mul1.__class__.__name__ != "MUL"
                or "forward" in mul1.__dict__
                or len(mul1.inputs) != 2
                or len(mul1.outputs) != 1
                or not mul1.outputs[0]
                or mul1.outputs[0] in output_name_set
                or getattr(mul1, "dtype", None) != op.dtype
                or set(mul1.inputs) != {x_edge, sig_out}
            ):
                continue
            sw_edge = mul1.outputs[0]
            if consumer_counts.get(sw_edge, 0) != 1:
                continue
            mul2_idx = consumers_by_edge[sw_edge][0]
            if mul2_idx <= mul1_idx or mul2_idx in to_skip:
                continue
            mul2 = ops[mul2_idx]
            if (
                mul2.__class__.__name__ != "MUL"
                or "forward" in mul2.__dict__
                or len(mul2.inputs) != 2
                or len(mul2.outputs) != 1
                or not mul2.outputs[0]
                or getattr(mul2, "dtype", None) != op.dtype
            ):
                continue
            up_edge = mul2.inputs[1] if mul2.inputs[0] == sw_edge else (mul2.inputs[0] if mul2.inputs[1] == sw_edge else "")
            if not up_edge:
                continue
            fused = SwiGLU([x_edge, up_edge], [mul2.outputs[0]], alpha=1.0, dtype=op.dtype, version="28")
            fused.name = mul2.name or op.name
            to_skip.add(idx)
            to_skip.add(mul1_idx)
            replacements[mul2_idx] = fused

    if not replacements:
        return ops, False
    out_ops = []
    for idx, op in enumerate(ops):
        if idx in to_skip:
            continue
        out_ops.append(replacements.get(idx, op))
    return out_ops, True


def _fuse_linear_activation_pass(ops: list, input_name_set: set, output_name_set: set) -> tuple[list, bool]:
    _, consumer_counts, consumers_by_edge, _, _ = _build_edge_usage(ops, input_name_set, output_name_set)
    to_skip = set()
    replacements = {}

    for idx, op in enumerate(ops):
        if idx in to_skip or "forward" in op.__dict__:
            continue
        cls_name = op.__class__.__name__
        if cls_name not in {"Conv", "Gemm"}:
            continue
        if (
            len(op.outputs) != 1
            or not op.outputs[0]
            or op.outputs[0] in output_name_set
            or getattr(op, "dtype", None) not in {"float32", "float64", "float16", "bfloat16"}
        ):
            continue
        lin_out = op.outputs[0]
        if consumer_counts.get(lin_out, 0) != 1:
            continue
        relu_idx = consumers_by_edge[lin_out][0]
        if relu_idx <= idx or relu_idx in to_skip:
            continue
        relu_op = ops[relu_idx]
        if (
            relu_op.__class__.__name__ != "RELU"
            or "forward" in relu_op.__dict__
            or len(relu_op.inputs) != 1
            or relu_op.inputs[0] != lin_out
            or len(relu_op.outputs) != 1
            or not relu_op.outputs[0]
            or getattr(relu_op, "dtype", None) != op.dtype
        ):
            continue

        if cls_name == "Conv":
            fused = FusedConvRelu(
                list(op.inputs),
                [relu_op.outputs[0]],
                pads=op.pads,
                strides=op.strides,
                dilations=op.dilations,
                group=op.group,
                dtype=op.dtype,
                kernel_shape=op.kernel_shape,
                auto_pad=op.auto_pad,
                version=getattr(op, "version", "17"),
            )
        else:
            fused = FusedGemmRelu(
                list(op.inputs),
                [relu_op.outputs[0]],
                alpha=op.alpha,
                beta=op.beta,
                transA=op.transA,
                transB=op.transB,
                dtype=op.dtype,
                version=getattr(op, "version", "17"),
            )
        fused.name = op.name
        to_skip.add(idx)
        replacements[relu_idx] = fused

    if not replacements:
        return ops, False
    out_ops = []
    for idx, op in enumerate(ops):
        if idx in to_skip:
            continue
        out_ops.append(replacements.get(idx, op))
    return out_ops, True


def _fuse_residual_norm_pass(ops: list, input_name_set: set, output_name_set: set) -> tuple[list, bool]:
    const_env, consumer_counts, consumers_by_edge, _, _ = _build_edge_usage(ops, input_name_set, output_name_set)
    to_skip = set()
    replacements = {}

    for idx, op in enumerate(ops):
        if (
            idx in to_skip
            or op.__class__.__name__ != "ADD"
            or "forward" in op.__dict__
            or len(op.inputs) != 2
            or not op.inputs[0]
            or not op.inputs[1]
            or len(op.outputs) != 1
            or not op.outputs[0]
            or getattr(op, "dtype", None) not in {"float32", "float64"}
        ):
            continue
        if op.inputs[0] in const_env or op.inputs[1] in const_env:
            continue

        sum_edge = op.outputs[0]
        c_list = consumers_by_edge.get(sum_edge, [])
        if not c_list:
            continue
        norm_idx = c_list[0]
        if norm_idx <= idx or norm_idx in to_skip:
            continue
        if any(other_c < norm_idx for other_c in c_list):
            continue
        norm_op = ops[norm_idx]
        norm_cls = norm_op.__class__.__name__
        if norm_cls not in {"RMSNormalization", "LayerNormalization"} or "forward" in norm_op.__dict__:
            continue
        if getattr(norm_op, "dtype", None) != op.dtype or not norm_op.inputs or norm_op.inputs[0] != sum_edge:
            continue
        active_norm_outs = [o for o in norm_op.outputs if o]
        if len(active_norm_outs) != 1 or not norm_op.outputs[0]:
            continue

        need_sum_out = (consumer_counts.get(sum_edge, 0) > 1) or (sum_edge in output_name_set)
        fused_outs = [norm_op.outputs[0], sum_edge] if need_sum_out else [norm_op.outputs[0]]
        if norm_cls == "RMSNormalization":
            if len(norm_op.inputs) < 2 or not norm_op.inputs[1]:
                continue
            fused = FusedAddRMSNorm(
                [op.inputs[0], op.inputs[1], norm_op.inputs[1]],
                fused_outs,
                axis=norm_op.axis,
                epsilon=norm_op.epsilon,
                stash_type=getattr(norm_op, "stash_type", 1),
                dtype=op.dtype,
                version=getattr(norm_op, "version", "23"),
            )
        else:
            if len(norm_op.inputs) < 2 or not norm_op.inputs[1]:
                continue
            bias_edge = norm_op.inputs[2] if len(norm_op.inputs) >= 3 and norm_op.inputs[2] else ""
            fused_ins = [op.inputs[0], op.inputs[1], norm_op.inputs[1]] + ([bias_edge] if bias_edge else [])
            fused = FusedAddLayerNorm(
                fused_ins,
                fused_outs,
                axis=norm_op.axis,
                epsilon=norm_op.epsilon,
                stash_type=getattr(norm_op, "stash_type", 1),
                dtype=op.dtype,
                version=getattr(norm_op, "version", "17"),
            )
        fused.name = norm_op.name or op.name
        to_skip.add(idx)
        replacements[norm_idx] = fused

    if not replacements:
        return ops, False
    out_ops = []
    for idx, op in enumerate(ops):
        if idx in to_skip:
            continue
        out_ops.append(replacements.get(idx, op))
    return out_ops, True


def _fuse_horizontal_matmul_pass(ops: list, input_name_set: set, output_name_set: set) -> tuple[list, bool]:
    from nn.Operators import Constant

    const_env, _, _, _, used_edges = _build_edge_usage(ops, input_name_set, output_name_set)
    groups = {}

    for idx, op in enumerate(ops):
        if (
            op.__class__.__name__ != "MatMul"
            or "forward" in op.__dict__
            or len(op.inputs) != 2
            or not op.inputs[0]
            or not op.inputs[1]
            or len(op.outputs) != 1
            or not op.outputs[0]
            or getattr(op, "dtype", None) not in {"float32", "float64"}
        ):
            continue
        x_edge, w_edge = op.inputs
        if x_edge in const_env or w_edge not in const_env:
            continue
        w_const = const_env[w_edge]
        if w_const.dtype != op.dtype:
            continue
        w_t = w_const.static_tensor()
        if len(w_t.size) != 2 or w_t.size[0] <= 0 or w_t.size[1] <= 0:
            continue
        key = (x_edge, op.dtype, int(w_t.size[0]))
        groups.setdefault(key, []).append((idx, op, w_t))

    to_skip = set()
    replacements = {}
    uid = 0

    def fresh_edge(base: str) -> str:
        nonlocal uid
        while True:
            cand = f"__fused_wcat_{base}_{uid}"
            uid += 1
            if cand not in used_edges:
                used_edges.add(cand)
                return cand

    for (x_edge, dtype, _k_dim), entries in groups.items():
        if len(entries) < 2:
            continue
        for chunk_start in range(0, len(entries), 8):
            chunk = entries[chunk_start:chunk_start + 8]
            if len(chunk) < 2:
                continue
            first_idx = chunk[0][0]
            w_arrays = [np.asarray(item[2].data) for item in chunk]
            split_sizes = [int(arr.shape[1]) for arr in w_arrays]
            out_names = [item[1].outputs[0] for item in chunk]
            w_cat = np.ascontiguousarray(np.concatenate(w_arrays, axis=1))
            w_cat_edge = fresh_edge(x_edge)
            w_cat_const = Constant([], [w_cat_edge], value=w_cat, dtype=dtype)
            w_cat_const.name = f"{chunk[0][1].name}_wcat" if chunk[0][1].name else None
            fused_mm = FusedHorizontalMatMul(
                [x_edge, w_cat_edge],
                out_names,
                split_sizes=split_sizes,
                dtype=dtype,
                version="17",
            )
            fused_mm.name = chunk[0][1].name
            replacements[first_idx] = (w_cat_const, fused_mm)
            for idx_item, _, _ in chunk[1:]:
                to_skip.add(idx_item)

    if not replacements:
        return ops, False

    out_ops = []
    for idx, op in enumerate(ops):
        if idx in to_skip:
            continue
        if idx in replacements:
            out_ops.extend(replacements[idx])
            continue
        out_ops.append(op)
    return out_ops, True


def _fuse_sdpa_to_flash_attention_pass(ops: list, input_name_set: set, output_name_set: set) -> tuple[list, bool]:
    from nn.arch_ops import FlashAttention

    const_env, consumer_counts, consumers_by_edge, _, _ = _build_edge_usage(ops, input_name_set, output_name_set)
    to_skip = set()
    replacements = {}

    for tr_idx, tr_op in enumerate(ops):
        if (
            tr_idx in to_skip
            or tr_op.__class__.__name__ != "Transpose"
            or "forward" in tr_op.__dict__
            or len(tr_op.inputs) != 1
            or not tr_op.inputs[0]
            or len(tr_op.outputs) != 1
            or not tr_op.outputs[0]
            or tr_op.outputs[0] in output_name_set
        ):
            continue
        k_edge = tr_op.inputs[0]
        if k_edge in const_env:
            continue
        perm = getattr(tr_op, "perm", None)
        if perm is None:
            continue
        perm_list = [int(p) for p in perm]
        if perm_list == [0, 2, 1]:
            rank = 3
        elif perm_list == [0, 1, 3, 2]:
            rank = 4
        else:
            continue

        kt_edge = tr_op.outputs[0]
        if consumer_counts.get(kt_edge, 0) != 1:
            continue
        mm1_idx = consumers_by_edge[kt_edge][0]
        if mm1_idx <= tr_idx or mm1_idx in to_skip:
            continue
        mm1 = ops[mm1_idx]
        if (
            mm1.__class__.__name__ != "MatMul"
            or "forward" in mm1.__dict__
            or len(mm1.inputs) != 2
            or mm1.inputs[1] != kt_edge
            or not mm1.inputs[0]
            or mm1.inputs[0] in const_env
            or len(mm1.outputs) != 1
            or not mm1.outputs[0]
            or mm1.outputs[0] in output_name_set
            or getattr(mm1, "dtype", None) not in {"float32", "float16"}
        ):
            continue
        q_edge = mm1.inputs[0]
        cur_edge = mm1.outputs[0]
        cur_idx = mm1_idx
        chain_indices = [tr_idx, mm1_idx]
        eff_scale = 1.0
        bias_edge = ""

        if consumer_counts.get(cur_edge, 0) != 1:
            continue
        nxt_idx = consumers_by_edge[cur_edge][0]
        if nxt_idx <= cur_idx or nxt_idx in to_skip:
            continue
        nxt_op = ops[nxt_idx]
        nxt_cls = nxt_op.__class__.__name__

        if (
            nxt_cls in {"MUL", "DIV"}
            and "forward" not in nxt_op.__dict__
            and len(nxt_op.inputs) == 2
            and len(nxt_op.outputs) == 1
            and nxt_op.outputs[0]
            and nxt_op.outputs[0] not in output_name_set
            and getattr(nxt_op, "dtype", None) == mm1.dtype
        ):
            c_edge = ""
            if nxt_cls == "MUL":
                c_edge = nxt_op.inputs[1] if nxt_op.inputs[0] == cur_edge else (nxt_op.inputs[0] if nxt_op.inputs[1] == cur_edge else "")
            elif nxt_op.inputs[0] == cur_edge:
                c_edge = nxt_op.inputs[1]
            if c_edge and c_edge in const_env:
                ct = const_env[c_edge].static_tensor()
                if ct.data_size == 1:
                    s_val = float(np.asarray(ct.data, dtype=np.float64).reshape(-1)[0])
                    if np.isfinite(s_val) and s_val > 0.0:
                        eff_scale = s_val if nxt_cls == "MUL" else (1.0 / s_val)
                        chain_indices.append(nxt_idx)
                        cur_edge = nxt_op.outputs[0]
                        cur_idx = nxt_idx
                        if consumer_counts.get(cur_edge, 0) != 1:
                            continue
                        nxt_idx = consumers_by_edge[cur_edge][0]
                        if nxt_idx <= cur_idx or nxt_idx in to_skip:
                            continue
                        nxt_op = ops[nxt_idx]
                        nxt_cls = nxt_op.__class__.__name__

        if (
            nxt_cls == "ADD"
            and "forward" not in nxt_op.__dict__
            and len(nxt_op.inputs) == 2
            and len(nxt_op.outputs) == 1
            and nxt_op.outputs[0]
            and nxt_op.outputs[0] not in output_name_set
            and getattr(nxt_op, "dtype", None) == mm1.dtype
        ):
            other_b = nxt_op.inputs[1] if nxt_op.inputs[0] == cur_edge else (nxt_op.inputs[0] if nxt_op.inputs[1] == cur_edge else "")
            if other_b:
                bias_edge = other_b
                chain_indices.append(nxt_idx)
                cur_edge = nxt_op.outputs[0]
                cur_idx = nxt_idx
                if consumer_counts.get(cur_edge, 0) != 1:
                    continue
                nxt_idx = consumers_by_edge[cur_edge][0]
                if nxt_idx <= cur_idx or nxt_idx in to_skip:
                    continue
                nxt_op = ops[nxt_idx]
                nxt_cls = nxt_op.__class__.__name__

        if (
            nxt_cls != "Softmax"
            or "forward" in nxt_op.__dict__
            or len(nxt_op.inputs) != 1
            or nxt_op.inputs[0] != cur_edge
            or len(nxt_op.outputs) != 1
            or not nxt_op.outputs[0]
            or nxt_op.outputs[0] in output_name_set
            or getattr(nxt_op, "dtype", None) != mm1.dtype
        ):
            continue
        sm_ax = int(getattr(nxt_op, "axis", -1))
        if sm_ax not in (-1, rank - 1):
            continue
        probs_edge = nxt_op.outputs[0]
        if consumer_counts.get(probs_edge, 0) != 1:
            continue
        mm2_idx = consumers_by_edge[probs_edge][0]
        if mm2_idx <= nxt_idx or mm2_idx in to_skip:
            continue
        mm2 = ops[mm2_idx]
        if (
            mm2.__class__.__name__ != "MatMul"
            or "forward" in mm2.__dict__
            or len(mm2.inputs) != 2
            or mm2.inputs[0] != probs_edge
            or not mm2.inputs[1]
            or mm2.inputs[1] in const_env
            or len(mm2.outputs) != 1
            or not mm2.outputs[0]
            or getattr(mm2, "dtype", None) != mm1.dtype
        ):
            continue
        v_edge = mm2.inputs[1]
        chain_indices.append(nxt_idx)
        fa_ins = [q_edge, k_edge, v_edge] + ([bias_edge] if bias_edge else [])
        qh = 1 if rank == 3 else 0
        fused = FlashAttention(
            fa_ins,
            [mm2.outputs[0]],
            q_num_heads=qh,
            kv_num_heads=qh,
            scale=eff_scale,
            is_causal=0,
            window_size=-1,
            softcap=0.0,
            dtype=mm2.dtype,
        )
        fused._fused_rank = rank
        fused.name = mm2.name or mm1.name
        for c_i in chain_indices:
            to_skip.add(c_i)
        replacements[mm2_idx] = fused

    if not replacements:
        return ops, False
    out_ops = []
    for idx, op in enumerate(ops):
        if idx in to_skip:
            continue
        out_ops.append(replacements.get(idx, op))
    return out_ops, True


def _fuse_mamba_pass(ops: list, input_name_set: set, output_name_set: set) -> tuple[list, bool]:
    from nn.Operators import CausalConvWithState
    from nn.arch_ops import MambaSelectiveScan

    _, consumer_counts, consumers_by_edge, producer_by_edge, _ = _build_edge_usage(ops, input_name_set, output_name_set)
    to_skip = set()
    replacements = {}

    for idx, op in enumerate(ops):
        if idx in to_skip or "forward" in op.__dict__:
            continue
        cls_name = op.__class__.__name__

        if (
            cls_name == "CausalConvWithState"
            and getattr(op, "activation_code", 0) == 0
            and len(op.outputs) >= 1
            and op.outputs[0]
            and op.outputs[0] not in output_name_set
        ):
            c_out = op.outputs[0]
            cnt = consumer_counts.get(c_out, 0)
            if cnt == 1:
                sw_idx = consumers_by_edge[c_out][0]
                if sw_idx > idx and sw_idx not in to_skip:
                    sw_op = ops[sw_idx]
                    if (
                        sw_op.__class__.__name__ == "Swish"
                        and "forward" not in sw_op.__dict__
                        and len(sw_op.inputs) == 1
                        and sw_op.inputs[0] == c_out
                        and len(sw_op.outputs) == 1
                        and sw_op.outputs[0]
                        and float(getattr(sw_op, "alpha", 1.0)) == 1.0
                        and getattr(sw_op, "dtype", None) == op.dtype
                    ):
                        new_outs = [sw_op.outputs[0]] + list(op.outputs[1:])
                        fused = CausalConvWithState(
                            list(op.inputs),
                            new_outs,
                            activation="silu",
                            dtype=op.dtype,
                            version=getattr(op, "version", "27"),
                        )
                        fused.name = op.name
                        if len(new_outs) == 1:
                            to_skip.add(idx)
                            replacements[sw_idx] = fused
                        else:
                            replacements[idx] = fused
                            to_skip.add(sw_idx)
                        continue
            elif cnt == 2:
                c0_idx, c1_idx = consumers_by_edge[c_out]
                sig_idx, mul_idx = (c0_idx, c1_idx) if ops[c0_idx].__class__.__name__ == "SIGMOID" else (c1_idx, c0_idx)
                if (
                    idx < sig_idx < mul_idx
                    and sig_idx not in to_skip
                    and mul_idx not in to_skip
                ):
                    sig_op, mul_op = ops[sig_idx], ops[mul_idx]
                    if (
                        sig_op.__class__.__name__ == "SIGMOID"
                        and mul_op.__class__.__name__ == "MUL"
                        and "forward" not in sig_op.__dict__
                        and "forward" not in mul_op.__dict__
                        and len(sig_op.outputs) == 1
                        and sig_op.outputs[0]
                        and sig_op.outputs[0] not in output_name_set
                        and consumer_counts.get(sig_op.outputs[0], 0) == 1
                        and len(mul_op.inputs) == 2
                        and set(mul_op.inputs) == {c_out, sig_op.outputs[0]}
                        and len(mul_op.outputs) == 1
                        and mul_op.outputs[0]
                        and getattr(mul_op, "dtype", None) == op.dtype
                    ):
                        new_outs = [mul_op.outputs[0]] + list(op.outputs[1:])
                        fused = CausalConvWithState(
                            list(op.inputs),
                            new_outs,
                            activation="silu",
                            dtype=op.dtype,
                            version=getattr(op, "version", "27"),
                        )
                        fused.name = op.name
                        replacements[idx] = fused
                        to_skip.add(sig_idx)
                        to_skip.add(mul_idx)
                        continue

        if (
            cls_name == "MambaSelectiveScan"
            and len(op.outputs) >= 1
            and op.outputs[0]
            and op.outputs[0] not in output_name_set
            and (len(op.inputs) < 7 or not op.inputs[6])
        ):
            ssm_out = op.outputs[0]
            if consumer_counts.get(ssm_out, 0) != 1:
                continue
            c_idx = consumers_by_edge[ssm_out][0]
            if c_idx <= idx or c_idx in to_skip:
                continue
            c_op = ops[c_idx]
            z_edge = ""
            extra_skip = []
            if (
                c_op.__class__.__name__ == "SwiGLU"
                and "forward" not in c_op.__dict__
                and len(c_op.inputs) == 2
                and c_op.inputs[1] == ssm_out
                and c_op.inputs[0]
                and float(getattr(c_op, "alpha", 1.0)) == 1.0
                and len(c_op.outputs) == 1
                and c_op.outputs[0]
                and getattr(c_op, "dtype", None) == op.dtype
            ):
                cand_z = c_op.inputs[0]
                z_prod = producer_by_edge.get(cand_z, -1)
                if z_prod < c_idx:
                    z_edge = cand_z
            elif (
                c_op.__class__.__name__ == "MUL"
                and "forward" not in c_op.__dict__
                and len(c_op.inputs) == 2
                and len(c_op.outputs) == 1
                and c_op.outputs[0]
                and getattr(c_op, "dtype", None) == op.dtype
            ):
                sw_edge = c_op.inputs[1] if c_op.inputs[0] == ssm_out else (c_op.inputs[0] if c_op.inputs[1] == ssm_out else "")
                if sw_edge and sw_edge not in output_name_set and consumer_counts.get(sw_edge, 0) == 1:
                    sw_idx = producer_by_edge.get(sw_edge, -1)
                    if 0 <= sw_idx < c_idx and sw_idx not in to_skip:
                        sw_op = ops[sw_idx]
                        if (
                            sw_op.__class__.__name__ == "Swish"
                            and "forward" not in sw_op.__dict__
                            and len(sw_op.inputs) == 1
                            and sw_op.inputs[0]
                            and float(getattr(sw_op, "alpha", 1.0)) == 1.0
                        ):
                            z_edge = sw_op.inputs[0]
                            extra_skip.append(sw_idx)
                        elif (
                            sw_op.__class__.__name__ == "MUL"
                            and "forward" not in sw_op.__dict__
                            and len(sw_op.inputs) == 2
                        ):
                            a_e, b_e = sw_op.inputs
                            for cand_z, cand_sig in ((a_e, b_e), (b_e, a_e)):
                                sig_p = producer_by_edge.get(cand_sig, -1)
                                if (
                                    cand_sig
                                    and cand_sig not in output_name_set
                                    and consumer_counts.get(cand_sig, 0) == 1
                                    and 0 <= sig_p < sw_idx
                                    and sig_p not in to_skip
                                    and ops[sig_p].__class__.__name__ == "SIGMOID"
                                    and len(ops[sig_p].inputs) == 1
                                    and ops[sig_p].inputs[0] == cand_z
                                ):
                                    z_edge = cand_z
                                    extra_skip.extend([sig_p, sw_idx])
                                    break
            if z_edge:
                z_prod_idx = producer_by_edge.get(z_edge, -1)
                padded_ins = list(op.inputs)
                while len(padded_ins) < 7:
                    padded_ins.append("")
                padded_ins[6] = z_edge
                new_outs = [c_op.outputs[0]] + list(op.outputs[1:])
                fused = MambaSelectiveScan(
                    padded_ins,
                    new_outs,
                    delta_softplus=op.delta_softplus,
                    channel_last=op.channel_last,
                    dtype=op.dtype,
                    version=op.version,
                )
                fused.name = op.name
                if z_prod_idx > idx:
                    if len(new_outs) > 1:
                        continue
                    to_skip.add(idx)
                    for s_i in extra_skip:
                        to_skip.add(s_i)
                    replacements[c_idx] = fused
                else:
                    replacements[idx] = fused
                    for s_i in extra_skip:
                        to_skip.add(s_i)
                    to_skip.add(c_idx)

    if not replacements:
        return ops, False
    out_ops = []
    for idx, op in enumerate(ops):
        if idx in to_skip:
            continue
        out_ops.append(replacements.get(idx, op))
    return out_ops, True


def _fuse_geglu_pass(ops: list, input_name_set: set, output_name_set: set) -> tuple[list, bool]:
    from nn.llm_ops import GeGLU

    _, consumer_counts, consumers_by_edge, _, _ = _build_edge_usage(ops, input_name_set, output_name_set)
    to_skip = set()
    replacements = {}

    for idx, op in enumerate(ops):
        if (
            idx in to_skip
            or op.__class__.__name__ != "Gelu"
            or "forward" in op.__dict__
            or len(op.inputs) != 1
            or not op.inputs[0]
            or len(op.outputs) != 1
            or not op.outputs[0]
            or op.outputs[0] in output_name_set
            or getattr(op, "dtype", None) not in {"float32", "float16", "bfloat16", "float64"}
        ):
            continue
        g_out = op.outputs[0]
        if consumer_counts.get(g_out, 0) != 1:
            continue
        mul_idx = consumers_by_edge[g_out][0]
        if mul_idx <= idx or mul_idx in to_skip:
            continue
        mul_op = ops[mul_idx]
        if (
            mul_op.__class__.__name__ != "MUL"
            or "forward" in mul_op.__dict__
            or len(mul_op.inputs) != 2
            or len(mul_op.outputs) != 1
            or not mul_op.outputs[0]
            or getattr(mul_op, "dtype", None) != op.dtype
        ):
            continue
        up_edge = mul_op.inputs[1] if mul_op.inputs[0] == g_out else (mul_op.inputs[0] if mul_op.inputs[1] == g_out else "")
        if not up_edge:
            continue
        fused = GeGLU(
            [op.inputs[0], up_edge],
            [mul_op.outputs[0]],
            approximate=getattr(op, "approximate", "none"),
            dtype=op.dtype,
        )
        fused.name = mul_op.name or op.name
        to_skip.add(idx)
        replacements[mul_idx] = fused

    if not replacements:
        return ops, False
    out_ops = []
    for idx, op in enumerate(ops):
        if idx in to_skip:
            continue
        out_ops.append(replacements.get(idx, op))
    return out_ops, True


def _fuse_qkv_rope_pass(ops: list, input_name_set: set, output_name_set: set) -> tuple[list, bool]:
    from nn.Operators import MatMul
    from nn.llm_ops import FusedQKVRoPE

    _, consumer_counts, consumers_by_edge, _, used_edges = _build_edge_usage(ops, input_name_set, output_name_set)
    to_skip = set()
    replacements = {}
    uid = 0

    def fresh_edge(base: str) -> str:
        nonlocal uid
        while True:
            cand = f"__fused_qkv_{base}_{uid}"
            uid += 1
            if cand not in used_edges:
                used_edges.add(cand)
                return cand

    for idx, op in enumerate(ops):
        if (
            idx in to_skip
            or op.__class__.__name__ != "FusedHorizontalMatMul"
            or "forward" in op.__dict__
            or len(op.outputs) != 3
            or len(op.split_sizes) != 3
        ):
            continue
        q0, k0, v0 = op.outputs
        q_cols, k_cols, v_cols = op.split_sizes
        if not q0 or not k0 or not v0 or k_cols != v_cols:
            continue
        if q0 in output_name_set or k0 in output_name_set:
            continue
        if consumer_counts.get(q0, 0) != 1 or consumer_counts.get(k0, 0) != 1:
            continue
        rq_idx = consumers_by_edge[q0][0]
        rk_idx = consumers_by_edge[k0][0]
        if rq_idx <= idx or rk_idx <= idx or rq_idx == rk_idx or rq_idx in to_skip or rk_idx in to_skip:
            continue
        rq, rk = ops[rq_idx], ops[rk_idx]
        if rq.__class__.__name__ != "RotaryEmbedding" or rk.__class__.__name__ != "RotaryEmbedding":
            continue
        if "forward" in rq.__dict__ or "forward" in rk.__dict__:
            continue
        if len(rq.outputs) != 1 or len(rk.outputs) != 1 or not rq.outputs[0] or not rk.outputs[0]:
            continue
        if len(rq.inputs) < 3 or len(rq.inputs) != len(rk.inputs):
            continue
        if rq.inputs[0] != q0 or rk.inputs[0] != k0 or rq.inputs[1:] != rk.inputs[1:]:
            continue
        qh, kvh = int(rq.num_heads), int(rk.num_heads)
        if qh <= 0 or kvh <= 0 or q_cols % qh != 0 or k_cols % kvh != 0:
            continue
        if (q_cols // qh) != (k_cols // kvh):
            continue
        if rq.rotary_embedding_dim != rk.rotary_embedding_dim or rq.interleaved != rk.interleaved:
            continue
        if rq.dtype != op.dtype or rk.dtype != op.dtype:
            continue

        packed_edge = fresh_edge(q0)
        mm_op = MatMul(list(op.inputs), [packed_edge], dtype=op.dtype, version=getattr(op, "version", "17"))
        mm_op.name = f"{op.name}_qkv_mm" if op.name else None
        qkv_rope = FusedQKVRoPE(
            [packed_edge] + list(rq.inputs[1:]),
            [rq.outputs[0], rk.outputs[0], v0],
            q_num_heads=qh,
            kv_num_heads=kvh,
            rotary_embedding_dim=rq.rotary_embedding_dim,
            interleaved=rq.interleaved,
            output_4d=0,
            dtype=op.dtype,
        )
        qkv_rope.name = rq.name or op.name
        replacements[idx] = (mm_op, qkv_rope)
        to_skip.add(rq_idx)
        to_skip.add(rk_idx)

    if not replacements:
        return ops, False
    out_ops = []
    for idx, op in enumerate(ops):
        if idx in to_skip:
            continue
        if idx in replacements:
            out_ops.extend(replacements[idx])
            continue
        out_ops.append(op)
    return out_ops, True


def _fuse_vit_patch_embed_pass(ops: list, input_name_set: set, output_name_set: set) -> tuple[list, bool]:
    from nn.vlm_ops import VisionPatchEmbed

    const_env, consumer_counts, consumers_by_edge, _, _ = _build_edge_usage(ops, input_name_set, output_name_set)
    to_skip = set()
    replacements = {}

    for idx, op in enumerate(ops):
        if (
            idx in to_skip
            or op.__class__.__name__ != "Conv"
            or "forward" in op.__dict__
            or getattr(op, "group", 1) != 1
            or getattr(op, "auto_pad", "NOTSET") not in ("NOTSET", None)
            or len(op.inputs) < 2
            or len(op.outputs) != 1
            or not op.outputs[0]
            or op.outputs[0] in output_name_set
        ):
            continue
        w_e = op.inputs[1]
        if w_e not in const_env:
            continue
        w_t = const_env[w_e].static_tensor()
        if len(w_t.size) != 4:
            continue
        kh, kw = int(w_t.size[2]), int(w_t.size[3])
        strides = list(op.strides) if op.strides is not None else [1, 1]
        pads = list(op.pads) if op.pads is not None else [0, 0, 0, 0]
        dils = list(op.dilations) if op.dilations is not None else [1, 1]
        if strides != [kh, kw] or any(p != 0 for p in pads) or dils != [1, 1]:
            continue

        c_out = op.outputs[0]
        if consumer_counts.get(c_out, 0) != 1:
            continue
        rs_idx = consumers_by_edge[c_out][0]
        if rs_idx <= idx or rs_idx in to_skip:
            continue
        rs_op = ops[rs_idx]
        if (
            rs_op.__class__.__name__ != "Reshape"
            or "forward" in rs_op.__dict__
            or len(rs_op.inputs) != 2
            or rs_op.inputs[1] not in const_env
            or len(rs_op.outputs) != 1
            or not rs_op.outputs[0]
            or rs_op.outputs[0] in output_name_set
        ):
            continue
        shp_v = [int(v) for v in const_env[rs_op.inputs[1]].static_tensor().data.reshape(-1)]
        if len(shp_v) != 3 or shp_v[1] not in (0, int(w_t.size[0])) or (shp_v[2] != -1 and shp_v[2] <= 0):
            continue

        rs_out = rs_op.outputs[0]
        if consumer_counts.get(rs_out, 0) != 1:
            continue
        tr_idx = consumers_by_edge[rs_out][0]
        if tr_idx <= rs_idx or tr_idx in to_skip:
            continue
        tr_op = ops[tr_idx]
        if (
            tr_op.__class__.__name__ != "Transpose"
            or "forward" in tr_op.__dict__
            or [int(p) for p in (getattr(tr_op, "perm", None) or [])] != [0, 2, 1]
            or len(tr_op.outputs) != 1
            or not tr_op.outputs[0]
        ):
            continue

        b_e = op.inputs[2] if len(op.inputs) >= 3 and op.inputs[2] else ""
        pos_e = ""
        final_idx = tr_idx
        final_out = tr_op.outputs[0]
        skip_chain = [idx, rs_idx]

        if final_out not in output_name_set and consumer_counts.get(final_out, 0) == 1:
            add_idx = consumers_by_edge[final_out][0]
            if add_idx > tr_idx and add_idx not in to_skip:
                add_op = ops[add_idx]
                if (
                    add_op.__class__.__name__ == "ADD"
                    and "forward" not in add_op.__dict__
                    and len(add_op.inputs) == 2
                    and len(add_op.outputs) == 1
                    and add_op.outputs[0]
                    and getattr(add_op, "dtype", None) == op.dtype
                ):
                    other_p = add_op.inputs[1] if add_op.inputs[0] == final_out else add_op.inputs[0]
                    if other_p in const_env and len(const_env[other_p].static_tensor().size) in (2, 3):
                        pos_e = other_p
                        skip_chain.append(tr_idx)
                        final_idx = add_idx
                        final_out = add_op.outputs[0]

        pe_ins = [op.inputs[0], w_e]
        if b_e or pos_e:
            pe_ins.append(b_e)
        if pos_e:
            pe_ins.append(pos_e)

        fused = VisionPatchEmbed(
            pe_ins,
            [final_out],
            patch_h=kh,
            patch_w=kw,
            normalize_norm=0,
            dtype=op.dtype,
        )
        fused.name = op.name
        for s_i in skip_chain:
            to_skip.add(s_i)
        replacements[final_idx] = fused

    if not replacements:
        return ops, False
    out_ops = []
    for idx, op in enumerate(ops):
        if idx in to_skip:
            continue
        out_ops.append(replacements.get(idx, op))
    return out_ops, True


def _prune_dead_nodes_pass(ops: list, output_name_set: set, prune_dead_ops: bool = False) -> tuple[list, bool]:
    if not output_name_set:
        return ops, False
    live_edges = set(output_name_set)
    kept_rev = []
    changed = False

    for op in reversed(ops):
        cls_name = op.__class__.__name__
        has_live_out = any(o and o in live_edges for o in op.outputs)
        has_context = hasattr(op, "forward_with_context") or bool(getattr(op, "outer_scope_names", None))
        if prune_dead_ops:
            keep = has_live_out or has_context
        else:
            keep = has_live_out if cls_name == "Constant" else True

        if keep:
            for i in list(op.inputs) + list(getattr(op, "outer_scope_names", [])):
                if i:
                    live_edges.add(i)
            kept_rev.append(op)
        else:
            changed = True

    kept_rev.reverse()
    return kept_rev, changed


def optimize_ops_ir(
    ops: list,
    input_names: list,
    output_names: list,
    prune_dead_ops: bool = False,
) -> list:
    cur_ops = list(ops)
    if not cur_ops:
        return cur_ops
    if any(hasattr(op, "forward_with_context") or bool(getattr(op, "outer_scope_names", None)) for op in cur_ops):
        return cur_ops

    input_name_set = {name for name in (input_names or []) if name}
    output_name_set = {name for name in (output_names or []) if name}

    for _ in range(3):
        c1 = c2 = c3 = c4 = c5 = c6 = c7 = c8 = c9 = c10 = c11 = c12 = False
        cur_ops, c1 = _fold_constants_pass(cur_ops, input_name_set)
        if output_name_set:
            cur_ops, c2 = _eliminate_noop_pass(cur_ops, input_name_set, output_name_set)
            cur_ops, c3 = _fuse_conv_bn_pass(cur_ops, input_name_set, output_name_set)
            cur_ops, c12 = _fuse_vit_patch_embed_pass(cur_ops, input_name_set, output_name_set)
            cur_ops, c8 = _fuse_sdpa_to_flash_attention_pass(cur_ops, input_name_set, output_name_set)
            cur_ops, c9 = _fuse_mamba_pass(cur_ops, input_name_set, output_name_set)
            cur_ops, c4 = _fuse_swiglu_pass(cur_ops, input_name_set, output_name_set)
            cur_ops, c10 = _fuse_geglu_pass(cur_ops, input_name_set, output_name_set)
            cur_ops, c5 = _fuse_linear_activation_pass(cur_ops, input_name_set, output_name_set)
            cur_ops, c6 = _fuse_residual_norm_pass(cur_ops, input_name_set, output_name_set)
            cur_ops, c7 = _fuse_horizontal_matmul_pass(cur_ops, input_name_set, output_name_set)
            cur_ops, c11 = _fuse_qkv_rope_pass(cur_ops, input_name_set, output_name_set)
        if not (c1 or c2 or c3 or c4 or c5 or c6 or c7 or c8 or c9 or c10 or c11 or c12):
            break

    cur_ops, _ = _prune_dead_nodes_pass(cur_ops, output_name_set, prune_dead_ops=prune_dead_ops)
    return cur_ops


def fuse_horizontal_matmul_nbits(graph) -> tuple[object, dict]:
    from nn.Operators import Constant, Split
    from nn.llm_ops import MatMulNBits

    ops = list(graph.ops.values())
    const_map = {}
    for idx, op in enumerate(ops):
        if op.__class__.__name__ == "Constant" and op.outputs:
            const_map[op.outputs[0]] = (idx, op)

    groups: dict[tuple, list[int]] = {}
    for idx, op in enumerate(ops):
        if op.__class__.__name__ != "MatMulNBits" or len(op.inputs) < 3 or len(op.outputs) != 1:
            continue
        a_in, bq_e, sc_e = op.inputs[0], op.inputs[1], op.inputs[2]
        if bq_e not in const_map or sc_e not in const_map:
            continue
        zp_e = op.inputs[3] if len(op.inputs) >= 4 and op.inputs[3] else ""
        bi_e = op.inputs[5] if len(op.inputs) >= 6 and op.inputs[5] else (op.inputs[4] if len(op.inputs) == 5 and op.inputs[4] else "")
        if zp_e and zp_e not in const_map:
            continue
        if bi_e and bi_e not in const_map:
            continue
        sc_t = const_map[sc_e][1].static_tensor()
        key = (
            a_in,
            int(op.K),
            int(op.block_size),
            int(op.bits),
            int(getattr(op, "act_quant", 0)),
            sc_t.dtype,
            int(sc_t.data.size // max(1, int(op.N))),
            bool(zp_e),
            getattr(op, "dtype", "float32"),
        )
        groups.setdefault(key, []).append(idx)

    to_remove: set[int] = set()
    insert_at: dict[int, list] = {}
    fused_groups = 0
    eliminated_ops = 0
    uid = 0

    for key, idxs in groups.items():
        if len(idxs) < 2:
            continue
        uid += 1
        first_idx = idxs[0]
        sub_ops = [ops[i] for i in idxs]
        a_in, k_dim, blk_sz, bits, act_q, sc_dt, _, has_zp, out_dt = key

        bq_list = [np.asarray(const_map[o.inputs[1]][1].static_tensor().data) for o in sub_ops]
        sc_list = [np.asarray(const_map[o.inputs[2]][1].static_tensor().data) for o in sub_ops]
        cat_bq = np.ascontiguousarray(np.concatenate(bq_list, axis=0))
        cat_sc = np.ascontiguousarray(np.concatenate(sc_list, axis=0))

        cat_zp = None
        if has_zp:
            zp_list = [np.asarray(const_map[o.inputs[3]][1].static_tensor().data) for o in sub_ops]
            cat_zp = np.ascontiguousarray(np.concatenate(zp_list, axis=0))

        any_bias = any(
            (len(o.inputs) >= 6 and o.inputs[5]) or (len(o.inputs) == 5 and o.inputs[4])
            for o in sub_ops
        )
        cat_bias = None
        if any_bias:
            b_parts = []
            for o in sub_ops:
                be = o.inputs[5] if len(o.inputs) >= 6 and o.inputs[5] else (o.inputs[4] if len(o.inputs) == 5 and o.inputs[4] else "")
                if be:
                    b_parts.append(np.asarray(const_map[be][1].static_tensor().data, dtype=np.float32).reshape(-1))
                else:
                    b_parts.append(np.zeros((int(o.N),), dtype=np.float32))
            cat_bias = np.ascontiguousarray(np.concatenate(b_parts, axis=0))

        bq_name = f"__hnb_bq_{uid}"
        sc_name = f"__hnb_sc_{uid}"
        new_seq = [
            Constant([], [bq_name], value=cat_bq, dtype="uint8"),
            Constant([], [sc_name], value=cat_sc, dtype=sc_dt),
        ]
        mm_ins = [a_in, bq_name, sc_name]
        if cat_zp is not None:
            zp_name = f"__hnb_zp_{uid}"
            new_seq.append(Constant([], [zp_name], value=cat_zp, dtype="uint8"))
            mm_ins.append(zp_name)
        elif cat_bias is not None:
            mm_ins.append("")

        if cat_bias is not None:
            bi_name = f"__hnb_bi_{uid}"
            new_seq.append(Constant([], [bi_name], value=cat_bias, dtype="float32"))
            mm_ins.extend(["", bi_name])

        split_sizes = [int(o.N) for o in sub_ops]
        total_n = sum(split_sizes)
        cat_out = f"__hnb_out_{uid}"
        fused_mm = MatMulNBits(
            mm_ins,
            [cat_out],
            K=k_dim,
            N=total_n,
            block_size=blk_sz,
            bits=bits,
            act_quant=act_q,
            dtype=out_dt,
        )
        fused_mm.name = f"fused_nbits_{uid}"
        new_seq.append(fused_mm)

        sp_const = f"__hnb_splits_{uid}"
        new_seq.append(Constant([], [sp_const], value=np.array(split_sizes, dtype=np.int64), dtype="int64"))
        sp_op = Split([cat_out, sp_const], [o.outputs[0] for o in sub_ops], axis=-1, dtype=out_dt)
        sp_op.name = f"fused_nbits_split_{uid}"
        new_seq.append(sp_op)

        insert_at[first_idx] = new_seq
        for i in idxs:
            to_remove.add(i)
        fused_groups += 1
        eliminated_ops += len(idxs) - 1

    if not fused_groups:
        return graph, {"fused_groups": 0, "eliminated_matmul_nbits": 0}

    rebuilt = []
    for idx, op in enumerate(ops):
        if idx in insert_at:
            rebuilt.extend(insert_at[idx])
        if idx in to_remove:
            continue
        rebuilt.append(op)

    out_set = set(graph.output_name)
    rebuilt, _ = _prune_dead_nodes_pass(rebuilt, out_set, prune_dead_ops=False)
    new_g = graph.__class__(
        rebuilt,
        list(graph.input_name),
        list(graph.output_name),
        getattr(graph, "model_name", None),
        False,
        getattr(graph, "device", "cpu"),
    )
    return new_g, {"fused_groups": fused_groups, "eliminated_matmul_nbits": eliminated_ops}
