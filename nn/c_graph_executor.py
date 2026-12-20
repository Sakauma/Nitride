import ctypes
import numpy as np

import nn
from nn import CTensor, DTYPE_MAP, DTYPE_TO_NUMPY, NUMPY_TO_DTYPE, Tensor, normalize_onnx_array_to_storage
from nn.operators.common import _normalize_pool_params, _pool_output_shape


GOP_NOOP = 0
GOP_RELU = 1
GOP_SIGMOID = 2
GOP_TANH = 3
GOP_EXP = 4
GOP_LOG = 5
GOP_SQRT = 6
GOP_ABS = 7
GOP_NEG = 8
GOP_RECIPROCAL = 9
GOP_CEIL = 10
GOP_FLOOR = 11
GOP_COS = 12
GOP_SIN = 13
GOP_ERF = 14
GOP_GELU = 15
GOP_GELU_MODE = 16
GOP_SWISH = 17
GOP_HARD_SWISH = 18
GOP_HARD_SIGMOID = 19
GOP_SOFTPLUS = 20
GOP_MISH = 21
GOP_ELU = 22
GOP_SELU = 23
GOP_LEAKY_RELU = 24
GOP_CLIP = 25
GOP_CAST = 26
GOP_IDENTITY = 27
GOP_ADD = 28
GOP_SUB = 29
GOP_MUL = 30
GOP_DIV = 31
GOP_POW = 32
GOP_MAX = 33
GOP_MIN = 34
GOP_WHERE = 35
GOP_SWIGLU = 36
GOP_MATMUL = 37
GOP_SPLIT_COLS = 38
GOP_GEMM = 39
GOP_GEMM_RELU = 40
GOP_CONV2D = 41
GOP_CONV2D_RELU = 42
GOP_SOFTMAX = 43
GOP_LOG_SOFTMAX = 44
GOP_LAYER_NORM = 45
GOP_LAYER_NORM_STASH = 46
GOP_RMS_NORM = 47
GOP_ADD_LAYER_NORM = 48
GOP_ADD_RMS_NORM = 49
GOP_BATCH_NORM = 50
GOP_GLOBAL_AVG_POOL = 51
GOP_GLOBAL_MAX_POOL = 52
GOP_MAX_POOL = 53
GOP_AVG_POOL = 54
GOP_REDUCE_MEAN = 55
GOP_REDUCE_SUM = 56
GOP_REDUCE_MAX = 57
GOP_REDUCE_MIN = 58
GOP_TRANSPOSE = 59
GOP_GATHER = 60
GOP_CONCAT = 61
GOP_SLICE = 62
GOP_ATTENTION_EXT = 63
GOP_RESIZE_EXT = 64
GOP_ROTARY_EMBEDDING = 65
GOP_CAUSAL_CONV_STATE = 66
GOP_LINEAR_ATTENTION = 67
GOP_FLASH_ATTENTION = 68
GOP_MAMBA_SSM = 69
GOP_MATMUL_NBITS = 70
GOP_PAGED_ATTENTION = 71
GOP_MOE_FFN = 72
GOP_GEGLU = 73
GOP_QKV_ROPE_SPLIT = 74
GOP_LLM_SAMPLE = 75
GOP_VISION_PATCH_EMBED = 76
GOP_MULTIMODAL_ROPE = 77
GOP_VISION_TOKEN_MERGE = 78
GOP_QUANT_KV_ATTENTION = 79
GOP_LOG_MEL_FILTERBANK = 80
GOP_GATHER_BLOCK_QUANT = 81
GOP_MATMUL_TRANSB = 82
GOP_FLASH_ATTN_KV_QUANT = 83
GOP_TRT_ENGINE = 84
GOP_SLICE_TAIL_TOKENS = 85
GOP_FLASH_ATTN_KV_INT4 = 86
GOP_QWEN_PATCH_EMBED_3D = 87
GOP_DART_VISUAL_PRUNE = 88
GOP_DINOV3_PATCH_EMBED = 89
GOP_DINOV3_AXIAL_ROPE = 90
GOP_SAM2_DECODE_MASKS = 91
GOP_GATED_DELTANET = 92
GOP_NSA_BLOCK_SPARSE_ATTN = 93
GOP_PAGED_NSA_ATTN = 94
GOP_PAGED_NSA_KV_INT4 = 95
GOP_PAGED_KV_INT4_APPEND = 96
GOP_VISION_LINEAR_TC = 97


class CGraphExecStep(ctypes.Structure):
    _fields_ = [
        ("opcode", ctypes.c_int),
        ("num_inputs", ctypes.c_int),
        ("num_outputs", ctypes.c_int),
        ("inputs", ctypes.c_int * 12),
        ("outputs", ctypes.c_int * 8),
        ("iparams", ctypes.c_int * 16),
        ("fparams", ctypes.c_float * 4),
        ("dparams", ctypes.c_double * 24),
    ]


_UNARY_OPCODES = {
    "RELU": GOP_RELU,
    "SIGMOID": GOP_SIGMOID,
    "TANH": GOP_TANH,
    "EXP": GOP_EXP,
    "LOG": GOP_LOG,
    "SQRT": GOP_SQRT,
    "ABS": GOP_ABS,
    "NEG": GOP_NEG,
    "Reciprocal": GOP_RECIPROCAL,
    "Ceil": GOP_CEIL,
    "Floor": GOP_FLOOR,
    "COS": GOP_COS,
    "Sin": GOP_SIN,
    "Erf": GOP_ERF,
    "HardSwish": GOP_HARD_SWISH,
    "Softplus": GOP_SOFTPLUS,
    "Mish": GOP_MISH,
    "Identity": GOP_IDENTITY,
}

_BINARY_OPCODES = {
    "ADD": GOP_ADD,
    "SUB": GOP_SUB,
    "MUL": GOP_MUL,
    "DIV": GOP_DIV,
    "Pow": GOP_POW,
    "Max": GOP_MAX,
    "Min": GOP_MIN,
}


def _elem_nbytes(shape, dtype: str) -> int:
    count = 1
    for d in shape:
        count *= int(d)
    return count * int(np.dtype(DTYPE_TO_NUMPY[dtype]).itemsize)


def _bcast_shapes(*shapes):
    return tuple(int(d) for d in np.broadcast_shapes(*shapes))


def _matmul_out_shape(sa, sb):
    a_1d = len(sa) == 1
    b_1d = len(sb) == 1
    ea = (1, sa[0]) if a_1d else sa
    eb = (sb[0], 1) if b_1d else sb
    if ea[-1] != eb[-2]:
        return None
    batch = _bcast_shapes(ea[:-2], eb[:-2])
    m_dim = () if a_1d else (ea[-2],)
    n_dim = () if b_1d else (eb[-1],)
    return batch + m_dim + n_dim


def _configure_graph_exec_abi(lib):
    fn = getattr(lib, "graph_plan_execute", None)
    if fn is None:
        return None
    if getattr(fn, "argtypes", None) is None:
        fn.argtypes = [
            ctypes.POINTER(CTensor),
            ctypes.c_int,
            ctypes.POINTER(CGraphExecStep),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
        ]
        fn.restype = ctypes.c_int
    return fn


def _make_step(opcode, ins, outs, iparams=(), fparams=(), dparams=()):
    st = CGraphExecStep()
    st.opcode = int(opcode)
    st.num_inputs = min(len(ins), 12)
    st.num_outputs = min(len(outs), 8)
    for k in range(12):
        st.inputs[k] = int(ins[k]) if k < len(ins) else -1
    for k in range(8):
        st.outputs[k] = int(outs[k]) if k < len(outs) else -1
    for k, val in enumerate(iparams[:16]):
        st.iparams[k] = int(val)
    for k, val in enumerate(fparams[:4]):
        st.fparams[k] = float(val)
    for k, val in enumerate(dparams[:24]):
        st.dparams[k] = float(val)
    return st


class CGraphArenaPlan:
    def __init__(
        self,
        num_slots,
        steps_arr,
        num_steps,
        input_slots,
        output_slots,
        slot_shapes,
        slot_dtypes,
        const_arrays,
        arena_buffers,
        slot_to_arena_id,
        stats,
    ):
        self.num_slots = int(num_slots)
        self.steps_arr = steps_arr
        self.num_steps = int(num_steps)
        self.input_slots = tuple(int(s) for s in input_slots)
        self.output_slots = tuple(int(s) for s in output_slots)
        self.slot_shapes = slot_shapes
        self.slot_dtypes = slot_dtypes
        self.const_arrays = const_arrays
        self.arena_buffers = arena_buffers
        self.slot_to_arena_id = slot_to_arena_id
        self.stats = dict(stats)

        self._in_slots_c = (ctypes.c_int * max(1, len(self.input_slots)))(*(self.input_slots or (-1,)))
        self._out_slots_c = (ctypes.c_int * max(1, len(self.output_slots)))(*(self.output_slots or (-1,)))
        self._c_slots = (CTensor * self.num_slots)()
        self._shape_keepalive = []
        self._dummy = (ctypes.c_uint64 * 1)(0)
        dummy_addr = ctypes.addressof(self._dummy)

        for s in range(self.num_slots):
            shp = slot_shapes[s]
            dt = slot_dtypes[s]
            if shp is None or dt is None:
                self._c_slots[s].data = 0
                self._c_slots[s].ndim = 0
                self._c_slots[s].size = 0
                self._c_slots[s].dtype = 0
                continue
            ndim = len(shp)
            if ndim > 0:
                sc = (ctypes.c_int * ndim)(*shp)
                self._shape_keepalive.append(sc)
                self._c_slots[s].shape = ctypes.cast(sc, ctypes.POINTER(ctypes.c_int))
            else:
                self._c_slots[s].shape = ctypes.POINTER(ctypes.c_int)()
            elem_cnt = 1
            for d in shp:
                elem_cnt *= int(d)
            self._c_slots[s].ndim = ndim
            self._c_slots[s].size = elem_cnt
            self._c_slots[s].dtype = DTYPE_MAP[dt]

            if s in const_arrays:
                arr = const_arrays[s]
                self._c_slots[s].data = int(arr.ctypes.data) if elem_cnt > 0 else dummy_addr
            elif s in slot_to_arena_id:
                aid = slot_to_arena_id[s]
                buf = arena_buffers[aid]
                self._c_slots[s].data = int(buf.ctypes.data) if elem_cnt > 0 else dummy_addr
            else:
                self._c_slots[s].data = dummy_addr

    def execute(self, input_tensors, lib):
        exec_fn = _configure_graph_exec_abi(lib)
        if exec_fn is None:
            return None

        dummy_addr = ctypes.addressof(self._dummy)
        in_by_slot = {}
        for s, t in zip(self.input_slots, input_tensors):
            arr = normalize_onnx_array_to_storage(t.data, t.dtype)
            in_by_slot[s] = arr
            self._c_slots[s].data = int(arr.ctypes.data) if arr.size > 0 else dummy_addr

        # Classify each output slot (categories 1-4; never rebind input, constant, or duplicate slots):
        #  1) First appearance of a computed output slot -> direct zero-copy bind.
        #  2) Passthrough input slot -> keep slot bound to read-only input; copy after exec_fn succeeds.
        #  3) Constant slot -> keep slot bound to self.const_arrays[s]; copy after exec_fn succeeds.
        #  4) Duplicate output alias (slot already seen at o' < o) -> copy from out_arrays[o'] after exec_fn succeeds.
        out_arrays = [None] * len(self.output_slots)
        first_out_idx_for_slot = {}
        post_copy_plan = []
        for o, s in enumerate(self.output_slots):
            shp = self.slot_shapes[s]
            dt = self.slot_dtypes[s]
            np_dt = DTYPE_TO_NUMPY[dt]
            if s in first_out_idx_for_slot:
                post_copy_plan.append((o, "dup", first_out_idx_for_slot[s]))
            elif s in in_by_slot:
                first_out_idx_for_slot[s] = o
                post_copy_plan.append((o, "input", s))
            elif s in self.const_arrays:
                first_out_idx_for_slot[s] = o
                post_copy_plan.append((o, "const", s))
            else:
                first_out_idx_for_slot[s] = o
                out_arr = np.empty(shp, dtype=np_dt)
                out_arrays[o] = out_arr
                self._c_slots[s].data = int(out_arr.ctypes.data) if out_arr.size > 0 else dummy_addr

        ok = exec_fn(
            self._c_slots,
            ctypes.c_int(self.num_slots),
            self.steps_arr,
            ctypes.c_int(self.num_steps),
            self._in_slots_c,
            ctypes.c_int(len(self.input_slots)),
            self._out_slots_c,
            ctypes.c_int(len(self.output_slots)),
        )
        if not ok:
            return None

        for o, kind, src_ref in post_copy_plan:
            if kind == "input":
                out_arrays[o] = in_by_slot[src_ref].copy()
            elif kind == "const":
                out_arrays[o] = self.const_arrays[src_ref].copy()
            else:
                out_arrays[o] = out_arrays[src_ref].copy()

        out_tensors = [
            Tensor(*self.slot_shapes[s], dtype=self.slot_dtypes[s], data=out_arrays[o])
            for o, s in enumerate(self.output_slots)
        ]
        return out_tensors[0] if len(out_tensors) == 1 else tuple(out_tensors)


def try_compile_c_arena_plan(
    exec_ops,
    edge_to_slot,
    input_slots,
    output_slots,
    const_slot_template,
    unbound_sentinel,
    input_tensors,
    is_cuda=False,
):
    from nn.cuda_backend import _CUDA_SUPPORTED_DTYPE_CODES, pin_tensor_to_cuda

    base_slots = len(const_slot_template)
    slot_shapes = [None] * base_slots
    slot_dtypes = [None] * base_slots
    const_arrays = {}
    const_tensors = {}

    for s, val in enumerate(const_slot_template):
        if val is not unbound_sentinel and isinstance(val, Tensor):
            if val.dtype not in DTYPE_MAP:
                return None
            if is_cuda and DTYPE_MAP[val.dtype] not in _CUDA_SUPPORTED_DTYPE_CODES:
                return None
            arr = normalize_onnx_array_to_storage(val.data, val.dtype)
            slot_shapes[s] = tuple(int(d) for d in arr.shape)
            slot_dtypes[s] = val.dtype
            const_arrays[s] = arr
            const_tensors[s] = val

    for s, t in zip(input_slots, input_tensors):
        if not isinstance(t, Tensor) or t.dtype not in DTYPE_MAP:
            return None
        if is_cuda and DTYPE_MAP[t.dtype] not in _CUDA_SUPPORTED_DTYPE_CODES:
            return None
        slot_shapes[s] = tuple(int(d) for d in t.size)
        slot_dtypes[s] = t.dtype

    c_steps = []
    view_alias_pairs = []

    def alloc_extra_slot(shape, dtype):
        idx = len(slot_shapes)
        slot_shapes.append(tuple(int(d) for d in shape))
        slot_dtypes.append(dtype)
        return idx

    def resolve_in(edge):
        if not edge:
            return -1
        return edge_to_slot.get(edge, -1)

    output_slot_set = set(output_slots)

    for op in exec_ops:
        if "forward" in op.__dict__ or hasattr(op, "forward_with_context") or getattr(op, "outer_scope_names", None):
            return None
        cls_name = op.__class__.__name__
        if cls_name == "Constant":
            if getattr(op, "is_overridable_initializer", False):
                return None
            out_e = op.outputs[0] if op.outputs else ""
            if out_e and edge_to_slot.get(out_e, -1) in output_slot_set:
                out_s = edge_to_slot[out_e]
                st = op.static_tensor()
                if st.dtype not in DTYPE_MAP:
                    return None
                arr = normalize_onnx_array_to_storage(st.data, st.dtype)
                slot_shapes[out_s] = tuple(int(d) for d in arr.shape)
                slot_dtypes[out_s] = st.dtype
                const_arrays[out_s] = arr
                const_tensors[out_s] = st
            continue

        in_slots = [resolve_in(e) for e in op.inputs]
        out_slots = [resolve_in(e) for e in op.outputs]
        for s in in_slots:
            if s >= 0 and (slot_shapes[s] is None or slot_dtypes[s] is None):
                return None
            if s >= 0 and slot_dtypes[s] in {"complex64", "complex128", "string"}:
                return None

        op_dt = getattr(op, "dtype", None)
        if op_dt is not None and op_dt not in DTYPE_MAP:
            return None
        if is_cuda and op_dt is not None and DTYPE_MAP[op_dt] not in _CUDA_SUPPORTED_DTYPE_CODES:
            return None

        if cls_name in _UNARY_OPCODES and len(in_slots) == 1 and len(out_slots) == 1:
            s0, o0 = in_slots[0], out_slots[0]
            dt = op_dt or slot_dtypes[s0]
            slot_shapes[o0] = slot_shapes[s0]
            slot_dtypes[o0] = dt
            c_steps.append(_make_step(_UNARY_OPCODES[cls_name], [s0], [o0]))
            continue

        if cls_name == "Gelu" and len(in_slots) == 1 and len(out_slots) == 1:
            s0, o0 = in_slots[0], out_slots[0]
            dt = op_dt or slot_dtypes[s0]
            slot_shapes[o0] = slot_shapes[s0]
            slot_dtypes[o0] = dt
            mode = 1 if getattr(op, "approximate", "none") == "tanh" else 0
            c_steps.append(_make_step(GOP_GELU_MODE, [s0], [o0], iparams=[mode]))
            continue

        if cls_name == "Swish" and len(in_slots) == 1 and len(out_slots) == 1:
            s0, o0 = in_slots[0], out_slots[0]
            dt = op_dt or slot_dtypes[s0]
            slot_shapes[o0] = slot_shapes[s0]
            slot_dtypes[o0] = dt
            c_steps.append(_make_step(GOP_SWISH, [s0], [o0], fparams=[float(getattr(op, "alpha", 1.0))]))
            continue

        if cls_name == "HardSigmoid" and len(in_slots) == 1 and len(out_slots) == 1:
            s0, o0 = in_slots[0], out_slots[0]
            slot_shapes[o0] = slot_shapes[s0]
            slot_dtypes[o0] = op_dt or slot_dtypes[s0]
            c_steps.append(_make_step(GOP_HARD_SIGMOID, [s0], [o0], fparams=[op.alpha, op.beta]))
            continue

        if cls_name in {"Elu", "LeakyRelu"} and len(in_slots) == 1 and len(out_slots) == 1:
            s0, o0 = in_slots[0], out_slots[0]
            slot_shapes[o0] = slot_shapes[s0]
            slot_dtypes[o0] = op_dt or slot_dtypes[s0]
            opc = GOP_ELU if cls_name == "Elu" else GOP_LEAKY_RELU
            c_steps.append(_make_step(opc, [s0], [o0], fparams=[op.alpha]))
            continue

        if cls_name == "Selu" and len(in_slots) == 1 and len(out_slots) == 1:
            s0, o0 = in_slots[0], out_slots[0]
            slot_shapes[o0] = slot_shapes[s0]
            slot_dtypes[o0] = op_dt or slot_dtypes[s0]
            c_steps.append(_make_step(GOP_SELU, [s0], [o0], fparams=[op.alpha, op.gamma]))
            continue

        if cls_name == "Clip" and 1 <= len(in_slots) <= 3 and len(out_slots) == 1:
            s0 = in_slots[0]
            s1 = in_slots[1] if len(in_slots) >= 2 else -1
            s2 = in_slots[2] if len(in_slots) >= 3 else -1
            if is_cuda and ((s1 >= 0 and np.prod(slot_shapes[s1]) > 1) or (s2 >= 0 and np.prod(slot_shapes[s2]) > 1)):
                return None
            o0 = out_slots[0]
            slot_shapes[o0] = slot_shapes[s0]
            slot_dtypes[o0] = op_dt or slot_dtypes[s0]
            c_steps.append(_make_step(GOP_CLIP, [s0, s1, s2], [o0]))
            continue

        if cls_name == "Cast" and len(in_slots) == 1 and len(out_slots) == 1:
            s0, o0 = in_slots[0], out_slots[0]
            slot_shapes[o0] = slot_shapes[s0]
            slot_dtypes[o0] = op_dt
            sat = int(getattr(op, "saturate", 1))
            rm = int(getattr(op, "round_code", 0))
            c_steps.append(_make_step(GOP_CAST, [s0], [o0], iparams=[sat, rm]))
            continue

        if cls_name in {"Flatten", "Reshape", "Squeeze", "Unsqueeze"} and len(out_slots) == 1:
            s0, o0 = in_slots[0], out_slots[0]
            in_shp = slot_shapes[s0]
            try:
                if cls_name == "Flatten":
                    if len(in_slots) != 1:
                        return None
                    out_shp = tuple(int(d) for d in op._calc_shape(in_shp))
                elif cls_name == "Reshape":
                    if len(in_slots) != 2 or in_slots[1] not in const_tensors:
                        return None
                    tgt = const_tensors[in_slots[1]].data.astype(np.int64).flatten().tolist()
                    out_shp = tuple(int(d) for d in op._resolve_shape(in_shp, tgt))
                else:
                    has_ax = len(in_slots) >= 2 and in_slots[1] >= 0
                    if has_ax:
                        if in_slots[1] not in const_tensors:
                            return None
                        axes = const_tensors[in_slots[1]].data.flatten().tolist()
                    else:
                        axes = op.axes
                    out_shp = tuple(int(d) for d in op._calc_shape(in_shp, axes))
            except Exception:
                return None
            dt = op_dt or slot_dtypes[s0]
            slot_shapes[o0] = out_shp
            slot_dtypes[o0] = dt
            step_idx = len(c_steps)
            c_steps.append(_make_step(GOP_NOOP, [s0], [o0]))
            if slot_dtypes[s0] == dt:
                view_alias_pairs.append((step_idx, s0, o0))
            continue

        if cls_name in _BINARY_OPCODES and len(in_slots) == 2 and len(out_slots) == 1:
            s0, s1 = in_slots
            o0 = out_slots[0]
            try:
                out_shp = _bcast_shapes(slot_shapes[s0], slot_shapes[s1])
            except ValueError:
                return None
            if op_dt:
                dt = op_dt
            else:
                rt = np.result_type(DTYPE_TO_NUMPY[slot_dtypes[s0]], DTYPE_TO_NUMPY[slot_dtypes[s1]])
                dt = NUMPY_TO_DTYPE.get(rt.type, "float32")
            slot_shapes[o0] = out_shp
            slot_dtypes[o0] = dt
            c_steps.append(_make_step(_BINARY_OPCODES[cls_name], [s0, s1], [o0]))
            continue

        if cls_name == "SwiGLU" and len(in_slots) == 2 and len(out_slots) == 1:
            s0, s1 = in_slots
            o0 = out_slots[0]
            try:
                out_shp = _bcast_shapes(slot_shapes[s0], slot_shapes[s1])
            except ValueError:
                return None
            dt = op_dt or slot_dtypes[s0]
            slot_shapes[o0] = out_shp
            slot_dtypes[o0] = dt
            c_steps.append(_make_step(GOP_SWIGLU, [s0, s1], [o0], fparams=[float(getattr(op, "alpha", 1.0))]))
            continue

        if cls_name == "Where" and len(in_slots) == 3 and len(out_slots) == 1:
            sc, sx, sy = in_slots
            o0 = out_slots[0]
            try:
                out_shp = _bcast_shapes(slot_shapes[sc], slot_shapes[sx], slot_shapes[sy])
            except ValueError:
                return None
            slot_shapes[o0] = out_shp
            slot_dtypes[o0] = op_dt or slot_dtypes[sx]
            c_steps.append(_make_step(GOP_WHERE, [sc, sx, sy], [o0]))
            continue

        if cls_name == "MatMul" and len(in_slots) == 2 and len(out_slots) == 1:
            s0, s1 = in_slots
            o0 = out_slots[0]
            try:
                out_shp = _matmul_out_shape(slot_shapes[s0], slot_shapes[s1])
            except Exception:
                return None
            if out_shp is None:
                return None
            slot_shapes[o0] = out_shp
            slot_dtypes[o0] = op_dt or slot_dtypes[s0]
            c_steps.append(_make_step(GOP_MATMUL, [s0, s1], [o0]))
            continue

        if cls_name == "FusedHorizontalMatMul" and len(in_slots) == 2 and 1 <= len(out_slots) <= 8:
            sx, sw = in_slots
            try:
                cat_shp = _matmul_out_shape(slot_shapes[sx], slot_shapes[sw])
            except Exception:
                return None
            if cat_shp is None or len(cat_shp) < 1:
                return None
            dt = op_dt or slot_dtypes[sx]
            cat_slot = alloc_extra_slot(cat_shp, dt)
            c_steps.append(_make_step(GOP_MATMUL, [sx, sw], [cat_slot]))
            prefix = cat_shp[:-1]
            for o_s, cols in zip(out_slots, op.split_sizes):
                slot_shapes[o_s] = prefix + (int(cols),)
                slot_dtypes[o_s] = dt
            c_steps.append(_make_step(GOP_SPLIT_COLS, [cat_slot], out_slots, iparams=op.split_sizes))
            continue

        if cls_name in {"Gemm", "FusedGemmRelu"} and 2 <= len(in_slots) <= 3 and len(out_slots) == 1:
            sa, sb = in_slots[0], in_slots[1]
            sc = in_slots[2] if len(in_slots) >= 3 else -1
            if len(slot_shapes[sa]) != 2 or len(slot_shapes[sb]) != 2:
                return None
            m = slot_shapes[sa][1] if op.transA else slot_shapes[sa][0]
            k1 = slot_shapes[sa][0] if op.transA else slot_shapes[sa][1]
            k2 = slot_shapes[sb][1] if op.transB else slot_shapes[sb][0]
            n = slot_shapes[sb][0] if op.transB else slot_shapes[sb][1]
            if k1 != k2:
                return None
            out_shp = (int(m), int(n))
            if sc >= 0 and op.beta != 0.0 and slot_shapes[sc] != out_shp:
                if sc in const_tensors:
                    try:
                        bc_arr = np.ascontiguousarray(np.broadcast_to(const_arrays[sc], out_shp))
                    except Exception:
                        return None
                    sc_dt = slot_dtypes[sc]
                    sc = alloc_extra_slot(out_shp, sc_dt)
                    const_arrays[sc] = bc_arr
                elif not is_cuda:
                    return None
            o0 = out_slots[0]
            slot_shapes[o0] = out_shp
            slot_dtypes[o0] = op_dt or slot_dtypes[sa]
            opc = GOP_GEMM_RELU if cls_name == "FusedGemmRelu" else GOP_GEMM
            c_steps.append(_make_step(opc, [sa, sb, sc], [o0], iparams=[op.transA, op.transB], fparams=[op.alpha, op.beta]))
            continue

        if cls_name in {"Conv", "FusedConvRelu"} and 2 <= len(in_slots) <= 3 and len(out_slots) == 1:
            sx, sw = in_slots[0], in_slots[1]
            sb = in_slots[2] if len(in_slots) >= 3 else -1
            if len(slot_shapes[sx]) != 4 or len(slot_shapes[sw]) != 4:
                return None
            try:
                _, strides, dilations, pads, out_shp = op._params(slot_shapes[sx], slot_shapes[sw])
            except Exception:
                return None
            o0 = out_slots[0]
            slot_shapes[o0] = tuple(int(d) for d in out_shp)
            slot_dtypes[o0] = op_dt or slot_dtypes[sx]
            opc = GOP_CONV2D_RELU if cls_name == "FusedConvRelu" else GOP_CONV2D
            ip = [pads[0], pads[1], pads[2], pads[3], strides[0], strides[1], dilations[0], dilations[1], op.group]
            c_steps.append(_make_step(opc, [sx, sw, sb], [o0], iparams=ip))
            continue

        if cls_name in {"Softmax", "LogSoftmax"} and len(in_slots) == 1 and len(out_slots) == 1:
            s0, o0 = in_slots[0], out_slots[0]
            in_shp = slot_shapes[s0]
            ndim = len(in_shp)
            if ndim == 0:
                return None
            ax = op.axis if op.axis >= 0 else op.axis + ndim
            if ax < 0 or ax >= ndim:
                return None
            ver_str = str(getattr(op, "version", "17"))
            if cls_name == "Softmax":
                is_legacy = ver_str.isdigit() and int(ver_str) < 13
            else:
                is_legacy = ver_str == "11"
            slot_shapes[o0] = in_shp
            slot_dtypes[o0] = op_dt or slot_dtypes[s0]
            opc = GOP_SOFTMAX if cls_name == "Softmax" else GOP_LOG_SOFTMAX
            if is_legacy and ax < ndim - 1:
                d0 = int(np.prod(in_shp[:ax])) if ax > 0 else 1
                d1 = int(np.prod(in_shp[ax:]))
                flat_in = alloc_extra_slot((d0, d1), slot_dtypes[s0])
                flat_out = alloc_extra_slot((d0, d1), slot_dtypes[o0])
                c_steps.append(_make_step(GOP_NOOP, [s0], [flat_in]))
                view_alias_pairs.append((len(c_steps) - 1, s0, flat_in))
                c_steps.append(_make_step(opc, [flat_in], [flat_out], iparams=[1]))
                c_steps.append(_make_step(GOP_NOOP, [flat_out], [o0]))
                view_alias_pairs.append((len(c_steps) - 1, flat_out, o0))
            else:
                c_steps.append(_make_step(opc, [s0], [o0], iparams=[ax]))
            continue

        if cls_name == "LayerNormalization" and 2 <= len(in_slots) <= 3:
            active_outs = [s for s in out_slots if s >= 0]
            if len(active_outs) != 1 or out_slots[0] < 0:
                return None
            sx, ssc = in_slots[0], in_slots[1]
            sb = in_slots[2] if len(in_slots) >= 3 else -1
            in_shp = slot_shapes[sx]
            ax = op.axis if op.axis >= 0 else op.axis + len(in_shp)
            if ax < 0 or ax >= len(in_shp):
                return None
            norm_sz = int(np.prod(in_shp[ax:]))
            if int(np.prod(slot_shapes[ssc])) < norm_sz or (sb >= 0 and int(np.prod(slot_shapes[sb])) < norm_sz):
                return None
            o0 = out_slots[0]
            slot_shapes[o0] = in_shp
            slot_dtypes[o0] = op_dt or slot_dtypes[sx]
            use_stash = getattr(op, "stash_type", 1) == 1 and slot_dtypes[sx] in {"float16", "bfloat16"}
            opc = GOP_LAYER_NORM_STASH if use_stash else GOP_LAYER_NORM
            c_steps.append(_make_step(opc, [sx, ssc, sb], [o0], iparams=[ax], fparams=[op.epsilon]))
            continue

        if cls_name == "RMSNormalization" and len(in_slots) == 2:
            active_outs = [s for s in out_slots if s >= 0]
            if len(active_outs) != 1 or out_slots[0] < 0:
                return None
            sx, ssc = in_slots
            in_shp = slot_shapes[sx]
            ax = op.axis if op.axis >= 0 else op.axis + len(in_shp)
            if ax < 0 or ax >= len(in_shp):
                return None
            if int(np.prod(slot_shapes[ssc])) < int(np.prod(in_shp[ax:])):
                return None
            o0 = out_slots[0]
            slot_shapes[o0] = in_shp
            slot_dtypes[o0] = op_dt or slot_dtypes[sx]
            c_steps.append(_make_step(GOP_RMS_NORM, [sx, ssc], [o0], iparams=[ax, getattr(op, "stash_type", 1)], fparams=[op.epsilon]))
            continue

        if cls_name in {"FusedAddRMSNorm", "FusedAddLayerNorm"}:
            sa, sb, ssc = in_slots[0], in_slots[1], in_slots[2]
            sbi = in_slots[3] if (cls_name == "FusedAddLayerNorm" and len(in_slots) >= 4) else -1
            if slot_shapes[sa] != slot_shapes[sb]:
                return None
            in_shp = slot_shapes[sa]
            ax = op.axis if op.axis >= 0 else op.axis + len(in_shp)
            if ax < 0 or ax >= len(in_shp):
                return None
            norm_sz = int(np.prod(in_shp[ax:]))
            if int(np.prod(slot_shapes[ssc])) < norm_sz or (sbi >= 0 and int(np.prod(slot_shapes[sbi])) < norm_sz):
                return None
            onorm = out_slots[0]
            osum = out_slots[1] if len(out_slots) >= 2 else -1
            dt = op_dt or slot_dtypes[sa]
            slot_shapes[onorm] = in_shp
            slot_dtypes[onorm] = dt
            if osum >= 0:
                slot_shapes[osum] = in_shp
                slot_dtypes[osum] = dt
            if cls_name == "FusedAddRMSNorm":
                c_steps.append(_make_step(GOP_ADD_RMS_NORM, [sa, sb, ssc], [onorm, osum], iparams=[ax], fparams=[op.epsilon]))
            else:
                c_steps.append(_make_step(GOP_ADD_LAYER_NORM, [sa, sb, ssc, sbi], [onorm, osum], iparams=[ax], fparams=[op.epsilon]))
            continue

        if cls_name == "BatchNormalization" and len(in_slots) >= 5 and not getattr(op, "training_mode", 0):
            active_outs = [s for s in out_slots if s >= 0]
            if len(active_outs) != 1 or out_slots[0] < 0:
                return None
            sx = in_slots[0]
            o0 = out_slots[0]
            slot_shapes[o0] = slot_shapes[sx]
            slot_dtypes[o0] = op_dt or slot_dtypes[sx]
            c_steps.append(_make_step(GOP_BATCH_NORM, in_slots[:5], [o0], fparams=[op.epsilon]))
            continue

        if cls_name in {"GlobalAveragePool", "GlobalMaxPool"} and len(in_slots) == 1 and len(out_slots) == 1:
            if is_cuda and cls_name == "GlobalMaxPool":
                return None
            s0, o0 = in_slots[0], out_slots[0]
            in_shp = slot_shapes[s0]
            if len(in_shp) < 2:
                return None
            slot_shapes[o0] = in_shp[:2] + (1,) * (len(in_shp) - 2)
            slot_dtypes[o0] = op_dt or slot_dtypes[s0]
            opc = GOP_GLOBAL_AVG_POOL if cls_name == "GlobalAveragePool" else GOP_GLOBAL_MAX_POOL
            c_steps.append(_make_step(opc, [s0], [o0]))
            continue

        if cls_name in {"MaxPool", "AveragePool"} and len(in_slots) == 1:
            if is_cuda and cls_name == "AveragePool":
                return None
            active_outs = [s for s in out_slots if s >= 0]
            if len(active_outs) != 1 or out_slots[0] < 0:
                return None
            s0, o0 = in_slots[0], out_slots[0]
            in_shp = slot_shapes[s0]
            if len(in_shp) != 4 or len(op.kernel_shape) != 2:
                return None
            if cls_name == "AveragePool" and any(d != 1 for d in getattr(op, "dilations", [1, 1]) or [1, 1]):
                return None
            try:
                _, pads, strides, dilations = _normalize_pool_params(
                    in_shp, op.kernel_shape, op.pads, op.strides, getattr(op, "dilations", [1, 1]), op.auto_pad
                )
                out_shp = _pool_output_shape(in_shp, op.kernel_shape, pads, strides, dilations, op.ceil_mode, "NOTSET")
            except Exception:
                return None
            slot_shapes[o0] = tuple(int(d) for d in out_shp)
            slot_dtypes[o0] = op_dt or slot_dtypes[s0]
            cip = int(getattr(op, "count_include_pad", 0))
            ip = [pads[0], pads[1], pads[2], pads[3], strides[0], strides[1], dilations[0], dilations[1], op.kernel_shape[0], op.kernel_shape[1], cip]
            opc = GOP_MAX_POOL if cls_name == "MaxPool" else GOP_AVG_POOL
            c_steps.append(_make_step(opc, [s0], [o0], iparams=ip))
            continue

        if cls_name in {"ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin"} and 1 <= len(in_slots) <= 2 and len(out_slots) == 1:
            if is_cuda and cls_name in {"ReduceMax", "ReduceMin"}:
                return None
            s0, o0 = in_slots[0], out_slots[0]
            in_shp = slot_shapes[s0]
            rank = len(in_shp)
            raw_axes = op.axes
            if len(in_slots) == 2 and in_slots[1] >= 0:
                if in_slots[1] not in const_tensors:
                    return None
                raw_axes = const_tensors[in_slots[1]].data.flatten().tolist()
            if raw_axes is None or len(raw_axes) == 0:
                if getattr(op, "noop_with_empty_axes", 0):
                    slot_shapes[o0] = in_shp
                    slot_dtypes[o0] = op_dt or slot_dtypes[s0]
                    c_steps.append(_make_step(GOP_NOOP, [s0], [o0]))
                    continue
                norm_axes = list(range(rank))
            else:
                norm_axes = sorted({int(a) + rank if int(a) < 0 else int(a) for a in raw_axes})
                if any(a < 0 or a >= rank for a in norm_axes):
                    return None
            if len(norm_axes) > 14:
                return None
            if op.keepdims:
                out_shp = tuple(1 if i in norm_axes else in_shp[i] for i in range(rank))
            else:
                out_shp = tuple(in_shp[i] for i in range(rank) if i not in norm_axes)
            slot_shapes[o0] = out_shp
            slot_dtypes[o0] = op_dt or slot_dtypes[s0]
            opc = {
                "ReduceMean": GOP_REDUCE_MEAN,
                "ReduceSum": GOP_REDUCE_SUM,
                "ReduceMax": GOP_REDUCE_MAX,
                "ReduceMin": GOP_REDUCE_MIN,
            }[cls_name]
            c_steps.append(_make_step(opc, [s0], [o0], iparams=[len(norm_axes), int(op.keepdims)] + norm_axes))
            continue

        if cls_name == "Transpose" and len(in_slots) == 1 and len(out_slots) == 1:
            s0, o0 = in_slots[0], out_slots[0]
            in_shp = slot_shapes[s0]
            if len(in_shp) > 16:
                return None
            try:
                perm = op._resolve_perm(len(in_shp))
            except Exception:
                return None
            slot_shapes[o0] = tuple(in_shp[p] for p in perm)
            slot_dtypes[o0] = op_dt or slot_dtypes[s0]
            c_steps.append(_make_step(GOP_TRANSPOSE, [s0], [o0], iparams=perm))
            continue

        if cls_name == "Gather" and len(in_slots) == 2 and len(out_slots) == 1:
            sd, si = in_slots
            o0 = out_slots[0]
            d_shp, i_shp = slot_shapes[sd], slot_shapes[si]
            ax = op.axis if op.axis >= 0 else op.axis + len(d_shp)
            if ax < 0 or ax >= len(d_shp):
                return None
            slot_shapes[o0] = d_shp[:ax] + i_shp + d_shp[ax + 1:]
            slot_dtypes[o0] = op_dt or slot_dtypes[sd]
            c_steps.append(_make_step(GOP_GATHER, [sd, si], [o0], iparams=[ax]))
            continue

        if cls_name == "Concat" and 1 <= len(in_slots) <= 8 and len(out_slots) == 1:
            if any(s < 0 for s in in_slots):
                return None
            dt0 = slot_dtypes[in_slots[0]]
            if any(slot_dtypes[s] != dt0 for s in in_slots):
                return None
            shp0 = slot_shapes[in_slots[0]]
            ndim = len(shp0)
            ax = op.axis if op.axis >= 0 else op.axis + ndim
            if ax < 0 or ax >= ndim:
                return None
            for s in in_slots[1:]:
                sh = slot_shapes[s]
                if len(sh) != ndim or any(sh[i] != shp0[i] for i in range(ndim) if i != ax):
                    return None
            ax_sum = sum(slot_shapes[s][ax] for s in in_slots)
            out_shp = shp0[:ax] + (ax_sum,) + shp0[ax + 1:]
            o0 = out_slots[0]
            slot_shapes[o0] = out_shp
            slot_dtypes[o0] = op_dt or dt0
            c_steps.append(_make_step(GOP_CONCAT, in_slots, [o0], iparams=[ax]))
            continue

        if cls_name == "Slice" and len(in_slots) >= 3 and len(out_slots) == 1:
            s0, o0 = in_slots[0], out_slots[0]
            in_shp = slot_shapes[s0]
            if len(in_shp) > 8 or any(s >= 0 and s not in const_tensors for s in in_slots[1:]):
                return None
            starts_t = const_tensors[in_slots[1]]
            ends_t = const_tensors[in_slots[2]]
            axes_t = const_tensors[in_slots[3]] if len(in_slots) >= 4 and in_slots[3] >= 0 else None
            steps_t = const_tensors[in_slots[4]] if len(in_slots) >= 5 and in_slots[4] >= 0 else None
            try:
                _starts = starts_t.data.flatten().tolist()
                _ends = ends_t.data.flatten().tolist()
                _axes = axes_t.data.flatten().tolist() if axes_t is not None else list(range(len(_starts)))
                _steps = steps_t.data.flatten().tolist() if steps_t is not None else [1] * len(_starts)
                normalized, out_shp = op._resolve_slices(in_shp, _starts, _ends, _axes, _steps)
            except Exception:
                return None
            norm_starts = [item[0] for item in normalized]
            norm_steps = [item[2] for item in normalized]
            slot_shapes[o0] = tuple(int(d) for d in out_shp)
            slot_dtypes[o0] = op_dt or slot_dtypes[s0]
            ip = norm_starts + [0] * (8 - len(norm_starts)) + norm_steps + [1] * (8 - len(norm_steps))
            c_steps.append(_make_step(GOP_SLICE, [s0], [o0], iparams=ip))
            continue

        if cls_name == "Attention" and getattr(op, "_has_attention_ext_c_backend", False):
            sq = in_slots[0]
            sk = in_slots[1] if len(in_slots) >= 2 else -1
            sv = in_slots[2] if len(in_slots) >= 3 else -1
            sm = in_slots[3] if len(in_slots) >= 4 else -1
            spk = in_slots[4] if len(in_slots) >= 5 else -1
            spv = in_slots[5] if len(in_slots) >= 6 else -1
            snp = in_slots[6] if len(in_slots) >= 7 else -1
            if sq < 0 or sk < 0 or sv < 0:
                return None
            try:
                shapes = op._resolve_shapes(
                    slot_shapes[sq],
                    slot_shapes[sk],
                    slot_shapes[sv],
                    slot_shapes[spk] if spk >= 0 else None,
                    slot_shapes[spv] if spv >= 0 else None,
                    slot_shapes[snp] if snp >= 0 else None,
                )
            except Exception:
                return None
            dt = op_dt or slot_dtypes[sq]
            oy = out_slots[0] if len(out_slots) >= 1 else -1
            opk = out_slots[1] if len(out_slots) >= 2 else -1
            opv = out_slots[2] if len(out_slots) >= 3 else -1
            oqk = out_slots[3] if len(out_slots) >= 4 else -1
            if oy < 0:
                return None
            slot_shapes[oy] = tuple(int(d) for d in shapes["output_shape"])
            slot_dtypes[oy] = dt
            if opk >= 0:
                slot_shapes[opk] = tuple(int(d) for d in shapes["present_key_shape"])
                slot_dtypes[opk] = slot_dtypes[sk]
            if opv >= 0:
                slot_shapes[opv] = tuple(int(d) for d in shapes["present_value_shape"])
                slot_dtypes[opv] = slot_dtypes[sv]
            if oqk >= 0:
                slot_shapes[oqk] = tuple(int(d) for d in shapes["qk_shape"])
                slot_dtypes[oqk] = dt
            scale = float(1.0 / np.sqrt(float(shapes["head_size"])) if op.scale is None else op.scale)
            if hasattr(op, "_window_bounds"):
                lw, rw = op._window_bounds()
            else:
                lw = int(-1 if getattr(op, "left_window_size", None) is None else op.left_window_size)
                rw = int(-1 if getattr(op, "right_window_size", None) is None else op.right_window_size)
            sp_code = op._softmax_precision_dtype_code()
            qkm = int(getattr(op, "qk_matmul_output_mode", 0))
            softcap_val = float(0.0 if op.softcap is None else op.softcap)
            c_steps.append(
                _make_step(
                    GOP_ATTENTION_EXT,
                    [sq, sk, sv, sm, spk, spv, snp],
                    [oy, opk, opv, oqk],
                    iparams=[shapes["q_num_heads"], shapes["kv_num_heads"], int(bool(op.is_causal)), sp_code, qkm, lw, rw],
                    fparams=[scale, softcap_val],
                )
            )
            continue

        if cls_name == "Resize" and getattr(op, "_has_resize_ext_c", False) and len(out_slots) == 1:
            sx = in_slots[0]
            s_roi = in_slots[1] if len(in_slots) >= 2 else -1
            s_sc = in_slots[2] if len(in_slots) >= 3 else -1
            s_sz = in_slots[3] if len(in_slots) >= 4 else -1
            if any(s >= 0 and s not in const_tensors for s in (s_roi, s_sc, s_sz)):
                return None
            in_shp = slot_shapes[sx]
            ndim = len(in_shp)
            if (
                ndim == 0
                or ndim > 8
                or (int(op.version) >= 13 and op.coord_mode_str == "tf_half_pixel_for_nn")
                or (op.mode_str == "nearest" and op.antialias)
                or op.mode < 0
                or op.coord_mode < 0
                or (op.mode == 0 and op.nearest_mode < 0)
                or any(d == 0 for d in in_shp)
            ):
                return None
            roi_t = const_tensors[s_roi] if s_roi >= 0 else None
            sc_t = const_tensors[s_sc] if s_sc >= 0 else None
            sz_t = const_tensors[s_sz] if s_sz >= 0 else None
            try:
                out_shp, full_scales, active_axes = op._compute_out_shape_and_scales(in_shp, sc_t, sz_t)
                full_roi_arr = op._normalize_roi(ndim, active_axes, roi_t)
            except Exception:
                return None
            if op.coord_mode == 6 and full_roi_arr is None:
                return None
            o0 = out_slots[0]
            slot_shapes[o0] = tuple(int(d) for d in out_shp)
            slot_dtypes[o0] = op_dt or slot_dtypes[sx]
            scales_list = full_scales.tolist()
            roi_list = full_roi_arr.tolist() if full_roi_arr is not None else ([0.0] * ndim + [1.0] * ndim)
            dp = scales_list + [1.0] * (8 - len(scales_list)) + roi_list[:16] + [0.0] * max(0, 16 - len(roi_list))
            ip = [
                ndim,
                len(active_axes),
                op.coord_mode,
                op.mode,
                max(op.nearest_mode, 0),
                op.exclude_outside,
                op.antialias,
            ] + list(active_axes[:9])
            c_steps.append(
                _make_step(
                    GOP_RESIZE_EXT,
                    [sx],
                    [o0],
                    iparams=ip,
                    fparams=[op.cubic_coeff_a, op.extrapolation_value],
                    dparams=dp,
                )
            )
            continue

        if cls_name == "RotaryEmbedding" and getattr(op, "_has_rotary_embedding_c_backend", False) and len(out_slots) == 1:
            if not (3 <= len(in_slots) <= 4):
                return None
            sx, scos, ssin = in_slots[0], in_slots[1], in_slots[2]
            spos = in_slots[3] if len(in_slots) >= 4 else -1
            if sx < 0 or scos < 0 or ssin < 0:
                return None
            try:
                op._resolve_layout(
                    slot_shapes[sx],
                    slot_shapes[scos],
                    slot_shapes[ssin],
                    slot_shapes[spos] if spos >= 0 else None,
                )
            except Exception:
                return None
            o0 = out_slots[0]
            if o0 < 0:
                return None
            slot_shapes[o0] = slot_shapes[sx]
            slot_dtypes[o0] = op_dt or slot_dtypes[sx]
            c_steps.append(
                _make_step(
                    GOP_ROTARY_EMBEDDING,
                    [sx, scos, ssin, spos],
                    [o0],
                    iparams=[op.num_heads, op.rotary_embedding_dim, op.interleaved],
                )
            )
            continue

        if cls_name == "CausalConvWithState" and getattr(op, "_has_c_backend", False) and 1 <= len(out_slots) <= 2:
            if not (2 <= len(in_slots) <= 4):
                return None
            sx, sw = in_slots[0], in_slots[1]
            sb = in_slots[2] if len(in_slots) >= 3 else -1
            spast = in_slots[3] if len(in_slots) >= 4 else -1
            if sx < 0 or sw < 0:
                return None
            try:
                out_shp, state_shp = op._validate_shapes(
                    slot_shapes[sx],
                    slot_shapes[sw],
                    slot_shapes[sb] if sb >= 0 else None,
                    slot_shapes[spast] if spast >= 0 else None,
                )
            except Exception:
                return None
            oy = out_slots[0]
            opres = out_slots[1] if len(out_slots) >= 2 else -1
            if oy < 0:
                return None
            dt = op_dt or slot_dtypes[sx]
            slot_shapes[oy] = tuple(int(d) for d in out_shp)
            slot_dtypes[oy] = dt
            if opres >= 0:
                slot_shapes[opres] = tuple(int(d) for d in state_shp)
                slot_dtypes[opres] = dt
            c_steps.append(
                _make_step(
                    GOP_CAUSAL_CONV_STATE,
                    [sx, sw, sb, spast],
                    [oy, opres],
                    iparams=[op.activation_code],
                )
            )
            continue

        if cls_name == "LinearAttention" and getattr(op, "_has_c_backend", False) and 1 <= len(out_slots) <= 2:
            if not (3 <= len(in_slots) <= 6):
                return None
            sq, sk, sv = in_slots[0], in_slots[1], in_slots[2]
            spast = in_slots[3] if len(in_slots) >= 4 else -1
            sdec = in_slots[4] if len(in_slots) >= 5 else -1
            sbeta = in_slots[5] if len(in_slots) >= 6 else -1
            if sq < 0 or sk < 0 or sv < 0:
                return None
            try:
                out_shp, state_shp = op._validate_and_shapes(
                    slot_shapes[sq],
                    slot_shapes[sk],
                    slot_shapes[sv],
                    slot_shapes[spast] if spast >= 0 else None,
                    slot_shapes[sdec] if sdec >= 0 else None,
                    slot_shapes[sbeta] if sbeta >= 0 else None,
                )
            except Exception:
                return None
            oy = out_slots[0]
            opres = out_slots[1] if len(out_slots) >= 2 else -1
            if oy < 0:
                return None
            dt = op_dt or slot_dtypes[sq]
            pres_dt = slot_dtypes[spast] if spast >= 0 else (getattr(op, "state_dtype", None) or dt)
            if pres_dt not in DTYPE_MAP:
                return None
            if is_cuda and DTYPE_MAP[pres_dt] not in _CUDA_SUPPORTED_DTYPE_CODES:
                return None
            slot_shapes[oy] = tuple(int(d) for d in out_shp)
            slot_dtypes[oy] = dt
            if opres >= 0:
                slot_shapes[opres] = tuple(int(d) for d in state_shp)
                slot_dtypes[opres] = pres_dt
            c_steps.append(
                _make_step(
                    GOP_LINEAR_ATTENTION,
                    [sq, sk, sv, spast, sdec, sbeta],
                    [oy, opres],
                    iparams=[op.q_num_heads, op.kv_num_heads, op.update_rule_code],
                    fparams=[float(op.scale)],
                )
            )
            continue

        if cls_name == "FlashAttention" and getattr(op, "_has_c_backend", False) and 1 <= len(out_slots) <= 3:
            if not (3 <= len(in_slots) <= 6):
                return None
            sq, sk, sv = in_slots[0], in_slots[1], in_slots[2]
            sbias = in_slots[3] if len(in_slots) >= 4 else -1
            spk = in_slots[4] if len(in_slots) >= 5 else -1
            spv = in_slots[5] if len(in_slots) >= 6 else -1
            if sq < 0 or sk < 0 or sv < 0:
                return None
            try:
                info = op._resolve_shapes(
                    slot_shapes[sq],
                    slot_shapes[sk],
                    slot_shapes[sv],
                    slot_shapes[spk] if spk >= 0 else None,
                    slot_shapes[spv] if spv >= 0 else None,
                )
            except Exception:
                return None
            oy = out_slots[0]
            opk = out_slots[1] if len(out_slots) >= 2 else -1
            opv = out_slots[2] if len(out_slots) >= 3 else -1
            if oy < 0:
                return None
            dt = op_dt or slot_dtypes[sq]
            slot_shapes[oy] = tuple(int(d) for d in info["out_shape"])
            slot_dtypes[oy] = dt
            if opk >= 0:
                slot_shapes[opk] = tuple(int(d) for d in info["present_k_shape"])
                slot_dtypes[opk] = slot_dtypes[sk]
            if opv >= 0:
                slot_shapes[opv] = tuple(int(d) for d in info["present_v_shape"])
                slot_dtypes[opv] = slot_dtypes[sv]
            eff_scale = float(1.0 / np.sqrt(float(info["head_dim"])) if op.scale == 0.0 else op.scale)
            c_steps.append(
                _make_step(
                    GOP_FLASH_ATTENTION,
                    [sq, sk, sv, sbias, spk, spv],
                    [oy, opk, opv],
                    iparams=[info["q_heads"], info["kv_heads"], op.is_causal, op.window_size],
                    fparams=[eff_scale, float(op.softcap)],
                )
            )
            continue

        if cls_name == "MambaSelectiveScan" and getattr(op, "_has_c_backend", False) and 1 <= len(out_slots) <= 2:
            if not (5 <= len(in_slots) <= 9):
                return None
            su, sdt, sa, sb_s, sc_s = in_slots[:5]
            sd_sk = in_slots[5] if len(in_slots) >= 6 else -1
            sz = in_slots[6] if len(in_slots) >= 7 else -1
            sdb = in_slots[7] if len(in_slots) >= 8 else -1
            spast = in_slots[8] if len(in_slots) >= 9 else -1
            if any(s < 0 for s in (su, sdt, sa, sb_s, sc_s)):
                return None
            try:
                out_shp, state_shp, _, _, _, _ = op._resolve_shapes(
                    slot_shapes[su],
                    slot_shapes[sdt],
                    slot_shapes[sa],
                    slot_shapes[sb_s],
                    slot_shapes[sc_s],
                    slot_shapes[spast] if spast >= 0 else None,
                )
            except Exception:
                return None
            oy = out_slots[0]
            opres = out_slots[1] if len(out_slots) >= 2 else -1
            if oy < 0:
                return None
            dt = op_dt or slot_dtypes[su]
            st_dt = slot_dtypes[spast] if spast >= 0 else dt
            slot_shapes[oy] = tuple(int(d) for d in out_shp)
            slot_dtypes[oy] = dt
            if opres >= 0:
                slot_shapes[opres] = tuple(int(d) for d in state_shp)
                slot_dtypes[opres] = st_dt
            c_steps.append(
                _make_step(
                    GOP_MAMBA_SSM,
                    [su, sdt, sa, sb_s, sc_s, sd_sk, sz, sdb, spast],
                    [oy, opres],
                    iparams=[op.delta_softplus, op.channel_last],
                )
            )
            continue

        if cls_name == "MatMulNBits" and getattr(op, "_has_c_backend", False) and len(out_slots) == 1:
            if not (3 <= len(in_slots) <= 6):
                return None
            sa, sbq, ssc = in_slots[0], in_slots[1], in_slots[2]
            szp = in_slots[3] if len(in_slots) >= 4 else -1
            sgidx = in_slots[4] if len(in_slots) >= 5 else -1
            sbias = in_slots[5] if len(in_slots) >= 6 else -1
            if sa < 0 or sbq < 0 or ssc < 0 or sgidx >= 0:
                return None
            if slot_dtypes[sbq] != "uint8":
                return None
            try:
                out_shp = op._resolve_out_shape(slot_shapes[sa])
            except Exception:
                return None
            oy = out_slots[0]
            if oy < 0:
                return None
            slot_shapes[oy] = tuple(int(d) for d in out_shp)
            slot_dtypes[oy] = op_dt or slot_dtypes[sa]
            c_steps.append(
                _make_step(
                    GOP_MATMUL_NBITS,
                    [sa, sbq, ssc, szp, sbias],
                    [oy],
                    iparams=[op.K, op.N, op.block_size, op.bits, int(getattr(op, 'act_quant', 0))],
                )
            )
            continue

        if cls_name == "PagedAttention" and getattr(op, "_has_c_backend", False) and len(out_slots) == 1:
            if not (5 <= len(in_slots) <= 6):
                return None
            sq, skc, svc, sbt, scl = in_slots[:5]
            sal = in_slots[5] if len(in_slots) >= 6 else -1
            if any(s < 0 for s in (sq, skc, svc, sbt, scl)):
                return None
            try:
                info = op._resolve_shapes(
                    slot_shapes[sq],
                    slot_shapes[skc],
                    slot_shapes[svc],
                    slot_shapes[sbt],
                    slot_shapes[scl],
                )
            except Exception:
                return None
            oy = out_slots[0]
            if oy < 0:
                return None
            slot_shapes[oy] = tuple(int(d) for d in info["out_shape"])
            slot_dtypes[oy] = op_dt or slot_dtypes[sq]
            eff_scale = float((1.0 / np.sqrt(float(info["head_dim"]))) if op.scale == 0.0 else op.scale)
            c_steps.append(
                _make_step(
                    GOP_PAGED_ATTENTION,
                    [sq, skc, svc, sbt, scl, sal],
                    [oy],
                    iparams=[info["q_heads"], info["kv_heads"], op.is_causal],
                    fparams=[eff_scale, float(op.softcap)],
                )
            )
            continue

        if cls_name == "MoEGatedFFN" and getattr(op, "_has_c_backend", False) and len(out_slots) == 1:
            if not (4 <= len(in_slots) <= 6):
                return None
            sh, sr, sgu, sdn = in_slots[:4]
            ssgu = in_slots[4] if len(in_slots) >= 5 else -1
            ssdn = in_slots[5] if len(in_slots) >= 6 else -1
            if any(s < 0 for s in (sh, sr, sgu, sdn)):
                return None
            try:
                out_shp = op._validate(slot_shapes[sh], slot_shapes[sr], slot_shapes[sgu], slot_shapes[sdn])
            except Exception:
                return None
            oy = out_slots[0]
            if oy < 0:
                return None
            slot_shapes[oy] = tuple(int(d) for d in out_shp)
            slot_dtypes[oy] = op_dt or slot_dtypes[sh]
            c_steps.append(
                _make_step(
                    GOP_MOE_FFN,
                    [sh, sr, sgu, sdn, ssgu, ssdn],
                    [oy],
                    iparams=[op.top_k, op.renorm, op.scoring_mode],
                    fparams=[float(op.routed_scale)],
                )
            )
            continue

        if cls_name == "GeGLU" and getattr(op, "_has_c_backend", False) and len(in_slots) == 2 and len(out_slots) == 1:
            sg, su = in_slots
            oy = out_slots[0]
            if sg < 0 or su < 0 or oy < 0:
                return None
            try:
                out_shp = _bcast_shapes(slot_shapes[sg], slot_shapes[su])
            except ValueError:
                return None
            slot_shapes[oy] = out_shp
            slot_dtypes[oy] = op_dt or slot_dtypes[sg]
            c_steps.append(_make_step(GOP_GEGLU, [sg, su], [oy], iparams=[op.approximate]))
            continue

        if cls_name == "FusedQKVRoPE" and getattr(op, "_has_c_backend", False) and len(out_slots) == 3:
            if not (3 <= len(in_slots) <= 4):
                return None
            sqkv, scos, ssin = in_slots[:3]
            spos = in_slots[3] if len(in_slots) >= 4 else -1
            oq, ok, ov = out_slots
            if any(s < 0 for s in (sqkv, scos, ssin, oq, ok, ov)):
                return None
            try:
                q_shp, kv_shp, _ = op._resolve_shapes(slot_shapes[sqkv])
            except Exception:
                return None
            dt = op_dt or slot_dtypes[sqkv]
            slot_shapes[oq] = tuple(int(d) for d in q_shp)
            slot_shapes[ok] = tuple(int(d) for d in kv_shp)
            slot_shapes[ov] = tuple(int(d) for d in kv_shp)
            slot_dtypes[oq] = dt
            slot_dtypes[ok] = dt
            slot_dtypes[ov] = dt
            c_steps.append(
                _make_step(
                    GOP_QKV_ROPE_SPLIT,
                    [sqkv, scos, ssin, spos],
                    [oq, ok, ov],
                    iparams=[op.q_num_heads, op.kv_num_heads, op.rotary_embedding_dim, op.interleaved],
                )
            )
            continue

        if cls_name == "LogitsSampler" and getattr(op, "_has_c_backend", False) and len(out_slots) == 1:
            if not (1 <= len(in_slots) <= 3):
                return None
            sl = in_slots[0]
            sh = in_slots[1] if len(in_slots) >= 2 else -1
            sr = in_slots[2] if len(in_slots) >= 3 else -1
            oy = out_slots[0]
            if sl < 0 or oy < 0:
                return None
            try:
                out_shp = op._resolve_out_shape(slot_shapes[sl])
            except Exception:
                return None
            slot_shapes[oy] = tuple(int(d) for d in out_shp)
            slot_dtypes[oy] = op.dtype
            c_steps.append(
                _make_step(
                    GOP_LLM_SAMPLE,
                    [sl, sh, sr],
                    [oy],
                    iparams=[op.top_k],
                    fparams=[op.temperature, op.top_p, op.min_p, op.repetition_penalty],
                    dparams=[op.presence_penalty, op.frequency_penalty],
                )
            )
            continue

        if cls_name == "VisionPatchEmbed" and getattr(op, "_has_c_backend", False) and len(out_slots) == 1:
            if not (2 <= len(in_slots) <= 4):
                return None
            simg, sw = in_slots[0], in_slots[1]
            sb = in_slots[2] if len(in_slots) >= 3 else -1
            spos = in_slots[3] if len(in_slots) >= 4 else -1
            oy = out_slots[0]
            if simg < 0 or sw < 0 or oy < 0:
                return None
            try:
                out_shp = op._resolve_out_shape(slot_shapes[simg], slot_shapes[sw])
            except Exception:
                return None
            slot_shapes[oy] = tuple(int(d) for d in out_shp)
            slot_dtypes[oy] = op_dt or slot_dtypes[simg]
            c_steps.append(
                _make_step(
                    GOP_VISION_PATCH_EMBED,
                    [simg, sw, sb, spos],
                    [oy],
                    iparams=[op.patch_h, op.patch_w, op.normalize_norm],
                )
            )
            continue

        if cls_name == "MultimodalRoPE" and getattr(op, "_has_c_backend", False) and len(out_slots) == 1:
            if not (3 <= len(in_slots) <= 4):
                return None
            sx, scos, ssin = in_slots[:3]
            spos = in_slots[3] if len(in_slots) >= 4 else -1
            oy = out_slots[0]
            if sx < 0 or scos < 0 or ssin < 0 or oy < 0:
                return None
            try:
                out_shp = op._validate(slot_shapes[sx], slot_shapes[scos], slot_shapes[ssin])
            except Exception:
                return None
            slot_shapes[oy] = tuple(int(d) for d in out_shp)
            slot_dtypes[oy] = op_dt or slot_dtypes[sx]
            c_steps.append(
                _make_step(
                    GOP_MULTIMODAL_ROPE,
                    [sx, scos, ssin, spos],
                    [oy],
                    iparams=[op.num_heads, op.sec_t, op.sec_h, op.sec_w, op.interleaved],
                )
            )
            continue

        if cls_name == "VisionTokenMerge" and getattr(op, "_has_c_backend", False) and len(in_slots) == 1 and len(out_slots) == 1:
            st_in, oy = in_slots[0], out_slots[0]
            if st_in < 0 or oy < 0:
                return None
            try:
                out_shp = op._resolve_out_shape(slot_shapes[st_in])
            except Exception:
                return None
            slot_shapes[oy] = tuple(int(d) for d in out_shp)
            slot_dtypes[oy] = op_dt or slot_dtypes[st_in]
            c_steps.append(
                _make_step(
                    GOP_VISION_TOKEN_MERGE,
                    [st_in],
                    [oy],
                    iparams=[op.grid_h, op.grid_w, op.merge_h, op.merge_w, op.mode],
                )
            )
            continue

        if cls_name == "QwenPatchEmbed3D" and getattr(op, "_has_c_backend", False) and len(out_slots) == 1:
            if not (2 <= len(in_slots) <= 4):
                return None
            sf, sw = in_slots[0], in_slots[1]
            sb = in_slots[2] if len(in_slots) >= 3 else -1
            sp = in_slots[3] if len(in_slots) >= 4 else -1
            oy = out_slots[0]
            if sf < 0 or sw < 0 or oy < 0:
                return None
            try:
                out_shp = op._resolve_out_shape(slot_shapes[sf], slot_shapes[sw])
            except Exception:
                return None
            slot_shapes[oy] = tuple(int(d) for d in out_shp)
            slot_dtypes[oy] = op_dt or slot_dtypes[sf]
            c_steps.append(
                _make_step(
                    GOP_QWEN_PATCH_EMBED_3D,
                    [sf, sw, sb, sp],
                    [oy],
                    iparams=[op.temporal_patch_size, op.patch_h, op.patch_w, op.spatial_merge_size, op.base_grid_h],
                )
            )
            continue

        if cls_name == "DARTVisualPrune" and getattr(op, "_has_c_backend", False) and (1 <= len(out_slots) <= 2):
            if len(in_slots) != 1 or in_slots[0] < 0 or out_slots[0] < 0:
                return None
            sv = in_slots[0]
            oy = out_slots[0]
            oi = out_slots[1] if len(out_slots) >= 2 else -1
            in_shp = slot_shapes[sv]
            if len(in_shp) != 3:
                return None
            k_keep = op._resolve_k(int(in_shp[1]))
            slot_shapes[oy] = (int(in_shp[0]), k_keep, int(in_shp[2]))
            slot_dtypes[oy] = op_dt or slot_dtypes[sv]
            if oi >= 0:
                slot_shapes[oi] = (int(in_shp[0]), k_keep)
                slot_dtypes[oi] = "int64"
            c_steps.append(
                _make_step(
                    GOP_DART_VISUAL_PRUNE,
                    [sv],
                    [oy, oi] if oi >= 0 else [oy],
                    iparams=[op.keep_tokens, op.num_pivots],
                    fparams=[op.keep_ratio],
                )
            )
            continue

        if cls_name == "DinoV3PatchEmbed" and getattr(op, "_has_c_backend", False) and len(out_slots) == 1:
            if not (2 <= len(in_slots) <= 6):
                return None
            si = in_slots[0]
            sw = in_slots[1]
            sb = in_slots[2] if len(in_slots) >= 3 else -1
            sc = in_slots[3] if len(in_slots) >= 4 else -1
            sr = in_slots[4] if len(in_slots) >= 5 else -1
            sp = in_slots[5] if len(in_slots) >= 6 else -1
            oy = out_slots[0]
            if si < 0 or sw < 0 or oy < 0:
                return None
            try:
                out_shp = op._resolve_out_shape(slot_shapes[si], slot_shapes[sw], sc >= 0, sr >= 0)
            except Exception:
                return None
            slot_shapes[oy] = tuple(int(d) for d in out_shp)
            slot_dtypes[oy] = op_dt or slot_dtypes[si]
            c_steps.append(
                _make_step(
                    GOP_DINOV3_PATCH_EMBED,
                    [si, sw, sb, sc, sr, sp],
                    [oy],
                    iparams=[op.patch_h, op.patch_w, op.num_registers if sr >= 0 else 0, op.base_grid_h],
                )
            )
            continue

        if cls_name == "DinoV3AxialRoPE" and getattr(op, "_has_c_backend", False) and len(out_slots) == 1:
            if not (2 <= len(in_slots) <= 3):
                return None
            sx, sfq = in_slots[0], in_slots[1]
            sref = in_slots[2] if len(in_slots) >= 3 else -1
            oy = out_slots[0]
            if sx < 0 or sfq < 0 or oy < 0:
                return None
            slot_shapes[oy] = tuple(int(d) for d in slot_shapes[sx])
            slot_dtypes[oy] = op_dt or slot_dtypes[sx]
            c_steps.append(
                _make_step(
                    GOP_DINOV3_AXIAL_ROPE,
                    [sx, sfq, sref],
                    [oy],
                    iparams=[op.num_heads, op.prefix_len, op.patch_h, op.patch_w, op.coord_mode, op.interleaved],
                )
            )
            continue

        if cls_name == "GatedDeltaNet" and getattr(op, "_has_c_backend", False) and 1 <= len(out_slots) <= 3:
            if not (9 <= len(in_slots) <= 11):
                return None
            sqkv, sz, sbg, sag, scw, scb, sal, sdtb, snw = in_slots[:9]
            spconv = in_slots[9] if len(in_slots) >= 10 else -1
            spssm = in_slots[10] if len(in_slots) >= 11 else -1
            if any(s < 0 for s in (sqkv, sz, sbg, sag, scw, sal, snw)):
                return None
            try:
                out_shp, conv_st_shp, ssm_st_shp = op._resolve_shapes(
                    slot_shapes[sqkv],
                    slot_shapes[sz],
                    slot_shapes[sbg],
                    slot_shapes[sag],
                    slot_shapes[scw],
                    slot_shapes[sal],
                    slot_shapes[snw],
                    slot_shapes[spconv] if spconv >= 0 else None,
                    slot_shapes[spssm] if spssm >= 0 else None,
                )
            except Exception:
                return None
            oy = out_slots[0]
            onc = out_slots[1] if len(out_slots) >= 2 else -1
            ons = out_slots[2] if len(out_slots) >= 3 else -1
            if oy < 0:
                return None
            dt = op_dt or slot_dtypes[sqkv]
            conv_dt = slot_dtypes[spconv] if spconv >= 0 else dt
            ssm_dt = slot_dtypes[spssm] if spssm >= 0 else "float32"
            slot_shapes[oy] = tuple(int(d) for d in out_shp)
            slot_dtypes[oy] = dt
            if onc >= 0:
                slot_shapes[onc] = tuple(int(d) for d in conv_st_shp)
                slot_dtypes[onc] = conv_dt
            if ons >= 0:
                slot_shapes[ons] = tuple(int(d) for d in ssm_st_shp)
                slot_dtypes[ons] = ssm_dt
            c_steps.append(
                _make_step(
                    GOP_GATED_DELTANET,
                    [sqkv, sz, sbg, sag, scw, scb, sal, sdtb, snw, spconv, spssm],
                    [oy, onc, ons],
                    iparams=[op.num_k_heads, op.num_v_heads, op.head_k_dim, op.head_v_dim, op.conv_kernel, int(getattr(op, 'chunk_size', 64)), int(getattr(op, 'tc_mode_code', 0))],
                    fparams=[float(op.rms_eps)],
                )
            )
            continue

        if cls_name == "Sam2DecodeMasks" and getattr(op, "_has_c_backend", False) and len(out_slots) == 1:
            if not (3 <= len(in_slots) <= 4):
                return None
            simg, shyp, sw = in_slots[0], in_slots[1], in_slots[2]
            sb = in_slots[3] if len(in_slots) >= 4 else -1
            oy = out_slots[0]
            if simg < 0 or shyp < 0 or sw < 0 or oy < 0:
                return None
            try:
                out_shp = op._resolve_out_shape(slot_shapes[simg], slot_shapes[shyp])
            except Exception:
                return None
            slot_shapes[oy] = tuple(int(d) for d in out_shp)
            slot_dtypes[oy] = op_dt or slot_dtypes[simg]
            c_steps.append(
                _make_step(
                    GOP_SAM2_DECODE_MASKS,
                    [simg, shyp, sw, sb],
                    [oy],
                    iparams=[op.grid_h, op.grid_w, op.scale_factor, op.act_gelu],
                )
            )
            continue

        if cls_name == "QuantizedKVAttention" and getattr(op, "_has_c_backend", False) and len(out_slots) == 1:
            if not (5 <= len(in_slots) <= 6):
                return None
            sq, skq, svq, sks, svs = in_slots[:5]
            sb = in_slots[5] if len(in_slots) >= 6 else -1
            oy = out_slots[0]
            if any(s < 0 for s in (sq, skq, svq, sks, svs)) or oy < 0:
                return None
            try:
                info = op._resolve_shapes(slot_shapes[sq], slot_shapes[skq], slot_shapes[svq])
            except Exception:
                return None
            slot_shapes[oy] = tuple(int(d) for d in info["out_shape"])
            slot_dtypes[oy] = op_dt or slot_dtypes[sq]
            eff_scale = float((1.0 / np.sqrt(float(info["head_dim"]))) if op.scale == 0.0 else op.scale)
            c_steps.append(
                _make_step(
                    GOP_QUANT_KV_ATTENTION,
                    [sq, skq, svq, sks, svs, sb],
                    [oy],
                    iparams=[info["q_heads"], info["kv_heads"], op.is_causal, op.window_size],
                    fparams=[eff_scale, float(op.softcap)],
                )
            )
            continue

        if cls_name == "LogMelFilterbank" and getattr(op, "_has_c_backend", False) and len(in_slots) == 3 and len(out_slots) == 1:
            swav, swin, smel = in_slots
            oy = out_slots[0]
            if any(s < 0 for s in (swav, swin, smel)) or oy < 0:
                return None
            try:
                out_shp = op._resolve_out_shape(slot_shapes[swav], slot_shapes[swin], slot_shapes[smel])
            except Exception:
                return None
            slot_shapes[oy] = tuple(int(d) for d in out_shp)
            slot_dtypes[oy] = op_dt or slot_dtypes[swav]
            c_steps.append(
                _make_step(
                    GOP_LOG_MEL_FILTERBANK,
                    [swav, swin, smel],
                    [oy],
                    iparams=[op.n_fft, op.hop_length, op.center_pad],
                    fparams=[float(op.log_floor)],
                )
            )
            continue


        if cls_name == "TiedEmbeddingGather" and getattr(op, "_has_c_backend", False) and len(out_slots) == 1:
            if len(in_slots) == 2 and op.bits == 16:
                sw, ssc, szp, sidx = in_slots[0], -1, -1, in_slots[1]
            elif len(in_slots) >= 4:
                sw, ssc, szp, sidx = in_slots[0], in_slots[1], in_slots[2], in_slots[3]
            else:
                return None
            oy = out_slots[0]
            if sw < 0 or sidx < 0 or oy < 0:
                return None
            slot_shapes[oy] = tuple(int(d) for d in slot_shapes[sidx]) + (int(op.K),)
            slot_dtypes[oy] = op_dt or "float32"
            c_steps.append(
                _make_step(
                    GOP_GATHER_BLOCK_QUANT,
                    [sw, ssc, szp, sidx],
                    [oy],
                    iparams=[op.K, op.block_size, op.bits],
                )
            )
            continue

        if cls_name == "MatMulTransB" and getattr(op, "_has_c_backend", False) and 2 <= len(in_slots) <= 3 and len(out_slots) == 1:
            sa, sb = in_slots[0], in_slots[1]
            sbias = in_slots[2] if len(in_slots) == 3 else -1
            oy = out_slots[0]
            if sa < 0 or sb < 0 or oy < 0:
                return None
            try:
                out_shp = op._resolve_out_shape(slot_shapes[sa], slot_shapes[sb])
            except Exception:
                return None
            slot_shapes[oy] = tuple(int(d) for d in out_shp)
            slot_dtypes[oy] = op_dt or slot_dtypes[sa]
            c_steps.append(_make_step(GOP_MATMUL_TRANSB, [sa, sb, sbias], [oy]))
            continue

        if cls_name == "FlashAttentionKVQuant" and getattr(op, "_has_c_backend", False) and len(in_slots) >= 3 and len(out_slots) == 5:
            sq, sk, sv = in_slots[:3]
            sb = in_slots[3] if len(in_slots) >= 4 else -1
            spk = in_slots[4] if len(in_slots) >= 5 else -1
            spv = in_slots[5] if len(in_slots) >= 6 else -1
            spks = in_slots[6] if len(in_slots) >= 7 else -1
            spvs = in_slots[7] if len(in_slots) >= 8 else -1
            oy, onk, onv, onks, onvs = out_slots[:5]
            if any(s < 0 for s in (sq, sk, sv, oy, onk, onv, onks, onvs)):
                return None
            pk_shp = slot_shapes[spk] if spk >= 0 else None
            info = op._resolve_shapes(slot_shapes[sq], slot_shapes[sk], slot_shapes[sv], pk_shp)
            slot_shapes[oy] = info["out_shape"]
            slot_dtypes[oy] = op_dt or slot_dtypes[sq]
            slot_shapes[onk] = info["pres_k_shape"]
            slot_dtypes[onk] = "int8"
            slot_shapes[onv] = info["pres_v_shape"]
            slot_dtypes[onv] = "int8"
            slot_shapes[onks] = info["pres_s_shape"]
            slot_dtypes[onks] = "float32"
            slot_shapes[onvs] = info["pres_s_shape"]
            slot_dtypes[onvs] = "float32"
            eff_scale = float((1.0 / np.sqrt(float(info["head_dim"]))) if op.scale == 0.0 else op.scale)
            c_steps.append(
                _make_step(
                    GOP_FLASH_ATTN_KV_QUANT,
                    [sq, sk, sv, sb, spk, spv, spks, spvs],
                    [oy, onk, onv, onks, onvs],
                    iparams=[info["q_heads"], info["kv_heads"], op.is_causal, op.window_size],
                    fparams=[eff_scale, float(op.softcap)],
                )
            )
            continue

        if cls_name == "NSABlockSparseAttention" and getattr(op, "_has_c_backend", False) and 1 <= len(out_slots) <= 3:
            if not (3 <= len(in_slots) <= 7):
                return None
            sq, sk, sv = in_slots[:3]
            sgate = in_slots[3] if len(in_slots) >= 4 else -1
            spk = in_slots[4] if len(in_slots) >= 5 else -1
            spv = in_slots[5] if len(in_slots) >= 6 else -1
            sbg = in_slots[6] if len(in_slots) >= 7 else -1
            if sq < 0 or sk < 0 or sv < 0:
                return None
            try:
                info = op._resolve_shapes(
                    slot_shapes[sq],
                    slot_shapes[sk],
                    slot_shapes[sv],
                    slot_shapes[spk] if spk >= 0 else None,
                    slot_shapes[spv] if spv >= 0 else None,
                )
            except Exception:
                return None
            oy = out_slots[0]
            opk = out_slots[1] if len(out_slots) >= 2 else -1
            opv = out_slots[2] if len(out_slots) >= 3 else -1
            if oy < 0:
                return None
            dt = op_dt or slot_dtypes[sq]
            slot_shapes[oy] = tuple(int(d) for d in info["out_shape"])
            slot_dtypes[oy] = dt
            if opk >= 0:
                slot_shapes[opk] = tuple(int(d) for d in info["present_k_shape"])
                slot_dtypes[opk] = slot_dtypes[sk]
            if opv >= 0:
                slot_shapes[opv] = tuple(int(d) for d in info["present_v_shape"])
                slot_dtypes[opv] = slot_dtypes[sv]
            eff_scale = float(1.0 / np.sqrt(float(info["head_dim"])) if op.scale == 0.0 else op.scale)
            c_steps.append(
                _make_step(
                    GOP_NSA_BLOCK_SPARSE_ATTN,
                    [sq, sk, sv, sgate, spk, spv, sbg],
                    [oy, opk, opv],
                    iparams=[
                        info["q_heads"],
                        info["kv_heads"],
                        op.is_causal,
                        op.local_window_tokens,
                        0,
                        op.block_size,
                        op.top_k_blocks,
                        op.init_blocks,
                        op.gate_mode_code,
                        op.tc_mode_code,
                    ],
                    fparams=[eff_scale, float(op.softcap), float(op.cmp_weight)],
                )
            )
            continue

        if cls_name == "PagedNSAAttention" and getattr(op, "_has_c_backend", False) and len(out_slots) == 1:
            if not (5 <= len(in_slots) <= 9):
                return None
            sq, skc, svc, sbt, scl = in_slots[:5]
            sksum = in_slots[5] if len(in_slots) >= 6 else -1
            svsum = in_slots[6] if len(in_slots) >= 7 else -1
            sgate = in_slots[7] if len(in_slots) >= 8 else -1
            sbg = in_slots[8] if len(in_slots) >= 9 else -1
            if any(s < 0 for s in (sq, skc, svc, sbt, scl)):
                return None
            try:
                info = op._resolve_shapes(
                    slot_shapes[sq],
                    slot_shapes[skc],
                    slot_shapes[svc],
                    slot_shapes[sbt],
                    slot_shapes[scl],
                )
            except Exception:
                return None
            oy = out_slots[0]
            if oy < 0:
                return None
            slot_shapes[oy] = tuple(int(d) for d in info["out_shape"])
            slot_dtypes[oy] = op_dt or slot_dtypes[sq]
            eff_scale = float((1.0 / np.sqrt(float(info["head_dim"]))) if op.scale == 0.0 else op.scale)
            c_steps.append(
                _make_step(
                    GOP_PAGED_NSA_ATTN,
                    [sq, skc, svc, sbt, scl, sksum, svsum, sgate, sbg],
                    [oy],
                    iparams=[
                        info["q_heads"],
                        info["kv_heads"],
                        op.is_causal,
                        op.local_window_tokens,
                        op.top_k_blocks,
                        op.init_blocks,
                        op.gate_mode_code,
                        op.tc_mode_code,
                    ],
                    fparams=[eff_scale, float(op.softcap), float(op.cmp_weight)],
                )
            )
            continue

        if cls_name == "PagedNSAKVInt4Attention" and len(in_slots) >= 7:
            sq, skc, svc, sks, svs, sbt, scl = (
                in_slots[0], in_slots[1], in_slots[2], in_slots[3], in_slots[4], in_slots[5], in_slots[6],
            )
            sksum = in_slots[7] if len(in_slots) > 7 else -1
            svsum = in_slots[8] if len(in_slots) > 8 else -1
            sgate = in_slots[9] if len(in_slots) > 9 else -1
            sbg = in_slots[10] if len(in_slots) > 10 else -1
            if min(sq, skc, svc, sks, svs, sbt, scl) < 0:
                return None
            if slot_dtypes[sq] not in {"float32", "float16", "bfloat16"}:
                return None
            if slot_dtypes[skc] != "uint8" or slot_dtypes[svc] != "uint8":
                return None
            if slot_dtypes[sks] not in {"float16", "float32"} or slot_dtypes[svs] not in {"float16", "float32"}:
                return None
            if slot_dtypes[sbt] not in {"int32", "int64"} or slot_dtypes[scl] not in {"int32", "int64"}:
                return None
            try:
                info = op._resolve_shapes(
                    slot_shapes[sq],
                    slot_shapes[skc],
                    slot_shapes[svc],
                    slot_shapes[sks],
                    slot_shapes[svs],
                    slot_shapes[sbt],
                    slot_shapes[scl],
                )
            except Exception:
                return None
            oy = out_slots[0]
            if oy < 0:
                return None
            slot_shapes[oy] = tuple(int(d) for d in info["out_shape"])
            slot_dtypes[oy] = op_dt or slot_dtypes[sq]
            eff_scale = float((1.0 / np.sqrt(float(info["head_dim"]))) if op.scale == 0.0 else op.scale)
            c_steps.append(
                _make_step(
                    GOP_PAGED_NSA_KV_INT4,
                    [sq, skc, svc, sks, svs, sbt, scl, sksum, svsum, sgate, sbg],
                    [oy],
                    iparams=[
                        info["q_heads"],
                        info["kv_heads"],
                        op.is_causal,
                        op.local_window_tokens,
                        op.top_k_blocks,
                        op.init_blocks,
                        op.gate_mode_code,
                        op.tc_mode_code,
                        op.use_hadamard,
                        info["v_dim"],
                    ],
                    fparams=[eff_scale, float(op.softcap), float(op.cmp_weight)],
                )
            )
            continue

        if cls_name == "VisionLinearTC" and getattr(op, "_has_c_backend", False) and 2 <= len(in_slots) <= 5 and len(out_slots) == 1:
            sx, sw = in_slots[0], in_slots[1]
            ssc = in_slots[2] if len(in_slots) >= 3 else -1
            spre = in_slots[3] if len(in_slots) >= 4 else -1
            sbias = in_slots[4] if len(in_slots) >= 5 else -1
            oy = out_slots[0]
            if sx < 0 or sw < 0 or oy < 0:
                return None
            if slot_dtypes[sx] not in {"float32", "float16", "bfloat16"}:
                return None
            if slot_dtypes[sw] == "uint8":
                if ssc < 0 or slot_dtypes[ssc] not in {"float16", "float32"}:
                    return None
            elif slot_dtypes[sw] not in {"float32", "float16", "bfloat16"}:
                return None
            try:
                out_shp = op._resolve_out_shape(slot_shapes[sx])
            except Exception:
                return None
            slot_shapes[oy] = tuple(int(d) for d in out_shp)
            slot_dtypes[oy] = op_dt or slot_dtypes[sx]
            c_steps.append(
                _make_step(
                    GOP_VISION_LINEAR_TC,
                    [sx, sw, ssc, spre, sbias],
                    [oy],
                    iparams=[
                        int(op.in_features),
                        int(op.out_features),
                        int(op.group_size),
                        int(op.hadamard_block),
                        int(op.act_mode_code),
                        int(op.tc_mode_code),
                    ],
                )
            )
            continue

        if cls_name == "TRTCompiledEngineOp" and getattr(op, "_has_c_backend", False) and len(in_slots) >= 2:
            if len(in_slots) > 12 or len(out_slots) > 8 or any(s < 0 for s in in_slots) or any(s < 0 for s in out_slots):
                return None
            specs = op._infer_runtime_out_specs([slot_shapes[s] for s in in_slots[1:]])
            if len(specs) != len(out_slots):
                return None
            for os_idx, (shp, dt) in zip(out_slots, specs):
                slot_shapes[os_idx] = tuple(int(d) for d in shp)
                slot_dtypes[os_idx] = dt
            c_steps.append(
                _make_step(
                    GOP_TRT_ENGINE,
                    list(in_slots),
                    list(out_slots),
                    iparams=[int(op.propagate_seq_dim)],
                )
            )
            continue

        return None

    for o_s in output_slots:
        if slot_shapes[o_s] is None or slot_dtypes[o_s] is None:
            return None

    total_slots = len(slot_shapes)
    input_slot_set = set(input_slots)
    const_slot_set = set(const_arrays.keys())

    birth = [-1] * total_slots
    death = [-1] * total_slots
    for st_i, st in enumerate(c_steps):
        for k in range(st.num_outputs):
            o = st.outputs[k]
            if o >= 0 and birth[o] < 0:
                birth[o] = st_i
                if death[o] < st_i:
                    death[o] = st_i
        for k in range(st.num_inputs):
            inp = st.inputs[k]
            if inp >= 0 and death[inp] < st_i:
                death[inp] = st_i

    alias_parent = {}
    for step_idx, src_s, dst_s in view_alias_pairs:
        root_s = alias_parent.get(src_s, src_s)
        if (
            root_s not in input_slot_set
            and root_s not in const_slot_set
            and root_s not in output_slot_set
            and dst_s not in output_slot_set
            and dst_s not in input_slot_set
            and dst_s not in const_slot_set
            and death[src_s] == step_idx
        ):
            alias_parent[dst_s] = root_s
            if death[dst_s] > death[root_s]:
                death[root_s] = death[dst_s]

    unpooled_bytes = 0
    num_intermediate = 0
    slot_nbytes = [0] * total_slots
    intermediate_slots = []
    for s in range(total_slots):
        if s in input_slot_set or s in const_slot_set or s in output_slot_set or slot_shapes[s] is None:
            continue
        nb = _elem_nbytes(slot_shapes[s], slot_dtypes[s])
        slot_nbytes[s] = nb
        unpooled_bytes += nb
        num_intermediate += 1
        if s not in alias_parent and birth[s] >= 0:
            intermediate_slots.append(s)

    for dst_s, root_s in alias_parent.items():
        if slot_nbytes[dst_s] > slot_nbytes[root_s]:
            slot_nbytes[root_s] = slot_nbytes[dst_s]

    intermediate_slots.sort(key=lambda s: (birth[s], -slot_nbytes[s]))
    pool_caps = []
    pool_busy_until = []
    slot_to_arena_id = {}

    for s in intermediate_slots:
        b_step = birth[s]
        d_step = max(b_step, death[s])
        req = max(16, slot_nbytes[s])
        best_id = -1
        best_fit_delta = None
        largest_free_id = -1
        largest_free_cap = -1
        for aid, (cap, busy) in enumerate(zip(pool_caps, pool_busy_until)):
            if busy < b_step:
                if cap >= req:
                    delta = cap - req
                    if best_fit_delta is None or delta < best_fit_delta:
                        best_fit_delta = delta
                        best_id = aid
                if cap > largest_free_cap:
                    largest_free_cap = cap
                    largest_free_id = aid
        if best_id >= 0:
            aid = best_id
            pool_busy_until[aid] = d_step
        elif largest_free_id >= 0:
            aid = largest_free_id
            pool_caps[aid] = req
            pool_busy_until[aid] = d_step
        else:
            aid = len(pool_caps)
            pool_caps.append(req)
            pool_busy_until.append(d_step)
        slot_to_arena_id[s] = aid

    for dst_s, root_s in alias_parent.items():
        if root_s in slot_to_arena_id:
            slot_to_arena_id[dst_s] = slot_to_arena_id[root_s]

    arena_buffers = [np.empty((cap,), dtype=np.uint8) for cap in pool_caps]
    arena_pooled_bytes = int(sum(pool_caps)) if num_intermediate > 0 else 0
    if is_cuda:
        for arr in const_arrays.values():
            pin_tensor_to_cuda(arr)

    num_steps = len(c_steps)
    steps_arr = (CGraphExecStep * max(1, num_steps))(*c_steps) if num_steps > 0 else (CGraphExecStep * 1)()
    saved_bytes = max(0, unpooled_bytes - arena_pooled_bytes)
    reuse_ratio = (float(unpooled_bytes) / float(arena_pooled_bytes)) if arena_pooled_bytes > 0 else 1.0
    stats = {
        "c_vm_active": True,
        "ffi_calls_per_forward": 1,
        "num_c_vm_steps": num_steps,
        "num_intermediate_tensors": num_intermediate,
        "num_arena_buffers": len(arena_buffers),
        "num_zero_copy_views": len(alias_parent),
        "unpooled_intermediate_bytes": int(unpooled_bytes),
        "arena_pooled_bytes": int(arena_pooled_bytes),
        "memory_saved_bytes": int(saved_bytes),
        "memory_reuse_ratio": round(reuse_ratio, 4),
    }

    return CGraphArenaPlan(
        num_slots=total_slots,
        steps_arr=steps_arr,
        num_steps=num_steps,
        input_slots=input_slots,
        output_slots=output_slots,
        slot_shapes=slot_shapes,
        slot_dtypes=slot_dtypes,
        const_arrays=const_arrays,
        arena_buffers=arena_buffers,
        slot_to_arena_id=slot_to_arena_id,
        stats=stats,
    )
