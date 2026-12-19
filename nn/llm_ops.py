import ctypes
import numpy as np

import nn
from nn import CTensor, DTYPE_MAP, DTYPE_TO_NUMPY, Ops, Tensor, Tensor_, onnx_dtype_mapping
from nn.custom_ops import _extract_node_attributes


def _infer_out_dtype(node, ctx, default="float32") -> str:
    for out_na in node.output:
        if out_na and out_na in ctx.dtype_map:
            return onnx_dtype_mapping.get(ctx.dtype_map[out_na], default)
    for in_na in node.input:
        if in_na and in_na in ctx.dtype_map:
            dt = onnx_dtype_mapping.get(ctx.dtype_map[in_na], default)
            if dt in {"float16", "bfloat16", "float32", "float64"}:
                return dt
    return default


class MatMulNBits(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        K: int,
        N: int,
        block_size: int = 32,
        bits: int = 4,
        accuracy_level: int = 0,
        act_quant: int = 0,
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.K = int(K)
        self.N = int(N)
        self.block_size = int(block_size)
        self.bits = int(bits)
        self.accuracy_level = int(accuracy_level)
        self.act_quant = 1 if (int(act_quant) == 1 or int(accuracy_level) == 4) else 0
        self.dtype = dtype
        self.version = str(version)
        if self.K <= 0 or self.N <= 0 or self.block_size <= 0 or self.bits not in (4, 8):
            raise ValueError(f"Invalid MatMulNBits params K={K}, N={N}, block_size={block_size}, bits={bits}")
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "matmul_nbits_forward"):
            self.lib.matmul_nbits_forward.argtypes = [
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
            ]
            self._has_c_backend = True
        self._has_int8_c_backend = False
        if self.lib and hasattr(self.lib, "matmul_nbits_int8_forward"):
            self.lib.matmul_nbits_int8_forward.argtypes = self.lib.matmul_nbits_forward.argtypes
            self._has_int8_c_backend = True

    def _resolve_out_shape(self, a_shape):
        if len(a_shape) < 1 or int(a_shape[-1]) != self.K:
            raise ValueError(f"MatMulNBits input last dim must be K={self.K}, got {a_shape}")
        return tuple(int(d) for d in a_shape[:-1]) + (self.N,)

    def forward(self, A: Tensor, B: Tensor, scales: Tensor, zero_points: Tensor = None, g_idx: Tensor = None, bias: Tensor = None):
        _ = g_idx
        out_shape = self._resolve_out_shape(A.size)
        out_dt = self.dtype or A.dtype
        if (
            self._has_c_backend
            and B.dtype == "uint8"
            and A.dtype in DTYPE_MAP
            and scales.dtype in DTYPE_MAP
            and out_dt in DTYPE_MAP
            and (zero_points is None or zero_points.dtype in DTYPE_MAP)
            and (bias is None or bias.dtype in DTYPE_MAP)
        ):
            ac = self._borrow_ctensor(A.data, A.dtype)
            bc = self._borrow_ctensor(B.data, B.dtype)
            sc = self._borrow_ctensor(scales.data, scales.dtype)
            zpc = self._borrow_ctensor(zero_points.data, zero_points.dtype) if zero_points is not None else ctypes.POINTER(CTensor)()
            bic = self._borrow_ctensor(bias.data, bias.dtype) if bias is not None else ctypes.POINTER(CTensor)()
            y_arr, yc = self._alloc_output_ctensor(out_shape, out_dt)
            target_fn = (
                self.lib.matmul_nbits_int8_forward
                if (self.act_quant == 1 and self._has_int8_c_backend)
                else self.lib.matmul_nbits_forward
            )
            target_fn(
                ac,
                bc,
                sc,
                zpc,
                bic,
                yc,
                ctypes.c_int(self.K),
                ctypes.c_int(self.N),
                ctypes.c_int(self.block_size),
                ctypes.c_int(self.bits),
            )
            return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_arr), "parameters": None}

        from nn.llm_tools import dequantize_weights_nbits

        w_deq = dequantize_weights_nbits(
            B.data,
            nn.storage_to_onnx_array(scales.data, scales.dtype),
            None if zero_points is None else nn.storage_to_onnx_array(zero_points.data, zero_points.dtype),
            K=self.K,
            N=self.N,
            block_size=self.block_size,
            bits=self.bits,
        )
        a_arr = np.asarray(nn.storage_to_onnx_array(A.data, A.dtype), dtype=np.float64)
        res = a_arr @ w_deq.astype(np.float64)
        if bias is not None:
            res = res + np.asarray(nn.storage_to_onnx_array(bias.data, bias.dtype), dtype=np.float64)
        np_dt = DTYPE_TO_NUMPY.get(out_dt, np.float32)
        y_st = nn.normalize_onnx_array_to_storage(res.astype(np_dt), out_dt)
        return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_st), "parameters": None}

    def forward_(self, A: Tensor_, B: Tensor_, scales: Tensor_, zero_points: Tensor_ = None, g_idx: Tensor_ = None, bias: Tensor_ = None):
        _ = (B, scales, zero_points, g_idx, bias)
        out_shape = self._resolve_out_shape(A.size)
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype or A.dtype), "parameters": None}


class PagedAttention(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        q_num_heads: int = 0,
        kv_num_heads: int = 0,
        scale: float = 0.0,
        is_causal: int = 1,
        softcap: float = 0.0,
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.q_num_heads = int(q_num_heads or 0)
        self.kv_num_heads = int(kv_num_heads or 0)
        self.scale = 0.0 if scale is None else float(scale)
        self.is_causal = int(bool(is_causal))
        self.softcap = 0.0 if softcap is None else float(softcap)
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "paged_attention_forward"):
            self.lib.paged_attention_forward.argtypes = [
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_int,
                ctypes.c_float,
            ]
            self._has_c_backend = True

    def _resolve_shapes(self, q_shape, kc_shape, vc_shape, bt_shape, cl_shape):
        if len(q_shape) not in (3, 4) or len(kc_shape) != 4 or len(vc_shape) != 4:
            raise ValueError("PagedAttention expects rank-3/4 Q and rank-4 key_cache/value_cache")
        if len(bt_shape) != 2 or len(cl_shape) != 1:
            raise ValueError("PagedAttention expects rank-2 block_tables and rank-1 context_lens")
        b = int(q_shape[0])
        kvh = int(kc_shape[1])
        hd = int(kc_shape[3])
        vd = int(vc_shape[3])
        if int(bt_shape[0]) != b or int(cl_shape[0]) != b:
            raise ValueError("PagedAttention batch mismatch across Q, block_tables, context_lens")
        if len(q_shape) == 4:
            qh = int(q_shape[1])
            sq = int(q_shape[2])
            if int(q_shape[3]) != hd:
                raise ValueError("PagedAttention 4D Q head_dim mismatch with key_cache")
            out_shape = (b, qh, sq, vd)
        else:
            sq = int(q_shape[1])
            qh = self.q_num_heads if self.q_num_heads > 0 else (int(q_shape[2]) // hd)
            if qh <= 0 or int(q_shape[2]) != qh * hd:
                raise ValueError("PagedAttention 3D Q hidden size mismatch")
            out_shape = (b, sq, qh * vd)
        if self.kv_num_heads > 0 and self.kv_num_heads != kvh:
            raise ValueError("PagedAttention kv_num_heads mismatch with key_cache")
        if qh <= 0 or kvh <= 0 or qh % kvh != 0:
            raise ValueError("PagedAttention q_heads must be divisible by kv_heads")
        return {
            "rank": len(q_shape),
            "batch": b,
            "q_heads": qh,
            "kv_heads": kvh,
            "q_seq": sq,
            "head_dim": hd,
            "v_dim": vd,
            "block_size": int(kc_shape[2]),
            "out_shape": out_shape,
        }

    def forward(
        self,
        Q: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        block_tables: Tensor,
        context_lens: Tensor,
        alibi_slopes: Tensor = None,
    ):
        info = self._resolve_shapes(Q.size, key_cache.size, value_cache.size, block_tables.size, context_lens.size)
        out_dt = self.dtype or Q.dtype
        eff_scale = float((1.0 / np.sqrt(float(info["head_dim"]))) if self.scale == 0.0 else self.scale)
        if (
            self._has_c_backend
            and all(t.dtype in DTYPE_MAP for t in (Q, key_cache, value_cache, block_tables, context_lens))
            and out_dt in DTYPE_MAP
            and (alibi_slopes is None or alibi_slopes.dtype in DTYPE_MAP)
        ):
            qc = self._borrow_ctensor(Q.data, Q.dtype)
            kcc = self._borrow_ctensor(key_cache.data, key_cache.dtype)
            vcc = self._borrow_ctensor(value_cache.data, value_cache.dtype)
            btc = self._borrow_ctensor(block_tables.data, block_tables.dtype)
            clc = self._borrow_ctensor(context_lens.data, context_lens.dtype)
            alc = self._borrow_ctensor(alibi_slopes.data, alibi_slopes.dtype) if alibi_slopes is not None else ctypes.POINTER(CTensor)()
            y_arr, yc = self._alloc_output_ctensor(info["out_shape"], out_dt)
            self.lib.paged_attention_forward(
                qc,
                kcc,
                vcc,
                btc,
                clc,
                alc,
                yc,
                ctypes.c_int(info["q_heads"]),
                ctypes.c_int(info["kv_heads"]),
                ctypes.c_float(eff_scale),
                ctypes.c_int(self.is_causal),
                ctypes.c_float(self.softcap),
            )
            return {"tensor": Tensor(*info["out_shape"], dtype=out_dt, data=y_arr), "parameters": None}

        q_a = np.asarray(nn.storage_to_onnx_array(Q.data, Q.dtype), dtype=np.float64)
        kc_a = np.asarray(nn.storage_to_onnx_array(key_cache.data, key_cache.dtype), dtype=np.float64)
        vc_a = np.asarray(nn.storage_to_onnx_array(value_cache.data, value_cache.dtype), dtype=np.float64)
        bt_a = np.asarray(block_tables.data, dtype=np.int64)
        cl_a = np.asarray(context_lens.data, dtype=np.int64)
        al_a = None if alibi_slopes is None else np.asarray(nn.storage_to_onnx_array(alibi_slopes.data, alibi_slopes.dtype), dtype=np.float64)

        b, qh, kvh, sq, hd, vd, bs = (
            info["batch"],
            info["q_heads"],
            info["kv_heads"],
            info["q_seq"],
            info["head_dim"],
            info["v_dim"],
            info["block_size"],
        )
        q4 = q_a.reshape(b, sq, qh, hd).transpose(0, 2, 1, 3) if info["rank"] == 3 else q_a
        out4 = np.zeros((b, qh, sq, vd), dtype=np.float64)
        rep = qh // kvh
        for bi in range(b):
            clen = int(cl_a[bi])
            if clen <= 0:
                continue
            n_blks = (clen + bs - 1) // bs
            phys_ids = bt_a[bi, :n_blks]
            k_seq = kc_a[phys_ids].transpose(1, 0, 2, 3).reshape(kvh, n_blks * bs, hd)[:, :clen, :]
            v_seq = vc_a[phys_ids].transpose(1, 0, 2, 3).reshape(kvh, n_blks * bs, vd)[:, :clen, :]
            ke = np.repeat(k_seq, rep, axis=0) if rep > 1 else k_seq
            ve = np.repeat(v_seq, rep, axis=0) if rep > 1 else v_seq
            scores = np.matmul(q4[bi], np.swapaxes(ke, -1, -2)) * eff_scale
            if self.softcap > 0.0:
                scores = self.softcap * np.tanh(scores / self.softcap)
            q_abs = ((clen - sq if clen >= sq else 0) + np.arange(sq))[:, None]
            k_pos = np.arange(clen)[None, :]
            if al_a is not None:
                scores = scores + al_a[:qh, None, None] * (k_pos - q_abs)[None, :, :]
            if self.is_causal:
                scores = np.where(k_pos[None, :, :] > q_abs[None, :, :], -np.inf, scores)
            mx = np.max(scores, axis=-1, keepdims=True)
            mx_s = np.where(np.isfinite(mx), mx, 0.0)
            ex = np.where(scores == -np.inf, 0.0, np.exp(scores - mx_s))
            dn = np.sum(ex, axis=-1, keepdims=True)
            pr = np.where(dn > 0.0, ex / np.where(dn > 0.0, dn, 1.0), 0.0)
            out4[bi] = np.matmul(pr, ve)

        out_raw = out4.transpose(0, 2, 1, 3).reshape(info["out_shape"]) if info["rank"] == 3 else out4
        np_dt = DTYPE_TO_NUMPY.get(out_dt, np.float32)
        y_st = nn.normalize_onnx_array_to_storage(out_raw.astype(np_dt), out_dt)
        return {"tensor": Tensor(*info["out_shape"], dtype=out_dt, data=y_st), "parameters": None}

    def forward_(
        self,
        Q: Tensor_,
        key_cache: Tensor_,
        value_cache: Tensor_,
        block_tables: Tensor_,
        context_lens: Tensor_,
        alibi_slopes: Tensor_ = None,
    ):
        _ = alibi_slopes
        info = self._resolve_shapes(Q.size, key_cache.size, value_cache.size, block_tables.size, context_lens.size)
        return {"tensor": Tensor_(*info["out_shape"], dtype=self.dtype or Q.dtype), "parameters": None}


class MoEGatedFFN(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        top_k: int = 2,
        renorm: int = 1,
        scoring_mode: str | int = "softmax",
        routed_scale: float = 1.0,
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.top_k = int(top_k)
        self.renorm = int(bool(renorm))
        if isinstance(scoring_mode, str):
            self.scoring_mode = 1 if scoring_mode.lower() == "sigmoid" else 0
        else:
            self.scoring_mode = int(scoring_mode)
        self.routed_scale = float(routed_scale)
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "moe_ffn_forward"):
            self.lib.moe_ffn_forward.argtypes = [
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
            ]
            self._has_c_backend = True

    def _validate(self, h_shape, r_shape, gu_shape, dn_shape):
        if len(h_shape) < 2 or len(r_shape) != len(h_shape) or tuple(h_shape[:-1]) != tuple(r_shape[:-1]):
            raise ValueError(f"MoEGatedFFN hidden {h_shape} and router {r_shape} prefix mismatch")
        if len(gu_shape) != 3 or len(dn_shape) != 3:
            raise ValueError("MoEGatedFFN expert weights must be rank-3")
        d = int(h_shape[-1])
        e = int(r_shape[-1])
        if int(gu_shape[0]) != e or int(gu_shape[1]) != d or int(gu_shape[2]) % 2 != 0:
            raise ValueError("MoEGatedFFN expert_gate_up shape mismatch")
        inter = int(gu_shape[2]) // 2
        if tuple(map(int, dn_shape)) != (e, inter, d):
            raise ValueError("MoEGatedFFN expert_down shape mismatch")
        return tuple(int(v) for v in h_shape)

    def forward(
        self,
        hidden_states: Tensor,
        router_logits: Tensor,
        expert_gate_up: Tensor,
        expert_down: Tensor,
        shared_gate_up: Tensor = None,
        shared_down: Tensor = None,
    ):
        out_shape = self._validate(hidden_states.size, router_logits.size, expert_gate_up.size, expert_down.size)
        out_dt = self.dtype or hidden_states.dtype
        if (
            self._has_c_backend
            and all(t.dtype in DTYPE_MAP for t in (hidden_states, router_logits, expert_gate_up, expert_down))
            and out_dt in DTYPE_MAP
            and (shared_gate_up is None or shared_gate_up.dtype in DTYPE_MAP)
            and (shared_down is None or shared_down.dtype in DTYPE_MAP)
        ):
            hc = self._borrow_ctensor(hidden_states.data, hidden_states.dtype)
            rc = self._borrow_ctensor(router_logits.data, router_logits.dtype)
            guc = self._borrow_ctensor(expert_gate_up.data, expert_gate_up.dtype)
            dnc = self._borrow_ctensor(expert_down.data, expert_down.dtype)
            sguc = self._borrow_ctensor(shared_gate_up.data, shared_gate_up.dtype) if shared_gate_up is not None else ctypes.POINTER(CTensor)()
            sdnc = self._borrow_ctensor(shared_down.data, shared_down.dtype) if shared_down is not None else ctypes.POINTER(CTensor)()
            y_arr, yc = self._alloc_output_ctensor(out_shape, out_dt)
            self.lib.moe_ffn_forward(
                hc,
                rc,
                guc,
                dnc,
                sguc,
                sdnc,
                yc,
                ctypes.c_int(self.top_k),
                ctypes.c_int(self.renorm),
                ctypes.c_int(self.scoring_mode),
                ctypes.c_float(self.routed_scale),
            )
            return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_arr), "parameters": None}

        d = out_shape[-1]
        e = router_logits.size[-1]
        h_2d = np.asarray(nn.storage_to_onnx_array(hidden_states.data, hidden_states.dtype), dtype=np.float64).reshape(-1, d)
        r_2d = np.asarray(nn.storage_to_onnx_array(router_logits.data, router_logits.dtype), dtype=np.float64).reshape(-1, e)
        gu = np.asarray(nn.storage_to_onnx_array(expert_gate_up.data, expert_gate_up.dtype), dtype=np.float64)
        dn = np.asarray(nn.storage_to_onnx_array(expert_down.data, expert_down.dtype), dtype=np.float64)
        inter = dn.shape[1]
        if self.scoring_mode == 1:
            probs = 1.0 / (1.0 + np.exp(-r_2d))
        else:
            rm = np.max(r_2d, axis=-1, keepdims=True)
            ex = np.exp(r_2d - rm)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
        k_sel = min(self.top_k, e)
        out_2d = np.zeros_like(h_2d)
        sc = 1.0 if self.routed_scale == 0.0 else self.routed_scale
        for t in range(h_2d.shape[0]):
            order = np.argsort(-probs[t], kind="stable")[:k_sel]
            ws = probs[t, order]
            if self.renorm and np.sum(ws) > 0.0:
                ws = ws / np.sum(ws)
            xt = h_2d[t]
            for ei, wi in zip(order, ws):
                proj = xt @ gu[ei]
                g, u = proj[:inter], proj[inter:]
                act = (g / (1.0 + np.exp(-g))) * u
                out_2d[t] += (wi * sc) * (act @ dn[ei])
        if shared_gate_up is not None and shared_down is not None:
            sgu = np.asarray(nn.storage_to_onnx_array(shared_gate_up.data, shared_gate_up.dtype), dtype=np.float64)
            sdn = np.asarray(nn.storage_to_onnx_array(shared_down.data, shared_down.dtype), dtype=np.float64)
            si = sdn.shape[0]
            sproj = h_2d @ sgu
            sg, su = sproj[:, :si], sproj[:, si:]
            out_2d += ((sg / (1.0 + np.exp(-sg))) * su) @ sdn
        np_dt = DTYPE_TO_NUMPY.get(out_dt, np.float32)
        y_st = nn.normalize_onnx_array_to_storage(out_2d.reshape(out_shape).astype(np_dt), out_dt)
        return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_st), "parameters": None}

    def forward_(
        self,
        hidden_states: Tensor_,
        router_logits: Tensor_,
        expert_gate_up: Tensor_,
        expert_down: Tensor_,
        shared_gate_up: Tensor_ = None,
        shared_down: Tensor_ = None,
    ):
        _ = (shared_gate_up, shared_down)
        out_shape = self._validate(hidden_states.size, router_logits.size, expert_gate_up.size, expert_down.size)
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype or hidden_states.dtype), "parameters": None}


class GeGLU(Ops):
    is_arch_op = True
    is_fused_op = True

    def __init__(self, inputs, outputs, *, approximate: str | int = "none", dtype: str = "float32", version: str = "1"):
        super().__init__(inputs, outputs)
        if isinstance(approximate, str):
            self.approximate = 1 if approximate.lower() == "tanh" else 0
        else:
            self.approximate = int(bool(approximate))
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "geglu_forward"):
            self.lib.geglu_forward.argtypes = [
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.c_int,
            ]
            self._has_c_backend = True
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

    def forward(self, gate: Tensor, up: Tensor = None):
        if up is None:
            if len(gate.size) < 1 or int(gate.size[-1]) % 2 != 0:
                raise ValueError(f"Single-input GeGLU requires even last dim, got {gate.size}")
            out_dt = self.dtype or gate.dtype
            half_d = int(gate.size[-1]) // 2
            out_shape = tuple(int(d) for d in gate.size[:-1]) + (half_d,)
            if self._has_gated_split_c and gate.dtype in DTYPE_MAP and out_dt in DTYPE_MAP:
                gc = self._borrow_ctensor(gate.data, gate.dtype)
                y_arr, yc = self._alloc_output_ctensor(out_shape, out_dt)
                self.lib.gated_act_split_forward(gc, yc, ctypes.c_int(1), ctypes.c_int(self.approximate), ctypes.c_float(1.0))
                return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_arr), "parameters": None}
            full = np.asarray(nn.storage_to_onnx_array(gate.data, gate.dtype), dtype=np.float64)
            g, u = full[..., :half_d], full[..., half_d:]
            if self.approximate == 1:
                gelu = 0.5 * g * (1.0 + np.tanh(0.7978845608028654 * (g + 0.044715 * (g ** 3))))
            else:
                from scipy.special import erf as _erf
                gelu = 0.5 * g * (1.0 + _erf(g / np.sqrt(2.0)))
            np_dt = DTYPE_TO_NUMPY.get(out_dt, np.float32)
            return {"tensor": Tensor(*out_shape, dtype=out_dt, data=nn.normalize_onnx_array_to_storage((gelu * u).astype(np_dt), out_dt)), "parameters": None}
        out_shape = tuple(int(d) for d in np.broadcast_shapes(gate.size, up.size))
        out_dt = self.dtype or gate.dtype
        if self._has_c_backend and gate.dtype in DTYPE_MAP and up.dtype in DTYPE_MAP and out_dt in DTYPE_MAP:
            gc = self._borrow_ctensor(gate.data, gate.dtype)
            uc = self._borrow_ctensor(up.data, up.dtype)
            y_arr, yc = self._alloc_output_ctensor(out_shape, out_dt)
            self.lib.geglu_forward(gc, uc, yc, ctypes.c_int(self.approximate))
            return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_arr), "parameters": None}
        g = np.asarray(nn.storage_to_onnx_array(gate.data, gate.dtype), dtype=np.float64)
        u = np.asarray(nn.storage_to_onnx_array(up.data, up.dtype), dtype=np.float64)
        if self.approximate == 1:
            gelu = 0.5 * g * (1.0 + np.tanh(0.7978845608028654 * (g + 0.044715 * (g ** 3))))
        else:
            from scipy.special import erf as _erf
            gelu = 0.5 * g * (1.0 + _erf(g / np.sqrt(2.0)))
        res = np.broadcast_to(gelu * u, out_shape)
        np_dt = DTYPE_TO_NUMPY.get(out_dt, np.float32)
        return {"tensor": Tensor(*out_shape, dtype=out_dt, data=nn.normalize_onnx_array_to_storage(res.astype(np_dt), out_dt)), "parameters": None}

    def forward_(self, gate: Tensor_, up: Tensor_ = None):
        if up is None:
            last_d = (gate.size[-1] // 2) if (gate.size and gate.size[-1] is not None) else None
            return {"tensor": Tensor_(*(tuple(gate.size[:-1]) + (last_d,)), dtype=self.dtype or gate.dtype), "parameters": None}
        out_shape = tuple(int(d) for d in np.broadcast_shapes(gate.size, up.size))
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype or gate.dtype), "parameters": None}


class FusedQKVRoPE(Ops):
    is_arch_op = True
    is_fused_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        q_num_heads: int,
        kv_num_heads: int,
        rotary_embedding_dim: int = 0,
        interleaved: int = 0,
        output_4d: int = 0,
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.q_num_heads = int(q_num_heads)
        self.kv_num_heads = int(kv_num_heads)
        self.rotary_embedding_dim = int(rotary_embedding_dim or 0)
        self.interleaved = int(bool(interleaved))
        self.output_4d = int(bool(output_4d))
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "qkv_rope_split_forward"):
            self.lib.qkv_rope_split_forward.argtypes = [
                ctypes.POINTER(CTensor),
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
            ]
            self._has_c_backend = True

    def _resolve_shapes(self, qkv_shape):
        if len(qkv_shape) != 3:
            raise ValueError(f"FusedQKVRoPE expects rank-3 packed QKV, got {qkv_shape}")
        b, s, tot = map(int, qkv_shape)
        th = self.q_num_heads + 2 * self.kv_num_heads
        if th <= 0 or tot % th != 0:
            raise ValueError(f"FusedQKVRoPE hidden {tot} not divisible by total heads {th}")
        hd = tot // th
        if self.output_4d:
            return (b, self.q_num_heads, s, hd), (b, self.kv_num_heads, s, hd), hd
        return (b, s, self.q_num_heads * hd), (b, s, self.kv_num_heads * hd), hd

    def forward(self, qkv: Tensor, cos_cache: Tensor, sin_cache: Tensor, position_ids: Tensor = None):
        q_shp, kv_shp, hd = self._resolve_shapes(qkv.size)
        out_dt = self.dtype or qkv.dtype
        if (
            self._has_c_backend
            and all(t.dtype in DTYPE_MAP for t in (qkv, cos_cache, sin_cache))
            and out_dt in DTYPE_MAP
            and (position_ids is None or position_ids.dtype in DTYPE_MAP)
        ):
            qkvc = self._borrow_ctensor(qkv.data, qkv.dtype)
            cc = self._borrow_ctensor(cos_cache.data, cos_cache.dtype)
            sc = self._borrow_ctensor(sin_cache.data, sin_cache.dtype)
            pc = self._borrow_ctensor(position_ids.data, position_ids.dtype) if position_ids is not None else ctypes.POINTER(CTensor)()
            q_arr, qc = self._alloc_output_ctensor(q_shp, out_dt)
            k_arr, kc = self._alloc_output_ctensor(kv_shp, out_dt)
            v_arr, vc = self._alloc_output_ctensor(kv_shp, out_dt)
            self.lib.qkv_rope_split_forward(
                qkvc,
                cc,
                sc,
                pc,
                qc,
                kc,
                vc,
                ctypes.c_int(self.q_num_heads),
                ctypes.c_int(self.kv_num_heads),
                ctypes.c_int(self.rotary_embedding_dim),
                ctypes.c_int(self.interleaved),
            )
            return {
                "tensor": (
                    Tensor(*q_shp, dtype=out_dt, data=q_arr),
                    Tensor(*kv_shp, dtype=out_dt, data=k_arr),
                    Tensor(*kv_shp, dtype=out_dt, data=v_arr),
                ),
                "parameters": None,
            }

        q_cols = self.q_num_heads * hd
        kv_cols = self.kv_num_heads * hd
        raw = nn.storage_to_onnx_array(qkv.data, qkv.dtype)
        q_part = Tensor(qkv.size[0], qkv.size[1], q_cols, dtype=qkv.dtype, data=nn.normalize_onnx_array_to_storage(raw[:, :, :q_cols], qkv.dtype))
        k_part = Tensor(qkv.size[0], qkv.size[1], kv_cols, dtype=qkv.dtype, data=nn.normalize_onnx_array_to_storage(raw[:, :, q_cols:q_cols + kv_cols], qkv.dtype))
        v_arr = nn.normalize_onnx_array_to_storage(raw[:, :, q_cols + kv_cols:], out_dt)
        rope_q = nn.Operators.RotaryEmbedding(
            ["q", "c", "s", "p"],
            ["qo"],
            num_heads=self.q_num_heads,
            rotary_embedding_dim=self.rotary_embedding_dim,
            interleaved=self.interleaved,
            dtype=out_dt,
        ).forward(q_part, cos_cache, sin_cache, position_ids)["tensor"].data
        rope_k = nn.Operators.RotaryEmbedding(
            ["k", "c", "s", "p"],
            ["ko"],
            num_heads=self.kv_num_heads,
            rotary_embedding_dim=self.rotary_embedding_dim,
            interleaved=self.interleaved,
            dtype=out_dt,
        ).forward(k_part, cos_cache, sin_cache, position_ids)["tensor"].data
        if self.output_4d:
            b, s = qkv.size[0], qkv.size[1]
            rope_q = np.ascontiguousarray(rope_q.reshape(b, s, self.q_num_heads, hd).transpose(0, 2, 1, 3))
            rope_k = np.ascontiguousarray(rope_k.reshape(b, s, self.kv_num_heads, hd).transpose(0, 2, 1, 3))
            v_arr = np.ascontiguousarray(v_arr.reshape(b, s, self.kv_num_heads, hd).transpose(0, 2, 1, 3))
        return {
            "tensor": (
                Tensor(*q_shp, dtype=out_dt, data=rope_q),
                Tensor(*kv_shp, dtype=out_dt, data=rope_k),
                Tensor(*kv_shp, dtype=out_dt, data=v_arr),
            ),
            "parameters": None,
        }

    def forward_(self, qkv: Tensor_, cos_cache: Tensor_, sin_cache: Tensor_, position_ids: Tensor_ = None):
        _ = (cos_cache, sin_cache, position_ids)
        q_shp, kv_shp, _ = self._resolve_shapes(qkv.size)
        out_dt = self.dtype or qkv.dtype
        return {
            "tensor": (Tensor_(*q_shp, dtype=out_dt), Tensor_(*kv_shp, dtype=out_dt), Tensor_(*kv_shp, dtype=out_dt)),
            "parameters": None,
        }


class LogitsSampler(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        top_k: int = 50,
        temperature: float = 1.0,
        top_p: float = 0.9,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        dtype: str = "int64",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.min_p = float(min_p)
        self.repetition_penalty = float(repetition_penalty)
        self.presence_penalty = float(presence_penalty)
        self.frequency_penalty = float(frequency_penalty)
        self.dtype = dtype if dtype in {"int64", "int32"} else "int64"
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "llm_sample_logits_forward"):
            self.lib.llm_sample_logits_forward.argtypes = [
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_float,
            ]
            self._has_c_backend = True

    def _resolve_out_shape(self, logits_shape):
        if len(logits_shape) not in (2, 3) or int(logits_shape[-1]) <= 0:
            raise ValueError(f"LogitsSampler expects rank-2/3 logits, got {logits_shape}")
        return (int(logits_shape[0]),)

    def forward(self, logits: Tensor, token_history: Tensor = None, rng_uniform: Tensor = None):
        out_shape = self._resolve_out_shape(logits.size)
        if (
            self._has_c_backend
            and logits.dtype in DTYPE_MAP
            and (token_history is None or token_history.dtype in DTYPE_MAP)
            and (rng_uniform is None or rng_uniform.dtype in DTYPE_MAP)
        ):
            lc = self._borrow_ctensor(logits.data, logits.dtype)
            hc = self._borrow_ctensor(token_history.data, token_history.dtype) if token_history is not None else ctypes.POINTER(CTensor)()
            rc = self._borrow_ctensor(rng_uniform.data, rng_uniform.dtype) if rng_uniform is not None else ctypes.POINTER(CTensor)()
            out_arr, oc = self._alloc_output_ctensor(out_shape, self.dtype)
            self.lib.llm_sample_logits_forward(
                lc,
                hc,
                rc,
                oc,
                ctypes.c_int(self.top_k),
                ctypes.c_float(self.temperature),
                ctypes.c_float(self.top_p),
                ctypes.c_float(self.min_p),
                ctypes.c_float(self.repetition_penalty),
                ctypes.c_float(self.presence_penalty),
                ctypes.c_float(self.frequency_penalty),
            )
            return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out_arr), "parameters": None}

        raw = np.asarray(nn.storage_to_onnx_array(logits.data, logits.dtype), dtype=np.float64)
        l2d = raw[:, -1, :].copy() if raw.ndim == 3 else raw.copy()
        b_sz, v_sz = l2d.shape
        np_dt = np.int32 if self.dtype == "int32" else np.int64
        out = np.zeros((b_sz,), dtype=np_dt)
        for b in range(b_sz):
            row = l2d[b].copy()
            if token_history is not None and token_history.data.size > 0:
                h_ids = np.asarray(token_history.data, dtype=np.int64)[b]
                valid = h_ids[(h_ids >= 0) & (h_ids < v_sz)]
                if valid.size > 0:
                    cnts = np.bincount(valid, minlength=v_sz)
                    seen = cnts > 0
                    if self.repetition_penalty > 0.0 and self.repetition_penalty != 1.0:
                        row[seen] = np.where(row[seen] > 0.0, row[seen] / self.repetition_penalty, row[seen] * self.repetition_penalty)
                    row[seen] -= self.presence_penalty + self.frequency_penalty * cnts[seen]
            if self.temperature <= 0.0 or self.top_k == 1:
                out[b] = int(np.argmax(row))
                continue
            row /= self.temperature
            row -= np.max(row)
            probs = np.exp(row)
            probs /= np.sum(probs)
            order = np.argsort(-probs, kind="stable")
            kept_ids = order[: self.top_k] if (0 < self.top_k < v_sz) else order
            kept_p = probs[kept_ids]
            if self.min_p > 0.0 and kept_p.size > 1:
                mask = kept_p >= (kept_p[0] * self.min_p)
                mask[0] = True
                kept_ids, kept_p = kept_ids[mask], kept_p[mask]
            if 0.0 < self.top_p < 1.0 and kept_p.size > 1:
                csum = np.cumsum(kept_p)
                cut = int(np.searchsorted(csum, self.top_p, side="left")) + 1
                cut = max(1, min(cut, kept_p.size))
                kept_ids, kept_p = kept_ids[:cut], kept_p[:cut]
            u = 0.0
            if rng_uniform is not None and rng_uniform.data.size > 0:
                u_arr = np.asarray(nn.storage_to_onnx_array(rng_uniform.data, rng_uniform.dtype), dtype=np.float64).reshape(-1)
                u = float(np.clip(u_arr[min(b, u_arr.size - 1)], 0.0, 0.99999994))
            target = u * float(np.sum(kept_p))
            idx = int(np.searchsorted(np.cumsum(kept_p), target, side="right"))
            out[b] = int(kept_ids[min(idx, kept_ids.size - 1)])
        return {"tensor": Tensor(*out_shape, dtype=self.dtype, data=out), "parameters": None}

    def forward_(self, logits: Tensor_, token_history: Tensor_ = None, rng_uniform: Tensor_ = None):
        _ = (token_history, rng_uniform)
        out_shape = self._resolve_out_shape(logits.size)
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype), "parameters": None}


def _make_matmul_nbits_from_node(node, ctx):
    attrs = _extract_node_attributes(node)
    op = MatMulNBits(
        list(node.input),
        list(node.output),
        K=int(attrs["K"]),
        N=int(attrs["N"]),
        block_size=int(attrs.get("block_size", 32)),
        bits=int(attrs.get("bits", 4)),
        accuracy_level=int(attrs.get("accuracy_level", 0)),
        dtype=_infer_out_dtype(node, ctx),
    )
    if node.name:
        op.name = node.name
    return op


def _make_paged_attn_from_node(node, ctx):
    attrs = _extract_node_attributes(node)
    qh = int(attrs.get("q_num_heads", attrs.get("num_heads", 0)))
    kvh = int(attrs.get("kv_num_heads", 0))
    op = PagedAttention(
        list(node.input),
        list(node.output),
        q_num_heads=qh,
        kv_num_heads=kvh,
        scale=float(attrs.get("scale", 0.0)),
        is_causal=int(attrs.get("is_causal", 1)),
        softcap=float(attrs.get("softcap", 0.0)),
        dtype=_infer_out_dtype(node, ctx),
    )
    if node.name:
        op.name = node.name
    return op


def _make_moe_from_node(node, ctx):
    attrs = _extract_node_attributes(node)
    op = MoEGatedFFN(
        list(node.input),
        list(node.output),
        top_k=int(attrs.get("top_k", attrs.get("k", 2))),
        renorm=int(attrs.get("renorm", attrs.get("normalize_routing_weights", 1))),
        scoring_mode=attrs.get("scoring_mode", "softmax"),
        routed_scale=float(attrs.get("routed_scale", 1.0)),
        dtype=_infer_out_dtype(node, ctx),
    )
    if node.name:
        op.name = node.name
    return op


def _make_geglu_from_node(node, ctx):
    attrs = _extract_node_attributes(node)
    op = GeGLU(
        list(node.input),
        list(node.output),
        approximate=attrs.get("approximate", "none"),
        dtype=_infer_out_dtype(node, ctx),
    )
    if node.name:
        op.name = node.name
    return op


def _make_qkv_rope_from_node(node, ctx):
    attrs = _extract_node_attributes(node)
    qh = int(attrs.get("q_num_heads", attrs.get("num_heads", 0)))
    kvh = int(attrs.get("kv_num_heads", qh))
    op = FusedQKVRoPE(
        list(node.input),
        list(node.output),
        q_num_heads=qh,
        kv_num_heads=kvh,
        rotary_embedding_dim=int(attrs.get("rotary_embedding_dim", 0)),
        interleaved=int(attrs.get("interleaved", 0)),
        output_4d=int(attrs.get("output_4d", 0)),
        dtype=_infer_out_dtype(node, ctx),
    )
    if node.name:
        op.name = node.name
    return op


def _make_sampler_from_node(node, ctx):
    attrs = _extract_node_attributes(node)
    op = LogitsSampler(
        list(node.input),
        list(node.output),
        top_k=int(attrs.get("top_k", 50)),
        temperature=float(attrs.get("temperature", 1.0)),
        top_p=float(attrs.get("top_p", 0.9)),
        min_p=float(attrs.get("min_p", 0.0)),
        repetition_penalty=float(attrs.get("repetition_penalty", 1.0)),
        presence_penalty=float(attrs.get("presence_penalty", 0.0)),
        frequency_penalty=float(attrs.get("frequency_penalty", 0.0)),
        dtype=_infer_out_dtype(node, ctx, default="int64"),
    )
    if node.name:
        op.name = node.name
    return op


_LLM_OP_FACTORIES = {
    ("", "MatMulNBits"): _make_matmul_nbits_from_node,
    ("com.microsoft", "MatMulNBits"): _make_matmul_nbits_from_node,
    ("orin.llm", "MatMulNBits"): _make_matmul_nbits_from_node,
    ("orin.arch", "MatMulNBits"): _make_matmul_nbits_from_node,
    ("", "PagedAttention"): _make_paged_attn_from_node,
    ("orin.llm", "PagedAttention"): _make_paged_attn_from_node,
    ("orin.arch", "PagedAttention"): _make_paged_attn_from_node,
    ("vllm", "PagedAttention"): _make_paged_attn_from_node,
    ("", "MoEGatedFFN"): _make_moe_from_node,
    ("orin.llm", "MoEGatedFFN"): _make_moe_from_node,
    ("orin.arch", "MoEGatedFFN"): _make_moe_from_node,
    ("com.microsoft", "MoE"): _make_moe_from_node,
    ("", "GeGLU"): _make_geglu_from_node,
    ("orin.llm", "GeGLU"): _make_geglu_from_node,
    ("orin.arch", "GeGLU"): _make_geglu_from_node,
    ("", "FusedQKVRoPE"): _make_qkv_rope_from_node,
    ("orin.llm", "FusedQKVRoPE"): _make_qkv_rope_from_node,
    ("orin.arch", "FusedQKVRoPE"): _make_qkv_rope_from_node,
    ("", "LogitsSampler"): _make_sampler_from_node,
    ("orin.llm", "LogitsSampler"): _make_sampler_from_node,
    ("orin.arch", "LogitsSampler"): _make_sampler_from_node,
}


def lookup_llm_op_factory(domain: str, op_type: str, opset: int):
    _ = opset
    factory = _LLM_OP_FACTORIES.get((domain, op_type))
    if factory is not None:
        return factory, None
    return None, None


class TiedEmbeddingGather(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        K: int,
        block_size: int = 32,
        bits: int = 8,
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.K = int(K)
        self.block_size = int(block_size)
        self.bits = int(bits)
        self.dtype = dtype
        self.version = str(version)
        if self.K <= 0 or self.bits not in (4, 8, 16):
            raise ValueError(f"Invalid TiedEmbeddingGather K={K}, bits={bits}")
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "gather_block_quant_forward"):
            self.lib.gather_block_quant_forward.argtypes = [
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self._has_c_backend = True

    def _resolve_out_shape(self, idx_shape):
        return tuple(int(d) for d in idx_shape) + (self.K,)

    def forward(self, weight_or_bquant: Tensor, scales: Tensor = None, zero_points: Tensor = None, indices: Tensor = None):
        if indices is None and scales is not None and self.bits == 16:
            indices = scales
            scales = None
        if indices is None:
            raise ValueError("TiedEmbeddingGather requires indices tensor")
        out_shape = self._resolve_out_shape(indices.size)
        out_dt = self.dtype or "float32"
        if (
            self._has_c_backend
            and weight_or_bquant.dtype in DTYPE_MAP
            and indices.dtype in DTYPE_MAP
            and out_dt in DTYPE_MAP
            and (scales is None or scales.dtype in DTYPE_MAP)
            and (zero_points is None or zero_points.dtype in DTYPE_MAP)
        ):
            wc = self._borrow_ctensor(weight_or_bquant.data, weight_or_bquant.dtype)
            sc = self._borrow_ctensor(scales.data, scales.dtype) if scales is not None else ctypes.POINTER(CTensor)()
            zpc = self._borrow_ctensor(zero_points.data, zero_points.dtype) if zero_points is not None else ctypes.POINTER(CTensor)()
            ic = self._borrow_ctensor(indices.data, indices.dtype)
            y_arr, yc = self._alloc_output_ctensor(out_shape, out_dt)
            self.lib.gather_block_quant_forward(
                wc,
                sc,
                zpc,
                ic,
                yc,
                ctypes.c_int(self.K),
                ctypes.c_int(self.block_size),
                ctypes.c_int(self.bits),
            )
            return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_arr), "parameters": None}

        idx_arr = np.asarray(nn.storage_to_onnx_array(indices.data, indices.dtype), dtype=np.int64)
        if self.bits == 16:
            w_f = np.asarray(nn.storage_to_onnx_array(weight_or_bquant.data, weight_or_bquant.dtype), dtype=np.float32)
        else:
            from nn.llm_tools import dequantize_weights_nbits

            w_kn = dequantize_weights_nbits(
                weight_or_bquant.data,
                nn.storage_to_onnx_array(scales.data, scales.dtype),
                None if zero_points is None else nn.storage_to_onnx_array(zero_points.data, zero_points.dtype),
                K=self.K,
                N=int(weight_or_bquant.size[0]),
                block_size=self.block_size,
                bits=self.bits,
            )
            w_f = np.ascontiguousarray(w_kn.T)
        res = w_f[idx_arr]
        np_dt = DTYPE_TO_NUMPY.get(out_dt, np.float32)
        y_st = nn.normalize_onnx_array_to_storage(res.astype(np_dt), out_dt)
        return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_st), "parameters": None}

    def forward_(self, weight_or_bquant: Tensor_, scales: Tensor_ = None, zero_points: Tensor_ = None, indices: Tensor_ = None):
        if indices is None and scales is not None and self.bits == 16:
            indices = scales
        out_shape = self._resolve_out_shape(indices.size)
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype or "float32"), "parameters": None}


class MatMulTransB(Ops):
    is_arch_op = True

    def __init__(self, inputs, outputs, *, dtype: str = "float32", version: str = "1"):
        super().__init__(inputs, outputs)
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "matmul_transb_forward"):
            self.lib.matmul_transb_forward.argtypes = [
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
            ]
            self._has_c_backend = True

    def _resolve_out_shape(self, a_shape, b_shape):
        if len(a_shape) < 2 or len(b_shape) != 2 or int(a_shape[-1]) != int(b_shape[1]):
            raise ValueError(f"MatMulTransB incompatible shapes {a_shape} vs {b_shape}")
        return tuple(int(d) for d in a_shape[:-1]) + (int(b_shape[0]),)

    def forward(self, A: Tensor, B_nk: Tensor, bias: Tensor = None):
        out_shape = self._resolve_out_shape(A.size, B_nk.size)
        out_dt = self.dtype or A.dtype
        if (
            self._has_c_backend
            and A.dtype in DTYPE_MAP
            and B_nk.dtype in DTYPE_MAP
            and out_dt in DTYPE_MAP
            and (bias is None or bias.dtype in DTYPE_MAP)
        ):
            ac = self._borrow_ctensor(A.data, A.dtype)
            bc = self._borrow_ctensor(B_nk.data, B_nk.dtype)
            bic = self._borrow_ctensor(bias.data, bias.dtype) if bias is not None else ctypes.POINTER(CTensor)()
            y_arr, yc = self._alloc_output_ctensor(out_shape, out_dt)
            self.lib.matmul_transb_forward(ac, bc, bic, yc)
            return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_arr), "parameters": None}

        af = np.asarray(nn.storage_to_onnx_array(A.data, A.dtype), dtype=np.float64)
        bf = np.asarray(nn.storage_to_onnx_array(B_nk.data, B_nk.dtype), dtype=np.float64)
        res = af @ bf.T
        if bias is not None:
            res = res + np.asarray(nn.storage_to_onnx_array(bias.data, bias.dtype), dtype=np.float64)
        np_dt = DTYPE_TO_NUMPY.get(out_dt, np.float32)
        return {"tensor": Tensor(*out_shape, dtype=out_dt, data=nn.normalize_onnx_array_to_storage(res.astype(np_dt), out_dt)), "parameters": None}

    def forward_(self, A: Tensor_, B_nk: Tensor_, bias: Tensor_ = None):
        _ = bias
        out_shape = self._resolve_out_shape(A.size, B_nk.size)
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype or A.dtype), "parameters": None}


class FlashAttentionKVQuant(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        q_num_heads: int = 0,
        kv_num_heads: int = 0,
        scale: float = 0.0,
        is_causal: int = 1,
        window_size: int = -1,
        softcap: float = 0.0,
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.q_num_heads = int(q_num_heads or 0)
        self.kv_num_heads = int(kv_num_heads or 0)
        self.scale = float(scale or 0.0)
        self.is_causal = int(bool(is_causal))
        self.window_size = int(-1 if window_size is None else window_size)
        self.softcap = float(softcap or 0.0)
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "flash_attention_kv_quant_forward"):
            self.lib.flash_attention_kv_quant_forward.argtypes = [
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
            ]
            self._has_c_backend = True

    def _resolve_shapes(self, q_shape, k_shape, v_shape, past_k_shape=None):
        rank = len(q_shape)
        if rank not in (3, 4) or len(k_shape) != rank or len(v_shape) != rank:
            raise ValueError("FlashAttentionKVQuant expects matching rank-3 or rank-4 Q/K/V")
        b = int(q_shape[0])
        if rank == 4:
            qh, sq, hd = int(q_shape[1]), int(q_shape[2]), int(q_shape[3])
            kvh, sk, vd = int(k_shape[1]), int(k_shape[2]), int(v_shape[3])
            out_shape = (b, qh, sq, vd)
        else:
            sq, sk = int(q_shape[1]), int(k_shape[1])
            qh = self.q_num_heads
            kvh = self.kv_num_heads
            hd = int(q_shape[2]) // qh
            vd = int(v_shape[2]) // kvh
            out_shape = (b, sq, qh * vd)
        past_s = int(past_k_shape[2]) if (past_k_shape is not None and len(past_k_shape) == 4) else 0
        tot_s = past_s + sk
        return {
            "rank": rank,
            "batch": b,
            "q_heads": qh,
            "kv_heads": kvh,
            "q_seq": sq,
            "cur_seq": sk,
            "past_seq": past_s,
            "total_seq": tot_s,
            "head_dim": hd,
            "v_dim": vd,
            "out_shape": out_shape,
            "pres_k_shape": (b, kvh, tot_s, hd),
            "pres_v_shape": (b, kvh, tot_s, vd),
            "pres_s_shape": (b, kvh, tot_s, 1),
        }

    def forward(
        self,
        Q: Tensor,
        K: Tensor,
        V: Tensor,
        attn_bias: Tensor = None,
        past_k_i8: Tensor = None,
        past_v_i8: Tensor = None,
        past_ks: Tensor = None,
        past_vs: Tensor = None,
    ):
        pk_shp = None if past_k_i8 is None else past_k_i8.size
        info = self._resolve_shapes(Q.size, K.size, V.size, pk_shp)
        out_dt = self.dtype or Q.dtype
        eff_scale = float((1.0 / np.sqrt(float(info["head_dim"]))) if self.scale == 0.0 else self.scale)
        y_arr, yc = self._alloc_output_ctensor(info["out_shape"], out_dt)
        pk_arr, nkc = self._alloc_output_ctensor(info["pres_k_shape"], "int8")
        pv_arr, nvc = self._alloc_output_ctensor(info["pres_v_shape"], "int8")
        pks_arr, nksc = self._alloc_output_ctensor(info["pres_s_shape"], "float32")
        pvs_arr, nvsc = self._alloc_output_ctensor(info["pres_s_shape"], "float32")

        qc = self._borrow_ctensor(Q.data, Q.dtype)
        kc = self._borrow_ctensor(K.data, K.dtype)
        vc = self._borrow_ctensor(V.data, V.dtype)
        bc = self._borrow_ctensor(attn_bias.data, attn_bias.dtype) if attn_bias is not None else ctypes.POINTER(CTensor)()
        okc = self._borrow_ctensor(past_k_i8.data, past_k_i8.dtype) if past_k_i8 is not None else ctypes.POINTER(CTensor)()
        ovc = self._borrow_ctensor(past_v_i8.data, past_v_i8.dtype) if past_v_i8 is not None else ctypes.POINTER(CTensor)()
        oksc = self._borrow_ctensor(past_ks.data, past_ks.dtype) if past_ks is not None else ctypes.POINTER(CTensor)()
        ovsc = self._borrow_ctensor(past_vs.data, past_vs.dtype) if past_vs is not None else ctypes.POINTER(CTensor)()

        self.lib.flash_attention_kv_quant_forward(
            qc, kc, vc, bc, okc, ovc, oksc, ovsc,
            yc, nkc, nvc, nksc, nvsc,
            ctypes.c_int(info["q_heads"]),
            ctypes.c_int(info["kv_heads"]),
            ctypes.c_float(eff_scale),
            ctypes.c_int(self.is_causal),
            ctypes.c_int(self.window_size),
            ctypes.c_float(self.softcap),
        )
        outs = [
            Tensor(*info["out_shape"], dtype=out_dt, data=y_arr),
            Tensor(*info["pres_k_shape"], dtype="int8", data=pk_arr),
            Tensor(*info["pres_v_shape"], dtype="int8", data=pv_arr),
            Tensor(*info["pres_s_shape"], dtype="float32", data=pks_arr),
            Tensor(*info["pres_s_shape"], dtype="float32", data=pvs_arr),
        ]
        return {"tensor": outs[: len(self.outputs)], "parameters": None}

    def forward_(
        self,
        Q: Tensor_,
        K: Tensor_,
        V: Tensor_,
        attn_bias: Tensor_ = None,
        past_k_i8: Tensor_ = None,
        past_v_i8: Tensor_ = None,
        past_ks: Tensor_ = None,
        past_vs: Tensor_ = None,
    ):
        _ = (attn_bias, past_v_i8, past_ks, past_vs)
        info = self._resolve_shapes(Q.size, K.size, V.size, None if past_k_i8 is None else past_k_i8.size)
        out_dt = self.dtype or Q.dtype
        outs = [
            Tensor_(*info["out_shape"], dtype=out_dt),
            Tensor_(*info["pres_k_shape"], dtype="int8"),
            Tensor_(*info["pres_v_shape"], dtype="int8"),
            Tensor_(*info["pres_s_shape"], dtype="float32"),
            Tensor_(*info["pres_s_shape"], dtype="float32"),
        ]
        return {"tensor": outs[: len(self.outputs)], "parameters": None}


class TRTCompiledEngineOp(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        output_specs: list[tuple[tuple[int, ...], str]],
        propagate_seq_dim: int = 1,
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.output_specs = [(tuple(int(d) for d in shp), str(dt)) for shp, dt in output_specs]
        self.propagate_seq_dim = int(bool(propagate_seq_dim))
        self.dtype = self.output_specs[0][1] if self.output_specs else "float32"
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "trt_engine_step_forward"):
            self.lib.trt_engine_step_forward.argtypes = [
                ctypes.POINTER(CTensor),
                ctypes.POINTER(ctypes.POINTER(CTensor)),
                ctypes.c_int,
                ctypes.POINTER(ctypes.POINTER(CTensor)),
                ctypes.c_int,
            ]
            self.lib.trt_engine_step_forward.restype = ctypes.c_int
            self._has_c_backend = True

    def _infer_runtime_out_specs(self, in_shapes):
        resolved = []
        ref_s = in_shapes[0] if in_shapes else ()
        for base_shp, dt in self.output_specs:
            shp = list(base_shp)
            if len(shp) >= 1 and len(ref_s) >= 1:
                shp[0] = int(ref_s[0])
            if self.propagate_seq_dim and len(shp) >= 2 and len(ref_s) >= 2:
                shp[1] = int(ref_s[1])
            resolved.append((tuple(shp), dt))
        return resolved

    def forward(self, engine_blob: Tensor, *runtime_inputs: Tensor):
        if not self._has_c_backend:
            raise RuntimeError("C backend does not export trt_engine_step_forward")
        specs = self._infer_runtime_out_specs([t.size for t in runtime_inputs])
        ec = self._borrow_ctensor(engine_blob.data, engine_blob.dtype)
        n_in = len(runtime_inputs)
        n_out = len(specs)
        in_arr = (ctypes.POINTER(CTensor) * max(1, n_in))()
        for idx, t in enumerate(runtime_inputs):
            in_arr[idx] = self._borrow_ctensor(t.data, t.dtype)
        out_arr_c = (ctypes.POINTER(CTensor) * max(1, n_out))()
        out_tensors = []
        for idx, (shp, dt) in enumerate(specs):
            arr, oc = self._alloc_output_ctensor(shp, dt)
            out_arr_c[idx] = oc
            out_tensors.append(Tensor(*shp, dtype=dt, data=arr))
        ok = self.lib.trt_engine_step_forward(ec, in_arr, ctypes.c_int(n_in), out_arr_c, ctypes.c_int(n_out))
        if not ok:
            raise RuntimeError("trt_engine_step_forward returned failure (ensure TRT C shim library is configured)")
        return {"tensor": out_tensors[0] if len(out_tensors) == 1 else out_tensors, "parameters": None}

    def forward_(self, engine_blob: Tensor_, *runtime_inputs: Tensor_):
        _ = engine_blob
        specs = self._infer_runtime_out_specs([t.size for t in runtime_inputs])
        outs = [Tensor_(*shp, dtype=dt) for shp, dt in specs]
        return {"tensor": outs[0] if len(outs) == 1 else outs, "parameters": None}


class PagedNSAAttention(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        q_num_heads: int = 0,
        kv_num_heads: int = 0,
        scale: float = 0.0,
        is_causal: int = 1,
        top_k_blocks: int = 4,
        init_blocks: int = 1,
        local_window_tokens: int = 128,
        gate_mode: str | int = "none",
        tc_mode: str | int = "auto",
        cmp_weight: float = 0.0,
        softcap: float = 0.0,
        dtype: str = "float32",
        version: str = "1",
    ):
        from nn.arch_ops import resolve_nsa_gate_mode_code, resolve_nsa_tc_mode_code

        super().__init__(inputs, outputs)
        self.q_num_heads = int(q_num_heads or 0)
        self.kv_num_heads = int(kv_num_heads or 0)
        self.scale = 0.0 if scale is None else float(scale)
        self.is_causal = int(bool(is_causal))
        self.top_k_blocks = max(1, int(top_k_blocks))
        self.init_blocks = max(0, int(init_blocks))
        self.local_window_tokens = int(local_window_tokens)
        self.gate_mode_code = resolve_nsa_gate_mode_code(gate_mode)
        self.tc_mode_code = resolve_nsa_tc_mode_code(tc_mode)
        self.cmp_weight = float(cmp_weight)
        self.softcap = 0.0 if softcap is None else float(softcap)
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "paged_nsa_block_sparse_attention_forward"):
            self.lib.paged_nsa_block_sparse_attention_forward.argtypes = [
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_float,
            ]
            self.lib.paged_nsa_block_sparse_attention_forward.restype = None
            self._has_c_backend = True

    def _resolve_shapes(self, q_shape, kc_shape, vc_shape, bt_shape, cl_shape):
        if len(q_shape) not in (3, 4) or len(kc_shape) != 4 or len(vc_shape) != 4:
            raise ValueError("PagedNSAAttention expects rank-3/4 Q and rank-4 key_cache/value_cache")
        if len(bt_shape) != 2 or len(cl_shape) != 1:
            raise ValueError("PagedNSAAttention expects rank-2 block_tables and rank-1 context_lens")
        b = int(q_shape[0])
        kvh = int(kc_shape[1])
        hd = int(kc_shape[3])
        vd = int(vc_shape[3])
        if int(bt_shape[0]) != b or int(cl_shape[0]) != b:
            raise ValueError("PagedNSAAttention batch mismatch across Q, block_tables, context_lens")
        if len(q_shape) == 4:
            qh, sq = int(q_shape[1]), int(q_shape[2])
            if int(q_shape[3]) != hd:
                raise ValueError("PagedNSAAttention 4D Q head_dim mismatch")
            out_shape = (b, qh, sq, vd)
        else:
            sq = int(q_shape[1])
            qh = self.q_num_heads if self.q_num_heads > 0 else (int(q_shape[2]) // hd)
            if qh <= 0 or int(q_shape[2]) != qh * hd:
                raise ValueError("PagedNSAAttention 3D Q hidden size mismatch")
            out_shape = (b, sq, qh * vd)
        if self.kv_num_heads > 0 and self.kv_num_heads != kvh:
            raise ValueError("PagedNSAAttention kv_num_heads mismatch with key_cache")
        if qh <= 0 or kvh <= 0 or qh % kvh != 0:
            raise ValueError("PagedNSAAttention q_heads must be divisible by kv_heads")
        return {
            "rank": len(q_shape),
            "batch": b,
            "q_heads": qh,
            "kv_heads": kvh,
            "q_seq": sq,
            "head_dim": hd,
            "v_dim": vd,
            "block_size": int(kc_shape[2]),
            "out_shape": out_shape,
        }

    def forward(
        self,
        Q: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        block_tables: Tensor,
        context_lens: Tensor,
        key_summary: Tensor = None,
        value_summary: Tensor = None,
        attn_gate: Tensor = None,
        branch_gates: Tensor = None,
    ):
        info = self._resolve_shapes(Q.size, key_cache.size, value_cache.size, block_tables.size, context_lens.size)
        out_dt = self.dtype or Q.dtype
        if (
            self._has_c_backend
            and out_dt in DTYPE_MAP
            and all(
                t is None or t.dtype in DTYPE_MAP
                for t in (Q, key_cache, value_cache, block_tables, context_lens, key_summary, value_summary, attn_gate, branch_gates)
            )
        ):
            null_p = ctypes.POINTER(CTensor)
            cq = self._borrow_ctensor(Q.data, Q.dtype)
            ckc = self._borrow_ctensor(key_cache.data, key_cache.dtype)
            cvc = self._borrow_ctensor(value_cache.data, value_cache.dtype)
            cbt = self._borrow_ctensor(block_tables.data, block_tables.dtype)
            ccl = self._borrow_ctensor(context_lens.data, context_lens.dtype)
            cks = self._borrow_ctensor(key_summary.data, key_summary.dtype) if key_summary is not None else null_p()
            cvs = self._borrow_ctensor(value_summary.data, value_summary.dtype) if value_summary is not None else null_p()
            cg = self._borrow_ctensor(attn_gate.data, attn_gate.dtype) if attn_gate is not None else null_p()
            cbg = self._borrow_ctensor(branch_gates.data, branch_gates.dtype) if branch_gates is not None else null_p()
            y_arr, cy = self._alloc_output_ctensor(info["out_shape"], out_dt)
            self.lib.paged_nsa_block_sparse_attention_forward(
                cq, ckc, cvc, cbt, ccl, cks, cvs, cg, cbg, cy,
                ctypes.c_int(info["q_heads"]),
                ctypes.c_int(info["kv_heads"]),
                ctypes.c_float(self.scale),
                ctypes.c_int(self.is_causal),
                ctypes.c_int(self.top_k_blocks),
                ctypes.c_int(self.init_blocks),
                ctypes.c_int(self.local_window_tokens),
                ctypes.c_int(self.gate_mode_code),
                ctypes.c_int(self.tc_mode_code),
                ctypes.c_float(self.cmp_weight),
                ctypes.c_float(self.softcap),
            )
            return {"tensor": Tensor(*info["out_shape"], dtype=out_dt, data=y_arr), "parameters": None}
        raise RuntimeError("PagedNSAAttention requires compiled C/CUDA backend")

    def forward_(
        self,
        Q: Tensor_,
        key_cache: Tensor_,
        value_cache: Tensor_,
        block_tables: Tensor_,
        context_lens: Tensor_,
        key_summary: Tensor_ = None,
        value_summary: Tensor_ = None,
        attn_gate: Tensor_ = None,
        branch_gates: Tensor_ = None,
    ):
        _ = (key_summary, value_summary, attn_gate, branch_gates)
        info = self._resolve_shapes(Q.size, key_cache.size, value_cache.size, block_tables.size, context_lens.size)
        return {"tensor": Tensor_(*info["out_shape"], dtype=self.dtype or Q.dtype), "parameters": None}


class PagedNSAKVInt4Attention(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        q_num_heads: int = 0,
        kv_num_heads: int = 0,
        scale: float | None = None,
        is_causal: int = 1,
        top_k_blocks: int = 4,
        init_blocks: int = 1,
        local_window_tokens: int = 128,
        gate_mode: str | int = "none",
        tc_mode: str | int = "auto",
        use_hadamard: int | bool = 1,
        value_head_dim: int = 0,
        cmp_weight: float = 0.0,
        softcap: float | None = None,
        dtype: str | None = None,
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.q_num_heads = int(q_num_heads)
        self.kv_num_heads = int(kv_num_heads)
        self.scale = 0.0 if scale is None else float(scale)
        self.is_causal = int(bool(is_causal))
        self.top_k_blocks = max(1, int(top_k_blocks))
        self.init_blocks = max(0, int(init_blocks))
        self.local_window_tokens = int(local_window_tokens)
        from nn.arch_ops import resolve_nsa_gate_mode_code, resolve_nsa_tc_mode_code
        self.gate_mode_code = resolve_nsa_gate_mode_code(gate_mode)
        self.tc_mode_code = resolve_nsa_tc_mode_code(tc_mode)
        self.use_hadamard = int(bool(use_hadamard))
        self.value_head_dim = max(0, int(value_head_dim))
        self.cmp_weight = float(cmp_weight)
        self.softcap = 0.0 if softcap is None else float(softcap)
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "paged_nsa_kv_int4_attention_forward"):
            self.lib.paged_nsa_kv_int4_attention_forward.argtypes = [
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_float,
            ]
            self.lib.paged_nsa_kv_int4_attention_forward.restype = None
            self._has_c_backend = True

    def _resolve_shapes(self, q_shape, kc_shape, vc_shape, ks_shape, vs_shape, bt_shape, cl_shape):
        if len(q_shape) not in (3, 4) or len(kc_shape) != 4 or len(vc_shape) != 4:
            raise ValueError("PagedNSAKVInt4Attention expects rank-3/4 Q and rank-4 packed INT4 key/value caches")
        if len(ks_shape) not in (3, 4) or len(vs_shape) not in (3, 4):
            raise ValueError("PagedNSAKVInt4Attention expects rank-3/4 key_scales/value_scales")
        if len(bt_shape) != 2 or len(cl_shape) != 1:
            raise ValueError("PagedNSAKVInt4Attention expects rank-2 block_tables and rank-1 context_lens")
        b = int(q_shape[0])
        kvh = int(kc_shape[1])
        pk_d = int(kc_shape[3])
        pv_d = int(vc_shape[3])
        if int(bt_shape[0]) != b or int(cl_shape[0]) != b:
            raise ValueError("PagedNSAKVInt4Attention batch mismatch")
        if len(q_shape) == 4:
            qh, sq, hd = int(q_shape[1]), int(q_shape[2]), int(q_shape[3])
            vd = self.value_head_dim if self.value_head_dim > 0 else (hd if pv_d == pk_d else pv_d * 2)
            out_shape = (b, qh, sq, vd)
        else:
            sq = int(q_shape[1])
            hd = (int(q_shape[2]) // self.q_num_heads) if self.q_num_heads > 0 else (pk_d * 2)
            qh = self.q_num_heads if self.q_num_heads > 0 else (int(q_shape[2]) // hd)
            if qh <= 0 or int(q_shape[2]) != qh * hd:
                raise ValueError("PagedNSAKVInt4Attention 3D Q hidden size mismatch")
            vd = self.value_head_dim if self.value_head_dim > 0 else (hd if pv_d == pk_d else pv_d * 2)
            out_shape = (b, sq, qh * vd)
        if (hd + 1) // 2 != pk_d or (vd + 1) // 2 != pv_d:
            raise ValueError(f"PagedNSAKVInt4Attention packed dim mismatch: hd={hd} vs pk_d={pk_d}, vd={vd} vs pv_d={pv_d}")
        if self.kv_num_heads > 0 and self.kv_num_heads != kvh:
            raise ValueError("PagedNSAKVInt4Attention kv_num_heads mismatch")
        if qh <= 0 or kvh <= 0 or qh % kvh != 0:
            raise ValueError("PagedNSAKVInt4Attention q_heads must be divisible by kv_heads")
        return {
            "rank": len(q_shape),
            "batch": b,
            "q_heads": qh,
            "kv_heads": kvh,
            "q_seq": sq,
            "head_dim": hd,
            "v_dim": vd,
            "block_size": int(kc_shape[2]),
            "out_shape": out_shape,
        }

    def forward(
        self,
        Q: Tensor,
        key_cache_i4: Tensor,
        value_cache_i4: Tensor,
        key_scales: Tensor,
        value_scales: Tensor,
        block_tables: Tensor,
        context_lens: Tensor,
        key_summary: Tensor = None,
        value_summary: Tensor = None,
        attn_gate: Tensor = None,
        branch_gates: Tensor = None,
    ):
        info = self._resolve_shapes(
            Q.size, key_cache_i4.size, value_cache_i4.size,
            key_scales.size, value_scales.size, block_tables.size, context_lens.size,
        )
        out_dt = self.dtype or Q.dtype
        if (
            self._has_c_backend
            and out_dt in DTYPE_MAP
            and all(
                t is None or t.dtype in DTYPE_MAP
                for t in (Q, key_cache_i4, value_cache_i4, key_scales, value_scales, block_tables, context_lens, key_summary, value_summary, attn_gate, branch_gates)
            )
        ):
            null_p = ctypes.POINTER(CTensor)
            cq = self._borrow_ctensor(Q.data, Q.dtype)
            ckc = self._borrow_ctensor(key_cache_i4.data, key_cache_i4.dtype)
            cvc = self._borrow_ctensor(value_cache_i4.data, value_cache_i4.dtype)
            cks = self._borrow_ctensor(key_scales.data, key_scales.dtype)
            cvs = self._borrow_ctensor(value_scales.data, value_scales.dtype)
            cbt = self._borrow_ctensor(block_tables.data, block_tables.dtype)
            ccl = self._borrow_ctensor(context_lens.data, context_lens.dtype)
            cksum = self._borrow_ctensor(key_summary.data, key_summary.dtype) if key_summary is not None else null_p()
            cvsum = self._borrow_ctensor(value_summary.data, value_summary.dtype) if value_summary is not None else null_p()
            cg = self._borrow_ctensor(attn_gate.data, attn_gate.dtype) if attn_gate is not None else null_p()
            cbg = self._borrow_ctensor(branch_gates.data, branch_gates.dtype) if branch_gates is not None else null_p()
            y_arr, cy = self._alloc_output_ctensor(info["out_shape"], out_dt)
            self.lib.paged_nsa_kv_int4_attention_forward(
                cq, ckc, cvc, cks, cvs, cbt, ccl, cksum, cvsum, cg, cbg, cy,
                ctypes.c_int(info["q_heads"]),
                ctypes.c_int(info["kv_heads"]),
                ctypes.c_float(self.scale),
                ctypes.c_int(self.is_causal),
                ctypes.c_int(self.top_k_blocks),
                ctypes.c_int(self.init_blocks),
                ctypes.c_int(self.local_window_tokens),
                ctypes.c_int(self.gate_mode_code),
                ctypes.c_int(self.tc_mode_code),
                ctypes.c_int(self.use_hadamard),
                ctypes.c_int(info["v_dim"]),
                ctypes.c_float(self.cmp_weight),
                ctypes.c_float(self.softcap),
            )
            return {"tensor": Tensor(*info["out_shape"], dtype=out_dt, data=y_arr), "parameters": None}
        raise RuntimeError("PagedNSAKVInt4Attention requires compiled C/CUDA backend")

    def forward_(
        self,
        Q: Tensor_,
        key_cache_i4: Tensor_,
        value_cache_i4: Tensor_,
        key_scales: Tensor_,
        value_scales: Tensor_,
        block_tables: Tensor_,
        context_lens: Tensor_,
        key_summary: Tensor_ = None,
        value_summary: Tensor_ = None,
        attn_gate: Tensor_ = None,
        branch_gates: Tensor_ = None,
    ):
        _ = (key_summary, value_summary, attn_gate, branch_gates)
        info = self._resolve_shapes(
            Q.size, key_cache_i4.size, value_cache_i4.size,
            key_scales.size, value_scales.size, block_tables.size, context_lens.size,
        )
        return {"tensor": Tensor_(*info["out_shape"], dtype=self.dtype or Q.dtype), "parameters": None}
