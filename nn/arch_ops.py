import ctypes
import numpy as np
import onnx

import nn
from nn import CTensor, DTYPE_MAP, DTYPE_TO_NUMPY, Ops, Tensor, Tensor_, onnx_dtype_mapping
from nn.custom_ops import _extract_node_attributes


class FlashAttention(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        q_num_heads: int = 0,
        kv_num_heads: int = 0,
        scale: float | None = None,
        is_causal: int = 0,
        window_size: int = -1,
        softcap: float = 0.0,
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.q_num_heads = int(q_num_heads or 0)
        self.kv_num_heads = int(kv_num_heads or 0)
        self.scale = 0.0 if scale is None else float(scale)
        self.is_causal = int(bool(is_causal))
        self.window_size = -1 if window_size is None else int(window_size)
        self.softcap = 0.0 if softcap is None else float(softcap)
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "flash_attention_forward"):
            self.lib.flash_attention_forward.argtypes = [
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

    def _resolve_shapes(self, q_shape, k_shape, v_shape, past_k_shape=None, past_v_shape=None):
        rank = len(q_shape)
        if rank not in (3, 4) or len(k_shape) != rank or len(v_shape) != rank:
            raise ValueError(f"FlashAttention expects rank-3 or rank-4 Q/K/V, got {q_shape}, {k_shape}, {v_shape}")
        b = int(q_shape[0])
        if rank == 4:
            qh = int(q_shape[1])
            kvh = int(k_shape[1])
            qs = int(q_shape[2])
            ks = int(k_shape[2])
            hd = int(q_shape[3])
            vd = int(v_shape[3])
            if int(v_shape[1]) != kvh or int(v_shape[2]) != ks or int(k_shape[3]) != hd:
                raise ValueError("FlashAttention 4D K/V dimensions mismatch")
            out_shape = (b, qh, qs, vd)
        else:
            qh = self.q_num_heads if self.q_num_heads > 0 else 1
            kvh = self.kv_num_heads if self.kv_num_heads > 0 else qh
            qs = int(q_shape[1])
            ks = int(k_shape[1])
            if int(q_shape[2]) % qh != 0 or int(k_shape[2]) % kvh != 0 or int(v_shape[2]) % kvh != 0:
                raise ValueError("FlashAttention 3D hidden dimension not divisible by head count")
            hd = int(q_shape[2]) // qh
            if int(k_shape[2]) // kvh != hd or int(v_shape[1]) != ks:
                raise ValueError("FlashAttention 3D Q/K head_dim or K/V seq mismatch")
            vd = int(v_shape[2]) // kvh
            out_shape = (b, qs, qh * vd)

        if qh <= 0 or kvh <= 0 or qh % kvh != 0:
            raise ValueError(f"FlashAttention invalid head counts q={qh}, kv={kvh}")

        past_seq = 0
        if past_k_shape is not None:
            if len(past_k_shape) != 4 or int(past_k_shape[0]) != b or int(past_k_shape[1]) != kvh or int(past_k_shape[3]) != hd:
                raise ValueError(f"FlashAttention invalid past_key shape {past_k_shape}")
            past_seq = int(past_k_shape[2])
            if past_v_shape is not None and tuple(map(int, past_v_shape)) != (b, kvh, past_seq, vd):
                raise ValueError(f"FlashAttention invalid past_value shape {past_v_shape}")

        total_seq = past_seq + ks
        return {
            "rank": rank,
            "batch": b,
            "q_heads": qh,
            "kv_heads": kvh,
            "q_seq": qs,
            "cur_seq": ks,
            "past_seq": past_seq,
            "total_seq": total_seq,
            "head_dim": hd,
            "v_dim": vd,
            "out_shape": out_shape,
            "present_k_shape": (b, kvh, total_seq, hd),
            "present_v_shape": (b, kvh, total_seq, vd),
        }

    def _pack_outputs(self, y_t, pk_t, pv_t):
        if len(self.outputs) <= 1:
            return {"tensor": y_t, "parameters": None}
        outs = [y_t]
        if len(self.outputs) >= 2:
            outs.append(pk_t)
        if len(self.outputs) >= 3:
            outs.append(pv_t)
        return {"tensor": tuple(outs), "parameters": None}

    def forward(self, Q: Tensor, K: Tensor, V: Tensor, attn_bias: Tensor = None, past_key: Tensor = None, past_value: Tensor = None):
        info = self._resolve_shapes(
            Q.size,
            K.size,
            V.size,
            None if past_key is None else past_key.size,
            None if past_value is None else past_value.size,
        )
        out_dt = self.dtype or Q.dtype
        need_pk = len(self.outputs) >= 2 and bool(self.outputs[1])
        need_pv = len(self.outputs) >= 3 and bool(self.outputs[2])

        if (
            self._has_c_backend
            and Q.dtype in DTYPE_MAP
            and K.dtype in DTYPE_MAP
            and V.dtype in DTYPE_MAP
            and out_dt in DTYPE_MAP
            and (attn_bias is None or attn_bias.dtype in DTYPE_MAP)
            and (past_key is None or past_key.dtype in DTYPE_MAP)
            and (past_value is None or past_value.dtype in DTYPE_MAP)
        ):
            qc = self._borrow_ctensor(Q.data, Q.dtype)
            kc = self._borrow_ctensor(K.data, K.dtype)
            vc = self._borrow_ctensor(V.data, V.dtype)
            bc = self._borrow_ctensor(attn_bias.data, attn_bias.dtype) if attn_bias is not None else ctypes.POINTER(CTensor)()
            pkc = self._borrow_ctensor(past_key.data, past_key.dtype) if past_key is not None else ctypes.POINTER(CTensor)()
            pvc = self._borrow_ctensor(past_value.data, past_value.dtype) if past_value is not None else ctypes.POINTER(CTensor)()

            y_arr, yc = self._alloc_output_ctensor(info["out_shape"], out_dt)
            y_t = Tensor(*info["out_shape"], dtype=out_dt, data=y_arr)

            if need_pk:
                nk_arr, nkc = self._alloc_output_ctensor(info["present_k_shape"], K.dtype)
                nk_t = Tensor(*info["present_k_shape"], dtype=K.dtype, data=nk_arr)
            else:
                nkc = ctypes.POINTER(CTensor)()
                nk_t = None

            if need_pv:
                nv_arr, nvc = self._alloc_output_ctensor(info["present_v_shape"], V.dtype)
                nv_t = Tensor(*info["present_v_shape"], dtype=V.dtype, data=nv_arr)
            else:
                nvc = ctypes.POINTER(CTensor)()
                nv_t = None

            eff_scale = float(1.0 / np.sqrt(float(info["head_dim"])) if self.scale == 0.0 else self.scale)
            self.lib.flash_attention_forward(
                qc,
                kc,
                vc,
                bc,
                pkc,
                pvc,
                yc,
                nkc,
                nvc,
                ctypes.c_int(info["q_heads"]),
                ctypes.c_int(info["kv_heads"]),
                ctypes.c_float(eff_scale),
                ctypes.c_int(self.is_causal),
                ctypes.c_int(self.window_size),
                ctypes.c_float(self.softcap),
            )
            return self._pack_outputs(y_t, nk_t, nv_t)

        b = info["batch"]
        qh, kvh = info["q_heads"], info["kv_heads"]
        qs, ks, ps = info["q_seq"], info["cur_seq"], info["past_seq"]
        hd, vd = info["head_dim"], info["v_dim"]
        q_arr = np.asarray(nn.storage_to_onnx_array(Q.data, Q.dtype), dtype=np.float64)
        k_arr = np.asarray(nn.storage_to_onnx_array(K.data, K.dtype), dtype=np.float64)
        v_arr = np.asarray(nn.storage_to_onnx_array(V.data, V.dtype), dtype=np.float64)
        if info["rank"] == 3:
            q4 = q_arr.reshape(b, qs, qh, hd).transpose(0, 2, 1, 3)
            k4 = k_arr.reshape(b, ks, kvh, hd).transpose(0, 2, 1, 3)
            v4 = v_arr.reshape(b, ks, kvh, vd).transpose(0, 2, 1, 3)
        else:
            q4, k4, v4 = q_arr, k_arr, v_arr
        if past_key is not None:
            pk4 = np.asarray(nn.storage_to_onnx_array(past_key.data, past_key.dtype), dtype=np.float64)
            k4 = np.concatenate([pk4, k4], axis=2)
        if past_value is not None:
            pv4 = np.asarray(nn.storage_to_onnx_array(past_value.data, past_value.dtype), dtype=np.float64)
            v4 = np.concatenate([pv4, v4], axis=2)

        rep = qh // kvh
        k_exp = np.repeat(k4, rep, axis=1) if rep > 1 else k4
        v_exp = np.repeat(v4, rep, axis=1) if rep > 1 else v4
        sc = (1.0 / np.sqrt(float(hd))) if self.scale == 0.0 else float(self.scale)
        scores = np.matmul(q4, np.swapaxes(k_exp, -1, -2)) * sc
        if self.softcap > 0.0:
            scores = self.softcap * np.tanh(scores / self.softcap)
        ts = ps + ks
        if self.is_causal or self.window_size >= 0:
            q_pos = (ps + np.arange(qs))[:, None]
            k_pos = np.arange(ts)[None, :]
            mask = np.zeros((qs, ts), dtype=bool)
            if self.is_causal:
                mask |= k_pos > q_pos
            if self.window_size >= 0:
                mask |= k_pos < (q_pos - self.window_size)
            scores = np.where(mask[None, None, :, :], -np.inf, scores)
        if attn_bias is not None:
            b_raw = nn.storage_to_onnx_array(attn_bias.data, attn_bias.dtype)
            if attn_bias.dtype == "bool":
                scores = np.where(np.asarray(b_raw, dtype=bool), scores, -np.inf)
            else:
                scores = scores + np.asarray(b_raw, dtype=np.float64)
        m_max = np.max(scores, axis=-1, keepdims=True)
        m_safe = np.where(np.isfinite(m_max), m_max, 0.0)
        exps = np.where(scores == -np.inf, 0.0, np.exp(scores - m_safe))
        denom = np.sum(exps, axis=-1, keepdims=True)
        probs = np.where(denom > 0.0, exps / np.where(denom > 0.0, denom, 1.0), 0.0)
        out4 = np.matmul(probs, v_exp)
        out_raw = out4.transpose(0, 2, 1, 3).reshape(info["out_shape"]) if info["rank"] == 3 else out4
        np_dt = DTYPE_TO_NUMPY.get(out_dt, np.float32)
        y_storage = nn.normalize_onnx_array_to_storage(out_raw.astype(np_dt), out_dt)
        y_t = Tensor(*info["out_shape"], dtype=out_dt, data=y_storage)
        nk_t = Tensor(*info["present_k_shape"], dtype=K.dtype, data=nn.normalize_onnx_array_to_storage(k4, K.dtype)) if need_pk else None
        nv_t = Tensor(*info["present_v_shape"], dtype=V.dtype, data=nn.normalize_onnx_array_to_storage(v4, V.dtype)) if need_pv else None
        return self._pack_outputs(y_t, nk_t, nv_t)

    def forward_(self, Q: Tensor_, K: Tensor_, V: Tensor_, attn_bias: Tensor_ = None, past_key: Tensor_ = None, past_value: Tensor_ = None):
        info = self._resolve_shapes(
            Q.size,
            K.size,
            V.size,
            None if past_key is None else past_key.size,
            None if past_value is None else past_value.size,
        )
        out_dt = self.dtype or Q.dtype
        y_m = Tensor_(*info["out_shape"], dtype=out_dt)
        pk_m = Tensor_(*info["present_k_shape"], dtype=K.dtype) if len(self.outputs) >= 2 else None
        pv_m = Tensor_(*info["present_v_shape"], dtype=V.dtype) if len(self.outputs) >= 3 else None
        return self._pack_outputs(y_m, pk_m, pv_m)


class MambaSelectiveScan(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        delta_softplus: int = 1,
        channel_last: int = 0,
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.delta_softplus = int(bool(delta_softplus))
        self.channel_last = int(bool(channel_last))
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "mamba_selective_scan_forward"):
            self.lib.mamba_selective_scan_forward.argtypes = [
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
            ]
            self._has_c_backend = True

    def _resolve_shapes(self, u_shape, dt_shape, a_shape, b_shape, c_shape, past_shape=None):
        if len(u_shape) != 3 or tuple(map(int, u_shape)) != tuple(map(int, dt_shape)):
            raise ValueError(f"MambaSelectiveScan u {u_shape} and delta {dt_shape} must match rank-3 shape")
        if len(a_shape) != 2:
            raise ValueError(f"MambaSelectiveScan A must be rank-2 (D, N), got {a_shape}")
        b_sz = int(u_shape[0])
        d_sz = int(u_shape[2]) if self.channel_last else int(u_shape[1])
        l_sz = int(u_shape[1]) if self.channel_last else int(u_shape[2])
        n_sz = int(a_shape[1])
        if int(a_shape[0]) != d_sz:
            raise ValueError(f"MambaSelectiveScan A dim0 {a_shape[0]} != D {d_sz}")
        if len(b_shape) not in (3, 4) or tuple(map(int, b_shape)) != tuple(map(int, c_shape)):
            raise ValueError(f"MambaSelectiveScan B {b_shape} and C {c_shape} must match rank 3 or 4")
        state_shape = (b_sz, d_sz, n_sz)
        if past_shape is not None and tuple(map(int, past_shape)) != state_shape:
            raise ValueError(f"MambaSelectiveScan past_state {past_shape} != {state_shape}")
        return tuple(map(int, u_shape)), state_shape, b_sz, d_sz, l_sz, n_sz

    def _pack_outputs(self, out_t, state_t):
        if len(self.outputs) <= 1:
            return {"tensor": out_t, "parameters": None}
        return {"tensor": (out_t, state_t), "parameters": None}

    def forward(
        self,
        u: Tensor,
        delta: Tensor,
        A: Tensor,
        B_ssm: Tensor,
        C_ssm: Tensor,
        D_skip: Tensor = None,
        z: Tensor = None,
        delta_bias: Tensor = None,
        past_state: Tensor = None,
    ):
        out_shape, state_shape, b_sz, d_sz, l_sz, n_sz = self._resolve_shapes(
            u.size,
            delta.size,
            A.size,
            B_ssm.size,
            C_ssm.size,
            None if past_state is None else past_state.size,
        )
        out_dt = self.dtype or u.dtype
        need_state = len(self.outputs) >= 2 and bool(self.outputs[1])

        all_opt_ok = all(
            t is None or t.dtype in DTYPE_MAP
            for t in (D_skip, z, delta_bias, past_state)
        )
        if (
            self._has_c_backend
            and all_opt_ok
            and all(t.dtype in DTYPE_MAP for t in (u, delta, A, B_ssm, C_ssm))
            and out_dt in DTYPE_MAP
        ):
            uc = self._borrow_ctensor(u.data, u.dtype)
            dtc = self._borrow_ctensor(delta.data, delta.dtype)
            ac = self._borrow_ctensor(A.data, A.dtype)
            bc = self._borrow_ctensor(B_ssm.data, B_ssm.dtype)
            cc = self._borrow_ctensor(C_ssm.data, C_ssm.dtype)
            dc = self._borrow_ctensor(D_skip.data, D_skip.dtype) if D_skip is not None else ctypes.POINTER(CTensor)()
            zc = self._borrow_ctensor(z.data, z.dtype) if z is not None else ctypes.POINTER(CTensor)()
            dbc = self._borrow_ctensor(delta_bias.data, delta_bias.dtype) if delta_bias is not None else ctypes.POINTER(CTensor)()
            psc = self._borrow_ctensor(past_state.data, past_state.dtype) if past_state is not None else ctypes.POINTER(CTensor)()

            out_arr, out_c = self._alloc_output_ctensor(out_shape, out_dt)
            out_t = Tensor(*out_shape, dtype=out_dt, data=out_arr)

            if need_state:
                st_dt = past_state.dtype if past_state is not None else out_dt
                st_arr, st_c = self._alloc_output_ctensor(state_shape, st_dt)
                st_t = Tensor(*state_shape, dtype=st_dt, data=st_arr)
            else:
                st_c = ctypes.POINTER(CTensor)()
                st_t = None

            self.lib.mamba_selective_scan_forward(
                uc,
                dtc,
                ac,
                bc,
                cc,
                dc,
                zc,
                dbc,
                psc,
                out_c,
                st_c,
                ctypes.c_int(self.delta_softplus),
                ctypes.c_int(self.channel_last),
            )
            return self._pack_outputs(out_t, st_t)

        u_a = np.asarray(nn.storage_to_onnx_array(u.data, u.dtype), dtype=np.float64)
        dt_a = np.asarray(nn.storage_to_onnx_array(delta.data, delta.dtype), dtype=np.float64)
        a_a = np.asarray(nn.storage_to_onnx_array(A.data, A.dtype), dtype=np.float64)
        b_a = np.asarray(nn.storage_to_onnx_array(B_ssm.data, B_ssm.dtype), dtype=np.float64)
        c_a = np.asarray(nn.storage_to_onnx_array(C_ssm.data, C_ssm.dtype), dtype=np.float64)
        if self.channel_last:
            u_a = np.swapaxes(u_a, 1, 2)
            dt_a = np.swapaxes(dt_a, 1, 2)
            b_a = np.swapaxes(b_a, 1, 2) if b_a.ndim == 3 else np.moveaxis(b_a, 1, -1)
            c_a = np.swapaxes(c_a, 1, 2) if c_a.ndim == 3 else np.moveaxis(c_a, 1, -1)

        if delta_bias is not None:
            dt_a = dt_a + np.asarray(nn.storage_to_onnx_array(delta_bias.data, delta_bias.dtype), dtype=np.float64)[None, :, None]
        if self.delta_softplus:
            dt_a = np.maximum(dt_a, 0.0) + np.log1p(np.exp(-np.abs(dt_a)))

        if b_a.ndim == 3:
            b_exp = np.broadcast_to(b_a[:, None, :, :], (b_sz, d_sz, n_sz, l_sz))
            c_exp = np.broadcast_to(c_a[:, None, :, :], (b_sz, d_sz, n_sz, l_sz))
        else:
            g_cnt = b_a.shape[1]
            b_exp = np.repeat(b_a, d_sz // g_cnt, axis=1)
            c_exp = np.repeat(c_a, d_sz // g_cnt, axis=1)

        h = (
            np.asarray(nn.storage_to_onnx_array(past_state.data, past_state.dtype), dtype=np.float64).copy()
            if past_state is not None
            else np.zeros(state_shape, dtype=np.float64)
        )
        y_bdl = np.zeros((b_sz, d_sz, l_sz), dtype=np.float64)
        d_vec = np.asarray(nn.storage_to_onnx_array(D_skip.data, D_skip.dtype), dtype=np.float64) if D_skip is not None else None

        for t_i in range(l_sz):
            dt_t = dt_a[:, :, t_i:t_i + 1]
            u_t = u_a[:, :, t_i:t_i + 1]
            h = np.exp(dt_t * a_a[None, :, :]) * h + (dt_t * u_t) * b_exp[:, :, :, t_i]
            yt = np.sum(h * c_exp[:, :, :, t_i], axis=-1)
            if d_vec is not None:
                yt = yt + d_vec[None, :] * u_a[:, :, t_i]
            y_bdl[:, :, t_i] = yt

        if z is not None:
            z_a = np.asarray(nn.storage_to_onnx_array(z.data, z.dtype), dtype=np.float64)
            if self.channel_last:
                z_a = np.swapaxes(z_a, 1, 2)
            y_bdl = y_bdl * (z_a / (1.0 + np.exp(-np.clip(z_a, -100.0, 100.0))))

        out_raw = np.swapaxes(y_bdl, 1, 2) if self.channel_last else y_bdl
        np_dt = DTYPE_TO_NUMPY.get(out_dt, np.float32)
        out_storage = nn.normalize_onnx_array_to_storage(out_raw.astype(np_dt), out_dt)
        out_t = Tensor(*out_shape, dtype=out_dt, data=out_storage)
        st_dt = past_state.dtype if past_state is not None else out_dt
        st_t = Tensor(*state_shape, dtype=st_dt, data=nn.normalize_onnx_array_to_storage(h.astype(DTYPE_TO_NUMPY.get(st_dt, np.float32)), st_dt)) if need_state else None
        return self._pack_outputs(out_t, st_t)

    def forward_(
        self,
        u: Tensor_,
        delta: Tensor_,
        A: Tensor_,
        B_ssm: Tensor_,
        C_ssm: Tensor_,
        D_skip: Tensor_ = None,
        z: Tensor_ = None,
        delta_bias: Tensor_ = None,
        past_state: Tensor_ = None,
    ):
        out_shape, state_shape, _, _, _, _ = self._resolve_shapes(
            u.size,
            delta.size,
            A.size,
            B_ssm.size,
            C_ssm.size,
            None if past_state is None else past_state.size,
        )
        out_dt = self.dtype or u.dtype
        out_m = Tensor_(*out_shape, dtype=out_dt)
        st_dt = past_state.dtype if past_state is not None else out_dt
        st_m = Tensor_(*state_shape, dtype=st_dt) if len(self.outputs) >= 2 else None
        return self._pack_outputs(out_m, st_m)




GDN_TC_MODES = {
    "auto": 0,
    "scalar_seq": 1,
    "wy_fp16_tc": 2,
    "wy_bf16_tc": 3,
    "wy_fp32": 4,
}

GDN_TC_MODE_NAMES = {v: k for k, v in GDN_TC_MODES.items()}


def resolve_gdn_tc_mode_code(tc_mode: str | int) -> int:
    if isinstance(tc_mode, (int, np.integer)):
        code = int(tc_mode)
        if code not in GDN_TC_MODE_NAMES:
            raise ValueError(f"Unsupported GatedDeltaNet tc_mode code: {code}")
        return code
    key = str(tc_mode).strip().lower()
    if key not in GDN_TC_MODES:
        raise ValueError(f"Unsupported GatedDeltaNet tc_mode {tc_mode!r}; valid: {sorted(GDN_TC_MODES)}")
    return GDN_TC_MODES[key]


class GatedDeltaNet(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_kernel: int = 4,
        rms_eps: float = 1e-6,
        chunk_size: int = 64,
        tc_mode: str | int = "auto",
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.num_k_heads = int(num_k_heads)
        self.num_v_heads = int(num_v_heads)
        self.head_k_dim = int(head_k_dim)
        self.head_v_dim = int(head_v_dim)
        self.conv_kernel = int(conv_kernel)
        self.rms_eps = float(rms_eps)
        raw_cs = int(chunk_size)
        self.chunk_size = 0 if raw_cs <= 0 else max(16, min(128, ((raw_cs + 15) // 16) * 16))
        self.tc_mode_code = resolve_gdn_tc_mode_code(tc_mode)
        self.tc_mode = GDN_TC_MODE_NAMES[self.tc_mode_code]
        self.dtype = dtype
        self.version = str(version)
        if (
            self.num_k_heads <= 0
            or self.num_v_heads <= 0
            or (self.num_v_heads % self.num_k_heads) != 0
            or self.head_k_dim <= 0
            or self.head_v_dim <= 0
            or self.conv_kernel <= 0
        ):
            raise ValueError("Invalid GatedDeltaNet head or kernel dimensions")
        self._has_c_backend = False
        self._has_wy_c_backend = False
        base_args = [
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
            ctypes.POINTER(CTensor),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
        ]
        if self.lib and hasattr(self.lib, "gated_deltanet_forward"):
            self.lib.gated_deltanet_forward.argtypes = base_args
            self._has_c_backend = True
        if self.lib and hasattr(self.lib, "gated_deltanet_chunk_wy_forward"):
            self.lib.gated_deltanet_chunk_wy_forward.argtypes = base_args + [ctypes.c_int, ctypes.c_int]
            self._has_wy_c_backend = True
            self._has_c_backend = True

    def _resolve_shapes(
        self,
        qkv_shape,
        z_shape,
        b_shape,
        a_shape,
        cw_shape,
        alog_shape,
        nw_shape,
        pconv_shape=None,
        pssm_shape=None,
    ):
        if len(qkv_shape) != 3 or len(z_shape) != 3 or len(b_shape) != 3 or len(a_shape) != 3:
            raise ValueError("GatedDeltaNet qkv, z, b_gate, a_gate must be rank-3")
        b_sz, t_sz, c_qkv = int(qkv_shape[0]), int(qkv_shape[1]), int(qkv_shape[2])
        q_dim = self.num_k_heads * self.head_k_dim
        v_dim = self.num_v_heads * self.head_v_dim
        if c_qkv != (2 * q_dim + v_dim):
            raise ValueError(f"GatedDeltaNet qkv last dim {c_qkv} != {2 * q_dim + v_dim}")
        if tuple(map(int, z_shape)) != (b_sz, t_sz, v_dim):
            raise ValueError(f"GatedDeltaNet z shape {z_shape} != {(b_sz, t_sz, v_dim)}")
        if tuple(map(int, b_shape)) != (b_sz, t_sz, self.num_v_heads):
            raise ValueError(f"GatedDeltaNet b_gate shape {b_shape} invalid")
        if tuple(map(int, a_shape)) != (b_sz, t_sz, self.num_v_heads):
            raise ValueError(f"GatedDeltaNet a_gate shape {a_shape} invalid")
        kw = int(cw_shape[-1]) if len(cw_shape) >= 1 else self.conv_kernel
        if kw != self.conv_kernel or int(np.prod(cw_shape)) != c_qkv * kw:
            raise ValueError(f"GatedDeltaNet conv_weight shape {cw_shape} mismatch")
        if int(np.prod(alog_shape)) < self.num_v_heads or int(np.prod(nw_shape)) < self.head_v_dim:
            raise ValueError("GatedDeltaNet A_log or norm_weight size mismatch")
        st_len = max(0, kw - 1)
        conv_st_shape = (b_sz, c_qkv, st_len)
        ssm_st_shape = (b_sz, self.num_v_heads, self.head_k_dim, self.head_v_dim)
        if pconv_shape is not None and tuple(map(int, pconv_shape)) != conv_st_shape:
            raise ValueError(f"GatedDeltaNet past_conv_state {pconv_shape} != {conv_st_shape}")
        if pssm_shape is not None and tuple(map(int, pssm_shape)) != ssm_st_shape:
            raise ValueError(f"GatedDeltaNet past_ssm_state {pssm_shape} != {ssm_st_shape}")
        return (b_sz, t_sz, v_dim), conv_st_shape, ssm_st_shape

    def _pack_outputs(self, out_t, conv_t, ssm_t):
        if len(self.outputs) <= 1:
            return {"tensor": out_t, "parameters": None}
        if len(self.outputs) == 2:
            return {"tensor": (out_t, conv_t), "parameters": None}
        return {"tensor": (out_t, conv_t, ssm_t), "parameters": None}

    def forward(
        self,
        qkv: Tensor,
        z: Tensor,
        b_gate: Tensor,
        a_gate: Tensor,
        conv_weight: Tensor,
        conv_bias: Tensor = None,
        A_log: Tensor = None,
        dt_bias: Tensor = None,
        norm_weight: Tensor = None,
        past_conv_state: Tensor = None,
        past_ssm_state: Tensor = None,
    ):
        if A_log is None or norm_weight is None:
            raise ValueError("GatedDeltaNet requires A_log and norm_weight tensors")
        out_shape, conv_st_shape, ssm_st_shape = self._resolve_shapes(
            qkv.size,
            z.size,
            b_gate.size,
            a_gate.size,
            conv_weight.size,
            A_log.size,
            norm_weight.size,
            None if past_conv_state is None else past_conv_state.size,
            None if past_ssm_state is None else past_ssm_state.size,
        )
        out_dt = self.dtype or qkv.dtype
        conv_dt = past_conv_state.dtype if past_conv_state is not None else out_dt
        ssm_dt = past_ssm_state.dtype if past_ssm_state is not None else "float32"
        need_conv = len(self.outputs) >= 2 and bool(self.outputs[1])
        need_ssm = len(self.outputs) >= 3 and bool(self.outputs[2])

        all_ok = (
            self._has_c_backend
            and out_dt in DTYPE_MAP
            and conv_dt in DTYPE_MAP
            and ssm_dt in DTYPE_MAP
            and all(
                t is None or t.dtype in DTYPE_MAP
                for t in (qkv, z, b_gate, a_gate, conv_weight, conv_bias, A_log, dt_bias, norm_weight, past_conv_state, past_ssm_state)
            )
        )
        if all_ok:
            null_p = ctypes.POINTER(CTensor)
            c_qkv = self._borrow_ctensor(qkv.data, qkv.dtype)
            c_z = self._borrow_ctensor(z.data, z.dtype)
            c_bg = self._borrow_ctensor(b_gate.data, b_gate.dtype)
            c_ag = self._borrow_ctensor(a_gate.data, a_gate.dtype)
            c_cw = self._borrow_ctensor(conv_weight.data, conv_weight.dtype)
            c_cb = self._borrow_ctensor(conv_bias.data, conv_bias.dtype) if conv_bias is not None else null_p()
            c_al = self._borrow_ctensor(A_log.data, A_log.dtype)
            c_dtb = self._borrow_ctensor(dt_bias.data, dt_bias.dtype) if dt_bias is not None else null_p()
            c_nw = self._borrow_ctensor(norm_weight.data, norm_weight.dtype)
            c_pc = self._borrow_ctensor(past_conv_state.data, past_conv_state.dtype) if past_conv_state is not None else null_p()
            c_ps = self._borrow_ctensor(past_ssm_state.data, past_ssm_state.dtype) if past_ssm_state is not None else null_p()

            out_arr, c_out = self._alloc_output_ctensor(out_shape, out_dt)
            out_t = Tensor(*out_shape, dtype=out_dt, data=out_arr)
            if need_conv:
                nc_arr, c_nc = self._alloc_output_ctensor(conv_st_shape, conv_dt)
                conv_t = Tensor(*conv_st_shape, dtype=conv_dt, data=nc_arr)
            else:
                c_nc, conv_t = null_p(), None
            if need_ssm:
                ns_arr, c_ns = self._alloc_output_ctensor(ssm_st_shape, ssm_dt)
                ssm_t = Tensor(*ssm_st_shape, dtype=ssm_dt, data=ns_arr)
            else:
                c_ns, ssm_t = null_p(), None

            if self._has_wy_c_backend:
                self.lib.gated_deltanet_chunk_wy_forward(
                    c_qkv, c_z, c_bg, c_ag, c_cw, c_cb, c_al, c_dtb, c_nw, c_pc, c_ps,
                    c_out, c_nc, c_ns,
                    ctypes.c_int(self.num_k_heads),
                    ctypes.c_int(self.num_v_heads),
                    ctypes.c_int(self.head_k_dim),
                    ctypes.c_int(self.head_v_dim),
                    ctypes.c_int(self.conv_kernel),
                    ctypes.c_float(self.rms_eps),
                    ctypes.c_int(self.chunk_size),
                    ctypes.c_int(self.tc_mode_code),
                )
            else:
                self.lib.gated_deltanet_forward(
                    c_qkv, c_z, c_bg, c_ag, c_cw, c_cb, c_al, c_dtb, c_nw, c_pc, c_ps,
                    c_out, c_nc, c_ns,
                    ctypes.c_int(self.num_k_heads),
                    ctypes.c_int(self.num_v_heads),
                    ctypes.c_int(self.head_k_dim),
                    ctypes.c_int(self.head_v_dim),
                    ctypes.c_int(self.conv_kernel),
                    ctypes.c_float(self.rms_eps),
                )
            return self._pack_outputs(out_t, conv_t, ssm_t)

        qkv_a = np.asarray(nn.storage_to_onnx_array(qkv.data, qkv.dtype), dtype=np.float64)
        z_a = np.asarray(nn.storage_to_onnx_array(z.data, z.dtype), dtype=np.float64)
        bg_a = np.asarray(nn.storage_to_onnx_array(b_gate.data, b_gate.dtype), dtype=np.float64)
        ag_a = np.asarray(nn.storage_to_onnx_array(a_gate.data, a_gate.dtype), dtype=np.float64)
        cw_a = np.asarray(nn.storage_to_onnx_array(conv_weight.data, conv_weight.dtype), dtype=np.float64).reshape(-1, self.conv_kernel)
        cb_a = np.asarray(nn.storage_to_onnx_array(conv_bias.data, conv_bias.dtype), dtype=np.float64).reshape(-1) if conv_bias is not None else np.zeros((qkv_a.shape[2],), dtype=np.float64)
        al_a = np.asarray(nn.storage_to_onnx_array(A_log.data, A_log.dtype), dtype=np.float64).reshape(self.num_v_heads)
        dtb_a = np.asarray(nn.storage_to_onnx_array(dt_bias.data, dt_bias.dtype), dtype=np.float64).reshape(self.num_v_heads) if dt_bias is not None else np.zeros((self.num_v_heads,), dtype=np.float64)
        nw_a = np.asarray(nn.storage_to_onnx_array(norm_weight.data, norm_weight.dtype), dtype=np.float64).reshape(self.head_v_dim)

        b_sz, t_sz, c_dim = qkv_a.shape
        st_len = max(0, self.conv_kernel - 1)
        pconv_a = (
            np.asarray(nn.storage_to_onnx_array(past_conv_state.data, past_conv_state.dtype), dtype=np.float64)
            if past_conv_state is not None
            else np.zeros(conv_st_shape, dtype=np.float64)
        )
        qkv_bct = np.swapaxes(qkv_a, 1, 2)
        padded = np.concatenate([pconv_a, qkv_bct], axis=2) if st_len > 0 else qkv_bct
        nconv_a = padded[:, :, t_sz : t_sz + st_len].copy() if st_len > 0 else np.zeros(conv_st_shape, dtype=np.float64)
        conv_out = np.zeros_like(qkv_bct)
        for j in range(self.conv_kernel):
            conv_out += padded[:, :, j : j + t_sz] * cw_a[None, :, j : j + 1]
        conv_out += cb_a[None, :, None]
        conv_act = np.swapaxes(conv_out / (1.0 + np.exp(-np.clip(conv_out, -100.0, 100.0))), 1, 2)

        q_dim = self.num_k_heads * self.head_k_dim
        q_raw = conv_act[:, :, :q_dim].reshape(b_sz, t_sz, self.num_k_heads, self.head_k_dim)
        k_raw = conv_act[:, :, q_dim : 2 * q_dim].reshape(b_sz, t_sz, self.num_k_heads, self.head_k_dim)
        v_raw = conv_act[:, :, 2 * q_dim :].reshape(b_sz, t_sz, self.num_v_heads, self.head_v_dim)
        q_hat = (q_raw / np.sqrt(np.sum(q_raw * q_raw, axis=-1, keepdims=True) + self.rms_eps)) * (1.0 / np.sqrt(float(self.head_k_dim)))
        k_hat = k_raw / np.sqrt(np.sum(k_raw * k_raw, axis=-1, keepdims=True) + self.rms_eps)
        group = self.num_v_heads // self.num_k_heads
        if group > 1:
            q_hat = np.repeat(q_hat, group, axis=2)
            k_hat = np.repeat(k_hat, group, axis=2)

        beta = 1.0 / (1.0 + np.exp(-np.clip(bg_a, -100.0, 100.0)))
        a_sum = ag_a + dtb_a[None, None, :]
        sp = np.maximum(a_sum, 0.0) + np.log1p(np.exp(-np.abs(a_sum)))
        alpha = np.exp(-np.exp(al_a)[None, None, :] * sp)

        S = (
            np.asarray(nn.storage_to_onnx_array(past_ssm_state.data, past_ssm_state.dtype), dtype=np.float64).copy()
            if past_ssm_state is not None
            else np.zeros(ssm_st_shape, dtype=np.float64)
        )
        out_heads = np.zeros((b_sz, t_sz, self.num_v_heads, self.head_v_dim), dtype=np.float64)
        for ti in range(t_sz):
            S = S * alpha[:, ti, :, None, None]
            kv_mem = np.einsum("bhdm,bhd->bhm", S, k_hat[:, ti])
            delta = beta[:, ti, :, None] * (v_raw[:, ti] - kv_mem)
            S = S + k_hat[:, ti, :, :, None] * delta[:, :, None, :]
            out_heads[:, ti] = np.einsum("bhdm,bhd->bhm", S, q_hat[:, ti])

        inv_rms = 1.0 / np.sqrt(np.mean(out_heads * out_heads, axis=-1, keepdims=True) + self.rms_eps)
        z_h = z_a.reshape(b_sz, t_sz, self.num_v_heads, self.head_v_dim)
        z_silu = z_h / (1.0 + np.exp(-np.clip(z_h, -100.0, 100.0)))
        y_raw = ((out_heads * inv_rms) * nw_a[None, None, None, :] * z_silu).reshape(out_shape)

        out_t = Tensor(*out_shape, dtype=out_dt, data=nn.normalize_onnx_array_to_storage(y_raw.astype(DTYPE_TO_NUMPY.get(out_dt, np.float32)), out_dt))
        conv_t = (
            Tensor(*conv_st_shape, dtype=conv_dt, data=nn.normalize_onnx_array_to_storage(nconv_a.astype(DTYPE_TO_NUMPY.get(conv_dt, np.float32)), conv_dt))
            if need_conv
            else None
        )
        ssm_t = (
            Tensor(*ssm_st_shape, dtype=ssm_dt, data=nn.normalize_onnx_array_to_storage(S.astype(DTYPE_TO_NUMPY.get(ssm_dt, np.float32)), ssm_dt))
            if need_ssm
            else None
        )
        return self._pack_outputs(out_t, conv_t, ssm_t)

    def forward_(
        self,
        qkv: Tensor_,
        z: Tensor_,
        b_gate: Tensor_,
        a_gate: Tensor_,
        conv_weight: Tensor_,
        conv_bias: Tensor_ = None,
        A_log: Tensor_ = None,
        dt_bias: Tensor_ = None,
        norm_weight: Tensor_ = None,
        past_conv_state: Tensor_ = None,
        past_ssm_state: Tensor_ = None,
    ):
        out_shape, conv_st_shape, ssm_st_shape = self._resolve_shapes(
            qkv.size,
            z.size,
            b_gate.size,
            a_gate.size,
            conv_weight.size,
            A_log.size,
            norm_weight.size,
            None if past_conv_state is None else past_conv_state.size,
            None if past_ssm_state is None else past_ssm_state.size,
        )
        out_dt = self.dtype or qkv.dtype
        conv_dt = past_conv_state.dtype if past_conv_state is not None else out_dt
        ssm_dt = past_ssm_state.dtype if past_ssm_state is not None else "float32"
        out_m = Tensor_(*out_shape, dtype=out_dt)
        conv_m = Tensor_(*conv_st_shape, dtype=conv_dt) if len(self.outputs) >= 2 else None
        ssm_m = Tensor_(*ssm_st_shape, dtype=ssm_dt) if len(self.outputs) >= 3 else None
        return self._pack_outputs(out_m, conv_m, ssm_m)


def _infer_node_out_dtype(node, ctx) -> str:
    for out_na in node.output:
        if out_na and out_na in ctx.dtype_map:
            return onnx_dtype_mapping.get(ctx.dtype_map[out_na], "float32")
    for in_na in node.input:
        if in_na and in_na in ctx.dtype_map:
            return onnx_dtype_mapping.get(ctx.dtype_map[in_na], "float32")
    return "float32"


def _make_flash_attn_from_node(node, ctx):
    attrs = _extract_node_attributes(node)
    qh = int(attrs.get("q_num_heads", attrs.get("num_heads", 0)))
    kvh = int(attrs.get("kv_num_heads", qh))
    is_causal = int(attrs.get("is_causal", attrs.get("unidirectional", 0)))
    win = int(attrs.get("window_size", attrs.get("local_window_size", -1)))
    scale = float(attrs.get("scale", 0.0))
    softcap = float(attrs.get("softcap", 0.0))
    op = FlashAttention(
        list(node.input),
        list(node.output),
        q_num_heads=qh,
        kv_num_heads=kvh,
        scale=scale,
        is_causal=is_causal,
        window_size=win,
        softcap=softcap,
        dtype=_infer_node_out_dtype(node, ctx),
    )
    if node.name:
        op.name = node.name
    return op


def _make_mamba_ssm_from_node(node, ctx):
    attrs = _extract_node_attributes(node)
    op = MambaSelectiveScan(
        list(node.input),
        list(node.output),
        delta_softplus=int(attrs.get("delta_softplus", 1)),
        channel_last=int(attrs.get("channel_last", 0)),
        dtype=_infer_node_out_dtype(node, ctx),
    )
    if node.name:
        op.name = node.name
    return op


def _make_ms_rope_from_node(node, ctx):
    attrs = _extract_node_attributes(node)
    ins = list(node.input)
    if len(ins) == 4:
        reordered = [ins[0], ins[2], ins[3], ins[1]]
    else:
        reordered = ins
    op = nn.Operators.RotaryEmbedding(
        reordered,
        list(node.output),
        num_heads=int(attrs.get("num_heads", 0)),
        rotary_embedding_dim=int(attrs.get("rotary_embedding_dim", 0)),
        interleaved=int(attrs.get("interleaved", 0)),
        dtype=_infer_node_out_dtype(node, ctx),
    )
    if node.name:
        op.name = node.name
    return op


def _make_ms_skip_norm_from_node(node, ctx, is_rms: bool):
    from nn.optimizer import FusedAddLayerNorm, FusedAddRMSNorm

    attrs = _extract_node_attributes(node)
    eps = float(attrs.get("epsilon", 1e-5))
    dt = _infer_node_out_dtype(node, ctx)
    outs = [node.output[0]]
    if len(node.output) >= 4 and node.output[3]:
        outs.append(node.output[3])
    if is_rms:
        op = FusedAddRMSNorm(list(node.input[:3]), outs, axis=-1, epsilon=eps, dtype=dt)
    else:
        op = FusedAddLayerNorm(list(node.input[:4]), outs, axis=-1, epsilon=eps, dtype=dt)
    if node.name:
        op.name = node.name
    return op




NSA_TC_MODE_AUTO = 0
NSA_TC_MODE_FP16_TC = 1
NSA_TC_MODE_BF16_TC = 2
NSA_TC_MODE_FP32 = 3

_NSA_TC_MODE_MAP = {
    "auto": NSA_TC_MODE_AUTO,
    "fp16_tc": NSA_TC_MODE_FP16_TC,
    "nsa_fp16_tc": NSA_TC_MODE_FP16_TC,
    "fp16": NSA_TC_MODE_FP16_TC,
    "bf16_tc": NSA_TC_MODE_BF16_TC,
    "nsa_bf16_tc": NSA_TC_MODE_BF16_TC,
    "bf16": NSA_TC_MODE_BF16_TC,
    "fp32": NSA_TC_MODE_FP32,
    "nsa_fp32": NSA_TC_MODE_FP32,
}

NSA_GATE_NONE = 0
NSA_GATE_SIGMOID = 1
NSA_GATE_SWISH = 2

_NSA_GATE_MODE_MAP = {
    "none": NSA_GATE_NONE,
    "": NSA_GATE_NONE,
    "sigmoid": NSA_GATE_SIGMOID,
    "swish": NSA_GATE_SWISH,
    "silu": NSA_GATE_SWISH,
}


def resolve_nsa_tc_mode_code(tc_mode) -> int:
    if isinstance(tc_mode, (int, np.integer)):
        code = int(tc_mode)
        if code in (NSA_TC_MODE_AUTO, NSA_TC_MODE_FP16_TC, NSA_TC_MODE_BF16_TC, NSA_TC_MODE_FP32):
            return code
        raise ValueError(f"Invalid NSA tc_mode integer code {tc_mode}")
    key = str(tc_mode).strip().lower()
    if key in _NSA_TC_MODE_MAP:
        return _NSA_TC_MODE_MAP[key]
    raise ValueError(f"Unsupported NSA tc_mode {tc_mode!r}")


def resolve_nsa_gate_mode_code(gate_mode) -> int:
    if gate_mode is None:
        return NSA_GATE_NONE
    if isinstance(gate_mode, (int, np.integer)):
        code = int(gate_mode)
        if code in (NSA_GATE_NONE, NSA_GATE_SIGMOID, NSA_GATE_SWISH):
            return code
        raise ValueError(f"Invalid NSA gate_mode integer code {gate_mode}")
    key = str(gate_mode).strip().lower()
    if key in _NSA_GATE_MODE_MAP:
        return _NSA_GATE_MODE_MAP[key]
    raise ValueError(f"Unsupported NSA gate_mode {gate_mode!r}")


def _nsa_quant_np(arr: np.ndarray, tc_code: int) -> np.ndarray:
    if tc_code == NSA_TC_MODE_FP16_TC:
        return arr.astype(np.float16).astype(np.float32)
    if tc_code == NSA_TC_MODE_BF16_TC:
        u16 = nn._encode_f32_to_bf16_uint16(arr.astype(np.float32))
        return (u16.astype(np.uint32) << 16).view(np.float32)
    return arr.astype(np.float32)


class NSABlockSparseAttention(Ops):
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
        block_size: int = 64,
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
        super().__init__(inputs, outputs)
        self.q_num_heads = int(q_num_heads or 0)
        self.kv_num_heads = int(kv_num_heads or 0)
        self.scale = 0.0 if scale is None else float(scale)
        self.is_causal = int(bool(is_causal))
        raw_bs = int(block_size) if int(block_size) > 0 else 64
        self.block_size = max(16, min(128, ((raw_bs + 15) // 16) * 16))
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
        if self.lib and hasattr(self.lib, "nsa_block_sparse_attention_forward"):
            self.lib.nsa_block_sparse_attention_forward.argtypes = [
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
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_int,
            ]
            self.lib.nsa_block_sparse_attention_forward.restype = None
            self._has_c_backend = True

    def _resolve_shapes(self, q_shape, k_shape, v_shape, pk_shape=None, pv_shape=None):
        _ = pv_shape
        if len(q_shape) not in (3, 4) or len(k_shape) != len(q_shape) or len(v_shape) != len(q_shape):
            raise ValueError("NSABlockSparseAttention expects matching rank-3 or rank-4 Q, K, V")
        b = int(q_shape[0])
        if len(q_shape) == 4:
            qh, sq, hd = int(q_shape[1]), int(q_shape[2]), int(q_shape[3])
            kvh, sk, khd = int(k_shape[1]), int(k_shape[2]), int(k_shape[3])
            vd = int(v_shape[3])
            if khd != hd:
                raise ValueError("NSABlockSparseAttention Q/K head_dim mismatch")
            out_shape = (b, qh, sq, vd)
        else:
            sq, sk = int(q_shape[1]), int(k_shape[1])
            qh = self.q_num_heads
            kvh = self.kv_num_heads if self.kv_num_heads > 0 else qh
            if qh <= 0 or kvh <= 0 or int(q_shape[2]) % qh != 0 or int(v_shape[2]) % kvh != 0:
                raise ValueError("NSABlockSparseAttention 3D layout requires valid q_num_heads/kv_num_heads")
            hd = int(q_shape[2]) // qh
            vd = int(v_shape[2]) // kvh
            if int(k_shape[2]) != kvh * hd:
                raise ValueError("NSABlockSparseAttention 3D K hidden size mismatch")
            out_shape = (b, sq, qh * vd)
        if qh <= 0 or kvh <= 0 or (qh % kvh) != 0:
            raise ValueError("NSABlockSparseAttention q_heads must be divisible by kv_heads")
        past_s = int(pk_shape[2]) if (pk_shape is not None and len(pk_shape) == 4) else 0
        tot_s = past_s + sk
        return {
            "rank": len(q_shape),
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
            "present_k_shape": (b, kvh, tot_s, hd),
            "present_v_shape": (b, kvh, tot_s, vd),
        }

    def _pack_outputs(self, y_t, pk_t, pv_t):
        n_out = len(self.outputs)
        if n_out <= 1:
            return {"tensor": y_t, "parameters": None}
        if n_out == 2:
            return {"tensor": [y_t, pk_t], "parameters": None}
        return {"tensor": [y_t, pk_t, pv_t], "parameters": None}

    def forward(
        self,
        Q: Tensor,
        K: Tensor,
        V: Tensor,
        attn_gate: Tensor = None,
        past_key: Tensor = None,
        past_value: Tensor = None,
        branch_gates: Tensor = None,
    ):
        info = self._resolve_shapes(
            Q.size,
            K.size,
            V.size,
            None if past_key is None else past_key.size,
            None if past_value is None else past_value.size,
        )
        out_dt = self.dtype or Q.dtype
        need_pk = len(self.outputs) >= 2
        need_pv = len(self.outputs) >= 3
        if (
            self._has_c_backend
            and out_dt in DTYPE_MAP
            and all(t is None or t.dtype in DTYPE_MAP for t in (Q, K, V, attn_gate, past_key, past_value, branch_gates))
        ):
            null_p = ctypes.POINTER(CTensor)
            cq = self._borrow_ctensor(Q.data, Q.dtype)
            ck = self._borrow_ctensor(K.data, K.dtype)
            cv = self._borrow_ctensor(V.data, V.dtype)
            cg = self._borrow_ctensor(attn_gate.data, attn_gate.dtype) if attn_gate is not None else null_p()
            cpk = self._borrow_ctensor(past_key.data, past_key.dtype) if past_key is not None else null_p()
            cpv = self._borrow_ctensor(past_value.data, past_value.dtype) if past_value is not None else null_p()
            cbg = self._borrow_ctensor(branch_gates.data, branch_gates.dtype) if branch_gates is not None else null_p()
            y_arr, cy = self._alloc_output_ctensor(info["out_shape"], out_dt)
            y_t = Tensor(*info["out_shape"], dtype=out_dt, data=y_arr)
            if need_pk:
                nk_arr, cnk = self._alloc_output_ctensor(info["present_k_shape"], K.dtype)
                nk_t = Tensor(*info["present_k_shape"], dtype=K.dtype, data=nk_arr)
            else:
                cnk, nk_t = null_p(), None
            if need_pv:
                nv_arr, cnv = self._alloc_output_ctensor(info["present_v_shape"], V.dtype)
                nv_t = Tensor(*info["present_v_shape"], dtype=V.dtype, data=nv_arr)
            else:
                cnv, nv_t = null_p(), None
            self.lib.nsa_block_sparse_attention_forward(
                cq, ck, cv, cg, cpk, cpv, cbg, cy, cnk, cnv,
                ctypes.c_int(info["q_heads"]),
                ctypes.c_int(info["kv_heads"]),
                ctypes.c_float(self.scale),
                ctypes.c_int(self.is_causal),
                ctypes.c_int(self.block_size),
                ctypes.c_int(self.top_k_blocks),
                ctypes.c_int(self.init_blocks),
                ctypes.c_int(self.local_window_tokens),
                ctypes.c_int(self.gate_mode_code),
                ctypes.c_int(self.tc_mode_code),
                ctypes.c_float(self.cmp_weight),
                ctypes.c_float(self.softcap),
                ctypes.c_int(0),
            )
            return self._pack_outputs(y_t, nk_t, nv_t)
        raise RuntimeError("NSABlockSparseAttention requires compiled C/CUDA backend")

    def forward_(
        self,
        Q: Tensor_,
        K: Tensor_,
        V: Tensor_,
        attn_gate: Tensor_ = None,
        past_key: Tensor_ = None,
        past_value: Tensor_ = None,
        branch_gates: Tensor_ = None,
    ):
        _ = (attn_gate, branch_gates)
        info = self._resolve_shapes(
            Q.size,
            K.size,
            V.size,
            None if past_key is None else past_key.size,
            None if past_value is None else past_value.size,
        )
        out_dt = self.dtype or Q.dtype
        y_m = Tensor_(*info["out_shape"], dtype=out_dt)
        nk_m = Tensor_(*info["present_k_shape"], dtype=K.dtype) if len(self.outputs) >= 2 else None
        nv_m = Tensor_(*info["present_v_shape"], dtype=V.dtype) if len(self.outputs) >= 3 else None
        return self._pack_outputs(y_m, nk_m, nv_m)


def _make_nsa_attn_from_node(node, ctx):
    attrs = _extract_node_attributes(node)
    qh = int(attrs.get("q_num_heads", attrs.get("num_heads", 0)))
    kvh = int(attrs.get("kv_num_heads", qh))
    op = NSABlockSparseAttention(
        list(node.input),
        list(node.output),
        q_num_heads=qh,
        kv_num_heads=kvh,
        scale=float(attrs.get("scale", 0.0)),
        is_causal=int(attrs.get("is_causal", 1)),
        block_size=int(attrs.get("block_size", 64)),
        top_k_blocks=int(attrs.get("top_k_blocks", 4)),
        init_blocks=int(attrs.get("init_blocks", 1)),
        local_window_tokens=int(attrs.get("local_window_tokens", 128)),
        gate_mode=attrs.get("gate_mode", 0),
        tc_mode=attrs.get("tc_mode", 0),
        cmp_weight=float(attrs.get("cmp_weight", 0.0)),
        softcap=float(attrs.get("softcap", 0.0)),
        dtype=_infer_node_out_dtype(node, ctx),
    )
    if node.name:
        op.name = node.name
    return op


_ARCH_FACTORY_MAP = {
    ("", "FlashAttention"): _make_flash_attn_from_node,
    ("", "NSABlockSparseAttention"): _make_nsa_attn_from_node,
    ("orin.arch", "NSABlockSparseAttention"): _make_nsa_attn_from_node,
    ("orin.arch", "FlashAttention"): _make_flash_attn_from_node,
    ("com.microsoft", "FlashAttention"): _make_flash_attn_from_node,
    ("com.microsoft", "MultiHeadAttention"): _make_flash_attn_from_node,
    ("com.microsoft", "GroupQueryAttention"): _make_flash_attn_from_node,
    ("", "MambaSelectiveScan"): _make_mamba_ssm_from_node,
    ("", "SelectiveScan"): _make_mamba_ssm_from_node,
    ("orin.arch", "MambaSelectiveScan"): _make_mamba_ssm_from_node,
    ("orin.arch", "SelectiveScan"): _make_mamba_ssm_from_node,
    ("mamba", "MambaSelectiveScan"): _make_mamba_ssm_from_node,
    ("mamba", "SelectiveScan"): _make_mamba_ssm_from_node,
    ("com.microsoft", "RotaryEmbedding"): _make_ms_rope_from_node,
    ("orin.arch", "RotaryEmbedding"): _make_ms_rope_from_node,
    ("com.microsoft", "SkipSimplifiedLayerNormalization"): lambda n, c: _make_ms_skip_norm_from_node(n, c, True),
    ("orin.arch", "SkipSimplifiedLayerNormalization"): lambda n, c: _make_ms_skip_norm_from_node(n, c, True),
    ("com.microsoft", "SkipLayerNormalization"): lambda n, c: _make_ms_skip_norm_from_node(n, c, False),
    ("orin.arch", "SkipLayerNormalization"): lambda n, c: _make_ms_skip_norm_from_node(n, c, False),
}


def lookup_arch_op_factory(domain: str, op_type: str, opset: int):
    (void_opset := opset)
    _ = void_opset
    factory = _ARCH_FACTORY_MAP.get((domain, op_type))
    if factory is not None:
        return factory, None
    return None, None
