from .common import *


class Attention(Ops):
    def __init__(
        self,
        inputs,
        outputs,
        q_num_heads=None,
        kv_num_heads=None,
        scale=None,
        is_causal=0,
        softmax_precision=None,
        softcap=None,
        qk_matmul_output_mode=0,
        left_window_size=None,
        right_window_size=None,
        dtype="float32",
        version="25",
    ):
        super().__init__(inputs, outputs)
        self.q_num_heads = None if q_num_heads is None else int(q_num_heads)
        self.kv_num_heads = None if kv_num_heads is None else int(kv_num_heads)
        self.scale = None if scale is None else float(scale)
        self.is_causal = int(is_causal or 0)
        self.softmax_precision = None if softmax_precision is None else int(softmax_precision)
        self.softcap = None if softcap is None else float(softcap)
        self.qk_matmul_output_mode = int(qk_matmul_output_mode or 0)
        self.left_window_size = None if left_window_size is None else int(left_window_size)
        self.right_window_size = None if right_window_size is None else int(right_window_size)
        if self.left_window_size is not None and self.left_window_size < -1:
            raise ValueError(f"left_window_size must be -1 or nonnegative, got {self.left_window_size}")
        if self.right_window_size is not None and self.right_window_size < -1:
            raise ValueError(f"right_window_size must be -1 or nonnegative, got {self.right_window_size}")
        self.dtype = dtype
        self.version = version
        self._has_attention_c_backend = False
        self._has_attention_ext_c_backend = False
        if self.lib:
            try:
                self.lib.attention_forward.argtypes = [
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
                self._has_attention_c_backend = True
            except AttributeError:
                self._has_attention_c_backend = False
            if hasattr(self.lib, "attention_ext_forward"):
                self.lib.attention_ext_forward.argtypes = [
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
                    ctypes.c_float,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                self._has_attention_ext_c_backend = True

    def _needs_aux_outputs(self):
        return any(bool(name) for name in list(self.outputs)[1:])

    def _resolve_shapes(self, q_shape, k_shape, v_shape, past_key_shape=None, past_value_shape=None, nonpad_shape=None):
        if len(q_shape) != len(k_shape) or len(q_shape) != len(v_shape) or len(q_shape) not in {3, 4}:
            raise ValueError(f"Attention expects Q/K/V to be all 3D or all 4D, got {q_shape}, {k_shape}, {v_shape}")
        batch_size = int(q_shape[0])
        if int(k_shape[0]) != batch_size or int(v_shape[0]) != batch_size:
            raise ValueError("Attention Q/K/V batch dimensions must match")

        input_rank = len(q_shape)
        validate_25 = int(self.version) >= 25 if str(self.version).isdigit() else False
        if validate_25 and input_rank == 4 and (self.q_num_heads is not None or self.kv_num_heads is not None):
            raise ValueError("q_num_heads and kv_num_heads must not be specified for 4D inputs")

        if input_rank == 3:
            if self.q_num_heads is None or self.kv_num_heads is None:
                raise ValueError("Attention requires q_num_heads and kv_num_heads for 3D Q/K/V")
            q_num_heads = int(self.q_num_heads)
            kv_num_heads = int(self.kv_num_heads)
            if q_num_heads <= 0 or kv_num_heads <= 0:
                raise ValueError("Attention q_num_heads and kv_num_heads must be positive")
            q_sequence_length = int(q_shape[1])
            kv_sequence_length = int(k_shape[1])
            if int(v_shape[1]) != kv_sequence_length:
                raise ValueError("Attention K and V sequence dimensions must match")
            if int(q_shape[2]) % q_num_heads != 0:
                raise ValueError("Attention Q hidden size must be divisible by q_num_heads")
            if int(k_shape[2]) % kv_num_heads != 0 or int(v_shape[2]) % kv_num_heads != 0:
                raise ValueError("Attention K/V hidden sizes must be divisible by kv_num_heads")
            head_size = int(q_shape[2]) // q_num_heads
            k_head_size = int(k_shape[2]) // kv_num_heads
            v_head_size = int(v_shape[2]) // kv_num_heads
            if head_size != k_head_size:
                raise ValueError("Attention Q and K head sizes must match")
            output_shape = (batch_size, q_sequence_length, q_num_heads * v_head_size)
        else:
            q_num_heads = int(q_shape[1])
            kv_num_heads = int(k_shape[1])
            q_sequence_length = int(q_shape[2])
            kv_sequence_length = int(k_shape[2])
            head_size = int(q_shape[3])
            if int(k_shape[3]) != head_size:
                raise ValueError("Attention Q and K head sizes must match")
            if int(v_shape[1]) != kv_num_heads or int(v_shape[2]) != kv_sequence_length:
                raise ValueError("Attention K and V head/sequence dimensions must match")
            v_head_size = int(v_shape[3])
            output_shape = (batch_size, q_num_heads, q_sequence_length, v_head_size)

        if q_num_heads <= 0 or kv_num_heads <= 0 or q_num_heads % kv_num_heads != 0:
            raise ValueError(f"Attention requires q_num_heads % kv_num_heads == 0, got {q_num_heads}/{kv_num_heads}")

        if nonpad_shape is not None:
            if past_key_shape is not None or past_value_shape is not None:
                raise ValueError("nonpad_kv_seqlen cannot be combined with past cache tensors")
            if len(nonpad_shape) != 1 or int(nonpad_shape[0]) != batch_size:
                raise ValueError(f"Attention nonpad_kv_seqlen shape must be ({batch_size},), got {nonpad_shape}")

        past_sequence_length = 0
        if past_key_shape is not None or past_value_shape is not None:
            if past_key_shape is None or past_value_shape is None:
                raise ValueError("Attention past_key and past_value must be provided together")
            expected_key_prefix = (batch_size, kv_num_heads)
            expected_value_prefix = (batch_size, kv_num_heads)
            if len(past_key_shape) != 4 or tuple(past_key_shape[:2]) != expected_key_prefix or int(past_key_shape[3]) != head_size:
                raise ValueError(f"Attention past_key shape is invalid: {past_key_shape}")
            if len(past_value_shape) != 4 or tuple(past_value_shape[:2]) != expected_value_prefix or int(past_value_shape[3]) != v_head_size:
                raise ValueError(f"Attention past_value shape is invalid: {past_value_shape}")
            if int(past_key_shape[2]) != int(past_value_shape[2]):
                raise ValueError("Attention past_key and past_value sequence dimensions must match")
            past_sequence_length = int(past_key_shape[2])

        total_sequence_length = past_sequence_length + kv_sequence_length
        present_key_shape = (batch_size, kv_num_heads, total_sequence_length, head_size)
        present_value_shape = (batch_size, kv_num_heads, total_sequence_length, v_head_size)
        qk_shape = (batch_size, q_num_heads, q_sequence_length, total_sequence_length)
        return {
            "input_rank": input_rank,
            "batch_size": batch_size,
            "q_num_heads": q_num_heads,
            "kv_num_heads": kv_num_heads,
            "q_sequence_length": q_sequence_length,
            "kv_sequence_length": kv_sequence_length,
            "total_sequence_length": total_sequence_length,
            "head_size": head_size,
            "v_head_size": v_head_size,
            "output_shape": output_shape,
            "present_key_shape": present_key_shape,
            "present_value_shape": present_value_shape,
            "qk_shape": qk_shape,
        }

    def _softmax_precision_dtype_code(self):
        if self.softmax_precision is None:
            return -1
        dt = nn.onnx_dtype_mapping.get(int(self.softmax_precision))
        return nn.DTYPE_MAP.get(dt, -1) if dt is not None else -1

    def _forward_ext_c(self, q, k, v, attn_mask, past_key, past_value, nonpad_kv_seqlen, layout):
        q_c = self._borrow_ctensor(q.data, q.dtype)
        k_c = self._borrow_ctensor(k.data, k.dtype)
        v_c = self._borrow_ctensor(v.data, v.dtype)
        mask_c = None if attn_mask is None else self._borrow_ctensor(attn_mask.data, attn_mask.dtype)
        pk_c = None if past_key is None else self._borrow_ctensor(past_key.data, past_key.dtype)
        pv_c = None if past_value is None else self._borrow_ctensor(past_value.data, past_value.dtype)
        nonpad_c = None if nonpad_kv_seqlen is None else self._borrow_ctensor(nonpad_kv_seqlen.data, nonpad_kv_seqlen.dtype)

        zero_y = q.data.size == 0 or layout["total_sequence_length"] == 0
        out_data, out_c = self._alloc_output_ctensor(layout["output_shape"], self.dtype, zero_init=zero_y)
        needs_aux = self._needs_aux_outputs()
        if needs_aux:
            pres_k_data, pres_k_c = self._alloc_output_ctensor(layout["present_key_shape"], k.dtype)
            pres_v_data, pres_v_c = self._alloc_output_ctensor(layout["present_value_shape"], v.dtype)
            qk_data, qk_c = self._alloc_output_ctensor(layout["qk_shape"], self.dtype)
        else:
            pres_k_data = pres_v_data = qk_data = None
            pres_k_c = pres_v_c = qk_c = None

        lw = -1 if self.left_window_size is None else int(self.left_window_size)
        rw = -1 if self.right_window_size is None else int(self.right_window_size)
        self.lib.attention_ext_forward(
            q_c,
            k_c,
            v_c,
            mask_c,
            pk_c,
            pv_c,
            nonpad_c,
            out_c,
            pres_k_c,
            pres_v_c,
            qk_c,
            ctypes.c_int(layout["q_num_heads"]),
            ctypes.c_int(layout["kv_num_heads"]),
            ctypes.c_float(-1.0 if self.scale is None else self.scale),
            ctypes.c_int(self.is_causal),
            ctypes.c_float(0.0 if self.softcap is None else self.softcap),
            ctypes.c_int(self._softmax_precision_dtype_code()),
            ctypes.c_int(self.qk_matmul_output_mode),
            ctypes.c_int(lw),
            ctypes.c_int(rw),
        )
        y_tensor = Tensor(*layout["output_shape"], dtype=self.dtype, data=out_data)
        if not needs_aux:
            return y_tensor
        return [
            y_tensor,
            Tensor(*layout["present_key_shape"], dtype=k.dtype, data=pres_k_data),
            Tensor(*layout["present_value_shape"], dtype=v.dtype, data=pres_v_data),
            Tensor(*layout["qk_shape"], dtype=self.dtype, data=qk_data),
        ]

    def _forward_c(self, q, k, v, attn_mask, layout):
        q_c = self._borrow_ctensor(q.data, q.dtype)
        k_c = self._borrow_ctensor(k.data, k.dtype)
        v_c = self._borrow_ctensor(v.data, v.dtype)
        mask_c = None if attn_mask is None else self._borrow_ctensor(attn_mask.data, attn_mask.dtype)
        out_data, out_c = self._alloc_output_ctensor(layout["output_shape"], self.dtype, zero_init=(q.data.size == 0 or k.data.size == 0))
        self.lib.attention_forward(
            q_c,
            k_c,
            v_c,
            mask_c,
            out_c,
            ctypes.c_int(layout["q_num_heads"]),
            ctypes.c_int(layout["kv_num_heads"]),
            ctypes.c_float(-1.0 if self.scale is None else self.scale),
            ctypes.c_int(self.is_causal),
            ctypes.c_float(0.0 if self.softcap is None else self.softcap),
        )
        return Tensor(*layout["output_shape"], dtype=self.dtype, data=out_data)

    @staticmethod
    def _round_to_logical_dtype(values_f64, logical_dtype):
        if logical_dtype is None or logical_dtype == "float64":
            return values_f64
        if logical_dtype == "float32":
            return values_f64.astype(np.float32).astype(np.float64)
        if logical_dtype == "float16":
            return values_f64.astype(np.float32).astype(np.float16).astype(np.float64)
        if logical_dtype == "bfloat16":
            return _bfloat16_bits_to_float32(_float32_to_bfloat16_bits(values_f64.astype(np.float32))).astype(np.float64)
        if logical_dtype in {"float8_e4m3", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz"}:
            if logical_dtype in nn._LOGICAL_TO_ML_DTYPE:
                bits = nn.normalize_onnx_array_to_storage(values_f64.astype(np.float32), logical_dtype)
                return nn.storage_to_onnx_array(bits, logical_dtype).astype(np.float64)
        return values_f64

    @staticmethod
    def _expand_attn_mask(attn_mask, target_shape):
        """Exact NumPy equivalent of tensor_ops/internal/attention_ext.h#L37-71."""
        b, qh, qs, ts = target_shape
        if attn_mask is None:
            return np.zeros(target_shape, dtype=np.float64)
        raw = np.asarray(attn_mask.data)
        if raw.ndim <= 0 or raw.ndim > 4:
            return np.zeros(target_shape, dtype=np.float64)
        if any(dim <= 0 for dim in raw.shape):
            return np.full(target_shape, -np.inf, dtype=np.float64)
        if attn_mask.dtype == "bool" or raw.dtype == np.bool_:
            vals = np.where(raw.astype(bool), 0.0, -np.inf).astype(np.float64)
        else:
            vals = _tensor_data_as_numeric(attn_mask).astype(np.float64)
        arr = vals.reshape((1,) * (4 - raw.ndim) + raw.shape)

        last_sz = arr.shape[3]
        if last_sz < ts:
            padded = np.full(arr.shape[:3] + (ts,), -np.inf, dtype=np.float64)
            padded[..., :last_sz] = arr
            arr = padded
        elif last_sz == 1:
            arr = np.broadcast_to(arr, arr.shape[:3] + (ts,)).copy()
        else:
            arr = arr[..., :ts]

        for ax, tgt in ((0, b), (1, qh), (2, qs)):
            sz = arr.shape[ax]
            if sz == 1:
                shp = list(arr.shape)
                shp[ax] = tgt
                arr = np.broadcast_to(arr, tuple(shp)).copy()
            elif sz >= tgt:
                sl = [slice(None)] * 4
                sl[ax] = slice(0, tgt)
                arr = arr[tuple(sl)]
            else:
                shp = list(arr.shape)
                shp[ax] = tgt
                padded = np.full(tuple(shp), -np.inf, dtype=np.float64)
                sl = [slice(None)] * 4
                sl[ax] = slice(0, sz)
                padded[tuple(sl)] = arr
                arr = padded
        return arr

    def _forward_python(self, q, k, v, attn_mask, past_key, past_value, nonpad_kv_seqlen, layout):
        b = layout["batch_size"]
        qh = layout["q_num_heads"]
        kvh = layout["kv_num_heads"]
        qs = layout["q_sequence_length"]
        ks = layout["kv_sequence_length"]
        ts = layout["total_sequence_length"]
        hd = layout["head_size"]
        vhd = layout["v_head_size"]
        input_rank = layout["input_rank"]
        past_seq = ts - ks
        needs_aux = self._needs_aux_outputs()

        q_num = _tensor_data_as_numeric(q).astype(np.float64)
        k_num = _tensor_data_as_numeric(k).astype(np.float64)
        v_num = _tensor_data_as_numeric(v).astype(np.float64)
        if input_rank == 3:
            q4 = q_num.reshape(b, qs, qh, hd).transpose(0, 2, 1, 3)
            k4 = k_num.reshape(b, ks, kvh, hd).transpose(0, 2, 1, 3)
            v4 = v_num.reshape(b, ks, kvh, vhd).transpose(0, 2, 1, 3)
        else:
            q4 = q_num
            k4 = k_num
            v4 = v_num

        if past_key is not None and past_value is not None:
            pk4 = _tensor_data_as_numeric(past_key).astype(np.float64)
            pv4 = _tensor_data_as_numeric(past_value).astype(np.float64)
            pres_k_num = np.concatenate([pk4, k4], axis=2)
            pres_v_num = np.concatenate([pv4, v4], axis=2)
        else:
            pres_k_num = k4.copy()
            pres_v_num = v4.copy()

        # Preserve exact storage bits for present_key/present_value when dtypes match
        if needs_aux:
            if input_rank == 3:
                k_raw4 = np.asarray(k.data).reshape(b, ks, kvh, hd).transpose(0, 2, 1, 3)
                v_raw4 = np.asarray(v.data).reshape(b, ks, kvh, vhd).transpose(0, 2, 1, 3)
            else:
                k_raw4 = np.asarray(k.data)
                v_raw4 = np.asarray(v.data)
            if past_key is not None and past_key.dtype == k.dtype:
                pres_k_data = np.ascontiguousarray(np.concatenate([np.asarray(past_key.data), k_raw4], axis=2))
            elif past_key is None:
                pres_k_data = np.ascontiguousarray(k_raw4.copy())
            else:
                pres_k_data = _cast_numeric_to_dtype(pres_k_num, k.dtype)
            if past_value is not None and past_value.dtype == v.dtype:
                pres_v_data = np.ascontiguousarray(np.concatenate([np.asarray(past_value.data), v_raw4], axis=2))
            elif past_value is None:
                pres_v_data = np.ascontiguousarray(v_raw4.copy())
            else:
                pres_v_data = _cast_numeric_to_dtype(pres_v_num, v.dtype)

        if b <= 0 or qs <= 0 or hd <= 0 or vhd <= 0 or ts <= 0:
            y_empty = np.zeros(layout["output_shape"], dtype=np.float64)
            y_tensor = Tensor(*layout["output_shape"], dtype=self.dtype, data=_cast_numeric_to_dtype(y_empty, self.dtype))
            if not needs_aux:
                return y_tensor
            qk_empty = np.zeros(layout["qk_shape"], dtype=np.float64)
            return [
                y_tensor,
                Tensor(*layout["present_key_shape"], dtype=k.dtype, data=pres_k_data),
                Tensor(*layout["present_value_shape"], dtype=v.dtype, data=pres_v_data),
                Tensor(*layout["qk_shape"], dtype=self.dtype, data=_cast_numeric_to_dtype(qk_empty, self.dtype)),
            ]

        head_repeat = qh // kvh
        k_exp = np.repeat(pres_k_num, head_repeat, axis=1)
        v_exp = np.repeat(pres_v_num, head_repeat, axis=1)

        score_scale = (
            (1.0 / np.sqrt(float(hd)))
            if self.scale is None or float(self.scale) < 0.0
            else float(self.scale)
        )
        raw_s = np.matmul(q4, np.swapaxes(k_exp, -2, -1)) * score_scale
        cap = 0.0 if (self.softcap is None or float(self.softcap) <= 0.0) else float(self.softcap)
        capped_s = np.tanh(raw_s / cap) * cap if cap > 0.0 else raw_s

        bias = self._expand_attn_mask(attn_mask, (b, qh, qs, ts))
        if nonpad_kv_seqlen is not None:
            nonpad = np.asarray(nonpad_kv_seqlen.data, dtype=np.int64).reshape(b)
            offset = (nonpad - np.int64(qs)) if past_seq == 0 else np.full((b,), past_seq, dtype=np.int64)
        else:
            nonpad = None
            offset = np.full((b,), past_seq, dtype=np.int64)

        q_pos = np.arange(qs, dtype=np.int64)[None, :, None] + offset[:, None, None]
        k_pos = np.arange(ts, dtype=np.int64)[None, None, :]
        hard = np.zeros((b, qs, ts), dtype=bool)
        if self.is_causal:
            hard |= k_pos > q_pos
        lw = -1 if self.left_window_size is None else int(self.left_window_size)
        rw = -1 if self.right_window_size is None else int(self.right_window_size)
        diff = q_pos - k_pos
        if lw >= 0:
            hard |= diff > lw
        if rw >= 0:
            hard |= (-diff) > rw
        if nonpad is not None:
            hard |= k_pos >= nonpad[:, None, None]
        bias = bias + np.where(hard[:, None, :, :], -np.inf, 0.0)

        with_bias = capped_s + bias
        all_bias_neginf = np.all(np.isneginf(bias), axis=-1, keepdims=True)
        sm_dtype = None if self.softmax_precision is None else nn.onnx_dtype_mapping.get(int(self.softmax_precision))
        sm_in = self._round_to_logical_dtype(with_bias, sm_dtype)
        has_nan = np.any(np.isnan(sm_in), axis=-1, keepdims=True)
        sm_no_nan = np.where(np.isnan(sm_in), -np.inf, sm_in)
        max_score = np.max(sm_no_nan, axis=-1, keepdims=True)
        all_masked = all_bias_neginf | ((~has_nan) & np.isneginf(max_score))

        safe_max = np.where(all_masked | has_nan, 0.0, max_score)
        is_neginf = np.isneginf(sm_in)
        safe_in = np.where(is_neginf | all_masked | has_nan, safe_max, sm_in)
        w = np.where(is_neginf | all_masked, 0.0, np.exp(safe_in - safe_max))
        denom = np.sum(w, axis=-1, keepdims=True)
        inv_denom = np.where(denom > 0.0, 1.0 / np.where(denom > 0.0, denom, 1.0), 0.0)
        probs = self._round_to_logical_dtype(w * inv_denom, sm_dtype)
        probs = np.where(has_nan, np.nan, probs)
        probs = np.where(all_masked, 0.0, probs)

        pw = self._round_to_logical_dtype(probs, q.dtype)
        if np.all(np.isfinite(v_exp)):
            y4 = np.matmul(pw, v_exp)
        else:
            # Match C/CUDA `if (w == 0.0) continue;` so masked V non-finites never pollute Y
            y4 = np.zeros((b, qh, qs, vhd), dtype=np.float64)
            for bi in range(b):
                for hi in range(qh):
                    for qi in range(qs):
                        if all_masked[bi, hi, qi, 0]:
                            continue
                        if has_nan[bi, hi, qi, 0]:
                            y4[bi, hi, qi, :] = np.nan
                            continue
                        nz = pw[bi, hi, qi, :] != 0.0
                        if np.any(nz):
                            y4[bi, hi, qi, :] = np.matmul(pw[bi, hi, qi, nz], v_exp[bi, hi, nz, :])
        y4 = np.where(has_nan, np.nan, y4)
        y4 = np.where(all_masked, 0.0, y4)

        y_out = y4.transpose(0, 2, 1, 3).reshape(b, qs, qh * vhd) if input_rank == 3 else y4
        y_tensor = Tensor(*layout["output_shape"], dtype=self.dtype, data=_cast_numeric_to_dtype(y_out, self.dtype))
        if not needs_aux:
            return y_tensor

        if self.qk_matmul_output_mode == 3:
            qk_out = probs
        elif self.qk_matmul_output_mode == 2:
            qk_out = with_bias
        else:
            qk_out = capped_s
        return [
            y_tensor,
            Tensor(*layout["present_key_shape"], dtype=k.dtype, data=pres_k_data),
            Tensor(*layout["present_value_shape"], dtype=v.dtype, data=pres_v_data),
            Tensor(*layout["qk_shape"], dtype=self.dtype, data=_cast_numeric_to_dtype(qk_out, self.dtype)),
        ]

    def forward(self, q, k, v, attn_mask=None, past_key=None, past_value=None, nonpad_kv_seqlen=None):
        layout = self._resolve_shapes(
            q.size,
            k.size,
            v.size,
            None if past_key is None else past_key.size,
            None if past_value is None else past_value.size,
            None if nonpad_kv_seqlen is None else nonpad_kv_seqlen.size,
        )
        dtypes_ok = (
            q.dtype in nn.DTYPE_MAP
            and k.dtype in nn.DTYPE_MAP
            and v.dtype in nn.DTYPE_MAP
            and self.dtype in nn.DTYPE_MAP
            and (attn_mask is None or attn_mask.dtype in nn.DTYPE_MAP)
            and (past_key is None or past_key.dtype in nn.DTYPE_MAP)
            and (past_value is None or past_value.dtype in nn.DTYPE_MAP)
            and (nonpad_kv_seqlen is None or nonpad_kv_seqlen.dtype in nn.DTYPE_MAP)
        )
        if self._has_attention_ext_c_backend and dtypes_ok:
            res = self._forward_ext_c(q, k, v, attn_mask, past_key, past_value, nonpad_kv_seqlen, layout)
            return {"tensor": res, "parameters": None, "graph": None}

        can_use_legacy_c = (
            self._has_attention_c_backend
            and dtypes_ok
            and layout["input_rank"] == 4
            and past_key is None
            and past_value is None
            and nonpad_kv_seqlen is None
            and not self._needs_aux_outputs()
            and (self.left_window_size in (None, -1))
            and (self.right_window_size in (None, -1))
            and self.softmax_precision is None
        )
        if can_use_legacy_c:
            out_tensor = self._forward_c(q, k, v, attn_mask, layout)
            return {"tensor": out_tensor, "parameters": None, "graph": None}

        res = self._forward_python(q, k, v, attn_mask, past_key, past_value, nonpad_kv_seqlen, layout)
        return {"tensor": res, "parameters": None, "graph": None}

    def forward_(self, q, k, v, attn_mask=None, past_key=None, past_value=None, nonpad_kv_seqlen=None):
        layout = self._resolve_shapes(
            q.size,
            k.size,
            v.size,
            None if past_key is None else past_key.size,
            None if past_value is None else past_value.size,
            None if nonpad_kv_seqlen is None else nonpad_kv_seqlen.size,
        )
        y_tensor = Tensor_(*layout["output_shape"], dtype=self.dtype)
        if not self._needs_aux_outputs():
            return {"tensor": y_tensor, "parameters": None, "graph": None}
        return {
            "tensor": [
                y_tensor,
                Tensor_(*layout["present_key_shape"], dtype=k.dtype),
                Tensor_(*layout["present_value_shape"], dtype=v.dtype),
                Tensor_(*layout["qk_shape"], dtype=self.dtype),
            ],
            "parameters": None,
            "graph": None,
        }


class LinearAttention(Ops):
    _RULE_CODES = {"linear": 0, "gated": 1, "delta": 2, "gated_delta": 3}

    def __init__(
        self,
        inputs,
        outputs,
        q_num_heads=None,
        kv_num_heads=None,
        scale=0.0,
        chunk_size=64,
        update_rule="gated_delta",
        dtype="float32",
        state_dtype=None,
        version="27",
    ):
        super().__init__(inputs, outputs)
        rule = "gated_delta" if update_rule is None else str(update_rule)
        if rule not in self._RULE_CODES:
            raise ValueError(
                f"Unsupported LinearAttention update_rule {update_rule!r}; "
                "expected 'linear', 'gated', 'delta', or 'gated_delta'"
            )
        if q_num_heads is None or kv_num_heads is None:
            raise ValueError("LinearAttention requires q_num_heads and kv_num_heads attributes")
        q_heads = int(q_num_heads)
        kv_heads = int(kv_num_heads)
        if q_heads <= 0 or kv_heads <= 0 or q_heads % kv_heads != 0:
            raise ValueError(
                f"LinearAttention q_num_heads ({q_heads}) must be a positive multiple of kv_num_heads ({kv_heads})"
            )
        self.q_num_heads = q_heads
        self.kv_num_heads = kv_heads
        self.scale = 0.0 if scale is None else float(scale)
        self.chunk_size = 64 if chunk_size is None else int(chunk_size)
        self.update_rule = rule
        self.update_rule_code = self._RULE_CODES[rule]
        self.dtype = dtype
        self.state_dtype = state_dtype or dtype
        self.version = version
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "linear_attention_forward"):
            self.lib.linear_attention_forward.argtypes = [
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
            ]
            self._has_c_backend = True

    def _validate_and_shapes(self, q_shape, k_shape, v_shape, past_shape=None, decay_shape=None, beta_shape=None):
        gating = self.update_rule in {"gated", "gated_delta"}
        delta_corr = self.update_rule in {"delta", "gated_delta"}
        if gating and decay_shape is None:
            raise ValueError(f"LinearAttention update_rule '{self.update_rule}' requires decay input")
        if not gating and decay_shape is not None:
            raise ValueError(f"LinearAttention update_rule '{self.update_rule}' forbids decay input")
        if delta_corr and beta_shape is None:
            raise ValueError(f"LinearAttention update_rule '{self.update_rule}' requires beta input")
        if not delta_corr and beta_shape is not None:
            raise ValueError(f"LinearAttention update_rule '{self.update_rule}' forbids beta input")

        for name, shp in (("query", q_shape), ("key", k_shape), ("value", v_shape)):
            if len(shp) != 3:
                raise ValueError(f"LinearAttention {name} must be rank 3 (B, T, H*D), got {shp}")

        b, t, q_hd = map(int, q_shape)
        kb, kt, k_hd = map(int, k_shape)
        vb, vt, v_hd = map(int, v_shape)
        if (kb, kt) != (b, t) or (vb, vt) != (b, t):
            raise ValueError(f"LinearAttention Q/K/V (B, T) must match, got {q_shape}, {k_shape}, {v_shape}")
        if q_hd % self.q_num_heads != 0 or k_hd % self.kv_num_heads != 0 or v_hd % self.kv_num_heads != 0:
            raise ValueError("LinearAttention hidden dims must be divisible by head counts")
        d_k = q_hd // self.q_num_heads
        if k_hd // self.kv_num_heads != d_k:
            raise ValueError("LinearAttention query and key head sizes must match")
        d_v = v_hd // self.kv_num_heads

        if decay_shape is not None:
            if len(decay_shape) != 3 or tuple(map(int, decay_shape[:2])) != (b, t):
                raise ValueError(f"LinearAttention decay shape invalid: {decay_shape}")
            if int(decay_shape[2]) not in {self.kv_num_heads, self.kv_num_heads * d_k}:
                raise ValueError(
                    f"LinearAttention decay last dim {decay_shape[2]} must be {self.kv_num_heads} or {self.kv_num_heads * d_k}"
                )
        if beta_shape is not None:
            if len(beta_shape) != 3 or tuple(map(int, beta_shape[:2])) != (b, t):
                raise ValueError(f"LinearAttention beta shape invalid: {beta_shape}")
            if int(beta_shape[2]) not in {self.kv_num_heads, 1}:
                raise ValueError(f"LinearAttention beta last dim {beta_shape[2]} must be {self.kv_num_heads} or 1")

        expected_state = (b, self.kv_num_heads, d_k, d_v)
        if past_shape is not None and tuple(map(int, past_shape)) != expected_state:
            raise ValueError(f"LinearAttention past_state shape {past_shape} does not match {expected_state}")

        return (b, t, self.q_num_heads * d_v), expected_state

    def _pack_outputs(self, output_tensor, present_tensor):
        if len(self.outputs) <= 1:
            return output_tensor
        return [output_tensor, present_tensor]

    def forward(self, query, key, value, past_state=None, decay=None, beta=None):
        out_shape, state_shape = self._validate_and_shapes(
            query.size,
            key.size,
            value.size,
            None if past_state is None else past_state.size,
            None if decay is None else decay.size,
            None if beta is None else beta.size,
        )
        out_dtype = self.dtype or query.dtype
        present_dtype = past_state.dtype if past_state is not None else (self.state_dtype or out_dtype)

        can_use_c = (
            self._has_c_backend
            and query.dtype in nn.DTYPE_MAP
            and key.dtype in nn.DTYPE_MAP
            and value.dtype in nn.DTYPE_MAP
            and out_dtype in nn.DTYPE_MAP
            and present_dtype in nn.DTYPE_MAP
            and (past_state is None or past_state.dtype in nn.DTYPE_MAP)
            and (decay is None or decay.dtype in nn.DTYPE_MAP)
            and (beta is None or beta.dtype in nn.DTYPE_MAP)
        )
        if can_use_c:
            q_c = self._borrow_ctensor(query.data, query.dtype)
            k_c = self._borrow_ctensor(key.data, key.dtype)
            v_c = self._borrow_ctensor(value.data, value.dtype)
            past_c = None if past_state is None else self._borrow_ctensor(past_state.data, past_state.dtype)
            dec_c = None if decay is None else self._borrow_ctensor(decay.data, decay.dtype)
            beta_c = None if beta is None else self._borrow_ctensor(beta.data, beta.dtype)
            out_data, out_c = self._alloc_output_ctensor(out_shape, out_dtype, zero_init=(query.data.size == 0))
            present_data, present_c = self._alloc_output_ctensor(state_shape, present_dtype, zero_init=(query.data.size == 0))
            self.lib.linear_attention_forward(
                q_c,
                k_c,
                v_c,
                past_c,
                dec_c,
                beta_c,
                out_c,
                present_c,
                ctypes.c_int(self.q_num_heads),
                ctypes.c_int(self.kv_num_heads),
                ctypes.c_float(self.scale),
                ctypes.c_int(self.update_rule_code),
            )
            out_tensor = Tensor(*out_shape, dtype=out_dtype, data=out_data)
            present_tensor = Tensor(*state_shape, dtype=present_dtype, data=present_data)
            return {"tensor": self._pack_outputs(out_tensor, present_tensor), "parameters": None, "graph": None}

        from onnx.reference.ops.op_linear_attention import LinearAttention as _RefLinearAttention

        y_ref, state_ref = _RefLinearAttention._run(
            None,
            nn.storage_to_onnx_array(query.data, query.dtype),
            nn.storage_to_onnx_array(key.data, key.dtype),
            nn.storage_to_onnx_array(value.data, value.dtype),
            past_state=None if past_state is None else nn.storage_to_onnx_array(past_state.data, past_state.dtype),
            decay=None if decay is None else nn.storage_to_onnx_array(decay.data, decay.dtype),
            beta=None if beta is None else nn.storage_to_onnx_array(beta.data, beta.dtype),
            chunk_size=self.chunk_size,
            kv_num_heads=self.kv_num_heads,
            q_num_heads=self.q_num_heads,
            scale=self.scale,
            update_rule=self.update_rule,
        )
        out_tensor = Tensor(*out_shape, dtype=out_dtype, data=nn.normalize_onnx_array_to_storage(y_ref, out_dtype))
        present_tensor = Tensor(*state_shape, dtype=present_dtype, data=nn.normalize_onnx_array_to_storage(state_ref, present_dtype))
        return {"tensor": self._pack_outputs(out_tensor, present_tensor), "parameters": None, "graph": None}

    def forward_(self, query, key, value, past_state=None, decay=None, beta=None):
        out_shape, state_shape = self._validate_and_shapes(
            query.size,
            key.size,
            value.size,
            None if past_state is None else past_state.size,
            None if decay is None else decay.size,
            None if beta is None else beta.size,
        )
        out_dtype = self.dtype or query.dtype
        present_dtype = past_state.dtype if past_state is not None else (self.state_dtype or out_dtype)
        out_t = Tensor_(*out_shape, dtype=out_dtype)
        state_t = Tensor_(*state_shape, dtype=present_dtype)
        return {"tensor": self._pack_outputs(out_t, state_t), "parameters": None, "graph": None}
