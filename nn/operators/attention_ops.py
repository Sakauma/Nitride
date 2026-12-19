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

        from onnx.reference.ops.op_attention import _compute_attention

        y, present_key, present_value, qk_output = _compute_attention(
            _tensor_data_as_numeric(q),
            _tensor_data_as_numeric(k),
            _tensor_data_as_numeric(v),
            attn_mask=None if attn_mask is None else _tensor_data_as_numeric(attn_mask),
            past_key=None if past_key is None else _tensor_data_as_numeric(past_key),
            past_value=None if past_value is None else _tensor_data_as_numeric(past_value),
            nonpad_kv_seqlen=None if nonpad_kv_seqlen is None else np.asarray(nonpad_kv_seqlen.data, dtype=np.int64),
            scale=self.scale,
            is_causal=bool(self.is_causal),
            q_num_heads=self.q_num_heads,
            kv_num_heads=self.kv_num_heads,
            softmax_precision=self.softmax_precision,
            softcap=self.softcap,
            qk_matmul_output_mode=self.qk_matmul_output_mode,
            left_window_size=self.left_window_size,
            right_window_size=self.right_window_size,
            _validate_attention25=(int(self.version) >= 25 if str(self.version).isdigit() else False),
        )
        y_tensor = Tensor(*y.shape, dtype=self.dtype, data=_cast_numeric_to_dtype(y, self.dtype))
        if not self._needs_aux_outputs():
            return {"tensor": y_tensor, "parameters": None, "graph": None}

        key_tensor = Tensor(*present_key.shape, dtype=k.dtype, data=_cast_numeric_to_dtype(present_key, k.dtype))
        value_tensor = Tensor(*present_value.shape, dtype=v.dtype, data=_cast_numeric_to_dtype(present_value, v.dtype))
        qk_tensor = Tensor(*qk_output.shape, dtype=self.dtype, data=_cast_numeric_to_dtype(qk_output, self.dtype))
        return {"tensor": [y_tensor, key_tensor, value_tensor, qk_tensor], "parameters": None, "graph": None}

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
