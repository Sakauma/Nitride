import ctypes
import numpy as np

import nn
from nn import CTensor, DTYPE_MAP, DTYPE_TO_NUMPY, Ops, Tensor, Tensor_, onnx_dtype_mapping
from nn.custom_ops import _extract_node_attributes


def _infer_vlm_dtype(node, ctx, default="float32") -> str:
    for out_na in node.output:
        if out_na and out_na in ctx.dtype_map:
            return onnx_dtype_mapping.get(ctx.dtype_map[out_na], default)
    for in_na in node.input:
        if in_na and in_na in ctx.dtype_map:
            dt = onnx_dtype_mapping.get(ctx.dtype_map[in_na], default)
            if dt in {"float16", "bfloat16", "float32", "float64"}:
                return dt
    return default


class VisionPatchEmbed(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        patch_h: int = 14,
        patch_w: int = 14,
        normalize_norm: int = 0,
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.patch_h = int(patch_h)
        self.patch_w = int(patch_w)
        self.normalize_norm = int(bool(normalize_norm))
        self.dtype = dtype
        self.version = str(version)
        if self.patch_h <= 0 or self.patch_w <= 0:
            raise ValueError(f"Invalid patch size ({patch_h}, {patch_w})")
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "vision_patch_embed_forward"):
            self.lib.vision_patch_embed_forward.argtypes = [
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

    def _resolve_out_shape(self, img_shape, w_shape):
        if len(img_shape) != 4:
            raise ValueError(f"VisionPatchEmbed expects 4D [B, C, H, W] image, got {img_shape}")
        b, c, h, w = map(int, img_shape)
        if h % self.patch_h != 0 or w % self.patch_w != 0:
            raise ValueError(f"Image ({h}, {w}) not divisible by patch ({self.patch_h}, {self.patch_w})")
        n_patches = (h // self.patch_h) * (w // self.patch_w)
        pdim = c * self.patch_h * self.patch_w
        if len(w_shape) == 4:
            if tuple(map(int, w_shape[1:])) != (c, self.patch_h, self.patch_w):
                raise ValueError(f"Conv patch_weight shape {w_shape} mismatch")
            d = int(w_shape[0])
        elif len(w_shape) == 2:
            if int(w_shape[0]) != pdim:
                raise ValueError(f"Linear patch_weight shape {w_shape} mismatch with patch_dim={pdim}")
            d = int(w_shape[1])
        else:
            raise ValueError(f"Invalid patch_weight shape {w_shape}")
        return (b, n_patches, d)

    def forward(self, image: Tensor, patch_weight: Tensor, patch_bias: Tensor = None, pos_embed: Tensor = None):
        out_shape = self._resolve_out_shape(image.size, patch_weight.size)
        out_dt = self.dtype or image.dtype
        if (
            self._has_c_backend
            and image.dtype in DTYPE_MAP
            and patch_weight.dtype in DTYPE_MAP
            and out_dt in DTYPE_MAP
            and (patch_bias is None or patch_bias.dtype in DTYPE_MAP)
            and (pos_embed is None or pos_embed.dtype in DTYPE_MAP)
        ):
            ic = self._borrow_ctensor(image.data, image.dtype)
            wc = self._borrow_ctensor(patch_weight.data, patch_weight.dtype)
            bc = self._borrow_ctensor(patch_bias.data, patch_bias.dtype) if patch_bias is not None else ctypes.POINTER(CTensor)()
            pc = self._borrow_ctensor(pos_embed.data, pos_embed.dtype) if pos_embed is not None else ctypes.POINTER(CTensor)()
            y_arr, yc = self._alloc_output_ctensor(out_shape, out_dt)
            self.lib.vision_patch_embed_forward(
                ic,
                wc,
                bc,
                pc,
                yc,
                ctypes.c_int(self.patch_h),
                ctypes.c_int(self.patch_w),
                ctypes.c_int(self.normalize_norm),
            )
            return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_arr), "parameters": None}

        img = np.asarray(nn.storage_to_onnx_array(image.data, image.dtype), dtype=np.float64)
        w = np.asarray(nn.storage_to_onnx_array(patch_weight.data, patch_weight.dtype), dtype=np.float64)
        b_sz, c_sz, h_sz, w_sz = img.shape
        gh, gw = h_sz // self.patch_h, w_sz // self.patch_w
        patches = img.reshape(b_sz, c_sz, gh, self.patch_h, gw, self.patch_w).transpose(0, 2, 4, 1, 3, 5).reshape(b_sz, gh * gw, -1)
        w_mat = w.reshape(out_shape[2], -1).T if w.ndim == 4 else w
        y = patches @ w_mat
        if patch_bias is not None:
            y = y + np.asarray(nn.storage_to_onnx_array(patch_bias.data, patch_bias.dtype), dtype=np.float64)
        if pos_embed is not None:
            pe = np.asarray(nn.storage_to_onnx_array(pos_embed.data, pos_embed.dtype), dtype=np.float64)
            y = y + (pe[None, :, :] if pe.ndim == 2 else pe)
        if self.normalize_norm:
            mn = np.mean(y, axis=-1, keepdims=True)
            vr = np.mean((y - mn) ** 2, axis=-1, keepdims=True)
            y = (y - mn) / np.sqrt(vr + 1e-6)
        np_dt = DTYPE_TO_NUMPY.get(out_dt, np.float32)
        return {"tensor": Tensor(*out_shape, dtype=out_dt, data=nn.normalize_onnx_array_to_storage(y.astype(np_dt), out_dt)), "parameters": None}

    def forward_(self, image: Tensor_, patch_weight: Tensor_, patch_bias: Tensor_ = None, pos_embed: Tensor_ = None):
        _ = (patch_bias, pos_embed)
        out_shape = self._resolve_out_shape(image.size, patch_weight.size)
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype or image.dtype), "parameters": None}


class MultimodalRoPE(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        num_heads: int = 0,
        mrope_section: tuple[int, ...] | list[int] = (0, 0, 0),
        interleaved: int = 0,
        freq_interleaved: int = 0,
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.num_heads = int(num_heads or 0)
        secs = [int(v) for v in (mrope_section or (0, 0, 0))]
        if len(secs) == 2:
            secs = [0, secs[0], secs[1]]
        elif len(secs) != 3:
            raise ValueError(f"mrope_section expects 2 or 3 ints, got {mrope_section}")
        self.sec_t, self.sec_h, self.sec_w = secs
        self.mrope_section = tuple(secs)
        il_raw = int(interleaved)
        self.pair_interleaved = il_raw & 1
        self.freq_interleaved = 1 if (bool(freq_interleaved) or ((il_raw & 2) != 0)) else 0
        self.interleaved = (self.freq_interleaved << 1) | self.pair_interleaved
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "multimodal_rope_forward"):
            self.lib.multimodal_rope_forward.argtypes = [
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
            ]
            self._has_c_backend = True

    def _validate(self, x_shape, cos_shape, sin_shape):
        if len(x_shape) not in (3, 4):
            raise ValueError(f"MultimodalRoPE expects 3D or 4D input, got {x_shape}")
        if len(cos_shape) != 2 or tuple(cos_shape) != tuple(sin_shape):
            raise ValueError("MultimodalRoPE expects matching 2D cos_cache/sin_cache")
        if len(x_shape) == 3:
            if self.num_heads <= 0 or int(x_shape[2]) % self.num_heads != 0:
                raise ValueError("MultimodalRoPE 3D input requires divisible num_heads")
            hd = int(x_shape[2]) // self.num_heads
        else:
            hd = int(x_shape[3])
        rhalf = self.sec_t + self.sec_h + self.sec_w
        if rhalf <= 0:
            rhalf = hd // 2
        if 2 * rhalf > hd or int(cos_shape[1]) < rhalf:
            raise ValueError("MultimodalRoPE section sum exceeds head_dim or cache width")
        return tuple(int(d) for d in x_shape)

    def forward(self, x: Tensor, cos_cache: Tensor, sin_cache: Tensor, position_ids: Tensor = None):
        out_shape = self._validate(x.size, cos_cache.size, sin_cache.size)
        out_dt = self.dtype or x.dtype
        if (
            self._has_c_backend
            and all(t.dtype in DTYPE_MAP for t in (x, cos_cache, sin_cache))
            and out_dt in DTYPE_MAP
            and (position_ids is None or position_ids.dtype in DTYPE_MAP)
        ):
            xc = self._borrow_ctensor(x.data, x.dtype)
            cc = self._borrow_ctensor(cos_cache.data, cos_cache.dtype)
            sc = self._borrow_ctensor(sin_cache.data, sin_cache.dtype)
            pc = self._borrow_ctensor(position_ids.data, position_ids.dtype) if position_ids is not None else ctypes.POINTER(CTensor)()
            y_arr, yc = self._alloc_output_ctensor(out_shape, out_dt)
            self.lib.multimodal_rope_forward(
                xc,
                cc,
                sc,
                pc,
                yc,
                ctypes.c_int(self.num_heads),
                ctypes.c_int(self.sec_t),
                ctypes.c_int(self.sec_h),
                ctypes.c_int(self.sec_w),
                ctypes.c_int(self.interleaved),
            )
            return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_arr), "parameters": None}

        xa = np.asarray(nn.storage_to_onnx_array(x.data, x.dtype), dtype=np.float64)
        ca = np.asarray(nn.storage_to_onnx_array(cos_cache.data, cos_cache.dtype), dtype=np.float64)
        sa = np.asarray(nn.storage_to_onnx_array(sin_cache.data, sin_cache.dtype), dtype=np.float64)
        if xa.ndim == 3:
            b, s, tot = xa.shape
            h = self.num_heads
            d = tot // h
            x4 = xa.reshape(b, s, h, d).transpose(0, 2, 1, 3).copy()
        else:
            b, h, s, d = xa.shape
            x4 = xa.copy()
        rhalf = (self.sec_t + self.sec_h + self.sec_w) or (d // 2)
        if position_ids is None:
            p3 = np.broadcast_to(np.arange(s, dtype=np.int64)[None, None, :], (3, b, s))
        else:
            pa = np.asarray(position_ids.data, dtype=np.int64)
            if pa.ndim == 1:
                p3 = np.broadcast_to(pa[None, None, :], (3, b, s))
            elif pa.ndim == 2:
                p3 = np.broadcast_to(pa[None, :, :], (3, b, s))
            elif pa.shape[0] == 2:
                p3 = np.broadcast_to(np.concatenate([pa[0:1], pa], axis=0), (3, b, s))
            else:
                p3 = np.broadcast_to(pa[:3], (3, b, s))
        for bi in range(b):
            for si in range(s):
                pt, ph, pw = int(p3[0, bi, si]), int(p3[1, bi, si]), int(p3[2, bi, si])
                rem_q = [self.sec_t, self.sec_h, self.sec_w]
                cur_ax = 0
                for i in range(rhalf):
                    if self.freq_interleaved:
                        ax = 2
                        for tr in range(3):
                            cand = (cur_ax + tr) % 3
                            if rem_q[cand] > 0:
                                ax = cand
                                rem_q[cand] -= 1
                                cur_ax = (cand + 1) % 3
                                break
                        pu = pt if ax == 0 else (ph if ax == 1 else pw)
                    else:
                        pu = pt if i < self.sec_t else (ph if i < self.sec_t + self.sec_h else pw)
                    cv, sv = ca[pu, i], sa[pu, i]
                    i0 = 2 * i if self.pair_interleaved else i
                    i1 = 2 * i + 1 if self.pair_interleaved else i + rhalf
                    v0 = x4[bi, :, si, i0].copy()
                    v1 = x4[bi, :, si, i1].copy()
                    x4[bi, :, si, i0] = v0 * cv - v1 * sv
                    x4[bi, :, si, i1] = v0 * sv + v1 * cv
        out_raw = x4.transpose(0, 2, 1, 3).reshape(out_shape) if xa.ndim == 3 else x4
        np_dt = DTYPE_TO_NUMPY.get(out_dt, np.float32)
        return {"tensor": Tensor(*out_shape, dtype=out_dt, data=nn.normalize_onnx_array_to_storage(out_raw.astype(np_dt), out_dt)), "parameters": None}

    def forward_(self, x: Tensor_, cos_cache: Tensor_, sin_cache: Tensor_, position_ids: Tensor_ = None):
        _ = (position_ids,)
        out_shape = self._validate(x.size, cos_cache.size, sin_cache.size)
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype or x.dtype), "parameters": None}


class VisionTokenMerge(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        grid_h: int = 0,
        grid_w: int = 0,
        merge_h: int = 2,
        merge_w: int = 2,
        mode: str | int = "concat",
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.merge_h = int(merge_h)
        self.merge_w = int(merge_w)
        if isinstance(mode, str):
            self.mode = 1 if mode.lower() in {"mean", "avg", "pool"} else 0
        else:
            self.mode = int(mode)
        self.dtype = dtype
        self.version = str(version)
        if self.merge_h <= 0 or self.merge_w <= 0:
            raise ValueError("Invalid VisionTokenMerge merge dimensions")
        if (self.grid_h > 0 or self.grid_w > 0) and (
            self.grid_h <= 0 or self.grid_w <= 0 or self.grid_h % self.merge_h != 0 or self.grid_w % self.merge_w != 0
        ):
            raise ValueError("grid dimensions must both be 0 or divisible by merge dimensions")
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "vision_token_merge_forward"):
            self.lib.vision_token_merge_forward.argtypes = [
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self._has_c_backend = True

    def _resolve_out_shape(self, in_shape):
        r2 = self.merge_h * self.merge_w
        if self.grid_h <= 0 or self.grid_w <= 0:
            if len(in_shape) == 3:
                b, n, d = map(int, in_shape)
            elif len(in_shape) == 4:
                b, gh, gw, d = map(int, in_shape)
                n = gh * gw
            else:
                raise ValueError(f"VisionTokenMerge expects rank-3/4 input, got {in_shape}")
            if n <= 0 or (n % r2) != 0:
                raise ValueError(f"Dynamic VisionTokenMerge token count {n} not divisible by {r2}")
            n_out = n // r2
            d_out = d if self.mode == 1 else (d * r2)
            return (b, n_out, d_out)
        if len(in_shape) == 3:
            b, n, d = map(int, in_shape)
            if n != self.grid_h * self.grid_w:
                raise ValueError(f"Token count {n} != grid_h*grid_w {self.grid_h * self.grid_w}")
        elif len(in_shape) == 4:
            b, gh, gw, d = map(int, in_shape)
            if (gh, gw) != (self.grid_h, self.grid_w):
                raise ValueError(f"4D grid {(gh, gw)} != {(self.grid_h, self.grid_w)}")
        else:
            raise ValueError(f"VisionTokenMerge expects rank-3/4 input, got {in_shape}")
        n_out = (self.grid_h // self.merge_h) * (self.grid_w // self.merge_w)
        d_out = d if self.mode == 1 else (d * r2)
        return (b, n_out, d_out)

    def forward(self, tokens: Tensor):
        out_shape = self._resolve_out_shape(tokens.size)
        out_dt = self.dtype or tokens.dtype
        if self._has_c_backend and tokens.dtype in DTYPE_MAP and out_dt in DTYPE_MAP:
            tc = self._borrow_ctensor(tokens.data, tokens.dtype)
            y_arr, yc = self._alloc_output_ctensor(out_shape, out_dt)
            self.lib.vision_token_merge_forward(
                tc,
                yc,
                ctypes.c_int(self.grid_h),
                ctypes.c_int(self.grid_w),
                ctypes.c_int(self.merge_h),
                ctypes.c_int(self.merge_w),
                ctypes.c_int(self.mode),
            )
            return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_arr), "parameters": None}

        arr = np.asarray(nn.storage_to_onnx_array(tokens.data, tokens.dtype), dtype=np.float64)
        b = out_shape[0]
        d = tokens.size[-1]
        if self.grid_h <= 0 or self.grid_w <= 0:
            r2 = self.merge_h * self.merge_w
            g6 = arr.reshape(b, out_shape[1], self.merge_h, 1, self.merge_w, d).transpose(0, 1, 3, 2, 4, 5)
        else:
            oh, ow = self.grid_h // self.merge_h, self.grid_w // self.merge_w
            g6 = arr.reshape(b, oh, self.merge_h, ow, self.merge_w, d).transpose(0, 1, 3, 2, 4, 5)
        res = np.mean(g6, axis=(3, 4)).reshape(out_shape) if self.mode == 1 else g6.reshape(out_shape)
        np_dt = DTYPE_TO_NUMPY.get(out_dt, np.float32)
        return {"tensor": Tensor(*out_shape, dtype=out_dt, data=nn.normalize_onnx_array_to_storage(res.astype(np_dt), out_dt)), "parameters": None}

    def forward_(self, tokens: Tensor_):
        out_shape = self._resolve_out_shape(tokens.size)
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype or tokens.dtype), "parameters": None}


class QuantizedKVAttention(Ops):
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
        self.scale = 0.0 if scale is None else float(scale)
        self.is_causal = int(bool(is_causal))
        self.window_size = -1 if window_size is None else int(window_size)
        self.softcap = 0.0 if softcap is None else float(softcap)
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "quantized_kv_attention_forward"):
            self.lib.quantized_kv_attention_forward.argtypes = [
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

    def _resolve_shapes(self, q_shape, k_shape, v_shape):
        if len(q_shape) not in (3, 4) or len(k_shape) != 4 or len(v_shape) != 4:
            raise ValueError("QuantizedKVAttention expects rank-3/4 Q and rank-4 K_quant/V_quant")
        b = int(q_shape[0])
        kvh, skv, hd = int(k_shape[1]), int(k_shape[2]), int(k_shape[3])
        vd = int(v_shape[3])
        if int(k_shape[0]) != b or tuple(map(int, v_shape[:3])) != (b, kvh, skv):
            raise ValueError("QuantizedKVAttention K_quant/V_quant shape mismatch")
        if len(q_shape) == 4:
            qh, sq = int(q_shape[1]), int(q_shape[2])
            if int(q_shape[3]) != hd:
                raise ValueError("QuantizedKVAttention 4D Q head_dim mismatch")
            out_shape = (b, qh, sq, vd)
        else:
            sq = int(q_shape[1])
            qh = self.q_num_heads if self.q_num_heads > 0 else (int(q_shape[2]) // hd)
            if qh <= 0 or int(q_shape[2]) != qh * hd:
                raise ValueError("QuantizedKVAttention 3D Q hidden mismatch")
            out_shape = (b, sq, qh * vd)
        if qh % kvh != 0:
            raise ValueError("q_heads must be divisible by kv_heads")
        return {"q_heads": qh, "kv_heads": kvh, "head_dim": hd, "out_shape": out_shape}

    def forward(
        self,
        Q: Tensor,
        K_quant: Tensor,
        V_quant: Tensor,
        K_scale: Tensor,
        V_scale: Tensor,
        attn_bias: Tensor = None,
    ):
        info = self._resolve_shapes(Q.size, K_quant.size, V_quant.size)
        out_dt = self.dtype or Q.dtype
        eff_scale = float((1.0 / np.sqrt(float(info["head_dim"]))) if self.scale == 0.0 else self.scale)
        if (
            self._has_c_backend
            and all(t.dtype in DTYPE_MAP for t in (Q, K_quant, V_quant, K_scale, V_scale))
            and out_dt in DTYPE_MAP
            and (attn_bias is None or attn_bias.dtype in DTYPE_MAP)
        ):
            qc = self._borrow_ctensor(Q.data, Q.dtype)
            kc = self._borrow_ctensor(K_quant.data, K_quant.dtype)
            vc = self._borrow_ctensor(V_quant.data, V_quant.dtype)
            ksc = self._borrow_ctensor(K_scale.data, K_scale.dtype)
            vsc = self._borrow_ctensor(V_scale.data, V_scale.dtype)
            bc = self._borrow_ctensor(attn_bias.data, attn_bias.dtype) if attn_bias is not None else ctypes.POINTER(CTensor)()
            y_arr, yc = self._alloc_output_ctensor(info["out_shape"], out_dt)
            self.lib.quantized_kv_attention_forward(
                qc,
                kc,
                vc,
                ksc,
                vsc,
                bc,
                yc,
                ctypes.c_int(info["q_heads"]),
                ctypes.c_int(info["kv_heads"]),
                ctypes.c_float(eff_scale),
                ctypes.c_int(self.is_causal),
                ctypes.c_int(self.window_size),
                ctypes.c_float(self.softcap),
            )
            return {"tensor": Tensor(*info["out_shape"], dtype=out_dt, data=y_arr), "parameters": None}

        from nn.arch_ops import FlashAttention

        kd = np.asarray(nn.storage_to_onnx_array(K_quant.data, K_quant.dtype), dtype=np.float32)
        vd = np.asarray(nn.storage_to_onnx_array(V_quant.data, V_quant.dtype), dtype=np.float32)
        ks = np.asarray(nn.storage_to_onnx_array(K_scale.data, K_scale.dtype), dtype=np.float32)
        vs = np.asarray(nn.storage_to_onnx_array(V_scale.data, V_scale.dtype), dtype=np.float32)
        if ks.ndim == 3:
            ks = ks[:, :, :, None]
        if vs.ndim == 3:
            vs = vs[:, :, :, None]
        kf_4d = np.ascontiguousarray(kd * ks)
        vf_4d = np.ascontiguousarray(vd * vs)
        qa = np.asarray(nn.storage_to_onnx_array(Q.data, Q.dtype), dtype=np.float32)
        if len(Q.size) == 3:
            b_sz, s_q, _ = qa.shape
            q4 = np.ascontiguousarray(qa.reshape(b_sz, s_q, info["q_heads"], info["head_dim"]).transpose(0, 2, 1, 3))
        else:
            s_q = qa.shape[2]
            q4 = np.ascontiguousarray(qa)
        s_kv = kf_4d.shape[2]
        past_len = max(0, s_kv - s_q)
        pk_t = Tensor(*kf_4d[:, :, :past_len, :].shape, dtype="float32", data=np.ascontiguousarray(kf_4d[:, :, :past_len, :])) if past_len > 0 else None
        pv_t = Tensor(*vf_4d[:, :, :past_len, :].shape, dtype="float32", data=np.ascontiguousarray(vf_4d[:, :, :past_len, :])) if past_len > 0 else None
        ck_t = Tensor(*kf_4d[:, :, past_len:, :].shape, dtype="float32", data=np.ascontiguousarray(kf_4d[:, :, past_len:, :]))
        cv_t = Tensor(*vf_4d[:, :, past_len:, :].shape, dtype="float32", data=np.ascontiguousarray(vf_4d[:, :, past_len:, :]))
        fa = FlashAttention(
            ["q", "k", "v", "b", "pk", "pv"],
            ["y"],
            q_num_heads=info["q_heads"],
            kv_num_heads=info["kv_heads"],
            scale=eff_scale,
            is_causal=self.is_causal,
            window_size=self.window_size,
            softcap=self.softcap,
            dtype=out_dt,
        )
        res_4d = fa.forward(Tensor(*q4.shape, dtype="float32", data=q4), ck_t, cv_t, attn_bias, pk_t, pv_t)["tensor"]
        if len(Q.size) == 3:
            r_arr = np.ascontiguousarray(res_4d.data.transpose(0, 2, 1, 3).reshape(info["out_shape"]))
            return {"tensor": Tensor(*info["out_shape"], dtype=res_4d.dtype, data=r_arr), "parameters": None}
        return {"tensor": res_4d, "parameters": None}

    def forward_(
        self,
        Q: Tensor_,
        K_quant: Tensor_,
        V_quant: Tensor_,
        K_scale: Tensor_,
        V_scale: Tensor_,
        attn_bias: Tensor_ = None,
    ):
        _ = (K_scale, V_scale, attn_bias)
        info = self._resolve_shapes(Q.size, K_quant.size, V_quant.size)
        return {"tensor": Tensor_(*info["out_shape"], dtype=self.dtype or Q.dtype), "parameters": None}


class LogMelFilterbank(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        n_fft: int = 400,
        hop_length: int = 160,
        center_pad: int = 1,
        log_floor: float = 1e-10,
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.center_pad = int(bool(center_pad))
        self.log_floor = float(log_floor)
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "log_mel_filterbank_forward"):
            self.lib.log_mel_filterbank_forward.argtypes = [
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

    def _resolve_out_shape(self, wav_shape, win_shape, mel_shape):
        if len(wav_shape) not in (1, 2) or len(win_shape) != 1 or len(mel_shape) != 2:
            raise ValueError("LogMelFilterbank expects 1D/2D waveform, 1D window, 2D mel_filters")
        b = 1 if len(wav_shape) == 1 else int(wav_shape[0])
        n_s = int(wav_shape[-1])
        if int(win_shape[0]) > self.n_fft or int(mel_shape[1]) != (self.n_fft // 2 + 1):
            raise ValueError("LogMelFilterbank window or mel_filters shape mismatch with n_fft")
        pad = (self.n_fft // 2) if self.center_pad else 0
        plen = n_s + 2 * pad
        if plen < self.n_fft:
            raise ValueError("Waveform shorter than n_fft")
        n_frames = (plen - self.n_fft) // self.hop_length + 1
        return (b, int(mel_shape[0]), n_frames)

    def forward(self, waveform: Tensor, window: Tensor, mel_filters: Tensor):
        out_shape = self._resolve_out_shape(waveform.size, window.size, mel_filters.size)
        out_dt = self.dtype or waveform.dtype
        if (
            self._has_c_backend
            and all(t.dtype in DTYPE_MAP for t in (waveform, window, mel_filters))
            and out_dt in DTYPE_MAP
        ):
            wc = self._borrow_ctensor(waveform.data, waveform.dtype)
            winc = self._borrow_ctensor(window.data, window.dtype)
            mc = self._borrow_ctensor(mel_filters.data, mel_filters.dtype)
            y_arr, yc = self._alloc_output_ctensor(out_shape, out_dt)
            self.lib.log_mel_filterbank_forward(
                wc,
                winc,
                mc,
                yc,
                ctypes.c_int(self.n_fft),
                ctypes.c_int(self.hop_length),
                ctypes.c_int(self.center_pad),
                ctypes.c_float(self.log_floor),
            )
            return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_arr), "parameters": None}

        wav = np.asarray(nn.storage_to_onnx_array(waveform.data, waveform.dtype), dtype=np.float64)
        if wav.ndim == 1:
            wav = wav[None, :]
        win = np.asarray(nn.storage_to_onnx_array(window.data, window.dtype), dtype=np.float64)
        mel = np.asarray(nn.storage_to_onnx_array(mel_filters.data, mel_filters.dtype), dtype=np.float64)
        if self.center_pad:
            p = self.n_fft // 2
            wav = np.pad(wav, ((0, 0), (p, p)), mode="reflect")
        win_off = (self.n_fft - win.shape[0]) // 2
        win_pad = np.zeros((self.n_fft,), dtype=np.float64)
        win_pad[win_off:win_off + win.shape[0]] = win
        n_fr = out_shape[2]
        frames = np.stack([wav[:, i * self.hop_length : i * self.hop_length + self.n_fft] * win_pad for i in range(n_fr)], axis=1)
        spec = np.fft.rfft(frames, n=self.n_fft, axis=-1)
        power = (spec.real ** 2 + spec.imag ** 2).transpose(0, 2, 1)
        mel_e = np.matmul(mel[None, :, :], power)
        res = np.log10(np.maximum(mel_e, max(self.log_floor, 1e-20)))
        np_dt = DTYPE_TO_NUMPY.get(out_dt, np.float32)
        return {"tensor": Tensor(*out_shape, dtype=out_dt, data=nn.normalize_onnx_array_to_storage(res.astype(np_dt), out_dt)), "parameters": None}

    def forward_(self, waveform: Tensor_, window: Tensor_, mel_filters: Tensor_):
        out_shape = self._resolve_out_shape(waveform.size, window.size, mel_filters.size)
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype or waveform.dtype), "parameters": None}



class QwenPatchEmbed3D(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        temporal_patch_size: int = 2,
        patch_h: int = 16,
        patch_w: int = 16,
        spatial_merge_size: int = 2,
        base_grid_h: int = 0,
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.temporal_patch_size = int(temporal_patch_size)
        self.patch_h = int(patch_h)
        self.patch_w = int(patch_w)
        self.spatial_merge_size = int(spatial_merge_size)
        self.base_grid_h = int(base_grid_h)
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "qwen_patch_embed_3d_forward"):
            self.lib.qwen_patch_embed_3d_forward.argtypes = [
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
            ]
            self._has_c_backend = True

    def _resolve_out_shape(self, f_shape, w_shape):
        if len(f_shape) == 4:
            b, t, c, h, w = 1, int(f_shape[0]), int(f_shape[1]), int(f_shape[2]), int(f_shape[3])
        elif len(f_shape) == 5:
            b, t, c, h, w = map(int, f_shape)
        else:
            raise ValueError(f"QwenPatchEmbed3D expects 4D/5D frames, got {f_shape}")
        _ = c
        if h % self.patch_h != 0 or w % self.patch_w != 0:
            raise ValueError("Spatial dims not divisible by patch_h/patch_w")
        if t != 1 and (t % self.temporal_patch_size) != 0:
            raise ValueError("Temporal frames must be 1 or divisible by temporal_patch_size")
        gt = 1 if t == 1 else (t // self.temporal_patch_size)
        gh, gw = h // self.patch_h, w // self.patch_w
        if (gh % self.spatial_merge_size) != 0 or (gw % self.spatial_merge_size) != 0:
            raise ValueError("Grid dims must be divisible by spatial_merge_size")
        d = int(w_shape[1]) if len(w_shape) == 2 else int(w_shape[0])
        return (b, gt * gh * gw, d)

    def forward(self, frames: Tensor, patch_weight: Tensor, patch_bias: Tensor = None, base_pos_embed: Tensor = None):
        out_shape = self._resolve_out_shape(frames.size, patch_weight.size)
        out_dt = self.dtype or frames.dtype
        if (
            self._has_c_backend
            and frames.dtype in DTYPE_MAP
            and patch_weight.dtype in DTYPE_MAP
            and out_dt in DTYPE_MAP
            and (patch_bias is None or patch_bias.dtype in DTYPE_MAP)
            and (base_pos_embed is None or base_pos_embed.dtype in DTYPE_MAP)
        ):
            fc = self._borrow_ctensor(frames.data, frames.dtype)
            wc = self._borrow_ctensor(patch_weight.data, patch_weight.dtype)
            bc = self._borrow_ctensor(patch_bias.data, patch_bias.dtype) if patch_bias is not None else ctypes.POINTER(CTensor)()
            pc = self._borrow_ctensor(base_pos_embed.data, base_pos_embed.dtype) if base_pos_embed is not None else ctypes.POINTER(CTensor)()
            y_arr, yc = self._alloc_output_ctensor(out_shape, out_dt)
            self.lib.qwen_patch_embed_3d_forward(
                fc,
                wc,
                bc,
                pc,
                yc,
                ctypes.c_int(self.temporal_patch_size),
                ctypes.c_int(self.patch_h),
                ctypes.c_int(self.patch_w),
                ctypes.c_int(self.spatial_merge_size),
                ctypes.c_int(self.base_grid_h),
            )
            return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_arr), "parameters": None}
        raise RuntimeError("qwen_patch_embed_3d_forward missing in active runtime")

    def forward_(self, frames: Tensor_, patch_weight: Tensor_, patch_bias: Tensor_ = None, base_pos_embed: Tensor_ = None):
        _ = (patch_bias, base_pos_embed)
        out_shape = self._resolve_out_shape(frames.size, patch_weight.size)
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype or frames.dtype), "parameters": None}


class DARTVisualPrune(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        keep_tokens: int = 0,
        keep_ratio: float = 0.5,
        num_pivots: int = 4,
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.keep_tokens = int(keep_tokens)
        self.keep_ratio = float(keep_ratio)
        self.num_pivots = int(num_pivots)
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "dart_visual_prune_forward"):
            self.lib.dart_visual_prune_forward.argtypes = [
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.POINTER(CTensor),
                ctypes.c_int,
                ctypes.c_int,
            ]
            self._has_c_backend = True

    def _resolve_k(self, n: int) -> int:
        if self.keep_tokens > 0:
            return max(1, min(n, self.keep_tokens))
        return max(1, min(n, int(np.floor(n * max(0.0, self.keep_ratio) + 0.5))))

    def forward(self, vis_tokens: Tensor):
        if len(vis_tokens.size) != 3:
            raise ValueError(f"DARTVisualPrune expects 3D [B, N, D], got {vis_tokens.size}")
        b, n, d = map(int, vis_tokens.size)
        k = self._resolve_k(n)
        out_dt = self.dtype or vis_tokens.dtype
        out_shape = (b, k, d)
        idx_shape = (b, k)
        if self._has_c_backend and vis_tokens.dtype in DTYPE_MAP and out_dt in DTYPE_MAP:
            vc = self._borrow_ctensor(vis_tokens.data, vis_tokens.dtype)
            y_arr, yc = self._alloc_output_ctensor(out_shape, out_dt)
            i_arr, ic = self._alloc_output_ctensor(idx_shape, "int64")
            self.lib.dart_visual_prune_forward(vc, yc, ic, ctypes.c_int(k), ctypes.c_int(self.num_pivots))
            t_y = Tensor(*out_shape, dtype=out_dt, data=y_arr)
            t_i = Tensor(*idx_shape, dtype="int64", data=i_arr)
            if len(self.outputs) >= 2:
                return {"tensor": [t_y, t_i], "parameters": None}
            return {"tensor": t_y, "parameters": None}
        raise RuntimeError("dart_visual_prune_forward missing in active runtime")

    def forward_(self, vis_tokens: Tensor_):
        b, n, d = map(int, vis_tokens.size)
        k = self._resolve_k(n)
        t_y = Tensor_(b, k, d, dtype=self.dtype or vis_tokens.dtype)
        if len(self.outputs) >= 2:
            return {"tensor": [t_y, Tensor_(b, k, dtype="int64")], "parameters": None}
        return {"tensor": t_y, "parameters": None}

def _make_patch_embed_node(node, ctx):
    attrs = _extract_node_attributes(node)
    ps = attrs.get("patch_size", None)
    ph = int(ps[0]) if isinstance(ps, (list, tuple)) and len(ps) >= 1 else int(attrs.get("patch_h", ps or 14))
    pw = int(ps[1]) if isinstance(ps, (list, tuple)) and len(ps) >= 2 else int(attrs.get("patch_w", ph))
    op = VisionPatchEmbed(
        list(node.input),
        list(node.output),
        patch_h=ph,
        patch_w=pw,
        normalize_norm=int(attrs.get("normalize_norm", 0)),
        dtype=_infer_vlm_dtype(node, ctx),
    )
    if node.name:
        op.name = node.name
    return op


def _make_mrope_node(node, ctx):
    attrs = _extract_node_attributes(node)
    op = MultimodalRoPE(
        list(node.input),
        list(node.output),
        num_heads=int(attrs.get("num_heads", 0)),
        mrope_section=attrs.get("mrope_section", (0, 0, 0)),
        interleaved=int(attrs.get("interleaved", 0)),
        freq_interleaved=int(attrs.get("freq_interleaved", 0)),
        dtype=_infer_vlm_dtype(node, ctx),
    )
    if node.name:
        op.name = node.name
    return op


def _make_vmerge_node(node, ctx):
    attrs = _extract_node_attributes(node)
    op = VisionTokenMerge(
        list(node.input),
        list(node.output),
        grid_h=int(attrs.get("grid_h", 0)),
        grid_w=int(attrs.get("grid_w", 0)),
        merge_h=int(attrs.get("merge_h", 2)),
        merge_w=int(attrs.get("merge_w", 2)),
        mode=attrs.get("mode", "concat"),
        dtype=_infer_vlm_dtype(node, ctx),
    )
    if node.name:
        op.name = node.name
    return op


def _make_qkv_attn_node(node, ctx):
    attrs = _extract_node_attributes(node)
    qh = int(attrs.get("q_num_heads", attrs.get("num_heads", 0)))
    op = QuantizedKVAttention(
        list(node.input),
        list(node.output),
        q_num_heads=qh,
        kv_num_heads=int(attrs.get("kv_num_heads", 0)),
        scale=float(attrs.get("scale", 0.0)),
        is_causal=int(attrs.get("is_causal", 1)),
        window_size=int(attrs.get("window_size", -1)),
        softcap=float(attrs.get("softcap", 0.0)),
        dtype=_infer_vlm_dtype(node, ctx),
    )
    if node.name:
        op.name = node.name
    return op


def _make_mel_node(node, ctx):
    attrs = _extract_node_attributes(node)
    op = LogMelFilterbank(
        list(node.input),
        list(node.output),
        n_fft=int(attrs.get("n_fft", 400)),
        hop_length=int(attrs.get("hop_length", 160)),
        center_pad=int(attrs.get("center_pad", 1)),
        log_floor=float(attrs.get("log_floor", 1e-10)),
        dtype=_infer_vlm_dtype(node, ctx),
    )
    if node.name:
        op.name = node.name
    return op



class DinoV3PatchEmbed(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        patch_h: int = 16,
        patch_w: int = 16,
        num_registers: int = 4,
        base_grid_h: int = 0,
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.patch_h = int(patch_h)
        self.patch_w = int(patch_w)
        self.num_registers = int(num_registers)
        self.base_grid_h = int(base_grid_h)
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "dinov3_patch_embed_forward"):
            self.lib.dinov3_patch_embed_forward.argtypes = [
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

    def _resolve_out_shape(self, img_shape, w_shape, has_cls: bool, has_reg: bool):
        if len(img_shape) != 4:
            raise ValueError(f"DinoV3PatchEmbed expects 4D image, got {img_shape}")
        b, _, h, w = map(int, img_shape)
        if h % self.patch_h != 0 or w % self.patch_w != 0:
            raise ValueError("Image spatial dimensions not divisible by patch size")
        gh, gw = h // self.patch_h, w // self.patch_w
        d = int(w_shape[1]) if len(w_shape) == 2 else int(w_shape[0])
        pfx = (1 if has_cls else 0) + (self.num_registers if (has_reg and self.num_registers > 0) else 0)
        return (b, pfx + gh * gw, d)

    def forward(
        self,
        image: Tensor,
        patch_weight: Tensor,
        patch_bias: Tensor = None,
        cls_token: Tensor = None,
        register_tokens: Tensor = None,
        base_pos_embed: Tensor = None,
    ):
        out_shape = self._resolve_out_shape(
            image.size,
            patch_weight.size,
            cls_token is not None,
            register_tokens is not None,
        )
        out_dt = self.dtype or image.dtype
        if not self._has_c_backend:
            raise RuntimeError("dinov3_patch_embed_forward missing in active runtime")
        ic = self._borrow_ctensor(image.data, image.dtype)
        wc = self._borrow_ctensor(patch_weight.data, patch_weight.dtype)
        bc = self._borrow_ctensor(patch_bias.data, patch_bias.dtype) if patch_bias is not None else ctypes.POINTER(CTensor)()
        cc = self._borrow_ctensor(cls_token.data, cls_token.dtype) if cls_token is not None else ctypes.POINTER(CTensor)()
        rc = self._borrow_ctensor(register_tokens.data, register_tokens.dtype) if register_tokens is not None else ctypes.POINTER(CTensor)()
        pc = self._borrow_ctensor(base_pos_embed.data, base_pos_embed.dtype) if base_pos_embed is not None else ctypes.POINTER(CTensor)()
        y_arr, yc = self._alloc_output_ctensor(out_shape, out_dt)
        self.lib.dinov3_patch_embed_forward(
            ic,
            wc,
            bc,
            cc,
            rc,
            pc,
            yc,
            ctypes.c_int(self.patch_h),
            ctypes.c_int(self.patch_w),
            ctypes.c_int(self.num_registers if register_tokens is not None else 0),
            ctypes.c_int(self.base_grid_h),
        )
        return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_arr), "parameters": None}

    def forward_(
        self,
        image: Tensor_,
        patch_weight: Tensor_,
        patch_bias: Tensor_ = None,
        cls_token: Tensor_ = None,
        register_tokens: Tensor_ = None,
        base_pos_embed: Tensor_ = None,
    ):
        _ = (patch_bias, base_pos_embed)
        out_shape = self._resolve_out_shape(
            image.size,
            patch_weight.size,
            cls_token is not None,
            register_tokens is not None,
        )
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype or image.dtype), "parameters": None}


class DinoV3AxialRoPE(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        num_heads: int = 6,
        prefix_len: int = 5,
        patch_h: int = 16,
        patch_w: int = 16,
        coord_mode: int = 0,
        interleaved: int = 0,
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.num_heads = int(num_heads)
        self.prefix_len = int(prefix_len)
        self.patch_h = int(patch_h)
        self.patch_w = int(patch_w)
        self.coord_mode = int(coord_mode)
        self.interleaved = int(interleaved)
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "dinov3_axial_rope_forward"):
            self.lib.dinov3_axial_rope_forward.argtypes = [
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
            self._has_c_backend = True

    def forward(self, x: Tensor, inv_freq: Tensor, ref_image: Tensor = None):
        out_shape = tuple(int(d) for d in x.size)
        out_dt = self.dtype or x.dtype
        if not self._has_c_backend:
            raise RuntimeError("dinov3_axial_rope_forward missing in active runtime")
        xc = self._borrow_ctensor(x.data, x.dtype)
        fc = self._borrow_ctensor(inv_freq.data, inv_freq.dtype)
        rc = self._borrow_ctensor(ref_image.data, ref_image.dtype) if ref_image is not None else ctypes.POINTER(CTensor)()
        y_arr, yc = self._alloc_output_ctensor(out_shape, out_dt)
        self.lib.dinov3_axial_rope_forward(
            xc,
            fc,
            rc,
            yc,
            ctypes.c_int(self.num_heads),
            ctypes.c_int(self.prefix_len),
            ctypes.c_int(self.patch_h),
            ctypes.c_int(self.patch_w),
            ctypes.c_int(self.coord_mode),
            ctypes.c_int(self.interleaved),
        )
        return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_arr), "parameters": None}

    def forward_(self, x: Tensor_, inv_freq: Tensor_, ref_image: Tensor_ = None):
        _ = (inv_freq, ref_image)
        return {"tensor": Tensor_(*x.size, dtype=self.dtype or x.dtype), "parameters": None}


class Sam2DecodeMasks(Ops):
    is_arch_op = True

    def __init__(
        self,
        inputs,
        outputs,
        *,
        grid_h: int = 0,
        grid_w: int = 0,
        scale_factor: int = 4,
        act_gelu: int = 1,
        dtype: str = "float32",
        version: str = "1",
    ):
        super().__init__(inputs, outputs)
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.scale_factor = int(scale_factor)
        self.act_gelu = int(act_gelu)
        self.dtype = dtype
        self.version = str(version)
        self._has_c_backend = False
        if self.lib and hasattr(self.lib, "sam2_decode_masks_forward"):
            self.lib.sam2_decode_masks_forward.argtypes = [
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

    def _resolve_out_shape(self, img_shape, hyp_shape):
        if len(img_shape) != 3 or len(hyp_shape) != 3:
            raise ValueError("Sam2DecodeMasks expects 3D img_tokens and 3D hyper_in")
        b, s, _ = map(int, img_shape)
        m = int(hyp_shape[1])
        gh, gw = self.grid_h, self.grid_w
        if gh <= 0 or gw <= 0 or gh * gw != s:
            sq = int(round(float(s) ** 0.5))
            gh = max(1, sq)
            gw = s // gh
        if gh * gw != s:
            raise ValueError(f"Cannot factor S={s} into (gh, gw)")
        return (b, m, gh * self.scale_factor, gw * self.scale_factor)

    def forward(self, img_tokens: Tensor, hyper_in: Tensor, up_weight: Tensor, up_bias: Tensor = None):
        out_shape = self._resolve_out_shape(img_tokens.size, hyper_in.size)
        out_dt = self.dtype or img_tokens.dtype
        if not self._has_c_backend:
            raise RuntimeError("sam2_decode_masks_forward missing in active runtime")
        ic = self._borrow_ctensor(img_tokens.data, img_tokens.dtype)
        hc = self._borrow_ctensor(hyper_in.data, hyper_in.dtype)
        wc = self._borrow_ctensor(up_weight.data, up_weight.dtype)
        bc = self._borrow_ctensor(up_bias.data, up_bias.dtype) if up_bias is not None else ctypes.POINTER(CTensor)()
        y_arr, yc = self._alloc_output_ctensor(out_shape, out_dt)
        self.lib.sam2_decode_masks_forward(
            ic,
            hc,
            wc,
            bc,
            yc,
            ctypes.c_int(self.grid_h),
            ctypes.c_int(self.grid_w),
            ctypes.c_int(self.scale_factor),
            ctypes.c_int(self.act_gelu),
        )
        return {"tensor": Tensor(*out_shape, dtype=out_dt, data=y_arr), "parameters": None}

    def forward_(self, img_tokens: Tensor_, hyper_in: Tensor_, up_weight: Tensor_, up_bias: Tensor_ = None):
        _ = (up_weight, up_bias)
        out_shape = self._resolve_out_shape(img_tokens.size, hyper_in.size)
        return {"tensor": Tensor_(*out_shape, dtype=self.dtype or img_tokens.dtype), "parameters": None}

_VLM_OP_FACTORIES = {
    ("", "VisionPatchEmbed"): _make_patch_embed_node,
    ("orin.vlm", "VisionPatchEmbed"): _make_patch_embed_node,
    ("orin.arch", "VisionPatchEmbed"): _make_patch_embed_node,
    ("qwen.vl", "VisionPatchEmbed"): _make_patch_embed_node,
    ("", "MultimodalRoPE"): _make_mrope_node,
    ("orin.vlm", "MultimodalRoPE"): _make_mrope_node,
    ("orin.arch", "MultimodalRoPE"): _make_mrope_node,
    ("qwen.vl", "MultimodalRoPE"): _make_mrope_node,
    ("", "VisionTokenMerge"): _make_vmerge_node,
    ("orin.vlm", "VisionTokenMerge"): _make_vmerge_node,
    ("orin.arch", "VisionTokenMerge"): _make_vmerge_node,
    ("qwen.vl", "VisionTokenMerge"): _make_vmerge_node,
    ("", "QuantizedKVAttention"): _make_qkv_attn_node,
    ("orin.llm", "QuantizedKVAttention"): _make_qkv_attn_node,
    ("orin.vlm", "QuantizedKVAttention"): _make_qkv_attn_node,
    ("orin.arch", "QuantizedKVAttention"): _make_qkv_attn_node,
    ("", "LogMelFilterbank"): _make_mel_node,
    ("orin.vlm", "LogMelFilterbank"): _make_mel_node,
    ("orin.arch", "LogMelFilterbank"): _make_mel_node,
}


def lookup_vlm_op_factory(domain: str, op_type: str, opset: int):
    _ = opset
    factory = _VLM_OP_FACTORIES.get((domain, op_type))
    if factory is not None:
        return factory, None
    return None, None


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
